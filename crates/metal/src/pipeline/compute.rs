use super::*;

/// Push constant block for PSB (PhysicalStorageBuffer64) compute pipelines.
///
/// Must match `crates/metal_translate/` byte-for-byte (`48` bytes, stage
/// `VK_SHADER_STAGE_COMPUTE_BIT`):
/// - offsets `0, 8, 16, 24`: 64-bit GPU addresses for Metal buffer slots `0..3` (`0` if unbound)
/// - offsets `32, 36, 40`: exact Metal `dispatchThreads` grid size `(x, y, z)`
/// - offset `44`: `flags` (bit 0 = `1` for `dispatchThreads`, `0` for `dispatchThreadgroups`)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PsbPushConstants {
    pub buffers: [u64; 4],
    pub grid_size: [u32; 3],
    pub flags: u32,
}

const _: () = assert!(size_of::<PsbPushConstants>() == 48);
const _: () = assert!(std::mem::offset_of!(PsbPushConstants, buffers) == 0);
const _: () = assert!(std::mem::offset_of!(PsbPushConstants, grid_size) == 32);
const _: () = assert!(std::mem::offset_of!(PsbPushConstants, flags) == 44);

impl PsbPushConstants {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        // SAFETY: `PsbPushConstants` is `#[repr(C)]` with no padding bytes
        // (`4 * 8 + 3 * 4 + 4 == 48`).
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

/// Specialization constant ID for PSB dynamic threadgroup memory size in `u32`
/// elements (`setThreadgroupMemoryLength:atIndex:0`).
pub(crate) const WORKGROUP_MEM_SPEC_ID: u32 = 3;

/// Round a Metal `setThreadgroupMemoryLength:atIndex:0` byte length up into
/// power-of-two buckets (minimum 1024 bytes when non-zero) and clamp to
/// `max_shared_mem_bytes`, returning the `u32` element count for SpecId 3.
pub(crate) fn bucket_workgroup_mem_u32_count(bytes: u64, max_shared_mem_bytes: u32) -> u32 {
    if bytes == 0 || max_shared_mem_bytes < 4 {
        return 0;
    }
    let max_bytes = u64::from(max_shared_mem_bytes & !3);
    let clamped = bytes.min(max_bytes);
    let bucket_bytes = clamped
        .max(1024)
        .checked_next_power_of_two()
        .unwrap_or(max_bytes)
        .min(max_bytes);
    (bucket_bytes / 4) as u32
}

/// Resource-binding ABI used by a compute pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ComputeAbi {
    /// Existing Metal 2 logical descriptor-set ABI.
    Logical,
    /// Metal 3 PhysicalStorageBuffer64 push-constant + global bindless texture set ABI.
    Psb,
}

pub(crate) struct ComputePipeline {
    pub gpu: &'static Gpu,
    pub device: objc::object::Id,
    pub module: vk::ShaderModule,
    pub name: std::ffi::CString,
    pub abi: ComputeAbi,
    pub layouts: Layouts,
    /// Pipeline layout for [`ComputeAbi::Psb`] (Set 0 = global bindless table,
    /// plus a 48-byte compute push-constant range); null for [`ComputeAbi::Logical`].
    pub psb_layout: vk::PipelineLayout,
    pub resources: Vec<ResourceBinding>,
    /// Parallel to `resources`.
    pub inline_samplers: Vec<vk::Sampler>,
    /// One Vulkan pipeline per `(threadgroup_size, workgroup_mem_u32_count)`
    /// pair the guest has dispatched.
    variants: Mutex<crate::hash::FastMap<([u32; 3], u32), vk::Pipeline>>,
    /// `ROSEMARY_METAL_PROFILE`: what its dispatches are totalled under.
    pub profile_label: Option<std::sync::Arc<str>>,
    /// Pipeline-local 1-based function IDs for linked intersection functions.
    linked_functions: Mutex<super::raytracing::LinkedFunctionTable>,
}

impl ComputePipeline {
    pub fn new(
        gpu: &'static Gpu,
        device: objc::object::Id,
        entry: &EntryArtifact,
    ) -> Result<Self, String> {
        let module = gpu.create_shader_module(&entry.words, &entry.name)?;
        let layouts = layouts_for(gpu, &[&entry.resources])?;
        Ok(Self {
            gpu,
            device,
            module,
            name: std::ffi::CString::new(entry.name.as_str())
                .map_err(|_| "entry point name contains a NUL".to_string())?,
            abi: ComputeAbi::Logical,
            layouts,
            psb_layout: vk::PipelineLayout::null(),
            resources: entry.resources.clone(),
            inline_samplers: inline_samplers(gpu, &entry.resources),
            variants: Mutex::new(Default::default()),
            profile_label: crate::profile::pipeline_label(&[entry]),
            linked_functions: Mutex::new(Default::default()),
        })
    }

    /// Build a compute pipeline using the Metal 3 PSB ABI (48-byte compute push
    /// constants + global bindless Set 0 + SpecIds 0..3 + subgroup size 32).
    pub fn new_psb(
        gpu: &'static Gpu,
        device: objc::object::Id,
        words: &[u32],
        entry_name: &str,
        profile_label: Option<std::sync::Arc<str>>,
    ) -> Result<Self, String> {
        let module = gpu.create_shader_module(words, entry_name)?;
        let module = crate::gpu::Guard::new(module, |module| {
            // SAFETY: freshly created shader module not yet referenced by any pipeline.
            unsafe { gpu.device.destroy_shader_module(module, None) };
        });
        let bindless_layout = gpu.bindless_layout();
        let set_layouts: &[vk::DescriptorSetLayout] =
            if bindless_layout != vk::DescriptorSetLayout::null() {
                std::slice::from_ref(&bindless_layout)
            } else {
                &[]
            };
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<PsbPushConstants>() as u32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(set_layouts)
            .push_constant_ranges(std::slice::from_ref(&push_range));
        // SAFETY: `set_layouts` and `push_range` live across the call.
        let psb_layout = unsafe { gpu.device.create_pipeline_layout(&layout_info, None) }
            .map_err(|error| format!("PSB vkCreatePipelineLayout failed with {error:?}"))?;
        let name = std::ffi::CString::new(entry_name)
            .map_err(|_| "entry point name contains a NUL".to_string())?;
        Ok(Self {
            gpu,
            device,
            module: module.take(),
            name,
            abi: ComputeAbi::Psb,
            layouts: Layouts {
                sets: [vk::DescriptorSetLayout::null(); SETS],
                pipeline: vk::PipelineLayout::null(),
                push_set: None,
                dynamic: Vec::new(),
                reads: [SlotSet::default(); SETS],
                indirect: [false; SETS],
            },
            psb_layout,
            resources: Vec::new(),
            inline_samplers: Vec::new(),
            variants: Mutex::new(Default::default()),
            profile_label,
            linked_functions: Mutex::new(Default::default()),
        })
    }

    /// Seed deterministic 1-based function IDs from `MTLLinkedFunctions`.
    pub(crate) fn seed_linked_functions(&self, linked: objc::object::Id) {
        self.linked_functions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .seed_from_linked(linked);
    }

    /// Pipeline-local 1-based function ID for `name`.
    pub(crate) fn function_id(&self, name: &str) -> u32 {
        self.linked_functions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .assign(name)
    }

    /// The Vulkan pipeline for one Metal threadgroup size (zero dynamic
    /// workgroup memory).
    #[cfg(test)]
    pub fn variant(&self, size: [u32; 3]) -> Result<vk::Pipeline, String> {
        self.variant_with_workgroup_mem(size, 0)
    }

    /// The Vulkan pipeline for one Metal threadgroup size and dynamic
    /// workgroup memory `u32` count (for [`ComputeAbi::Psb`]).
    pub fn variant_with_workgroup_mem(
        &self,
        size: [u32; 3],
        workgroup_mem_u32_count: u32,
    ) -> Result<vk::Pipeline, String> {
        let key = (
            size,
            if self.abi == ComputeAbi::Psb {
                workgroup_mem_u32_count
            } else {
                0
            },
        );
        // Compiled without the lock held: a driver can take tens of
        // milliseconds, and other encoders drawing with this state must not
        // wait on a variant they do not need.
        if let Some(pipeline) = self
            .variants
            .lock()
            .expect("compute pipeline cache")
            .get(&key)
        {
            return Ok(*pipeline);
        }
        let mut entries = metal_translate::WORKGROUP_SIZE_SPEC_IDS
            .iter()
            .enumerate()
            .map(|(index, id)| {
                vk::SpecializationMapEntry::default()
                    .constant_id(*id)
                    .offset((index * size_of::<u32>()) as u32)
                    .size(size_of::<u32>())
            })
            .collect::<Vec<_>>();
        let mut spec_words = [size[0], size[1], size[2], key.1];
        let spec_byte_len = if self.abi == ComputeAbi::Psb {
            entries.push(
                vk::SpecializationMapEntry::default()
                    .constant_id(WORKGROUP_MEM_SPEC_ID)
                    .offset((3 * size_of::<u32>()) as u32)
                    .size(size_of::<u32>()),
            );
            16
        } else {
            12
        };
        // SAFETY: `spec_words` is `[u32; 4]` (16 initialized bytes).
        let data = unsafe {
            std::slice::from_raw_parts(spec_words.as_mut_ptr().cast::<u8>(), spec_byte_len)
        };
        let specialization = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(data);
        let mut subgroup_info =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(32);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module)
            .name(&self.name)
            .specialization_info(&specialization);
        if self.abi == ComputeAbi::Psb && self.gpu.subgroup_size_32 {
            // `REQUIRE_FULL_SUBGROUPS` is only valid when `local_size_x` is a
            // multiple of the required subgroup size (32) per Vulkan VUID-02784.
            if size[0].is_multiple_of(32) {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            stage = stage.push_next(&mut subgroup_info);
        }
        let pipeline_layout = match self.abi {
            ComputeAbi::Logical => self.layouts.pipeline,
            ComputeAbi::Psb => self.psb_layout,
        };
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        // Said before the call, not after: a driver's shader compiler is where a
        // bad module is met, and one that dies there leaves nothing to say it.
        gpu::trace(format!(
            "compiling compute pipeline {} for threadgroup {size:?} (abi={:?}, tg_u32={})",
            self.name.to_string_lossy(),
            self.abi,
            key.1,
        ));
        // SAFETY: every borrowed structure lives across the call.
        let pipeline = crate::stats::pipeline(|| unsafe {
            self.gpu
                .device
                .create_compute_pipelines(self.gpu.pipeline_cache(), &[info], None)
        })
        .map_err(|(_, error)| format!("vkCreateComputePipelines failed with {error:?}"))?[0];
        self.gpu.pipeline_created();
        let mut cache = self.variants.lock().expect("compute pipeline cache");
        match cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(made) => {
                // Another thread compiled it first; this one was never recorded.
                // SAFETY: a pipeline of this device's which nothing refers to.
                unsafe { self.gpu.device.destroy_pipeline(pipeline, None) };
                Ok(*made.get())
            }
            std::collections::hash_map::Entry::Vacant(slot) => Ok(*slot.insert(pipeline)),
        }
    }
}

pub(super) unsafe extern "C" fn compute_pipeline_device(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a compute pipeline state of this crate's.
    unsafe { object::body::<ComputePipeline>(receiver) }.device
}

pub(super) unsafe extern "C" fn compute_pipeline_thread_width(receiver: Id, _sel: Sel) -> u64 {
    let state = unsafe { object::body::<ComputePipeline>(receiver) };
    u64::from(state.gpu.limits.max_compute_work_group_invocations.min(32))
}

pub(super) unsafe extern "C" fn compute_pipeline_max_threads(receiver: Id, _sel: Sel) -> u64 {
    let state = unsafe { object::body::<ComputePipeline>(receiver) };
    u64::from(state.gpu.limits.max_compute_work_group_invocations)
}

/// `-[MTLComputePipelineState dealloc]`.
///
/// Every command buffer which bound this state retained it, and released it
/// when its submission retired, so the last reference to go is never one the
/// device is still running.
pub(super) unsafe extern "C" fn compute_pipeline_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: a compute pipeline state of this crate's.
    let state = unsafe { object::body::<ComputePipeline>(receiver) };
    if !crate::resource::leaking() {
        let variants = std::mem::take(&mut *state.variants.lock().expect("compute pipeline cache"));
        destroy_variants(state.gpu, variants.into_values());
        match state.abi {
            ComputeAbi::Logical => state.layouts.destroy(state.gpu),
            ComputeAbi::Psb => {
                if state.psb_layout != vk::PipelineLayout::null() {
                    // SAFETY: the last reference to this pipeline state is gone.
                    unsafe {
                        state
                            .gpu
                            .device
                            .destroy_pipeline_layout(state.psb_layout, None)
                    };
                }
            }
        }
        unsafe {
            state.gpu.device.destroy_shader_module(
                std::mem::replace(&mut state.module, vk::ShaderModule::null()),
                None,
            )
        };
    }
    objc::arc::release(std::mem::replace(&mut state.device, std::ptr::null_mut()));
    // SAFETY: the body was established by `object::make` and is not read again.
    unsafe { std::ptr::drop_in_place(state as *mut ComputePipeline) };
    objc::arc::finalize(receiver);
}
