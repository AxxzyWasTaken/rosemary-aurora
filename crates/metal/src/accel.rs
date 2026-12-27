//! Metal 3 Ray Tracing acceleration structures, descriptors, and instance
//! conversion onto `VK_KHR_acceleration_structure`.

use std::sync::Mutex;

use ash::vk;
use corefoundation::base::CFTypeRef;
use objc::object::Id;
use objc::sel::Sel;

use crate::constants::MTL_STORAGE_MODE_PRIVATE;
use crate::gpu::{self, Gpu, GpuBuffer};
use crate::object::{self, methods};
use crate::resource::Buffer;

/// `MTLAccelerationStructureUsage` bitflags.
pub(crate) const MTL_ACCEL_USAGE_REFIT: u64 = 1 << 0;
pub(crate) const MTL_ACCEL_USAGE_PREFER_FAST_BUILD: u64 = 1 << 1;
pub(crate) const MTL_ACCEL_USAGE_PREFER_FAST_INTERSECTION: u64 = 1 << 4;

/// `MTLAccelerationStructureInstanceDescriptorType`.
pub(crate) const MTL_INSTANCE_DESCRIPTOR_TYPE_DEFAULT: u64 = 0;
pub(crate) const MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID: u64 = 1;
pub(crate) const MTL_INSTANCE_DESCRIPTOR_TYPE_MOTION: u64 = 2;

/// `MTLIndexType`.
pub(crate) const MTL_INDEX_TYPE_UINT16: u64 = 0;
pub(crate) const MTL_INDEX_TYPE_UINT32: u64 = 1;

/// `MTLAttributeFormat` values commonly used for triangle vertices.
pub(crate) const MTL_ATTRIBUTE_FORMAT_FLOAT2: u64 = 29;
pub(crate) const MTL_ATTRIBUTE_FORMAT_FLOAT3: u64 = 30;
pub(crate) const MTL_ATTRIBUTE_FORMAT_FLOAT4: u64 = 31;
pub(crate) const MTL_ATTRIBUTE_FORMAT_HALF2: u64 = 25;
pub(crate) const MTL_ATTRIBUTE_FORMAT_HALF3: u64 = 26;
pub(crate) const MTL_ATTRIBUTE_FORMAT_HALF4: u64 = 27;
pub(crate) const MTL_ATTRIBUTE_FORMAT_SHORT2_NORMALIZED: u64 = 12;
pub(crate) const MTL_ATTRIBUTE_FORMAT_SHORT4_NORMALIZED: u64 = 14;

/// `MTLAccelerationStructureSizes` (24 bytes; indirect `x8` return on Darwin
/// arm64, matching `MTLSize`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MtlAccelerationStructureSizes {
    pub acceleration_structure_size: u64,
    pub build_scratch_buffer_size: u64,
    pub refit_scratch_buffer_size: u64,
}

const _: () = assert!(size_of::<MtlAccelerationStructureSizes>() == 24);
const _: () = assert!(std::mem::offset_of!(MtlAccelerationStructureSizes, acceleration_structure_size) == 0);
const _: () = assert!(std::mem::offset_of!(MtlAccelerationStructureSizes, build_scratch_buffer_size) == 8);
const _: () = assert!(std::mem::offset_of!(MtlAccelerationStructureSizes, refit_scratch_buffer_size) == 16);

/// Compute Vulkan build flags for a Metal `MTLAccelerationStructureUsage`.
///
/// Static acceleration structures (those without `MTLAccelerationStructureUsageRefit`)
/// always receive `ALLOW_COMPACTION` because Metal allows compacting any
/// non-refittable acceleration structure without an explicit compaction bit.
pub(crate) fn build_flags_for_usage(usage: u64) -> vk::BuildAccelerationStructureFlagsKHR {
    let mut flags = vk::BuildAccelerationStructureFlagsKHR::empty();
    if usage & MTL_ACCEL_USAGE_REFIT != 0 {
        flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    } else {
        flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
    }
    if usage & MTL_ACCEL_USAGE_PREFER_FAST_BUILD != 0 {
        flags |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
    } else if usage & MTL_ACCEL_USAGE_PREFER_FAST_INTERSECTION != 0 {
        flags |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    }
    flags
}

/// Pad a Vulkan scratch size by `alignment` so aligning the guest's
/// `scratch_bda + scratch_offset` up at build/refit time always stays in bounds.
pub(crate) fn pad_scratch_size(size: u64, alignment: u64) -> u64 {
    let align = alignment.max(1);
    size.saturating_add(align)
}

/// Round a scratch device address up to `alignment` (a power of two, >= 1).
pub(crate) fn align_scratch_address(address: u64, alignment: u64) -> u64 {
    let align = alignment.max(1);
    if align.is_power_of_two() {
        let mask = align - 1;
        address.saturating_add(mask) & !mask
    } else {
        address.next_multiple_of(align)
    }
}

/// Default byte stride for a Metal instance descriptor type when
/// `instanceDescriptorStride` is `0`.
pub(crate) fn default_instance_stride(descriptor_type: u64) -> u64 {
    match descriptor_type {
        MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID => 68,
        MTL_INSTANCE_DESCRIPTOR_TYPE_MOTION => 96,
        _ => 64,
    }
}

/// Convert one `MTLAccelerationStructureInstanceDescriptor` (64B) or
/// `MTLAccelerationStructureUserIDInstanceDescriptor` (68B) into a 64-byte
/// `VkAccelerationStructureInstanceKHR` (16 little-endian `u32` words).
///
/// Layout details:
/// - Transposes Metal's 4×3 column-major transform (`w[0..12]`) to Vulkan's
///   3×4 row-major transform (`vk_m[r*4+c] = mtl_m[c*3+r]`).
/// - Losslessly packs the full 32-bit `userID` across `customIndex` (low 24b)
///   and the low 8 bits of `instanceShaderBindingTableRecordOffset` (high 8b),
///   placing `intersectionFunctionTableOffset` (16b) in bits `8..24` of
///   `sbtOffset`.
/// - Maps out-of-range or `null_BLAS` (`0`) entries to `accelRef = 0`.
#[cfg(test)]
pub(crate) fn convert_mtl_instance_to_vk(
    mtl_words: &[u32],
    has_user_id: bool,
    blas_bdas: &[u64],
) -> [u32; 16] {
    debug_assert!(mtl_words.len() >= if has_user_id { 17 } else { 16 });
    let mut out = [0u32; 16];
    // Transpose 4x3 col-major -> 3x4 row-major.
    for r in 0..3 {
        for c in 0..4 {
            out[r * 4 + c] = mtl_words[c * 3 + r];
        }
    }
    let options = mtl_words[12];
    let mask = mtl_words[13];
    let ift_offset = mtl_words[14];
    let as_index = mtl_words[15];
    let user_id = if has_user_id { mtl_words[16] } else { 0 };

    let custom_index = user_id & 0x00FF_FFFF;
    let sbt_offset = ((user_id >> 24) & 0xFF) | ((ift_offset & 0xFFFF) << 8);
    let flags = options & 0x0F;

    out[12] = custom_index | ((mask & 0xFF) << 24);
    out[13] = (sbt_offset & 0x00FF_FFFF) | (flags << 24);

    let blas_addr = blas_bdas.get(as_index as usize).copied().unwrap_or(0);
    out[14] = blas_addr as u32;
    out[15] = (blas_addr >> 32) as u32;
    out
}

/// Map `MTLAttributeFormat` to `(vk::Format, vertex_element_byte_size)`.
pub(crate) fn vertex_format_vk(mtl_format: u64) -> (vk::Format, u64) {
    match mtl_format {
        MTL_ATTRIBUTE_FORMAT_FLOAT2 => (vk::Format::R32G32_SFLOAT, 8),
        MTL_ATTRIBUTE_FORMAT_FLOAT3 | 0 => (vk::Format::R32G32B32_SFLOAT, 12),
        MTL_ATTRIBUTE_FORMAT_FLOAT4 => (vk::Format::R32G32B32_SFLOAT, 16),
        MTL_ATTRIBUTE_FORMAT_HALF2 => (vk::Format::R16G16_SFLOAT, 4),
        MTL_ATTRIBUTE_FORMAT_HALF3 | MTL_ATTRIBUTE_FORMAT_HALF4 => {
            (vk::Format::R16G16B16A16_SFLOAT, 8)
        }
        MTL_ATTRIBUTE_FORMAT_SHORT2_NORMALIZED => (vk::Format::R16G16_SNORM, 4),
        MTL_ATTRIBUTE_FORMAT_SHORT4_NORMALIZED => (vk::Format::R16G16B16A16_SNORM, 8),
        _ => (vk::Format::R32G32B32_SFLOAT, 12),
    }
}

/// Push constant payload for the GPU instance converter compute shader
/// (`rosemary_convert_instances`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConvertInstancesPush {
    pub count: u32,
    pub src_stride_words: u32,
    pub src_word_offset: u32,
    pub has_user_id: u32,
    pub blas_count: u32,
}

const _: () = assert!(size_of::<ConvertInstancesPush>() == 20);

impl ConvertInstancesPush {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        // SAFETY: `#[repr(C)]` struct of five `u32`s with no padding.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

/// Cached Vulkan compute pipeline for converting Metal instance descriptors to
/// `VkAccelerationStructureInstanceKHR` directly on the GPU.
pub(crate) struct InstanceConverter {
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

// SAFETY: Vulkan handles are immutable once created and synchronized by the
// driver across threads.
unsafe impl Send for InstanceConverter {}
unsafe impl Sync for InstanceConverter {}

impl InstanceConverter {
    pub(crate) fn get_or_init(gpu: &Gpu) -> Result<&Self, String> {
        let rt = gpu
            .raytracing
            .as_ref()
            .ok_or_else(|| "Vulkan ray tracing is unavailable on this device".to_string())?;
        rt.instance_converter
            .get_or_init(|| Self::create(gpu))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn create(gpu: &Gpu) -> Result<Self, String> {
        let words = build_instance_converter_spirv();
        let module = gpu.create_shader_module(&words, "rosemary_convert_instances")?;
        let module = gpu::Guard::new(module, |module| {
            // SAFETY: local shader module, destroyed after pipeline creation.
            unsafe { gpu.device.destroy_shader_module(module, None) };
        });
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: well-formed create info on this live device.
        let set_layout = unsafe { gpu.device.create_descriptor_set_layout(&set_layout_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout (instance converter) failed: {e:?}"))?;
        let set_layout = gpu::Guard::new(set_layout, |layout| {
            // SAFETY: local layout not referenced if creation fails.
            unsafe { gpu.device.destroy_descriptor_set_layout(layout, None) };
        });
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<ConvertInstancesPush>() as u32);
        let set_layouts = [*set_layout];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&push_range));
        // SAFETY: borrowed slices live across the call.
        let pipeline_layout = unsafe { gpu.device.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout (instance converter) failed: {e:?}"))?;
        let pipeline_layout = gpu::Guard::new(pipeline_layout, |layout| {
            // SAFETY: local pipeline layout not referenced if creation fails.
            unsafe { gpu.device.destroy_pipeline_layout(layout, None) };
        });
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(*module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(*pipeline_layout);
        // SAFETY: all borrowed structures live across the call.
        let pipeline = unsafe {
            gpu.device
                .create_compute_pipelines(gpu.pipeline_cache(), &[info], None)
        }
        .map_err(|(_, e)| format!("vkCreateComputePipelines (instance converter) failed: {e:?}"))?
            [0];
        Ok(Self {
            set_layout: set_layout.take(),
            pipeline_layout: pipeline_layout.take(),
            pipeline,
        })
    }
}

/// Build the SPIR-V 1.3 compute shader `main` (LocalSize 64, 1, 1) that
/// converts Metal instance descriptors into `VkAccelerationStructureInstanceKHR`.
pub(crate) fn build_instance_converter_spirv() -> Vec<u32> {
    struct Spv {
        words: Vec<u32>,
        next_id: u32,
    }
    impl Spv {
        fn new() -> Self {
            Self {
                words: Vec::with_capacity(512),
                next_id: 1,
            }
        }
        fn id(&mut self) -> u32 {
            let id = self.next_id;
            self.next_id += 1;
            id
        }
        fn inst(&mut self, op: u16, operands: &[u32]) {
            let count = (1 + operands.len()) as u32;
            self.words.push((count << 16) | u32::from(op));
            self.words.extend_from_slice(operands);
        }
        fn str_words(s: &str) -> Vec<u32> {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            while !bytes.len().is_multiple_of(4) {
                bytes.push(0);
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect()
        }
        fn finish(self) -> Vec<u32> {
            let mut out = Vec::with_capacity(5 + self.words.len());
            out.push(0x0723_0203); // SPIR-V magic
            out.push(0x0001_0300); // SPIR-V 1.3 (Vulkan 1.1+ StorageBuffer)
            out.push(0); // generator
            out.push(self.next_id); // bound
            out.push(0); // schema
            out.extend_from_slice(&self.words);
            out
        }
    }

    // SPIR-V opcodes
    const OP_CAPABILITY: u16 = 17;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_DECORATE: u16 = 71;
    const OP_MEMBER_DECORATE: u16 = 72;
    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_BOOL: u16 = 20;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
    const OP_TYPE_STRUCT: u16 = 30;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_CONSTANT: u16 = 43;
    const OP_VARIABLE: u16 = 59;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_LABEL: u16 = 248;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_I_ADD: u16 = 128;
    const OP_I_MUL: u16 = 132;
    const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
    const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
    const OP_BITWISE_OR: u16 = 197;
    const OP_BITWISE_AND: u16 = 199;
    const OP_I_NOT_EQUAL: u16 = 171;
    const OP_U_GREATER_THAN_EQUAL: u16 = 175;
    const OP_U_LESS_THAN: u16 = 176;
    const OP_SELECTION_MERGE: u16 = 247;
    const OP_BRANCH: u16 = 249;
    const OP_BRANCH_CONDITIONAL: u16 = 250;
    const OP_RETURN: u16 = 253;
    const OP_PHI: u16 = 245;

    // Storage classes
    const SC_INPUT: u32 = 1;
    const SC_PUSH_CONSTANT: u32 = 9;
    const SC_STORAGE_BUFFER: u32 = 12;

    // Decorations
    const DEC_BLOCK: u32 = 2;
    const DEC_ARRAY_STRIDE: u32 = 6;
    const DEC_BUILTIN: u32 = 11;
    const DEC_NON_WRITABLE: u32 = 24;
    const DEC_BINDING: u32 = 33;
    const DEC_DESCRIPTOR_SET: u32 = 34;
    const DEC_OFFSET: u32 = 35;

    let mut s = Spv::new();

    // Allocate core IDs
    let main_fn = s.id();
    let gid_var = s.id();
    let ty_void = s.id();
    let ty_bool = s.id();
    let ty_u32 = s.id();
    let ty_v3u32 = s.id();
    let ty_fn = s.id();
    let ty_ptr_in_v3u32 = s.id();
    let ty_ptr_in_u32 = s.id();
    let ty_rt_u32 = s.id();
    let ty_ssbo_struct = s.id();
    let ty_ptr_ssbo_struct = s.id();
    let ty_ptr_ssbo_u32 = s.id();
    let ty_pc_struct = s.id();
    let ty_ptr_pc_struct = s.id();
    let ty_ptr_pc_u32 = s.id();

    let var_src = s.id();
    let var_blas = s.id();
    let var_dst = s.id();
    let var_pc = s.id();

    // Capability & memory model
    s.inst(OP_CAPABILITY, &[1]); // Shader
    s.inst(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

    // EntryPoint GLCompute %main "main" %gid_var
    let mut ep = vec![5, main_fn];
    ep.extend(Spv::str_words("main"));
    ep.push(gid_var);
    s.inst(OP_ENTRY_POINT, &ep);
    s.inst(OP_EXECUTION_MODE, &[main_fn, 17, 64, 1, 1]); // LocalSize 64 1 1

    // Decorations
    s.inst(OP_DECORATE, &[gid_var, DEC_BUILTIN, 28]); // GlobalInvocationId
    s.inst(OP_DECORATE, &[ty_rt_u32, DEC_ARRAY_STRIDE, 4]);
    s.inst(OP_DECORATE, &[ty_ssbo_struct, DEC_BLOCK]);
    s.inst(OP_MEMBER_DECORATE, &[ty_ssbo_struct, 0, DEC_OFFSET, 0]);
    s.inst(OP_DECORATE, &[var_src, DEC_DESCRIPTOR_SET, 0]);
    s.inst(OP_DECORATE, &[var_src, DEC_BINDING, 0]);
    s.inst(OP_DECORATE, &[var_src, DEC_NON_WRITABLE]);
    s.inst(OP_DECORATE, &[var_blas, DEC_DESCRIPTOR_SET, 0]);
    s.inst(OP_DECORATE, &[var_blas, DEC_BINDING, 1]);
    s.inst(OP_DECORATE, &[var_blas, DEC_NON_WRITABLE]);
    s.inst(OP_DECORATE, &[var_dst, DEC_DESCRIPTOR_SET, 0]);
    s.inst(OP_DECORATE, &[var_dst, DEC_BINDING, 2]);
    s.inst(OP_DECORATE, &[ty_pc_struct, DEC_BLOCK]);
    for i in 0..5u32 {
        s.inst(OP_MEMBER_DECORATE, &[ty_pc_struct, i, DEC_OFFSET, i * 4]);
    }

    // Types
    s.inst(OP_TYPE_VOID, &[ty_void]);
    s.inst(OP_TYPE_BOOL, &[ty_bool]);
    s.inst(OP_TYPE_INT, &[ty_u32, 32, 0]);
    s.inst(OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    s.inst(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    s.inst(OP_TYPE_POINTER, &[ty_ptr_in_v3u32, SC_INPUT, ty_v3u32]);
    s.inst(OP_TYPE_POINTER, &[ty_ptr_in_u32, SC_INPUT, ty_u32]);
    s.inst(OP_TYPE_RUNTIME_ARRAY, &[ty_rt_u32, ty_u32]);
    s.inst(OP_TYPE_STRUCT, &[ty_ssbo_struct, ty_rt_u32]);
    s.inst(
        OP_TYPE_POINTER,
        &[ty_ptr_ssbo_struct, SC_STORAGE_BUFFER, ty_ssbo_struct],
    );
    s.inst(
        OP_TYPE_POINTER,
        &[ty_ptr_ssbo_u32, SC_STORAGE_BUFFER, ty_u32],
    );
    s.inst(
        OP_TYPE_STRUCT,
        &[ty_pc_struct, ty_u32, ty_u32, ty_u32, ty_u32, ty_u32],
    );
    s.inst(
        OP_TYPE_POINTER,
        &[ty_ptr_pc_struct, SC_PUSH_CONSTANT, ty_pc_struct],
    );
    s.inst(OP_TYPE_POINTER, &[ty_ptr_pc_u32, SC_PUSH_CONSTANT, ty_u32]);

    // Constants
    let mut c_u32 = |val: u32| -> u32 {
        let id = s.id();
        s.inst(OP_CONSTANT, &[ty_u32, id, val]);
        id
    };
    let c0 = c_u32(0);
    let c1 = c_u32(1);
    let c2 = c_u32(2);
    let c3 = c_u32(3);
    let c4 = c_u32(4);
    let c5 = c_u32(5);
    let c6 = c_u32(6);
    let c7 = c_u32(7);
    let c8 = c_u32(8);
    let c9 = c_u32(9);
    let c10 = c_u32(10);
    let c11 = c_u32(11);
    let c12 = c_u32(12);
    let c13 = c_u32(13);
    let c14 = c_u32(14);
    let c15 = c_u32(15);
    let c16 = c_u32(16);
    let c24 = c_u32(24);
    let c_mask_4 = c_u32(0x0F);
    let c_mask_8 = c_u32(0xFF);
    let c_mask_16 = c_u32(0xFFFF);
    let c_mask_24 = c_u32(0x00FF_FFFF);

    let c_small = [
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, c16,
    ];

    // Global variables
    s.inst(OP_VARIABLE, &[ty_ptr_in_v3u32, gid_var, SC_INPUT]);
    s.inst(OP_VARIABLE, &[ty_ptr_ssbo_struct, var_src, SC_STORAGE_BUFFER]);
    s.inst(OP_VARIABLE, &[ty_ptr_ssbo_struct, var_blas, SC_STORAGE_BUFFER]);
    s.inst(OP_VARIABLE, &[ty_ptr_ssbo_struct, var_dst, SC_STORAGE_BUFFER]);
    s.inst(OP_VARIABLE, &[ty_ptr_pc_struct, var_pc, SC_PUSH_CONSTANT]);

    // Function main()
    s.inst(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn]);
    let lbl_entry = s.id();
    let lbl_ret = s.id();
    let lbl_body = s.id();
    let lbl_uid_then = s.id();
    let lbl_uid_merge = s.id();
    let lbl_blas_then = s.id();
    let lbl_blas_merge = s.id();

    s.inst(OP_LABEL, &[lbl_entry]);

    // gid = GlobalInvocationId.x
    let p_gid_x = s.id();
    s.inst(OP_ACCESS_CHAIN, &[ty_ptr_in_u32, p_gid_x, gid_var, c0]);
    let gid = s.id();
    s.inst(OP_LOAD, &[ty_u32, gid, p_gid_x]);

    // Helper: load push constant field
    let load_pc = |s: &mut Spv, member_const: u32| -> u32 {
        let p = s.id();
        s.inst(OP_ACCESS_CHAIN, &[ty_ptr_pc_u32, p, var_pc, member_const]);
        let v = s.id();
        s.inst(OP_LOAD, &[ty_u32, v, p]);
        v
    };
    let pc_count = load_pc(&mut s, c0);
    let oob = s.id();
    s.inst(OP_U_GREATER_THAN_EQUAL, &[ty_bool, oob, gid, pc_count]);
    s.inst(OP_SELECTION_MERGE, &[lbl_body, 0]);
    s.inst(OP_BRANCH_CONDITIONAL, &[oob, lbl_ret, lbl_body]);

    s.inst(OP_LABEL, &[lbl_ret]);
    s.inst(OP_RETURN, &[]);

    s.inst(OP_LABEL, &[lbl_body]);
    let pc_stride = load_pc(&mut s, c1);
    let pc_src_off = load_pc(&mut s, c2);
    let pc_has_uid = load_pc(&mut s, c3);
    let pc_blas_count = load_pc(&mut s, c4);

    // src_base = pc_src_off + gid * pc_stride
    let mul_src = s.id();
    s.inst(OP_I_MUL, &[ty_u32, mul_src, gid, pc_stride]);
    let src_base = s.id();
    s.inst(OP_I_ADD, &[ty_u32, src_base, pc_src_off, mul_src]);

    // dst_base = gid * 16
    let dst_base = s.id();
    s.inst(OP_I_MUL, &[ty_u32, dst_base, gid, c16]);

    let load_ssbo = |s: &mut Spv, var: u32, idx: u32| -> u32 {
        let p = s.id();
        s.inst(OP_ACCESS_CHAIN, &[ty_ptr_ssbo_u32, p, var, c0, idx]);
        let v = s.id();
        s.inst(OP_LOAD, &[ty_u32, v, p]);
        v
    };
    let store_ssbo = |s: &mut Spv, var: u32, idx: u32, val: u32| {
        let p = s.id();
        s.inst(OP_ACCESS_CHAIN, &[ty_ptr_ssbo_u32, p, var, c0, idx]);
        s.inst(OP_STORE, &[p, val]);
    };

    // Transpose 4x3 col-major -> 3x4 row-major
    let src_map: [usize; 12] = [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11];
    for (dst_off, &src_off) in src_map.iter().enumerate() {
        let s_idx = s.id();
        s.inst(OP_I_ADD, &[ty_u32, s_idx, src_base, c_small[src_off]]);
        let val = load_ssbo(&mut s, var_src, s_idx);
        let d_idx = s.id();
        s.inst(OP_I_ADD, &[ty_u32, d_idx, dst_base, c_small[dst_off]]);
        store_ssbo(&mut s, var_dst, d_idx, val);
    }

    // Load options(12), mask(13), ift_offset(14), as_index(15)
    let load_src_off = |s: &mut Spv, off: usize| -> u32 {
        let idx = s.id();
        s.inst(OP_I_ADD, &[ty_u32, idx, src_base, c_small[off]]);
        load_ssbo(s, var_src, idx)
    };
    let options = load_src_off(&mut s, 12);
    let mask = load_src_off(&mut s, 13);
    let ift_offset = load_src_off(&mut s, 14);
    let as_index = load_src_off(&mut s, 15);

    // Conditionally load user_id = (pc_has_uid != 0) ? src[src_base + 16] : 0
    let cond_uid = s.id();
    s.inst(OP_I_NOT_EQUAL, &[ty_bool, cond_uid, pc_has_uid, c0]);
    s.inst(OP_SELECTION_MERGE, &[lbl_uid_merge, 0]);
    s.inst(OP_BRANCH_CONDITIONAL, &[cond_uid, lbl_uid_then, lbl_uid_merge]);

    s.inst(OP_LABEL, &[lbl_uid_then]);
    let loaded_uid = load_src_off(&mut s, 16);
    s.inst(OP_BRANCH, &[lbl_uid_merge]);

    s.inst(OP_LABEL, &[lbl_uid_merge]);
    let user_id = s.id();
    s.inst(
        OP_PHI,
        &[ty_u32, user_id, loaded_uid, lbl_uid_then, c0, lbl_body],
    );

    // word 12: (user_id & 0x00FFFFFF) | ((mask & 0xFF) << 24)
    let uid_lo = s.id();
    s.inst(OP_BITWISE_AND, &[ty_u32, uid_lo, user_id, c_mask_24]);
    let mask8 = s.id();
    s.inst(OP_BITWISE_AND, &[ty_u32, mask8, mask, c_mask_8]);
    let mask_sh = s.id();
    s.inst(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, mask_sh, mask8, c24]);
    let w12 = s.id();
    s.inst(OP_BITWISE_OR, &[ty_u32, w12, uid_lo, mask_sh]);
    let d12 = s.id();
    s.inst(OP_I_ADD, &[ty_u32, d12, dst_base, c12]);
    store_ssbo(&mut s, var_dst, d12, w12);

    // word 13: ((user_id >> 24) & 0xFF) | ((ift_offset & 0xFFFF) << 8) | ((options & 0xF) << 24)
    let uid_hi_raw = s.id();
    s.inst(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, uid_hi_raw, user_id, c24]);
    let uid_hi = s.id();
    s.inst(OP_BITWISE_AND, &[ty_u32, uid_hi, uid_hi_raw, c_mask_8]);
    let ift16 = s.id();
    s.inst(OP_BITWISE_AND, &[ty_u32, ift16, ift_offset, c_mask_16]);
    let ift_sh = s.id();
    s.inst(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ift_sh, ift16, c8]);
    let sbt = s.id();
    s.inst(OP_BITWISE_OR, &[ty_u32, sbt, uid_hi, ift_sh]);
    let opts4 = s.id();
    s.inst(OP_BITWISE_AND, &[ty_u32, opts4, options, c_mask_4]);
    let opts_sh = s.id();
    s.inst(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, opts_sh, opts4, c24]);
    let w13 = s.id();
    s.inst(OP_BITWISE_OR, &[ty_u32, w13, sbt, opts_sh]);
    let d13 = s.id();
    s.inst(OP_I_ADD, &[ty_u32, d13, dst_base, c13]);
    store_ssbo(&mut s, var_dst, d13, w13);

    // Conditionally load blas_addr = (as_index < pc_blas_count) ? blas[2*as_index..+2] : (0, 0)
    let cond_blas = s.id();
    s.inst(OP_U_LESS_THAN, &[ty_bool, cond_blas, as_index, pc_blas_count]);
    s.inst(OP_SELECTION_MERGE, &[lbl_blas_merge, 0]);
    s.inst(
        OP_BRANCH_CONDITIONAL,
        &[cond_blas, lbl_blas_then, lbl_blas_merge],
    );

    s.inst(OP_LABEL, &[lbl_blas_then]);
    let blas_lo_idx = s.id();
    s.inst(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, blas_lo_idx, as_index, c1]);
    let loaded_lo = load_ssbo(&mut s, var_blas, blas_lo_idx);
    let blas_hi_idx = s.id();
    s.inst(OP_I_ADD, &[ty_u32, blas_hi_idx, blas_lo_idx, c1]);
    let loaded_hi = load_ssbo(&mut s, var_blas, blas_hi_idx);
    s.inst(OP_BRANCH, &[lbl_blas_merge]);

    s.inst(OP_LABEL, &[lbl_blas_merge]);
    let addr_lo = s.id();
    s.inst(
        OP_PHI,
        &[ty_u32, addr_lo, loaded_lo, lbl_blas_then, c0, lbl_uid_merge],
    );
    let addr_hi = s.id();
    s.inst(
        OP_PHI,
        &[ty_u32, addr_hi, loaded_hi, lbl_blas_then, c0, lbl_uid_merge],
    );

    let d14 = s.id();
    s.inst(OP_I_ADD, &[ty_u32, d14, dst_base, c14]);
    store_ssbo(&mut s, var_dst, d14, addr_lo);
    let d15 = s.id();
    s.inst(OP_I_ADD, &[ty_u32, d15, dst_base, c15]);
    store_ssbo(&mut s, var_dst, d15, addr_hi);

    s.inst(OP_RETURN, &[]);
    s.inst(OP_FUNCTION_END, &[]);
    s.finish()
}

// ---------------------------------------------------------------------------
// ObjC Acceleration Structure Descriptors
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Default)]
pub(crate) struct AccelDescriptorBase {
    pub usage: u64,
}

#[repr(C)]
pub(crate) struct PrimitiveAccelDescriptor {
    pub base: AccelDescriptorBase,
    pub geometry_descriptors: Id,
    pub motion_start_border_mode: u32,
    pub motion_end_border_mode: u32,
    pub motion_start_time: f32,
    pub motion_end_time: f32,
    pub motion_keyframe_count: u64,
}

#[repr(C)]
pub(crate) struct InstanceAccelDescriptor {
    pub base: AccelDescriptorBase,
    pub instance_descriptor_buffer: Id,
    pub instance_descriptor_buffer_offset: u64,
    pub instance_descriptor_stride: u64,
    pub instance_count: u64,
    pub instanced_acceleration_structures: Id,
    pub instance_descriptor_type: u64,
    pub motion_transform_buffer: Id,
    pub motion_transform_buffer_offset: u64,
    pub motion_transform_count: u64,
}

#[repr(C)]
pub(crate) struct GeometryDescriptorBase {
    pub intersection_function_table_offset: u64,
    pub opaque: bool,
    pub allow_duplicate_intersection_function_invocation: bool,
    pub primitive_data_buffer: Id,
    pub primitive_data_buffer_offset: u64,
    pub primitive_data_stride: u64,
    pub primitive_data_element_size: u64,
    pub label: Id,
}

#[repr(C)]
pub(crate) struct TriangleGeometryDescriptor {
    pub base: GeometryDescriptorBase,
    pub vertex_buffer: Id,
    pub vertex_buffer_offset: u64,
    pub vertex_stride: u64,
    pub index_buffer: Id,
    pub index_buffer_offset: u64,
    pub index_type: u64,
    pub triangle_count: u64,
    pub vertex_format: u64,
    pub transformation_matrix_buffer: Id,
    pub transformation_matrix_buffer_offset: u64,
}

#[repr(C)]
pub(crate) struct BoundingBoxGeometryDescriptor {
    pub base: GeometryDescriptorBase,
    pub bounding_box_buffer: Id,
    pub bounding_box_buffer_offset: u64,
    pub bounding_box_stride: u64,
    pub bounding_box_count: u64,
}

#[repr(C)]
pub(crate) struct MotionKeyframeData {
    pub buffer: Id,
    pub offset: u64,
}

#[repr(C)]
pub(crate) struct CurveGeometryDescriptor {
    pub base: GeometryDescriptorBase,
    pub control_point_buffer: Id,
    pub control_point_buffer_offset: u64,
    pub control_point_count: u64,
    pub control_point_stride: u64,
    pub control_point_format: u64,
    pub radius_buffer: Id,
    pub radius_buffer_offset: u64,
    pub radius_stride: u64,
    pub radius_format: u64,
    pub index_buffer: Id,
    pub index_buffer_offset: u64,
    pub index_type: u64,
    pub segment_count: u64,
    pub segment_control_point_count: u64,
    pub curve_type: u64,
    pub curve_basis: u64,
    pub curve_end_caps: u64,
}

#[repr(C)]
pub(crate) struct MotionTriangleGeometryDescriptor {
    pub base: GeometryDescriptorBase,
    pub vertex_buffers: Id,
    pub vertex_stride: u64,
    pub index_buffer: Id,
    pub index_buffer_offset: u64,
    pub index_type: u64,
    pub triangle_count: u64,
    pub vertex_format: u64,
    pub transformation_matrix_buffer: Id,
    pub transformation_matrix_buffer_offset: u64,
}

#[repr(C)]
pub(crate) struct MotionBoundingBoxGeometryDescriptor {
    pub base: GeometryDescriptorBase,
    pub bounding_box_buffers: Id,
    pub bounding_box_stride: u64,
    pub bounding_box_count: u64,
}

#[repr(C)]
pub(crate) struct MotionCurveGeometryDescriptor {
    pub base: GeometryDescriptorBase,
    pub control_point_buffers: Id,
    pub control_point_count: u64,
    pub control_point_stride: u64,
    pub control_point_format: u64,
    pub radius_buffers: Id,
    pub radius_stride: u64,
    pub radius_format: u64,
    pub index_buffer: Id,
    pub index_buffer_offset: u64,
    pub index_type: u64,
    pub segment_count: u64,
    pub segment_control_point_count: u64,
    pub curve_type: u64,
    pub curve_basis: u64,
    pub curve_end_caps: u64,
}

// Verify subclass prefix alignment matches superclass layout.
const _: () = assert!(align_of::<PrimitiveAccelDescriptor>() == align_of::<AccelDescriptorBase>());
const _: () = assert!(align_of::<InstanceAccelDescriptor>() == align_of::<AccelDescriptorBase>());
const _: () =
    assert!(align_of::<TriangleGeometryDescriptor>() == align_of::<GeometryDescriptorBase>());
const _: () =
    assert!(align_of::<BoundingBoxGeometryDescriptor>() == align_of::<GeometryDescriptorBase>());
const _: () =
    assert!(align_of::<CurveGeometryDescriptor>() == align_of::<GeometryDescriptorBase>());
const _: () =
    assert!(align_of::<MotionTriangleGeometryDescriptor>() == align_of::<GeometryDescriptorBase>());
const _: () = assert!(
    align_of::<MotionBoundingBoxGeometryDescriptor>() == align_of::<GeometryDescriptorBase>()
);
const _: () =
    assert!(align_of::<MotionCurveGeometryDescriptor>() == align_of::<GeometryDescriptorBase>());

impl Default for PrimitiveAccelDescriptor {
    fn default() -> Self {
        Self {
            base: AccelDescriptorBase::default(),
            geometry_descriptors: std::ptr::null_mut(),
            motion_start_border_mode: 0,
            motion_end_border_mode: 0,
            motion_start_time: 0.0,
            motion_end_time: 1.0,
            motion_keyframe_count: 1,
        }
    }
}

impl Default for InstanceAccelDescriptor {
    fn default() -> Self {
        Self {
            base: AccelDescriptorBase::default(),
            instance_descriptor_buffer: std::ptr::null_mut(),
            instance_descriptor_buffer_offset: 0,
            instance_descriptor_stride: 0,
            instance_count: 0,
            instanced_acceleration_structures: std::ptr::null_mut(),
            instance_descriptor_type: MTL_INSTANCE_DESCRIPTOR_TYPE_DEFAULT,
            motion_transform_buffer: std::ptr::null_mut(),
            motion_transform_buffer_offset: 0,
            motion_transform_count: 0,
        }
    }
}

impl Default for GeometryDescriptorBase {
    fn default() -> Self {
        Self {
            intersection_function_table_offset: 0,
            opaque: false,
            allow_duplicate_intersection_function_invocation: true,
            primitive_data_buffer: std::ptr::null_mut(),
            primitive_data_buffer_offset: 0,
            primitive_data_stride: 0,
            primitive_data_element_size: 0,
            label: std::ptr::null_mut(),
        }
    }
}

impl GeometryDescriptorBase {
    fn release_fields(&mut self) {
        objc::arc::release(std::mem::replace(
            &mut self.primitive_data_buffer,
            std::ptr::null_mut(),
        ));
        objc::arc::release(std::mem::replace(&mut self.label, std::ptr::null_mut()));
    }
}

impl Default for TriangleGeometryDescriptor {
    fn default() -> Self {
        Self {
            base: GeometryDescriptorBase::default(),
            vertex_buffer: std::ptr::null_mut(),
            vertex_buffer_offset: 0,
            vertex_stride: 0,
            index_buffer: std::ptr::null_mut(),
            index_buffer_offset: 0,
            index_type: MTL_INDEX_TYPE_UINT32,
            triangle_count: 0,
            vertex_format: MTL_ATTRIBUTE_FORMAT_FLOAT3,
            transformation_matrix_buffer: std::ptr::null_mut(),
            transformation_matrix_buffer_offset: 0,
        }
    }
}

impl Default for BoundingBoxGeometryDescriptor {
    fn default() -> Self {
        Self {
            base: GeometryDescriptorBase::default(),
            bounding_box_buffer: std::ptr::null_mut(),
            bounding_box_buffer_offset: 0,
            bounding_box_stride: 24,
            bounding_box_count: 0,
        }
    }
}

impl Default for MotionKeyframeData {
    fn default() -> Self {
        Self {
            buffer: std::ptr::null_mut(),
            offset: 0,
        }
    }
}

impl Default for CurveGeometryDescriptor {
    fn default() -> Self {
        Self {
            base: GeometryDescriptorBase::default(),
            control_point_buffer: std::ptr::null_mut(),
            control_point_buffer_offset: 0,
            control_point_count: 0,
            control_point_stride: 0,
            control_point_format: MTL_ATTRIBUTE_FORMAT_FLOAT3,
            radius_buffer: std::ptr::null_mut(),
            radius_buffer_offset: 0,
            radius_stride: 0,
            radius_format: 28,
            index_buffer: std::ptr::null_mut(),
            index_buffer_offset: 0,
            index_type: MTL_INDEX_TYPE_UINT32,
            segment_count: 0,
            segment_control_point_count: 4,
            curve_type: 0,
            curve_basis: 0,
            curve_end_caps: 0,
        }
    }
}

impl Default for MotionTriangleGeometryDescriptor {
    fn default() -> Self {
        Self {
            base: GeometryDescriptorBase::default(),
            vertex_buffers: std::ptr::null_mut(),
            vertex_stride: 0,
            index_buffer: std::ptr::null_mut(),
            index_buffer_offset: 0,
            index_type: MTL_INDEX_TYPE_UINT32,
            triangle_count: 0,
            vertex_format: MTL_ATTRIBUTE_FORMAT_FLOAT3,
            transformation_matrix_buffer: std::ptr::null_mut(),
            transformation_matrix_buffer_offset: 0,
        }
    }
}

impl Default for MotionBoundingBoxGeometryDescriptor {
    fn default() -> Self {
        Self {
            base: GeometryDescriptorBase::default(),
            bounding_box_buffers: std::ptr::null_mut(),
            bounding_box_stride: 24,
            bounding_box_count: 0,
        }
    }
}

impl Default for MotionCurveGeometryDescriptor {
    fn default() -> Self {
        Self {
            base: GeometryDescriptorBase::default(),
            control_point_buffers: std::ptr::null_mut(),
            control_point_count: 0,
            control_point_stride: 0,
            control_point_format: MTL_ATTRIBUTE_FORMAT_FLOAT3,
            radius_buffers: std::ptr::null_mut(),
            radius_stride: 0,
            radius_format: 28,
            index_buffer: std::ptr::null_mut(),
            index_buffer_offset: 0,
            index_type: MTL_INDEX_TYPE_UINT32,
            segment_count: 0,
            segment_control_point_count: 4,
            curve_type: 0,
            curve_basis: 0,
            curve_end_caps: 0,
        }
    }
}

// Generic descriptor factory & init helpers.
unsafe extern "C" fn desc_init<T: Default>(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: freshly allocated instance of class registered for `T`.
    unsafe { object::init(receiver, T::default()) };
    receiver
}

unsafe extern "C" fn desc_factory<T: Default>(class: Id, _sel: Sel) -> Id {
    // SAFETY: `class` is a valid ObjC class pointer registered for `T`.
    let cls = unsafe { objc::class::from_ptr(class.cast()) }.expect("registered descriptor class");
    let name = unsafe { std::ffi::CStr::from_ptr(cls.name()) };
    let obj = object::make(name, T::default());
    objc::arc::autorelease(obj)
}

fn replace_retained(slot: &mut Id, value: Id) {
    objc::arc::release(std::mem::replace(slot, objc::arc::retain(value)));
}

// --- MTLAccelerationStructureDescriptor ---

unsafe extern "C" fn accel_desc_dealloc(receiver: Id, _sel: Sel) {
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn accel_desc_usage(receiver: Id, _sel: Sel) -> u64 {
    // SAFETY: `MTLAccelerationStructureDescriptor` or subclass with prefix.
    unsafe { object::body_ref::<AccelDescriptorBase>(receiver) }.usage
}

unsafe extern "C" fn accel_desc_set_usage(receiver: Id, _sel: Sel, value: u64) {
    // SAFETY: `MTLAccelerationStructureDescriptor` or subclass with prefix.
    unsafe { object::body::<AccelDescriptorBase>(receiver) }.usage = value;
}

// --- MTLPrimitiveAccelerationStructureDescriptor ---

unsafe extern "C" fn prim_desc_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: `MTLPrimitiveAccelerationStructureDescriptor`.
    let desc = unsafe { object::body::<PrimitiveAccelDescriptor>(receiver) };
    objc::arc::release(std::mem::replace(
        &mut desc.geometry_descriptors,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn prim_desc_geometries(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<PrimitiveAccelDescriptor>(receiver) }.geometry_descriptors
}

unsafe extern "C" fn prim_desc_set_geometries(receiver: Id, _sel: Sel, value: Id) {
    let desc = unsafe { object::body::<PrimitiveAccelDescriptor>(receiver) };
    replace_retained(&mut desc.geometry_descriptors, value);
}

unsafe extern "C" fn prim_desc_u32(receiver: Id, sel: Sel) -> u32 {
    let desc = unsafe { object::body_ref::<PrimitiveAccelDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"motionStartBorderMode" => desc.motion_start_border_mode,
        _ => desc.motion_end_border_mode,
    }
}

unsafe extern "C" fn prim_desc_set_u32(receiver: Id, sel: Sel, value: u32) {
    let desc = unsafe { object::body::<PrimitiveAccelDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setMotionStartBorderMode:" => desc.motion_start_border_mode = value,
        _ => desc.motion_end_border_mode = value,
    }
}

unsafe extern "C" fn prim_desc_f32(receiver: Id, sel: Sel) -> f32 {
    let desc = unsafe { object::body_ref::<PrimitiveAccelDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"motionStartTime" => desc.motion_start_time,
        _ => desc.motion_end_time,
    }
}

unsafe extern "C" fn prim_desc_set_f32(receiver: Id, sel: Sel, value: f32) {
    let desc = unsafe { object::body::<PrimitiveAccelDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setMotionStartTime:" => desc.motion_start_time = value,
        _ => desc.motion_end_time = value,
    }
}

unsafe extern "C" fn prim_desc_keyframe_count(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<PrimitiveAccelDescriptor>(receiver) }.motion_keyframe_count
}

unsafe extern "C" fn prim_desc_set_keyframe_count(receiver: Id, _sel: Sel, value: u64) {
    unsafe { object::body::<PrimitiveAccelDescriptor>(receiver) }.motion_keyframe_count = value;
}

// --- MTLInstanceAccelerationStructureDescriptor ---

unsafe extern "C" fn inst_desc_dealloc(receiver: Id, _sel: Sel) {
    let desc = unsafe { object::body::<InstanceAccelDescriptor>(receiver) };
    objc::arc::release(std::mem::replace(
        &mut desc.instance_descriptor_buffer,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(
        &mut desc.instanced_acceleration_structures,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(
        &mut desc.motion_transform_buffer,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn inst_desc_object(receiver: Id, sel: Sel) -> Id {
    let desc = unsafe { object::body_ref::<InstanceAccelDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"instanceDescriptorBuffer" => desc.instance_descriptor_buffer,
        b"instancedAccelerationStructures" => desc.instanced_acceleration_structures,
        _ => desc.motion_transform_buffer,
    }
}

unsafe extern "C" fn inst_desc_set_object(receiver: Id, sel: Sel, value: Id) {
    let desc = unsafe { object::body::<InstanceAccelDescriptor>(receiver) };
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setInstanceDescriptorBuffer:" => &mut desc.instance_descriptor_buffer,
        b"setInstancedAccelerationStructures:" => &mut desc.instanced_acceleration_structures,
        _ => &mut desc.motion_transform_buffer,
    };
    replace_retained(slot, value);
}

unsafe extern "C" fn inst_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let desc = unsafe { object::body_ref::<InstanceAccelDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"instanceDescriptorBufferOffset" => desc.instance_descriptor_buffer_offset,
        b"instanceDescriptorStride" => desc.instance_descriptor_stride,
        b"instanceCount" => desc.instance_count,
        b"instanceDescriptorType" => desc.instance_descriptor_type,
        b"motionTransformBufferOffset" => desc.motion_transform_buffer_offset,
        _ => desc.motion_transform_count,
    }
}

unsafe extern "C" fn inst_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let desc = unsafe { object::body::<InstanceAccelDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setInstanceDescriptorBufferOffset:" => desc.instance_descriptor_buffer_offset = value,
        b"setInstanceDescriptorStride:" => desc.instance_descriptor_stride = value,
        b"setInstanceCount:" => desc.instance_count = value,
        b"setInstanceDescriptorType:" => desc.instance_descriptor_type = value,
        b"setMotionTransformBufferOffset:" => desc.motion_transform_buffer_offset = value,
        _ => desc.motion_transform_count = value,
    }
}

// --- MTLAccelerationStructureGeometryDescriptor ---

unsafe extern "C" fn geom_desc_dealloc(receiver: Id, _sel: Sel) {
    unsafe { object::body::<GeometryDescriptorBase>(receiver) }.release_fields();
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn geom_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let base = unsafe { object::body_ref::<GeometryDescriptorBase>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"intersectionFunctionTableOffset" => base.intersection_function_table_offset,
        b"primitiveDataBufferOffset" => base.primitive_data_buffer_offset,
        b"primitiveDataStride" => base.primitive_data_stride,
        _ => base.primitive_data_element_size,
    }
}

unsafe extern "C" fn geom_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let base = unsafe { object::body::<GeometryDescriptorBase>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setIntersectionFunctionTableOffset:" => base.intersection_function_table_offset = value,
        b"setPrimitiveDataBufferOffset:" => base.primitive_data_buffer_offset = value,
        b"setPrimitiveDataStride:" => base.primitive_data_stride = value,
        _ => base.primitive_data_element_size = value,
    }
}

unsafe extern "C" fn geom_desc_bool(receiver: Id, sel: Sel) -> bool {
    let base = unsafe { object::body_ref::<GeometryDescriptorBase>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"opaque" => base.opaque,
        _ => base.allow_duplicate_intersection_function_invocation,
    }
}

unsafe extern "C" fn geom_desc_set_bool(receiver: Id, sel: Sel, value: bool) {
    let base = unsafe { object::body::<GeometryDescriptorBase>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setOpaque:" => base.opaque = value,
        _ => base.allow_duplicate_intersection_function_invocation = value,
    }
}

unsafe extern "C" fn geom_desc_object(receiver: Id, sel: Sel) -> Id {
    let base = unsafe { object::body_ref::<GeometryDescriptorBase>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"primitiveDataBuffer" => base.primitive_data_buffer,
        _ => base.label,
    }
}

unsafe extern "C" fn geom_desc_set_object(receiver: Id, sel: Sel, value: Id) {
    let base = unsafe { object::body::<GeometryDescriptorBase>(receiver) };
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setPrimitiveDataBuffer:" => &mut base.primitive_data_buffer,
        _ => &mut base.label,
    };
    replace_retained(slot, value);
}

// --- MTLAccelerationStructureTriangleGeometryDescriptor ---

unsafe extern "C" fn tri_desc_dealloc(receiver: Id, _sel: Sel) {
    let desc = unsafe { object::body::<TriangleGeometryDescriptor>(receiver) };
    desc.base.release_fields();
    objc::arc::release(std::mem::replace(&mut desc.vertex_buffer, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(&mut desc.index_buffer, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(
        &mut desc.transformation_matrix_buffer,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn tri_desc_object(receiver: Id, sel: Sel) -> Id {
    let desc = unsafe { object::body_ref::<TriangleGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"vertexBuffer" => desc.vertex_buffer,
        b"indexBuffer" => desc.index_buffer,
        _ => desc.transformation_matrix_buffer,
    }
}

unsafe extern "C" fn tri_desc_set_object(receiver: Id, sel: Sel, value: Id) {
    let desc = unsafe { object::body::<TriangleGeometryDescriptor>(receiver) };
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setVertexBuffer:" => &mut desc.vertex_buffer,
        b"setIndexBuffer:" => &mut desc.index_buffer,
        _ => &mut desc.transformation_matrix_buffer,
    };
    replace_retained(slot, value);
}

unsafe extern "C" fn tri_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let desc = unsafe { object::body_ref::<TriangleGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"vertexBufferOffset" => desc.vertex_buffer_offset,
        b"vertexStride" => desc.vertex_stride,
        b"indexBufferOffset" => desc.index_buffer_offset,
        b"indexType" => desc.index_type,
        b"triangleCount" => desc.triangle_count,
        b"vertexFormat" => desc.vertex_format,
        _ => desc.transformation_matrix_buffer_offset,
    }
}

unsafe extern "C" fn tri_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let desc = unsafe { object::body::<TriangleGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setVertexBufferOffset:" => desc.vertex_buffer_offset = value,
        b"setVertexStride:" => desc.vertex_stride = value,
        b"setIndexBufferOffset:" => desc.index_buffer_offset = value,
        b"setIndexType:" => desc.index_type = value,
        b"setTriangleCount:" => desc.triangle_count = value,
        b"setVertexFormat:" => desc.vertex_format = value,
        _ => desc.transformation_matrix_buffer_offset = value,
    }
}

// --- MTLAccelerationStructureBoundingBoxGeometryDescriptor ---

unsafe extern "C" fn aabb_desc_dealloc(receiver: Id, _sel: Sel) {
    let desc = unsafe { object::body::<BoundingBoxGeometryDescriptor>(receiver) };
    desc.base.release_fields();
    objc::arc::release(std::mem::replace(
        &mut desc.bounding_box_buffer,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn aabb_desc_buffer(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<BoundingBoxGeometryDescriptor>(receiver) }.bounding_box_buffer
}

unsafe extern "C" fn aabb_desc_set_buffer(receiver: Id, _sel: Sel, value: Id) {
    let desc = unsafe { object::body::<BoundingBoxGeometryDescriptor>(receiver) };
    replace_retained(&mut desc.bounding_box_buffer, value);
}

unsafe extern "C" fn aabb_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let desc = unsafe { object::body_ref::<BoundingBoxGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"boundingBoxBufferOffset" => desc.bounding_box_buffer_offset,
        b"boundingBoxStride" => desc.bounding_box_stride,
        _ => desc.bounding_box_count,
    }
}

unsafe extern "C" fn aabb_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let desc = unsafe { object::body::<BoundingBoxGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setBoundingBoxBufferOffset:" => desc.bounding_box_buffer_offset = value,
        b"setBoundingBoxStride:" => desc.bounding_box_stride = value,
        _ => desc.bounding_box_count = value,
    }
}

// --- MTLMotionKeyframeData ---

unsafe extern "C" fn keyframe_dealloc(receiver: Id, _sel: Sel) {
    let data = unsafe { object::body::<MotionKeyframeData>(receiver) };
    objc::arc::release(std::mem::replace(&mut data.buffer, std::ptr::null_mut()));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn keyframe_buffer(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<MotionKeyframeData>(receiver) }.buffer
}

unsafe extern "C" fn keyframe_set_buffer(receiver: Id, _sel: Sel, value: Id) {
    let data = unsafe { object::body::<MotionKeyframeData>(receiver) };
    replace_retained(&mut data.buffer, value);
}

unsafe extern "C" fn keyframe_offset(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<MotionKeyframeData>(receiver) }.offset
}

unsafe extern "C" fn keyframe_set_offset(receiver: Id, _sel: Sel, value: u64) {
    unsafe { object::body::<MotionKeyframeData>(receiver) }.offset = value;
}

// --- Stub geometry descriptor classes (Curve & Motion) ---

unsafe extern "C" fn curve_desc_dealloc(receiver: Id, _sel: Sel) {
    let desc = unsafe { object::body::<CurveGeometryDescriptor>(receiver) };
    desc.base.release_fields();
    objc::arc::release(std::mem::replace(
        &mut desc.control_point_buffer,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(&mut desc.radius_buffer, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(&mut desc.index_buffer, std::ptr::null_mut()));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn curve_desc_object(receiver: Id, sel: Sel) -> Id {
    let desc = unsafe { object::body_ref::<CurveGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"controlPointBuffer" => desc.control_point_buffer,
        b"radiusBuffer" => desc.radius_buffer,
        _ => desc.index_buffer,
    }
}

unsafe extern "C" fn curve_desc_set_object(receiver: Id, sel: Sel, value: Id) {
    let desc = unsafe { object::body::<CurveGeometryDescriptor>(receiver) };
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setControlPointBuffer:" => &mut desc.control_point_buffer,
        b"setRadiusBuffer:" => &mut desc.radius_buffer,
        _ => &mut desc.index_buffer,
    };
    replace_retained(slot, value);
}

unsafe extern "C" fn curve_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let desc = unsafe { object::body_ref::<CurveGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"controlPointBufferOffset" => desc.control_point_buffer_offset,
        b"controlPointCount" => desc.control_point_count,
        b"controlPointStride" => desc.control_point_stride,
        b"controlPointFormat" => desc.control_point_format,
        b"radiusBufferOffset" => desc.radius_buffer_offset,
        b"radiusStride" => desc.radius_stride,
        b"radiusFormat" => desc.radius_format,
        b"indexBufferOffset" => desc.index_buffer_offset,
        b"indexType" => desc.index_type,
        b"segmentCount" => desc.segment_count,
        b"segmentControlPointCount" => desc.segment_control_point_count,
        b"curveType" => desc.curve_type,
        b"curveBasis" => desc.curve_basis,
        _ => desc.curve_end_caps,
    }
}

unsafe extern "C" fn curve_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let desc = unsafe { object::body::<CurveGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setControlPointBufferOffset:" => desc.control_point_buffer_offset = value,
        b"setControlPointCount:" => desc.control_point_count = value,
        b"setControlPointStride:" => desc.control_point_stride = value,
        b"setControlPointFormat:" => desc.control_point_format = value,
        b"setRadiusBufferOffset:" => desc.radius_buffer_offset = value,
        b"setRadiusStride:" => desc.radius_stride = value,
        b"setRadiusFormat:" => desc.radius_format = value,
        b"setIndexBufferOffset:" => desc.index_buffer_offset = value,
        b"setIndexType:" => desc.index_type = value,
        b"setSegmentCount:" => desc.segment_count = value,
        b"setSegmentControlPointCount:" => desc.segment_control_point_count = value,
        b"setCurveType:" => desc.curve_type = value,
        b"setCurveBasis:" => desc.curve_basis = value,
        _ => desc.curve_end_caps = value,
    }
}

unsafe extern "C" fn motion_tri_desc_dealloc(receiver: Id, _sel: Sel) {
    let desc = unsafe { object::body::<MotionTriangleGeometryDescriptor>(receiver) };
    desc.base.release_fields();
    objc::arc::release(std::mem::replace(&mut desc.vertex_buffers, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(&mut desc.index_buffer, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(
        &mut desc.transformation_matrix_buffer,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn motion_tri_desc_object(receiver: Id, sel: Sel) -> Id {
    let desc = unsafe { object::body_ref::<MotionTriangleGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"vertexBuffers" => desc.vertex_buffers,
        b"indexBuffer" => desc.index_buffer,
        _ => desc.transformation_matrix_buffer,
    }
}

unsafe extern "C" fn motion_tri_desc_set_object(receiver: Id, sel: Sel, value: Id) {
    let desc = unsafe { object::body::<MotionTriangleGeometryDescriptor>(receiver) };
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setVertexBuffers:" => &mut desc.vertex_buffers,
        b"setIndexBuffer:" => &mut desc.index_buffer,
        _ => &mut desc.transformation_matrix_buffer,
    };
    replace_retained(slot, value);
}

unsafe extern "C" fn motion_tri_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let desc = unsafe { object::body_ref::<MotionTriangleGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"vertexStride" => desc.vertex_stride,
        b"indexBufferOffset" => desc.index_buffer_offset,
        b"indexType" => desc.index_type,
        b"triangleCount" => desc.triangle_count,
        b"vertexFormat" => desc.vertex_format,
        _ => desc.transformation_matrix_buffer_offset,
    }
}

unsafe extern "C" fn motion_tri_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let desc = unsafe { object::body::<MotionTriangleGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setVertexStride:" => desc.vertex_stride = value,
        b"setIndexBufferOffset:" => desc.index_buffer_offset = value,
        b"setIndexType:" => desc.index_type = value,
        b"setTriangleCount:" => desc.triangle_count = value,
        b"setVertexFormat:" => desc.vertex_format = value,
        _ => desc.transformation_matrix_buffer_offset = value,
    }
}

unsafe extern "C" fn motion_aabb_desc_dealloc(receiver: Id, _sel: Sel) {
    let desc = unsafe { object::body::<MotionBoundingBoxGeometryDescriptor>(receiver) };
    desc.base.release_fields();
    objc::arc::release(std::mem::replace(
        &mut desc.bounding_box_buffers,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn motion_aabb_desc_buffers(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<MotionBoundingBoxGeometryDescriptor>(receiver) }.bounding_box_buffers
}

unsafe extern "C" fn motion_aabb_desc_set_buffers(receiver: Id, _sel: Sel, value: Id) {
    let desc = unsafe { object::body::<MotionBoundingBoxGeometryDescriptor>(receiver) };
    replace_retained(&mut desc.bounding_box_buffers, value);
}

unsafe extern "C" fn motion_aabb_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let desc = unsafe { object::body_ref::<MotionBoundingBoxGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"boundingBoxStride" => desc.bounding_box_stride,
        _ => desc.bounding_box_count,
    }
}

unsafe extern "C" fn motion_aabb_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let desc = unsafe { object::body::<MotionBoundingBoxGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setBoundingBoxStride:" => desc.bounding_box_stride = value,
        _ => desc.bounding_box_count = value,
    }
}

unsafe extern "C" fn motion_curve_desc_dealloc(receiver: Id, _sel: Sel) {
    let desc = unsafe { object::body::<MotionCurveGeometryDescriptor>(receiver) };
    desc.base.release_fields();
    objc::arc::release(std::mem::replace(
        &mut desc.control_point_buffers,
        std::ptr::null_mut(),
    ));
    objc::arc::release(std::mem::replace(&mut desc.radius_buffers, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(&mut desc.index_buffer, std::ptr::null_mut()));
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn motion_curve_desc_object(receiver: Id, sel: Sel) -> Id {
    let desc = unsafe { object::body_ref::<MotionCurveGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"controlPointBuffers" => desc.control_point_buffers,
        b"radiusBuffers" => desc.radius_buffers,
        _ => desc.index_buffer,
    }
}

unsafe extern "C" fn motion_curve_desc_set_object(receiver: Id, sel: Sel, value: Id) {
    let desc = unsafe { object::body::<MotionCurveGeometryDescriptor>(receiver) };
    let slot = match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setControlPointBuffers:" => &mut desc.control_point_buffers,
        b"setRadiusBuffers:" => &mut desc.radius_buffers,
        _ => &mut desc.index_buffer,
    };
    replace_retained(slot, value);
}

unsafe extern "C" fn motion_curve_desc_u64(receiver: Id, sel: Sel) -> u64 {
    let desc = unsafe { object::body_ref::<MotionCurveGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"controlPointCount" => desc.control_point_count,
        b"controlPointStride" => desc.control_point_stride,
        b"controlPointFormat" => desc.control_point_format,
        b"radiusStride" => desc.radius_stride,
        b"radiusFormat" => desc.radius_format,
        b"indexBufferOffset" => desc.index_buffer_offset,
        b"indexType" => desc.index_type,
        b"segmentCount" => desc.segment_count,
        b"segmentControlPointCount" => desc.segment_control_point_count,
        b"curveType" => desc.curve_type,
        b"curveBasis" => desc.curve_basis,
        _ => desc.curve_end_caps,
    }
}

unsafe extern "C" fn motion_curve_desc_set_u64(receiver: Id, sel: Sel, value: u64) {
    let desc = unsafe { object::body::<MotionCurveGeometryDescriptor>(receiver) };
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setControlPointCount:" => desc.control_point_count = value,
        b"setControlPointStride:" => desc.control_point_stride = value,
        b"setControlPointFormat:" => desc.control_point_format = value,
        b"setRadiusStride:" => desc.radius_stride = value,
        b"setRadiusFormat:" => desc.radius_format = value,
        b"setIndexBufferOffset:" => desc.index_buffer_offset = value,
        b"setIndexType:" => desc.index_type = value,
        b"setSegmentCount:" => desc.segment_count = value,
        b"setSegmentControlPointCount:" => desc.segment_control_point_count = value,
        b"setCurveType:" => desc.curve_type = value,
        b"setCurveBasis:" => desc.curve_basis = value,
        _ => desc.curve_end_caps = value,
    }
}

// ---------------------------------------------------------------------------
// RosemaryMTLAccelerationStructure
// ---------------------------------------------------------------------------

/// 1-instance identity TLAS wrapping a BLAS so direct BLAS ray queries (such as
/// Cycles `scene_intersect_local`) remain 100% Vulkan-spec compliant.
pub(crate) struct WrapperTlas {
    pub handle: vk::AccelerationStructureKHR,
    pub storage: GpuBuffer,
    pub device_address: u64,
}

pub(crate) struct AccelState {
    pub handle: vk::AccelerationStructureKHR,
    pub kind: Option<vk::AccelerationStructureTypeKHR>,
    pub device_address: u64,
    pub is_empty: bool,
    pub wrapper_tlas: Option<WrapperTlas>,
}

pub(crate) struct AccelerationStructure {
    pub gpu: &'static Gpu,
    pub device: Id,
    pub size: u64,
    pub storage: GpuBuffer,
    pub state: Mutex<AccelState>,
    pub label: Mutex<Id>,
}

impl AccelerationStructure {
    /// Ensure a `VkAccelerationStructureKHR` of `kind` exists over `self.storage`.
    /// Any replaced primary handle or invalidated `wrapper_tlas` is pushed onto
    /// `retired_handles` / `retired_buffers` so the caller destroys them only
    /// after GPU completion.
    pub(crate) fn ensure_handle(
        &self,
        kind: vk::AccelerationStructureTypeKHR,
        retired_handles: &mut Vec<vk::AccelerationStructureKHR>,
        retired_buffers: &mut Vec<GpuBuffer>,
    ) -> Result<(vk::AccelerationStructureKHR, u64), String> {
        let rt = self
            .gpu
            .raytracing
            .as_ref()
            .ok_or_else(|| "Vulkan ray tracing is unavailable on this device".to_string())?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(wrapper) = state.wrapper_tlas.take() {
            retired_handles.push(wrapper.handle);
            retired_buffers.push(wrapper.storage);
        }
        state.is_empty = false;
        if state.handle != vk::AccelerationStructureKHR::null() && state.kind == Some(kind) {
            return Ok((state.handle, state.device_address));
        }
        if state.handle != vk::AccelerationStructureKHR::null() {
            retired_handles.push(std::mem::replace(
                &mut state.handle,
                vk::AccelerationStructureKHR::null(),
            ));
            state.device_address = 0;
            state.kind = None;
        }
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(self.storage.buffer)
            .offset(0)
            .size(self.storage.length)
            .ty(kind);
        // SAFETY: `self.storage` was created with `ACCELERATION_STRUCTURE_STORAGE_KHR`
        // and 256-byte offset alignment, and `offset = 0`.
        let handle = unsafe { rt.accel.create_acceleration_structure(&info, None) }
            .map_err(|e| format!("vkCreateAccelerationStructureKHR failed: {e:?}"))?;
        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        // SAFETY: `handle` was just created on this live device.
        let address = unsafe { rt.accel.get_acceleration_structure_device_address(&addr_info) };
        state.handle = handle;
        state.kind = Some(kind);
        state.device_address = address;
        Ok((handle, address))
    }

    /// Mark this acceleration structure as an empty/null BLAS (0 primitives),
    /// invalidating any cached `wrapper_tlas`.
    pub(crate) fn mark_empty(
        &self,
        kind: vk::AccelerationStructureTypeKHR,
        retired_handles: &mut Vec<vk::AccelerationStructureKHR>,
        retired_buffers: &mut Vec<GpuBuffer>,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(wrapper) = state.wrapper_tlas.take() {
            retired_handles.push(wrapper.handle);
            retired_buffers.push(wrapper.storage);
        }
        state.kind = Some(kind);
        state.is_empty = true;
    }

    /// Real BLAS device address for referencing from TLAS instance descriptors
    /// (`0` for empty/null BLAS or unbuilt structures).
    pub(crate) fn real_device_address(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.is_empty || state.handle == vk::AccelerationStructureKHR::null() {
            0
        } else {
            state.device_address
        }
    }

    /// `-[MTLAccelerationStructure gpuResourceID]`:
    /// - TLAS: returns its own `vkGetAccelerationStructureDeviceAddressKHR`.
    /// - BLAS: lazily builds and caches a 1-instance identity `wrapper_tlas`
    ///   pointing to the real BLAS device address, returning the wrapper's
    ///   device address.
    /// - Empty / unbuilt: returns `0`.
    pub(crate) fn gpu_resource_id(&self) -> u64 {
        let blas_addr = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.is_empty || state.handle == vk::AccelerationStructureKHR::null() {
                return 0;
            }
            match state.kind {
                Some(vk::AccelerationStructureTypeKHR::TOP_LEVEL) => return state.device_address,
                Some(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL) => {
                    if let Some(wrapper) = &state.wrapper_tlas {
                        return wrapper.device_address;
                    }
                    state.device_address
                }
                _ => return 0,
            }
        };
        if blas_addr == 0 {
            return 0;
        }
        // Flush any pending recorder commits so the BLAS build precedes our
        // one-shot wrapper TLAS build on the Vulkan queue.
        self.gpu.recorder.wait_for_commits();
        let wrapper = match build_wrapper_tlas(self.gpu, blas_addr) {
            Ok(wrapper) => wrapper,
            Err(reason) => {
                gpu::trace(format!("wrapper TLAS build failed: {reason}"));
                return 0;
            }
        };
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.is_empty
            && state.kind == Some(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            && state.device_address == blas_addr
            && state.wrapper_tlas.is_none()
        {
            let addr = wrapper.device_address;
            state.wrapper_tlas = Some(wrapper);
            return addr;
        }
        let existing = state.wrapper_tlas.as_ref().map_or(0, |w| w.device_address);
        drop(state);
        destroy_wrapper_tlas(self.gpu, wrapper);
        existing
    }

    #[cfg(test)]
    pub(crate) fn has_wrapper_tlas(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wrapper_tlas
            .is_some()
    }
}

fn destroy_wrapper_tlas(gpu: &Gpu, wrapper: WrapperTlas) {
    if let Some(rt) = &gpu.raytracing {
        // SAFETY: wrapper is no longer referenced by any submission.
        unsafe { rt.accel.destroy_acceleration_structure(wrapper.handle, None) };
    }
    gpu.destroy_buffer(wrapper.storage);
}

/// Build a tiny 1-instance identity TLAS pointing at `blas_device_address`.
fn build_wrapper_tlas(gpu: &'static Gpu, blas_device_address: u64) -> Result<WrapperTlas, String> {
    let rt = gpu
        .raytracing
        .as_ref()
        .ok_or_else(|| "Vulkan ray tracing is unavailable".to_string())?;
    let instance_data = vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR {
            matrix: [
                1.0, 0.0, 0.0, 0.0, // row 0
                0.0, 1.0, 0.0, 0.0, // row 1
                0.0, 0.0, 1.0, 0.0, // row 2
            ],
        },
        instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xFF),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
            device_handle: blas_device_address,
        },
    };
    let inst_bytes = size_of::<vk::AccelerationStructureInstanceKHR>() as u64;
    let instance_buf = gpu.create_staging_buffer(inst_bytes.max(64))?;
    // SAFETY: `instance_buf` is host-visible and at least 64 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&instance_data as *const vk::AccelerationStructureInstanceKHR).cast::<u8>(),
            instance_buf.contents,
            inst_bytes as usize,
        );
    }
    let inst_bda = gpu.buffer_device_address(instance_buf.buffer);

    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: inst_bda,
                }),
        });
    let geometries = [geometry];
    let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    // SAFETY: valid build info on this live device.
    unsafe {
        rt.accel.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build_info,
            &[1],
            &mut sizes,
        );
    }
    let storage = gpu.create_accel_storage_buffer(sizes.acceleration_structure_size.max(256))?;
    let create_info = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(storage.buffer)
        .offset(0)
        .size(storage.length)
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
    // SAFETY: `storage` is 256B-aligned with `ACCELERATION_STRUCTURE_STORAGE_KHR`.
    let handle = match unsafe { rt.accel.create_acceleration_structure(&create_info, None) } {
        Ok(handle) => handle,
        Err(e) => {
            gpu.destroy_buffer(storage);
            gpu.destroy_buffer(instance_buf);
            return Err(format!("vkCreateAccelerationStructureKHR (wrapper TLAS) failed: {e:?}"));
        }
    };
    let scratch_size = pad_scratch_size(
        sizes.build_scratch_size.max(256),
        rt.min_as_scratch_offset_alignment,
    );
    let scratch = match gpu.create_private_buffer(scratch_size, gpu::Fill::Overwritten) {
        Ok(buf) => buf,
        Err(e) => {
            unsafe { rt.accel.destroy_acceleration_structure(handle, None) };
            gpu.destroy_buffer(storage);
            gpu.destroy_buffer(instance_buf);
            return Err(e);
        }
    };
    let scratch_bda = align_scratch_address(
        gpu.buffer_device_address(scratch.buffer),
        rt.min_as_scratch_offset_alignment,
    );

    struct TempBuffers {
        gpu: &'static Gpu,
        instance_buf: Option<GpuBuffer>,
        scratch: Option<GpuBuffer>,
    }
    impl Drop for TempBuffers {
        fn drop(&mut self) {
            if let Some(buf) = self.instance_buf.take() {
                self.gpu.destroy_buffer(buf);
            }
            if let Some(buf) = self.scratch.take() {
                self.gpu.destroy_buffer(buf);
            }
        }
    }
    let temps = TempBuffers {
        gpu,
        instance_buf: Some(instance_buf),
        scratch: Some(scratch),
    };

    let build_res = gpu.one_shot_owned(temps, |device, cb, _| {
        // Ensure prior BLAS builds on the queue are visible to this TLAS build.
        let pre_barrier = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR | vk::AccessFlags::MEMORY_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR
                    | vk::AccessFlags::SHADER_READ,
            );
        // SAFETY: recording into `cb`.
        unsafe {
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                    | vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::DependencyFlags::empty(),
                &[pre_barrier],
                &[],
                &[],
            );
        }
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: inst_bda,
                    }),
            });
        let geoms = [geom];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(handle)
            .geometries(&geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        let range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1);
        let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [std::slice::from_ref(&range)];
        // SAFETY: `handle`, `instance_buf`, and `scratch` stay alive until fence completion.
        unsafe {
            rt.accel
                .cmd_build_acceleration_structures(cb, &[info], &ranges);
        }
        let post_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_access_mask(
                vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::SHADER_READ,
            );
        // SAFETY: recording into `cb`.
        unsafe {
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::DependencyFlags::empty(),
                &[post_barrier],
                &[],
                &[],
            );
        }
    });
    if let Err(reason) = build_res {
        unsafe { rt.accel.destroy_acceleration_structure(handle, None) };
        gpu.destroy_buffer(storage);
        return Err(reason);
    }
    let addr_info =
        vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
    // SAFETY: `handle` is live on this device.
    let device_address = unsafe { rt.accel.get_acceleration_structure_device_address(&addr_info) };
    Ok(WrapperTlas {
        handle,
        storage,
        device_address,
    })
}

unsafe extern "C" fn accel_size(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<AccelerationStructure>(receiver) }.size
}

unsafe extern "C" fn accel_allocated_size(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<AccelerationStructure>(receiver) }
        .storage
        .length
}

unsafe extern "C" fn accel_device(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<AccelerationStructure>(receiver) }.device
}

unsafe extern "C" fn accel_gpu_resource_id(receiver: Id, _sel: Sel) -> u64 {
    unsafe { object::body_ref::<AccelerationStructure>(receiver) }.gpu_resource_id()
}

unsafe extern "C" fn accel_storage_mode(_receiver: Id, _sel: Sel) -> u64 {
    MTL_STORAGE_MODE_PRIVATE
}

unsafe extern "C" fn accel_resource_options(_receiver: Id, _sel: Sel) -> u64 {
    MTL_STORAGE_MODE_PRIVATE << crate::constants::MTL_RESOURCE_STORAGE_MODE_SHIFT
}

unsafe extern "C" fn accel_label(receiver: Id, _sel: Sel) -> Id {
    *unsafe { object::body_ref::<AccelerationStructure>(receiver) }
        .label
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

unsafe extern "C" fn accel_set_label(receiver: Id, _sel: Sel, value: Id) {
    let mut slot = unsafe { object::body_ref::<AccelerationStructure>(receiver) }
        .label
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    replace_retained(&mut slot, value);
}

unsafe extern "C" fn accel_dealloc(receiver: Id, _sel: Sel) {
    let accel = unsafe { object::body::<AccelerationStructure>(receiver) };
    let accounted = accel.storage.length as i64;
    let label = {
        let mut slot = accel.label.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut *slot, std::ptr::null_mut())
    };
    objc::arc::release(label);
    if !crate::resource::leaking() {
        let (handle, wrapper) = {
            let mut state = accel.state.lock().unwrap_or_else(|e| e.into_inner());
            (
                std::mem::replace(&mut state.handle, vk::AccelerationStructureKHR::null()),
                state.wrapper_tlas.take(),
            )
        };
        if let Some(wrapper) = wrapper {
            destroy_wrapper_tlas(accel.gpu, wrapper);
        }
        if handle != vk::AccelerationStructureKHR::null()
            && let Some(rt) = &accel.gpu.raytracing
        {
            // SAFETY: last reference to this acceleration structure is gone.
            unsafe { rt.accel.destroy_acceleration_structure(handle, None) };
        }
        let storage = std::mem::replace(&mut accel.storage, GpuBuffer::none());
        if storage.buffer != vk::Buffer::null() {
            accel.gpu.destroy_buffer(storage);
        }
    }
    crate::account(-accounted);
    // SAFETY: body established by `object::make`, dropped once.
    unsafe { std::ptr::drop_in_place(accel as *mut AccelerationStructure) };
    objc::arc::finalize(receiver);
}

// ---------------------------------------------------------------------------
// Descriptor Inspection Helpers (shared by size queries and encoder builds)
// ---------------------------------------------------------------------------

/// Extract the elements of an `NSArray` as a `Vec<Id>`.
pub(crate) fn nsarray_elements(array: Id) -> Vec<Id> {
    if array.is_null() {
        return Vec::new();
    }
    // SAFETY: `array` is a valid CFArray/NSArray.
    let count = unsafe { corefoundation::api::CFArrayGetCount(array as CFTypeRef) }.max(0) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: `i < count`.
        out.push(unsafe {
            corefoundation::api::CFArrayGetValueAtIndex(array as CFTypeRef, i as isize) as Id
        });
    }
    out
}

/// Build Vulkan geometry descriptors and primitive counts from a
/// `MTLPrimitiveAccelerationStructureDescriptor` for size queries or builds.
///
/// When `for_size_query` is true, device addresses may be `0` (null buffers are
/// permitted by `vkGetAccelerationStructureBuildSizesKHR`).
pub(crate) fn collect_primitive_geometries(
    desc: &PrimitiveAccelDescriptor,
    for_size_query: bool,
    mut transform_uploader: Option<&mut dyn FnMut(&[u8]) -> Option<u64>>,
) -> Result<
    (
        Vec<vk::AccelerationStructureGeometryKHR<'static>>,
        Vec<u32>,
        Vec<Id>,
    ),
    String,
> {
    let items = nsarray_elements(desc.geometry_descriptors);
    let mut geometries = Vec::with_capacity(items.len());
    let mut prim_counts = Vec::with_capacity(items.len());
    let mut referenced = Vec::new();

    for geom_id in items {
        if geom_id.is_null() {
            continue;
        }
        if object::is_kind(geom_id, c"MTLAccelerationStructureTriangleGeometryDescriptor") {
            // SAFETY: checked class above.
            let tri = unsafe { object::body_ref::<TriangleGeometryDescriptor>(geom_id) };
            let prim_count = tri.triangle_count.min(u64::from(u32::MAX)) as u32;
            let (vk_format, elem_size) = vertex_format_vk(tri.vertex_format);
            let stride = if tri.vertex_stride != 0 {
                tri.vertex_stride
            } else {
                elem_size
            };
            let (vertex_addr, max_vertex) =
                if !tri.vertex_buffer.is_null() && object::is_kind(tri.vertex_buffer, c"RosemaryMTLBuffer") {
                    referenced.push(tri.vertex_buffer);
                    // SAFETY: checked `RosemaryMTLBuffer`.
                    let buf = unsafe { object::body_ref::<Buffer>(tri.vertex_buffer) };
                    let addr = if for_size_query {
                        0
                    } else {
                        buf.gpu_address().wrapping_add(tri.vertex_buffer_offset)
                    };
                    let avail = buf.inner.length.saturating_sub(tri.vertex_buffer_offset);
                    let vert_count = if avail >= elem_size && stride > 0 {
                        1 + (avail - elem_size) / stride
                    } else {
                        0
                    };
                    (addr, vert_count.saturating_sub(1).min(u64::from(u32::MAX)) as u32)
                } else {
                    (
                        0,
                        tri.triangle_count
                            .saturating_mul(3)
                            .saturating_sub(1)
                            .min(u64::from(u32::MAX)) as u32,
                    )
                };

            let (index_type, index_addr) =
                if !tri.index_buffer.is_null() && object::is_kind(tri.index_buffer, c"RosemaryMTLBuffer") {
                    referenced.push(tri.index_buffer);
                    // SAFETY: checked `RosemaryMTLBuffer`.
                    let buf = unsafe { object::body_ref::<Buffer>(tri.index_buffer) };
                    let ty = match tri.index_type {
                        MTL_INDEX_TYPE_UINT16 => vk::IndexType::UINT16,
                        _ => vk::IndexType::UINT32,
                    };
                    let addr = if for_size_query {
                        0
                    } else {
                        buf.gpu_address().wrapping_add(tri.index_buffer_offset)
                    };
                    (ty, addr)
                } else {
                    (vk::IndexType::NONE_KHR, 0)
                };

            let transform_addr = if !for_size_query
                && !tri.transformation_matrix_buffer.is_null()
                && object::is_kind(tri.transformation_matrix_buffer, c"RosemaryMTLBuffer")
            {
                referenced.push(tri.transformation_matrix_buffer);
                // SAFETY: checked `RosemaryMTLBuffer`.
                let buf = unsafe { object::body_ref::<Buffer>(tri.transformation_matrix_buffer) };
                let off = tri.transformation_matrix_buffer_offset;
                if !buf.inner.contents.is_null()
                    && off.saturating_add(48) <= buf.inner.length
                    && let Some(upload) = transform_uploader.as_mut()
                {
                    // Transpose Metal 4x3 col-major -> Vulkan 3x4 row-major.
                    let mut mtl_f = [0u32; 12];
                    // SAFETY: bounds checked above.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            buf.inner.contents.add(off as usize),
                            mtl_f.as_mut_ptr().cast::<u8>(),
                            48,
                        );
                    }
                    let mut vk_f = [0u32; 12];
                    for r in 0..3 {
                        for c in 0..4 {
                            vk_f[r * 4 + c] = mtl_f[c * 3 + r];
                        }
                    }
                    // SAFETY: `[u32; 12]` is 48 initialized bytes.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(vk_f.as_ptr().cast::<u8>(), 48)
                    };
                    upload(bytes).unwrap_or_else(|| buf.gpu_address().wrapping_add(off))
                } else {
                    buf.gpu_address().wrapping_add(off)
                }
            } else {
                0
            };

            let mut flags = vk::GeometryFlagsKHR::empty();
            if tri.base.opaque {
                flags |= vk::GeometryFlagsKHR::OPAQUE;
            }
            if !tri.base.allow_duplicate_intersection_function_invocation {
                flags |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
            }
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk_format)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: vertex_addr,
                })
                .vertex_stride(stride)
                .max_vertex(max_vertex)
                .index_type(index_type)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: index_addr,
                })
                .transform_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: transform_addr,
                });
            geometries.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .flags(flags)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles }),
            );
            prim_counts.push(prim_count);
        } else if object::is_kind(geom_id, c"MTLAccelerationStructureBoundingBoxGeometryDescriptor")
        {
            // SAFETY: checked class above.
            let aabb = unsafe { object::body_ref::<BoundingBoxGeometryDescriptor>(geom_id) };
            let prim_count = aabb.bounding_box_count.min(u64::from(u32::MAX)) as u32;
            let stride = if aabb.bounding_box_stride != 0 {
                aabb.bounding_box_stride
            } else {
                24
            };
            let data_addr = if !for_size_query
                && !aabb.bounding_box_buffer.is_null()
                && object::is_kind(aabb.bounding_box_buffer, c"RosemaryMTLBuffer")
            {
                referenced.push(aabb.bounding_box_buffer);
                // SAFETY: checked `RosemaryMTLBuffer`.
                let buf = unsafe { object::body_ref::<Buffer>(aabb.bounding_box_buffer) };
                buf.gpu_address().wrapping_add(aabb.bounding_box_buffer_offset)
            } else {
                0
            };
            let mut flags = vk::GeometryFlagsKHR::empty();
            if aabb.base.opaque {
                flags |= vk::GeometryFlagsKHR::OPAQUE;
            }
            if !aabb.base.allow_duplicate_intersection_function_invocation {
                flags |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
            }
            let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: data_addr,
                })
                .stride(stride);
            geometries.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .flags(flags)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs }),
            );
            prim_counts.push(prim_count);
        }
    }
    Ok((geometries, prim_counts, referenced))
}

// ---------------------------------------------------------------------------
// MTLDevice Acceleration Structure Methods
// ---------------------------------------------------------------------------

/// `-[MTLDevice accelerationStructureSizesWithDescriptor:]`.
pub(crate) unsafe extern "C" fn device_acceleration_structure_sizes(
    receiver: Id,
    _sel: Sel,
    descriptor: Id,
) -> MtlAccelerationStructureSizes {
    let Some(gpu) = crate::gpu_of_device(receiver) else {
        return MtlAccelerationStructureSizes::default();
    };
    let Some(rt) = &gpu.raytracing else {
        return MtlAccelerationStructureSizes::default();
    };
    if descriptor.is_null() {
        return MtlAccelerationStructureSizes::default();
    }
    let align = rt.min_as_scratch_offset_alignment;

    if object::is_kind(descriptor, c"MTLPrimitiveAccelerationStructureDescriptor") {
        // SAFETY: checked class above.
        let desc = unsafe { object::body_ref::<PrimitiveAccelDescriptor>(descriptor) };
        let Ok((geometries, prim_counts, _)) = collect_primitive_geometries(desc, true, None)
        else {
            return MtlAccelerationStructureSizes::default();
        };
        let total_prims: u64 = prim_counts.iter().map(|&c| u64::from(c)).sum();
        if geometries.is_empty() || total_prims == 0 {
            // `null_BLAS` (0 primitives): return valid small non-zero sizes so
            // Cycles can allocate backing and scratch buffers cleanly without
            // triggering zero-size allocations or Vulkan validation failures.
            return MtlAccelerationStructureSizes {
                acceleration_structure_size: 256,
                build_scratch_buffer_size: pad_scratch_size(256, align),
                refit_scratch_buffer_size: pad_scratch_size(256, align),
            };
        }
        let flags = build_flags_for_usage(desc.base.usage);
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: valid build info on this live device.
        unsafe {
            rt.accel.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut sizes,
            );
        }
        return MtlAccelerationStructureSizes {
            acceleration_structure_size: sizes.acceleration_structure_size.max(256),
            build_scratch_buffer_size: pad_scratch_size(sizes.build_scratch_size, align),
            refit_scratch_buffer_size: pad_scratch_size(sizes.update_scratch_size, align),
        };
    }

    if object::is_kind(descriptor, c"MTLInstanceAccelerationStructureDescriptor") {
        // SAFETY: checked class above.
        let desc = unsafe { object::body_ref::<InstanceAccelDescriptor>(descriptor) };
        let count = desc.instance_count.min(u64::from(u32::MAX)) as u32;
        if count == 0 {
            return MtlAccelerationStructureSizes {
                acceleration_structure_size: 256,
                build_scratch_buffer_size: pad_scratch_size(256, align),
                refit_scratch_buffer_size: pad_scratch_size(256, align),
            };
        }
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false),
            });
        let geometries = [geom];
        let flags = build_flags_for_usage(desc.base.usage);
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: valid build info on this live device.
        unsafe {
            rt.accel.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[count],
                &mut sizes,
            );
        }
        return MtlAccelerationStructureSizes {
            acceleration_structure_size: sizes.acceleration_structure_size.max(256),
            build_scratch_buffer_size: pad_scratch_size(sizes.build_scratch_size, align),
            refit_scratch_buffer_size: pad_scratch_size(sizes.update_scratch_size, align),
        };
    }

    MtlAccelerationStructureSizes::default()
}

/// `-[MTLDevice newAccelerationStructureWithSize:]`.
pub(crate) unsafe extern "C" fn device_new_acceleration_structure(
    receiver: Id,
    _sel: Sel,
    size: u64,
) -> Id {
    let Some(gpu) = crate::gpu_of_device(receiver) else {
        return std::ptr::null_mut();
    };
    if gpu.raytracing.is_none() {
        return std::ptr::null_mut();
    }
    let storage = match gpu.create_accel_storage_buffer(size) {
        Ok(buf) => buf,
        Err(reason) => {
            gpu::trace(format!("newAccelerationStructureWithSize: failed: {reason}"));
            return std::ptr::null_mut();
        }
    };
    crate::account(storage.length as i64);
    object::make(
        c"RosemaryMTLAccelerationStructure",
        AccelerationStructure {
            gpu,
            device: receiver,
            size,
            storage,
            state: Mutex::new(AccelState {
                handle: vk::AccelerationStructureKHR::null(),
                kind: None,
                device_address: 0,
                is_empty: false,
                wrapper_tlas: None,
            }),
            label: Mutex::new(std::ptr::null_mut()),
        },
    )
}

/// `-[MTLDevice newAccelerationStructureWithDescriptor:]`.
pub(crate) unsafe extern "C" fn device_new_acceleration_structure_with_descriptor(
    receiver: Id,
    sel: Sel,
    descriptor: Id,
) -> Id {
    // SAFETY: forwards to `accelerationStructureSizesWithDescriptor:` and
    // `newAccelerationStructureWithSize:`.
    let sizes = unsafe { device_acceleration_structure_sizes(receiver, sel, descriptor) };
    if sizes.acceleration_structure_size == 0 {
        return std::ptr::null_mut();
    }
    unsafe { device_new_acceleration_structure(receiver, sel, sizes.acceleration_structure_size) }
}

// ---------------------------------------------------------------------------
// ObjC Class Registration
// ---------------------------------------------------------------------------

pub(crate) fn install() {
    // Base acceleration structure descriptor
    let accel_desc = object::register::<AccelDescriptorBase>(c"MTLAccelerationStructureDescriptor");
    methods!(accel_desc.metaclass(), {
        "descriptor" => desc_factory::<AccelDescriptorBase>, c"@16@0:8";
    });
    methods!(accel_desc, {
        "init" => desc_init::<AccelDescriptorBase>, c"@16@0:8";
        "dealloc" => accel_desc_dealloc, c"v16@0:8";
        "usage" => accel_desc_usage, c"Q16@0:8";
        "setUsage:" => accel_desc_set_usage, c"v24@0:8Q16";
        "label" => crate::nil, c"@16@0:8";
        "setLabel:" => crate::no_op, c"v24@0:8@16";
    });

    // Primitive acceleration structure descriptor
    let prim_desc = object::register_subclass::<PrimitiveAccelDescriptor>(
        c"MTLPrimitiveAccelerationStructureDescriptor",
        accel_desc,
    );
    methods!(prim_desc.metaclass(), {
        "descriptor" => desc_factory::<PrimitiveAccelDescriptor>, c"@16@0:8";
    });
    methods!(prim_desc, {
        "init" => desc_init::<PrimitiveAccelDescriptor>, c"@16@0:8";
        "dealloc" => prim_desc_dealloc, c"v16@0:8";
        "geometryDescriptors" => prim_desc_geometries, c"@16@0:8";
        "setGeometryDescriptors:" => prim_desc_set_geometries, c"v24@0:8@16";
        "motionStartBorderMode" => prim_desc_u32, c"I16@0:8";
        "setMotionStartBorderMode:" => prim_desc_set_u32, c"v20@0:8I16";
        "motionEndBorderMode" => prim_desc_u32, c"I16@0:8";
        "setMotionEndBorderMode:" => prim_desc_set_u32, c"v20@0:8I16";
        "motionStartTime" => prim_desc_f32, c"f16@0:8";
        "setMotionStartTime:" => prim_desc_set_f32, c"v20@0:8f16";
        "motionEndTime" => prim_desc_f32, c"f16@0:8";
        "setMotionEndTime:" => prim_desc_set_f32, c"v20@0:8f16";
        "motionKeyframeCount" => prim_desc_keyframe_count, c"Q16@0:8";
        "setMotionKeyframeCount:" => prim_desc_set_keyframe_count, c"v24@0:8Q16";
    });

    // Instance acceleration structure descriptor
    let inst_desc = object::register_subclass::<InstanceAccelDescriptor>(
        c"MTLInstanceAccelerationStructureDescriptor",
        accel_desc,
    );
    methods!(inst_desc.metaclass(), {
        "descriptor" => desc_factory::<InstanceAccelDescriptor>, c"@16@0:8";
    });
    methods!(inst_desc, {
        "init" => desc_init::<InstanceAccelDescriptor>, c"@16@0:8";
        "dealloc" => inst_desc_dealloc, c"v16@0:8";
        "instanceDescriptorBuffer" => inst_desc_object, c"@16@0:8";
        "setInstanceDescriptorBuffer:" => inst_desc_set_object, c"v24@0:8@16";
        "instanceDescriptorBufferOffset" => inst_desc_u64, c"Q16@0:8";
        "setInstanceDescriptorBufferOffset:" => inst_desc_set_u64, c"v24@0:8Q16";
        "instanceDescriptorStride" => inst_desc_u64, c"Q16@0:8";
        "setInstanceDescriptorStride:" => inst_desc_set_u64, c"v24@0:8Q16";
        "instanceCount" => inst_desc_u64, c"Q16@0:8";
        "setInstanceCount:" => inst_desc_set_u64, c"v24@0:8Q16";
        "instancedAccelerationStructures" => inst_desc_object, c"@16@0:8";
        "setInstancedAccelerationStructures:" => inst_desc_set_object, c"v24@0:8@16";
        "instanceDescriptorType" => inst_desc_u64, c"Q16@0:8";
        "setInstanceDescriptorType:" => inst_desc_set_u64, c"v24@0:8Q16";
        "motionTransformBuffer" => inst_desc_object, c"@16@0:8";
        "setMotionTransformBuffer:" => inst_desc_set_object, c"v24@0:8@16";
        "motionTransformBufferOffset" => inst_desc_u64, c"Q16@0:8";
        "setMotionTransformBufferOffset:" => inst_desc_set_u64, c"v24@0:8Q16";
        "motionTransformCount" => inst_desc_u64, c"Q16@0:8";
        "setMotionTransformCount:" => inst_desc_set_u64, c"v24@0:8Q16";
    });

    // Base geometry descriptor
    let geom_desc =
        object::register::<GeometryDescriptorBase>(c"MTLAccelerationStructureGeometryDescriptor");
    methods!(geom_desc.metaclass(), {
        "descriptor" => desc_factory::<GeometryDescriptorBase>, c"@16@0:8";
    });
    methods!(geom_desc, {
        "init" => desc_init::<GeometryDescriptorBase>, c"@16@0:8";
        "dealloc" => geom_desc_dealloc, c"v16@0:8";
        "intersectionFunctionTableOffset" => geom_desc_u64, c"Q16@0:8";
        "setIntersectionFunctionTableOffset:" => geom_desc_set_u64, c"v24@0:8Q16";
        "opaque" => geom_desc_bool, c"B16@0:8";
        "setOpaque:" => geom_desc_set_bool, c"v20@0:8B16";
        "allowDuplicateIntersectionFunctionInvocation" => geom_desc_bool, c"B16@0:8";
        "setAllowDuplicateIntersectionFunctionInvocation:" => geom_desc_set_bool, c"v20@0:8B16";
        "primitiveDataBuffer" => geom_desc_object, c"@16@0:8";
        "setPrimitiveDataBuffer:" => geom_desc_set_object, c"v24@0:8@16";
        "primitiveDataBufferOffset" => geom_desc_u64, c"Q16@0:8";
        "setPrimitiveDataBufferOffset:" => geom_desc_set_u64, c"v24@0:8Q16";
        "primitiveDataStride" => geom_desc_u64, c"Q16@0:8";
        "setPrimitiveDataStride:" => geom_desc_set_u64, c"v24@0:8Q16";
        "primitiveDataElementSize" => geom_desc_u64, c"Q16@0:8";
        "setPrimitiveDataElementSize:" => geom_desc_set_u64, c"v24@0:8Q16";
        "label" => geom_desc_object, c"@16@0:8";
        "setLabel:" => geom_desc_set_object, c"v24@0:8@16";
    });

    // Triangle geometry descriptor
    let tri_desc = object::register_subclass::<TriangleGeometryDescriptor>(
        c"MTLAccelerationStructureTriangleGeometryDescriptor",
        geom_desc,
    );
    methods!(tri_desc.metaclass(), {
        "descriptor" => desc_factory::<TriangleGeometryDescriptor>, c"@16@0:8";
    });
    methods!(tri_desc, {
        "init" => desc_init::<TriangleGeometryDescriptor>, c"@16@0:8";
        "dealloc" => tri_desc_dealloc, c"v16@0:8";
        "vertexBuffer" => tri_desc_object, c"@16@0:8";
        "setVertexBuffer:" => tri_desc_set_object, c"v24@0:8@16";
        "vertexBufferOffset" => tri_desc_u64, c"Q16@0:8";
        "setVertexBufferOffset:" => tri_desc_set_u64, c"v24@0:8Q16";
        "vertexStride" => tri_desc_u64, c"Q16@0:8";
        "setVertexStride:" => tri_desc_set_u64, c"v24@0:8Q16";
        "indexBuffer" => tri_desc_object, c"@16@0:8";
        "setIndexBuffer:" => tri_desc_set_object, c"v24@0:8@16";
        "indexBufferOffset" => tri_desc_u64, c"Q16@0:8";
        "setIndexBufferOffset:" => tri_desc_set_u64, c"v24@0:8Q16";
        "indexType" => tri_desc_u64, c"Q16@0:8";
        "setIndexType:" => tri_desc_set_u64, c"v24@0:8Q16";
        "triangleCount" => tri_desc_u64, c"Q16@0:8";
        "setTriangleCount:" => tri_desc_set_u64, c"v24@0:8Q16";
        "vertexFormat" => tri_desc_u64, c"Q16@0:8";
        "setVertexFormat:" => tri_desc_set_u64, c"v24@0:8Q16";
        "transformationMatrixBuffer" => tri_desc_object, c"@16@0:8";
        "setTransformationMatrixBuffer:" => tri_desc_set_object, c"v24@0:8@16";
        "transformationMatrixBufferOffset" => tri_desc_u64, c"Q16@0:8";
        "setTransformationMatrixBufferOffset:" => tri_desc_set_u64, c"v24@0:8Q16";
    });

    // Bounding-box geometry descriptor
    let aabb_desc = object::register_subclass::<BoundingBoxGeometryDescriptor>(
        c"MTLAccelerationStructureBoundingBoxGeometryDescriptor",
        geom_desc,
    );
    methods!(aabb_desc.metaclass(), {
        "descriptor" => desc_factory::<BoundingBoxGeometryDescriptor>, c"@16@0:8";
    });
    methods!(aabb_desc, {
        "init" => desc_init::<BoundingBoxGeometryDescriptor>, c"@16@0:8";
        "dealloc" => aabb_desc_dealloc, c"v16@0:8";
        "boundingBoxBuffer" => aabb_desc_buffer, c"@16@0:8";
        "setBoundingBoxBuffer:" => aabb_desc_set_buffer, c"v24@0:8@16";
        "boundingBoxBufferOffset" => aabb_desc_u64, c"Q16@0:8";
        "setBoundingBoxBufferOffset:" => aabb_desc_set_u64, c"v24@0:8Q16";
        "boundingBoxStride" => aabb_desc_u64, c"Q16@0:8";
        "setBoundingBoxStride:" => aabb_desc_set_u64, c"v24@0:8Q16";
        "boundingBoxCount" => aabb_desc_u64, c"Q16@0:8";
        "setBoundingBoxCount:" => aabb_desc_set_u64, c"v24@0:8Q16";
    });

    // Motion keyframe data
    let keyframe = object::register::<MotionKeyframeData>(c"MTLMotionKeyframeData");
    methods!(keyframe.metaclass(), {
        "data" => desc_factory::<MotionKeyframeData>, c"@16@0:8";
    });
    methods!(keyframe, {
        "init" => desc_init::<MotionKeyframeData>, c"@16@0:8";
        "dealloc" => keyframe_dealloc, c"v16@0:8";
        "buffer" => keyframe_buffer, c"@16@0:8";
        "setBuffer:" => keyframe_set_buffer, c"v24@0:8@16";
        "offset" => keyframe_offset, c"Q16@0:8";
        "setOffset:" => keyframe_set_offset, c"v24@0:8Q16";
    });

    // Curve geometry descriptor (minimal stub for Cycles class lookups)
    let curve_desc = object::register_subclass::<CurveGeometryDescriptor>(
        c"MTLAccelerationStructureCurveGeometryDescriptor",
        geom_desc,
    );
    methods!(curve_desc.metaclass(), {
        "descriptor" => desc_factory::<CurveGeometryDescriptor>, c"@16@0:8";
    });
    methods!(curve_desc, {
        "init" => desc_init::<CurveGeometryDescriptor>, c"@16@0:8";
        "dealloc" => curve_desc_dealloc, c"v16@0:8";
        "controlPointBuffer" => curve_desc_object, c"@16@0:8";
        "setControlPointBuffer:" => curve_desc_set_object, c"v24@0:8@16";
        "controlPointBufferOffset" => curve_desc_u64, c"Q16@0:8";
        "setControlPointBufferOffset:" => curve_desc_set_u64, c"v24@0:8Q16";
        "controlPointCount" => curve_desc_u64, c"Q16@0:8";
        "setControlPointCount:" => curve_desc_set_u64, c"v24@0:8Q16";
        "controlPointStride" => curve_desc_u64, c"Q16@0:8";
        "setControlPointStride:" => curve_desc_set_u64, c"v24@0:8Q16";
        "controlPointFormat" => curve_desc_u64, c"Q16@0:8";
        "setControlPointFormat:" => curve_desc_set_u64, c"v24@0:8Q16";
        "radiusBuffer" => curve_desc_object, c"@16@0:8";
        "setRadiusBuffer:" => curve_desc_set_object, c"v24@0:8@16";
        "radiusBufferOffset" => curve_desc_u64, c"Q16@0:8";
        "setRadiusBufferOffset:" => curve_desc_set_u64, c"v24@0:8Q16";
        "radiusStride" => curve_desc_u64, c"Q16@0:8";
        "setRadiusStride:" => curve_desc_set_u64, c"v24@0:8Q16";
        "radiusFormat" => curve_desc_u64, c"Q16@0:8";
        "setRadiusFormat:" => curve_desc_set_u64, c"v24@0:8Q16";
        "indexBuffer" => curve_desc_object, c"@16@0:8";
        "setIndexBuffer:" => curve_desc_set_object, c"v24@0:8@16";
        "indexBufferOffset" => curve_desc_u64, c"Q16@0:8";
        "setIndexBufferOffset:" => curve_desc_set_u64, c"v24@0:8Q16";
        "indexType" => curve_desc_u64, c"Q16@0:8";
        "setIndexType:" => curve_desc_set_u64, c"v24@0:8Q16";
        "segmentCount" => curve_desc_u64, c"Q16@0:8";
        "setSegmentCount:" => curve_desc_set_u64, c"v24@0:8Q16";
        "segmentControlPointCount" => curve_desc_u64, c"Q16@0:8";
        "setSegmentControlPointCount:" => curve_desc_set_u64, c"v24@0:8Q16";
        "curveType" => curve_desc_u64, c"Q16@0:8";
        "setCurveType:" => curve_desc_set_u64, c"v24@0:8Q16";
        "curveBasis" => curve_desc_u64, c"Q16@0:8";
        "setCurveBasis:" => curve_desc_set_u64, c"v24@0:8Q16";
        "curveEndCaps" => curve_desc_u64, c"Q16@0:8";
        "setCurveEndCaps:" => curve_desc_set_u64, c"v24@0:8Q16";
    });

    // Motion triangle geometry descriptor
    let motion_tri_desc = object::register_subclass::<MotionTriangleGeometryDescriptor>(
        c"MTLAccelerationStructureMotionTriangleGeometryDescriptor",
        geom_desc,
    );
    methods!(motion_tri_desc.metaclass(), {
        "descriptor" => desc_factory::<MotionTriangleGeometryDescriptor>, c"@16@0:8";
    });
    methods!(motion_tri_desc, {
        "init" => desc_init::<MotionTriangleGeometryDescriptor>, c"@16@0:8";
        "dealloc" => motion_tri_desc_dealloc, c"v16@0:8";
        "vertexBuffers" => motion_tri_desc_object, c"@16@0:8";
        "setVertexBuffers:" => motion_tri_desc_set_object, c"v24@0:8@16";
        "vertexStride" => motion_tri_desc_u64, c"Q16@0:8";
        "setVertexStride:" => motion_tri_desc_set_u64, c"v24@0:8Q16";
        "indexBuffer" => motion_tri_desc_object, c"@16@0:8";
        "setIndexBuffer:" => motion_tri_desc_set_object, c"v24@0:8@16";
        "indexBufferOffset" => motion_tri_desc_u64, c"Q16@0:8";
        "setIndexBufferOffset:" => motion_tri_desc_set_u64, c"v24@0:8Q16";
        "indexType" => motion_tri_desc_u64, c"Q16@0:8";
        "setIndexType:" => motion_tri_desc_set_u64, c"v24@0:8Q16";
        "triangleCount" => motion_tri_desc_u64, c"Q16@0:8";
        "setTriangleCount:" => motion_tri_desc_set_u64, c"v24@0:8Q16";
        "vertexFormat" => motion_tri_desc_u64, c"Q16@0:8";
        "setVertexFormat:" => motion_tri_desc_set_u64, c"v24@0:8Q16";
        "transformationMatrixBuffer" => motion_tri_desc_object, c"@16@0:8";
        "setTransformationMatrixBuffer:" => motion_tri_desc_set_object, c"v24@0:8@16";
        "transformationMatrixBufferOffset" => motion_tri_desc_u64, c"Q16@0:8";
        "setTransformationMatrixBufferOffset:" => motion_tri_desc_set_u64, c"v24@0:8Q16";
    });

    // Motion bounding-box geometry descriptor
    let motion_aabb_desc = object::register_subclass::<MotionBoundingBoxGeometryDescriptor>(
        c"MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor",
        geom_desc,
    );
    methods!(motion_aabb_desc.metaclass(), {
        "descriptor" => desc_factory::<MotionBoundingBoxGeometryDescriptor>, c"@16@0:8";
    });
    methods!(motion_aabb_desc, {
        "init" => desc_init::<MotionBoundingBoxGeometryDescriptor>, c"@16@0:8";
        "dealloc" => motion_aabb_desc_dealloc, c"v16@0:8";
        "boundingBoxBuffers" => motion_aabb_desc_buffers, c"@16@0:8";
        "setBoundingBoxBuffers:" => motion_aabb_desc_set_buffers, c"v24@0:8@16";
        "boundingBoxStride" => motion_aabb_desc_u64, c"Q16@0:8";
        "setBoundingBoxStride:" => motion_aabb_desc_set_u64, c"v24@0:8Q16";
        "boundingBoxCount" => motion_aabb_desc_u64, c"Q16@0:8";
        "setBoundingBoxCount:" => motion_aabb_desc_set_u64, c"v24@0:8Q16";
    });

    // Motion curve geometry descriptor
    let motion_curve_desc = object::register_subclass::<MotionCurveGeometryDescriptor>(
        c"MTLAccelerationStructureMotionCurveGeometryDescriptor",
        geom_desc,
    );
    methods!(motion_curve_desc.metaclass(), {
        "descriptor" => desc_factory::<MotionCurveGeometryDescriptor>, c"@16@0:8";
    });
    methods!(motion_curve_desc, {
        "init" => desc_init::<MotionCurveGeometryDescriptor>, c"@16@0:8";
        "dealloc" => motion_curve_desc_dealloc, c"v16@0:8";
        "controlPointBuffers" => motion_curve_desc_object, c"@16@0:8";
        "setControlPointBuffers:" => motion_curve_desc_set_object, c"v24@0:8@16";
        "controlPointCount" => motion_curve_desc_u64, c"Q16@0:8";
        "setControlPointCount:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "controlPointStride" => motion_curve_desc_u64, c"Q16@0:8";
        "setControlPointStride:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "controlPointFormat" => motion_curve_desc_u64, c"Q16@0:8";
        "setControlPointFormat:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "radiusBuffers" => motion_curve_desc_object, c"@16@0:8";
        "setRadiusBuffers:" => motion_curve_desc_set_object, c"v24@0:8@16";
        "radiusStride" => motion_curve_desc_u64, c"Q16@0:8";
        "setRadiusStride:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "radiusFormat" => motion_curve_desc_u64, c"Q16@0:8";
        "setRadiusFormat:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "indexBuffer" => motion_curve_desc_object, c"@16@0:8";
        "setIndexBuffer:" => motion_curve_desc_set_object, c"v24@0:8@16";
        "indexBufferOffset" => motion_curve_desc_u64, c"Q16@0:8";
        "setIndexBufferOffset:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "indexType" => motion_curve_desc_u64, c"Q16@0:8";
        "setIndexType:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "segmentCount" => motion_curve_desc_u64, c"Q16@0:8";
        "setSegmentCount:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "segmentControlPointCount" => motion_curve_desc_u64, c"Q16@0:8";
        "setSegmentControlPointCount:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "curveType" => motion_curve_desc_u64, c"Q16@0:8";
        "setCurveType:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "curveBasis" => motion_curve_desc_u64, c"Q16@0:8";
        "setCurveBasis:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
        "curveEndCaps" => motion_curve_desc_u64, c"Q16@0:8";
        "setCurveEndCaps:" => motion_curve_desc_set_u64, c"v24@0:8Q16";
    });

    // RosemaryMTLAccelerationStructure
    let accel_class =
        object::register::<AccelerationStructure>(c"RosemaryMTLAccelerationStructure");
    methods!(accel_class, {
        "size" => accel_size, c"Q16@0:8";
        "allocatedSize" => accel_allocated_size, c"Q16@0:8";
        "device" => accel_device, c"@16@0:8";
        "gpuResourceID" => accel_gpu_resource_id, c"Q16@0:8";
        "storageMode" => accel_storage_mode, c"Q16@0:8";
        "resourceOptions" => accel_resource_options, c"Q16@0:8";
        "label" => accel_label, c"@16@0:8";
        "setLabel:" => accel_set_label, c"v24@0:8@16";
        "dealloc" => accel_dealloc, c"v16@0:8";
    });
    crate::resource::install_common_resource_methods(accel_class);
}
