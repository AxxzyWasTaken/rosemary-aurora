use super::bind::bind_point_slot;
use super::*;

pub(super) unsafe extern "C" fn dispatch_threadgroups(
    receiver: Id,
    _sel: Sel,
    groups: MtlSize,
    per_group: MtlSize,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }
        .call(move |encoder| dispatch(encoder, groups, per_group, false));
}

/// `-dispatchThreads:threadsPerThreadgroup:`, whose grid counts threads.
pub(super) unsafe extern "C" fn dispatch_threads(
    receiver: Id,
    _sel: Sel,
    threads: MtlSize,
    per_group: MtlSize,
) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }
        .call(move |encoder| dispatch(encoder, threads, per_group, true));
}

fn dispatch(encoder: &mut Encoder, groups: MtlSize, per_group: MtlSize, threads: bool) {
    if encoder.kind != Kind::Compute || encoder.compute_pipeline.is_null() {
        return;
    }
    // SAFETY: only a compute pipeline state of this crate's is ever bound.
    let state = unsafe { object::body::<ComputePipeline>(encoder.compute_pipeline) };
    let size = [
        per_group.width.max(1) as u32,
        per_group.height.max(1) as u32,
        per_group.depth.max(1) as u32,
    ];
    let workgroup_mem_u32_count = match state.abi {
        ComputeAbi::Logical => 0,
        ComputeAbi::Psb => bucket_workgroup_mem_u32_count(
            encoder.threadgroup_memory_lengths[0],
            state.gpu.limits.max_compute_shared_memory_size,
        ),
    };
    let variant_key = (size, workgroup_mem_u32_count);
    let pipeline = match encoder.compute_variant {
        Some((object, cached, pipeline))
            if object == encoder.compute_pipeline && cached == variant_key =>
        {
            pipeline
        }
        _ => match state.variant_with_workgroup_mem(size, workgroup_mem_u32_count) {
            Ok(pipeline) => {
                encoder.compute_variant = Some((encoder.compute_pipeline, variant_key, pipeline));
                pipeline
            }
            Err(reason) => {
                return gpu::trace(format!("compute pipeline creation failed: {reason}"));
            }
        },
    };
    // `-dispatchThreads:` counts threads; `-dispatchThreadgroups:` counts
    // groups. Metal rounds the thread form up to whole threadgroups.
    let counts = if threads {
        [
            (groups.width.div_ceil(per_group.width.max(1))) as u32,
            (groups.height.div_ceil(per_group.height.max(1))) as u32,
            (groups.depth.div_ceil(per_group.depth.max(1))) as u32,
        ]
    } else {
        [
            groups.width as u32,
            groups.height as u32,
            groups.depth as u32,
        ]
    };
    encoder.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
    match state.abi {
        ComputeAbi::Logical => {
            if !encoder.bind_resources(
                &state.resources,
                &state.inline_samplers,
                &state.layouts,
                vk::PipelineBindPoint::COMPUTE,
            ) {
                return;
            }
        }
        ComputeAbi::Psb => {
            encoder.bind_psb_compute(state, size, counts, groups, threads);
        }
    }
    gpu::milestone("compute dispatch");
    stats::count(Counter::Dispatches);
    let command = encoder.command();
    command.writes_host_visible = true;
    // SAFETY: recording into this command buffer.
    let label = state.profile_label.as_ref().map(|label| {
        format!(
            "{label} [{}x{}x{} groups of {}x{}x{}]",
            counts[0], counts[1], counts[2], size[0], size[1], size[2]
        )
        .into()
    });
    encoder.order_dispatches();
    encoder.record_as(label, || unsafe {
        command
            .gpu
            .device
            .cmd_dispatch(command.command_buffer, counts[0], counts[1], counts[2])
    });
    // A serial encoder's next dispatch sees everything this one wrote.
    if !encoder.concurrent {
        encoder.ordered.set(Ordered::DispatchesOwed);
    }
}

impl Encoder {
    /// Bind the global bindless descriptor set (Set 0) and push the 48-byte
    /// [`PsbPushConstants`] block for a Metal 3 PSB compute dispatch.
    fn bind_psb_compute(
        &mut self,
        state: &ComputePipeline,
        workgroup_size: [u32; 3],
        counts: [u32; 3],
        groups: MtlSize,
        threads: bool,
    ) {
        let gpu = state.gpu;
        let bindless_set = gpu.bindless_set();
        let command_buffer = self.command().command_buffer;
        let bound = &mut self.bound[bind_point_slot(vk::PipelineBindPoint::COMPUTE)];
        if !bound.psb || bound.sets[0] != bindless_set {
            bound.psb = true;
            bound.layouts = [vk::DescriptorSetLayout::null(); SETS];
            bound.sets = [vk::DescriptorSet::null(); SETS];
            bound.offsets.clear();
            self.resolved = std::ptr::null();
            if bindless_set != vk::DescriptorSet::null() {
                bound.sets[0] = bindless_set;
                // SAFETY: recording into this command buffer; `bindless_set`
                // matches Set 0 of `state.psb_layout`.
                unsafe {
                    gpu.device.cmd_bind_descriptor_sets(
                        command_buffer,
                        vk::PipelineBindPoint::COMPUTE,
                        state.psb_layout,
                        0,
                        &[bindless_set],
                        &[],
                    )
                };
            }
        }
        let buffers = std::array::from_fn(|slot| {
            let binding = self.buffers[COMPUTE][slot];
            if !binding.object.is_null() {
                if object::is_kind(binding.object, c"RosemaryMTLBuffer") {
                    // SAFETY: checked `RosemaryMTLBuffer`, retained by the command buffer.
                    let body = unsafe { object::body_ref::<Buffer>(binding.object) };
                    let base = body.gpu_address();
                    if base != 0 {
                        base.wrapping_add(binding.offset)
                    } else {
                        0
                    }
                } else if object::is_kind(binding.object, c"RosemaryMTLAccelerationStructure") {
                    // SAFETY: checked `RosemaryMTLAccelerationStructure`, retained by the command buffer.
                    let body = unsafe {
                        object::body_ref::<crate::accel::AccelerationStructure>(binding.object)
                    };
                    body.gpu_resource_id()
                } else if object::is_kind(binding.object, c"RosemaryMTLIntersectionFunctionTable") {
                    // SAFETY: checked `RosemaryMTLIntersectionFunctionTable`, retained by the command buffer.
                    let body = unsafe {
                        object::body_ref::<crate::pipeline::raytracing::IntersectionFunctionTable>(
                            binding.object,
                        )
                    };
                    body.gpu_address
                } else {
                    0
                }
            } else if binding.uploaded && binding.buffer != vk::Buffer::null() {
                let base = gpu.buffer_device_address(binding.buffer);
                if base != 0 {
                    base.wrapping_add(binding.offset)
                } else {
                    0
                }
            } else {
                0
            }
        });
        let (grid_size, flags) = if threads {
            (
                [
                    groups.width as u32,
                    groups.height as u32,
                    groups.depth as u32,
                ],
                1u32,
            )
        } else {
            (
                [
                    counts[0].saturating_mul(workgroup_size[0]),
                    counts[1].saturating_mul(workgroup_size[1]),
                    counts[2].saturating_mul(workgroup_size[2]),
                ],
                0u32,
            )
        };
        let push = PsbPushConstants {
            buffers,
            grid_size,
            flags,
        };
        // SAFETY: `state.psb_layout` declares a 48-byte COMPUTE push constant
        // range at offset 0 and recording is live.
        unsafe {
            gpu.device.cmd_push_constants(
                command_buffer,
                state.psb_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push.as_bytes(),
            )
        };
    }
}

/// `-memoryBarrierWithScope:`, and the forms which name resources or stages.
///
/// Only a compute encoder orders work here: a render encoder's barrier falls
/// inside a Vulkan render pass, where this runtime records none.
pub(super) unsafe extern "C" fn memory_barrier(receiver: Id, _sel: Sel) {
    // SAFETY: an encoder of this crate's.
    unsafe { EncoderHandle::of(receiver) }.call(|encoder| {
        if encoder.kind == Kind::Compute && encoder.ordered.get() == Ordered::Not {
            encoder.ordered.set(Ordered::DispatchesOwed);
        }
    });
}

impl Encoder {
    /// Order the next dispatch after the ones before it, where it must wait
    /// for them. The barrier is recorded only once another dispatch follows,
    /// so the encoder's last one is ordered by the barrier at `endEncoding`
    /// alone. Using exact compute shader accesses (`SHADER_WRITE` ->
    /// `SHADER_READ | SHADER_WRITE | UNIFORM_READ`) rather than `MEMORY_*`
    /// allows tile/AGX3 drivers such as Borealis to use fast weak compute
    /// stream ordering instead of full device cache flushes.
    fn order_dispatches(&self) {
        if self.ordered.get() != Ordered::DispatchesOwed {
            return;
        }
        let command = self.command();
        let (src_access, dst_access) = compute_dispatch_barrier_access();
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        // SAFETY: recording into this command buffer, outside a render pass.
        unsafe {
            command.gpu.device.cmd_pipeline_barrier(
                command.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[memory],
                &[],
                &[],
            )
        };
        self.ordered.set(Ordered::Dispatches);
        count_barrier();
    }
}

pub(super) fn compute_dispatch_barrier_access() -> (vk::AccessFlags, vk::AccessFlags) {
    (
        vk::AccessFlags::SHADER_WRITE,
        vk::AccessFlags::SHADER_READ
            | vk::AccessFlags::SHADER_WRITE
            | vk::AccessFlags::UNIFORM_READ,
    )
}
