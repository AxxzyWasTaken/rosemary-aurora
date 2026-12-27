//! `MTLAccelerationStructureCommandEncoder` (`RosemaryMTLAccelerationStructureCommandEncoder`).

use super::*;
use crate::accel::{
    AccelerationStructure, ConvertInstancesPush, InstanceAccelDescriptor, InstanceConverter,
    MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID, PrimitiveAccelDescriptor, align_scratch_address,
    build_flags_for_usage, collect_primitive_geometries, default_instance_stride, nsarray_elements,
};

pub(super) struct AccelEncoder {
    /// Retained command buffer.
    command: Id,
    label: Id,
    ended: bool,
}

/// `-[MTLCommandBuffer accelerationStructureCommandEncoder]`.
pub(super) unsafe extern "C" fn new_accel_encoder(receiver: Id, _sel: Sel) -> Id {
    // Drain any deferred ops on the recorder thread so AS commands execute in
    // exact guest encoding order on this command buffer.
    record_here(receiver);
    // SAFETY: `receiver` is a `RosemaryMTLCommandBuffer` and recording is now
    // synchronous on this thread.
    let command = unsafe { CommandBuffer::of(receiver) };
    if !command.recording || command.gpu.raytracing.is_none() {
        return std::ptr::null_mut();
    }
    command.flush_hazards();
    // Ensure prior compute/transfer writes (vertex, index, instance buffers)
    // are visible to acceleration structure builds and instance conversion.
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(
            vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR
                | vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::TRANSFER_READ,
        );
    // SAFETY: recording into `command.command_buffer`.
    unsafe {
        command.gpu.device.cmd_pipeline_barrier(
            command.command_buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
    objc::arc::autorelease(object::make(
        c"RosemaryMTLAccelerationStructureCommandEncoder",
        AccelEncoder {
            command: objc::arc::retain(receiver),
            label: std::ptr::null_mut(),
            ended: false,
        },
    ))
}

/// Emit a barrier ordering earlier AS writes against subsequent AS commands
/// within the same encoder.
fn emit_intra_accel_barrier(gpu: &Gpu, cb: vk::CommandBuffer) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(
            vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR | vk::AccessFlags::TRANSFER_WRITE,
        )
        .dst_access_mask(
            vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::SHADER_READ,
        );
    // SAFETY: recording into `cb`.
    unsafe {
        gpu.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

/// Record a GPU compute pass (`rosemary_convert_instances`) that converts Metal
/// instance descriptors into a transient `VkAccelerationStructureInstanceKHR[]`
/// buffer and emits a `COMPUTE_SHADER -> ACCELERATION_STRUCTURE_BUILD_KHR`
/// barrier. Returns the device address of the converted Vulkan instance buffer.
fn convert_instances_on_gpu(
    command: &mut CommandBuffer,
    desc: &InstanceAccelDescriptor,
    count: u32,
) -> Result<u64, String> {
    let gpu = command.gpu;
    let converter = InstanceConverter::get_or_init(gpu)?;
    if desc.instance_descriptor_buffer.is_null()
        || !object::is_kind(desc.instance_descriptor_buffer, c"RosemaryMTLBuffer")
    {
        return Err("TLAS instanceDescriptorBuffer is null or not an MTLBuffer".into());
    }
    command.retain(desc.instance_descriptor_buffer);
    // SAFETY: checked `RosemaryMTLBuffer`.
    let src_buf = unsafe { object::body_ref::<Buffer>(desc.instance_descriptor_buffer) };
    let src_vk = src_buf.device_buffer();
    if src_vk == vk::Buffer::null() {
        return Err("TLAS instanceDescriptorBuffer has no backing VkBuffer".into());
    }
    if src_buf.inner.private && src_buf.inner.allocation.contents.is_null() {
        gpu.flush_deferred_buffer(src_vk);
    }

    // Gather real BLAS device addresses from `instancedAccelerationStructures`.
    let blas_objs = nsarray_elements(desc.instanced_acceleration_structures);
    let mut blas_words: Vec<u32> = Vec::with_capacity(blas_objs.len().max(1) * 2);
    for &blas_id in &blas_objs {
        let addr = if !blas_id.is_null()
            && object::is_kind(blas_id, c"RosemaryMTLAccelerationStructure")
        {
            command.retain(blas_id);
            // SAFETY: checked `RosemaryMTLAccelerationStructure`.
            unsafe { object::body_ref::<AccelerationStructure>(blas_id) }.real_device_address()
        } else {
            0
        };
        blas_words.push(addr as u32);
        blas_words.push((addr >> 32) as u32);
    }
    if blas_words.is_empty() {
        blas_words.extend_from_slice(&[0, 0]);
    }
    let blas_byte_len = (blas_words.len() * 4) as u64;
    let blas_table = gpu.create_staging_buffer(blas_byte_len.max(16))?;
    // SAFETY: `blas_table` is host-visible and at least `blas_byte_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            blas_words.as_ptr().cast::<u8>(),
            blas_table.contents,
            blas_byte_len as usize,
        );
    }
    let blas_vk = blas_table.buffer;
    command.rt_buffers.push(blas_table);

    // Allocate transient destination buffer for `count` VkAccelerationStructureInstanceKHR (64B each).
    let dst_byte_len = u64::from(count) * 64;
    let dst_buf = gpu.create_private_buffer(dst_byte_len.max(64), gpu::Fill::Overwritten)?;
    let dst_vk = dst_buf.buffer;
    let dst_bda = gpu.buffer_device_address(dst_vk);
    command.rt_buffers.push(dst_buf);

    // Align descriptor offset to `minStorageBufferOffsetAlignment` and fold any
    // remainder into `src_word_offset`.
    let storage_align = gpu.limits.min_storage_buffer_offset_alignment.max(4);
    let byte_off = desc.instance_descriptor_buffer_offset;
    let aligned_byte_off = byte_off - (byte_off % storage_align);
    let src_word_offset = ((byte_off - aligned_byte_off) / 4) as u32;
    let stride_bytes = if desc.instance_descriptor_stride != 0 {
        desc.instance_descriptor_stride
    } else {
        default_instance_stride(desc.instance_descriptor_type)
    };
    let src_stride_words = (stride_bytes / 4) as u32;
    let has_user_id = u32::from(desc.instance_descriptor_type == MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID);

    let set = command
        .allocate_set(converter.set_layout)
        .ok_or_else(|| "failed to allocate descriptor set for instance converter".to_string())?;
    let src_info = vk::DescriptorBufferInfo::default()
        .buffer(src_vk)
        .offset(aligned_byte_off)
        .range(vk::WHOLE_SIZE);
    let blas_info = vk::DescriptorBufferInfo::default()
        .buffer(blas_vk)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let dst_info = vk::DescriptorBufferInfo::default()
        .buffer(dst_vk)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&src_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&blas_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&dst_info)),
    ];
    let push = ConvertInstancesPush {
        count,
        src_stride_words,
        src_word_offset,
        has_user_id,
        blas_count: blas_objs.len().min(u32::MAX as usize) as u32,
    };
    let groups = count.div_ceil(64);
    let cb = command.command_buffer;
    // SAFETY: `cb` is recording, `set` belongs to this command buffer's pool,
    // and all buffers are retained until fence completion.
    unsafe {
        gpu.device.update_descriptor_sets(&writes, &[]);
        gpu.device
            .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, converter.pipeline);
        gpu.device.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            converter.pipeline_layout,
            0,
            &[set],
            &[],
        );
        gpu.device.cmd_push_constants(
            cb,
            converter.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            push.as_bytes(),
        );
        gpu.device.cmd_dispatch(cb, groups, 1, 1);
    }
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(
            vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags::SHADER_READ,
        );
    // SAFETY: recording into `cb`.
    unsafe {
        gpu.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
    Ok(dst_bda)
}

fn record_build_or_refit(
    encoder: &mut AccelEncoder,
    src_as: Id,
    dst_as: Id,
    descriptor: Id,
    scratch_buffer: Id,
    scratch_offset: u64,
    is_refit: bool,
) {
    if encoder.ended || dst_as.is_null() || descriptor.is_null() {
        return;
    }
    if !object::is_kind(dst_as, c"RosemaryMTLAccelerationStructure") {
        return;
    }
    // SAFETY: `encoder.command` is retained and synchronous on this thread.
    let command = unsafe { CommandBuffer::of(encoder.command) };
    if !command.recording {
        return;
    }
    let Some(rt) = &command.gpu.raytracing else {
        return;
    };
    let gpu = command.gpu;
    let scratch_align = rt.min_as_scratch_offset_alignment;

    command.retain(dst_as);
    if !src_as.is_null() {
        command.retain(src_as);
    }
    let scratch_bda = if !scratch_buffer.is_null()
        && object::is_kind(scratch_buffer, c"RosemaryMTLBuffer")
    {
        command.retain(scratch_buffer);
        // SAFETY: checked `RosemaryMTLBuffer`.
        let buf = unsafe { object::body_ref::<Buffer>(scratch_buffer) };
        align_scratch_address(
            buf.gpu_address().wrapping_add(scratch_offset),
            scratch_align,
        )
    } else {
        0
    };

    // SAFETY: checked `RosemaryMTLAccelerationStructure`.
    let dst = unsafe { object::body_ref::<AccelerationStructure>(dst_as) };

    if object::is_kind(descriptor, c"MTLPrimitiveAccelerationStructureDescriptor") {
        // SAFETY: checked class above.
        let desc = unsafe { object::body_ref::<PrimitiveAccelDescriptor>(descriptor) };
        let mut transform_upload_bufs: Vec<GpuBuffer> = Vec::new();
        let mut uploader = |bytes: &[u8]| -> Option<u64> {
            let buf = gpu.create_staging_buffer(bytes.len().max(64) as u64).ok()?;
            // SAFETY: `buf` is host-visible and at least `bytes.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.contents, bytes.len());
            }
            let addr = gpu.buffer_device_address(buf.buffer);
            transform_upload_bufs.push(buf);
            Some(addr)
        };
        let (geometries, prim_counts, referenced) =
            match collect_primitive_geometries(desc, false, Some(&mut uploader)) {
                Ok(v) => v,
                Err(reason) => {
                    gpu::trace(format!("BLAS geometry collection failed: {reason}"));
                    return;
                }
            };
        for obj in referenced {
            command.retain(obj);
        }
        command.rt_buffers.extend(transform_upload_bufs);

        let total_prims: u64 = prim_counts.iter().map(|&c| u64::from(c)).sum();
        if geometries.is_empty() || total_prims == 0 {
            dst.mark_empty(
                vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                &mut command.rt_accel_structures,
                &mut command.rt_buffers,
            );
            return;
        }
        if scratch_bda == 0 {
            gpu::trace("BLAS build/refit skipped: missing scratch buffer");
            return;
        }
        let src_handle = if is_refit {
            if src_as.is_null() || !object::is_kind(src_as, c"RosemaryMTLAccelerationStructure") {
                return;
            }
            let src = unsafe { object::body_ref::<AccelerationStructure>(src_as) };
            let state = src.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.is_empty || state.handle == vk::AccelerationStructureKHR::null() {
                drop(state);
                dst.mark_empty(
                    vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                    &mut command.rt_accel_structures,
                    &mut command.rt_buffers,
                );
                return;
            }
            state.handle
        } else {
            vk::AccelerationStructureKHR::null()
        };
        let (dst_handle, _) = match dst.ensure_handle(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            &mut command.rt_accel_structures,
            &mut command.rt_buffers,
        ) {
            Ok(v) => v,
            Err(reason) => {
                gpu::trace(format!("BLAS ensure_handle failed: {reason}"));
                return;
            }
        };
        let mut flags = build_flags_for_usage(desc.base.usage);
        if is_refit {
            flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
            flags &= !vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        }
        let mode = if is_refit {
            vk::BuildAccelerationStructureModeKHR::UPDATE
        } else {
            vk::BuildAccelerationStructureModeKHR::BUILD
        };
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(mode)
            .src_acceleration_structure(src_handle)
            .dst_acceleration_structure(dst_handle)
            .geometries(&geometries)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = prim_counts
            .iter()
            .map(|&count| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count))
            .collect();
        let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&ranges];
        // SAFETY: all handles, geometry buffers, and scratch stay alive until fence completion.
        unsafe {
            rt.accel
                .cmd_build_acceleration_structures(command.command_buffer, &[build_info], &range_slices);
        }
        emit_intra_accel_barrier(gpu, command.command_buffer);
        return;
    }

    if object::is_kind(descriptor, c"MTLInstanceAccelerationStructureDescriptor") {
        // SAFETY: checked class above.
        let desc = unsafe { object::body_ref::<InstanceAccelDescriptor>(descriptor) };
        let count = desc.instance_count.min(u64::from(u32::MAX)) as u32;
        if count == 0 {
            dst.mark_empty(
                vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                &mut command.rt_accel_structures,
                &mut command.rt_buffers,
            );
            return;
        }
        if scratch_bda == 0 {
            gpu::trace("TLAS build/refit skipped: missing scratch buffer");
            return;
        }
        let converted_bda = match convert_instances_on_gpu(command, desc, count) {
            Ok(addr) => addr,
            Err(reason) => {
                gpu::trace(format!("TLAS instance conversion failed: {reason}"));
                return;
            }
        };
        let src_handle = if is_refit {
            if src_as.is_null() || !object::is_kind(src_as, c"RosemaryMTLAccelerationStructure") {
                return;
            }
            let src = unsafe { object::body_ref::<AccelerationStructure>(src_as) };
            let state = src.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.is_empty || state.handle == vk::AccelerationStructureKHR::null() {
                drop(state);
                dst.mark_empty(
                    vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                    &mut command.rt_accel_structures,
                    &mut command.rt_buffers,
                );
                return;
            }
            state.handle
        } else {
            vk::AccelerationStructureKHR::null()
        };
        let (dst_handle, _) = match dst.ensure_handle(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            &mut command.rt_accel_structures,
            &mut command.rt_buffers,
        ) {
            Ok(v) => v,
            Err(reason) => {
                gpu::trace(format!("TLAS ensure_handle failed: {reason}"));
                return;
            }
        };
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: converted_bda,
                    }),
            });
        let geometries = [geom];
        let mut flags = build_flags_for_usage(desc.base.usage);
        if is_refit {
            flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
            flags &= !vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        }
        let mode = if is_refit {
            vk::BuildAccelerationStructureModeKHR::UPDATE
        } else {
            vk::BuildAccelerationStructureModeKHR::BUILD
        };
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(flags)
            .mode(mode)
            .src_acceleration_structure(src_handle)
            .dst_acceleration_structure(dst_handle)
            .geometries(&geometries)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        let range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count);
        let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] =
            [std::slice::from_ref(&range)];
        // SAFETY: all handles, converted instance buffer, and scratch stay alive until fence completion.
        unsafe {
            rt.accel.cmd_build_acceleration_structures(
                command.command_buffer,
                &[build_info],
                &range_slices,
            );
        }
        emit_intra_accel_barrier(gpu, command.command_buffer);
    }
}

unsafe extern "C" fn build_accel(
    receiver: Id,
    _sel: Sel,
    acceleration_structure: Id,
    descriptor: Id,
    scratch_buffer: Id,
    scratch_buffer_offset: u64,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    record_build_or_refit(
        encoder,
        std::ptr::null_mut(),
        acceleration_structure,
        descriptor,
        scratch_buffer,
        scratch_buffer_offset,
        false,
    );
}

unsafe extern "C" fn refit_accel(
    receiver: Id,
    _sel: Sel,
    source: Id,
    descriptor: Id,
    destination: Id,
    scratch_buffer: Id,
    scratch_buffer_offset: u64,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    // Metal allows `destination == nil` for in-place refit.
    let dst = if destination.is_null() {
        source
    } else {
        destination
    };
    record_build_or_refit(
        encoder,
        source,
        dst,
        descriptor,
        scratch_buffer,
        scratch_buffer_offset,
        true,
    );
}

unsafe extern "C" fn refit_accel_options(
    receiver: Id,
    sel: Sel,
    source: Id,
    descriptor: Id,
    destination: Id,
    scratch_buffer: Id,
    scratch_buffer_offset: u64,
    _options: u64,
) {
    // SAFETY: forwards to `refit_accel`.
    unsafe {
        refit_accel(
            receiver,
            sel,
            source,
            descriptor,
            destination,
            scratch_buffer,
            scratch_buffer_offset,
        );
    }
}

fn write_compacted_size_impl(
    encoder: &mut AccelEncoder,
    acceleration_structure: Id,
    buffer: Id,
    offset: u64,
    size_data_type: u64,
) {
    if encoder.ended
        || acceleration_structure.is_null()
        || buffer.is_null()
        || !object::is_kind(acceleration_structure, c"RosemaryMTLAccelerationStructure")
        || !object::is_kind(buffer, c"RosemaryMTLBuffer")
    {
        return;
    }
    let command = unsafe { CommandBuffer::of(encoder.command) };
    if !command.recording {
        return;
    }
    let Some(rt) = &command.gpu.raytracing else {
        return;
    };
    let gpu = command.gpu;
    command.retain(acceleration_structure);
    command.retain(buffer);

    let accel = unsafe { object::body_ref::<AccelerationStructure>(acceleration_structure) };
    let (handle, is_empty) = {
        let state = accel.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.handle, state.is_empty)
    };
    let dst_buf = unsafe { object::body_ref::<Buffer>(buffer) };
    let dst_vk = dst_buf.device_buffer();
    if dst_vk == vk::Buffer::null() {
        return;
    }

    let is_u64 = size_data_type == metal_translate::MTL_DATA_TYPE_ULONG;
    command.writes_host_visible = true;

    if is_empty || handle == vk::AccelerationStructureKHR::null() {
        // Empty / null_BLAS: write a valid minimal non-zero compacted size.
        let bytes: &[u8] = if is_u64 {
            &256u64.to_le_bytes()
        } else {
            &256u32.to_le_bytes()
        };
        // SAFETY: `dst_vk` is retained and `cb` is recording.
        unsafe {
            gpu.device
                .cmd_update_buffer(command.command_buffer, dst_vk, offset, bytes);
        }
        emit_intra_accel_barrier(gpu, command.command_buffer);
        return;
    }

    let pool_info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
        .query_count(1);
    // SAFETY: valid query pool create info on this live device.
    let pool = match unsafe { gpu.device.create_query_pool(&pool_info, None) } {
        Ok(pool) => pool,
        Err(e) => {
            gpu::trace(format!("vkCreateQueryPool (compacted size) failed: {e:?}"));
            return;
        }
    };
    command.rt_query_pools.push(pool);

    let (flags, stride) = if is_u64 {
        (
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            8u64,
        )
    } else {
        (vk::QueryResultFlags::WAIT, 4u64)
    };
    let cb = command.command_buffer;
    // SAFETY: `handle`, `pool`, and `dst_vk` are retained until fence completion.
    unsafe {
        gpu.device.cmd_reset_query_pool(cb, pool, 0, 1);
        rt.accel.cmd_write_acceleration_structures_properties(
            cb,
            &[handle],
            vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            pool,
            0,
        );
        gpu.device
            .cmd_copy_query_pool_results(cb, pool, 0, 1, dst_vk, offset, stride, flags);
    }
    emit_intra_accel_barrier(gpu, cb);
}

unsafe extern "C" fn write_compacted_size(
    receiver: Id,
    _sel: Sel,
    acceleration_structure: Id,
    buffer: Id,
    offset: u64,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    write_compacted_size_impl(
        encoder,
        acceleration_structure,
        buffer,
        offset,
        metal_translate::MTL_DATA_TYPE_UINT,
    );
}

unsafe extern "C" fn write_compacted_size_typed(
    receiver: Id,
    _sel: Sel,
    acceleration_structure: Id,
    buffer: Id,
    offset: u64,
    size_data_type: u64,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    write_compacted_size_impl(encoder, acceleration_structure, buffer, offset, size_data_type);
}

unsafe extern "C" fn copy_and_compact(
    receiver: Id,
    _sel: Sel,
    source: Id,
    destination: Id,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    if encoder.ended
        || source.is_null()
        || destination.is_null()
        || !object::is_kind(source, c"RosemaryMTLAccelerationStructure")
        || !object::is_kind(destination, c"RosemaryMTLAccelerationStructure")
    {
        return;
    }
    let command = unsafe { CommandBuffer::of(encoder.command) };
    if !command.recording {
        return;
    }
    let Some(rt) = &command.gpu.raytracing else {
        return;
    };
    let gpu = command.gpu;
    command.retain(source);
    command.retain(destination);

    let src = unsafe { object::body_ref::<AccelerationStructure>(source) };
    let dst = unsafe { object::body_ref::<AccelerationStructure>(destination) };
    let (src_handle, src_kind, src_empty) = {
        let state = src.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.handle, state.kind, state.is_empty)
    };
    let kind = src_kind.unwrap_or(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
    if src_empty || src_handle == vk::AccelerationStructureKHR::null() {
        dst.mark_empty(
            kind,
            &mut command.rt_accel_structures,
            &mut command.rt_buffers,
        );
        return;
    }
    let (dst_handle, _) = match dst.ensure_handle(
        kind,
        &mut command.rt_accel_structures,
        &mut command.rt_buffers,
    ) {
        Ok(v) => v,
        Err(reason) => {
            gpu::trace(format!("copyAndCompact ensure_handle failed: {reason}"));
            return;
        }
    };
    let info = vk::CopyAccelerationStructureInfoKHR::default()
        .src(src_handle)
        .dst(dst_handle)
        .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
    // SAFETY: `src_handle` and `dst_handle` are retained until fence completion.
    unsafe {
        rt.accel
            .cmd_copy_acceleration_structure(command.command_buffer, &info);
    }
    emit_intra_accel_barrier(gpu, command.command_buffer);
}

unsafe extern "C" fn copy_accel(receiver: Id, _sel: Sel, source: Id, destination: Id) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    if encoder.ended
        || source.is_null()
        || destination.is_null()
        || !object::is_kind(source, c"RosemaryMTLAccelerationStructure")
        || !object::is_kind(destination, c"RosemaryMTLAccelerationStructure")
    {
        return;
    }
    let command = unsafe { CommandBuffer::of(encoder.command) };
    if !command.recording {
        return;
    }
    let Some(rt) = &command.gpu.raytracing else {
        return;
    };
    let gpu = command.gpu;
    command.retain(source);
    command.retain(destination);

    let src = unsafe { object::body_ref::<AccelerationStructure>(source) };
    let dst = unsafe { object::body_ref::<AccelerationStructure>(destination) };
    let (src_handle, src_kind, src_empty) = {
        let state = src.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.handle, state.kind, state.is_empty)
    };
    let kind = src_kind.unwrap_or(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
    if src_empty || src_handle == vk::AccelerationStructureKHR::null() {
        dst.mark_empty(
            kind,
            &mut command.rt_accel_structures,
            &mut command.rt_buffers,
        );
        return;
    }
    let (dst_handle, _) = match dst.ensure_handle(
        kind,
        &mut command.rt_accel_structures,
        &mut command.rt_buffers,
    ) {
        Ok(v) => v,
        Err(reason) => {
            gpu::trace(format!("copyAccelerationStructure ensure_handle failed: {reason}"));
            return;
        }
    };
    let info = vk::CopyAccelerationStructureInfoKHR::default()
        .src(src_handle)
        .dst(dst_handle)
        .mode(vk::CopyAccelerationStructureModeKHR::CLONE);
    // SAFETY: `src_handle` and `dst_handle` are retained until fence completion.
    unsafe {
        rt.accel
            .cmd_copy_acceleration_structure(command.command_buffer, &info);
    }
    emit_intra_accel_barrier(gpu, command.command_buffer);
}

unsafe extern "C" fn accel_encoder_end(receiver: Id, _sel: Sel) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    if encoder.ended {
        return;
    }
    encoder.ended = true;
    let command = unsafe { CommandBuffer::of(encoder.command) };
    if !command.recording {
        return;
    }
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(
            vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR | vk::AccessFlags::TRANSFER_WRITE,
        )
        .dst_access_mask(
            vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::MEMORY_READ,
        );
    // SAFETY: recording into `command.command_buffer`.
    unsafe {
        command.gpu.device.cmd_pipeline_barrier(
            command.command_buffer,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

unsafe extern "C" fn accel_encoder_use_resource(
    receiver: Id,
    _sel: Sel,
    resource: Id,
    _usage: u64,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    if !resource.is_null() {
        unsafe { CommandBuffer::of(encoder.command) }.retain(resource);
    }
}

unsafe extern "C" fn accel_encoder_use_resources(
    receiver: Id,
    _sel: Sel,
    resources: *const Id,
    count: u64,
    _usage: u64,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    if !resources.is_null() {
        let command = unsafe { CommandBuffer::of(encoder.command) };
        for i in 0..count as usize {
            // SAFETY: guest passed `count` pointers.
            command.retain(unsafe { *resources.add(i) });
        }
    }
}

unsafe extern "C" fn accel_encoder_use_heap(receiver: Id, _sel: Sel, heap: Id) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    if !heap.is_null() {
        unsafe { CommandBuffer::of(encoder.command) }.retain(heap);
    }
}

unsafe extern "C" fn accel_encoder_use_heaps(
    receiver: Id,
    _sel: Sel,
    heaps: *const Id,
    count: u64,
) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    if !heaps.is_null() {
        let command = unsafe { CommandBuffer::of(encoder.command) };
        for i in 0..count as usize {
            // SAFETY: guest passed `count` pointers.
            command.retain(unsafe { *heaps.add(i) });
        }
    }
}

unsafe extern "C" fn accel_encoder_device(receiver: Id, _sel: Sel) -> Id {
    let encoder = unsafe { object::body_ref::<AccelEncoder>(receiver) };
    let gpu = unsafe { CommandHandle::of(encoder.command) }.gpu;
    crate::device_of_gpu(gpu)
}

unsafe extern "C" fn accel_encoder_label(receiver: Id, _sel: Sel) -> Id {
    unsafe { object::body_ref::<AccelEncoder>(receiver) }.label
}

unsafe extern "C" fn accel_encoder_set_label(receiver: Id, _sel: Sel, value: Id) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    objc::arc::release(std::mem::replace(
        &mut encoder.label,
        objc::arc::retain(value),
    ));
}

unsafe extern "C" fn accel_encoder_dealloc(receiver: Id, _sel: Sel) {
    let encoder = unsafe { object::body::<AccelEncoder>(receiver) };
    objc::arc::release(std::mem::replace(&mut encoder.label, std::ptr::null_mut()));
    objc::arc::release(std::mem::replace(
        &mut encoder.command,
        std::ptr::null_mut(),
    ));
    objc::arc::finalize(receiver);
}

pub(super) fn install() {
    let class = object::register::<AccelEncoder>(c"RosemaryMTLAccelerationStructureCommandEncoder");
    methods!(class, {
        "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:" => build_accel,
            c"v48@0:8@16@24@32Q40";
        "refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:"
            => refit_accel, c"v56@0:8@16@24@32@40Q48";
        "refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:options:"
            => refit_accel_options, c"v64@0:8@16@24@32@40Q48Q56";
        "writeCompactedAccelerationStructureSize:toBuffer:offset:" => write_compacted_size,
            c"v40@0:8@16@24Q32";
        "writeCompactedAccelerationStructureSize:toBuffer:offset:sizeDataType:"
            => write_compacted_size_typed, c"v48@0:8@16@24Q32Q40";
        "copyAndCompactAccelerationStructure:toAccelerationStructure:" => copy_and_compact,
            c"v32@0:8@16@24";
        "copyAccelerationStructure:toAccelerationStructure:" => copy_accel, c"v32@0:8@16@24";
        "endEncoding" => accel_encoder_end, c"v16@0:8";
        "device" => accel_encoder_device, c"@16@0:8";
        "label" => accel_encoder_label, c"@16@0:8";
        "setLabel:" => accel_encoder_set_label, c"v24@0:8@16";
        "useResource:usage:" => accel_encoder_use_resource, c"v32@0:8@16Q24";
        "useResources:count:usage:" => accel_encoder_use_resources, c"v40@0:8r^@16Q24Q32";
        "useHeap:" => accel_encoder_use_heap, c"v24@0:8@16";
        "useHeaps:count:" => accel_encoder_use_heaps, c"v32@0:8r^@16Q24";
        "updateFence:" => crate::no_op, c"v24@0:8@16";
        "waitForFence:" => crate::no_op, c"v24@0:8@16";
        "pushDebugGroup:" => crate::no_op, c"v24@0:8@16";
        "popDebugGroup" => crate::no_op, c"v16@0:8";
        "insertDebugSignpost:" => crate::no_op, c"v24@0:8@16";
        "dealloc" => accel_encoder_dealloc, c"v16@0:8";
    });
}
