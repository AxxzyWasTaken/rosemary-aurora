use super::*;
use crate::accel::{
    MTL_ACCEL_USAGE_PREFER_FAST_BUILD, MTL_ACCEL_USAGE_PREFER_FAST_INTERSECTION,
    MTL_ACCEL_USAGE_REFIT, MTL_ATTRIBUTE_FORMAT_FLOAT3, MTL_INDEX_TYPE_UINT32,
    MTL_INSTANCE_DESCRIPTOR_TYPE_DEFAULT, MTL_INSTANCE_DESCRIPTOR_TYPE_MOTION,
    MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID, MtlAccelerationStructureSizes, align_scratch_address,
    build_flags_for_usage, build_instance_converter_spirv, convert_mtl_instance_to_vk,
    default_instance_stride, pad_scratch_size,
};
use crate::constants::MTL_STORAGE_MODE_SHARED;
use crate::pipeline::raytracing::{
    FunctionHandle, IntersectionFunctionTable, RosemaryIft,
};
use ash::vk;
use std::ptr::null_mut;

unsafe fn nsstring_to_string(ns: Id) -> String {
    assert!(!ns.is_null());
    String::from_utf8(unsafe { foundation::string::bytes(ns) }).expect("utf8 NSString")
}

fn ns_array(items: &[Id]) -> Id {
    let refs: Vec<CFTypeRef> = items.iter().map(|&id| id as CFTypeRef).collect();
    corefoundation::collections::new_array(
        &refs,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    ) as Id
}

fn class_id(name: &std::ffi::CStr) -> Id {
    objc::class::ptr(objc::class::lookup(name).expect("registered class")) as Id
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NSRange {
    location: u64,
    length: u64,
}

#[test]
fn metal_rt_classes_are_exported_and_instantiate_with_defaults() {
    isolate_metal_fixture!();
    bootstrap();

    let symbols = data_symbols();
    let expected_exports = [
        "MTLAccelerationStructureDescriptor",
        "MTLPrimitiveAccelerationStructureDescriptor",
        "MTLInstanceAccelerationStructureDescriptor",
        "MTLAccelerationStructureGeometryDescriptor",
        "MTLAccelerationStructureTriangleGeometryDescriptor",
        "MTLAccelerationStructureBoundingBoxGeometryDescriptor",
        "MTLAccelerationStructureCurveGeometryDescriptor",
        "MTLAccelerationStructureMotionTriangleGeometryDescriptor",
        "MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor",
        "MTLAccelerationStructureMotionCurveGeometryDescriptor",
        "MTLMotionKeyframeData",
        "MTLIntersectionFunctionDescriptor",
        "MTLIntersectionFunctionTableDescriptor",
        "MTLLinkedFunctions",
    ];
    for name in expected_exports {
        let sym = format!("_OBJC_CLASS_$_{name}");
        assert!(
            symbols.iter().any(|(s, _)| s == &sym),
            "missing exported class symbol {sym}"
        );
    }

    // SAFETY: registered ObjC classes and selectors.
    unsafe {
        let pool = objc::arc::pool_push();

        // Acceleration structure descriptors (+descriptor and alloc/init)
        let prim = send(
            class_id(c"MTLPrimitiveAccelerationStructureDescriptor"),
            "descriptor",
        );
        assert!(!prim.is_null());
        assert!(object::is_kind(
            prim,
            c"MTLPrimitiveAccelerationStructureDescriptor"
        ));
        assert!(object::is_kind(prim, c"MTLAccelerationStructureDescriptor"));
        assert_eq!(send_number_result(prim, "usage"), 0);
        send_number(prim, "setUsage:", MTL_ACCEL_USAGE_REFIT);
        assert_eq!(send_number_result(prim, "usage"), MTL_ACCEL_USAGE_REFIT);

        let inst = send(
            send(
                class_id(c"MTLInstanceAccelerationStructureDescriptor"),
                "alloc",
            ),
            "init",
        );
        assert!(!inst.is_null());
        assert!(object::is_kind(inst, c"MTLAccelerationStructureDescriptor"));
        assert_eq!(send_number_result(inst, "instanceCount"), 0);
        assert_eq!(send_number_result(inst, "instanceDescriptorType"), 0);
        send_number(inst, "setInstanceCount:", 42);
        send_number(
            inst,
            "setInstanceDescriptorType:",
            MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID,
        );
        send_number(inst, "setInstanceDescriptorStride:", 68);
        assert_eq!(send_number_result(inst, "instanceCount"), 42);
        assert_eq!(
            send_number_result(inst, "instanceDescriptorType"),
            MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID
        );
        assert_eq!(send_number_result(inst, "instanceDescriptorStride"), 68);

        // Geometry descriptors
        let tri = send(
            class_id(c"MTLAccelerationStructureTriangleGeometryDescriptor"),
            "descriptor",
        );
        assert!(!tri.is_null());
        assert!(object::is_kind(
            tri,
            c"MTLAccelerationStructureGeometryDescriptor"
        ));
        assert_eq!(
            send_number_result(tri, "vertexFormat"),
            MTL_ATTRIBUTE_FORMAT_FLOAT3
        );
        assert_eq!(send_number_result(tri, "indexType"), MTL_INDEX_TYPE_UINT32);
        let (opaque_get, opaque_sel) =
            method::<unsafe extern "C" fn(Id, Sel) -> bool>(tri, "opaque");
        let (opaque_set, opaque_set_sel) =
            method::<unsafe extern "C" fn(Id, Sel, bool)>(tri, "setOpaque:");
        assert!(!opaque_get(tri, opaque_sel));
        opaque_set(tri, opaque_set_sel, true);
        assert!(opaque_get(tri, opaque_sel));
        send_number(tri, "setIntersectionFunctionTableOffset:", 3);
        assert_eq!(send_number_result(tri, "intersectionFunctionTableOffset"), 3);

        let aabb = send(
            class_id(c"MTLAccelerationStructureBoundingBoxGeometryDescriptor"),
            "descriptor",
        );
        assert!(!aabb.is_null());
        assert!(object::is_kind(
            aabb,
            c"MTLAccelerationStructureGeometryDescriptor"
        ));
        assert_eq!(send_number_result(aabb, "boundingBoxStride"), 24);
        send_number(aabb, "setBoundingBoxCount:", 10);
        assert_eq!(send_number_result(aabb, "boundingBoxCount"), 10);

        let kf = send(class_id(c"MTLMotionKeyframeData"), "data");
        assert!(!kf.is_null());
        send_number(kf, "setOffset:", 128);
        assert_eq!(send_number_result(kf, "offset"), 128);

        // Minimal stubs instantiate and inherit from geometry descriptor.
        for stub_name in [
            c"MTLAccelerationStructureCurveGeometryDescriptor",
            c"MTLAccelerationStructureMotionTriangleGeometryDescriptor",
            c"MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor",
            c"MTLAccelerationStructureMotionCurveGeometryDescriptor",
        ] {
            let stub = send(class_id(stub_name), "descriptor");
            assert!(!stub.is_null());
            assert!(object::is_kind(
                stub,
                c"MTLAccelerationStructureGeometryDescriptor"
            ));
        }

        // W3.3 descriptors
        let linked = send(class_id(c"MTLLinkedFunctions"), "linkedFunctions");
        assert!(!linked.is_null());
        assert!(send(linked, "functions").is_null());

        let ift_desc = send(
            class_id(c"MTLIntersectionFunctionTableDescriptor"),
            "intersectionFunctionTableDescriptor",
        );
        assert!(!ift_desc.is_null());
        assert_eq!(send_number_result(ift_desc, "functionCount"), 0);
        send_number(ift_desc, "setFunctionCount:", 12);
        assert_eq!(send_number_result(ift_desc, "functionCount"), 12);

        let isect_desc = send(
            class_id(c"MTLIntersectionFunctionDescriptor"),
            "functionDescriptor",
        );
        assert!(!isect_desc.is_null());
        assert!(object::is_kind(
            isect_desc,
            c"MTLIntersectionFunctionDescriptor"
        ));
        assert!(object::is_kind(isect_desc, c"MTLFunctionDescriptor"));

        objc::arc::release(inst);
        objc::arc::pool_pop(pool);
    }
}

#[test]
fn acceleration_structure_sizes_abi_and_flag_and_scratch_helpers() {
    assert_eq!(size_of::<MtlAccelerationStructureSizes>(), 24);
    assert_eq!(
        std::mem::offset_of!(MtlAccelerationStructureSizes, acceleration_structure_size),
        0
    );
    assert_eq!(
        std::mem::offset_of!(MtlAccelerationStructureSizes, build_scratch_buffer_size),
        8
    );
    assert_eq!(
        std::mem::offset_of!(MtlAccelerationStructureSizes, refit_scratch_buffer_size),
        16
    );

    // Static acceleration structures automatically get ALLOW_COMPACTION.
    let static_flags = build_flags_for_usage(0);
    assert!(static_flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION));
    assert!(!static_flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE));

    // Refittable structures get ALLOW_UPDATE and NOT ALLOW_COMPACTION.
    let refit_flags = build_flags_for_usage(MTL_ACCEL_USAGE_REFIT);
    assert!(refit_flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE));
    assert!(!refit_flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION));

    let fast_build = build_flags_for_usage(MTL_ACCEL_USAGE_PREFER_FAST_BUILD);
    assert!(fast_build.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD));
    assert!(fast_build.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION));

    let fast_trace = build_flags_for_usage(MTL_ACCEL_USAGE_PREFER_FAST_INTERSECTION);
    assert!(fast_trace.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE));
    assert!(fast_trace.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION));

    let refit_fast =
        build_flags_for_usage(MTL_ACCEL_USAGE_REFIT | MTL_ACCEL_USAGE_PREFER_FAST_BUILD);
    assert!(refit_fast.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE));
    assert!(refit_fast.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD));
    assert!(!refit_fast.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION));

    // Scratch padding & alignment helpers.
    assert_eq!(pad_scratch_size(0, 128), 128);
    assert_eq!(pad_scratch_size(1, 128), 129);
    assert_eq!(pad_scratch_size(4096, 256), 4352);
    assert_eq!(align_scratch_address(0x1000, 128), 0x1000);
    assert_eq!(align_scratch_address(0x1004, 128), 0x1080);
    assert_eq!(align_scratch_address(0x1081, 256), 0x1100);

    // Instance strides.
    assert_eq!(
        default_instance_stride(MTL_INSTANCE_DESCRIPTOR_TYPE_DEFAULT),
        64
    );
    assert_eq!(
        default_instance_stride(MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID),
        68
    );
    assert_eq!(
        default_instance_stride(MTL_INSTANCE_DESCRIPTOR_TYPE_MOTION),
        96
    );
}

#[test]
fn instance_descriptor_conversion_math_and_spirv_validation() {
    // Column-major 4x3 matrix:
    // col0 = (1, 2, 3), col1 = (4, 5, 6), col2 = (7, 8, 9), col3 = (10, 11, 12)
    // Expected row-major 3x4:
    // row0 = (1, 4, 7, 10), row1 = (2, 5, 8, 11), row2 = (3, 6, 9, 12)
    let mut mtl_default = [0u32; 16];
    for (i, slot) in mtl_default.iter_mut().take(12).enumerate() {
        *slot = ((i + 1) as f32).to_bits();
    }
    mtl_default[12] = 0x15; // options (low 4 bits = 0x5)
    mtl_default[13] = 0x7F; // mask
    mtl_default[14] = 0x03AB; // intersectionFunctionTableOffset
    mtl_default[15] = 0; // accelerationStructureIndex = 0

    let blas_addrs = [0x0000_1234_5678_9ABCu64, 0u64];
    let vk_def = convert_mtl_instance_to_vk(&mtl_default, false, &blas_addrs);

    let expected_rows: [f32; 12] = [
        1.0, 4.0, 7.0, 10.0, // row 0
        2.0, 5.0, 8.0, 11.0, // row 1
        3.0, 6.0, 9.0, 12.0, // row 2
    ];
    for i in 0..12 {
        assert_eq!(vk_def[i], expected_rows[i].to_bits(), "matrix element {i}");
    }
    // word 12: customIndex:24 (0) | mask:8 (0x7F)
    assert_eq!(vk_def[12], 0x7Fu32 << 24);
    // word 13: sbtOffset:24 ((0x03AB << 8) | 0) | flags:8 (0x5)
    assert_eq!(vk_def[13], (0x03ABu32 << 8) | (0x5u32 << 24));
    let ref_addr = (vk_def[14] as u64) | ((vk_def[15] as u64) << 32);
    assert_eq!(ref_addr, 0x0000_1234_5678_9ABC);

    // 68B UserID descriptor with full 32-bit userID = 0xA5_BCDEF1
    let mut mtl_uid = [0u32; 17];
    mtl_uid[..16].copy_from_slice(&mtl_default);
    mtl_uid[16] = 0xA5BC_DEF1;
    let vk_uid = convert_mtl_instance_to_vk(&mtl_uid, true, &blas_addrs);
    // customIndex = low 24 bits = 0xBCDEF1, mask = 0x7F
    assert_eq!(vk_uid[12], 0x00BC_DEF1 | (0x7Fu32 << 24));
    // sbtOffset = (iftOffset << 8) | high 8 bits of userID = (0x03AB << 8) | 0xA5
    assert_eq!(vk_uid[13], ((0x03ABu32 << 8) | 0xA5) | (0x5u32 << 24));

    // null_BLAS (address 0) and out-of-range index both produce reference = 0.
    mtl_uid[15] = 1;
    let vk_null = convert_mtl_instance_to_vk(&mtl_uid, true, &blas_addrs);
    assert_eq!((vk_null[14] as u64) | ((vk_null[15] as u64) << 32), 0);
    mtl_uid[15] = 99;
    let vk_oob = convert_mtl_instance_to_vk(&mtl_uid, true, &blas_addrs);
    assert_eq!((vk_oob[14] as u64) | ((vk_oob[15] as u64) << 32), 0);

    // Validate the embedded instance-converter SPIR-V with spirv-val if available.
    let spirv = build_instance_converter_spirv();
    assert!(!spirv.is_empty());
    assert_eq!(spirv[0], 0x0723_0203);
    if let Ok(mut child) = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        use std::io::Write;
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(&bytes)
            .expect("write spirv");
        let output = child.wait_with_output().expect("wait spirv-val");
        assert!(
            output.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn supports_raytracing_defaults_to_device_capability_and_allows_opt_out() {
    isolate_metal_fixture!();
    assert!(
        crate::device::raytracing_env_enabled(),
        "raytracing_env_enabled() must default to true when ROSEMARY_METAL_RAYTRACING is unset"
    );
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu_has_rt = crate::gpu_of(device).is_some_and(|gpu| gpu.raytracing.is_some());
    // SAFETY: registered selector on live device.
    let supported = unsafe {
        let (f, sel) = method::<unsafe extern "C" fn(Id, Sel) -> bool>(device, "supportsRaytracing");
        f(device, sel)
    };
    assert_eq!(
        supported, gpu_has_rt,
        "supportsRaytracing must match Vulkan RT capability when ROSEMARY_METAL_RAYTRACING is unset"
    );
}

#[test]
fn supports_raytracing_respects_zero_opt_out() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "0")]);
    assert!(
        !crate::device::raytracing_env_enabled(),
        "raytracing_env_enabled() must return false when ROSEMARY_METAL_RAYTRACING=0"
    );
    let Some(device) = gpu_device() else {
        return;
    };
    // SAFETY: registered selector on live device.
    let supported = unsafe {
        let (f, sel) = method::<unsafe extern "C" fn(Id, Sel) -> bool>(device, "supportsRaytracing");
        f(device, sel)
    };
    assert!(
        !supported,
        "supportsRaytracing must return NO when ROSEMARY_METAL_RAYTRACING=0"
    );
}

#[test]
fn supports_raytracing_follows_gpu_when_env_var_enabled() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "1")]);
    // A fake device without a Vulkan GPU must always report NO.
    let fake = device_for_tests();
    let fake_supported = unsafe {
        let (f, sel) = method::<unsafe extern "C" fn(Id, Sel) -> bool>(fake, "supportsRaytracing");
        f(fake, sel)
    };
    assert!(!fake_supported);
    objc::arc::release(fake);

    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    let supported = unsafe {
        let (f, sel) = method::<unsafe extern "C" fn(Id, Sel) -> bool>(device, "supportsRaytracing");
        f(device, sel)
    };
    assert_eq!(supported, gpu.raytracing.is_some());
}

unsafe fn query_accel_sizes(device: Id, desc: Id) -> MtlAccelerationStructureSizes {
    unsafe {
        let (f, sel) = method::<unsafe extern "C" fn(Id, Sel, Id) -> MtlAccelerationStructureSizes>(
            device,
            "accelerationStructureSizesWithDescriptor:",
        );
        f(device, sel, desc)
    }
}

unsafe fn alloc_accel(device: Id, size: u64) -> Id {
    unsafe {
        let (f, sel) = method::<unsafe extern "C" fn(Id, Sel, u64) -> Id>(
            device,
            "newAccelerationStructureWithSize:",
        );
        f(device, sel, size)
    }
}

unsafe fn make_triangle_descriptor(
    device: Id,
    verts: &[f32; 9],
    indices: &[u32; 3],
    usage: u64,
) -> (Id, Id, Id) {
    let vb = unsafe { new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4) };
    let ib = unsafe { new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4) };
    assert!(!vb.is_null() && !ib.is_null());
    unsafe {
        let vptr = object::body::<resource::Buffer>(vb).inner.contents.cast::<f32>();
        std::ptr::copy_nonoverlapping(verts.as_ptr(), vptr, verts.len());
        let iptr = object::body::<resource::Buffer>(ib).inner.contents.cast::<u32>();
        std::ptr::copy_nonoverlapping(indices.as_ptr(), iptr, indices.len());

        let tri = send(
            send(
                class_id(c"MTLAccelerationStructureTriangleGeometryDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_with_object(tri, "setVertexBuffer:", vb);
        send_number(tri, "setVertexBufferOffset:", 0);
        send_number(tri, "setVertexStride:", 12);
        send_number(tri, "setVertexFormat:", MTL_ATTRIBUTE_FORMAT_FLOAT3);
        send_with_object(tri, "setIndexBuffer:", ib);
        send_number(tri, "setIndexBufferOffset:", 0);
        send_number(tri, "setIndexType:", MTL_INDEX_TYPE_UINT32);
        send_number(tri, "setTriangleCount:", 1);

        let geom_arr = ns_array(&[tri]);
        let prim = send(
            send(
                class_id(c"MTLPrimitiveAccelerationStructureDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_number(prim, "setUsage:", usage);
        send_with_object(prim, "setGeometryDescriptors:", geom_arr);
        objc::arc::release(geom_arr);
        objc::arc::release(tri);
        (prim, vb, ib)
    }
}

#[test]
fn blas_triangle_build_compaction_ulong_and_uint_and_copy() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "1")]);
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if gpu.raytracing.is_none() {
        eprintln!("skipping Vulkan RT BLAS build test: device lacks VK_KHR_acceleration_structure");
        return;
    }

    // SAFETY: live Vulkan RT device and registered selectors.
    unsafe {
        let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let indices = [0u32, 1, 2];
        let (prim, vb, ib) = make_triangle_descriptor(device, &verts, &indices, 0);

        let sizes = query_accel_sizes(device, prim);
        assert!(sizes.acceleration_structure_size > 0);
        assert!(sizes.build_scratch_buffer_size > 0);

        let blas = alloc_accel(device, sizes.acceleration_structure_size);
        assert!(!blas.is_null());
        assert_eq!(send_number_result(blas, "size"), sizes.acceleration_structure_size);
        assert_eq!(send_number_result(blas, "device"), device as u64);

        let scratch = new_buffer(
            device,
            null_mut(),
            sizes.build_scratch_buffer_size.max(256) as usize,
            MTL_STORAGE_MODE_SHARED << 4,
        );
        let size_buf = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        assert!(!scratch.is_null() && !size_buf.is_null());

        let queue = new_command_queue(device, null_mut());
        let cmd = send(queue, "commandBuffer");
        let enc = send(cmd, "accelerationStructureCommandEncoder");
        assert!(!enc.is_null());

        let (build_fn, build_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id, Id, u64)>(
            enc,
            "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
        );
        build_fn(enc, build_sel, blas, prim, scratch, 0);

        // Query compacted size in all three forms: ULONG (8B), UINT (4B), and 3-arg default (4B).
        let (write_sz4, write_sz4_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, Id, u64, u64)>(
                enc,
                "writeCompactedAccelerationStructureSize:toBuffer:offset:sizeDataType:",
            );
        let (write_sz3, write_sz3_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id, u64)>(
            enc,
            "writeCompactedAccelerationStructureSize:toBuffer:offset:",
        );
        write_sz4(
            enc,
            write_sz4_sel,
            blas,
            size_buf,
            0,
            metal_translate::MTL_DATA_TYPE_ULONG,
        );
        write_sz4(
            enc,
            write_sz4_sel,
            blas,
            size_buf,
            16,
            metal_translate::MTL_DATA_TYPE_UINT,
        );
        write_sz3(enc, write_sz3_sel, blas, size_buf, 32);

        send_void(enc, "endEncoding");
        send_void(cmd, "commit");
        send_void(cmd, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd, "status"), 4);

        let ptr = object::body::<resource::Buffer>(size_buf).inner.contents;
        let compact_u64 = std::ptr::read_unaligned(ptr.cast::<u64>());
        let compact_u32 = std::ptr::read_unaligned(ptr.add(16).cast::<u32>());
        let compact_default = std::ptr::read_unaligned(ptr.add(32).cast::<u32>());
        assert!(compact_u64 > 0, "compacted BLAS size must be non-zero");
        assert_eq!(compact_u64, compact_u32 as u64);
        assert_eq!(compact_u32, compact_default);

        // Compact and clone into fresh destination acceleration structures.
        let compacted = alloc_accel(device, compact_u64);
        let cloned = alloc_accel(device, sizes.acceleration_structure_size);
        assert!(!compacted.is_null() && !cloned.is_null());

        let cmd2 = send(queue, "commandBuffer");
        let enc2 = send(cmd2, "accelerationStructureCommandEncoder");
        let (compact_fn, compact_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id)>(
            enc2,
            "copyAndCompactAccelerationStructure:toAccelerationStructure:",
        );
        let (copy_fn, copy_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id)>(
            enc2,
            "copyAccelerationStructure:toAccelerationStructure:",
        );
        compact_fn(enc2, compact_sel, blas, compacted);
        copy_fn(enc2, copy_sel, blas, cloned);
        send_void(enc2, "endEncoding");
        send_void(cmd2, "commit");
        send_void(cmd2, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd2, "status"), 4);

        assert_ne!(
            object::body_ref::<crate::accel::AccelerationStructure>(compacted).real_device_address(),
            0
        );
        assert_ne!(
            object::body_ref::<crate::accel::AccelerationStructure>(cloned).real_device_address(),
            0
        );

        for obj in [compacted, cloned, blas, size_buf, scratch, queue, prim, vb, ib] {
            objc::arc::release(obj);
        }
    }
}

#[test]
fn blas_bounding_box_and_null_blas_build_and_compaction() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "1")]);
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if gpu.raytracing.is_none() {
        return;
    }

    // SAFETY: live Vulkan RT device and registered selectors.
    unsafe {
        // 1) AABB BLAS with 2 bounding boxes.
        let aabb_buf = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let boxes: [f32; 12] = [
            -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, // box 0
            2.0, 2.0, 2.0, 3.0, 3.0, 3.0, // box 1
        ];
        std::ptr::copy_nonoverlapping(
            boxes.as_ptr(),
            object::body::<resource::Buffer>(aabb_buf).inner.contents.cast::<f32>(),
            boxes.len(),
        );
        let aabb_geom = send(
            send(
                class_id(c"MTLAccelerationStructureBoundingBoxGeometryDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_with_object(aabb_geom, "setBoundingBoxBuffer:", aabb_buf);
        send_number(aabb_geom, "setBoundingBoxBufferOffset:", 0);
        send_number(aabb_geom, "setBoundingBoxStride:", 24);
        send_number(aabb_geom, "setBoundingBoxCount:", 2);
        let geom_arr = ns_array(&[aabb_geom]);
        let aabb_prim = send(
            send(
                class_id(c"MTLPrimitiveAccelerationStructureDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_with_object(aabb_prim, "setGeometryDescriptors:", geom_arr);
        objc::arc::release(geom_arr);
        objc::arc::release(aabb_geom);

        let aabb_sizes = query_accel_sizes(device, aabb_prim);
        assert!(aabb_sizes.acceleration_structure_size > 0);
        let aabb_blas = alloc_accel(device, aabb_sizes.acceleration_structure_size);
        let aabb_scratch = new_buffer(
            device,
            null_mut(),
            aabb_sizes.build_scratch_buffer_size.max(256) as usize,
            MTL_STORAGE_MODE_SHARED << 4,
        );

        // 2) Zero-triangle null_BLAS.
        let empty_tri = send(
            send(
                class_id(c"MTLAccelerationStructureTriangleGeometryDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_number(empty_tri, "setTriangleCount:", 0);
        let empty_arr = ns_array(&[empty_tri]);
        let empty_prim = send(
            send(
                class_id(c"MTLPrimitiveAccelerationStructureDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_with_object(empty_prim, "setGeometryDescriptors:", empty_arr);
        objc::arc::release(empty_arr);
        objc::arc::release(empty_tri);

        let null_sizes = query_accel_sizes(device, empty_prim);
        assert!(null_sizes.acceleration_structure_size >= 256);
        let null_blas = alloc_accel(device, null_sizes.acceleration_structure_size);
        let null_compact = alloc_accel(device, 256);
        let null_scratch = new_buffer(
            device,
            null_mut(),
            null_sizes.build_scratch_buffer_size.max(256) as usize,
            MTL_STORAGE_MODE_SHARED << 4,
        );
        let size_buf = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);

        let queue = new_command_queue(device, null_mut());
        let cmd = send(queue, "commandBuffer");
        let enc = send(cmd, "accelerationStructureCommandEncoder");
        let (build_fn, build_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id, Id, u64)>(
            enc,
            "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
        );
        let (write_sz4, write_sz4_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, Id, u64, u64)>(
                enc,
                "writeCompactedAccelerationStructureSize:toBuffer:offset:sizeDataType:",
            );
        let (compact_fn, compact_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id)>(
            enc,
            "copyAndCompactAccelerationStructure:toAccelerationStructure:",
        );

        build_fn(enc, build_sel, aabb_blas, aabb_prim, aabb_scratch, 0);
        build_fn(enc, build_sel, null_blas, empty_prim, null_scratch, 0);
        write_sz4(
            enc,
            write_sz4_sel,
            null_blas,
            size_buf,
            0,
            metal_translate::MTL_DATA_TYPE_ULONG,
        );
        write_sz4(
            enc,
            write_sz4_sel,
            null_blas,
            size_buf,
            16,
            metal_translate::MTL_DATA_TYPE_UINT,
        );
        compact_fn(enc, compact_sel, null_blas, null_compact);
        send_void(enc, "endEncoding");
        send_void(cmd, "commit");
        send_void(cmd, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd, "status"), 4);

        let ptr = object::body::<resource::Buffer>(size_buf).inner.contents;
        assert_eq!(std::ptr::read_unaligned(ptr.cast::<u64>()), 256);
        assert_eq!(std::ptr::read_unaligned(ptr.add(16).cast::<u32>()), 256);
        assert_eq!(send_number_result(null_blas, "gpuResourceID"), 0);
        assert_eq!(send_number_result(null_compact, "gpuResourceID"), 0);
        assert_ne!(
            object::body_ref::<crate::accel::AccelerationStructure>(aabb_blas).real_device_address(),
            0
        );

        for obj in [
            queue,
            size_buf,
            null_scratch,
            null_compact,
            null_blas,
            empty_prim,
            aabb_scratch,
            aabb_blas,
            aabb_prim,
            aabb_buf,
        ] {
            objc::arc::release(obj);
        }
    }
}

#[test]
fn blas_refit_and_lazy_wrapper_tlas_invalidation() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "1")]);
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if gpu.raytracing.is_none() {
        return;
    }

    // SAFETY: live Vulkan RT device and registered selectors.
    unsafe {
        let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let indices = [0u32, 1, 2];
        let (prim, vb, ib) =
            make_triangle_descriptor(device, &verts, &indices, MTL_ACCEL_USAGE_REFIT);

        let sizes = query_accel_sizes(device, prim);
        let blas = alloc_accel(device, sizes.acceleration_structure_size);
        let blas_dst = alloc_accel(device, sizes.acceleration_structure_size);
        let scratch_len = sizes
            .build_scratch_buffer_size
            .max(sizes.refit_scratch_buffer_size)
            .max(256);
        let scratch = new_buffer(
            device,
            null_mut(),
            scratch_len as usize,
            MTL_STORAGE_MODE_SHARED << 4,
        );
        let queue = new_command_queue(device, null_mut());

        // Initial build.
        let cmd1 = send(queue, "commandBuffer");
        let enc1 = send(cmd1, "accelerationStructureCommandEncoder");
        let (build_fn, build_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id, Id, u64)>(
            enc1,
            "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
        );
        build_fn(enc1, build_sel, blas, prim, scratch, 0);
        send_void(enc1, "endEncoding");
        send_void(cmd1, "commit");
        send_void(cmd1, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd1, "status"), 4);

        // Requesting gpuResourceID on a BLAS lazily builds a 1-instance wrapper TLAS.
        let blas_body = object::body_ref::<crate::accel::AccelerationStructure>(blas);
        assert!(!blas_body.has_wrapper_tlas());
        let real_blas_addr = blas_body.real_device_address();
        assert_ne!(real_blas_addr, 0);
        let wrapper1 = send_number_result(blas, "gpuResourceID");
        assert!(blas_body.has_wrapper_tlas());
        assert_ne!(wrapper1, 0, "BLAS wrapper TLAS address must be non-zero");
        assert_ne!(
            wrapper1, real_blas_addr,
            "BLAS gpuResourceID must return wrapper TLAS address, not raw BLAS address"
        );
        // Cached on subsequent calls.
        assert_eq!(send_number_result(blas, "gpuResourceID"), wrapper1);

        // Perturb vertex and run in-place refit (destination == nil) + out-of-place refit.
        let updated_verts = [0.0f32, 0.0, 0.5, 1.5, 0.0, 0.5, 0.0, 1.5, 0.5];
        std::ptr::copy_nonoverlapping(
            updated_verts.as_ptr(),
            object::body::<resource::Buffer>(vb).inner.contents.cast::<f32>(),
            updated_verts.len(),
        );

        let cmd2 = send(queue, "commandBuffer");
        let enc2 = send(cmd2, "accelerationStructureCommandEncoder");
        let (refit5, refit5_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id, Id, Id, u64)>(
            enc2,
            "refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:",
        );
        let (refit6, refit6_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, Id, Id, Id, u64, u64)>(
                enc2,
                "refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:options:",
            );
        // In-place refit invalidates cached wrapper TLAS.
        refit5(enc2, refit5_sel, blas, prim, null_mut(), scratch, 0);
        assert!(!blas_body.has_wrapper_tlas());
        // Out-of-place refit into blas_dst.
        refit6(enc2, refit6_sel, blas, prim, blas_dst, scratch, 0, 3);
        send_void(enc2, "endEncoding");
        send_void(cmd2, "commit");
        send_void(cmd2, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd2, "status"), 4);

        // Re-requesting gpuResourceID rebuilds a fresh wrapper TLAS cleanly.
        let wrapper2 = send_number_result(blas, "gpuResourceID");
        assert!(blas_body.has_wrapper_tlas());
        assert_ne!(wrapper2, 0);
        assert_ne!(wrapper2, real_blas_addr);

        for obj in [queue, scratch, blas_dst, blas, prim, vb, ib] {
            objc::arc::release(obj);
        }
    }
}

#[test]
fn tlas_build_with_user_id_descriptors_and_gpu_converter_matches_cpu() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "1")]);
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if gpu.raytracing.is_none() {
        return;
    }

    // SAFETY: live Vulkan RT device and registered selectors.
    unsafe {
        // 1) Build one real triangle BLAS and one empty null_BLAS.
        let verts = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let indices = [0u32, 1, 2];
        let (prim, vb, ib) = make_triangle_descriptor(device, &verts, &indices, 0);
        let blas_sizes = query_accel_sizes(device, prim);
        let real_blas = alloc_accel(device, blas_sizes.acceleration_structure_size);
        let blas_scratch = new_buffer(
            device,
            null_mut(),
            blas_sizes.build_scratch_buffer_size.max(256) as usize,
            MTL_STORAGE_MODE_SHARED << 4,
        );

        let empty_tri = send(
            send(
                class_id(c"MTLAccelerationStructureTriangleGeometryDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_number(empty_tri, "setTriangleCount:", 0);
        let empty_arr = ns_array(&[empty_tri]);
        let empty_prim = send(
            send(
                class_id(c"MTLPrimitiveAccelerationStructureDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_with_object(empty_prim, "setGeometryDescriptors:", empty_arr);
        objc::arc::release(empty_arr);
        objc::arc::release(empty_tri);
        let null_blas = alloc_accel(device, 256);

        let queue = new_command_queue(device, null_mut());
        let cmd1 = send(queue, "commandBuffer");
        let enc1 = send(cmd1, "accelerationStructureCommandEncoder");
        let (build_fn, build_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, Id, Id, u64)>(
            enc1,
            "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
        );
        build_fn(enc1, build_sel, real_blas, prim, blas_scratch, 0);
        build_fn(enc1, build_sel, null_blas, empty_prim, blas_scratch, 0);
        send_void(enc1, "endEncoding");
        send_void(cmd1, "commit");
        send_void(cmd1, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd1, "status"), 4);

        let real_addr = object::body_ref::<crate::accel::AccelerationStructure>(real_blas)
            .real_device_address();
        assert_ne!(real_addr, 0);

        // 2) Populate 2 MTLAccelerationStructureUserIDInstanceDescriptor entries (68B each).
        let inst_buf = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let mut inst0 = [0u32; 17];
        // Column-major 4x3: scale (2, 3, 4) + translation (5, 6, 7)
        inst0[0] = 2.0f32.to_bits();
        inst0[4] = 3.0f32.to_bits();
        inst0[8] = 4.0f32.to_bits();
        inst0[9] = 5.0f32.to_bits();
        inst0[10] = 6.0f32.to_bits();
        inst0[11] = 7.0f32.to_bits();
        inst0[12] = 0x5; // options
        inst0[13] = 0xAA; // mask
        inst0[14] = 0x0123; // iftOffset
        inst0[15] = 0; // real_blas
        inst0[16] = 0x9F01_2345; // full 32-bit userID

        let mut inst1 = [0u32; 17];
        inst1[0] = 1.0f32.to_bits();
        inst1[4] = 1.0f32.to_bits();
        inst1[8] = 1.0f32.to_bits();
        inst1[13] = 0xFF;
        inst1[15] = 1; // null_blas
        inst1[16] = 0x1234_5678;

        let dst = object::body::<resource::Buffer>(inst_buf).inner.contents.cast::<u32>();
        std::ptr::copy_nonoverlapping(inst0.as_ptr(), dst, 17);
        std::ptr::copy_nonoverlapping(inst1.as_ptr(), dst.add(17), 17);

        // 3) Verify GPU instance-converter shader matches CPU reference bit-for-bit.
        let blas_addrs = [real_addr, 0u64];
        let blas_tbl_buf = gpu.create_buffer(16).expect("blas table buffer");
        std::ptr::copy_nonoverlapping(
            blas_addrs.as_ptr().cast::<u8>(),
            blas_tbl_buf.contents,
            16,
        );
        let vk_out_buf = gpu.create_buffer(128).expect("vk instance output buffer");
        let converter =
            crate::accel::InstanceConverter::get_or_init(gpu).expect("instance converter pipeline");
        let inst_vk = object::body::<resource::Buffer>(inst_buf).inner.buffer;
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let desc_pool = gpu
            .device
            .create_descriptor_pool(&pool_info, None)
            .expect("descriptor pool");
        let set_layouts = [converter.set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&set_layouts);
        let set = gpu
            .device
            .allocate_descriptor_sets(&alloc_info)
            .expect("allocate descriptor set")[0];
        let src_info = vk::DescriptorBufferInfo::default()
            .buffer(inst_vk)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let blas_info = vk::DescriptorBufferInfo::default()
            .buffer(blas_tbl_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let dst_info = vk::DescriptorBufferInfo::default()
            .buffer(vk_out_buf.buffer)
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
        gpu.device.update_descriptor_sets(&writes, &[]);
        let push = crate::accel::ConvertInstancesPush {
            count: 2,
            src_stride_words: 17,
            src_word_offset: 0,
            has_user_id: 1,
            blas_count: 2,
        };
        gpu.one_shot_owned((), |dev, cb, ()| {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, converter.pipeline);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                converter.pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                cb,
                converter.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push.as_bytes(),
            );
            dev.cmd_dispatch(cb, 1, 1, 1);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        })
        .expect("run instance converter");
        gpu.device.destroy_descriptor_pool(desc_pool, None);

        let gpu_words = std::slice::from_raw_parts(vk_out_buf.contents.cast::<u32>(), 32);
        let expected0 = convert_mtl_instance_to_vk(&inst0, true, &blas_addrs);
        let expected1 = convert_mtl_instance_to_vk(&inst1, true, &blas_addrs);
        assert_eq!(&gpu_words[0..16], &expected0, "instance 0 GPU vs CPU mismatch");
        assert_eq!(&gpu_words[16..32], &expected1, "instance 1 GPU vs CPU mismatch");
        gpu.destroy_buffer(vk_out_buf);
        gpu.destroy_buffer(blas_tbl_buf);

        // 4) Build the full TLAS via the Metal acceleration structure encoder.
        let blas_arr = ns_array(&[real_blas, null_blas]);
        let tlas_desc = send(
            send(
                class_id(c"MTLInstanceAccelerationStructureDescriptor"),
                "alloc",
            ),
            "init",
        );
        send_with_object(tlas_desc, "setInstanceDescriptorBuffer:", inst_buf);
        send_number(tlas_desc, "setInstanceDescriptorBufferOffset:", 0);
        send_number(tlas_desc, "setInstanceDescriptorStride:", 68);
        send_number(tlas_desc, "setInstanceCount:", 2);
        send_number(
            tlas_desc,
            "setInstanceDescriptorType:",
            MTL_INSTANCE_DESCRIPTOR_TYPE_USER_ID,
        );
        send_with_object(tlas_desc, "setInstancedAccelerationStructures:", blas_arr);
        objc::arc::release(blas_arr);

        let tlas_sizes = query_accel_sizes(device, tlas_desc);
        assert!(tlas_sizes.acceleration_structure_size > 0);
        let tlas = alloc_accel(device, tlas_sizes.acceleration_structure_size);
        let tlas_scratch = new_buffer(
            device,
            null_mut(),
            tlas_sizes.build_scratch_buffer_size.max(256) as usize,
            MTL_STORAGE_MODE_SHARED << 4,
        );

        let cmd2 = send(queue, "commandBuffer");
        let enc2 = send(cmd2, "accelerationStructureCommandEncoder");
        build_fn(enc2, build_sel, tlas, tlas_desc, tlas_scratch, 0);
        send_void(enc2, "endEncoding");
        send_void(cmd2, "commit");
        send_void(cmd2, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd2, "status"), 4);

        let tlas_id = send_number_result(tlas, "gpuResourceID");
        assert_ne!(tlas_id, 0, "built TLAS must report non-zero gpuResourceID");
        assert_eq!(
            tlas_id,
            object::body_ref::<crate::accel::AccelerationStructure>(tlas).real_device_address()
        );

        for obj in [
            tlas_scratch,
            tlas,
            tlas_desc,
            inst_buf,
            queue,
            null_blas,
            empty_prim,
            blas_scratch,
            real_blas,
            prim,
            vb,
            ib,
        ] {
            objc::arc::release(obj);
        }
    }
}

#[test]
fn linked_functions_intersection_function_descriptor_and_ift_gpu_buffer() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "1")]);
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");

    let src = "
        kernel void main_k(device uint* out [[buffer(0)]]) { out[0] = 1; }
        kernel void isect_a(device uint* out [[buffer(0)]]) { out[0] = 2; }
        kernel void isect_b(device uint* out [[buffer(0)]]) { out[0] = 3; }
    ";
    let library = source_library(device, src);
    assert!(!library.is_null());

    // SAFETY: live Metal objects and registered selectors.
    unsafe {
        let pool = objc::arc::pool_push();

        // Lookup functions using both standard and MTLIntersectionFunctionDescriptor.
        let (lookup, lookup_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id>(
            library,
            "newFunctionWithDescriptor:error:",
        );
        let make_isect_fn = |fname: &str| -> Id {
            let d = send(
                class_id(c"MTLIntersectionFunctionDescriptor"),
                "functionDescriptor",
            );
            let s = foundation::string::from_str(fname);
            send_with_object(d, "setName:", s);
            objc::arc::release(s);
            let (copy_fn, copy_sel) =
                method::<unsafe extern "C" fn(Id, Sel, *mut std::ffi::c_void) -> Id>(
                    d,
                    "copyWithZone:",
                );
            let copied = copy_fn(d, copy_sel, null_mut());
            assert!(object::is_kind(
                copied,
                c"MTLIntersectionFunctionDescriptor"
            ));
            let mut err = null_mut();
            let f = lookup(library, lookup_sel, copied, &mut err);
            assert!(!f.is_null() && err.is_null());
            objc::arc::release(copied);
            f
        };

        let main_fn = make_isect_fn("main_k");
        let fn_a = make_isect_fn("isect_a");
        let fn_b = make_isect_fn("isect_b");

        // Verify RosemaryMTLFunction label / setLabel: round-trip.
        assert!(send(fn_a, "label").is_null());
        let lbl = foundation::string::from_str("cycles_isect_a");
        send_with_object(fn_a, "setLabel:", lbl);
        assert_eq!(nsstring_to_string(send(fn_a, "label")), "cycles_isect_a");
        objc::arc::release(lbl);

        // Build MTLLinkedFunctions and attach to MTLComputePipelineDescriptor.
        let linked = send(class_id(c"MTLLinkedFunctions"), "linkedFunctions");
        let fn_arr = ns_array(&[fn_a, fn_b]);
        send_with_object(linked, "setFunctions:", fn_arr);
        assert_eq!(send(linked, "functions"), fn_arr);
        objc::arc::release(fn_arr);

        let pipe_desc = send(
            send(class_id(c"MTLComputePipelineDescriptor"), "alloc"),
            "init",
        );
        send_with_object(pipe_desc, "setComputeFunction:", main_fn);
        send_with_object(pipe_desc, "setLinkedFunctions:", linked);
        send_number(pipe_desc, "setMaxCallStackDepth:", 4);
        assert_eq!(send(pipe_desc, "linkedFunctions"), linked);
        assert_eq!(send_number_result(pipe_desc, "maxCallStackDepth"), 4);

        let (create_pipe, create_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, u64, *mut Id, *mut Id) -> Id>(
                device,
                "newComputePipelineStateWithDescriptor:options:reflection:error:",
            );
        let mut error = null_mut();
        let pipeline = create_pipe(device, create_sel, pipe_desc, 0, null_mut(), &mut error);
        assert!(!pipeline.is_null() && error.is_null());

        // Function handles have deterministic 1-based pipeline-local IDs.
        let (get_handle, handle_sel) = method::<unsafe extern "C" fn(Id, Sel, Id) -> Id>(
            pipeline,
            "functionHandleWithFunction:",
        );
        let h_a = get_handle(pipeline, handle_sel, fn_a);
        let h_b = get_handle(pipeline, handle_sel, fn_b);
        assert!(!h_a.is_null() && !h_b.is_null());
        assert_eq!(nsstring_to_string(send(h_a, "name")), "isect_a");
        assert_eq!(nsstring_to_string(send(h_b, "name")), "isect_b");
        assert_eq!(send_number_result(h_a, "device"), device as u64);
        let id_a = object::body_ref::<FunctionHandle>(h_a).function_id;
        let id_b = object::body_ref::<FunctionHandle>(h_b).function_id;
        assert_eq!(id_a, metal_translate::intersection_fn_id("isect_a"));
        assert_eq!(id_b, metal_translate::intersection_fn_id("isect_b"));

        // Create MTLIntersectionFunctionTable and populate functions + buffers.
        let ift_desc = send(
            class_id(c"MTLIntersectionFunctionTableDescriptor"),
            "intersectionFunctionTableDescriptor",
        );
        send_number(ift_desc, "setFunctionCount:", 8);
        let (new_ift, new_ift_sel) = method::<unsafe extern "C" fn(Id, Sel, Id) -> Id>(
            pipeline,
            "newIntersectionFunctionTableWithDescriptor:",
        );
        let ift = new_ift(pipeline, new_ift_sel, ift_desc);
        assert!(!ift.is_null());
        assert_eq!(
            send_number_result(ift, "allocatedSize"),
            size_of::<RosemaryIft>() as u64
        );
        if gpu.buffer_device_address {
            assert_ne!(send_number_result(ift, "gpuResourceID"), 0);
        }

        let buf0 = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let buf1 = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let (set_fn, set_fn_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, u64)>(
            ift,
            "setFunction:atIndex:",
        );
        let (set_fns, set_fns_sel) =
            method::<unsafe extern "C" fn(Id, Sel, *const Id, NSRange)>(
                ift,
                "setFunctions:withRange:",
            );
        let (set_buf, set_buf_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, u64, u64)>(
            ift,
            "setBuffer:offset:atIndex:",
        );
        let (set_bufs, set_bufs_sel) =
            method::<unsafe extern "C" fn(Id, Sel, *const Id, *const u64, NSRange)>(
                ift,
                "setBuffers:offsets:withRange:",
            );

        set_fn(ift, set_fn_sel, h_a, 0);
        let pair_handles = [h_b, h_a];
        set_fns(
            ift,
            set_fns_sel,
            pair_handles.as_ptr(),
            NSRange {
                location: 2,
                length: 2,
            },
        );
        set_buf(ift, set_buf_sel, buf0, 32, 0);
        let pair_bufs = [buf1, null_mut()];
        let pair_offs = [64u64, 0u64];
        set_bufs(
            ift,
            set_bufs_sel,
            pair_bufs.as_ptr(),
            pair_offs.as_ptr(),
            NSRange {
                location: 1,
                length: 2,
            },
        );

        // Verify the 128-byte RosemaryIft GPU buffer contents directly.
        let ift_body = object::body_ref::<IntersectionFunctionTable>(ift);
        let gpu_ift = ift_body.read_gpu_ift();
        assert_eq!(gpu_ift.fn_ids[0], id_a);
        assert_eq!(gpu_ift.fn_ids[1], 0);
        assert_eq!(gpu_ift.fn_ids[2], id_b);
        assert_eq!(gpu_ift.fn_ids[3], id_a);
        if gpu.buffer_device_address {
            let b0 = send_number_result(buf0, "gpuAddress");
            let b1 = send_number_result(buf1, "gpuAddress");
            assert_eq!(gpu_ift.buffers[0], b0 + 32);
            assert_eq!(gpu_ift.buffers[1], b1 + 64);
            assert_eq!(gpu_ift.buffers[2], 0);
        }

        // Release caller's buffer refs before IFT dealloc to verify IFT retained them.
        objc::arc::release(buf0);
        objc::arc::release(buf1);
        objc::arc::release(ift);
        objc::arc::release(pipeline);
        objc::arc::release(pipe_desc);
        objc::arc::release(main_fn);
        objc::arc::release(fn_a);
        objc::arc::release(fn_b);
        objc::arc::pool_pop(pool);
        objc::arc::release(library);
    }
}

#[test]
fn encoder_use_resource_retains_accel_structure_and_ift_until_completion() {
    isolate_metal_fixture!(&[("ROSEMARY_METAL_RAYTRACING", "1")]);
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if gpu.raytracing.is_none() {
        return;
    }

    let library = source_library(device, TEST_KERNEL);
    assert!(!library.is_null());

    // SAFETY: live Metal objects and registered selectors.
    unsafe {
        let func = new_function_with_name(
            library,
            null_mut(),
            foundation::string::from_str("clear"),
        );
        let mut err = null_mut();
        let pipeline = new_compute_pipeline(device, null_mut(), func, &mut err);
        assert!(!pipeline.is_null());

        let blas = alloc_accel(device, 256);
        let ift_desc = send(
            class_id(c"MTLIntersectionFunctionTableDescriptor"),
            "intersectionFunctionTableDescriptor",
        );
        let (new_ift, new_ift_sel) = method::<unsafe extern "C" fn(Id, Sel, Id) -> Id>(
            pipeline,
            "newIntersectionFunctionTableWithDescriptor:",
        );
        let ift = new_ift(pipeline, new_ift_sel, ift_desc);
        assert!(!blas.is_null() && !ift.is_null());

        let queue = new_command_queue(device, null_mut());
        let cmd = send(queue, "commandBuffer");

        // Retain via acceleration structure encoder useResource:usage:.
        let as_enc = send(cmd, "accelerationStructureCommandEncoder");
        let (as_use, as_use_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, u64)>(as_enc, "useResource:usage:");
        as_use(as_enc, as_use_sel, blas, 1);
        send_void(as_enc, "endEncoding");

        // Retain via compute encoder useResources:count:usage:.
        let c_enc = send(cmd, "computeCommandEncoder");
        let (c_uses, c_uses_sel) = method::<unsafe extern "C" fn(Id, Sel, *const Id, u64, u64)>(
            c_enc,
            "useResources:count:usage:",
        );
        let resources = [blas, ift];
        c_uses(c_enc, c_uses_sel, resources.as_ptr(), 2, 1);
        send_void(c_enc, "endEncoding");

        assert!(send_number_result(blas, "retainCount") >= 2);
        assert!(send_number_result(ift, "retainCount") >= 2);

        // Drop guest references before committing; command buffer keeps them alive.
        objc::arc::release(blas);
        objc::arc::release(ift);

        send_void(cmd, "commit");
        send_void(cmd, "waitUntilCompleted");
        assert_eq!(send_number_result(cmd, "status"), 4);

        objc::arc::release(queue);
        objc::arc::release(pipeline);
        objc::arc::release(func);
        objc::arc::release(library);
    }
}
