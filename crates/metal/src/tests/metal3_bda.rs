use super::*;
use crate::constants::{MTL_STORAGE_MODE_MANAGED, MTL_STORAGE_MODE_PRIVATE, MTL_STORAGE_MODE_SHARED};
use crate::pipeline::{
    ComputeAbi, ComputePipeline, PsbPushConstants, WORKGROUP_MEM_SPEC_ID,
    bucket_workgroup_mem_u32_count,
};
use ash::vk;
use std::ptr::null_mut;

unsafe fn nsstring_to_string(ns: Id) -> String {
    assert!(!ns.is_null());
    String::from_utf8(unsafe { foundation::string::bytes(ns) }).expect("utf8 NSString")
}

unsafe fn is_argument_live(token: u64, kind: argument::Kind, gpu: &gpu::Gpu) -> bool {
    match argument::resolve(token, kind, gpu) {
        Some(id) => {
            objc::arc::release(id);
            true
        }
        None => false,
    }
}

#[test]
fn psb_push_constants_abi_layout_matches_contract() {
    assert_eq!(std::mem::size_of::<PsbPushConstants>(), 48);
    assert_eq!(std::mem::offset_of!(PsbPushConstants, buffers), 0);
    assert_eq!(std::mem::offset_of!(PsbPushConstants, grid_size), 32);
    assert_eq!(std::mem::offset_of!(PsbPushConstants, flags), 44);

    let push = PsbPushConstants {
        buffers: [
            0x0102_0304_0506_0708,
            0x1112_1314_1516_1718,
            0x2122_2324_2526_2728,
            0x3132_3334_3536_3738,
        ],
        grid_size: [123, 456, 789],
        flags: 1,
    };
    let bytes = push.as_bytes();
    assert_eq!(bytes.len(), 48);
    assert_eq!(
        u64::from_ne_bytes(bytes[0..8].try_into().unwrap()),
        0x0102_0304_0506_0708
    );
    assert_eq!(
        u64::from_ne_bytes(bytes[24..32].try_into().unwrap()),
        0x3132_3334_3536_3738
    );
    assert_eq!(u32::from_ne_bytes(bytes[32..36].try_into().unwrap()), 123);
    assert_eq!(u32::from_ne_bytes(bytes[36..40].try_into().unwrap()), 456);
    assert_eq!(u32::from_ne_bytes(bytes[40..44].try_into().unwrap()), 789);
    assert_eq!(u32::from_ne_bytes(bytes[44..48].try_into().unwrap()), 1);
}

#[test]
fn workgroup_memory_bucketing_avoids_churn_and_respects_device_cap() {
    const MAX_SHARED: u32 = 32 * 1024; // 32 KiB -> 8192 u32s
    assert_eq!(WORKGROUP_MEM_SPEC_ID, 3);
    assert_eq!(bucket_workgroup_mem_u32_count(0, MAX_SHARED), 0);
    // Minimum non-zero bucket is 1024 bytes (256 u32s).
    assert_eq!(bucket_workgroup_mem_u32_count(1, MAX_SHARED), 256);
    assert_eq!(bucket_workgroup_mem_u32_count(512, MAX_SHARED), 256);
    assert_eq!(bucket_workgroup_mem_u32_count(1024, MAX_SHARED), 256);
    // Power-of-two bucketing above 1024 bytes.
    assert_eq!(bucket_workgroup_mem_u32_count(1025, MAX_SHARED), 512);
    assert_eq!(bucket_workgroup_mem_u32_count(2048, MAX_SHARED), 512);
    assert_eq!(bucket_workgroup_mem_u32_count(3000, MAX_SHARED), 1024);
    assert_eq!(bucket_workgroup_mem_u32_count(4096, MAX_SHARED), 1024);
    assert_eq!(bucket_workgroup_mem_u32_count(16_384, MAX_SHARED), 4096);
    // Capped at maxComputeSharedMemorySize / 4.
    assert_eq!(bucket_workgroup_mem_u32_count(65_536, MAX_SHARED), 8192);
    assert_eq!(bucket_workgroup_mem_u32_count(u64::MAX, MAX_SHARED), 8192);
    assert_eq!(bucket_workgroup_mem_u32_count(1024, 0), 0);
}

#[test]
fn bindless_static_sampler_order_matches_cycles_metal_samplers() {
    assert_eq!(gpu::MAX_BINDLESS_TEXTURES, 16_384);
    let expected = [
        (vk::SamplerAddressMode::REPEAT, vk::Filter::NEAREST),
        (vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::Filter::NEAREST),
        (vk::SamplerAddressMode::CLAMP_TO_BORDER, vk::Filter::NEAREST),
        (vk::SamplerAddressMode::MIRRORED_REPEAT, vk::Filter::NEAREST),
        (vk::SamplerAddressMode::REPEAT, vk::Filter::LINEAR),
        (vk::SamplerAddressMode::CLAMP_TO_EDGE, vk::Filter::LINEAR),
        (vk::SamplerAddressMode::CLAMP_TO_BORDER, vk::Filter::LINEAR),
        (vk::SamplerAddressMode::MIRRORED_REPEAT, vk::Filter::LINEAR),
    ];
    assert_eq!(gpu::STATIC_SAMPLER_SPECS, expected);
}

#[test]
fn function_descriptor_and_library_new_function_with_descriptor_work() {
    isolate_metal_fixture!();
    let symbols = data_symbols();
    let desc_class_addr = symbols
        .iter()
        .find(|(name, _)| name == "_OBJC_CLASS_$_MTLFunctionDescriptor")
        .expect("MTLFunctionDescriptor is exported")
        .1;

    let device = device_for_tests();
    let src = "
        constant uint scale [[function_constant(0)]];
        kernel void scaled_write(device uint* out [[buffer(0)]]) {
            out[0] = scale;
        }
    ";
    let library = source_library(device, src);
    assert!(!library.is_null());

    // SAFETY: live objects and registered selectors.
    unsafe {
        let pool = objc::arc::pool_push();
        let desc = send(desc_class_addr as Id, "functionDescriptor");
        assert!(!desc.is_null());
        assert!(send(desc, "name").is_null());
        assert!(send(desc, "specializedName").is_null());
        assert!(send(desc, "constantValues").is_null());
        assert_eq!(send_number_result(desc, "options"), 0);

        let name = foundation::string::from_str("scaled_write");
        let spec_name = foundation::string::from_str("scaled_write_x7");
        send_with_object(desc, "setName:", name);
        send_with_object(desc, "setSpecializedName:", spec_name);
        send_number(desc, "setOptions:", 1);

        let constants_class =
            objc::class::ptr(objc::class::lookup(c"MTLFunctionConstantValues").unwrap()) as Id;
        let constants = send(send(constants_class, "alloc"), "init");
        let val: u32 = 7;
        let (set_const, set_const_sel) =
            method::<unsafe extern "C" fn(Id, Sel, *const std::ffi::c_void, u64, u64)>(
                constants,
                "setConstantValue:type:atIndex:",
            );
        set_const(
            constants,
            set_const_sel,
            std::ptr::from_ref(&val).cast(),
            metal_translate::MTL_DATA_TYPE_UINT,
            0,
        );
        send_with_object(desc, "setConstantValues:", constants);

        // `copyWithZone:` produces an independent copy preserving all fields.
        let (copy_fn, copy_sel) =
            method::<unsafe extern "C" fn(Id, Sel, *mut std::ffi::c_void) -> Id>(
                desc,
                "copyWithZone:",
            );
        let copy = copy_fn(desc, copy_sel, null_mut());
        assert!(!copy.is_null());
        assert_ne!(copy, desc);
        assert_eq!(nsstring_to_string(send(copy, "name")), "scaled_write");
        assert_eq!(
            nsstring_to_string(send(copy, "specializedName")),
            "scaled_write_x7"
        );
        assert_eq!(send_number_result(copy, "options"), 1);

        // Lookup via `-[MTLLibrary newFunctionWithDescriptor:error:]`.
        let (lookup, lookup_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id>(
            library,
            "newFunctionWithDescriptor:error:",
        );
        let mut error = null_mut();
        let function = lookup(library, lookup_sel, copy, &mut error);
        assert!(
            !function.is_null(),
            "newFunctionWithDescriptor:error: should succeed"
        );
        assert!(error.is_null());
        assert_eq!(
            nsstring_to_string(send(function, "name")),
            "scaled_write_x7",
            "specializedName overrides the function's reported name"
        );

        // Missing function name returns null and sets NSError.
        let empty = send(desc_class_addr as Id, "functionDescriptor");
        let mut err2 = null_mut();
        let bad = lookup(library, lookup_sel, empty, &mut err2);
        assert!(bad.is_null());
        assert!(!err2.is_null());

        objc::arc::release(function);
        objc::arc::release(copy);
        objc::arc::release(constants);
        objc::arc::release(spec_name);
        objc::arc::release(name);
        objc::arc::pool_pop(pool);
        objc::arc::release(library);
        objc::arc::release(device);
    }
}

#[test]
fn buffer_gpu_address_covers_shared_private_managed_host_pages_and_placed_heaps() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if !gpu.buffer_device_address {
        eprintln!("skipping BDA assertions: Vulkan device lacks bufferDeviceAddress");
        return;
    }

    // SAFETY: live device and registered selectors.
    unsafe {
        let shared = new_buffer(device, null_mut(), 4096, MTL_STORAGE_MODE_SHARED << 4);
        let private = new_buffer(device, null_mut(), 4096, MTL_STORAGE_MODE_PRIVATE << 4);
        let managed = new_buffer(device, null_mut(), 4096, MTL_STORAGE_MODE_MANAGED << 4);
        // >= 1 MiB shared buffer exercises the `HostPages` whole-buffer import path
        // on devices with `VK_EXT_external_memory_host`.
        let large_host = new_buffer(device, null_mut(), 2 << 20, MTL_STORAGE_MODE_SHARED << 4);
        for buf in [shared, private, managed, large_host] {
            assert!(!buf.is_null());
            let addr1 = send_number_result(buf, "gpuAddress");
            let addr2 = send_number_result(buf, "gpuAddress");
            assert_ne!(addr1, 0, "gpuAddress must be non-zero when BDA is enabled");
            assert_eq!(addr1, addr2, "gpuAddress must remain stable across calls");
        }

        // Placed buffers in the same placement heap at offsets 0 and 4096 must
        // report distinct device addresses differing by exactly 4096 bytes.
        let heap_desc = send(
            send(
                objc::class::ptr(objc::class::lookup(c"MTLHeapDescriptor").unwrap()) as Id,
                "alloc",
            ),
            "init",
        );
        send_number(heap_desc, "setSize:", 1 << 20);
        send_number(heap_desc, "setType:", 1); // MTLHeapTypePlacement
        send_number(heap_desc, "setStorageMode:", MTL_STORAGE_MODE_PRIVATE);
        let heap = new_heap(device, null_mut(), heap_desc);
        assert!(!heap.is_null());
        let (place, place_sel) = method::<unsafe extern "C" fn(Id, Sel, u64, u64, u64) -> Id>(
            heap,
            "newBufferWithLength:options:offset:",
        );
        let placed0 = place(heap, place_sel, 4096, MTL_STORAGE_MODE_PRIVATE << 4, 0);
        let placed4k = place(heap, place_sel, 4096, MTL_STORAGE_MODE_PRIVATE << 4, 4096);
        assert!(!placed0.is_null() && !placed4k.is_null());
        let a0 = send_number_result(placed0, "gpuAddress");
        let a4k = send_number_result(placed4k, "gpuAddress");
        assert_ne!(a0, 0);
        assert_eq!(
            a4k.wrapping_sub(a0),
            4096,
            "placed heap buffer gpuAddress must include its heap offset"
        );

        for obj in [
            placed0, placed4k, heap, heap_desc, large_host, managed, private, shared,
        ] {
            objc::arc::release(obj);
        }
    }
}

#[test]
fn texture_gpu_resource_id_allocates_unique_slots_matches_arguments_and_recycles() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if !gpu.bindless_textures {
        eprintln!("skipping bindless assertions: Vulkan device lacks descriptor indexing");
        return;
    }

    let make_tex = || {
        resource::new_texture(
            gpu,
            resource::TextureDescriptor {
                texture_type: MTL_TEXTURE_TYPE_2D,
                pixel_format: MTL_PIXEL_FORMAT_RGBA8_UNORM,
                width: 16,
                height: 16,
                depth: 1,
                mipmap_level_count: 1,
                sample_count: 1,
                array_length: 1,
                storage_mode: MTL_STORAGE_MODE_SHARED,
                usage: gpu::USAGE_SHADER_READ,
            },
        )
    };

    // SAFETY: live textures and registered selectors.
    unsafe {
        let tex_a = make_tex();
        let tex_b = make_tex();
        assert!(!tex_a.is_null() && !tex_b.is_null());

        let id_a = send_number_result(tex_a, "gpuResourceID");
        let id_a_again = send_number_result(tex_a, "gpuResourceID");
        let id_b = send_number_result(tex_b, "gpuResourceID");

        assert!(id_a >= 1 && id_a < u64::from(gpu.bindless_capacity()));
        assert_eq!(id_a, id_a_again, "gpuResourceID must be stable");
        assert!(id_b >= 1 && id_b < u64::from(gpu.bindless_capacity()));
        assert_ne!(id_a, id_b, "distinct textures must receive distinct slots");

        // Argument encoder registration must reuse the bindless slot token so
        // Metal 2 argument buffers and Metal 3 bindless shaders see the same ID.
        let arg_token_a = object::body_ref::<resource::Texture>(tex_a)
            .argument
            .register_with(tex_a, argument::Kind::Texture, gpu, Some(id_a));
        assert_eq!(arg_token_a, id_a);
        let resolved_a = argument::resolve(arg_token_a, argument::Kind::Texture, gpu);
        assert_eq!(resolved_a, Some(tex_a));
        if let Some(id) = resolved_a {
            objc::arc::release(id);
        }

        // Releasing tex_a retires its slot (and flushes any pending deferred
        // layout/zero-fill batch for tex_a). Drain the queue via a completed
        // command buffer, then reclaim and verify `id_a` is recycled.
        objc::arc::release(tex_a);
        assert!(!is_argument_live(arg_token_a, argument::Kind::Texture, gpu));
        let queue = new_command_queue(device, null_mut());
        let cmd = send(queue, "commandBuffer");
        send_void(cmd, "commit");
        send_void(cmd, "waitUntilCompleted");
        objc::arc::release(queue);
        gpu.reclaim_bindless_slots();

        let tex_c = make_tex();
        assert!(!tex_c.is_null());
        let id_c = send_number_result(tex_c, "gpuResourceID");
        assert_eq!(
            id_c, id_a,
            "retired bindless slot should be recycled once GPU work has completed"
        );

        objc::arc::release(tex_c);
        objc::arc::release(tex_b);
    }
}

#[test]
fn use_resource_and_use_heap_retain_objects_until_command_buffer_completion() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");

    // SAFETY: live Metal objects and registered selectors.
    unsafe {
        let queue = new_command_queue(device, null_mut());
        let command = send(queue, "commandBuffer");
        let encoder = send(command, "computeCommandEncoder");

        // Create buffers and register argument tokens to observe exact dealloc timing.
        let b1 = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let b2 = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let b3 = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let b4 = new_buffer(device, null_mut(), 256, MTL_STORAGE_MODE_SHARED << 4);
        let tok1 = object::body_ref::<resource::Buffer>(b1)
            .argument
            .register(b1, argument::Kind::Buffer, gpu);
        let tok2 = object::body_ref::<resource::Buffer>(b2)
            .argument
            .register(b2, argument::Kind::Buffer, gpu);
        let tok3 = object::body_ref::<resource::Buffer>(b3)
            .argument
            .register(b3, argument::Kind::Buffer, gpu);
        let tok4 = object::body_ref::<resource::Buffer>(b4)
            .argument
            .register(b4, argument::Kind::Buffer, gpu);

        // Create a placement heap to observe retention via Weak<Placement>.
        let heap_desc = send(
            send(
                objc::class::ptr(objc::class::lookup(c"MTLHeapDescriptor").unwrap()) as Id,
                "alloc",
            ),
            "init",
        );
        send_number(heap_desc, "setSize:", 64 * 1024);
        send_number(heap_desc, "setType:", 1);
        send_number(heap_desc, "setStorageMode:", MTL_STORAGE_MODE_PRIVATE);
        let heap = new_heap(device, null_mut(), heap_desc);
        let placement_weak = resource::placement_of(heap).expect("placement heap");

        // Exercise all four useResource* selectors plus useHeap:.
        let (use_res, use_res_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, u64)>(encoder, "useResource:usage:");
        use_res(encoder, use_res_sel, b1, 1);

        let (use_res_stages, use_res_stages_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, u64, u64)>(
                encoder,
                "useResource:usage:stages:",
            );
        use_res_stages(encoder, use_res_stages_sel, b2, 1, 1);

        let (use_res_arr, use_res_arr_sel) =
            method::<unsafe extern "C" fn(Id, Sel, *const Id, u64, u64)>(
                encoder,
                "useResources:count:usage:",
            );
        let pair_a = [b3, null_mut()];
        use_res_arr(encoder, use_res_arr_sel, pair_a.as_ptr(), 2, 1);

        let (use_res_arr_stages, use_res_arr_stages_sel) =
            method::<unsafe extern "C" fn(Id, Sel, *const Id, u64, u64, u64)>(
                encoder,
                "useResources:count:usage:stages:",
            );
        let pair_b = [b4];
        use_res_arr_stages(encoder, use_res_arr_stages_sel, pair_b.as_ptr(), 1, 3, 2);

        send_with_object(encoder, "useHeap:", heap);

        // Drop the guest's own references BEFORE endEncoding / commit.
        for obj in [b1, b2, b3, b4, heap, heap_desc] {
            objc::arc::release(obj);
        }

        // Everything must still be alive because the command buffer retains them.
        assert!(
            is_argument_live(tok1, argument::Kind::Buffer, gpu),
            "b1 must stay alive"
        );
        assert!(
            is_argument_live(tok2, argument::Kind::Buffer, gpu),
            "b2 must stay alive"
        );
        assert!(
            is_argument_live(tok3, argument::Kind::Buffer, gpu),
            "b3 must stay alive"
        );
        assert!(
            is_argument_live(tok4, argument::Kind::Buffer, gpu),
            "b4 must stay alive"
        );
        assert!(
            placement_weak.upgrade().is_some(),
            "heap must stay alive until GPU completion"
        );

        send_void(encoder, "endEncoding");
        send_void(command, "commit");
        send_void(command, "waitUntilCompleted");

        // After completion, the command buffer has released its retained handles.
        assert!(
            !is_argument_live(tok1, argument::Kind::Buffer, gpu),
            "b1 released after completion"
        );
        assert!(
            !is_argument_live(tok2, argument::Kind::Buffer, gpu),
            "b2 released after completion"
        );
        assert!(
            !is_argument_live(tok3, argument::Kind::Buffer, gpu),
            "b3 released after completion"
        );
        assert!(
            !is_argument_live(tok4, argument::Kind::Buffer, gpu),
            "b4 released after completion"
        );
        assert!(
            placement_weak.upgrade().is_none(),
            "heap released after completion"
        );

        objc::arc::release(queue);
    }
}

/// Build a minimal valid SPIR-V 1.5 PhysicalStorageBuffer64 compute shader:
///
/// - Push constants (`48` bytes): `buffers: [u64; 4]` (0), `grid_size: uvec3` (32), `flags: u32` (44)
/// - SpecId 0, 1, 2: `WorkgroupSize` (x, y, z)
/// - SpecId 3: `tg_len` (default 1), used as length of `Workgroup` array `uint wg[tg_len]`
/// - Behaviour:
///   - If `(flags & 1) != 0 && gid.x >= grid_size.x`: return early
///   - Writes `((flags & 1) << 16) | (gid.x + 1)` to `((uint*)buffers[0])[gid.x]`
///   - On `gid.x == 0`, writes `wg[0] = tg_len` and reads it back into `((uint*)buffers[1])[0]`,
///     plus `grid_size.x` into `[1]` and `flags` into `[2]`.
fn minimal_psb_compute_spirv() -> Vec<u32> {
    let mut words = Vec::new();
    let push = |w: &mut Vec<u32>, op: u16, ops: &[u32]| {
        let count = (1 + ops.len()) as u32;
        w.push((count << 16) | u32::from(op));
        w.extend_from_slice(ops);
    };
    let push_str = |w: &mut Vec<u32>, s: &str| {
        let bytes = s.as_bytes();
        let mut i = 0;
        while i <= bytes.len() {
            let mut chunk = [0u8; 4];
            for j in 0..4 {
                if i + j < bytes.len() {
                    chunk[j] = bytes[i + j];
                }
            }
            w.push(u32::from_le_bytes(chunk));
            i += 4;
        }
    };

    // IDs
    const ID_VOID: u32 = 1;
    const ID_FN_VOID: u32 = 2;
    const ID_U32: u32 = 3;
    const ID_U64: u32 = 4;
    const ID_BOOL: u32 = 5;
    const ID_V3U32: u32 = 6;
    const ID_C4_U32: u32 = 7;
    const ID_ARR_U64_4: u32 = 8;
    const ID_PC_STRUCT: u32 = 9;
    const ID_PTR_PC_STRUCT: u32 = 10;
    const ID_VAR_PC: u32 = 11;
    const ID_PTR_IN_V3U32: u32 = 12;
    const ID_VAR_GID: u32 = 13;
    const ID_SPEC_X: u32 = 14;
    const ID_SPEC_Y: u32 = 15;
    const ID_SPEC_Z: u32 = 16;
    const ID_SPEC_TG: u32 = 17;
    const ID_WG_SIZE: u32 = 18;
    const ID_WG_ARR: u32 = 19;
    const ID_PTR_WG_ARR: u32 = 20;
    const ID_VAR_WG: u32 = 21;
    const ID_PTR_WG_U32: u32 = 22;
    const ID_U32_BOX: u32 = 23;
    const ID_PTR_PSB_BOX: u32 = 24;
    const ID_PTR_PSB_U32: u32 = 25;
    const ID_PTR_PC_U64: u32 = 26;
    const ID_PTR_PC_U32: u32 = 27;
    const ID_PTR_IN_U32: u32 = 28;
    const ID_C0_U32: u32 = 29;
    const ID_C1_U32: u32 = 30;
    const ID_C2_U32: u32 = 31;
    const ID_C16_U32: u32 = 32;
    const ID_C4_U64: u32 = 33;
    const ID_C8_U64: u32 = 34;
    const ID_C0_U64: u32 = 35;
    const ID_MAIN: u32 = 36;
    const ID_L_ENTRY: u32 = 37;
    const ID_L_CHECK: u32 = 38;
    const ID_L_RETURN: u32 = 39;
    const ID_L_BODY: u32 = 40;
    const ID_L_ZERO: u32 = 41;
    const ID_L_DONE: u32 = 42;
    const ID_GID_X_PTR: u32 = 43;
    const ID_GID_X: u32 = 44;
    const ID_FLAGS_PTR: u32 = 45;
    const ID_FLAGS: u32 = 46;
    const ID_FLAGS_BIT0: u32 = 47;
    const ID_EXACT: u32 = 48;
    const ID_GRID_X_PTR: u32 = 49;
    const ID_GRID_X: u32 = 50;
    const ID_OOB: u32 = 51;
    const ID_B0_PTR: u32 = 52;
    const ID_B0: u32 = 53;
    const ID_GID_U64: u32 = 54;
    const ID_BYTE_OFF: u32 = 55;
    const ID_DST0_ADDR: u32 = 56;
    const ID_DST0_BOX: u32 = 57;
    const ID_DST0_ELEM: u32 = 58;
    const ID_FLAG_HI: u32 = 59;
    const ID_GID_PLUS1: u32 = 60;
    const ID_OUT_VAL: u32 = 61;
    const ID_IS_ZERO: u32 = 62;
    const ID_B1_PTR: u32 = 63;
    const ID_B1: u32 = 64;
    const ID_B1_NONZERO: u32 = 65;
    const ID_L_WRITE_META: u32 = 66;
    const ID_WG0_PTR: u32 = 67;
    const ID_WG0_VAL: u32 = 68;
    const ID_M0_BOX: u32 = 69;
    const ID_M0_ELEM: u32 = 70;
    const ID_M1_ADDR: u32 = 71;
    const ID_M1_BOX: u32 = 72;
    const ID_M1_ELEM: u32 = 73;
    const ID_M2_ADDR: u32 = 74;
    const ID_M2_BOX: u32 = 75;
    const ID_M2_ELEM: u32 = 76;
    const BOUND: u32 = 77;

    // Header: magic, SPIR-V 1.5, generator 0, bound, schema 0
    words.extend_from_slice(&[0x0723_0203, 0x0001_0500, 0, BOUND, 0]);

    // Capabilities
    push(&mut words, 17, &[1]); // OpCapability Shader
    push(&mut words, 17, &[11]); // OpCapability Int64
    push(&mut words, 17, &[5347]); // OpCapability PhysicalStorageBufferAddresses

    // MemoryModel: PhysicalStorageBuffer64 (5348), GLSL450 (1)
    push(&mut words, 14, &[5348, 1]);

    // OpEntryPoint GLCompute(5) %main "main" %gl_gid %pc %wg
    {
        let mut ops = vec![5, ID_MAIN];
        push_str(&mut ops, "main");
        ops.extend_from_slice(&[ID_VAR_GID, ID_VAR_PC, ID_VAR_WG]);
        push(&mut words, 15, &ops);
    }

    // Decorations
    push(&mut words, 71, &[ID_VAR_GID, 11, 28]); // BuiltIn GlobalInvocationId
    push(&mut words, 71, &[ID_SPEC_X, 1, 0]); // SpecId 0
    push(&mut words, 71, &[ID_SPEC_Y, 1, 1]); // SpecId 1
    push(&mut words, 71, &[ID_SPEC_Z, 1, 2]); // SpecId 2
    push(&mut words, 71, &[ID_SPEC_TG, 1, 3]); // SpecId 3
    push(&mut words, 71, &[ID_WG_SIZE, 11, 25]); // BuiltIn WorkgroupSize
    push(&mut words, 71, &[ID_ARR_U64_4, 6, 8]); // ArrayStride 8
    push(&mut words, 71, &[ID_PC_STRUCT, 2]); // Block
    push(&mut words, 72, &[ID_PC_STRUCT, 0, 35, 0]); // Offset 0
    push(&mut words, 72, &[ID_PC_STRUCT, 1, 35, 32]); // Offset 32
    push(&mut words, 72, &[ID_PC_STRUCT, 2, 35, 44]); // Offset 44
    push(&mut words, 71, &[ID_U32_BOX, 2]); // Block
    push(&mut words, 72, &[ID_U32_BOX, 0, 35, 0]); // Offset 0

    // Types & Constants
    push(&mut words, 19, &[ID_VOID]); // OpTypeVoid
    push(&mut words, 33, &[ID_FN_VOID, ID_VOID]); // OpTypeFunction
    push(&mut words, 21, &[ID_U32, 32, 0]); // OpTypeInt 32 0
    push(&mut words, 21, &[ID_U64, 64, 0]); // OpTypeInt 64 0
    push(&mut words, 20, &[ID_BOOL]); // OpTypeBool
    push(&mut words, 23, &[ID_V3U32, ID_U32, 3]); // OpTypeVector
    push(&mut words, 43, &[ID_U32, ID_C4_U32, 4]); // OpConstant 4
    push(&mut words, 28, &[ID_ARR_U64_4, ID_U64, ID_C4_U32]); // OpTypeArray u64[4]
    push(&mut words, 30, &[ID_PC_STRUCT, ID_ARR_U64_4, ID_V3U32, ID_U32]); // OpTypeStruct
    push(&mut words, 32, &[ID_PTR_PC_STRUCT, 9, ID_PC_STRUCT]); // PushConstant(9)
    push(&mut words, 59, &[ID_PTR_PC_STRUCT, ID_VAR_PC, 9]); // OpVariable PushConstant
    push(&mut words, 32, &[ID_PTR_IN_V3U32, 1, ID_V3U32]); // Input(1)
    push(&mut words, 59, &[ID_PTR_IN_V3U32, ID_VAR_GID, 1]); // OpVariable Input

    // Spec constants
    push(&mut words, 50, &[ID_U32, ID_SPEC_X, 1]);
    push(&mut words, 50, &[ID_U32, ID_SPEC_Y, 1]);
    push(&mut words, 50, &[ID_U32, ID_SPEC_Z, 1]);
    push(&mut words, 50, &[ID_U32, ID_SPEC_TG, 1]);
    push(
        &mut words,
        51,
        &[ID_V3U32, ID_WG_SIZE, ID_SPEC_X, ID_SPEC_Y, ID_SPEC_Z],
    );

    // Workgroup memory sized by SpecId 3
    push(&mut words, 28, &[ID_WG_ARR, ID_U32, ID_SPEC_TG]);
    push(&mut words, 32, &[ID_PTR_WG_ARR, 4, ID_WG_ARR]); // Workgroup(4)
    push(&mut words, 59, &[ID_PTR_WG_ARR, ID_VAR_WG, 4]);
    push(&mut words, 32, &[ID_PTR_WG_U32, 4, ID_U32]);

    // PhysicalStorageBuffer(5349) pointer types
    push(&mut words, 30, &[ID_U32_BOX, ID_U32]);
    push(&mut words, 32, &[ID_PTR_PSB_BOX, 5349, ID_U32_BOX]);
    push(&mut words, 32, &[ID_PTR_PSB_U32, 5349, ID_U32]);

    // Access-chain pointer types
    push(&mut words, 32, &[ID_PTR_PC_U64, 9, ID_U64]);
    push(&mut words, 32, &[ID_PTR_PC_U32, 9, ID_U32]);
    push(&mut words, 32, &[ID_PTR_IN_U32, 1, ID_U32]);

    // Scalar constants
    push(&mut words, 43, &[ID_U32, ID_C0_U32, 0]);
    push(&mut words, 43, &[ID_U32, ID_C1_U32, 1]);
    push(&mut words, 43, &[ID_U32, ID_C2_U32, 2]);
    push(&mut words, 43, &[ID_U32, ID_C16_U32, 16]);
    push(&mut words, 43, &[ID_U64, ID_C4_U64, 4, 0]);
    push(&mut words, 43, &[ID_U64, ID_C8_U64, 8, 0]);
    push(&mut words, 43, &[ID_U64, ID_C0_U64, 0, 0]);

    // Function main
    push(&mut words, 54, &[ID_VOID, ID_MAIN, 0, ID_FN_VOID]); // OpFunction
    push(&mut words, 248, &[ID_L_ENTRY]); // OpLabel

    // gid.x, flags, grid_size.x
    push(&mut words, 65, &[ID_PTR_IN_U32, ID_GID_X_PTR, ID_VAR_GID, ID_C0_U32]);
    push(&mut words, 61, &[ID_U32, ID_GID_X, ID_GID_X_PTR]);
    push(&mut words, 65, &[ID_PTR_PC_U32, ID_FLAGS_PTR, ID_VAR_PC, ID_C2_U32]);
    push(&mut words, 61, &[ID_U32, ID_FLAGS, ID_FLAGS_PTR]);
    push(&mut words, 199, &[ID_U32, ID_FLAGS_BIT0, ID_FLAGS, ID_C1_U32]); // OpBitwiseAnd
    push(&mut words, 171, &[ID_BOOL, ID_EXACT, ID_FLAGS_BIT0, ID_C0_U32]); // OpINotEqual
    push(&mut words, 65, &[ID_PTR_PC_U32, ID_GRID_X_PTR, ID_VAR_PC, ID_C1_U32, ID_C0_U32]);
    push(&mut words, 61, &[ID_U32, ID_GRID_X, ID_GRID_X_PTR]);

    // if (exact) goto L_CHECK else L_BODY
    push(&mut words, 247, &[ID_L_BODY, 0]); // OpSelectionMerge
    push(&mut words, 250, &[ID_EXACT, ID_L_CHECK, ID_L_BODY]);

    // L_CHECK: if (gid.x >= grid_size.x) return
    push(&mut words, 248, &[ID_L_CHECK]);
    push(&mut words, 174, &[ID_BOOL, ID_OOB, ID_GID_X, ID_GRID_X]); // OpUGreaterThanEqual
    push(&mut words, 247, &[ID_L_BODY, 0]); // OpSelectionMerge
    push(&mut words, 250, &[ID_OOB, ID_L_RETURN, ID_L_BODY]);

    push(&mut words, 248, &[ID_L_RETURN]);
    push(&mut words, 253, &[]); // OpReturn

    // L_BODY: write buffers[0][gid.x] = (flags_bit0 << 16) | (gid.x + 1)
    push(&mut words, 248, &[ID_L_BODY]);
    push(&mut words, 65, &[ID_PTR_PC_U64, ID_B0_PTR, ID_VAR_PC, ID_C0_U32, ID_C0_U32]);
    push(&mut words, 61, &[ID_U64, ID_B0, ID_B0_PTR]);
    push(&mut words, 113, &[ID_U64, ID_GID_U64, ID_GID_X]); // OpUConvert
    push(&mut words, 132, &[ID_U64, ID_BYTE_OFF, ID_GID_U64, ID_C4_U64]); // OpIMul
    push(&mut words, 128, &[ID_U64, ID_DST0_ADDR, ID_B0, ID_BYTE_OFF]); // OpIAdd
    push(&mut words, 120, &[ID_PTR_PSB_BOX, ID_DST0_BOX, ID_DST0_ADDR]); // OpConvertUToPtr
    push(&mut words, 65, &[ID_PTR_PSB_U32, ID_DST0_ELEM, ID_DST0_BOX, ID_C0_U32]);
    push(&mut words, 196, &[ID_U32, ID_FLAG_HI, ID_FLAGS_BIT0, ID_C16_U32]); // OpShiftLeftLogical
    push(&mut words, 128, &[ID_U32, ID_GID_PLUS1, ID_GID_X, ID_C1_U32]); // OpIAdd
    push(&mut words, 197, &[ID_U32, ID_OUT_VAL, ID_FLAG_HI, ID_GID_PLUS1]); // OpBitwiseOr
    push(&mut words, 62, &[ID_DST0_ELEM, ID_OUT_VAL, 2, 4]); // OpStore Aligned 4

    // if (gid.x == 0) check buffers[1] != 0 and write [tg_len, grid_x, flags]
    push(&mut words, 170, &[ID_BOOL, ID_IS_ZERO, ID_GID_X, ID_C0_U32]); // OpIEqual
    push(&mut words, 247, &[ID_L_DONE, 0]);
    push(&mut words, 250, &[ID_IS_ZERO, ID_L_ZERO, ID_L_DONE]);

    push(&mut words, 248, &[ID_L_ZERO]);
    push(&mut words, 65, &[ID_PTR_PC_U64, ID_B1_PTR, ID_VAR_PC, ID_C0_U32, ID_C1_U32]);
    push(&mut words, 61, &[ID_U64, ID_B1, ID_B1_PTR]);
    push(&mut words, 171, &[ID_BOOL, ID_B1_NONZERO, ID_B1, ID_C0_U64]);
    push(&mut words, 247, &[ID_L_DONE, 0]);
    push(&mut words, 250, &[ID_B1_NONZERO, ID_L_WRITE_META, ID_L_DONE]);

    push(&mut words, 248, &[ID_L_WRITE_META]);
    // Round-trip SpecId 3 through workgroup memory so it cannot be DCE'd.
    push(&mut words, 65, &[ID_PTR_WG_U32, ID_WG0_PTR, ID_VAR_WG, ID_C0_U32]);
    push(&mut words, 62, &[ID_WG0_PTR, ID_SPEC_TG]);
    push(&mut words, 61, &[ID_U32, ID_WG0_VAL, ID_WG0_PTR]);
    // buffers[1][0] = wg[0]
    push(&mut words, 120, &[ID_PTR_PSB_BOX, ID_M0_BOX, ID_B1]);
    push(&mut words, 65, &[ID_PTR_PSB_U32, ID_M0_ELEM, ID_M0_BOX, ID_C0_U32]);
    push(&mut words, 62, &[ID_M0_ELEM, ID_WG0_VAL, 2, 4]);
    // buffers[1][1] = grid_size.x
    push(&mut words, 128, &[ID_U64, ID_M1_ADDR, ID_B1, ID_C4_U64]);
    push(&mut words, 120, &[ID_PTR_PSB_BOX, ID_M1_BOX, ID_M1_ADDR]);
    push(&mut words, 65, &[ID_PTR_PSB_U32, ID_M1_ELEM, ID_M1_BOX, ID_C0_U32]);
    push(&mut words, 62, &[ID_M1_ELEM, ID_GRID_X, 2, 4]);
    // buffers[1][2] = flags
    push(&mut words, 128, &[ID_U64, ID_M2_ADDR, ID_B1, ID_C8_U64]);
    push(&mut words, 120, &[ID_PTR_PSB_BOX, ID_M2_BOX, ID_M2_ADDR]);
    push(&mut words, 65, &[ID_PTR_PSB_U32, ID_M2_ELEM, ID_M2_BOX, ID_C0_U32]);
    push(&mut words, 62, &[ID_M2_ELEM, ID_FLAGS, 2, 4]);
    push(&mut words, 249, &[ID_L_DONE]); // OpBranch

    push(&mut words, 248, &[ID_L_DONE]);
    push(&mut words, 253, &[]); // OpReturn
    push(&mut words, 56, &[]); // OpFunctionEnd

    words
}

#[test]
fn psb_compute_pipeline_dispatches_exact_threads_workgroup_mem_and_interleaves_with_logical() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if !(gpu.buffer_device_address && gpu.bindless_textures) {
        eprintln!(
            "skipping PSB dispatch test: bda={} bindless={}",
            gpu.buffer_device_address, gpu.bindless_textures
        );
        return;
    }

    let spirv = minimal_psb_compute_spirv();
    let psb_state_body = ComputePipeline::new_psb(
        gpu,
        device,
        &spirv,
        "main",
        Some("test_psb_kernel".into()),
    )
    .expect("ComputePipeline::new_psb should succeed");
    assert_eq!(psb_state_body.abi, ComputeAbi::Psb);
    let psb_state = object::make(c"RosemaryMTLComputePipelineState", psb_state_body);

    // Also build a normal Metal 2 logical compute pipeline to test switching
    // back and forth between PSB and Logical on the same compute encoder.
    let library = source_library(device, TEST_KERNEL);
    assert!(!library.is_null());

    // SAFETY: live Metal objects and registered selectors.
    unsafe {
        let name = foundation::string::from_str("clear");
        let (get_fn, get_fn_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id) -> Id>(library, "newFunctionWithName:");
        let func = get_fn(library, get_fn_sel, name);
        let mut error = null_mut();
        let (make_pipe, make_pipe_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id>(
            device,
            "newComputePipelineStateWithFunction:error:",
        );
        let logical_state = make_pipe(device, make_pipe_sel, func, &mut error);
        assert!(!logical_state.is_null() && error.is_null());

        let out_threads = new_buffer(device, null_mut(), 8 * 4, MTL_STORAGE_MODE_SHARED << 4);
        let meta_threads = new_buffer(device, null_mut(), 4 * 4, MTL_STORAGE_MODE_SHARED << 4);
        let out_groups = new_buffer(device, null_mut(), 8 * 4, MTL_STORAGE_MODE_SHARED << 4);
        let meta_groups = new_buffer(device, null_mut(), 4 * 4, MTL_STORAGE_MODE_SHARED << 4);
        let out_logical = new_buffer(device, null_mut(), 16, MTL_STORAGE_MODE_SHARED << 4);

        let queue = new_command_queue(device, null_mut());
        let command = send(queue, "commandBuffer");
        let encoder = send(command, "computeCommandEncoder");

        let (set_buf, set_buf_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, u64, u64)>(
            encoder,
            "setBuffer:offset:atIndex:",
        );
        let (set_tg, set_tg_sel) = method::<unsafe extern "C" fn(Id, Sel, u64, u64)>(
            encoder,
            "setThreadgroupMemoryLength:atIndex:",
        );
        let (dispatch_threads_fn, dispatch_threads_sel) =
            method::<unsafe extern "C" fn(Id, Sel, encoder::MtlSize, encoder::MtlSize)>(
                encoder,
                "dispatchThreads:threadsPerThreadgroup:",
            );
        let (dispatch_groups_fn, dispatch_groups_sel) =
            method::<unsafe extern "C" fn(Id, Sel, encoder::MtlSize, encoder::MtlSize)>(
                encoder,
                "dispatchThreadgroups:threadsPerThreadgroup:",
            );

        // 1) PSB dispatchThreads: exact grid_size = [5, 1, 1] inside an 8-wide threadgroup.
        //    Only elements 0..5 must be written; elements 5..8 must remain 0.
        //    Threadgroup memory length 2048 bytes -> 512 u32s via SpecId 3.
        send_with_object(encoder, "setComputePipelineState:", psb_state);
        set_buf(encoder, set_buf_sel, out_threads, 0, 0);
        set_buf(encoder, set_buf_sel, meta_threads, 0, 1);
        set_tg(encoder, set_tg_sel, 2048, 0);
        // Out-of-range threadgroup memory index is ignored safely.
        set_tg(encoder, set_tg_sel, 9999, 64);
        dispatch_threads_fn(
            encoder,
            dispatch_threads_sel,
            encoder::MtlSize {
                width: 5,
                height: 1,
                depth: 1,
            },
            encoder::MtlSize {
                width: 8,
                height: 1,
                depth: 1,
            },
        );

        // 2) Switch to Metal 2 Logical compute pipeline on the same encoder.
        send_with_object(encoder, "setComputePipelineState:", logical_state);
        set_buf(encoder, set_buf_sel, out_logical, 0, 0);
        dispatch_groups_fn(
            encoder,
            dispatch_groups_sel,
            encoder::MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            encoder::MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );

        // 3) Switch back to PSB compute pipeline with dispatchThreadgroups (flags = 0).
        //    All 8 lanes must write; threadgroup memory length 3000 -> bucketed to 1024 u32s.
        send_with_object(encoder, "setComputePipelineState:", psb_state);
        set_buf(encoder, set_buf_sel, out_groups, 0, 0);
        set_buf(encoder, set_buf_sel, meta_groups, 0, 1);
        set_tg(encoder, set_tg_sel, 3000, 0);
        dispatch_groups_fn(
            encoder,
            dispatch_groups_sel,
            encoder::MtlSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            encoder::MtlSize {
                width: 8,
                height: 1,
                depth: 1,
            },
        );

        send_void(encoder, "endEncoding");
        send_void(command, "commit");
        send_void(command, "waitUntilCompleted");
        assert_eq!(send_number_result(command, "status"), 4);

        let read_u32s = |buf: Id, count: usize| -> Vec<u32> {
            let ptr = object::body::<resource::Buffer>(buf)
                .inner
                .contents
                .cast::<u32>();
            std::slice::from_raw_parts(ptr, count).to_vec()
        };

        assert_eq!(
            read_u32s(out_threads, 8),
            vec![0x1_0001, 0x1_0002, 0x1_0003, 0x1_0004, 0x1_0005, 0, 0, 0],
            "dispatchThreads must pass exact grid_size and flags bit 0 = 1"
        );
        assert_eq!(
            read_u32s(meta_threads, 3),
            vec![512, 5, 1],
            "dispatchThreads metadata: [SpecId3=512, grid_x=5, flags=1]"
        );
        assert_eq!(
            read_u32s(out_logical, 1),
            vec![42],
            "logical Metal 2 compute pipeline must still work after PSB on same encoder"
        );
        assert_eq!(
            read_u32s(out_groups, 8),
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            "dispatchThreadgroups must run all 8 lanes with flags bit 0 = 0"
        );
        assert_eq!(
            read_u32s(meta_groups, 3),
            vec![1024, 8, 0],
            "dispatchThreadgroups metadata: [SpecId3=1024, grid_x=8, flags=0]"
        );

        for obj in [
            out_threads,
            meta_threads,
            out_groups,
            meta_groups,
            out_logical,
            queue,
            logical_state,
            func,
            name,
            library,
            psb_state,
        ] {
            objc::arc::release(obj);
        }
    }
}
