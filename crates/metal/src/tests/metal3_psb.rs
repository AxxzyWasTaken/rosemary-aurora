use super::*;
use crate::constants::{
    MTL_ARGUMENT_BUFFERS_TIER_1, MTL_ARGUMENT_BUFFERS_TIER_2, MTL_STORAGE_MODE_SHARED,
};
use crate::pipeline::ComputeAbi;
use std::ptr::null_mut;

unsafe fn nsstring_to_string(ns: Id) -> String {
    assert!(!ns.is_null());
    String::from_utf8(unsafe { foundation::string::bytes(ns) }).expect("utf8 NSString")
}

/// Metal 3 C++17 + BDA + dynamic threadgroup memory + function constants shader.
/// Uses a C++17 template helper and `reinterpret_cast` on a `uint64_t` device
/// address so it naturally falls back from the Metal 2 frontend to `llvm_psb`
/// without needing `ROSEMARY_FORCE_LLVM_PSB=1`.
const PSB_BDA_FC_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

template<typename T>
static inline T add_scaled(T a, T b, T factor) {
    return a + b * factor;
}

struct Payload {
    uint base;
    uint stride;
};

constant uint k_mode [[function_constant(0)]];
constant bool k_add_extra [[function_constant(1)]];

kernel void psb_bda_fc_kernel(
    device const Payload *payload [[buffer(0)]],
    device const uint64_t *bda_ptrs [[buffer(1)]],
    device uint *out [[buffer(2)]],
    threadgroup uint *tg [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint grid_x [[threads_per_grid]])
{
    device const uint *extra = reinterpret_cast<device const uint *>(bda_ptrs[0]);
    tg[lid] = payload[0].base + lid * payload[0].stride;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid >= grid_x) {
        return;
    }
    uint from_tg = tg[lid];
    uint mode_val = is_function_constant_defined(k_mode) ? k_mode : 99u;
    uint extra_val = (is_function_constant_defined(k_add_extra) && k_add_extra) ? extra[gid] : 0u;
    if (mode_val == 0u) {
        out[gid] = add_scaled<uint>(from_tg, extra_val, 1u) + 1000u;
    } else if (mode_val == 1u) {
        out[gid] = add_scaled<uint>(from_tg, extra_val, 2u) + 2000u;
    } else {
        out[gid] = from_tg + mode_val;
    }
}

kernel void unused_heavy_kernel(
    device uint *out [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    out[gid] = gid * 7u;
}
"#;

const PLAIN_METAL2_COMPUTE_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void write_magic(device uint *output [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) {
        output[0] = 42u;
    }
}
"#;

#[test]
fn psb_end_to_end_bda_threadgroup_function_constants_and_disk_cache() {
    isolate_metal_fixture!();
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if !(gpu.buffer_device_address && gpu.bindless_textures) {
        eprintln!(
            "skipping live PSB end-to-end test: bda={} bindless={}",
            gpu.buffer_device_address, gpu.bindless_textures
        );
        return;
    }

    let library = source_library(device, PSB_BDA_FC_SHADER);
    assert!(
        !library.is_null(),
        "Metal 3 C++17/BDA shader should compile via PSB fallback"
    );

    // SAFETY: live Metal objects owned by this test.
    unsafe {
        // 1. Verify LibraryInput::Psb and zero eager SPIR-V emission during newLibraryWithSource:.
        let psb_cache_len = |lib_id: Id| -> usize {
            match &object::body::<Library>(lib_id).input {
                Some(LibraryInput::Psb(psb)) => psb.artifacts.lock().unwrap().len(),
                _ => panic!("expected Some(LibraryInput::Psb)"),
            }
        };
        assert_eq!(
            psb_cache_len(library),
            0,
            "newLibraryWithSource: must not eagerly emit SPIR-V for PSB kernels"
        );

        // Verify functionNames exposes both kernels.
        let names_arr = library_function_names(library, null_mut());
        let count = corefoundation::api::CFArrayGetCount(names_arr as CFTypeRef);
        assert_eq!(count, 2);
        let mut names = Vec::new();
        for i in 0..count {
            let ns = corefoundation::api::CFArrayGetValueAtIndex(names_arr as CFTypeRef, i) as Id;
            names.push(nsstring_to_string(ns));
        }
        names.sort();
        assert_eq!(names, vec!["psb_bda_fc_kernel", "unused_heavy_kernel"]);

        // 2. Verify functionConstantsDictionary on unspecialized MTLFunction.
        let kernel_name = foundation::string::from_str("psb_bda_fc_kernel");
        let fn_default = new_function_with_name(library, null_mut(), kernel_name);
        assert!(!fn_default.is_null());
        let fc_dict = send(fn_default, "functionConstantsDictionary") as CFTypeRef;
        assert_eq!(corefoundation::api::CFDictionaryGetCount(fc_dict), 2);
        let k_mode_key = foundation::string::from_str("k_mode");
        let k_mode_fc = corefoundation::api::CFDictionaryGetValue(fc_dict, k_mode_key) as Id;
        assert!(!k_mode_fc.is_null());
        assert_eq!(send_number_result(k_mode_fc, "index"), 0);
        objc::arc::release(k_mode_key);

        // 3. Specialize fc0 (k_mode=0, k_add_extra=true) via newFunctionWithName:constantValues:error:.
        let cv0 = constant_values();
        let mode0: u32 = 0;
        let add_true: u8 = 1;
        set_constant_at_index(
            cv0,
            null_mut(),
            std::ptr::from_ref(&mode0).cast(),
            metal_translate::MTL_DATA_TYPE_UINT,
            0,
        );
        set_constant_at_index(
            cv0,
            null_mut(),
            std::ptr::from_ref(&add_true).cast(),
            metal_translate::MTL_DATA_TYPE_BOOL,
            1,
        );
        let mut error = null_mut();
        let fn_fc0 = new_function_with_constants(library, null_mut(), kernel_name, cv0, &mut error);
        assert!(!fn_fc0.is_null() && error.is_null());

        // 4. Specialize fc1 (k_mode=1, k_add_extra=true) via newFunctionWithDescriptor:error:
        //    with a distinct specializedName to verify entry_name tracking.
        let cv1 = constant_values();
        let mode1: u32 = 1;
        set_constant_at_index(
            cv1,
            null_mut(),
            std::ptr::from_ref(&mode1).cast(),
            metal_translate::MTL_DATA_TYPE_UINT,
            0,
        );
        set_constant_at_index(
            cv1,
            null_mut(),
            std::ptr::from_ref(&add_true).cast(),
            metal_translate::MTL_DATA_TYPE_BOOL,
            1,
        );
        let pool = objc::arc::pool_push();
        let fdesc_class =
            objc::class::ptr(objc::class::lookup(c"MTLFunctionDescriptor").unwrap()) as Id;
        let fdesc = send(fdesc_class, "functionDescriptor");
        let spec_name = foundation::string::from_str("psb_bda_fc_kernel_mode1");
        send_with_object(fdesc, "setName:", kernel_name);
        send_with_object(fdesc, "setSpecializedName:", spec_name);
        send_with_object(fdesc, "setConstantValues:", cv1);
        let (new_fn_desc, new_fn_desc_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id>(
                library,
                "newFunctionWithDescriptor:error:",
            );
        let fn_fc1 = new_fn_desc(library, new_fn_desc_sel, fdesc, &mut error);
        assert!(!fn_fc1.is_null() && error.is_null());
        assert_eq!(
            nsstring_to_string(send(fn_fc1, "name")),
            "psb_bda_fc_kernel_mode1"
        );
        objc::arc::release(spec_name);
        objc::arc::pool_pop(pool);

        // Still zero SPIR-V emitted before pipeline creation!
        assert_eq!(
            psb_cache_len(library),
            0,
            "newFunctionWithName*/Descriptor must stay lazy and not emit SPIR-V"
        );

        // 5. Build compute pipelines: fc0 + default via newComputePipelineStateWithFunction:error:,
        //    fc1 via MTLComputePipelineDescriptor.
        let pipe_fc0 = new_compute_pipeline(device, null_mut(), fn_fc0, &mut error);
        assert!(!pipe_fc0.is_null() && error.is_null());
        assert_eq!(
            object::body::<pipeline::ComputePipeline>(pipe_fc0).abi,
            ComputeAbi::Psb
        );

        let cdesc_class =
            objc::class::ptr(objc::class::lookup(c"MTLComputePipelineDescriptor").unwrap()) as Id;
        let cdesc = send(cdesc_class, "new");
        send_with_object(cdesc, "setComputeFunction:", fn_fc1);
        send_number(cdesc, "setMaxTotalThreadsPerThreadgroup:", 256);
        let (set_mult, set_mult_sel) = method::<unsafe extern "C" fn(Id, Sel, bool)>(
            cdesc,
            "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:",
        );
        set_mult(cdesc, set_mult_sel, false);
        let (new_pipe_desc, new_pipe_desc_sel) =
            method::<unsafe extern "C" fn(Id, Sel, Id, u64, *mut Id, *mut Id) -> Id>(
                device,
                "newComputePipelineStateWithDescriptor:options:reflection:error:",
            );
        let pipe_fc1 = new_pipe_desc(device, new_pipe_desc_sel, cdesc, 0, null_mut(), &mut error);
        assert!(!pipe_fc1.is_null() && error.is_null());
        assert_eq!(
            object::body::<pipeline::ComputePipeline>(pipe_fc1).abi,
            ComputeAbi::Psb
        );
        assert_eq!(send_number_result(pipe_fc1, "staticThreadgroupMemoryLength"), 0);
        let (supp_icb, supp_icb_sel) =
            method::<unsafe extern "C" fn(Id, Sel) -> bool>(pipe_fc1, "supportIndirectCommandBuffers");
        assert!(!supp_icb(pipe_fc1, supp_icb_sel));

        let pipe_default = new_compute_pipeline(device, null_mut(), fn_default, &mut error);
        assert!(!pipe_default.is_null() && error.is_null());
        assert_eq!(
            object::body::<pipeline::ComputePipeline>(pipe_default).abi,
            ComputeAbi::Psb
        );

        // Exactly 3 variants of psb_bda_fc_kernel emitted; unused_heavy_kernel never emitted.
        assert_eq!(psb_cache_len(library), 3);

        // 6. Prepare buffers: payload, extra data, BDA pointer buffer, and three output buffers.
        let payload_buf = new_buffer(device, null_mut(), 16, MTL_STORAGE_MODE_SHARED << 4);
        let extra_buf = new_buffer(device, null_mut(), 8 * 4, MTL_STORAGE_MODE_SHARED << 4);
        let bda_ptrs_buf = new_buffer(device, null_mut(), 16, MTL_STORAGE_MODE_SHARED << 4);
        let out_fc0 = new_buffer(device, null_mut(), 8 * 4, MTL_STORAGE_MODE_SHARED << 4);
        let out_fc1 = new_buffer(device, null_mut(), 8 * 4, MTL_STORAGE_MODE_SHARED << 4);
        let out_default = new_buffer(device, null_mut(), 8 * 4, MTL_STORAGE_MODE_SHARED << 4);

        {
            let p = object::body::<resource::Buffer>(payload_buf)
                .inner
                .contents
                .cast::<u32>();
            *p.add(0) = 10; // base
            *p.add(1) = 3; // stride

            let e = object::body::<resource::Buffer>(extra_buf)
                .inner
                .contents
                .cast::<u32>();
            for i in 0..8usize {
                *e.add(i) = 5 + i as u32;
            }

            let extra_addr = send_number_result(extra_buf, "gpuAddress");
            assert_ne!(extra_addr, 0);
            let bda_p = object::body::<resource::Buffer>(bda_ptrs_buf)
                .inner
                .contents
                .cast::<u64>();
            *bda_p = extra_addr;
        }

        // 7. Dispatch all three pipelines with exact grid_size = 5 inside an 8-wide threadgroup
        //    and dynamic threadgroup memory length = 1024 bytes.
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

        for (pipe, out_buf) in [
            (pipe_fc0, out_fc0),
            (pipe_fc1, out_fc1),
            (pipe_default, out_default),
        ] {
            send_with_object(encoder, "setComputePipelineState:", pipe);
            set_buf(encoder, set_buf_sel, payload_buf, 0, 0);
            set_buf(encoder, set_buf_sel, bda_ptrs_buf, 0, 1);
            set_buf(encoder, set_buf_sel, out_buf, 0, 2);
            set_tg(encoder, set_tg_sel, 1024, 0);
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
        }
        send_void(encoder, "endEncoding");
        send_void(command, "commit");
        send_void(command, "waitUntilCompleted");
        assert_eq!(send_number_result(command, "status"), 4);

        let read_u32s = |buf: Id, n: usize| -> Vec<u32> {
            let ptr = object::body::<resource::Buffer>(buf)
                .inner
                .contents
                .cast::<u32>();
            std::slice::from_raw_parts(ptr, n).to_vec()
        };

        // i in 0..5: from_tg = 10 + 3*i, extra = 5 + i; lanes 5..8 untouched (0).
        assert_eq!(
            read_u32s(out_fc0, 8),
            vec![1015, 1019, 1023, 1027, 1031, 0, 0, 0],
            "fc0 (mode=0, add_extra=true) output mismatch"
        );
        assert_eq!(
            read_u32s(out_fc1, 8),
            vec![2020, 2025, 2030, 2035, 2040, 0, 0, 0],
            "fc1 (mode=1, add_extra=true) output mismatch"
        );
        assert_eq!(
            read_u32s(out_default, 8),
            vec![109, 112, 115, 118, 121, 0, 0, 0],
            "unspecialized default (is_function_constant_defined=false) output mismatch"
        );

        // 8. Verify on-disk PSB SPIR-V cache hit across a fresh MTLLibrary instance.
        let before = metal_translate::psb_cache_stats();
        let library2 = source_library(device, PSB_BDA_FC_SHADER);
        assert!(!library2.is_null());
        assert_eq!(psb_cache_len(library2), 0);
        let fn2 = new_function_with_constants(library2, null_mut(), kernel_name, cv0, &mut error);
        assert!(!fn2.is_null() && error.is_null());
        let pipe2 = new_compute_pipeline(device, null_mut(), fn2, &mut error);
        assert!(!pipe2.is_null() && error.is_null());
        let after = metal_translate::psb_cache_stats();
        assert!(
            after.hits > before.hits,
            "second fresh MTLLibrary should hit the on-disk PSB SPIR-V cache (before={before:?}, after={after:?})"
        );

        for obj in [
            pipe2,
            fn2,
            library2,
            queue,
            out_default,
            out_fc1,
            out_fc0,
            bda_ptrs_buf,
            extra_buf,
            payload_buf,
            pipe_default,
            pipe_fc1,
            cdesc,
            pipe_fc0,
            fn_fc1,
            fn_fc0,
            fn_default,
            cv1,
            cv0,
            kernel_name,
            library,
        ] {
            objc::arc::release(obj);
        }
    }
}

#[test]
fn force_llvm_psb_env_routes_plain_msl_through_psb() {
    isolate_metal_fixture!(&[("ROSEMARY_FORCE_LLVM_PSB", "1")]);
    let Some(device) = gpu_device() else {
        return;
    };
    let gpu = gpu_of(device).expect("gpu");
    if !(gpu.buffer_device_address && gpu.bindless_textures) {
        return;
    }

    let library = source_library(device, PLAIN_METAL2_COMPUTE_SHADER);
    assert!(!library.is_null());

    // SAFETY: live Metal objects owned by this test.
    unsafe {
        assert!(
            matches!(
                object::body::<Library>(library).input,
                Some(LibraryInput::Psb(_))
            ),
            "ROSEMARY_FORCE_LLVM_PSB=1 must select LibraryInput::Psb for plain MSL"
        );
        let name = foundation::string::from_str("write_magic");
        let func = new_function_with_name(library, null_mut(), name);
        assert!(!func.is_null());
        let mut error = null_mut();
        let pipe = new_compute_pipeline(device, null_mut(), func, &mut error);
        assert!(!pipe.is_null() && error.is_null());
        assert_eq!(
            object::body::<pipeline::ComputePipeline>(pipe).abi,
            ComputeAbi::Psb
        );

        let out = new_buffer(device, null_mut(), 16, MTL_STORAGE_MODE_SHARED << 4);
        let queue = new_command_queue(device, null_mut());
        let command = send(queue, "commandBuffer");
        let encoder = send(command, "computeCommandEncoder");
        let (set_buf, set_buf_sel) = method::<unsafe extern "C" fn(Id, Sel, Id, u64, u64)>(
            encoder,
            "setBuffer:offset:atIndex:",
        );
        let (dispatch_threads_fn, dispatch_threads_sel) =
            method::<unsafe extern "C" fn(Id, Sel, encoder::MtlSize, encoder::MtlSize)>(
                encoder,
                "dispatchThreads:threadsPerThreadgroup:",
            );
        send_with_object(encoder, "setComputePipelineState:", pipe);
        set_buf(encoder, set_buf_sel, out, 0, 0);
        dispatch_threads_fn(
            encoder,
            dispatch_threads_sel,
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
        send_void(encoder, "endEncoding");
        send_void(command, "commit");
        send_void(command, "waitUntilCompleted");
        let val = *object::body::<resource::Buffer>(out)
            .inner
            .contents
            .cast::<u32>();
        assert_eq!(val, 42);

        for obj in [queue, out, pipe, func, name, library] {
            objc::arc::release(obj);
        }
    }
}

#[test]
fn cycles_metal3_device_and_pipeline_queries() {
    isolate_metal_fixture!();
    bootstrap();

    // Verify new Cycles async/pipeline selectors are registered.
    for (class, selector) in [
        (
            c"RosemaryMTLDevice",
            "newComputePipelineStateWithDescriptor:completionHandler:",
        ),
        (
            c"RosemaryMTLDevice",
            "newComputePipelineStateWithFunction:completionHandler:",
        ),
        (
            c"RosemaryMTLDevice",
            "newComputePipelineStateWithFunction:options:completionHandler:",
        ),
        (
            c"RosemaryMTLLibrary",
            "newFunctionWithDescriptor:completionHandler:",
        ),
        (
            c"RosemaryMTLComputePipelineState",
            "staticThreadgroupMemoryLength",
        ),
        (
            c"RosemaryMTLComputePipelineState",
            "supportIndirectCommandBuffers",
        ),
        (c"MTLCompileOptions", "optimizationLevel"),
        (c"MTLCompileOptions", "setOptimizationLevel:"),
        (c"MTLCompileOptions", "libraryType"),
        (c"MTLCompileOptions", "setLibraryType:"),
        (
            c"MTLComputePipelineDescriptor",
            "maxTotalThreadsPerThreadgroup",
        ),
        (
            c"MTLComputePipelineDescriptor",
            "setMaxTotalThreadsPerThreadgroup:",
        ),
        (
            c"MTLComputePipelineDescriptor",
            "threadGroupSizeIsMultipleOfThreadExecutionWidth",
        ),
        (
            c"MTLComputePipelineDescriptor",
            "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:",
        ),
        (c"MTLComputePipelineDescriptor", "copyWithZone:"),
    ] {
        let cls = objc::class::lookup(class).expect("class registered");
        assert!(
            cls.method(objc::sel::get(selector)).is_some(),
            "{selector} missing on {:?}",
            class
        );
    }

    // SAFETY: live Metal objects owned by this test.
    unsafe {
        // Fake device without Vulkan GPU reports Tier 1 argument buffers.
        let fake_device = device_for_tests();
        assert_eq!(
            send_number_result(fake_device, "argumentBuffersSupport"),
            MTL_ARGUMENT_BUFFERS_TIER_1
        );
        objc::arc::release(fake_device);

        // Live Vulkan device reports Tier 2 when both BDA and bindless textures are available.
        if let Some(device) = gpu_device() {
            let gpu = gpu_of(device).expect("gpu");
            let expected_tier = if gpu.buffer_device_address && gpu.bindless_textures {
                MTL_ARGUMENT_BUFFERS_TIER_2
            } else {
                MTL_ARGUMENT_BUFFERS_TIER_1
            };
            assert_eq!(
                send_number_result(device, "argumentBuffersSupport"),
                expected_tier
            );
            let (supp_fam, supp_fam_sel) =
                method::<unsafe extern "C" fn(Id, Sel, u64) -> bool>(device, "supportsFamily:");
            assert!(supp_fam(device, supp_fam_sel, 2002)); // MTLGPUFamilyMac2
            assert!(supp_fam(device, supp_fam_sel, 5001)); // MTLGPUFamilyMetal3
        }

        // MTLCompileOptions optimizationLevel & libraryType round-trip.
        let opts_class =
            objc::class::ptr(objc::class::lookup(c"MTLCompileOptions").unwrap()) as Id;
        let opts = send(opts_class, "new");
        assert_eq!(send_number_result(opts, "optimizationLevel"), 0);
        assert_eq!(send_number_result(opts, "libraryType"), 0);
        send_number(opts, "setOptimizationLevel:", 1);
        send_number(opts, "setLibraryType:", 1);
        assert_eq!(send_number_result(opts, "optimizationLevel"), 1);
        assert_eq!(send_number_result(opts, "libraryType"), 1);
        objc::arc::release(opts);

        // MTLComputePipelineDescriptor getters/setters, copyWithZone:, reset.
        let cdesc_class =
            objc::class::ptr(objc::class::lookup(c"MTLComputePipelineDescriptor").unwrap()) as Id;
        let cdesc = send(cdesc_class, "new");
        assert_eq!(send_number_result(cdesc, "maxTotalThreadsPerThreadgroup"), 0);
        let (get_mult, get_mult_sel) = method::<unsafe extern "C" fn(Id, Sel) -> bool>(
            cdesc,
            "threadGroupSizeIsMultipleOfThreadExecutionWidth",
        );
        let (set_mult, set_mult_sel) = method::<unsafe extern "C" fn(Id, Sel, bool)>(
            cdesc,
            "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:",
        );
        assert!(!get_mult(cdesc, get_mult_sel));
        send_number(cdesc, "setMaxTotalThreadsPerThreadgroup:", 512);
        set_mult(cdesc, set_mult_sel, true);
        assert_eq!(send_number_result(cdesc, "maxTotalThreadsPerThreadgroup"), 512);
        assert!(get_mult(cdesc, get_mult_sel));

        let (copy_fn, copy_sel) =
            method::<unsafe extern "C" fn(Id, Sel, *mut std::ffi::c_void) -> Id>(
                cdesc,
                "copyWithZone:",
            );
        let copy = copy_fn(cdesc, copy_sel, null_mut());
        assert!(!copy.is_null() && copy != cdesc);
        assert_eq!(send_number_result(copy, "maxTotalThreadsPerThreadgroup"), 512);
        assert!(get_mult(copy, get_mult_sel));

        send_void(cdesc, "reset");
        assert_eq!(send_number_result(cdesc, "maxTotalThreadsPerThreadgroup"), 0);
        assert!(!get_mult(cdesc, get_mult_sel));
        // Copy stays independent after reset of original.
        assert_eq!(send_number_result(copy, "maxTotalThreadsPerThreadgroup"), 512);
        assert!(get_mult(copy, get_mult_sel));

        objc::arc::release(copy);
        objc::arc::release(cdesc);
    }
}
