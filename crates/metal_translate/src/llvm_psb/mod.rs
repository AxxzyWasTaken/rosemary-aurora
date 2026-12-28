//! LLVM 22 opaque-pointer bitcode decoder, pointer-provenance classifier, and
//! call-site merger for the PhysicalStorageBuffer (PSB) Vulkan compute path.

pub mod cache;
pub mod decode;
pub mod ir;
pub mod merge_calls;
pub mod provenance;
pub mod specialize;
pub mod spirv;
pub mod structurize;

pub use cache::{PsbCacheStats, psb_cache_stats};
pub use decode::decode_bitcode;
pub use ir::{
    AtomicOrdering, AtomicRmwOp, BasicBlock, BinOp, BlockId, Callee, CastOp, Constant, FCmpPred,
    FuncId, GlobalId, GlobalVar, ICmpPred, Inst, InstKind, LlvmType, Operand, Param, PsbFunction,
    PsbFunctionConstant, PsbModule, Terminator, TypeId, UnOp, ValueId, verify_function,
};
pub use merge_calls::{
    MergeConfig, MergeReport, estimate_inlined_instructions, extract_kernel_module,
    merge_call_sites, reroll_same_block_calls, unique_reachable_instructions,
};
pub use provenance::{
    AllocaClass, FuncContext, FuncProvenance, Provenance, ProvenanceConflict, ProvenanceResult,
    analyze_module, unsink_mixed_pointer_loads,
};
pub use specialize::{specialize_psb_module, validate_psb_constants};
pub use spirv::{
    PsbCompiledLibrary, PsbKernelArtifact, compile_msl_psb_library, emit_kernel_spirv,
    translate_llvm_psb_kernel, translate_llvm_psb_kernel_with_constants,
};

pub type Module = PsbModule;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FunctionConstantValues;
    use crate::clang_msl::compile_msl_to_bc;

    #[test]
    fn decodes_and_classifies_synthetic_msl_kernel() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;

static constant float LUT[4] = {1.0f, 2.0f, 3.0f, 4.0f};

__attribute__((noinline))
static float helper(device const float *in_buf, thread float *scratch, int idx) {
    float s = in_buf[idx] + LUT[idx & 3];
    for (int i = 0; i < 6; i++) {
        s = s * 1.125f + in_buf[idx + i] * LUT[(idx + i) & 3];
    }
    *scratch = s * 2.0f;
    return *scratch + 1.0f;
}

kernel void synthetic_kernel(device const float *in_buf [[buffer(0)]],
                             device float *out_buf [[buffer(1)]],
                             threadgroup metal::atomic_int *tg [[threadgroup(0)]]) {
    float local_a = 0.0f;
    float local_b = 0.0f;
    float r1 = helper(in_buf, &local_a, 0);
    float r2 = helper(in_buf, &local_b, 1);
    float r3 = helper(in_buf, &local_a, 2);
    int prev = atomic_load_explicit(tg, metal::memory_order_relaxed);
    out_buf[0] = r1 + r2 + r3 + float(prev);
}
"#;
        let bc = compile_msl_to_bc(msl, &[]).expect("synthetic MSL should compile");
        let module = decode_bitcode(&bc).expect("bitcode should decode cleanly");

        let kernel_id = module
            .find_function("synthetic_kernel")
            .expect("synthetic_kernel should be decoded");
        assert!(module.func(kernel_id).is_kernel);

        for f in module.defined_functions() {
            verify_function(f).expect("decoded function should pass SSA & CFG verification");
        }

        let prov = analyze_module(&module);
        assert!(
            prov.is_conflict_free(),
            "unexpected provenance conflicts: {:?}",
            prov.conflicts
        );
        assert_eq!(prov.kernels_analyzed, 1);

        // Exercise call-site merging with a tiny threshold to force merging `helper`.
        let (mut sub, sub_k) = extract_kernel_module(&module, kernel_id);
        let cfg = MergeConfig {
            cost_threshold: 1,
            ..MergeConfig::default()
        };
        let report = merge_call_sites(&mut sub, sub_k, &cfg).expect("merge_call_sites should work");
        assert!(
            report.after_inlined_insts <= report.before_inlined_insts,
            "merging should not increase inlined size: {report:?}"
        );
        for f in sub.defined_functions() {
            verify_function(f).expect("post-merge function must pass SSA & reducibility checks");
        }
    }

    #[test]
    fn merges_multi_call_sites_inside_nested_loops_with_reducible_cfg() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline))
static float big_eval(device const float *buf, int idx, float acc) {
    float x = buf[idx] + acc;
    for (int i = 0; i < 8; i++) {
        x = x * 1.01f + buf[idx + i];
    }
    return x;
}

kernel void loop_caller(device const float *buf [[buffer(0)]],
                        device float *out [[buffer(1)]]) {
    float acc = 0.0f;
    for (int i = 0; i < 4; i++) {
        acc += big_eval(buf, i, acc);
        if (acc > 1.0f) {
            acc += big_eval(buf, i + 10, acc);
        } else {
            acc -= big_eval(buf, i + 20, acc);
        }
    }
    out[0] = acc;
}
"#;
        let bc = compile_msl_to_bc(msl, &[]).expect("loop_caller MSL should compile");
        let module = decode_bitcode(&bc).expect("bitcode should decode");
        let kid = module.find_function("loop_caller").unwrap();
        let (mut sub, sub_k) = extract_kernel_module(&module, kid);
        let cfg = MergeConfig {
            cost_threshold: 1,
            ..MergeConfig::default()
        };
        let report = merge_call_sites(&mut sub, sub_k, &cfg).expect("loop merge should succeed");
        assert!(
            !report.merged_callees.is_empty(),
            "expected big_eval call sites to be merged"
        );
        for f in sub.defined_functions() {
            verify_function(f).expect("merged loop function must pass SSA + reducibility");
        }
    }

    #[test]
    fn preserves_isfinite_and_nan_semantics_in_bitcode() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;

kernel void check_nan(device const float *in_buf [[buffer(0)]],
                      device int *out_buf [[buffer(1)]]) {
    float x = in_buf[0];
    out_buf[0] = metal::isfinite(x) ? 1 : 0;
    out_buf[1] = metal::isnan(x) ? 1 : 0;
}
"#;
        let bc = compile_msl_to_bc(msl, &[]).expect("NaN/isfinite MSL should compile");
        let module = decode_bitcode(&bc).expect("bitcode should decode");
        let kid = module.find_function("check_nan").expect("check_nan kernel");
        let k = module.func(kid);
        // Must contain an actual FP comparison or fpclass check — not constant-folded away.
        let has_fp_check = k.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| match &inst.kind {
                InstKind::FCmp { .. } => true,
                InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } => {
                    let n = &module.func(*cid).name;
                    n.contains("fpclass") || n.contains("isfinite") || n.contains("isnan")
                }
                InstKind::BinOp {
                    op: BinOp::And,
                    rhs,
                    ..
                } => rhs.as_const().and_then(Constant::as_u128) == Some(0x7f80_0000),
                _ => false,
            })
        });
        assert!(
            has_fp_check,
            "isfinite/isnan must not be folded away (no -ffast-math / -ffinite-math-only)"
        );
    }

    #[test]
    fn unsinks_mixed_psb_and_scratch_pointer_loads() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline))
static void fill_local(thread float *arr, float base) {
    arr[0] = base;
    arr[1] = base + 1.0f;
    arr[2] = base + 2.0f;
    arr[3] = base + 3.0f;
}

kernel void mixed_ptr_load(device const float *dev_buf [[buffer(0)]],
                           device float *out_buf [[buffer(1)]],
                           device const int *flags [[buffer(2)]]) {
    float local_arr[4];
    fill_local(local_arr, dev_buf[0]);
    int f = flags[0];
    int idx = flags[1] & 3;
    const float *p = (f != 0) ? &dev_buf[idx] : &local_arr[idx];
    out_buf[0] = *p;
}
"#;
        let bc = compile_msl_to_bc(msl, &[]).expect("mixed_ptr_load should compile");
        let mut module = decode_bitcode(&bc).expect("mixed_ptr_load should decode");
        let _unsunk = unsink_mixed_pointer_loads(&mut module)
            .expect("unsink_mixed_pointer_loads should succeed");
        let prov = analyze_module(&module);
        assert!(
            prov.is_conflict_free(),
            "expected 0 conflicts after unsinking, got {:?}",
            prov.conflicts
        );
        for f in module.defined_functions() {
            verify_function(f).expect("unsunk function must pass verification");
        }
    }

    #[test]
    fn cycles_full_pipeline_m0_m1_and_call_site_merging() {
        let cycles_path = std::path::Path::new("/home/gast/.cache/agent-tmp/cycles-msl.metal");
        if !cycles_path.is_file() {
            eprintln!("skipping Cycles benchmark test (fixture not present)");
            return;
        }
        let source = std::fs::read_to_string(cycles_path).expect("read cycles-msl.metal");

        let t0 = std::time::Instant::now();
        let bc = compile_msl_to_bc(&source, &[]).expect("cycles-msl.metal should compile cleanly");
        let compile_secs = t0.elapsed().as_secs_f64();

        let t_warm = std::time::Instant::now();
        let bc_warm = compile_msl_to_bc(&source, &[]).expect("warm cache hit should succeed");
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(bc, bc_warm, "warm cache must return identical bitcode");
        eprintln!(
            "clang_msl::compile_msl_to_bc: cold={:.2}s, warm={:.1}ms, {} bytes",
            compile_secs,
            warm_ms,
            bc.len()
        );

        let t1 = std::time::Instant::now();
        let mut module = decode_bitcode(&bc).expect("cycles bitcode should decode with 0 errors");
        let decode_secs = t1.elapsed().as_secs_f64();

        let kernel_count = module.kernels().count();
        let defined_count = module.defined_functions().count();
        let total_decoded_insts: usize = module.defined_functions().map(|f| f.inst_count()).sum();
        for f in module.defined_functions() {
            verify_function(f).unwrap_or_else(|e| {
                panic!("decoded Cycles function {} failed verification: {e}", f.name)
            });
        }
        eprintln!(
            "llvm_psb::decode: {:.2}s, {} kernels, {} defined functions ({} insts), {} total functions",
            decode_secs,
            kernel_count,
            defined_count,
            total_decoded_insts,
            module.functions.len()
        );
        assert_eq!(kernel_count, 78, "expected all 78 Cycles Metal kernels");
        assert!(
            defined_count >= 1200,
            "expected ~1221 defined functions, got {defined_count}"
        );

        let t_u = std::time::Instant::now();
        let unsunk = unsink_mixed_pointer_loads(&mut module)
            .expect("unsink_mixed_pointer_loads should preserve SSA & reducibility");
        let unsink_ms = t_u.elapsed().as_secs_f64() * 1000.0;

        let t2 = std::time::Instant::now();
        let prov = analyze_module(&module);
        let prov_secs = t2.elapsed().as_secs_f64();
        let (typed_allocas, scratch_allocas) = prov.total_allocas();
        eprintln!(
            "llvm_psb::provenance: {:.2}s (unsunk {} mixed ptr loads in {:.1}ms), {} kernels, {} contexts, {} conflicts, allocas=(typed:{}, scratch:{})",
            prov_secs,
            unsunk,
            unsink_ms,
            prov.kernels_analyzed,
            prov.contexts.len(),
            prov.conflicts.len(),
            typed_allocas,
            scratch_allocas
        );
        assert!(
            prov.is_conflict_free(),
            "expected 0 provenance conflicts across all 78 Cycles kernels, found {}",
            prov.conflicts.len()
        );

        let targets = [
            "cycles_metal_integrator_intersect_closest",
            "cycles_metal_integrator_shade_surface",
            "cycles_metal_integrator_shade_surface_raytrace",
            "cycles_metal_integrator_intersect_mnee",
            "cycles_metal_integrator_shade_shadow",
            "cycles_metal_integrator_shade_volume",
        ];
        let cfg = MergeConfig::default();
        for name in targets {
            let fid = module
                .find_function(name)
                .unwrap_or_else(|| panic!("missing kernel {name}"));
            let (mut sub, sub_k) = extract_kernel_module(&module, fid);
            let t_m = std::time::Instant::now();
            let report = merge_call_sites(&mut sub, sub_k, &cfg)
                .unwrap_or_else(|e| panic!("merge_call_sites failed for {name}: {e}"));
            let m_ms = t_m.elapsed().as_secs_f64() * 1000.0;
            let post_prov = analyze_module(&sub);
            assert!(
                post_prov.is_conflict_free(),
                "post-merge provenance conflicts in {name}: {:?}",
                &post_prov.conflicts[..post_prov.conflicts.len().min(5)]
            );
            eprintln!(
                "merge_calls {:48} before={:>9} -> after={:>7} (uniq={:>6}, merged={}, inlined_wrappers={}, post_conflicts={}, {:.1}ms)",
                name,
                report.before_inlined_insts,
                report.after_inlined_insts,
                report.unique_insts,
                report.merged_callees.len(),
                report.inlined_wrappers,
                post_prov.conflicts.len(),
                m_ms
            );
            if name == "cycles_metal_integrator_shade_shadow"
                || name == "cycles_metal_integrator_shade_volume"
            {
                assert!(
                    report.after_inlined_insts <= 350_000,
                    "{name} after_inlined_insts={} exceeds 350k target!",
                    report.after_inlined_insts
                );
            }
        }
    }

    fn validate_spirv_vulkan13(name: &str, words: &[u32]) -> Result<(), String> {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut child = Command::new("/usr/bin/spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn /usr/bin/spirv-val: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(&bytes)
                .map_err(|e| format!("failed to write spirv to spirv-val stdin: {e}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting for spirv-val: {e}"))?;
        if output.status.success() {
            Ok(())
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            Err(format!(
                "spirv-val failed for {name} (status {:?}):\nstderr:\n{stderr}\nstdout:\n{stdout}",
                output.status.code()
            ))
        }
    }

    fn disassemble_spirv(words: &[u32]) -> Result<String, String> {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut child = Command::new("/usr/bin/spirv-dis")
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn /usr/bin/spirv-dis: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(&bytes)
                .map_err(|e| format!("failed to write spirv to spirv-dis stdin: {e}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting for spirv-dis: {e}"))?;
        if output.status.success() {
            Ok(String::from_utf8_lossy(&output.stdout).into_owned())
        } else {
            Err(format!(
                "spirv-dis failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ))
        }
    }

    #[test]
    fn emits_and_validates_synthetic_cycles_abi_kernels() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;

static constant float LUT[4] = {1.25f, 2.5f, 3.75f, 5.0f};

struct TextureParams {
    texture2d<float, access::sample> tex;
};

__attribute__((noinline))
static float eval_helper(device const float *in_buf, thread float *scratch, int idx) {
    float acc = in_buf[idx] + LUT[idx & 3];
    for (int i = 0; i < 4; i++) {
        switch ((idx + i) & 3) {
            case 0: acc += in_buf[i]; break;
            case 1: acc *= 1.05f; break;
            case 2: acc -= 0.25f; break;
            default: acc = metal::fmax(acc, LUT[i]); break;
        }
    }
    *scratch = acc;
    return *scratch;
}

kernel void synthetic_psb_abi(
    device const float *in_buf [[buffer(0)]],
    device float *out_buf [[buffer(1)]],
    device const TextureParams *tex_params [[buffer(2)]],
    threadgroup metal::atomic_int *tg [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float s0 = 0.0f;
    float s1 = 0.0f;
    float r = eval_helper(in_buf, &s0, int(gid)) + eval_helper(in_buf, &s1, int(gid + 1));

    atomic_fetch_add_explicit((threadgroup metal::atomic_uint *)tg, 1u, metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint tg_sum = uint(atomic_load_explicit(tg, metal::memory_order_relaxed));

    simd_vote vote = simd_ballot(r > 0.0f);
    uint active = uint(uint64_t(simd_vote::vote_t(vote)) & 0xffffffffu);

    constexpr sampler samp(address::repeat, filter::linear);
    float4 c = tex_params[0].tex.sample(samp, float2(0.25f, 0.75f));

    if (metal::isfinite(r) && !metal::isnan(c.x)) {
        device metal::atomic_float *af = (device metal::atomic_float *)(out_buf + gid);
        float expected = 0.0f;
        atomic_compare_exchange_weak_explicit(
            af, &expected, r, metal::memory_order_relaxed, metal::memory_order_relaxed);
        atomic_fetch_add_explicit(af, c.x + float(tg_sum + active + lid + lane), metal::memory_order_relaxed);
    }
}

kernel void simple_dispatch_bounds(
    device const float *in_buf [[buffer(0)]],
    device float *out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    out_buf[gid] = in_buf[gid] * 2.0f;
}
"#;
        let lib = compile_msl_psb_library(msl, &[]).expect("synthetic PSB library should compile");
        assert_eq!(lib.kernel_names().len(), 2);

        let a1 = lib
            .translate_kernel("synthetic_psb_abi")
            .expect("synthetic_psb_abi should emit SPIR-V");
        assert!(a1.uses_workgroup_mem, "expected uses_workgroup_mem=true");
        assert!(
            a1.uses_bindless_textures,
            "expected uses_bindless_textures=true"
        );
        assert!(
            a1.uses_atomic_float_add,
            "expected uses_atomic_float_add=true"
        );
        assert!(a1.uses_subgroups, "expected uses_subgroups=true");
        assert!(!a1.uses_ray_query, "expected uses_ray_query=false");
        validate_spirv_vulkan13(&a1.name, &a1.words).expect("synthetic_psb_abi must pass spirv-val");
        let dis1 = disassemble_spirv(&a1.words).expect("spirv-dis should succeed");
        assert!(
            !dis1.contains("RayQueryKHR") && !dis1.contains("SPV_KHR_ray_query"),
            "non-RT kernel must not emit RayQueryKHR capability or extension"
        );

        let a2 = lib
            .translate_kernel("simple_dispatch_bounds")
            .expect("simple_dispatch_bounds should emit SPIR-V");
        assert!(!a2.uses_workgroup_mem, "expected uses_workgroup_mem=false");
        assert!(
            !a2.uses_bindless_textures,
            "expected uses_bindless_textures=false"
        );
        assert!(!a2.uses_ray_query, "expected uses_ray_query=false");
        validate_spirv_vulkan13(&a2.name, &a2.words)
            .expect("simple_dispatch_bounds must pass spirv-val");
    }

    #[test]
    fn metalrt_opaque_fast_path_emits_and_validates_spirv() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

struct HitOut {
    uint hit_type;
    uint prim_id;
    uint geom_id;
    uint inst_id;
    uint user_inst_id;
    uint front_facing;
    float dist;
    float u;
    float v;
    float xform_sum;
};

kernel void rt_opaque_closest(
    instance_acceleration_structure accel_struct [[buffer(0)]],
    device const float4 *rays [[buffer(1)]],
    device HitOut *out [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    ray r;
    r.origin = rays[gid * 2].xyz;
    r.direction = rays[gid * 2 + 1].xyz;
    r.min_distance = 0.001f;
    r.max_distance = 1000.0f;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(false);
    inter.set_triangle_cull_mode(triangle_cull_mode::back);

    auto res = inter.intersect(r, accel_struct, 0xFFu);
    HitOut h;
    h.hit_type = uint(res.type);
    h.prim_id = res.primitive_id;
    h.geom_id = res.geometry_id;
    h.inst_id = res.instance_id;
    h.user_inst_id = res.user_instance_id;
    h.front_facing = res.triangle_front_facing ? 1u : 0u;
    h.dist = res.distance;
    h.u = res.triangle_barycentric_coord.x;
    h.v = res.triangle_barycentric_coord.y;
    float3 p_world = res.object_to_world_transform * float4(1.0f, 2.0f, 3.0f, 1.0f);
    float3 p_obj = res.world_to_object_transform * float4(p_world.x, p_world.y, p_world.z, 1.0f);
    h.xform_sum = p_obj.x + p_obj.y + p_obj.z;
    out[gid] = h;
}
"#;
        let lib = compile_msl_psb_library(msl, &[]).expect("rt_opaque_closest should compile");
        assert_eq!(lib.kernel_names(), &["rt_opaque_closest"]);
        let art = lib
            .translate_kernel("rt_opaque_closest")
            .expect("rt_opaque_closest should emit SPIR-V");
        assert!(art.uses_ray_query, "expected uses_ray_query=true");
        validate_spirv_vulkan13(&art.name, &art.words)
            .expect("rt_opaque_closest must pass spirv-val --target-env vulkan1.3");
        let dis = disassemble_spirv(&art.words).expect("spirv-dis should succeed");
        for needle in [
            "OpCapability RayQueryKHR",
            "OpExtension \"SPV_KHR_ray_query\"",
            "OpTypeAccelerationStructureKHR",
            "OpTypeRayQueryKHR",
            "OpConvertUToAccelerationStructureKHR",
            "OpRayQueryInitializeKHR",
            "OpRayQueryProceedKHR",
            "OpRayQueryGetIntersectionTypeKHR",
            "OpRayQueryGetIntersectionTKHR",
            "OpRayQueryGetIntersectionBarycentricsKHR",
            "OpRayQueryGetIntersectionFrontFaceKHR",
            "OpRayQueryGetIntersectionPrimitiveIndexKHR",
            "OpRayQueryGetIntersectionGeometryIndexKHR",
            "OpRayQueryGetIntersectionInstanceIdKHR",
            "OpRayQueryGetIntersectionInstanceCustomIndexKHR",
            "OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR",
            "OpRayQueryGetIntersectionObjectToWorldKHR",
            "OpRayQueryGetIntersectionWorldToObjectKHR",
        ] {
            assert!(
                dis.contains(needle),
                "expected `{needle}` in rt_opaque_closest SPIR-V:\n{dis}"
            );
        }
        assert!(
            !dis.contains("OpRayQueryConfirmIntersectionKHR"),
            "opaque fast-path should not emit candidate OpRayQueryConfirmIntersectionKHR"
        );
        assert!(
            !dis.contains("OpRayQueryGenerateIntersectionKHR"),
            "opaque fast-path should not emit OpRayQueryGenerateIntersectionKHR"
        );
    }

    #[test]
    fn metalrt_non_opaque_ift_triangle_intersection_emits_and_validates_spirv() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

struct CustomPayload {
    float alpha_acc;
    uint visited;
};

struct TriFilterResult {
    bool accept [[accept_intersection]];
    bool continue_search [[continue_search]];
};

// Kernel intentionally placed BEFORE [[intersection(...)]] handler (Cycles source layout).
kernel void rt_non_opaque_ift(
    instance_acceleration_structure accel_struct [[buffer(0)]],
    intersection_function_table<triangle_data, instancing> ift [[buffer(1)]],
    device const float4 *rays [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ray r;
    r.origin = rays[gid * 2].xyz;
    r.direction = rays[gid * 2 + 1].xyz;
    r.min_distance = 0.001f;
    r.max_distance = 500.0f;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::non_opaque);
    inter.accept_any_intersection(false);

    CustomPayload payload;
    payload.alpha_acc = 1.0f;
    payload.visited = 0u;

    auto res = inter.intersect(r, accel_struct, 0xFFu, ift, payload);
    out[gid] = float4(
        res.type == intersection_type::triangle ? res.distance : -1.0f,
        payload.alpha_acc,
        float(payload.visited),
        float(res.user_instance_id));
}

[[intersection(triangle, triangle_data, instancing)]]
TriFilterResult custom_alpha_filter(
    device const float *opacity_table [[buffer(0)]],
    ray_data CustomPayload &payload [[payload]],
    uint user_inst [[user_instance_id]],
    uint prim_id [[primitive_id]],
    uint geom_id [[geometry_id]],
    uint inst_id [[instance_id]],
    float2 bary [[barycentric_coord]],
    bool front_facing [[front_facing]],
    float ray_t [[distance]])
{
    TriFilterResult result;
    payload.visited += 1u;
    float alpha = opacity_table[(user_inst + prim_id + geom_id + inst_id) & 1023u];
    float weight = front_facing ? bary.x : bary.y;
    payload.alpha_acc *= (1.0f - alpha * weight);
    if (alpha > 0.5f && ray_t > 0.01f) {
        result.accept = true;
        result.continue_search = false;
    } else {
        result.accept = false;
    }
    return result;
}
"#;
        let lib = compile_msl_psb_library(msl, &[]).expect("rt_non_opaque_ift should compile");
        assert_eq!(
            lib.kernel_names(),
            &["rt_non_opaque_ift"],
            "[[intersection(...)]] helper must not be exported as a compute kernel"
        );
        let art = lib
            .translate_kernel("rt_non_opaque_ift")
            .expect("rt_non_opaque_ift should emit SPIR-V");
        assert!(art.uses_ray_query, "expected uses_ray_query=true");
        validate_spirv_vulkan13(&art.name, &art.words)
            .expect("rt_non_opaque_ift must pass spirv-val --target-env vulkan1.3");
        let dis = disassemble_spirv(&art.words).expect("spirv-dis should succeed");
        for needle in [
            "OpCapability RayQueryKHR",
            "OpRayQueryInitializeKHR",
            "OpRayQueryProceedKHR",
            "OpRayQueryConfirmIntersectionKHR",
            "OpRayQueryTerminateKHR",
            "OpRayQueryGetIntersectionInstanceCustomIndexKHR",
            "OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR",
        ] {
            assert!(
                dis.contains(needle),
                "expected `{needle}` in rt_non_opaque_ift SPIR-V:\n{dis}"
            );
        }
    }

    #[test]
    fn metalrt_bounding_box_procedural_intersection_emits_and_validates_spirv() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

struct ProceduralResult {
    bool accept [[accept_intersection]];
    bool continue_search [[continue_search]];
    float distance [[distance]];
};

[[intersection(bounding_box, triangle_data, instancing)]]
ProceduralResult sphere_intersect(
    device const float4 *spheres [[buffer(0)]],
    float3 ray_origin [[origin]],
    float3 ray_direction [[direction]],
    float min_distance [[min_distance]],
    float max_distance [[max_distance]],
    uint prim_id [[primitive_id]],
    uint user_inst [[user_instance_id]])
{
    ProceduralResult res;
    float4 sph = spheres[(user_inst + prim_id) & 255u];
    float3 oc = ray_origin - sph.xyz;
    float b = dot(oc, ray_direction);
    float c = dot(oc, oc) - sph.w * sph.w;
    float disc = b * b - c;
    if (disc >= 0.0f) {
        float t = -b - sqrt(disc);
        if (t >= min_distance && t <= max_distance) {
            res.accept = true;
            res.continue_search = true;
            res.distance = t;
        }
    }
    return res;
}

kernel void rt_procedural_aabb(
    instance_acceleration_structure accel_struct [[buffer(0)]],
    intersection_function_table<triangle_data, instancing> ift [[buffer(1)]],
    device const float4 *rays [[buffer(2)]],
    device float2 *out [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ray r;
    r.origin = rays[gid * 2].xyz;
    r.direction = rays[gid * 2 + 1].xyz;
    r.min_distance = 0.001f;
    r.max_distance = 1000.0f;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::bounding_box);
    auto res = inter.intersect(r, accel_struct, 0xFFu, ift);
    out[gid] = float2(
        res.type == intersection_type::bounding_box ? res.distance : -1.0f,
        float(res.primitive_id));
}
"#;
        let lib = compile_msl_psb_library(msl, &[]).expect("rt_procedural_aabb should compile");
        assert_eq!(lib.kernel_names(), &["rt_procedural_aabb"]);
        let art = lib
            .translate_kernel("rt_procedural_aabb")
            .expect("rt_procedural_aabb should emit SPIR-V");
        assert!(art.uses_ray_query, "expected uses_ray_query=true");
        validate_spirv_vulkan13(&art.name, &art.words)
            .expect("rt_procedural_aabb must pass spirv-val --target-env vulkan1.3");
        let dis = disassemble_spirv(&art.words).expect("spirv-dis should succeed");
        for needle in [
            "OpCapability RayQueryKHR",
            "OpRayQueryInitializeKHR",
            "OpRayQueryProceedKHR",
            "OpRayQueryGenerateIntersectionKHR",
        ] {
            assert!(
                dis.contains(needle),
                "expected `{needle}` in rt_procedural_aabb SPIR-V:\n{dis}"
            );
        }
    }

    #[test]
    fn metalrt_noinline_helper_shares_private_ray_query_var() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
using namespace metal::raytracing;

__attribute__((noinline))
static uint query_candidate_prim() {
    return __rosemary_rq_prim_id(0u, 0u) + __rosemary_rq_inst_id(0u, 0u);
}

kernel void rt_shared_rq_helper(
    instance_acceleration_structure accel_struct [[buffer(0)]],
    device const float4 *rays [[buffer(1)]],
    device uint *out [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    __rosemary_rq_init(0u, accel_struct.handle, 2u, 0xFFu,
                       rays[gid * 2].xyz, 0.001f, rays[gid * 2 + 1].xyz, 1000.0f);
    uint acc = 0u;
    while (__rosemary_rq_proceed(0u)) {
        acc += query_candidate_prim();
        __rosemary_rq_confirm(0u);
    }
    out[gid] = acc;
}
"#;
        let lib = compile_msl_psb_library(msl, &[]).expect("rt_shared_rq_helper should compile");
        let art = lib
            .translate_kernel("rt_shared_rq_helper")
            .expect("rt_shared_rq_helper should emit SPIR-V");
        assert!(art.uses_ray_query);
        validate_spirv_vulkan13(&art.name, &art.words)
            .expect("rt_shared_rq_helper must pass spirv-val --target-env vulkan1.3");
        let dis = disassemble_spirv(&art.words).expect("spirv-dis should succeed");
        let rq_type = dis
            .lines()
            .find_map(|l| {
                let (lhs, rhs) = l.split_once(" = ")?;
                (rhs.trim() == "OpTypeRayQueryKHR").then(|| lhs.trim().to_string())
            })
            .expect("OpTypeRayQueryKHR missing");
        let rq_ptr_priv = dis
            .lines()
            .find_map(|l| {
                let (lhs, rhs) = l.split_once(" = ")?;
                (rhs.trim() == format!("OpTypePointer Private {rq_type}"))
                    .then(|| lhs.trim().to_string())
            })
            .expect("Private OpTypePointer to OpTypeRayQueryKHR missing");
        let rq_vars: Vec<&str> = dis
            .lines()
            .filter(|l| l.contains(&format!("OpVariable {rq_ptr_priv} Private")))
            .collect();
        assert_eq!(
            rq_vars.len(),
            1,
            "expected exactly one shared Private RayQueryKHR variable across caller and noinline helper:\n{dis}"
        );
        assert!(
            !dis.contains(&format!("OpTypePointer Function {rq_type}")),
            "must not allocate separate per-function Function-scoped RayQueryKHR variables:\n{dis}"
        );
    }

    #[test]
    fn cycles_metalrt_kernels_compile_and_validate_spirv_vulkan13() {
        let cycles_path = std::path::Path::new("/home/gast/.cache/agent-tmp/cycles-msl.metal");
        if !cycles_path.is_file() {
            eprintln!("skipping Cycles MetalRT test (fixture not present)");
            return;
        }
        let source = std::fs::read_to_string(cycles_path).expect("read cycles-msl.metal");
        let macros = vec![("__KERNEL_METALRT__".to_string(), "1".to_string())];
        let t_lib = std::time::Instant::now();
        let lib = compile_msl_psb_library(&source, &macros)
            .expect("compile_msl_psb_library with -D__KERNEL_METALRT__=1 should succeed");
        eprintln!(
            "Cycles MetalRT compile_msl_psb_library: {:.2}s, {} kernels",
            t_lib.elapsed().as_secs_f64(),
            lib.kernel_names().len()
        );
        assert_eq!(lib.kernel_names().len(), 78, "expected all 78 Cycles kernels");

        let rt_kernels = [
            "cycles_metal_integrator_intersect_closest",
            "cycles_metal_integrator_intersect_shadow",
            "cycles_metal_integrator_intersect_subsurface",
            "cycles_metal_integrator_intersect_volume_stack",
            "cycles_metal_integrator_intersect_dedicated_light",
            "cycles_metal_integrator_shade_surface_raytrace",
        ];
        let mut rt_validated = 0usize;
        for name in rt_kernels {
            let t_k = std::time::Instant::now();
            let art = lib
                .translate_kernel(name)
                .unwrap_or_else(|e| panic!("Cycles MetalRT emit failed for {name}: {e}"));
            let emit_ms = t_k.elapsed().as_secs_f64() * 1000.0;
            validate_spirv_vulkan13(&art.name, &art.words)
                .unwrap_or_else(|e| panic!("Cycles MetalRT spirv-val failed for {name}: {e}"));
            assert!(
                art.uses_ray_query,
                "expected Cycles MetalRT kernel {name} to set uses_ray_query=true"
            );
            eprintln!(
                "PASS(MetalRT) {:48} words={:>7} emit={:>7.1}ms rq={} wg={} tex={} scratch={}B",
                art.name,
                art.words.len(),
                emit_ms,
                art.uses_ray_query,
                art.uses_workgroup_mem,
                art.uses_bindless_textures,
                art.scratch_bytes
            );
            rt_validated += 1;
        }
        assert_eq!(rt_validated, rt_kernels.len());

        // Non-RT kernel in the same library must still NOT emit RayQueryKHR.
        let reset = lib
            .translate_kernel("cycles_metal_integrator_reset")
            .expect("cycles_metal_integrator_reset should emit SPIR-V");
        assert!(
            !reset.uses_ray_query,
            "cycles_metal_integrator_reset must not set uses_ray_query"
        );
        validate_spirv_vulkan13(&reset.name, &reset.words)
            .expect("cycles_metal_integrator_reset must pass spirv-val");
    }

    #[test]
    fn cycles_all_78_kernels_emit_and_validate_spirv_vulkan13() {
        let cycles_path = std::path::Path::new("/home/gast/.cache/agent-tmp/cycles-msl.metal");
        if !cycles_path.is_file() {
            eprintln!("skipping Cycles 78-kernel SPIR-V validation test (fixture not present)");
            return;
        }
        let source = std::fs::read_to_string(cycles_path).expect("read cycles-msl.metal");
        let t_lib = std::time::Instant::now();
        let lib = compile_msl_psb_library(&source, &[])
            .expect("compile_msl_psb_library should succeed on cycles-msl.metal");
        eprintln!(
            "compile_msl_psb_library: {:.2}s, {} kernels",
            t_lib.elapsed().as_secs_f64(),
            lib.kernel_names().len()
        );
        assert_eq!(lib.kernel_names().len(), 78, "expected all 78 Cycles kernels");

        let highlight: std::collections::HashSet<&str> = [
            "cycles_metal_integrator_reset",
            "cycles_metal_prefix_sum",
            "cycles_metal_integrator_intersect_closest",
            "cycles_metal_integrator_shade_surface",
            "cycles_metal_integrator_shade_shadow",
            "cycles_metal_integrator_shade_volume",
            "cycles_metal_film_convert_combined_half_rgba",
        ]
        .into_iter()
        .collect();

        let filter: Option<Vec<String>> = std::env::var("CYCLES_KERNEL_FILTER")
            .ok()
            .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());

        let mut passed = 0usize;
        let mut tested = 0usize;
        let mut failures: Vec<(String, String)> = Vec::new();
        let t_all = std::time::Instant::now();

        for (ki, name) in lib.kernel_names().iter().enumerate() {
            if let Some(ref flt) = filter
                && !flt.iter().any(|pat| name.contains(pat.as_str()))
            {
                continue;
            }
            tested += 1;
            let t_k = std::time::Instant::now();
            match lib.translate_kernel(name) {
                Ok(art) => {
                    let emit_ms = t_k.elapsed().as_secs_f64() * 1000.0;
                    match validate_spirv_vulkan13(&art.name, &art.words) {
                        Ok(()) => {
                            passed += 1;
                            if highlight.contains(name.as_str()) || filter.is_some() {
                                eprintln!(
                                    "PASS [{}/78] {:48} words={:>7} emit={:>7.1}ms wg={} tex={} fadd={} sg={} scratch={}B const={}B",
                                    ki + 1,
                                    art.name,
                                    art.words.len(),
                                    emit_ms,
                                    art.uses_workgroup_mem,
                                    art.uses_bindless_textures,
                                    art.uses_atomic_float_add,
                                    art.uses_subgroups,
                                    art.scratch_bytes,
                                    art.const_bytes
                                );
                            }
                        }
                        Err(e) => {
                            eprintln!("FAIL(val)  [{}/78] {name}: {e}", ki + 1);
                            failures.push((name.clone(), e));
                        }
                    }
                }
                Err(e) => {
                    eprintln!("FAIL(emit) [{}/78] {name}: {e}", ki + 1);
                    failures.push((name.clone(), e.to_string()));
                }
            }
        }

        eprintln!(
            "Cycles SPIR-V validation summary: {}/{} passed in {:.2}s ({} failures)",
            passed,
            tested,
            t_all.elapsed().as_secs_f64(),
            failures.len()
        );
        assert!(
            failures.is_empty(),
            "{} of {} Cycles kernels failed SPIR-V emission/validation (first 5): {:#?}",
            failures.len(),
            tested,
            &failures[..failures.len().min(5)]
        );
        if filter.is_none() {
            assert_eq!(passed, 78);
        }
    }

    #[test]
    fn specializes_function_constants_including_enum_indices_and_defined_checks() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;

enum MyFcIds {
    FC_MODE = 0,
    FC_FLAG = 1,
    FC_SCALE = 2,
    FC_COLOR = 3,
};

constant uint k_mode [[function_constant(FC_MODE)]];
constant bool k_flag [[function_constant(FC_FLAG)]];
constant float k_scale [[function_constant(FC_SCALE)]];
constant float4 k_color [[function_constant(FC_COLOR)]];

kernel void fc_specialize_test(
    device const float *in_buf [[buffer(0)]],
    device float *out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint m = is_function_constant_defined(k_mode) ? k_mode : 7u;
    float s = is_function_constant_defined(k_scale) ? k_scale : 1.0f;
    float4 c = is_function_constant_defined(k_color) ? k_color : float4(0.0f);
    float v = in_buf[gid] * s;
    if (m == 1u && k_flag) {
        out_buf[gid] = v + c.x + c.w + 100.0f;
    } else if (m == 0u) {
        out_buf[gid] = v + 10.0f;
    } else {
        out_buf[gid] = v + float(m);
    }
}
"#;
        let lib = compile_msl_psb_library(msl, &[]).expect("FC test MSL should compile");
        let fcs = lib.function_constants();
        assert_eq!(fcs.len(), 4, "expected 4 function constants, got {fcs:?}");
        assert_eq!(fcs[0].index, 0);
        assert_eq!(fcs[0].name, "k_mode");
        assert_eq!(fcs[1].index, 1);
        assert_eq!(fcs[1].name, "k_flag");
        assert_eq!(fcs[2].index, 2);
        assert_eq!(fcs[2].name, "k_scale");
        assert_eq!(fcs[3].index, 3);
        assert_eq!(fcs[3].name, "k_color");

        // Unspecialized: valid SPIR-V.
        let art_default = lib
            .translate_kernel_with_constants("fc_specialize_test", &FunctionConstantValues::new())
            .expect("default specialization should succeed");
        validate_spirv_vulkan13("fc_default", &art_default.words)
            .expect("default FC SPIR-V must validate");

        // Mode 0:
        let mut fc0 = FunctionConstantValues::new();
        fc0.set_index(0, crate::MTL_DATA_TYPE_UINT, &0u32.to_le_bytes())
            .unwrap();
        fc0.set_index(1, crate::MTL_DATA_TYPE_BOOL, &[0u8]).unwrap();
        fc0.set_index(2, crate::MTL_DATA_TYPE_FLOAT, &2.5f32.to_le_bytes())
            .unwrap();
        lib.validate_constants(&fc0).expect("fc0 must validate");
        let art0 = lib
            .translate_kernel_with_constants("fc_specialize_test", &fc0)
            .expect("fc0 specialization should succeed");
        validate_spirv_vulkan13("fc0", &art0.words).expect("fc0 SPIR-V must validate");

        // Mode 1 with bool=true and float4 color:
        let mut fc1 = FunctionConstantValues::new();
        fc1.set_index(0, crate::MTL_DATA_TYPE_UINT, &1u32.to_le_bytes())
            .unwrap();
        fc1.set_index(1, crate::MTL_DATA_TYPE_BOOL, &[1u8]).unwrap();
        fc1.set_index(2, crate::MTL_DATA_TYPE_FLOAT, &3.0f32.to_le_bytes())
            .unwrap();
        let mut color_bytes = [0u8; 16];
        for (i, f) in [1.5f32, 2.5, 3.5, 4.5].iter().enumerate() {
            color_bytes[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
        }
        const MTL_DATA_TYPE_FLOAT4: u64 = crate::MTL_DATA_TYPE_FLOAT + 3;
        fc1.set_index(3, MTL_DATA_TYPE_FLOAT4, &color_bytes)
            .unwrap();
        lib.validate_constants(&fc1).expect("fc1 must validate");
        let art1 = lib
            .translate_kernel_with_constants("fc_specialize_test", &fc1)
            .expect("fc1 specialization should succeed");
        validate_spirv_vulkan13("fc1", &art1.words).expect("fc1 SPIR-V must validate");

        assert_ne!(
            art0.words, art1.words,
            "distinct function constant values must produce distinct SPIR-V"
        );
        assert_ne!(
            art0.words, art_default.words,
            "specialized SPIR-V must differ from unspecialized default"
        );

        // On-disk PSB SPIR-V cache miss -> write -> hit roundtrip.
        let stats_before = psb_cache_stats();
        let cached_a = lib
            .translate_kernel_cached("fc_specialize_test", &fc1)
            .expect("cached translate (1st call) should succeed");
        let cached_b = lib
            .translate_kernel_cached("fc_specialize_test", &fc1)
            .expect("cached translate (2nd call) should hit disk cache");
        let stats_after = psb_cache_stats();
        assert_eq!(cached_a.words, cached_b.words);
        assert_eq!(cached_a.words, art1.words);
        assert!(
            stats_after.hits > stats_before.hits,
            "expected on-disk PSB SPIR-V cache hit (before={stats_before:?}, after={stats_after:?})"
        );
    }

    #[test]
    fn cycles_exposes_function_constants_and_specializes_cleanly() {
        let cycles_path = std::path::Path::new("/home/gast/.cache/agent-tmp/cycles-msl.metal");
        if !cycles_path.is_file() {
            return;
        }
        let source = std::fs::read_to_string(cycles_path).expect("read cycles-msl.metal");
        let lib = compile_msl_psb_library(&source, &[])
            .expect("compile_msl_psb_library should succeed on cycles-msl.metal");
        let fcs = lib.function_constants();
        assert!(
            fcs.len() >= 100,
            "expected Cycles to expose >100 function constants, got {}",
            fcs.len()
        );
        let features = fcs
            .iter()
            .find(|fc| fc.name == "kernel_data_kernel_features")
            .expect("expected kernel_data_kernel_features function constant");
        assert!(features.index > 0);

        let mut values = FunctionConstantValues::new();
        values
            .set_index(
                features.index,
                crate::MTL_DATA_TYPE_ULONG,
                &0x1234u64.to_le_bytes(),
            )
            .unwrap();
        lib.validate_constants(&values)
            .expect("Cycles kernel_features constant should validate");
        let art = lib
            .translate_kernel_with_constants("cycles_metal_integrator_reset", &values)
            .expect("specialized cycles_metal_integrator_reset should emit SPIR-V");
        validate_spirv_vulkan13(&art.name, &art.words)
            .expect("specialized cycles_metal_integrator_reset must pass spirv-val");
    }

    #[test]
    fn cycles_clang23_real_bc_all_kernels_emit_and_validate_spirv_vulkan13() {
        let dir_str = std::env::var("CLANG23_BC_DIR")
            .unwrap_or_else(|_| "/home/gast/.cache/agent-tmp/cycles-clang23".to_string());
        let dir = std::path::Path::new(&dir_str);
        if !dir.is_dir() {
            eprintln!("skipping real Clang 23 Cycles .bc test (directory not present)");
            return;
        }
        let mut bc_paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .expect("read cycles-clang23 dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("bc"))
            .collect();
        bc_paths.sort();
        if bc_paths.is_empty() {
            eprintln!("skipping real Clang 23 Cycles .bc test (no .bc files present)");
            return;
        }

        let mut total_passed = 0usize;
        let mut total_kernels = 0usize;
        let mut all_failures: Vec<(String, String)> = Vec::new();

        for path in &bc_paths {
            let bc = std::fs::read(path).expect("read .bc file");
            let mut module = decode_bitcode(&bc)
                .unwrap_or_else(|e| panic!("decode_bitcode failed for {}: {e}", path.display()));
            unsink_mixed_pointer_loads(&mut module).unwrap_or_else(|e| {
                panic!("unsink_mixed_pointer_loads failed for {}: {e}", path.display())
            });

            let non_pow2_widths: std::collections::BTreeSet<u32> = module
                .types
                .iter()
                .filter_map(|t| match t {
                    LlvmType::Integer(b) if !matches!(b, 1 | 8 | 16 | 32 | 64) => Some(*b),
                    _ => None,
                })
                .collect();
            let decls: std::collections::BTreeSet<String> = module
                .functions
                .iter()
                .filter(|f| f.is_declaration)
                .map(|f| f.name.clone())
                .collect();
            let kernel_names: Vec<String> =
                module.kernels().map(|f| f.name.clone()).collect();
            eprintln!(
                "=== {} ({} kernels, non-pow2 ints={:?}, {} decls) ===",
                path.file_name().unwrap().to_string_lossy(),
                kernel_names.len(),
                non_pow2_widths,
                decls.len()
            );
            for d in &decls {
                if d.starts_with("llvm.") {
                    eprintln!("  decl: {d}");
                }
            }

            let filter: Option<String> = std::env::var("CLANG23_KERNEL_FILTER").ok();
            let mut passed = 0usize;
            for name in &kernel_names {
                if let Some(ref flt) = filter
                    && !name.contains(flt.as_str())
                {
                    continue;
                }
                total_kernels += 1;
                match translate_llvm_psb_kernel(&module, name) {
                    Ok(art) => match validate_spirv_vulkan13(&art.name, &art.words) {
                        Ok(()) => {
                            passed += 1;
                            total_passed += 1;
                        }
                        Err(e) => {
                            eprintln!("FAIL(val)  {name}: {e}");
                            if filter.is_some()
                                && let Ok(dis) = disassemble_spirv(&art.words)
                            {
                                for (ln, line) in dis.lines().enumerate() {
                                    if line.contains("%2744")
                                        || line.contains("%2885")
                                        || line.contains("%2566")
                                        || line.contains("%2501")
                                    {
                                        eprintln!("  L{}: {}", ln + 1, line);
                                    }
                                }
                            }
                            all_failures.push((name.clone(), e));
                        }
                    },
                    Err(e) => {
                        eprintln!("FAIL(emit) {name}: {e}");
                        all_failures.push((name.clone(), e.to_string()));
                    }
                }
            }
            eprintln!(
                "=== {}: {}/{} passed ===",
                path.file_name().unwrap().to_string_lossy(),
                passed,
                kernel_names.len()
            );
        }

        eprintln!(
            "Clang 23 real .bc summary: {total_passed}/{total_kernels} passed ({} failures)",
            all_failures.len()
        );
        assert!(
            all_failures.is_empty(),
            "{} of {} real Clang 23 kernels failed (first 10): {:#?}",
            all_failures.len(),
            total_kernels,
            &all_failures[..all_failures.len().min(10)]
        );
    }

    #[test]
    fn cycles_clang23_shade_background_specializes_light_pass_flag() {
        let path = std::path::Path::new(
            "/home/gast/.cache/agent-tmp/cycles-clang23/857d94143ef71a976d733231e96de06eb74280d5445a3313f8514c3432ee955c.bc",
        );
        if !path.is_file() {
            return;
        }
        let bc = std::fs::read(path).expect("read 857d bc");
        let mut module = decode_bitcode(&bc).expect("decode 857d bc");
        unsink_mixed_pointer_loads(&mut module).expect("unsink");
        for name in [
            "kernel_data_film_pass_flag",
            "kernel_data_film_denoising_pass_flag",
            "kernel_data_film_light_pass_flag",
            "kernel_data_film_pass_stride",
            "kernel_data_film_pass_combined",
            "kernel_data_film_pass_volume_majorant",
            "kernel_data_film_pass_volume_majorant_sample_count",
            "kernel_data_kernel_features",
        ] {
            let fc = module.function_constants.iter().find(|f| f.name == name);
            eprintln!("FC {name}: {fc:?}");
        }
        let mut vals = FunctionConstantValues::new();
        // Mirror real Cycles scene constants where every unused pass is -1,
        // `light_pass_flag = 2` (PASSMASK(COMBINED)), `pass_stride = 4`,
        // `pass_combined = 0`, and `kernel_features = 0x80000803`.
        for idx in [40u32, 41, 42, 63, 64, 66, 67, 71, 72, 77] {
            vals.set_index(idx, crate::MTL_DATA_TYPE_INT, &(-1i32).to_le_bytes())
                .unwrap();
        }
        vals.set_index(37, crate::MTL_DATA_TYPE_INT, &2i32.to_le_bytes())
            .unwrap();
        vals.set_index(38, crate::MTL_DATA_TYPE_INT, &4i32.to_le_bytes())
            .unwrap();
        vals.set_index(39, crate::MTL_DATA_TYPE_INT, &0i32.to_le_bytes())
            .unwrap();
        vals.set_index(275, crate::MTL_DATA_TYPE_ULONG, &0x8000_0803u64.to_le_bytes())
            .unwrap();
        let art = translate_llvm_psb_kernel_with_constants(
            &module,
            "cycles_metal_integrator_shade_background",
            &vals,
        )
        .expect("translate shade_background");
        validate_spirv_vulkan13(&art.name, &art.words).expect("validate");
        let dis = disassemble_spirv(&art.words).expect("dis");
        let atomic_fadd_count = dis.matches("OpAtomicFAddEXT").count();
        eprintln!(
            "Specialized shade_background with light_pass_flag=2, features=0x80000803: words={}, OpAtomicFAddEXT={}",
            art.words.len(),
            atomic_fadd_count
        );

        let mut zero_vals = vals.clone();
        zero_vals
            .set_index(37, crate::MTL_DATA_TYPE_INT, &0i32.to_le_bytes())
            .unwrap();
        let zero_art = translate_llvm_psb_kernel_with_constants(
            &module,
            "cycles_metal_integrator_shade_background",
            &zero_vals,
        )
        .expect("translate shade_background (flag=0)");
        let zero_dis = disassemble_spirv(&zero_art.words).expect("dis0");
        let zero_atomics = zero_dis.matches("OpAtomicFAddEXT").count();
        eprintln!(
            "Specialized shade_background with light_pass_flag=0: words={}, OpAtomicFAddEXT={}",
            zero_art.words.len(),
            zero_atomics
        );
        assert!(
            atomic_fadd_count >= zero_atomics + 4,
            "expected pass_combined (4+ OpAtomicFAddEXT) to survive when light_pass_flag=2 (got {atomic_fadd_count} vs {zero_atomics} when flag=0)"
        );
    }

    #[test]
    fn interprocedural_private_scratch_nested_pointer_stays_private_scratch() {
        let src = r#"
#include <metal_stdlib>
using namespace metal;

struct FresnelData {
    float f0;
    float f82;
};

struct MicrofacetBsdf {
    float weight;
    int fresnel_type;
    thread void *fresnel;
};

struct ShaderData {
    alignas(16) uint8_t closure_pool[256];
    int used_bytes;
};

struct KernelCtx {
    device float *out;
};

__attribute__((noinline))
static thread void *alloc_extra(thread ShaderData *sd, int bytes) {
    int off = sd->used_bytes;
    sd->used_bytes = off + bytes;
    return sd->closure_pool + off;
}

__attribute__((noinline))
static void setup_fresnel(thread MicrofacetBsdf *bsdf, thread FresnelData *f) {
    bsdf->fresnel_type = 1;
    bsdf->fresnel = (thread void *)f;
}

__attribute__((noinline))
static float eval_bsdf(thread KernelCtx *ctx, thread const MicrofacetBsdf *bsdf, uint gid) {
    thread const FresnelData *f = (thread const FresnelData *)bsdf->fresnel;
    float base = ctx->out[gid];
    return base + f->f0 * bsdf->weight + f->f82;
}

kernel void test_nested_private_ptr(device float *out [[buffer(0)]],
                                    uint gid [[thread_position_in_grid]]) {
    KernelCtx ctx;
    ctx.out = out;
    ShaderData sd;
    sd.used_bytes = 0;

    thread MicrofacetBsdf *bsdf = (thread MicrofacetBsdf *)alloc_extra(&sd, 32);
    bsdf->weight = 0.5f;
    thread FresnelData *f = (thread FresnelData *)alloc_extra(&sd, 16);
    f->f0 = 0.95f;
    f->f82 = 0.32f;
    setup_fresnel(bsdf, f);

    out[gid] = eval_bsdf(&ctx, bsdf, gid);
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile");
        let mut module = decode_bitcode(&bc).expect("decode bc");
        unsink_mixed_pointer_loads(&mut module).expect("unsink");
        let prov = analyze_module(&module);
        assert!(
            prov.is_conflict_free(),
            "unexpected provenance conflicts: {:?}",
            prov.conflicts
        );
        // Verify `eval_bsdf` classifies the loaded `bsdf->fresnel` pointer as
        // `PrivateScratch` while keeping `ctx->out` as `Psb`.
        let mut saw_eval = false;
        let mut saw_private_ptr_load = false;
        let mut saw_psb_ptr_load = false;
        for (ctx, fp) in &prov.contexts {
            let func = module.func(ctx.func);
            if !func.name.contains("eval_bsdf") {
                continue;
            }
            saw_eval = true;
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let (Some(res), ir::InstKind::Load { ty, .. }) = (inst.result, &inst.kind)
                        && module.ty(*ty).is_pointer()
                    {
                        match fp.value_prov.get(&res).copied() {
                            Some(Provenance::PrivateScratch) => saw_private_ptr_load = true,
                            Some(Provenance::Psb) => saw_psb_ptr_load = true,
                            other => panic!("unexpected pointer load provenance in eval_bsdf: {other:?}"),
                        }
                    }
                }
            }
        }
        assert!(saw_eval, "expected eval_bsdf in provenance contexts");
        assert!(
            saw_private_ptr_load,
            "expected bsdf->fresnel load in eval_bsdf to have Provenance::PrivateScratch"
        );
        assert!(
            saw_psb_ptr_load,
            "expected ctx->out load in eval_bsdf to remain Provenance::Psb"
        );

        let art = translate_llvm_psb_kernel(&module, "test_nested_private_ptr")
            .expect("translate test_nested_private_ptr");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val");
    }

    #[test]
    fn cycles_clang23_bsdf_microfacet_fresnel_loads_are_private_scratch() {
        let path = std::path::Path::new(
            "/home/gast/.cache/agent-tmp/cycles-clang23/2111d961ab857e497993bf61259083ef67d2a0713fb1f3feec194e90d8929196.bc",
        );
        if !path.is_file() {
            return;
        }
        let bc = std::fs::read(path).expect("read 2111 bc");
        let mut module = decode_bitcode(&bc).expect("decode 2111 bc");
        unsink_mixed_pointer_loads(&mut module).expect("unsink");
        let prov = analyze_module(&module);
        assert!(
            prov.is_conflict_free(),
            "unexpected provenance conflicts in Cycles Clang 23 bc: {:?}",
            &prov.conflicts[..prov.conflicts.len().min(5)]
        );
        let mut checked = 0usize;
        for (ctx, fp) in &prov.contexts {
            let func = module.func(ctx.func);
            if !func.name.contains("bsdf_microfacet_sample")
                && !func.name.contains("bsdf_hair_huang_sample")
            {
                continue;
            }
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let (Some(res), ir::InstKind::Load { ty, ptr, .. }) =
                        (inst.result, &inst.kind)
                        && module.ty(*ty).is_pointer()
                    {
                        // Non-`this` pointer load in bsdf_microfacet_sample / bsdf_hair_huang_sample
                        // is `bsdf->fresnel` / `hair->extra` (stored inside ShaderData::closure[]).
                        let is_this_load = matches!(
                            ptr,
                            ir::Operand::Value(v) if func.params.first().is_some_and(|p| p.value == *v)
                        );
                        if !is_this_load {
                            let p = fp.value_prov.get(&res).copied();
                            assert_eq!(
                                p,
                                Some(Provenance::PrivateScratch),
                                "expected PrivateScratch for nested closure pointer load in {}, got {p:?}",
                                func.name
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(
            checked >= 10,
            "expected >= 10 bsdf->fresnel / hair->extra PrivateScratch loads verified, got {checked}"
        );

        // Also translate `cycles_metal_integrator_shade_surface` end-to-end (which runs
        // `structurize_function` BEFORE `analyze_module`, spilling pointers into local
        // allocas under state-machine demotion) and verify that `bsdf->fresnel` loads
        // at offset +72 inside the structurized shader NEVER emit 64-bit PSB loads.
        let art = translate_llvm_psb_kernel(&module, "cycles_metal_integrator_shade_surface")
            .expect("translate cycles_metal_integrator_shade_surface");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val shade_surface");
        let dis = disassemble_spirv(&art.words).expect("disassemble shade_surface");
        let lines: Vec<&str> = dis.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if line.contains("OpIAdd %uint ") && line.ends_with(" %uint_72") {
                let window = lines[i..lines.len().min(i + 25)].join("\n");
                let has_u64_rebuild = window.contains("OpShiftLeftLogical %ulong")
                    && window.contains("%ulong_32");
                let has_psb_f32_load =
                    window.contains("OpConvertUToPtr %_ptr_PhysicalStorageBuffer_float");
                assert!(
                    !(has_u64_rebuild && has_psb_f32_load),
                    "found misclassified 64-bit PSB load of bsdf->fresnel (+72) in structurized shade_surface at line {}:\n{}",
                    i + 1,
                    window
                );
            }
        }
    }

    /// Extract the sorted byte sizes (`words * 4`) of all `StorageClass::Private`
    /// word-array variables (`OpVariable %ptr Private` pointing to `OpTypeArray %uint N`)
    /// from `spirv-dis` output.
    fn private_word_array_byte_sizes(dis: &str) -> Vec<u32> {
        let mut const_u32: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
        let mut arr_len: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
        let mut ptr_to_arr: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
        let mut sizes: Vec<u32> = Vec::new();
        for line in dis.lines() {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() >= 5 && toks[1] == "=" && toks[2] == "OpConstant" {
                if let Ok(v) = toks[4].parse::<u32>() {
                    const_u32.insert(toks[0], v);
                }
            } else if toks.len() >= 5 && toks[1] == "=" && toks[2] == "OpTypeArray" {
                if let Some(&n) = const_u32.get(toks[4]) {
                    arr_len.insert(toks[0], n);
                }
            } else if toks.len() >= 5
                && toks[1] == "="
                && toks[2] == "OpTypePointer"
                && toks[3] == "Private"
            {
                if let Some(&n) = arr_len.get(toks[4]) {
                    ptr_to_arr.insert(toks[0], n);
                }
            } else if toks.len() >= 5
                && toks[1] == "="
                && toks[2] == "OpVariable"
                && toks[4] == "Private"
            {
                if let Some(&n) = ptr_to_arr.get(toks[3]) {
                    sizes.push(n * 4);
                }
            }
        }
        sizes.sort_unstable();
        sizes
    }

    #[test]
    fn scratch_disjoint_allocas_emit_separate_private_variables() {
        let src = r#"
#include <metal_stdlib>
using namespace metal;

struct Header {
    float a;
    float b;
    float c;
    float d;
    float e;
    float f;
    float g;
    float h;
};

__attribute__((noinline))
static void fill_header(thread Header *h, float v) {
    h->a = v;
    h->b = v * 2.0f;
    h->c = v * 3.0f;
    h->d = v * 4.0f;
    h->e = v * 5.0f;
    h->f = v * 6.0f;
    h->g = v * 7.0f;
    h->h = v * 8.0f;
}

__attribute__((noinline))
static float read_dyn_table(thread float *tbl, uint idx) {
    tbl[idx & 63u] = float(idx) * 0.5f;
    return tbl[(idx ^ 1u) & 63u];
}

kernel void test_disjoint_scratch(device float *out [[buffer(0)]],
                                  uint gid [[thread_position_in_grid]]) {
    Header h;
    float table[64];
    fill_header(&h, float(gid));
    table[0] = 1.0f;
    float t = read_dyn_table(table, gid);
    out[gid] = h.a + h.b + h.c + h.d + h.e + h.f + h.g + h.h + t;
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile");
        let mut module = decode_bitcode(&bc).expect("decode bc");
        unsink_mixed_pointer_loads(&mut module).expect("unsink");
        let art = translate_llvm_psb_kernel(&module, "test_disjoint_scratch")
            .expect("translate test_disjoint_scratch");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val");
        let dis = disassemble_spirv(&art.words).expect("disassemble");
        let sizes = private_word_array_byte_sizes(&dis);
        // Expect `Header` (48 B + 4 B guard = 52 B) and `table[64]` (272 B + 4 B guard = 276 B)
        // in SEPARATE Private variables (not merged into a single >= 304 B array).
        assert!(
            sizes.contains(&52) && sizes.contains(&276),
            "expected disjoint Header (52 B) and table[64] (276 B) Private arrays, got {sizes:?}"
        );
    }

    #[test]
    fn scratch_icmp_merges_two_allocas_but_null_compare_stays_disjoint() {
        // Two allocas compared against each other must merge into one partition.
        let src_merge = r#"
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline))
static float cmp_ptrs(thread float *a, thread float *b, uint idx) {
    a[idx & 15u] = 1.0f;
    b[idx & 15u] = 2.0f;
    return (a == b) ? a[0] : b[0];
}

kernel void test_ptr_icmp_merge(device float *out [[buffer(0)]],
                                uint gid [[thread_position_in_grid]]) {
    float arr_a[16];
    float arr_b[16];
    arr_a[0] = float(gid);
    arr_b[0] = float(gid) + 1.0f;
    out[gid] = cmp_ptrs(arr_a, arr_b, gid);
}
"#;
        let bc_m = crate::clang_msl::compile_msl_to_bc(src_merge, &[]).expect("clang compile merge");
        let mut mod_m = decode_bitcode(&bc_m).expect("decode bc merge");
        unsink_mixed_pointer_loads(&mut mod_m).expect("unsink merge");
        let art_m = translate_llvm_psb_kernel(&mod_m, "test_ptr_icmp_merge")
            .expect("translate test_ptr_icmp_merge");
        validate_spirv_vulkan13(&art_m.name, &art_m.words).expect("spirv-val merge");
        let dis_m = disassemble_spirv(&art_m.words).expect("disassemble merge");
        let sizes_m = private_word_array_byte_sizes(&dis_m);
        assert!(
            sizes_m.contains(&148),
            "expected pointer comparison `a == b` to merge arr_a (64B) + arr_b (64B) into one 148B Private array (144B + 4B guard), got {sizes_m:?}"
        );

        // Comparing each pointer against nullptr must NOT merge disjoint allocas.
        let src_null = r#"
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline))
static float cmp_null(thread float *a, thread float *b, uint idx) {
    float acc = 0.0f;
    if (a != nullptr) {
        a[idx & 15u] = 1.0f;
        acc += a[0];
    }
    if (b != nullptr) {
        b[idx & 15u] = 2.0f;
        acc += b[0];
    }
    return acc;
}

kernel void test_ptr_null_disjoint(device float *out [[buffer(0)]],
                                   uint gid [[thread_position_in_grid]]) {
    float arr_a[16];
    float arr_b[16];
    arr_a[0] = float(gid);
    arr_b[0] = float(gid) + 1.0f;
    out[gid] = cmp_null(arr_a, arr_b, gid);
}
"#;
        let bc_n = crate::clang_msl::compile_msl_to_bc(src_null, &[]).expect("clang compile null");
        let mut mod_n = decode_bitcode(&bc_n).expect("decode bc null");
        unsink_mixed_pointer_loads(&mut mod_n).expect("unsink null");
        let art_n = translate_llvm_psb_kernel(&mod_n, "test_ptr_null_disjoint")
            .expect("translate test_ptr_null_disjoint");
        validate_spirv_vulkan13(&art_n.name, &art_n.words).expect("spirv-val null");
        let dis_n = disassemble_spirv(&art_n.words).expect("disassemble null");
        let sizes_n = private_word_array_byte_sizes(&dis_n);
        assert_eq!(
            sizes_n.iter().filter(|&&s| s == 84).count(),
            2,
            "expected nullptr comparisons to keep arr_a and arr_b as two separate 84B Private arrays (80B + 4B guard), got {sizes_n:?}"
        );
    }

    #[test]
    fn scratch_split_dom_icmp_guarded_splits_but_unguarded_signed_idx_aborts() {
        // Guarded `idx >= 0 && idx < 128` proves tail index is non-negative -> Split (head=32B, tail=512B).
        let src_guarded = r#"
#include <metal_stdlib>
using namespace metal;

struct SplitTarget {
    float4 head_v;
    int tag;
    int pad[3];
    float tail[128];
};

__attribute__((noinline))
static void write_tail_guarded(thread SplitTarget *s, int idx, float val) {
    s->head_v.x = val;
    if (idx >= 0 && idx < 128) {
        s->tail[idx] = val + 1.0f;
    }
}

kernel void test_split_dom_icmp(device float *out [[buffer(0)]],
                                device const int *indices [[buffer(1)]],
                                uint gid [[thread_position_in_grid]]) {
    SplitTarget s;
    s.head_v = float4(0.0f);
    s.tag = 0;
    s.tail[0] = 0.0f;
    int idx = indices[gid];
    write_tail_guarded(&s, idx, float(gid));
    out[gid] = s.head_v.x + s.tail[gid & 127u];
}
"#;
        let bc_g = crate::clang_msl::compile_msl_to_bc(src_guarded, &[]).expect("clang compile guarded");
        let mut mod_g = decode_bitcode(&bc_g).expect("decode guarded");
        unsink_mixed_pointer_loads(&mut mod_g).expect("unsink guarded");
        let art_g = translate_llvm_psb_kernel(&mod_g, "test_split_dom_icmp")
            .expect("translate test_split_dom_icmp");
        validate_spirv_vulkan13(&art_g.name, &art_g.words).expect("spirv-val guarded");
        let dis_g = disassemble_spirv(&art_g.words).expect("disassemble guarded");
        let sizes_g = private_word_array_byte_sizes(&dis_g);
        assert!(
            sizes_g.contains(&516) && !sizes_g.contains(&564),
            "expected dominating ICmp `idx >= 0` to Split into head=36B + tail=516B (incl. 4B guard), got {sizes_g:?}"
        );

        // Unguarded signed `idx` could be negative (reaching into `head`) -> must NOT split (Single 560B).
        let src_unguarded = r#"
#include <metal_stdlib>
using namespace metal;

struct SplitTarget {
    float4 head_v;
    int tag;
    int pad[3];
    float tail[128];
};

__attribute__((noinline))
static void write_tail_unguarded(thread SplitTarget *s, int idx, float val) {
    s->head_v.x = val;
    s->tail[idx] = val + 1.0f;
}

kernel void test_split_unguarded_abort(device float *out [[buffer(0)]],
                                       device const int *indices [[buffer(1)]],
                                       uint gid [[thread_position_in_grid]]) {
    SplitTarget s;
    s.head_v = float4(0.0f);
    s.tag = 0;
    s.tail[0] = 0.0f;
    int idx = indices[gid];
    write_tail_unguarded(&s, idx, float(gid));
    out[gid] = s.head_v.x + s.tail[gid & 127u];
}
"#;
        let bc_u = crate::clang_msl::compile_msl_to_bc(src_unguarded, &[]).expect("clang compile unguarded");
        let mut mod_u = decode_bitcode(&bc_u).expect("decode unguarded");
        unsink_mixed_pointer_loads(&mut mod_u).expect("unsink unguarded");
        let art_u = translate_llvm_psb_kernel(&mod_u, "test_split_unguarded_abort")
            .expect("translate test_split_unguarded_abort");
        validate_spirv_vulkan13(&art_u.name, &art_u.words).expect("spirv-val unguarded");
        let dis_u = disassemble_spirv(&art_u.words).expect("disassemble unguarded");
        let sizes_u = private_word_array_byte_sizes(&dis_u);
        assert!(
            sizes_u.contains(&564) && !sizes_u.contains(&516),
            "expected unguarded signed GEP index to soundly abort Split (Single 564B), got {sizes_u:?}"
        );
    }

    #[test]
    fn scratch_split_shader_data_intra_tail_ptr_and_counter_splits_soundly() {
        // Models Cycles `ShaderData`: 64B header (fields + `num_closure` counter)
        // + trailing `Closure[16]` (768B, 48B each), with:
        // 1. intra-tail pointer store/load (`bsdf->extra = &sd->closure[i + 1]`),
        // 2. `select(cond, &sd->N, &sc->N)` head/tail load (`HeadExactOrTail`),
        // 3. co-inductive non-negative `sd->num_closure` including a callee
        //    decrement guarded by a prior `num_closure++` at the callsite.
        let src_ok = r#"
#include <metal_stdlib>
using namespace metal;

struct ExtraData {
    float f0;
    float f82;
    float pad[2];
};

struct alignas(16) Closure {
    float4 weight;
    float4 N;
    int type;
    int pad;
    thread void *extra;
};

struct alignas(16) MockShaderData {
    float4 P;
    float4 N;
    float4 Ng;
    int num_closure;
    int pad[3];
    Closure closure[16];
};

__attribute__((noinline))
static void attach_extra(thread Closure *bsdf, thread ExtraData *extra) {
    bsdf->extra = (thread void *)extra;
}

__attribute__((noinline))
static void add_transparent(thread MockShaderData *sd, float4 w) {
    int idx = sd->num_closure;
    sd->closure[idx].weight = w;
    sd->closure[idx].type = 30;
    sd->num_closure = idx + 1;
}

__attribute__((noinline))
static void undo_and_transparent(thread MockShaderData *sd, float4 w) {
    sd->num_closure = sd->num_closure - 1;
    add_transparent(sd, w);
}

__attribute__((noinline))
static float eval_surface(thread const MockShaderData *sd,
                          thread const Closure *sc,
                          bool use_sd_n) {
    thread const float4 *n_ptr = use_sd_n ? &sd->N : &sc->N;
    float4 n = *n_ptr;
    thread const ExtraData *e = (thread const ExtraData *)sc->extra;
    return n.x + e->f0 + e->f82;
}

kernel void test_shader_data_split(device float *out [[buffer(0)]],
                                   uint gid [[thread_position_in_grid]]) {
    MockShaderData sd;
    sd.P = float4(float(gid), 0.0f, 0.0f, 1.0f);
    sd.N = float4(0.0f, 1.0f, 0.0f, 0.0f);
    sd.Ng = float4(0.0f, 0.0f, 1.0f, 0.0f);
    sd.num_closure = 0;

    int i0 = sd.num_closure;
    sd.num_closure = i0 + 1;
    thread Closure *c0 = &sd.closure[i0];
    c0->weight = float4(0.5f);
    c0->N = float4(1.0f, 0.0f, 0.0f, 0.0f);
    c0->type = 1;

    int i1 = sd.num_closure;
    sd.num_closure = i1 + 1;
    thread ExtraData *ex = (thread ExtraData *)&sd.closure[i1];
    ex->f0 = 0.9f;
    ex->f82 = 0.2f;
    attach_extra(c0, ex);

    if ((gid & 1u) != 0u) {
        undo_and_transparent(&sd, float4(1.0f));
    }

    out[gid] = eval_surface(&sd, c0, (gid & 2u) != 0u) + sd.closure[0].weight.x;
}
"#;
        let bc_ok = crate::clang_msl::compile_msl_to_bc(src_ok, &[]).expect("clang compile ok");
        let mut mod_ok = decode_bitcode(&bc_ok).expect("decode ok");
        unsink_mixed_pointer_loads(&mut mod_ok).expect("unsink ok");
        let art_ok = translate_llvm_psb_kernel(&mod_ok, "test_shader_data_split")
            .expect("translate test_shader_data_split");
        validate_spirv_vulkan13(&art_ok.name, &art_ok.words).expect("spirv-val ok");
        let dis_ok = disassemble_spirv(&art_ok.words).expect("disassemble ok");
        let sizes_ok = private_word_array_byte_sizes(&dis_ok);
        assert!(
            sizes_ok.contains(&68) && sizes_ok.contains(&772),
            "expected MockShaderData with intra-tail ptr, HeadExactOrTail select, and verified num_closure decrement to Split into head=68B + tail=772B (incl. 4B guard), got {sizes_ok:?}"
        );

        // Negative test 1: storing a pointer to `Head` (`&sd.N`) into `Tail`
        // (`c0->extra`) violates the intra-tail pointer invariant -> must abort split.
        let src_bad_ptr = r#"
#include <metal_stdlib>
using namespace metal;

struct alignas(16) Closure {
    float4 weight;
    float4 N;
    int type;
    int pad;
    thread void *extra;
};

struct alignas(16) MockShaderData {
    float4 P;
    float4 N;
    float4 Ng;
    int num_closure;
    int pad[3];
    Closure closure[16];
};

__attribute__((noinline))
static void store_head_ptr_in_tail(thread Closure *bsdf, thread float4 *head_field) {
    bsdf->extra = (thread void *)head_field;
}

__attribute__((noinline))
static float load_extra_x(thread const Closure *bsdf) {
    thread const float4 *p = (thread const float4 *)bsdf->extra;
    return p->x;
}

kernel void test_shader_data_head_ptr_aborts_split(device float *out [[buffer(0)]],
                                                   uint gid [[thread_position_in_grid]]) {
    MockShaderData sd;
    sd.P = float4(float(gid), 0.0f, 0.0f, 1.0f);
    sd.N = float4(0.25f, 1.0f, 0.0f, 0.0f);
    sd.Ng = float4(0.0f, 0.0f, 1.0f, 0.0f);
    sd.num_closure = 0;
    thread Closure *c0 = &sd.closure[gid & 15u];
    store_head_ptr_in_tail(c0, &sd.N);
    out[gid] = load_extra_x(c0);
}
"#;
        let bc_bad = crate::clang_msl::compile_msl_to_bc(src_bad_ptr, &[]).expect("clang compile bad ptr");
        let mut mod_bad = decode_bitcode(&bc_bad).expect("decode bad ptr");
        unsink_mixed_pointer_loads(&mut mod_bad).expect("unsink bad ptr");
        let art_bad = translate_llvm_psb_kernel(&mod_bad, "test_shader_data_head_ptr_aborts_split")
            .expect("translate test_shader_data_head_ptr_aborts_split");
        validate_spirv_vulkan13(&art_bad.name, &art_bad.words).expect("spirv-val bad ptr");
        let dis_bad = disassemble_spirv(&art_bad.words).expect("disassemble bad ptr");
        let sizes_bad = private_word_array_byte_sizes(&dis_bad);
        assert!(
            sizes_bad.contains(&852) && !sizes_bad.contains(&772),
            "expected storing a Head pointer into Tail to soundly abort Split (Single 852B), got {sizes_bad:?}"
        );

        // Negative test 2: unguarded decrement of `num_closure` from 0 (no prior
        // `>= 1` establishment) could go negative and index into `Head` -> must abort split.
        let src_bad_dec = r#"
#include <metal_stdlib>
using namespace metal;

struct alignas(16) Closure {
    float4 weight;
    float4 N;
    int type;
    int pad[3];
};

struct alignas(16) MockShaderData {
    float4 P;
    float4 N;
    float4 Ng;
    int num_closure;
    int pad[3];
    Closure closure[16];
};

__attribute__((noinline))
static void unguarded_dec_write(thread MockShaderData *sd, float4 w) {
    sd->num_closure = sd->num_closure - 1;
    int idx = sd->num_closure;
    sd->closure[idx].weight = w;
}

kernel void test_shader_data_unguarded_dec_aborts_split(device float *out [[buffer(0)]],
                                                        uint gid [[thread_position_in_grid]]) {
    MockShaderData sd;
    sd.P = float4(float(gid), 0.0f, 0.0f, 1.0f);
    sd.N = float4(0.0f, 1.0f, 0.0f, 0.0f);
    sd.Ng = float4(0.0f, 0.0f, 1.0f, 0.0f);
    sd.num_closure = 0;
    unguarded_dec_write(&sd, float4(1.0f));
    out[gid] = sd.N.y + sd.closure[0].weight.x;
}
"#;
        let bc_dec = crate::clang_msl::compile_msl_to_bc(src_bad_dec, &[]).expect("clang compile bad dec");
        let mut mod_dec = decode_bitcode(&bc_dec).expect("decode bad dec");
        unsink_mixed_pointer_loads(&mut mod_dec).expect("unsink bad dec");
        let art_dec = translate_llvm_psb_kernel(&mod_dec, "test_shader_data_unguarded_dec_aborts_split")
            .expect("translate test_shader_data_unguarded_dec_aborts_split");
        validate_spirv_vulkan13(&art_dec.name, &art_dec.words).expect("spirv-val bad dec");
        let dis_dec = disassemble_spirv(&art_dec.words).expect("disassemble bad dec");
        let sizes_dec = private_word_array_byte_sizes(&dis_dec);
        assert!(
            sizes_dec.contains(&852) && !sizes_dec.contains(&772),
            "expected unguarded decrement from 0 to soundly abort Split (Single 852B), got {sizes_dec:?}"
        );
    }

    #[test]
    fn nonwritable_on_constant_psb_loads_and_soundness_boundaries() {
        // Positive: `constant` pointer parameter (both direct and carried through
        // a `PrivateScratch` context struct into a `noinline` helper, matching
        // Cycles's `MetalKernelContext`) must emit `NonWritable` on a `Block`
        // struct member, while a `device` pointer loaded *from* the `constant`
        // struct and a `select` merging `constant` and `device` must NOT.
        let src_pos = r#"
#include <metal_stdlib>
using namespace metal;

struct Params {
    float scale;
    float bias;
    device float *dyn_buf;
};

struct Ctx {
    constant Params *params;
    device float *out;
};

__attribute__((noinline))
static float read_ctx_scale(thread const Ctx *ctx) {
    return ctx->params->scale + ctx->params->bias;
}

kernel void test_ro_psb(constant Params *params [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    Ctx ctx;
    ctx.params = params;
    ctx.out = out;
    float s = read_ctx_scale(&ctx);
    float d = params->dyn_buf[gid];
    out[gid] = out[gid] * s + d;
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src_pos, &[]).expect("clang compile ro");
        let mut module = decode_bitcode(&bc).expect("decode ro");
        unsink_mixed_pointer_loads(&mut module).expect("unsink ro");
        let art = translate_llvm_psb_kernel(&module, "test_ro_psb").expect("translate ro");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val ro");
        let dis = disassemble_spirv(&art.words).expect("disassemble ro");
        assert!(
            dis.contains("OpMemberDecorate") && dis.contains("NonWritable"),
            "expected NonWritable Block member decoration on constant PSB loads:\n{dis}"
        );

        // Count loads going through a NonWritable Block AccessChain vs direct PSB loads.
        // `params->scale`, `params->bias`, `params->dyn_buf` = 3 read-only PSB loads.
        // `params->dyn_buf[gid]` and `out[gid]` = 2 writable PSB loads (must NOT be NonWritable!).
        let nonwritable_structs: std::collections::HashSet<&str> = dis
            .lines()
            .filter_map(|l| {
                let l = l.trim();
                if l.starts_with("OpMemberDecorate ") && l.ends_with(" NonWritable") {
                    l.split_whitespace().nth(1)
                } else {
                    None
                }
            })
            .collect();
        assert!(
            !nonwritable_structs.is_empty(),
            "expected at least one NonWritable struct type"
        );
        let ro_ptr_types: std::collections::HashSet<&str> = dis
            .lines()
            .filter_map(|l| {
                let l = l.trim();
                let (lhs, rhs) = l.split_once(" = OpTypePointer PhysicalStorageBuffer ")?;
                if nonwritable_structs.contains(rhs.trim()) {
                    Some(lhs.trim())
                } else {
                    None
                }
            })
            .collect();
        let ro_cvt_ids: std::collections::HashSet<&str> = dis
            .lines()
            .filter_map(|l| {
                let l = l.trim();
                let (lhs, rhs) = l.split_once(" = OpConvertUToPtr ")?;
                let ty = rhs.split_whitespace().next()?;
                if ro_ptr_types.contains(ty) {
                    Some(lhs.trim())
                } else {
                    None
                }
            })
            .collect();
        let ro_ac_ids: std::collections::HashSet<&str> = dis
            .lines()
            .filter_map(|l| {
                let l = l.trim();
                let (lhs, rhs) = l.split_once(" = OpAccessChain ")?;
                let base = rhs.split_whitespace().nth(1)?;
                if ro_cvt_ids.contains(base) {
                    Some(lhs.trim())
                } else {
                    None
                }
            })
            .collect();
        let mut ro_loads = 0usize;
        let mut rw_loads = 0usize;
        for l in dis.lines() {
            let l = l.trim();
            if let Some((_, rhs)) = l.split_once(" = OpLoad ") {
                if !rhs.contains("Aligned ") {
                    continue;
                }
                let ptr = rhs.split_whitespace().nth(1).unwrap_or("");
                if ro_ac_ids.contains(ptr) {
                    ro_loads += 1;
                } else {
                    rw_loads += 1;
                }
            }
        }
        assert!(
            ro_loads >= 3,
            "expected >= 3 NonWritable PSB loads (scale, bias, dyn_buf ptr), got ro={ro_loads} rw={rw_loads}:\n{dis}"
        );
        assert!(
            rw_loads >= 2,
            "expected >= 2 writable PSB loads (dyn_buf[gid] and out[gid]), got ro={ro_loads} rw={rw_loads}:\n{dis}"
        );

        // Negative: kernel with only writable `device` pointers (and a `select`
        // merging `constant` with `device`) must NOT emit NonWritable on the
        // writable or merged load.
        let src_neg = r#"
#include <metal_stdlib>
using namespace metal;

kernel void test_writable_only(device float *a [[buffer(0)]],
                               device float *b [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
    b[gid] = a[gid] + 1.0f;
}

kernel void test_mixed_select(constant float *c [[buffer(0)]],
                              device float *d [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
    const float *p = (gid & 1u) ? (const float *)c : (const float *)d;
    d[gid] = p[gid] + 1.0f;
}
"#;
        let bc_neg = crate::clang_msl::compile_msl_to_bc(src_neg, &[]).expect("clang compile neg");
        let mut mod_neg = decode_bitcode(&bc_neg).expect("decode neg");
        unsink_mixed_pointer_loads(&mut mod_neg).expect("unsink neg");
        for kname in ["test_writable_only", "test_mixed_select"] {
            let art_neg = translate_llvm_psb_kernel(&mod_neg, kname).expect("translate neg");
            validate_spirv_vulkan13(&art_neg.name, &art_neg.words).expect("spirv-val neg");
            let dis_neg = disassemble_spirv(&art_neg.words).expect("disassemble neg");
            assert!(
                !dis_neg.contains("NonWritable"),
                "kernel {kname} must NOT emit NonWritable on writable/merged PSB loads:\n{dis_neg}"
            );
        }
    }

    #[test]
    fn fp_contract_fast_emits_glsl_fma() {
        let src = r#"
#include <metal_stdlib>
using namespace metal;

kernel void test_fma(constant float *a [[buffer(0)]],
                     constant float *b [[buffer(1)]],
                     constant float *c [[buffer(2)]],
                     device float *out [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    out[gid] = a[gid] * b[gid] + c[gid];
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile fma");
        let mut module = decode_bitcode(&bc).expect("decode fma");
        unsink_mixed_pointer_loads(&mut module).expect("unsink fma");
        let art = translate_llvm_psb_kernel(&module, "test_fma").expect("translate fma");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val fma");
        let dis = disassemble_spirv(&art.words).expect("disassemble fma");
        assert!(
            dis.contains(" Fma "),
            "expected -ffp-contract=fast to emit GLSL.std.450 Fma:\n{dis}"
        );
        assert!(
            !dis.contains("NoContraction"),
            "must not emit NoContraction on FP arithmetic:\n{dis}"
        );
    }

    #[test]
    fn aligned_psb_memcpy_and_memset_avoid_byte_fallback() {
        let src = r#"
#include <metal_stdlib>
using namespace metal;

struct alignas(16) Transform48 {
    float4 x;
    float4 y;
    float4 z;
};

__attribute__((noinline))
static void copy_transform_and_zero(constant Transform48 *src,
                                    device Transform48 *dst,
                                    device float4 *zero_out) {
    Transform48 local_copy;
    __builtin_memcpy(&local_copy, src, sizeof(Transform48));
    __builtin_memcpy(dst, &local_copy, sizeof(Transform48));
    __builtin_memset(zero_out, 0, 32);
}

kernel void test_aligned_mem(constant Transform48 *src [[buffer(0)]],
                             device Transform48 *dst [[buffer(1)]],
                             device float4 *zero_out [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
    copy_transform_and_zero(src + gid, dst + gid, zero_out + gid * 2u);
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile aligned mem");
        let mut module = decode_bitcode(&bc).expect("decode aligned mem");
        unsink_mixed_pointer_loads(&mut module).expect("unsink aligned mem");
        let art =
            translate_llvm_psb_kernel(&module, "test_aligned_mem").expect("translate aligned mem");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val aligned mem");
        let dis = disassemble_spirv(&art.words).expect("disassemble aligned mem");
        assert!(
            dis.contains("Aligned 16"),
            "expected aligned 16-byte v4uint PSB loads/stores for 48B Transform + 32B memset:\n{dis}"
        );
        assert!(
            !dis.contains("Aligned 1\n") && !dis.contains("Aligned 1 "),
            "expected zero 1-byte fallback PSB accesses for alignas(16) memcpy/memset:\n{dis}"
        );
        assert!(
            dis.contains("NonWritable"),
            "expected constant PSB memcpy source to use NonWritable loads:\n{dis}"
        );
    }

    #[test]
    fn large_switch_trampoline_dedup_and_binary_tree_dispatch() {
        let src = r#"
#include <metal_stdlib>
using namespace metal;

kernel void test_big_switch(device const int *ops [[buffer(0)]],
                            device const float *in_buf [[buffer(1)]],
                            device float *out_buf [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    float x = in_buf[gid];
    float acc = x;
    for (int step = 0; step < 4; step++) {
        int op = ops[gid * 4u + uint(step)];
        switch (op) {
            case 0: return;
            case 1: acc = acc * 1.1f + 0.1f; break;
            case 2: acc = acc * 1.2f + 0.2f; break;
            case 3: acc = acc * 1.3f + 0.3f; break;
            case 4: acc = acc * 1.4f + 0.4f; break;
            case 5: acc = acc * 1.5f + 0.5f; break;
            case 6: acc = acc * 1.6f + 0.6f; break;
            case 7: acc = acc * 1.7f + 0.7f; break;
            case 8: acc = acc * 1.8f + 0.8f; break;
            case 9: acc = acc * 1.9f + 0.9f; break;
            case 10: acc = acc * 2.1f + 1.1f; break;
            case 11: acc = acc * 2.2f + 1.2f; break;
            case 12: acc = acc * 2.3f + 1.3f; break;
            // 12 identical no-op cases sharing the same merge target
            case 13: case 14: case 15: case 16:
            case 17: case 18: case 19: case 20:
            case 21: case 22: case 23: case 24:
                break;
            default:
                return;
        }
    }
    out_buf[gid] = acc;
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile big switch");
        let mut module = decode_bitcode(&bc).expect("decode big switch");
        unsink_mixed_pointer_loads(&mut module).expect("unsink big switch");
        let art =
            translate_llvm_psb_kernel(&module, "test_big_switch").expect("translate big switch");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val big switch");
        let dis = disassemble_spirv(&art.words).expect("disassemble big switch");

        // Every remaining OpSwitch must have <= 8 explicit cases (12-case switch
        // lowered into binary range-search tree with <= 6-case leaves, and the 12
        // identical no-op cases collapsed into the default).
        let mut max_switch_cases = 0usize;
        for line in dis.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("OpSwitch ") {
                let toks: Vec<&str> = rest.split_whitespace().collect();
                // Format: OpSwitch <sel> <default> <lit0> <lbl0> <lit1> <lbl1> ...
                let ncases = toks.len().saturating_sub(2) / 2;
                max_switch_cases = max_switch_cases.max(ncases);
            }
        }
        assert!(
            max_switch_cases <= 8,
            "expected large OpSwitch to be deduped and lowered to <= 8-case leaves, got max_switch_cases={max_switch_cases}:\n{dis}"
        );
    }

    #[test]
    fn same_block_repeated_call_rerolling_positive_and_negative() {
        // Positive: 3 independent calls to a `noinline` >= 80-inst leaf helper in
        // one basic block (modeling R/G/B `fresnel_iridescence_channel` triples)
        // must reroll into 1 call inside a 3-iteration `DontUnroll` loop.
        let src = r#"
#include <metal_stdlib>
using namespace metal;

struct ThinFilm {
    float ior;
    float thickness;
};

__attribute__((noinline))
static float heavy_channel(constant float *lut, thread const ThinFilm *tf, int ch, float eta, float cos_i) {
    float x = cos_i * tf->ior + float(ch) * 0.125f + eta;
    float y = tf->thickness * 0.01f + lut[ch & 3];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 6; i++) {
        float s = metal::sin(x + float(i) * 0.3f);
        float c = metal::cos(y + float(i) * 0.5f);
        float t = metal::sqrt(metal::fabs(s * s + c * c + x * 0.25f) + 1e-4f);
        x = x * 0.75f + t + s * 0.5f;
        y = y * 0.85f + c * t + 0.1f;
        float q = x * y + s - c;
        x = x + metal::fabs(q) * 0.05f;
        y = y + metal::sqrt(metal::fabs(q) + 1.0f) * 0.02f;
    }
    return x + y + lut[(ch + 1) & 3];
}

__attribute__((noinline))
static float heavy_read_ptr(device float *buf, int ch, float scale) {
    float x = buf[0] * scale + float(ch);
    float y = buf[1] + 1.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 6; i++) {
        float s = metal::sin(x + float(i));
        float c = metal::cos(y + float(i));
        float t = metal::sqrt(metal::fabs(s * c) + 1.0f);
        x = x * 0.8f + t;
        y = y * 0.9f + s + c;
    }
    return x + y;
}

kernel void test_reroll_pos(constant float *lut [[buffer(0)]],
                            device const float *in_eta [[buffer(1)]],
                            device float4 *out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    ThinFilm tf;
    tf.ior = 1.5f;
    tf.thickness = 400.0f;
    float cos_i = in_eta[gid];
    float r = heavy_channel(lut, &tf, 0, in_eta[gid + 1u], cos_i);
    float g = heavy_channel(lut, &tf, 1, in_eta[gid + 2u], cos_i);
    float b = heavy_channel(lut, &tf, 2, in_eta[gid + 3u], cos_i);
    out[gid] = float4(r, g, b, 1.0f);
}

// Negative 1: Call 2 depends on Call 1's result -> MUST NOT reroll.
kernel void test_reroll_neg_dep(constant float *lut [[buffer(0)]],
                                device const float *in_eta [[buffer(1)]],
                                device float *out [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    ThinFilm tf;
    tf.ior = 1.5f;
    tf.thickness = 400.0f;
    float cos_i = in_eta[gid];
    float r = heavy_channel(lut, &tf, 0, cos_i, cos_i);
    float g = heavy_channel(lut, &tf, 1, r, cos_i);
    float b = heavy_channel(lut, &tf, 2, g, cos_i);
    out[gid] = r + g + b;
}

// Negative 2: Intervening store to device memory read by callee -> MUST NOT reroll.
kernel void test_reroll_neg_store(device float *buf [[buffer(0)]],
                                  device float *out [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]]) {
    float r = heavy_read_ptr(buf, 0, 1.0f);
    buf[0] = r;
    float g = heavy_read_ptr(buf, 1, 2.0f);
    buf[1] = g;
    float b = heavy_read_ptr(buf, 2, 3.0f);
    out[gid] = r + g + b;
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile reroll");
        let mut module = decode_bitcode(&bc).expect("decode reroll");
        unsink_mixed_pointer_loads(&mut module).expect("unsink reroll");

        // Positive check: rerolled_groups >= 1 and direct calls to `heavy_channel` drop 3 -> 1.
        let pos_id = module
            .find_function("test_reroll_pos")
            .expect("test_reroll_pos");
        let (mut sub_pos, sub_pos_k) = extract_kernel_module(&module, pos_id);
        let heavy_id = sub_pos
            .functions
            .iter()
            .find(|f| f.name.contains("heavy_channel"))
            .expect("heavy_channel should exist")
            .id;
        assert!(
            sub_pos.func(heavy_id).is_noinline,
            "expected noinline attribute to be decoded on heavy_channel"
        );
        let calls_before: usize = sub_pos
            .func(sub_pos_k)
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .filter(|i| {
                matches!(
                    i.kind,
                    InstKind::Call {
                        callee: Callee::Direct(cid),
                        ..
                    } if cid == heavy_id
                )
            })
            .count();
        assert_eq!(calls_before, 3, "expected 3 direct calls before rerolling");
        let rerolled =
            reroll_same_block_calls(&mut sub_pos, sub_pos_k).expect("reroll_same_block_calls pos");
        assert!(
            rerolled >= 1,
            "expected >= 1 rerolled call group in test_reroll_pos, got {rerolled}"
        );
        let calls_after: usize = sub_pos
            .func(sub_pos_k)
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .filter(|i| {
                matches!(
                    i.kind,
                    InstKind::Call {
                        callee: Callee::Direct(cid),
                        ..
                    } if cid == heavy_id
                )
            })
            .count();
        assert_eq!(
            calls_after, 1,
            "expected 3 same-block calls to reroll into 1 loop call, got {calls_after}"
        );

        let art_pos =
            translate_llvm_psb_kernel(&module, "test_reroll_pos").expect("translate reroll pos");
        validate_spirv_vulkan13(&art_pos.name, &art_pos.words).expect("spirv-val reroll pos");
        let dis_pos = disassemble_spirv(&art_pos.words).expect("disassemble reroll pos");
        assert!(
            dis_pos.contains("DontUnroll"),
            "expected rerolled call loop to carry LoopControl DontUnroll:\n{dis_pos}"
        );

        // Negative checks: neither dependent calls nor store-separated calls may reroll.
        for neg_name in ["test_reroll_neg_dep", "test_reroll_neg_store"] {
            let nid = module.find_function(neg_name).expect(neg_name);
            let (mut sub_neg, sub_neg_k) = extract_kernel_module(&module, nid);
            let nr = reroll_same_block_calls(&mut sub_neg, sub_neg_k).expect("reroll neg");
            assert_eq!(
                nr, 0,
                "negative case {neg_name} must NOT reroll calls, got {nr}"
            );
            let art_neg =
                translate_llvm_psb_kernel(&module, neg_name).expect("translate reroll neg");
            validate_spirv_vulkan13(&art_neg.name, &art_neg.words).expect("spirv-val reroll neg");
        }
    }

    /// Build a minimal synthetic module with a `noinline` >= 80-instruction callee
    /// `foo(ptr %byval, i32 %ch) -> float` and a caller kernel exercising
    /// `byval` setup stores, external declarations, and volatile memory intrinsics.
    fn build_synthetic_reroll_module(
        with_partial_gep_store: bool,
        extra_callee_decl: Option<(&str, bool, Option<bool>)>,
        extra_intervening_decl: Option<&str>,
    ) -> (PsbModule, FuncId) {
        let mut m = PsbModule {
            triple: "air64-apple-macosx14.0.0".to_string(),
            datalayout: String::new(),
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            function_constants: Vec::new(),
        };
        let void_ty = m.get_or_intern_type(LlvmType::Void);
        let i1_ty = m.get_or_intern_type(LlvmType::Integer(1));
        let i8_ty = m.get_or_intern_type(LlvmType::Integer(8));
        let i32_ty = m.get_or_intern_type(LlvmType::Integer(32));
        let i64_ty = m.get_or_intern_type(LlvmType::Integer(64));
        let f32_ty = m.get_or_intern_type(LlvmType::Float);
        let ptr_ty = m.get_or_intern_type(LlvmType::Pointer { addrspace: 0 });
        let struct_ty = m.get_or_intern_type(LlvmType::Struct {
            name: Some("S".to_string()),
            fields: vec![f32_ty, f32_ty],
            packed: false,
        });
        let foo_fn_ty = m.get_or_intern_type(LlvmType::Function {
            ret: f32_ty,
            params: vec![ptr_ty, i32_ty],
            vararg: false,
        });
        let kernel_fn_ty = m.get_or_intern_type(LlvmType::Function {
            ret: void_ty,
            params: vec![ptr_ty, struct_ty, struct_ty],
            vararg: false,
        });

        let add_decl = |m: &mut PsbModule, name: &str, ret: TypeId, params: Vec<TypeId>| -> FuncId {
            let fn_ty = m.get_or_intern_type(LlvmType::Function {
                ret,
                params: params.clone(),
                vararg: false,
            });
            let id = FuncId(m.functions.len() as u32);
            let mut pvec = Vec::with_capacity(params.len());
            let mut vals = Vec::with_capacity(params.len());
            for (pi, pty) in params.into_iter().enumerate() {
                let vid = ValueId(pi as u32);
                vals.push(pty);
                pvec.push(Param {
                    value: vid,
                    ty: pty,
                    attrs: ir::ParamAttrs::default(),
                });
            }
            m.functions.push(PsbFunction {
                id,
                name: name.to_string(),
                fn_ty,
                ret_ty: ret,
                params: pvec,
                is_declaration: true,
                is_kernel: false,
                is_noinline: false,
                values: vals,
                blocks: Vec::new(),
            });
            id
        };

        // Optional external declaration called inside `foo`.
        let callee_ext = extra_callee_decl.map(|(decl_name, is_mem_intrinsic, vol_flag)| {
            if is_mem_intrinsic {
                let cid = if decl_name.starts_with("llvm.memset.") {
                    add_decl(&mut m, decl_name, void_ty, vec![ptr_ty, i8_ty, i64_ty, i1_ty])
                } else {
                    add_decl(&mut m, decl_name, void_ty, vec![ptr_ty, ptr_ty, i64_ty, i1_ty])
                };
                (cid, true, vol_flag)
            } else {
                let is_void = decl_name.ends_with("Ev");
                let (ret, params) = if is_void {
                    (void_ty, vec![])
                } else {
                    (f32_ty, vec![f32_ty])
                };
                let cid = add_decl(&mut m, decl_name, ret, params);
                (cid, false, None)
            }
        });

        // Optional external declaration called between call_0 and call_1 in the caller.
        let between_ext = extra_intervening_decl.map(|decl_name| {
            let is_void = decl_name.ends_with("Ev");
            let (ret, params) = if is_void {
                (void_ty, vec![])
            } else {
                (f32_ty, vec![f32_ty])
            };
            let cid = add_decl(&mut m, decl_name, ret, params);
            (cid, is_void)
        });

        // Build `foo(ptr %byval, i32 %ch) -> float` with >= 80 instructions (`is_noinline = true`).
        let foo_id = FuncId(m.functions.len() as u32);
        let mut foo = PsbFunction {
            id: foo_id,
            name: "foo".to_string(),
            fn_ty: foo_fn_ty,
            ret_ty: f32_ty,
            params: vec![
                Param {
                    value: ValueId(0),
                    ty: ptr_ty,
                    attrs: ir::ParamAttrs::default(),
                },
                Param {
                    value: ValueId(1),
                    ty: i32_ty,
                    attrs: ir::ParamAttrs::default(),
                },
            ],
            is_declaration: false,
            is_kernel: false,
            is_noinline: true,
            values: vec![ptr_ty, i32_ty],
            blocks: Vec::new(),
        };
        let mut foo_insts = Vec::new();
        let f0_ptr = foo.alloc_value(ptr_ty);
        foo_insts.push(Inst {
            result: Some(f0_ptr),
            kind: InstKind::Gep {
                inbounds: true,
                elem_ty: struct_ty,
                ptr: Operand::Value(ValueId(0)),
                indices: vec![
                    Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: 0,
                    }),
                    Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: 0,
                    }),
                ],
            },
        });
        let f1_ptr = foo.alloc_value(ptr_ty);
        foo_insts.push(Inst {
            result: Some(f1_ptr),
            kind: InstKind::Gep {
                inbounds: true,
                elem_ty: struct_ty,
                ptr: Operand::Value(ValueId(0)),
                indices: vec![
                    Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: 0,
                    }),
                    Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: 1,
                    }),
                ],
            },
        });
        let v0 = foo.alloc_value(f32_ty);
        foo_insts.push(Inst {
            result: Some(v0),
            kind: InstKind::Load {
                ty: f32_ty,
                ptr: Operand::Value(f0_ptr),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        let v1 = foo.alloc_value(f32_ty);
        foo_insts.push(Inst {
            result: Some(v1),
            kind: InstKind::Load {
                ty: f32_ty,
                ptr: Operand::Value(f1_ptr),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        let mut acc = foo.alloc_value(f32_ty);
        foo_insts.push(Inst {
            result: Some(acc),
            kind: InstKind::BinOp {
                op: BinOp::FAdd,
                ty: f32_ty,
                lhs: Operand::Value(v0),
                rhs: Operand::Value(v1),
                flags: 0,
            },
        });
        if let Some((cid, is_mem, vol_flag)) = callee_ext {
            let ext_fn_ty = m.func(cid).fn_ty;
            let ext_ret_ty = m.func(cid).ret_ty;
            let ext_name = m.func(cid).name.clone();
            if is_mem {
                let tmp = foo.alloc_value(ptr_ty);
                foo_insts.push(Inst {
                    result: Some(tmp),
                    kind: InstKind::Alloca {
                        elem_ty: struct_ty,
                        count: Operand::Const(Constant::Int {
                    ty: i32_ty,
                    value: 1,
                }),
                        align: 4,
                        addrspace: 0,
                    },
                });
                let vol_op = match vol_flag {
                    Some(b) => Operand::Const(Constant::Int {
                        ty: i1_ty,
                        value: u128::from(b),
                    }),
                    None => {
                        let cmp = foo.alloc_value(i1_ty);
                        foo_insts.push(Inst {
                            result: Some(cmp),
                            kind: InstKind::ICmp {
                                pred: ICmpPred::Ne,
                                ty: i1_ty,
                                lhs: Operand::Value(ValueId(1)),
                                rhs: Operand::Const(Constant::Int {
                                    ty: i32_ty,
                                    value: 0,
                                }),
                            },
                        });
                        Operand::Value(cmp)
                    }
                };
                let args = if ext_name.starts_with("llvm.memset.") {
                    vec![
                        Operand::Value(tmp),
                        Operand::Const(Constant::Int {
                            ty: i8_ty,
                            value: 0,
                        }),
                        Operand::Const(Constant::Int {
                            ty: i64_ty,
                            value: 8,
                        }),
                        vol_op,
                    ]
                } else {
                    vec![
                        Operand::Value(tmp),
                        Operand::Value(ValueId(0)),
                        Operand::Const(Constant::Int {
                            ty: i64_ty,
                            value: 8,
                        }),
                        vol_op,
                    ]
                };
                foo_insts.push(Inst {
                    result: None,
                    kind: InstKind::Call {
                        callee: Callee::Direct(cid),
                        fn_ty: ext_fn_ty,
                        ret_ty: ext_ret_ty,
                        args,
                        arg_aligns: [4, 4],
                        is_tail: false,
                    },
                });
            } else if ext_ret_ty == void_ty {
                foo_insts.push(Inst {
                    result: None,
                    kind: InstKind::Call {
                        callee: Callee::Direct(cid),
                        fn_ty: ext_fn_ty,
                        ret_ty: void_ty,
                        args: vec![],
                        arg_aligns: [0, 0],
                        is_tail: false,
                    },
                });
            } else {
                let ext_res = foo.alloc_value(f32_ty);
                foo_insts.push(Inst {
                    result: Some(ext_res),
                    kind: InstKind::Call {
                        callee: Callee::Direct(cid),
                        fn_ty: ext_fn_ty,
                        ret_ty: f32_ty,
                        args: vec![Operand::Value(acc)],
                        arg_aligns: [0, 0],
                        is_tail: false,
                    },
                });
                acc = ext_res;
            }
        }
        for _ in 0..85 {
            let next = foo.alloc_value(f32_ty);
            foo_insts.push(Inst {
                result: Some(next),
                kind: InstKind::BinOp {
                    op: BinOp::FMul,
                    ty: f32_ty,
                    lhs: Operand::Value(acc),
                    rhs: Operand::Const(Constant::Float {
                        ty: f32_ty,
                        bits: 1.01f32.to_bits() as u64,
                    }),
                    flags: 0,
                },
            });
            acc = next;
        }
        foo.blocks.push(BasicBlock {
            id: BlockId(0),
            insts: foo_insts,
            term: Terminator::Ret(Some(Operand::Value(acc))),
        });
        m.functions.push(foo);

        // Build kernel `caller(ptr %out, %S %s0, %S %s1)`.
        let kernel_id = FuncId(m.functions.len() as u32);
        let mut caller = PsbFunction {
            id: kernel_id,
            name: "caller".to_string(),
            fn_ty: kernel_fn_ty,
            ret_ty: void_ty,
            params: vec![
                Param {
                    value: ValueId(0),
                    ty: ptr_ty,
                    attrs: ir::ParamAttrs::default(),
                },
                Param {
                    value: ValueId(1),
                    ty: struct_ty,
                    attrs: ir::ParamAttrs::default(),
                },
                Param {
                    value: ValueId(2),
                    ty: struct_ty,
                    attrs: ir::ParamAttrs::default(),
                },
            ],
            is_declaration: false,
            is_kernel: true,
            is_noinline: false,
            values: vec![ptr_ty, struct_ty, struct_ty],
            blocks: Vec::new(),
        };
        let mut cinsts = Vec::new();
        let byval = caller.alloc_value(ptr_ty);
        cinsts.push(Inst {
            result: Some(byval),
            kind: InstKind::Alloca {
                elem_ty: struct_ty,
                count: Operand::Const(Constant::Int {
                    ty: i32_ty,
                    value: 1,
                }),
                align: 4,
                addrspace: 0,
            },
        });
        cinsts.push(Inst {
            result: None,
            kind: InstKind::Store {
                ty: struct_ty,
                ptr: Operand::Value(byval),
                val: Operand::Value(ValueId(1)),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        if with_partial_gep_store {
            let f1 = caller.alloc_value(ptr_ty);
            cinsts.push(Inst {
                result: Some(f1),
                kind: InstKind::Gep {
                    inbounds: true,
                    elem_ty: struct_ty,
                    ptr: Operand::Value(byval),
                    indices: vec![
                        Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: 0,
                        }),
                        Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: 1,
                        }),
                    ],
                },
            });
            cinsts.push(Inst {
                result: None,
                kind: InstKind::Store {
                    ty: f32_ty,
                    ptr: Operand::Value(f1),
                    val: Operand::Const(Constant::Float {
                        ty: f32_ty,
                        bits: 99.0f32.to_bits() as u64,
                    }),
                    align: 4,
                    volatile: false,
                    atomic_ordering: None,
                },
            });
        }
        let r0 = caller.alloc_value(f32_ty);
        cinsts.push(Inst {
            result: Some(r0),
            kind: InstKind::Call {
                callee: Callee::Direct(foo_id),
                fn_ty: foo_fn_ty,
                ret_ty: f32_ty,
                args: vec![
                    Operand::Value(byval),
                    Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: 0,
                    }),
                ],
                arg_aligns: [4, 0],
                is_tail: false,
            },
        });
        if let Some((cid, is_void)) = between_ext {
            let ext_fn_ty = m.func(cid).fn_ty;
            let ext_ret_ty = m.func(cid).ret_ty;
            if is_void {
                cinsts.push(Inst {
                    result: None,
                    kind: InstKind::Call {
                        callee: Callee::Direct(cid),
                        fn_ty: ext_fn_ty,
                        ret_ty: void_ty,
                        args: vec![],
                        arg_aligns: [0, 0],
                        is_tail: false,
                    },
                });
            } else {
                let tmp = caller.alloc_value(f32_ty);
                cinsts.push(Inst {
                    result: Some(tmp),
                    kind: InstKind::Call {
                        callee: Callee::Direct(cid),
                        fn_ty: ext_fn_ty,
                        ret_ty: ext_ret_ty,
                        args: vec![Operand::Const(Constant::Float {
                            ty: f32_ty,
                            bits: 2.0f32.to_bits() as u64,
                        })],
                        arg_aligns: [0, 0],
                        is_tail: false,
                    },
                });
            }
        }
        cinsts.push(Inst {
            result: None,
            kind: InstKind::Store {
                ty: struct_ty,
                ptr: Operand::Value(byval),
                val: Operand::Value(ValueId(2)),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        let r1 = caller.alloc_value(f32_ty);
        cinsts.push(Inst {
            result: Some(r1),
            kind: InstKind::Call {
                callee: Callee::Direct(foo_id),
                fn_ty: foo_fn_ty,
                ret_ty: f32_ty,
                args: vec![
                    Operand::Value(byval),
                    Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: 1,
                    }),
                ],
                arg_aligns: [4, 0],
                is_tail: false,
            },
        });
        let sum = caller.alloc_value(f32_ty);
        cinsts.push(Inst {
            result: Some(sum),
            kind: InstKind::BinOp {
                op: BinOp::FAdd,
                ty: f32_ty,
                lhs: Operand::Value(r0),
                rhs: Operand::Value(r1),
                flags: 0,
            },
        });
        cinsts.push(Inst {
            result: None,
            kind: InstKind::Store {
                ty: f32_ty,
                ptr: Operand::Value(ValueId(0)),
                val: Operand::Value(sum),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        caller.blocks.push(BasicBlock {
            id: BlockId(0),
            insts: cinsts,
            term: Terminator::Ret(None),
        });
        m.functions.push(caller);
        (m, kernel_id)
    }

    #[test]
    fn reroll_rejects_partial_gep_byval_store_before_call0() {
        // Baseline without the intervening partial GEP store must reroll.
        let (mut m_ok, k_ok) = build_synthetic_reroll_module(false, None, None);
        assert_eq!(
            reroll_same_block_calls(&mut m_ok, k_ok).expect("reroll clean byval"),
            1,
            "clean full-struct byval setup stores should reroll"
        );

        // With `store %S %s0, ptr %byval; %f1 = gep %byval, 0, 1; store float 99.0, ptr %f1;
        // call @foo(%byval, 0); store %S %s1, ptr %byval; call @foo(%byval, 1)`, moving the
        // pre-store into the loop would clobber the partial store -> MUST NOT reroll.
        let (mut m_bad, k_bad) = build_synthetic_reroll_module(true, None, None);
        assert_eq!(
            reroll_same_block_calls(&mut m_bad, k_bad).expect("reroll partial gep byval"),
            0,
            "intervening partial GEP store to byval root must block rerolling"
        );
    }

    #[test]
    fn reroll_rejects_unknown_metal_stdlib_decl_allowlist() {
        // Known pure math decl (`metal::fast::sqrt`) inside callee or between calls is allowed.
        let (mut m_pure_in, k_pure_in) =
            build_synthetic_reroll_module(false, Some(("_ZN5metal4fast4sqrtEf", false, None)), None);
        assert_eq!(
            reroll_same_block_calls(&mut m_pure_in, k_pure_in).expect("reroll pure callee"),
            1,
            "allowlisted metal::fast::sqrt inside callee should reroll"
        );
        let (mut m_pure_mid, k_pure_mid) =
            build_synthetic_reroll_module(false, None, Some("_ZN5metal4fast4sqrtEf"));
        assert_eq!(
            reroll_same_block_calls(&mut m_pure_mid, k_pure_mid).expect("reroll pure between"),
            1,
            "allowlisted metal::fast::sqrt between calls should reroll"
        );

        // Unknown / side-effectful / quad-dependent `_ZN5metal*` and `llvm.experimental.*`
        // decls must be rejected both inside the callee and between calls.
        for bad_decl in [
            "_ZN5metal16discard_fragmentEv",
            "_ZN5metal4dfdxEf",
            "llvm.experimental.guard",
            "llvm.experimental.convergence.entry",
        ] {
            let (mut m_in, k_in) =
                build_synthetic_reroll_module(false, Some((bad_decl, false, None)), None);
            assert_eq!(
                reroll_same_block_calls(&mut m_in, k_in).expect("reroll bad callee"),
                0,
                "unknown/impure {bad_decl} inside callee must NOT reroll"
            );
            let (mut m_mid, k_mid) = build_synthetic_reroll_module(false, None, Some(bad_decl));
            assert_eq!(
                reroll_same_block_calls(&mut m_mid, k_mid).expect("reroll bad between"),
                0,
                "unknown/impure {bad_decl} between calls must NOT reroll"
            );
        }
    }

    #[test]
    fn reroll_rejects_volatile_mem_intrinsics_in_callee() {
        // Non-volatile (`i1 0`) memcpy and memset inside callee are allowed.
        for name in ["llvm.memcpy.p0.p0.i64", "llvm.memset.p0.i64"] {
            let (mut m_ok, k_ok) =
                build_synthetic_reroll_module(false, Some((name, true, Some(false))), None);
            assert_eq!(
                reroll_same_block_calls(&mut m_ok, k_ok).expect("reroll non-volatile mem"),
                1,
                "non-volatile {name} inside callee should reroll"
            );

            // Volatile (`i1 1`) must be rejected.
            let (mut m_vol, k_vol) =
                build_synthetic_reroll_module(false, Some((name, true, Some(true))), None);
            assert_eq!(
                reroll_same_block_calls(&mut m_vol, k_vol).expect("reroll volatile mem"),
                0,
                "volatile {name} inside callee must NOT reroll"
            );

            // Non-constant volatile flag must also be rejected.
            let (mut m_dyn, k_dyn) =
                build_synthetic_reroll_module(false, Some((name, true, None)), None);
            assert_eq!(
                reroll_same_block_calls(&mut m_dyn, k_dyn).expect("reroll dyn-volatile mem"),
                0,
                "non-constant volatile flag on {name} must NOT reroll"
            );
        }
    }

    #[test]
    fn reroll_two_consecutive_groups_in_same_block_refreshes_alloca_info() {
        let src = r#"
#include <metal_stdlib>
using namespace metal;

struct ThinFilm {
    float ior;
    float thickness;
};

__attribute__((noinline))
static float heavy_ch_a(constant float *lut, thread const ThinFilm *tf, int ch, float eta, float cos_i) {
    float x = cos_i * tf->ior + float(ch) * 0.125f + eta;
    float y = tf->thickness * 0.01f + lut[ch & 3];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 6; i++) {
        float s = metal::sin(x + float(i) * 0.3f);
        float c = metal::cos(y + float(i) * 0.5f);
        float t = metal::sqrt(metal::fabs(s * s + c * c + x * 0.25f) + 1e-4f);
        x = x * 0.75f + t + s * 0.5f;
        y = y * 0.85f + c * t + 0.1f;
        float q = x * y + s - c;
        x = x + metal::fabs(q) * 0.05f;
        y = y + metal::sqrt(metal::fabs(q) + 1.0f) * 0.02f;
    }
    return x + y + lut[(ch + 1) & 3];
}

__attribute__((noinline))
static float heavy_ch_b(constant float *lut, thread const ThinFilm *tf, int ch, float eta, float cos_i) {
    float x = cos_i * tf->thickness * 0.005f + float(ch) * 0.25f + eta;
    float y = tf->ior * 0.5f + lut[(ch + 2) & 3];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 6; i++) {
        float s = metal::cos(x + float(i) * 0.2f);
        float c = metal::sin(y + float(i) * 0.4f);
        float t = metal::sqrt(metal::fabs(s * s + c * c + y * 0.25f) + 1e-4f);
        x = x * 0.80f + t + c * 0.5f;
        y = y * 0.70f + s * t + 0.2f;
        float q = x * y - s + c;
        x = x + metal::fabs(q) * 0.04f;
        y = y + metal::sqrt(metal::fabs(q) + 1.0f) * 0.03f;
    }
    return x - y + lut[(ch + 3) & 3];
}

kernel void test_reroll_two_groups(constant float *lut [[buffer(0)]],
                                   device const float *in_eta [[buffer(1)]],
                                   device float4 *out [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    ThinFilm tf1;
    tf1.ior = 1.5f;
    tf1.thickness = 400.0f;
    float cos_i = in_eta[gid];
    float r1 = heavy_ch_a(lut, &tf1, 0, in_eta[gid + 1u], cos_i);
    float g1 = heavy_ch_a(lut, &tf1, 1, in_eta[gid + 2u], cos_i);
    float b1 = heavy_ch_a(lut, &tf1, 2, in_eta[gid + 3u], cos_i);

    ThinFilm tf2;
    tf2.ior = 1.33f;
    tf2.thickness = 250.0f;
    float r2 = heavy_ch_b(lut, &tf2, 0, r1, cos_i);
    float g2 = heavy_ch_b(lut, &tf2, 1, g1, cos_i);
    float b2 = heavy_ch_b(lut, &tf2, 2, b1, cos_i);

    out[gid] = float4(r1 + r2, g1 + g2, b1 + b2, 1.0f);
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile two groups");
        let mut module = decode_bitcode(&bc).expect("decode two groups");
        unsink_mixed_pointer_loads(&mut module).expect("unsink two groups");

        let kid = module
            .find_function("test_reroll_two_groups")
            .expect("test_reroll_two_groups");
        let (mut sub, sub_k) = extract_kernel_module(&module, kid);
        let rerolled =
            reroll_same_block_calls(&mut sub, sub_k).expect("reroll_same_block_calls two groups");
        assert!(
            rerolled >= 2,
            "expected >= 2 rerolled call groups across consecutive same-block groups, got {rerolled}"
        );
        let remaining_heavy_calls: usize = sub
            .func(sub_k)
            .blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .filter(|i| match &i.kind {
                InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } => {
                    let n = &sub.func(*cid).name;
                    n.contains("heavy_ch_a") || n.contains("heavy_ch_b")
                }
                _ => false,
            })
            .count();
        assert_eq!(
            remaining_heavy_calls, 2,
            "expected 6 calls (3+3) to reroll into 2 loop calls (1+1), got {remaining_heavy_calls}"
        );

        let art = translate_llvm_psb_kernel(&module, "test_reroll_two_groups")
            .expect("translate two groups");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val two groups");
    }

    #[test]
    fn metalrt_dispatch_scalar_return_nonwritable_ift_and_canonical_rq_proceed() {
        let src = r#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct TriPayload {
    float alpha_acc;
};

[[intersection(triangle, triangle_data, instancing)]]
bool tri_alpha_filter(uint uid [[user_instance_id]],
                      uint prim [[primitive_id]],
                      device const float *opacity [[buffer(0)]],
                      ray_data TriPayload &payload [[payload]]) {
    float a = opacity[(uid + prim) & 63u];
    payload.alpha_acc += a;
    return a > 0.5f;
}

kernel void test_rt_canonical(
    acceleration_structure<instancing> accel [[buffer(0)]],
    intersection_function_table<triangle_data, instancing> ift [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    ray r;
    r.origin = float3(float(gid) * 0.01f, 0.0f, -5.0f);
    r.direction = float3(0.0f, 0.0f, 1.0f);
    r.min_distance = 0.001f;
    r.max_distance = 100.0f;
    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::non_opaque);
    TriPayload pl;
    pl.alpha_acc = 0.0f;
    auto res = inter.intersect(r, accel, 0xFFu, ift, pl);
    out[gid] = (res.type == intersection_type::triangle) ? (res.distance + pl.alpha_acc) : pl.alpha_acc;
}
"#;
        let bc = crate::clang_msl::compile_msl_to_bc(src, &[]).expect("clang compile rt");
        let mut module = decode_bitcode(&bc).expect("decode rt");
        unsink_mixed_pointer_loads(&mut module).expect("unsink rt");
        let art = translate_llvm_psb_kernel(&module, "test_rt_canonical").expect("translate rt");
        validate_spirv_vulkan13(&art.name, &art.words).expect("spirv-val rt");

        // Count SPIR-V opcodes in the assembled binary.
        let op_member_decorate = rspirv::spirv::Op::MemberDecorate as u16;
        let dec_non_writable = rspirv::spirv::Decoration::NonWritable as u32;
        let op_rq_proceed = rspirv::spirv::Op::RayQueryProceedKHR as u16;
        let op_rq_terminate = rspirv::spirv::Op::RayQueryTerminateKHR as u16;
        let mut proceed_count = 0usize;
        let mut terminate_count = 0usize;
        let mut non_writable_count = 0usize;
        let mut i = 5usize; // skip 5-word SPIR-V header
        while i < art.words.len() {
            let word = art.words[i];
            let wc = (word >> 16) as usize;
            let op = (word & 0xFFFF) as u16;
            assert!(wc >= 1 && i + wc <= art.words.len());
            if op == op_rq_proceed {
                proceed_count += 1;
            } else if op == op_rq_terminate {
                terminate_count += 1;
            } else if op == op_member_decorate && wc >= 4 && art.words[i + 3] == dec_non_writable {
                non_writable_count += 1;
            }
            i += wc;
        }
        assert_eq!(
            proceed_count, 1,
            "expected Clang-rotated while(rq_proceed()) to canonicalize to 1 OpRayQueryProceedKHR, got {proceed_count}"
        );
        assert_eq!(
            terminate_count, 0,
            "expected scalar uint32_t dispatch_triangle return to fold continue_search==true and eliminate OpRayQueryTerminateKHR, got {terminate_count}"
        );
        assert!(
            non_writable_count >= 1,
            "expected RosemaryIft (addrspace(2)) loads to emit NonWritable decoration"
        );
    }

    #[test]
    fn merge_calls_large_shader_mode_vs_small_shader_preservation() {
        use super::ir::ParamAttrs;
        fn build_chain_module(
            kernel_own_insts: usize,
            helper_own_insts: usize,
            helper_has_loop: bool,
            helper_calls: usize,
            two_call_eval_insts: usize,
        ) -> (PsbModule, FuncId) {
            let mut m = PsbModule {
                triple: "spir64-unknown-unknown".to_string(),
                datalayout: String::new(),
                types: Vec::new(),
                globals: Vec::new(),
                functions: Vec::new(),
                function_constants: Vec::new(),
            };
            let i32_ty = m.get_or_intern_type(LlvmType::Integer(32));
            let i1_ty = m.get_or_intern_type(LlvmType::Integer(1));
            let void_ty = m.get_or_intern_type(LlvmType::Void);
            let helper_fn_ty = m.get_or_intern_type(LlvmType::Function {
                ret: i32_ty,
                params: vec![i32_ty],
                vararg: false,
            });
            let k_fn_ty = m.get_or_intern_type(LlvmType::Function {
                ret: void_ty,
                params: vec![i32_ty],
                vararg: false,
            });

            // Func 0: small/medium helper with optional loop.
            let helper_id = FuncId(0);
            let mut helper = PsbFunction {
                id: helper_id,
                name: "helper_noise".to_string(),
                fn_ty: helper_fn_ty,
                ret_ty: i32_ty,
                params: vec![Param {
                    value: ValueId(0),
                    ty: i32_ty,
                    attrs: ParamAttrs::default(),
                }],
                is_declaration: false,
                is_kernel: false,
                is_noinline: false,
                values: vec![i32_ty],
                blocks: Vec::new(),
            };
            if helper_has_loop {
                let mut loop_insts = Vec::new();
                let iv = helper.alloc_value(i32_ty);
                let acc = helper.alloc_value(i32_ty);
                let mut cur = acc;
                for _ in 0..helper_own_insts {
                    let next = helper.alloc_value(i32_ty);
                    loop_insts.push(Inst {
                        result: Some(next),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(cur),
                            rhs: Operand::Const(Constant::Int {
                                ty: i32_ty,
                                value: 1,
                            }),
                            flags: 0,
                        },
                    });
                    cur = next;
                }
                let iv_next = helper.alloc_value(i32_ty);
                loop_insts.push(Inst {
                    result: Some(iv_next),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(iv),
                        rhs: Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: 1,
                        }),
                        flags: 0,
                    },
                });
                let cmp = helper.alloc_value(i1_ty);
                loop_insts.push(Inst {
                    result: Some(cmp),
                    kind: InstKind::ICmp {
                        pred: ICmpPred::Ult,
                        ty: i32_ty,
                        lhs: Operand::Value(iv_next),
                        rhs: Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: 8,
                        }),
                    },
                });
                let mut hdr_insts = vec![
                    Inst {
                        result: Some(iv),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (
                                    Operand::Const(Constant::Int {
                                        ty: i32_ty,
                                        value: 0,
                                    }),
                                    BlockId(0),
                                ),
                                (Operand::Value(iv_next), BlockId(1)),
                            ],
                        },
                    },
                    Inst {
                        result: Some(acc),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (Operand::Value(ValueId(0)), BlockId(0)),
                                (Operand::Value(cur), BlockId(1)),
                            ],
                        },
                    },
                ];
                hdr_insts.extend(loop_insts);
                helper.blocks.push(BasicBlock {
                    id: BlockId(0),
                    insts: Vec::new(),
                    term: Terminator::Br(BlockId(1)),
                });
                helper.blocks.push(BasicBlock {
                    id: BlockId(1),
                    insts: hdr_insts,
                    term: Terminator::CondBr {
                        cond: Operand::Value(cmp),
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                    },
                });
                helper.blocks.push(BasicBlock {
                    id: BlockId(2),
                    insts: Vec::new(),
                    term: Terminator::Ret(Some(Operand::Value(cur))),
                });
            } else {
                let mut insts = Vec::new();
                let mut cur = ValueId(0);
                for _ in 0..helper_own_insts {
                    let next = helper.alloc_value(i32_ty);
                    insts.push(Inst {
                        result: Some(next),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(cur),
                            rhs: Operand::Const(Constant::Int {
                                ty: i32_ty,
                                value: 1,
                            }),
                            flags: 0,
                        },
                    });
                    cur = next;
                }
                helper.blocks.push(BasicBlock {
                    id: BlockId(0),
                    insts,
                    term: Terminator::Ret(Some(Operand::Value(cur))),
                });
            }
            m.functions.push(helper);

            // Func 1: large evaluator called twice via two sibling wrappers (when enabled).
            let eval_id = FuncId(1);
            let mut eval_fn = PsbFunction {
                id: eval_id,
                name: "surface_shader_eval_mock".to_string(),
                fn_ty: helper_fn_ty,
                ret_ty: i32_ty,
                params: vec![Param {
                    value: ValueId(0),
                    ty: i32_ty,
                    attrs: ParamAttrs::default(),
                }],
                is_declaration: false,
                is_kernel: false,
                is_noinline: false,
                values: vec![i32_ty],
                blocks: Vec::new(),
            };
            let mut eval_insts = Vec::new();
            let mut ecur = ValueId(0);
            for _ in 0..two_call_eval_insts.max(1) {
                let next = eval_fn.alloc_value(i32_ty);
                eval_insts.push(Inst {
                    result: Some(next),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(ecur),
                        rhs: Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: 3,
                        }),
                        flags: 0,
                    },
                });
                ecur = next;
            }
            eval_fn.blocks.push(BasicBlock {
                id: BlockId(0),
                insts: eval_insts,
                term: Terminator::Ret(Some(Operand::Value(ecur))),
            });
            m.functions.push(eval_fn);

            // Func 2 & 3: thin sibling wrappers calling `eval_id`.
            for (wid, wname) in [(FuncId(2), "wrap_a"), (FuncId(3), "wrap_b")] {
                let mut wf = PsbFunction {
                    id: wid,
                    name: wname.to_string(),
                    fn_ty: helper_fn_ty,
                    ret_ty: i32_ty,
                    params: vec![Param {
                        value: ValueId(0),
                        ty: i32_ty,
                        attrs: ParamAttrs::default(),
                    }],
                    is_declaration: false,
                    is_kernel: false,
                    is_noinline: false,
                    values: vec![i32_ty],
                    blocks: Vec::new(),
                };
                let r = wf.alloc_value(i32_ty);
                wf.blocks.push(BasicBlock {
                    id: BlockId(0),
                    insts: vec![Inst {
                        result: Some(r),
                        kind: InstKind::Call {
                            callee: Callee::Direct(eval_id),
                            fn_ty: helper_fn_ty,
                            ret_ty: i32_ty,
                            args: vec![Operand::Value(ValueId(0))],
                            arg_aligns: [0, 0],
                            is_tail: false,
                        },
                    }],
                    term: Terminator::Ret(Some(Operand::Value(r))),
                });
                m.functions.push(wf);
            }

            // Func 4: compact sub-caller (`own < 1600`, like `svm_node_tex_noise`)
            // calling `helper_id` `helper_calls` times.
            let sub_id = FuncId(4);
            let mut sub_fn = PsbFunction {
                id: sub_id,
                name: "compact_helper_caller".to_string(),
                fn_ty: helper_fn_ty,
                ret_ty: i32_ty,
                params: vec![Param {
                    value: ValueId(0),
                    ty: i32_ty,
                    attrs: ParamAttrs::default(),
                }],
                is_declaration: false,
                is_kernel: false,
                is_noinline: false,
                values: vec![i32_ty],
                blocks: Vec::new(),
            };
            let mut sinsts = Vec::new();
            let mut scur = ValueId(0);
            for i in 0..helper_calls {
                let r = sub_fn.alloc_value(i32_ty);
                sinsts.push(Inst {
                    result: Some(r),
                    kind: InstKind::Call {
                        callee: Callee::Direct(helper_id),
                        fn_ty: helper_fn_ty,
                        ret_ty: i32_ty,
                        args: vec![Operand::Value(scur)],
                        arg_aligns: [0, 0],
                        is_tail: false,
                    },
                });
                // Mix in a distinct constant so same-block rerolling doesn't collapse it,
                // isolating the `merge_call_sites` cost-threshold test.
                let next = sub_fn.alloc_value(i32_ty);
                sinsts.push(Inst {
                    result: Some(next),
                    kind: InstKind::BinOp {
                        op: BinOp::Xor,
                        ty: i32_ty,
                        lhs: Operand::Value(r),
                        rhs: Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: (i as u128) + 7,
                        }),
                        flags: 0,
                    },
                });
                scur = next;
            }
            sub_fn.blocks.push(BasicBlock {
                id: BlockId(0),
                insts: sinsts,
                term: Terminator::Ret(Some(Operand::Value(scur))),
            });
            m.functions.push(sub_fn);

            // Func 5: kernel.
            let kid = FuncId(5);
            let mut kf = PsbFunction {
                id: kid,
                name: "test_large_merge_kernel".to_string(),
                fn_ty: k_fn_ty,
                ret_ty: void_ty,
                params: vec![Param {
                    value: ValueId(0),
                    ty: i32_ty,
                    attrs: ParamAttrs::default(),
                }],
                is_declaration: false,
                is_kernel: true,
                is_noinline: false,
                values: vec![i32_ty],
                blocks: Vec::new(),
            };
            let mut kinsts = Vec::new();
            let mut cur = ValueId(0);
            for _ in 0..kernel_own_insts {
                let next = kf.alloc_value(i32_ty);
                kinsts.push(Inst {
                    result: Some(next),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(cur),
                        rhs: Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: 1,
                        }),
                        flags: 0,
                    },
                });
                cur = next;
            }
            if helper_calls > 0 {
                let r = kf.alloc_value(i32_ty);
                kinsts.push(Inst {
                    result: Some(r),
                    kind: InstKind::Call {
                        callee: Callee::Direct(sub_id),
                        fn_ty: helper_fn_ty,
                        ret_ty: i32_ty,
                        args: vec![Operand::Value(cur)],
                        arg_aligns: [0, 0],
                        is_tail: false,
                    },
                });
                cur = r;
            }
            if two_call_eval_insts > 0 {
                for wid in [FuncId(2), FuncId(3)] {
                    let r = kf.alloc_value(i32_ty);
                    kinsts.push(Inst {
                        result: Some(r),
                        kind: InstKind::Call {
                            callee: Callee::Direct(wid),
                            fn_ty: helper_fn_ty,
                            ret_ty: i32_ty,
                            args: vec![Operand::Value(cur)],
                            arg_aligns: [0, 0],
                            is_tail: false,
                        },
                    });
                    cur = r;
                }
            }
            kf.blocks.push(BasicBlock {
                id: BlockId(0),
                insts: kinsts,
                term: Terminator::Ret(None),
            });
            m.functions.push(kf);
            (m, kid)
        }

        // 1. Medium shader (~50k inlined LLVM insts, below 60k budget — like BMW27 at 49.6k):
        //    must NOT enter large-shader mode or wrap 400-inst helpers.
        let (mut m_med, k_med) = build_chain_module(42_000, 400, true, 18, 0);
        let rep_med = merge_call_sites(&mut m_med, k_med, &MergeConfig::default())
            .expect("merge medium shader");
        assert!(
            rep_med.merged_callees.is_empty(),
            "medium shader under 60k budget must not merge small helpers: {:?}",
            rep_med.merged_callees
        );

        // 2. Large shader (~75k+ inlined LLVM insts, above 60k budget — like Classroom):
        //    must merge both the 20x 400-inst looped helper (inside its compact caller)
        //    AND the 2x 12k evaluator!
        let (mut m_big, k_big) = build_chain_module(42_000, 400, true, 20, 12_000);
        let rep_big = merge_call_sites(&mut m_big, k_big, &MergeConfig::default())
            .expect("merge large shader");
        assert!(
            rep_big.after_inlined_insts < rep_big.before_inlined_insts - 15_000,
            "large shader should merge duplicated helpers/evaluators: before={} after={} merged={:?}",
            rep_big.before_inlined_insts,
            rep_big.after_inlined_insts,
            rep_big.merged_callees
        );
        assert!(
            rep_big
                .merged_callees
                .iter()
                .any(|(n, _)| n == "helper_noise"),
            "large shader must merge looped helper inside compact caller: {:?}",
            rep_big.merged_callees
        );
        assert!(
            rep_big
                .merged_callees
                .iter()
                .any(|(n, _)| n == "surface_shader_eval_mock"),
            "large shader must relax 2-call outer-LCA guard for >=4k evaluator: {:?}",
            rep_big.merged_callees
        );
    }
}
