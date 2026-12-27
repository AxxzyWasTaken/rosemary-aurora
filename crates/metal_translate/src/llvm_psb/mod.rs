//! LLVM 22 opaque-pointer bitcode decoder, pointer-provenance classifier, and
//! call-site merger for the PhysicalStorageBuffer (PSB) Vulkan compute path.

pub mod decode;
pub mod ir;
pub mod merge_calls;
pub mod provenance;

pub use decode::decode_bitcode;
pub use ir::{
    AtomicOrdering, AtomicRmwOp, BasicBlock, BinOp, BlockId, Callee, CastOp, Constant, FCmpPred,
    FuncId, GlobalId, GlobalVar, ICmpPred, Inst, InstKind, LlvmType, Operand, Param, PsbFunction,
    PsbModule, Terminator, TypeId, UnOp, ValueId, verify_function,
};
pub use merge_calls::{
    MergeConfig, MergeReport, estimate_inlined_instructions, extract_kernel_module,
    merge_call_sites, unique_reachable_instructions,
};
pub use provenance::{
    AllocaClass, FuncContext, FuncProvenance, Provenance, ProvenanceConflict, ProvenanceResult,
    analyze_module, unsink_mixed_pointer_loads,
};

#[cfg(test)]
mod tests {
    use super::*;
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
                    report.after_inlined_insts < 120_000,
                    "{name} after_inlined_insts={} exceeds 120k target!",
                    report.after_inlined_insts
                );
            }
        }
    }
}
