use std::io::Write;
use std::process::{Command, Stdio};

use metal_translate::{
    FunctionConstantValues, MTL_DATA_TYPE_BOOL, PassPipeline, TargetProfile, translate_msl,
    translate_msl_specialized,
};
use rspirv::spirv::{Decoration, Op, Scope, StorageClass};

fn borealis_target() -> TargetProfile {
    TargetProfile {
        shader_float16: true,
        shader_int16: true,
        storage_buffer16_bit_access: true,
        uniform_and_storage_buffer16_bit_access: true,
        storage_push_constant16: true,
        storage_input_output16: true,
        group_non_uniform: true,
        ..TargetProfile::vulkan_1_3()
    }
}

fn validate_spirv(words: &[u32], target: &TargetProfile) {
    let env = format!(
        "vulkan{}.{}",
        target.vulkan_version.0, target.vulkan_version.1
    );
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", &env, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("failed to launch spirv-val: {error}"),
    };
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let output = child.wait_with_output().unwrap();
    if !output.status.success() {
        panic!(
            "spirv-val ({env}) rejected emitted module:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn count_function_variables(module: &rspirv::dr::Module) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| {
            inst.class.opcode == Op::Variable
                && inst.operands.first()
                    == Some(&rspirv::dr::Operand::StorageClass(StorageClass::Function))
        })
        .count()
}

fn constant_u32(module: &rspirv::dr::Module, operand: &rspirv::dr::Operand) -> u32 {
    let id = operand.id_ref_any().expect("scope id operand");
    module
        .types_global_values
        .iter()
        .find(|inst| inst.result_id == Some(id))
        .and_then(|inst| inst.operands.first())
        .map(|op| op.unwrap_literal_bit32())
        .expect("u32 constant")
}

#[test]
fn msl_locals_and_loops_promote_to_ssa_and_fold_dead_function_constant_branches() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        constant bool USE_FAST [[function_constant(0)]];\n\
        fragment float4 shade(constant float4 &in_c [[buffer(0)]]) {\n\
            bool fast = USE_FAST;\n\
            float4 acc = float4(0.0f);\n\
            for (int i = 0; i < 4; ++i) {\n\
                acc = acc + in_c;\n\
            }\n\
            float scale = 1.0f;\n\
            if (fast) {\n\
                scale = 2.0f;\n\
            } else {\n\
                scale = 0.5f;\n\
            }\n\
            float sum = 0.0f;\n\
            for (int j = 0; j < 8; ++j) {\n\
                sum = sum + float(j);\n\
                if (sum > in_c.x) { break; }\n\
            }\n\
            return acc * scale + float4(sum);\n\
        }\0";

    let target = borealis_target();
    let mut constants = FunctionConstantValues::new();
    constants.set_index(0, MTL_DATA_TYPE_BOOL, &[1]).unwrap();
    let library =
        translate_msl_specialized(source, &[], &target, &PassPipeline::default(), &constants)
            .unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    assert_eq!(
        count_function_variables(&spv),
        0,
        "all scalar and vector locals (including loop break flags) should promote to SSA"
    );
    // Because `fast` was promoted from its local and folded to `true`, the
    // `else` branch constant 0.5f should be dead and eliminated.
    let float_ty = spv
        .types_global_values
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::TypeFloat
                && inst.operands.first() == Some(&rspirv::dr::Operand::LiteralBit32(32))
        })
        .unwrap()
        .result_id
        .unwrap();
    let has_half_const = spv.types_global_values.iter().any(|inst| {
        inst.class.opcode == Op::Constant
            && inst.result_type == Some(float_ty)
            && inst.operands[0].unwrap_literal_bit32() == 0.5f32.to_bits()
    });
    assert!(
        !has_half_const,
        "untaken function-constant branch (scale = 0.5f) should fold away through promoted local"
    );
}

#[test]
fn msl_local_array_stays_in_function_memory_without_scalarization() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        kernel void lut_lookup(device float *out [[buffer(0)]],\n\
            constant uint *idx [[buffer(1)]],\n\
            uint tid [[thread_position_in_grid]]) {\n\
            float lut[16];\n\
            for (uint i = 0u; i < 16u; ++i) {\n\
                lut[i] = float(i) * 0.25f;\n\
            }\n\
            out[tid] = lut[idx[tid] & 15u];\n\
        }\0";

    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    // Only the array local should remain; the loop counter `i` and loop flag promote to SSA.
    assert_eq!(
        count_function_variables(&spv),
        1,
        "local array stays in Function memory while scalar loop locals promote to SSA"
    );
}

#[test]
fn simdgroup_barrier_emits_subgroup_execution_and_memory_scope() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        kernel void sync_scopes(device uint *out [[buffer(0)]],\n\
            uint tid [[thread_position_in_threadgroup]]) {\n\
            threadgroup uint shared[64];\n\
            shared[tid] = tid;\n\
            simdgroup_barrier(mem_flags::mem_threadgroup);\n\
            simdgroup_barrier(mem_flags::mem_none);\n\
            threadgroup_barrier(mem_flags::mem_threadgroup);\n\
            out[tid] = shared[tid ^ 1u];\n\
        }\0";

    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    assert!(
        entry
            .required
            .capabilities
            .iter()
            .any(|c| c == "GroupNonUniform")
    );

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    let barriers: Vec<_> = spv
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == Op::ControlBarrier)
        .collect();
    assert_eq!(barriers.len(), 3);

    // 1. simdgroup_barrier(mem_threadgroup) -> Subgroup execution, Subgroup memory, WorkgroupMemory|AcqRel.
    assert_eq!(
        constant_u32(&spv, &barriers[0].operands[0]),
        Scope::Subgroup as u32
    );
    assert_eq!(
        constant_u32(&spv, &barriers[0].operands[1]),
        Scope::Subgroup as u32
    );
    assert_ne!(constant_u32(&spv, &barriers[0].operands[2]), 0);

    // 2. simdgroup_barrier(mem_none) -> Subgroup execution, Subgroup memory, 0 semantics.
    assert_eq!(
        constant_u32(&spv, &barriers[1].operands[0]),
        Scope::Subgroup as u32
    );
    assert_eq!(
        constant_u32(&spv, &barriers[1].operands[1]),
        Scope::Subgroup as u32
    );
    assert_eq!(constant_u32(&spv, &barriers[1].operands[2]), 0);

    // 3. threadgroup_barrier(mem_threadgroup) -> Workgroup execution, Workgroup memory.
    assert_eq!(
        constant_u32(&spv, &barriers[2].operands[0]),
        Scope::Workgroup as u32
    );
    assert_eq!(
        constant_u32(&spv, &barriers[2].operands[1]),
        Scope::Workgroup as u32
    );
    assert_ne!(constant_u32(&spv, &barriers[2].operands[2]), 0);
}

#[test]
fn fma_is_not_blocked_by_no_contraction_decorations() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment half4 shade(constant half4 &a [[buffer(0)]],\n\
            constant half4 &b [[buffer(1)]],\n\
            constant half4 &c [[buffer(2)]]) {\n\
            return a * b + fma(a, b, c);\n\
        }\0";

    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    let has_no_contraction = spv.annotations.iter().any(|inst| {
        inst.class.opcode == Op::Decorate
            && inst.operands.get(1)
                == Some(&rspirv::dr::Operand::Decoration(Decoration::NoContraction))
    });
    assert!(
        !has_no_contraction,
        "fast-math MSL shaders should not emit NoContraction blocking AGX3 ffma fusion"
    );
}

#[test]
fn promote_locals_survives_complex_nested_cfg_restructuring_and_validates() {
    // Contrasting stress test: nested loops and shared continue/selection
    // paths with short-circuit `&&`/`||`, `break`, `continue`, and multi-return
    // control flow — comparing default pipeline (with promote-locals) against
    // `-promote-locals` and validating every emitted module with `spirv-val`.
    let cases = [
        "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment float4 nested_loops(constant float4 *data [[buffer(0)]],\n\
            constant uint &count [[buffer(1)]]) {\n\
            float4 acc = float4(0.0f);\n\
            uint hits = 0u;\n\
            for (uint i = 0u; i < count; ++i) {\n\
                float4 v = data[i];\n\
                if (v.x > 0.0f && (v.y < 1.0f || v.z > 2.0f)) {\n\
                    hits = hits + 1u;\n\
                    for (uint j = 0u; j < 4u; ++j) {\n\
                        if (j == 1u && v.w < 0.0f) { continue; }\n\
                        acc = acc + v * float(j + 1u);\n\
                        if (acc.x > 10.0f || hits > 3u) { break; }\n\
                    }\n\
                } else {\n\
                    acc = acc - v;\n\
                    if (acc.y < -5.0f) { break; }\n\
                }\n\
            }\n\
            if (acc.z > 50.0f) { return acc; }\n\
            return acc + float4(float(hits));\n\
        }\0",
        "#include <metal_stdlib>\n\
        using namespace metal;\n\
        kernel void shared_continue(device float *output [[buffer(0)]],\n\
            uint index [[thread_position_in_grid]]) {\n\
            float t = output[index];\n\
            int i = 0;\n\
            int mode = 0;\n\
            int misses = 0;\n\
            float result = 0.0f;\n\
            while (true) {\n\
                if (!(i < 16 && t < 100.0f)) { break; }\n\
                if (t > 70.0f) { result = 0.0f; break; }\n\
                if (mode == 0) {\n\
                    if (output[i] > 0.0f) {\n\
                        t -= 1.0f;\n\
                        i += 1;\n\
                        mode = -1;\n\
                        continue;\n\
                    } else {\n\
                        t += 4.0f;\n\
                    }\n\
                    mode = 0;\n\
                } else {\n\
                    float density = output[i + 1];\n\
                    if (density <= 0.0f) {\n\
                        misses += 1;\n\
                        mode = misses < 10 ? -1 : 0;\n\
                    } else {\n\
                        result += density;\n\
                        if (result > 1.0f) { break; }\n\
                        mode = -1;\n\
                    }\n\
                    t += 1.0f;\n\
                }\n\
                i += 1;\n\
            }\n\
            output[index] = result + t;\n\
        }\0",
        "#include <metal_stdlib>\n\
        using namespace metal;\n\
        uint helper_early_return(uint stop, constant float4 *data) {\n\
            uint acc = 0u;\n\
            if (stop > 6u) { return 17u; }\n\
            for (uint i = 0u; i < 4u; ++i) {\n\
                float4 v = data[i];\n\
                if (v.x > 0.0f && (v.y > 0.0f || i == stop)) {\n\
                    return acc + 100u + i;\n\
                }\n\
                acc = acc + 3u;\n\
            }\n\
            return acc + 4u;\n\
        }\n\
        kernel void probe_helper(device uint *output [[buffer(0)]],\n\
            constant float4 *data [[buffer(1)]],\n\
            uint index [[thread_position_in_grid]]) {\n\
            if (index >= 8u) { return; }\n\
            output[index] = helper_early_return(index, data);\n\
        }\0",
    ];

    let target = borealis_target();
    let default_pipe = PassPipeline::default();
    let without_promote = PassPipeline::parse("-promote-locals").unwrap();

    for source in cases {
        let with_ssa = metal_translate::translate_msl_with(source, &target, &default_pipe).unwrap();
        let without_ssa =
            metal_translate::translate_msl_with(source, &target, &without_promote).unwrap();

        validate_spirv(&with_ssa.entries[0].words, &target);
        validate_spirv(&without_ssa.entries[0].words, &target);

        let spv_with = rspirv::dr::load_words(&with_ssa.entries[0].words).unwrap();
        let spv_without = rspirv::dr::load_words(&without_ssa.entries[0].words).unwrap();
        assert_eq!(
            count_function_variables(&spv_with),
            0,
            "all scalar/vector locals in nested CFG should promote cleanly"
        );
        assert!(
            count_function_variables(&spv_without) > 0,
            "baseline without promote-locals should have function-scope locals"
        );
    }
}
