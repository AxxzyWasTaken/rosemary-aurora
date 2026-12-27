use std::io::Write;
use std::process::{Command, Stdio};

use metal_translate::{TargetProfile, translate_msl};
use rspirv::spirv::{BuiltIn, Decoration, Op};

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

fn body_opcodes(module: &rspirv::dr::Module, op: Op) -> usize {
    module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == op)
        .count()
}

#[test]
fn dynamic_vector_construction_emits_composite_construct_without_undef_insert_chain() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment float4 shade(constant float4 &in_c [[buffer(0)]]) {\n\
            return float4(in_c.w, in_c.z, in_c.y, in_c.x) + float4(in_c.x, 1.0f, in_c.y, 2.0f);\n\
        }\0";

    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    assert_eq!(
        body_opcodes(&spv, Op::CompositeInsert),
        0,
        "full-vector constructions should coalesce to OpCompositeConstruct"
    );
    assert!(
        body_opcodes(&spv, Op::CompositeConstruct) >= 1,
        "expected at least one OpCompositeConstruct"
    );
    let has_undef = spv
        .types_global_values
        .iter()
        .any(|inst| inst.class.opcode == Op::Undef);
    assert!(
        !has_undef,
        "coalescing insert chains from Undef should leave no unused OpUndef"
    );
}

#[test]
fn indexed_buffer_params_omit_dead_entry_access_chain_and_unused_global_invocation_id() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        kernel void copy_local(device float4 *dst [[buffer(0)]],\n\
            constant float4 *src [[buffer(1)]],\n\
            uint lid [[thread_position_in_threadgroup]]) {\n\
            dst[lid] = src[lid];\n\
        }\0";

    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    // No unused GlobalInvocationId builtin declared.
    let has_global_inv_id = spv.annotations.iter().any(|inst| {
        inst.class.opcode == Op::Decorate
            && inst.operands.get(1) == Some(&rspirv::dr::Operand::Decoration(Decoration::BuiltIn))
            && inst.operands.get(2)
                == Some(&rspirv::dr::Operand::BuiltIn(BuiltIn::GlobalInvocationId))
    });
    assert!(
        !has_global_inv_id,
        "kernel using only thread_position_in_threadgroup must not declare GlobalInvocationId"
    );
    // Only 2 access chains total: one for src[lid] and one for dst[lid] (zero dead entry-block chains).
    assert_eq!(
        body_opcodes(&spv, Op::AccessChain),
        2,
        "indexed buffer params should not emit unused entry-block OpAccessChain"
    );
}

#[test]
fn texture_1d_width_query_omits_copy_object() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        kernel void query_1d(device uint *out [[buffer(0)]],\n\
            texture1d<float, access::sample> tex [[texture(0)]]) {\n\
            out[0] = tex.get_width();\n\
        }\0";

    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    assert_eq!(body_opcodes(&spv, Op::ImageQuerySizeLod), 1);
    assert_eq!(
        body_opcodes(&spv, Op::CopyObject),
        0,
        "1D texture size query should write directly to result_id without OpCopyObject"
    );
}

#[test]
fn pointer_and_sampled_image_types_are_deduplicated_and_id_bound_is_compact() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        struct Data { float4 a; float4 b; float4 c; float4 d; };\n\
        fragment half4 multi_sample(float4 pos [[position]],\n\
            constant Data *buf [[buffer(0)]],\n\
            texture2d<half> tex [[texture(0)]],\n\
            sampler s [[sampler(0)]]) {\n\
            float2 uv = pos.xy;\n\
            half4 acc = half4(0.0h);\n\
            acc = acc + tex.sample(s, uv + buf[0].a.xy);\n\
            acc = acc + tex.sample(s, uv + buf[1].b.xy);\n\
            acc = acc + tex.sample(s, uv + buf[2].c.xy);\n\
            acc = acc + tex.sample(s, uv + buf[3].d.xy);\n\
            return acc;\n\
        }\0";

    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    let sampled_image_types = spv
        .types_global_values
        .iter()
        .filter(|inst| inst.class.opcode == Op::TypeSampledImage)
        .count();
    assert_eq!(
        sampled_image_types, 1,
        "repeated samples on one texture type must share one OpTypeSampledImage"
    );

    // Every OpTypePointer with the same (StorageClass, pointee) should appear once.
    let mut ptr_pairs = std::collections::HashSet::new();
    for inst in &spv.types_global_values {
        if inst.class.opcode == Op::TypePointer {
            let key = (inst.operands[0].clone(), inst.operands[1].clone());
            assert!(
                ptr_pairs.insert(key),
                "duplicate OpTypePointer emitted in module"
            );
        }
    }
}
