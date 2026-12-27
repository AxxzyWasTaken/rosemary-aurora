use std::io::Write;
use std::process::{Command, Stdio};

use metal_translate::ir::{
    AddressSpace, Block, BlockId, ConvertOp, EntryPoint, Function, Instruction, InstructionKind,
    Module, Operand, Parameter, Resource, ResourceKind, Stage, StageBinding, StageOutput, Type,
    ValueId,
};
use metal_translate::{TargetProfile, emit_spirv, translate_msl};
use rspirv::spirv::{Op, StorageClass};

fn borealis_target() -> TargetProfile {
    TargetProfile {
        shader_float16: true,
        shader_int16: true,
        storage_buffer16_bit_access: true,
        uniform_and_storage_buffer16_bit_access: true,
        storage_push_constant16: true,
        storage_input_output16: true,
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

fn scalar_width(module: &rspirv::dr::Module, id: u32) -> Option<u32> {
    let ty = module
        .types_global_values
        .iter()
        .find(|inst| inst.result_id == Some(id))?;
    match ty.class.opcode {
        Op::TypeFloat | Op::TypeInt => Some(ty.operands[0].unwrap_literal_bit32()),
        Op::TypeVector | Op::TypePointer => {
            let pointee = if ty.class.opcode == Op::TypePointer {
                ty.operands[1].unwrap_id_ref()
            } else {
                ty.operands[0].unwrap_id_ref()
            };
            scalar_width(module, pointee)
        }
        _ => None,
    }
}

fn body_instructions(module: &rspirv::dr::Module, opcode: Op) -> Vec<&rspirv::dr::Instruction> {
    module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == opcode)
        .collect()
}

#[test]
fn half_dot_length_normalize_reflect_and_matvec_stay_f16() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        struct Params {\n\
            half4 a;\n\
            half4 b;\n\
            half3x3 m;\n\
        };\n\
        fragment half4 shade(constant Params &p [[buffer(0)]]) {\n\
            half d = dot(p.a, p.b);\n\
            half l = length(p.a.xyz) + distance(p.a.xyz, p.b.xyz);\n\
            half3 n = normalize(p.a.xyz);\n\
            half3 r = reflect(n, p.b.xyz);\n\
            half3 mv = r * p.m;\n\
            return half4(mv + half3(l), d);\n\
        }\0";
    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let module = rspirv::dr::load_words(&entry.words).unwrap();
    let dots = body_instructions(&module, Op::Dot);
    assert!(
        dots.len() >= 7,
        "expected dot products for dot/length/distance/normalize/reflect/matvec, got {}",
        dots.len()
    );
    for dot in dots {
        assert_eq!(
            scalar_width(&module, dot.result_type.unwrap()),
            Some(16),
            "OpDot should stay native 16-bit float"
        );
    }
    assert!(
        body_instructions(&module, Op::FConvert).is_empty(),
        "pure half fragment shader should emit zero OpFConvert instructions"
    );
}

#[test]
fn half_dot_fallback_widens_cleanly_without_shader_float16() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment half4 shade(float4 p [[position]]) {\n\
            half4 a = half4(p);\n\
            half4 b = half4(p.wzyx);\n\
            half d = dot(a, b);\n\
            return half4(normalize(a.xyz), d);\n\
        }\0";
    let target = TargetProfile::vulkan_1_3();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    assert!(!entry.required.capabilities.iter().any(|c| c == "Float16"));
    let module = rspirv::dr::load_words(&entry.words).unwrap();
    for dot in body_instructions(&module, Op::Dot) {
        assert_eq!(scalar_width(&module, dot.result_type.unwrap()), Some(32));
    }
}

#[test]
fn fragment_half_render_target_native_with_storage_io16_and_widened_without() {
    let single_source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment half4 shade(constant half4 &c [[buffer(0)]]) {\n\
            return c;\n\
        }\0";
    let struct_source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        struct FragOut {\n\
            half4 color [[color(0)]];\n\
            half2 aux [[color(1)]];\n\
            float depth [[depth(any)]];\n\
        };\n\
        fragment FragOut shade(constant half4 &c [[buffer(0)]]) {\n\
            FragOut out;\n\
            out.color = c;\n\
            out.aux = c.xy;\n\
            out.depth = 0.5f;\n\
            return out;\n\
        }\0";

    // 1. Borealis profile: native f16 outputs with StorageInputOutput16, zero OpFConvert.
    let native = borealis_target();
    for src in [single_source, struct_source] {
        let library = translate_msl(src, &native).unwrap();
        let entry = &library.entries[0];
        validate_spirv(&entry.words, &native);
        assert!(
            entry
                .required
                .capabilities
                .iter()
                .any(|c| c == "StorageInputOutput16")
        );
        let module = rspirv::dr::load_words(&entry.words).unwrap();
        assert!(body_instructions(&module, Op::FConvert).is_empty());
        let color_outputs: Vec<_> = module
            .types_global_values
            .iter()
            .filter(|inst| {
                inst.class.opcode == Op::Variable
                    && inst.operands.first()
                        == Some(&rspirv::dr::Operand::StorageClass(StorageClass::Output))
            })
            .collect();
        assert!(
            color_outputs
                .iter()
                .any(|var| scalar_width(&module, var.result_type.unwrap()) == Some(16))
        );
    }

    // 2. shaderFloat16 without storageInputOutput16: widened Output + OpFConvert at store.
    let no_io16 = TargetProfile {
        shader_float16: true,
        storage_buffer16_bit_access: true,
        storage_input_output16: false,
        ..TargetProfile::vulkan_1_3()
    };
    for src in [single_source, struct_source] {
        let library = translate_msl(src, &no_io16).unwrap();
        let entry = &library.entries[0];
        validate_spirv(&entry.words, &no_io16);
        assert!(
            !entry
                .required
                .capabilities
                .iter()
                .any(|c| c == "StorageInputOutput16")
        );
        let module = rspirv::dr::load_words(&entry.words).unwrap();
        assert!(!body_instructions(&module, Op::FConvert).is_empty());
        for var in module.types_global_values.iter().filter(|inst| {
            inst.class.opcode == Op::Variable
                && inst.operands.first()
                    == Some(&rspirv::dr::Operand::StorageClass(StorageClass::Output))
        }) {
            assert_eq!(scalar_width(&module, var.result_type.unwrap()), Some(32));
        }
    }

    // 3. Storage-only 16-bit buffer without shaderFloat16 or storageInputOutput16:
    //    single return, multi-return bare half4, single/multi-return struct with
    //    half4 color output, and buffer half4 dot must all compile without
    //    Float16 or StorageInputOutput16.
    let multi_return_source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment half4 shade(float4 p [[position]], constant half4 *c [[buffer(0)]]) {\n\
            if (p.x > 0.0f) { return c[0]; }\n\
            return c[1];\n\
        }\0";
    let struct_single_return = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        struct PureOut { half4 color [[color(0)]]; float depth [[depth(any)]]; };\n\
        fragment PureOut shade(constant half4 &c [[buffer(0)]]) {\n\
            return (PureOut){ .color = c, .depth = 0.5f };\n\
        }\0";
    let struct_multi_return = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        struct PureOut { half4 color [[color(0)]]; float depth [[depth(any)]]; };\n\
        fragment PureOut shade(float4 p [[position]], constant half4 *c [[buffer(0)]]) {\n\
            if (p.x > 0.0f) { return (PureOut){ .color = c[0], .depth = 0.25f }; }\n\
            return (PureOut){ .color = c[1], .depth = 0.75f };\n\
        }\0";
    let buffer_dot_source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        kernel void dot_buf(device half *out [[buffer(0)]],\n\
            constant half4 *a [[buffer(1)]],\n\
            constant half4 *b [[buffer(2)]],\n\
            uint i [[thread_position_in_grid]]) {\n\
            out[i] = dot(a[i], b[i]);\n\
        }\0";
    let storage_only = TargetProfile {
        shader_float16: false,
        storage_buffer16_bit_access: true,
        storage_input_output16: false,
        ..TargetProfile::vulkan_1_3()
    };
    for src in [
        single_source,
        multi_return_source,
        struct_single_return,
        struct_multi_return,
        buffer_dot_source,
    ] {
        let library = translate_msl(src, &storage_only).unwrap();
        let entry = &library.entries[0];
        validate_spirv(&entry.words, &storage_only);
        assert!(!entry.required.capabilities.iter().any(|c| c == "Float16"));
        assert!(
            !entry
                .required
                .capabilities
                .iter()
                .any(|c| c == "StorageInputOutput16")
        );
    }
}

#[test]
fn bool_to_half_conversion_emits_f16_one_bits() {
    let function = Function {
        name: "bool_to_half".to_owned(),
        parameters: vec![
            Parameter {
                value: ValueId(0),
                ty: Type::Pointer {
                    space: AddressSpace::Device,
                    pointee: Box::new(Type::Float { bits: 16 }),
                },
                name: "out".to_owned(),
            },
            Parameter {
                value: ValueId(1),
                ty: Type::Pointer {
                    space: AddressSpace::Constant,
                    pointee: Box::new(Type::u32()),
                },
                name: "flag".to_owned(),
            },
        ],
        result: Type::Void,
        values: vec![
            Type::Pointer {
                space: AddressSpace::Device,
                pointee: Box::new(Type::Float { bits: 16 }),
            },
            Type::Pointer {
                space: AddressSpace::Constant,
                pointee: Box::new(Type::u32()),
            },
            Type::u32(),
            Type::Bool,
            Type::Float { bits: 16 },
        ],
        blocks: vec![Block {
            id: BlockId(0),
            name: "entry".to_owned(),
            instructions: vec![
                Instruction {
                    result: Some(ValueId(2)),
                    kind: InstructionKind::Load {
                        pointer: Operand::Value(ValueId(1)),
                    },
                },
                Instruction {
                    result: Some(ValueId(3)),
                    kind: InstructionKind::IntegerCompare {
                        predicate: metal_translate::ir::IntegerPredicate::NotEqual,
                        lhs: Operand::Value(ValueId(2)),
                        rhs: Operand::u32(0),
                    },
                },
                Instruction {
                    result: Some(ValueId(4)),
                    kind: InstructionKind::Convert {
                        op: ConvertOp::UnsignedToFloat,
                        value: Operand::Value(ValueId(3)),
                    },
                },
                Instruction {
                    result: None,
                    kind: InstructionKind::Store {
                        pointer: Operand::Value(ValueId(0)),
                        value: Operand::Value(ValueId(4)),
                    },
                },
            ],
            terminator: metal_translate::ir::Terminator::Return(None),
        }],
    };
    let module = Module {
        static_initializers: Vec::new(),
        globals: Vec::new(),
        functions: vec![function],
        entries: vec![EntryPoint {
            function: 0,
            stage: Stage::Kernel,
            resources: vec![
                Resource {
                    argument: 0,
                    kind: ResourceKind::Buffer,
                    index: 0,
                    count: 1,
                    access: metal_translate::ir::Access::Write,
                    ty: Type::Pointer {
                        space: AddressSpace::Device,
                        pointee: Box::new(Type::Float { bits: 16 }),
                    },
                    name: Some("out".to_owned()),
                    inline_sampler: None,
                    argument_offset: None,
                },
                Resource {
                    argument: 1,
                    kind: ResourceKind::Buffer,
                    index: 1,
                    count: 1,
                    access: metal_translate::ir::Access::Read,
                    ty: Type::Pointer {
                        space: AddressSpace::Constant,
                        pointee: Box::new(Type::u32()),
                    },
                    name: Some("flag".to_owned()),
                    inline_sampler: None,
                    argument_offset: None,
                },
            ],
            inputs: Vec::new(),
            outputs: Vec::new(),
            early_fragment_tests: false,
        }],
    };
    let target = borealis_target();
    let library = emit_spirv(&module, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    let half_ty = spv
        .types_global_values
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::TypeFloat
                && inst.operands.first() == Some(&rspirv::dr::Operand::LiteralBit32(16))
        })
        .unwrap()
        .result_id
        .unwrap();
    let half_constants: Vec<u32> = spv
        .types_global_values
        .iter()
        .filter(|inst| inst.class.opcode == Op::Constant && inst.result_type == Some(half_ty))
        .map(|inst| inst.operands[0].unwrap_literal_bit32())
        .collect();
    assert!(
        half_constants.contains(&0x3c00),
        "expected 1.0h (0x3c00) constant, found {half_constants:#x?}"
    );
    assert!(
        !half_constants.contains(&0x0001),
        "must not emit subnormal 0x0001 for bool -> half"
    );
}

#[test]
fn half_constants_negation_and_boundaries_preserve_ieee754_bits() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment float4 shade(constant half &x [[buffer(0)]]) {\n\
            half neg_one = -1.0h;\n\
            half neg_zero = -0.0h;\n\
            half max_half = half(65504.0f);\n\
            half min_sub = half(0.000000059604645f);\n\
            float widened = float(-1.0h);\n\
            return float4(float(x + neg_one + neg_zero + max_half + min_sub), widened, 0.0f, 1.0f);\n\
        }\0";
    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    assert!(
        body_instructions(&spv, Op::FNegate).is_empty(),
        "-1.0h and -0.0h should fold to constants without runtime OpFNegate"
    );
    let half_ty = spv
        .types_global_values
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::TypeFloat
                && inst.operands.first() == Some(&rspirv::dr::Operand::LiteralBit32(16))
        })
        .unwrap()
        .result_id
        .unwrap();
    let half_constants: Vec<u32> = spv
        .types_global_values
        .iter()
        .filter(|inst| inst.class.opcode == Op::Constant && inst.result_type == Some(half_ty))
        .map(|inst| inst.operands[0].unwrap_literal_bit32())
        .collect();
    // -1.0h = 0xbc00, -0.0h = 0x8000, max finite half = 0x7bff, min subnormal = 0x0001
    for expected in [0xbc00u32, 0x8000, 0x7bff, 0x0001] {
        assert!(
            half_constants.contains(&expected),
            "expected half constant {expected:#06x} in {half_constants:#x?}"
        );
    }
    for &bits in &half_constants {
        assert_eq!(
            bits & 0xffff_0000,
            0,
            "half constant upper 16 bits must be 0"
        );
    }
}

#[test]
fn sample_compare_and_half_texture_validate_with_spirv_val() {
    let source = "#include <metal_stdlib>\n\
        using namespace metal;\n\
        fragment half4 shade(float4 pos [[position]],\n\
            texture2d<half> color_tex [[texture(0)]],\n\
            depth2d<float> depth_tex [[texture(1)]],\n\
            sampler s [[sampler(0)]]) {\n\
            half4 c = color_tex.sample(s, pos.xy);\n\
            half shadow = half(depth_tex.sample_compare(s, pos.xy, 0.5f, level(0.0f)));\n\
            return c * shadow;\n\
        }\0";
    let target = borealis_target();
    let library = translate_msl(source, &target).unwrap();
    let entry = &library.entries[0];
    validate_spirv(&entry.words, &target);

    let spv = rspirv::dr::load_words(&entry.words).unwrap();
    assert_eq!(
        body_instructions(&spv, Op::ImageSampleDrefExplicitLod).len(),
        1
    );
    assert_eq!(body_instructions(&spv, Op::FMul).len(), 1);
    assert_eq!(
        scalar_width(
            &spv,
            body_instructions(&spv, Op::FMul)[0].result_type.unwrap()
        ),
        Some(16)
    );
}

#[test]
fn ir_float_dot_verifies_matching_scalar_and_rejects_mismatched_width() {
    let half4 = Type::Vector {
        element: Box::new(Type::Float { bits: 16 }),
        lanes: 4,
    };
    let make_module = |result_ty: Type| Module {
        static_initializers: Vec::new(),
        globals: Vec::new(),
        functions: vec![Function {
            name: "dot_f16".to_owned(),
            parameters: vec![Parameter {
                value: ValueId(0),
                ty: Type::Pointer {
                    space: AddressSpace::Constant,
                    pointee: Box::new(half4.clone()),
                },
                name: "in".to_owned(),
            }],
            result: result_ty.clone(),
            values: vec![
                Type::Pointer {
                    space: AddressSpace::Constant,
                    pointee: Box::new(half4.clone()),
                },
                half4.clone(),
                result_ty,
            ],
            blocks: vec![Block {
                id: BlockId(0),
                name: "entry".to_owned(),
                instructions: vec![
                    Instruction {
                        result: Some(ValueId(1)),
                        kind: InstructionKind::Load {
                            pointer: Operand::Value(ValueId(0)),
                        },
                    },
                    Instruction {
                        result: Some(ValueId(2)),
                        kind: InstructionKind::FloatDot {
                            lhs: Operand::Value(ValueId(1)),
                            rhs: Operand::Value(ValueId(1)),
                        },
                    },
                ],
                terminator: metal_translate::ir::Terminator::Return(Some(Operand::Value(ValueId(
                    2,
                )))),
            }],
        }],
        entries: vec![EntryPoint {
            function: 0,
            stage: Stage::Fragment,
            resources: vec![Resource {
                argument: 0,
                kind: ResourceKind::Buffer,
                index: 0,
                count: 1,
                access: metal_translate::ir::Access::Read,
                ty: Type::Pointer {
                    space: AddressSpace::Constant,
                    pointee: Box::new(half4.clone()),
                },
                name: None,
                inline_sampler: None,
                argument_offset: None,
            }],
            inputs: Vec::new(),
            outputs: vec![StageOutput {
                field: None,
                binding: StageBinding::RenderTarget { index: 0 },
                name: None,
                invariant: false,
            }],
            early_fragment_tests: false,
        }],
    };

    // Valid f16 dot -> f16 result.
    let valid = make_module(Type::Float { bits: 16 });
    valid.verify().unwrap();
    let target = borealis_target();
    let library = emit_spirv(&valid, &target).unwrap();
    validate_spirv(&library.entries[0].words, &target);

    // Invalid f16 dot -> f32 result must be rejected by verifier.
    let invalid = make_module(Type::Float { bits: 32 });
    assert!(invalid.verify().is_err());
}
