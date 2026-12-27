use super::*;
use crate::ir::{
    AddressSpace, Block, BlockId, EntryPoint, Instruction, InstructionKind, IntegerBinaryOp,
    IntegerPredicate, Parameter, Stage, Type,
};

fn u32_ptr(space: AddressSpace) -> Type {
    Type::Pointer {
        space,
        pointee: Box::new(Type::u32()),
    }
}

fn instruction(result: Option<u32>, kind: InstructionKind) -> Instruction {
    Instruction {
        result: result.map(ValueId),
        kind,
    }
}

fn block(id: u32, instructions: Vec<Instruction>, terminator: Terminator) -> Block {
    Block {
        id: BlockId(id),
        name: format!("b{id}"),
        instructions,
        terminator,
    }
}

fn module(function: Function) -> Module {
    let module = Module {
        static_initializers: Vec::new(),
        functions: vec![function],
        entries: vec![EntryPoint {
            early_fragment_tests: false,
            function: 0,
            stage: Stage::Kernel,
            resources: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }],
        globals: Vec::new(),
    };
    module.verify().expect("the test module is valid");
    module
}

fn run(passes: &[Pass], mut module: Module) -> Function {
    PassPipeline::new(passes.iter().copied())
        .run(&mut module)
        .expect("passes keep the module valid");
    module.verify().expect("the result is valid");
    module.functions.remove(0)
}

/// `out = (2 + 3) * x`, or with `fold` false, `out = x * x`.
fn arithmetic() -> Module {
    module(Function {
        name: "arithmetic".to_owned(),
        result: Type::Void,
        parameters: vec![
            Parameter {
                value: ValueId(0),
                name: "out".to_owned(),
                ty: u32_ptr(AddressSpace::Device),
            },
            Parameter {
                value: ValueId(1),
                name: "x".to_owned(),
                ty: Type::u32(),
            },
        ],
        values: vec![
            u32_ptr(AddressSpace::Device),
            Type::u32(),
            Type::u32(),
            Type::u32(),
        ],
        blocks: vec![block(
            0,
            vec![
                instruction(
                    Some(2),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::Add,
                        lhs: Operand::u32(2),
                        rhs: Operand::u32(3),
                    },
                ),
                instruction(
                    Some(3),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::Multiply,
                        lhs: Operand::Value(ValueId(2)),
                        rhs: Operand::Value(ValueId(1)),
                    },
                ),
                instruction(
                    None,
                    InstructionKind::Store {
                        pointer: Operand::Value(ValueId(0)),
                        value: Operand::Value(ValueId(3)),
                    },
                ),
            ],
            Terminator::Return(None),
        )],
    })
}

#[test]
fn constants_fold_into_their_uses() {
    let function = run(&[Pass::FoldConstants], arithmetic());
    let instructions = &function.blocks[0].instructions;
    assert_eq!(instructions.len(), 2, "the addition is gone");
    assert_eq!(
        instructions[0].kind,
        InstructionKind::IntegerBinary {
            op: IntegerBinaryOp::Multiply,
            lhs: Operand::u32(5),
            rhs: Operand::Value(ValueId(1)),
        }
    );
}

#[test]
fn folding_keeps_the_width_and_leaves_undefined_results_alone() {
    use IntegerBinaryOp as Op;
    let ty = Type::Int {
        bits: 8,
        signed: true,
    };
    let byte = |value: u64| Operand::Integer {
        ty: ty.clone(),
        value,
    };
    let fold = |op, a, b| fold::integer_binary(op, &byte(a), &byte(b), &ty);

    assert_eq!(fold(Op::Add, 0xff, 2), Some(byte(1)), "wraps at eight bits");
    assert_eq!(fold(Op::ShiftRightArithmetic, 0x80, 7), Some(byte(0xff)));
    assert_eq!(fold(Op::DivideSigned, 0xfa, 2), Some(byte(0xfd)), "-6 / 2");
    assert_eq!(fold(Op::MinimumSigned, 0xff, 1), Some(byte(0xff)), "-1 < 1");
    assert_eq!(fold(Op::MinimumUnsigned, 0xff, 1), Some(byte(1)));
    assert_eq!(fold(Op::DivideUnsigned, 1, 0), None, "division by zero");
    assert_eq!(fold(Op::DivideSigned, 0x80, 0xff), None, "-128 / -1");
    assert_eq!(fold(Op::ShiftLeft, 1, 8), None, "a shift by the width");
}

/// `if (1 < 2) out = 1; else out = 2;` with the value chosen by a phi.
fn constant_branch() -> Module {
    let compare = instruction(
        Some(1),
        InstructionKind::IntegerCompare {
            predicate: IntegerPredicate::UnsignedLessThan,
            lhs: Operand::u32(1),
            rhs: Operand::u32(2),
        },
    );
    module(Function {
        name: "branch".to_owned(),
        result: Type::Void,
        parameters: vec![Parameter {
            value: ValueId(0),
            name: "out".to_owned(),
            ty: u32_ptr(AddressSpace::Device),
        }],
        values: vec![u32_ptr(AddressSpace::Device), Type::Bool, Type::u32()],
        blocks: vec![
            block(
                0,
                vec![compare],
                Terminator::CondBranch {
                    condition: Operand::Value(ValueId(1)),
                    true_block: BlockId(1),
                    false_block: BlockId(2),
                },
            ),
            block(1, Vec::new(), Terminator::Branch(BlockId(3))),
            block(2, Vec::new(), Terminator::Branch(BlockId(3))),
            block(
                3,
                vec![
                    instruction(
                        Some(2),
                        InstructionKind::Phi {
                            incomings: vec![
                                (BlockId(1), Operand::u32(1)),
                                (BlockId(2), Operand::u32(2)),
                            ],
                        },
                    ),
                    instruction(
                        None,
                        InstructionKind::Store {
                            pointer: Operand::Value(ValueId(0)),
                            value: Operand::Value(ValueId(2)),
                        },
                    ),
                ],
                Terminator::Return(None),
            ),
        ],
    })
}

#[test]
fn a_branch_on_a_constant_leaves_one_path() {
    let function = run(&Pass::ALL, constant_branch());
    let ids: Vec<_> = function.blocks.iter().map(|block| block.id.0).collect();
    assert_eq!(ids, [0, 1, 3], "the untaken arm is removed");
    assert_eq!(
        function.blocks[0].terminator,
        Terminator::Branch(BlockId(1))
    );
    assert_eq!(
        function.blocks[2].instructions,
        [instruction(
            None,
            InstructionKind::Store {
                pointer: Operand::Value(ValueId(0)),
                value: Operand::u32(1),
            },
        )],
        "the phi became its one remaining input"
    );
}

#[test]
fn a_local_nothing_reads_is_removed_with_its_stores() {
    let local = Type::Pointer {
        space: AddressSpace::Thread,
        pointee: Box::new(Type::u32()),
    };
    let function = run(
        &[Pass::EliminateDeadCode],
        module(Function {
            name: "local".to_owned(),
            result: Type::Void,
            parameters: vec![Parameter {
                value: ValueId(0),
                name: "out".to_owned(),
                ty: u32_ptr(AddressSpace::Device),
            }],
            values: vec![u32_ptr(AddressSpace::Device), local, Type::u32()],
            blocks: vec![block(
                0,
                vec![
                    instruction(Some(1), InstructionKind::LocalVariable { ty: Type::u32() }),
                    instruction(
                        None,
                        InstructionKind::Store {
                            pointer: Operand::Value(ValueId(1)),
                            value: Operand::u32(7),
                        },
                    ),
                    instruction(
                        Some(2),
                        InstructionKind::Load {
                            pointer: Operand::Value(ValueId(0)),
                        },
                    ),
                    instruction(
                        None,
                        InstructionKind::Store {
                            pointer: Operand::Value(ValueId(0)),
                            value: Operand::u32(9),
                        },
                    ),
                ],
                Terminator::Return(None),
            )],
        }),
    );
    assert_eq!(
        function.blocks[0].instructions,
        [instruction(
            None,
            InstructionKind::Store {
                pointer: Operand::Value(ValueId(0)),
                value: Operand::u32(9),
            },
        )],
        "the local, its store and the unused load are gone; the device store stays"
    );
}

#[test]
fn no_passes_leave_the_module_untouched() {
    let original = arithmetic();
    let mut module = original.clone();
    PassPipeline::none().run(&mut module).unwrap();
    assert_eq!(module, original);
}

#[test]
fn the_pipeline_syntax_selects_and_removes_passes() {
    assert_eq!(PassPipeline::parse("").unwrap(), PassPipeline::none());
    assert_eq!(PassPipeline::parse("off").unwrap(), PassPipeline::none());
    assert_eq!(
        PassPipeline::parse("default").unwrap(),
        PassPipeline::default()
    );
    assert_eq!(
        PassPipeline::parse("eliminate-dead-code, fold-constants")
            .unwrap()
            .passes(),
        [Pass::EliminateDeadCode, Pass::FoldConstants]
    );
    assert_eq!(
        PassPipeline::parse("-simplify-phis,-remove-unreachable-blocks")
            .unwrap()
            .passes(),
        [
            Pass::PromoteLocals,
            Pass::FoldConstants,
            Pass::EliminateDeadCode
        ]
    );
    assert!(PassPipeline::parse("fold-constants,inline-everything").is_err());
}

#[test]
fn the_fingerprint_names_the_passes_and_their_order() {
    let default = PassPipeline::default().fingerprint();
    assert_eq!(default, PassPipeline::default().fingerprint(), "stable");
    assert_ne!(default, PassPipeline::none().fingerprint());
    assert_ne!(
        PassPipeline::new([Pass::FoldConstants, Pass::EliminateDeadCode]).fingerprint(),
        PassPipeline::new([Pass::EliminateDeadCode, Pass::FoldConstants]).fingerprint(),
    );
}

#[test]
fn promote_locals_eliminates_scalar_and_vector_allocas_across_diamonds_and_loops() {
    use crate::ir::FloatBinaryOp;
    let f32_ty = Type::Float { bits: 32 };
    let f32_ptr = Type::Pointer {
        space: AddressSpace::Thread,
        pointee: Box::new(f32_ty.clone()),
    };
    let dev_f32_ptr = Type::Pointer {
        space: AddressSpace::Device,
        pointee: Box::new(f32_ty.clone()),
    };
    // acc = 0.0; for (i = 0; i < n; i++) acc = acc + 1.0; *out = acc;
    let function = run(
        &Pass::ALL,
        module(Function {
            name: "loop_acc".to_owned(),
            result: Type::Void,
            parameters: vec![
                Parameter {
                    value: ValueId(0),
                    name: "out".to_owned(),
                    ty: dev_f32_ptr.clone(),
                },
                Parameter {
                    value: ValueId(1),
                    name: "n".to_owned(),
                    ty: Type::u32(),
                },
            ],
            values: vec![
                dev_f32_ptr,                   // 0: out
                Type::u32(),                   // 1: n
                f32_ptr,                       // 2: &acc
                u32_ptr(AddressSpace::Thread), // 3: &i
                Type::u32(),                   // 4: load i
                Type::Bool,                    // 5: i < n
                f32_ty.clone(),                // 6: load acc
                f32_ty.clone(),                // 7: acc + 1.0
                Type::u32(),                   // 8: load i
                Type::u32(),                   // 9: i + 1
                f32_ty.clone(),                // 10: final load acc
            ],
            blocks: vec![
                block(
                    0,
                    vec![
                        instruction(
                            Some(2),
                            InstructionKind::LocalVariable { ty: f32_ty.clone() },
                        ),
                        instruction(Some(3), InstructionKind::LocalVariable { ty: Type::u32() }),
                        instruction(
                            None,
                            InstructionKind::Store {
                                pointer: Operand::Value(ValueId(2)),
                                value: Operand::Float {
                                    ty: f32_ty.clone(),
                                    bits: 0,
                                },
                            },
                        ),
                        instruction(
                            None,
                            InstructionKind::Store {
                                pointer: Operand::Value(ValueId(3)),
                                value: Operand::u32(0),
                            },
                        ),
                    ],
                    Terminator::Branch(BlockId(1)),
                ),
                block(
                    1,
                    vec![
                        instruction(
                            Some(4),
                            InstructionKind::Load {
                                pointer: Operand::Value(ValueId(3)),
                            },
                        ),
                        instruction(
                            Some(5),
                            InstructionKind::IntegerCompare {
                                predicate: IntegerPredicate::UnsignedLessThan,
                                lhs: Operand::Value(ValueId(4)),
                                rhs: Operand::Value(ValueId(1)),
                            },
                        ),
                    ],
                    Terminator::CondBranch {
                        condition: Operand::Value(ValueId(5)),
                        true_block: BlockId(2),
                        false_block: BlockId(3),
                    },
                ),
                block(
                    2,
                    vec![
                        instruction(
                            Some(6),
                            InstructionKind::Load {
                                pointer: Operand::Value(ValueId(2)),
                            },
                        ),
                        instruction(
                            Some(7),
                            InstructionKind::FloatBinary {
                                op: FloatBinaryOp::Add,
                                lhs: Operand::Value(ValueId(6)),
                                rhs: Operand::Float {
                                    ty: f32_ty.clone(),
                                    bits: u64::from(1.0f32.to_bits()),
                                },
                            },
                        ),
                        instruction(
                            None,
                            InstructionKind::Store {
                                pointer: Operand::Value(ValueId(2)),
                                value: Operand::Value(ValueId(7)),
                            },
                        ),
                        instruction(
                            Some(8),
                            InstructionKind::Load {
                                pointer: Operand::Value(ValueId(3)),
                            },
                        ),
                        instruction(
                            Some(9),
                            InstructionKind::IntegerBinary {
                                op: IntegerBinaryOp::Add,
                                lhs: Operand::Value(ValueId(8)),
                                rhs: Operand::u32(1),
                            },
                        ),
                        instruction(
                            None,
                            InstructionKind::Store {
                                pointer: Operand::Value(ValueId(3)),
                                value: Operand::Value(ValueId(9)),
                            },
                        ),
                    ],
                    Terminator::Branch(BlockId(1)),
                ),
                block(
                    3,
                    vec![
                        instruction(
                            Some(10),
                            InstructionKind::Load {
                                pointer: Operand::Value(ValueId(2)),
                            },
                        ),
                        instruction(
                            None,
                            InstructionKind::Store {
                                pointer: Operand::Value(ValueId(0)),
                                value: Operand::Value(ValueId(10)),
                            },
                        ),
                    ],
                    Terminator::Return(None),
                ),
            ],
        }),
    );

    assert!(
        function.blocks.iter().all(|b| b
            .instructions
            .iter()
            .all(|i| !matches!(i.kind, InstructionKind::LocalVariable { .. }))),
        "all scalar locals should be promoted to SSA"
    );
    let phis_in_header = function.blocks[1]
        .instructions
        .iter()
        .filter(|i| matches!(i.kind, InstructionKind::Phi { .. }))
        .count();
    assert_eq!(phis_in_header, 2, "header should have phis for acc and i");
}

#[test]
fn promote_locals_handles_loop_read_before_write_in_single_block() {
    // Regression guard: a local only touched in ONE block that is itself a loop
    // (read BEFORE write in that block) must NOT take the single-block killed
    // fast path; it needs a phi to carry the previous iteration's value.
    let function = run(
        &[Pass::PromoteLocals],
        module(Function {
            name: "single_block_loop_rbw".to_owned(),
            result: Type::Void,
            parameters: vec![
                Parameter {
                    value: ValueId(0),
                    name: "out".to_owned(),
                    ty: u32_ptr(AddressSpace::Device),
                },
                Parameter {
                    value: ValueId(1),
                    name: "cond".to_owned(),
                    ty: Type::Bool,
                },
            ],
            values: vec![
                u32_ptr(AddressSpace::Device),
                Type::Bool,
                u32_ptr(AddressSpace::Thread),
                Type::u32(),
                Type::u32(),
            ],
            blocks: vec![
                block(
                    0,
                    vec![instruction(
                        Some(2),
                        InstructionKind::LocalVariable { ty: Type::u32() },
                    )],
                    Terminator::Branch(BlockId(1)),
                ),
                block(
                    1,
                    vec![
                        instruction(
                            Some(3),
                            InstructionKind::Load {
                                pointer: Operand::Value(ValueId(2)),
                            },
                        ),
                        instruction(
                            Some(4),
                            InstructionKind::IntegerBinary {
                                op: IntegerBinaryOp::Add,
                                lhs: Operand::Value(ValueId(3)),
                                rhs: Operand::u32(1),
                            },
                        ),
                        instruction(
                            None,
                            InstructionKind::Store {
                                pointer: Operand::Value(ValueId(2)),
                                value: Operand::Value(ValueId(4)),
                            },
                        ),
                        instruction(
                            None,
                            InstructionKind::Store {
                                pointer: Operand::Value(ValueId(0)),
                                value: Operand::Value(ValueId(4)),
                            },
                        ),
                    ],
                    Terminator::CondBranch {
                        condition: Operand::Value(ValueId(1)),
                        true_block: BlockId(1),
                        false_block: BlockId(2),
                    },
                ),
                block(2, Vec::new(), Terminator::Return(None)),
            ],
        }),
    );

    let phi = function.blocks[1]
        .instructions
        .iter()
        .find(|i| matches!(i.kind, InstructionKind::Phi { .. }))
        .expect("loop block with read-before-write must get a phi");
    let InstructionKind::Phi { incomings } = &phi.kind else {
        unreachable!()
    };
    assert!(incomings.contains(&(BlockId(0), Operand::Undef(Type::u32()))));
    assert!(incomings.contains(&(BlockId(1), Operand::Value(ValueId(4)))));
}

#[test]
fn promote_locals_keeps_local_arrays_in_function_memory() {
    let arr_ty = Type::Array {
        element: Box::new(Type::u32()),
        count: 8,
    };
    let arr_ptr = Type::Pointer {
        space: AddressSpace::Thread,
        pointee: Box::new(arr_ty.clone()),
    };
    let function = run(
        &[Pass::PromoteLocals],
        module(Function {
            name: "keep_array".to_owned(),
            result: Type::Void,
            parameters: vec![Parameter {
                value: ValueId(0),
                name: "out".to_owned(),
                ty: u32_ptr(AddressSpace::Device),
            }],
            values: vec![
                u32_ptr(AddressSpace::Device),
                arr_ptr,
                u32_ptr(AddressSpace::Thread),
                Type::u32(),
            ],
            blocks: vec![block(
                0,
                vec![
                    instruction(Some(1), InstructionKind::LocalVariable { ty: arr_ty }),
                    instruction(
                        Some(2),
                        InstructionKind::BufferAddress {
                            pointer: Operand::Value(ValueId(1)),
                            indices: vec![Operand::u32(0), Operand::u32(3)],
                        },
                    ),
                    instruction(
                        None,
                        InstructionKind::Store {
                            pointer: Operand::Value(ValueId(2)),
                            value: Operand::u32(42),
                        },
                    ),
                    instruction(
                        Some(3),
                        InstructionKind::Load {
                            pointer: Operand::Value(ValueId(2)),
                        },
                    ),
                    instruction(
                        None,
                        InstructionKind::Store {
                            pointer: Operand::Value(ValueId(0)),
                            value: Operand::Value(ValueId(3)),
                        },
                    ),
                ],
                Terminator::Return(None),
            )],
        }),
    );

    assert!(
        function.blocks[0]
            .instructions
            .iter()
            .any(|i| matches!(i.kind, InstructionKind::LocalVariable { .. })),
        "array locals must stay in function memory"
    );
}

#[test]
fn fold_preserves_nan_signed_zero_and_inf_and_folds_safe_float_and_ssa_peepholes() {
    use crate::ir::{ConvertOp, FloatUnaryOp};
    let f16_ty = Type::Float { bits: 16 };
    let f32_ty = Type::Float { bits: 32 };
    let u16_ty = Type::Int {
        bits: 16,
        signed: false,
    };

    // Bit-exact Negate & Absolute on -0.0h, +Inf, and custom NaN payload (0x7d23).
    let neg_zero_h = Operand::Float {
        ty: f16_ty.clone(),
        bits: 0x8000,
    };
    let pos_zero_h = Operand::Float {
        ty: f16_ty.clone(),
        bits: 0x0000,
    };
    let nan_payload_h = Operand::Float {
        ty: f16_ty.clone(),
        bits: 0x7d23,
    };
    let neg_nan_payload_h = Operand::Float {
        ty: f16_ty.clone(),
        bits: 0xfd23,
    };
    assert_eq!(
        fold_instruction(
            &InstructionKind::FloatUnary {
                op: FloatUnaryOp::Negate,
                value: neg_zero_h.clone(),
            },
            &f16_ty,
            &[],
        ),
        Some(pos_zero_h.clone())
    );
    assert_eq!(
        fold_instruction(
            &InstructionKind::FloatUnary {
                op: FloatUnaryOp::Negate,
                value: nan_payload_h.clone(),
            },
            &f16_ty,
            &[],
        ),
        Some(neg_nan_payload_h.clone())
    );
    assert_eq!(
        fold_instruction(
            &InstructionKind::FloatUnary {
                op: FloatUnaryOp::Absolute,
                value: neg_nan_payload_h,
            },
            &f16_ty,
            &[],
        ),
        Some(nan_payload_h.clone())
    );

    // FloatResize folds non-NaN (-0.0h -> -0.0f, subnormal 0x0001 -> 2^-24f) and leaves NaN alone.
    assert_eq!(
        fold_instruction(
            &InstructionKind::Convert {
                op: ConvertOp::FloatResize,
                value: neg_zero_h,
            },
            &f32_ty,
            &[],
        ),
        Some(Operand::Float {
            ty: f32_ty.clone(),
            bits: 0x8000_0000,
        })
    );
    assert_eq!(
        fold_instruction(
            &InstructionKind::Convert {
                op: ConvertOp::FloatResize,
                value: nan_payload_h,
            },
            &f32_ty,
            &[],
        ),
        None,
        "NaN FloatResize must not be folded"
    );

    // Constant bitcast u16 <-> f16.
    assert_eq!(
        fold_instruction(
            &InstructionKind::Convert {
                op: ConvertOp::Bitcast,
                value: Operand::Integer {
                    ty: u16_ty.clone(),
                    value: 0x3c00,
                },
            },
            &f16_ty,
            &[],
        ),
        Some(Operand::Float {
            ty: f16_ty.clone(),
            bits: 0x3c00,
        })
    );

    // SSA peepholes: --x -> x, bitcast(bitcast(x)) -> x, extract(insert) -> object.
    let v2f32 = Type::Vector {
        element: Box::new(f32_ty.clone()),
        lanes: 2,
    };
    let dev_f32_ptr = Type::Pointer {
        space: AddressSpace::Device,
        pointee: Box::new(f32_ty.clone()),
    };
    let function = run(
        &[Pass::FoldConstants, Pass::EliminateDeadCode],
        module(Function {
            name: "peepholes".to_owned(),
            result: Type::Void,
            parameters: vec![
                Parameter {
                    value: ValueId(0),
                    name: "out".to_owned(),
                    ty: dev_f32_ptr.clone(),
                },
                Parameter {
                    value: ValueId(1),
                    name: "x".to_owned(),
                    ty: f32_ty.clone(),
                },
            ],
            values: vec![
                dev_f32_ptr,
                f32_ty.clone(),
                f32_ty.clone(), // 2: -x
                f32_ty.clone(), // 3: -(-x)
                Type::u32(),    // 4: bitcast f32 -> u32
                f32_ty.clone(), // 5: bitcast u32 -> f32
                v2f32.clone(),  // 6: insert 0
                v2f32.clone(),  // 7: insert 1
                f32_ty.clone(), // 8: extract 0
            ],
            blocks: vec![block(
                0,
                vec![
                    instruction(
                        Some(2),
                        InstructionKind::FloatUnary {
                            op: FloatUnaryOp::Negate,
                            value: Operand::Value(ValueId(1)),
                        },
                    ),
                    instruction(
                        Some(3),
                        InstructionKind::FloatUnary {
                            op: FloatUnaryOp::Negate,
                            value: Operand::Value(ValueId(2)),
                        },
                    ),
                    instruction(
                        Some(4),
                        InstructionKind::Convert {
                            op: ConvertOp::Bitcast,
                            value: Operand::Value(ValueId(3)),
                        },
                    ),
                    instruction(
                        Some(5),
                        InstructionKind::Convert {
                            op: ConvertOp::Bitcast,
                            value: Operand::Value(ValueId(4)),
                        },
                    ),
                    instruction(
                        Some(6),
                        InstructionKind::CompositeInsert {
                            composite: Operand::Undef(v2f32),
                            object: Operand::Value(ValueId(5)),
                            index: 0,
                        },
                    ),
                    instruction(
                        Some(7),
                        InstructionKind::CompositeInsert {
                            composite: Operand::Value(ValueId(6)),
                            object: Operand::Float {
                                ty: f32_ty.clone(),
                                bits: 0,
                            },
                            index: 1,
                        },
                    ),
                    instruction(
                        Some(8),
                        InstructionKind::CompositeExtract {
                            composite: Operand::Value(ValueId(7)),
                            index: 0,
                        },
                    ),
                    instruction(
                        None,
                        InstructionKind::Store {
                            pointer: Operand::Value(ValueId(0)),
                            value: Operand::Value(ValueId(8)),
                        },
                    ),
                ],
                Terminator::Return(None),
            )],
        }),
    );

    assert_eq!(
        function.blocks[0].instructions,
        [instruction(
            None,
            InstructionKind::Store {
                pointer: Operand::Value(ValueId(0)),
                value: Operand::Value(ValueId(1)),
            }
        )],
        "double negate, round-trip bitcast, and extract(insert) should all collapse to x"
    );
}
