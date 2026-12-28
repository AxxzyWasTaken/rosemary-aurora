//! Lower a decoded LLVM 22 [`PsbModule`] (produced by Clang C++17 from
//! prepared graphics MSL) into the common [`crate::ir::Module`].

use std::collections::{HashMap, HashSet};

use super::intrinsics::lower_call;
use super::{GraphicsEntryDesc, WrapperParamDesc};
use crate::ir::{
    self, Access, AddressSpace, Block, BlockId, ConvertOp, EntryPoint, FloatBinaryOp,
    FloatPredicate, FloatUnaryOp, Function, FunctionConstantSlot, GlobalVariable, InlineSampler,
    Instruction, InstructionKind, IntegerBinaryOp, IntegerPredicate, Module, Operand, Parameter,
    Resource, ResourceKind, StageInput, StageOutput, StructField, StructType,
    Terminator, TextureType, Type, ValueId,
};
use crate::llvm_psb::ir::{
    BasicBlock, BinOp, BlockId as PBlockId, Callee, CastOp, Constant, FCmpPred, FuncId, GlobalId,
    ICmpPred, Inst, InstKind, LlvmType, Operand as POperand, PsbFunction, PsbModule,
    Terminator as PTerminator, TypeId, UnOp, ValueId as PValueId,
};
use crate::{Diagnostic, Phase, TranslateError};

pub(super) fn lower_err(msg: impl Into<String>) -> TranslateError {
    TranslateError::one(Diagnostic::new(Phase::AirSemantics, msg))
}

#[derive(Clone, Debug)]
pub(super) enum GlobalInfo {
    FunctionConstant {
        ir_global_idx: u32,
        ir_ty: Type,
    },
    ByteTable {
        ir_global_idx: u32,
        word_count: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum PtrBase {
    Buffer {
        param_val: ValueId,
        space: AddressSpace,
    },
    GlobalBytes {
        global_idx: u32,
        word_count: u32,
    },
    FunctionConstant {
        global_idx: u32,
        ty: Type,
    },
    AllocaBytes {
        local_val: ValueId,
        word_count: u32,
    },
    Null,
}

#[derive(Clone, Debug)]
pub(super) enum ByteOff {
    Const(i64),
    Dyn(Operand),
}

#[derive(Clone, Debug)]
pub(super) struct PtrLoc {
    pub base: PtrBase,
    pub offset: ByteOff,
}

#[derive(Clone, Debug)]
pub(super) enum LoweredVal {
    Scalar(Operand),
    Ptr(PtrLoc),
    TexHandle {
        param_val: ValueId,
        tex_type: TextureType,
    },
    SampHandle(ValueId),
}

/// Lower all described graphics entry points in `psb` into an [`ir::Module`].
pub(super) fn lower_psb_graphics_to_ir(
    psb: &PsbModule,
    entries: &[GraphicsEntryDesc],
) -> Result<Module, TranslateError> {
    let mut ir_globals = Vec::new();
    let mut global_map: HashMap<GlobalId, GlobalInfo> = HashMap::new();

    // 1. Register function constants first.
    let fc_by_global: HashMap<GlobalId, _> = psb
        .function_constants
        .iter()
        .map(|fc| (fc.global, fc))
        .collect();

    for g in &psb.globals {
        if let Some(fc) = fc_by_global.get(&g.id) {
            let ir_ty = llvm_ty_to_ir(psb, fc.value_ty)?;
            let idx = ir_globals.len() as u32;
            ir_globals.push(GlobalVariable {
                name: fc.name.clone(),
                space: AddressSpace::Constant,
                ty: ir_ty.clone(),
                initializer: None,
                function_constant: Some(FunctionConstantSlot {
                    index: fc.index,
                    name: fc.name.clone(),
                    encoding: fc.encoding.clone(),
                }),
            });
            global_map.insert(
                g.id,
                GlobalInfo::FunctionConstant {
                    ir_global_idx: idx,
                    ir_ty,
                },
            );
        } else if let Some(init) = &g.initializer {
            // Skip LLVM metadata/annotation arrays (`llvm.global.annotations`, `.str`, etc.
            // that are never loaded at runtime; if loaded, byte table handles them).
            if g.name == "llvm.global.annotations" || g.name == "llvm.compiler.used" || g.name == "llvm.used" {
                continue;
            }
            let bytes = serialize_constant_bytes(psb, init);
            let word_count = (bytes.len().div_ceil(4)).max(1) as u32;
            let mut elems = Vec::with_capacity(word_count as usize);
            for w in 0..word_count as usize {
                let mut buf = [0u8; 4];
                for b in 0..4 {
                    if let Some(&byte) = bytes.get(w * 4 + b) {
                        buf[b] = byte;
                    }
                }
                elems.push(Operand::u32(u32::from_le_bytes(buf)));
            }
            let arr_ty = Type::Array {
                element: Box::new(Type::u32()),
                count: word_count,
            };
            let idx = ir_globals.len() as u32;
            ir_globals.push(GlobalVariable {
                name: g.name.clone(),
                space: AddressSpace::Constant,
                ty: arr_ty.clone(),
                initializer: Some(Operand::Composite {
                    ty: arr_ty,
                    elements: elems,
                }),
                function_constant: None,
            });
            global_map.insert(
                g.id,
                GlobalInfo::ByteTable {
                    ir_global_idx: idx,
                    word_count,
                },
            );
        }
    }

    let mut ir_functions = Vec::with_capacity(entries.len());
    let mut ir_entries = Vec::with_capacity(entries.len());

    for desc in entries {
        let fid = psb.find_function(&desc.name).ok_or_else(|| {
            lower_err(format!(
                "compiled LLVM bitcode is missing graphics entry `{}`",
                desc.name
            ))
        })?;
        let mut pfunc = psb.func(fid).clone();
        if pfunc.is_declaration || pfunc.blocks.is_empty() {
            return Err(lower_err(format!(
                "graphics entry `{}` has no function body in bitcode",
                desc.name
            )));
        }
        // Inline any remaining internal helper calls and desugar `switch` terminators.
        inline_internal_calls(psb, &mut pfunc)?;
        desugar_switches(&mut pfunc);

        let (ir_func, ir_entry) =
            lower_entry_function(psb, &pfunc, desc, &global_map, ir_functions.len())?;
        ir_functions.push(ir_func);
        ir_entries.push(ir_entry);
    }

    Ok(Module {
        functions: ir_functions,
        entries: ir_entries,
        globals: ir_globals,
        static_initializers: Vec::new(),
    })
}

/// Convert an LLVM type to an [`ir::Type`].
/// `i1` -> `Bool`, `i8` -> `u32` (avoids needing `Capability::Int8`), `i16` -> `u16`,
/// `i32` -> `u32`, `i64` -> `u64` (only emitted if genuinely used outside GEP indices).
pub(super) fn llvm_ty_to_ir(psb: &PsbModule, ty: TypeId) -> Result<Type, TranslateError> {
    Ok(match psb.ty(ty) {
        LlvmType::Void => Type::Void,
        LlvmType::Half => Type::Float { bits: 16 },
        LlvmType::Float | LlvmType::Double => Type::Float { bits: 32 },
        LlvmType::Integer(1) => Type::Bool,
        LlvmType::Integer(8) | LlvmType::Integer(32) => Type::u32(),
        LlvmType::Integer(16) => Type::Int {
            bits: 16,
            signed: false,
        },
        LlvmType::Integer(64) => Type::Int {
            bits: 64,
            signed: false,
        },
        LlvmType::Integer(bits) => {
            if *bits <= 32 {
                Type::u32()
            } else {
                Type::Int {
                    bits: 64,
                    signed: false,
                }
            }
        }
        LlvmType::Vector { elem, lanes } => {
            let el = llvm_ty_to_ir(psb, *elem)?;
            if *lanes == 1 {
                el
            } else {
                Type::Vector {
                    element: Box::new(el),
                    lanes: *lanes as u8,
                }
            }
        }
        LlvmType::Array { elem, count } => Type::Array {
            element: Box::new(llvm_ty_to_ir(psb, *elem)?),
            count: *count as u32,
        },
        LlvmType::Struct { fields, packed, .. } => {
            let mut offset = 0u64;
            let mut max_align = 1u64;
            let mut ir_fields = Vec::with_capacity(fields.len());
            for &f in fields {
                let (fs, fa) = psb.type_size_align(f);
                let align = if *packed { 1 } else { fa };
                max_align = max_align.max(align);
                offset = align_up(offset, align);
                ir_fields.push(StructField {
                    name: None,
                    ty: llvm_ty_to_ir(psb, f)?,
                    offset: offset as u32,
                });
                offset += fs;
            }
            let size = align_up(offset, max_align) as u32;
            Type::Struct(StructType {
                fields: ir_fields,
                size,
                alignment: max_align as u32,
                packed: *packed,
            })
        }
        other => {
            return Err(lower_err(format!(
                "unsupported LLVM value type in graphics shader: {other:?}"
            )));
        }
    })
}

fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

pub(super) fn struct_field_offset(psb: &PsbModule, fields: &[TypeId], packed: bool, idx: usize) -> u64 {
    let mut off = 0u64;
    for &f in fields.iter().take(idx) {
        let (fs, fa) = psb.type_size_align(f);
        let align = if packed { 1 } else { fa };
        off = align_up(off, align) + fs;
    }
    if let Some(&target) = fields.get(idx) {
        let (_, fa) = psb.type_size_align(target);
        let align = if packed { 1 } else { fa };
        off = align_up(off, align);
    }
    off
}

/// Serialize a decoded LLVM [`Constant`] into little-endian bytes matching
/// `spir64-unknown-unknown` layout.
fn serialize_constant_bytes(psb: &PsbModule, c: &Constant) -> Vec<u8> {
    let (size, _) = psb.type_size_align(c.ty());
    let mut out = vec![0u8; size as usize];
    write_constant_bytes(psb, c, &mut out, 0);
    out
}

fn write_constant_bytes(psb: &PsbModule, c: &Constant, out: &mut [u8], base: usize) {
    match c {
        Constant::Null(_) | Constant::Undef(_) | Constant::Poison(_) => {}
        Constant::Int { ty, value } => {
            let (sz, _) = psb.type_size_align(*ty);
            let bytes = value.to_le_bytes();
            let n = (sz as usize).min(bytes.len());
            if base + n <= out.len() {
                out[base..base + n].copy_from_slice(&bytes[..n]);
            }
        }
        Constant::Float { ty, bits } => {
            let (sz, _) = psb.type_size_align(*ty);
            let bytes = bits.to_le_bytes();
            let n = (sz as usize).min(bytes.len());
            if base + n <= out.len() {
                out[base..base + n].copy_from_slice(&bytes[..n]);
            }
        }
        Constant::Bytes { data, .. } => {
            let n = data.len().min(out.len().saturating_sub(base));
            out[base..base + n].copy_from_slice(&data[..n]);
        }
        Constant::Data { ty, elements } => {
            let elem_ty = match psb.ty(*ty) {
                LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => *elem,
                _ => return,
            };
            let (esz, _) = psb.type_size_align(elem_ty);
            let esz = esz as usize;
            for (i, &val) in elements.iter().enumerate() {
                let bytes = val.to_le_bytes();
                let off = base + i * esz;
                let n = esz.min(bytes.len());
                if off + n <= out.len() {
                    out[off..off + n].copy_from_slice(&bytes[..n]);
                }
            }
        }
        Constant::Aggregate { ty, elements } => match psb.ty(*ty) {
            LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                let (esz, _) = psb.type_size_align(*elem);
                for (i, el) in elements.iter().enumerate() {
                    write_constant_bytes(psb, el, out, base + i * (esz as usize));
                }
            }
            LlvmType::Struct { fields, packed, .. } => {
                for (i, el) in elements.iter().enumerate() {
                    let foff = struct_field_offset(psb, fields, *packed, i) as usize;
                    write_constant_bytes(psb, el, out, base + foff);
                }
            }
            _ => {}
        },
        _ => {}
    }
}

/// Inline any direct calls to internal defined functions within `func`.
fn inline_internal_calls(psb: &PsbModule, func: &mut PsbFunction) -> Result<(), TranslateError> {
    for _pass in 0..8 {
        let mut found: Option<(usize, usize, FuncId)> = None;
        'outer: for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let InstKind::Call {
                    callee: Callee::Direct(fid),
                    ..
                } = &inst.kind
                {
                    let callee = psb.func(*fid);
                    if !callee.is_declaration && !callee.blocks.is_empty() && callee.id != func.id {
                        found = Some((bi, ii, *fid));
                        break 'outer;
                    }
                }
            }
        }
        let Some((call_bi, call_ii, callee_id)) = found else {
            return Ok(());
        };
        let callee = psb.func(callee_id);
        let call_inst = func.blocks[call_bi].insts[call_ii].clone();
        let InstKind::Call { args, ret_ty, .. } = &call_inst.kind else {
            unreachable!();
        };

        // Split caller block at call_ii into [before] and [cont_bb: after].
        let cont_bb_id = PBlockId(func.blocks.len() as u32);
        let orig_bb_id = func.blocks[call_bi].id;
        let tail_insts = func.blocks[call_bi].insts.split_off(call_ii + 1);
        let _removed_call = func.blocks[call_bi].insts.pop();
        let orig_term = std::mem::replace(&mut func.blocks[call_bi].term, PTerminator::Unreachable);
        func.blocks.push(BasicBlock {
            id: cont_bb_id,
            insts: tail_insts,
            term: orig_term,
        });
        // Update Phis in successors of `orig_bb_id` to come from `cont_bb_id`.
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (_, pred) in incoming {
                        if *pred == orig_bb_id {
                            *pred = cont_bb_id;
                        }
                    }
                }
            }
        }

        // Map callee values & blocks into caller.
        let mut val_map: HashMap<PValueId, POperand> = HashMap::new();
        for (p, arg) in callee.params.iter().zip(args.iter()) {
            val_map.insert(p.value, arg.clone());
        }
        let mut bb_map: HashMap<PBlockId, PBlockId> = HashMap::new();
        for cbb in &callee.blocks {
            let new_id = PBlockId(func.blocks.len() as u32);
            bb_map.insert(cbb.id, new_id);
            func.blocks.push(BasicBlock {
                id: new_id,
                insts: Vec::new(),
                term: PTerminator::Unreachable,
            });
        }
        for cbb in &callee.blocks {
            for inst in &cbb.insts {
                if let Some(res) = inst.result {
                    let ty = callee.value_ty(res);
                    let new_v = func.alloc_value(ty);
                    val_map.insert(res, POperand::Value(new_v));
                }
            }
        }

        let callee_entry = bb_map[&callee.blocks[0].id];
        func.blocks[call_bi].term = PTerminator::Br(callee_entry);

        let remap_op = |op: &POperand, val_map: &HashMap<PValueId, POperand>| -> POperand {
            match op {
                POperand::Value(v) => val_map.get(v).cloned().unwrap_or(POperand::Value(*v)),
                other => other.clone(),
            }
        };

        let mut ret_incomings: Vec<(POperand, PBlockId)> = Vec::new();
        for cbb in &callee.blocks {
            let target_bb = bb_map[&cbb.id];
            let mut new_insts = Vec::with_capacity(cbb.insts.len());
            for inst in &cbb.insts {
                let mut cloned = inst.clone();
                if let Some(res) = cloned.result {
                    if let Some(POperand::Value(nv)) = val_map.get(&res) {
                        cloned.result = Some(*nv);
                    }
                }
                cloned.kind.visit_operands_mut(|op| *op = remap_op(op, &val_map));
                if let InstKind::Phi { incoming, .. } = &mut cloned.kind {
                    for (_, pred) in incoming {
                        if let Some(&mapped) = bb_map.get(pred) {
                            *pred = mapped;
                        }
                    }
                }
                new_insts.push(cloned);
            }
            let new_term = match &cbb.term {
                PTerminator::Ret(v) => {
                    if let Some(rv) = v {
                        ret_incomings.push((remap_op(rv, &val_map), target_bb));
                    }
                    PTerminator::Br(cont_bb_id)
                }
                PTerminator::Br(b) => PTerminator::Br(bb_map[b]),
                PTerminator::CondBr {
                    cond,
                    true_bb,
                    false_bb,
                } => PTerminator::CondBr {
                    cond: remap_op(cond, &val_map),
                    true_bb: bb_map[true_bb],
                    false_bb: bb_map[false_bb],
                },
                PTerminator::Switch {
                    cond,
                    default_bb,
                    cases,
                } => PTerminator::Switch {
                    cond: remap_op(cond, &val_map),
                    default_bb: bb_map[default_bb],
                    cases: cases.iter().map(|&(k, b)| (k, bb_map[&b])).collect(),
                },
                PTerminator::Unreachable => PTerminator::Unreachable,
            };
            let bb = &mut func.blocks[target_bb.0 as usize];
            bb.insts = new_insts;
            bb.term = new_term;
        }

        // Bind call result in `cont_bb_id`.
        if let Some(call_res) = call_inst.result {
            if ret_incomings.len() == 1 {
                let single_val = ret_incomings[0].0.clone();
                replace_uses(func, call_res, &single_val);
            } else if !ret_incomings.is_empty() {
                func.blocks[cont_bb_id.0 as usize].insts.insert(
                    0,
                    Inst {
                        result: Some(call_res),
                        kind: InstKind::Phi {
                            ty: *ret_ty,
                            incoming: ret_incomings,
                        },
                    },
                );
            }
        }
    }
    Ok(())
}

fn replace_uses(func: &mut PsbFunction, old: PValueId, replacement: &POperand) {
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            inst.kind.visit_operands_mut(|op| {
                if *op == POperand::Value(old) {
                    *op = replacement.clone();
                }
            });
        }
        bb.term.visit_operands_mut(|op| {
            if *op == POperand::Value(old) {
                *op = replacement.clone();
            }
        });
    }
}

/// Replace every `Terminator::Switch` with a chain of `ICmp Eq` + `CondBr`
/// blocks, updating any downstream `Phi` predecessor edges.
fn desugar_switches(func: &mut PsbFunction) {
    let mut bi = 0;
    while bi < func.blocks.len() {
        let PTerminator::Switch {
            cond,
            default_bb,
            cases,
        } = func.blocks[bi].term.clone()
        else {
            bi += 1;
            continue;
        };
        let orig_bb = func.blocks[bi].id;
        if cases.is_empty() {
            func.blocks[bi].term = PTerminator::Br(default_bb);
            bi += 1;
            continue;
        }
        let cond_ty = cond.ty(func).unwrap_or(TypeId(0));
        // Track which block actually branches to each target.
        let mut cur_bb = orig_bb;
        let mut new_preds: Vec<(PBlockId, PBlockId)> = Vec::new();
        for (idx, &(val, target)) in cases.iter().enumerate() {
            let cmp_res = func.alloc_value(cond_ty); // type unused beyond bool
            let next_bb = if idx + 1 == cases.len() {
                default_bb
            } else {
                let nb = PBlockId(func.blocks.len() as u32);
                func.blocks.push(BasicBlock {
                    id: nb,
                    insts: Vec::new(),
                    term: PTerminator::Unreachable,
                });
                nb
            };
            func.blocks[cur_bb.0 as usize].insts.push(Inst {
                result: Some(cmp_res),
                kind: InstKind::ICmp {
                    pred: ICmpPred::Eq,
                    ty: cond_ty,
                    lhs: cond.clone(),
                    rhs: POperand::Const(Constant::Int {
                        ty: cond_ty,
                        value: val,
                    }),
                },
            });
            func.blocks[cur_bb.0 as usize].term = PTerminator::CondBr {
                cond: POperand::Value(cmp_res),
                true_bb: target,
                false_bb: next_bb,
            };
            new_preds.push((target, cur_bb));
            if idx + 1 == cases.len() {
                new_preds.push((default_bb, cur_bb));
            }
            cur_bb = next_bb;
        }
        // Rewrite Phi incomings referencing `orig_bb` in any target of the switch.
        for bb in &mut func.blocks {
            let target_id = bb.id;
            let actual_preds: Vec<PBlockId> = new_preds
                .iter()
                .filter_map(|&(t, p)| (t == target_id).then_some(p))
                .collect();
            if actual_preds.is_empty() {
                continue;
            }
            for inst in &mut bb.insts {
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    if let Some(pos) = incoming.iter().position(|(_, p)| *p == orig_bb) {
                        let (val, _) = incoming.remove(pos);
                        for p in &actual_preds {
                            incoming.push((val.clone(), *p));
                        }
                    }
                }
            }
        }
        bi += 1;
    }
}

/// Find `i64` SSA values whose ONLY transitive uses are GEP indices (or other
/// such `i64` values), so we never emit `Capability::Int64` for 64-bit GEP
/// address arithmetic on `spir64-unknown-unknown`.
fn find_gep_index_only_i64(psb: &PsbModule, pfunc: &PsbFunction) -> HashSet<PValueId> {
    let mut is_i64: HashSet<PValueId> = HashSet::new();
    let mut users: HashMap<PValueId, Vec<(Option<PValueId>, bool)>> = HashMap::new();

    for bb in &pfunc.blocks {
        for inst in &bb.insts {
            if let Some(res) = inst.result {
                if matches!(psb.ty(pfunc.value_ty(res)), LlvmType::Integer(64)) {
                    is_i64.insert(res);
                }
            }
            match &inst.kind {
                InstKind::Gep { ptr, indices, .. } => {
                    if let Some(v) = ptr.as_value() {
                        users.entry(v).or_default().push((inst.result, false));
                    }
                    for idx in indices {
                        if let Some(v) = idx.as_value() {
                            users.entry(v).or_default().push((None, true));
                        }
                    }
                }
                InstKind::BinOp { lhs, rhs, .. } => {
                    for op in [lhs, rhs] {
                        if let Some(v) = op.as_value() {
                            users.entry(v).or_default().push((inst.result, false));
                        }
                    }
                }
                InstKind::Select {
                    cond,
                    true_val,
                    false_val,
                    ..
                } => {
                    if let Some(v) = cond.as_value() {
                        users.entry(v).or_default().push((None, false));
                    }
                    for op in [true_val, false_val] {
                        if let Some(v) = op.as_value() {
                            users.entry(v).or_default().push((inst.result, false));
                        }
                    }
                }
                InstKind::Cast {
                    op: CastOp::SExt | CastOp::ZExt | CastOp::Trunc,
                    val,
                    ..
                } => {
                    if let Some(v) = val.as_value() {
                        users.entry(v).or_default().push((inst.result, false));
                    }
                }
                _ => {
                    inst.kind.visit_operands(|op| {
                        if let Some(v) = op.as_value() {
                            users.entry(v).or_default().push((None, false));
                        }
                    });
                }
            }
        }
        bb.term.visit_operands(|op| {
            if let Some(v) = op.as_value() {
                users.entry(v).or_default().push((None, false));
            }
        });
    }

    // Start with all i64 instructions that are index-safe (ZExt/SExt/BinOp),
    // then iteratively remove any with a non-gep-only user.
    let mut only_gep: HashSet<PValueId> = HashSet::new();
    for bb in &pfunc.blocks {
        for inst in &bb.insts {
            let Some(res) = inst.result else { continue };
            if !is_i64.contains(&res) {
                continue;
            }
            let eligible = matches!(
                inst.kind,
                InstKind::Cast {
                    op: CastOp::SExt | CastOp::ZExt,
                    ..
                } | InstKind::BinOp {
                    op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Or | BinOp::And,
                    ..
                } | InstKind::Select { .. }
            );
            if eligible {
                only_gep.insert(res);
            }
        }
    }
    loop {
        let mut changed = false;
        let snapshot: Vec<PValueId> = only_gep.iter().copied().collect();
        for v in snapshot {
            let ok = users.get(&v).is_none_or(|us| {
                us.iter().all(|&(user_res, is_gep_idx)| {
                    is_gep_idx || user_res.is_some_and(|ur| only_gep.contains(&ur))
                })
            });
            if !ok {
                only_gep.remove(&v);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    only_gep
}

pub(super) struct LowerCtx<'a> {
    pub psb: &'a PsbModule,
    pub pfunc: &'a PsbFunction,
    pub desc: &'a GraphicsEntryDesc,
    pub global_map: &'a HashMap<GlobalId, GlobalInfo>,
    pub ir_func: Function,
    pub ir_entry: EntryPoint,
    pub val_map: HashMap<PValueId, LoweredVal>,
    pub output_locals: Vec<(ValueId, Type)>,
    pub inline_samplers: HashMap<InlineSampler, ValueId>,
    pub gep_only_i64: HashSet<PValueId>,
    pub cur_block: usize,
}

impl<'a> LowerCtx<'a> {
    pub fn alloc_val(&mut self, ty: Type) -> ValueId {
        let id = ValueId(self.ir_func.values.len() as u32);
        self.ir_func.values.push(ty);
        id
    }

    pub fn emit(&mut self, ty: Option<Type>, kind: InstructionKind) -> Option<ValueId> {
        let res = ty.map(|t| self.alloc_val(t));
        self.ir_func.blocks[self.cur_block]
            .instructions
            .push(Instruction { result: res, kind });
        res
    }

    pub fn emit_val(&mut self, ty: Type, kind: InstructionKind) -> Operand {
        Operand::Value(self.emit(Some(ty), kind).unwrap())
    }

    pub fn emit_in_entry(&mut self, ty: Type, kind: InstructionKind) -> ValueId {
        let res = self.alloc_val(ty);
        self.ir_func.blocks[0].instructions.insert(
            0,
            Instruction {
                result: Some(res),
                kind,
            },
        );
        res
    }

    pub fn operand_ty(&self, op: &Operand) -> Type {
        crate::ir::operand_type(&self.ir_func, op).unwrap_or(Type::Void)
    }

    pub fn get_or_add_inline_sampler(&mut self, samp: InlineSampler) -> ValueId {
        if let Some(&v) = self.inline_samplers.get(&samp) {
            return v;
        }
        let next_idx = crate::ir::INLINE_SAMPLER_BASE + self.inline_samplers.len() as u32;
        let arg_idx = self.ir_func.parameters.len() as u32;
        let val = self.alloc_val(Type::Sampler);
        self.ir_func.parameters.push(Parameter {
            value: val,
            name: format!("__inline_sampler_{}", self.inline_samplers.len()),
            ty: Type::Sampler,
        });
        self.ir_entry.resources.push(Resource {
            argument: arg_idx,
            kind: ResourceKind::Sampler,
            index: next_idx,
            count: 1,
            access: Access::Read,
            ty: Type::Sampler,
            name: None,
            inline_sampler: Some(samp),
            argument_offset: None,
        });
        self.inline_samplers.insert(samp, val);
        val
    }

    pub fn lower_scalar_operand(&mut self, op: &POperand) -> Result<Operand, TranslateError> {
        match op {
            POperand::Value(v) => match self.val_map.get(v).cloned() {
                Some(LoweredVal::Scalar(o)) => Ok(o),
                Some(LoweredVal::TexHandle { param_val, .. }) => Ok(Operand::Value(param_val)),
                Some(LoweredVal::SampHandle(pv)) => Ok(Operand::Value(pv)),
                _ => Err(lower_err(format!("missing scalar value {v:?}"))),
            },
            POperand::Const(c) => self.lower_const(c),
            POperand::Metadata => Err(lower_err("unexpected metadata operand")),
        }
    }

    pub fn lower_ptr_operand(&mut self, op: &POperand) -> Result<PtrLoc, TranslateError> {
        match op {
            POperand::Value(v) => match self.val_map.get(v).cloned() {
                Some(LoweredVal::Ptr(p)) => Ok(p),
                _ => Err(lower_err(format!("missing pointer provenance for {v:?}"))),
            },
            POperand::Const(c) => self.lower_const_ptr(c),
            POperand::Metadata => Err(lower_err("unexpected metadata pointer")),
        }
    }

    fn lower_const_ptr(&mut self, c: &Constant) -> Result<PtrLoc, TranslateError> {
        match c {
            Constant::Null(_) | Constant::Undef(_) | Constant::Poison(_) => Ok(PtrLoc {
                base: PtrBase::Null,
                offset: ByteOff::Const(0),
            }),
            Constant::GlobalRef { global, .. } => match self.global_map.get(global) {
                Some(GlobalInfo::FunctionConstant {
                    ir_global_idx,
                    ir_ty,
                }) => Ok(PtrLoc {
                    base: PtrBase::FunctionConstant {
                        global_idx: *ir_global_idx,
                        ty: ir_ty.clone(),
                    },
                    offset: ByteOff::Const(0),
                }),
                Some(GlobalInfo::ByteTable {
                    ir_global_idx,
                    word_count,
                }) => Ok(PtrLoc {
                    base: PtrBase::GlobalBytes {
                        global_idx: *ir_global_idx,
                        word_count: *word_count,
                    },
                    offset: ByteOff::Const(0),
                }),
                None => Err(lower_err(format!("unregistered global {global:?}"))),
            },
            Constant::ConstGep {
                elem_ty,
                base,
                indices,
                ..
            } => {
                let mut loc = self.lower_const_ptr(base)?;
                let mut cur_ty = *elem_ty;
                let mut delta = 0i64;
                for (i, idx_c) in indices.iter().enumerate() {
                    let idx_val = idx_c.as_u128().unwrap_or(0) as i64;
                    if i == 0 {
                        let (sz, _) = self.psb.type_size_align(cur_ty);
                        delta += idx_val * (sz as i64);
                    } else {
                        match self.psb.ty(cur_ty) {
                            LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                                let (sz, _) = self.psb.type_size_align(*elem);
                                delta += idx_val * (sz as i64);
                                cur_ty = *elem;
                            }
                            LlvmType::Struct { fields, packed, .. } => {
                                let fi = idx_val as usize;
                                delta += struct_field_offset(self.psb, fields, *packed, fi) as i64;
                                cur_ty = fields[fi];
                            }
                            _ => {}
                        }
                    }
                }
                loc.offset = self.add_byte_offset(loc.offset, ByteOff::Const(delta));
                Ok(loc)
            }
            Constant::ConstCast { val, .. } => self.lower_const_ptr(val),
            other => Err(lower_err(format!("unsupported constant pointer: {other:?}"))),
        }
    }

    pub fn lower_const(&mut self, c: &Constant) -> Result<Operand, TranslateError> {
        let ir_ty = llvm_ty_to_ir(self.psb, c.ty())?;
        Ok(match c {
            Constant::Null(_) => zero_operand(&ir_ty),
            Constant::Undef(_) | Constant::Poison(_) => Operand::Undef(ir_ty),
            Constant::Int { ty, value } => match self.psb.ty(*ty) {
                LlvmType::Integer(1) => Operand::Bool((*value & 1) != 0),
                LlvmType::Integer(bits) if *bits < 16 => {
                    let mask = (1u64 << *bits) - 1;
                    Operand::u32((*value as u64 & mask) as u32)
                }
                _ => Operand::Integer {
                    ty: ir_ty,
                    value: *value as u64,
                },
            },
            Constant::Float { bits, .. } => Operand::Float {
                ty: ir_ty,
                bits: *bits,
            },
            Constant::Aggregate { ty, elements } => {
                if matches!(self.psb.ty(*ty), LlvmType::Vector { lanes: 1, .. })
                    && elements.len() == 1
                {
                    return self.lower_const(&elements[0]);
                }
                let mut els = Vec::with_capacity(elements.len());
                for e in elements {
                    els.push(self.lower_const(e)?);
                }
                Operand::Composite {
                    ty: ir_ty,
                    elements: els,
                }
            }
            Constant::Data { ty, elements } => {
                let is_vec1 = matches!(self.psb.ty(*ty), LlvmType::Vector { lanes: 1, .. });
                let elem_llvm = match self.psb.ty(*ty) {
                    LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => *elem,
                    _ => return Err(lower_err("unexpected Constant::Data type")),
                };
                let elem_ir = llvm_ty_to_ir(self.psb, elem_llvm)?;
                let is_float = matches!(elem_ir, Type::Float { .. });
                let is_bool = elem_ir == Type::Bool;
                let els: Vec<Operand> = elements
                    .iter()
                    .map(|&v| {
                        if is_float {
                            Operand::Float {
                                ty: elem_ir.clone(),
                                bits: v,
                            }
                        } else if is_bool {
                            Operand::Bool((v & 1) != 0)
                        } else {
                            Operand::Integer {
                                ty: elem_ir.clone(),
                                value: v,
                            }
                        }
                    })
                    .collect();
                if is_vec1 && els.len() == 1 {
                    els.into_iter().next().unwrap()
                } else {
                    Operand::Composite {
                        ty: ir_ty,
                        elements: els,
                    }
                }
            }
            Constant::Bytes { data, .. } => {
                let els = data.iter().map(|&b| Operand::u32(u32::from(b))).collect();
                Operand::Composite {
                    ty: ir_ty,
                    elements: els,
                }
            }
            Constant::ConstUnOp {
                op: UnOp::FNeg,
                val,
                ..
            } => {
                let v = self.lower_const(val)?;
                self.emit_val(
                    ir_ty,
                    InstructionKind::FloatUnary {
                        op: FloatUnaryOp::Negate,
                        value: v,
                    },
                )
            }
            other => {
                return Err(lower_err(format!(
                    "unsupported LLVM constant in graphics shader: {other:?}"
                )));
            }
        })
    }

    pub fn eval_index_u32(&mut self, op: &POperand) -> Result<Operand, TranslateError> {
        match op {
            POperand::Const(Constant::Int { value, .. }) => Ok(Operand::u32(*value as u32)),
            POperand::Const(Constant::Null(_)) => Ok(Operand::u32(0)),
            POperand::Value(v) if self.gep_only_i64.contains(v) => {
                // Find the defining instruction in pfunc and compute in u32.
                let def = find_inst_def(self.pfunc, *v)
                    .ok_or_else(|| lower_err(format!("missing def for gep-only i64 {v:?}")))?
                    .clone();
                match &def.kind {
                    InstKind::Cast {
                        op: CastOp::SExt | CastOp::ZExt,
                        val,
                        ..
                    } => self.eval_index_u32(val),
                    InstKind::BinOp { op, lhs, rhs, .. } => {
                        let l = self.eval_index_u32(lhs)?;
                        let r = self.eval_index_u32(rhs)?;
                        let iop = match op {
                            BinOp::Add => IntegerBinaryOp::Add,
                            BinOp::Sub => IntegerBinaryOp::Subtract,
                            BinOp::Mul => IntegerBinaryOp::Multiply,
                            BinOp::Shl => IntegerBinaryOp::ShiftLeft,
                            BinOp::LShr => IntegerBinaryOp::ShiftRightLogical,
                            BinOp::AShr => IntegerBinaryOp::ShiftRightArithmetic,
                            BinOp::Or => IntegerBinaryOp::Or,
                            BinOp::And => IntegerBinaryOp::And,
                            _ => return Err(lower_err("unsupported i64 index binop")),
                        };
                        Ok(self.emit_val(
                            Type::u32(),
                            InstructionKind::IntegerBinary {
                                op: iop,
                                lhs: l,
                                rhs: r,
                            },
                        ))
                    }
                    InstKind::Select {
                        cond,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let c = self.lower_scalar_operand(cond)?;
                        let t = self.eval_index_u32(true_val)?;
                        let f = self.eval_index_u32(false_val)?;
                        Ok(self.emit_val(
                            Type::u32(),
                            InstructionKind::Select {
                                condition: c,
                                on_true: t,
                                on_false: f,
                            },
                        ))
                    }
                    _ => Err(lower_err("unsupported gep-only i64 op")),
                }
            }
            _ => {
                let v = self.lower_scalar_operand(op)?;
                let ty = self.operand_ty(&v);
                match ty {
                    Type::Int { bits: 32, .. } => Ok(v),
                    Type::Int { bits, .. } if bits < 32 => Ok(self.emit_val(
                        Type::u32(),
                        InstructionKind::Convert {
                            op: ConvertOp::SignExtend,
                            value: v,
                        },
                    )),
                    Type::Int { bits, .. } if bits > 32 => Ok(self.emit_val(
                        Type::u32(),
                        InstructionKind::Convert {
                            op: ConvertOp::IntegerTruncate,
                            value: v,
                        },
                    )),
                    Type::Bool => Ok(self.emit_val(
                        Type::u32(),
                        InstructionKind::Convert {
                            op: ConvertOp::ZeroExtend,
                            value: v,
                        },
                    )),
                    _ => Err(lower_err(format!("non-integer index type {ty:?}"))),
                }
            }
        }
    }

    pub fn add_byte_offset(&mut self, a: ByteOff, b: ByteOff) -> ByteOff {
        match (a, b) {
            (ByteOff::Const(x), ByteOff::Const(y)) => ByteOff::Const(x + y),
            (ByteOff::Const(0), d) | (d, ByteOff::Const(0)) => d,
            (ByteOff::Const(c), ByteOff::Dyn(d)) | (ByteOff::Dyn(d), ByteOff::Const(c)) => {
                let sum = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::Add,
                        lhs: d,
                        rhs: Operand::u32(c as u32),
                    },
                );
                ByteOff::Dyn(sum)
            }
            (ByteOff::Dyn(x), ByteOff::Dyn(y)) => {
                let sum = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::Add,
                        lhs: x,
                        rhs: y,
                    },
                );
                ByteOff::Dyn(sum)
            }
        }
    }

    pub fn byte_off_to_u32(&self, off: &ByteOff) -> Operand {
        match off {
            ByteOff::Const(c) => Operand::u32(*c as u32),
            ByteOff::Dyn(o) => o.clone(),
        }
    }

    pub fn load_u32_word(&mut self, base: &PtrBase, word_idx: Operand) -> Result<Operand, TranslateError> {
        let ptr_val = match base {
            PtrBase::Buffer { param_val, space } => self.emit_val(
                Type::Pointer {
                    space: *space,
                    pointee: Box::new(Type::u32()),
                },
                InstructionKind::ElementAddress {
                    pointer: Operand::Value(*param_val),
                    index: word_idx,
                },
            ),
            PtrBase::GlobalBytes {
                global_idx,
                word_count,
            } => {
                let gptr = Operand::Global {
                    index: *global_idx,
                    ty: Type::Pointer {
                        space: AddressSpace::Constant,
                        pointee: Box::new(Type::Array {
                            element: Box::new(Type::u32()),
                            count: *word_count,
                        }),
                    },
                };
                self.emit_val(
                    Type::Pointer {
                        space: AddressSpace::Constant,
                        pointee: Box::new(Type::u32()),
                    },
                    InstructionKind::BufferAddress {
                        pointer: gptr,
                        indices: vec![Operand::u32(0), word_idx],
                    },
                )
            }
            PtrBase::AllocaBytes { local_val, .. } => self.emit_val(
                Type::Pointer {
                    space: AddressSpace::Thread,
                    pointee: Box::new(Type::u32()),
                },
                InstructionKind::BufferAddress {
                    pointer: Operand::Value(*local_val),
                    indices: vec![Operand::u32(0), word_idx],
                },
            ),
            PtrBase::FunctionConstant { .. } | PtrBase::Null => {
                return Err(lower_err("invalid word load from non-storage pointer"));
            }
        };
        Ok(self.emit_val(Type::u32(), InstructionKind::Load { pointer: ptr_val }))
    }

    pub fn store_u32_word(
        &mut self,
        base: &PtrBase,
        word_idx: Operand,
        val: Operand,
    ) -> Result<(), TranslateError> {
        let ptr_val = match base {
            PtrBase::Buffer { param_val, space } => self.emit_val(
                Type::Pointer {
                    space: *space,
                    pointee: Box::new(Type::u32()),
                },
                InstructionKind::ElementAddress {
                    pointer: Operand::Value(*param_val),
                    index: word_idx,
                },
            ),
            PtrBase::AllocaBytes { local_val, .. } => self.emit_val(
                Type::Pointer {
                    space: AddressSpace::Thread,
                    pointee: Box::new(Type::u32()),
                },
                InstructionKind::BufferAddress {
                    pointer: Operand::Value(*local_val),
                    indices: vec![Operand::u32(0), word_idx],
                },
            ),
            _ => return Err(lower_err("cannot store to read-only/null pointer")),
        };
        self.emit(
            None,
            InstructionKind::Store {
                pointer: ptr_val,
                value: val,
            },
        );
        Ok(())
    }

    /// Load a value of LLVM type `ty` from `loc`.
    pub fn load_typed(&mut self, ty: TypeId, loc: &PtrLoc) -> Result<Operand, TranslateError> {
        if let PtrBase::FunctionConstant { global_idx, ty: fc_ty } = &loc.base {
            let gptr = Operand::Global {
                index: *global_idx,
                ty: Type::Pointer {
                    space: AddressSpace::Constant,
                    pointee: Box::new(fc_ty.clone()),
                },
            };
            return Ok(self.emit_val(fc_ty.clone(), InstructionKind::Load { pointer: gptr }));
        }
        match self.psb.ty(ty).clone() {
            LlvmType::Float | LlvmType::Integer(32) => {
                let w = self.load_aligned_or_unaligned_u32(&loc.base, &loc.offset)?;
                if matches!(self.psb.ty(ty), LlvmType::Float) {
                    Ok(self.emit_val(
                        Type::Float { bits: 32 },
                        InstructionKind::Convert {
                            op: ConvertOp::Bitcast,
                            value: w,
                        },
                    ))
                } else {
                    Ok(w)
                }
            }
            LlvmType::Half | LlvmType::Integer(16) => {
                let u16_val = self.load_subword_u32(&loc.base, &loc.offset, 2)?;
                let trunc = self.emit_val(
                    Type::Int {
                        bits: 16,
                        signed: false,
                    },
                    InstructionKind::Convert {
                        op: ConvertOp::IntegerTruncate,
                        value: u16_val,
                    },
                );
                if matches!(self.psb.ty(ty), LlvmType::Half) {
                    Ok(self.emit_val(
                        Type::Float { bits: 16 },
                        InstructionKind::Convert {
                            op: ConvertOp::Bitcast,
                            value: trunc,
                        },
                    ))
                } else {
                    Ok(trunc)
                }
            }
            LlvmType::Integer(8) => self.load_subword_u32(&loc.base, &loc.offset, 1),
            LlvmType::Integer(1) => {
                let b = self.load_subword_u32(&loc.base, &loc.offset, 1)?;
                let masked = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::And,
                        lhs: b,
                        rhs: Operand::u32(1),
                    },
                );
                Ok(self.emit_val(
                    Type::Bool,
                    InstructionKind::IntegerCompare {
                        predicate: IntegerPredicate::NotEqual,
                        lhs: masked,
                        rhs: Operand::u32(0),
                    },
                ))
            }
            LlvmType::Integer(64) => {
                let lo = self.load_aligned_or_unaligned_u32(&loc.base, &loc.offset)?;
                let off_hi = self.add_byte_offset(loc.offset.clone(), ByteOff::Const(4));
                let hi = self.load_aligned_or_unaligned_u32(&loc.base, &off_hi)?;
                let u64_ty = Type::Int {
                    bits: 64,
                    signed: false,
                };
                let lo64 = self.emit_val(
                    u64_ty.clone(),
                    InstructionKind::Convert {
                        op: ConvertOp::ZeroExtend,
                        value: lo,
                    },
                );
                let hi64 = self.emit_val(
                    u64_ty.clone(),
                    InstructionKind::Convert {
                        op: ConvertOp::ZeroExtend,
                        value: hi,
                    },
                );
                let hi_sh = self.emit_val(
                    u64_ty.clone(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftLeft,
                        lhs: hi64,
                        rhs: Operand::Integer {
                            ty: u64_ty.clone(),
                            value: 32,
                        },
                    },
                );
                Ok(self.emit_val(
                    u64_ty,
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::Or,
                        lhs: lo64,
                        rhs: hi_sh,
                    },
                ))
            }
            LlvmType::Vector { elem, lanes } => {
                if lanes == 1 {
                    return self.load_typed(elem, loc);
                }
                let vec_ir_ty = llvm_ty_to_ir(self.psb, ty)?;
                let (esz, _) = self.psb.type_size_align(elem);
                let mut acc = Operand::Undef(vec_ir_ty.clone());
                for lane in 0..lanes {
                    let lane_off = self.add_byte_offset(
                        loc.offset.clone(),
                        ByteOff::Const(i64::from(lane) * (esz as i64)),
                    );
                    let lane_loc = PtrLoc {
                        base: loc.base.clone(),
                        offset: lane_off,
                    };
                    let val = self.load_typed(elem, &lane_loc)?;
                    acc = self.emit_val(
                        vec_ir_ty.clone(),
                        InstructionKind::CompositeInsert {
                            composite: acc,
                            object: val,
                            index: lane,
                        },
                    );
                }
                Ok(acc)
            }
            LlvmType::Array { elem, count } => {
                let arr_ir_ty = llvm_ty_to_ir(self.psb, ty)?;
                let (esz, _) = self.psb.type_size_align(elem);
                let mut acc = Operand::Undef(arr_ir_ty.clone());
                for i in 0..count {
                    let el_off = self.add_byte_offset(
                        loc.offset.clone(),
                        ByteOff::Const((i * esz) as i64),
                    );
                    let el_loc = PtrLoc {
                        base: loc.base.clone(),
                        offset: el_off,
                    };
                    let val = self.load_typed(elem, &el_loc)?;
                    acc = self.emit_val(
                        arr_ir_ty.clone(),
                        InstructionKind::CompositeInsert {
                            composite: acc,
                            object: val,
                            index: i as u32,
                        },
                    );
                }
                Ok(acc)
            }
            LlvmType::Struct { fields, packed, .. } => {
                let st_ir_ty = llvm_ty_to_ir(self.psb, ty)?;
                let mut acc = Operand::Undef(st_ir_ty.clone());
                for (i, &fty) in fields.iter().enumerate() {
                    let foff = struct_field_offset(self.psb, &fields, packed, i) as i64;
                    let f_off = self.add_byte_offset(loc.offset.clone(), ByteOff::Const(foff));
                    let f_loc = PtrLoc {
                        base: loc.base.clone(),
                        offset: f_off,
                    };
                    let val = self.load_typed(fty, &f_loc)?;
                    acc = self.emit_val(
                        st_ir_ty.clone(),
                        InstructionKind::CompositeInsert {
                            composite: acc,
                            object: val,
                            index: i as u32,
                        },
                    );
                }
                Ok(acc)
            }
            other => Err(lower_err(format!("unsupported load type {other:?}"))),
        }
    }

    fn load_aligned_or_unaligned_u32(
        &mut self,
        base: &PtrBase,
        off: &ByteOff,
    ) -> Result<Operand, TranslateError> {
        match off {
            ByteOff::Const(c) if *c >= 0 && (*c % 4) == 0 => {
                self.load_u32_word(base, Operand::u32((*c / 4) as u32))
            }
            ByteOff::Const(c) if *c >= 0 => {
                let w = (*c / 4) as u32;
                let shift = ((*c % 4) * 8) as u32;
                let w0 = self.load_u32_word(base, Operand::u32(w))?;
                let w1 = self.load_u32_word(base, Operand::u32(w + 1))?;
                let lo = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftRightLogical,
                        lhs: w0,
                        rhs: Operand::u32(shift),
                    },
                );
                let hi = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftLeft,
                        lhs: w1,
                        rhs: Operand::u32(32 - shift),
                    },
                );
                Ok(self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::Or,
                        lhs: lo,
                        rhs: hi,
                    },
                ))
            }
            _ => {
                let off_u32 = self.byte_off_to_u32(off);
                let widx = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftRightLogical,
                        lhs: off_u32,
                        rhs: Operand::u32(2),
                    },
                );
                self.load_u32_word(base, widx)
            }
        }
    }

    fn load_subword_u32(
        &mut self,
        base: &PtrBase,
        off: &ByteOff,
        bytes: u32,
    ) -> Result<Operand, TranslateError> {
        let mask = if bytes == 1 { 0xffu32 } else { 0xffffu32 };
        let (widx, bit_shift) = match off {
            ByteOff::Const(c) if *c >= 0 => (
                Operand::u32((*c / 4) as u32),
                Operand::u32(((*c % 4) * 8) as u32),
            ),
            _ => {
                let off_u32 = self.byte_off_to_u32(off);
                let w = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftRightLogical,
                        lhs: off_u32.clone(),
                        rhs: Operand::u32(2),
                    },
                );
                let rem = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::And,
                        lhs: off_u32,
                        rhs: Operand::u32(3),
                    },
                );
                let sh = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftLeft,
                        lhs: rem,
                        rhs: Operand::u32(3),
                    },
                );
                (w, sh)
            }
        };
        let word = self.load_u32_word(base, widx)?;
        let shifted = self.emit_val(
            Type::u32(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::ShiftRightLogical,
                lhs: word,
                rhs: bit_shift,
            },
        );
        Ok(self.emit_val(
            Type::u32(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::And,
                lhs: shifted,
                rhs: Operand::u32(mask),
            },
        ))
    }

    /// Store a value of LLVM type `ty` into `loc`.
    pub fn store_typed(
        &mut self,
        ty: TypeId,
        loc: &PtrLoc,
        val: Operand,
    ) -> Result<(), TranslateError> {
        match self.psb.ty(ty).clone() {
            LlvmType::Float | LlvmType::Integer(32) => {
                let w = if matches!(self.psb.ty(ty), LlvmType::Float) {
                    self.emit_val(
                        Type::u32(),
                        InstructionKind::Convert {
                            op: ConvertOp::Bitcast,
                            value: val,
                        },
                    )
                } else {
                    val
                };
                let widx = match &loc.offset {
                    ByteOff::Const(c) => Operand::u32((*c / 4) as u32),
                    ByteOff::Dyn(d) => self.emit_val(
                        Type::u32(),
                        InstructionKind::IntegerBinary {
                            op: IntegerBinaryOp::ShiftRightLogical,
                            lhs: d.clone(),
                            rhs: Operand::u32(2),
                        },
                    ),
                };
                self.store_u32_word(&loc.base, widx, w)
            }
            LlvmType::Half | LlvmType::Integer(16) => {
                let u16_val = if matches!(self.psb.ty(ty), LlvmType::Half) {
                    self.emit_val(
                        Type::Int {
                            bits: 16,
                            signed: false,
                        },
                        InstructionKind::Convert {
                            op: ConvertOp::Bitcast,
                            value: val,
                        },
                    )
                } else {
                    val
                };
                let u32_val = self.emit_val(
                    Type::u32(),
                    InstructionKind::Convert {
                        op: ConvertOp::ZeroExtend,
                        value: u16_val,
                    },
                );
                self.store_subword_u32(&loc.base, &loc.offset, u32_val, 0xffff)
            }
            LlvmType::Integer(8) => self.store_subword_u32(&loc.base, &loc.offset, val, 0xff),
            LlvmType::Integer(1) => {
                let u32_val = self.emit_val(
                    Type::u32(),
                    InstructionKind::Convert {
                        op: ConvertOp::ZeroExtend,
                        value: val,
                    },
                );
                self.store_subword_u32(&loc.base, &loc.offset, u32_val, 0xff)
            }
            LlvmType::Integer(64) => {
                let lo = self.emit_val(
                    Type::u32(),
                    InstructionKind::Convert {
                        op: ConvertOp::IntegerTruncate,
                        value: val.clone(),
                    },
                );
                let hi64 = self.emit_val(
                    Type::Int {
                        bits: 64,
                        signed: false,
                    },
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftRightLogical,
                        lhs: val,
                        rhs: Operand::Integer {
                            ty: Type::Int {
                                bits: 64,
                                signed: false,
                            },
                            value: 32,
                        },
                    },
                );
                let hi = self.emit_val(
                    Type::u32(),
                    InstructionKind::Convert {
                        op: ConvertOp::IntegerTruncate,
                        value: hi64,
                    },
                );
                self.store_typed_u32_at(&loc.base, &loc.offset, lo)?;
                let off_hi = self.add_byte_offset(loc.offset.clone(), ByteOff::Const(4));
                self.store_typed_u32_at(&loc.base, &off_hi, hi)
            }
            LlvmType::Vector { elem, lanes } => {
                if lanes == 1 {
                    return self.store_typed(elem, loc, val);
                }
                let (esz, _) = self.psb.type_size_align(elem);
                let elem_ir = llvm_ty_to_ir(self.psb, elem)?;
                for lane in 0..lanes {
                    let lane_val = self.emit_val(
                        elem_ir.clone(),
                        InstructionKind::CompositeExtract {
                            composite: val.clone(),
                            index: lane,
                        },
                    );
                    let lane_off = self.add_byte_offset(
                        loc.offset.clone(),
                        ByteOff::Const(i64::from(lane) * (esz as i64)),
                    );
                    self.store_typed(
                        elem,
                        &PtrLoc {
                            base: loc.base.clone(),
                            offset: lane_off,
                        },
                        lane_val,
                    )?;
                }
                Ok(())
            }
            LlvmType::Array { elem, count } => {
                let (esz, _) = self.psb.type_size_align(elem);
                let elem_ir = llvm_ty_to_ir(self.psb, elem)?;
                for i in 0..count {
                    let el_val = self.emit_val(
                        elem_ir.clone(),
                        InstructionKind::CompositeExtract {
                            composite: val.clone(),
                            index: i as u32,
                        },
                    );
                    let el_off = self.add_byte_offset(
                        loc.offset.clone(),
                        ByteOff::Const((i * esz) as i64),
                    );
                    self.store_typed(
                        elem,
                        &PtrLoc {
                            base: loc.base.clone(),
                            offset: el_off,
                        },
                        el_val,
                    )?;
                }
                Ok(())
            }
            LlvmType::Struct { fields, packed, .. } => {
                for (i, &fty) in fields.iter().enumerate() {
                    let f_ir = llvm_ty_to_ir(self.psb, fty)?;
                    let f_val = self.emit_val(
                        f_ir,
                        InstructionKind::CompositeExtract {
                            composite: val.clone(),
                            index: i as u32,
                        },
                    );
                    let foff = struct_field_offset(self.psb, &fields, packed, i) as i64;
                    let f_off = self.add_byte_offset(loc.offset.clone(), ByteOff::Const(foff));
                    self.store_typed(
                        fty,
                        &PtrLoc {
                            base: loc.base.clone(),
                            offset: f_off,
                        },
                        f_val,
                    )?;
                }
                Ok(())
            }
            other => Err(lower_err(format!("unsupported store type {other:?}"))),
        }
    }

    fn store_typed_u32_at(
        &mut self,
        base: &PtrBase,
        off: &ByteOff,
        val: Operand,
    ) -> Result<(), TranslateError> {
        let widx = match off {
            ByteOff::Const(c) => Operand::u32((*c / 4) as u32),
            ByteOff::Dyn(d) => self.emit_val(
                Type::u32(),
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::ShiftRightLogical,
                    lhs: d.clone(),
                    rhs: Operand::u32(2),
                },
            ),
        };
        self.store_u32_word(base, widx, val)
    }

    fn store_subword_u32(
        &mut self,
        base: &PtrBase,
        off: &ByteOff,
        val: Operand,
        mask: u32,
    ) -> Result<(), TranslateError> {
        let (widx, bit_shift) = match off {
            ByteOff::Const(c) if *c >= 0 => (
                Operand::u32((*c / 4) as u32),
                Operand::u32(((*c % 4) * 8) as u32),
            ),
            _ => {
                let off_u32 = self.byte_off_to_u32(off);
                let w = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftRightLogical,
                        lhs: off_u32.clone(),
                        rhs: Operand::u32(2),
                    },
                );
                let rem = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::And,
                        lhs: off_u32,
                        rhs: Operand::u32(3),
                    },
                );
                let sh = self.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftLeft,
                        lhs: rem,
                        rhs: Operand::u32(3),
                    },
                );
                (w, sh)
            }
        };
        let old = self.load_u32_word(base, widx.clone())?;
        let sh_mask = self.emit_val(
            Type::u32(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::ShiftLeft,
                lhs: Operand::u32(mask),
                rhs: bit_shift.clone(),
            },
        );
        let inv_mask = self.emit_val(
            Type::u32(),
            InstructionKind::IntegerUnary {
                op: ir::IntegerUnaryOp::Not,
                value: sh_mask,
            },
        );
        let cleared = self.emit_val(
            Type::u32(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::And,
                lhs: old,
                rhs: inv_mask,
            },
        );
        let masked_val = self.emit_val(
            Type::u32(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::And,
                lhs: val,
                rhs: Operand::u32(mask),
            },
        );
        let sh_val = self.emit_val(
            Type::u32(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::ShiftLeft,
                lhs: masked_val,
                rhs: bit_shift,
            },
        );
        let merged = self.emit_val(
            Type::u32(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::Or,
                lhs: cleared,
                rhs: sh_val,
            },
        );
        self.store_u32_word(base, widx, merged)
    }

    pub fn convert_to_type(
        &mut self,
        val: Operand,
        dst_ty: &Type,
        signed: bool,
    ) -> Result<Operand, TranslateError> {
        let src_ty = self.operand_ty(&val);
        if src_ty == *dst_ty {
            return Ok(val);
        }
        match (&src_ty, dst_ty) {
            (Type::Float { .. }, Type::Float { .. }) => Ok(self.emit_val(
                dst_ty.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::FloatResize,
                    value: val,
                },
            )),
            (Type::Vector { element: se, lanes: sl }, Type::Vector { element: de, lanes: dl })
                if sl == dl && matches!(**se, Type::Float { .. }) && matches!(**de, Type::Float { .. }) =>
            {
                Ok(self.emit_val(
                    dst_ty.clone(),
                    InstructionKind::Convert {
                        op: ConvertOp::FloatResize,
                        value: val,
                    },
                ))
            }
            (Type::Int { bits: sb, .. }, Type::Int { bits: db, .. }) if sb < db => Ok(self.emit_val(
                dst_ty.clone(),
                InstructionKind::Convert {
                    op: if signed {
                        ConvertOp::SignExtend
                    } else {
                        ConvertOp::ZeroExtend
                    },
                    value: val,
                },
            )),
            (Type::Int { bits: sb, .. }, Type::Int { bits: db, .. }) if sb > db => Ok(self.emit_val(
                dst_ty.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::IntegerTruncate,
                    value: val,
                },
            )),
            (Type::Vector { element: se, lanes: sl }, Type::Vector { element: de, lanes: dl })
                if sl == dl =>
            {
                if let (Type::Int { bits: sb, .. }, Type::Int { bits: db, .. }) = (&**se, &**de) {
                    let op = if sb < db {
                        if signed {
                            ConvertOp::SignExtend
                        } else {
                            ConvertOp::ZeroExtend
                        }
                    } else {
                        ConvertOp::IntegerTruncate
                    };
                    return Ok(self.emit_val(
                        dst_ty.clone(),
                        InstructionKind::Convert { op, value: val },
                    ));
                }
                Err(lower_err(format!("cannot convert {src_ty:?} to {dst_ty:?}")))
            }
            _ => Err(lower_err(format!("cannot convert {src_ty:?} to {dst_ty:?}"))),
        }
    }
}

pub(super) fn zero_operand(ty: &Type) -> Operand {
    match ty {
        Type::Bool => Operand::Bool(false),
        Type::Int { .. } => Operand::Integer {
            ty: ty.clone(),
            value: 0,
        },
        Type::Float { .. } => Operand::Float {
            ty: ty.clone(),
            bits: 0,
        },
        Type::Vector { element, lanes } => Operand::Composite {
            ty: ty.clone(),
            elements: vec![zero_operand(element); usize::from(*lanes)],
        },
        Type::Array { element, count } => Operand::Composite {
            ty: ty.clone(),
            elements: vec![zero_operand(element); *count as usize],
        },
        Type::Struct(s) => Operand::Composite {
            ty: ty.clone(),
            elements: s.fields.iter().map(|f| zero_operand(&f.ty)).collect(),
        },
        _ => Operand::Undef(ty.clone()),
    }
}

fn find_inst_def(func: &PsbFunction, v: PValueId) -> Option<&Inst> {
    for bb in &func.blocks {
        for inst in &bb.insts {
            if inst.result == Some(v) {
                return Some(inst);
            }
        }
    }
    None
}

fn lower_entry_function(
    psb: &PsbModule,
    pfunc: &PsbFunction,
    desc: &GraphicsEntryDesc,
    global_map: &HashMap<GlobalId, GlobalInfo>,
    func_index: usize,
) -> Result<(Function, EntryPoint), TranslateError> {
    if pfunc.params.len() != desc.wrapper_params.len() {
        return Err(lower_err(format!(
            "entry `{}` wrapper param count mismatch: LLVM has {}, parser expected {}",
            desc.name,
            pfunc.params.len(),
            desc.wrapper_params.len()
        )));
    }

    // Build return type & StageOutputs.
    let mut stage_outputs = Vec::with_capacity(desc.outputs.len());
    let ret_type = if desc.outputs.is_empty() {
        Type::Void
    } else if !desc.returns_struct && desc.outputs.len() == 1 {
        let out = &desc.outputs[0];
        stage_outputs.push(StageOutput {
            field: None,
            binding: out.binding,
            name: out.link_name.clone(),
            invariant: out.invariant,
        });
        out.ir_ty.clone()
    } else {
        let mut fields = Vec::with_capacity(desc.outputs.len());
        for (i, out) in desc.outputs.iter().enumerate() {
            stage_outputs.push(StageOutput {
                field: Some(i as u32),
                binding: out.binding,
                name: out.link_name.clone(),
                invariant: out.invariant,
            });
            fields.push(StructField {
                name: out.field_name.clone(),
                ty: out.ir_ty.clone(),
                offset: 16 * (i as u32),
            });
        }
        let count = fields.len() as u32;
        Type::Struct(StructType {
            fields,
            size: 16 * count.max(1),
            alignment: 16,
            packed: false,
        })
    };

    let mut ir_blocks = Vec::with_capacity(pfunc.blocks.len());
    for bb in &pfunc.blocks {
        ir_blocks.push(Block {
            id: BlockId(bb.id.0),
            name: format!("bb{}", bb.id.0),
            instructions: Vec::new(),
            terminator: Terminator::Unreachable,
        });
    }

    let gep_only_i64 = find_gep_index_only_i64(psb, pfunc);

    let mut ctx = LowerCtx {
        psb,
        pfunc,
        desc,
        global_map,
        ir_func: Function {
            name: desc.name.clone(),
            result: ret_type,
            parameters: Vec::new(),
            values: Vec::new(),
            blocks: ir_blocks,
        },
        ir_entry: EntryPoint {
            function: func_index,
            stage: desc.stage,
            early_fragment_tests: desc.early_fragment_tests,
            resources: Vec::new(),
            inputs: Vec::new(),
            outputs: stage_outputs,
        },
        val_map: HashMap::new(),
        output_locals: Vec::new(),
        inline_samplers: HashMap::new(),
        gep_only_i64,
        cur_block: 0,
    };

    // Bind wrapper parameters to IR parameters / resources / stage inputs.
    for (i, (pparam, wdesc)) in pfunc.params.iter().zip(desc.wrapper_params.iter()).enumerate() {
        let arg_idx = i as u32;
        match wdesc {
            WrapperParamDesc::StageInput {
                name,
                ir_ty,
                signed,
                binding,
            } => {
                let pv = ctx.alloc_val(ir_ty.clone());
                ctx.ir_func.parameters.push(Parameter {
                    value: pv,
                    name: name.clone(),
                    ty: ir_ty.clone(),
                });
                ctx.ir_entry.inputs.push(StageInput {
                    argument: arg_idx,
                    binding: *binding,
                    name: Some(name.clone()),
                    signed: *signed,
                });
                let llvm_param_ir_ty = llvm_ty_to_ir(psb, pparam.ty)?;
                let bound = ctx.convert_to_type(Operand::Value(pv), &llvm_param_ir_ty, *signed)?;
                ctx.val_map.insert(pparam.value, LoweredVal::Scalar(bound));
            }
            WrapperParamDesc::Buffer {
                name,
                metal_index,
                access,
            } => {
                let space = if *access == Access::Read {
                    AddressSpace::Constant
                } else {
                    AddressSpace::Device
                };
                let ptr_ty = Type::Pointer {
                    space,
                    pointee: Box::new(Type::u32()),
                };
                let pv = ctx.alloc_val(ptr_ty.clone());
                ctx.ir_func.parameters.push(Parameter {
                    value: pv,
                    name: name.clone(),
                    ty: ptr_ty.clone(),
                });
                ctx.ir_entry.resources.push(Resource {
                    argument: arg_idx,
                    kind: ResourceKind::Buffer,
                    index: *metal_index,
                    count: 1,
                    access: *access,
                    ty: ptr_ty,
                    name: Some(name.clone()),
                    inline_sampler: None,
                    argument_offset: None,
                });
                ctx.val_map.insert(
                    pparam.value,
                    LoweredVal::Ptr(PtrLoc {
                        base: PtrBase::Buffer {
                            param_val: pv,
                            space,
                        },
                        offset: ByteOff::Const(0),
                    }),
                );
            }
            WrapperParamDesc::Texture {
                name,
                metal_index,
                tex_type,
            } => {
                let ir_ty = Type::Texture(tex_type.clone());
                let pv = ctx.alloc_val(ir_ty.clone());
                ctx.ir_func.parameters.push(Parameter {
                    value: pv,
                    name: name.clone(),
                    ty: ir_ty.clone(),
                });
                ctx.ir_entry.resources.push(Resource {
                    argument: arg_idx,
                    kind: ResourceKind::Texture,
                    index: *metal_index,
                    count: 1,
                    access: tex_type.access,
                    ty: ir_ty,
                    name: Some(name.clone()),
                    inline_sampler: None,
                    argument_offset: None,
                });
                ctx.val_map.insert(
                    pparam.value,
                    LoweredVal::TexHandle {
                        param_val: pv,
                        tex_type: tex_type.clone(),
                    },
                );
            }
            WrapperParamDesc::Sampler { name, metal_index } => {
                let pv = ctx.alloc_val(Type::Sampler);
                ctx.ir_func.parameters.push(Parameter {
                    value: pv,
                    name: name.clone(),
                    ty: Type::Sampler,
                });
                ctx.ir_entry.resources.push(Resource {
                    argument: arg_idx,
                    kind: ResourceKind::Sampler,
                    index: *metal_index,
                    count: 1,
                    access: Access::Read,
                    ty: Type::Sampler,
                    name: Some(name.clone()),
                    inline_sampler: None,
                    argument_offset: None,
                });
                ctx.val_map.insert(pparam.value, LoweredVal::SampHandle(pv));
            }
        }
    }

    // Allocate output LocalVariables in entry block (initialized to zero).
    ctx.cur_block = 0;
    for out in &desc.outputs {
        let local_ptr = ctx.alloc_val(Type::Pointer {
            space: AddressSpace::Thread,
            pointee: Box::new(out.ir_ty.clone()),
        });
        ctx.ir_func.blocks[0].instructions.push(Instruction {
            result: Some(local_ptr),
            kind: InstructionKind::LocalVariable {
                ty: out.ir_ty.clone(),
            },
        });
        ctx.ir_func.blocks[0].instructions.push(Instruction {
            result: None,
            kind: InstructionKind::Store {
                pointer: Operand::Value(local_ptr),
                value: zero_operand(&out.ir_ty),
            },
        });
        ctx.output_locals.push((local_ptr, out.ir_ty.clone()));
    }

    // Pre-allocate all `Alloca` instructions as `u32`-array LocalVariables in entry block,
    // and pre-allocate Phi placeholders so forward references work across loops.
    let mut phi_records: Vec<(usize, usize, PValueId, TypeId, Vec<(POperand, PBlockId)>, bool)> =
        Vec::new();

    for (bi, bb) in pfunc.blocks.iter().enumerate() {
        for inst in &bb.insts {
            match &inst.kind {
                InstKind::Alloca { elem_ty, count, .. } => {
                    let Some(res) = inst.result else { continue };
                    let (esz, _) = psb.type_size_align(*elem_ty);
                    let cnt = count.as_const().and_then(Constant::as_u128).unwrap_or(1) as u64;
                    let word_count = ((esz * cnt).div_ceil(4)).max(1) as u32;
                    let arr_ty = Type::Array {
                        element: Box::new(Type::u32()),
                        count: word_count,
                    };
                    let local_val = ctx.emit_in_entry(
                        Type::Pointer {
                            space: AddressSpace::Thread,
                            pointee: Box::new(arr_ty.clone()),
                        },
                        InstructionKind::LocalVariable { ty: arr_ty },
                    );
                    ctx.val_map.insert(
                        res,
                        LoweredVal::Ptr(PtrLoc {
                            base: PtrBase::AllocaBytes {
                                local_val,
                                word_count,
                            },
                            offset: ByteOff::Const(0),
                        }),
                    );
                }
                InstKind::Phi { ty, incoming } => {
                    let Some(res) = inst.result else { continue };
                    if ctx.gep_only_i64.contains(&res) {
                        continue;
                    }
                    let is_ptr = psb.ty(*ty).is_pointer();
                    if !is_ptr {
                        let ir_ty = llvm_ty_to_ir(psb, *ty)?;
                        let phi_val = ctx.alloc_val(ir_ty);
                        let inst_idx = ctx.ir_func.blocks[bi].instructions.len();
                        ctx.ir_func.blocks[bi].instructions.push(Instruction {
                            result: Some(phi_val),
                            kind: InstructionKind::Phi {
                                incomings: Vec::new(),
                            },
                        });
                        ctx.val_map
                            .insert(res, LoweredVal::Scalar(Operand::Value(phi_val)));
                        phi_records.push((bi, inst_idx, res, *ty, incoming.clone(), false));
                    } else {
                        // Pointer phi: reserve u32 offset phi, resolve base after block lowering.
                        let off_val = ctx.alloc_val(Type::u32());
                        let inst_idx = ctx.ir_func.blocks[bi].instructions.len();
                        ctx.ir_func.blocks[bi].instructions.push(Instruction {
                            result: Some(off_val),
                            kind: InstructionKind::Phi {
                                incomings: Vec::new(),
                            },
                        });
                        phi_records.push((bi, inst_idx, res, *ty, incoming.clone(), true));
                    }
                }
                _ => {}
            }
        }
    }

    // Resolve pointer-phi base provenance before lowering instructions (handles
    // pointer phis in loops or diamonds).
    if phi_records.iter().any(|r| r.5) {
        resolve_pointer_phis(&mut ctx, &phi_records)?;
    }

    // Compute RPO block order so defs always dominate uses during single-pass lowering.
    let rpo = compute_rpo(pfunc);
    let rpo_set: HashSet<usize> = rpo.iter().copied().collect();

    // When a function has multiple `ret` blocks (e.g. early returns), route
    // every `ret` to a single shared exit block so conditional branches always
    // rejoin before returning (required by SPIR-V structured control flow).
    let ret_count = rpo
        .iter()
        .filter(|&&bi| matches!(pfunc.blocks[bi].term, PTerminator::Ret(_)))
        .count();
    let shared_ret_bb = if ret_count > 1 {
        let id = BlockId(ctx.ir_func.blocks.len() as u32);
        ctx.ir_func.blocks.push(Block {
            id,
            name: "ret_exit".to_string(),
            instructions: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        Some(id)
    } else {
        None
    };

    for &bi in &rpo {
        ctx.cur_block = bi;
        let bb = &pfunc.blocks[bi];
        for inst in &bb.insts {
            lower_instruction(&mut ctx, inst)?;
        }
        lower_terminator(&mut ctx, &bb.term, shared_ret_bb)?;
    }

    if let Some(ret_id) = shared_ret_bb {
        ctx.cur_block = ret_id.0 as usize;
        let ret_term = emit_return_terminator(&mut ctx);
        ctx.ir_func.blocks[ctx.cur_block].terminator = ret_term;
    }

    // Fill in Phi incoming operands for reachable blocks.
    for (bi, inst_idx, _res, _ty, incoming, is_ptr) in phi_records {
        if !rpo_set.contains(&bi) {
            continue;
        }
        let mut ir_incomings = Vec::new();
        for (op, pred_bb) in incoming {
            if !rpo_set.contains(&(pred_bb.0 as usize)) {
                continue;
            }
            // Emit any constant materialization in the predecessor block if needed.
            ctx.cur_block = pred_bb.0 as usize;
            let val = if is_ptr {
                let loc = ctx.lower_ptr_operand(&op)?;
                ctx.byte_off_to_u32(&loc.offset)
            } else {
                ctx.lower_scalar_operand(&op)?
            };
            ir_incomings.push((BlockId(pred_bb.0), val));
        }
        if let InstructionKind::Phi { incomings } =
            &mut ctx.ir_func.blocks[bi].instructions[inst_idx].kind
        {
            *incomings = ir_incomings;
        }
    }

    // Remove unreachable blocks so ir::verify never sees half-lowered dead blocks.
    let keep_ret = shared_ret_bb.map(|b| b.0 as usize);
    ctx.ir_func
        .blocks
        .retain(|b| rpo_set.contains(&(b.id.0 as usize)) || keep_ret == Some(b.id.0 as usize));

    // Note: entry block Phis don't exist; for any block where `LocalVariable`s
    // were inserted at index 0 in entry block, they stay before everything else.
    Ok((ctx.ir_func, ctx.ir_entry))
}

fn resolve_pointer_phis(
    ctx: &mut LowerCtx<'_>,
    phi_records: &[(usize, usize, PValueId, TypeId, Vec<(POperand, PBlockId)>, bool)],
) -> Result<(), TranslateError> {
    // Simple fixed-point propagation of pointer bases across GEP/Select/Phi.
    let mut bases: HashMap<PValueId, PtrBase> = HashMap::new();
    for (&v, lv) in &ctx.val_map {
        if let LoweredVal::Ptr(p) = lv {
            bases.insert(v, p.base.clone());
        }
    }
    let lookup_op = |op: &POperand, bases: &HashMap<PValueId, PtrBase>, ctx: &LowerCtx<'_>| -> Option<PtrBase> {
        match op {
            POperand::Value(v) => bases.get(v).cloned(),
            POperand::Const(c) => match c.base_global() {
                Some(gid) => match ctx.global_map.get(&gid) {
                    Some(GlobalInfo::ByteTable {
                        ir_global_idx,
                        word_count,
                    }) => Some(PtrBase::GlobalBytes {
                        global_idx: *ir_global_idx,
                        word_count: *word_count,
                    }),
                    Some(GlobalInfo::FunctionConstant {
                        ir_global_idx,
                        ir_ty,
                    }) => Some(PtrBase::FunctionConstant {
                        global_idx: *ir_global_idx,
                        ty: ir_ty.clone(),
                    }),
                    None => None,
                },
                None => Some(PtrBase::Null),
            },
            POperand::Metadata => None,
        }
    };
    for _ in 0..16 {
        let mut changed = false;
        for bb in &ctx.pfunc.blocks {
            for inst in &bb.insts {
                let Some(res) = inst.result else { continue };
                if bases.contains_key(&res) {
                    continue;
                }
                let found = match &inst.kind {
                    InstKind::Gep { ptr, .. }
                    | InstKind::Cast { val: ptr, .. }
                    | InstKind::Freeze { val: ptr, .. } => lookup_op(ptr, &bases, ctx),
                    InstKind::Select {
                        true_val,
                        false_val,
                        ..
                    } => lookup_op(true_val, &bases, ctx)
                        .filter(|b| *b != PtrBase::Null)
                        .or_else(|| lookup_op(false_val, &bases, ctx)),
                    InstKind::Phi { incoming, .. } => incoming
                        .iter()
                        .find_map(|(op, _)| lookup_op(op, &bases, ctx).filter(|b| *b != PtrBase::Null)),
                    _ => None,
                };
                if let Some(b) = found {
                    bases.insert(res, b);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for &(bi, inst_idx, res, _ty, _, is_ptr) in phi_records {
        if !is_ptr {
            continue;
        }
        let base = bases.get(&res).cloned().unwrap_or(PtrBase::Null);
        let off_val = ctx.ir_func.blocks[bi].instructions[inst_idx]
            .result
            .unwrap();
        ctx.val_map.insert(
            res,
            LoweredVal::Ptr(PtrLoc {
                base,
                offset: ByteOff::Dyn(Operand::Value(off_val)),
            }),
        );
    }
    Ok(())
}

fn compute_rpo(func: &PsbFunction) -> Vec<usize> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    if n > 0 {
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((u, idx)) = stack.last_mut() {
            let succs = func.blocks[*u].term.successors();
            if *idx < succs.len() {
                let v = succs[*idx].0 as usize;
                *idx += 1;
                if v < n && !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                postorder.push(*u);
                stack.pop();
            }
        }
    }
    postorder.reverse();
    postorder
}

fn lower_instruction(ctx: &mut LowerCtx<'_>, inst: &Inst) -> Result<(), TranslateError> {
    if let Some(res) = inst.result {
        if ctx.gep_only_i64.contains(&res) {
            return Ok(());
        }
    }
    match &inst.kind {
        InstKind::Alloca { .. } | InstKind::Phi { .. } | InstKind::Fence { .. } => Ok(()),
        InstKind::Gep {
            elem_ty,
            ptr,
            indices,
            ..
        } => {
            let res = inst.result.unwrap();
            let mut loc = ctx.lower_ptr_operand(ptr)?;
            let mut cur_ty = *elem_ty;
            for (i, idx_op) in indices.iter().enumerate() {
                if i == 0 {
                    let (sz, _) = ctx.psb.type_size_align(cur_ty);
                    let delta = scale_index(ctx, idx_op, sz)?;
                    loc.offset = ctx.add_byte_offset(loc.offset, delta);
                } else {
                    match ctx.psb.ty(cur_ty).clone() {
                        LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                            let (sz, _) = ctx.psb.type_size_align(elem);
                            let delta = scale_index(ctx, idx_op, sz)?;
                            loc.offset = ctx.add_byte_offset(loc.offset, delta);
                            cur_ty = elem;
                        }
                        LlvmType::Struct { fields, packed, .. } => {
                            let fi = idx_op
                                .as_const()
                                .and_then(Constant::as_u128)
                                .ok_or_else(|| lower_err("non-constant struct GEP index"))?
                                as usize;
                            let foff = struct_field_offset(ctx.psb, &fields, packed, fi) as i64;
                            loc.offset = ctx.add_byte_offset(loc.offset, ByteOff::Const(foff));
                            cur_ty = fields[fi];
                        }
                        other => {
                            return Err(lower_err(format!("GEP into non-aggregate {other:?}")));
                        }
                    }
                }
            }
            ctx.val_map.insert(res, LoweredVal::Ptr(loc));
            Ok(())
        }
        InstKind::Load { ty, ptr, .. } => {
            let res = inst.result.unwrap();
            let loc = ctx.lower_ptr_operand(ptr)?;
            let val = ctx.load_typed(*ty, &loc)?;
            ctx.val_map.insert(res, LoweredVal::Scalar(val));
            Ok(())
        }
        InstKind::Store { ty, ptr, val, .. } => {
            let loc = ctx.lower_ptr_operand(ptr)?;
            let v = ctx.lower_scalar_operand(val)?;
            ctx.store_typed(*ty, &loc, v)
        }
        InstKind::BinOp {
            op, ty, lhs, rhs, ..
        } => {
            let res = inst.result.unwrap();
            let ir_ty = llvm_ty_to_ir(ctx.psb, *ty)?;
            let l = ctx.lower_scalar_operand(lhs)?;
            let r = ctx.lower_scalar_operand(rhs)?;
            let is_i8 = is_llvm_i8_or_vec(ctx.psb, *ty);
            let out = match op {
                BinOp::FAdd => ctx.emit_val(
                    ir_ty,
                    InstructionKind::FloatBinary {
                        op: FloatBinaryOp::Add,
                        lhs: l,
                        rhs: r,
                    },
                ),
                BinOp::FSub => ctx.emit_val(
                    ir_ty,
                    InstructionKind::FloatBinary {
                        op: FloatBinaryOp::Subtract,
                        lhs: l,
                        rhs: r,
                    },
                ),
                BinOp::FMul => ctx.emit_val(
                    ir_ty,
                    InstructionKind::FloatBinary {
                        op: FloatBinaryOp::Multiply,
                        lhs: l,
                        rhs: r,
                    },
                ),
                BinOp::FDiv => ctx.emit_val(
                    ir_ty,
                    InstructionKind::FloatBinary {
                        op: FloatBinaryOp::Divide,
                        lhs: l,
                        rhs: r,
                    },
                ),
                BinOp::FRem => ctx.emit_val(
                    ir_ty,
                    InstructionKind::FloatBinary {
                        op: FloatBinaryOp::Remainder,
                        lhs: l,
                        rhs: r,
                    },
                ),
                _ => {
                    let iop = match op {
                        BinOp::Add => IntegerBinaryOp::Add,
                        BinOp::Sub => IntegerBinaryOp::Subtract,
                        BinOp::Mul => IntegerBinaryOp::Multiply,
                        BinOp::UDiv => IntegerBinaryOp::DivideUnsigned,
                        BinOp::SDiv => IntegerBinaryOp::DivideSigned,
                        BinOp::URem => IntegerBinaryOp::RemainderUnsigned,
                        BinOp::SRem => IntegerBinaryOp::RemainderSigned,
                        BinOp::Shl => IntegerBinaryOp::ShiftLeft,
                        BinOp::LShr => IntegerBinaryOp::ShiftRightLogical,
                        BinOp::AShr => IntegerBinaryOp::ShiftRightArithmetic,
                        BinOp::And => IntegerBinaryOp::And,
                        BinOp::Or => IntegerBinaryOp::Or,
                        BinOp::Xor => IntegerBinaryOp::Xor,
                        _ => unreachable!(),
                    };
                    let (lhs_v, rhs_v) = if is_i8
                        && matches!(op, BinOp::SDiv | BinOp::SRem | BinOp::AShr)
                    {
                        (sext_i8_in_u32(ctx, l, &ir_ty), sext_i8_in_u32(ctx, r, &ir_ty))
                    } else if is_i8
                        && matches!(op, BinOp::UDiv | BinOp::URem | BinOp::LShr)
                    {
                        (mask_i8_in_u32(ctx, l, &ir_ty), mask_i8_in_u32(ctx, r, &ir_ty))
                    } else {
                        (l, r)
                    };
                    let raw = ctx.emit_val(
                        ir_ty.clone(),
                        InstructionKind::IntegerBinary {
                            op: iop,
                            lhs: lhs_v,
                            rhs: rhs_v,
                        },
                    );
                    if is_i8 {
                        mask_i8_in_u32(ctx, raw, &ir_ty)
                    } else {
                        raw
                    }
                }
            };
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::UnOp { op, ty, val, .. } => {
            let res = inst.result.unwrap();
            let ir_ty = llvm_ty_to_ir(ctx.psb, *ty)?;
            let v = ctx.lower_scalar_operand(val)?;
            let out = match op {
                UnOp::FNeg => ctx.emit_val(
                    ir_ty,
                    InstructionKind::FloatUnary {
                        op: FloatUnaryOp::Negate,
                        value: v,
                    },
                ),
            };
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::Cast { op, dst_ty, val } => {
            let res = inst.result.unwrap();
            if ctx.psb.ty(*dst_ty).is_pointer()
                && val.ty(ctx.pfunc).is_some_and(|t| ctx.psb.ty(t).is_pointer())
            {
                let loc = ctx.lower_ptr_operand(val)?;
                ctx.val_map.insert(res, LoweredVal::Ptr(loc));
                return Ok(());
            }
            let src_llvm_ty = val
                .ty(ctx.pfunc)
                .ok_or_else(|| lower_err("cast operand missing type"))?;
            let dst_ir = llvm_ty_to_ir(ctx.psb, *dst_ty)?;
            let v = ctx.lower_scalar_operand(val)?;
            let src_ir = ctx.operand_ty(&v);
            let out = lower_cast(ctx, *op, src_llvm_ty, *dst_ty, v, &src_ir, &dst_ir)?;
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::ICmp {
            pred,
            ty,
            lhs,
            rhs,
        } => {
            let res = inst.result.unwrap();
            let src_ty = lhs
                .ty(ctx.pfunc)
                .unwrap_or(*ty);
            let mut l = ctx.lower_scalar_operand(lhs)?;
            let mut r = ctx.lower_scalar_operand(rhs)?;
            let ir_op_ty = ctx.operand_ty(&l);
            // If comparing Bool (i1), convert to u32 so IntegerCompare is well-typed.
            if is_bool_or_bool_vec(&ir_op_ty) {
                let u32_shape = bool_to_u32_shape(&ir_op_ty);
                l = ctx.emit_val(
                    u32_shape.clone(),
                    InstructionKind::Convert {
                        op: ConvertOp::ZeroExtend,
                        value: l,
                    },
                );
                r = ctx.emit_val(
                    u32_shape,
                    InstructionKind::Convert {
                        op: ConvertOp::ZeroExtend,
                        value: r,
                    },
                );
            } else if is_llvm_i8_or_vec(ctx.psb, src_ty) {
                let signed = matches!(
                    pred,
                    ICmpPred::Sgt | ICmpPred::Sge | ICmpPred::Slt | ICmpPred::Sle
                );
                if signed {
                    l = sext_i8_in_u32(ctx, l, &ir_op_ty);
                    r = sext_i8_in_u32(ctx, r, &ir_op_ty);
                } else {
                    l = mask_i8_in_u32(ctx, l, &ir_op_ty);
                    r = mask_i8_in_u32(ctx, r, &ir_op_ty);
                }
            }
            let bool_ty = match ctx.operand_ty(&l) {
                Type::Vector { lanes, .. } => Type::Vector {
                    element: Box::new(Type::Bool),
                    lanes,
                },
                _ => Type::Bool,
            };
            let p = match pred {
                ICmpPred::Eq => IntegerPredicate::Equal,
                ICmpPred::Ne => IntegerPredicate::NotEqual,
                ICmpPred::Ugt => IntegerPredicate::UnsignedGreaterThan,
                ICmpPred::Uge => IntegerPredicate::UnsignedGreaterEqual,
                ICmpPred::Ult => IntegerPredicate::UnsignedLessThan,
                ICmpPred::Ule => IntegerPredicate::UnsignedLessEqual,
                ICmpPred::Sgt => IntegerPredicate::SignedGreaterThan,
                ICmpPred::Sge => IntegerPredicate::SignedGreaterEqual,
                ICmpPred::Slt => IntegerPredicate::SignedLessThan,
                ICmpPred::Sle => IntegerPredicate::SignedLessEqual,
            };
            let out = ctx.emit_val(
                bool_ty,
                InstructionKind::IntegerCompare {
                    predicate: p,
                    lhs: l,
                    rhs: r,
                },
            );
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::FCmp { pred, lhs, rhs, .. } => {
            let res = inst.result.unwrap();
            let l = ctx.lower_scalar_operand(lhs)?;
            let r = ctx.lower_scalar_operand(rhs)?;
            let bool_ty = match ctx.operand_ty(&l) {
                Type::Vector { lanes, .. } => Type::Vector {
                    element: Box::new(Type::Bool),
                    lanes,
                },
                _ => Type::Bool,
            };
            let out = match pred {
                FCmpPred::False => zero_operand(&bool_ty),
                FCmpPred::True => match &bool_ty {
                    Type::Vector { lanes, .. } => Operand::Composite {
                        ty: bool_ty.clone(),
                        elements: vec![Operand::Bool(true); usize::from(*lanes)],
                    },
                    _ => Operand::Bool(true),
                },
                _ => {
                    let p = match pred {
                        FCmpPred::Oeq => FloatPredicate::OrderedEqual,
                        FCmpPred::One => FloatPredicate::OrderedNotEqual,
                        FCmpPred::Olt => FloatPredicate::OrderedLessThan,
                        FCmpPred::Ole => FloatPredicate::OrderedLessEqual,
                        FCmpPred::Ogt => FloatPredicate::OrderedGreaterThan,
                        FCmpPred::Oge => FloatPredicate::OrderedGreaterEqual,
                        FCmpPred::Ord => FloatPredicate::Ordered,
                        FCmpPred::Uno => FloatPredicate::Unordered,
                        FCmpPred::Ueq => FloatPredicate::UnorderedEqual,
                        FCmpPred::Une => FloatPredicate::UnorderedNotEqual,
                        FCmpPred::Ult => FloatPredicate::UnorderedLessThan,
                        FCmpPred::Ule => FloatPredicate::UnorderedLessEqual,
                        FCmpPred::Ugt => FloatPredicate::UnorderedGreaterThan,
                        FCmpPred::Uge => FloatPredicate::UnorderedGreaterEqual,
                        FCmpPred::False | FCmpPred::True => unreachable!(),
                    };
                    ctx.emit_val(
                        bool_ty,
                        InstructionKind::FloatCompare {
                            predicate: p,
                            lhs: l,
                            rhs: r,
                        },
                    )
                }
            };
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::Select {
            ty,
            cond,
            true_val,
            false_val,
        } => {
            let res = inst.result.unwrap();
            let c = ctx.lower_scalar_operand(cond)?;
            if ctx.psb.ty(*ty).is_pointer() {
                let tp = ctx.lower_ptr_operand(true_val)?;
                let fp = ctx.lower_ptr_operand(false_val)?;
                if tp.base == fp.base {
                    let to = ctx.byte_off_to_u32(&tp.offset);
                    let fo = ctx.byte_off_to_u32(&fp.offset);
                    let sel = ctx.emit_val(
                        Type::u32(),
                        InstructionKind::Select {
                            condition: c,
                            on_true: to,
                            on_false: fo,
                        },
                    );
                    ctx.val_map.insert(
                        res,
                        LoweredVal::Ptr(PtrLoc {
                            base: tp.base,
                            offset: ByteOff::Dyn(sel),
                        }),
                    );
                    return Ok(());
                }
                return Err(lower_err(
                    "pointer select between distinct buffer/alloca bases is unsupported",
                ));
            }
            let ir_ty = llvm_ty_to_ir(ctx.psb, *ty)?;
            let tv = ctx.lower_scalar_operand(true_val)?;
            let fv = ctx.lower_scalar_operand(false_val)?;
            let out = ctx.emit_val(
                ir_ty,
                InstructionKind::Select {
                    condition: c,
                    on_true: tv,
                    on_false: fv,
                },
            );
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::ExtractElement { ty, vec, idx } => {
            let res = inst.result.unwrap();
            let ir_ty = llvm_ty_to_ir(ctx.psb, *ty)?;
            let v = ctx.lower_scalar_operand(vec)?;
            let out = if !matches!(ctx.operand_ty(&v), Type::Vector { .. }) {
                v
            } else if let Some(c) = idx.as_const().and_then(Constant::as_u128) {
                ctx.emit_val(
                    ir_ty,
                    InstructionKind::CompositeExtract {
                        composite: v,
                        index: c as u32,
                    },
                )
            } else {
                let i = ctx.eval_index_u32(idx)?;
                ctx.emit_val(
                    ir_ty,
                    InstructionKind::VectorExtractDynamic {
                        vector: v,
                        index: i,
                    },
                )
            };
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::InsertElement { ty, vec, elem, idx } => {
            let res = inst.result.unwrap();
            let ir_ty = llvm_ty_to_ir(ctx.psb, *ty)?;
            let v = ctx.lower_scalar_operand(vec)?;
            let e = ctx.lower_scalar_operand(elem)?;
            let out = if !matches!(ir_ty, Type::Vector { .. }) {
                e
            } else if let Some(c) = idx.as_const().and_then(Constant::as_u128) {
                ctx.emit_val(
                    ir_ty,
                    InstructionKind::CompositeInsert {
                        composite: v,
                        object: e,
                        index: c as u32,
                    },
                )
            } else {
                let i = ctx.eval_index_u32(idx)?;
                ctx.emit_val(
                    ir_ty,
                    InstructionKind::VectorInsertDynamic {
                        vector: v,
                        object: e,
                        index: i,
                    },
                )
            };
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::ShuffleVector { ty, v1, v2, mask } => {
            let res = inst.result.unwrap();
            let ir_ty = llvm_ty_to_ir(ctx.psb, *ty)?;
            let a = ctx.lower_scalar_operand(v1)?;
            let b = ctx.lower_scalar_operand(v2)?;
            let a_ty = ctx.operand_ty(&a);
            let b_ty = ctx.operand_ty(&b);
            let a_is_vec = matches!(a_ty, Type::Vector { .. });
            let b_is_vec = matches!(b_ty, Type::Vector { .. });
            let a_lanes = match &a_ty {
                Type::Vector { lanes, .. } => u32::from(*lanes),
                _ => 1,
            };
            let components: Vec<u32> = mask
                .iter()
                .map(|&m| if m < 0 { 0u32 } else { m as u32 })
                .collect();
            let out = if components.len() == 1 {
                let idx = components[0];
                if idx < a_lanes {
                    if a_is_vec {
                        ctx.emit_val(
                            ir_ty,
                            InstructionKind::CompositeExtract {
                                composite: a,
                                index: idx,
                            },
                        )
                    } else {
                        a
                    }
                } else if b_is_vec {
                    ctx.emit_val(
                        ir_ty,
                        InstructionKind::CompositeExtract {
                            composite: b,
                            index: idx - a_lanes,
                        },
                    )
                } else {
                    b
                }
            } else if !a_is_vec || !b_is_vec {
                let elem_ty = match &ir_ty {
                    Type::Vector { element, .. } => (**element).clone(),
                    other => other.clone(),
                };
                let mut elements = Vec::with_capacity(components.len());
                for &idx in &components {
                    let el = if idx < a_lanes {
                        if a_is_vec {
                            ctx.emit_val(
                                elem_ty.clone(),
                                InstructionKind::CompositeExtract {
                                    composite: a.clone(),
                                    index: idx,
                                },
                            )
                        } else {
                            a.clone()
                        }
                    } else if b_is_vec {
                        ctx.emit_val(
                            elem_ty.clone(),
                            InstructionKind::CompositeExtract {
                                composite: b.clone(),
                                index: idx - a_lanes,
                            },
                        )
                    } else {
                        b.clone()
                    };
                    elements.push(el);
                }
                let mut acc = Operand::Undef(ir_ty.clone());
                for (lane, el) in elements.into_iter().enumerate() {
                    acc = ctx.emit_val(
                        ir_ty.clone(),
                        InstructionKind::CompositeInsert {
                            composite: acc,
                            object: el,
                            index: lane as u32,
                        },
                    );
                }
                acc
            } else {
                ctx.emit_val(
                    ir_ty,
                    InstructionKind::VectorShuffle {
                        first: a,
                        second: b,
                        components,
                    },
                )
            };
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::ExtractValue { agg, indices, .. } => {
            let res = inst.result.unwrap();
            let mut cur = ctx.lower_scalar_operand(agg)?;
            for &idx in indices {
                let next_ty = match ctx.operand_ty(&cur) {
                    Type::Struct(s) => s.fields[idx as usize].ty.clone(),
                    Type::Array { element, .. } | Type::Vector { element, .. } => *element,
                    other => return Err(lower_err(format!("extractvalue on {other:?}"))),
                };
                cur = ctx.emit_val(
                    next_ty,
                    InstructionKind::CompositeExtract {
                        composite: cur,
                        index: idx,
                    },
                );
            }
            ctx.val_map.insert(res, LoweredVal::Scalar(cur));
            Ok(())
        }
        InstKind::InsertValue {
            agg, elem, indices, ..
        } => {
            let res = inst.result.unwrap();
            let base = ctx.lower_scalar_operand(agg)?;
            let val = ctx.lower_scalar_operand(elem)?;
            let out = insert_value_recursive(ctx, base, val, indices)?;
            ctx.val_map.insert(res, LoweredVal::Scalar(out));
            Ok(())
        }
        InstKind::Freeze { val, .. } => {
            let res = inst.result.unwrap();
            if val.ty(ctx.pfunc).is_some_and(|t| ctx.psb.ty(t).is_pointer()) {
                let loc = ctx.lower_ptr_operand(val)?;
                ctx.val_map.insert(res, LoweredVal::Ptr(loc));
            } else {
                let v = ctx.lower_scalar_operand(val)?;
                ctx.val_map.insert(res, LoweredVal::Scalar(v));
            }
            Ok(())
        }
        InstKind::Call {
            callee,
            ret_ty,
            args,
            ..
        } => lower_call(ctx, inst.result, callee, *ret_ty, args),
        other => Err(lower_err(format!(
            "unsupported LLVM instruction in graphics shader: {other:?}"
        ))),
    }
}

fn insert_value_recursive(
    ctx: &mut LowerCtx<'_>,
    agg: Operand,
    val: Operand,
    indices: &[u32],
) -> Result<Operand, TranslateError> {
    let agg_ty = ctx.operand_ty(&agg);
    match indices {
        [idx] => Ok(ctx.emit_val(
            agg_ty,
            InstructionKind::CompositeInsert {
                composite: agg,
                object: val,
                index: *idx,
            },
        )),
        [first, rest @ ..] => {
            let sub_ty = match &agg_ty {
                Type::Struct(s) => s.fields[*first as usize].ty.clone(),
                Type::Array { element, .. } | Type::Vector { element, .. } => (**element).clone(),
                other => return Err(lower_err(format!("insertvalue on {other:?}"))),
            };
            let sub = ctx.emit_val(
                sub_ty,
                InstructionKind::CompositeExtract {
                    composite: agg.clone(),
                    index: *first,
                },
            );
            let updated_sub = insert_value_recursive(ctx, sub, val, rest)?;
            Ok(ctx.emit_val(
                agg_ty,
                InstructionKind::CompositeInsert {
                    composite: agg,
                    object: updated_sub,
                    index: *first,
                },
            ))
        }
        [] => Ok(val),
    }
}

fn scale_index(ctx: &mut LowerCtx<'_>, idx_op: &POperand, stride: u64) -> Result<ByteOff, TranslateError> {
    if stride == 0 {
        return Ok(ByteOff::Const(0));
    }
    if let Some(c) = idx_op.as_const().and_then(Constant::as_u128) {
        return Ok(ByteOff::Const((c as i64).wrapping_mul(stride as i64)));
    }
    let idx_u32 = ctx.eval_index_u32(idx_op)?;
    if stride == 1 {
        return Ok(ByteOff::Dyn(idx_u32));
    }
    let prod = ctx.emit_val(
        Type::u32(),
        InstructionKind::IntegerBinary {
            op: IntegerBinaryOp::Multiply,
            lhs: idx_u32,
            rhs: Operand::u32(stride as u32),
        },
    );
    Ok(ByteOff::Dyn(prod))
}

fn lower_cast(
    ctx: &mut LowerCtx<'_>,
    op: CastOp,
    src_llvm: TypeId,
    dst_llvm: TypeId,
    v: Operand,
    src_ir: &Type,
    dst_ir: &Type,
) -> Result<Operand, TranslateError> {
    let src_i8 = is_llvm_i8_or_vec(ctx.psb, src_llvm);
    let dst_i8 = is_llvm_i8_or_vec(ctx.psb, dst_llvm);
    match op {
        CastOp::ZExt => {
            if src_i8 && *dst_ir == *src_ir {
                return Ok(mask_i8_in_u32(ctx, v, dst_ir));
            }
            if *src_ir == *dst_ir {
                return Ok(v);
            }
            let src_val = if src_i8 {
                mask_i8_in_u32(ctx, v, src_ir)
            } else {
                v
            };
            Ok(ctx.emit_val(
                dst_ir.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::ZeroExtend,
                    value: src_val,
                },
            ))
        }
        CastOp::SExt => {
            if src_i8 && *dst_ir == *src_ir {
                return Ok(sext_i8_in_u32(ctx, v, dst_ir));
            }
            if dst_i8 && is_bool_or_bool_vec(src_ir) {
                let s = ctx.emit_val(
                    dst_ir.clone(),
                    InstructionKind::Convert {
                        op: ConvertOp::SignExtend,
                        value: v,
                    },
                );
                return Ok(mask_i8_in_u32(ctx, s, dst_ir));
            }
            if *src_ir == *dst_ir {
                return Ok(v);
            }
            let src_val = if src_i8 {
                sext_i8_in_u32(ctx, v, src_ir)
            } else {
                v
            };
            Ok(ctx.emit_val(
                dst_ir.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::SignExtend,
                    value: src_val,
                },
            ))
        }
        CastOp::Trunc => {
            if dst_i8 && *src_ir == *dst_ir {
                return Ok(mask_i8_in_u32(ctx, v, dst_ir));
            }
            if is_bool_or_bool_vec(dst_ir) {
                let one = splat_u32_like(src_ir, 1);
                let zero = splat_u32_like(src_ir, 0);
                let bit = ctx.emit_val(
                    src_ir.clone(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::And,
                        lhs: v,
                        rhs: one,
                    },
                );
                return Ok(ctx.emit_val(
                    dst_ir.clone(),
                    InstructionKind::IntegerCompare {
                        predicate: IntegerPredicate::NotEqual,
                        lhs: bit,
                        rhs: zero,
                    },
                ));
            }
            if *src_ir == *dst_ir {
                return Ok(v);
            }
            Ok(ctx.emit_val(
                dst_ir.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::IntegerTruncate,
                    value: v,
                },
            ))
        }
        CastOp::UIToFP => {
            let src_val = if src_i8 {
                mask_i8_in_u32(ctx, v, src_ir)
            } else {
                v
            };
            Ok(ctx.emit_val(
                dst_ir.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::UnsignedToFloat,
                    value: src_val,
                },
            ))
        }
        CastOp::SIToFP => {
            let src_val = if src_i8 {
                sext_i8_in_u32(ctx, v, src_ir)
            } else {
                v
            };
            Ok(ctx.emit_val(
                dst_ir.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::SignedToFloat,
                    value: src_val,
                },
            ))
        }
        CastOp::FPToUI => {
            let raw = ctx.emit_val(
                dst_ir.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::FloatToUnsigned,
                    value: v,
                },
            );
            Ok(if dst_i8 {
                mask_i8_in_u32(ctx, raw, dst_ir)
            } else {
                raw
            })
        }
        CastOp::FPToSI => {
            let raw = ctx.emit_val(
                dst_ir.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::FloatToSigned,
                    value: v,
                },
            );
            Ok(if dst_i8 {
                mask_i8_in_u32(ctx, raw, dst_ir)
            } else {
                raw
            })
        }
        CastOp::FPTrunc | CastOp::FPExt => {
            if *src_ir == *dst_ir {
                Ok(v)
            } else {
                Ok(ctx.emit_val(
                    dst_ir.clone(),
                    InstructionKind::Convert {
                        op: ConvertOp::FloatResize,
                        value: v,
                    },
                ))
            }
        }
        CastOp::BitCast => {
            // Clang lowers `all`/`any` on `<N x i1>` into `bitcast <N x i1> %v to iN`.
            if let (
                LlvmType::Vector { elem, lanes },
                LlvmType::Integer(bits),
            ) = (ctx.psb.ty(src_llvm), ctx.psb.ty(dst_llvm))
            {
                if matches!(ctx.psb.ty(*elem), LlvmType::Integer(1)) && *lanes == *bits && *lanes <= 32 {
                    let mut acc = Operand::u32(0);
                    for lane in 0..*lanes {
                        let b = ctx.emit_val(
                            Type::Bool,
                            InstructionKind::CompositeExtract {
                                composite: v.clone(),
                                index: lane,
                            },
                        );
                        let bit = ctx.emit_val(
                            Type::u32(),
                            InstructionKind::Convert {
                                op: ConvertOp::ZeroExtend,
                                value: b,
                            },
                        );
                        let shifted = if lane == 0 {
                            bit
                        } else {
                            ctx.emit_val(
                                Type::u32(),
                                InstructionKind::IntegerBinary {
                                    op: IntegerBinaryOp::ShiftLeft,
                                    lhs: bit,
                                    rhs: Operand::u32(lane),
                                },
                            )
                        };
                        acc = if lane == 0 {
                            shifted
                        } else {
                            ctx.emit_val(
                                Type::u32(),
                                InstructionKind::IntegerBinary {
                                    op: IntegerBinaryOp::Or,
                                    lhs: acc,
                                    rhs: shifted,
                                },
                            )
                        };
                    }
                    return Ok(acc);
                }
            }
            if *src_ir == *dst_ir {
                Ok(v)
            } else {
                Ok(ctx.emit_val(
                    dst_ir.clone(),
                    InstructionKind::Convert {
                        op: ConvertOp::Bitcast,
                        value: v,
                    },
                ))
            }
        }
        CastOp::AddrSpaceCast => Ok(v),
        other => Err(lower_err(format!("unsupported LLVM cast {other:?}"))),
    }
}

fn emit_return_terminator(ctx: &mut LowerCtx<'_>) -> Terminator {
    if ctx.output_locals.is_empty() {
        Terminator::Return(None)
    } else if !ctx.desc.returns_struct && ctx.output_locals.len() == 1 {
        let (local_ptr, ty) = ctx.output_locals[0].clone();
        let loaded = ctx.emit_val(
            ty,
            InstructionKind::Load {
                pointer: Operand::Value(local_ptr),
            },
        );
        Terminator::Return(Some(loaded))
    } else {
        let ret_ty = ctx.ir_func.result.clone();
        let mut acc = Operand::Undef(ret_ty.clone());
        let locals = ctx.output_locals.clone();
        for (i, (local_ptr, ty)) in locals.into_iter().enumerate() {
            let loaded = ctx.emit_val(
                ty,
                InstructionKind::Load {
                    pointer: Operand::Value(local_ptr),
                },
            );
            acc = ctx.emit_val(
                ret_ty.clone(),
                InstructionKind::CompositeInsert {
                    composite: acc,
                    object: loaded,
                    index: i as u32,
                },
            );
        }
        Terminator::Return(Some(acc))
    }
}

fn lower_terminator(
    ctx: &mut LowerCtx<'_>,
    term: &PTerminator,
    shared_ret_bb: Option<BlockId>,
) -> Result<(), TranslateError> {
    let ir_term = match term {
        PTerminator::Br(b) => Terminator::Branch(BlockId(b.0)),
        PTerminator::CondBr {
            cond,
            true_bb,
            false_bb,
        } => {
            let c = ctx.lower_scalar_operand(cond)?;
            Terminator::CondBranch {
                condition: c,
                true_block: BlockId(true_bb.0),
                false_block: BlockId(false_bb.0),
            }
        }
        PTerminator::Ret(_) => match shared_ret_bb {
            Some(ret_id) => Terminator::Branch(ret_id),
            None => emit_return_terminator(ctx),
        },
        PTerminator::Unreachable => Terminator::Unreachable,
        PTerminator::Switch { .. } => unreachable!("switches desugared before lowering"),
    };
    ctx.ir_func.blocks[ctx.cur_block].terminator = ir_term;
    Ok(())
}

fn is_llvm_i8_or_vec(psb: &PsbModule, ty: TypeId) -> bool {
    match psb.ty(ty) {
        LlvmType::Integer(8) => true,
        LlvmType::Vector { elem, .. } => matches!(psb.ty(*elem), LlvmType::Integer(8)),
        _ => false,
    }
}

fn is_bool_or_bool_vec(ty: &Type) -> bool {
    matches!(ty, Type::Bool)
        || matches!(ty, Type::Vector { element, .. } if **element == Type::Bool)
}

fn bool_to_u32_shape(ty: &Type) -> Type {
    match ty {
        Type::Vector { lanes, .. } => Type::Vector {
            element: Box::new(Type::u32()),
            lanes: *lanes,
        },
        _ => Type::u32(),
    }
}

fn splat_u32_like(ty: &Type, val: u32) -> Operand {
    match ty {
        Type::Vector { lanes, .. } => Operand::Composite {
            ty: ty.clone(),
            elements: vec![Operand::u32(val); usize::from(*lanes)],
        },
        _ => Operand::Integer {
            ty: ty.clone(),
            value: u64::from(val),
        },
    }
}

fn mask_i8_in_u32(ctx: &mut LowerCtx<'_>, v: Operand, ty: &Type) -> Operand {
    let mask = splat_u32_like(ty, 0xff);
    ctx.emit_val(
        ty.clone(),
        InstructionKind::IntegerBinary {
            op: IntegerBinaryOp::And,
            lhs: v,
            rhs: mask,
        },
    )
}

fn sext_i8_in_u32(ctx: &mut LowerCtx<'_>, v: Operand, ty: &Type) -> Operand {
    let sh = splat_u32_like(ty, 24);
    let up = ctx.emit_val(
        ty.clone(),
        InstructionKind::IntegerBinary {
            op: IntegerBinaryOp::ShiftLeft,
            lhs: v,
            rhs: sh.clone(),
        },
    );
    ctx.emit_val(
        ty.clone(),
        InstructionKind::IntegerBinary {
            op: IntegerBinaryOp::ShiftRightArithmetic,
            lhs: up,
            rhs: sh,
        },
    )
}
