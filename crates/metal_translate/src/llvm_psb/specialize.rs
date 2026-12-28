//! Metal `[[function_constant(N)]]` specialization, constant propagation, and
//! dead-branch elimination for [`PsbModule`] before call-site merging and
//! SPIR-V emission.

use std::collections::{HashMap, HashSet, VecDeque};

use super::ir::{
    BinOp, BlockId, Callee, CastOp, Constant, GlobalId, ICmpPred, InstKind, LlvmType, Operand,
    PsbFunction, PsbModule, Terminator, TypeId, ValueId,
};
use super::spirv::memory::{compute_const_gep_bytes, serialize_constant_bytes};
use crate::specialize::{ConstantValue, layout};
use crate::{Diagnostic, FunctionConstantValues, Phase, TranslateError};

fn spec_err(msg: impl Into<String>) -> TranslateError {
    TranslateError::one(Diagnostic::new(Phase::Specialization, msg))
}

/// Validate that every supplied value in `values` matching a declared function
/// constant in `module` has a compatible `MTLDataType`.
pub fn validate_psb_constants(
    module: &PsbModule,
    values: &FunctionConstantValues,
) -> Result<(), TranslateError> {
    for fc in &module.function_constants {
        if let Some(val) = values.get(fc.index, &fc.name) {
            let _ = decode_fc_constant(module, fc.value_ty, val, &fc.name, fc.index)?;
        }
    }
    Ok(())
}

/// Specialize `module` in place with `values`:
/// 1. Replace every declared function-constant `GlobalVar`'s initializer with
///    the decoded `Constant` (or zero-initializer when omitted).
/// 2. Fold `is_function_constant_defined(fc)`, direct/GEP loads from function
///    constants, constant integer/bool/select/cast/phi expressions, and
///    constant `CondBr`/`Switch` terminators, pruning unreachable blocks and
///    dead calls before `merge_call_sites` and SPIR-V emission.
pub fn specialize_psb_module(
    module: &mut PsbModule,
    values: &FunctionConstantValues,
) -> Result<(), TranslateError> {
    let mut fc_bytes: HashMap<GlobalId, Vec<u8>> =
        HashMap::with_capacity(module.function_constants.len());
    let mut defined_fcs: HashSet<GlobalId> = HashSet::new();

    // Clone metadata list up front so we can mutate `module.globals`.
    let fcs = module.function_constants.clone();
    for fc in &fcs {
        let constant = if let Some(val) = values.get(fc.index, &fc.name) {
            let decoded = decode_fc_constant(module, fc.value_ty, val, &fc.name, fc.index)?;
            defined_fcs.insert(fc.global);
            decoded
        } else {
            Constant::Null(fc.value_ty)
        };
        let mut bytes = Vec::new();
        serialize_constant_bytes(module, &constant, fc.value_ty, &mut bytes);
        let g = &mut module.globals[fc.global.0 as usize];
        g.initializer = Some(constant);
        g.is_external = false;
        fc_bytes.insert(fc.global, bytes);
    }

    let has_is_defined_decl = module
        .functions
        .iter()
        .any(|f| f.name == "__rosemary_is_fc_defined");
    if fc_bytes.is_empty() && !has_is_defined_decl {
        return Ok(());
    }

    let i1_ty = module.get_or_intern_type(LlvmType::Integer(1));
    let func_names: Vec<String> = module.functions.iter().map(|f| f.name.clone()).collect();
    let types = module.types.clone();

    // Temporarily snapshot module layout metadata for read-only size/GEP queries.
    let layout_view = PsbModule {
        triple: module.triple.clone(),
        datalayout: module.datalayout.clone(),
        types,
        globals: Vec::new(),
        functions: Vec::new(),
        function_constants: Vec::new(),
    };

    for func in &mut module.functions {
        if func.is_declaration {
            continue;
        }
        specialize_function(
            &layout_view,
            &func_names,
            func,
            &fc_bytes,
            &defined_fcs,
            i1_ty,
        );
    }

    Ok(())
}

fn decode_fc_constant(
    module: &PsbModule,
    value_ty: TypeId,
    val: &ConstantValue,
    name: &str,
    index: u32,
) -> Result<Constant, TranslateError> {
    let Some((scalar_enc, scalar_size, lanes)) = layout(val.data_type) else {
        return Err(spec_err(format!(
            "function constant {name} (index {index}) given unsupported MTLDataType {}",
            val.data_type
        )));
    };
    let is_bool = scalar_enc == "b";
    let is_float = scalar_enc == "f" || scalar_enc == "Dh";

    let decode_scalar = |ty: TypeId, slice: &[u8]| -> Result<Constant, TranslateError> {
        match module.ty(ty) {
            LlvmType::Integer(bits) => {
                let expected_bytes = (*bits as usize).div_ceil(8);
                if is_float || scalar_size != expected_bytes || slice.len() < scalar_size {
                    return Err(spec_err(format!(
                        "function constant {name} (index {index}) expects i{bits} ({expected_bytes}B), got MTLDataType {}",
                        val.data_type
                    )));
                }
                let mut raw = [0u8; 8];
                raw[..scalar_size].copy_from_slice(&slice[..scalar_size]);
                let num = u64::from_le_bytes(raw);
                let value = if is_bool {
                    u128::from(num != 0)
                } else {
                    mask_u128(u128::from(num), *bits)
                };
                Ok(Constant::Int { ty, value })
            }
            LlvmType::Half => {
                if scalar_enc != "Dh" || slice.len() < 2 {
                    return Err(spec_err(format!(
                        "function constant {name} (index {index}) expects half, got MTLDataType {}",
                        val.data_type
                    )));
                }
                let bits = u16::from_le_bytes([slice[0], slice[1]]);
                Ok(Constant::Float {
                    ty,
                    bits: u64::from(bits),
                })
            }
            LlvmType::Float => {
                if scalar_enc != "f" || slice.len() < 4 {
                    return Err(spec_err(format!(
                        "function constant {name} (index {index}) expects float, got MTLDataType {}",
                        val.data_type
                    )));
                }
                let bits = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                Ok(Constant::Float {
                    ty,
                    bits: u64::from(bits),
                })
            }
            other => Err(spec_err(format!(
                "function constant {name} (index {index}) has unsupported LLVM type {other:?}"
            ))),
        }
    };

    match module.ty(value_ty) {
        LlvmType::Vector {
            elem,
            lanes: ty_lanes,
        } => {
            if lanes != *ty_lanes as usize {
                return Err(spec_err(format!(
                    "function constant {name} (index {index}) expects {ty_lanes}-lane vector, got {lanes} lanes (MTLDataType {})",
                    val.data_type
                )));
            }
            let mut elements = Vec::with_capacity(lanes);
            for lane in 0..lanes {
                let start = lane * scalar_size;
                let end = start + scalar_size;
                let slice = val.bytes.get(start..end).ok_or_else(|| {
                    spec_err(format!(
                        "function constant {name} (index {index}) truncated value bytes"
                    ))
                })?;
                elements.push(decode_scalar(*elem, slice)?);
            }
            Ok(Constant::Aggregate {
                ty: value_ty,
                elements,
            })
        }
        _ => {
            if lanes != 1 {
                return Err(spec_err(format!(
                    "function constant {name} (index {index}) expects scalar, got {lanes}-lane vector (MTLDataType {})",
                    val.data_type
                )));
            }
            decode_scalar(value_ty, &val.bytes)
        }
    }
}

fn read_constant_from_bytes(
    layout_view: &PsbModule,
    ty: TypeId,
    bytes: &[u8],
    offset: usize,
) -> Option<Constant> {
    match layout_view.ty(ty) {
        LlvmType::Integer(bits) if (1..=64).contains(bits) => {
            let size = (*bits as usize).div_ceil(8);
            let slice = bytes.get(offset..offset.checked_add(size)?)?;
            let mut raw = [0u8; 8];
            raw[..size].copy_from_slice(slice);
            let value = mask_u128(u128::from(u64::from_le_bytes(raw)), *bits);
            Some(Constant::Int { ty, value })
        }
        LlvmType::Half => {
            let slice = bytes.get(offset..offset.checked_add(2)?)?;
            let bits = u16::from_le_bytes([slice[0], slice[1]]);
            Some(Constant::Float {
                ty,
                bits: u64::from(bits),
            })
        }
        LlvmType::Float => {
            let slice = bytes.get(offset..offset.checked_add(4)?)?;
            let bits = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            Some(Constant::Float {
                ty,
                bits: u64::from(bits),
            })
        }
        LlvmType::Double => {
            let slice = bytes.get(offset..offset.checked_add(8)?)?;
            let bits = u64::from_le_bytes(slice.try_into().ok()?);
            Some(Constant::Float { ty, bits })
        }
        LlvmType::Vector { elem, lanes } if (1..=4).contains(lanes) => {
            let (elem_size, _) = layout_view.type_size_align(*elem);
            let elem_size = elem_size as usize;
            let mut elements = Vec::with_capacity(*lanes as usize);
            for lane in 0..(*lanes as usize) {
                let c = read_constant_from_bytes(
                    layout_view,
                    *elem,
                    bytes,
                    offset.checked_add(lane.checked_mul(elem_size)?)?,
                )?;
                elements.push(c);
            }
            Some(Constant::Aggregate { ty, elements })
        }
        _ => None,
    }
}

fn resolve_const_fc_ptr(
    layout_view: &PsbModule,
    c: &Constant,
    fc_bytes: &HashMap<GlobalId, Vec<u8>>,
) -> Option<(GlobalId, i64)> {
    match c {
        Constant::GlobalRef { global, .. } => fc_bytes.contains_key(global).then_some((*global, 0)),
        Constant::ConstGep {
            elem_ty,
            base,
            indices,
            ..
        } => {
            let (gid, base_off) = resolve_const_fc_ptr(layout_view, base, fc_bytes)?;
            let delta = compute_const_gep_bytes(layout_view, *elem_ty, indices);
            Some((gid, base_off.wrapping_add(delta)))
        }
        Constant::ConstCast { val, .. } => resolve_const_fc_ptr(layout_view, val, fc_bytes),
        _ => None,
    }
}

fn resolve_fc_ptr(
    layout_view: &PsbModule,
    op: &Operand,
    fc_bytes: &HashMap<GlobalId, Vec<u8>>,
    value_ptrs: &HashMap<ValueId, (GlobalId, i64)>,
) -> Option<(GlobalId, i64)> {
    match op {
        Operand::Const(c) => resolve_const_fc_ptr(layout_view, c, fc_bytes),
        Operand::Value(v) => value_ptrs.get(v).copied(),
        Operand::Metadata => None,
    }
}

fn specialize_function(
    layout_view: &PsbModule,
    func_names: &[String],
    func: &mut PsbFunction,
    fc_bytes: &HashMap<GlobalId, Vec<u8>>,
    defined_fcs: &HashSet<GlobalId>,
    i1_ty: TypeId,
) {
    let mut subst: HashMap<ValueId, Operand> = HashMap::new();
    let mut value_ptrs: HashMap<ValueId, (GlobalId, i64)> = HashMap::new();

    for _round in 0..32 {
        let mut changed = false;

        for bb in &mut func.blocks {
            let mut kept = Vec::with_capacity(bb.insts.len());
            for mut inst in std::mem::take(&mut bb.insts) {
                // Apply existing substitutions to all operands.
                inst.kind.visit_operands_mut(|op| {
                    if let Operand::Value(v) = op
                        && let Some(rep) = resolve_subst(&subst, *v)
                    {
                        *op = rep;
                        changed = true;
                    }
                });

                let mut folded: Option<Operand> = None;
                match &inst.kind {
                    InstKind::Call {
                        callee: Callee::Direct(cid),
                        args,
                        ..
                    } if func_names
                        .get(cid.0 as usize)
                        .is_some_and(|n| n == "__rosemary_is_fc_defined") =>
                    {
                        let is_def = args.first().is_some_and(|arg| {
                            if let Some((gid, _)) =
                                resolve_fc_ptr(layout_view, arg, fc_bytes, &value_ptrs)
                            {
                                defined_fcs.contains(&gid)
                            } else if let Some(gid) = arg.as_const().and_then(Constant::base_global)
                            {
                                defined_fcs.contains(&gid)
                            } else {
                                false
                            }
                        });
                        folded = Some(Operand::Const(Constant::Int {
                            ty: i1_ty,
                            value: u128::from(is_def),
                        }));
                    }
                    InstKind::Gep {
                        elem_ty,
                        ptr,
                        indices,
                        ..
                    } => {
                        if let (Some(res), Some((gid, base_off))) =
                            (inst.result, resolve_fc_ptr(layout_view, ptr, fc_bytes, &value_ptrs))
                        {
                            let const_indices: Option<Vec<Constant>> =
                                indices.iter().map(|o| o.as_const().cloned()).collect();
                            if let Some(ci) = const_indices {
                                let delta = compute_const_gep_bytes(layout_view, *elem_ty, &ci);
                                value_ptrs.insert(res, (gid, base_off.wrapping_add(delta)));
                            }
                        }
                    }
                    InstKind::Load { ty, ptr, .. } => {
                        if let Some((gid, byte_off)) =
                            resolve_fc_ptr(layout_view, ptr, fc_bytes, &value_ptrs)
                            && byte_off >= 0
                            && let Some(bytes) = fc_bytes.get(&gid)
                            && let Some(c) =
                                read_constant_from_bytes(layout_view, *ty, bytes, byte_off as usize)
                        {
                            folded = Some(Operand::Const(c));
                        }
                    }
                    InstKind::BinOp {
                        op, ty, lhs, rhs, ..
                    } => {
                        if let (Some(lc), Some(rc)) = (lhs.as_const(), rhs.as_const())
                            && let Some(c) = fold_binop(layout_view, *op, *ty, lc, rc)
                        {
                            folded = Some(Operand::Const(c));
                        } else if let Some(rep) =
                            simplify_binop_one_const(layout_view, *op, *ty, lhs, rhs)
                        {
                            folded = Some(rep);
                        }
                    }
                    InstKind::ICmp {
                        pred,
                        ty,
                        lhs,
                        rhs,
                    } => {
                        if let (Some(lc), Some(rc)) = (lhs.as_const(), rhs.as_const())
                            && let Some(c) = fold_icmp(layout_view, *pred, *ty, lc, rc, i1_ty)
                        {
                            folded = Some(Operand::Const(c));
                        } else if let Some(rep) =
                            simplify_icmp_identity(layout_view, *pred, *ty, lhs, rhs, i1_ty)
                        {
                            folded = Some(rep);
                        }
                    }
                    InstKind::Cast { op, dst_ty, val } => {
                        if matches!(op, CastOp::BitCast | CastOp::AddrSpaceCast)
                            && let (Some(res), Some(ptr_info)) = (
                                inst.result,
                                resolve_fc_ptr(layout_view, val, fc_bytes, &value_ptrs),
                            )
                        {
                            value_ptrs.insert(res, ptr_info);
                        }
                        if let Some(vc) = val.as_const()
                            && let Some(c) = fold_cast(layout_view, *op, *dst_ty, vc)
                        {
                            folded = Some(Operand::Const(c));
                        }
                    }
                    InstKind::Select {
                        ty,
                        cond,
                        true_val,
                        false_val,
                    } => {
                        if let Some(c) = cond.as_const().and_then(Constant::as_u128) {
                            folded = Some(if c != 0 {
                                true_val.clone()
                            } else {
                                false_val.clone()
                            });
                        } else if true_val == false_val {
                            // Short-circuit `runtime_cond || true_fc` and
                            // `runtime_cond && false_fc` lower to
                            // `select i1 %runtime, i1 true, i1 true` /
                            // `select i1 %runtime, i1 false, i1 false` once
                            // the function-constant operand folds.
                            folded = Some(true_val.clone());
                        } else if matches!(*layout_view.ty(*ty), LlvmType::Integer(1))
                            && true_val.as_const().and_then(Constant::as_u128) == Some(1)
                            && false_val.as_const().and_then(Constant::as_u128) == Some(0)
                        {
                            folded = Some(cond.clone());
                        }
                    }
                    InstKind::Freeze { val, .. } => {
                        if val.as_const().is_some() {
                            folded = Some(val.clone());
                        }
                    }
                    InstKind::ExtractElement { vec, idx, .. } => {
                        if let (
                            Some(Constant::Aggregate { elements, .. }),
                            Some(i),
                        ) = (vec.as_const(), idx.as_const().and_then(Constant::as_u128))
                            && let Some(elem) = elements.get(i as usize)
                        {
                            folded = Some(Operand::Const(elem.clone()));
                        }
                    }
                    InstKind::Phi { incoming, .. } => {
                        if let Some(res) = inst.result {
                            if incoming.len() == 1 {
                                let op = &incoming[0].0;
                                if *op != Operand::Value(res) {
                                    folded = Some(op.clone());
                                }
                            } else if !incoming.is_empty() {
                                let first = &incoming[0].0;
                                if *first != Operand::Value(res)
                                    && incoming.iter().all(|(o, _)| o == first)
                                {
                                    folded = Some(first.clone());
                                }
                            }
                        }
                    }
                    _ => {}
                }

                if let Some(rep) = folded {
                    if let Some(res) = inst.result
                        && rep != Operand::Value(res)
                    {
                        subst.insert(res, rep);
                        changed = true;
                        continue;
                    }
                    if inst.result.is_none() {
                        changed = true;
                        continue;
                    }
                }
                kept.push(inst);
            }
            bb.insts = kept;

            // Substitute terminator operands and fold constant branches.
            bb.term.visit_operands_mut(|op| {
                if let Operand::Value(v) = op
                    && let Some(rep) = resolve_subst(&subst, *v)
                {
                    *op = rep;
                    changed = true;
                }
            });
            match &bb.term {
                Terminator::CondBr {
                    cond: Operand::Const(c),
                    true_bb,
                    false_bb,
                } => {
                    if let Some(v) = c.as_u128() {
                        bb.term = Terminator::Br(if v != 0 { *true_bb } else { *false_bb });
                        changed = true;
                    }
                }
                Terminator::Switch {
                    cond: Operand::Const(c),
                    default_bb,
                    cases,
                } => {
                    if let Some(raw_v) = c.as_u128()
                        && let LlvmType::Integer(bits) = *layout_view.ty(c.ty())
                    {
                        let v = mask_u128(raw_v, bits);
                        let target = cases
                            .iter()
                            .find_map(|&(cv, target)| (mask_u128(cv, bits) == v).then_some(target))
                            .unwrap_or(*default_bb);
                        bb.term = Terminator::Br(target);
                        changed = true;
                    }
                }
                _ => {}
            }
        }

        if prune_unreachable_and_repair_phis(func) {
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

fn resolve_subst(subst: &HashMap<ValueId, Operand>, mut v: ValueId) -> Option<Operand> {
    let mut cur = subst.get(&v)?.clone();
    for _ in 0..16 {
        if let Operand::Value(next) = cur {
            if next == v {
                return None;
            }
            if let Some(n) = subst.get(&next) {
                v = next;
                cur = n.clone();
                continue;
            }
        }
        break;
    }
    Some(cur)
}

fn prune_unreachable_and_repair_phis(func: &mut PsbFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut reachable: HashSet<BlockId> = HashSet::new();
    let mut queue = VecDeque::new();
    let entry = func.blocks[0].id;
    reachable.insert(entry);
    queue.push_back(entry);

    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    while let Some(bid) = queue.pop_front() {
        let Some(&idx) = id_to_idx.get(&bid) else {
            continue;
        };
        for succ in func.blocks[idx].term.successors() {
            if reachable.insert(succ) {
                queue.push_back(succ);
            }
        }
    }

    let orig_count = func.blocks.len();
    let mut edges: HashSet<(BlockId, BlockId)> = HashSet::new();
    for bb in &func.blocks {
        if !reachable.contains(&bb.id) {
            continue;
        }
        for succ in bb.term.successors() {
            edges.insert((bb.id, succ));
        }
    }

    let mut phi_changed = false;
    let mut new_blocks = Vec::with_capacity(reachable.len());
    let mut old_to_new: HashMap<BlockId, BlockId> = HashMap::with_capacity(reachable.len());
    for bb in std::mem::take(&mut func.blocks) {
        if !reachable.contains(&bb.id) {
            continue;
        }
        let new_id = BlockId(new_blocks.len() as u32);
        old_to_new.insert(bb.id, new_id);
        new_blocks.push(bb);
    }

    for bb in &mut new_blocks {
        let old_bb_id = bb.id;
        bb.id = old_to_new[&old_bb_id];
        bb.term.visit_successors_mut(|succ| {
            *succ = old_to_new[succ];
        });
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                let before = incoming.len();
                let mut seen_preds = HashSet::new();
                incoming.retain(|(_, pred)| {
                    edges.contains(&(*pred, old_bb_id)) && seen_preds.insert(*pred)
                });
                if incoming.len() != before {
                    phi_changed = true;
                }
                for (_, pred) in incoming.iter_mut() {
                    *pred = old_to_new[pred];
                }
            }
        }
    }
    let pruned = new_blocks.len() != orig_count;
    func.blocks = new_blocks;
    pruned || phi_changed
}

fn mask_u128(val: u128, bits: u32) -> u128 {
    if bits >= 128 {
        val
    } else if bits == 0 {
        0
    } else {
        val & ((1u128 << bits) - 1)
    }
}

fn sext_i128(val: u128, bits: u32) -> i128 {
    let masked = mask_u128(val, bits);
    if bits == 0 || bits >= 128 {
        masked as i128
    } else {
        let shift = 128 - bits;
        ((masked << shift) as i128) >> shift
    }
}

fn fold_binop(
    layout_view: &PsbModule,
    op: BinOp,
    ty: TypeId,
    lhs: &Constant,
    rhs: &Constant,
) -> Option<Constant> {
    let LlvmType::Integer(bits) = *layout_view.ty(ty) else {
        return None;
    };
    let a = mask_u128(lhs.as_u128()?, bits);
    let b = mask_u128(rhs.as_u128()?, bits);
    let out = match op {
        BinOp::Add => a.wrapping_add(b),
        BinOp::Sub => a.wrapping_sub(b),
        BinOp::Mul => a.wrapping_mul(b),
        BinOp::UDiv => {
            if b == 0 {
                return None;
            }
            a / b
        }
        BinOp::SDiv => {
            let sa = sext_i128(a, bits);
            let sb = sext_i128(b, bits);
            if sb == 0 {
                return None;
            }
            sa.wrapping_div(sb) as u128
        }
        BinOp::URem => {
            if b == 0 {
                return None;
            }
            a % b
        }
        BinOp::SRem => {
            let sa = sext_i128(a, bits);
            let sb = sext_i128(b, bits);
            if sb == 0 {
                return None;
            }
            sa.wrapping_rem(sb) as u128
        }
        BinOp::Shl => {
            if b >= u128::from(bits) {
                return None;
            }
            a.wrapping_shl(b as u32)
        }
        BinOp::LShr => {
            if b >= u128::from(bits) {
                return None;
            }
            a.wrapping_shr(b as u32)
        }
        BinOp::AShr => {
            if b >= u128::from(bits) {
                return None;
            }
            (sext_i128(a, bits).wrapping_shr(b as u32)) as u128
        }
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
        _ => return None,
    };
    Some(Constant::Int {
        ty,
        value: mask_u128(out, bits),
    })
}

fn simplify_binop_one_const(
    layout_view: &PsbModule,
    op: BinOp,
    ty: TypeId,
    lhs: &Operand,
    rhs: &Operand,
) -> Option<Operand> {
    let LlvmType::Integer(bits) = *layout_view.ty(ty) else {
        return None;
    };
    let all_ones = mask_u128(u128::MAX, bits);
    let lc = lhs.as_const().and_then(Constant::as_u128).map(|v| mask_u128(v, bits));
    let rc = rhs.as_const().and_then(Constant::as_u128).map(|v| mask_u128(v, bits));
    let c_int = |value: u128| Operand::Const(Constant::Int { ty, value });
    match op {
        BinOp::And => {
            if lc == Some(0) || rc == Some(0) {
                Some(c_int(0))
            } else if lc == Some(all_ones) {
                Some(rhs.clone())
            } else if rc == Some(all_ones) || lhs == rhs {
                Some(lhs.clone())
            } else {
                None
            }
        }
        BinOp::Or => {
            if lc == Some(all_ones) || rc == Some(all_ones) {
                Some(c_int(all_ones))
            } else if lc == Some(0) {
                Some(rhs.clone())
            } else if rc == Some(0) || lhs == rhs {
                Some(lhs.clone())
            } else {
                None
            }
        }
        BinOp::Xor => {
            if lc == Some(0) {
                Some(rhs.clone())
            } else if rc == Some(0) {
                Some(lhs.clone())
            } else if lhs == rhs {
                Some(c_int(0))
            } else {
                None
            }
        }
        BinOp::Add => {
            if lc == Some(0) {
                Some(rhs.clone())
            } else if rc == Some(0) {
                Some(lhs.clone())
            } else {
                None
            }
        }
        BinOp::Sub => {
            if rc == Some(0) {
                Some(lhs.clone())
            } else if lhs == rhs {
                Some(c_int(0))
            } else {
                None
            }
        }
        BinOp::Mul => {
            if lc == Some(0) || rc == Some(0) {
                Some(c_int(0))
            } else if lc == Some(1) {
                Some(rhs.clone())
            } else if rc == Some(1) {
                Some(lhs.clone())
            } else {
                None
            }
        }
        BinOp::Shl | BinOp::LShr | BinOp::AShr => {
            if rc == Some(0) {
                Some(lhs.clone())
            } else if lc == Some(0) {
                Some(c_int(0))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn simplify_icmp_identity(
    layout_view: &PsbModule,
    pred: ICmpPred,
    res_ty: TypeId,
    lhs: &Operand,
    rhs: &Operand,
    i1_ty: TypeId,
) -> Option<Operand> {
    if !matches!(*layout_view.ty(res_ty), LlvmType::Integer(1)) {
        return None;
    }
    if lhs == rhs {
        let val = matches!(
            pred,
            ICmpPred::Eq | ICmpPred::Ule | ICmpPred::Uge | ICmpPred::Sle | ICmpPred::Sge
        );
        return Some(Operand::Const(Constant::Int {
            ty: i1_ty,
            value: u128::from(val),
        }));
    }
    // `icmp ne i1 x, false` and `icmp eq i1 x, true` simplify to `x`.
    let check_i1 = |other: &Operand, c: &Constant| -> Option<Operand> {
        if !matches!(*layout_view.ty(c.ty()), LlvmType::Integer(1)) {
            return None;
        }
        let cv = mask_u128(c.as_u128()?, 1);
        match (pred, cv) {
            (ICmpPred::Ne, 0) | (ICmpPred::Eq, 1) => Some(other.clone()),
            _ => None,
        }
    };
    if let Some(rc) = rhs.as_const() {
        return check_i1(lhs, rc);
    }
    if let Some(lc) = lhs.as_const() {
        return check_i1(rhs, lc);
    }
    None
}

fn fold_icmp(
    layout_view: &PsbModule,
    pred: ICmpPred,
    res_ty: TypeId,
    lhs: &Constant,
    rhs: &Constant,
    i1_ty: TypeId,
) -> Option<Constant> {
    // `InstKind::ICmp.ty` is the result type (`i1` for scalar icmp, `<N x i1>`
    // for vector icmp); compare using the operands' integer width, NOT `res_ty`.
    if !matches!(*layout_view.ty(res_ty), LlvmType::Integer(1)) {
        return None;
    }
    let op_ty = lhs.ty();
    if rhs.ty() != op_ty {
        return None;
    }
    let LlvmType::Integer(bits) = *layout_view.ty(op_ty) else {
        return None;
    };
    let a = mask_u128(lhs.as_u128()?, bits);
    let b = mask_u128(rhs.as_u128()?, bits);
    let sa = sext_i128(a, bits);
    let sb = sext_i128(b, bits);
    let res = match pred {
        ICmpPred::Eq => a == b,
        ICmpPred::Ne => a != b,
        ICmpPred::Ugt => a > b,
        ICmpPred::Uge => a >= b,
        ICmpPred::Ult => a < b,
        ICmpPred::Ule => a <= b,
        ICmpPred::Sgt => sa > sb,
        ICmpPred::Sge => sa >= sb,
        ICmpPred::Slt => sa < sb,
        ICmpPred::Sle => sa <= sb,
    };
    Some(Constant::Int {
        ty: i1_ty,
        value: u128::from(res),
    })
}

fn fold_cast(
    layout_view: &PsbModule,
    op: CastOp,
    dst_ty: TypeId,
    val: &Constant,
) -> Option<Constant> {
    let src_ty = val.ty();
    match (op, layout_view.ty(src_ty), layout_view.ty(dst_ty)) {
        (CastOp::Trunc, LlvmType::Integer(_), LlvmType::Integer(dst_bits)) => {
            let v = val.as_u128()?;
            Some(Constant::Int {
                ty: dst_ty,
                value: mask_u128(v, *dst_bits),
            })
        }
        (CastOp::ZExt, LlvmType::Integer(src_bits), LlvmType::Integer(dst_bits)) => {
            let v = mask_u128(val.as_u128()?, *src_bits);
            Some(Constant::Int {
                ty: dst_ty,
                value: mask_u128(v, *dst_bits),
            })
        }
        (CastOp::SExt, LlvmType::Integer(src_bits), LlvmType::Integer(dst_bits)) => {
            let v = sext_i128(val.as_u128()?, *src_bits) as u128;
            Some(Constant::Int {
                ty: dst_ty,
                value: mask_u128(v, *dst_bits),
            })
        }
        (CastOp::BitCast, LlvmType::Integer(32), LlvmType::Float) => {
            let v = val.as_u128()? as u32;
            Some(Constant::Float {
                ty: dst_ty,
                bits: u64::from(v),
            })
        }
        (CastOp::BitCast, LlvmType::Float, LlvmType::Integer(32)) => {
            let bits = match val {
                Constant::Float { bits, .. } => *bits as u32,
                Constant::Null(_) => 0,
                _ => return None,
            };
            Some(Constant::Int {
                ty: dst_ty,
                value: u128::from(bits),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llvm_psb::ir::PsbModule;

    #[test]
    fn fold_icmp_uses_operand_bitwidth_not_i1_result_type() {
        let mut m = PsbModule {
            triple: String::new(),
            datalayout: String::new(),
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            function_constants: Vec::new(),
        };
        let i1_ty = m.get_or_intern_type(LlvmType::Integer(1));
        let i32_ty = m.get_or_intern_type(LlvmType::Integer(32));
        let i64_ty = m.get_or_intern_type(LlvmType::Integer(64));

        // Even bitflag `2 == 0` must fold to false (0), not true via 1-bit masking.
        let c_two = Constant::Int {
            ty: i32_ty,
            value: 2,
        };
        let c_zero32 = Constant::Int {
            ty: i32_ty,
            value: 0,
        };
        let res = fold_icmp(&m, ICmpPred::Eq, i1_ty, &c_two, &c_zero32, i1_ty).unwrap();
        assert_eq!(res.as_u128(), Some(0));

        // 64-bit even bitflag `0x8000_0800 != 0` must fold to true (1).
        let c_feat = Constant::Int {
            ty: i64_ty,
            value: 0x8000_0800,
        };
        let c_zero64 = Constant::Null(i64_ty);
        let res64 = fold_icmp(&m, ICmpPred::Ne, i1_ty, &c_feat, &c_zero64, i1_ty).unwrap();
        assert_eq!(res64.as_u128(), Some(1));

        // Signed comparison `-1 < 0` on i32 must fold to true (1), `2 > 0` to true (1).
        let c_neg1 = Constant::Int {
            ty: i32_ty,
            value: u32::MAX as u128,
        };
        assert_eq!(
            fold_icmp(&m, ICmpPred::Slt, i1_ty, &c_neg1, &c_zero32, i1_ty)
                .unwrap()
                .as_u128(),
            Some(1)
        );
        assert_eq!(
            fold_icmp(&m, ICmpPred::Sgt, i1_ty, &c_two, &c_zero32, i1_ty)
                .unwrap()
                .as_u128(),
            Some(1)
        );
    }

    #[test]
    fn folds_short_circuit_select_and_one_const_binop_identities() {
        use super::super::ir::{BasicBlock, Inst, Param, PsbFunction};
        let mut m = PsbModule {
            triple: String::new(),
            datalayout: String::new(),
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            function_constants: Vec::new(),
        };
        let i1_ty = m.get_or_intern_type(LlvmType::Integer(1));
        let i64_ty = m.get_or_intern_type(LlvmType::Integer(64));
        let void_ty = m.get_or_intern_type(LlvmType::Void);

        // Build: %and0 = and i64 %arg0, 0
        //        %cmp0 = icmp eq i64 %and0, 0          -> true
        //        %sel  = select i1 %arg1, i1 true, i1 %cmp0 -> true!
        //        br i1 %sel, label %ret, label %dead
        let mut func = PsbFunction {
            id: super::super::ir::FuncId(0),
            name: "test_fn".to_string(),
            fn_ty: void_ty,
            ret_ty: void_ty,
            params: vec![
                Param {
                    value: ValueId(0),
                    ty: i64_ty,
                    attrs: Default::default(),
                },
                Param {
                    value: ValueId(1),
                    ty: i1_ty,
                    attrs: Default::default(),
                },
            ],
            values: vec![i64_ty, i1_ty, i64_ty, i1_ty, i1_ty],
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insts: vec![
                        Inst {
                            result: Some(ValueId(2)),
                            kind: InstKind::BinOp {
                                op: BinOp::And,
                                ty: i64_ty,
                                lhs: Operand::Value(ValueId(0)),
                                rhs: Operand::Const(Constant::Int {
                                    ty: i64_ty,
                                    value: 0,
                                }),
                                flags: 0,
                            },
                        },
                        Inst {
                            result: Some(ValueId(3)),
                            kind: InstKind::ICmp {
                                pred: ICmpPred::Eq,
                                ty: i1_ty,
                                lhs: Operand::Value(ValueId(2)),
                                rhs: Operand::Const(Constant::Int {
                                    ty: i64_ty,
                                    value: 0,
                                }),
                            },
                        },
                        Inst {
                            result: Some(ValueId(4)),
                            kind: InstKind::Select {
                                ty: i1_ty,
                                cond: Operand::Value(ValueId(1)),
                                true_val: Operand::Const(Constant::Int {
                                    ty: i1_ty,
                                    value: 1,
                                }),
                                false_val: Operand::Value(ValueId(3)),
                            },
                        },
                    ],
                    term: Terminator::CondBr {
                        cond: Operand::Value(ValueId(4)),
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                    },
                },
                BasicBlock {
                    id: BlockId(1),
                    insts: Vec::new(),
                    term: Terminator::Ret(None),
                },
                BasicBlock {
                    id: BlockId(2),
                    insts: Vec::new(),
                    term: Terminator::Unreachable,
                },
            ],
            is_declaration: false,
            is_kernel: true,
            is_noinline: false,
        };
        specialize_function(&m, &[], &mut func, &HashMap::new(), &HashSet::new(), i1_ty);
        // Dead block %2 must be pruned and entry must branch unconditionally to %1.
        assert_eq!(func.blocks.len(), 2);
        assert_eq!(func.blocks[0].term, Terminator::Br(BlockId(1)));
    }
}
