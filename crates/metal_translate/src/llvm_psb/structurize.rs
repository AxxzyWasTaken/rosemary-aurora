//! Reducible CFG structurizer for [`PsbFunction`], producing valid SPIR-V
//! `OpLoopMerge` / `OpSelectionMerge` annotations (including `OpSwitch`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::ir::{
    BasicBlock, BinOp, BlockId, Callee, Constant, ICmpPred, Inst, InstKind, LlvmType, Operand,
    PsbFunction, PsbModule, Terminator, TypeId, ValueId, compute_idom, compute_reachable,
    verify_function,
};
use crate::{Diagnostic, Phase, TranslateError};

/// Structured control-flow merge annotation attached to a SPIR-V block header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StructuredMerge {
    Selection {
        merge: BlockId,
    },
    Loop {
        merge: BlockId,
        continue_target: BlockId,
    },
}

/// Result of structurizing a [`PsbFunction`].
#[derive(Clone, Debug)]
pub struct StructurizedCfg {
    pub merges: HashMap<BlockId, StructuredMerge>,
    /// Blocks in SPIR-V emission order (dominators strictly precede dominated blocks).
    pub order: Vec<BlockId>,
}

fn struct_err(msg: impl Into<String>) -> TranslateError {
    TranslateError::one(Diagnostic::new(Phase::SpirvEmission, msg))
}

/// Structurize `func` in place and compute valid SPIR-V structured merge
/// annotations and a valid block emission order.
///
/// Assumes `func` is a reducible SSA CFG (as guaranteed by [`super::ir::verify_function`]).
/// Tries the fast native CFG structurizer first; if a tangled multi-tail CFG
/// exceeds the tight native budget, falls back to the guaranteed O(N)
/// zero-cloning topological linearizer.
pub fn structurize_function(
    module: &PsbModule,
    func: &mut PsbFunction,
    i32_ty: TypeId,
    i1_ty: TypeId,
) -> Result<StructurizedCfg, TranslateError> {
    if func.blocks.is_empty() {
        return Ok(StructurizedCfg {
            merges: HashMap::new(),
            order: Vec::new(),
        });
    }

    // 1. Prune unreachable blocks and simplify degenerate branches/switches.
    prune_and_simplify(module, func);

    // 2. Ensure at most one `Ret` block so post-dominance is well-defined.
    single_exit(func);

    // 2b. Collapse redundant per-case empty trampoline blocks on switches and
    //     promote the most frequent case target to `default_bb` (with a compact
    //     range guard when needed) before structurization.
    simplify_switch_trampolines_and_defaults(module, func, i1_ty);

    // Save clean baseline before native structurization in case a tangled CFG
    // needs the zero-cloning topological linearizer fallback.
    let baseline = func.clone();

    match try_native_structurize(module, func, i32_ty, i1_ty) {
        Ok(cfg) => return Ok(cfg),
        Err(e) => {
            if std::env::var_os("ROSEMARY_DEBUG_STRUCTURIZE").is_some() {
                eprintln!(
                    "structurize: native fallback for {} ({} blocks): {}",
                    baseline.name,
                    baseline.blocks.len(),
                    e
                );
            }
        }
    }

    let (linearized, cfg) = linearize_reducible_cfg(&baseline, i32_ty, i1_ty);
    *func = linearized;
    Ok(cfg)
}

fn try_native_structurize(
    module: &PsbModule,
    func: &mut PsbFunction,
    i32_ty: TypeId,
    i1_ty: TypeId,
) -> Result<StructurizedCfg, TranslateError> {
    // 3. Give every natural loop a dedicated empty latch (`continue_target`)
    //    and a pre-latch block so no construct inside the loop body can ever
    //    merge at `continue_target`.
    normalize_loop_latches(func, true);

    // 4. Ensure every natural loop has at most one exit target (dominated by
    //    the loop header). Multi-exit loops get a single exit demux block.
    normalize_loop_exits(func, i32_ty)?;

    // 5. Ensure no loop header also acts as a selection/switch header or
    //    contains instructions that mid-block-split during SPIR-V emission.
    normalize_loop_headers(module, func);

    // 6. Ensure every `Switch` target is dominated by the switch header (or is
    //    its merge block) by inserting trampoline blocks where needed, and
    //    iteratively resolve shared merges / overlapping selection paths.
    let initial_blocks = func.blocks.len();
    let max_blocks = (initial_blocks * 2).max(initial_blocks + 128);
    let max_rounds = (initial_blocks / 8).clamp(128, 240);
    let mut trace: Vec<&'static str> = Vec::new();
    for _round in 0..max_rounds {
        if func.blocks.len() > max_blocks {
            let tail = &trace[trace.len().saturating_sub(16)..];
            return Err(struct_err(format!(
                "control-flow structurization block blowup for {} ({} -> {}, last={:?})",
                func.name,
                initial_blocks,
                func.blocks.len(),
                tail
            )));
        }
        prune_and_simplify(module, func);
        hoist_phis(func);

        if ensure_switch_targets_dominated(func) {
            trace.push("sw_dom");
            continue;
        }
        if normalize_loop_latches(func, false) {
            trace.push("loop_latch");
            continue;
        }
        if normalize_loop_exits_step(func, i32_ty) {
            trace.push("loop_exit");
            continue;
        }
        if separate_loop_latches(func)? {
            trace.push("sep_latch");
            continue;
        }
        if isolate_loop_merges(func)? {
            trace.push("iso_loop_merge");
            continue;
        }
        if normalize_loop_headers(module, func) {
            trace.push("loop_hdr");
            continue;
        }
        if fold_short_circuit_chains(func, i1_ty) {
            trace.push("fold_sc");
            continue;
        }
        let cfg = CfgInfo::build(func);
        let mut probe = func.clone();
        let merges = compute_merges(&mut probe)?;
        if isolate_shared_selection_paths(func, &cfg, &merges, i1_ty) {
            trace.push("iso_sel");
            continue;
        }
        if split_shared_merges(func, &cfg, &merges)? {
            trace.push("split_merge");
            continue;
        }
        // Commit any unreachable merge blocks added by `compute_merges`.
        *func = probe;
        if ensure_switch_merges_valid(func, &merges) {
            trace.push("sw_merge_val");
            continue;
        }
        if isolate_switch_case_constructs(func, &merges) {
            trace.push("iso_sw_case");
            continue;
        }
        validate_structured_merges(func, &merges)?;
        validate_switch_constructs(func, &merges)?;
        verify_function(func)?;
        let mut merges = merges;
        if lower_large_switches_to_binary_tree(module, func, &mut merges, i32_ty, i1_ty) {
            validate_structured_merges(func, &merges)?;
            validate_switch_constructs(func, &merges)?;
            verify_function(func)?;
        }
        let order = compute_rpo_order(func, &merges);
        validate_rpo_backedges(func, &merges, &order)?;
        return Ok(StructurizedCfg { merges, order });
    }

    let tail = &trace[trace.len().saturating_sub(16)..];
    Err(struct_err(format!(
        "control-flow structurization did not converge for function {} (blocks={}, last={:?})",
        func.name,
        func.blocks.len(),
        tail
    )))
}

struct CfgInfo {
    n: usize,
    preds: Vec<Vec<usize>>,
    succs: Vec<Vec<usize>>,
    reachable: Vec<bool>,
    idom: Vec<Option<usize>>,
    ipdom: Vec<Option<usize>>,
    dom_tin: Vec<u32>,
    dom_tout: Vec<u32>,
}

impl CfgInfo {
    fn build(func: &PsbFunction) -> Self {
        let n = func.blocks.len();
        let mut preds = vec![Vec::new(); n];
        let mut succs = vec![Vec::new(); n];
        for (b, bb) in func.blocks.iter().enumerate() {
            for s in bb.term.successors() {
                let si = s.0 as usize;
                if si < n {
                    if !succs[b].contains(&si) {
                        succs[b].push(si);
                    }
                    if !preds[si].contains(&b) {
                        preds[si].push(b);
                    }
                }
            }
        }
        let reachable = compute_reachable(n, &succs);
        let idom = compute_idom(n, &preds, &succs, &reachable);
        let ipdom = compute_ipdom(n, &preds, &succs, &reachable, func);

        // Compute O(1) Euler tour intervals for dominator tree queries.
        let mut children = vec![Vec::new(); n];
        for (b, &p) in idom.iter().enumerate() {
            if let Some(p) = p
                && p != b
            {
                children[p].push(b);
            }
        }
        let mut dom_tin = vec![u32::MAX; n];
        let mut dom_tout = vec![0u32; n];
        if n > 0 && reachable[0] {
            let mut timer = 0u32;
            let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
            dom_tin[0] = timer;
            timer += 1;
            while let Some((u, idx)) = stack.last_mut() {
                let u_val = *u;
                if *idx < children[u_val].len() {
                    let c = children[u_val][*idx];
                    *idx += 1;
                    dom_tin[c] = timer;
                    timer += 1;
                    stack.push((c, 0));
                } else {
                    dom_tout[u_val] = timer - 1;
                    stack.pop();
                }
            }
        }

        Self {
            n,
            preds,
            succs,
            reachable,
            idom,
            ipdom,
            dom_tin,
            dom_tout,
        }
    }

    #[inline]
    fn dom(&self, a: usize, b: usize) -> bool {
        if a >= self.n || b >= self.n {
            return false;
        }
        let ta = self.dom_tin[a];
        let tb = self.dom_tin[b];
        ta != u32::MAX && tb != u32::MAX && ta <= tb && self.dom_tout[b] <= self.dom_tout[a]
    }
}

/// Compute immediate post-dominators on reachable blocks.
///
/// Treats `Ret` blocks as primary exits; if a function has no `Ret` blocks
/// (only `Unreachable` or infinite loops), falls back to all sink blocks.
fn compute_ipdom(
    n: usize,
    preds: &[Vec<usize>],
    succs: &[Vec<usize>],
    reachable: &[bool],
    func: &PsbFunction,
) -> Vec<Option<usize>> {
    if n == 0 {
        return Vec::new();
    }
    let mut exits: Vec<usize> = (0..n)
        .filter(|&b| reachable[b] && matches!(func.blocks[b].term, Terminator::Ret(_)))
        .collect();
    if exits.is_empty() {
        exits = (0..n)
            .filter(|&b| reachable[b] && succs[b].is_empty())
            .collect();
    }
    if exits.is_empty() {
        return vec![None; n];
    }

    // Add virtual exit node `v = n` with reverse edges from `v` to every exit.
    let vn = n + 1;
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); vn];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); vn];
    for b in 0..n {
        if !reachable[b] {
            continue;
        }
        for &s in &succs[b] {
            if reachable[s] {
                rev_succs[s].push(b);
                rev_preds[b].push(s);
            }
        }
    }
    for &e in &exits {
        rev_succs[n].push(e);
        rev_preds[e].push(n);
    }

    // Reverse post-order from virtual exit `n`.
    let mut postorder = Vec::with_capacity(vn);
    let mut visited = vec![false; vn];
    let mut stack: Vec<(usize, usize)> = vec![(n, 0)];
    visited[n] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let u_val = *u;
        if *idx < rev_succs[u_val].len() {
            let v = rev_succs[u_val][*idx];
            *idx += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u_val);
            stack.pop();
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let mut rpo_num: HashMap<usize, usize> = HashMap::with_capacity(rpo.len());
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_num.insert(b, idx);
    }

    let mut idom: Vec<Option<usize>> = vec![None; vn];
    idom[n] = Some(n);

    let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
        while b1 != b2 {
            while rpo_num[&b1] > rpo_num[&b2] {
                b1 = idom[b1].unwrap();
            }
            while rpo_num[&b2] > rpo_num[&b1] {
                b2 = idom[b2].unwrap();
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<usize> = None;
            for &p in &rev_preds[b] {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom),
                    });
                }
            }
            if idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    // Translate virtual exit `n` back to `None` (no concrete post-dominator).
    let mut out = vec![None; n];
    for b in 0..n {
        if let Some(p) = idom[b]
            && p < n
        {
            out[b] = Some(p);
        }
    }
    let _ = preds;
    out
}

/// Remove unreachable blocks, compact block IDs, and simplify degenerate
/// terminators (`CondBr` with identical arms, empty/single-target `Switch`,
/// `i1` `Switch`).
fn prune_and_simplify(module: &PsbModule, func: &mut PsbFunction) {
    // Simplify terminators first.
    for bi in 0..func.blocks.len() {
        let cond_is_i1 = match &func.blocks[bi].term {
            Terminator::Switch { cond, .. } => cond
                .ty(func)
                .is_some_and(|t| matches!(module.ty(t), LlvmType::Integer(1))),
            _ => false,
        };
        let bb = &mut func.blocks[bi];
        match &mut bb.term {
            Terminator::CondBr {
                true_bb, false_bb, ..
            } if *true_bb == *false_bb => {
                let target = *true_bb;
                bb.term = Terminator::Br(target);
            }
            Terminator::Switch {
                cond,
                default_bb,
                cases,
            } => {
                // Deduplicate case values and strip cases pointing to `default_bb`.
                let def = *default_bb;
                let mut seen_vals = HashSet::new();
                cases.retain(|(val, target)| seen_vals.insert(*val) && *target != def);
                if cases.is_empty() {
                    bb.term = Terminator::Br(def);
                } else if cases.len() == 1 && cond_is_i1 {
                    let (val, target) = cases[0];
                    let cond_op = cond.clone();
                    if val == 1 {
                        bb.term = Terminator::CondBr {
                            cond: cond_op,
                            true_bb: target,
                            false_bb: def,
                        };
                    } else {
                        bb.term = Terminator::CondBr {
                            cond: cond_op,
                            true_bb: def,
                            false_bb: target,
                        };
                    }
                }
            }
            _ => {}
        }
    }

    let n = func.blocks.len();
    let mut succs = vec![Vec::new(); n];
    for (b, bb) in func.blocks.iter().enumerate() {
        for s in bb.term.successors() {
            let si = s.0 as usize;
            if si < n {
                succs[b].push(si);
            }
        }
    }
    let reachable = compute_reachable(n, &succs);
    if reachable.iter().all(|&r| r) {
        // Still sanitize any duplicate/stale Phi incoming blocks.
        sanitize_phis(func);
        return;
    }

    let mut remap: Vec<Option<BlockId>> = vec![None; n];
    let mut new_blocks = Vec::with_capacity(n);
    for (old_i, bb) in func.blocks.drain(..).enumerate() {
        if !reachable[old_i] {
            continue;
        }
        let new_id = BlockId(new_blocks.len() as u32);
        remap[old_i] = Some(new_id);
        new_blocks.push(bb);
    }
    for (new_i, bb) in new_blocks.iter_mut().enumerate() {
        bb.id = BlockId(new_i as u32);
        bb.term.visit_successors_mut(|s| {
            *s = remap[s.0 as usize].expect("reachable successor must exist");
        });
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                incoming.retain_mut(|(_, inc_bb)| {
                    if let Some(mapped) = remap.get(inc_bb.0 as usize).copied().flatten() {
                        *inc_bb = mapped;
                        true
                    } else {
                        false
                    }
                });
            }
        }
    }
    func.blocks = new_blocks;
    sanitize_phis(func);
}

/// Ensure every Phi has exactly one incoming entry per unique CFG predecessor.
fn sanitize_phis(func: &mut PsbFunction) {
    let n = func.blocks.len();
    let mut preds: Vec<HashSet<BlockId>> = vec![HashSet::new(); n];
    for bb in &func.blocks {
        for s in bb.term.successors() {
            if (s.0 as usize) < n {
                preds[s.0 as usize].insert(bb.id);
            }
        }
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let valid_preds = &preds[bi];
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                let mut seen = HashSet::new();
                incoming.retain(|(_, inc_bb)| valid_preds.contains(inc_bb) && seen.insert(*inc_bb));
            }
        }
    }
}

/// Returns `true` if `inst` is a side-effect-free void intrinsic marker that
/// emits zero SPIR-V instructions and produces no SSA result.
fn is_noop_trampoline_inst(module: &PsbModule, inst: &Inst) -> bool {
    if inst.result.is_some() {
        return false;
    }
    matches!(
        &inst.kind,
        InstKind::Call {
            callee: Callee::Direct(cid),
            ..
        } if {
            let name = module.func(*cid).name.as_str();
            name.starts_with("llvm.lifetime.")
                || name.starts_with("llvm.dbg.")
                || name.starts_with("llvm.experimental.noalias.scope.decl")
                || name.starts_with("llvm.assume")
        }
    )
}

/// Step A for `OpSwitch` shrinking:
/// 1. Collapse redundant per-case empty trampoline blocks (e.g., 82 dead-folded
///    `Br(%merge)` blocks in Cycles's `svm_eval_nodes`) while preserving exact
///    `OpPhi` incoming values and predecessor edges.
/// 2. Promote the most frequent switch case target (`freq >= 2`) to `default_bb`
///    (directly when `default_bb` is an empty `Unreachable` block, or via one
///    unsigned range check `(sel - lo) <= (hi - lo)` when the case range is
///    compact and saves explicit cases).
fn simplify_switch_trampolines_and_defaults(
    module: &PsbModule,
    func: &mut PsbFunction,
    i1_ty: TypeId,
) {
    // Pass A1: Collapse empty trampoline blocks targeted by `Switch`.
    let mut changed_a1 = false;
    {
        let cfg = CfgInfo::build(func);
        let n = func.blocks.len();
        for sw in 0..n {
            if !cfg.reachable[sw] {
                continue;
            }
            let Terminator::Switch {
                default_bb, cases, ..
            } = &func.blocks[sw].term
            else {
                continue;
            };
            let sw_id = BlockId(sw as u32);
            let mut unique_targets: Vec<BlockId> = vec![*default_bb];
            for &(_, t) in cases {
                if !unique_targets.contains(&t) {
                    unique_targets.push(t);
                }
            }

            // Collect collapsible empty trampolines `e -> t` whose sole pred is `sw`.
            // Group them by `(t, phi_vals(e, t))`.
            let mut groups: Vec<(usize, Vec<Operand>, Vec<BlockId>)> = Vec::new();
            for e_id in unique_targets {
                let e = e_id.0 as usize;
                if e == sw || e >= n || cfg.preds[e].len() != 1 || cfg.preds[e][0] != sw {
                    continue;
                }
                let Terminator::Br(t_id) = func.blocks[e].term else {
                    continue;
                };
                let t = t_id.0 as usize;
                if t == sw || t == e || t >= n || cfg.dom(t, sw) {
                    continue;
                }
                if !func.blocks[e]
                    .insts
                    .iter()
                    .all(|inst| is_noop_trampoline_inst(module, inst))
                {
                    continue;
                }
                // Extract exact Phi values delivered along `e -> t`.
                let mut phi_vals: Vec<Operand> = Vec::new();
                let mut valid = true;
                for inst in &func.blocks[t].insts {
                    let InstKind::Phi { incoming, .. } = &inst.kind else {
                        break;
                    };
                    if let Some((op, _)) = incoming.iter().find(|(_, b)| *b == e_id) {
                        phi_vals.push(op.clone());
                    } else {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    continue;
                }
                if let Some(g) = groups
                    .iter_mut()
                    .find(|(gt, gvals, _)| *gt == t && *gvals == phi_vals)
                {
                    g.2.push(e_id);
                } else {
                    groups.push((t, phi_vals, vec![e_id]));
                }
            }

            for (t, vals, tramps) in groups {
                let t_id = BlockId(t as u32);
                // Check whether `sw` already directly branches to `t` and, if so,
                // whether its existing Phi values match `vals`.
                let sw_direct_to_t = func.blocks[sw].term.successors().contains(&t_id);
                let can_bypass_directly = if !sw_direct_to_t || vals.is_empty() {
                    true
                } else {
                    let mut idx = 0usize;
                    let mut matches_all = true;
                    for inst in &func.blocks[t].insts {
                        let InstKind::Phi { incoming, .. } = &inst.kind else {
                            break;
                        };
                        if incoming
                            .iter()
                            .find(|(_, b)| *b == sw_id)
                            .is_none_or(|(op, _)| *op != vals[idx])
                        {
                            matches_all = false;
                            break;
                        }
                        idx += 1;
                    }
                    matches_all
                };

                if can_bypass_directly {
                    // Only bypass when either multiple trampolines collapse OR
                    // collapsing merges with an existing direct edge / reduces
                    // trampoline indirection safely.
                    let tramp_set: HashSet<BlockId> = tramps.iter().copied().collect();
                    for &e_id in &tramps {
                        redirect_terminator(&mut func.blocks[sw].term, e_id, t_id);
                    }
                    let mut phi_idx = 0usize;
                    for inst in &mut func.blocks[t].insts {
                        let InstKind::Phi { incoming, .. } = &mut inst.kind else {
                            break;
                        };
                        incoming.retain(|(_, b)| !tramp_set.contains(b));
                        if !incoming.iter().any(|(_, b)| *b == sw_id) {
                            incoming.push((vals[phi_idx].clone(), sw_id));
                        }
                        phi_idx += 1;
                    }
                    changed_a1 = true;
                } else if tramps.len() >= 2 {
                    // `sw` already branches directly to `t` with different Phi values:
                    // collapse all trampolines in this group into a single canonical `tramps[0]`.
                    let canon = tramps[0];
                    let drop_set: HashSet<BlockId> = tramps[1..].iter().copied().collect();
                    for &e_id in &tramps[1..] {
                        redirect_terminator(&mut func.blocks[sw].term, e_id, canon);
                    }
                    for inst in &mut func.blocks[t].insts {
                        let InstKind::Phi { incoming, .. } = &mut inst.kind else {
                            break;
                        };
                        incoming.retain(|(_, b)| !drop_set.contains(b));
                    }
                    changed_a1 = true;
                }
            }
        }
    }
    if changed_a1 {
        prune_and_simplify(module, func);
    }

    // Pass A2: Promote the most frequent target in a `Switch` to `default_bb`
    // when it materially shrinks the case table.
    let mut changed_a2 = false;
    let orig_n = func.blocks.len();
    for sw in 0..orig_n {
        let (cond, orig_default, cases) = match &func.blocks[sw].term {
            Terminator::Switch {
                cond,
                default_bb,
                cases,
            } if cases.len() >= 2 => (cond.clone(), *default_bb, cases.clone()),
            _ => continue,
        };
        let Some(cond_ty) = cond.ty(func) else {
            continue;
        };
        let LlvmType::Integer(bits) = *module.ty(cond_ty) else {
            continue;
        };
        if !(2..=64).contains(&bits) {
            continue;
        }
        let mask: u64 = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };

        // Count case frequency per target (`!= orig_default`).
        let mut freq: BTreeMap<BlockId, usize> = BTreeMap::new();
        for &(_, t) in &cases {
            if t != orig_default {
                *freq.entry(t).or_insert(0) += 1;
            }
        }
        let Some((best_target, best_freq)) = freq
            .into_iter()
            .max_by(|(t1, f1), (t2, f2)| f1.cmp(f2).then_with(|| t2.cmp(t1)))
        else {
            continue;
        };
        if best_freq < 2 {
            continue;
        }

        // Case 1: `orig_default` is an empty `Unreachable` block -> drop all
        // `best_target` cases for free!
        let def_bi = orig_default.0 as usize;
        if def_bi < func.blocks.len()
            && func.blocks[def_bi].insts.is_empty()
            && matches!(func.blocks[def_bi].term, Terminator::Unreachable)
        {
            let new_cases: Vec<(u128, BlockId)> = cases
                .into_iter()
                .filter(|&(_, t)| t != best_target)
                .collect();
            func.blocks[sw].term = if new_cases.is_empty() {
                Terminator::Br(best_target)
            } else {
                Terminator::Switch {
                    cond,
                    default_bb: best_target,
                    cases: new_cases,
                }
            };
            changed_a2 = true;
            continue;
        }

        // Case 2: Range guard `(sel - lo) <= (hi - lo)` when the explicit case
        // values sit inside a compact unsigned interval `[lo, hi]`.
        let mut masked_cases: Vec<(u64, BlockId)> = cases
            .iter()
            .map(|&(v, t)| ((v as u64) & mask, t))
            .collect();
        masked_cases.sort_by_key(|&(v, _)| v);
        masked_cases.dedup_by_key(|p| p.0);
        if masked_cases.len() < 2 {
            continue;
        }
        let lo = masked_cases[0].0;
        let hi = masked_cases.last().unwrap().0;
        let span = (hi as u128) - (lo as u128) + 1;
        if span > 1024 {
            continue;
        }
        let val_set: HashSet<u64> = masked_cases.iter().map(|&(v, _)| v).collect();
        let gaps: Vec<u64> = (lo..=hi).filter(|v| !val_set.contains(v)).collect();

        let all_same_target = best_freq == masked_cases.len();
        let profitable = (all_same_target && gaps.is_empty())
            || (best_freq >= gaps.len() + 3)
            || (best_freq >= 4 && best_freq >= gaps.len() + 2);
        if !profitable {
            continue;
        }

        let sw_id = BlockId(sw as u32);
        let shifted = if lo == 0 {
            cond.clone()
        } else {
            let sub_v = func.alloc_value(cond_ty);
            func.blocks[sw].insts.push(Inst {
                result: Some(sub_v),
                kind: InstKind::BinOp {
                    op: BinOp::Sub,
                    ty: cond_ty,
                    lhs: cond.clone(),
                    rhs: Operand::Const(Constant::Int {
                        ty: cond_ty,
                        value: u128::from(lo),
                    }),
                    flags: 0,
                },
            });
            Operand::Value(sub_v)
        };
        let in_range_v = func.alloc_value(i1_ty);
        func.blocks[sw].insts.push(Inst {
            result: Some(in_range_v),
            kind: InstKind::ICmp {
                pred: ICmpPred::Ule,
                ty: i1_ty,
                lhs: shifted,
                rhs: Operand::Const(Constant::Int {
                    ty: cond_ty,
                    value: u128::from(hi - lo),
                }),
            },
        });

        let mut new_cases: Vec<(u128, BlockId)> = masked_cases
            .into_iter()
            .filter(|&(_, t)| t != best_target)
            .map(|(v, t)| (u128::from(v), t))
            .collect();
        for g in &gaps {
            new_cases.push((u128::from(*g), orig_default));
        }

        if new_cases.is_empty() {
            // Entire switch collapses to a single unsigned range check!
            func.blocks[sw].term = Terminator::CondBr {
                cond: Operand::Value(in_range_v),
                true_bb: best_target,
                false_bb: orig_default,
            };
        } else {
            let inner_id = BlockId(func.blocks.len() as u32);
            let mut inner_targets: HashSet<BlockId> = HashSet::new();
            inner_targets.insert(best_target);
            for &(_, t) in &new_cases {
                inner_targets.insert(t);
            }
            func.blocks[sw].term = Terminator::CondBr {
                cond: Operand::Value(in_range_v),
                true_bb: inner_id,
                false_bb: orig_default,
            };
            func.blocks.push(BasicBlock {
                id: inner_id,
                insts: Vec::new(),
                term: Terminator::Switch {
                    cond,
                    default_bb: best_target,
                    cases: new_cases,
                },
            });
            // Update Phis in every target moved behind `inner_id`.
            for t_id in inner_targets {
                let ti = t_id.0 as usize;
                for inst in &mut func.blocks[ti].insts {
                    let InstKind::Phi { incoming, .. } = &mut inst.kind else {
                        break;
                    };
                    if t_id == orig_default {
                        // `orig_default` is now reached from both `sw_id`
                        // (out-of-range) and `inner_id` (gap cases).
                        if let Some((op, _)) = incoming.iter().find(|(_, b)| *b == sw_id).cloned()
                            && !incoming.iter().any(|(_, b)| *b == inner_id)
                        {
                            incoming.push((op, inner_id));
                        }
                    } else {
                        for (_, inc_bb) in incoming.iter_mut() {
                            if *inc_bb == sw_id {
                                *inc_bb = inner_id;
                            }
                        }
                    }
                }
            }
        }
        changed_a2 = true;
    }

    if changed_a2 {
        prune_and_simplify(module, func);
    }
}

/// Step B for `OpSwitch` optimization:
/// Lower any structurized `Switch` with `> LARGE_SWITCH_THRESHOLD` (8) explicit
/// non-default cases into a balanced binary range-search tree using structured
/// `OpSelectionMerge` + `OpBranchConditional` (`ICmpPred::Ult` on midpoint)
/// down to small `<= LEAF_MAX` (6) leaf switches/branches.
///
/// Preserves exact SPIR-V structured CFG dominance and `OpPhi` predecessor edges
/// with zero block cloning and zero synthetic loops.
fn lower_large_switches_to_binary_tree(
    module: &PsbModule,
    func: &mut PsbFunction,
    merges: &mut HashMap<BlockId, StructuredMerge>,
    i32_ty: TypeId,
    i1_ty: TypeId,
) -> bool {
    const LARGE_SWITCH_THRESHOLD: usize = 8;
    const LEAF_MAX: usize = 6;
    const MAX_DEFERRED_TARGETS: usize = 7;

    let orig_n = func.blocks.len();
    let candidate_switches: Vec<usize> = (0..orig_n)
        .filter(|&b| {
            matches!(
                &func.blocks[b].term,
                Terminator::Switch { cases, .. } if cases.len() > LARGE_SWITCH_THRESHOLD
            )
        })
        .collect();
    if candidate_switches.is_empty() {
        return false;
    }

    let mut any_lowered = false;
    for sw in candidate_switches {
        let sw_id = BlockId(sw as u32);
        let (cond, default_bb, cases) = match &func.blocks[sw].term {
            Terminator::Switch {
                cond,
                default_bb,
                cases,
            } if cases.len() > LARGE_SWITCH_THRESHOLD => (cond.clone(), *default_bb, cases.clone()),
            _ => continue,
        };
        let Some(StructuredMerge::Selection { merge: sw_merge }) = merges.get(&sw_id).copied()
        else {
            continue;
        };
        let Some(cond_ty) = cond.ty(func) else {
            continue;
        };
        let LlvmType::Integer(bits) = *module.ty(cond_ty) else {
            continue;
        };
        if !(2..=64).contains(&bits) {
            continue;
        }
        let mask: u64 = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };

        let cfg = CfgInfo::build(func);
        if !cfg.reachable[sw] {
            continue;
        }
        let sw_merge_idx = sw_merge.0 as usize;

        // Collect enclosing loop boundaries.
        let mut enclosing_loop_exits: HashSet<usize> = HashSet::new();
        for (&header, &merge) in merges.iter() {
            if let StructuredMerge::Loop {
                merge: lm,
                continue_target: lc,
            } = merge
            {
                let lh = header.0 as usize;
                let lm_i = lm.0 as usize;
                let lc_i = lc.0 as usize;
                if cfg.dom(lh, sw) && !cfg.dom(lm_i, sw) {
                    enclosing_loop_exits.insert(lh);
                    enclosing_loop_exits.insert(lm_i);
                    enclosing_loop_exits.insert(lc_i);
                }
            }
        }

        // Collect all unique direct targets != `sw_merge`.
        let mut all_targets: Vec<usize> = Vec::new();
        let mut target_set: HashSet<usize> = HashSet::new();
        let mut push_t = |b: BlockId| {
            let bi = b.0 as usize;
            if bi != sw_merge_idx && bi < cfg.n && target_set.insert(bi) {
                all_targets.push(bi);
            }
        };
        push_t(default_bb);
        for &(_, t) in &cases {
            push_t(t);
        }

        // Compute `case_blocks` for each unique target and verify zero
        // case-to-case fallthrough and no inner construct merging at `sw_merge`.
        let mut case_blocks: HashMap<BlockId, HashSet<usize>> = HashMap::new();
        let mut can_lower = true;
        for &t in &all_targets {
            let mut set: HashSet<usize> = HashSet::new();
            let mut stack = vec![t];
            while let Some(u) = stack.pop() {
                if u == sw_merge_idx
                    || u == sw
                    || !cfg.dom(t, u)
                    || enclosing_loop_exits.contains(&u)
                {
                    continue;
                }
                if u != t && target_set.contains(&u) {
                    continue;
                }
                if !set.insert(u) {
                    continue;
                }
                for &s in &cfg.succs[u] {
                    stack.push(s);
                }
            }
            for &u in &set {
                // Reject if any block falls through into another direct case target.
                if cfg.succs[u].iter().any(|&s| s != t && target_set.contains(&s)) {
                    can_lower = false;
                    break;
                }
                // Defensively reject if any inner header merges at `sw_merge`.
                if let Some(&m) = merges.get(&BlockId(u as u32)) {
                    let m_blk = match m {
                        StructuredMerge::Selection { merge } => merge,
                        StructuredMerge::Loop { merge, .. } => merge,
                    };
                    if m_blk == sw_merge {
                        can_lower = false;
                        break;
                    }
                }
            }
            if !can_lower {
                break;
            }
            case_blocks.insert(BlockId(t as u32), set);
        }
        if !can_lower {
            continue;
        }

        // Sort cases by masked unsigned value.
        let mut sorted: Vec<(u64, BlockId)> = cases
            .iter()
            .map(|&(v, t)| ((v as u64) & mask, t))
            .collect();
        sorted.sort_by_key(|&(v, _)| v);
        sorted.dedup_by_key(|p| p.0);
        if sorted.len() <= LARGE_SWITCH_THRESHOLD {
            continue;
        }

        // Identify deferred targets: `default_bb` (when != `sw_merge`) plus any
        // non-contiguous straddling case target whose `[first_idx..=last_idx]`
        // span exceeds `LEAF_MAX`.
        let default_is_merge = default_bb == sw_merge;
        let mut deferred: Vec<BlockId> = Vec::new();
        let mut deferred_code: HashMap<BlockId, u32> = HashMap::new();
        if !default_is_merge {
            deferred.push(default_bb);
            deferred_code.insert(default_bb, 1);
        }

        let mut target_span: BTreeMap<BlockId, (usize, usize, usize)> = BTreeMap::new();
        for (idx, &(_, t)) in sorted.iter().enumerate() {
            if t == sw_merge || t == default_bb {
                continue;
            }
            target_span
                .entry(t)
                .and_modify(|(first, last, cnt)| {
                    *first = (*first).min(idx);
                    *last = (*last).max(idx);
                    *cnt += 1;
                })
                .or_insert((idx, idx, 1));
        }
        // Sort straddling targets by largest span first so we defer the most
        // restrictive ones first within `MAX_DEFERRED_TARGETS`.
        let mut straddlers: Vec<(usize, BlockId)> = target_span
            .into_iter()
            .filter_map(|(t, (first, last, cnt))| {
                let span = last - first + 1;
                (cnt >= 2 && span > LEAF_MAX).then_some((span, t))
            })
            .collect();
        straddlers.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (_, t) in straddlers {
            if deferred.len() >= MAX_DEFERRED_TARGETS {
                break;
            }
            if !deferred_code.contains_key(&t) {
                let code = (deferred.len() + 1) as u32;
                deferred.push(t);
                deferred_code.insert(t, code);
            }
        }

        // Verify that a clean split actually exists at the root before mutating.
        if find_disjoint_split(&sorted, sw_merge, &deferred_code).is_none() {
            continue;
        }

        // Snapshot `sw_merge`'s Phis before mutation.
        let mut sw_merge_phis: Vec<(usize, TypeId, HashMap<BlockId, Operand>)> = Vec::new();
        let mut sw_direct_phi_vals: Vec<Option<Operand>> = Vec::new();
        for (ii, inst) in func.blocks[sw_merge_idx].insts.iter().enumerate() {
            let InstKind::Phi { ty, incoming } = &inst.kind else {
                break;
            };
            let mut map = HashMap::with_capacity(incoming.len());
            for (op, pred) in incoming {
                map.insert(*pred, op.clone());
            }
            sw_direct_phi_vals.push(map.get(&sw_id).cloned());
            sw_merge_phis.push((ii, *ty, map));
        }

        // Allocate root merge (`sw_merge` directly if no deferred targets, else
        // a dedicated `m_tree` block that dispatches `post_target` before `sw_merge`).
        let m_tree_opt = if deferred.is_empty() {
            None
        } else {
            let id = BlockId(func.blocks.len() as u32);
            func.blocks.push(BasicBlock {
                id,
                insts: Vec::new(),
                term: Terminator::Unreachable,
            });
            Some(id)
        };
        let m_root = m_tree_opt.unwrap_or(sw_merge);

        struct TreeBuilder<'a> {
            func: &'a mut PsbFunction,
            merges: &'a mut HashMap<BlockId, StructuredMerge>,
            sw_id: BlockId,
            sw_merge: BlockId,
            cond: Operand,
            cond_ty: TypeId,
            i32_ty: TypeId,
            i1_ty: TypeId,
            default_is_merge: bool,
            has_post_target: bool,
            deferred_code: HashMap<BlockId, u32>,
            case_blocks: HashMap<BlockId, HashSet<usize>>,
            sw_merge_phis: Vec<(usize, TypeId, HashMap<BlockId, Operand>)>,
            sw_direct_phi_vals: Vec<Option<Operand>>,
            moved_merge_preds: HashSet<BlockId>,
        }

        struct NodeExitVals {
            post_target: Option<Operand>,
            phi_vals: Vec<Operand>,
        }

        impl<'a> TreeBuilder<'a> {
            fn alloc_block(&mut self) -> BlockId {
                let id = BlockId(self.func.blocks.len() as u32);
                self.func.blocks.push(BasicBlock {
                    id,
                    insts: Vec::new(),
                    term: Terminator::Unreachable,
                });
                id
            }

            fn populate_merge_phis(
                &mut self,
                merge_bb: BlockId,
                edges: Vec<(BlockId, Option<Operand>, Vec<Operand>)>,
            ) -> NodeExitVals {
                let post_target = if self.has_post_target {
                    let pv = self.func.alloc_value(self.i32_ty);
                    let incoming: Vec<(Operand, BlockId)> = edges
                        .iter()
                        .map(|(pred, pt, _)| {
                            (
                                pt.clone().unwrap_or(Operand::Const(Constant::Int {
                                    ty: self.i32_ty,
                                    value: 0,
                                })),
                                *pred,
                            )
                        })
                        .collect();
                    self.func.blocks[merge_bb.0 as usize].insts.push(Inst {
                        result: Some(pv),
                        kind: InstKind::Phi {
                            ty: self.i32_ty,
                            incoming,
                        },
                    });
                    Some(Operand::Value(pv))
                } else {
                    None
                };

                let mut phi_vals = Vec::with_capacity(self.sw_merge_phis.len());
                for (pi, &(_, phi_ty, _)) in self.sw_merge_phis.iter().enumerate() {
                    let v = self.func.alloc_value(phi_ty);
                    let incoming: Vec<(Operand, BlockId)> = edges
                        .iter()
                        .map(|(pred, _, vals)| (vals[pi].clone(), *pred))
                        .collect();
                    self.func.blocks[merge_bb.0 as usize].insts.push(Inst {
                        result: Some(v),
                        kind: InstKind::Phi {
                            ty: phi_ty,
                            incoming,
                        },
                    });
                    phi_vals.push(Operand::Value(v));
                }

                NodeExitVals {
                    post_target,
                    phi_vals,
                }
            }

            fn build(
                &mut self,
                node_bb: BlockId,
                slice: &[(u64, BlockId)],
                merge_bb: BlockId,
                populate_merge: bool,
            ) -> Option<(NodeExitVals, Option<(BlockId, NodeExitVals, BlockId, NodeExitVals)>)> {
                const LEAF_MAX: usize = 6;

                let split_idx = if slice.len() > LEAF_MAX {
                    find_disjoint_split(slice, self.sw_merge, &self.deferred_code)
                } else {
                    None
                };

                if let Some(m) = split_idx {
                    let pivot = slice[m].0;
                    let left_bb = self.alloc_block();
                    let right_bb = self.alloc_block();
                    let left_merge = self.alloc_block();
                    let right_merge = self.alloc_block();

                    let cmp_v = self.func.alloc_value(self.i1_ty);
                    self.func.blocks[node_bb.0 as usize].insts.push(Inst {
                        result: Some(cmp_v),
                        kind: InstKind::ICmp {
                            pred: ICmpPred::Ult,
                            ty: self.i1_ty,
                            lhs: self.cond.clone(),
                            rhs: Operand::Const(Constant::Int {
                                ty: self.cond_ty,
                                value: u128::from(pivot),
                            }),
                        },
                    });
                    self.func.blocks[node_bb.0 as usize].term = Terminator::CondBr {
                        cond: Operand::Value(cmp_v),
                        true_bb: left_bb,
                        false_bb: right_bb,
                    };
                    self.merges
                        .insert(node_bb, StructuredMerge::Selection { merge: merge_bb });

                    let left_exit = self
                        .build(left_bb, &slice[..m], left_merge, true)
                        .expect("non-root child populates its merge")
                        .0;
                    let right_exit = self
                        .build(right_bb, &slice[m..], right_merge, true)
                        .expect("non-root child populates its merge")
                        .0;

                    self.func.blocks[left_merge.0 as usize].term = Terminator::Br(merge_bb);
                    self.func.blocks[right_merge.0 as usize].term = Terminator::Br(merge_bb);

                    if populate_merge {
                        let exit = self.populate_merge_phis(
                            merge_bb,
                            vec![
                                (left_merge, left_exit.post_target, left_exit.phi_vals),
                                (right_merge, right_exit.post_target, right_exit.phi_vals),
                            ],
                        );
                        Some((exit, None))
                    } else {
                        // Root directly merging at `sw_merge`: return the two
                        // child merge exits for direct splicing into `sw_merge`.
                        let dummy = NodeExitVals {
                            post_target: None,
                            phi_vals: Vec::new(),
                        };
                        Some((dummy, Some((left_merge, left_exit, right_merge, right_exit))))
                    }
                } else {
                    // Leaf node: emit a small `Switch` (<= 6 cases) or single `CondBr`.
                    let mut leaf_cases: Vec<(u128, BlockId)> = Vec::with_capacity(slice.len());
                    let mut edges: Vec<(BlockId, Option<Operand>, Vec<Operand>)> = Vec::new();
                    let mut tramp_for_code: HashMap<u32, BlockId> = HashMap::new();
                    let mut rewritten_targets: HashSet<BlockId> = HashSet::new();

                    let poison_phis = |phis: &[(usize, TypeId, HashMap<BlockId, Operand>)]| -> Vec<Operand> {
                        phis.iter()
                            .map(|&(_, ty, _)| Operand::Const(Constant::Poison(ty)))
                            .collect()
                    };
                    let sw_direct_phis = |phis: &[(usize, TypeId, HashMap<BlockId, Operand>)],
                                          direct: &[Option<Operand>]|
                     -> Vec<Operand> {
                        phis.iter()
                            .enumerate()
                            .map(|(pi, &(_, ty, _))| {
                                direct[pi]
                                    .clone()
                                    .unwrap_or(Operand::Const(Constant::Poison(ty)))
                            })
                            .collect()
                    };

                    // Default edge `node_bb -> merge_bb`.
                    if self.default_is_merge {
                        edges.push((
                            node_bb,
                            self.has_post_target.then_some(Operand::Const(Constant::Int {
                                ty: self.i32_ty,
                                value: 0,
                            })),
                            sw_direct_phis(&self.sw_merge_phis, &self.sw_direct_phi_vals),
                        ));
                    } else {
                        edges.push((
                            node_bb,
                            Some(Operand::Const(Constant::Int {
                                ty: self.i32_ty,
                                value: 1,
                            })),
                            poison_phis(&self.sw_merge_phis),
                        ));
                    }

                    for &(val, target) in slice {
                        if target == self.sw_merge {
                            if self.default_is_merge {
                                continue;
                            }
                            let tramp = *tramp_for_code.entry(0).or_insert_with(|| {
                                let tb = self.alloc_block();
                                self.func.blocks[tb.0 as usize].term = Terminator::Br(merge_bb);
                                edges.push((
                                    tb,
                                    Some(Operand::Const(Constant::Int {
                                        ty: self.i32_ty,
                                        value: 0,
                                    })),
                                    sw_direct_phis(&self.sw_merge_phis, &self.sw_direct_phi_vals),
                                ));
                                tb
                            });
                            leaf_cases.push((u128::from(val), tramp));
                        } else if let Some(&code) = self.deferred_code.get(&target) {
                            let tramp = *tramp_for_code.entry(code).or_insert_with(|| {
                                let tb = self.alloc_block();
                                self.func.blocks[tb.0 as usize].term = Terminator::Br(merge_bb);
                                edges.push((
                                    tb,
                                    Some(Operand::Const(Constant::Int {
                                        ty: self.i32_ty,
                                        value: u128::from(code),
                                    })),
                                    poison_phis(&self.sw_merge_phis),
                                ));
                                tb
                            });
                            leaf_cases.push((u128::from(val), tramp));
                        } else {
                            leaf_cases.push((u128::from(val), target));
                            if rewritten_targets.insert(target) {
                                // Update `target`'s Phis: `sw_id` -> `node_bb`.
                                for inst in &mut self.func.blocks[target.0 as usize].insts {
                                    let InstKind::Phi { incoming, .. } = &mut inst.kind else {
                                        break;
                                    };
                                    for (_, inc_bb) in incoming.iter_mut() {
                                        if *inc_bb == self.sw_id {
                                            *inc_bb = node_bb;
                                        }
                                    }
                                }
                                // Redirect all exits `u -> sw_merge` inside `case_blocks[target]`
                                // to `merge_bb` and collect their `sw_merge` Phi operands.
                                if let Some(cblocks) = self.case_blocks.get(&target).cloned() {
                                    let mut sorted_cb: Vec<usize> = cblocks.into_iter().collect();
                                    sorted_cb.sort_unstable();
                                    for u in sorted_cb {
                                        if self.func.blocks[u]
                                            .term
                                            .successors()
                                            .contains(&self.sw_merge)
                                        {
                                            redirect_terminator(
                                                &mut self.func.blocks[u].term,
                                                self.sw_merge,
                                                merge_bb,
                                            );
                                            let u_id = BlockId(u as u32);
                                            self.moved_merge_preds.insert(u_id);
                                            let vals: Vec<Operand> = self
                                                .sw_merge_phis
                                                .iter()
                                                .map(|&(_, ty, ref map)| {
                                                    map.get(&u_id).cloned().unwrap_or(
                                                        Operand::Const(Constant::Poison(ty)),
                                                    )
                                                })
                                                .collect();
                                            edges.push((
                                                u_id,
                                                self.has_post_target.then_some(Operand::Const(
                                                    Constant::Int {
                                                        ty: self.i32_ty,
                                                        value: 0,
                                                    },
                                                )),
                                                vals,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if leaf_cases.is_empty() {
                        self.func.blocks[node_bb.0 as usize].term = Terminator::Br(merge_bb);
                        self.merges.remove(&node_bb);
                    } else if leaf_cases.len() == 1 {
                        let (lit, tgt) = leaf_cases[0];
                        let eq_v = self.func.alloc_value(self.i1_ty);
                        self.func.blocks[node_bb.0 as usize].insts.push(Inst {
                            result: Some(eq_v),
                            kind: InstKind::ICmp {
                                pred: ICmpPred::Eq,
                                ty: self.i1_ty,
                                lhs: self.cond.clone(),
                                rhs: Operand::Const(Constant::Int {
                                    ty: self.cond_ty,
                                    value: lit,
                                }),
                            },
                        });
                        self.func.blocks[node_bb.0 as usize].term = Terminator::CondBr {
                            cond: Operand::Value(eq_v),
                            true_bb: tgt,
                            false_bb: merge_bb,
                        };
                        self.merges
                            .insert(node_bb, StructuredMerge::Selection { merge: merge_bb });
                    } else {
                        self.func.blocks[node_bb.0 as usize].term = Terminator::Switch {
                            cond: self.cond.clone(),
                            default_bb: merge_bb,
                            cases: leaf_cases,
                        };
                        self.merges
                            .insert(node_bb, StructuredMerge::Selection { merge: merge_bb });
                    }

                    let exit = self.populate_merge_phis(merge_bb, edges);
                    Some((exit, None))
                }
            }
        }

        let mut builder = TreeBuilder {
            func,
            merges,
            sw_id,
            sw_merge,
            cond,
            cond_ty,
            i32_ty,
            i1_ty,
            default_is_merge,
            has_post_target: m_tree_opt.is_some(),
            deferred_code,
            case_blocks,
            sw_merge_phis,
            sw_direct_phi_vals,
            moved_merge_preds: HashSet::new(),
        };

        let (root_exit, direct_children) = builder
            .build(sw_id, &sorted, m_root, m_tree_opt.is_some())
            .expect("root split verified above");

        let moved_preds = builder.moved_merge_preds;
        let phi_count = builder.sw_merge_phis.len();

        if let Some(m_tree) = m_tree_opt {
            // Wire `m_tree` to dispatch deferred targets (`1..=deferred.len()`)
            // and fall through (`0`) to `sw_merge`.
            for &dt in &deferred {
                for inst in &mut func.blocks[dt.0 as usize].insts {
                    let InstKind::Phi { incoming, .. } = &mut inst.kind else {
                        break;
                    };
                    for (_, inc_bb) in incoming.iter_mut() {
                        if *inc_bb == sw_id {
                            *inc_bb = m_tree;
                        }
                    }
                }
            }
            let post_op = root_exit.post_target.expect("m_tree has post_target");
            if deferred.len() == 1 {
                let cmp_v = func.alloc_value(i1_ty);
                func.blocks[m_tree.0 as usize].insts.push(Inst {
                    result: Some(cmp_v),
                    kind: InstKind::ICmp {
                        pred: ICmpPred::Ne,
                        ty: i1_ty,
                        lhs: post_op,
                        rhs: Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: 0,
                        }),
                    },
                });
                func.blocks[m_tree.0 as usize].term = Terminator::CondBr {
                    cond: Operand::Value(cmp_v),
                    true_bb: deferred[0],
                    false_bb: sw_merge,
                };
            } else {
                let post_cases: Vec<(u128, BlockId)> = deferred
                    .iter()
                    .enumerate()
                    .map(|(i, &dt)| ((i + 1) as u128, dt))
                    .collect();
                func.blocks[m_tree.0 as usize].term = Terminator::Switch {
                    cond: post_op,
                    default_bb: sw_merge,
                    cases: post_cases,
                };
            }
            merges.insert(m_tree, StructuredMerge::Selection { merge: sw_merge });

            // Update `sw_merge`'s Phis: replace `sw_id` + `moved_preds` with `m_tree`.
            for pi in 0..phi_count {
                if let InstKind::Phi { incoming, .. } = &mut func.blocks[sw_merge_idx].insts[pi].kind
                {
                    incoming.retain(|(_, b)| *b != sw_id && !moved_preds.contains(b));
                    incoming.push((root_exit.phi_vals[pi].clone(), m_tree));
                }
            }
        } else if let Some((left_merge, left_exit, right_merge, right_exit)) = direct_children {
            // Root merged directly at `sw_merge`: replace `sw_id` + `moved_preds`
            // with `(left_merge, right_merge)`.
            for pi in 0..phi_count {
                if let InstKind::Phi { incoming, .. } = &mut func.blocks[sw_merge_idx].insts[pi].kind
                {
                    incoming.retain(|(_, b)| *b != sw_id && !moved_preds.contains(b));
                    incoming.push((left_exit.phi_vals[pi].clone(), left_merge));
                    incoming.push((right_exit.phi_vals[pi].clone(), right_merge));
                }
            }
        }

        any_lowered = true;
    }

    any_lowered
}

/// Find a balanced split index `m` in `1..slice.len()` (closest to `slice.len() / 2`)
/// such that no non-deferred target `t != sw_merge` appears on both sides of `m`.
fn find_disjoint_split(
    slice: &[(u64, BlockId)],
    sw_merge: BlockId,
    deferred_code: &HashMap<BlockId, u32>,
) -> Option<usize> {
    let n = slice.len();
    if n < 2 {
        return None;
    }
    let mut last_occ: HashMap<BlockId, usize> = HashMap::new();
    for (i, &(_, t)) in slice.iter().enumerate() {
        if t != sw_merge && !deferred_code.contains_key(&t) {
            last_occ.insert(t, i);
        }
    }
    let mut max_end = 0usize;
    let mid = n / 2;
    let mut best: Option<(usize, usize)> = None;
    for i in 0..(n - 1) {
        let (_, t) = slice[i];
        if t != sw_merge && !deferred_code.contains_key(&t) {
            max_end = max_end.max(last_occ[&t]);
        }
        if max_end <= i {
            let split = i + 1;
            let dist = split.abs_diff(mid);
            if best.is_none_or(|(bd, _)| dist < bd) {
                best = Some((dist, split));
            }
        }
    }
    best.map(|(_, s)| s)
}

/// Route multiple `Ret` blocks through a single shared exit block.
fn single_exit(func: &mut PsbFunction) {
    let ret_blocks: Vec<usize> = func
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, bb)| matches!(bb.term, Terminator::Ret(_)))
        .map(|(i, _)| i)
        .collect();
    if ret_blocks.len() < 2 {
        return;
    }

    let exit_id = BlockId(func.blocks.len() as u32);
    let mut incoming: Vec<(Operand, BlockId)> = Vec::new();
    for &bi in &ret_blocks {
        let old = std::mem::replace(&mut func.blocks[bi].term, Terminator::Br(exit_id));
        if let Terminator::Ret(Some(val)) = old {
            incoming.push((val, BlockId(bi as u32)));
        }
    }

    let (insts, term) = if incoming.is_empty() {
        (Vec::new(), Terminator::Ret(None))
    } else {
        let ret_ty = func.ret_ty;
        let phi_val = func.alloc_value(ret_ty);
        (
            vec![Inst {
                result: Some(phi_val),
                kind: InstKind::Phi {
                    ty: ret_ty,
                    incoming,
                },
            }],
            Terminator::Ret(Some(Operand::Value(phi_val))),
        )
    };
    func.blocks.push(BasicBlock {
        id: exit_id,
        insts,
        term,
    });
}

/// Returns `true` if `latch` is a synthetic single-iteration
/// `do { ... } while (false)` break-scope loop latch (`CondBr(false, header, ...)`).
fn is_synthetic_break_latch(func: &PsbFunction, header: usize, latch: usize) -> bool {
    matches!(
        func.blocks[latch].term,
        Terminator::CondBr {
            cond: Operand::Const(Constant::Int { value: 0, .. }),
            true_bb,
            ..
        } if true_bb.0 as usize == header
    )
}

/// Give every loop a dedicated empty latch block `L_cont` (with only `Phi`s +
/// `Br(H)`) AND, when `ensure_single_pre_latch` is set, a dedicated `pre_latch`
/// block (`pre_latch -> L_cont -> H`) when multiple blocks branch to the latch,
/// so `L_cont` starts with a single predecessor.
fn normalize_loop_latches(func: &mut PsbFunction, ensure_single_pre_latch: bool) -> bool {
    let cfg = CfgInfo::build(func);
    let mut loop_headers: Vec<(usize, Vec<usize>)> = Vec::new();
    for h in 0..cfg.n {
        if !cfg.reachable[h] {
            continue;
        }
        let latches: Vec<usize> = cfg.preds[h]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
            .collect();
        if !latches.is_empty() {
            loop_headers.push((h, latches));
        }
    }

    let mut changed = false;
    for (h, latches) in loop_headers {
        if latches.len() == 1 && is_synthetic_break_latch(func, h, latches[0]) {
            continue;
        }
        let h_id = BlockId(h as u32);
        let needs_split = latches.len() > 1
            || latches[0] == h
            || func.blocks[latches[0]]
                .insts
                .iter()
                .any(|inst| !matches!(inst.kind, InstKind::Phi { .. }))
            || !matches!(func.blocks[latches[0]].term, Terminator::Br(t) if t == h_id);
        if needs_split {
            let latch_ids: Vec<BlockId> = latches.iter().map(|&l| BlockId(l as u32)).collect();
            // Insert `pre_latch` collecting all backedges, then `l_cont -> H`.
            let pre_latch = split_edges_into(func, h_id, &latch_ids);
            let _l_cont = split_edges_into(func, h_id, &[pre_latch]);
            changed = true;
        } else if ensure_single_pre_latch {
            // Single empty latch `l -> H`; ensure it also has a pre-latch if
            // multiple blocks branch to it.
            let l = latches[0];
            let l_id = BlockId(l as u32);
            let l_preds: Vec<BlockId> = func
                .blocks
                .iter()
                .filter(|bb| bb.term.successors().contains(&l_id))
                .map(|bb| bb.id)
                .collect();
            if l_preds.len() > 1 {
                let _pre = split_edges_into(func, l_id, &l_preds);
                changed = true;
            }
        }
    }
    changed
}

/// Natural loop body for back edge `latch -> header`.
fn natural_loop(cfg: &CfgInfo, header: usize, latch: usize) -> BTreeSet<usize> {
    let mut body = BTreeSet::from([header]);
    let mut work = vec![latch];
    while let Some(b) = work.pop() {
        if !body.insert(b) {
            continue;
        }
        for &p in &cfg.preds[b] {
            if cfg.reachable[p] {
                work.push(p);
            }
        }
    }
    body
}

/// Compute a loop's structured body and its external exit targets.
///
/// Expands the natural loop with dominated break-forwarding subgraphs (every
/// path from `x` stays strictly dominated by `header` and only terminates at
/// `Unreachable` or reaches other blocks in `body ∪ exits`, e.g., multi-hop
/// inner-loop merge chains `S_inner -> S_mid -> S_outer` or switch trampolines),
/// so outer loops never ping-pong against inner-loop merges.
fn loop_region_and_exits(
    func: &PsbFunction,
    cfg: &CfgInfo,
    header: usize,
    latches: &[usize],
) -> (BTreeSet<usize>, BTreeSet<usize>) {
    let mut body = BTreeSet::from([header]);
    for &l in latches {
        body.extend(natural_loop(cfg, header, l));
    }
    loop {
        let exits: BTreeSet<usize> = body
            .iter()
            .flat_map(|&b| cfg.succs[b].iter().copied())
            .filter(|s| !body.contains(s))
            .collect();
        if exits.len() <= 1 {
            return (body, exits);
        }
        let mut absorbed = false;
        for &x in &exits {
            if x == header || !cfg.dom(header, x) {
                continue;
            }
            // Check whether every path starting at `x` (stopping at any other
            // exit in `exits \ {x}` or re-entry into `body`) stays strictly
            // dominated by `header` and never hits a `Ret` terminator.
            let mut visited: BTreeSet<usize> = BTreeSet::new();
            let mut stack = vec![x];
            let mut all_contained = true;
            while let Some(u) = stack.pop() {
                if body.contains(&u) || (u != x && exits.contains(&u)) {
                    continue;
                }
                if !cfg.dom(header, u) || matches!(func.blocks[u].term, Terminator::Ret(_)) {
                    all_contained = false;
                    break;
                }
                if !visited.insert(u) {
                    continue;
                }
                for &s in &cfg.succs[u] {
                    stack.push(s);
                }
            }
            if all_contained && !visited.is_empty() {
                // Single-entry loop invariant: absorbing `visited` into `body`
                // is only valid if no block outside `body ∪ visited` branches
                // into `visited`. Otherwise `route_multi_exit_loop` would
                // redirect an exit of `visited` to `demux`, turning a path
                // `demux -> other_exit -> ... -> u ∈ visited -> demux` into a
                // two-entry irreducible CFG cycle!
                let single_entry = visited.iter().all(|&u| {
                    cfg.preds[u]
                        .iter()
                        .all(|p| !cfg.reachable[*p] || body.contains(p) || visited.contains(p))
                });
                if single_entry {
                    body.extend(visited);
                    absorbed = true;
                    break;
                }
            }
        }
        if absorbed {
            continue;
        }
        // If all exits are dominated by `header` and form pure unconditional
        // `Br` break-forwarding chains converging at a single common
        // post-dominator `m` (e.g., switch-exit trampolines `{t1, t2, t3}`
        // all branching to the same loop exit / demux block `m`), absorb those
        // trampolines into `body` so the loop retains its single exit `{m}`.
        if exits.iter().all(|&x| x != header && cfg.dom(header, x)) {
            let mut pdom_chains: Vec<Vec<usize>> = Vec::with_capacity(exits.len());
            for &x in &exits {
                let mut chain = Vec::new();
                let mut cur = Some(x);
                let mut seen = HashSet::new();
                while let Some(u) = cur {
                    if !seen.insert(u) {
                        break;
                    }
                    chain.push(u);
                    cur = cfg.ipdom[u];
                }
                pdom_chains.push(chain);
            }
            let common_m = pdom_chains[0].iter().copied().find(|&cand| {
                cand != header
                    && !body.contains(&cand)
                    && cfg.dom(header, cand)
                    && pdom_chains[1..].iter().all(|c| c.contains(&cand))
            });
            if let Some(m) = common_m {
                let mut visited: BTreeSet<usize> = BTreeSet::new();
                let mut stack: Vec<usize> = exits.iter().copied().collect();
                let mut all_pure_br = true;
                while let Some(u) = stack.pop() {
                    if u == m || body.contains(&u) {
                        continue;
                    }
                    if !cfg.dom(header, u) || !matches!(func.blocks[u].term, Terminator::Br(_)) {
                        all_pure_br = false;
                        break;
                    }
                    if !visited.insert(u) {
                        continue;
                    }
                    for &s in &cfg.succs[u] {
                        stack.push(s);
                    }
                }
                if all_pure_br && !visited.is_empty() {
                    let single_entry = visited.iter().all(|&u| {
                        cfg.preds[u]
                            .iter()
                            .all(|p| !cfg.reachable[*p] || body.contains(p) || visited.contains(p))
                    });
                    if single_entry {
                        body.extend(visited);
                        continue;
                    }
                }
            }
        }
        return (body, exits);
    }
}

/// Perform one multi-exit loop normalization step if any loop currently has
/// `> 1` exit (used inside the Step 6 convergence loop if cloning/splitting
/// introduces an extra loop exit).
fn normalize_loop_exits_step(func: &mut PsbFunction, i32_ty: TypeId) -> bool {
    let cfg = CfgInfo::build(func);
    let mut loops: Vec<(usize, BTreeSet<usize>, BTreeSet<usize>)> = Vec::new();
    for h in 0..cfg.n {
        if !cfg.reachable[h] {
            continue;
        }
        let latches: Vec<usize> = cfg.preds[h]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
            .collect();
        if latches.is_empty() {
            continue;
        }
        let (body, exits) = loop_region_and_exits(func, &cfg, h, &latches);
        if exits.len() > 1 {
            loops.push((h, body, exits));
        }
    }
    if loops.is_empty() {
        return false;
    }
    loops.sort_by_key(|(_, body, _)| body.len());
    let (_h, body, exit_targets) = loops.into_iter().next().unwrap();
    let exits: Vec<usize> = exit_targets.into_iter().collect();
    route_multi_exit_loop(func, &cfg, &body, &exits, i32_ty);
    true
}

/// Compute immediate post-dominator within a loop's continuing subgraph
/// (nodes inside `body` that can reach `latch` without traversing `header`).
fn loop_continuing_ipdom(
    cfg: &CfgInfo,
    header: usize,
    body: &BTreeSet<usize>,
    latch: usize,
) -> HashMap<usize, Option<usize>> {
    // Find all nodes in `body` that can reach `latch` without going through
    // `header` (except starting at `header`).
    let mut rev_reach: BTreeSet<usize> = BTreeSet::from([latch]);
    let mut work = vec![latch];
    while let Some(u) = work.pop() {
        if u == header {
            continue;
        }
        for &p in &cfg.preds[u] {
            if body.contains(&p) && rev_reach.insert(p) {
                work.push(p);
            }
        }
    }

    // Build reversed graph with `latch` as the unique root (node index 0).
    let mut nodes: Vec<usize> = vec![latch];
    let mut node_to_idx: HashMap<usize, usize> = HashMap::new();
    node_to_idx.insert(latch, 0);
    for &b in &rev_reach {
        if b != latch {
            let idx = nodes.len();
            nodes.push(b);
            node_to_idx.insert(b, idx);
        }
    }
    let m = nodes.len();
    let mut r_preds: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut r_succs: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (ui, &u) in nodes.iter().enumerate() {
        if u == latch {
            continue;
        }
        for &s in &cfg.succs[u] {
            if s == header {
                continue;
            }
            if let Some(&si) = node_to_idx.get(&s) {
                // Original edge `u -> s` becomes reversed edge `s -> u`.
                r_succs[si].push(ui);
                r_preds[ui].push(si);
            }
        }
    }
    let reach = compute_reachable(m, &r_succs);
    let idom = compute_idom(m, &r_preds, &r_succs, &reach);
    let mut out = HashMap::with_capacity(m);
    for (ui, &u) in nodes.iter().enumerate() {
        out.insert(u, idom[ui].map(|p| nodes[p]));
    }
    out
}

/// Ensure every natural loop has at most 1 exit target block, and that exit
/// target is strictly dominated by the loop header.
fn normalize_loop_exits(func: &mut PsbFunction, i32_ty: TypeId) -> Result<(), TranslateError> {
    // Phase A: Demux multi-exit loops (innermost-first).
    let max_iters = (func.blocks.len() * 4).max(32);
    let mut converged_a = false;
    for _ in 0..max_iters {
        let cfg = CfgInfo::build(func);
        let mut loops: Vec<(usize, BTreeSet<usize>, BTreeSet<usize>)> = Vec::new();
        for h in 0..cfg.n {
            if !cfg.reachable[h] {
                continue;
            }
            let latches: Vec<usize> = cfg.preds[h]
                .iter()
                .copied()
                .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let (body, exits) = loop_region_and_exits(func, &cfg, h, &latches);
            if exits.len() > 1 {
                loops.push((h, body, exits));
            }
        }
        if loops.is_empty() {
            converged_a = true;
            break;
        }
        loops.sort_by_key(|(_, body, _)| body.len());
        let (_h, body, exit_targets) = loops.into_iter().next().unwrap();
        let exits: Vec<usize> = exit_targets.into_iter().collect();
        route_multi_exit_loop(func, &cfg, &body, &exits, i32_ty);
    }
    if !converged_a {
        return Err(struct_err(format!(
            "loop exit normalization (multi-exit) did not converge in {}",
            func.name
        )));
    }

    // Phase B: Isolate single-exit loops whose exit is not dominated by the
    // loop header (outermost-first so nested loops break cleanly through
    // isolated outer merges).
    for _ in 0..max_iters {
        let cfg = CfgInfo::build(func);
        let mut loops: Vec<(usize, BTreeSet<usize>, usize)> = Vec::new();
        for h in 0..cfg.n {
            if !cfg.reachable[h] {
                continue;
            }
            let latches: Vec<usize> = cfg.preds[h]
                .iter()
                .copied()
                .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let (body, exits) = loop_region_and_exits(func, &cfg, h, &latches);
            if exits.len() == 1 {
                let exit = *exits.iter().next().unwrap();
                if !cfg.dom(h, exit) {
                    loops.push((h, body, exit));
                }
            }
        }
        if loops.is_empty() {
            return Ok(());
        }
        // Largest body first (outermost first).
        loops.sort_by_key(|a| std::cmp::Reverse(a.1.len()));
        let (_h, body, exit) = loops.into_iter().next().unwrap();
        let inside_preds: Vec<BlockId> = cfg.preds[exit]
            .iter()
            .copied()
            .filter(|p| body.contains(p))
            .map(|p| BlockId(p as u32))
            .collect();
        split_edges_into(func, BlockId(exit as u32), &inside_preds);
    }
    Err(struct_err(format!(
        "loop exit normalization did not converge in {}",
        func.name
    )))
}

/// Route all edges leaving `body` to `exits[0..m]` through a single new demux
/// block dominated by the loop header, preserving SSA validity.
fn route_multi_exit_loop(
    func: &mut PsbFunction,
    cfg: &CfgInfo,
    body: &BTreeSet<usize>,
    exits: &[usize],
    i32_ty: TypeId,
) {
    let exit_index_of: HashMap<usize, usize> = exits
        .iter()
        .enumerate()
        .map(|(idx, &e)| (e, idx))
        .collect();

    // First, collect every exiting edge `(u in body, e in exits)`.
    // If a block `u` exits to >= 2 different `exits` (e.g. CondBr/Switch), split
    // each exiting edge through a tiny edge block so every predecessor of
    // `demux` uniquely identifies one `exit_idx`.
    let mut demux_edges: Vec<(BlockId, usize)> = Vec::new(); // (pred_of_demux, exit_idx)
    let demux_id = BlockId(func.blocks.len() as u32);
    // Reserve `demux_id` by pushing a placeholder now.
    func.blocks.push(BasicBlock {
        id: demux_id,
        insts: Vec::new(),
        term: Terminator::Unreachable,
    });

    // Track for each original `(u, exit_bb)` edge what the new predecessor
    // feeding `demux_id` is (either `u` itself or a new split edge block).
    let mut edge_pred_map: HashMap<(BlockId, BlockId), BlockId> = HashMap::new();

    let body_vec: Vec<usize> = body.iter().copied().collect();
    for u in body_vec {
        let u_id = BlockId(u as u32);
        let exiting_targets: Vec<usize> = cfg.succs[u]
            .iter()
            .copied()
            .filter(|s| exit_index_of.contains_key(s))
            .collect();
        if exiting_targets.is_empty() {
            continue;
        }
        if exiting_targets.len() == 1 {
            let e = exiting_targets[0];
            let e_id = BlockId(e as u32);
            redirect_terminator(&mut func.blocks[u].term, e_id, demux_id);
            edge_pred_map.insert((u_id, e_id), u_id);
            demux_edges.push((u_id, exit_index_of[&e]));
        } else {
            for e in exiting_targets {
                let e_id = BlockId(e as u32);
                let split_id = BlockId(func.blocks.len() as u32);
                func.blocks.push(BasicBlock {
                    id: split_id,
                    insts: Vec::new(),
                    term: Terminator::Br(demux_id),
                });
                redirect_terminator(&mut func.blocks[u].term, e_id, split_id);
                edge_pred_map.insert((u_id, e_id), split_id);
                demux_edges.push((split_id, exit_index_of[&e]));
            }
        }
    }

    // Map each `pred_of_demux` back to its original block in `body` (for
    // dominance queries against the pre-edit CFG).
    let mut orig_block_of_pred: HashMap<BlockId, usize> = HashMap::new();
    for (&(orig_u, _), &demux_pred) in &edge_pred_map {
        orig_block_of_pred.insert(demux_pred, orig_u.0 as usize);
    }

    // Build `exit_id` Phi in `demux`.
    let exit_id_val = func.alloc_value(i32_ty);
    let mut demux_phis: Vec<Inst> = vec![Inst {
        result: Some(exit_id_val),
        kind: InstKind::Phi {
            ty: i32_ty,
            incoming: demux_edges
                .iter()
                .map(|&(pred_bb, idx)| {
                    (
                        Operand::Const(Constant::Int {
                            ty: i32_ty,
                            value: idx as u128,
                        }),
                        pred_bb,
                    )
                })
                .collect(),
        },
    }];

    // Rewrite every Phi in each `exits[j]` whose incoming predecessor came from `body`.
    for &e in exits {
        let e_id = BlockId(e as u32);
        let old_insts = std::mem::take(&mut func.blocks[e].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for mut inst in old_insts {
            if let InstKind::Phi { ty, incoming } = &mut inst.kind {
                let phi_ty = *ty;
                let mut from_body: HashMap<BlockId, Operand> = HashMap::new();
                let mut kept: Vec<(Operand, BlockId)> = Vec::new();
                for (op, inc_bb) in incoming.drain(..) {
                    if let Some(&demux_pred) = edge_pred_map.get(&(inc_bb, e_id)) {
                        from_body.insert(demux_pred, op);
                    } else {
                        kept.push((op, inc_bb));
                    }
                }
                if !from_body.is_empty() {
                    let demux_val = func.alloc_value(phi_ty);
                    let demux_in: Vec<(Operand, BlockId)> = demux_edges
                        .iter()
                        .map(|&(pred_bb, _)| {
                            let op = from_body
                                .get(&pred_bb)
                                .cloned()
                                .unwrap_or(Operand::Const(Constant::Poison(phi_ty)));
                            (op, pred_bb)
                        })
                        .collect();
                    demux_phis.push(Inst {
                        result: Some(demux_val),
                        kind: InstKind::Phi {
                            ty: phi_ty,
                            incoming: demux_in,
                        },
                    });
                    kept.push((Operand::Value(demux_val), demux_id));
                }
                *incoming = kept;
            }
            new_insts.push(inst);
        }
        func.blocks[e].insts = new_insts;
    }

    // Repair any non-Phi SSA value defined inside `body` that is used outside
    // `body` (whose defining block may no longer dominate `demux`).
    let mut def_in_body: HashMap<ValueId, usize> = HashMap::new();
    for &b in body {
        for inst in &func.blocks[b].insts {
            if let Some(res) = inst.result {
                def_in_body.insert(res, b);
            }
        }
    }
    let mut needs_demux_phi: BTreeSet<ValueId> = BTreeSet::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        if body.contains(&bi) || bi == demux_id.0 as usize {
            continue;
        }
        for inst in &bb.insts {
            if let InstKind::Phi { incoming, .. } = &inst.kind {
                for (op, inc_bb) in incoming {
                    if *inc_bb != demux_id
                        && !body.contains(&(inc_bb.0 as usize))
                        && let Some(v) = op.as_value()
                        && def_in_body.contains_key(&v)
                    {
                        needs_demux_phi.insert(v);
                    }
                }
                continue;
            }
            inst.kind.visit_operands(|op| {
                if let Some(v) = op.as_value()
                    && def_in_body.contains_key(&v)
                {
                    needs_demux_phi.insert(v);
                }
            });
        }
        bb.term.visit_operands(|op| {
            if let Some(v) = op.as_value()
                && def_in_body.contains_key(&v)
            {
                needs_demux_phi.insert(v);
            }
        });
    }
    if !needs_demux_phi.is_empty() {
        let mut val_remap: HashMap<ValueId, ValueId> = HashMap::new();
        for v in needs_demux_phi {
            let def_b = def_in_body[&v];
            let v_ty = func.value_ty(v);
            let new_v = func.alloc_value(v_ty);
            let demux_in: Vec<(Operand, BlockId)> = demux_edges
                .iter()
                .map(|&(pred_bb, _)| {
                    let orig_u = orig_block_of_pred[&pred_bb];
                    let op = if cfg.dom(def_b, orig_u) {
                        Operand::Value(v)
                    } else {
                        Operand::Const(Constant::Poison(v_ty))
                    };
                    (op, pred_bb)
                })
                .collect();
            demux_phis.push(Inst {
                result: Some(new_v),
                kind: InstKind::Phi {
                    ty: v_ty,
                    incoming: demux_in,
                },
            });
            val_remap.insert(v, new_v);
        }
        for (bi, bb) in func.blocks.iter_mut().enumerate() {
            if body.contains(&bi) || bi == demux_id.0 as usize {
                continue;
            }
            for inst in &mut bb.insts {
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (op, inc_bb) in incoming.iter_mut() {
                        if *inc_bb != demux_id
                            && !body.contains(&(inc_bb.0 as usize))
                            && let Operand::Value(v) = op
                            && let Some(&nv) = val_remap.get(v)
                        {
                            *v = nv;
                        }
                    }
                    continue;
                }
                inst.kind.visit_operands_mut(|op| {
                    if let Operand::Value(v) = op
                        && let Some(&nv) = val_remap.get(v)
                    {
                        *v = nv;
                    }
                });
            }
            bb.term.visit_operands_mut(|op| {
                if let Operand::Value(v) = op
                    && let Some(&nv) = val_remap.get(v)
                {
                    *v = nv;
                }
            });
        }
    }

    // Wire `demux`'s terminator to dispatch to `exits[0..m]`.
    let demux_term = Terminator::Switch {
        cond: Operand::Value(exit_id_val),
        default_bb: BlockId(exits[0] as u32),
        cases: exits
            .iter()
            .enumerate()
            .skip(1)
            .map(|(idx, &e)| (idx as u128, BlockId(e as u32)))
            .collect(),
    };
    func.blocks[demux_id.0 as usize].insts = demux_phis;
    func.blocks[demux_id.0 as usize].term = demux_term;
}

/// Ensure no loop header also acts as a selection or switch header, and no
/// loop header contains instructions that emit mid-block SPIR-V control-flow
/// splits (which would shift `OpLoopMerge` away from the loop-header entry
/// label targeted by back-edges).
fn normalize_loop_headers(module: &PsbModule, func: &mut PsbFunction) -> bool {
    let mut changed = false;
    let limit = func.blocks.len().max(1);
    for _ in 0..limit {
        let cfg = CfgInfo::build(func);
        let mut split_header: Option<(BlockId, Vec<BlockId>)> = None;
        for h in 0..cfg.n {
            if !cfg.reachable[h] {
                continue;
            }
            let latches: Vec<usize> = cfg.preds[h]
                .iter()
                .copied()
                .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
                .collect();
            let [latch] = latches.as_slice() else {
                continue;
            };
            let (_body, exit_targets) = loop_region_and_exits(func, &cfg, h, &[*latch]);
            let loop_merge = if exit_targets.len() == 1 {
                Some(*exit_targets.iter().next().unwrap())
            } else {
                None
            };
            let has_mid_block_split = func.blocks[h].insts.iter().any(|inst| {
                matches!(
                    &inst.kind,
                    InstKind::Call {
                        callee: super::ir::Callee::Direct(cid),
                        ..
                    } if {
                        let name = module.func(*cid).name.as_str();
                        name.starts_with("llvm.memcpy.")
                            || name.starts_with("llvm.memmove.")
                            || name.starts_with("llvm.memset.")
                            || (name.contains("texture2d") && name.contains("sample"))
                    }
                )
            });
            let needs_split = has_mid_block_split
                || match &func.blocks[h].term {
                    Terminator::Switch { .. } => true,
                    Terminator::CondBr {
                        true_bb, false_bb, ..
                    } => {
                        let t = true_bb.0 as usize;
                        let f = false_bb.0 as usize;
                        let touches_exit_or_latch = Some(t) == loop_merge
                            || Some(f) == loop_merge
                            || t == *latch
                            || f == *latch;
                        !touches_exit_or_latch
                    }
                    _ => false,
                };
            if needs_split {
                let preds: Vec<BlockId> = cfg.preds[h]
                    .iter()
                    .copied()
                    .filter(|&p| cfg.reachable[p])
                    .map(|p| BlockId(p as u32))
                    .collect();
                split_header = Some((BlockId(h as u32), preds));
                break;
            }
        }
        let Some((h_id, preds)) = split_header else {
            break;
        };
        split_edges_into(func, h_id, &preds);
        changed = true;
    }
    changed
}

/// Fold short-circuit `CondBr` chains (`b0 -> b1 -> ... -> bk`, all sharing a
/// common non-`ipdom` branch target `shared_t`) into a single join block that
/// selects between `other_t` and `shared_t` via an `i1` Phi. This prevents
/// exponential tail-duplication in `isolate_shared_selection_paths` for
/// `if (a && b && c) { then } else { large_else }` and chained guard checks
/// (`if (a) goto tail; if (b) goto tail; ...`) with zero block cloning.
fn fold_short_circuit_chains(func: &mut PsbFunction, i1_ty: TypeId) -> bool {
    let cfg = CfgInfo::build(func);
    let mut loop_headers: HashSet<usize> = HashSet::new();
    for h in 0..cfg.n {
        if cfg.reachable[h]
            && cfg.preds[h]
                .iter()
                .any(|&p| cfg.reachable[p] && cfg.dom(h, p))
        {
            loop_headers.insert(h);
        }
    }

    let mut touched: HashSet<usize> = HashSet::new();
    let mut changed = false;

    for b0 in 0..cfg.n {
        if !cfg.reachable[b0] || touched.contains(&b0) || loop_headers.contains(&b0) {
            continue;
        }
        let Terminator::CondBr {
            true_bb: t0,
            false_bb: f0,
            ..
        } = func.blocks[b0].term
        else {
            continue;
        };
        let t0i = t0.0 as usize;
        let f0i = f0.0 as usize;
        if t0i == f0i || t0i >= cfg.n || f0i >= cfg.n {
            continue;
        }

        // Try both arm assignments: `(shared_t, next)` = `(f0, t0)` or `(t0, f0)`.
        let mut found: Option<(Vec<usize>, usize, usize)> = None;
        for (shared_t, first_next) in [(f0i, t0i), (t0i, f0i)] {
            if shared_t == b0
                || first_next == b0
                || touched.contains(&shared_t)
                || cfg.ipdom[b0] == Some(shared_t)
            {
                continue;
            }
            let mut chain = vec![b0];
            let mut prev = b0;
            let mut cur = first_next;
            while cur < cfg.n
                && cfg.reachable[cur]
                && !touched.contains(&cur)
                && !loop_headers.contains(&cur)
                && cur != shared_t
                && !chain.contains(&cur)
            {
                // `cur` must have `prev` as its sole reachable predecessor.
                let mut sole_pred = true;
                let mut saw_prev = false;
                for &p in &cfg.preds[cur] {
                    if !cfg.reachable[p] {
                        continue;
                    }
                    if p == prev {
                        saw_prev = true;
                    } else {
                        sole_pred = false;
                        break;
                    }
                }
                if !sole_pred || !saw_prev {
                    break;
                }
                let Terminator::CondBr {
                    true_bb: tc,
                    false_bb: fc,
                    ..
                } = func.blocks[cur].term
                else {
                    break;
                };
                let tci = tc.0 as usize;
                let fci = fc.0 as usize;
                if tci == fci || tci >= cfg.n || fci >= cfg.n {
                    break;
                }
                if tci == shared_t {
                    chain.push(cur);
                    prev = cur;
                    cur = fci;
                } else if fci == shared_t {
                    chain.push(cur);
                    prev = cur;
                    cur = tci;
                } else {
                    break;
                }
            }
            if chain.len() >= 2
                && cur < cfg.n
                && cur != shared_t
                && !touched.contains(&cur)
                && !chain.contains(&cur)
            {
                found = Some((chain, shared_t, cur));
                break;
            }
        }

        let Some((chain, shared_t, other_t)) = found else {
            continue;
        };

        let bk = *chain.last().unwrap();
        let (ck, tk, fk) = match &func.blocks[bk].term {
            Terminator::CondBr {
                cond,
                true_bb,
                false_bb,
            } => (cond.clone(), *true_bb, *false_bb),
            _ => continue,
        };
        let shared_id = BlockId(shared_t as u32);
        let bk_id = BlockId(bk as u32);
        let shared_is_true = tk == shared_id;
        let join_id = BlockId(func.blocks.len() as u32);

        // Build `go_cond` Phi in `join_id`: short-circuit predecessors force the
        // `shared_t` arm; `bk` supplies its live branch condition `ck`.
        let go_cond = func.alloc_value(i1_ty);
        let short_const = Operand::Const(Constant::Int {
            ty: i1_ty,
            value: u128::from(shared_is_true),
        });
        let mut go_incoming: Vec<(Operand, BlockId)> = Vec::with_capacity(chain.len());
        for &b in &chain[..chain.len() - 1] {
            go_incoming.push((short_const.clone(), BlockId(b as u32)));
        }
        go_incoming.push((ck, bk_id));
        let mut join_phis: Vec<Inst> = vec![Inst {
            result: Some(go_cond),
            kind: InstKind::Phi {
                ty: i1_ty,
                incoming: go_incoming,
            },
        }];

        // Redirect `chain[0..k-1]`'s `shared_t` edge to `join_id`, and make `bk`
        // branch unconditionally to `join_id`.
        for &b in &chain[..chain.len() - 1] {
            redirect_terminator(&mut func.blocks[b].term, shared_id, join_id);
        }
        func.blocks[bk].term = Terminator::Br(join_id);

        let chain_set: HashSet<usize> = chain.iter().copied().collect();
        let chain_id_set: HashSet<BlockId> = chain.iter().map(|&b| BlockId(b as u32)).collect();

        // Lift `shared_t` Phis from `chain` into `join_id`.
        let old_shared_insts = std::mem::take(&mut func.blocks[shared_t].insts);
        let mut new_shared_insts = Vec::with_capacity(old_shared_insts.len());
        for mut inst in old_shared_insts {
            if let InstKind::Phi { ty, incoming } = &mut inst.kind {
                let phi_ty = *ty;
                let mut from_chain: HashMap<BlockId, Operand> = HashMap::new();
                let mut kept: Vec<(Operand, BlockId)> = Vec::new();
                for (op, inc_bb) in incoming.drain(..) {
                    if chain_id_set.contains(&inc_bb) {
                        from_chain.insert(inc_bb, op);
                    } else {
                        kept.push((op, inc_bb));
                    }
                }
                if !from_chain.is_empty() {
                    let lifted = func.alloc_value(phi_ty);
                    let lifted_in: Vec<(Operand, BlockId)> = chain
                        .iter()
                        .map(|&b| {
                            let bid = BlockId(b as u32);
                            let op = from_chain
                                .get(&bid)
                                .cloned()
                                .unwrap_or(Operand::Const(Constant::Poison(phi_ty)));
                            (op, bid)
                        })
                        .collect();
                    join_phis.push(Inst {
                        result: Some(lifted),
                        kind: InstKind::Phi {
                            ty: phi_ty,
                            incoming: lifted_in,
                        },
                    });
                    kept.push((Operand::Value(lifted), join_id));
                }
                *incoming = kept;
            }
            new_shared_insts.push(inst);
        }
        func.blocks[shared_t].insts = new_shared_insts;

        // Update `other_t` Phis referencing `bk_id` -> `join_id`.
        for inst in &mut func.blocks[other_t].insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                for (_, inc_bb) in incoming.iter_mut() {
                    if *inc_bb == bk_id {
                        *inc_bb = join_id;
                    }
                }
            }
        }

        // Lift any SSA value defined in `chain[1..]` that is used outside `chain`
        // (including `other_t` Phis now referencing `join_id`) into `join_id`.
        let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
        for (pos, &b) in chain.iter().enumerate().skip(1) {
            for inst in &func.blocks[b].insts {
                if let Some(res) = inst.result {
                    def_pos.insert(res, pos);
                }
            }
        }
        if !def_pos.is_empty() {
            let mut needs_lift: BTreeSet<ValueId> = BTreeSet::new();
            for (bi, bb) in func.blocks.iter().enumerate() {
                if chain_set.contains(&bi) {
                    continue;
                }
                for inst in &bb.insts {
                    if let InstKind::Phi { incoming, .. } = &inst.kind {
                        for (op, inc_bb) in incoming {
                            if !chain_id_set.contains(inc_bb)
                                && let Some(v) = op.as_value()
                                && def_pos.contains_key(&v)
                            {
                                needs_lift.insert(v);
                            }
                        }
                        continue;
                    }
                    inst.kind.visit_operands(|op| {
                        if let Some(v) = op.as_value()
                            && def_pos.contains_key(&v)
                        {
                            needs_lift.insert(v);
                        }
                    });
                }
                bb.term.visit_operands(|op| {
                    if let Some(v) = op.as_value()
                        && def_pos.contains_key(&v)
                    {
                        needs_lift.insert(v);
                    }
                });
            }

            if !needs_lift.is_empty() {
                let mut val_remap: HashMap<ValueId, ValueId> = HashMap::new();
                for v in needs_lift {
                    let pos = def_pos[&v];
                    let v_ty = func.value_ty(v);
                    let new_v = func.alloc_value(v_ty);
                    let lifted_in: Vec<(Operand, BlockId)> = chain
                        .iter()
                        .enumerate()
                        .map(|(i, &b)| {
                            let op = if i >= pos {
                                Operand::Value(v)
                            } else {
                                Operand::Const(Constant::Poison(v_ty))
                            };
                            (op, BlockId(b as u32))
                        })
                        .collect();
                    join_phis.push(Inst {
                        result: Some(new_v),
                        kind: InstKind::Phi {
                            ty: v_ty,
                            incoming: lifted_in,
                        },
                    });
                    val_remap.insert(v, new_v);
                }

                for (bi, bb) in func.blocks.iter_mut().enumerate() {
                    if chain_set.contains(&bi) {
                        continue;
                    }
                    for inst in &mut bb.insts {
                        if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                            for (op, inc_bb) in incoming.iter_mut() {
                                if !chain_id_set.contains(inc_bb)
                                    && let Operand::Value(v) = op
                                    && let Some(&nv) = val_remap.get(v)
                                {
                                    *v = nv;
                                }
                            }
                            continue;
                        }
                        inst.kind.visit_operands_mut(|op| {
                            if let Operand::Value(v) = op
                                && let Some(&nv) = val_remap.get(v)
                            {
                                *v = nv;
                            }
                        });
                    }
                    bb.term.visit_operands_mut(|op| {
                        if let Operand::Value(v) = op
                            && let Some(&nv) = val_remap.get(v)
                        {
                            *v = nv;
                        }
                    });
                }
            }
        }

        func.blocks.push(BasicBlock {
            id: join_id,
            insts: join_phis,
            term: Terminator::CondBr {
                cond: Operand::Value(go_cond),
                true_bb: tk,
                false_bb: fk,
            },
        });

        for &b in &chain {
            touched.insert(b);
        }
        touched.insert(shared_t);
        touched.insert(other_t);
        changed = true;
    }

    changed
}

/// Ensure every target of every `Switch` is either dominated by the switch
/// header or is the switch's immediate post-dominator (`merge`).
fn ensure_switch_targets_dominated(func: &mut PsbFunction) -> bool {
    let cfg = CfgInfo::build(func);
    let mut changed = false;
    for b in 0..cfg.n {
        if !cfg.reachable[b] {
            continue;
        }
        let Terminator::Switch {
            default_bb, cases, ..
        } = &func.blocks[b].term
        else {
            continue;
        };
        let ipdom = cfg.ipdom[b];
        let mut unique_targets: Vec<BlockId> = Vec::new();
        if !unique_targets.contains(default_bb) {
            unique_targets.push(*default_bb);
        }
        for &(_, t) in cases {
            if !unique_targets.contains(&t) {
                unique_targets.push(t);
            }
        }
        let mut bad_targets: Vec<BlockId> = Vec::new();
        for t in unique_targets {
            let ti = t.0 as usize;
            if Some(ti) != ipdom && !cfg.dom(b, ti) {
                bad_targets.push(t);
            }
        }
        if bad_targets.is_empty() {
            continue;
        }
        // Insert one trampoline block per non-dominated target.
        let b_id = BlockId(b as u32);
        for target in bad_targets {
            let tramp_id = BlockId(func.blocks.len() as u32);
            func.blocks.push(BasicBlock {
                id: tramp_id,
                insts: Vec::new(),
                term: Terminator::Br(target),
            });
            redirect_terminator(&mut func.blocks[b].term, target, tramp_id);
            // Update Phis in `target` referencing `b_id` -> `tramp_id`.
            for inst in &mut func.blocks[target.0 as usize].insts {
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (_, inc_bb) in incoming.iter_mut() {
                        if *inc_bb == b_id {
                            *inc_bb = tramp_id;
                        }
                    }
                }
            }
        }
        changed = true;
    }
    changed
}

/// Verify that no `OpSwitch` target fails structural dominance from the switch
/// header (either not CFG-dominated by the switch or equal to an enclosing
/// loop's merge/continue/header target).
fn ensure_switch_merges_valid(
    func: &mut PsbFunction,
    merges: &HashMap<BlockId, StructuredMerge>,
) -> bool {
    let cfg = CfgInfo::build(func);
    let mut loop_constructs: Vec<(usize, usize, usize)> = Vec::new();
    for (&header, &merge) in merges {
        if let StructuredMerge::Loop {
            merge: lm,
            continue_target: lc,
        } = merge
        {
            loop_constructs.push((header.0 as usize, lm.0 as usize, lc.0 as usize));
        }
    }

    let mut changed = false;
    for b in 0..cfg.n {
        if !cfg.reachable[b] {
            continue;
        }
        let Terminator::Switch {
            default_bb, cases, ..
        } = &func.blocks[b].term
        else {
            continue;
        };
        let b_id = BlockId(b as u32);
        let sw_merge = match merges.get(&b_id) {
            Some(StructuredMerge::Selection { merge }) => *merge,
            _ => continue,
        };
        let mut enclosing_loop_targets: HashSet<usize> = HashSet::new();
        for &(lh, lm, lc) in &loop_constructs {
            if cfg.dom(lh, b) && !cfg.dom(lm, b) {
                enclosing_loop_targets.insert(lh);
                enclosing_loop_targets.insert(lm);
                enclosing_loop_targets.insert(lc);
            }
        }
        let mut unique_targets = vec![*default_bb];
        for &(_, t) in cases {
            if !unique_targets.contains(&t) {
                unique_targets.push(t);
            }
        }
        let mut bad = Vec::new();
        for t in unique_targets {
            let ti = t.0 as usize;
            if t != sw_merge && (!cfg.dom(b, ti) || enclosing_loop_targets.contains(&ti)) {
                bad.push(t);
            }
        }
        if bad.is_empty() {
            continue;
        }
        for target in bad {
            let tramp_id = BlockId(func.blocks.len() as u32);
            func.blocks.push(BasicBlock {
                id: tramp_id,
                insts: Vec::new(),
                term: Terminator::Br(target),
            });
            redirect_terminator(&mut func.blocks[b].term, target, tramp_id);
            for inst in &mut func.blocks[target.0 as usize].insts {
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (_, inc_bb) in incoming.iter_mut() {
                        if *inc_bb == b_id {
                            *inc_bb = tramp_id;
                        }
                    }
                }
            }
        }
        changed = true;
    }
    changed
}

/// Enforce SPIR-V `OpSwitch` case-construct rules:
/// - At most ONE other case construct may branch (fall through) into any case
///   target `T`.
/// - Separate case constructs may not converge at a shared non-target
///   intermediate block inside the switch construct (`!= sw_merge`).
///
/// Prefers a zero-cloning `inner_sw` factoring (1 new block: groups the cases
/// converging at a shared target or intermediate block under a nested
/// `OpSwitch`), falling back to cloning only for tiny regions (`<= 32` blocks)
/// so block counts can never blow up exponentially.
fn isolate_switch_case_constructs(
    func: &mut PsbFunction,
    merges: &HashMap<BlockId, StructuredMerge>,
) -> bool {
    let cfg = CfgInfo::build(func);
    let mut loop_constructs: Vec<(usize, usize, usize)> = Vec::new();
    for (&header, &merge) in merges {
        if let StructuredMerge::Loop {
            merge: lm,
            continue_target: lc,
        } = merge
        {
            loop_constructs.push((header.0 as usize, lm.0 as usize, lc.0 as usize));
        }
    }

    for sw in 0..cfg.n {
        if !cfg.reachable[sw] {
            continue;
        }
        let Terminator::Switch {
            cond,
            default_bb,
            cases,
        } = &func.blocks[sw].term
        else {
            continue;
        };
        let sw_cond = cond.clone();
        let sw_default = *default_bb;
        let sw_cases = cases.clone();

        let sw_id = BlockId(sw as u32);
        let sw_merge = match merges.get(&sw_id) {
            Some(StructuredMerge::Selection { merge }) => merge.0 as usize,
            _ => continue,
        };

        let mut enclosing_loop_targets: HashSet<usize> = HashSet::new();
        let mut enclosing_loops: Vec<(usize, usize, usize)> = Vec::new();
        for &(lh, lm, lc) in &loop_constructs {
            if cfg.dom(lh, sw) && !cfg.dom(lm, sw) {
                enclosing_loop_targets.insert(lh);
                enclosing_loop_targets.insert(lm);
                enclosing_loop_targets.insert(lc);
                enclosing_loops.push((lh, lm, lc));
            }
        }

        // Collect distinct direct case targets != sw_merge.
        let mut all_unique_targets: Vec<usize> = vec![sw_default.0 as usize];
        for &(_, t) in &sw_cases {
            let ti = t.0 as usize;
            if !all_unique_targets.contains(&ti) {
                all_unique_targets.push(ti);
            }
        }
        let targets: Vec<usize> = all_unique_targets
            .iter()
            .copied()
            .filter(|&ti| ti != sw_merge && ti < cfg.n)
            .collect();
        if targets.len() < 2 {
            continue;
        }
        let target_set: HashSet<usize> = targets.iter().copied().collect();

        // For each case target `t`, compute blocks reachable from `t` inside
        // `sw`'s dominated region without crossing `sw_merge`, enclosing loop
        // merge/continue/header targets, or entering any OTHER direct case
        // target `t2 != t`.
        let mut owned: Vec<BTreeSet<usize>> = Vec::with_capacity(targets.len());
        for &t in &targets {
            let mut set = BTreeSet::new();
            let mut stack = vec![t];
            while let Some(u) = stack.pop() {
                if u == sw_merge
                    || u == sw
                    || !cfg.dom(sw, u)
                    || enclosing_loop_targets.contains(&u)
                {
                    continue;
                }
                if u != t && target_set.contains(&u) {
                    continue;
                }
                if !set.insert(u) {
                    continue;
                }
                for &s in &cfg.succs[u] {
                    stack.push(s);
                }
            }
            owned.push(set);
        }

        // Phase 1: Check if >= 2 distinct other case constructs branch into
        // some direct case target `t_dst`.
        for (dst_idx, &t_dst) in targets.iter().enumerate() {
            let mut entering_cases: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
            for (src_idx, src_set) in owned.iter().enumerate() {
                if src_idx == dst_idx {
                    continue;
                }
                let edges: Vec<(usize, usize)> = src_set
                    .iter()
                    .copied()
                    .filter(|&u| cfg.succs[u].contains(&t_dst))
                    .map(|u| (u, t_dst))
                    .collect();
                if !edges.is_empty() {
                    entering_cases.push((src_idx, edges));
                }
            }
            let is_default_fallthrough =
                t_dst == sw_default.0 as usize && !entering_cases.is_empty();
            if entering_cases.len() < 2 && !is_default_fallthrough {
                continue;
            }

            // Try zero-cloning `inner_sw` factoring first:
            // Collect `group`: all entering case targets + `t_dst`.
            let mut group_targets: HashSet<usize> = entering_cases
                .iter()
                .map(|&(idx, _)| targets[idx])
                .collect();
            group_targets.insert(t_dst);

            let is_proper_subset = group_targets.len() < all_unique_targets.len();
            let group_bypasses_dst_to_merge = entering_cases.iter().any(|&(idx, _)| {
                owned[idx]
                    .iter()
                    .any(|&u| cfg.succs[u].contains(&sw_merge))
            });
            let group_enters_other_target = entering_cases.iter().any(|&(idx, _)| {
                owned[idx].iter().any(|&u| {
                    cfg.succs[u]
                        .iter()
                        .any(|s| target_set.contains(s) && !group_targets.contains(s))
                })
            });
            let group_exits_loop = is_default_fallthrough
                && entering_cases.iter().any(|&(idx, _)| {
                    owned[idx].iter().any(|&u| {
                        cfg.succs[u]
                            .iter()
                            .any(|s| enclosing_loop_targets.contains(s))
                    })
                });

            if is_proper_subset
                && !group_bypasses_dst_to_merge
                && !group_enters_other_target
                && !group_exits_loop
            {
                let inner_id = BlockId(func.blocks.len() as u32);
                let mut outer_cases: Vec<(u128, BlockId)> = Vec::new();
                let mut inner_cases: Vec<(u128, BlockId)> = Vec::new();
                let default_in_group = group_targets.contains(&(sw_default.0 as usize));

                let outer_default = if default_in_group {
                    inner_id
                } else {
                    sw_default
                };
                let inner_default = if default_in_group {
                    sw_default
                } else {
                    BlockId(t_dst as u32)
                };

                for (val, tgt) in sw_cases {
                    if group_targets.contains(&(tgt.0 as usize)) {
                        if !default_in_group {
                            outer_cases.push((val, inner_id));
                        }
                        if tgt != inner_default {
                            inner_cases.push((val, tgt));
                        }
                    } else {
                        outer_cases.push((val, tgt));
                    }
                }

                func.blocks[sw].term = Terminator::Switch {
                    cond: sw_cond.clone(),
                    default_bb: outer_default,
                    cases: outer_cases,
                };
                func.blocks.push(BasicBlock {
                    id: inner_id,
                    insts: Vec::new(),
                    term: Terminator::Switch {
                        cond: sw_cond,
                        default_bb: inner_default,
                        cases: inner_cases,
                    },
                });
                // Update Phis in `group_targets` referencing `sw_id` -> `inner_id`.
                for &gt in &group_targets {
                    for inst in &mut func.blocks[gt].insts {
                        if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                            for (_, inc_bb) in incoming.iter_mut() {
                                if *inc_bb == sw_id {
                                    *inc_bb = inner_id;
                                }
                            }
                        }
                    }
                }
                return true;
            }

            // Fallback: clone `t_dst`'s sub-region for one entering case if
            // the sub-region is small (never blow up exponentially).
            let (_, redirects) = &entering_cases[0];
            let region = switch_subregion(&cfg, sw, sw_merge, &enclosing_loop_targets, t_dst);
            if !region.is_empty() && region.len() <= 32 {
                clone_region(func, &region, redirects);
                return true;
            }
        }

        // Phase 2: Check if >= 2 distinct case constructs converge at a shared
        // non-target intermediate block `s` strictly inside `sw`'s construct
        // (`cfg.dom(sw, s)`, `s != sw_merge`, `!target_set.contains(&s)`).
        let mut case_blocks: Vec<HashSet<usize>> = Vec::with_capacity(targets.len());
        for &t in &targets {
            let mut set = HashSet::new();
            let mut stack = vec![t];
            while let Some(u) = stack.pop() {
                if u == sw_merge
                    || u == sw
                    || !cfg.dom(t, u)
                    || enclosing_loop_targets.contains(&u)
                {
                    continue;
                }
                if u != t && target_set.contains(&u) {
                    continue;
                }
                if !set.insert(u) {
                    continue;
                }
                for &s in &cfg.succs[u] {
                    stack.push(s);
                }
            }
            case_blocks.push(set);
        }

        let mut shared_mid: BTreeMap<usize, Vec<(usize, Vec<(usize, usize)>)>> = BTreeMap::new();
        for (ci, blocks) in case_blocks.iter().enumerate() {
            let mut by_dst: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
            for &u in blocks {
                for &s in &cfg.succs[u] {
                    if !blocks.contains(&s)
                        && s != sw_merge
                        && s != sw
                        && !target_set.contains(&s)
                        && !enclosing_loop_targets.contains(&s)
                        && cfg.dom(sw, s)
                    {
                        by_dst.entry(s).or_default().push((u, s));
                    }
                }
            }
            for (s, edges) in by_dst {
                shared_mid.entry(s).or_default().push((ci, edges));
            }
        }

        // Prefer a shared intermediate block `s` entered directly by >= 2 case constructs.
        for (s, entering_cases) in shared_mid {
            if entering_cases.len() < 2 {
                continue;
            }
            let group_targets: HashSet<usize> = entering_cases
                .iter()
                .map(|&(idx, _)| targets[idx])
                .collect();
            let is_proper_subset = group_targets.len() < all_unique_targets.len();

            // Check whether `s` reaches the innermost enclosing loop's continue
            // target (if `sw` is inside a loop), in which case cases inside
            // `inner_sw` may also legally `break`/`continue` to the enclosing
            // loop while `inner_sw` still merges at `s`.
            let s_continues_enclosing_loop = enclosing_loops.iter().any(|&(lh, lm, lc)| {
                let mut seen = HashSet::new();
                let mut stack = vec![s];
                while let Some(u) = stack.pop() {
                    if u == lc {
                        return true;
                    }
                    if u == lm || u == lh || !cfg.dom(lh, u) || !seen.insert(u) {
                        continue;
                    }
                    stack.extend(cfg.succs[u].iter().copied());
                }
                false
            });

            let clean_inner_group = is_proper_subset
                && entering_cases.iter().all(|&(idx, _)| {
                    case_blocks[idx].iter().all(|&u| {
                        cfg.succs[u].iter().all(|&succ| {
                            case_blocks[idx].contains(&succ)
                                || succ == s
                                || group_targets.contains(&succ)
                                || (s_continues_enclosing_loop
                                    && enclosing_loop_targets.contains(&succ))
                        })
                    })
                });

            if clean_inner_group {
                let default_in_group = group_targets.contains(&(sw_default.0 as usize));
                let has_incoming_in_group = |cand: usize| -> bool {
                    entering_cases.iter().any(|&(idx, _)| {
                        targets[idx] != cand
                            && case_blocks[idx]
                                .iter()
                                .any(|&u| cfg.succs[u].contains(&cand))
                    })
                };
                let inner_default_opt = if default_in_group {
                    (!has_incoming_in_group(sw_default.0 as usize)).then_some(sw_default)
                } else {
                    entering_cases
                        .iter()
                        .map(|&(idx, _)| targets[idx])
                        .find(|&t| !has_incoming_in_group(t))
                        .map(|t| BlockId(t as u32))
                };

                if let Some(inner_default) = inner_default_opt {
                    let inner_id = BlockId(func.blocks.len() as u32);
                    let mut outer_cases: Vec<(u128, BlockId)> = Vec::new();
                    let mut inner_cases: Vec<(u128, BlockId)> = Vec::new();
                    let outer_default = if default_in_group {
                        inner_id
                    } else {
                        sw_default
                    };

                    for (val, tgt) in sw_cases {
                        if group_targets.contains(&(tgt.0 as usize)) {
                            if !default_in_group {
                                outer_cases.push((val, inner_id));
                            }
                            if tgt != inner_default {
                                inner_cases.push((val, tgt));
                            }
                        } else {
                            outer_cases.push((val, tgt));
                        }
                    }

                    func.blocks[sw].term = Terminator::Switch {
                        cond: sw_cond.clone(),
                        default_bb: outer_default,
                        cases: outer_cases,
                    };
                    func.blocks.push(BasicBlock {
                        id: inner_id,
                        insts: Vec::new(),
                        term: Terminator::Switch {
                            cond: sw_cond,
                            default_bb: inner_default,
                            cases: inner_cases,
                        },
                    });
                    for &gt in &group_targets {
                        for inst in &mut func.blocks[gt].insts {
                            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                                for (_, inc_bb) in incoming.iter_mut() {
                                    if *inc_bb == sw_id {
                                        *inc_bb = inner_id;
                                    }
                                }
                            }
                        }
                    }
                    return true;
                }
            }

            // Fallback: clone `s`'s sub-region for one entering case if small.
            let (_, redirects) = &entering_cases[0];
            let region = switch_subregion(&cfg, sw, sw_merge, &enclosing_loop_targets, s);
            if !region.is_empty() && region.len() <= 32 {
                clone_region(func, &region, redirects);
                return true;
            }
        }
    }
    false
}

/// Verify every `OpSwitch` construct satisfies SPIR-V's structured case
/// construct rules and topologically order `OpSwitch` case targets so any
/// fallthrough `A -> B` has `A` immediately preceding `B` in the target list:
/// 1. Every block inside a case construct `t` may only branch to another block
///    inside `t`'s case construct, another direct case target, `sw_merge`, or
///    an enclosing loop's merge/continue target.
/// 2. Each case construct may branch to at most one other case construct, and
///    at most one other case construct may branch into any direct case target
///    (forming acyclic fallthrough chains).
/// 3. If `default_bb != sw_merge`, nothing may fall through into `default_bb`
///    (since `default_bb` is always first in SPIR-V's `OpSwitch` target list),
///    and its fallthrough chain is placed first in `cases`.
///
/// Verify every structured header dominates its reachable merge block (and
/// continue target for loops) and no two headers claim the same merge block.
fn validate_structured_merges(
    func: &PsbFunction,
    merges: &HashMap<BlockId, StructuredMerge>,
) -> Result<(), TranslateError> {
    let cfg = CfgInfo::build(func);
    let mut seen_merges: HashSet<BlockId> = HashSet::new();
    for (&hdr_id, &merge) in merges {
        let h = hdr_id.0 as usize;
        if h >= cfg.n || !cfg.reachable[h] {
            continue;
        }
        let merge_id = match merge {
            StructuredMerge::Selection { merge } => merge,
            StructuredMerge::Loop {
                merge,
                continue_target,
            } => {
                let lc = continue_target.0 as usize;
                if lc < cfg.n && cfg.reachable[lc] && !cfg.dom(h, lc) {
                    return Err(struct_err(format!(
                        "loop header bb{h} in {} does not dominate continue target bb{lc}",
                        func.name
                    )));
                }
                merge
            }
        };
        if !seen_merges.insert(merge_id) {
            return Err(struct_err(format!(
                "merge block bb{} in {} is claimed by multiple headers",
                merge_id.0, func.name
            )));
        }
        let m = merge_id.0 as usize;
        if m < cfg.n && cfg.reachable[m] && !cfg.dom(h, m) {
            return Err(struct_err(format!(
                "structured header bb{h} in {} does not dominate merge block bb{m}",
                func.name
            )));
        }
    }
    Ok(())
}

/// If a tangled switch violates any rule, returns `Err` so `structurize_function`
/// cleanly falls back to the guaranteed-valid topological linearizer.
fn validate_switch_constructs(
    func: &mut PsbFunction,
    merges: &HashMap<BlockId, StructuredMerge>,
) -> Result<(), TranslateError> {
    let cfg = CfgInfo::build(func);
    let mut loop_constructs: Vec<(usize, usize, usize)> = Vec::new();
    for (&header, &merge) in merges {
        if let StructuredMerge::Loop {
            merge: lm,
            continue_target: lc,
        } = merge
        {
            loop_constructs.push((header.0 as usize, lm.0 as usize, lc.0 as usize));
        }
    }

    let mut reordered_switches: Vec<(usize, Vec<(u128, BlockId)>)> = Vec::new();

    for (&hdr_id, &merge) in merges {
        let StructuredMerge::Selection { merge: sw_merge_id } = merge else {
            continue;
        };
        let sw = hdr_id.0 as usize;
        if sw >= cfg.n || !cfg.reachable[sw] {
            continue;
        }
        let Terminator::Switch {
            default_bb, cases, ..
        } = &func.blocks[sw].term
        else {
            continue;
        };
        let sw_merge = sw_merge_id.0 as usize;
        let def_bi = default_bb.0 as usize;

        // Collect all unique direct case targets != `sw_merge`.
        let mut targets: Vec<usize> = Vec::new();
        let mut target_set: HashSet<usize> = HashSet::new();
        let push_target = |b: BlockId, targets: &mut Vec<usize>, target_set: &mut HashSet<usize>| {
            let bi = b.0 as usize;
            if bi != sw_merge && target_set.insert(bi) {
                targets.push(bi);
            }
        };
        push_target(*default_bb, &mut targets, &mut target_set);
        for &(_, bb) in cases {
            push_target(bb, &mut targets, &mut target_set);
        }

        // Legal jump targets outside a case construct: `sw_merge`, any direct
        // case target, and any enclosing loop's merge or continue target.
        let mut allowed_external: HashSet<usize> = HashSet::new();
        let mut enclosing_loop_exits: HashSet<usize> = HashSet::new();
        allowed_external.insert(sw_merge);
        for &t in &targets {
            allowed_external.insert(t);
        }
        for &(lh, lm, lc) in &loop_constructs {
            if cfg.dom(lh, sw) && !cfg.dom(lm, sw) {
                allowed_external.insert(lm);
                allowed_external.insert(lc);
                enclosing_loop_exits.insert(lh);
                enclosing_loop_exits.insert(lm);
                enclosing_loop_exits.insert(lc);
            }
        }

        // In SPIR-V, a case construct for target `t` consists of blocks
        // dominated by `t` inside the selection construct (excluding `sw_merge`,
        // other direct targets, and enclosing loop merge/continue/header blocks).
        let mut case_blocks: Vec<HashSet<usize>> = Vec::with_capacity(targets.len());
        for &t in &targets {
            let mut set: HashSet<usize> = HashSet::new();
            let mut stack = vec![t];
            while let Some(u) = stack.pop() {
                if u == sw_merge
                    || u == sw
                    || !cfg.dom(t, u)
                    || enclosing_loop_exits.contains(&u)
                {
                    continue;
                }
                if u != t && target_set.contains(&u) {
                    continue;
                }
                if !set.insert(u) {
                    continue;
                }
                for &s in &cfg.succs[u] {
                    stack.push(s);
                }
            }
            case_blocks.push(set);
        }

        // Rule 1: every outgoing edge from `case_blocks[i]` must land inside
        // `case_blocks[i]` or `allowed_external`.
        for (ci, blocks) in case_blocks.iter().enumerate() {
            for &u in blocks {
                for &s in &cfg.succs[u] {
                    if !blocks.contains(&s) && !allowed_external.contains(&s) {
                        return Err(struct_err(format!(
                            "switch bb{sw} case bb{} in {} branches to invalid block bb{s}",
                            targets[ci], func.name
                        )));
                    }
                }
            }
        }

        // Rule 2: build the case-to-case fallthrough graph; each case may have
        // at most one outgoing and at most one incoming fallthrough edge.
        let k = targets.len();
        let mut next_case: Vec<Option<usize>> = vec![None; k];
        let mut prev_case: Vec<Option<usize>> = vec![None; k];
        for (src_idx, blocks) in case_blocks.iter().enumerate() {
            for (dst_idx, &t_dst) in targets.iter().enumerate() {
                if src_idx == dst_idx {
                    continue;
                }
                if blocks.iter().any(|&u| cfg.succs[u].contains(&t_dst)) {
                    if next_case[src_idx].is_some() {
                        return Err(struct_err(format!(
                            "switch bb{sw} case bb{} in {} falls through to multiple cases",
                            targets[src_idx], func.name
                        )));
                    }
                    if prev_case[dst_idx].is_some() {
                        return Err(struct_err(format!(
                            "switch bb{sw} case bb{t_dst} in {} entered by multiple cases",
                            func.name
                        )));
                    }
                    next_case[src_idx] = Some(dst_idx);
                    prev_case[dst_idx] = Some(src_idx);
                }
            }
        }

        // Rule 3: if `default_bb` is a case construct (`!= sw_merge`), it sits
        // at index 0 of SPIR-V's target list, so nothing may fall through into it.
        let def_idx = if def_bi != sw_merge {
            targets.iter().position(|&t| t == def_bi)
        } else {
            None
        };
        if let Some(di) = def_idx
            && prev_case[di].is_some()
        {
            return Err(struct_err(format!(
                "switch bb{sw} default case bb{def_bi} in {} has incoming fallthrough",
                func.name
            )));
        }

        // Emit chains in valid fallthrough order (starting with `default_bb`'s
        // chain if `default_bb != sw_merge`).
        let mut ordered_targets: Vec<usize> = Vec::with_capacity(k);
        let mut visited = vec![false; k];
        let mut walk_chain = |start: usize| {
            let mut cur = Some(start);
            while let Some(i) = cur {
                if visited[i] {
                    break;
                }
                visited[i] = true;
                ordered_targets.push(targets[i]);
                cur = next_case[i];
            }
        };
        if let Some(di) = def_idx {
            walk_chain(di);
        }
        for (i, prev) in prev_case.iter().enumerate() {
            if prev.is_none() {
                walk_chain(i);
            }
        }
        if ordered_targets.len() != k {
            // Fallthrough cycle among cases.
            return Err(struct_err(format!(
                "switch bb{sw} in {} has cyclic case fallthrough",
                func.name
            )));
        }

        // Group `cases` literals by target in `ordered_targets` order, followed
        // by any cases targeting `sw_merge`.
        let mut by_target: HashMap<usize, Vec<(u128, BlockId)>> = HashMap::new();
        for &(lit, bb) in cases {
            by_target.entry(bb.0 as usize).or_default().push((lit, bb));
        }
        let mut new_cases: Vec<(u128, BlockId)> = Vec::with_capacity(cases.len());
        for &t in &ordered_targets {
            if let Some(list) = by_target.remove(&t) {
                new_cases.extend(list);
            }
        }
        if let Some(list) = by_target.remove(&sw_merge) {
            new_cases.extend(list);
        }
        for (_, list) in by_target {
            new_cases.extend(list);
        }
        if new_cases != *cases {
            reordered_switches.push((sw, new_cases));
        }
    }

    for (sw, new_cases) in reordered_switches {
        if let Terminator::Switch { cases, .. } = &mut func.blocks[sw].term {
            *cases = new_cases;
        }
    }
    Ok(())
}

/// Verify that every CFG edge `u -> v` that points backwards (or to self) in
/// the final SPIR-V block emission `order` targets a `StructuredMerge::Loop`
/// header (required by SPIR-V structured control flow validation).
fn validate_rpo_backedges(
    func: &PsbFunction,
    merges: &HashMap<BlockId, StructuredMerge>,
    order: &[BlockId],
) -> Result<(), TranslateError> {
    let mut pos: HashMap<BlockId, usize> = HashMap::with_capacity(order.len());
    for (idx, &bb) in order.iter().enumerate() {
        pos.insert(bb, idx);
    }
    for &u in order {
        let up = pos[&u];
        for v in func.blocks[u.0 as usize].term.successors() {
            if let Some(&vp) = pos.get(&v)
                && vp <= up
                && !matches!(merges.get(&v), Some(StructuredMerge::Loop { .. }))
            {
                return Err(struct_err(format!(
                    "non-loop back-edge bb{} (pos {up}) -> bb{} (pos {vp}) in {} (v merge={:?})",
                    u.0,
                    v.0,
                    func.name,
                    merges.get(&v)
                )));
            }
        }
    }
    Ok(())
}

/// Collect all blocks reachable from `start` strictly within `dom(sw)` before
/// reaching `sw_merge` or any enclosing loop boundary.
fn switch_subregion(
    cfg: &CfgInfo,
    sw: usize,
    sw_merge: usize,
    enclosing_loop_targets: &HashSet<usize>,
    start: usize,
) -> BTreeSet<usize> {
    let mut region = BTreeSet::new();
    let mut stack = vec![start];
    while let Some(u) = stack.pop() {
        if u == sw_merge
            || u == sw
            || !cfg.dom(sw, u)
            || enclosing_loop_targets.contains(&u)
            || !region.insert(u)
        {
            continue;
        }
        for &s in &cfg.succs[u] {
            stack.push(s);
        }
    }
    region
}

/// Recover all loop and selection merges for the normalized CFG.
fn compute_merges(
    func: &mut PsbFunction,
) -> Result<HashMap<BlockId, StructuredMerge>, TranslateError> {
    let cfg = CfgInfo::build(func);
    let mut loops: Vec<(usize, BTreeSet<usize>, usize, usize)> = Vec::new();
    let mut unreach_merges_to_add: Vec<usize> = Vec::new();

    // Process loops innermost-first so if an outer loop's sole exit is already
    // claimed as an inner loop's merge block (e.g. an outer loop that only
    // exits through an inner loop), the outer loop absorbs the inner merge's
    // break trampoline `m -> next` and advances its own merge to `next`.
    let mut raw_loops: Vec<(usize, usize, BTreeSet<usize>, BTreeSet<usize>)> = Vec::new();
    for h in 0..cfg.n {
        if !cfg.reachable[h] {
            continue;
        }
        let latches: Vec<usize> = cfg.preds[h]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
            .collect();
        if latches.is_empty() {
            continue;
        }
        let [latch] = latches.as_slice() else {
            return Err(struct_err(format!(
                "loop header bb{h} in {} still has {} back edges",
                func.name,
                latches.len()
            )));
        };
        let (body, exits) = loop_region_and_exits(func, &cfg, h, &[*latch]);
        if exits.len() > 1 {
            return Err(struct_err(format!(
                "loop header bb{h} in {} still has {} exits",
                func.name,
                exits.len()
            )));
        }
        raw_loops.push((h, *latch, body, exits));
    }
    raw_loops.sort_by_key(|(_, _, body, _)| body.len());

    let mut claimed_loop_merges: HashSet<usize> = HashSet::new();
    for (h, latch, mut body, mut exits) in raw_loops {
        // Advance past any single-successor trampoline already claimed by an
        // inner loop OR solely targeted by an `OpSwitch` inside `body` (so a
        // switch-exit trampoline stays inside the loop construct as a case
        // construct while `loop_merge` sits at the post-trampoline target).
        while exits.len() == 1 {
            let m = *exits.iter().next().unwrap();
            let switch_exit_trampoline = cfg.preds[m].len() == 1
                && body.contains(&cfg.preds[m][0])
                && matches!(func.blocks[cfg.preds[m][0]].term, Terminator::Switch { .. });
            if (claimed_loop_merges.contains(&m) || switch_exit_trampoline)
                && cfg.dom(h, m)
                && cfg.succs[m].len() == 1
                && !body.contains(&cfg.succs[m][0])
                && (!switch_exit_trampoline || cfg.dom(h, cfg.succs[m][0]))
            {
                let next = cfg.succs[m][0];
                body.insert(m);
                exits.clear();
                exits.insert(next);
            } else {
                break;
            }
        }
        if let Some(&merge) = exits.iter().next() {
            claimed_loop_merges.insert(merge);
            // Also include any blocks dominated by `h` that do not reach `merge`
            // (e.g. `Unreachable` arms inside the loop).
            let mut region = BTreeSet::new();
            let mut work = vec![h];
            while let Some(u) = work.pop() {
                if u == merge || !region.insert(u) {
                    continue;
                }
                for &s in &cfg.succs[u] {
                    work.push(s);
                }
            }
            loops.push((h, region, merge, latch));
        } else {
            // Infinite loop (no exit): create a dedicated unreachable merge block.
            let merge_idx = func.blocks.len() + unreach_merges_to_add.len();
            unreach_merges_to_add.push(merge_idx);
            loops.push((h, body, merge_idx, latch));
        }
    }

    for _ in 0..unreach_merges_to_add.len() {
        let id = BlockId(func.blocks.len() as u32);
        func.blocks.push(BasicBlock {
            id,
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
    }

    let mut merges: HashMap<BlockId, StructuredMerge> = HashMap::new();
    for &(h, _, merge, latch) in &loops {
        merges.insert(
            BlockId(h as u32),
            StructuredMerge::Loop {
                merge: BlockId(merge as u32),
                continue_target: BlockId(latch as u32),
            },
        );
    }

    // Selections (`CondBr` and `Switch`).
    let mut inner_pdom_cache: HashMap<usize, HashMap<usize, Option<usize>>> = HashMap::new();
    let orig_n = cfg.n;
    for b in 0..orig_n {
        if !cfg.reachable[b] {
            continue;
        }
        let b_id = BlockId(b as u32);
        if merges.contains_key(&b_id) {
            continue;
        }
        let is_switch = matches!(func.blocks[b].term, Terminator::Switch { .. });
        let is_cond = matches!(func.blocks[b].term, Terminator::CondBr { .. });
        if !is_cond && !is_switch {
            continue;
        }

        let enclosing = loops
            .iter()
            .filter(|(_, body, _, _)| body.contains(&b))
            .min_by_key(|(_, body, _, _)| body.len());

        let ipdom = cfg.ipdom[b];

        if is_switch {
            let valid_ipdom = ipdom.filter(|&m| match enclosing {
                Some((_, body, _, latch)) => body.contains(&m) && m != *latch,
                None => true,
            });
            let merge_id = if let Some(m) = valid_ipdom {
                BlockId(m as u32)
            } else if let Some((header, body, _, latch)) = enclosing {
                // Global `ipdom` jumped outside the loop (e.g. a switch case
                // breaks out of the loop or returns while the remaining cases
                // continue to a post-switch block / pre-latch inside the loop).
                // Use the immediate post-dominator within the loop's continuing
                // subgraph so `OpSelectionMerge` stays inside the loop.
                let inner_pdom = inner_pdom_cache
                    .entry(*header)
                    .or_insert_with(|| loop_continuing_ipdom(&cfg, *header, body, *latch));
                if let Some(m) = inner_pdom
                    .get(&b)
                    .copied()
                    .flatten()
                    .filter(|&m| m != b && m != *latch && body.contains(&m))
                {
                    BlockId(m as u32)
                } else {
                    // All switch cases break/continue/return/unreachable ->
                    // allocate a fresh unreachable merge block for `OpSelectionMerge`.
                    let id = BlockId(func.blocks.len() as u32);
                    func.blocks.push(BasicBlock {
                        id,
                        insts: Vec::new(),
                        term: Terminator::Unreachable,
                    });
                    id
                }
            } else {
                // All switch cases terminate without converging ->
                // allocate a fresh unreachable merge block for `OpSelectionMerge`.
                let id = BlockId(func.blocks.len() as u32);
                func.blocks.push(BasicBlock {
                    id,
                    insts: Vec::new(),
                    term: Terminator::Unreachable,
                });
                id
            };
            merges.insert(b_id, StructuredMerge::Selection { merge: merge_id });
            continue;
        }

        // `CondBr`
        let succs = &cfg.succs[b];
        let merge_opt = match enclosing {
            Some((header, body, loop_merge, latch))
                if ipdom.is_none_or(|m| !body.contains(&m) || m == *latch) =>
            {
                let structureless = |&s: &usize| {
                    s == *loop_merge || s == *latch || (b == *latch && s == *header)
                };
                if succs.iter().all(structureless) {
                    // Direct break/continue branch: no `OpSelectionMerge` needed!
                    None
                } else {
                    let staying: Vec<usize> = succs
                        .iter()
                        .copied()
                        .filter(|&s| s != *latch && reaches_within(&cfg, s, *latch, body))
                        .collect();
                    match staying.as_slice() {
                        [only] => Some(BlockId(*only as u32)),
                        [] => {
                            let inside: Vec<usize> = succs
                                .iter()
                                .copied()
                                .filter(|s| !structureless(s) && body.contains(s))
                                .collect();
                            match inside.as_slice() {
                                [only] => Some(BlockId(*only as u32)),
                                _ => {
                                    let id = BlockId(func.blocks.len() as u32);
                                    func.blocks.push(BasicBlock {
                                        id,
                                        insts: Vec::new(),
                                        term: Terminator::Unreachable,
                                    });
                                    Some(id)
                                }
                            }
                        }
                        _ => {
                            // Both arms can continue to `latch`, while global `ipdom`
                            // lies outside the loop (e.g. both arms can also `break`
                            // to `loop_merge`). Use the immediate post-dominator within
                            // the loop's continuing subgraph!
                            let inner_pdom = inner_pdom_cache
                                .entry(*header)
                                .or_insert_with(|| {
                                    loop_continuing_ipdom(&cfg, *header, body, *latch)
                                });
                            match inner_pdom.get(&b).copied().flatten() {
                                Some(m) if m != *latch && body.contains(&m) => {
                                    Some(BlockId(m as u32))
                                }
                                _ if is_synthetic_break_latch(func, *header, *latch) => {
                                    // Both arms continue to the synthetic break-scope
                                    // latch (or break/return) without merging inside
                                    // the body -> use an unreachable merge block.
                                    let id = BlockId(func.blocks.len() as u32);
                                    func.blocks.push(BasicBlock {
                                        id,
                                        insts: Vec::new(),
                                        term: Terminator::Unreachable,
                                    });
                                    Some(id)
                                }
                                _ => {
                                    return Err(struct_err(format!(
                                        "conditional bb{b} in {} has two continuing arms without an inner merge (succs={succs:?}, loop=bb{header}, merge=bb{loop_merge}, latch=bb{latch})",
                                        func.name
                                    )));
                                }
                            }
                        }
                    }
                }
            }
            _ => match ipdom {
                Some(m) => Some(BlockId(m as u32)),
                None => {
                    // One or both arms terminate in `Unreachable` / infinite loop.
                    let id = BlockId(func.blocks.len() as u32);
                    func.blocks.push(BasicBlock {
                        id,
                        insts: Vec::new(),
                        term: Terminator::Unreachable,
                    });
                    Some(id)
                }
            },
        };
        if let Some(merge) = merge_opt {
            merges.insert(b_id, StructuredMerge::Selection { merge });
        }
    }

    Ok(merges)
}

fn reaches_within(cfg: &CfgInfo, from: usize, target: usize, within: &BTreeSet<usize>) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![from];
    while let Some(u) = stack.pop() {
        if u == target {
            return true;
        }
        if !within.contains(&u) || !seen.insert(u) {
            continue;
        }
        stack.extend(cfg.succs[u].iter().copied());
    }
    false
}

/// Compute structural dominance (standard CFG predecessors augmented with
/// header -> merge and header -> continue edges).
fn structural_dominance(
    cfg: &CfgInfo,
    merges: &HashMap<BlockId, StructuredMerge>,
) -> Vec<Option<usize>> {
    let n = cfg.n;
    let mut preds = cfg.preds.clone();
    let mut succs = cfg.succs.clone();
    for (&header, &merge) in merges {
        let h = header.0 as usize;
        if h >= n || !cfg.reachable[h] {
            continue;
        }
        let targets: Vec<usize> = match merge {
            StructuredMerge::Selection { merge } => vec![merge.0 as usize],
            StructuredMerge::Loop {
                merge,
                continue_target,
            } => vec![merge.0 as usize, continue_target.0 as usize],
        };
        for t in targets {
            if t < n {
                if !preds[t].contains(&h) {
                    preds[t].push(h);
                }
                if !succs[h].contains(&t) {
                    succs[h].push(t);
                }
            }
        }
    }
    let reach = compute_reachable(n, &succs);
    compute_idom(n, &preds, &succs, &reach)
}

/// Clone shared selection paths (e.g. short-circuit `if (a || b)`) so every
/// selection construct is properly nested. For large shared tails (`>= 16`
/// blocks), wraps the dominating region in a single-iteration
/// `do { ... } while (false)` break-scope loop (`OpLoopMerge target dcont`)
/// instead of duplicating the tail.
fn isolate_shared_selection_paths(
    func: &mut PsbFunction,
    cfg: &CfgInfo,
    merges: &HashMap<BlockId, StructuredMerge>,
    i1_ty: TypeId,
) -> bool {
    let sdom = structural_dominance(cfg, merges);
    let mut sdom_children = vec![Vec::new(); cfg.n];
    for (b, &p) in sdom.iter().enumerate() {
        if let Some(p) = p
            && p != b
            && p < cfg.n
        {
            sdom_children[p].push(b);
        }
    }

    let mut loop_constructs: Vec<(usize, usize, usize)> = Vec::new();
    for (&header, &merge) in merges {
        if let StructuredMerge::Loop {
            merge: lm,
            continue_target: lc,
        } = merge
        {
            loop_constructs.push((header.0 as usize, lm.0 as usize, lc.0 as usize));
        }
    }

    let mut headers: Vec<BlockId> = merges.keys().copied().collect();
    headers.sort();

    for &header in &headers {
        let StructuredMerge::Selection { merge } = merges[&header] else {
            continue;
        };
        let h = header.0 as usize;
        let m = merge.0 as usize;
        if h >= cfg.n {
            continue;
        }
        let mut enclosing_loop_targets: HashSet<usize> = HashSet::new();
        for &(lh, lm, lc) in &loop_constructs {
            if cfg.dom(lh, h) && !cfg.dom(lm, h) {
                enclosing_loop_targets.insert(lh);
                enclosing_loop_targets.insert(lm);
                enclosing_loop_targets.insert(lc);
            }
        }
        // Collect `inside` via structural dominator subtree of `h`, pruning
        // `m` and any enclosing loop's header/merge/continue blocks.
        let mut inside: BTreeSet<usize> = BTreeSet::new();
        let mut dstack = vec![h];
        while let Some(u) = dstack.pop() {
            if u == m
                || !cfg.reachable[u]
                || (u != h && enclosing_loop_targets.contains(&u))
                || !inside.insert(u)
            {
                continue;
            }
            for &c in &sdom_children[u] {
                dstack.push(c);
            }
        }
        let mut redirects: Vec<(usize, usize)> = Vec::new();
        for &dst in &inside {
            if dst == h {
                continue;
            }
            for &src in &cfg.preds[dst] {
                if cfg.reachable[src] && !inside.contains(&src) {
                    redirects.push((src, dst));
                }
            }
        }
        if !redirects.is_empty() {
            let mut region = BTreeSet::new();
            let mut pending: Vec<usize> = redirects.iter().map(|&(_, dst)| dst).collect();
            while let Some(b) = pending.pop() {
                if !inside.contains(&b) || !region.insert(b) {
                    continue;
                }
                pending.extend(cfg.succs[b].iter().copied());
            }
            // Never clone a loop latch without its header (duplicates backedge).
            for &(lh, _, lc) in &loop_constructs {
                if region.contains(&lc) && !region.contains(&lh) {
                    region.remove(&lc);
                }
            }
            if region.is_empty() {
                continue;
            }
            let redirects: Vec<(usize, usize)> = redirects
                .into_iter()
                .filter(|&(_, dst)| region.contains(&dst))
                .collect();
            if redirects.is_empty() {
                continue;
            }
            let has_direct_call = region.iter().any(|&b| {
                func.blocks[b].insts.iter().any(|inst| {
                    matches!(
                        inst.kind,
                        InstKind::Call {
                            callee: super::ir::Callee::Direct(_),
                            ..
                        }
                    )
                })
            });
            if (region.len() >= 16 || has_direct_call)
                && try_wrap_redirects_in_break_loop(
                    func,
                    cfg,
                    &loop_constructs,
                    merges,
                    &redirects,
                    region.len(),
                    i1_ty,
                )
            {
                return true;
            }
            clone_region(func, &region, &redirects);
            return true;
        }
    }

    // Check shared selection merges where an inner header escapes through a
    // non-dominated sibling block (strictly inside the outer selection and NOT
    // an enclosing loop's merge/continue target!) before reaching `merge`.

    let mut claims: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&header, &merge) in merges {
        let m = match merge {
            StructuredMerge::Selection { merge } | StructuredMerge::Loop { merge, .. } => {
                merge.0 as usize
            }
        };
        let h = header.0 as usize;
        if m < cfg.n && h < cfg.n {
            claims.entry(m).or_default().push(h);
        }
    }
    let mut touched_claims: HashSet<usize> = HashSet::new();
    let mut cloned_claims = false;
    for (merge, ch) in &claims {
        let merge = *merge;
        if ch.len() < 2 || touched_claims.contains(&merge) {
            continue;
        }
        let inner = *ch
            .iter()
            .max_by_key(|&&h| ch.iter().filter(|&&o| cfg.dom(o, h)).count())
            .unwrap();
        // Only clone sibling selection escapes for Selection headers (never Loops).
        if !matches!(
            merges.get(&BlockId(inner as u32)),
            Some(StructuredMerge::Selection { .. })
        ) {
            continue;
        }
        // Compute lowest common dominator of all headers claiming `merge` so
        // both nested and sibling claims are bounded safely.
        let mut lca = ch[0];
        for &h in &ch[1..] {
            let mut cur = lca;
            while !cfg.dom(cur, h) {
                match cfg.idom[cur] {
                    Some(p) if p != cur => cur = p,
                    _ => break,
                }
            }
            lca = cur;
        }
        // Collect merge/continue targets of all loops enclosing `inner` so we
        // NEVER treat a legal loop `break` or `continue` as a sibling escape.
        let mut loop_targets: HashSet<usize> = HashSet::new();
        for &(lh, lm, lc) in &loop_constructs {
            if cfg.dom(lh, inner) && !cfg.dom(lm, inner) {
                loop_targets.insert(lm);
                loop_targets.insert(lc);
                loop_targets.insert(lh);
            }
        }
        let mut redirects = Vec::new();
        for b in 0..cfg.n {
            if !cfg.reachable[b] || !cfg.dom(inner, b) {
                continue;
            }
            for &s in &cfg.succs[b] {
                if s != merge
                    && !cfg.dom(inner, s)
                    && cfg.dom(lca, s)
                    && !loop_targets.contains(&s)
                {
                    redirects.push((b, s));
                }
            }
        }
        if redirects.is_empty() {
            continue;
        }
        let mut region = BTreeSet::new();
        let mut pending: Vec<usize> = redirects.iter().map(|&(_, dst)| dst).collect();
        while let Some(b) = pending.pop() {
            if b == merge
                || !cfg.dom(lca, b)
                || loop_targets.contains(&b)
                || !region.insert(b)
            {
                continue;
            }
            pending.extend(cfg.succs[b].iter().copied());
        }
        for &(lh, _, lc) in &loop_constructs {
            if region.contains(&lc) && !region.contains(&lh) {
                region.remove(&lc);
            }
        }
        let redirects: Vec<(usize, usize)> = redirects
            .into_iter()
            .filter(|&(_, dst)| region.contains(&dst))
            .collect();
        if region.is_empty() || redirects.is_empty() {
            continue;
        }
        if region.len() >= 16 {
            if cloned_claims {
                continue;
            }
            if try_wrap_redirects_in_break_loop(
                func,
                cfg,
                &loop_constructs,
                merges,
                &redirects,
                region.len(),
                i1_ty,
            ) {
                return true;
            }
        }
        let exits: Vec<usize> = region
            .iter()
            .flat_map(|&b| cfg.succs[b].iter().copied())
            .filter(|s| !region.contains(s))
            .collect();
        let overlaps = region.iter().any(|b| {
            touched_claims.contains(b) || cfg.preds[*b].iter().any(|p| touched_claims.contains(p))
        }) || redirects.iter().any(|&(s, _)| touched_claims.contains(&s))
            || exits.iter().any(|e| touched_claims.contains(e));
        if overlaps {
            continue;
        }
        clone_region(func, &region, &redirects);
        touched_claims.insert(merge);
        touched_claims.extend(region.iter().copied());
        touched_claims.extend(redirects.iter().map(|&(s, _)| s));
        touched_claims.extend(exits);
        cloned_claims = true;
    }
    if cloned_claims {
        return true;
    }

    // Check for unstructured exits leaving a selection construct `inside(h)` to
    // a block `s` that is neither `m` nor an enclosing loop's merge/continue
    // target (e.g., a `CondBr` inside a loop whose break arm jumps to a shared
    // break-forwarding tail block rather than directly to `loop_merge`).
    // Process innermost headers first (deepest in dominator tree) to avoid
    // duplicating an entire outer tail before inner selections are resolved.
    let mut dom_depth = vec![0usize; cfg.n];
    for b in 0..cfg.n {
        if !cfg.reachable[b] {
            continue;
        }
        let mut d = 0usize;
        let mut cur = b;
        while let Some(p) = cfg.idom[cur] {
            if p == cur {
                break;
            }
            d += 1;
            cur = p;
        }
        dom_depth[b] = d;
    }
    let mut inner_first = headers;
    inner_first.sort_by(|a, b| {
        let da = dom_depth.get(a.0 as usize).copied().unwrap_or(0);
        let db = dom_depth.get(b.0 as usize).copied().unwrap_or(0);
        db.cmp(&da).then_with(|| a.cmp(b))
    });
    let mut touched_1b: HashSet<usize> = HashSet::new();
    let mut cloned_1b = false;
    for header in inner_first {
        let StructuredMerge::Selection { merge } = merges[&header] else {
            continue;
        };
        let h = header.0 as usize;
        let m = merge.0 as usize;
        if h >= cfg.n || touched_1b.contains(&h) || touched_1b.contains(&m) {
            continue;
        }
        let is_switch = matches!(func.blocks[h].term, Terminator::Switch { .. });
        let mut enclosing_loop_targets: HashSet<usize> = HashSet::new();
        for &(lh, lm, lc) in &loop_constructs {
            if cfg.dom(lh, h) && !cfg.dom(lm, h) {
                enclosing_loop_targets.insert(lh);
                enclosing_loop_targets.insert(lm);
                enclosing_loop_targets.insert(lc);
            }
        }
        let mut inside: BTreeSet<usize> = BTreeSet::new();
        let mut dstack = vec![h];
        while let Some(u) = dstack.pop() {
            if u == m
                || !cfg.reachable[u]
                || (u != h && enclosing_loop_targets.contains(&u))
                || !inside.insert(u)
            {
                continue;
            }
            for &c in &sdom_children[u] {
                dstack.push(c);
            }
        }
        let mut escape_redirects: Vec<(usize, usize)> = Vec::new();
        for &u in &inside {
            if is_switch && u == h {
                // Direct `OpSwitch` targets are handled via 0-instruction
                // trampolines in `ensure_switch_merges_valid`.
                continue;
            }
            for &s in &cfg.succs[u] {
                if !inside.contains(&s) && s != m && !enclosing_loop_targets.contains(&s) {
                    escape_redirects.push((u, s));
                }
            }
        }
        if escape_redirects.is_empty() {
            continue;
        }
        let mut region = BTreeSet::new();
        let mut pending: Vec<usize> = escape_redirects.iter().map(|&(_, dst)| dst).collect();
        while let Some(b) = pending.pop() {
            if b == m
                || enclosing_loop_targets.contains(&b)
                || !cfg.reachable[b]
                || !region.insert(b)
            {
                continue;
            }
            pending.extend(cfg.succs[b].iter().copied());
        }
        for &(lh, _, lc) in &loop_constructs {
            if region.contains(&lc) && !region.contains(&lh) {
                region.remove(&lc);
            }
        }
        let escape_redirects: Vec<(usize, usize)> = escape_redirects
            .into_iter()
            .filter(|&(_, dst)| region.contains(&dst))
            .collect();
        if region.is_empty() || escape_redirects.is_empty() {
            continue;
        }
        if region.len() >= 16 {
            if cloned_1b {
                continue;
            }
            if try_wrap_redirects_in_break_loop(
                func,
                cfg,
                &loop_constructs,
                merges,
                &escape_redirects,
                region.len(),
                i1_ty,
            ) {
                return true;
            }
        }
        let exits: Vec<usize> = region
            .iter()
            .flat_map(|&b| cfg.succs[b].iter().copied())
            .filter(|s| !region.contains(s))
            .collect();
        let overlaps = region.iter().any(|b| {
            touched_1b.contains(b) || cfg.preds[*b].iter().any(|p| touched_1b.contains(p))
        }) || escape_redirects.iter().any(|&(s, _)| touched_1b.contains(&s))
            || exits.iter().any(|e| touched_1b.contains(e));
        if overlaps {
            continue;
        }
        clone_region(func, &region, &escape_redirects);
        touched_1b.insert(h);
        touched_1b.insert(m);
        touched_1b.extend(region.iter().copied());
        touched_1b.extend(escape_redirects.iter().map(|&(s, _)| s));
        touched_1b.extend(exits);
        cloned_1b = true;
    }
    cloned_1b
}

/// Replace cloning a large shared tail (`region.len() >= 16`) with a
/// zero-cloning single-iteration `do { ... } while (false)` break-scope loop
/// whose `OpLoopMerge` is `target` (or a 1-block loop-exit demux feeding
/// `target`). Every jump to `target` from any nesting depth inside the scope
/// becomes a legal SPIR-V loop `break` with zero basic-block duplication.
fn try_wrap_redirects_in_break_loop(
    func: &mut PsbFunction,
    cfg: &CfgInfo,
    loop_constructs: &[(usize, usize, usize)],
    merges: &HashMap<BlockId, StructuredMerge>,
    redirects: &[(usize, usize)],
    region_len: usize,
    i1_ty: TypeId,
) -> bool {
    let mut loop_special: HashSet<usize> = HashSet::new();
    for &(lh, lm, lc) in loop_constructs {
        loop_special.insert(lh);
        loop_special.insert(lm);
        loop_special.insert(lc);
    }

    // Collect distinct redirect targets and pick the first eligible shared tail.
    let mut targets: Vec<usize> = Vec::new();
    for &(_, dst) in redirects {
        if !targets.contains(&dst) {
            targets.push(dst);
        }
    }

    let enclosing_mask = |b: usize| -> Vec<usize> {
        loop_constructs
            .iter()
            .filter(|&&(lh, lm, _)| cfg.dom(lh, b) && !cfg.dom(lm, b))
            .map(|&(lh, _, _)| lh)
            .collect()
    };

    for target in targets {
        if target >= cfg.n || !cfg.reachable[target] || loop_special.contains(&target) {
            continue;
        }
        // Never wrap a synthetic break-loop latch or a switch/demux block.
        if matches!(
            func.blocks[target].term,
            Terminator::Switch { .. }
                | Terminator::CondBr {
                    cond: Operand::Const(Constant::Int { value: 0, .. }),
                    ..
                }
        ) {
            continue;
        }
        // Must have >= 2 distinct reachable predecessors (otherwise it's not a
        // shared tail and wrapping would be redundant).
        let mut reach_preds: Vec<usize> = Vec::new();
        for &p in &cfg.preds[target] {
            if cfg.reachable[p] && !reach_preds.contains(&p) {
                reach_preds.push(p);
            }
        }
        if reach_preds.len() < 2 {
            continue;
        }
        if reach_preds.iter().any(|&p| cfg.dom(target, p)) {
            continue;
        }
        // Skip if `target` already has a synthetic `CondBr(false, ...)` pred
        // from a previous break-loop wrap.
        let already_wrapped = reach_preds.iter().any(|&p| {
            matches!(
                func.blocks[p].term,
                Terminator::CondBr {
                    cond: Operand::Const(Constant::Int { value: 0, .. }),
                    ..
                }
            )
        });
        if already_wrapped {
            continue;
        }

        let Some(lca) = cfg.idom[target] else {
            continue;
        };
        if lca == target || lca >= cfg.n || !cfg.reachable[lca] {
            continue;
        }
        // `lca` and `target` must sit in the exact same enclosing natural loops
        // so the synthetic break-scope loop nests cleanly without crossing any
        // existing loop boundary.
        let lca_loops = enclosing_mask(lca);
        if lca_loops != enclosing_mask(target) {
            continue;
        }
        // Avoid nesting a synthetic break-loop directly inside another
        // synthetic `Br`-only loop header that has no real body of its own.
        if matches!(
            merges.get(&BlockId(lca as u32)),
            Some(StructuredMerge::Loop { .. })
        ) && func.blocks[lca].insts.is_empty()
            && matches!(func.blocks[lca].term, Terminator::Br(_))
        {
            continue;
        }

        // Estimate how many external exits (besides `target`) the synthetic loop
        // `natural_loop(lca, reach_preds)` would have after dominated-block
        // absorption (matching `loop_region_and_exits`). Wrapping a wide `lca`
        // with dozens of side exits triggers a large `route_multi_exit_loop`
        // demux switch that blows up block counts; only wrap when extra exits
        // are tightly bounded.
        let mut nat_body: HashSet<usize> = HashSet::new();
        nat_body.insert(lca);
        let mut bwork: Vec<usize> = reach_preds.clone();
        while let Some(u) = bwork.pop() {
            if !cfg.dom(lca, u) || !nat_body.insert(u) {
                continue;
            }
            for &p in &cfg.preds[u] {
                if cfg.reachable[p] && !nat_body.contains(&p) {
                    bwork.push(p);
                }
            }
        }
        // Absorb dominated side subgraphs that only re-enter `nat_body` or hit
        // `target` / `Unreachable` (never leaving `dom(lca)` or hitting `Ret`).
        loop {
            let mut exits: Vec<usize> = Vec::new();
            for &u in &nat_body {
                for &s in &cfg.succs[u] {
                    if !nat_body.contains(&s) && !exits.contains(&s) {
                        exits.push(s);
                    }
                }
            }
            let exit_set: HashSet<usize> = exits.iter().copied().collect();
            let mut absorbed = false;
            for &x in &exits {
                if x == target || x == lca || !cfg.dom(lca, x) {
                    continue;
                }
                let mut vis: HashSet<usize> = HashSet::new();
                let mut st = vec![x];
                let mut ok = true;
                while let Some(u) = st.pop() {
                    if nat_body.contains(&u) || u == target || (u != x && exit_set.contains(&u)) {
                        continue;
                    }
                    if !cfg.dom(lca, u) || matches!(func.blocks[u].term, Terminator::Ret(_)) {
                        ok = false;
                        break;
                    }
                    if !vis.insert(u) {
                        continue;
                    }
                    st.extend(cfg.succs[u].iter().copied());
                }
                if ok && !vis.is_empty() {
                    let single_entry = vis.iter().all(|&u| {
                        cfg.preds[u]
                            .iter()
                            .all(|p| !cfg.reachable[*p] || nat_body.contains(p) || vis.contains(p))
                    });
                    if single_entry {
                        nat_body.extend(vis);
                        absorbed = true;
                        break;
                    }
                }
            }
            if !absorbed {
                break;
            }
        }
        let mut other_exits: HashSet<usize> = HashSet::new();
        for &u in &nat_body {
            for &s in &cfg.succs[u] {
                if s != target && !nat_body.contains(&s) {
                    other_exits.insert(s);
                }
            }
        }
        // Wrapping adds 3 loop blocks + 1 demux + at most `other_exits.len()`
        // empty edge blocks with ZERO instruction duplication and resolves ALL
        // `reach_preds` at once, whereas falling back to `clone_region`
        // duplicates up to `region_len * (reach_preds.len() - 1)` real blocks.
        let est_clone_blocks = region_len.saturating_mul(reach_preds.len().saturating_sub(1));
        let max_other_exits = 24usize.max(est_clone_blocks / 2).min(256);
        if other_exits.len() > max_other_exits {
            continue;
        }

        let lca_id = BlockId(lca as u32);
        let target_id = BlockId(target as u32);
        let body_entry_id = BlockId(func.blocks.len() as u32);
        let lhdr_id = BlockId(func.blocks.len() as u32 + 1);
        let dcont_id = BlockId(func.blocks.len() as u32 + 2);

        // Split `lca`: keep its Phis in `lca` -> `Br(lhdr_id)`; move all
        // non-Phi instructions and terminator into `body_entry_id`.
        let old_insts = std::mem::take(&mut func.blocks[lca].insts);
        let (phis, non_phis): (Vec<_>, Vec<_>) = old_insts
            .into_iter()
            .partition(|inst| matches!(inst.kind, InstKind::Phi { .. }));
        func.blocks[lca].insts = phis;
        let old_term = std::mem::replace(&mut func.blocks[lca].term, Terminator::Br(lhdr_id));

        // Update Phis in all unique successors of `old_term` (`lca_id` -> `body_entry_id`).
        let mut updated_succs: HashSet<BlockId> = HashSet::new();
        for s in old_term.successors() {
            if !updated_succs.insert(s) {
                continue;
            }
            for inst in &mut func.blocks[s.0 as usize].insts {
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (_, inc_bb) in incoming.iter_mut() {
                        if *inc_bb == lca_id {
                            *inc_bb = body_entry_id;
                        }
                    }
                }
            }
        }

        func.blocks.push(BasicBlock {
            id: body_entry_id,
            insts: non_phis,
            term: old_term,
        });
        func.blocks.push(BasicBlock {
            id: lhdr_id,
            insts: Vec::new(),
            term: Terminator::Br(body_entry_id),
        });

        // Move all Phis from `target` into `dcont` and redirect EVERY reachable
        // predecessor of `target` to `dcont`. Now every path to `target` is a
        // legal SPIR-V loop `continue` inside `lhdr`, `dcont` is the sole
        // predecessor of `target`, and `natural_loop(lhdr, dcont)` captures
        // every predecessor of `target`.
        let old_target_insts = std::mem::take(&mut func.blocks[target].insts);
        let (target_phis, target_rest): (Vec<_>, Vec<_>) = old_target_insts
            .into_iter()
            .partition(|inst| matches!(inst.kind, InstKind::Phi { .. }));
        func.blocks[target].insts = target_rest;

        for &p in &reach_preds {
            let real_p = if p == lca {
                body_entry_id
            } else {
                BlockId(p as u32)
            };
            redirect_terminator(
                &mut func.blocks[real_p.0 as usize].term,
                target_id,
                dcont_id,
            );
        }

        func.blocks.push(BasicBlock {
            id: dcont_id,
            insts: target_phis,
            term: Terminator::CondBr {
                cond: Operand::Const(Constant::Int {
                    ty: i1_ty,
                    value: 0,
                }),
                true_bb: lhdr_id,
                false_bb: target_id,
            },
        });

        return true;
    }

    false
}

fn clone_region(func: &mut PsbFunction, region: &BTreeSet<usize>, redirects: &[(usize, usize)]) {
    let exits: BTreeSet<usize> = region
        .iter()
        .flat_map(|&b| func.blocks[b].term.successors())
        .map(|s| s.0 as usize)
        .filter(|s| !region.contains(s))
        .collect();

    let mut block_map: HashMap<BlockId, BlockId> = HashMap::new();
    for (next_block, &b) in (func.blocks.len() as u32..).zip(region.iter()) {
        block_map.insert(BlockId(b as u32), BlockId(next_block));
    }

    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
    let mut def_in_region: HashMap<ValueId, usize> = HashMap::new();
    let mut to_alloc: Vec<(ValueId, TypeId)> = Vec::new();
    for &b in region {
        for inst in &func.blocks[b].insts {
            if let Some(res) = inst.result {
                to_alloc.push((res, func.value_ty(res)));
                def_in_region.insert(res, b);
            }
        }
    }
    for (res, ty) in to_alloc {
        let fresh = func.alloc_value(ty);
        val_map.insert(res, fresh);
    }

    let redirect_set: HashSet<(BlockId, BlockId)> = redirects
        .iter()
        .map(|&(s, t)| (BlockId(s as u32), BlockId(t as u32)))
        .collect();

    let mut clones = Vec::with_capacity(region.len());
    for &b in region {
        let orig_id = BlockId(b as u32);
        let mut cloned = func.blocks[b].clone();
        cloned.id = block_map[&orig_id];
        for inst in &mut cloned.insts {
            if let Some(res) = &mut inst.result {
                *res = val_map[res];
            }
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                incoming.retain(|(_, from)| {
                    region.contains(&(from.0 as usize)) || redirect_set.contains(&(*from, orig_id))
                });
                for (_, from) in incoming.iter_mut() {
                    if let Some(&mapped) = block_map.get(from) {
                        *from = mapped;
                    }
                }
            }
            inst.kind.visit_operands_mut(|op| remap_op(op, &val_map));
        }
        cloned.term.visit_operands_mut(|op| remap_op(op, &val_map));
        cloned.term.visit_successors_mut(|s| {
            if let Some(&mapped) = block_map.get(s) {
                *s = mapped;
            }
        });
        clones.push(cloned);
    }

    // Remove redirected edges from original blocks' Phis.
    for bb in &mut func.blocks {
        let bb_id = bb.id;
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                incoming.retain(|(_, from)| !redirect_set.contains(&(*from, bb_id)));
            }
        }
    }

    // Add cloned predecessors to exit blocks' Phis.
    for exit in exits {
        for inst in &mut func.blocks[exit].insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                let additions: Vec<(Operand, BlockId)> = incoming
                    .iter()
                    .filter_map(|(op, from)| {
                        block_map.get(from).map(|&cloned_from| {
                            let mut cloned_op = op.clone();
                            remap_op(&mut cloned_op, &val_map);
                            (cloned_op, cloned_from)
                        })
                    })
                    .collect();
                incoming.extend(additions);
            }
        }
    }

    // Redirect incoming edges to cloned region.
    for &(src, dst) in redirects {
        let dst_id = BlockId(dst as u32);
        redirect_terminator(&mut func.blocks[src].term, dst_id, block_map[&dst_id]);
    }

    func.blocks.extend(clones);

    // Reconstruct SSA for any value defined inside `region` that is used
    // outside `region ∪ region'` (including `Phi` operands whose incoming block
    // lies outside `region ∪ region'`). Cloning splits paths through `region`
    // and `region'`, so a definition inside `region` may no longer dominate
    // post-region uses (for example, a loop header `Phi` reading a value
    // defined in a cloned pre-latch through the shared continue block).
    repair_cloned_ssa(func, region, &block_map, &val_map, &def_in_region);
}

/// Repair SSA dominance after [`clone_region`] duplicates `region` into
/// `region'`, inserting minimal pruned-IDF `Phi` nodes for every value defined
/// inside `region` that is used outside `region ∪ region'`.
fn repair_cloned_ssa(
    func: &mut PsbFunction,
    region: &BTreeSet<usize>,
    block_map: &HashMap<BlockId, BlockId>,
    val_map: &HashMap<ValueId, ValueId>,
    def_in_region: &HashMap<ValueId, usize>,
) {
    if def_in_region.is_empty() {
        return;
    }

    let cloned_blocks: HashSet<usize> = block_map.values().map(|id| id.0 as usize).collect();

    // Collect external use points for every value defined inside `region`.
    // For a non-Phi / terminator use in block `bi`, the use point is `bi`.
    // For a `Phi` incoming `(v, inc_bb)` with `inc_bb ∉ region ∪ region'`, the
    // value must dominate `inc_bb`, so the use point is `inc_bb`.
    let mut use_blocks: BTreeMap<ValueId, BTreeSet<usize>> = BTreeMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let in_orig = region.contains(&bi);
        let in_clone = cloned_blocks.contains(&bi);
        if !in_orig && !in_clone {
            for inst in &bb.insts {
                if matches!(inst.kind, InstKind::Phi { .. }) {
                    continue;
                }
                inst.kind.visit_operands(|op| {
                    if let Some(v) = op.as_value()
                        && def_in_region.contains_key(&v)
                    {
                        use_blocks.entry(v).or_default().insert(bi);
                    }
                });
            }
            bb.term.visit_operands(|op| {
                if let Some(v) = op.as_value()
                    && def_in_region.contains_key(&v)
                {
                    use_blocks.entry(v).or_default().insert(bi);
                }
            });
        }
        if !in_clone {
            for inst in &bb.insts {
                if let InstKind::Phi { incoming, .. } = &inst.kind {
                    for (op, inc_bb) in incoming {
                        let pi = inc_bb.0 as usize;
                        if !region.contains(&pi)
                            && !cloned_blocks.contains(&pi)
                            && let Some(v) = op.as_value()
                            && def_in_region.contains_key(&v)
                        {
                            use_blocks.entry(v).or_default().insert(pi);
                        }
                    }
                }
            }
        }
    }

    if use_blocks.is_empty() {
        return;
    }

    let cfg = CfgInfo::build(func);

    let mut direct_remap: HashMap<ValueId, ValueId> = HashMap::new();
    let mut needs_idf: Vec<(ValueId, Vec<usize>, usize, usize, ValueId)> = Vec::new();

    for (v, uses) in use_blocks {
        let reach_uses: Vec<usize> = uses
            .into_iter()
            .filter(|&u| u < cfg.n && cfg.reachable[u])
            .collect();
        if reach_uses.is_empty() {
            continue;
        }

        let d = def_in_region[&v];
        let d_clone = block_map[&BlockId(d as u32)].0 as usize;
        let v_clone = val_map[&v];

        let d_reach = cfg.reachable[d];
        let dc_reach = cfg.reachable[d_clone];
        if !d_reach && !dc_reach {
            continue;
        }

        // Fast paths when a single definition still dominates all external uses.
        if d_reach && (!dc_reach || reach_uses.iter().all(|&u| cfg.dom(d, u))) {
            continue;
        }
        if dc_reach && (!d_reach || reach_uses.iter().all(|&u| cfg.dom(d_clone, u))) {
            direct_remap.insert(v, v_clone);
            continue;
        }

        needs_idf.push((v, reach_uses, d, d_clone, v_clone));
    }

    if direct_remap.is_empty() && needs_idf.is_empty() {
        return;
    }

    let mut idf_defs: HashMap<ValueId, HashMap<usize, ValueId>> =
        HashMap::with_capacity(needs_idf.len());
    let mut inserted_phis: HashSet<ValueId> = HashSet::new();

    if !needs_idf.is_empty() {
        // Compute dominance frontiers on reachable blocks (Cooper-Harvey-Kennedy).
        let mut df: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); cfg.n];
        for b in 0..cfg.n {
            if !cfg.reachable[b] {
                continue;
            }
            let mut reach_preds: Vec<usize> = Vec::new();
            for &p in &cfg.preds[b] {
                if cfg.reachable[p] && !reach_preds.contains(&p) {
                    reach_preds.push(p);
                }
            }
            if reach_preds.len() < 2 {
                continue;
            }
            let Some(b_idom) = cfg.idom[b] else {
                continue;
            };
            for p in reach_preds {
                let mut runner = p;
                while runner != b_idom {
                    df[runner].insert(b);
                    match cfg.idom[runner] {
                        Some(parent) if parent != runner => runner = parent,
                        _ => break,
                    }
                }
            }
        }

        for (v, reach_uses, d, d_clone, v_clone) in needs_idf {
            let v_ty = func.value_ty(v);

            // Backward liveness from external use blocks stopping at `{d, d_clone}`.
            let mut live: HashSet<usize> = HashSet::new();
            let mut work: Vec<usize> = reach_uses;
            for &u in &work {
                live.insert(u);
            }
            while let Some(x) = work.pop() {
                if x == d || x == d_clone {
                    continue;
                }
                for &p in &cfg.preds[x] {
                    if cfg.reachable[p] && live.insert(p) {
                        work.push(p);
                    }
                }
            }

            // Pruned Iterated Dominance Frontier of `{d, d_clone}`.
            let mut phi_blocks: BTreeSet<usize> = BTreeSet::new();
            let mut idf_work: Vec<usize> = vec![d, d_clone];
            while let Some(b) = idf_work.pop() {
                for &y in &df[b] {
                    if y != d && y != d_clone && live.contains(&y) && phi_blocks.insert(y) {
                        idf_work.push(y);
                    }
                }
            }

            let mut defs: HashMap<usize, ValueId> = HashMap::with_capacity(phi_blocks.len() + 2);
            defs.insert(d, v);
            defs.insert(d_clone, v_clone);
            for &y in &phi_blocks {
                let fresh = func.alloc_value(v_ty);
                defs.insert(y, fresh);
                inserted_phis.insert(fresh);
            }

            for &y in &phi_blocks {
                let fresh = defs[&y];
                let mut incoming: Vec<(Operand, BlockId)> = Vec::new();
                let mut seen_preds: HashSet<usize> = HashSet::new();
                for &p in &cfg.preds[y] {
                    if !seen_preds.insert(p) {
                        continue;
                    }
                    let op = if cfg.reachable[p] {
                        match lookup_dom_def(&cfg, &defs, p) {
                            Some(val) => Operand::Value(val),
                            None => Operand::Const(Constant::Poison(v_ty)),
                        }
                    } else {
                        Operand::Const(Constant::Poison(v_ty))
                    };
                    incoming.push((op, BlockId(p as u32)));
                }
                func.blocks[y].insts.insert(
                    0,
                    Inst {
                        result: Some(fresh),
                        kind: InstKind::Phi {
                            ty: v_ty,
                            incoming,
                        },
                    },
                );
            }

            idf_defs.insert(v, defs);
        }
    }

    // Single pass over all blocks to rewrite every external use of repaired values.
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        let in_orig = region.contains(&bi);
        let in_clone = cloned_blocks.contains(&bi);
        if !in_orig && !in_clone {
            for inst in &mut bb.insts {
                if matches!(inst.kind, InstKind::Phi { .. }) {
                    continue;
                }
                inst.kind.visit_operands_mut(|op| {
                    if let Operand::Value(v) = op {
                        if let Some(&nv) = direct_remap.get(v) {
                            *v = nv;
                        } else if let Some(defs) = idf_defs.get(v)
                            && let Some(nv) = lookup_dom_def(&cfg, defs, bi)
                        {
                            *v = nv;
                        }
                    }
                });
            }
            bb.term.visit_operands_mut(|op| {
                if let Operand::Value(v) = op {
                    if let Some(&nv) = direct_remap.get(v) {
                        *v = nv;
                    } else if let Some(defs) = idf_defs.get(v)
                        && let Some(nv) = lookup_dom_def(&cfg, defs, bi)
                    {
                        *v = nv;
                    }
                }
            });
        }
        if !in_clone {
            for inst in &mut bb.insts {
                if let Some(res) = inst.result
                    && inserted_phis.contains(&res)
                {
                    continue;
                }
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (op, inc_bb) in incoming.iter_mut() {
                        let pi = inc_bb.0 as usize;
                        if pi < cfg.n
                            && cfg.reachable[pi]
                            && !region.contains(&pi)
                            && !cloned_blocks.contains(&pi)
                            && let Operand::Value(v) = op
                        {
                            if let Some(&nv) = direct_remap.get(v) {
                                *v = nv;
                            } else if let Some(defs) = idf_defs.get(v)
                                && let Some(nv) = lookup_dom_def(&cfg, defs, pi)
                            {
                                *v = nv;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn lookup_dom_def(cfg: &CfgInfo, defs: &HashMap<usize, ValueId>, start: usize) -> Option<ValueId> {
    let mut cur = start;
    loop {
        if let Some(&val) = defs.get(&cur) {
            return Some(val);
        }
        match cfg.idom[cur] {
            Some(parent) if parent != cur => cur = parent,
            _ => return None,
        }
    }
}

fn remap_op(op: &mut Operand, val_map: &HashMap<ValueId, ValueId>) {
    if let Operand::Value(v) = op
        && let Some(&nv) = val_map.get(v)
    {
        *v = nv;
    }
}

/// Split shared merges so each structured header claims a unique merge block
/// dominated by that header.
fn split_shared_merges(
    func: &mut PsbFunction,
    cfg: &CfgInfo,
    merges: &HashMap<BlockId, StructuredMerge>,
) -> Result<bool, TranslateError> {
    let mut headers: Vec<BlockId> = merges.keys().copied().collect();
    headers.sort();

    // First: any selection whose merge is not dominated by its header (when all
    // edges from the header reaching the merge come from blocks it dominates).
    // Batch all disjoint splits in a single pass so large switches (e.g.
    // `svm_eval_nodes` with 100+ cases) converge in O(1) rounds.
    let mut loop_constructs: Vec<(usize, usize, usize)> = Vec::new();
    for (&header, &merge) in merges {
        if let StructuredMerge::Loop {
            merge: lm,
            continue_target: lc,
        } = merge
        {
            loop_constructs.push((header.0 as usize, lm.0 as usize, lc.0 as usize));
        }
    }
    let mut split_any = false;
    let mut touched_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut split_headers_for_merge: HashMap<usize, Vec<usize>> = HashMap::new();
    for header in headers {
        let StructuredMerge::Selection { merge } = merges[&header] else {
            continue;
        };
        let h = header.0 as usize;
        let m = merge.0 as usize;
        if h >= cfg.n || m >= cfg.n || cfg.dom(h, m) {
            continue;
        }
        let mut enclosing_loop_targets: HashSet<usize> = HashSet::new();
        for &(lh, lm, lc) in &loop_constructs {
            if cfg.dom(lh, h) && !cfg.dom(lm, h) {
                enclosing_loop_targets.insert(lh);
                enclosing_loop_targets.insert(lm);
                enclosing_loop_targets.insert(lc);
            }
        }
        if !merge_entries_dominated(cfg, h, m, &enclosing_loop_targets) {
            continue;
        }
        let sources: Vec<BlockId> = cfg.preds[m]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
            .map(|p| BlockId(p as u32))
            .collect();
        if sources.is_empty() {
            continue;
        }
        if sources
            .iter()
            .any(|s| touched_edges.contains(&(s.0 as usize, m)))
            || split_headers_for_merge
                .get(&m)
                .is_some_and(|hs| hs.iter().any(|&o| cfg.dom(h, o) || cfg.dom(o, h)))
        {
            continue;
        }
        for s in &sources {
            touched_edges.insert((s.0 as usize, m));
        }
        split_headers_for_merge.entry(m).or_default().push(h);
        split_edges_into(func, merge, &sources);
        split_any = true;
    }
    if split_any {
        return Ok(true);
    }

    // Second: any merge block claimed by >= 2 headers. Batch independent merge
    // blocks in a single pass.
    let mut claims: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&header, &merge) in merges {
        let m = match merge {
            StructuredMerge::Selection { merge } | StructuredMerge::Loop { merge, .. } => {
                merge.0 as usize
            }
        };
        let h = header.0 as usize;
        if m < cfg.n && h < cfg.n {
            claims.entry(m).or_default().push(h);
        }
    }
    let mut first_unsplittable: Option<TranslateError> = None;
    for (merge, ch) in claims {
        if ch.len() <= 1 {
            continue;
        }
        let inner = *ch
            .iter()
            .max_by_key(|&&h| ch.iter().filter(|&&o| cfg.dom(o, h)).count())
            .unwrap();
        let sources: Vec<BlockId> = cfg.preds[merge]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(inner, p))
            .map(|p| BlockId(p as u32))
            .collect();
        if sources.is_empty() || sources.len() == cfg.preds[merge].len() {
            // Only split ALL predecessors when `inner` is a Loop (whose merge will
            // stay at the new trampoline while an enclosing loop advances past it).
            // Splitting ALL predecessors for two Selections sharing `merge` would
            // simply move both Selections to the new block and infinite-loop.
            if !sources.is_empty()
                && matches!(
                    merges.get(&BlockId(inner as u32)),
                    Some(StructuredMerge::Loop { .. })
                )
            {
                if sources
                    .iter()
                    .any(|s| touched_edges.contains(&(s.0 as usize, merge)))
                {
                    continue;
                }
                for s in &sources {
                    touched_edges.insert((s.0 as usize, merge));
                }
                split_edges_into(func, BlockId(merge as u32), &sources);
                split_any = true;
                continue;
            }
            if first_unsplittable.is_none() {
                first_unsplittable = Some(struct_err(format!(
                    "shared merge bb{merge} in {} cannot be split (headers={ch:?}, inner=bb{inner}, sources={}, preds={})",
                    func.name,
                    sources.len(),
                    cfg.preds[merge].len()
                )));
            }
            continue;
        }
        if sources
            .iter()
            .any(|s| touched_edges.contains(&(s.0 as usize, merge)))
        {
            continue;
        }
        for s in &sources {
            touched_edges.insert((s.0 as usize, merge));
        }
        split_edges_into(func, BlockId(merge as u32), &sources);
        split_any = true;
    }
    if split_any {
        return Ok(true);
    }
    if let Some(err) = first_unsplittable {
        return Err(err);
    }
    Ok(false)
}

fn merge_entries_dominated(
    cfg: &CfgInfo,
    header: usize,
    merge: usize,
    enclosing_loop_targets: &HashSet<usize>,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![header];
    while let Some(b) = stack.pop() {
        if b == merge || (b != header && enclosing_loop_targets.contains(&b)) || !seen.insert(b) {
            continue;
        }
        for &s in &cfg.succs[b] {
            if s == merge && !cfg.dom(header, b) {
                return false;
            }
            stack.push(s);
        }
    }
    true
}

/// Ensure no construct inside a loop body merges at the loop's continue target.
fn separate_loop_latches(func: &mut PsbFunction) -> Result<bool, TranslateError> {
    let cfg = CfgInfo::build(func);
    let mut loops: Vec<(usize, BTreeSet<usize>, usize, Option<usize>)> = Vec::new();
    for h in 0..cfg.n {
        if !cfg.reachable[h] {
            continue;
        }
        let latches: Vec<usize> = cfg.preds[h]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
            .collect();
        let [latch] = latches.as_slice() else {
            continue;
        };
        let (body, exits) = loop_region_and_exits(func, &cfg, h, &[*latch]);
        let exit = (exits.len() == 1).then(|| *exits.iter().next().unwrap());
        loops.push((h, body, *latch, exit));
    }

    // Check inner loop exiting directly to outer continue target.
    for (inner_h, inner_body, _, inner_exit) in &loops {
        let Some(exit) = inner_exit else { continue };
        let enclosing = loops
            .iter()
            .filter(|(h, body, ..)| h != inner_h && body.contains(inner_h))
            .min_by_key(|(_, body, ..)| body.len());
        if let Some((outer_h, _, outer_latch, _)) = enclosing
            && exit == outer_latch
            && !inner_body.contains(outer_latch)
        {
            if is_synthetic_break_latch(func, *outer_h, *outer_latch) {
                let inner_preds: Vec<BlockId> = cfg.preds[*outer_latch]
                    .iter()
                    .copied()
                    .filter(|p| inner_body.contains(p))
                    .map(|p| BlockId(p as u32))
                    .collect();
                split_edges_into(func, BlockId(*outer_latch as u32), &inner_preds);
            } else {
                split_edges_into(func, BlockId(*outer_h as u32), &[BlockId(*outer_latch as u32)]);
            }
            return Ok(true);
        }
    }

    // Precompute continuing-subgraph post-dominators per loop so selections
    // whose arms both continue (and also break) see if their inner merge is
    // still the loop's continue target `latch`.
    let loop_inner_pdoms: Vec<HashMap<usize, Option<usize>>> = loops
        .iter()
        .map(|(h, body, latch, _)| loop_continuing_ipdom(&cfg, *h, body, *latch))
        .collect();

    // Check any selection/switch inside a loop whose immediate post-dominator
    // (either globally or in the loop's continuing subgraph) is the enclosing
    // loop's continue target.
    for b in 0..cfg.n {
        if !cfg.reachable[b] {
            continue;
        }
        if !matches!(
            func.blocks[b].term,
            Terminator::CondBr { .. } | Terminator::Switch { .. }
        ) {
            continue;
        }
        if loops.iter().any(|(h, ..)| *h == b) {
            continue;
        }
        let Some((loop_idx, (header, body, latch, _))) = loops
            .iter()
            .enumerate()
            .filter(|(_, (_, body, ..))| body.contains(&b))
            .min_by_key(|(_, (_, body, ..))| body.len())
        else {
            continue;
        };
        let global_at_latch = cfg.ipdom[b] == Some(*latch);
        let inner_at_latch =
            cfg.ipdom[b].is_none_or(|m| !body.contains(&m) || m == *latch)
                && loop_inner_pdoms[loop_idx].get(&b).copied().flatten() == Some(*latch);
        if !global_at_latch && !inner_at_latch {
            continue;
        }
        if is_synthetic_break_latch(func, *header, *latch) {
            continue;
        }
        if matches!(func.blocks[b].term, Terminator::CondBr { .. }) {
            let staying = cfg.succs[b]
                .iter()
                .copied()
                .filter(|&s| s != *latch && reaches_within(&cfg, s, *latch, body))
                .count();
            if staying <= 1 {
                continue;
            }
        }
        split_edges_into(func, BlockId(*header as u32), &[BlockId(*latch as u32)]);
        return Ok(true);
    }

    Ok(false)
}

/// Ensure every loop merge is dominated by its loop header.
fn isolate_loop_merges(func: &mut PsbFunction) -> Result<bool, TranslateError> {
    let cfg = CfgInfo::build(func);
    for h in 0..cfg.n {
        if !cfg.reachable[h] {
            continue;
        }
        let latches: Vec<usize> = cfg.preds[h]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
            .collect();
        let [latch] = latches.as_slice() else {
            continue;
        };
        let (body, exits) = loop_region_and_exits(func, &cfg, h, &[*latch]);
        if exits.len() != 1 {
            continue;
        }
        let merge = *exits.iter().next().unwrap();
        if cfg.dom(h, merge) {
            continue;
        }
        let inside: Vec<BlockId> = cfg.preds[merge]
            .iter()
            .copied()
            .filter(|p| body.contains(p))
            .map(|p| BlockId(p as u32))
            .collect();
        split_edges_into(func, BlockId(merge as u32), &inside);
        return Ok(true);
    }
    Ok(false)
}

/// Move every `Phi` to the front of its basic block.
fn hoist_phis(func: &mut PsbFunction) {
    for bb in &mut func.blocks {
        let insts = std::mem::take(&mut bb.insts);
        let (phis, rest): (Vec<_>, Vec<_>) = insts
            .into_iter()
            .partition(|inst| matches!(inst.kind, InstKind::Phi { .. }));
        bb.insts = phis;
        bb.insts.extend(rest);
    }
}

/// Insert a new block between `sources` and `target`, routing all `sources -> target`
/// edges and corresponding `Phi` inputs through the new block. Returns the new block's ID.
fn split_edges_into(func: &mut PsbFunction, target: BlockId, sources: &[BlockId]) -> BlockId {
    let inserted = BlockId(func.blocks.len() as u32);
    let source_set: HashSet<BlockId> = sources.iter().copied().collect();

    for bb in &mut func.blocks {
        if source_set.contains(&bb.id) {
            redirect_terminator(&mut bb.term, target, inserted);
        }
    }

    let mut new_phis = Vec::new();
    let old_insts = std::mem::take(&mut func.blocks[target.0 as usize].insts);
    let mut kept_insts = Vec::with_capacity(old_insts.len());
    for mut inst in old_insts {
        if let InstKind::Phi { ty, incoming } = &mut inst.kind {
            let phi_ty = *ty;
            let (inner, mut outer): (Vec<_>, Vec<_>) = incoming
                .drain(..)
                .partition(|(_, from)| source_set.contains(from));
            let replacement = match inner.as_slice() {
                [] => None,
                [(op, _)] => Some(op.clone()),
                _ => {
                    let fresh = func.alloc_value(phi_ty);
                    new_phis.push(Inst {
                        result: Some(fresh),
                        kind: InstKind::Phi {
                            ty: phi_ty,
                            incoming: inner,
                        },
                    });
                    Some(Operand::Value(fresh))
                }
            };
            if let Some(op) = replacement {
                outer.push((op, inserted));
            }
            *incoming = outer;
        }
        kept_insts.push(inst);
    }
    func.blocks[target.0 as usize].insts = kept_insts;
    func.blocks.push(BasicBlock {
        id: inserted,
        insts: new_phis,
        term: Terminator::Br(target),
    });
    inserted
}

fn redirect_terminator(term: &mut Terminator, from: BlockId, to: BlockId) {
    term.visit_successors_mut(|s| {
        if *s == from {
            *s = to;
        }
    });
}

/// Compute a SPIR-V-valid reverse post-order block order (dominators strictly
/// before dominated blocks, including unreachable structural merge blocks placed
/// right after their headers).
fn compute_rpo_order(
    func: &PsbFunction,
    merges: &HashMap<BlockId, StructuredMerge>,
) -> Vec<BlockId> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    // Include structural merge edges so unreachable `OpSelectionMerge`/`OpLoopMerge`
    // target blocks are visited in DFS right after their headers!
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, bb) in func.blocks.iter().enumerate() {
        for s in bb.term.successors() {
            let si = s.0 as usize;
            if si < n && !succs[b].contains(&si) {
                succs[b].push(si);
            }
        }
        if let Some(&m) = merges.get(&bb.id) {
            match m {
                StructuredMerge::Selection { merge } => {
                    let mi = merge.0 as usize;
                    if mi < n && !succs[b].contains(&mi) {
                        succs[b].push(mi);
                    }
                }
                StructuredMerge::Loop {
                    merge,
                    continue_target,
                } => {
                    for x in [continue_target.0 as usize, merge.0 as usize] {
                        if x < n && !succs[b].contains(&x) {
                            succs[b].push(x);
                        }
                    }
                }
            }
        }
    }

    let mut postorder = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let u_val = *u;
        if *idx < succs[u_val].len() {
            let v = succs[u_val][*idx];
            *idx += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(BlockId(u_val as u32));
            stack.pop();
        }
    }
    postorder.reverse();
    postorder
}

// ============================================================================
// Guaranteed O(N) zero-cloning topological CFG linearizer (reducible CFGs)
// ============================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum ScopeItem {
    Plain(usize),
    ChildLoop(usize),
}

impl ScopeItem {
    fn entry_bb(self) -> usize {
        match self {
            ScopeItem::Plain(b) | ScopeItem::ChildLoop(b) => b,
        }
    }
}

struct Linearizer<'a> {
    orig: &'a PsbFunction,
    cfg: CfgInfo,
    i32_ty: TypeId,
    i1_ty: TypeId,
    loop_body: HashMap<usize, BTreeSet<usize>>,
    parent_loop: HashMap<usize, Option<usize>>,
    owner_loop: Vec<Option<usize>>,
    live_out_block: Vec<Vec<ValueId>>,
    live_out_loop: HashMap<usize, Vec<ValueId>>,
    out: PsbFunction,
    merges: HashMap<BlockId, StructuredMerge>,
    cur_val: HashMap<ValueId, ValueId>,
}

/// Transform any reducible SSA [`PsbFunction`] (already pruned and single-exit)
/// into 100% valid SPIR-V structured control flow in a single O(N) pass with
/// zero basic-block cloning.
fn linearize_reducible_cfg(
    orig: &PsbFunction,
    i32_ty: TypeId,
    i1_ty: TypeId,
) -> (PsbFunction, StructurizedCfg) {
    let cfg = CfgInfo::build(orig);

    // 1. Identify all natural loops and build the strict loop-nesting tree.
    let mut loop_body: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for h in 0..cfg.n {
        if !cfg.reachable[h] {
            continue;
        }
        let latches: Vec<usize> = cfg.preds[h]
            .iter()
            .copied()
            .filter(|&p| cfg.reachable[p] && cfg.dom(h, p))
            .collect();
        if latches.is_empty() {
            continue;
        }
        let mut body = BTreeSet::from([h]);
        for l in latches {
            body.extend(natural_loop(&cfg, h, l));
        }
        loop_body.insert(h, body);
    }

    let mut parent_loop: HashMap<usize, Option<usize>> = HashMap::new();
    for (&h, body) in &loop_body {
        let parent = loop_body
            .iter()
            .filter(|&(&p, pbody)| p != h && pbody.contains(&h) && pbody.len() > body.len())
            .min_by_key(|(_, pbody)| pbody.len())
            .map(|(&p, _)| p);
        parent_loop.insert(h, parent);
    }

    let mut owner_loop: Vec<Option<usize>> = vec![None; cfg.n];
    for b in 0..cfg.n {
        if !cfg.reachable[b] {
            continue;
        }
        owner_loop[b] = loop_body
            .iter()
            .filter(|(_, body)| body.contains(&b))
            .min_by_key(|(_, body)| body.len())
            .map(|(&h, _)| h);
    }

    // 2. Compute live-out SSA values per block and per loop.
    let mut def_block: HashMap<ValueId, usize> = HashMap::new();
    for (bi, bb) in orig.blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        for inst in &bb.insts {
            if let Some(res) = inst.result {
                def_block.insert(res, bi);
            }
        }
    }

    let mut live_out_sets: Vec<BTreeSet<ValueId>> = vec![BTreeSet::new(); cfg.n];
    let mut loop_live_sets: HashMap<usize, BTreeSet<ValueId>> = loop_body
        .keys()
        .map(|&h| (h, BTreeSet::new()))
        .collect();

    for (bi, bb) in orig.blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        for inst in &bb.insts {
            let is_phi = matches!(inst.kind, InstKind::Phi { .. });
            inst.kind.visit_operands(|op| {
                if let Some(v) = op.as_value()
                    && let Some(&db) = def_block.get(&v)
                {
                    if is_phi || db != bi {
                        live_out_sets[db].insert(v);
                    }
                    for (&h, body) in &loop_body {
                        if body.contains(&db) && !body.contains(&bi) {
                            loop_live_sets.get_mut(&h).unwrap().insert(v);
                        }
                    }
                }
            });
        }
        bb.term.visit_operands(|op| {
            if let Some(v) = op.as_value()
                && let Some(&db) = def_block.get(&v)
            {
                if db != bi {
                    live_out_sets[db].insert(v);
                }
                for (&h, body) in &loop_body {
                    if body.contains(&db) && !body.contains(&bi) {
                        loop_live_sets.get_mut(&h).unwrap().insert(v);
                    }
                }
            }
        });
    }

    let live_out_block: Vec<Vec<ValueId>> = live_out_sets
        .into_iter()
        .map(|s| s.into_iter().collect())
        .collect();
    let live_out_loop: HashMap<usize, Vec<ValueId>> = loop_live_sets
        .into_iter()
        .map(|(h, s)| (h, s.into_iter().collect()))
        .collect();

    let out = PsbFunction {
        id: orig.id,
        name: orig.name.clone(),
        fn_ty: orig.fn_ty,
        params: orig.params.clone(),
        ret_ty: orig.ret_ty,
        blocks: Vec::with_capacity(orig.blocks.len() * 3),
        values: orig.values.clone(),
        is_kernel: orig.is_kernel,
        is_noinline: orig.is_noinline,
        is_declaration: orig.is_declaration,
    };

    let mut lin = Linearizer {
        orig,
        cfg,
        i32_ty,
        i1_ty,
        loop_body,
        parent_loop,
        owner_loop,
        live_out_block,
        live_out_loop,
        out,
        merges: HashMap::new(),
        cur_val: HashMap::new(),
    };

    let entry_out = lin.alloc_block();
    let init_next = Operand::Const(Constant::Int {
        ty: i32_ty,
        value: 0,
    });
    let init_prev = Operand::Const(Constant::Int {
        ty: i32_ty,
        value: 0,
    });
    if let Some((end_bb, _, _)) = lin.emit_scope(None, 0, init_next, init_prev, entry_out) {
        lin.out.blocks[end_bb.0 as usize].term = Terminator::Unreachable;
    }

    let order = compute_rpo_order(&lin.out, &lin.merges);
    (
        lin.out,
        StructurizedCfg {
            merges: lin.merges,
            order,
        },
    )
}

impl<'a> Linearizer<'a> {
    fn alloc_block(&mut self) -> BlockId {
        let id = BlockId(self.out.blocks.len() as u32);
        self.out.blocks.push(BasicBlock {
            id,
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn resolve_op(&self, op: &Operand) -> Operand {
        match op {
            Operand::Value(v) => Operand::Value(self.cur_val.get(v).copied().unwrap_or(*v)),
            other => other.clone(),
        }
    }

    fn const_i32(&self, v: u32) -> Operand {
        Operand::Const(Constant::Int {
            ty: self.i32_ty,
            value: u128::from(v),
        })
    }

    /// Lower a list of `(val_op, orig_pred_bb)` pairs into a `Select` chain
    /// switching on `prev_bb_op`.
    fn emit_select_chain(
        &mut self,
        bb: BlockId,
        prev_bb_op: &Operand,
        pairs: &[(Operand, BlockId)],
        ty: TypeId,
    ) -> Operand {
        let mut dedup: Vec<(Operand, BlockId)> = Vec::new();
        let mut seen_preds: HashSet<BlockId> = HashSet::new();
        for (op, pred) in pairs {
            let pi = pred.0 as usize;
            if pi < self.cfg.n && self.cfg.reachable[pi] && seen_preds.insert(*pred) {
                dedup.push((self.resolve_op(op), *pred));
            }
        }
        if dedup.is_empty() {
            return Operand::Const(Constant::Poison(ty));
        }
        if dedup.len() == 1 {
            return dedup.into_iter().next().unwrap().0;
        }
        let mut acc = dedup[0].0.clone();
        for (op, pred) in &dedup[1..] {
            let cmp_v = self.out.alloc_value(self.i1_ty);
            let rhs = self.const_i32(pred.0);
            self.out.blocks[bb.0 as usize].insts.push(Inst {
                result: Some(cmp_v),
                kind: InstKind::ICmp {
                    ty: self.i1_ty,
                    pred: ICmpPred::Eq,
                    lhs: prev_bb_op.clone(),
                    rhs,
                },
            });
            let sel_v = self.out.alloc_value(ty);
            self.out.blocks[bb.0 as usize].insts.push(Inst {
                result: Some(sel_v),
                kind: InstKind::Select {
                    ty,
                    cond: Operand::Value(cmp_v),
                    true_val: op.clone(),
                    false_val: acc,
                },
            });
            acc = Operand::Value(sel_v);
        }
        acc
    }

    /// Emit non-Phi instructions of `orig.blocks[orig_b]` into `dst_bb`, then
    /// lower its terminator. Returns `Some(next_target_op)` for branching
    /// terminators, or `None` if `dst_bb` terminated with `Ret`/`Unreachable`.
    fn emit_block_body(&mut self, orig_b: usize, dst_bb: BlockId) -> Option<Operand> {
        let ob = &self.orig.blocks[orig_b];
        for inst in &ob.insts {
            if matches!(inst.kind, InstKind::Phi { .. }) {
                continue;
            }
            let mut cloned = inst.clone();
            cloned.kind.visit_operands_mut(|op| {
                *op = self.resolve_op(op);
            });
            self.out.blocks[dst_bb.0 as usize].insts.push(cloned);
        }

        match &ob.term {
            Terminator::Br(t) => Some(self.const_i32(t.0)),
            Terminator::CondBr {
                cond,
                true_bb,
                false_bb,
            } => {
                let c = self.resolve_op(cond);
                let sel_v = self.out.alloc_value(self.i32_ty);
                let tv = self.const_i32(true_bb.0);
                let fv = self.const_i32(false_bb.0);
                self.out.blocks[dst_bb.0 as usize].insts.push(Inst {
                    result: Some(sel_v),
                    kind: InstKind::Select {
                        ty: self.i32_ty,
                        cond: c,
                        true_val: tv,
                        false_val: fv,
                    },
                });
                Some(Operand::Value(sel_v))
            }
            Terminator::Switch {
                cond,
                default_bb,
                cases,
            } => {
                let c = self.resolve_op(cond);
                let cond_ty = cond.ty(self.orig).unwrap_or(self.i32_ty);
                let mut acc = self.const_i32(default_bb.0);
                for &(val, tgt) in cases {
                    let cmp_v = self.out.alloc_value(self.i1_ty);
                    self.out.blocks[dst_bb.0 as usize].insts.push(Inst {
                        result: Some(cmp_v),
                        kind: InstKind::ICmp {
                            ty: self.i1_ty,
                            pred: ICmpPred::Eq,
                            lhs: c.clone(),
                            rhs: Operand::Const(Constant::Int {
                                ty: cond_ty,
                                value: val,
                            }),
                        },
                    });
                    let sel_v = self.out.alloc_value(self.i32_ty);
                    let tv = self.const_i32(tgt.0);
                    self.out.blocks[dst_bb.0 as usize].insts.push(Inst {
                        result: Some(sel_v),
                        kind: InstKind::Select {
                            ty: self.i32_ty,
                            cond: Operand::Value(cmp_v),
                            true_val: tv,
                            false_val: acc,
                        },
                    });
                    acc = Operand::Value(sel_v);
                }
                Some(acc)
            }
            Terminator::Ret(v) => {
                let rv = v.as_ref().map(|op| self.resolve_op(op));
                self.out.blocks[dst_bb.0 as usize].term = Terminator::Ret(rv);
                None
            }
            Terminator::Unreachable => {
                self.out.blocks[dst_bb.0 as usize].term = Terminator::Unreachable;
                None
            }
        }
    }

    /// Compute topological order of all direct items (plain blocks + child
    /// loops) belonging to `scope`, starting with `Plain(entry_bb)`.
    fn topo_items(&self, scope: Option<usize>, entry_bb: usize) -> Vec<ScopeItem> {
        let mut items: Vec<ScopeItem> = vec![ScopeItem::Plain(entry_bb)];
        let mut item_idx: HashMap<ScopeItem, usize> = HashMap::new();
        item_idx.insert(ScopeItem::Plain(entry_bb), 0);

        for b in 0..self.cfg.n {
            if !self.cfg.reachable[b] || b == entry_bb {
                continue;
            }
            if self.loop_body.contains_key(&b) {
                if self.parent_loop.get(&b).copied().flatten() == scope {
                    let it = ScopeItem::ChildLoop(b);
                    item_idx.insert(it, items.len());
                    items.push(it);
                }
            } else if self.owner_loop[b] == scope {
                let it = ScopeItem::Plain(b);
                item_idx.insert(it, items.len());
                items.push(it);
            }
        }

        let k = items.len();
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); k];
        let mut indeg: Vec<usize> = vec![0; k];

        let target_to_item = |s: usize| -> Option<usize> {
            if Some(s) == scope {
                return None; // Back-edge to enclosing scope's loop header.
            }
            if let Some(&idx) = item_idx.get(&ScopeItem::Plain(s)) {
                Some(idx)
            } else {
                item_idx.get(&ScopeItem::ChildLoop(s)).copied()
            }
        };

        for (ui, &item) in items.iter().enumerate() {
            match item {
                ScopeItem::Plain(b) => {
                    for &s in &self.cfg.succs[b] {
                        if let Some(vi) = target_to_item(s)
                            && vi != ui
                            && adj[ui].insert(vi)
                        {
                            indeg[vi] += 1;
                        }
                    }
                }
                ScopeItem::ChildLoop(c) => {
                    let cbody = &self.loop_body[&c];
                    for &u in cbody {
                        for &s in &self.cfg.succs[u] {
                            if !cbody.contains(&s)
                                && let Some(vi) = target_to_item(s)
                                && vi != ui
                                && adj[ui].insert(vi)
                            {
                                indeg[vi] += 1;
                            }
                        }
                    }
                }
            }
        }

        // Kahn's topological sort with deterministic BTreeSet tie-breaking,
        // forcing `entry_bb` (index 0) first.
        let mut ready: BTreeSet<usize> = BTreeSet::new();
        for (i, &d) in indeg.iter().enumerate() {
            if d == 0 {
                ready.insert(i);
            }
        }
        let mut order: Vec<ScopeItem> = Vec::with_capacity(k);
        let mut emitted = vec![false; k];
        while let Some(u) = ready.pop_first() {
            if emitted[u] {
                continue;
            }
            emitted[u] = true;
            order.push(items[u]);
            for &v in &adj[u] {
                indeg[v] = indeg[v].saturating_sub(1);
                if indeg[v] == 0 {
                    ready.insert(v);
                }
            }
        }
        // Append any residual nodes if any existed (should not occur in reducible CFGs).
        for (i, &it) in items.iter().enumerate() {
            if !emitted[i] {
                order.push(it);
            }
        }
        order
    }

    /// Emit all items of `scope` sequentially starting inside `cur_bb`.
    /// Returns `Some((exit_bb, next_op, prev_op))` if control can reach the end
    /// of the scope, or `None` if it unconditionally terminated.
    fn emit_scope(
        &mut self,
        scope: Option<usize>,
        entry_bb: usize,
        _in_next: Operand,
        _in_prev: Operand,
        mut cur_bb: BlockId,
    ) -> Option<(BlockId, Operand, Operand)> {
        let items = self.topo_items(scope, entry_bb);

        // Item 0 is always `Plain(entry_bb)` and runs unconditionally inside `cur_bb`.
        // (For `scope == Some(h)`, `entry_bb`'s original Phis were already emitted
        // as real loop-carried Phis on the enclosing loop header block.)
        let mut cur_next = self.emit_block_body(entry_bb, cur_bb)?;
        let mut cur_prev = self.const_i32(entry_bb as u32);

        for &item in &items[1..] {
            let target_id = item.entry_bb() as u32;
            let check_bb = cur_bb;
            let body_bb = self.alloc_block();
            let join_bb = self.alloc_block();

            let cond_v = self.out.alloc_value(self.i1_ty);
            let target_const = self.const_i32(target_id);
            self.out.blocks[check_bb.0 as usize].insts.push(Inst {
                result: Some(cond_v),
                kind: InstKind::ICmp {
                    ty: self.i1_ty,
                    pred: ICmpPred::Eq,
                    lhs: cur_next.clone(),
                    rhs: target_const,
                },
            });
            self.merges
                .insert(check_bb, StructuredMerge::Selection { merge: join_bb });
            self.out.blocks[check_bb.0 as usize].term = Terminator::CondBr {
                cond: Operand::Value(cond_v),
                true_bb: body_bb,
                false_bb: join_bb,
            };

            match item {
                ScopeItem::Plain(b) => {
                    // Lower original Phis of `b` into Select chains on `cur_prev`.
                    let phis: Vec<(ValueId, TypeId, Vec<(Operand, BlockId)>)> = self.orig.blocks[b]
                        .insts
                        .iter()
                        .filter_map(|inst| match (inst.result, &inst.kind) {
                            (Some(res), InstKind::Phi { ty, incoming }) => {
                                Some((res, *ty, incoming.clone()))
                            }
                            _ => None,
                        })
                        .collect();
                    for (phi_res, phi_ty, incoming) in phis {
                        let sel = self.emit_select_chain(body_bb, &cur_prev, &incoming, phi_ty);
                        // Bind `phi_res` by assigning via a trivial Select/Copy
                        // or directly mapping `cur_val[phi_res]`!
                        match sel {
                            Operand::Value(sv) => {
                                // Redirect `phi_res` uses to `sv` directly (wait:
                                // if `phi_res` is in `live_out_block[b]`, `cur_val`
                                // maps `phi_res -> sv`, which is defined in `body_bb`!).
                                self.cur_val.insert(phi_res, sv);
                            }
                            Operand::Const(_) | Operand::Metadata => {
                                // Emit a trivial Select(true, c, c) to materialize `phi_res`.
                                let ctrue = Operand::Const(Constant::Int {
                                    ty: self.i1_ty,
                                    value: 1,
                                });
                                self.out.blocks[body_bb.0 as usize].insts.push(Inst {
                                    result: Some(phi_res),
                                    kind: InstKind::Select {
                                        ty: phi_ty,
                                        cond: ctrue,
                                        true_val: sel.clone(),
                                        false_val: sel,
                                    },
                                });
                                self.cur_val.insert(phi_res, phi_res);
                            }
                        }
                    }

                    if let Some(next_after_b) = self.emit_block_body(b, body_bb) {
                        self.out.blocks[body_bb.0 as usize].term = Terminator::Br(join_bb);

                        let new_next = self.out.alloc_value(self.i32_ty);
                        self.out.blocks[join_bb.0 as usize].insts.push(Inst {
                            result: Some(new_next),
                            kind: InstKind::Phi {
                                ty: self.i32_ty,
                                incoming: vec![
                                    (cur_next.clone(), check_bb),
                                    (next_after_b, body_bb),
                                ],
                            },
                        });
                        let new_prev = self.out.alloc_value(self.i32_ty);
                        let b_const = self.const_i32(b as u32);
                        self.out.blocks[join_bb.0 as usize].insts.push(Inst {
                            result: Some(new_prev),
                            kind: InstKind::Phi {
                                ty: self.i32_ty,
                                incoming: vec![
                                    (cur_prev.clone(), check_bb),
                                    (b_const, body_bb),
                                ],
                            },
                        });

                        let live_vs = self.live_out_block[b].clone();
                        for v in live_vs {
                            let v_ty = self.out.value_ty(v);
                            let v_in_body = self.cur_val.get(&v).copied().unwrap_or(v);
                            let v_join = self.out.alloc_value(v_ty);
                            self.out.blocks[join_bb.0 as usize].insts.push(Inst {
                                result: Some(v_join),
                                kind: InstKind::Phi {
                                    ty: v_ty,
                                    incoming: vec![
                                        (Operand::Const(Constant::Poison(v_ty)), check_bb),
                                        (Operand::Value(v_in_body), body_bb),
                                    ],
                                },
                            });
                            self.cur_val.insert(v, v_join);
                        }

                        cur_bb = join_bb;
                        cur_next = Operand::Value(new_next);
                        cur_prev = Operand::Value(new_prev);
                    } else {
                        // `body_bb` terminated with `Ret` or `Unreachable`;
                        // `join_bb` has only `check_bb` as predecessor, so
                        // `cur_next`, `cur_prev`, and all `cur_val` remain valid!
                        cur_bb = join_bb;
                    }
                }
                ScopeItem::ChildLoop(c) => {
                    let pre_bb = body_bb;
                    let hdr_bb = self.alloc_block();
                    let body_start_bb = self.alloc_block();
                    let latch_bb = self.alloc_block();
                    let exit_bb = self.alloc_block();

                    let cbody = self.loop_body[&c].clone();

                    // Collect original Phis of loop header `c`, split into outside
                    // (entry) vs inside (back-edge) incoming pairs.
                    let orig_phis: Vec<(
                        ValueId,
                        TypeId,
                        Vec<(Operand, BlockId)>,
                        Vec<(Operand, BlockId)>,
                    )> = self.orig.blocks[c]
                        .insts
                        .iter()
                        .filter_map(|inst| match (inst.result, &inst.kind) {
                            (Some(res), InstKind::Phi { ty, incoming }) => {
                                let (back, outside): (Vec<_>, Vec<_>) = incoming
                                    .iter()
                                    .cloned()
                                    .partition(|(_, p)| cbody.contains(&(p.0 as usize)));
                                Some((res, *ty, outside, back))
                            }
                            _ => None,
                        })
                        .collect();

                    // Compute initial values for loop header Phis inside `pre_bb`.
                    let mut init_vals: Vec<Operand> = Vec::with_capacity(orig_phis.len());
                    for &(_, phi_ty, ref outside, _) in &orig_phis {
                        let iv = self.emit_select_chain(pre_bb, &cur_prev, outside, phi_ty);
                        init_vals.push(iv);
                    }
                    self.out.blocks[pre_bb.0 as usize].term = Terminator::Br(hdr_bb);

                    // Emit loop-carried Phis in `hdr_bb` (back-edge patched below).
                    let hdr_next = self.out.alloc_value(self.i32_ty);
                    let hdr_prev = self.out.alloc_value(self.i32_ty);
                    self.out.blocks[hdr_bb.0 as usize].insts.push(Inst {
                        result: Some(hdr_next),
                        kind: InstKind::Phi {
                            ty: self.i32_ty,
                            incoming: vec![
                                (cur_next.clone(), pre_bb),
                                (Operand::Const(Constant::Poison(self.i32_ty)), latch_bb),
                            ],
                        },
                    });
                    self.out.blocks[hdr_bb.0 as usize].insts.push(Inst {
                        result: Some(hdr_prev),
                        kind: InstKind::Phi {
                            ty: self.i32_ty,
                            incoming: vec![
                                (cur_prev.clone(), pre_bb),
                                (Operand::Const(Constant::Poison(self.i32_ty)), latch_bb),
                            ],
                        },
                    });
                    for (&(phi_res, phi_ty, _, _), iv) in orig_phis.iter().zip(init_vals) {
                        self.out.blocks[hdr_bb.0 as usize].insts.push(Inst {
                            result: Some(phi_res),
                            kind: InstKind::Phi {
                                ty: phi_ty,
                                incoming: vec![
                                    (iv, pre_bb),
                                    (Operand::Const(Constant::Poison(phi_ty)), latch_bb),
                                ],
                            },
                        });
                        self.cur_val.insert(phi_res, phi_res);
                    }

                    self.merges.insert(
                        hdr_bb,
                        StructuredMerge::Loop {
                            merge: exit_bb,
                            continue_target: latch_bb,
                        },
                    );
                    self.out.blocks[hdr_bb.0 as usize].term = Terminator::Br(body_start_bb);

                    if let Some((loop_end_bb, end_next, end_prev)) = self.emit_scope(
                        Some(c),
                        c,
                        Operand::Value(hdr_next),
                        Operand::Value(hdr_prev),
                        body_start_bb,
                    ) {
                        // Compute back-edge values for loop header Phis in `loop_end_bb`.
                        let mut back_vals: Vec<Operand> = Vec::with_capacity(orig_phis.len());
                        for &(_, phi_ty, _, ref back) in &orig_phis {
                            let bv = self.emit_select_chain(loop_end_bb, &end_prev, back, phi_ty);
                            back_vals.push(bv);
                        }
                        // Patch `hdr_bb`'s Phis with real back-edge operands.
                        let hdr_insts = &mut self.out.blocks[hdr_bb.0 as usize].insts;
                        if let InstKind::Phi { incoming, .. } = &mut hdr_insts[0].kind {
                            incoming[1].0 = end_next.clone();
                        }
                        if let InstKind::Phi { incoming, .. } = &mut hdr_insts[1].kind {
                            incoming[1].0 = end_prev.clone();
                        }
                        for (idx, bv) in back_vals.into_iter().enumerate() {
                            if let InstKind::Phi { incoming, .. } = &mut hdr_insts[2 + idx].kind {
                                incoming[1].0 = bv;
                            }
                        }

                        // Branch back to `latch_bb` iff `end_next == c`, else exit to `exit_bb`.
                        let keep_v = self.out.alloc_value(self.i1_ty);
                        let c_const = self.const_i32(c as u32);
                        self.out.blocks[loop_end_bb.0 as usize].insts.push(Inst {
                            result: Some(keep_v),
                            kind: InstKind::ICmp {
                                ty: self.i1_ty,
                                pred: ICmpPred::Eq,
                                lhs: end_next.clone(),
                                rhs: c_const,
                            },
                        });
                        self.out.blocks[loop_end_bb.0 as usize].term = Terminator::CondBr {
                            cond: Operand::Value(keep_v),
                            true_bb: latch_bb,
                            false_bb: exit_bb,
                        };
                        self.out.blocks[latch_bb.0 as usize].term = Terminator::Br(hdr_bb);
                        self.out.blocks[exit_bb.0 as usize].term = Terminator::Br(join_bb);

                        let new_next = self.out.alloc_value(self.i32_ty);
                        self.out.blocks[join_bb.0 as usize].insts.push(Inst {
                            result: Some(new_next),
                            kind: InstKind::Phi {
                                ty: self.i32_ty,
                                incoming: vec![
                                    (cur_next.clone(), check_bb),
                                    (end_next, exit_bb),
                                ],
                            },
                        });
                        let new_prev = self.out.alloc_value(self.i32_ty);
                        self.out.blocks[join_bb.0 as usize].insts.push(Inst {
                            result: Some(new_prev),
                            kind: InstKind::Phi {
                                ty: self.i32_ty,
                                incoming: vec![
                                    (cur_prev.clone(), check_bb),
                                    (end_prev, exit_bb),
                                ],
                            },
                        });

                        let live_vs = self
                            .live_out_loop
                            .get(&c)
                            .cloned()
                            .unwrap_or_default();
                        for v in live_vs {
                            let v_ty = self.out.value_ty(v);
                            let v_in_loop = self.cur_val.get(&v).copied().unwrap_or(v);
                            let v_join = self.out.alloc_value(v_ty);
                            self.out.blocks[join_bb.0 as usize].insts.push(Inst {
                                result: Some(v_join),
                                kind: InstKind::Phi {
                                    ty: v_ty,
                                    incoming: vec![
                                        (Operand::Const(Constant::Poison(v_ty)), check_bb),
                                        (Operand::Value(v_in_loop), exit_bb),
                                    ],
                                },
                            });
                            self.cur_val.insert(v, v_join);
                        }

                        cur_bb = join_bb;
                        cur_next = Operand::Value(new_next);
                        cur_prev = Operand::Value(new_prev);
                    } else {
                        // Loop body terminated unconditionally without reaching latch/exit.
                        self.out.blocks[latch_bb.0 as usize].term = Terminator::Br(hdr_bb);
                        self.out.blocks[exit_bb.0 as usize].term = Terminator::Unreachable;
                        cur_bb = join_bb;
                    }
                }
            }
        }

        Some((cur_bb, cur_next, cur_prev))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llvm_psb::ir::{BinOp, FuncId, Param};

    fn make_empty_module() -> (PsbModule, TypeId, TypeId) {
        let mut module = PsbModule {
            triple: "spir64-unknown-unknown".to_string(),
            datalayout: String::new(),
            types: Vec::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            function_constants: Vec::new(),
        };
        let i32_ty = module.get_or_intern_type(LlvmType::Integer(32));
        let i1_ty = module.get_or_intern_type(LlvmType::Integer(1));
        (module, i32_ty, i1_ty)
    }

    #[test]
    fn clone_region_repairs_escaped_phi_and_non_phi_dominance() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i1_ty, i32_ty],
            vararg: false,
        });
        // CFG before cloning `region = {bb4 (pre_latch), bb5 (tramp)}`:
        //   bb0 (entry) -> bb1 (loop_hdr)
        //   bb1 (loop_hdr): %acc = phi [(%init, bb0), (%p, bb6)], condbr %c, bb2, bb3
        //   bb2 (fast): %v_a = add %acc, 1 -> bb4
        //   bb3 (slow): %v_b = add %acc, 2 -> bb4
        //   bb4 (pre_latch): %p = phi [(%v_a, bb2), (%v_b, bb3)]; %d = add %p, 10 -> bb5
        //   bb5 (tramp): br bb6
        //   bb6 (continue_bb): %u = add %d, 1; condbr %c, bb1, bb7
        //   bb7 (exit): ret %u
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "clone_region_ssa_test".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![
                Param {
                    value: ValueId(0),
                    ty: i1_ty,
                    attrs: Default::default(),
                },
                Param {
                    value: ValueId(1),
                    ty: i32_ty,
                    attrs: Default::default(),
                },
            ],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i1_ty, i32_ty],
            blocks: Vec::new(),
        };
        let cond = ValueId(0);
        let init = ValueId(1);
        let acc = func.alloc_value(i32_ty);
        let v_a = func.alloc_value(i32_ty);
        let v_b = func.alloc_value(i32_ty);
        let p_val = func.alloc_value(i32_ty);
        let d_val = func.alloc_value(i32_ty);
        let u_val = func.alloc_value(i32_ty);

        let c1 = Operand::Const(Constant::Int {
            ty: i32_ty,
            value: 1,
        });
        let c2 = Operand::Const(Constant::Int {
            ty: i32_ty,
            value: 2,
        });
        let c10 = Operand::Const(Constant::Int {
            ty: i32_ty,
            value: 10,
        });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(1),
                insts: vec![Inst {
                    result: Some(acc),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(init), BlockId(0)),
                            (Operand::Value(p_val), BlockId(6)),
                        ],
                    },
                }],
                term: Terminator::CondBr {
                    cond: Operand::Value(cond),
                    true_bb: BlockId(2),
                    false_bb: BlockId(3),
                },
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![Inst {
                    result: Some(v_a),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: c1.clone(),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(4)),
            },
            BasicBlock {
                id: BlockId(3),
                insts: vec![Inst {
                    result: Some(v_b),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: c2,
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(4)),
            },
            BasicBlock {
                id: BlockId(4),
                insts: vec![
                    Inst {
                        result: Some(p_val),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (Operand::Value(v_a), BlockId(2)),
                                (Operand::Value(v_b), BlockId(3)),
                            ],
                        },
                    },
                    Inst {
                        result: Some(d_val),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(p_val),
                            rhs: c10,
                            flags: 0,
                        },
                    },
                ],
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(5),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(6)),
            },
            BasicBlock {
                id: BlockId(6),
                insts: vec![Inst {
                    result: Some(u_val),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(d_val),
                        rhs: c1,
                        flags: 0,
                    },
                }],
                term: Terminator::CondBr {
                    cond: Operand::Value(cond),
                    true_bb: BlockId(1),
                    false_bb: BlockId(7),
                },
            },
            BasicBlock {
                id: BlockId(7),
                insts: Vec::new(),
                term: Terminator::Ret(Some(Operand::Value(u_val))),
            },
        ];

        verify_function(&func).expect("initial CFG must be valid SSA");

        // Clone `region = {bb4, bb5}` for incoming edge `(bb3 -> bb4)`.
        let region = BTreeSet::from([4usize, 5usize]);
        clone_region(&mut func, &region, &[(3usize, 4usize)]);

        verify_function(&func)
            .expect("post-clone CFG must preserve SSA dominance for both Phi and non-Phi uses");

        // Verify `bb6` received repair Phis merging both original (`bb5`) and
        // cloned (`bb9`) paths, and `bb1`'s loop Phi was updated to use the
        // repair Phi rather than the non-dominating `%p` in `bb4`.
        let bb6_phis: Vec<ValueId> = func.blocks[6]
            .insts
            .iter()
            .filter_map(|inst| match (inst.result, &inst.kind) {
                (Some(res), InstKind::Phi { incoming, .. }) => {
                    assert_eq!(incoming.len(), 2, "repair Phi in bb6 must merge both paths");
                    assert_ne!(
                        incoming[0].0, incoming[1].0,
                        "repair Phi must merge original and cloned values"
                    );
                    Some(res)
                }
                _ => None,
            })
            .collect();
        assert_eq!(bb6_phis.len(), 2, "expected repair Phis for %p and %d in bb6");

        let InstKind::Phi { incoming, .. } = &func.blocks[1].insts[0].kind else {
            panic!("expected loop Phi in bb1");
        };
        let back_op = incoming
            .iter()
            .find(|(_, pred)| *pred == BlockId(6))
            .map(|(op, _)| op)
            .expect("expected backedge from bb6");
        assert!(
            matches!(back_op, Operand::Value(v) if bb6_phis.contains(v)),
            "bb1 loop Phi must consume bb6's repair Phi, got {back_op:?}"
        );
    }

    #[test]
    fn native_structurize_multi_backedge_loop_with_breaks_preserves_ssa() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i32_ty],
            vararg: false,
        });
        // Mirrors the exact loop-latch cloning pattern from Cycles'
        // `cycles_metal_integrator_intersect_volume_stack`:
        //   bb0 -> bb1 (loop header with two distinct back-edges: bb2 and bb4)
        //   bb1: %acc = phi [(%init, bb0), (%x_fast, bb2), (%x_slow, bb4)]
        //        %c1 = icmp eq %acc, 0; condbr %c1, bb3, bb2
        //   bb2: %x_fast = add %acc, 1 -> bb1 (back-edge 1)
        //   bb3: %c2 = icmp sgt %acc, 10; condbr %c2, bb4, bb5 (break 1)
        //   bb4: %x_slow = add %acc, 2; %c3 = icmp eq %x_slow, 5; condbr %c3, bb5, bb1 (break 2 / back-edge 2)
        //   bb5: ret %acc
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "intersect_volume_stack_pattern".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![Param {
                value: ValueId(0),
                ty: i32_ty,
                attrs: Default::default(),
            }],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i32_ty],
            blocks: Vec::new(),
        };
        let init = ValueId(0);
        let acc = func.alloc_value(i32_ty);
        let c1 = func.alloc_value(i1_ty);
        let x_fast = func.alloc_value(i32_ty);
        let c2 = func.alloc_value(i1_ty);
        let x_slow = func.alloc_value(i32_ty);
        let c3 = func.alloc_value(i1_ty);

        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(1),
                insts: vec![
                    Inst {
                        result: Some(acc),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (Operand::Value(init), BlockId(0)),
                                (Operand::Value(x_fast), BlockId(2)),
                                (Operand::Value(x_slow), BlockId(4)),
                            ],
                        },
                    },
                    Inst {
                        result: Some(c1),
                        kind: InstKind::ICmp {
                            ty: i1_ty,
                            pred: ICmpPred::Eq,
                            lhs: Operand::Value(acc),
                            rhs: k(0),
                        },
                    },
                ],
                term: Terminator::CondBr {
                    cond: Operand::Value(c1),
                    true_bb: BlockId(3),
                    false_bb: BlockId(2),
                },
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![Inst {
                    result: Some(x_fast),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(1),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(3),
                insts: vec![Inst {
                    result: Some(c2),
                    kind: InstKind::ICmp {
                        ty: i1_ty,
                        pred: ICmpPred::Sgt,
                        lhs: Operand::Value(acc),
                        rhs: k(10),
                    },
                }],
                term: Terminator::CondBr {
                    cond: Operand::Value(c2),
                    true_bb: BlockId(4),
                    false_bb: BlockId(5),
                },
            },
            BasicBlock {
                id: BlockId(4),
                insts: vec![
                    Inst {
                        result: Some(x_slow),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(acc),
                            rhs: k(2),
                            flags: 0,
                        },
                    },
                    Inst {
                        result: Some(c3),
                        kind: InstKind::ICmp {
                            ty: i1_ty,
                            pred: ICmpPred::Eq,
                            lhs: Operand::Value(x_slow),
                            rhs: k(5),
                        },
                    },
                ],
                term: Terminator::CondBr {
                    cond: Operand::Value(c3),
                    true_bb: BlockId(5),
                    false_bb: BlockId(1),
                },
            },
            BasicBlock {
                id: BlockId(5),
                insts: Vec::new(),
                term: Terminator::Ret(Some(Operand::Value(acc))),
            },
        ];

        verify_function(&func).expect("initial loop CFG must be valid SSA");
        let cfg = try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("native structurizer must succeed with valid SSA");
        assert!(!cfg.order.is_empty());
        verify_function(&func).expect("structurized function must pass SSA verification");
    }

    #[test]
    fn route_multi_exit_loop_repairs_downstream_phi_operand() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i32_ty],
            vararg: false,
        });
        // Multi-exit loop where `%x` defined inside `bb2` is used in a `Phi` in
        // `bb5` (downstream of exit `bb4`, not in `bb4` itself!):
        //   bb0 -> bb1 (header)
        //   bb1: %i = phi [(%init, bb0), (%next, bb2)]; %c1 = icmp eq %i, 0; condbr %c1, bb3, bb2
        //   bb2: %x = add %i, 7; %next = add %i, 1; %c2 = icmp eq %x, 9; condbr %c2, bb4, bb1
        //   bb3 (exit A): br bb5
        //   bb4 (exit B, dominated by bb2 before demux): br bb5
        //   bb5 (join): %res = phi [(0, bb3), (%x, bb4)]; ret %res
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "multi_exit_downstream_phi".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![Param {
                value: ValueId(0),
                ty: i32_ty,
                attrs: Default::default(),
            }],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i32_ty],
            blocks: Vec::new(),
        };
        let init = ValueId(0);
        let i_val = func.alloc_value(i32_ty);
        let c1 = func.alloc_value(i1_ty);
        let x_val = func.alloc_value(i32_ty);
        let next_val = func.alloc_value(i32_ty);
        let c2 = func.alloc_value(i1_ty);
        let res_val = func.alloc_value(i32_ty);

        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(1),
                insts: vec![
                    Inst {
                        result: Some(i_val),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (Operand::Value(init), BlockId(0)),
                                (Operand::Value(next_val), BlockId(2)),
                            ],
                        },
                    },
                    Inst {
                        result: Some(c1),
                        kind: InstKind::ICmp {
                            ty: i1_ty,
                            pred: ICmpPred::Eq,
                            lhs: Operand::Value(i_val),
                            rhs: k(0),
                        },
                    },
                ],
                term: Terminator::CondBr {
                    cond: Operand::Value(c1),
                    true_bb: BlockId(3),
                    false_bb: BlockId(2),
                },
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![
                    Inst {
                        result: Some(x_val),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(i_val),
                            rhs: k(7),
                            flags: 0,
                        },
                    },
                    Inst {
                        result: Some(next_val),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(i_val),
                            rhs: k(1),
                            flags: 0,
                        },
                    },
                    Inst {
                        result: Some(c2),
                        kind: InstKind::ICmp {
                            ty: i1_ty,
                            pred: ICmpPred::Eq,
                            lhs: Operand::Value(x_val),
                            rhs: k(9),
                        },
                    },
                ],
                term: Terminator::CondBr {
                    cond: Operand::Value(c2),
                    true_bb: BlockId(4),
                    false_bb: BlockId(1),
                },
            },
            BasicBlock {
                id: BlockId(3),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(4),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(5),
                insts: vec![Inst {
                    result: Some(res_val),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![(k(0), BlockId(3)), (Operand::Value(x_val), BlockId(4))],
                    },
                }],
                term: Terminator::Ret(Some(Operand::Value(res_val))),
            },
        ];

        verify_function(&func).expect("initial multi-exit loop must be valid SSA");
        try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("native structurizer must repair downstream Phi operands after loop demux");
        verify_function(&func).expect("post-structurization function must pass SSA verification");
    }

    #[test]
    fn native_structurize_switch_in_loop_with_early_exit_preserves_opswitch() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i32_ty],
            vararg: false,
        });
        // Models Cycles `svm_eval_nodes` / `volume_shadow_ray_marching`:
        //   while (1) {
        //     switch (acc) {
        //       case 0: return acc;           // direct loop exit (bypasses post-switch!)
        //       case 1: acc += 1; break;      // breaks to intra-loop post-switch / pre_latch
        //       case 2: acc += 2; break;
        //       default: acc += 3; break;
        //     }
        //     acc += 10;                      // post-switch continuation inside loop
        //   }
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "svm_eval_nodes_pattern".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![Param {
                value: ValueId(0),
                ty: i32_ty,
                attrs: Default::default(),
            }],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i32_ty],
            blocks: Vec::new(),
        };
        let init = ValueId(0);
        let acc = func.alloc_value(i32_ty);
        let a1 = func.alloc_value(i32_ty);
        let a2 = func.alloc_value(i32_ty);
        let a3 = func.alloc_value(i32_ty);
        let post_phi = func.alloc_value(i32_ty);
        let next_acc = func.alloc_value(i32_ty);
        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(1),
                insts: vec![Inst {
                    result: Some(acc),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(init), BlockId(0)),
                            (Operand::Value(next_acc), BlockId(5)),
                        ],
                    },
                }],
                term: Terminator::Switch {
                    cond: Operand::Value(acc),
                    default_bb: BlockId(4),
                    cases: vec![(0, BlockId(6)), (1, BlockId(2)), (2, BlockId(3))],
                },
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![Inst {
                    result: Some(a1),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(1),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(3),
                insts: vec![Inst {
                    result: Some(a2),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(2),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(4),
                insts: vec![Inst {
                    result: Some(a3),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(3),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(5),
                insts: vec![
                    Inst {
                        result: Some(post_phi),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (Operand::Value(a1), BlockId(2)),
                                (Operand::Value(a2), BlockId(3)),
                                (Operand::Value(a3), BlockId(4)),
                            ],
                        },
                    },
                    Inst {
                        result: Some(next_acc),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(post_phi),
                            rhs: k(10),
                            flags: 0,
                        },
                    },
                ],
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(6),
                insts: Vec::new(),
                term: Terminator::Ret(Some(Operand::Value(acc))),
            },
        ];

        verify_function(&func).expect("initial switch-in-loop CFG must be valid SSA");
        let cfg = try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("switch-in-loop with early loop exit must structurize natively");
        verify_function(&func).expect("structurized switch-in-loop must pass SSA verification");
        assert!(
            func.blocks
                .iter()
                .any(|bb| matches!(bb.term, Terminator::Switch { .. })),
            "native structurization must preserve OpSwitch"
        );
        assert!(
            cfg.merges
                .values()
                .any(|m| matches!(m, StructuredMerge::Loop { .. })),
            "native structurization must preserve enclosing loop"
        );
    }

    #[test]
    fn native_structurize_switch_with_shared_intermediate_tail_factors_without_cloning() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i32_ty],
            vararg: false,
        });
        // Models Cycles `svm_node_tex_gabor` / `kernel_image_interp` / `nanovdb`:
        //   switch (x) {
        //     case 1: v = x + 1; goto shared_mid;
        //     case 2: v = x + 2; goto shared_mid;
        //     case 3: return x + 30;
        //     default: return x + 40;
        //   }
        //   shared_mid: return v * 2;
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "switch_shared_intermediate_tail".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![Param {
                value: ValueId(0),
                ty: i32_ty,
                attrs: Default::default(),
            }],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i32_ty],
            blocks: Vec::new(),
        };
        let x = ValueId(0);
        let v1 = func.alloc_value(i32_ty);
        let v2 = func.alloc_value(i32_ty);
        let v3 = func.alloc_value(i32_ty);
        let v4 = func.alloc_value(i32_ty);
        let mid_phi = func.alloc_value(i32_ty);
        let mid_out = func.alloc_value(i32_ty);
        let ret_phi = func.alloc_value(i32_ty);
        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::Switch {
                    cond: Operand::Value(x),
                    default_bb: BlockId(4),
                    cases: vec![(1, BlockId(1)), (2, BlockId(2)), (3, BlockId(3))],
                },
            },
            BasicBlock {
                id: BlockId(1),
                insts: vec![Inst {
                    result: Some(v1),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(x),
                        rhs: k(1),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![Inst {
                    result: Some(v2),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(x),
                        rhs: k(2),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(3),
                insts: vec![Inst {
                    result: Some(v3),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(x),
                        rhs: k(30),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(6)),
            },
            BasicBlock {
                id: BlockId(4),
                insts: vec![Inst {
                    result: Some(v4),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(x),
                        rhs: k(40),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(6)),
            },
            BasicBlock {
                id: BlockId(5),
                insts: vec![
                    Inst {
                        result: Some(mid_phi),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (Operand::Value(v1), BlockId(1)),
                                (Operand::Value(v2), BlockId(2)),
                            ],
                        },
                    },
                    Inst {
                        result: Some(mid_out),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(mid_phi),
                            rhs: Operand::Value(mid_phi),
                            flags: 0,
                        },
                    },
                ],
                term: Terminator::Br(BlockId(6)),
            },
            BasicBlock {
                id: BlockId(6),
                insts: vec![Inst {
                    result: Some(ret_phi),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(v3), BlockId(3)),
                            (Operand::Value(v4), BlockId(4)),
                            (Operand::Value(mid_out), BlockId(5)),
                        ],
                    },
                }],
                term: Terminator::Ret(Some(Operand::Value(ret_phi))),
            },
        ];

        verify_function(&func).expect("initial shared-tail switch must be valid SSA");
        try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("switch with shared intermediate tail must structurize natively");
        verify_function(&func).expect("structurized switch must pass SSA verification");
        assert!(
            func.blocks
                .iter()
                .any(|bb| matches!(bb.term, Terminator::Switch { .. })),
            "native structurization must preserve OpSwitch"
        );
    }

    #[test]
    fn native_structurize_switch_default_fallthrough_factors_cleanly() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i32_ty],
            vararg: false,
        });
        // Models Cycles `svm_node_normal_map`:
        //   switch (x) {
        //     case 1: v = x + 1; /* fallthrough into default! */
        //     default: return phi(v, x) + 10;
        //     case 2: return x + 20;
        //   }
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "switch_default_fallthrough".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![Param {
                value: ValueId(0),
                ty: i32_ty,
                attrs: Default::default(),
            }],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i32_ty],
            blocks: Vec::new(),
        };
        let x = ValueId(0);
        let v1 = func.alloc_value(i32_ty);
        let def_phi = func.alloc_value(i32_ty);
        let def_out = func.alloc_value(i32_ty);
        let v2 = func.alloc_value(i32_ty);
        let ret_phi = func.alloc_value(i32_ty);
        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::Switch {
                    cond: Operand::Value(x),
                    default_bb: BlockId(2),
                    cases: vec![(1, BlockId(1)), (2, BlockId(3))],
                },
            },
            BasicBlock {
                id: BlockId(1),
                insts: vec![Inst {
                    result: Some(v1),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(x),
                        rhs: k(1),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(2)),
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![
                    Inst {
                        result: Some(def_phi),
                        kind: InstKind::Phi {
                            ty: i32_ty,
                            incoming: vec![
                                (Operand::Value(x), BlockId(0)),
                                (Operand::Value(v1), BlockId(1)),
                            ],
                        },
                    },
                    Inst {
                        result: Some(def_out),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(def_phi),
                            rhs: k(10),
                            flags: 0,
                        },
                    },
                ],
                term: Terminator::Br(BlockId(4)),
            },
            BasicBlock {
                id: BlockId(3),
                insts: vec![Inst {
                    result: Some(v2),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(x),
                        rhs: k(20),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(4)),
            },
            BasicBlock {
                id: BlockId(4),
                insts: vec![Inst {
                    result: Some(ret_phi),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(def_out), BlockId(2)),
                            (Operand::Value(v2), BlockId(3)),
                        ],
                    },
                }],
                term: Terminator::Ret(Some(Operand::Value(ret_phi))),
            },
        ];

        verify_function(&func).expect("initial default-fallthrough switch must be valid SSA");
        try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("switch with fallthrough into default must structurize natively");
        verify_function(&func).expect("structurized default-fallthrough must pass SSA verification");
        assert!(
            func.blocks
                .iter()
                .any(|bb| matches!(bb.term, Terminator::Switch { .. })),
            "native structurization must preserve OpSwitch"
        );
    }

    #[test]
    fn native_structurize_switch_in_multi_exit_loop_converges_without_oscillation() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i32_ty],
            vararg: false,
        });
        // Switch inside a loop where two cases break to two distinct external
        // loop exits (`bb5` and `bb6`) while other cases continue the loop.
        // Verifies multi-exit demux + switch-exit trampoline absorption
        // converges without `sw_merge_val` / `loop_exit` ping-pong.
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "switch_in_multi_exit_loop".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![Param {
                value: ValueId(0),
                ty: i32_ty,
                attrs: Default::default(),
            }],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i32_ty],
            blocks: Vec::new(),
        };
        let init = ValueId(0);
        let acc = func.alloc_value(i32_ty);
        let a1 = func.alloc_value(i32_ty);
        let a2 = func.alloc_value(i32_ty);
        let e1 = func.alloc_value(i32_ty);
        let e2 = func.alloc_value(i32_ty);
        let next_phi = func.alloc_value(i32_ty);
        let ret_phi = func.alloc_value(i32_ty);
        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(1),
                insts: vec![Inst {
                    result: Some(acc),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(init), BlockId(0)),
                            (Operand::Value(next_phi), BlockId(4)),
                        ],
                    },
                }],
                term: Terminator::Switch {
                    cond: Operand::Value(acc),
                    default_bb: BlockId(3),
                    cases: vec![(0, BlockId(5)), (1, BlockId(6)), (2, BlockId(2))],
                },
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![Inst {
                    result: Some(a1),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(1),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(4)),
            },
            BasicBlock {
                id: BlockId(3),
                insts: vec![Inst {
                    result: Some(a2),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(2),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(4)),
            },
            BasicBlock {
                id: BlockId(4),
                insts: vec![Inst {
                    result: Some(next_phi),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(a1), BlockId(2)),
                            (Operand::Value(a2), BlockId(3)),
                        ],
                    },
                }],
                term: Terminator::Br(BlockId(1)),
            },
            BasicBlock {
                id: BlockId(5),
                insts: vec![Inst {
                    result: Some(e1),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(100),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(7)),
            },
            BasicBlock {
                id: BlockId(6),
                insts: vec![Inst {
                    result: Some(e2),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(acc),
                        rhs: k(200),
                        flags: 0,
                    },
                }],
                term: Terminator::Br(BlockId(7)),
            },
            BasicBlock {
                id: BlockId(7),
                insts: vec![Inst {
                    result: Some(ret_phi),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(e1), BlockId(5)),
                            (Operand::Value(e2), BlockId(6)),
                        ],
                    },
                }],
                term: Terminator::Ret(Some(Operand::Value(ret_phi))),
            },
        ];

        verify_function(&func).expect("initial multi-exit switch loop must be valid SSA");
        try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("switch in multi-exit loop must converge natively");
        verify_function(&func).expect("structurized multi-exit switch loop must pass SSA verification");
        assert!(
            func.blocks
                .iter()
                .any(|bb| matches!(bb.term, Terminator::Switch { .. })),
            "native structurization must preserve OpSwitch"
        );
    }

    #[test]
    fn native_structurize_short_circuit_and_large_shared_tail_avoid_blowup() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i32_ty],
            vararg: false,
        });
        // Models Cycles short-circuit guards + large shared tail (>= 16 blocks):
        //   bb0: if (x == 0) goto tail else goto bb1
        //   bb1: if (x == 1) goto tail else goto bb2
        //   bb2: if (x == 2) goto tail else goto bb3
        //   bb3: if (x == 3) goto fast_ret else goto tail
        //   tail (bb4..bb21): 18-block shared chain ending at ret
        //   fast_ret (bb22): ret x
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "short_circuit_large_shared_tail".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![Param {
                value: ValueId(0),
                ty: i32_ty,
                attrs: Default::default(),
            }],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i32_ty],
            blocks: Vec::new(),
        };
        let x = ValueId(0);
        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });
        let tail_start = BlockId(4);
        let tail_len = 18u32;
        let fast_ret = BlockId(4 + tail_len);

        for i in 0..4u32 {
            let cmp = func.alloc_value(i1_ty);
            let term = if i < 3 {
                Terminator::CondBr {
                    cond: Operand::Value(cmp),
                    true_bb: tail_start,
                    false_bb: BlockId(i + 1),
                }
            } else {
                Terminator::CondBr {
                    cond: Operand::Value(cmp),
                    true_bb: fast_ret,
                    false_bb: tail_start,
                }
            };
            func.blocks.push(BasicBlock {
                id: BlockId(i),
                insts: vec![Inst {
                    result: Some(cmp),
                    kind: InstKind::ICmp {
                        ty: i1_ty,
                        pred: ICmpPred::Eq,
                        lhs: Operand::Value(x),
                        rhs: k(u128::from(i)),
                    },
                }],
                term,
            });
        }

        let mut cur_val = x;
        for step in 0..tail_len {
            let bb_id = BlockId(4 + step);
            let next_val = func.alloc_value(i32_ty);
            let term = if step + 1 < tail_len {
                Terminator::Br(BlockId(4 + step + 1))
            } else {
                Terminator::Ret(Some(Operand::Value(next_val)))
            };
            func.blocks.push(BasicBlock {
                id: bb_id,
                insts: vec![Inst {
                    result: Some(next_val),
                    kind: InstKind::BinOp {
                        op: BinOp::Add,
                        ty: i32_ty,
                        lhs: Operand::Value(cur_val),
                        rhs: k(1),
                        flags: 0,
                    },
                }],
                term,
            });
            cur_val = next_val;
        }
        func.blocks.push(BasicBlock {
            id: fast_ret,
            insts: Vec::new(),
            term: Terminator::Ret(Some(Operand::Value(x))),
        });

        let orig_blocks = func.blocks.len();
        verify_function(&func).expect("initial short-circuit CFG must be valid SSA");
        single_exit(&mut func);
        try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("short-circuit guards + large shared tail must structurize natively");
        verify_function(&func).expect("structurized short-circuit CFG must pass SSA verification");
        assert!(
            func.blocks.len() <= orig_blocks * 2,
            "expected bounded block count without exponential cloning ({} -> {})",
            orig_blocks,
            func.blocks.len()
        );
    }

    #[test]
    fn isolate_shared_selection_with_sibling_loop_preserves_reducibility() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i1_ty, i1_ty, i32_ty],
            vararg: false,
        });
        // Selection `bb0` branches to `bb1` (inner selection) or `bb3` (shared
        // sibling loop header). `bb1` escapes into `bb3` on one arm and jumps
        // to `bb6` (shared merge) on the other:
        //   bb0: condbr %c0, bb1, bb3
        //   bb1: condbr %c1, bb3, bb6
        //   bb3 (loop hdr): %i = phi [(%n, bb0), (%n, bb1), (%next, bb4)]; br bb4
        //   bb4 (loop body/latch): %next = add %i, 1; %done = icmp eq %next, 10; condbr %done, bb5, bb3
        //   bb5: br bb6
        //   bb6: %res = phi [(0, bb1), (%next, bb5)]; ret %res
        // Cloning the shared path starting at `bb3` must clone the ENTIRE
        // sibling loop `{bb3, bb4, bb5}` (never excluding its latch `bb4`,
        // which would slice the loop in half and create an irreducible cycle).
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "sibling_loop_clone_test".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![
                Param { value: ValueId(0), ty: i1_ty, attrs: Default::default() },
                Param { value: ValueId(1), ty: i1_ty, attrs: Default::default() },
                Param { value: ValueId(2), ty: i32_ty, attrs: Default::default() },
            ],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i1_ty, i1_ty, i32_ty],
            blocks: Vec::new(),
        };
        let c0 = ValueId(0);
        let c1 = ValueId(1);
        let n = ValueId(2);
        let i_val = func.alloc_value(i32_ty);
        let next_val = func.alloc_value(i32_ty);
        let done = func.alloc_value(i1_ty);
        let res = func.alloc_value(i32_ty);
        let k = |v: u128| Operand::Const(Constant::Int { ty: i32_ty, value: v });

        func.blocks = vec![
            BasicBlock {
                id: BlockId(0),
                insts: Vec::new(),
                term: Terminator::CondBr {
                    cond: Operand::Value(c0),
                    true_bb: BlockId(1),
                    false_bb: BlockId(2),
                },
            },
            BasicBlock {
                id: BlockId(1),
                insts: Vec::new(),
                term: Terminator::CondBr {
                    cond: Operand::Value(c1),
                    true_bb: BlockId(2),
                    false_bb: BlockId(5),
                },
            },
            BasicBlock {
                id: BlockId(2),
                insts: vec![Inst {
                    result: Some(i_val),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (Operand::Value(n), BlockId(0)),
                            (Operand::Value(n), BlockId(1)),
                            (Operand::Value(next_val), BlockId(3)),
                        ],
                    },
                }],
                term: Terminator::Br(BlockId(3)),
            },
            BasicBlock {
                id: BlockId(3),
                insts: vec![
                    Inst {
                        result: Some(next_val),
                        kind: InstKind::BinOp {
                            op: BinOp::Add,
                            ty: i32_ty,
                            lhs: Operand::Value(i_val),
                            rhs: k(1),
                            flags: 0,
                        },
                    },
                    Inst {
                        result: Some(done),
                        kind: InstKind::ICmp {
                            ty: i1_ty,
                            pred: ICmpPred::Eq,
                            lhs: Operand::Value(next_val),
                            rhs: k(10),
                        },
                    },
                ],
                term: Terminator::CondBr {
                    cond: Operand::Value(done),
                    true_bb: BlockId(4),
                    false_bb: BlockId(2),
                },
            },
            BasicBlock {
                id: BlockId(4),
                insts: Vec::new(),
                term: Terminator::Br(BlockId(5)),
            },
            BasicBlock {
                id: BlockId(5),
                insts: vec![Inst {
                    result: Some(res),
                    kind: InstKind::Phi {
                        ty: i32_ty,
                        incoming: vec![
                            (k(0), BlockId(1)),
                            (Operand::Value(next_val), BlockId(4)),
                        ],
                    },
                }],
                term: Terminator::Ret(Some(Operand::Value(res))),
            },
        ];

        verify_function(&func).expect("initial sibling-loop CFG must be valid SSA");
        try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("sibling loop inside shared selection path must structurize natively");
        verify_function(&func).expect("structurized sibling-loop CFG must remain reducible & valid SSA");
    }

    #[test]
    fn loop_region_does_not_absorb_multi_entry_exit_subgraph() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: i32_ty,
            params: vec![i1_ty, i1_ty, i32_ty],
            vararg: false,
        });
        // Multi-exit loop `bb1` with exits `bb2` (dominated by `bb1`), `bb3`
        // (dominated by `bb1`), and `bb5`:
        //   bb0 -> bb1 (header)
        //   bb1: switch %x -> default bb2, 0 -> bb3, 1 -> bb4 (latch -> bb1)
        //   bb2 (exit 1): condbr %c0, bb3, bb5
        //   bb3 (exit 2): br bb5
        //   bb4 (latch): br bb1
        //   bb5: ret %x
        // `bb3` is dominated by `bb1` and reaches exit `bb5`, BUT `bb3` ALSO
        // has predecessor `bb2` (outside `body`)! Absorbing `bb3` into `body`
        // without `bb2` would violate the single-entry loop invariant and make
        // `route_multi_exit_loop` create a two-entry irreducible cycle
        // `demux -> bb2 -> bb3 -> demux`.
        let mut func = PsbFunction {
            id: FuncId(0),
            name: "multi_entry_exit_absorption_test".to_string(),
            fn_ty,
            ret_ty: i32_ty,
            params: vec![
                Param { value: ValueId(0), ty: i1_ty, attrs: Default::default() },
                Param { value: ValueId(1), ty: i1_ty, attrs: Default::default() },
                Param { value: ValueId(2), ty: i32_ty, attrs: Default::default() },
            ],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![i1_ty, i1_ty, i32_ty],
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insts: Vec::new(),
                    term: Terminator::Br(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(1),
                    insts: Vec::new(),
                    term: Terminator::Switch {
                        cond: Operand::Value(ValueId(2)),
                        default_bb: BlockId(2),
                        cases: vec![(0, BlockId(3)), (1, BlockId(4))],
                    },
                },
                BasicBlock {
                    id: BlockId(2),
                    insts: Vec::new(),
                    term: Terminator::CondBr {
                        cond: Operand::Value(ValueId(0)),
                        true_bb: BlockId(3),
                        false_bb: BlockId(5),
                    },
                },
                BasicBlock {
                    id: BlockId(3),
                    insts: Vec::new(),
                    term: Terminator::Br(BlockId(5)),
                },
                BasicBlock {
                    id: BlockId(4),
                    insts: Vec::new(),
                    term: Terminator::Br(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(5),
                    insts: Vec::new(),
                    term: Terminator::Ret(Some(Operand::Value(ValueId(2)))),
                },
            ],
        };

        verify_function(&func).expect("initial multi-exit CFG must be valid");
        let cfg = CfgInfo::build(&func);
        let (body, exits) = loop_region_and_exits(&func, &cfg, 1, &[4]);
        assert!(
            !body.contains(&3),
            "bb3 has external predecessor bb2 and must not be absorbed into loop body"
        );
        assert!(exits.contains(&2) && exits.contains(&3));
        try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("multi-exit loop must structurize natively without creating irreducible cycle");
        verify_function(&func).expect("post-structurization CFG must remain reducible");
    }

    #[test]
    fn normalize_loop_headers_splits_header_with_mid_block_split_intrinsic() {
        let (mut module, i32_ty, i1_ty) = make_empty_module();
        let void_ty = module.get_or_intern_type(LlvmType::Void);
        let ptr_ty = module.get_or_intern_type(LlvmType::Pointer { addrspace: 0 });
        let i64_ty = module.get_or_intern_type(LlvmType::Integer(64));
        let memcpy_fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: void_ty,
            params: vec![ptr_ty, ptr_ty, i64_ty, i1_ty],
            vararg: false,
        });
        let memcpy_fid = FuncId(0);
        module.functions.push(PsbFunction {
            id: memcpy_fid,
            name: "llvm.memcpy.p0.p0.i64".to_string(),
            fn_ty: memcpy_fn_ty,
            ret_ty: void_ty,
            params: Vec::new(),
            is_declaration: true,
            is_kernel: false,
            is_noinline: false,
            values: Vec::new(),
            blocks: Vec::new(),
        });

        let fn_ty = module.get_or_intern_type(LlvmType::Function {
            ret: void_ty,
            params: vec![ptr_ty, ptr_ty, i1_ty],
            vararg: false,
        });
        let mut func = PsbFunction {
            id: FuncId(1),
            name: "loop_header_memcpy_test".to_string(),
            fn_ty,
            ret_ty: void_ty,
            params: vec![
                Param { value: ValueId(0), ty: ptr_ty, attrs: Default::default() },
                Param { value: ValueId(1), ty: ptr_ty, attrs: Default::default() },
                Param { value: ValueId(2), ty: i1_ty, attrs: Default::default() },
            ],
            is_declaration: false,
            is_kernel: false,
            is_noinline: false,
            values: vec![ptr_ty, ptr_ty, i1_ty],
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insts: Vec::new(),
                    term: Terminator::Br(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(1),
                    insts: vec![Inst {
                        result: None,
                        kind: InstKind::Call {
                            callee: super::super::ir::Callee::Direct(memcpy_fid),
                            fn_ty: memcpy_fn_ty,
                            args: vec![
                                Operand::Value(ValueId(0)),
                                Operand::Value(ValueId(1)),
                                Operand::Const(Constant::Int { ty: i64_ty, value: 64 }),
                                Operand::Const(Constant::Int { ty: i1_ty, value: 0 }),
                            ],
                            arg_aligns: [0, 0],
                            ret_ty: void_ty,
                            is_tail: false,
                        },
                    }],
                    term: Terminator::CondBr {
                        cond: Operand::Value(ValueId(2)),
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                    },
                },
                BasicBlock {
                    id: BlockId(2),
                    insts: Vec::new(),
                    term: Terminator::Ret(None),
                },
            ],
        };

        let scfg = try_native_structurize(&module, &mut func, i32_ty, i1_ty)
            .expect("loop header containing llvm.memcpy must structurize natively");
        verify_function(&func).expect("structurized loop must be valid SSA");
        for (&hdr, &merge) in &scfg.merges {
            if matches!(merge, StructuredMerge::Loop { .. }) {
                let has_memcpy = func.blocks[hdr.0 as usize].insts.iter().any(|inst| {
                    matches!(
                        &inst.kind,
                        InstKind::Call {
                            callee: super::super::ir::Callee::Direct(cid),
                            ..
                        } if *cid == memcpy_fid
                    )
                });
                assert!(
                    !has_memcpy,
                    "loop header bb{} must not retain mid-block-splitting llvm.memcpy",
                    hdr.0
                );
            }
        }
    }
}
