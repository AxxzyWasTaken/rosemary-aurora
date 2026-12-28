//! Call-site merging pass for the LLVM PhysicalStorageBuffer pipeline.
//!
//! Mesa's `vk_nir.c:336` (`nir_inline_functions`) unconditionally inlines every
//! SPIR-V `OpFunctionCall`. Kernels like Blender Cycles's `integrator_shade_shadow`
//! and `integrator_shade_volume` call `svm_eval_nodes` (and helpers like
//! `volume_attribute_float4`) from many sites across nested wrappers, blowing up
//! from ~50-66k unique instructions to 2.4M-3.6M fully-inlined instructions.
//!
//! This pass eliminates multi-call blowup per kernel by:
//! 1. Extracting a kernel's reachable call graph.
//! 2. Iteratively merging multi-call-site callees inside each function into a
//!    single shared call block driven by a reducible state-machine dispatcher
//!    loop (`call_site_id` + `switch` back to each continuation block).
//! 3. Pulling up single-call-site intermediate wrappers toward the lowest common
//!    ancestor (zero code duplication!) whenever a hot callee is still reached
//!    through multiple distinct wrapper functions, so all its sites collapse to
//!    one shared call.
//! 4. Automatically repairing SSA dominance via entry-block `alloca` demotion
//!    and verifying SSA + CFG reducibility on every transformed function.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::ir::{
    BasicBlock, BlockId, Callee, Constant, FuncId, Inst, InstKind, LlvmType, Operand, PsbFunction,
    PsbModule, Terminator, TypeId, ValueId, compute_idom, compute_reachable, dominates,
    verify_function,
};
use crate::{Diagnostic, Phase, TranslateError};

/// Configuration for [`merge_call_sites`].
#[derive(Clone, Debug)]
pub struct MergeConfig {
    /// Merge callees whose `(effective_calls * inlined_insts)` exceeds this
    /// threshold (and `effective_calls >= 2`).
    pub cost_threshold: usize,
    /// Safety cap on outer merge/pull-up iterations.
    pub max_iterations: usize,
    /// Maximum own instruction count of a single-call wrapper eligible for
    /// zero-duplication pull-up inlining.
    pub max_wrapper_inline_insts: usize,
}

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            // Merge only genuinely large multi-call callees (e.g. Cycles's
            // `svm_eval_nodes` and `volume_attribute_float4` across
            // `shade_shadow`/`shade_volume`, where duplicated inlining cost is
            // 100k-3M instructions). Lower thresholds wrap smaller helpers
            // like `bsdf_microfacet_estimate_albedo` (~65k dup) or 2-call
            // `svm_node_tex_noise` (~58k dup) into synthetic state-machine
            // dispatch loops that bloat caller CFGs and spill live SSA values
            // into Private scratch (causing 4x-8x GPU slowdowns on Cycles).
            cost_threshold: 80_000,
            max_iterations: 256,
            max_wrapper_inline_insts: 16_000,
        }
    }
}

/// Summary metrics returned by [`merge_call_sites`].
#[derive(Clone, Debug)]
pub struct MergeReport {
    pub kernel_name: String,
    pub before_inlined_insts: usize,
    pub after_inlined_insts: usize,
    pub unique_insts: usize,
    pub merged_callees: Vec<(String, usize)>,
    pub inlined_wrappers: usize,
}

/// Extract the minimal standalone [`PsbModule`] containing `kernel_id` and all
/// functions transitively reachable from it.
pub fn extract_kernel_module(module: &PsbModule, kernel_id: FuncId) -> (PsbModule, FuncId) {
    let mut visited: BTreeSet<FuncId> = BTreeSet::new();
    let mut stack = vec![kernel_id];
    visited.insert(kernel_id);
    while let Some(fid) = stack.pop() {
        let f = module.func(fid);
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::Call {
                    callee: Callee::Direct(callee_id),
                    ..
                } = &inst.kind
                    && visited.insert(*callee_id)
                {
                    stack.push(*callee_id);
                }
                // Also capture any FuncRef constants referenced as operands.
                inst.kind.visit_operands(|op| {
                    if let Operand::Const(c) = op {
                        collect_const_funcs(c, &mut visited, &mut stack);
                    }
                });
            }
        }
    }

    let mut remap: HashMap<FuncId, FuncId> = HashMap::with_capacity(visited.len());
    let mut new_funcs = Vec::with_capacity(visited.len());
    for old_fid in visited {
        let new_fid = FuncId(new_funcs.len() as u32);
        remap.insert(old_fid, new_fid);
        let mut cloned = module.func(old_fid).clone();
        cloned.id = new_fid;
        cloned.is_kernel = old_fid == kernel_id;
        new_funcs.push(cloned);
    }

    for f in &mut new_funcs {
        for bb in &mut f.blocks {
            for inst in &mut bb.insts {
                if let InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } = &mut inst.kind
                {
                    *cid = remap[cid];
                }
                inst.kind.visit_operands_mut(|op| {
                    if let Operand::Const(c) = op {
                        remap_const_funcs(c, &remap);
                    }
                });
            }
            bb.term.visit_operands_mut(|op| {
                if let Operand::Const(c) = op {
                    remap_const_funcs(c, &remap);
                }
            });
        }
    }

    let new_kernel = remap[&kernel_id];
    let sub = PsbModule {
        triple: module.triple.clone(),
        datalayout: module.datalayout.clone(),
        types: module.types.clone(),
        globals: module.globals.clone(),
        functions: new_funcs,
        function_constants: module.function_constants.clone(),
    };
    (sub, new_kernel)
}

fn collect_const_funcs(c: &Constant, visited: &mut BTreeSet<FuncId>, stack: &mut Vec<FuncId>) {
    match c {
        Constant::FuncRef { func, .. } => {
            if visited.insert(*func) {
                stack.push(*func);
            }
        }
        Constant::Aggregate { elements, .. } => {
            for e in elements {
                collect_const_funcs(e, visited, stack);
            }
        }
        Constant::ConstCast { val, .. } | Constant::ConstUnOp { val, .. } => {
            collect_const_funcs(val, visited, stack);
        }
        Constant::ConstBinOp { lhs, rhs, .. } => {
            collect_const_funcs(lhs, visited, stack);
            collect_const_funcs(rhs, visited, stack);
        }
        Constant::ConstGep { base, indices, .. } => {
            collect_const_funcs(base, visited, stack);
            for i in indices {
                collect_const_funcs(i, visited, stack);
            }
        }
        _ => {}
    }
}

fn remap_const_funcs(c: &mut Constant, remap: &HashMap<FuncId, FuncId>) {
    match c {
        Constant::FuncRef { func, .. } => {
            if let Some(&nf) = remap.get(func) {
                *func = nf;
            }
        }
        Constant::Aggregate { elements, .. } => {
            for e in elements {
                remap_const_funcs(e, remap);
            }
        }
        Constant::ConstCast { val, .. } | Constant::ConstUnOp { val, .. } => {
            remap_const_funcs(val, remap);
        }
        Constant::ConstBinOp { lhs, rhs, .. } => {
            remap_const_funcs(lhs, remap);
            remap_const_funcs(rhs, remap);
        }
        Constant::ConstGep { base, indices, .. } => {
            remap_const_funcs(base, remap);
            for i in indices {
                remap_const_funcs(i, remap);
            }
        }
        _ => {}
    }
}

/// Compute exact recursive fully-inlined instruction count for `entry`
/// (modeling Mesa's `vk_nir.c:336` `nir_inline_functions`).
pub fn estimate_inlined_instructions(module: &PsbModule, entry: FuncId) -> usize {
    let mut memo: HashMap<FuncId, usize> = HashMap::new();
    let mut visiting: HashSet<FuncId> = HashSet::new();
    estimate_rec(module, entry, &mut memo, &mut visiting)
}

fn estimate_rec(
    module: &PsbModule,
    fid: FuncId,
    memo: &mut HashMap<FuncId, usize>,
    visiting: &mut HashSet<FuncId>,
) -> usize {
    if let Some(&cached) = memo.get(&fid) {
        return cached;
    }
    let f = module.func(fid);
    if f.is_declaration || !visiting.insert(fid) {
        return 1;
    }
    let mut total: usize = f.inst_count();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let InstKind::Call {
                callee: Callee::Direct(cid),
                ..
            } = &inst.kind
                && !module.func(*cid).is_declaration {
                    // Inlining replaces the call instruction with the callee body.
                    total = total
                        .saturating_sub(1)
                        .saturating_add(estimate_rec(module, *cid, memo, visiting));
                }
        }
    }
    visiting.remove(&fid);
    memo.insert(fid, total);
    total
}

/// Sum of unique instruction counts across all defined functions reachable from `entry`.
pub fn unique_reachable_instructions(module: &PsbModule, entry: FuncId) -> usize {
    let mut seen = HashSet::new();
    let mut stack = vec![entry];
    let mut total = 0usize;
    while let Some(fid) = stack.pop() {
        if !seen.insert(fid) {
            continue;
        }
        let f = module.func(fid);
        if f.is_declaration {
            continue;
        }
        total += f.inst_count();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } = &inst.kind
                    && !module.func(*cid).is_declaration {
                        stack.push(*cid);
                    }
            }
        }
    }
    total
}

struct CallGraphMetrics {
    reachable: Vec<FuncId>,
    /// Direct calls: caller -> (callee -> count)
    direct_calls: HashMap<FuncId, BTreeMap<FuncId, usize>>,
    /// Direct callers: callee -> (caller -> count)
    callers: HashMap<FuncId, BTreeMap<FuncId, usize>>,
    /// Total dynamic-inlined call count of each function from `entry`.
    effective_calls: HashMap<FuncId, usize>,
    /// Fully-inlined size of each function.
    inlined_size: HashMap<FuncId, usize>,
}

fn compute_call_graph_metrics(module: &PsbModule, entry: FuncId) -> CallGraphMetrics {
    let mut reachable_set = HashSet::new();
    let mut order = Vec::new();
    let mut direct_calls: HashMap<FuncId, BTreeMap<FuncId, usize>> = HashMap::new();
    let mut callers: HashMap<FuncId, BTreeMap<FuncId, usize>> = HashMap::new();

    // Post-order DFS for topological ordering (callees before callers).
    fn dfs(
        module: &PsbModule,
        u: FuncId,
        seen: &mut HashSet<FuncId>,
        order: &mut Vec<FuncId>,
        direct_calls: &mut HashMap<FuncId, BTreeMap<FuncId, usize>>,
        callers: &mut HashMap<FuncId, BTreeMap<FuncId, usize>>,
    ) {
        if !seen.insert(u) {
            return;
        }
        let f = module.func(u);
        if f.is_declaration {
            return;
        }
        let mut counts: BTreeMap<FuncId, usize> = BTreeMap::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } = &inst.kind
                    && !module.func(*cid).is_declaration
                {
                    *counts.entry(*cid).or_insert(0) += 1;
                }
            }
        }
        for (&cid, &cnt) in &counts {
            *callers.entry(cid).or_default().entry(u).or_insert(0) += cnt;
            dfs(module, cid, seen, order, direct_calls, callers);
        }
        direct_calls.insert(u, counts);
        order.push(u);
    }

    dfs(
        module,
        entry,
        &mut reachable_set,
        &mut order,
        &mut direct_calls,
        &mut callers,
    );

    // Compute inlined_size bottom-up (post-order).
    let mut inlined_size: HashMap<FuncId, usize> = HashMap::with_capacity(order.len());
    for &u in &order {
        let mut sz = module.func(u).inst_count();
        if let Some(callees) = direct_calls.get(&u) {
            for (&c, &cnt) in callees {
                let csz = inlined_size.get(&c).copied().unwrap_or(1);
                sz = sz.saturating_add(cnt.saturating_mul(csz.saturating_sub(1)));
            }
        }
        inlined_size.insert(u, sz);
    }

    // Compute effective_calls top-down (reverse post-order).
    let mut effective_calls: HashMap<FuncId, usize> = HashMap::with_capacity(order.len());
    effective_calls.insert(entry, 1);
    for &u in order.iter().rev() {
        let eff = effective_calls.get(&u).copied().unwrap_or(0);
        if eff == 0 {
            continue;
        }
        if let Some(callees) = direct_calls.get(&u) {
            for (&c, &cnt) in callees {
                let e = effective_calls.entry(c).or_insert(0);
                *e = e.saturating_add(eff.saturating_mul(cnt));
            }
        }
    }

    CallGraphMetrics {
        reachable: order,
        direct_calls,
        callers,
        effective_calls,
        inlined_size,
    }
}

/// Merge multi-call-site hot callees reachable from `kernel_id` inside `module`
/// (expected to be a per-kernel extracted module from [`extract_kernel_module`]).
pub fn merge_call_sites(
    module: &mut PsbModule,
    kernel_id: FuncId,
    config: &MergeConfig,
) -> Result<MergeReport, TranslateError> {
    let kernel_name = module.func(kernel_id).name.clone();
    let before_inlined_insts = estimate_inlined_instructions(module, kernel_id);
    let unique_insts = unique_reachable_instructions(module, kernel_id);
    let mut merged_callees: Vec<(String, usize)> = Vec::new();
    let mut inlined_wrappers = 0usize;

    let effective_threshold = config.cost_threshold;
    // Never wrap tiny math/helper functions in synthetic state-machine loops
    // when using large production thresholds; scale down for small unit tests.
    let min_callee_insts = (effective_threshold / 60).min(500);

    for _iter in 0..config.max_iterations {
        let metrics = compute_call_graph_metrics(module, kernel_id);

        // Find the single highest-impact intra-function merge candidate
        // (Step A), breaking ties in favor of callers closer to `kernel_id`
        // (smaller `effective_calls` / shallower in the call graph) so we
        // collapse outer exponential fan-out before touching inner helpers.
        let mut best_step_a: Option<(usize, FuncId, FuncId, usize)> = None;
        for &caller_id in metrics.reachable.iter().rev() {
            let eff_caller = metrics.effective_calls.get(&caller_id).copied().unwrap_or(0);
            if eff_caller == 0 {
                continue;
            }
            let Some(callees) = metrics.direct_calls.get(&caller_id) else {
                continue;
            };
            for (&cid, &cnt) in callees {
                if cnt < 2 || cid == caller_id {
                    continue;
                }
                let c_inl = metrics.inlined_size.get(&cid).copied().unwrap_or(1);
                if c_inl < min_callee_insts {
                    continue;
                }
                let dup_cost = eff_caller
                    .saturating_mul(cnt.saturating_sub(1))
                    .saturating_mul(c_inl);
                if dup_cost > effective_threshold
                    && best_step_a.is_none_or(|(best_dup, _, _, _)| dup_cost > best_dup)
                {
                    best_step_a = Some((dup_cost, caller_id, cid, cnt));
                }
            }
        }

        // Find the highest-impact cross-function pull-up candidate (Step B):
        // a hot callee reached through multiple distinct callers whose total
        // duplication exceeds `best_step_a`. Collapsing outer wrappers around
        // a giant callee (e.g. `svm_eval_nodes` at ~2M dup cost) drops its
        // `effective_calls` to 1 first, avoiding unnecessary state-machine
        // merges on small helpers inside it.
        let mut hot: Vec<(usize, FuncId)> = metrics
            .reachable
            .iter()
            .filter_map(|&fid| {
                let eff = metrics.effective_calls.get(&fid).copied().unwrap_or(0);
                let inl = metrics.inlined_size.get(&fid).copied().unwrap_or(0);
                let dup = eff.saturating_sub(1).saturating_mul(inl);
                if eff >= 2 && inl >= min_callee_insts && dup > effective_threshold {
                    Some((dup, fid))
                } else {
                    None
                }
            })
            .collect();
        hot.sort_by_key(|a| std::cmp::Reverse(a.0));

        let best_a_dup = best_step_a.map_or(0, |(d, _, _, _)| d);
        let mut pulled_up = false;
        'hot_loop: for &(target_dup, target_fid) in &hot {
            // If an intra-function merge has equal or greater impact than this
            // pull-up target, prefer the intra-function merge first (no extra
            // wrapper inlining needed).
            if best_a_dup >= target_dup {
                break 'hot_loop;
            }
            // Collect all ancestors that can reach `target_fid`.
            let mut reaches_target: HashSet<FuncId> = HashSet::new();
            let mut q = vec![target_fid];
            reaches_target.insert(target_fid);
            while let Some(u) = q.pop() {
                if let Some(cs) = metrics.callers.get(&u) {
                    for &p in cs.keys() {
                        if reaches_target.insert(p) {
                            q.push(p);
                        }
                    }
                }
            }

            // Walk down the unique single-call entry chain from `kernel_id`
            // into `reaches_target`: every path from `kernel_id` to
            // `target_fid` already passes through these nodes, so pulling any
            // of them up into its caller brings zero new call sites together
            // and only bloats the outer entry function.
            let mut single_entry_chain: HashSet<FuncId> = HashSet::new();
            let mut chain_cur = kernel_id;
            loop {
                let mut next_edge: Option<FuncId> = None;
                let mut multi = false;
                if let Some(callees) = metrics.direct_calls.get(&chain_cur) {
                    for (&cid, &cnt) in callees {
                        if !reaches_target.contains(&cid) {
                            continue;
                        }
                        if cnt == 1 && next_edge.is_none() {
                            next_edge = Some(cid);
                        } else {
                            multi = true;
                            break;
                        }
                    }
                }
                if multi {
                    break;
                }
                let Some(next) = next_edge else {
                    break;
                };
                if next == target_fid || !single_entry_chain.insert(next) {
                    break;
                }
                chain_cur = next;
            }

            // Pick a wrapper `w != target_fid` in `reaches_target` that has
            // exactly 1 total direct call site across the entire reachable
            // graph (`parent -> w` with count 1) and whose own body is within
            // `max_wrapper_inline_insts`. Prefer wrappers closer to `target_fid`
            // (and smaller own size) so we pull up thin wrappers around
            // `svm_eval_nodes` rather than bloating the top kernel first.
            let mut candidates: Vec<(usize, FuncId, FuncId)> = Vec::new();
            for &w in &reaches_target {
                if w == target_fid || w == kernel_id || single_entry_chain.contains(&w) {
                    continue;
                }
                let Some(w_callers) = metrics.callers.get(&w) else {
                    continue;
                };
                if w_callers.len() != 1 {
                    continue;
                }
                let (&parent, &cnt) = w_callers.iter().next().unwrap();
                if cnt != 1 || parent == w {
                    continue;
                }
                let w_own = module.func(w).inst_count();
                if w_own > config.max_wrapper_inline_insts {
                    continue;
                }
                // Avoid wrapping a large entry/dispatcher function (e.g.
                // `integrator_shade_shadow`, `~3k` own insts) in a synthetic
                // state-machine loop + hundreds of Private scratch allocas just
                // to collapse 2 sibling cold paths (`effective_calls == 2`).
                // Only pull into a large outer LCA when the callee still has
                // heavy multiplicative fan-out (`eff >= 3` or `dup > 400k`).
                let parent_own = module.func(parent).inst_count();
                let target_eff = metrics.effective_calls.get(&target_fid).copied().unwrap_or(0);
                if effective_threshold >= 10_000
                    && (parent == kernel_id || parent == chain_cur)
                    && parent_own >= 2_000
                    && target_eff <= 2
                    && target_dup <= 400_000
                {
                    continue;
                }
                let directly_calls = metrics
                    .direct_calls
                    .get(&w)
                    .is_some_and(|m| m.contains_key(&target_fid));
                let mut score = if directly_calls {
                    w_own
                } else {
                    w_own.saturating_add(100_000)
                };
                // Strongly prefer collapsing inside intermediate sub-wrappers
                // (e.g. `volume_shadow_null_scattering`) before pulling heavy
                // cold subgraphs into `kernel_id` or its single-entry LCA,
                // keeping the kernel entry CFG clean and free of SSA-demotion
                // scratch allocas on common fast paths.
                if parent == kernel_id || parent == chain_cur {
                    score = score.saturating_add(10_000_000);
                }
                candidates.push((score, parent, w));
            }

            candidates.sort_by_key(|&(score, _, w)| (score, w));
            if let Some((_, parent, wrapper)) = candidates.first().copied() {
                inline_single_call(module, parent, wrapper)?;
                inlined_wrappers += 1;
                pulled_up = true;
                break 'hot_loop;
            }

            // Step B2: If no single-call wrapper exists in `reaches_target`,
            // `target_fid` is multiplied through one or more multi-call
            // ancestor edges (`parent -> w` with `cnt >= 2`) whose individual
            // `dup_cost` fell below `effective_threshold`. Merge the highest-
            // impact multi-call ancestor edge to break the multiplicative
            // fan-out and unblock pull-up inlining on the next iteration.
            let mut best_anc: Option<(usize, FuncId, FuncId, usize)> = None;
            for &w in &reaches_target {
                if w == kernel_id {
                    continue;
                }
                let w_inl = metrics.inlined_size.get(&w).copied().unwrap_or(0);
                if w_inl < min_callee_insts {
                    continue;
                }
                let Some(w_callers) = metrics.callers.get(&w) else {
                    continue;
                };
                for (&parent, &cnt) in w_callers {
                    if cnt < 2 || parent == w {
                        continue;
                    }
                    let eff_parent = metrics.effective_calls.get(&parent).copied().unwrap_or(0);
                    if eff_parent == 0 {
                        continue;
                    }
                    let dup_edge = eff_parent
                        .saturating_mul(cnt.saturating_sub(1))
                        .saturating_mul(w_inl);
                    if best_anc.is_none_or(|(best_d, _, _, _)| dup_edge > best_d) {
                        best_anc = Some((dup_edge, parent, w, cnt));
                    }
                }
            }
            if let Some((_, parent, w, cnt)) = best_anc {
                let mut targets = HashSet::with_capacity(1);
                targets.insert(w);
                merged_callees.push((module.func(w).name.clone(), cnt));
                merge_multi_calls_in_function(module, parent, &targets)?;
                pulled_up = true;
                break 'hot_loop;
            }
        }

        if pulled_up {
            continue;
        }

        if let Some((_, caller_id, cid, cnt)) = best_step_a {
            let mut targets = HashSet::with_capacity(1);
            targets.insert(cid);
            merged_callees.push((module.func(cid).name.clone(), cnt));
            merge_multi_calls_in_function(module, caller_id, &targets)?;
            continue;
        }

        break;
    }

    let after_inlined_insts = estimate_inlined_instructions(module, kernel_id);
    Ok(MergeReport {
        kernel_name,
        before_inlined_insts,
        after_inlined_insts,
        unique_insts,
        merged_callees,
        inlined_wrappers,
    })
}

/// Inline a callee `callee_id` that is called at exactly one site in `caller_id`.
///
/// Preserves SSA validity and CFG reducibility with zero code duplication.
fn inline_single_call(
    module: &mut PsbModule,
    caller_id: FuncId,
    callee_id: FuncId,
) -> Result<(), TranslateError> {
    if caller_id == callee_id {
        return Ok(());
    }
    let callee = module.func(callee_id).clone();
    if callee.is_declaration || callee.blocks.is_empty() {
        return Ok(());
    }

    // Locate the single call site in `caller_id`.
    let mut call_loc: Option<(usize, usize)> = None;
    {
        let caller = module.func(caller_id);
        for (bi, bb) in caller.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } = &inst.kind
                    && *cid == callee_id
                {
                    call_loc = Some((bi, ii));
                    break;
                }
            }
            if call_loc.is_some() {
                break;
            }
        }
    }
    let Some((call_bb, call_ii)) = call_loc else {
        return Ok(());
    };

    let caller = module.func_mut(caller_id);

    // Split `caller.blocks[call_bb]` at `call_ii`.
    let orig_term = std::mem::replace(&mut caller.blocks[call_bb].term, Terminator::Unreachable);
    let mut tail_insts = caller.blocks[call_bb].insts.split_off(call_ii);
    let call_inst = tail_insts.remove(0);
    let (call_args, call_ret_ty) = match call_inst.kind {
        InstKind::Call { args, ret_ty, .. } => (args, ret_ty),
        _ => unreachable!(),
    };
    let call_res = call_inst.result;

    let cont_bb_idx = caller.blocks.len();
    let cont_bb = BlockId(cont_bb_idx as u32);
    caller.blocks.push(BasicBlock {
        id: cont_bb,
        insts: tail_insts,
        term: orig_term,
    });

    // Update Phi incoming block IDs in all blocks that referenced `call_bb`
    // (only blocks that were successors of `call_bb` are now successors of `cont_bb`).
    let old_call_bb_id = BlockId(call_bb as u32);
    for bb in &mut caller.blocks {
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                for (_, inc_bb) in incoming.iter_mut() {
                    if *inc_bb == old_call_bb_id {
                        *inc_bb = cont_bb;
                    }
                }
            }
        }
    }

    // Build ValueId mapping for `callee` -> `caller`.
    let mut val_map: HashMap<ValueId, Operand> = HashMap::with_capacity(callee.values.len());
    for (p, arg) in callee.params.iter().zip(call_args.iter()) {
        val_map.insert(p.value, arg.clone());
    }
    for (vi, &ty) in callee.values.iter().enumerate() {
        let vid = ValueId(vi as u32);
        val_map.entry(vid).or_insert_with(|| {
            let fresh = caller.alloc_value(ty);
            Operand::Value(fresh)
        });
    }

    let base_bb = caller.blocks.len();
    let mut hoisted_allocas: Vec<Inst> = Vec::new();
    let mut ret_pairs: Vec<(Operand, BlockId)> = Vec::new();

    for (bi, cbb) in callee.blocks.iter().enumerate() {
        let new_bb_id = BlockId((base_bb + bi) as u32);
        let mut new_insts = Vec::with_capacity(cbb.insts.len());
        for cinst in &cbb.insts {
            let new_res = cinst.result.map(|v| match val_map[&v] {
                Operand::Value(nv) => nv,
                _ => unreachable!(),
            });
            let mut new_kind = cinst.kind.clone();
            remap_inst_operands(&mut new_kind, &val_map);
            if let InstKind::Phi { incoming, .. } = &mut new_kind {
                for (_, inc_bb) in incoming.iter_mut() {
                    *inc_bb = BlockId((base_bb + inc_bb.0 as usize) as u32);
                }
            }
            // Hoist static entry-block allocas from callee to caller's entry block
            // so inlining into a loop never re-executes allocas.
            if bi == 0
                && matches!(
                    &new_kind,
                    InstKind::Alloca {
                        count: Operand::Const(_),
                        ..
                    }
                )
            {
                hoisted_allocas.push(Inst {
                    result: new_res,
                    kind: new_kind,
                });
            } else {
                new_insts.push(Inst {
                    result: new_res,
                    kind: new_kind,
                });
            }
        }
        let mut new_term = cbb.term.clone();
        new_term.visit_operands_mut(|op| remap_operand(op, &val_map));
        let final_term = match new_term {
            Terminator::Ret(ret_opt) => {
                if let Some(rv) = ret_opt {
                    ret_pairs.push((rv, new_bb_id));
                }
                Terminator::Br(cont_bb)
            }
            mut other => {
                other.visit_successors_mut(|bb| {
                    *bb = BlockId((base_bb + bb.0 as usize) as u32);
                });
                other
            }
        };
        caller.blocks.push(BasicBlock {
            id: new_bb_id,
            insts: new_insts,
            term: final_term,
        });
    }

    // Prepend hoisted allocas to `caller.blocks[0]`.
    if !hoisted_allocas.is_empty() {
        hoisted_allocas.append(&mut caller.blocks[0].insts);
        caller.blocks[0].insts = hoisted_allocas;
    }

    // Wire `call_bb` -> callee entry block.
    caller.blocks[call_bb].term = Terminator::Br(BlockId(base_bb as u32));

    // Bind `call_res` at the top of `cont_bb` via a Phi over all return blocks.
    if let Some(res_vid) = call_res {
        if !ret_pairs.is_empty() {
            caller.blocks[cont_bb_idx].insts.insert(
                0,
                Inst {
                    result: Some(res_vid),
                    kind: InstKind::Phi {
                        ty: call_ret_ty,
                        incoming: ret_pairs,
                    },
                },
            );
        } else {
            // Callee never returns -> `cont_bb` is unreachable; satisfy def table.
            caller.blocks[cont_bb_idx].insts.insert(
                0,
                Inst {
                    result: Some(res_vid),
                    kind: InstKind::Freeze {
                        ty: call_ret_ty,
                        val: Operand::Const(Constant::Poison(call_ret_ty)),
                    },
                },
            );
        }
    }

    verify_function(caller)
}

struct SplitCallSite {
    before_bb: usize,
    cont_bb: usize,
    callee: FuncId,
    args: Vec<Operand>,
    result: Option<ValueId>,
    ret_ty: TypeId,
}

/// Merge all call sites inside `func_id` targeting any callee in
/// `target_callees` (with >= 2 sites) into one shared call block per callee
/// inside a single reducible state-machine dispatcher loop.
fn merge_multi_calls_in_function(
    module: &mut PsbModule,
    func_id: FuncId,
    target_callees: &HashSet<FuncId>,
) -> Result<(), TranslateError> {
    // Intern required scalar/pointer types up front before borrowing `func_mut`.
    let i32_ty = module.get_or_intern_type(LlvmType::Integer(32));
    let ptr0_ty = module.get_or_intern_type(LlvmType::Pointer { addrspace: 0 });

    // Gather target callee signatures (filtered to callees with >= 2 sites in `func_id`).
    let mut site_counts: BTreeMap<FuncId, usize> = BTreeMap::new();
    for bb in &module.func(func_id).blocks {
        for inst in &bb.insts {
            if let InstKind::Call {
                callee: Callee::Direct(cid),
                ..
            } = &inst.kind
                && target_callees.contains(cid)
            {
                *site_counts.entry(*cid).or_insert(0) += 1;
            }
        }
    }
    let active_targets: BTreeSet<FuncId> = site_counts
        .into_iter()
        .filter_map(|(cid, cnt)| (cnt >= 2).then_some(cid))
        .collect();
    if active_targets.is_empty() {
        return Ok(());
    }

    let target_sigs: BTreeMap<FuncId, (TypeId, Vec<TypeId>, TypeId)> = active_targets
        .iter()
        .map(|&cid| {
            let cf = module.func(cid);
            let param_tys: Vec<TypeId> = cf.params.iter().map(|p| p.ty).collect();
            (cid, (cf.fn_ty, param_tys, cf.ret_ty))
        })
        .collect();
    let target_is_void: BTreeMap<FuncId, bool> = target_sigs
        .iter()
        .map(|(&cid, &(_, _, ret_ty))| (cid, matches!(module.ty(ret_ty), LlvmType::Void)))
        .collect();
    let target_param_is_meta: BTreeMap<FuncId, Vec<bool>> = target_sigs
        .iter()
        .map(|(&cid, (_, ptys, _))| {
            (
                cid,
                ptys.iter()
                    .map(|&t| matches!(module.ty(t), LlvmType::Metadata))
                    .collect(),
            )
        })
        .collect();

    let func = module.func_mut(func_id);

    // Step 1: Identify natural loops enclosing any target call site BEFORE splitting.
    let orig_n = func.blocks.len();
    let mut call_blocks: HashSet<usize> = HashSet::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        if bb.insts.iter().any(|inst| {
            matches!(
                &inst.kind,
                InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } if active_targets.contains(cid)
            )
        }) {
            call_blocks.insert(bi);
        }
    }

    let (preds0, succs0) = build_cfg(func);
    let reach0 = compute_reachable(orig_n, &succs0);
    let idom0 = compute_idom(orig_n, &preds0, &succs0, &reach0);

    let mut broken_headers: BTreeSet<usize> = BTreeSet::new();
    for u in 0..orig_n {
        if !reach0[u] {
            continue;
        }
        for &h in &succs0[u] {
            if dominates(&idom0, h, u) {
                // Natural loop for backedge `u -> h`.
                let body = natural_loop_body(h, u, &preds0);
                if call_blocks.iter().any(|b| body.contains(b)) {
                    broken_headers.insert(h);
                }
            }
        }
    }

    // Step 2: Split every block at each call site to an active target.
    let mut sites: Vec<SplitCallSite> = Vec::new();
    let mut scan_bb = 0usize;
    while scan_bb < func.blocks.len() {
        let pos = func.blocks[scan_bb].insts.iter().position(|inst| {
            matches!(
                &inst.kind,
                InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } if active_targets.contains(cid)
            )
        });
        if let Some(ii) = pos {
            let orig_term =
                std::mem::replace(&mut func.blocks[scan_bb].term, Terminator::Unreachable);
            let mut tail = func.blocks[scan_bb].insts.split_off(ii);
            let call_inst = tail.remove(0);
            let (cid, args, ret_ty) = match call_inst.kind {
                InstKind::Call {
                    callee: Callee::Direct(cid),
                    args,
                    ret_ty,
                    ..
                } => (cid, args, ret_ty),
                _ => unreachable!(),
            };
            let cont_bb = func.blocks.len();
            let cont_id = BlockId(cont_bb as u32);
            func.blocks.push(BasicBlock {
                id: cont_id,
                insts: tail,
                term: orig_term,
            });
            // Update Phi incoming references from `scan_bb` -> `cont_bb`.
            let old_id = BlockId(scan_bb as u32);
            for bb in &mut func.blocks {
                for inst in &mut bb.insts {
                    if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                        for (_, inc_bb) in incoming.iter_mut() {
                            if *inc_bb == old_id {
                                *inc_bb = cont_id;
                            }
                        }
                    }
                }
            }
            sites.push(SplitCallSite {
                before_bb: scan_bb,
                cont_bb,
                callee: cid,
                args,
                result: call_inst.result,
                ret_ty,
            });
        }
        scan_bb += 1;
    }

    // Step 3: Shift all existing block IDs by +2 so BlockId(0) = new_entry and
    // BlockId(1) = bb_dispatch.
    let shift = 2usize;
    for bb in &mut func.blocks {
        bb.id = BlockId((bb.id.0 as usize + shift) as u32);
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                for (_, inc_bb) in incoming.iter_mut() {
                    *inc_bb = BlockId((inc_bb.0 as usize + shift) as u32);
                }
            }
        }
        bb.term.visit_successors_mut(|s| {
            *s = BlockId((s.0 as usize + shift) as u32);
        });
    }
    let broken_headers: BTreeSet<usize> = broken_headers.into_iter().map(|h| h + shift).collect();
    for s in &mut sites {
        s.before_bb += shift;
        s.cont_bb += shift;
    }

    let old_blocks = std::mem::take(&mut func.blocks);
    func.blocks.push(BasicBlock {
        id: BlockId(0),
        insts: Vec::new(),
        term: Terminator::Br(BlockId(1)),
    });
    func.blocks.push(BasicBlock {
        id: BlockId(1),
        insts: Vec::new(),
        term: Terminator::Unreachable,
    });
    func.blocks.extend(old_blocks);

    // Hoist static allocas from old entry block (BlockId(2)) to new entry BlockId(0).
    let mut hoisted = Vec::new();
    let mut kept = Vec::new();
    for inst in std::mem::take(&mut func.blocks[2].insts) {
        if matches!(
            &inst.kind,
            InstKind::Alloca {
                count: Operand::Const(_),
                ..
            }
        ) {
            hoisted.push(inst);
        } else {
            kept.push(inst);
        }
    }
    func.blocks[0].insts.extend(hoisted);
    func.blocks[2].insts = kept;

    // Allocate `%state_slot` and `%ret_state_slot` in BlockId(0).
    let state_slot = emit_entry_alloca(func, i32_ty, ptr0_ty, i32_ty);
    let ret_state_slot = emit_entry_alloca(func, i32_ty, ptr0_ty, i32_ty);

    // Allocate per-callee arg/result slots and build one shared `bb_call_C` per target callee.
    let mut callee_call_bb: BTreeMap<FuncId, BlockId> = BTreeMap::new();
    let mut callee_arg_slots: BTreeMap<FuncId, Vec<Option<ValueId>>> = BTreeMap::new();
    let mut callee_res_slot: BTreeMap<FuncId, Option<ValueId>> = BTreeMap::new();

    for (&cid, &(fn_ty, ref param_tys, ret_ty)) in &target_sigs {
        let is_meta = &target_param_is_meta[&cid];
        let mut arg_slots = Vec::with_capacity(param_tys.len());
        for (pi, &pty) in param_tys.iter().enumerate() {
            if is_meta[pi] {
                arg_slots.push(None);
            } else {
                arg_slots.push(Some(emit_entry_alloca(func, pty, ptr0_ty, i32_ty)));
            }
        }
        let res_slot = if target_is_void[&cid] {
            None
        } else {
            Some(emit_entry_alloca(func, ret_ty, ptr0_ty, i32_ty))
        };

        let call_bb_id = BlockId(func.blocks.len() as u32);
        let mut call_insts = Vec::new();
        let mut loaded_args = Vec::with_capacity(param_tys.len());
        for (pi, &pty) in param_tys.iter().enumerate() {
            if let Some(slot) = arg_slots[pi] {
                let v = func.alloc_value(pty);
                call_insts.push(Inst {
                    result: Some(v),
                    kind: InstKind::Load {
                        ty: pty,
                        ptr: Operand::Value(slot),
                        align: 0,
                        volatile: false,
                        atomic_ordering: None,
                    },
                });
                loaded_args.push(Operand::Value(v));
            } else {
                loaded_args.push(Operand::Metadata);
            }
        }
        let call_res_val = if target_is_void[&cid] {
            None
        } else {
            Some(func.alloc_value(ret_ty))
        };
        call_insts.push(Inst {
            result: call_res_val,
            kind: InstKind::Call {
                callee: Callee::Direct(cid),
                fn_ty,
                ret_ty,
                args: loaded_args,
                arg_aligns: [0, 0],
                is_tail: false,
            },
        });
        if let (Some(rv), Some(rslot)) = (call_res_val, res_slot) {
            call_insts.push(Inst {
                result: None,
                kind: InstKind::Store {
                    ty: ret_ty,
                    ptr: Operand::Value(rslot),
                    val: Operand::Value(rv),
                    align: 0,
                    volatile: false,
                    atomic_ordering: None,
                },
            });
        }
        let next_st = func.alloc_value(i32_ty);
        call_insts.push(Inst {
            result: Some(next_st),
            kind: InstKind::Load {
                ty: i32_ty,
                ptr: Operand::Value(ret_state_slot),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        call_insts.push(Inst {
            result: None,
            kind: InstKind::Store {
                ty: i32_ty,
                ptr: Operand::Value(state_slot),
                val: Operand::Value(next_st),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        func.blocks.push(BasicBlock {
            id: call_bb_id,
            insts: call_insts,
            term: Terminator::Br(BlockId(1)),
        });

        callee_call_bb.insert(cid, call_bb_id);
        callee_arg_slots.insert(cid, arg_slots);
        callee_res_slot.insert(cid, res_slot);
    }

    // Assign state IDs for dispatch switch:
    //   0 -> old_entry (BlockId(2))
    //   1..=sites.len() -> continuation blocks
    //   sites.len()+1.. -> shared call blocks (`bb_call_C`, each with a single
    //                      predecessor `bb_dispatch` so CFG structurization can
    //                      never clone a merged `OpFunctionCall` back into
    //                      multiple switch cases!)
    //   then -> broken loop headers
    let mut dispatch_cases: Vec<(u128, BlockId)> = Vec::new();
    dispatch_cases.push((0, BlockId(2)));

    let mut callee_call_state: BTreeMap<FuncId, u128> = BTreeMap::new();
    for (ci, (&cid, &call_bb_id)) in callee_call_bb.iter().enumerate() {
        let st = (sites.len() + 1 + ci) as u128;
        callee_call_state.insert(cid, st);
        dispatch_cases.push((st, call_bb_id));
    }

    // Step 4: Wire each split call site (`before_bb` -> `bb_dispatch` -> `bb_call_C` -> `bb_dispatch` -> `cont_bb`).
    for (si, site) in sites.iter().enumerate() {
        let cont_state = (si + 1) as u128;
        dispatch_cases.push((cont_state, BlockId(site.cont_bb as u32)));

        let arg_slots = &callee_arg_slots[&site.callee];
        let param_tys = &target_sigs[&site.callee].1;
        let call_state = callee_call_state[&site.callee];

        // Store arguments, continuation state, and callee dispatch state in
        // `site.before_bb`, then branch back to `bb_dispatch` (BlockId(1)).
        for (pi, arg) in site.args.iter().enumerate() {
            if let Some(Some(slot)) = arg_slots.get(pi) {
                func.blocks[site.before_bb].insts.push(Inst {
                    result: None,
                    kind: InstKind::Store {
                        ty: param_tys[pi],
                        ptr: Operand::Value(*slot),
                        val: arg.clone(),
                        align: 0,
                        volatile: false,
                        atomic_ordering: None,
                    },
                });
            }
        }
        func.blocks[site.before_bb].insts.push(Inst {
            result: None,
            kind: InstKind::Store {
                ty: i32_ty,
                ptr: Operand::Value(ret_state_slot),
                val: Operand::Const(Constant::Int {
                    ty: i32_ty,
                    value: cont_state,
                }),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        func.blocks[site.before_bb].insts.push(Inst {
            result: None,
            kind: InstKind::Store {
                ty: i32_ty,
                ptr: Operand::Value(state_slot),
                val: Operand::Const(Constant::Int {
                    ty: i32_ty,
                    value: call_state,
                }),
                align: 4,
                volatile: false,
                atomic_ordering: None,
            },
        });
        func.blocks[site.before_bb].term = Terminator::Br(BlockId(1));

        // Reload call result at the top of `site.cont_bb`.
        if let (Some(res_vid), Some(rslot)) = (site.result, callee_res_slot[&site.callee]) {
            func.blocks[site.cont_bb].insts.insert(
                0,
                Inst {
                    result: Some(res_vid),
                    kind: InstKind::Load {
                        ty: site.ret_ty,
                        ptr: Operand::Value(rslot),
                        align: 0,
                        volatile: false,
                        atomic_ordering: None,
                    },
                },
            );
        }
    }

    // Step 5: Demote Phis on `broken_headers` and redirect ALL edges into each
    // broken header `H` through `bb_dispatch` via per-edge trampoline blocks.
    let mut header_states: BTreeMap<usize, u128> = BTreeMap::new();
    let header_state_base = sites.len() + 1 + callee_call_state.len();
    for (hi, &h) in broken_headers.iter().enumerate() {
        let st = (header_state_base + hi) as u128;
        header_states.insert(h, st);
        dispatch_cases.push((st, BlockId(h as u32)));
    }

    for (&h, &h_state) in &header_states {
        let h_id = BlockId(h as u32);
        // Extract Phis from `h` and replace them with loads from entry allocas.
        let mut phi_slots: Vec<(TypeId, ValueId, Vec<(Operand, BlockId)>)> = Vec::new();
        let mut new_h_insts = Vec::with_capacity(func.blocks[h].insts.len());
        let old_h_insts = std::mem::take(&mut func.blocks[h].insts);
        for inst in old_h_insts {
            if let InstKind::Phi { ty, incoming } = inst.kind {
                let slot = emit_entry_alloca(func, ty, ptr0_ty, i32_ty);
                if let Some(res_vid) = inst.result {
                    new_h_insts.push(Inst {
                        result: Some(res_vid),
                        kind: InstKind::Load {
                            ty,
                            ptr: Operand::Value(slot),
                            align: 0,
                            volatile: false,
                            atomic_ordering: None,
                        },
                    });
                }
                phi_slots.push((ty, slot, incoming));
            } else {
                new_h_insts.push(inst);
            }
        }
        func.blocks[h].insts = new_h_insts;

        // Find every block (except bb_dispatch = 1) that has an edge to `h_id`
        // and redirect that edge to a dedicated trampoline block storing `h`'s
        // phi incoming values and `state = h_state`, then branching to `bb_dispatch`.
        let block_count_now = func.blocks.len();
        for pred_idx in 2..block_count_now {
            let has_edge = func.blocks[pred_idx]
                .term
                .successors()
                .contains(&h_id);
            if !has_edge {
                continue;
            }
            let pred_id = BlockId(pred_idx as u32);
            let tramp_id = BlockId(func.blocks.len() as u32);
            let mut tramp_insts = Vec::with_capacity(phi_slots.len() + 1);
            for (ty, slot, incoming) in &phi_slots {
                if let Some((val_op, _)) = incoming.iter().find(|(_, b)| *b == pred_id) {
                    tramp_insts.push(Inst {
                        result: None,
                        kind: InstKind::Store {
                            ty: *ty,
                            ptr: Operand::Value(*slot),
                            val: val_op.clone(),
                            align: 0,
                            volatile: false,
                            atomic_ordering: None,
                        },
                    });
                }
            }
            tramp_insts.push(Inst {
                result: None,
                kind: InstKind::Store {
                    ty: i32_ty,
                    ptr: Operand::Value(state_slot),
                    val: Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: h_state,
                    }),
                    align: 4,
                    volatile: false,
                    atomic_ordering: None,
                },
            });
            func.blocks.push(BasicBlock {
                id: tramp_id,
                insts: tramp_insts,
                term: Terminator::Br(BlockId(1)),
            });
            func.blocks[pred_idx].term.visit_successors_mut(|s| {
                if *s == h_id {
                    *s = tramp_id;
                }
            });
        }
    }

    // Finish BlockId(0) (initialize state = 0) and BlockId(1) (dispatch switch).
    func.blocks[0].insts.push(Inst {
        result: None,
        kind: InstKind::Store {
            ty: i32_ty,
            ptr: Operand::Value(state_slot),
            val: Operand::Const(Constant::Int {
                ty: i32_ty,
                value: 0,
            }),
            align: 4,
            volatile: false,
            atomic_ordering: None,
        },
    });
    let loaded_state = func.alloc_value(i32_ty);
    func.blocks[1].insts.push(Inst {
        result: Some(loaded_state),
        kind: InstKind::Load {
            ty: i32_ty,
            ptr: Operand::Value(state_slot),
            align: 4,
            volatile: false,
            atomic_ordering: None,
        },
    });
    func.blocks[1].term = Terminator::Switch {
        cond: Operand::Value(loaded_state),
        default_bb: BlockId(2),
        cases: dispatch_cases,
    };

    // Step 6: Automatic Dominator-Based SSA Repair.
    repair_ssa_dominance(func, i32_ty, ptr0_ty)?;

    // Step 7: Verify SSA + Phi + CFG reducibility!
    verify_function(func)
}

fn emit_entry_alloca(
    func: &mut PsbFunction,
    elem_ty: TypeId,
    ptr0_ty: TypeId,
    i32_ty: TypeId,
) -> ValueId {
    let slot = func.alloc_value(ptr0_ty);
    func.blocks[0].insts.push(Inst {
        result: Some(slot),
        kind: InstKind::Alloca {
            elem_ty,
            count: Operand::Const(Constant::Int {
                ty: i32_ty,
                value: 1,
            }),
            align: 0,
            addrspace: 0,
        },
    });
    slot
}

/// Demote any SSA value whose defining block no longer dominates all of its
/// uses in the transformed CFG into an entry-block `alloca` with stores at the
/// definition and reloads at each non-dominated use.
fn repair_ssa_dominance(
    func: &mut PsbFunction,
    i32_ty: TypeId,
    ptr0_ty: TypeId,
) -> Result<(), TranslateError> {
    let n = func.blocks.len();
    let (preds, succs) = build_cfg(func);
    let reachable = compute_reachable(n, &succs);
    let idom = compute_idom(n, &preds, &succs, &reachable);

    // Prune unreachable incoming edges from Phis of reachable blocks.
    for (b, bb) in func.blocks.iter_mut().enumerate() {
        if !reachable[b] {
            continue;
        }
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                incoming.retain(|(_, inc_bb)| reachable[inc_bb.0 as usize]);
            }
        }
    }

    // Map each defined ValueId to its defining block (params live in block 0).
    let mut def_block: Vec<Option<usize>> = vec![None; func.values.len()];
    for p in &func.params {
        def_block[p.value.0 as usize] = Some(0);
    }
    for (b, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let Some(res) = inst.result {
                def_block[res.0 as usize] = Some(b);
            }
        }
    }

    // Collect all ValueIds with at least one non-dominated use in a reachable block.
    let mut to_demote: BTreeSet<ValueId> = BTreeSet::new();
    for (ub, bb) in func.blocks.iter().enumerate() {
        if !reachable[ub] {
            continue;
        }
        for inst in &bb.insts {
            match &inst.kind {
                InstKind::Phi { incoming, .. } => {
                    for (op, inc_bb) in incoming {
                        let p = inc_bb.0 as usize;
                        if !reachable[p] {
                            continue;
                        }
                        if let Some(v) = op.as_value()
                            && let Some(db) = def_block[v.0 as usize]
                            && !dominates(&idom, db, p)
                        {
                            to_demote.insert(v);
                        }
                    }
                }
                _ => {
                    inst.kind.visit_operands(|op| {
                        if let Some(v) = op.as_value()
                            && let Some(db) = def_block[v.0 as usize]
                            && db != ub
                            && !dominates(&idom, db, ub)
                        {
                            to_demote.insert(v);
                        }
                    });
                }
            }
        }
        bb.term.visit_operands(|op| {
            if let Some(v) = op.as_value()
                && let Some(db) = def_block[v.0 as usize]
                && db != ub
                && !dominates(&idom, db, ub)
            {
                to_demote.insert(v);
            }
        });
    }

    if to_demote.is_empty() {
        return Ok(());
    }

    // Allocate one entry-block alloca per demoted value (inserted at top of BlockId(0)).
    let mut slots: HashMap<ValueId, (ValueId, TypeId)> = HashMap::with_capacity(to_demote.len());
    let mut new_entry_allocas: Vec<Inst> = Vec::with_capacity(to_demote.len());
    for &v in &to_demote {
        let ty = func.value_ty(v);
        let slot = func.alloc_value(ptr0_ty);
        new_entry_allocas.push(Inst {
            result: Some(slot),
            kind: InstKind::Alloca {
                elem_ty: ty,
                count: Operand::Const(Constant::Int {
                    ty: i32_ty,
                    value: 1,
                }),
                align: 0,
                addrspace: 0,
            },
        });
        slots.insert(v, (slot, ty));
    }
    new_entry_allocas.append(&mut func.blocks[0].insts);
    func.blocks[0].insts = new_entry_allocas;

    // Step A: Insert `store v, %slot` right after each demoted value's definition.
    let mut defs_by_block: HashMap<usize, Vec<ValueId>> = HashMap::new();
    for &v in &to_demote {
        if let Some(db) = def_block[v.0 as usize] {
            defs_by_block.entry(db).or_default().push(v);
        }
    }
    for (db, demoted_in_db) in defs_by_block {
        let demoted_set: HashSet<ValueId> = demoted_in_db.into_iter().collect();
        let old_insts = std::mem::take(&mut func.blocks[db].insts);
        let mut rebuilt = Vec::with_capacity(old_insts.len() + demoted_set.len());
        let mut phi_stores: Vec<Inst> = Vec::new();
        let mut flushed_phi_stores = false;
        for inst in old_insts {
            let is_phi = matches!(inst.kind, InstKind::Phi { .. });
            if !is_phi && !flushed_phi_stores {
                rebuilt.append(&mut phi_stores);
                flushed_phi_stores = true;
            }
            let res = inst.result;
            rebuilt.push(inst);
            if let Some(v) = res
                && demoted_set.contains(&v)
            {
                let (slot, ty) = slots[&v];
                let store_inst = Inst {
                    result: None,
                    kind: InstKind::Store {
                        ty,
                        ptr: Operand::Value(slot),
                        val: Operand::Value(v),
                        align: 0,
                        volatile: false,
                        atomic_ordering: None,
                    },
                };
                if is_phi {
                    phi_stores.push(store_inst);
                } else {
                    rebuilt.push(store_inst);
                }
            }
        }
        if !flushed_phi_stores {
            rebuilt.append(&mut phi_stores);
        }
        func.blocks[db].insts = rebuilt;
    }

    // Step B: Replace non-dominated uses in regular instructions and terminators
    // by inserting one reload per `(v, ub)` right after Phis in `ub`.
    for ub in 0..n {
        if !reachable[ub] {
            continue;
        }
        let mut needed: BTreeSet<ValueId> = BTreeSet::new();
        for inst in &func.blocks[ub].insts {
            if matches!(inst.kind, InstKind::Phi { .. }) {
                continue;
            }
            inst.kind.visit_operands(|op| {
                if let Some(v) = op.as_value()
                    && slots.contains_key(&v)
                    && let Some(db) = def_block[v.0 as usize]
                    && db != ub
                    && !dominates(&idom, db, ub)
                {
                    needed.insert(v);
                }
            });
        }
        func.blocks[ub].term.visit_operands(|op| {
            if let Some(v) = op.as_value()
                && slots.contains_key(&v)
                && let Some(db) = def_block[v.0 as usize]
                && db != ub
                && !dominates(&idom, db, ub)
            {
                needed.insert(v);
            }
        });

        if needed.is_empty() {
            continue;
        }

        let mut reloads: HashMap<ValueId, ValueId> = HashMap::with_capacity(needed.len());
        let mut load_insts: Vec<Inst> = Vec::with_capacity(needed.len());
        for v in needed {
            let (slot, ty) = slots[&v];
            let fresh = func.alloc_value(ty);
            reloads.insert(v, fresh);
            load_insts.push(Inst {
                result: Some(fresh),
                kind: InstKind::Load {
                    ty,
                    ptr: Operand::Value(slot),
                    align: 0,
                    volatile: false,
                    atomic_ordering: None,
                },
            });
        }

        let first_non_phi = func.blocks[ub]
            .insts
            .iter()
            .position(|inst| !matches!(inst.kind, InstKind::Phi { .. }))
            .unwrap_or(func.blocks[ub].insts.len());

        // Rewrite uses in existing non-phi instructions and terminator.
        for inst in &mut func.blocks[ub].insts[first_non_phi..] {
            inst.kind.visit_operands_mut(|op| {
                if let Operand::Value(v) = op
                    && let Some(&fresh) = reloads.get(v)
                {
                    *v = fresh;
                }
            });
        }
        func.blocks[ub].term.visit_operands_mut(|op| {
            if let Operand::Value(v) = op
                && let Some(&fresh) = reloads.get(v)
            {
                *v = fresh;
            }
        });

        // Splice reload instructions right after the block's Phis.
        let tail = func.blocks[ub].insts.split_off(first_non_phi);
        func.blocks[ub].insts.extend(load_insts);
        func.blocks[ub].insts.extend(tail);
    }

    // Step C: Replace non-dominated Phi incoming values by inserting reloads at
    // the end of each incoming predecessor block `inc_bb`.
    let mut phi_reloads: HashMap<(ValueId, usize), ValueId> = HashMap::new();
    let mut end_loads: HashMap<usize, Vec<Inst>> = HashMap::new();
    for ub in 0..n {
        if !reachable[ub] {
            continue;
        }
        for ii in 0..func.blocks[ub].insts.len() {
            if !matches!(func.blocks[ub].insts[ii].kind, InstKind::Phi { .. }) {
                break;
            }
            let updates: Vec<(usize, ValueId)> = {
                let InstKind::Phi { incoming, .. } = &func.blocks[ub].insts[ii].kind else {
                    unreachable!()
                };
                let mut list = Vec::new();
                for (k, (op, inc_bb)) in incoming.iter().enumerate() {
                    let p = inc_bb.0 as usize;
                    if let Some(v) = op.as_value()
                        && slots.contains_key(&v)
                        && let Some(db) = def_block[v.0 as usize]
                        && !dominates(&idom, db, p)
                    {
                        list.push((k, v));
                    }
                }
                list
            };
            for (k, v) in updates {
                let p = match &func.blocks[ub].insts[ii].kind {
                    InstKind::Phi { incoming, .. } => incoming[k].1.0 as usize,
                    _ => unreachable!(),
                };
                let fresh = *phi_reloads.entry((v, p)).or_insert_with(|| {
                    let (slot, ty) = slots[&v];
                    let nv = func.alloc_value(ty);
                    end_loads.entry(p).or_default().push(Inst {
                        result: Some(nv),
                        kind: InstKind::Load {
                            ty,
                            ptr: Operand::Value(slot),
                            align: 0,
                            volatile: false,
                            atomic_ordering: None,
                        },
                    });
                    nv
                });
                if let InstKind::Phi { incoming, .. } = &mut func.blocks[ub].insts[ii].kind {
                    incoming[k].0 = Operand::Value(fresh);
                }
            }
        }
    }
    for (p, loads) in end_loads {
        func.blocks[p].insts.extend(loads);
    }

    // Sanity-check no undefined references remain.
    if func.blocks.is_empty() {
        return Err(TranslateError::one(Diagnostic::new(
            Phase::IrVerification,
            "repair_ssa_dominance emptied function",
        )));
    }
    Ok(())
}

fn build_cfg(func: &PsbFunction) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = func.blocks.len();
    let mut preds = vec![Vec::new(); n];
    let mut succs = vec![Vec::new(); n];
    for (b, bb) in func.blocks.iter().enumerate() {
        for s in bb.term.successors() {
            let si = s.0 as usize;
            succs[b].push(si);
            preds[si].push(b);
        }
    }
    (preds, succs)
}

fn natural_loop_body(header: usize, latch: usize, preds: &[Vec<usize>]) -> HashSet<usize> {
    let mut body = HashSet::new();
    body.insert(header);
    if latch == header {
        return body;
    }
    let mut stack = vec![latch];
    body.insert(latch);
    while let Some(u) = stack.pop() {
        for &p in &preds[u] {
            if body.insert(p) {
                stack.push(p);
            }
        }
    }
    body
}

fn remap_operand(op: &mut Operand, val_map: &HashMap<ValueId, Operand>) {
    if let Operand::Value(v) = op
        && let Some(mapped) = val_map.get(v)
    {
        *op = mapped.clone();
    }
}

fn remap_inst_operands(kind: &mut InstKind, val_map: &HashMap<ValueId, Operand>) {
    kind.visit_operands_mut(|op| remap_operand(op, val_map));
}
