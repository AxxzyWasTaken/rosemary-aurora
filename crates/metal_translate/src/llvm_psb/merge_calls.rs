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
    BasicBlock, BinOp, BlockId, Callee, CastOp, Constant, FuncId, ICmpPred, Inst, InstKind,
    LlvmType, Operand, PsbFunction, PsbModule, Terminator, TypeId, ValueId, compute_idom,
    compute_reachable, dominates, verify_function,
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
    /// Dynamically tighten thresholds (with loop weighting) inside compact
    /// sub-callers when the kernel's estimated inlined size exceeds the
    /// large-shader budget (`LARGE_SHADER_INST_BUDGET` / `LARGE_SHADER_LOOP_BUDGET`).
    pub enable_large_shader_mode: bool,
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
            enable_large_shader_mode: true,
        }
    }
}

/// Summary metrics returned by [`merge_call_sites`].
#[derive(Clone, Debug)]
pub struct MergeReport {
    pub kernel_name: String,
    pub before_inlined_insts: usize,
    pub after_inlined_insts: usize,
    pub before_inlined_loops: usize,
    pub after_inlined_loops: usize,
    pub unique_insts: usize,
    pub merged_callees: Vec<(String, usize)>,
    pub inlined_wrappers: usize,
    pub rerolled_groups: usize,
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
    /// Fully-inlined natural-loop count of each function.
    inlined_loops: HashMap<FuncId, usize>,
}

fn count_function_loops(func: &PsbFunction) -> usize {
    if func.is_declaration || func.blocks.len() <= 1 {
        return 0;
    }
    let n = func.blocks.len();
    let (preds, succs) = build_cfg(func);
    let reachable = compute_reachable(n, &succs);
    let idom = compute_idom(n, &preds, &succs, &reachable);
    let mut headers = HashSet::new();
    for b in 0..n {
        if !reachable[b] {
            continue;
        }
        for &s in &succs[b] {
            if dominates(&idom, s, b) {
                headers.insert(s);
            }
        }
    }
    headers.len()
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

    // Compute inlined_size and inlined_loops bottom-up (post-order).
    let mut inlined_size: HashMap<FuncId, usize> = HashMap::with_capacity(order.len());
    let mut inlined_loops: HashMap<FuncId, usize> = HashMap::with_capacity(order.len());
    for &u in &order {
        let f = module.func(u);
        let mut sz = f.inst_count();
        let mut lp = count_function_loops(f);
        if let Some(callees) = direct_calls.get(&u) {
            for (&c, &cnt) in callees {
                let csz = inlined_size.get(&c).copied().unwrap_or(1);
                sz = sz.saturating_add(cnt.saturating_mul(csz.saturating_sub(1)));
                let clp = inlined_loops.get(&c).copied().unwrap_or(0);
                lp = lp.saturating_add(cnt.saturating_mul(clp));
            }
        }
        inlined_size.insert(u, sz);
        inlined_loops.insert(u, lp);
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
        inlined_loops,
    }
}

/// Dynamic large-shader budget in estimated inlined LLVM instructions.
///
/// Shaders at or below this budget (e.g. Cycles BMW27 `shade_surface` at ~49.6k
/// LLVM insts / 172 loops / ~20.8k AGX3B instrs) keep the conservative
/// `cost_threshold` (`80_000`) and `min_callee_insts` (`500`) so small/medium
/// shaders pay zero state-machine dispatch overhead. Above this budget, SPIR-V
/// expansion (~3.1x) and loop duplication push backend instruction counts past
/// AGX's 65,536-instr trial-compile cliff, so we dynamically tighten thresholds
/// and weight duplicated loops **inside compact sub-callers** (never wrapping
/// giant outer integrators/kernels in a state-machine loop, which would destroy
/// Mesa `nir_opt_preamble` and demote hundreds of live SSA values to scratch).
const LARGE_SHADER_INST_BUDGET: usize = 60_000;
const HUGE_SHADER_INST_BUDGET: usize = 100_000;
const LARGE_SHADER_LOOP_BUDGET: usize = 220;
const LARGE_SHADER_LOOP_WEIGHT: usize = 250;
const LARGE_SHADER_MIN_CALLEE_INSTS: usize = 280;
/// Maximum caller own-instruction count eligible for tightened large-shader
/// merging/pull-up. Compact sub-wrappers (e.g. `svm_node_tex_noise` ~265,
/// `svm_node_tex_image_box` ~420, `bsdf_microfacet_eval` ~750,
/// `bsdf_microfacet_sample` ~1300) have small live SSA sets and keep the outer
/// kernel entry CFG + `nir_opt_preamble` completely intact.
const LARGE_SHADER_MAX_COMPACT_CALLER_INSTS: usize = 1_600;

/// Returns true if calls to `callee_id` inside `caller_id` pass differing
/// (or non-entry-dominating) `addrspace(0)` pointer arguments, which would
/// require `merge_multi_calls_in_function` to store a `PrivateScratch` pointer
/// into an entry `alloca` (rejecting `ShaderData` scratch splitting and risking
/// `readonly.rs` taint).
fn callee_has_varying_as0_ptr_arg(
    module: &PsbModule,
    caller_id: FuncId,
    callee_id: FuncId,
) -> bool {
    let callee = module.func(callee_id);
    let ptr0_params: Vec<usize> = callee
        .params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            matches!(module.ty(p.ty), LlvmType::Pointer { addrspace: 0 }).then_some(i)
        })
        .collect();
    if ptr0_params.is_empty() {
        return false;
    }
    let caller = module.func(caller_id);
    let mut entry_dom: HashSet<ValueId> = caller.params.iter().map(|p| p.value).collect();
    if let Some(entry_bb) = caller.blocks.first() {
        for inst in &entry_bb.insts {
            let can_hoist = match &inst.kind {
                InstKind::Alloca {
                    count: Operand::Const(_),
                    ..
                } => true,
                InstKind::Gep { ptr, indices, .. } => {
                    let base_ok = match ptr {
                        Operand::Const(_) => true,
                        Operand::Value(v) => entry_dom.contains(v),
                        _ => false,
                    };
                    base_ok && indices.iter().all(|ix| matches!(ix, Operand::Const(_)))
                }
                InstKind::Cast {
                    op: CastOp::BitCast,
                    val,
                    ..
                } => match val {
                    Operand::Const(_) => true,
                    Operand::Value(v) => entry_dom.contains(v),
                    _ => false,
                },
                _ => false,
            };
            if can_hoist && let Some(res) = inst.result {
                entry_dom.insert(res);
            }
        }
    }
    let mut first_arg: Vec<Option<&Operand>> = vec![None; ptr0_params.len()];
    for bb in &caller.blocks {
        for inst in &bb.insts {
            if let InstKind::Call {
                callee: Callee::Direct(cid),
                args,
                ..
            } = &inst.kind
                && *cid == callee_id
            {
                for (k, &pi) in ptr0_params.iter().enumerate() {
                    let Some(arg) = args.get(pi) else {
                        return true;
                    };
                    let dom_ok = match arg {
                        Operand::Const(_) => true,
                        Operand::Value(v) => entry_dom.contains(v),
                        _ => false,
                    };
                    if !dom_ok {
                        return true;
                    }
                    match first_arg[k] {
                        None => first_arg[k] = Some(arg),
                        Some(prev) if prev == arg => {}
                        Some(_) => return true,
                    }
                }
            }
        }
    }
    false
}

/// Merge multi-call-site hot callees reachable from `kernel_id` inside `module`
/// (expected to be a per-kernel extracted module from [`extract_kernel_module`]).
pub fn merge_call_sites(
    module: &mut PsbModule,
    kernel_id: FuncId,
    config: &MergeConfig,
) -> Result<MergeReport, TranslateError> {
    let kernel_name = module.func(kernel_id).name.clone();
    let initial_metrics = compute_call_graph_metrics(module, kernel_id);
    let before_inlined_insts = initial_metrics
        .inlined_size
        .get(&kernel_id)
        .copied()
        .unwrap_or(0);
    let before_inlined_loops = initial_metrics
        .inlined_loops
        .get(&kernel_id)
        .copied()
        .unwrap_or(0);
    let unique_insts = unique_reachable_instructions(module, kernel_id);
    let rerolled_groups = reroll_same_block_calls(module, kernel_id)?;
    let mut merged_callees: Vec<(String, usize)> = Vec::new();
    let mut inlined_wrappers = 0usize;

    let base_threshold = config.cost_threshold;
    // Never wrap tiny math/helper functions in synthetic state-machine loops
    // when using large production thresholds; scale down for small unit tests.
    let base_min_callee_insts = (base_threshold / 60).min(500);

    for _iter in 0..config.max_iterations {
        let metrics = compute_call_graph_metrics(module, kernel_id);
        let cur_inlined = metrics.inlined_size.get(&kernel_id).copied().unwrap_or(0);
        let cur_loops = metrics.inlined_loops.get(&kernel_id).copied().unwrap_or(0);
        let large_shader_mode = config.enable_large_shader_mode
            && base_threshold >= 20_000
            && (cur_inlined > LARGE_SHADER_INST_BUDGET || cur_loops > LARGE_SHADER_LOOP_BUDGET);
        let (effective_threshold, min_callee_insts, loop_weight) = if large_shader_mode {
            let thr = if cur_inlined > HUGE_SHADER_INST_BUDGET {
                base_threshold.min(8_000)
            } else {
                base_threshold.min(12_000)
            };
            (
                thr,
                base_min_callee_insts.min(LARGE_SHADER_MIN_CALLEE_INSTS),
                LARGE_SHADER_LOOP_WEIGHT,
            )
        } else {
            (base_threshold, base_min_callee_insts, 0)
        };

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
            let caller_own = module.func(caller_id).inst_count();
            let compact_caller = large_shader_mode
                && caller_id != kernel_id
                && caller_own < LARGE_SHADER_MAX_COMPACT_CALLER_INSTS;
            for (&cid, &cnt) in callees {
                if cnt < 2 || cid == caller_id {
                    continue;
                }
                let c_inl = metrics.inlined_size.get(&cid).copied().unwrap_or(1);
                let c_loops = metrics.inlined_loops.get(&cid).copied().unwrap_or(0);
                let raw_dup = eff_caller
                    .saturating_mul(cnt.saturating_sub(1))
                    .saturating_mul(c_inl);
                let qualifies_base = c_inl >= base_min_callee_insts && raw_dup > base_threshold;
                let weighted_unit = c_inl.saturating_add(c_loops.saturating_mul(loop_weight));
                let weighted_dup = eff_caller
                    .saturating_mul(cnt.saturating_sub(1))
                    .saturating_mul(weighted_unit);
                let qualifies_compact = compact_caller
                    && c_inl >= min_callee_insts
                    && weighted_dup > effective_threshold
                    && !callee_has_varying_as0_ptr_arg(module, caller_id, cid);
                let qualifies_large_two_call = large_shader_mode
                    && (c_inl >= 4_000 || c_loops >= 20)
                    && weighted_dup > effective_threshold
                    && !callee_has_varying_as0_ptr_arg(module, caller_id, cid);
                if !qualifies_base && !qualifies_compact && !qualifies_large_two_call {
                    continue;
                }
                let dup_cost = if qualifies_base { raw_dup } else { weighted_dup };
                if best_step_a.is_none_or(|(best_dup, _, _, _)| dup_cost > best_dup) {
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
        let mut hot: Vec<(usize, bool, FuncId)> = metrics
            .reachable
            .iter()
            .filter_map(|&fid| {
                let eff = metrics.effective_calls.get(&fid).copied().unwrap_or(0);
                let inl = metrics.inlined_size.get(&fid).copied().unwrap_or(0);
                let loops = metrics.inlined_loops.get(&fid).copied().unwrap_or(0);
                let raw_dup = eff.saturating_sub(1).saturating_mul(inl);
                let base_hot = eff >= 2 && inl >= base_min_callee_insts && raw_dup > base_threshold;
                let weighted_unit = inl.saturating_add(loops.saturating_mul(loop_weight));
                let weighted_dup = eff.saturating_sub(1).saturating_mul(weighted_unit);
                let compact_hot = large_shader_mode
                    && eff >= 2
                    && inl >= min_callee_insts
                    && weighted_dup > effective_threshold;
                if base_hot || compact_hot {
                    let score = if base_hot { raw_dup } else { weighted_dup };
                    Some((score, base_hot, fid))
                } else {
                    None
                }
            })
            .collect();
        hot.sort_by_key(|a| std::cmp::Reverse(a.0));

        let best_a_dup = best_step_a.map_or(0, |(d, _, _, _)| d);
        let mut pulled_up = false;
        'hot_loop: for &(target_dup, target_base_hot, target_fid) in &hot {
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
                let parent_own = module.func(parent).inst_count();
                let target_eff = metrics.effective_calls.get(&target_fid).copied().unwrap_or(0);
                let target_inl = metrics.inlined_size.get(&target_fid).copied().unwrap_or(0);
                let target_loops = metrics.inlined_loops.get(&target_fid).copied().unwrap_or(0);
                let allow_large_two_call =
                    large_shader_mode && (target_inl >= 4_000 || target_loops >= 20);
                if !target_base_hot
                    && !allow_large_two_call
                    && (parent == kernel_id
                        || parent == chain_cur
                        || parent_own.saturating_add(w_own)
                            >= LARGE_SHADER_MAX_COMPACT_CALLER_INSTS)
                {
                    continue;
                }
                // Avoid wrapping a large entry/dispatcher function (e.g.
                // `integrator_shade_shadow`, `~3k` own insts) in a synthetic
                // state-machine loop + hundreds of Private scratch allocas just
                // to collapse 2 sibling cold paths (`effective_calls == 2`).
                // Only pull into a large outer LCA when the callee still has
                // heavy multiplicative fan-out (`eff >= 3` or `dup > 400k`),
                // or when in large-shader mode for a massive duplicated
                // evaluator (`>= 4k` LLVM insts or `>= 20` loops).
                if base_threshold >= 20_000
                    && !allow_large_two_call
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
                    if !target_base_hot
                        && (parent == kernel_id
                            || parent == chain_cur
                            || module.func(parent).inst_count()
                                >= LARGE_SHADER_MAX_COMPACT_CALLER_INSTS
                            || callee_has_varying_as0_ptr_arg(module, parent, w))
                    {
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

    let final_metrics = compute_call_graph_metrics(module, kernel_id);
    let after_inlined_insts = final_metrics
        .inlined_size
        .get(&kernel_id)
        .copied()
        .unwrap_or(0);
    let after_inlined_loops = final_metrics
        .inlined_loops
        .get(&kernel_id)
        .copied()
        .unwrap_or(0);
    Ok(MergeReport {
        kernel_name,
        before_inlined_insts,
        after_inlined_insts,
        before_inlined_loops,
        after_inlined_loops,
        unique_insts,
        merged_callees,
        inlined_wrappers,
        rerolled_groups,
    })
}

// ---------------------------------------------------------------------------
// Same-block repeated-call rerolling
// ---------------------------------------------------------------------------

const REROLL_MIN_GROUP: usize = 2;
const REROLL_MAX_GROUP: usize = 16;
const REROLL_MIN_CALLEE_INSTS: usize = 150;
const REROLL_MIN_NOINLINE_INSTS: usize = 80;
const REROLL_MAX_IN_LOOP_STORES: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CalleeEffect {
    /// Writes at most to local allocas and pointer parameters in `written_params`,
    /// never captures any pointer parameter, and has no volatile/atomic/sync side effects.
    WritesOnlyParams { written_params: u64 },
    /// Arbitrary memory writes, unknown external side effects, or parameter capture.
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PtrOrig {
    Bot,
    LocalAlloca,
    Params(u64),
    Other,
}

impl PtrOrig {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x,
            (Self::Other, _) | (_, Self::Other) => Self::Other,
            (Self::LocalAlloca, Self::LocalAlloca) => Self::LocalAlloca,
            (Self::Params(a), Self::Params(b)) => Self::Params(a | b),
            (Self::LocalAlloca, Self::Params(_)) | (Self::Params(_), Self::LocalAlloca) => {
                Self::Other
            }
        }
    }

    fn param_mask(self) -> u64 {
        match self {
            Self::Params(m) => m,
            _ => 0,
        }
    }
}

fn is_rerollable_val_ty(module: &PsbModule, ty: TypeId) -> bool {
    fn check(module: &PsbModule, ty: TypeId, depth: usize) -> bool {
        if depth > 6 {
            return false;
        }
        match module.ty(ty) {
            LlvmType::Integer(_)
            | LlvmType::Half
            | LlvmType::Float
            | LlvmType::Double => true,
            LlvmType::Vector { elem, .. } => matches!(
                module.ty(*elem),
                LlvmType::Integer(_) | LlvmType::Half | LlvmType::Float | LlvmType::Double
            ),
            LlvmType::Array { elem, .. } => {
                module.type_size_align(ty).0 <= 64 && check(module, *elem, depth + 1)
            }
            LlvmType::Struct { fields, .. } => {
                module.type_size_align(ty).0 <= 64
                    && fields.iter().all(|&f| check(module, f, depth + 1))
            }
            _ => false,
        }
    }
    check(module, ty, 0)
}

fn is_null_const(op: &Operand) -> bool {
    matches!(op, Operand::Const(Constant::Null(_)))
}

fn is_pure_math_or_noop_decl(module: &PsbModule, fid: FuncId) -> bool {
    let f = module.func(fid);
    if !f.is_declaration {
        return false;
    }
    let name = f.name.as_str();
    if name.starts_with("llvm.lifetime.")
        || name.starts_with("llvm.dbg.")
        || name == "llvm.assume"
        || name.starts_with("llvm.experimental.noalias.")
        || name.starts_with("llvm.invariant.")
        || name.starts_with("llvm.prefetch")
        || name.starts_with("llvm.var.annotation.")
    {
        return true;
    }
    let has_ptr_param = f
        .params
        .iter()
        .any(|p| module.ty(p.ty).is_pointer());
    if has_ptr_param || module.ty(f.ret_ty).is_pointer() {
        return false;
    }
    if name.starts_with("llvm.fabs.")
        || name.starts_with("llvm.fma.")
        || name.starts_with("llvm.fmuladd.")
        || name.starts_with("llvm.sqrt.")
        || name.starts_with("llvm.sin.")
        || name.starts_with("llvm.cos.")
        || name.starts_with("llvm.exp.")
        || name.starts_with("llvm.exp2.")
        || name.starts_with("llvm.exp10.")
        || name.starts_with("llvm.log.")
        || name.starts_with("llvm.log2.")
        || name.starts_with("llvm.log10.")
        || name.starts_with("llvm.pow.")
        || name.starts_with("llvm.powi.")
        || name.starts_with("llvm.floor.")
        || name.starts_with("llvm.ceil.")
        || name.starts_with("llvm.trunc.")
        || name.starts_with("llvm.round.")
        || name.starts_with("llvm.roundeven.")
        || name.starts_with("llvm.rint.")
        || name.starts_with("llvm.nearbyint.")
        || name.starts_with("llvm.minnum.")
        || name.starts_with("llvm.maxnum.")
        || name.starts_with("llvm.minimum.")
        || name.starts_with("llvm.maximum.")
        || name.starts_with("llvm.copysign.")
        || name.starts_with("llvm.abs.")
        || name.starts_with("llvm.smin.")
        || name.starts_with("llvm.smax.")
        || name.starts_with("llvm.umin.")
        || name.starts_with("llvm.umax.")
        || name.starts_with("llvm.fshl.")
        || name.starts_with("llvm.fshr.")
        || name.starts_with("llvm.ctpop.")
        || name.starts_with("llvm.ctlz.")
        || name.starts_with("llvm.cttz.")
        || name.starts_with("llvm.bitreverse.")
        || name.starts_with("llvm.bswap.")
        || name.starts_with("llvm.is.fpclass.")
        || name.starts_with("llvm.vector.reduce.")
    {
        return true;
    }
    if is_pure_metal_stdlib_decl(name) {
        return true;
    }
    false
}

/// Returns `true` only for known pure, side-effect-free, barrier-free,
/// lane-independent Metal stdlib math/bit/relational/geometric/conversion
/// declarations (`_ZN5metal...`, `_ZN5metal4fast...`, `_ZN5metal7precise...`).
///
/// Unknown `_ZN5metal*` declarations (such as `discard_fragment`, `dfdx`,
/// `dfdy`, `fwidth`, barriers, subgroup/quad ops, texture/raytracing ops,
/// mesh/object emitters, or logging) are rejected by default.
fn is_pure_metal_stdlib_decl(mangled: &str) -> bool {
    let Some(mut rest) = mangled.strip_prefix("_ZN5metal") else {
        return false;
    };
    if let Some(after_fast) = rest.strip_prefix("4fast") {
        rest = after_fast;
    } else if let Some(after_precise) = rest.strip_prefix("7precise") {
        rest = after_precise;
    }
    let digits_end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_end == 0 {
        return false;
    }
    let Ok(len) = rest[..digits_end].parse::<usize>() else {
        return false;
    };
    let after_len = &rest[digits_end..];
    if !after_len.is_ascii() || after_len.len() < len {
        return false;
    }
    let fn_name = &after_len[..len];
    let suffix = &after_len[len..];
    let valid_end = suffix.starts_with('E') || (fn_name == "as_type" && suffix.starts_with('I'));
    if !valid_end {
        return false;
    }
    matches!(
        fn_name,
        // Trig and inverse trig
        "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "atan2"
            | "sinpi"
            | "cospi"
            | "tanpi"
            | "asinpi"
            | "acospi"
            | "atanpi"
            | "atan2pi"
            // Hyperbolic
            | "sinh"
            | "cosh"
            | "tanh"
            | "asinh"
            | "acosh"
            | "atanh"
            // Exponential, logarithmic, power, roots
            | "exp"
            | "exp2"
            | "exp10"
            | "expm1"
            | "log"
            | "log2"
            | "log10"
            | "log1p"
            | "pow"
            | "powr"
            | "pown"
            | "sqrt"
            | "rsqrt"
            | "cbrt"
            | "hypot"
            | "ldexp"
            | "ilogb"
            | "divide"
            // Rounding, remainder, FP manipulation
            | "floor"
            | "ceil"
            | "round"
            | "rint"
            | "trunc"
            | "fract"
            | "fmod"
            | "remainder"
            | "copysign"
            | "fma"
            | "fdim"
            | "nextafter"
            // Abs, sign, clamp, mix, step, min, max, select
            | "abs"
            | "fabs"
            | "absdiff"
            | "sign"
            | "min"
            | "max"
            | "fmin"
            | "fmax"
            | "min3"
            | "max3"
            | "median3"
            | "clamp"
            | "saturate"
            | "mix"
            | "step"
            | "smoothstep"
            | "select"
            // Geometric / vector pure math
            | "dot"
            | "cross"
            | "length"
            | "length_squared"
            | "distance"
            | "distance_squared"
            | "normalize"
            | "faceforward"
            | "reflect"
            | "refract"
            // Relational / FP classification
            | "isfinite"
            | "isinf"
            | "isnan"
            | "isnormal"
            | "signbit"
            | "all"
            | "any"
            | "isequal"
            | "isnotequal"
            | "isgreater"
            | "isgreaterequal"
            | "isless"
            | "islessequal"
            | "islessgreater"
            | "isordered"
            | "isunordered"
            // Integer / bit manipulation / conversion
            | "popcount"
            | "clz"
            | "ctz"
            | "reverse_bits"
            | "rotate"
            | "extract_bits"
            | "insert_bits"
            | "mulhi"
            | "mad24"
            | "mul24"
            | "addsat"
            | "subsat"
            | "as_type"
    )
}

/// Returns `true` iff this is a standard non-atomic 4-arg `llvm.memcpy`/
/// `llvm.memmove`/`llvm.memset` whose `isvolatile` flag (`args[3]`) is a
/// constant zero (`false`).
fn is_non_volatile_mem_intrinsic(name: &str, args: &[Operand]) -> bool {
    if name.contains("atomic") || args.len() != 4 {
        return false;
    }
    args[3]
        .as_const()
        .and_then(Constant::as_u128)
        == Some(0)
}

fn is_pure_value_math_decl(module: &PsbModule, fid: FuncId) -> bool {
    let f = module.func(fid);
    if !f.is_declaration {
        return false;
    }
    let name = f.name.as_str();
    if name.starts_with("llvm.lifetime.")
        || name.starts_with("llvm.dbg.")
        || name == "llvm.assume"
        || name.starts_with("llvm.experimental.noalias.")
        || name.starts_with("llvm.invariant.")
        || name.starts_with("llvm.prefetch")
        || name.starts_with("llvm.var.annotation.")
    {
        return false;
    }
    is_pure_math_or_noop_decl(module, fid)
}

fn find_recursive_functions(
    metrics: &CallGraphMetrics,
) -> HashSet<FuncId> {
    let mut rec = HashSet::new();
    for &start in &metrics.reachable {
        let mut seen = HashSet::new();
        let mut stack: Vec<FuncId> = metrics
            .direct_calls
            .get(&start)
            .map(|m| m.keys().copied().collect())
            .unwrap_or_default();
        while let Some(u) = stack.pop() {
            if u == start {
                rec.insert(start);
                break;
            }
            if !seen.insert(u) {
                continue;
            }
            if let Some(callees) = metrics.direct_calls.get(&u) {
                for &c in callees.keys() {
                    stack.push(c);
                }
            }
        }
    }
    rec
}

fn analyze_callee_effects(
    module: &PsbModule,
    metrics: &CallGraphMetrics,
    recursive: &HashSet<FuncId>,
) -> HashMap<FuncId, CalleeEffect> {
    let mut effects: HashMap<FuncId, CalleeEffect> = HashMap::with_capacity(metrics.reachable.len());
    for &fid in &metrics.reachable {
        if recursive.contains(&fid) {
            effects.insert(fid, CalleeEffect::Unknown);
            continue;
        }
        let eff = summarize_single_callee(module, fid, &effects);
        effects.insert(fid, eff);
    }
    effects
}

fn summarize_single_callee(
    module: &PsbModule,
    fid: FuncId,
    callee_effects: &HashMap<FuncId, CalleeEffect>,
) -> CalleeEffect {
    let f = module.func(fid);
    if f.is_declaration || f.blocks.is_empty() {
        return CalleeEffect::Unknown;
    }

    // Track pointer provenance within `f`: LocalAlloca vs Params(mask) vs Other.
    let mut orig: HashMap<ValueId, PtrOrig> = HashMap::new();
    for (pi, p) in f.params.iter().enumerate() {
        if module.ty(p.ty).is_pointer() {
            let po = if pi < 64 {
                PtrOrig::Params(1u64 << pi)
            } else {
                PtrOrig::Other
            };
            orig.insert(p.value, po);
        }
    }
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let (Some(res), InstKind::Alloca { addrspace, .. }) = (inst.result, &inst.kind) {
                orig.insert(
                    res,
                    if *addrspace == 3 {
                        PtrOrig::Other
                    } else {
                        PtrOrig::LocalAlloca
                    },
                );
            }
        }
    }

    let lookup = |op: &Operand, map: &HashMap<ValueId, PtrOrig>| -> PtrOrig {
        match op {
            Operand::Value(v) => map.get(v).copied().unwrap_or(PtrOrig::Other),
            Operand::Const(Constant::Null(_) | Constant::Undef(_) | Constant::Poison(_)) => {
                PtrOrig::Bot
            }
            _ => PtrOrig::Other,
        }
    };

    let mut changed = true;
    while changed {
        changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                let Some(res) = inst.result else { continue };
                if !module.ty(f.value_ty(res)).is_pointer() {
                    continue;
                }
                let next = match &inst.kind {
                    InstKind::Alloca { .. } => continue,
                    InstKind::Gep { ptr, .. } | InstKind::Freeze { val: ptr, .. } => {
                        lookup(ptr, &orig)
                    }
                    InstKind::Cast {
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        val,
                        ..
                    } => lookup(val, &orig),
                    InstKind::Phi { incoming, .. } => {
                        let mut acc = PtrOrig::Bot;
                        for (op, _) in incoming {
                            acc = acc.join(lookup(op, &orig));
                        }
                        acc
                    }
                    InstKind::Select {
                        true_val,
                        false_val,
                        ..
                    } => lookup(true_val, &orig).join(lookup(false_val, &orig)),
                    _ => PtrOrig::Other,
                };
                if orig.get(&res).copied() != Some(next) {
                    orig.insert(res, next);
                    changed = true;
                }
            }
        }
    }

    let mut written_params: u64 = 0;

    for bb in &f.blocks {
        for inst in &bb.insts {
            match &inst.kind {
                InstKind::Load {
                    volatile,
                    atomic_ordering,
                    ..
                } => {
                    if *volatile || atomic_ordering.is_some() {
                        return CalleeEffect::Unknown;
                    }
                }
                InstKind::Store {
                    ptr,
                    val,
                    volatile,
                    atomic_ordering,
                    ..
                } => {
                    if *volatile || atomic_ordering.is_some() {
                        return CalleeEffect::Unknown;
                    }
                    if lookup(val, &orig).param_mask() != 0 {
                        return CalleeEffect::Unknown;
                    }
                    match lookup(ptr, &orig) {
                        PtrOrig::LocalAlloca | PtrOrig::Bot => {}
                        PtrOrig::Params(m) => written_params |= m,
                        PtrOrig::Other => return CalleeEffect::Unknown,
                    }
                }
                InstKind::AtomicRmw { .. } | InstKind::CmpXchg { .. } | InstKind::Fence { .. } => {
                    return CalleeEffect::Unknown;
                }
                InstKind::Cast { op, val, .. } => {
                    if !matches!(op, CastOp::BitCast | CastOp::AddrSpaceCast)
                        && lookup(val, &orig).param_mask() != 0
                    {
                        return CalleeEffect::Unknown;
                    }
                }
                InstKind::InsertValue { elem, .. } | InstKind::InsertElement { elem, .. } => {
                    if lookup(elem, &orig).param_mask() != 0 {
                        return CalleeEffect::Unknown;
                    }
                }
                InstKind::Call { callee, args, .. } => match callee {
                    Callee::Indirect(_) => return CalleeEffect::Unknown,
                    Callee::Direct(cid) => {
                        let target = module.func(*cid);
                        if !target.is_declaration {
                            let Some(CalleeEffect::WritesOnlyParams {
                                written_params: cw,
                            }) = callee_effects.get(cid).copied()
                            else {
                                return CalleeEffect::Unknown;
                            };
                            for (ai, arg) in args.iter().enumerate() {
                                if ai < 64 && (cw & (1u64 << ai)) != 0 {
                                    match lookup(arg, &orig) {
                                        PtrOrig::LocalAlloca | PtrOrig::Bot => {}
                                        PtrOrig::Params(m) => written_params |= m,
                                        PtrOrig::Other => return CalleeEffect::Unknown,
                                    }
                                }
                            }
                        } else if is_pure_math_or_noop_decl(module, *cid) {
                            // Pure math or lifetime/debug intrinsic: no memory write.
                        } else if (target.name.starts_with("llvm.memcpy.")
                            || target.name.starts_with("llvm.memmove."))
                            && is_non_volatile_mem_intrinsic(&target.name, args)
                        {
                            match lookup(&args[0], &orig) {
                                PtrOrig::LocalAlloca | PtrOrig::Bot => {}
                                PtrOrig::Params(m) => written_params |= m,
                                PtrOrig::Other => return CalleeEffect::Unknown,
                            }
                        } else if target.name.starts_with("llvm.memset.")
                            && is_non_volatile_mem_intrinsic(&target.name, args)
                        {
                            match lookup(&args[0], &orig) {
                                PtrOrig::LocalAlloca | PtrOrig::Bot => {}
                                PtrOrig::Params(m) => written_params |= m,
                                PtrOrig::Other => return CalleeEffect::Unknown,
                            }
                        } else {
                            return CalleeEffect::Unknown;
                        }
                    }
                },
                _ => {}
            }
        }
        if let Terminator::Ret(Some(op)) = &bb.term
            && lookup(op, &orig).param_mask() != 0
        {
            return CalleeEffect::Unknown;
        }
    }

    CalleeEffect::WritesOnlyParams { written_params }
}

struct CallerAllocaInfo {
    /// Maps each pointer SSA value derived strictly from a single non-shared
    /// `Alloca` (via `Gep`/`BitCast`/`AddrSpaceCast`/`Freeze`) to that `Alloca`.
    alloca_root: HashMap<ValueId, ValueId>,
    /// Local allocas whose address escapes or is used in complex ways.
    escaped: HashSet<ValueId>,
    /// Non-escaped, non-GEP'd local allocas that have exactly one non-volatile,
    /// non-atomic direct `Store` in the entire function (e.g. Clang's
    /// `llvm.var.annotation`-pinned kernel parameter allocas), mapped to
    /// `(store_bi, store_ii, store_ty, stored_val)`.
    single_store_val: HashMap<ValueId, (usize, usize, TypeId, Operand)>,
}

impl CallerAllocaInfo {
    fn compute(
        module: &PsbModule,
        func: &PsbFunction,
        effects: &HashMap<FuncId, CalleeEffect>,
    ) -> Self {
        let mut alloca_root: HashMap<ValueId, ValueId> = HashMap::new();
        let mut escaped: HashSet<ValueId> = HashSet::new();

        for bb in &func.blocks {
            for inst in &bb.insts {
                if let (Some(res), InstKind::Alloca { addrspace, .. }) = (inst.result, &inst.kind)
                    && *addrspace != 3
                {
                    alloca_root.insert(res, res);
                }
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for bb in &func.blocks {
                for inst in &bb.insts {
                    let Some(res) = inst.result else { continue };
                    if alloca_root.contains_key(&res) {
                        continue;
                    }
                    let src = match &inst.kind {
                        InstKind::Gep { ptr, .. } => ptr,
                        InstKind::Freeze { val, .. } => val,
                        InstKind::Cast {
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            val,
                            ..
                        } => val,
                        _ => continue,
                    };
                    if let Operand::Value(v) = src
                        && let Some(&root) = alloca_root.get(v)
                    {
                        alloca_root.insert(res, root);
                        changed = true;
                    }
                }
            }
        }

        let mark_op = |op: &Operand,
                       alloca_root: &HashMap<ValueId, ValueId>,
                       escaped: &mut HashSet<ValueId>| {
            if let Operand::Value(v) = op
                && let Some(&root) = alloca_root.get(v)
            {
                escaped.insert(root);
            }
        };

        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.kind {
                    InstKind::Alloca { .. }
                    | InstKind::Gep { .. }
                    | InstKind::Freeze { .. } => {}
                    InstKind::Cast { op, val, .. } => {
                        if !matches!(op, CastOp::BitCast | CastOp::AddrSpaceCast) {
                            mark_op(val, &alloca_root, &mut escaped);
                        }
                    }
                    InstKind::Load {
                        ptr,
                        volatile,
                        atomic_ordering,
                        ..
                    } => {
                        if *volatile || atomic_ordering.is_some() {
                            mark_op(ptr, &alloca_root, &mut escaped);
                        }
                    }
                    InstKind::Store {
                        ptr,
                        val,
                        volatile,
                        atomic_ordering,
                        ..
                    } => {
                        mark_op(val, &alloca_root, &mut escaped);
                        if *volatile || atomic_ordering.is_some() {
                            mark_op(ptr, &alloca_root, &mut escaped);
                        }
                    }
                    InstKind::Phi { incoming, .. } => {
                        for (op, _) in incoming {
                            mark_op(op, &alloca_root, &mut escaped);
                        }
                    }
                    InstKind::Select {
                        true_val,
                        false_val,
                        ..
                    } => {
                        mark_op(true_val, &alloca_root, &mut escaped);
                        mark_op(false_val, &alloca_root, &mut escaped);
                    }
                    InstKind::Call { callee, args, .. } => {
                        let safe_call = match callee {
                            Callee::Direct(cid) => {
                                let t = module.func(*cid);
                                if !t.is_declaration {
                                    matches!(
                                        effects.get(cid),
                                        Some(CalleeEffect::WritesOnlyParams { .. })
                                    )
                                } else {
                                    is_pure_math_or_noop_decl(module, *cid)
                                        || ((t.name.starts_with("llvm.memcpy.")
                                            || t.name.starts_with("llvm.memmove.")
                                            || t.name.starts_with("llvm.memset."))
                                            && is_non_volatile_mem_intrinsic(&t.name, args))
                                }
                            }
                            Callee::Indirect(_) => false,
                        };
                        if !safe_call {
                            for arg in args {
                                mark_op(arg, &alloca_root, &mut escaped);
                            }
                        }
                    }
                    _ => {
                        inst.kind.visit_operands(|op| {
                            mark_op(op, &alloca_root, &mut escaped);
                        });
                    }
                }
            }
            bb.term.visit_operands(|op| {
                mark_op(op, &alloca_root, &mut escaped);
            });
        }

        let mut disqual_single: HashSet<ValueId> = HashSet::new();
        let mut single_store: HashMap<ValueId, (usize, usize, TypeId, Operand)> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                match &inst.kind {
                    InstKind::Alloca { .. } => {}
                    InstKind::Gep { ptr, .. } => {
                        if let Operand::Value(v) = ptr
                            && let Some(&root) = alloca_root.get(v)
                        {
                            disqual_single.insert(root);
                        }
                    }
                    InstKind::Store {
                        ty,
                        ptr,
                        val,
                        volatile,
                        atomic_ordering,
                        ..
                    } => {
                        if let Operand::Value(v) = ptr
                            && let Some(&root) = alloca_root.get(v)
                        {
                            if *v != root
                                || *volatile
                                || atomic_ordering.is_some()
                                || single_store.contains_key(&root)
                            {
                                disqual_single.insert(root);
                            } else {
                                single_store.insert(root, (bi, ii, *ty, val.clone()));
                            }
                        }
                    }
                    InstKind::Call { callee, args, .. } => {
                        let is_meta_noop = match callee {
                            Callee::Direct(cid) => {
                                let t = module.func(*cid);
                                t.is_declaration
                                    && (t.name.starts_with("llvm.var.annotation.")
                                        || t.name.starts_with("llvm.lifetime.")
                                        || t.name.starts_with("llvm.dbg.")
                                        || t.name.starts_with("llvm.invariant."))
                            }
                            Callee::Indirect(_) => false,
                        };
                        if !is_meta_noop {
                            for arg in args {
                                if let Operand::Value(v) = arg
                                    && let Some(&root) = alloca_root.get(v)
                                {
                                    disqual_single.insert(root);
                                }
                            }
                        }
                    }
                    InstKind::Load { .. } | InstKind::Cast { .. } | InstKind::Freeze { .. } => {}
                    _ => {
                        inst.kind.visit_operands(|op| {
                            if let Operand::Value(v) = op
                                && let Some(&root) = alloca_root.get(v)
                            {
                                disqual_single.insert(root);
                            }
                        });
                    }
                }
            }
        }
        single_store.retain(|root, _| !escaped.contains(root) && !disqual_single.contains(root));

        Self {
            alloca_root,
            escaped,
            single_store_val: single_store,
        }
    }

    fn non_escaped_root(&self, op: &Operand) -> Option<ValueId> {
        let Operand::Value(v) = op else {
            return None;
        };
        let &root = self.alloca_root.get(v)?;
        if self.escaped.contains(&root) {
            None
        } else {
            Some(root)
        }
    }
}

struct InLoopStorePlan {
    pre_store_idx: usize,
    ptr: Operand,
    ty: TypeId,
    align: u32,
    vals: Vec<Operand>,
}

struct RerollGroupPlan {
    callee_id: FuncId,
    call_indices: Vec<usize>,
    pre_loop_indices: Vec<usize>,
    post_loop_indices: Vec<usize>,
    in_loop_stores: Vec<InLoopStorePlan>,
    removed_pre_indices: HashSet<usize>,
}

/// Reroll repeated independent calls to the same eligible callee inside a
/// single basic block (e.g. Cycles's 3-channel R/G/B `fresnel_iridescence_channel`
/// triples and repeated noise/cell helpers) into a compact N-iteration SSA loop.
///
/// Unlike state-machine call-site merging, same-block rerolling introduces zero
/// `PrivateScratch` allocas and emits a single canonical countable loop marked
/// `LoopControl::DONT_UNROLL` during SPIR-V emission so Mesa NIR keeps one copy
/// of the callee body.
pub fn reroll_same_block_calls(
    module: &mut PsbModule,
    kernel_id: FuncId,
) -> Result<usize, TranslateError> {
    let metrics = compute_call_graph_metrics(module, kernel_id);
    let recursive = find_recursive_functions(&metrics);
    let effects = analyze_callee_effects(module, &metrics, &recursive);

    let mut eligible: HashSet<FuncId> = HashSet::new();
    for &fid in &metrics.reachable {
        if recursive.contains(&fid) {
            continue;
        }
        let f = module.func(fid);
        if f.is_declaration || f.blocks.is_empty() {
            continue;
        }
        if !matches!(
            effects.get(&fid),
            Some(CalleeEffect::WritesOnlyParams { .. })
        ) {
            continue;
        }
        let inl = metrics.inlined_size.get(&fid).copied().unwrap_or(0);
        if !(inl >= REROLL_MIN_CALLEE_INSTS
            || (f.is_noinline && inl >= REROLL_MIN_NOINLINE_INSTS))
        {
            continue;
        }
        let ret_ok = matches!(module.ty(f.ret_ty), LlvmType::Void)
            || is_rerollable_val_ty(module, f.ret_ty);
        if !ret_ok {
            continue;
        }
        eligible.insert(fid);
    }

    if eligible.is_empty() {
        return Ok(0);
    }

    let i32_ty = module.get_or_intern_type(LlvmType::Integer(32));
    let i1_ty = module.get_or_intern_type(LlvmType::Integer(1));
    let mut total_rerolled = 0usize;

    for &caller_id in &metrics.reachable {
        let has_candidate = module.func(caller_id).blocks.iter().any(|bb| {
            let mut counts: HashMap<FuncId, usize> = HashMap::new();
            for inst in &bb.insts {
                if let InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } = &inst.kind
                    && eligible.contains(cid)
                {
                    let c = counts.entry(*cid).or_insert(0);
                    *c += 1;
                    if *c >= REROLL_MIN_GROUP {
                        return true;
                    }
                }
            }
            false
        });
        if !has_candidate {
            continue;
        }

        let mut alloca_info = CallerAllocaInfo::compute(module, module.func(caller_id), &effects);
        let mut func_changed = false;
        let mut bi = 0usize;
        while bi < module.func(caller_id).blocks.len() {
            if let Some(plan) =
                find_reroll_group_in_block(module, caller_id, bi, &eligible, &effects, &alloca_info)
            {
                apply_reroll_group(module, caller_id, bi, plan, i32_ty, i1_ty);
                total_rerolled += 1;
                func_changed = true;
                alloca_info = CallerAllocaInfo::compute(module, module.func(caller_id), &effects);
            } else {
                bi += 1;
            }
        }

        if func_changed {
            verify_function(module.func(caller_id))?;
        }
    }

    Ok(total_rerolled)
}

fn find_reroll_group_in_block(
    module: &PsbModule,
    caller_id: FuncId,
    bi: usize,
    eligible: &HashSet<FuncId>,
    effects: &HashMap<FuncId, CalleeEffect>,
    alloca_info: &CallerAllocaInfo,
) -> Option<RerollGroupPlan> {
    let func = module.func(caller_id);
    let bb = &func.blocks[bi];

    // Collect eligible calls grouped by callee in source order.
    let mut by_callee: Vec<(FuncId, Vec<usize>)> = Vec::new();
    let mut callee_pos: HashMap<FuncId, usize> = HashMap::new();
    for (ii, inst) in bb.insts.iter().enumerate() {
        if let InstKind::Call {
            callee: Callee::Direct(cid),
            ..
        } = &inst.kind
            && eligible.contains(cid)
            && *cid != caller_id
        {
            if let Some(&pos) = callee_pos.get(cid) {
                by_callee[pos].1.push(ii);
            } else {
                callee_pos.insert(*cid, by_callee.len());
                by_callee.push((*cid, vec![ii]));
            }
        }
    }

    for (callee_id, all_indices) in by_callee {
        if all_indices.len() < REROLL_MIN_GROUP {
            continue;
        }
        // Try maximal contiguous runs of calls to `callee_id` that share
        // identical pointer-typed arguments (bounded by `REROLL_MAX_GROUP`).
        let mut start = 0usize;
        while start + REROLL_MIN_GROUP <= all_indices.len() {
            let mut end = start + 1;
            while end < all_indices.len() && (end - start) < REROLL_MAX_GROUP {
                if calls_have_same_ptr_args(
                    module,
                    func,
                    alloca_info,
                    &bb.insts[all_indices[start]],
                    &bb.insts[all_indices[end]],
                    callee_id,
                ) {
                    end += 1;
                } else {
                    break;
                }
            }
            // Try the largest valid prefix of `all_indices[start..end]`.
            for len in (REROLL_MIN_GROUP..=(end - start)).rev() {
                let slice = &all_indices[start..start + len];
                if let Some(plan) = try_plan_reroll_group(
                    module,
                    func,
                    bb,
                    callee_id,
                    slice,
                    effects,
                    alloca_info,
                ) {
                    return Some(plan);
                }
            }
            start = end;
        }
    }
    None
}

fn strip_ptr_casts<'a>(
    func: &'a PsbFunction,
    alloca_info: &'a CallerAllocaInfo,
    mut op: &'a Operand,
) -> &'a Operand {
    let mut depth = 0usize;
    while depth < 8 {
        let Operand::Value(v) = op else {
            break;
        };
        let mut found = None;
        'outer: for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if inst.result == Some(*v) {
                    match &inst.kind {
                        InstKind::Cast {
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            val,
                            ..
                        }
                        | InstKind::Freeze { val, .. } => {
                            found = Some(val);
                        }
                        InstKind::Load {
                            ty,
                            ptr: Operand::Value(ap),
                            volatile: false,
                            atomic_ordering: None,
                            ..
                        } => {
                            if let Some((sbi, sii, sty, sval)) = alloca_info.single_store_val.get(ap)
                                && sty == ty
                                && ((*sbi == 0 && bi != 0) || (*sbi == bi && *sii < ii))
                            {
                                found = Some(sval);
                            }
                        }
                        _ => {}
                    }
                    break 'outer;
                }
            }
        }
        if let Some(next) = found {
            op = next;
            depth += 1;
        } else {
            break;
        }
    }
    op
}

fn calls_have_same_ptr_args(
    module: &PsbModule,
    caller: &PsbFunction,
    alloca_info: &CallerAllocaInfo,
    inst_a: &Inst,
    inst_b: &Inst,
    callee_id: FuncId,
) -> bool {
    let (
        InstKind::Call { args: args_a, .. },
        InstKind::Call { args: args_b, .. },
    ) = (&inst_a.kind, &inst_b.kind)
    else {
        return false;
    };
    if args_a.len() != args_b.len() {
        return false;
    }
    let callee = module.func(callee_id);
    if args_a.len() != callee.params.len() {
        return false;
    }
    for (ai, p) in callee.params.iter().enumerate() {
        if module.ty(p.ty).is_pointer()
            && strip_ptr_casts(caller, alloca_info, &args_a[ai])
                != strip_ptr_casts(caller, alloca_info, &args_b[ai])
        {
            return false;
        }
    }
    true
}

fn try_plan_reroll_group(
    module: &PsbModule,
    func: &PsbFunction,
    bb: &BasicBlock,
    callee_id: FuncId,
    call_indices: &[usize],
    effects: &HashMap<FuncId, CalleeEffect>,
    alloca_info: &CallerAllocaInfo,
) -> Option<RerollGroupPlan> {
    let n = call_indices.len();
    if !(REROLL_MIN_GROUP..=REROLL_MAX_GROUP).contains(&n) {
        return None;
    }
    let Some(CalleeEffect::WritesOnlyParams { written_params }) = effects.get(&callee_id).copied()
    else {
        return None;
    };
    let callee = module.func(callee_id);

    // Gather per-call args & check non-pointer varying arg types.
    let mut call_args: Vec<&[Operand]> = Vec::with_capacity(n);
    for &ci in call_indices {
        let InstKind::Call { args, .. } = &bb.insts[ci].kind else {
            return None;
        };
        if args.len() != callee.params.len() {
            return None;
        }
        call_args.push(args.as_slice());
    }

    let mut callee_passed_allocas: HashSet<ValueId> = HashSet::new();
    let mut callee_written_allocas: HashSet<ValueId> = HashSet::new();
    let mut callee_writes_non_local = false;

    for (ai, param) in callee.params.iter().enumerate() {
        let pty = param.ty;
        if module.ty(pty).is_pointer() {
            let arg0 = &call_args[0][ai];
            let canon0 = strip_ptr_casts(func, alloca_info, arg0);
            if call_args[1..]
                .iter()
                .any(|a| strip_ptr_casts(func, alloca_info, &a[ai]) != canon0)
            {
                return None;
            }
            if let Some(root) = alloca_info.non_escaped_root(arg0) {
                callee_passed_allocas.insert(root);
                if ai < 64 && (written_params & (1u64 << ai)) != 0 {
                    callee_written_allocas.insert(root);
                }
            } else if ai < 64 && (written_params & (1u64 << ai)) != 0 && !is_null_const(arg0) {
                callee_writes_non_local = true;
            }
        } else {
            let varies = call_args[1..].iter().any(|a| a[ai] != call_args[0][ai]);
            if varies && !is_rerollable_val_ty(module, pty) {
                return None;
            }
        }
    }

    // Match per-call `byval` setup stores to read-only passed non-escaped allocas.
    // Pattern: before each call `k`, `store ty %val_k, ptr %byval_ptr` with identical
    // `(ptr, ty, align)` where `ptr` is a read-only passed non-escaped local alloca.
    let mut in_loop_stores: Vec<InLoopStorePlan> = Vec::new();
    let mut matched_span_store_indices: HashSet<usize> = HashSet::new();
    let mut removed_pre_indices: HashSet<usize> = HashSet::new();
    let mut in_loop_store_allocas: HashSet<ValueId> = HashSet::new();

    if !callee_passed_allocas.is_empty() {
        // Scan interval (call_0..call_1) for candidate byval stores.
        let mut candidates: Vec<(usize, ValueId, Operand, TypeId, u32, Operand)> = Vec::new();
        for ii in (call_indices[0] + 1)..call_indices[1] {
            if let InstKind::Store {
                ty,
                ptr,
                val,
                align,
                volatile: false,
                atomic_ordering: None,
            } = &bb.insts[ii].kind
                && let Some(root) = alloca_info.non_escaped_root(ptr)
                && callee_passed_allocas.contains(&root)
                && !callee_written_allocas.contains(&root)
                && is_rerollable_val_ty(module, *ty)
            {
                candidates.push((ii, root, ptr.clone(), *ty, *align, val.clone()));
            }
        }

        // Deduplicate keys; only keep keys that occur once per interval (1..n)
        // and have a clean matching pre-store before `call_indices[0]`.
        let mut seen_keys: Vec<(Operand, TypeId, u32)> = Vec::new();
        for (idx1, root, ptr, ty, align, val1) in candidates {
            if in_loop_stores.len() >= REROLL_MAX_IN_LOOP_STORES {
                break;
            }
            let key = (ptr.clone(), ty, align);
            if seen_keys.contains(&key) {
                continue;
            }
            seen_keys.push(key);

            // Check interval 1 has only this one store to `root` (including any
            // GEP/bitcast derived from `root`).
            let count_in_1 = ((call_indices[0] + 1)..call_indices[1])
                .filter(|&ii| {
                    matches!(
                        &bb.insts[ii].kind,
                        InstKind::Store { ptr: p, .. }
                            if alloca_info.non_escaped_root(p) == Some(root)
                    )
                })
                .count();
            if count_in_1 != 1 {
                continue;
            }

            // Scan backward before `call_indices[0]` for matching `k == 0` store.
            let mut pre_match: Option<(usize, Operand)> = None;
            for ii in (0..call_indices[0]).rev() {
                match &bb.insts[ii].kind {
                    InstKind::Phi { .. }
                    | InstKind::AtomicRmw { .. }
                    | InstKind::CmpXchg { .. }
                    | InstKind::Fence { .. } => break,
                    InstKind::Call {
                        callee: Callee::Direct(cid),
                        ..
                    } if is_pure_value_math_decl(module, *cid) => {}
                    InstKind::Call { .. } => break,
                    InstKind::Load { ptr: lp, .. } => {
                        if alloca_info.non_escaped_root(lp) == Some(root) {
                            break;
                        }
                    }
                    InstKind::Store {
                        ty: st,
                        ptr: sp,
                        val: sv,
                        align: sa,
                        volatile: false,
                        atomic_ordering: None,
                    } if sp == &ptr && *st == ty && *sa == align => {
                        pre_match = Some((ii, sv.clone()));
                        break;
                    }
                    InstKind::Store { ptr: sp, .. } => {
                        if alloca_info.non_escaped_root(sp) == Some(root) {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let Some((pre_idx, val0)) = pre_match else {
                continue;
            };

            // Match intervals `k = 2..n`.
            let mut vals = Vec::with_capacity(n);
            vals.push(val0);
            vals.push(val1);
            let mut span_idxs = vec![idx1];
            let mut all_matched = true;
            for k in 2..n {
                let mut found: Option<(usize, Operand)> = None;
                let mut bad = false;
                for ii in (call_indices[k - 1] + 1)..call_indices[k] {
                    if let InstKind::Store {
                        ty: st,
                        ptr: sp,
                        val: sv,
                        align: sa,
                        volatile,
                        atomic_ordering,
                    } = &bb.insts[ii].kind
                        && alloca_info.non_escaped_root(sp) == Some(root)
                    {
                        if !*volatile
                            && atomic_ordering.is_none()
                            && sp == &ptr
                            && *st == ty
                            && *sa == align
                            && found.is_none()
                        {
                            found = Some((ii, sv.clone()));
                        } else {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    all_matched = false;
                    break;
                }
                if let Some((ik, vk)) = found {
                    span_idxs.push(ik);
                    vals.push(vk);
                } else {
                    all_matched = false;
                    break;
                }
            }

            if all_matched {
                removed_pre_indices.insert(pre_idx);
                for si in span_idxs {
                    matched_span_store_indices.insert(si);
                }
                in_loop_store_allocas.insert(root);
                in_loop_stores.push(InLoopStorePlan {
                    pre_store_idx: pre_idx,
                    ptr,
                    ty,
                    align,
                    vals,
                });
            }
        }
    }

    // Partition all intervening instructions in `(call_0 + 1)..call_{n-1}` into
    // `pre_loop` (independent of call results, hoisted before loop) and
    // `post_loop` (dependent on call results or stores to isolated local allocas,
    // sunk after loop).
    let call_idx_set: HashSet<usize> = call_indices.iter().copied().collect();
    let mut post_vals: HashSet<ValueId> = HashSet::new();
    for &ci in call_indices {
        if let Some(res) = bb.insts[ci].result {
            post_vals.insert(res);
        }
    }

    let mut pre_loop_indices: Vec<usize> = Vec::new();
    let mut post_loop_indices: Vec<usize> = Vec::new();
    let mut post_store_allocas: HashSet<ValueId> = HashSet::new();
    let mut hoisted_load_allocas: Vec<Option<ValueId>> = Vec::new();

    for ii in (call_indices[0] + 1)..call_indices[n - 1] {
        if call_idx_set.contains(&ii) || matched_span_store_indices.contains(&ii) {
            continue;
        }
        let inst = &bb.insts[ii];
        let mut uses_post = false;
        inst.kind.visit_operands(|op| {
            if let Operand::Value(v) = op
                && post_vals.contains(v)
            {
                uses_post = true;
            }
        });

        match &inst.kind {
            InstKind::BinOp { .. }
            | InstKind::UnOp { .. }
            | InstKind::Cast { .. }
            | InstKind::ICmp { .. }
            | InstKind::FCmp { .. }
            | InstKind::Select { .. }
            | InstKind::Gep { .. }
            | InstKind::ExtractElement { .. }
            | InstKind::InsertElement { .. }
            | InstKind::ShuffleVector { .. }
            | InstKind::ExtractValue { .. }
            | InstKind::InsertValue { .. }
            | InstKind::Freeze { .. } => {
                if uses_post {
                    post_loop_indices.push(ii);
                    if let Some(r) = inst.result {
                        post_vals.insert(r);
                    }
                } else {
                    pre_loop_indices.push(ii);
                }
            }
            InstKind::Call {
                callee: Callee::Direct(cid),
                ..
            } if is_pure_value_math_decl(module, *cid) => {
                if uses_post {
                    post_loop_indices.push(ii);
                    if let Some(r) = inst.result {
                        post_vals.insert(r);
                    }
                } else {
                    pre_loop_indices.push(ii);
                }
            }
            InstKind::Load {
                ptr,
                volatile: false,
                atomic_ordering: None,
                ..
            } => {
                if uses_post {
                    return None;
                }
                let load_root = alloca_info.non_escaped_root(ptr);
                if let Some(root) = load_root {
                    if callee_written_allocas.contains(&root)
                        || in_loop_store_allocas.contains(&root)
                        || post_store_allocas.contains(&root)
                    {
                        return None;
                    }
                } else if callee_writes_non_local {
                    return None;
                }
                hoisted_load_allocas.push(load_root);
                pre_loop_indices.push(ii);
            }
            InstKind::Store {
                ptr,
                volatile: false,
                atomic_ordering: None,
                ..
            } => {
                let root = alloca_info.non_escaped_root(ptr)?;
                if callee_passed_allocas.contains(&root)
                    || in_loop_store_allocas.contains(&root)
                {
                    return None;
                }
                post_store_allocas.insert(root);
                post_loop_indices.push(ii);
            }
            _ => return None,
        }
    }

    // Verify no hoisted load reads an alloca written by any sunk post-loop store.
    for lr in hoisted_load_allocas {
        if let Some(root) = lr
            && post_store_allocas.contains(&root)
        {
            return None;
        }
    }

    // Verify no call argument depends on any call result or post-loop instruction.
    for args in &call_args {
        for arg in *args {
            if let Operand::Value(v) = arg
                && post_vals.contains(v)
            {
                return None;
            }
        }
    }

    // Verify no `in_loop_store` ptr or value depends on any post-loop value.
    for ils in &in_loop_stores {
        if let Operand::Value(v) = &ils.ptr
            && post_vals.contains(v)
        {
            return None;
        }
        for val in &ils.vals {
            if let Operand::Value(v) = val
                && post_vals.contains(v)
            {
                return None;
            }
        }
        // Sanity check that `pre_store_idx` is still before `call_indices[0]`.
        if ils.pre_store_idx >= call_indices[0] {
            return None;
        }
    }

    Some(RerollGroupPlan {
        callee_id,
        call_indices: call_indices.to_vec(),
        pre_loop_indices,
        post_loop_indices,
        in_loop_stores,
        removed_pre_indices,
    })
}

fn apply_reroll_group(
    module: &mut PsbModule,
    caller_id: FuncId,
    bi: usize,
    plan: RerollGroupPlan,
    i32_ty: TypeId,
    i1_ty: TypeId,
) {
    let callee_fn_ty = module.func(plan.callee_id).fn_ty;
    let callee_ret_ty = module.func(plan.callee_id).ret_ty;
    let callee_param_tys: Vec<TypeId> = module
        .func(plan.callee_id)
        .params
        .iter()
        .map(|p| p.ty)
        .collect();
    let callee_param_is_ptr: Vec<bool> = callee_param_tys
        .iter()
        .map(|&pty| module.ty(pty).is_pointer())
        .collect();
    let ret_is_void = matches!(module.ty(callee_ret_ty), LlvmType::Void);

    let caller = module.func_mut(caller_id);
    let orig_bb_id = caller.blocks[bi].id;
    let orig_insts = std::mem::take(&mut caller.blocks[bi].insts);
    let orig_term = std::mem::replace(&mut caller.blocks[bi].term, Terminator::Unreachable);

    let n = plan.call_indices.len();
    let first_call = plan.call_indices[0];
    let last_call = plan.call_indices[n - 1];

    // Collect per-call args, results, and arg_aligns from `orig_insts`.
    let mut call_args: Vec<Vec<Operand>> = Vec::with_capacity(n);
    let mut call_results: Vec<Option<ValueId>> = Vec::with_capacity(n);
    let mut merged_aligns = [u32::MAX; 2];
    for &ci in &plan.call_indices {
        let InstKind::Call {
            args, arg_aligns, ..
        } = &orig_insts[ci].kind
        else {
            unreachable!();
        };
        call_args.push(args.clone());
        call_results.push(orig_insts[ci].result);
        for k in 0..2 {
            merged_aligns[k] = merged_aligns[k].min(arg_aligns[k]);
        }
    }
    for a in &mut merged_aligns {
        if *a == u32::MAX {
            *a = 0;
        }
    }

    // Build preheader instructions: `0..first_call` (minus matched `k == 0` byval stores)
    // followed by `pre_loop_indices` in original order.
    let mut pre_insts: Vec<Inst> =
        Vec::with_capacity(first_call + plan.pre_loop_indices.len());
    for (ii, inst) in orig_insts.iter().enumerate().take(first_call) {
        if !plan.removed_pre_indices.contains(&ii) {
            pre_insts.push(inst.clone());
        }
    }
    for &ii in &plan.pre_loop_indices {
        pre_insts.push(orig_insts[ii].clone());
    }

    // Build exit block instructions: `post_loop_indices` followed by `(last_call + 1)..`.
    let mut exit_insts: Vec<Inst> =
        Vec::with_capacity(plan.post_loop_indices.len() + orig_insts.len() - last_call);
    for &ii in &plan.post_loop_indices {
        exit_insts.push(orig_insts[ii].clone());
    }
    for inst in orig_insts.into_iter().skip(last_call + 1) {
        exit_insts.push(inst);
    }

    let loop_hdr_id = BlockId(caller.blocks.len() as u32);
    let exit_bb_id = BlockId((caller.blocks.len() + 1) as u32);

    // Install `pre_insts` back into `caller.blocks[bi]` BEFORE updating Phi
    // incoming edges so self-loop Phis in `orig_bb_id` also get `orig_bb_id -> exit_bb_id`.
    caller.blocks[bi].insts = pre_insts;
    caller.blocks[bi].term = Terminator::Br(loop_hdr_id);

    // Update all existing Phi incoming references `orig_bb_id -> exit_bb_id`
    // before pushing `loop_hdr` (whose Phis intentionally reference `orig_bb_id`).
    for bb in &mut caller.blocks {
        for inst in &mut bb.insts {
            if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                for (_, inc_bb) in incoming.iter_mut() {
                    if *inc_bb == orig_bb_id {
                        *inc_bb = exit_bb_id;
                    }
                }
            }
        }
    }

    // Allocate loop SSA values.
    let iter_phi = caller.alloc_value(i32_ty);
    let next_iter = caller.alloc_value(i32_ty);

    let mut loop_insts: Vec<Inst> = Vec::new();
    // 1. Loop counter Phi.
    loop_insts.push(Inst {
        result: Some(iter_phi),
        kind: InstKind::Phi {
            ty: i32_ty,
            incoming: vec![
                (
                    Operand::Const(Constant::Int {
                        ty: i32_ty,
                        value: 0,
                    }),
                    orig_bb_id,
                ),
                (Operand::Value(next_iter), loop_hdr_id),
            ],
        },
    });

    // 2. Result accumulator Phis for iterations `0..(n - 1)` whose results are used.
    let mut acc_phis: Vec<Option<ValueId>> = vec![None; n.saturating_sub(1)];
    if !ret_is_void {
        for k in 0..(n - 1) {
            if let Some(orig_res) = call_results[k] {
                let acc = caller.alloc_value(callee_ret_ty);
                acc_phis[k] = Some(acc);
                loop_insts.push(Inst {
                    result: Some(acc),
                    kind: InstKind::Phi {
                        ty: callee_ret_ty,
                        incoming: vec![
                            (Operand::Const(Constant::Undef(callee_ret_ty)), orig_bb_id),
                            (Operand::Value(orig_res), loop_hdr_id),
                        ],
                    },
                });
            }
        }
    }

    // 3. Emit `cmp_k = (iter == k)` once for each `k in 0..(n - 1)`.
    let mut cmps: Vec<ValueId> = Vec::with_capacity(n.saturating_sub(1));
    for k in 0..(n - 1) {
        let cmp_v = caller.alloc_value(i1_ty);
        loop_insts.push(Inst {
            result: Some(cmp_v),
            kind: InstKind::ICmp {
                pred: ICmpPred::Eq,
                ty: i1_ty,
                lhs: Operand::Value(iter_phi),
                rhs: Operand::Const(Constant::Int {
                    ty: i32_ty,
                    value: k as u128,
                }),
            },
        });
        cmps.push(cmp_v);
    }

    // Helper to build a Select chain over `vals[0..n]` using `cmps`.
    let build_select_chain = |caller: &mut PsbFunction,
                              loop_insts: &mut Vec<Inst>,
                              ty: TypeId,
                              vals: &[Operand],
                              cmps: &[ValueId]|
     -> Operand {
        if vals.iter().all(|v| v == &vals[0]) {
            return vals[0].clone();
        }
        // Shortcut: `i32` argument equal to `[0, 1, ..., n-1]` uses `iter_phi` directly.
        if ty == i32_ty
            && vals.iter().enumerate().all(|(k, op)| {
                matches!(op, Operand::Const(Constant::Int { value, .. }) if *value == k as u128)
            })
        {
            return Operand::Value(iter_phi);
        }
        let mut cur = vals[n - 1].clone();
        for k in (0..(n - 1)).rev() {
            if vals[k] == cur {
                continue;
            }
            let sel = caller.alloc_value(ty);
            loop_insts.push(Inst {
                result: Some(sel),
                kind: InstKind::Select {
                    ty,
                    cond: Operand::Value(cmps[k]),
                    true_val: vals[k].clone(),
                    false_val: cur,
                },
            });
            cur = Operand::Value(sel);
        }
        cur
    };

    // 4. Select varying non-pointer call arguments (pointer arguments are
    // canonicalized to `call_args[0][ai]`, which dominates the loop).
    let mut loop_args: Vec<Operand> = Vec::with_capacity(callee_param_tys.len());
    for (ai, &pty) in callee_param_tys.iter().enumerate() {
        if callee_param_is_ptr[ai] {
            loop_args.push(call_args[0][ai].clone());
        } else {
            let col: Vec<Operand> = call_args.iter().map(|a| a[ai].clone()).collect();
            let arg_op = build_select_chain(caller, &mut loop_insts, pty, &col, &cmps);
            loop_args.push(arg_op);
        }
    }

    // 5. Emit matched `in_loop_stores` (`byval` copies) right before the Call.
    for ils in &plan.in_loop_stores {
        let val_op = build_select_chain(caller, &mut loop_insts, ils.ty, &ils.vals, &cmps);
        loop_insts.push(Inst {
            result: None,
            kind: InstKind::Store {
                ty: ils.ty,
                ptr: ils.ptr.clone(),
                val: val_op,
                align: ils.align,
                volatile: false,
                atomic_ordering: None,
            },
        });
    }

    // 6. Emit the single shared Call.
    let any_res_used = !ret_is_void && call_results.iter().any(Option::is_some);
    let call_res_val = if any_res_used {
        Some(call_results[n - 1].unwrap_or_else(|| caller.alloc_value(callee_ret_ty)))
    } else {
        None
    };
    loop_insts.push(Inst {
        result: call_res_val,
        kind: InstKind::Call {
            callee: Callee::Direct(plan.callee_id),
            fn_ty: callee_fn_ty,
            ret_ty: callee_ret_ty,
            args: loop_args,
            arg_aligns: merged_aligns,
            is_tail: false,
        },
    });

    // 7. Capture iteration `0..(n - 1)` results into their original SSA ValueIds.
    if let Some(crv) = call_res_val {
        for k in 0..(n - 1) {
            if let (Some(orig_res), Some(acc)) = (call_results[k], acc_phis[k]) {
                loop_insts.push(Inst {
                    result: Some(orig_res),
                    kind: InstKind::Select {
                        ty: callee_ret_ty,
                        cond: Operand::Value(cmps[k]),
                        true_val: Operand::Value(crv),
                        false_val: Operand::Value(acc),
                    },
                });
            }
        }
    }

    // 8. Loop increment and exit condition.
    loop_insts.push(Inst {
        result: Some(next_iter),
        kind: InstKind::BinOp {
            op: BinOp::Add,
            ty: i32_ty,
            lhs: Operand::Value(iter_phi),
            rhs: Operand::Const(Constant::Int {
                ty: i32_ty,
                value: 1,
            }),
            flags: 0,
        },
    });
    let done_cmp = caller.alloc_value(i1_ty);
    loop_insts.push(Inst {
        result: Some(done_cmp),
        kind: InstKind::ICmp {
            pred: ICmpPred::Eq,
            ty: i1_ty,
            lhs: Operand::Value(next_iter),
            rhs: Operand::Const(Constant::Int {
                ty: i32_ty,
                value: n as u128,
            }),
        },
    });

    // Append loop header and exit blocks (preheader was already installed above).
    caller.blocks.push(BasicBlock {
        id: loop_hdr_id,
        insts: loop_insts,
        term: Terminator::CondBr {
            cond: Operand::Value(done_cmp),
            true_bb: exit_bb_id,
            false_bb: loop_hdr_id,
        },
    });
    caller.blocks.push(BasicBlock {
        id: exit_bb_id,
        insts: exit_insts,
        term: orig_term,
    });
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

    // Hoist static allocas (and pure constant-index GEPs / bitcasts derived
    // solely from function parameters or hoisted allocas) from old entry block
    // (BlockId(2)) to new entry BlockId(0). Keeping pure entry pointer
    // derivations in BlockId(0) guarantees they dominate the dispatch loop,
    // preventing SSA demotion from spilling PrivateScratch pointers into
    // entry allocas (which would taint `readonly.rs` and reject `ShaderData`
    // scratch splitting).
    let mut entry_dom_vals: HashSet<ValueId> = func.params.iter().map(|p| p.value).collect();
    let mut hoisted = Vec::new();
    let mut kept = Vec::new();
    for inst in std::mem::take(&mut func.blocks[2].insts) {
        let can_hoist = match &inst.kind {
            InstKind::Alloca {
                count: Operand::Const(_),
                ..
            } => true,
            InstKind::Gep { ptr, indices, .. } => {
                let base_ok = match ptr {
                    Operand::Const(_) => true,
                    Operand::Value(v) => entry_dom_vals.contains(v),
                    _ => false,
                };
                base_ok && indices.iter().all(|ix| matches!(ix, Operand::Const(_)))
            }
            InstKind::Cast {
                op: CastOp::BitCast,
                val,
                ..
            } => match val {
                Operand::Const(_) => true,
                Operand::Value(v) => entry_dom_vals.contains(v),
                _ => false,
            },
            _ => false,
        };
        if can_hoist {
            if let Some(res) = inst.result {
                entry_dom_vals.insert(res);
            }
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
    // Any argument that is identical across all call sites of `cid` and already
    // dominates `BlockId(1)` (constants, function parameters, or hoisted
    // BlockId(0) allocas/GEPs) is forwarded directly without an entry alloca,
    // avoiding unnecessary scratch slots and PrivateScratch pointer escapes.
    let mut callee_call_bb: BTreeMap<FuncId, BlockId> = BTreeMap::new();
    let mut callee_arg_slots: BTreeMap<FuncId, Vec<Option<ValueId>>> = BTreeMap::new();
    let mut callee_res_slot: BTreeMap<FuncId, Option<ValueId>> = BTreeMap::new();

    for (&cid, &(fn_ty, ref param_tys, ret_ty)) in &target_sigs {
        let is_meta = &target_param_is_meta[&cid];
        let mut invariant_args: Vec<Option<Operand>> = vec![None; param_tys.len()];
        for (pi, inv_slot) in invariant_args.iter_mut().enumerate() {
            if is_meta[pi] {
                continue;
            }
            let mut common: Option<&Operand> = None;
            let mut all_same = true;
            for site in sites.iter().filter(|s| s.callee == cid) {
                let Some(arg) = site.args.get(pi) else {
                    all_same = false;
                    break;
                };
                match common {
                    None => common = Some(arg),
                    Some(prev) if prev == arg => {}
                    Some(_) => {
                        all_same = false;
                        break;
                    }
                }
            }
            if all_same
                && let Some(op) = common
                && match op {
                    Operand::Const(_) => true,
                    Operand::Value(v) => entry_dom_vals.contains(v),
                    _ => false,
                }
            {
                *inv_slot = Some(op.clone());
            }
        }

        let mut arg_slots = Vec::with_capacity(param_tys.len());
        for (pi, &pty) in param_tys.iter().enumerate() {
            if is_meta[pi] || invariant_args[pi].is_some() {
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
            if let Some(ref inv_op) = invariant_args[pi] {
                loaded_args.push(inv_op.clone());
            } else if let Some(slot) = arg_slots[pi] {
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
