use std::collections::{BTreeSet, HashMap};

use super::{Substitution, operand_values};
use crate::ir::{
    BlockId, Dominance, Function, Instruction, InstructionKind, Operand, Terminator, Type, ValueId,
    instruction_operands, terminator_operands,
};

/// Promote non-escaping scalar and vector `LocalVariable` allocations to SSA
/// values with pruned phi insertion.
///
/// Aggregate locals (`Array`, `Matrix`, `Struct`) are intentionally left in
/// `Function` memory to avoid scalarizing large arrays and inflating register
/// pressure.
pub(super) fn run(function: &mut Function) -> bool {
    if function.blocks.is_empty() {
        return false;
    }

    let block_count = function.blocks.len();
    let block_index: HashMap<BlockId, usize> = function
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, block)| (block.id, idx))
        .collect();

    // Build CFG successors (deduplicated per block) and predecessors (all blocks
    // for verifier-exact phi inputs, plus reachability from entry).
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); block_count];
    let mut all_preds: Vec<BTreeSet<BlockId>> = vec![BTreeSet::new(); block_count];
    for (idx, block) in function.blocks.iter().enumerate() {
        match block.terminator {
            Terminator::Branch(target) => {
                if let Some(&target_idx) = block_index.get(&target) {
                    succs[idx].push(target);
                    all_preds[target_idx].insert(block.id);
                }
            }
            Terminator::CondBranch {
                true_block,
                false_block,
                ..
            } => {
                if let Some(&target_idx) = block_index.get(&true_block) {
                    succs[idx].push(true_block);
                    all_preds[target_idx].insert(block.id);
                }
                if false_block != true_block
                    && let Some(&target_idx) = block_index.get(&false_block)
                {
                    succs[idx].push(false_block);
                    all_preds[target_idx].insert(block.id);
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    // Do not promote when the entry block has incoming CFG edges.
    if !all_preds[0].is_empty() {
        return false;
    }

    // Reachability from blocks[0].
    let entry = function.blocks[0].id;
    let mut reachable = vec![false; block_count];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(idx) = stack.pop() {
        for &succ in &succs[idx] {
            let succ_idx = block_index[&succ];
            if !reachable[succ_idx] {
                reachable[succ_idx] = true;
                stack.push(succ_idx);
            }
        }
    }

    // Step 1: Collect candidate scalar/vector LocalVariables defined in reachable blocks.
    struct LocalInfo {
        var: ValueId,
        ty: Type,
        eligible: bool,
        def_blocks: BTreeSet<usize>,
        load_blocks: BTreeSet<usize>,
        /// Blocks where a load of this local precedes any store to it.
        use_before_def: BTreeSet<usize>,
        /// Whether any load/store occurred in the current block scan.
        has_store: bool,
        has_load: bool,
    }

    let mut locals: Vec<LocalInfo> = Vec::new();
    let mut local_by_var: HashMap<ValueId, usize> = HashMap::new();
    for (b_idx, block) in function.blocks.iter().enumerate() {
        if !reachable[b_idx] {
            continue;
        }
        for inst in &block.instructions {
            if let (Some(var), InstructionKind::LocalVariable { ty }) = (inst.result, &inst.kind)
                && is_promotable_type(ty)
            {
                let id = locals.len();
                locals.push(LocalInfo {
                    var,
                    ty: ty.clone(),
                    eligible: true,
                    def_blocks: BTreeSet::new(),
                    load_blocks: BTreeSet::new(),
                    use_before_def: BTreeSet::new(),
                    has_store: false,
                    has_load: false,
                });
                local_by_var.insert(var, id);
            }
        }
    }
    if locals.is_empty() {
        return false;
    }

    // Step 2: Check all uses across ALL blocks (including unreachable blocks).
    for (b_idx, block) in function.blocks.iter().enumerate() {
        let is_reach = reachable[b_idx];
        let mut stored_in_block: BTreeSet<usize> = BTreeSet::new();
        for inst in &block.instructions {
            match &inst.kind {
                InstructionKind::Load {
                    pointer: Operand::Value(ptr),
                } if local_by_var.contains_key(ptr) => {
                    let id = local_by_var[ptr];
                    if !is_reach {
                        locals[id].eligible = false;
                    } else if locals[id].eligible {
                        locals[id].has_load = true;
                        locals[id].load_blocks.insert(b_idx);
                        if !stored_in_block.contains(&id) {
                            locals[id].use_before_def.insert(b_idx);
                        }
                    }
                    continue;
                }
                InstructionKind::Store {
                    pointer: Operand::Value(ptr),
                    value,
                } if local_by_var.contains_key(ptr) => {
                    let id = local_by_var[ptr];
                    if !is_reach {
                        locals[id].eligible = false;
                    } else if locals[id].eligible {
                        locals[id].has_store = true;
                        locals[id].def_blocks.insert(b_idx);
                        stored_in_block.insert(id);
                    }
                    // Check if the stored value itself references any candidate local.
                    operand_values(value, &mut |v| {
                        if let Some(&other) = local_by_var.get(&v) {
                            locals[other].eligible = false;
                        }
                    });
                    continue;
                }
                _ => {}
            }
            for op in instruction_operands(&inst.kind) {
                operand_values(op, &mut |v| {
                    if let Some(&id) = local_by_var.get(&v) {
                        locals[id].eligible = false;
                    }
                });
            }
        }
        for op in terminator_operands(&block.terminator) {
            operand_values(op, &mut |v| {
                if let Some(&id) = local_by_var.get(&v) {
                    locals[id].eligible = false;
                }
            });
        }
    }

    // Compact to eligible locals only.
    let mut promoted: Vec<LocalInfo> = Vec::new();
    let mut var_to_promoted: HashMap<ValueId, usize> = HashMap::new();
    for info in locals {
        if info.eligible {
            let idx = promoted.len();
            var_to_promoted.insert(info.var, idx);
            promoted.push(info);
        }
    }
    if promoted.is_empty() {
        return false;
    }

    // Classify locals:
    // - Zero stores or zero loads: no phis needed.
    // - Single-block local where no load precedes the first store (killed before
    //   any read in that block): never live across block boundaries or loop
    //   iterations, so no phis needed.
    // - Remaining locals need multi-block pruned SSA phi placement.
    let mut needs_phi_placement: Vec<usize> = Vec::new();
    for (idx, info) in promoted.iter().enumerate() {
        if !info.has_store || !info.has_load {
            continue;
        }
        let single_block_killed = info.def_blocks.len() == 1
            && info.load_blocks.len() == 1
            && info.def_blocks == info.load_blocks
            && info.use_before_def.is_empty();
        if !single_block_killed {
            needs_phi_placement.push(idx);
        }
    }

    // Fast path: no local requires dominance/phi placement.
    if needs_phi_placement.is_empty() {
        let mut substitution = Substitution::default();
        for (b_idx, block) in function.blocks.iter_mut().enumerate() {
            if !reachable[b_idx] {
                continue;
            }
            let mut current: HashMap<usize, Operand> = HashMap::new();
            block.instructions.retain(|inst| match &inst.kind {
                InstructionKind::LocalVariable { .. }
                    if inst
                        .result
                        .is_some_and(|v| var_to_promoted.contains_key(&v)) =>
                {
                    false
                }
                InstructionKind::Store {
                    pointer: Operand::Value(ptr),
                    value,
                } if var_to_promoted.contains_key(ptr) => {
                    let id = var_to_promoted[ptr];
                    if promoted[id].has_load {
                        let mut val = value.clone();
                        substitution.resolve(&mut val);
                        current.insert(id, val);
                    }
                    false
                }
                InstructionKind::Load {
                    pointer: Operand::Value(ptr),
                } if var_to_promoted.contains_key(ptr) => {
                    let id = var_to_promoted[ptr];
                    if let Some(res) = inst.result {
                        let val = current
                            .get(&id)
                            .cloned()
                            .unwrap_or_else(|| Operand::Undef(promoted[id].ty.clone()));
                        substitution.insert(res, val);
                    }
                    false
                }
                _ => true,
            });
        }
        substitution.apply(function);
        return true;
    }

    // Step 3: Build dominance tree and dominance frontiers over reachable blocks.
    let mut reach_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for (idx, block) in function.blocks.iter().enumerate() {
        if !reachable[idx] {
            continue;
        }
        let preds: Vec<BlockId> = all_preds[idx]
            .iter()
            .copied()
            .filter(|pred| reachable[block_index[pred]])
            .collect();
        reach_preds.insert(block.id, preds);
    }
    let dom = Dominance::new(&[entry], &reach_preds);

    // Deterministic dominator-tree children ordered by function.blocks order.
    let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); block_count];
    for (idx, block) in function.blocks.iter().enumerate() {
        if !reachable[idx] {
            continue;
        }
        if let Some(idom) = dom.immediate(block.id) {
            dom_children[block_index[&idom]].push(idx);
        }
    }

    // Cooper-Harvey-Kennedy dominance frontiers.
    let mut df: Vec<Vec<usize>> = vec![Vec::new(); block_count];
    for (b_idx, block) in function.blocks.iter().enumerate() {
        if !reachable[b_idx] {
            continue;
        }
        let preds = &reach_preds[&block.id];
        if preds.len() < 2 {
            continue;
        }
        let Some(idom_b) = dom.immediate(block.id) else {
            continue;
        };
        for &pred in preds {
            let mut runner = pred;
            while runner != idom_b {
                let r_idx = block_index[&runner];
                if !df[r_idx].contains(&b_idx) {
                    df[r_idx].push(b_idx);
                }
                match dom.immediate(runner) {
                    Some(next) => runner = next,
                    None => break,
                }
            }
        }
    }

    // Step 4: Pruned phi placement for multi-block locals.
    struct PendingPhi {
        local_id: usize,
        value: ValueId,
        incomings: Vec<(BlockId, Operand)>,
    }
    let mut block_phis: Vec<Vec<PendingPhi>> = (0..block_count).map(|_| Vec::new()).collect();
    // Generation-stamped scratch arrays reused across locals so phi placement
    // avoids O(locals * blocks) allocations on large inlined shaders.
    let mut live_in_stamp = vec![0u32; block_count];
    let mut has_phi_stamp = vec![0u32; block_count];
    let mut queued_stamp = vec![0u32; block_count];
    let mut live_worklist: Vec<usize> = Vec::new();
    let mut worklist: Vec<usize> = Vec::new();

    for (gen_idx, &local_id) in needs_phi_placement.iter().enumerate() {
        let stamp = (gen_idx as u32) + 1;
        let info = &promoted[local_id];

        // Backward liveness: a block needs a phi only if this local is live-in.
        live_worklist.clear();
        for &b in &info.use_before_def {
            live_in_stamp[b] = stamp;
            live_worklist.push(b);
        }
        while let Some(b_idx) = live_worklist.pop() {
            let b_id = function.blocks[b_idx].id;
            for &pred in &reach_preds[&b_id] {
                let p_idx = block_index[&pred];
                if !info.def_blocks.contains(&p_idx) && live_in_stamp[p_idx] != stamp {
                    live_in_stamp[p_idx] = stamp;
                    live_worklist.push(p_idx);
                }
            }
        }

        // Iterated dominance frontier worklist.
        worklist.clear();
        for &b in &info.def_blocks {
            queued_stamp[b] = stamp;
            worklist.push(b);
        }
        while let Some(b_idx) = worklist.pop() {
            for &y_idx in &df[b_idx] {
                if live_in_stamp[y_idx] == stamp && has_phi_stamp[y_idx] != stamp {
                    has_phi_stamp[y_idx] = stamp;
                    let phi_val = ValueId(function.values.len() as u32);
                    function.values.push(info.ty.clone());
                    block_phis[y_idx].push(PendingPhi {
                        local_id,
                        value: phi_val,
                        incomings: Vec::with_capacity(all_preds[y_idx].len()),
                    });
                    if queued_stamp[y_idx] != stamp {
                        queued_stamp[y_idx] = stamp;
                        worklist.push(y_idx);
                    }
                }
            }
        }
    }

    // Step 5: Iterative dominator-tree DFS renaming across all promoted locals.
    let mut stacks: Vec<Vec<Operand>> = promoted
        .iter()
        .map(|info| vec![Operand::Undef(info.ty.clone())])
        .collect();
    let mut substitution = Substitution::default();

    enum Frame {
        Enter(usize),
        Leave(Vec<usize>),
    }
    let mut dfs = vec![Frame::Enter(0)];
    while let Some(frame) = dfs.pop() {
        match frame {
            Frame::Leave(pushed) => {
                for local_id in pushed {
                    stacks[local_id].pop();
                }
            }
            Frame::Enter(b_idx) => {
                let mut pushed = Vec::new();
                for phi in &block_phis[b_idx] {
                    stacks[phi.local_id].push(Operand::Value(phi.value));
                    pushed.push(phi.local_id);
                }

                let block = &mut function.blocks[b_idx];
                let block_id = block.id;
                block.instructions.retain(|inst| match &inst.kind {
                    InstructionKind::LocalVariable { .. }
                        if inst
                            .result
                            .is_some_and(|v| var_to_promoted.contains_key(&v)) =>
                    {
                        false
                    }
                    InstructionKind::Store {
                        pointer: Operand::Value(ptr),
                        value,
                    } if var_to_promoted.contains_key(ptr) => {
                        let id = var_to_promoted[ptr];
                        if promoted[id].has_load {
                            let mut val = value.clone();
                            substitution.resolve(&mut val);
                            stacks[id].push(val);
                            pushed.push(id);
                        }
                        false
                    }
                    InstructionKind::Load {
                        pointer: Operand::Value(ptr),
                    } if var_to_promoted.contains_key(ptr) => {
                        let id = var_to_promoted[ptr];
                        if let Some(res) = inst.result {
                            let current = stacks[id]
                                .last()
                                .expect("stack initialized with Undef")
                                .clone();
                            substitution.insert(res, current);
                        }
                        false
                    }
                    _ => true,
                });

                for &succ in &succs[b_idx] {
                    let succ_idx = block_index[&succ];
                    for phi in &mut block_phis[succ_idx] {
                        let incoming = stacks[phi.local_id]
                            .last()
                            .expect("stack initialized with Undef")
                            .clone();
                        phi.incomings.push((block_id, incoming));
                    }
                }

                dfs.push(Frame::Leave(pushed));
                for &child in dom_children[b_idx].iter().rev() {
                    dfs.push(Frame::Enter(child));
                }
            }
        }
    }

    // Step 6: Prepend newly created phis (including Undef for any unreachable
    // predecessor so IR verification passes even before RemoveUnreachableBlocks).
    for (b_idx, phis) in block_phis.into_iter().enumerate() {
        if phis.is_empty() {
            continue;
        }
        let unreachable_preds: Vec<BlockId> = all_preds[b_idx]
            .iter()
            .copied()
            .filter(|pred| !reachable[block_index[pred]])
            .collect();
        let mut new_instructions = Vec::with_capacity(phis.len());
        for mut phi in phis {
            for &unreach in &unreachable_preds {
                phi.incomings
                    .push((unreach, Operand::Undef(promoted[phi.local_id].ty.clone())));
            }
            new_instructions.push(Instruction {
                result: Some(phi.value),
                kind: InstructionKind::Phi {
                    incomings: phi.incomings,
                },
            });
        }
        function.blocks[b_idx]
            .instructions
            .splice(0..0, new_instructions);
    }

    substitution.apply(function);
    true
}

fn is_promotable_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Bool | Type::Int { .. } | Type::Float { .. } | Type::Vector { .. }
    )
}
