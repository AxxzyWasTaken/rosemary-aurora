//! Sound interprocedural read-only `PhysicalStorageBuffer` pointer analysis.
//!
//! Identifies PSB pointer SSA values that are provably never written through
//! any alias during kernel execution so `emit_psb_raw_load` can emit a
//! `NonWritable`-decorated `Block` wrapper struct (`OpConvertUToPtr` ->
//! `OpAccessChain` -> `OpLoad`), enabling Mesa NIR's `ACCESS_NON_WRITEABLE` ->
//! `ACCESS_CAN_REORDER` -> `load_global_constant` -> `load_constant_agx`, CSE,
//! loop-invariant hoisting, and spill rematerialization (`can_remat_load`).
//!
//! Two-phase soundness guarantee:
//! 1. **May-derivation / taint phase** (conservative over-approximation): tracks
//!    which candidate `noalias` kernel pointer parameters *may* flow into any
//!    pointer value or `PrivateScratch` slot. Any write (`Store`, `AtomicRmw`,
//!    `CmpXchg`, `memcpy`/`memmove`/`memset` destination), integer escape
//!    (`PtrToInt`), non-private memory escape, overlapping non-pointer read, or
//!    unknown external call taints the candidate root. `addrspace(2)` pointers
//!    are unconditionally read-only by Metal/LLVM address-space contract.
//! 2. **Must-be-readonly phase** (conservative under-approximation): propagates
//!    `RoState::{Bot, ReadOnly, Writable}` across `KernelPlan::contexts` and
//!    `PrivateScratch` pointer slots (such as Cycles's `MetalKernelContext`).
//!    Any merge with a writable pointer (`Phi`, `Select`, multi-call-site
//!    helper parameter, or overwritten scratch slot) drops to `Writable`.
//!    Loading a pointer *from* PSB memory yields `Writable` unless the loaded
//!    pointer type itself is `addrspace(2)`.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::super::ir::{
    Callee, CastOp, Constant, InstKind, LlvmType, Operand, PsbFunction, PsbModule, Terminator,
    TypeId, ValueId,
};
use super::super::provenance::{FuncContext, FuncProvenance, Provenance};
use super::memory::compute_const_gep_bytes;
use super::{callee_context, is_noop_intrinsic, ptr_prov};

/// Per-kernel verified read-only PSB pointer values.
#[derive(Default)]
pub(super) struct ReadOnlyPlan {
    pub readonly_values: HashMap<FuncContext, HashSet<ValueId>>,
}

impl ReadOnlyPlan {
    pub(super) fn is_readonly_operand(&self, ctx: &FuncContext, op: &Operand) -> bool {
        match op {
            Operand::Value(v) => self
                .readonly_values
                .get(ctx)
                .is_some_and(|set| set.contains(v)),
            _ => false,
        }
    }

    pub(super) fn build(
        module: &PsbModule,
        all_provs: &BTreeMap<FuncContext, FuncProvenance>,
        root: &FuncContext,
        contexts_postorder: &[FuncContext],
    ) -> Self {
        let root_func = module.func(root.func);
        let mut always_ro_mask: u64 = 0;
        let mut noalias_cand_mask: u64 = 0;
        for (pi, p) in root_func.params.iter().enumerate() {
            if pi >= 64 {
                break;
            }
            if let LlvmType::Pointer { addrspace } = *module.ty(p.ty) {
                if addrspace == 2 {
                    always_ro_mask |= 1u64 << pi;
                } else if addrspace != 3 && p.attrs.noalias {
                    noalias_cand_mask |= 1u64 << pi;
                }
            }
        }

        // Also check whether any reachable function mentions `addrspace(2)` pointers
        // or is an immutable `RosemaryIft` dispatcher (`dispatch_triangle`/`dispatch_aabb`).
        let has_any_as2 = always_ro_mask != 0
            || contexts_postorder.iter().any(|ctx| {
                let f = module.func(ctx.func);
                f.values
                    .iter()
                    .any(|&tid| matches!(module.ty(tid), LlvmType::Pointer { addrspace: 2 }))
            });
        let has_ift_dispatch = contexts_postorder
            .iter()
            .any(|ctx| is_ift_dispatch_func(&module.func(ctx.func).name));

        if !has_any_as2 && noalias_cand_mask == 0 && !has_ift_dispatch {
            return Self::default();
        }

        // Precompute local PrivateScratch/TypedLocal pointer origins per context.
        let origins: HashMap<FuncContext, HashMap<ValueId, LocalOrigin>> = contexts_postorder
            .iter()
            .map(|ctx| {
                let fp = all_provs.get(ctx);
                (ctx.clone(), compute_local_origins(module, ctx, fp))
            })
            .collect();

        // Phase 1: Prove which `noalias` candidate roots are never written or escaped,
        // and compute the per-context escaped `SlotRoot` sets for `LocalOrigin::Other`.
        let (tainted, escaped_roots) = if noalias_cand_mask != 0 {
            let (t, esc) = run_may_taint_phase(
                module,
                all_provs,
                root,
                contexts_postorder,
                &origins,
                noalias_cand_mask,
            );
            (t, Some(esc))
        } else {
            (0, None)
        };

        let verified_ro_mask = always_ro_mask | (noalias_cand_mask & !tainted);
        if verified_ro_mask == 0 && !has_any_as2 && !has_ift_dispatch {
            if std::env::var_os("ROSEMARY_DEBUG_READONLY").is_some() {
                eprintln!(
                    "readonly_plan {}: always_as2={:#x} noalias_cand={:#x} tainted={:#x} verified=0x0 ro_values=0",
                    root_func.name, always_ro_mask, noalias_cand_mask, tainted
                );
            }
            return Self::default();
        }

        // Phase 2: Propagate must-be-readonly across values and PrivateScratch slots.
        let readonly_values = run_must_readonly_phase(
            module,
            all_provs,
            root,
            contexts_postorder,
            &origins,
            verified_ro_mask,
            escaped_roots.as_ref(),
        );

        if std::env::var_os("ROSEMARY_DEBUG_READONLY").is_some() {
            let total_ro: usize = readonly_values.values().map(HashSet::len).sum();
            eprintln!(
                "readonly_plan {}: always_as2={:#x} noalias_cand={:#x} tainted={:#x} verified={:#x} ro_values={}",
                root_func.name, always_ro_mask, noalias_cand_mask, tainted, verified_ro_mask, total_ro
            );
        }

        Self { readonly_values }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum SlotRoot {
    Alloca(ValueId),
    Param(usize),
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum LocalOrigin {
    Bot,
    Root(SlotRoot, Option<i64>),
    Multi(Vec<SlotRoot>),
    /// Opaque private pointer (e.g. loaded from memory or returned by a call),
    /// possibly joined via `Phi`/`Select` with known roots. Can only alias
    /// escaped `SlotRoot`s plus the explicitly tracked roots in this vector.
    Other(Vec<SlotRoot>),
}

impl LocalOrigin {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x.clone(),
            (Self::Other(a), Self::Other(b)) => {
                let mut out = a.clone();
                for r in b {
                    if !out.contains(r) {
                        out.push(*r);
                    }
                }
                Self::Other(out)
            }
            (Self::Other(a), Self::Root(r, _)) | (Self::Root(r, _), Self::Other(a)) => {
                let mut out = a.clone();
                if !out.contains(r) {
                    out.push(*r);
                }
                Self::Other(out)
            }
            (Self::Other(a), Self::Multi(b)) | (Self::Multi(b), Self::Other(a)) => {
                let mut out = a.clone();
                for r in b {
                    if !out.contains(r) {
                        out.push(*r);
                    }
                }
                Self::Other(out)
            }
            (Self::Root(r1, o1), Self::Root(r2, o2)) => {
                if r1 == r2 {
                    Self::Root(*r1, if o1 == o2 { *o1 } else { None })
                } else {
                    Self::Multi(vec![*r1, *r2])
                }
            }
            (Self::Multi(rs), Self::Root(r, _)) | (Self::Root(r, _), Self::Multi(rs)) => {
                let mut out = rs.clone();
                if !out.contains(r) {
                    out.push(*r);
                }
                Self::Multi(out)
            }
            (Self::Multi(a), Self::Multi(b)) => {
                let mut out = a.clone();
                for r in b {
                    if !out.contains(r) {
                        out.push(*r);
                    }
                }
                Self::Multi(out)
            }
        }
    }

    fn for_each_root(&self, mut f: impl FnMut(SlotRoot)) {
        match self {
            Self::Root(r, _) => f(*r),
            Self::Multi(rs) | Self::Other(rs) => {
                for &r in rs {
                    f(r);
                }
            }
            Self::Bot => {}
        }
    }
}

fn is_null_or_undef_const(op: &Operand) -> bool {
    matches!(
        op,
        Operand::Const(Constant::Null(_) | Constant::Undef(_) | Constant::Poison(_))
    )
}

fn const_gep_offset(module: &PsbModule, elem_ty: TypeId, indices: &[Operand]) -> Option<i64> {
    let mut consts = Vec::with_capacity(indices.len());
    for idx in indices {
        consts.push(idx.as_const()?.clone());
    }
    Some(compute_const_gep_bytes(module, elem_ty, &consts))
}

fn compute_local_origins(
    module: &PsbModule,
    ctx: &FuncContext,
    fp: Option<&FuncProvenance>,
) -> HashMap<ValueId, LocalOrigin> {
    let func = module.func(ctx.func);
    let mut orig: HashMap<ValueId, LocalOrigin> = HashMap::new();

    for (pi, p) in func.params.iter().enumerate() {
        let is_priv = ctx
            .param_provs
            .get(pi)
            .copied()
            .unwrap_or(Provenance::Unknown)
            .is_private();
        if is_priv {
            orig.insert(p.value, LocalOrigin::Root(SlotRoot::Param(pi), Some(0)));
        }
    }

    for bb in &func.blocks {
        for inst in &bb.insts {
            if let (Some(res), InstKind::Alloca { addrspace, .. }) = (inst.result, &inst.kind)
                && *addrspace != 3
            {
                orig.insert(res, LocalOrigin::Root(SlotRoot::Alloca(res), Some(0)));
            }
        }
    }

    let lookup = |op: &Operand, map: &HashMap<ValueId, LocalOrigin>| -> LocalOrigin {
        match op {
            Operand::Value(v) => map
                .get(v)
                .cloned()
                .unwrap_or_else(|| LocalOrigin::Other(Vec::new())),
            _ => LocalOrigin::Other(Vec::new()),
        }
    };

    let mut changed = true;
    while changed {
        changed = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                let Some(res) = inst.result else { continue };
                let is_priv_res = fp.is_some_and(|f| {
                    f.value_prov
                        .get(&res)
                        .copied()
                        .unwrap_or(Provenance::Unknown)
                        .is_private()
                });
                if !is_priv_res {
                    continue;
                }
                let next = match &inst.kind {
                    InstKind::Alloca { .. } => continue,
                    InstKind::Gep {
                        elem_ty,
                        ptr,
                        indices,
                        ..
                    } => {
                        let base = lookup(ptr, &orig);
                        let delta = const_gep_offset(module, *elem_ty, indices);
                        match (base, delta) {
                            (LocalOrigin::Root(r, Some(off)), Some(d)) => {
                                LocalOrigin::Root(r, Some(off.wrapping_add(d)))
                            }
                            (LocalOrigin::Root(r, _), _) => LocalOrigin::Root(r, None),
                            (LocalOrigin::Multi(rs), _) => LocalOrigin::Multi(rs),
                            (LocalOrigin::Bot, _) => LocalOrigin::Bot,
                            (LocalOrigin::Other(rs), _) => LocalOrigin::Other(rs),
                        }
                    }
                    InstKind::Cast {
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        val,
                        ..
                    }
                    | InstKind::Freeze { val, .. } => lookup(val, &orig),
                    InstKind::Phi { incoming, .. } => {
                        let mut acc = LocalOrigin::Bot;
                        for (op, _) in incoming {
                            if is_null_or_undef_const(op) {
                                continue;
                            }
                            acc = acc.join(&lookup(op, &orig));
                        }
                        acc
                    }
                    InstKind::Select {
                        true_val,
                        false_val,
                        ..
                    } => {
                        let mut acc = LocalOrigin::Bot;
                        for op in [true_val, false_val] {
                            if is_null_or_undef_const(op) {
                                continue;
                            }
                            acc = acc.join(&lookup(op, &orig));
                        }
                        acc
                    }
                    _ => LocalOrigin::Other(Vec::new()),
                };
                if orig.get(&res) != Some(&next) {
                    orig.insert(res, next);
                    changed = true;
                }
            }
        }
    }

    orig
}

fn is_readonly_intrinsic(name: &str) -> bool {
    is_noop_intrinsic(name)
        || name.starts_with("llvm.prefetch")
        || name.starts_with("llvm.invariant.")
}

/// Returns true for Rosemary's generated MetalRT IFT dispatchers
/// (`__rosemary_rt::dispatch_triangle` / `__rosemary_rt::dispatch_aabb`), whose
/// `ift_bda` argument points to host-populated, shader-immutable `RosemaryIft`.
fn is_ift_dispatch_func(name: &str) -> bool {
    name.starts_with("_ZN13__rosemary_rt17dispatch_triangle")
        || name.starts_with("_ZN13__rosemary_rt13dispatch_aabb")
}

fn ift_bda_param_value(module: &PsbModule, func: &PsbFunction) -> Option<ValueId> {
    if !is_ift_dispatch_func(&func.name) {
        return None;
    }
    // Signature: ([sret ptr,] i32 rq, i64 ift_bda, ...)
    let idx = if func
        .params
        .first()
        .is_some_and(|p| module.ty(p.ty).is_pointer())
    {
        2
    } else {
        1
    };
    let p = func.params.get(idx)?;
    matches!(module.ty(p.ty), LlvmType::Integer(64)).then_some(p.value)
}

const MAX_TRACKED_OFFSETS_PER_ROOT: usize = 64;
const MAX_NON_PTR_RANGES_PER_ROOT: usize = 32;

#[derive(Default)]
struct MayCtxState {
    val_may: HashMap<ValueId, u64>,
    slot_may: HashMap<(SlotRoot, Option<i64>), u64>,
    /// Slots written locally in this context (or by its callees) — kept
    /// separate from incoming caller slots so multi-offset call sites never
    /// ping-pong offsets back and forth across iterations.
    written_slot_may: HashMap<(SlotRoot, Option<i64>), u64>,
    root_escaped: HashSet<SlotRoot>,
    ret_may: u64,
}

impl MayCtxState {
    fn op_may(&self, op: &Operand) -> u64 {
        match op {
            Operand::Value(v) => self.val_may.get(v).copied().unwrap_or(0),
            _ => 0,
        }
    }

    fn or_val(&mut self, v: ValueId, mask: u64) -> bool {
        if mask == 0 {
            return false;
        }
        let e = self.val_may.entry(v).or_insert(0);
        let next = *e | mask;
        if next != *e {
            *e = next;
            true
        } else {
            false
        }
    }

    fn or_slot_in(
        map: &mut HashMap<(SlotRoot, Option<i64>), u64>,
        root: SlotRoot,
        off: Option<i64>,
        mask: u64,
    ) -> bool {
        if mask == 0 {
            return false;
        }
        let eff_off = if off.is_some()
            && !map.contains_key(&(root, off))
            && map
                .keys()
                .filter(|&&(r, o)| r == root && o.is_some())
                .count()
                >= MAX_TRACKED_OFFSETS_PER_ROOT
        {
            None
        } else {
            off
        };
        let e = map.entry((root, eff_off)).or_insert(0);
        let next = *e | mask;
        if next != *e {
            *e = next;
            true
        } else {
            false
        }
    }

    fn or_incoming_slot(&mut self, root: SlotRoot, off: Option<i64>, mask: u64) -> bool {
        Self::or_slot_in(&mut self.slot_may, root, off, mask)
    }

    fn or_written_slot(&mut self, root: SlotRoot, off: Option<i64>, mask: u64) -> bool {
        let a = Self::or_slot_in(&mut self.slot_may, root, off, mask);
        let b = Self::or_slot_in(&mut self.written_slot_may, root, off, mask);
        a || b
    }

    fn all_slots_for_root(&self, root: SlotRoot) -> u64 {
        let mut acc = 0u64;
        for (&(r, _), &m) in &self.slot_may {
            if r == root {
                acc |= m;
            }
        }
        acc
    }

    fn overlapping_slots(&self, root: SlotRoot, off: i64, size: i64) -> u64 {
        let mut acc = self.slot_may.get(&(root, None)).copied().unwrap_or(0);
        let end = off.saturating_add(size.max(1));
        for (&(r, slot_off), &m) in &self.slot_may {
            if r == root
                && let Some(so) = slot_off
                && off < so.saturating_add(8)
                && end > so
            {
                acc |= m;
            }
        }
        acc
    }

    fn escaped_slots_in_func(&self) -> u64 {
        self.root_escaped
            .iter()
            .fold(0u64, |acc, &r| acc | self.all_slots_for_root(r))
    }

    fn other_slots(&self, extra_roots: &[SlotRoot]) -> u64 {
        extra_roots
            .iter()
            .fold(self.escaped_slots_in_func(), |acc, &r| {
                acc | self.all_slots_for_root(r)
            })
    }
}

fn run_may_taint_phase(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    root: &FuncContext,
    contexts_postorder: &[FuncContext],
    origins: &HashMap<FuncContext, HashMap<ValueId, LocalOrigin>>,
    cand_mask: u64,
) -> (u64, HashMap<FuncContext, HashSet<SlotRoot>>) {
    let mut states: HashMap<FuncContext, MayCtxState> = contexts_postorder
        .iter()
        .map(|c| (c.clone(), MayCtxState::default()))
        .collect();

    // Seed candidate root params in the entry kernel context.
    if let Some(root_st) = states.get_mut(root) {
        let rf = module.func(root.func);
        for (pi, p) in rf.params.iter().enumerate() {
            if pi < 64 && (cand_mask & (1u64 << pi)) != 0 {
                root_st.val_may.insert(p.value, 1u64 << pi);
            }
        }
    }

    let mut tainted: u64 = 0;
    let mut changed = true;

    while changed {
        changed = false;
        // Iterate callers before callees for fast convergence.
        for ctx in contexts_postorder.iter().rev() {
            let func = module.func(ctx.func);
            let Some(fp) = all_provs.get(ctx) else {
                continue;
            };
            let orig_map = &origins[ctx];

            // Collect outgoing call updates to apply after borrowing `states[ctx]`.
            let mut callee_param_updates: Vec<(FuncContext, ValueId, u64)> = Vec::new();
            let mut callee_slot_updates: Vec<(FuncContext, SlotRoot, Option<i64>, u64)> =
                Vec::new();
            let mut callee_root_escapes: Vec<(FuncContext, SlotRoot)> = Vec::new();
            let mut call_ret_reads: Vec<(FuncContext, Option<ValueId>)> = Vec::new();
            let mut call_back_slots: Vec<(FuncContext, usize, LocalOrigin)> = Vec::new();

            {
                let st = states.get_mut(ctx).unwrap();
                let op_orig = |op: &Operand| -> LocalOrigin {
                    match op {
                        Operand::Value(v) => orig_map
                            .get(v)
                            .cloned()
                            .unwrap_or_else(|| LocalOrigin::Other(Vec::new())),
                        _ => LocalOrigin::Other(Vec::new()),
                    }
                };

                for bb in &func.blocks {
                    for inst in &bb.insts {
                        match &inst.kind {
                            InstKind::Gep { ptr, .. } => {
                                if let Some(res) = inst.result {
                                    let m = st.op_may(ptr);
                                    if st.or_val(res, m) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Freeze { val, .. } => {
                                if let Some(res) = inst.result {
                                    let m = st.op_may(val);
                                    if st.or_val(res, m) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Cast { op, val, .. } => {
                                let m = st.op_may(val);
                                match op {
                                    CastOp::BitCast | CastOp::AddrSpaceCast => {
                                        if let Some(res) = inst.result
                                            && st.or_val(res, m)
                                        {
                                            changed = true;
                                        }
                                    }
                                    _ => {
                                        // PtrToInt or any other cast escapes the pointer.
                                        if (tainted | m) != tainted {
                                            tainted |= m;
                                            changed = true;
                                        }
                                        if ptr_prov(module, val, fp).is_private() {
                                            op_orig(val).for_each_root(|r| {
                                                if st.root_escaped.insert(r) {
                                                    changed = true;
                                                }
                                            });
                                        }
                                    }
                                }
                            }
                            InstKind::Phi { incoming, .. } => {
                                if let Some(res) = inst.result {
                                    let mut m = 0u64;
                                    for (op, _) in incoming {
                                        m |= st.op_may(op);
                                    }
                                    if st.or_val(res, m) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Select {
                                true_val,
                                false_val,
                                ..
                            } => {
                                if let Some(res) = inst.result {
                                    let m = st.op_may(true_val) | st.op_may(false_val);
                                    if st.or_val(res, m) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::InsertValue { elem, .. }
                            | InstKind::InsertElement { elem, .. } => {
                                let m = st.op_may(elem);
                                if (tainted | m) != tainted {
                                    tainted |= m;
                                    changed = true;
                                }
                                if ptr_prov(module, elem, fp).is_private() {
                                    op_orig(elem).for_each_root(|r| {
                                        if st.root_escaped.insert(r) {
                                            changed = true;
                                        }
                                    });
                                }
                            }
                            InstKind::Load { ty, ptr, .. } => {
                                if ptr_prov(module, ptr, fp).is_private() {
                                    let is_ptr = module.ty(*ty).is_pointer();
                                    let load_sz = module.type_size_align(*ty).0.max(1) as i64;
                                    let slot_m = match op_orig(ptr) {
                                        LocalOrigin::Root(r, Some(off)) => {
                                            if is_ptr {
                                                st.overlapping_slots(r, off, 8)
                                            } else {
                                                st.overlapping_slots(r, off, load_sz)
                                            }
                                        }
                                        LocalOrigin::Root(r, None) => st.all_slots_for_root(r),
                                        LocalOrigin::Multi(rs) => rs
                                            .iter()
                                            .fold(0u64, |a, &r| a | st.all_slots_for_root(r)),
                                        LocalOrigin::Other(rs) => st.other_slots(&rs),
                                        LocalOrigin::Bot => 0,
                                    };
                                    if is_ptr {
                                        if let Some(res) = inst.result
                                            && st.or_val(res, slot_m)
                                        {
                                            changed = true;
                                        }
                                    } else if (tainted | slot_m) != tainted {
                                        // Type-punned non-pointer read of a slot containing a
                                        // candidate pointer: conservatively taint it.
                                        tainted |= slot_m;
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Store { val, ptr, .. } => {
                                // Writing through a pointer that may derive from a candidate root
                                // immediately disqualifies that root.
                                let pm = st.op_may(ptr);
                                if (tainted | pm) != tainted {
                                    tainted |= pm;
                                    changed = true;
                                }
                                // Track candidate root pointers stored into memory.
                                let vm = st.op_may(val);
                                if vm != 0 {
                                    if ptr_prov(module, ptr, fp).is_private() {
                                        match op_orig(ptr) {
                                            LocalOrigin::Root(r, off) => {
                                                if st.or_written_slot(r, off, vm) {
                                                    changed = true;
                                                }
                                            }
                                            LocalOrigin::Multi(rs) => {
                                                for r in rs {
                                                    if st.or_written_slot(r, None, vm) {
                                                        changed = true;
                                                    }
                                                }
                                            }
                                            LocalOrigin::Other(_) | LocalOrigin::Bot => {
                                                if (tainted | vm) != tainted {
                                                    tainted |= vm;
                                                    changed = true;
                                                }
                                            }
                                        }
                                    } else if (tainted | vm) != tainted {
                                        // Stored into PSB / Workgroup memory -> escaped!
                                        tainted |= vm;
                                        changed = true;
                                    }
                                }
                                // Storing the address of a PrivateScratch alloca/param itself
                                // escapes whatever candidate roots are held inside it.
                                if ptr_prov(module, val, fp).is_private() {
                                    op_orig(val).for_each_root(|r| {
                                        if st.root_escaped.insert(r) {
                                            changed = true;
                                        }
                                    });
                                }
                            }
                            InstKind::AtomicRmw { ptr, val, .. } => {
                                let m = st.op_may(ptr) | st.op_may(val);
                                if (tainted | m) != tainted {
                                    tainted |= m;
                                    changed = true;
                                }
                                if ptr_prov(module, val, fp).is_private() {
                                    op_orig(val).for_each_root(|r| {
                                        if st.root_escaped.insert(r) {
                                            changed = true;
                                        }
                                    });
                                }
                            }
                            InstKind::CmpXchg {
                                ptr, cmp, new_val, ..
                            } => {
                                let m = st.op_may(ptr) | st.op_may(cmp) | st.op_may(new_val);
                                if (tainted | m) != tainted {
                                    tainted |= m;
                                    changed = true;
                                }
                                if ptr_prov(module, new_val, fp).is_private() {
                                    op_orig(new_val).for_each_root(|r| {
                                        if st.root_escaped.insert(r) {
                                            changed = true;
                                        }
                                    });
                                }
                            }
                            InstKind::Call { callee, args, .. } => {
                                match callee {
                                    Callee::Direct(fid) => {
                                        let target = module.func(*fid);
                                        if !target.is_declaration {
                                            let child_ctx =
                                                callee_context(module, target, args, Some(fp));
                                            for (ai, arg) in args.iter().enumerate() {
                                                if let Some(param) = target.params.get(ai) {
                                                    let am = st.op_may(arg);
                                                    if am != 0 {
                                                        callee_param_updates.push((
                                                            child_ctx.clone(),
                                                            param.value,
                                                            am,
                                                        ));
                                                    }
                                                }
                                                if child_ctx
                                                    .param_provs
                                                    .get(ai)
                                                    .copied()
                                                    .unwrap_or(Provenance::Unknown)
                                                    .is_private()
                                                {
                                                    let ao = op_orig(arg);
                                                    match &ao {
                                                        LocalOrigin::Root(r, Some(base_off)) => {
                                                            if st.root_escaped.contains(r) {
                                                                callee_root_escapes.push((
                                                                    child_ctx.clone(),
                                                                    SlotRoot::Param(ai),
                                                                ));
                                                            }
                                                            for (&(sr, soff), &sm) in &st.slot_may {
                                                                if sr == *r && sm != 0 {
                                                                    let shifted = soff.map(|k| {
                                                                        k.wrapping_sub(*base_off)
                                                                    });
                                                                    callee_slot_updates.push((
                                                                        child_ctx.clone(),
                                                                        SlotRoot::Param(ai),
                                                                        shifted,
                                                                        sm,
                                                                    ));
                                                                }
                                                            }
                                                        }
                                                        LocalOrigin::Root(r, None) => {
                                                            let sm = st.all_slots_for_root(*r);
                                                            if sm != 0 {
                                                                callee_slot_updates.push((
                                                                    child_ctx.clone(),
                                                                    SlotRoot::Param(ai),
                                                                    None,
                                                                    sm,
                                                                ));
                                                            }
                                                            if st.root_escaped.contains(r) {
                                                                callee_root_escapes.push((
                                                                    child_ctx.clone(),
                                                                    SlotRoot::Param(ai),
                                                                ));
                                                            }
                                                        }
                                                        LocalOrigin::Multi(rs) => {
                                                            for &r in rs {
                                                                let sm = st.all_slots_for_root(r);
                                                                if sm != 0 {
                                                                    callee_slot_updates.push((
                                                                        child_ctx.clone(),
                                                                        SlotRoot::Param(ai),
                                                                        None,
                                                                        sm,
                                                                    ));
                                                                }
                                                                if st.root_escaped.contains(&r) {
                                                                    callee_root_escapes.push((
                                                                        child_ctx.clone(),
                                                                        SlotRoot::Param(ai),
                                                                    ));
                                                                }
                                                            }
                                                        }
                                                        LocalOrigin::Other(rs) => {
                                                            let sm = st.other_slots(rs);
                                                            if sm != 0 {
                                                                callee_slot_updates.push((
                                                                    child_ctx.clone(),
                                                                    SlotRoot::Param(ai),
                                                                    None,
                                                                    sm,
                                                                ));
                                                            }
                                                            callee_root_escapes.push((
                                                                child_ctx.clone(),
                                                                SlotRoot::Param(ai),
                                                            ));
                                                        }
                                                        LocalOrigin::Bot => {}
                                                    }
                                                    call_back_slots.push((
                                                        child_ctx.clone(),
                                                        ai,
                                                        ao,
                                                    ));
                                                }
                                            }
                                            call_ret_reads.push((child_ctx, inst.result));
                                        } else {
                                            let name = target.name.as_str();
                                            if is_readonly_intrinsic(name) {
                                                // No write or escape.
                                            } else if (name.starts_with("llvm.memcpy.")
                                                || name.starts_with("llvm.memmove."))
                                                && args.len() >= 2
                                            {
                                                let dm = st.op_may(&args[0]);
                                                if (tainted | dm) != tainted {
                                                    tainted |= dm;
                                                    changed = true;
                                                }
                                                if ptr_prov(module, &args[1], fp).is_private() {
                                                    let src_m = match op_orig(&args[1]) {
                                                        LocalOrigin::Root(r, _) => {
                                                            st.all_slots_for_root(r)
                                                        }
                                                        LocalOrigin::Multi(rs) => rs.iter().fold(
                                                            0u64,
                                                            |a, &r| a | st.all_slots_for_root(r),
                                                        ),
                                                        LocalOrigin::Other(rs) => {
                                                            st.other_slots(&rs)
                                                        }
                                                        LocalOrigin::Bot => 0,
                                                    };
                                                    if src_m != 0 {
                                                        if ptr_prov(module, &args[0], fp)
                                                            .is_private()
                                                        {
                                                            match op_orig(&args[0]) {
                                                                LocalOrigin::Root(dr, _) => {
                                                                    if st.or_written_slot(
                                                                        dr, None, src_m,
                                                                    ) {
                                                                        changed = true;
                                                                    }
                                                                }
                                                                LocalOrigin::Multi(drs) => {
                                                                    for dr in drs {
                                                                        if st.or_written_slot(
                                                                            dr, None, src_m,
                                                                        ) {
                                                                            changed = true;
                                                                        }
                                                                    }
                                                                }
                                                                _ => {
                                                                    if (tainted | src_m) != tainted
                                                                    {
                                                                        tainted |= src_m;
                                                                        changed = true;
                                                                    }
                                                                }
                                                            }
                                                        } else if (tainted | src_m) != tainted {
                                                            tainted |= src_m;
                                                            changed = true;
                                                        }
                                                    }
                                                }
                                            } else if name.starts_with("llvm.memset.")
                                                && !args.is_empty()
                                            {
                                                let dm = st.op_may(&args[0]);
                                                if (tainted | dm) != tainted {
                                                    tainted |= dm;
                                                    changed = true;
                                                }
                                            } else {
                                                // Unknown external / atomic / texture / RT call:
                                                // conservatively taint any candidate pointer or
                                                // private scratch passed as argument.
                                                for arg in args {
                                                    let am = st.op_may(arg);
                                                    if (tainted | am) != tainted {
                                                        tainted |= am;
                                                        changed = true;
                                                    }
                                                    if ptr_prov(module, arg, fp).is_private() {
                                                        op_orig(arg).for_each_root(|r| {
                                                            if st.root_escaped.insert(r) {
                                                                changed = true;
                                                            }
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    Callee::Indirect(_) => {
                                        for arg in args {
                                            let am = st.op_may(arg);
                                            if (tainted | am) != tainted {
                                                tainted |= am;
                                                changed = true;
                                            }
                                            if ptr_prov(module, arg, fp).is_private() {
                                                op_orig(arg).for_each_root(|r| {
                                                    if st.root_escaped.insert(r) {
                                                        changed = true;
                                                    }
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    if let Terminator::Ret(Some(op)) = &bb.term {
                        let rm = st.op_may(op);
                        if (st.ret_may | rm) != st.ret_may {
                            st.ret_may |= rm;
                            changed = true;
                        }
                        // Returning a PrivateScratch pointer turns it into `LocalOrigin::Other`
                        // in callers, so mark its origin roots escaped.
                        if ptr_prov(module, op, fp).is_private() {
                            op_orig(op).for_each_root(|r| {
                                if st.root_escaped.insert(r) {
                                    changed = true;
                                }
                            });
                        }
                    }
                }

                // Any candidate pointer stored inside an escaped PrivateScratch root is tainted.
                let mut esc_mask = 0u64;
                for &r in &st.root_escaped {
                    esc_mask |= st.all_slots_for_root(r);
                }
                if (tainted | esc_mask) != tainted {
                    tainted |= esc_mask;
                    changed = true;
                }
            }

            // Apply outgoing caller -> callee updates.
            for (cctx, pv, m) in callee_param_updates {
                if let Some(cst) = states.get_mut(&cctx)
                    && cst.or_val(pv, m)
                {
                    changed = true;
                }
            }
            for (cctx, sr, soff, m) in callee_slot_updates {
                if let Some(cst) = states.get_mut(&cctx)
                    && cst.or_incoming_slot(sr, soff, m)
                {
                    changed = true;
                }
            }
            for (cctx, sr) in callee_root_escapes {
                if let Some(cst) = states.get_mut(&cctx)
                    && cst.root_escaped.insert(sr)
                {
                    changed = true;
                }
            }

            // Apply callee -> caller return and scratch write-back updates.
            for (cctx, res_opt) in call_ret_reads {
                if let Some(res) = res_opt {
                    let rm = states.get(&cctx).map_or(0, |cst| cst.ret_may);
                    if rm != 0
                        && let Some(st) = states.get_mut(ctx)
                        && st.or_val(res, rm)
                    {
                        changed = true;
                    }
                }
            }
            for (cctx, ai, ao) in call_back_slots {
                let (callee_escaped, back_entries): (bool, Vec<(Option<i64>, u64)>) =
                    if let Some(cst) = states.get(&cctx) {
                        let pr = SlotRoot::Param(ai);
                        let esc = cst.root_escaped.contains(&pr);
                        let entries = cst
                            .written_slot_may
                            .iter()
                            .filter(|&(&(sr, _), &m)| sr == pr && m != 0)
                            .map(|(&(_, soff), &m)| (soff, m))
                            .collect();
                        (esc, entries)
                    } else {
                        (false, Vec::new())
                    };
                if let Some(st) = states.get_mut(ctx) {
                    if callee_escaped {
                        ao.for_each_root(|r| {
                            if st.root_escaped.insert(r) {
                                changed = true;
                            }
                        });
                    }
                    for (soff, m) in back_entries {
                        match &ao {
                            LocalOrigin::Root(r, Some(base_off)) => {
                                let shifted = soff.map(|k| k.wrapping_add(*base_off));
                                if st.or_written_slot(*r, shifted, m) {
                                    changed = true;
                                }
                            }
                            LocalOrigin::Root(r, None) => {
                                if st.or_written_slot(*r, None, m) {
                                    changed = true;
                                }
                            }
                            LocalOrigin::Multi(rs) => {
                                for &r in rs {
                                    if st.or_written_slot(r, None, m) {
                                        changed = true;
                                    }
                                }
                            }
                            LocalOrigin::Other(_) | LocalOrigin::Bot => {
                                if (tainted | m) != tainted {
                                    tainted |= m;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let escaped_roots = states
        .into_iter()
        .map(|(ctx, st)| (ctx, st.root_escaped))
        .collect();
    (tainted, escaped_roots)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum RoState {
    #[default]
    Bot,
    ReadOnly,
    Writable,
}

impl RoState {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x,
            (Self::ReadOnly, Self::ReadOnly) => Self::ReadOnly,
            _ => Self::Writable,
        }
    }
}

#[derive(Default)]
struct MustCtxState {
    val_ro: HashMap<ValueId, RoState>,
    slot_ro: HashMap<(SlotRoot, i64), RoState>,
    /// Pointer slots written locally in this context (or by its callees).
    written_slot_ro: HashMap<(SlotRoot, i64), RoState>,
    root_dirty: HashSet<SlotRoot>,
    /// Exact non-pointer byte ranges `[lo, hi)` written to a `SlotRoot` (so
    /// writing a non-pointer field at offset 16 never invalidates a pointer
    /// stored at offset 0, while overlapping writes do).
    non_ptr_writes: HashMap<SlotRoot, Vec<(i64, i64)>>,
    /// Non-pointer ranges written locally in this context (or by its callees).
    written_non_ptr: HashMap<SlotRoot, Vec<(i64, i64)>>,
    ret_ro: RoState,
}

impl MustCtxState {
    fn op_ro(&self, module: &PsbModule, func: &PsbFunction, op: &Operand) -> RoState {
        if let Some(ty) = op.ty(func)
            && matches!(module.ty(ty), LlvmType::Pointer { addrspace: 2 })
        {
            return RoState::ReadOnly;
        }
        match op {
            Operand::Value(v) => self.val_ro.get(v).copied().unwrap_or(RoState::Bot),
            Operand::Const(_) | Operand::Metadata => RoState::Writable,
        }
    }

    fn join_val(&mut self, v: ValueId, next: RoState) -> bool {
        if next == RoState::Bot {
            return false;
        }
        let e = self.val_ro.entry(v).or_insert(RoState::Bot);
        let j = e.join(next);
        if j != *e {
            *e = j;
            true
        } else {
            false
        }
    }

    fn join_slot_in(
        map: &mut HashMap<(SlotRoot, i64), RoState>,
        root_dirty: &mut HashSet<SlotRoot>,
        root: SlotRoot,
        off: i64,
        next: RoState,
    ) -> bool {
        if root_dirty.contains(&root) {
            return false;
        }
        if !map.contains_key(&(root, off)) {
            if map.keys().filter(|&&(r, _)| r == root).count() >= MAX_TRACKED_OFFSETS_PER_ROOT {
                return root_dirty.insert(root);
            }
            map.insert((root, off), next);
            return true;
        }
        let e = map.get_mut(&(root, off)).unwrap();
        let j = e.join(next);
        if j != *e {
            *e = j;
            true
        } else {
            false
        }
    }

    fn join_incoming_slot(&mut self, root: SlotRoot, off: i64, next: RoState) -> bool {
        Self::join_slot_in(&mut self.slot_ro, &mut self.root_dirty, root, off, next)
    }

    fn join_written_slot(&mut self, root: SlotRoot, off: i64, next: RoState) -> bool {
        let a = Self::join_slot_in(&mut self.slot_ro, &mut self.root_dirty, root, off, next);
        let b = Self::join_slot_in(
            &mut self.written_slot_ro,
            &mut self.root_dirty,
            root,
            off,
            next,
        );
        a || b
    }

    fn record_non_ptr_in(
        map: &mut HashMap<SlotRoot, Vec<(i64, i64)>>,
        root_dirty: &mut HashSet<SlotRoot>,
        root: SlotRoot,
        lo: i64,
        hi: i64,
    ) -> bool {
        if root_dirty.contains(&root) {
            return false;
        }
        let ranges = map.entry(root).or_default();
        if ranges.contains(&(lo, hi)) {
            return false;
        }
        if ranges.len() >= MAX_NON_PTR_RANGES_PER_ROOT {
            return root_dirty.insert(root);
        }
        ranges.push((lo, hi));
        true
    }

    fn record_incoming_non_ptr(&mut self, root: SlotRoot, lo: i64, hi: i64) -> bool {
        Self::record_non_ptr_in(&mut self.non_ptr_writes, &mut self.root_dirty, root, lo, hi)
    }

    fn record_written_non_ptr(&mut self, root: SlotRoot, lo: i64, hi: i64) -> bool {
        let a =
            Self::record_non_ptr_in(&mut self.non_ptr_writes, &mut self.root_dirty, root, lo, hi);
        let b = Self::record_non_ptr_in(
            &mut self.written_non_ptr,
            &mut self.root_dirty,
            root,
            lo,
            hi,
        );
        a || b
    }

    fn slot_overlaps_non_ptr_write(&self, root: SlotRoot, off: i64) -> bool {
        let end = off.saturating_add(8);
        self.non_ptr_writes.get(&root).is_some_and(|rs| {
            rs.iter()
                .any(|&(lo, hi)| lo < end && hi > off)
        })
    }

    fn slot_overlaps_other_ptr_slot(&self, root: SlotRoot, off: i64) -> bool {
        let end = off.saturating_add(8);
        self.slot_ro.keys().any(|&(r, other_off)| {
            r == root
                && other_off != off
                && other_off < end
                && other_off.saturating_add(8) > off
        })
    }

    fn mark_all_roots_dirty(&mut self, func: &PsbFunction, ctx: &FuncContext) -> bool {
        let mut changed = false;
        for (pi, _) in func.params.iter().enumerate() {
            if ctx
                .param_provs
                .get(pi)
                .copied()
                .unwrap_or(Provenance::Unknown)
                .is_private()
                && self.root_dirty.insert(SlotRoot::Param(pi))
            {
                changed = true;
            }
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let (Some(res), InstKind::Alloca { addrspace, .. }) = (inst.result, &inst.kind)
                    && *addrspace != 3
                    && self.root_dirty.insert(SlotRoot::Alloca(res))
                {
                    changed = true;
                }
            }
        }
        changed
    }
    fn mark_other_dirty(
        &mut self,
        func: &PsbFunction,
        ctx: &FuncContext,
        extra_roots: &[SlotRoot],
        escaped_roots: Option<&HashMap<FuncContext, HashSet<SlotRoot>>>,
    ) -> bool {
        let Some(esc_map) = escaped_roots else {
            return self.mark_all_roots_dirty(func, ctx);
        };
        let mut changed = false;
        if let Some(esc) = esc_map.get(ctx) {
            for &r in esc {
                if self.root_dirty.insert(r) {
                    changed = true;
                }
            }
        }
        for &r in extra_roots {
            if self.root_dirty.insert(r) {
                changed = true;
            }
        }
        changed
    }
}

fn run_must_readonly_phase(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    root: &FuncContext,
    contexts_postorder: &[FuncContext],
    origins: &HashMap<FuncContext, HashMap<ValueId, LocalOrigin>>,
    verified_ro_mask: u64,
    escaped_roots: Option<&HashMap<FuncContext, HashSet<SlotRoot>>>,
) -> HashMap<FuncContext, HashSet<ValueId>> {
    let mut states: HashMap<FuncContext, MustCtxState> = contexts_postorder
        .iter()
        .map(|c| (c.clone(), MustCtxState::default()))
        .collect();

    if let Some(root_st) = states.get_mut(root) {
        let rf = module.func(root.func);
        for (pi, p) in rf.params.iter().enumerate() {
            if module.ty(p.ty).is_pointer() {
                let st = if pi < 64 && (verified_ro_mask & (1u64 << pi)) != 0 {
                    RoState::ReadOnly
                } else {
                    RoState::Writable
                };
                root_st.val_ro.insert(p.value, st);
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for ctx in contexts_postorder.iter().rev() {
            let func = module.func(ctx.func);
            let Some(fp) = all_provs.get(ctx) else {
                continue;
            };
            let orig_map = &origins[ctx];
            let ift_bda_param = ift_bda_param_value(module, func);

            let mut callee_param_updates: Vec<(FuncContext, ValueId, RoState)> = Vec::new();
            let mut callee_slot_updates: Vec<(FuncContext, SlotRoot, i64, RoState)> = Vec::new();
            let mut callee_dirty_updates: Vec<(FuncContext, SlotRoot)> = Vec::new();
            let mut callee_nonptr_updates: Vec<(FuncContext, SlotRoot, i64, i64)> = Vec::new();
            let mut call_ret_reads: Vec<(FuncContext, Option<ValueId>, TypeId)> = Vec::new();
            let mut call_back_slots: Vec<(FuncContext, usize, LocalOrigin)> = Vec::new();

            {
                let st = states.get_mut(ctx).unwrap();
                let op_orig = |op: &Operand| -> LocalOrigin {
                    match op {
                        Operand::Value(v) => orig_map
                            .get(v)
                            .cloned()
                            .unwrap_or_else(|| LocalOrigin::Other(Vec::new())),
                        _ => LocalOrigin::Other(Vec::new()),
                    }
                };

                for bb in &func.blocks {
                    for inst in &bb.insts {
                        match &inst.kind {
                            InstKind::Gep { ptr, .. } => {
                                if let Some(res) = inst.result {
                                    let r = st.op_ro(module, func, ptr);
                                    if st.join_val(res, r) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Freeze { ty, val } => {
                                if let Some(res) = inst.result
                                    && module.ty(*ty).is_pointer()
                                {
                                    let r = st.op_ro(module, func, val);
                                    if st.join_val(res, r) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Cast { op, dst_ty, val } => {
                                if let Some(res) = inst.result
                                    && module.ty(*dst_ty).is_pointer()
                                {
                                    let is_ift_cast = *op == CastOp::IntToPtr
                                        && ift_bda_param
                                            .is_some_and(|p| *val == Operand::Value(p));
                                    let r = if matches!(
                                        module.ty(*dst_ty),
                                        LlvmType::Pointer { addrspace: 2 }
                                    ) || is_ift_cast
                                    {
                                        RoState::ReadOnly
                                    } else if matches!(
                                        op,
                                        CastOp::BitCast | CastOp::AddrSpaceCast
                                    ) {
                                        st.op_ro(module, func, val)
                                    } else {
                                        RoState::Writable
                                    };
                                    if st.join_val(res, r) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Phi { ty, incoming } => {
                                if let Some(res) = inst.result
                                    && module.ty(*ty).is_pointer()
                                {
                                    let mut acc = RoState::Bot;
                                    for (op, _) in incoming {
                                        if is_null_or_undef_const(op) {
                                            continue;
                                        }
                                        acc = acc.join(st.op_ro(module, func, op));
                                    }
                                    if st.join_val(res, acc) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Select {
                                ty,
                                true_val,
                                false_val,
                                ..
                            } => {
                                if let Some(res) = inst.result
                                    && module.ty(*ty).is_pointer()
                                {
                                    let mut acc = RoState::Bot;
                                    for op in [true_val, false_val] {
                                        if is_null_or_undef_const(op) {
                                            continue;
                                        }
                                        acc = acc.join(st.op_ro(module, func, op));
                                    }
                                    if st.join_val(res, acc) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Load { ty, ptr, .. } => {
                                if let Some(res) = inst.result
                                    && module.ty(*ty).is_pointer()
                                {
                                    let r = if matches!(
                                        module.ty(*ty),
                                        LlvmType::Pointer { addrspace: 2 }
                                    ) {
                                        RoState::ReadOnly
                                    } else if ptr_prov(module, ptr, fp).is_private() {
                                        match op_orig(ptr) {
                                            LocalOrigin::Root(sr, Some(off)) => {
                                                if st.root_dirty.contains(&sr)
                                                    || st.slot_overlaps_non_ptr_write(sr, off)
                                                    || st.slot_overlaps_other_ptr_slot(sr, off)
                                                {
                                                    RoState::Writable
                                                } else {
                                                    st.slot_ro
                                                        .get(&(sr, off))
                                                        .copied()
                                                        .unwrap_or(RoState::Bot)
                                                }
                                            }
                                            _ => RoState::Writable,
                                        }
                                    } else {
                                        // Loading a pointer from PSB/Workgroup/ConstGlobal yields
                                        // a different buffer pointer, NOT proven read-only.
                                        RoState::Writable
                                    };
                                    if st.join_val(res, r) {
                                        changed = true;
                                    }
                                }
                            }
                            InstKind::Store { ty, val, ptr, .. } => {
                                if ptr_prov(module, ptr, fp).is_private() {
                                    let is_ptr = module.ty(*ty).is_pointer();
                                    let store_sz = module.type_size_align(*ty).0.max(1) as i64;
                                    match op_orig(ptr) {
                                        LocalOrigin::Root(sr, Some(off)) => {
                                            if is_ptr {
                                                let vr = if is_null_or_undef_const(val) {
                                                    RoState::Writable
                                                } else {
                                                    st.op_ro(module, func, val)
                                                };
                                                if st.join_written_slot(sr, off, vr) {
                                                    changed = true;
                                                }
                                            } else if st.record_written_non_ptr(
                                                sr,
                                                off,
                                                off.saturating_add(store_sz),
                                            ) {
                                                changed = true;
                                            }
                                        }
                                        LocalOrigin::Root(sr, None) => {
                                            if st.root_dirty.insert(sr) {
                                                changed = true;
                                            }
                                        }
                                        LocalOrigin::Multi(rs) => {
                                            for sr in rs {
                                                if st.root_dirty.insert(sr) {
                                                    changed = true;
                                                }
                                            }
                                        }
                                        LocalOrigin::Other(rs) => {
                                            if st.mark_other_dirty(func, ctx, &rs, escaped_roots) {
                                                changed = true;
                                            }
                                        }
                                        LocalOrigin::Bot => {}
                                    }
                                }
                            }
                            InstKind::Call {
                                callee,
                                ret_ty,
                                args,
                                ..
                            } => match callee {
                                Callee::Direct(fid) => {
                                    let target = module.func(*fid);
                                    if !target.is_declaration {
                                        let child_ctx =
                                            callee_context(module, target, args, Some(fp));
                                        for (ai, arg) in args.iter().enumerate() {
                                            if let Some(param) = target.params.get(ai)
                                                && module.ty(param.ty).is_pointer()
                                            {
                                                let ar = if is_null_or_undef_const(arg) {
                                                    RoState::Writable
                                                } else {
                                                    st.op_ro(module, func, arg)
                                                };
                                                callee_param_updates.push((
                                                    child_ctx.clone(),
                                                    param.value,
                                                    ar,
                                                ));
                                            }
                                            if child_ctx
                                                .param_provs
                                                .get(ai)
                                                .copied()
                                                .unwrap_or(Provenance::Unknown)
                                                .is_private()
                                            {
                                                let ao = op_orig(arg);
                                                match &ao {
                                                    LocalOrigin::Root(sr, Some(base_off)) => {
                                                        if st.root_dirty.contains(sr) {
                                                            callee_dirty_updates.push((
                                                                child_ctx.clone(),
                                                                SlotRoot::Param(ai),
                                                            ));
                                                        }
                                                        for (&(r, off), &rstate) in &st.slot_ro {
                                                            if r == *sr {
                                                                callee_slot_updates.push((
                                                                    child_ctx.clone(),
                                                                    SlotRoot::Param(ai),
                                                                    off.wrapping_sub(*base_off),
                                                                    rstate,
                                                                ));
                                                            }
                                                        }
                                                        if let Some(wrs) =
                                                            st.non_ptr_writes.get(sr)
                                                        {
                                                            for &(lo, hi) in wrs {
                                                                callee_nonptr_updates.push((
                                                                    child_ctx.clone(),
                                                                    SlotRoot::Param(ai),
                                                                    lo.wrapping_sub(*base_off),
                                                                    hi.wrapping_sub(*base_off),
                                                                ));
                                                            }
                                                        }
                                                    }
                                                    _ => {
                                                        callee_dirty_updates.push((
                                                            child_ctx.clone(),
                                                            SlotRoot::Param(ai),
                                                        ));
                                                    }
                                                }
                                                call_back_slots.push((
                                                    child_ctx.clone(),
                                                    ai,
                                                    ao,
                                                ));
                                            }
                                        }
                                        call_ret_reads.push((child_ctx, inst.result, *ret_ty));
                                    } else {
                                        let name = target.name.as_str();
                                        if !is_readonly_intrinsic(name) {
                                            if (name.starts_with("llvm.memcpy.")
                                                || name.starts_with("llvm.memmove.")
                                                || name.starts_with("llvm.memset."))
                                                && args.len() >= 3
                                            {
                                                if ptr_prov(module, &args[0], fp).is_private() {
                                                    let const_len = args[2]
                                                        .as_const()
                                                        .and_then(Constant::as_u128)
                                                        .and_then(|v| i64::try_from(v).ok());
                                                    match (op_orig(&args[0]), const_len) {
                                                        (
                                                            LocalOrigin::Root(dr, Some(doff)),
                                                            Some(len),
                                                        ) => {
                                                            if st.record_written_non_ptr(
                                                                dr,
                                                                doff,
                                                                doff.saturating_add(len.max(1)),
                                                            ) {
                                                                changed = true;
                                                            }
                                                        }
                                                        (LocalOrigin::Root(dr, _), _) => {
                                                            if st.root_dirty.insert(dr) {
                                                                changed = true;
                                                            }
                                                        }
                                                        (LocalOrigin::Multi(drs), _) => {
                                                            for dr in drs {
                                                                if st.root_dirty.insert(dr) {
                                                                    changed = true;
                                                                }
                                                            }
                                                        }
                                                        (LocalOrigin::Other(rs), _) => {
                                                            if st.mark_other_dirty(
                                                                func,
                                                                ctx,
                                                                &rs,
                                                                escaped_roots,
                                                            ) {
                                                                changed = true;
                                                            }
                                                        }
                                                        (LocalOrigin::Bot, _) => {}
                                                    }
                                                }
                                            } else {
                                                // Any other external call may mutate passed private memory.
                                                for arg in args {
                                                    if ptr_prov(module, arg, fp).is_private() {
                                                        match op_orig(arg) {
                                                            LocalOrigin::Root(r, _) => {
                                                                if st.root_dirty.insert(r) {
                                                                    changed = true;
                                                                }
                                                            }
                                                            LocalOrigin::Multi(rs) => {
                                                                for r in rs {
                                                                    if st.root_dirty.insert(r) {
                                                                        changed = true;
                                                                    }
                                                                }
                                                            }
                                                            LocalOrigin::Other(rs) => {
                                                                if st.mark_other_dirty(
                                                                    func,
                                                                    ctx,
                                                                    &rs,
                                                                    escaped_roots,
                                                                ) {
                                                                    changed = true;
                                                                }
                                                            }
                                                            LocalOrigin::Bot => {}
                                                        }
                                                    }
                                                }
                                            }
                                            if let Some(res) = inst.result
                                                && module.ty(*ret_ty).is_pointer()
                                            {
                                                let r = if matches!(
                                                    module.ty(*ret_ty),
                                                    LlvmType::Pointer { addrspace: 2 }
                                                ) {
                                                    RoState::ReadOnly
                                                } else {
                                                    RoState::Writable
                                                };
                                                if st.join_val(res, r) {
                                                    changed = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                Callee::Indirect(_) => {
                                    if st.mark_all_roots_dirty(func, ctx) {
                                        changed = true;
                                    }
                                    if let Some(res) = inst.result
                                        && module.ty(*ret_ty).is_pointer()
                                        && st.join_val(res, RoState::Writable)
                                    {
                                        changed = true;
                                    }
                                }
                            },
                            _ => {}
                        }
                    }

                    if let Terminator::Ret(Some(op)) = &bb.term
                        && module.ty(func.ret_ty).is_pointer()
                    {
                        let rr = if is_null_or_undef_const(op) {
                            RoState::Writable
                        } else {
                            st.op_ro(module, func, op)
                        };
                        let next = st.ret_ro.join(rr);
                        if next != st.ret_ro {
                            st.ret_ro = next;
                            changed = true;
                        }
                    }
                }
            }

            // Apply outgoing caller -> callee updates.
            for (cctx, pv, r) in callee_param_updates {
                if let Some(cst) = states.get_mut(&cctx)
                    && cst.join_val(pv, r)
                {
                    changed = true;
                }
            }
            for (cctx, sr, off, r) in callee_slot_updates {
                if let Some(cst) = states.get_mut(&cctx)
                    && cst.join_incoming_slot(sr, off, r)
                {
                    changed = true;
                }
            }
            for (cctx, sr) in callee_dirty_updates {
                if let Some(cst) = states.get_mut(&cctx)
                    && cst.root_dirty.insert(sr)
                {
                    changed = true;
                }
            }
            for (cctx, sr, lo, hi) in callee_nonptr_updates {
                if let Some(cst) = states.get_mut(&cctx)
                    && cst.record_incoming_non_ptr(sr, lo, hi)
                {
                    changed = true;
                }
            }

            // Apply callee -> caller return and scratch write-back updates.
            for (cctx, res_opt, ret_ty) in call_ret_reads {
                if let Some(res) = res_opt
                    && module.ty(ret_ty).is_pointer()
                {
                    let rr = states
                        .get(&cctx)
                        .map_or(RoState::Writable, |cst| cst.ret_ro);
                    if let Some(st) = states.get_mut(ctx)
                        && st.join_val(res, rr)
                    {
                        changed = true;
                    }
                }
            }
            for (cctx, ai, ao) in call_back_slots {
                let pr = SlotRoot::Param(ai);
                let (callee_dirty, back_slots, back_nonptr): (
                    bool,
                    Vec<(i64, RoState)>,
                    Vec<(i64, i64)>,
                ) = if let Some(cst) = states.get(&cctx) {
                    let dirty = cst.root_dirty.contains(&pr);
                    let slots = cst
                        .written_slot_ro
                        .iter()
                        .filter(|&(&(r, _), _)| r == pr)
                        .map(|(&(_, off), &s)| (off, s))
                        .collect();
                    let nonptr = cst.written_non_ptr.get(&pr).cloned().unwrap_or_default();
                    (dirty, slots, nonptr)
                } else {
                    (false, Vec::new(), Vec::new())
                };
                if let Some(st) = states.get_mut(ctx) {
                    if callee_dirty {
                        match &ao {
                            LocalOrigin::Root(r, _) => {
                                if st.root_dirty.insert(*r) {
                                    changed = true;
                                }
                            }
                            LocalOrigin::Multi(rs) => {
                                for &r in rs {
                                    if st.root_dirty.insert(r) {
                                        changed = true;
                                    }
                                }
                            }
                            LocalOrigin::Other(rs) => {
                                if st.mark_other_dirty(func, ctx, rs, escaped_roots) {
                                    changed = true;
                                }
                            }
                            LocalOrigin::Bot => {}
                        }
                    }
                    match &ao {
                        LocalOrigin::Root(r, Some(base_off)) => {
                            for (off, s) in back_slots {
                                if st.join_written_slot(*r, off.wrapping_add(*base_off), s) {
                                    changed = true;
                                }
                            }
                            for (lo, hi) in back_nonptr {
                                if st.record_written_non_ptr(
                                    *r,
                                    lo.wrapping_add(*base_off),
                                    hi.wrapping_add(*base_off),
                                ) {
                                    changed = true;
                                }
                            }
                        }
                        LocalOrigin::Root(r, None) => {
                            if (!back_slots.is_empty() || !back_nonptr.is_empty())
                                && st.root_dirty.insert(*r)
                            {
                                changed = true;
                            }
                        }
                        LocalOrigin::Multi(rs) => {
                            if !back_slots.is_empty() || !back_nonptr.is_empty() {
                                for &r in rs {
                                    if st.root_dirty.insert(r) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                        LocalOrigin::Other(rs) => {
                            if (!back_slots.is_empty() || !back_nonptr.is_empty())
                                && st.mark_other_dirty(func, ctx, rs, escaped_roots)
                            {
                                changed = true;
                            }
                        }
                        LocalOrigin::Bot => {}
                    }
                }
            }
        }
    }

    let mut out: HashMap<FuncContext, HashSet<ValueId>> = HashMap::new();
    for (ctx, st) in states {
        let Some(fp) = all_provs.get(&ctx) else {
            continue;
        };
        let mut set = HashSet::new();
        for (v, r) in st.val_ro {
            if r == RoState::ReadOnly
                && fp.value_prov.get(&v).copied() == Some(Provenance::Psb)
            {
                set.insert(v);
            }
        }
        if !set.is_empty() {
            out.insert(ctx, set);
        }
    }
    out
}
