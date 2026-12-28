//! Interprocedural pointer-provenance and alloca-escape classifier for
//! opaque-pointer LLVM IR.
//!
//! Classifies every pointer value into one of five concrete storage domains:
//! - [`Provenance::TypedLocal`]: non-escaping `alloca` accessed only at typed
//!   offsets matching its declared LLVM type.
//! - [`Provenance::PrivateScratch`]: `alloca` that escapes into byte-indexed
//!   GEPs, `memcpy`/`memset`/`memmove`, pointer stores, or helper calls.
//! - [`Provenance::Psb`]: device/constant buffer pointers backed by Vulkan
//!   `PhysicalStorageBuffer` 64-bit addresses.
//! - [`Provenance::Workgroup`]: `addrspace(3)` (`threadgroup`) shared memory.
//! - [`Provenance::ConstGlobal`]: module-scope constant lookup tables and
//!   external Metal builtins / function constants.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use super::ir::{
    BasicBlock, BlockId, Callee, CastOp, Constant, FuncId, GlobalId, Inst, InstKind, LlvmType,
    Operand, PsbFunction, PsbModule, Terminator, TypeId, ValueId, verify_function,
};
use crate::TranslateError;

/// Pointer storage-class provenance lattice.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Provenance {
    /// Bottom of lattice (unclassified, `null`, `undef`, `poison`).
    Unknown,
    /// Non-escaping `alloca` with strictly typed accesses.
    TypedLocal,
    /// Escaping or byte-addressed `alloca` (function-private scratch memory).
    PrivateScratch,
    /// Device/constant buffer memory (`PhysicalStorageBuffer`).
    Psb,
    /// `addrspace(3)` (`threadgroup` / SPIR-V `Workgroup`).
    Workgroup,
    /// Module-scope constant table or external builtin / function constant.
    ConstGlobal,
    /// Top of lattice: incompatible storage domains merged at a single SSA value.
    Conflict,
}

impl Provenance {
    /// Join two provenances in the lattice.
    ///
    /// `TypedLocal` and `PrivateScratch` both inhabit thread-private function
    /// storage, so their join widens cleanly to `PrivateScratch` rather than
    /// conflicting. Joining any two distinct hardware storage classes yields
    /// [`Provenance::Conflict`].
    pub fn join(self, other: Self) -> Self {
        use Provenance::*;
        if self == other {
            return self;
        }
        match (self, other) {
            (Unknown, x) | (x, Unknown) => x,
            (Conflict, _) | (_, Conflict) => Conflict,
            (TypedLocal, PrivateScratch) | (PrivateScratch, TypedLocal) => PrivateScratch,
            _ => Conflict,
        }
    }

    pub fn is_private(self) -> bool {
        matches!(self, Self::TypedLocal | Self::PrivateScratch)
    }
}

/// Classification of one `alloca` instruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocaClass {
    TypedLocal,
    PrivateScratch,
}

/// One mixed-provenance conflict detected during analysis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProvenanceConflict {
    pub func: FuncId,
    pub func_name: String,
    pub param_context: Vec<Provenance>,
    pub value: ValueId,
    pub lhs: Provenance,
    pub rhs: Provenance,
    pub reason: String,
}

/// Context-sensitive specialization key: `(function, pointer-parameter provenances)`.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FuncContext {
    pub func: FuncId,
    pub param_provs: Vec<Provenance>,
}

/// Per-specialization provenance results.
#[derive(Clone, Debug)]
pub struct FuncProvenance {
    pub value_prov: HashMap<ValueId, Provenance>,
    pub return_prov: Provenance,
    pub alloca_class: HashMap<ValueId, AllocaClass>,
}

/// Whole-module interprocedural provenance report.
#[derive(Clone, Debug)]
pub struct ProvenanceResult {
    pub contexts: BTreeMap<FuncContext, FuncProvenance>,
    pub conflicts: Vec<ProvenanceConflict>,
    pub kernels_analyzed: usize,
}

impl ProvenanceResult {
    pub fn is_conflict_free(&self) -> bool {
        self.conflicts.is_empty()
    }

    pub fn total_allocas(&self) -> (usize, usize) {
        let mut typed = 0usize;
        let mut scratch = 0usize;
        for fp in self.contexts.values() {
            for &cls in fp.alloca_class.values() {
                match cls {
                    AllocaClass::TypedLocal => typed += 1,
                    AllocaClass::PrivateScratch => scratch += 1,
                }
            }
        }
        (typed, scratch)
    }
}

/// Run context-sensitive interprocedural pointer-provenance and alloca-escape
/// analysis starting from all kernels (or all defined functions if no kernels
/// are marked).
pub fn analyze_module(module: &PsbModule) -> ProvenanceResult {
    let mut seeds: Vec<FuncId> = module.kernels().map(|f| f.id).collect();
    let kernels_analyzed = seeds.len();
    if seeds.is_empty() {
        seeds = module.defined_functions().map(|f| f.id).collect();
    }

    let mut worklist: VecDeque<FuncContext> = VecDeque::new();
    let mut queued: HashSet<FuncContext> = HashSet::new();
    let mut states: BTreeMap<FuncContext, FuncState> = BTreeMap::new();
    // Top-down stored-pointer provenances passed into each callee's
    // `PrivateScratch` parameters across all discovered call sites:
    // `(param_idx, Some(byte_offset))` for exact offsets, `(param_idx, None)`
    // for dynamic/wildcard offsets.
    let mut incoming_param_mem: HashMap<FuncContext, ParamMemMap> = HashMap::new();
    // Reverse dependency graph: callee_ctx -> set of caller_ctxs to re-analyze
    // when callee's return provenance, return origin, or stored-in-param
    // summary changes.
    let mut callers_of: HashMap<FuncContext, BTreeSet<FuncContext>> = HashMap::new();

    for fid in seeds {
        let func = module.func(fid);
        let param_provs = initial_kernel_param_provs(module, func);
        let ctx = FuncContext {
            func: fid,
            param_provs,
        };
        if queued.insert(ctx.clone()) {
            worklist.push_back(ctx);
        }
    }

    let empty_mem = ParamMemMap::new();
    while let Some(ctx) = worklist.pop_front() {
        queued.remove(&ctx);
        let func = module.func(ctx.func);
        if func.is_declaration {
            continue;
        }

        let prev_ret = states
            .get(&ctx)
            .map_or(Provenance::Unknown, |s| s.return_prov);
        let prev_ret_orig = states
            .get(&ctx)
            .map_or(ReturnOrigin::Unknown, |s| s.return_origin);
        let prev_stored = states
            .get(&ctx)
            .map(|s| s.stored_in_param.clone())
            .unwrap_or_default();
        let in_mem = incoming_param_mem.get(&ctx).unwrap_or(&empty_mem);
        let (new_state, discovered_callees) =
            analyze_function_ctx(module, func, &ctx, &states, in_mem);
        let new_ret = new_state.return_prov;
        let new_ret_orig = new_state.return_origin;
        let summary_changed = new_ret != prev_ret
            || new_ret_orig != prev_ret_orig
            || new_state.stored_in_param != prev_stored;
        states.insert(ctx.clone(), new_state);

        for (callee_ctx, call_mem) in discovered_callees {
            callers_of
                .entry(callee_ctx.clone())
                .or_default()
                .insert(ctx.clone());
            let mut mem_changed = false;
            if !call_mem.is_empty() {
                let entry = incoming_param_mem.entry(callee_ctx.clone()).or_default();
                for (k, v) in call_mem {
                    let prev = entry.get(&k).copied().unwrap_or(Provenance::Unknown);
                    let joined = prev.join(v);
                    if joined != prev {
                        entry.insert(k, joined);
                        mem_changed = true;
                    }
                }
            }
            if (!states.contains_key(&callee_ctx) || mem_changed)
                && queued.insert(callee_ctx.clone())
            {
                worklist.push_back(callee_ctx);
            }
        }

        if summary_changed
            && let Some(callers) = callers_of.get(&ctx)
        {
            for caller_ctx in callers {
                if queued.insert(caller_ctx.clone()) {
                    worklist.push_back(caller_ctx.clone());
                }
            }
        }
    }

    // Collect conflicts across all converged contexts.
    let mut contexts = BTreeMap::new();
    let mut conflicts = Vec::new();
    for (ctx, state) in states {
        conflicts.extend(state.conflicts);
        contexts.insert(
            ctx,
            FuncProvenance {
                value_prov: state.value_prov,
                return_prov: state.return_prov,
                alloca_class: state.alloca_class,
            },
        );
    }

    ProvenanceResult {
        contexts,
        conflicts,
        kernels_analyzed,
    }
}

fn initial_kernel_param_provs(module: &PsbModule, func: &PsbFunction) -> Vec<Provenance> {
    func.params
        .iter()
        .map(|p| match module.ty(p.ty) {
            LlvmType::Pointer { addrspace: 3 } => Provenance::Workgroup,
            LlvmType::Pointer { .. } => Provenance::Psb,
            _ => Provenance::Unknown,
        })
        .collect()
}

type ParamMemMap = BTreeMap<(usize, Option<i64>), Provenance>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReturnOrigin {
    Unknown,
    Param(usize),
    Other,
}

impl ReturnOrigin {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, x) | (x, Self::Unknown) => x,
            (Self::Param(a), Self::Param(b)) if a == b => Self::Param(a),
            _ => Self::Other,
        }
    }
}

struct FuncState {
    value_prov: HashMap<ValueId, Provenance>,
    return_prov: Provenance,
    return_origin: ReturnOrigin,
    stored_in_param: ParamMemMap,
    alloca_class: HashMap<ValueId, AllocaClass>,
    conflicts: Vec<ProvenanceConflict>,
}

/// One concrete local/parameter base root in a merged [`PtrOrigin::Multi`] set.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum PtrRoot {
    Alloca(ValueId),
    Param(usize),
}

/// Maximum number of distinct local/parameter roots tracked in [`PtrOrigin::Multi`]
/// before widening to [`PtrOrigin::Other`].
const MAX_MULTI_PTR_ROOTS: usize = 16;

/// Root origin tracking for alloca escape classification and interprocedural
/// stored-pointer provenance propagation through local structs (e.g.
/// `MetalKernelContext`, `ShaderData`, `MicrofacetBsdf::fresnel`).
#[derive(Clone, Debug, Eq, PartialEq)]
enum PtrOrigin {
    /// Bottom of origin lattice: operand not yet visited or null/undef.
    Unknown,
    Alloca {
        root: ValueId,
        /// Constant byte offset from the alloca base, if statically known.
        const_offset: Option<i64>,
        /// Whether all GEPs along the path stayed strictly typed.
        typed_path: bool,
    },
    /// Pointer derived from pointer parameter `idx` of the current function.
    Param {
        idx: usize,
        /// Constant byte offset from the parameter base, if statically known.
        const_offset: Option<i64>,
    },
    /// Small sorted, deduplicated set of multiple local/parameter roots merged
    /// at a `select`, `phi`, or spill slot (e.g. `select cond, &sd->closure[i],
    /// &fallback_closure`), preserving private stored-pointer provenance across
    /// multi-root merges instead of degrading to `Other` (`Psb`).
    Multi(Vec<PtrRoot>),
    /// Top of origin lattice: device/global pointer or merged incompatible roots.
    Other,
}

impl PtrOrigin {
    fn for_each_alloca(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Alloca { root, .. } => f(*root),
            Self::Multi(roots) => {
                for r in roots {
                    if let PtrRoot::Alloca(a) = *r {
                        f(a);
                    }
                }
            }
            Self::Unknown | Self::Param { .. } | Self::Other => {}
        }
    }
}

fn analyze_function_ctx(
    module: &PsbModule,
    func: &PsbFunction,
    ctx: &FuncContext,
    all_states: &BTreeMap<FuncContext, FuncState>,
    incoming_mem: &ParamMemMap,
) -> (FuncState, Vec<(FuncContext, ParamMemMap)>) {
    let mut prov: HashMap<ValueId, Provenance> = HashMap::new();
    let mut origin: HashMap<ValueId, PtrOrigin> = HashMap::new();
    let mut alloca_escaped: HashMap<ValueId, bool> = HashMap::new();
    let mut alloca_elem_ty: HashMap<ValueId, TypeId> = HashMap::new();
    // Track pointer provenances stored into local allocas:
    // `(alloca_root, Some(offset))` for constant-offset stores,
    // `(alloca_root, None)` for wildcard / dynamic-offset stores.
    let mut stored_in_alloca: HashMap<(ValueId, Option<i64>), Provenance> = HashMap::new();
    // Track pointer origins stored into local allocas so spilling and reloading
    // a `PrivateScratch` pointer through a local `alloca ptr` (e.g. during
    // state-machine demotion in `structurize.rs` or local pointer variables)
    // preserves its underlying `Alloca`/`Param` root for nested pointer loads.
    let mut stored_origin_in_alloca: HashMap<(ValueId, Option<i64>), PtrOrigin> = HashMap::new();
    // Track pointer provenances stored into `PrivateScratch` pointer parameters
    // by this function or its callees (propagated bottom-up to callers).
    let mut stored_in_param: ParamMemMap = ParamMemMap::new();
    let mut discovered_callees: Vec<(FuncContext, ParamMemMap)> = Vec::new();
    let mut conflicts: Vec<ProvenanceConflict> = Vec::new();

    // Seed parameters.
    for (pi, (p, &pp)) in func.params.iter().zip(&ctx.param_provs).enumerate() {
        if module.ty(p.ty).is_pointer() {
            prov.insert(p.value, pp);
            origin.insert(
                p.value,
                PtrOrigin::Param {
                    idx: pi,
                    const_offset: Some(0),
                },
            );
        }
    }

    // Seed allocas.
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let (
                Some(res),
                InstKind::Alloca {
                    elem_ty,
                    count,
                    addrspace,
                    ..
                },
            ) = (inst.result, &inst.kind)
            {
                if *addrspace == 3 {
                    prov.insert(res, Provenance::Workgroup);
                    origin.insert(res, PtrOrigin::Other);
                } else {
                    let dynamic_count = count.as_const().and_then(Constant::as_u128) != Some(1);
                    alloca_elem_ty.insert(res, *elem_ty);
                    alloca_escaped.insert(res, dynamic_count);
                    prov.insert(
                        res,
                        if dynamic_count {
                            Provenance::PrivateScratch
                        } else {
                            Provenance::TypedLocal
                        },
                    );
                    origin.insert(
                        res,
                        PtrOrigin::Alloca {
                            root: res,
                            const_offset: Some(0),
                            typed_path: !dynamic_count,
                        },
                    );
                }
            }
        }
    }

    // Iterate to intra-procedural fixed point.
    // Phase 1 (`fallback_psb = false`): discover all stores into local allocas
    // before defaulting any unstored alloca pointer load to `Psb`. Without this
    // staging, a `Load` placed in an earlier block than its `Store` (e.g. inside
    // a dispatch loop) would speculatively get `Psb` on iteration 0 and then
    // conflict with the real `PrivateScratch` store on iteration 1.
    let mut return_prov = Provenance::Unknown;
    let mut return_origin = ReturnOrigin::Unknown;
    let mut fallback_psb = false;
    let mut fb_restarts = 0u32;
    let mut clean_alloca_mem: HashMap<(ValueId, Option<i64>), Provenance> = HashMap::new();
    let mut clean_param_mem: ParamMemMap = ParamMemMap::new();
    for _iter in 0..64 {
        let mut changed = false;
        discovered_callees.clear();
        conflicts.clear();

        // Sync alloca root provenances with current escape flags.
        for (&a, &escaped) in &alloca_escaped {
            let desired = if escaped {
                Provenance::PrivateScratch
            } else {
                Provenance::TypedLocal
            };
            if prov.get(&a).copied() != Some(desired) {
                prov.insert(a, desired);
                changed = true;
            }
        }

        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.kind {
                    InstKind::Alloca { .. } => {}
                    InstKind::Gep {
                        elem_ty,
                        ptr,
                        indices,
                        ..
                    } => {
                        let Some(res) = inst.result else { continue };
                        let base_p = operand_prov(module, ptr, &prov);
                        let base_orig = operand_origin(ptr, &origin);
                        let new_orig = match base_orig {
                            PtrOrigin::Alloca {
                                root,
                                const_offset,
                                typed_path,
                            } => {
                                let is_byte_gep =
                                    matches!(module.ty(*elem_ty), LlvmType::Integer(8));
                                let step = compute_const_gep_offset(module, *elem_ty, indices);
                                let new_off = match (const_offset, step) {
                                    (Some(a), Some(b)) => a.checked_add(b),
                                    _ => None,
                                };
                                let root_ty = alloca_elem_ty.get(&root).copied();
                                let still_typed = typed_path
                                    && !is_byte_gep
                                    && root_ty == Some(*elem_ty)
                                    && indices
                                        .first()
                                        .and_then(Operand::as_const)
                                        .and_then(Constant::as_u128)
                                        == Some(0);
                                if !still_typed && !alloca_escaped[&root] {
                                    alloca_escaped.insert(root, true);
                                    changed = true;
                                }
                                PtrOrigin::Alloca {
                                    root,
                                    const_offset: new_off,
                                    typed_path: still_typed,
                                }
                            }
                            PtrOrigin::Param { idx, const_offset } => {
                                let step = compute_const_gep_offset(module, *elem_ty, indices);
                                let new_off = match (const_offset, step) {
                                    (Some(a), Some(b)) => a.checked_add(b),
                                    _ => None,
                                };
                                PtrOrigin::Param {
                                    idx,
                                    const_offset: new_off,
                                }
                            }
                            PtrOrigin::Multi(roots) => PtrOrigin::Multi(roots),
                            PtrOrigin::Unknown => PtrOrigin::Unknown,
                            PtrOrigin::Other => PtrOrigin::Other,
                        };
                        let res_p = match &new_orig {
                            PtrOrigin::Alloca { root, .. } => {
                                if alloca_escaped[root] {
                                    Provenance::PrivateScratch
                                } else {
                                    Provenance::TypedLocal
                                }
                            }
                            PtrOrigin::Param { .. }
                            | PtrOrigin::Multi(_)
                            | PtrOrigin::Unknown
                            | PtrOrigin::Other => base_p,
                        };
                        if update_prov(&mut prov, res, res_p) {
                            changed = true;
                        }
                        if origin.get(&res) != Some(&new_orig) {
                            origin.insert(res, new_orig);
                            changed = true;
                        }
                    }
                    InstKind::Cast { op, dst_ty, val } => {
                        let Some(res) = inst.result else { continue };
                        let dst_is_ptr = module.ty(*dst_ty).is_pointer();
                        match op {
                            CastOp::IntToPtr => {
                                if update_prov(&mut prov, res, Provenance::Psb) {
                                    changed = true;
                                }
                                origin.entry(res).or_insert(PtrOrigin::Other);
                            }
                            CastOp::PtrToInt | CastOp::PtrToAddr => {
                                operand_origin(val, &origin).for_each_alloca(|root| {
                                    if !alloca_escaped[&root] {
                                        alloca_escaped.insert(root, true);
                                        changed = true;
                                    }
                                });
                            }
                            CastOp::BitCast | CastOp::AddrSpaceCast if dst_is_ptr => {
                                let p = match module.ty(*dst_ty) {
                                    LlvmType::Pointer { addrspace: 3 } => Provenance::Workgroup,
                                    _ => operand_prov(module, val, &prov),
                                };
                                if update_prov(&mut prov, res, p) {
                                    changed = true;
                                }
                                let o = operand_origin(val, &origin);
                                if matches!(op, CastOp::AddrSpaceCast) {
                                    o.for_each_alloca(|root| {
                                        if !alloca_escaped[&root] {
                                            alloca_escaped.insert(root, true);
                                            changed = true;
                                        }
                                    });
                                }
                                origin.insert(res, o);
                            }
                            _ => {}
                        }
                    }
                    InstKind::Load { ty, ptr, .. } => {
                        let Some(res) = inst.result else { continue };
                        let ptr_orig = operand_origin(ptr, &origin);
                        if let PtrOrigin::Alloca {
                            root,
                            const_offset,
                            typed_path,
                        } = &ptr_orig
                        {
                            if !typed_path && !alloca_escaped[root] {
                                alloca_escaped.insert(*root, true);
                                changed = true;
                            } else if *const_offset == Some(0)
                                && alloca_elem_ty.get(root) != Some(ty)
                                && !is_struct_or_array_type(module, alloca_elem_ty[root])
                            {
                                // Type-punned load from a scalar alloca.
                                if !alloca_escaped[root] {
                                    alloca_escaped.insert(*root, true);
                                    changed = true;
                                }
                            }
                        }
                        if module.ty(*ty).is_pointer() {
                            let loaded_p = match module.ty(*ty) {
                                LlvmType::Pointer { addrspace: 3 } => Provenance::Workgroup,
                                _ => match ptr_orig {
                                    PtrOrigin::Alloca {
                                        root, const_offset, ..
                                    } => {
                                        let mut acc = Provenance::Unknown;
                                        if let Some(o) = const_offset {
                                            if let Some(&p) =
                                                stored_in_alloca.get(&(root, Some(o)))
                                            {
                                                acc = acc.join(p);
                                            }
                                            if let Some(&p) = stored_in_alloca.get(&(root, None)) {
                                                acc = acc.join(p);
                                            }
                                        } else {
                                            for (&(r, _), &p) in &stored_in_alloca {
                                                if r == root {
                                                    acc = acc.join(p);
                                                }
                                            }
                                        }
                                        if acc != Provenance::Unknown {
                                            acc
                                        } else if fallback_psb {
                                            Provenance::Psb
                                        } else {
                                            Provenance::Unknown
                                        }
                                    }
                                    PtrOrigin::Param { idx, const_offset } => {
                                        let param_p = ctx
                                            .param_provs
                                            .get(idx)
                                            .copied()
                                            .unwrap_or(Provenance::Unknown);
                                        if param_p.is_private() {
                                            let mut acc = Provenance::Unknown;
                                            if let Some(o) = const_offset {
                                                if let Some(&p) =
                                                    incoming_mem.get(&(idx, Some(o)))
                                                {
                                                    acc = acc.join(p);
                                                }
                                                if let Some(&p) =
                                                    stored_in_param.get(&(idx, Some(o)))
                                                {
                                                    acc = acc.join(p);
                                                }
                                                if let Some(&p) = incoming_mem.get(&(idx, None)) {
                                                    acc = acc.join(p);
                                                }
                                                if let Some(&p) = stored_in_param.get(&(idx, None))
                                                {
                                                    acc = acc.join(p);
                                                }
                                            } else {
                                                for (&(pi, _), &p) in incoming_mem {
                                                    if pi == idx {
                                                        acc = acc.join(p);
                                                    }
                                                }
                                                for (&(pi, _), &p) in &stored_in_param {
                                                    if pi == idx {
                                                        acc = acc.join(p);
                                                    }
                                                }
                                            }
                                            if acc != Provenance::Unknown {
                                                acc
                                            } else if fallback_psb {
                                                Provenance::Psb
                                            } else {
                                                Provenance::Unknown
                                            }
                                        } else {
                                            Provenance::Psb
                                        }
                                    }
                                    PtrOrigin::Multi(ref roots) => {
                                        let mut acc = Provenance::Unknown;
                                        for r in roots {
                                            match *r {
                                                PtrRoot::Alloca(a) => {
                                                    for (&(sr, _), &p) in &stored_in_alloca {
                                                        if sr == a {
                                                            acc = acc.join(p);
                                                        }
                                                    }
                                                }
                                                PtrRoot::Param(idx) => {
                                                    let param_p = ctx
                                                        .param_provs
                                                        .get(idx)
                                                        .copied()
                                                        .unwrap_or(Provenance::Unknown);
                                                    if param_p.is_private() {
                                                        for (&(pi, _), &p) in incoming_mem
                                                            .iter()
                                                            .chain(stored_in_param.iter())
                                                        {
                                                            if pi == idx {
                                                                acc = acc.join(p);
                                                            }
                                                        }
                                                    } else {
                                                        acc = acc.join(Provenance::Psb);
                                                    }
                                                }
                                            }
                                        }
                                        if acc != Provenance::Unknown {
                                            acc
                                        } else if fallback_psb {
                                            Provenance::Psb
                                        } else {
                                            Provenance::Unknown
                                        }
                                    }
                                    PtrOrigin::Unknown | PtrOrigin::Other => {
                                        let ptr_p = operand_prov(module, ptr, &prov);
                                        if matches!(
                                            ptr_p,
                                            Provenance::Psb
                                                | Provenance::Workgroup
                                                | Provenance::ConstGlobal
                                        ) || fallback_psb
                                        {
                                            Provenance::Psb
                                        } else {
                                            Provenance::Unknown
                                        }
                                    }
                                },
                            };
                            if update_prov(&mut prov, res, loaded_p) {
                                changed = true;
                            }
                            let loaded_orig = match ptr_orig {
                                PtrOrigin::Alloca {
                                    root, const_offset, ..
                                } => {
                                    let mut origs: Vec<PtrOrigin> = Vec::new();
                                    if let Some(o) = const_offset {
                                        if let Some(lo) =
                                            stored_origin_in_alloca.get(&(root, Some(o)))
                                        {
                                            origs.push(lo.clone());
                                        }
                                        if let Some(lo) = stored_origin_in_alloca.get(&(root, None))
                                        {
                                            origs.push(lo.clone());
                                        }
                                    } else {
                                        for (&(r, _), lo) in &stored_origin_in_alloca {
                                            if r == root {
                                                origs.push(lo.clone());
                                            }
                                        }
                                    }
                                    merge_ptr_origins(&origs)
                                }
                                PtrOrigin::Multi(ref roots) => {
                                    if roots.iter().any(|r| matches!(r, PtrRoot::Param(_))) {
                                        PtrOrigin::Other
                                    } else {
                                        let mut origs: Vec<PtrOrigin> = Vec::new();
                                        for r in roots {
                                            if let PtrRoot::Alloca(a) = *r {
                                                for (&(sr, _), lo) in &stored_origin_in_alloca {
                                                    if sr == a {
                                                        origs.push(lo.clone());
                                                    }
                                                }
                                            }
                                        }
                                        merge_ptr_origins(&origs)
                                    }
                                }
                                _ => PtrOrigin::Other,
                            };
                            if origin.get(&res) != Some(&loaded_orig) {
                                origin.insert(res, loaded_orig);
                                changed = true;
                            }
                        }
                    }
                    InstKind::Store { ty, ptr, val, .. } => {
                        let ptr_orig = operand_origin(ptr, &origin);
                        if let PtrOrigin::Alloca {
                            root,
                            const_offset,
                            typed_path,
                        } = &ptr_orig
                        {
                            let type_punned = *const_offset == Some(0)
                                && alloca_elem_ty.get(root) != Some(ty)
                                && !is_struct_or_array_type(module, alloca_elem_ty[root]);
                            if (!typed_path || type_punned) && !alloca_escaped[root] {
                                alloca_escaped.insert(*root, true);
                                changed = true;
                            }
                        }
                        if module.ty(*ty).is_pointer() {
                            let val_p = operand_prov(module, val, &prov);
                            let is_workgroup_ptr =
                                matches!(module.ty(*ty), LlvmType::Pointer { addrspace: 3 });
                            operand_origin(val, &origin).for_each_alloca(|val_root| {
                                // Pointer to an alloca stored into memory escapes.
                                if !alloca_escaped[&val_root] {
                                    alloca_escaped.insert(val_root, true);
                                    changed = true;
                                }
                            });
                            // Only record non-addrspace(3) pointer values; `ptr addrspace(3)`
                            // loads are statically `Workgroup` and should not collide with
                            // `addrspace(0)` fields under wildcard offsets.
                            if !is_workgroup_ptr && val_p != Provenance::Unknown {
                                let stored_p = if val_p == Provenance::TypedLocal {
                                    Provenance::PrivateScratch
                                } else {
                                    val_p
                                };
                                match ptr_orig {
                                    PtrOrigin::Alloca {
                                        root, const_offset, ..
                                    } => {
                                        let key = (root, const_offset);
                                        let prev = stored_in_alloca
                                            .get(&key)
                                            .copied()
                                            .unwrap_or(Provenance::Unknown);
                                        let joined = prev.join(stored_p);
                                        if joined != prev {
                                            stored_in_alloca.insert(key, joined);
                                            changed = true;
                                        }
                                        if !is_trivial_null_or_undef_ptr(val) {
                                            let val_orig = operand_origin(val, &origin);
                                            if val_orig != PtrOrigin::Unknown {
                                                let next_orig =
                                                    match stored_origin_in_alloca.get(&key) {
                                                        Some(prev_orig) => merge_ptr_origins(&[
                                                            prev_orig.clone(),
                                                            val_orig,
                                                        ]),
                                                        None => val_orig,
                                                    };
                                                if stored_origin_in_alloca.get(&key)
                                                    != Some(&next_orig)
                                                {
                                                    stored_origin_in_alloca.insert(key, next_orig);
                                                    changed = true;
                                                }
                                            }
                                        }
                                    }
                                    PtrOrigin::Param { idx, const_offset }
                                        if ctx
                                            .param_provs
                                            .get(idx)
                                            .copied()
                                            .unwrap_or(Provenance::Unknown)
                                            .is_private() =>
                                    {
                                        let key = (idx, const_offset);
                                        let prev = stored_in_param
                                            .get(&key)
                                            .copied()
                                            .unwrap_or(Provenance::Unknown);
                                        let joined = prev.join(stored_p);
                                        if joined != prev {
                                            stored_in_param.insert(key, joined);
                                            changed = true;
                                        }
                                    }
                                    PtrOrigin::Multi(roots) => {
                                        let val_orig = if !is_trivial_null_or_undef_ptr(val) {
                                            operand_origin(val, &origin)
                                        } else {
                                            PtrOrigin::Unknown
                                        };
                                        for r in roots {
                                            match r {
                                                PtrRoot::Alloca(root) => {
                                                    let key = (root, None);
                                                    let prev = stored_in_alloca
                                                        .get(&key)
                                                        .copied()
                                                        .unwrap_or(Provenance::Unknown);
                                                    let joined = prev.join(stored_p);
                                                    if joined != prev {
                                                        stored_in_alloca.insert(key, joined);
                                                        changed = true;
                                                    }
                                                    if val_orig != PtrOrigin::Unknown {
                                                        let next_orig =
                                                            match stored_origin_in_alloca.get(&key)
                                                            {
                                                                Some(prev_orig) => {
                                                                    merge_ptr_origins(&[
                                                                        prev_orig.clone(),
                                                                        val_orig.clone(),
                                                                    ])
                                                                }
                                                                None => val_orig.clone(),
                                                            };
                                                        if stored_origin_in_alloca.get(&key)
                                                            != Some(&next_orig)
                                                        {
                                                            stored_origin_in_alloca
                                                                .insert(key, next_orig);
                                                            changed = true;
                                                        }
                                                    }
                                                }
                                                PtrRoot::Param(idx)
                                                    if ctx
                                                        .param_provs
                                                        .get(idx)
                                                        .copied()
                                                        .unwrap_or(Provenance::Unknown)
                                                        .is_private() =>
                                                {
                                                    let key = (idx, None);
                                                    let prev = stored_in_param
                                                        .get(&key)
                                                        .copied()
                                                        .unwrap_or(Provenance::Unknown);
                                                    let joined = prev.join(stored_p);
                                                    if joined != prev {
                                                        stored_in_param.insert(key, joined);
                                                        changed = true;
                                                    }
                                                }
                                                PtrRoot::Param(_) => {}
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    InstKind::Phi { ty, incoming } => {
                        let Some(res) = inst.result else { continue };
                        if !module.ty(*ty).is_pointer() {
                            continue;
                        }
                        let mut acc = Provenance::Unknown;
                        let mut alloca_roots: HashSet<ValueId> = HashSet::new();
                        let mut real_origins: Vec<PtrOrigin> = Vec::new();
                        for (op, _) in incoming {
                            let p = operand_prov(module, op, &prov);
                            let next = acc.join(p);
                            if next == Provenance::Conflict && acc != Provenance::Conflict {
                                conflicts.push(ProvenanceConflict {
                                    func: ctx.func,
                                    func_name: func.name.clone(),
                                    param_context: ctx.param_provs.clone(),
                                    value: res,
                                    lhs: acc,
                                    rhs: p,
                                    reason: "phi merges incompatible pointer provenances"
                                        .to_string(),
                                });
                            }
                            acc = next;
                            if !is_trivial_null_or_undef_ptr(op) {
                                let o = operand_origin(op, &origin);
                                o.for_each_alloca(|root| {
                                    alloca_roots.insert(root);
                                });
                                real_origins.push(o);
                            }
                        }
                        if alloca_roots.len() > 1
                            || (acc == Provenance::PrivateScratch && !alloca_roots.is_empty())
                        {
                            for r in &alloca_roots {
                                if !alloca_escaped[r] {
                                    alloca_escaped.insert(*r, true);
                                    changed = true;
                                }
                            }
                            if acc == Provenance::TypedLocal {
                                acc = Provenance::PrivateScratch;
                            }
                        }
                        if update_prov(&mut prov, res, acc) {
                            changed = true;
                        }
                        let new_orig = merge_ptr_origins(&real_origins);
                        if origin.get(&res) != Some(&new_orig) {
                            origin.insert(res, new_orig);
                            changed = true;
                        }
                    }
                    InstKind::Select {
                        ty,
                        true_val,
                        false_val,
                        ..
                    } => {
                        let Some(res) = inst.result else { continue };
                        if !module.ty(*ty).is_pointer() {
                            continue;
                        }
                        let p1 = operand_prov(module, true_val, &prov);
                        let p2 = operand_prov(module, false_val, &prov);
                        let joined = p1.join(p2);
                        if joined == Provenance::Conflict {
                            conflicts.push(ProvenanceConflict {
                                func: ctx.func,
                                func_name: func.name.clone(),
                                param_context: ctx.param_provs.clone(),
                                value: res,
                                lhs: p1,
                                rhs: p2,
                                reason: "select merges incompatible pointer provenances"
                                    .to_string(),
                            });
                        }
                        let mut real_origins: Vec<PtrOrigin> = Vec::with_capacity(2);
                        let mut alloca_roots: HashSet<ValueId> = HashSet::new();
                        for op in [true_val, false_val] {
                            if !is_trivial_null_or_undef_ptr(op) {
                                let o = operand_origin(op, &origin);
                                o.for_each_alloca(|root| {
                                    alloca_roots.insert(root);
                                });
                                real_origins.push(o);
                            }
                        }
                        if alloca_roots.len() > 1
                            || (joined == Provenance::PrivateScratch && !alloca_roots.is_empty())
                        {
                            for r in &alloca_roots {
                                if !alloca_escaped[r] {
                                    alloca_escaped.insert(*r, true);
                                    changed = true;
                                }
                            }
                        }
                        if update_prov(&mut prov, res, joined) {
                            changed = true;
                        }
                        let new_orig = merge_ptr_origins(&real_origins);
                        if origin.get(&res) != Some(&new_orig) {
                            origin.insert(res, new_orig);
                            changed = true;
                        }
                    }
                    InstKind::Freeze { ty, val } => {
                        let Some(res) = inst.result else { continue };
                        if module.ty(*ty).is_pointer() {
                            let p = operand_prov(module, val, &prov);
                            if update_prov(&mut prov, res, p) {
                                changed = true;
                            }
                            origin.insert(res, operand_origin(val, &origin));
                        }
                    }
                    InstKind::Call {
                        callee,
                        ret_ty,
                        args,
                        ..
                    } => {
                        let callee_name = match callee {
                            Callee::Direct(fid) => Some(module.func(*fid).name.as_str()),
                            Callee::Indirect(_) => None,
                        };
                        let is_noop_annotation = callee_name.is_some_and(|n| {
                            n.starts_with("llvm.var.annotation")
                                || n.starts_with("llvm.lifetime.")
                                || n.starts_with("llvm.experimental.noalias")
                                || n.starts_with("llvm.assume")
                        });
                        if !is_noop_annotation {
                            // Any alloca pointer passed to a callee or mem intrinsic escapes to PrivateScratch.
                            for a in args {
                                operand_origin(a, &origin).for_each_alloca(|root| {
                                    if !alloca_escaped[&root] {
                                        alloca_escaped.insert(root, true);
                                        changed = true;
                                    }
                                });
                            }
                        }
                        // If memcpy copies between local allocas/private params, propagate stored ptrs conservatively.
                        if callee_name.is_some_and(|n| {
                            n.starts_with("llvm.memcpy.") || n.starts_with("llvm.memmove.")
                        }) && args.len() >= 2
                        {
                            let src_provs: Vec<Provenance> = match operand_origin(&args[1], &origin)
                            {
                                PtrOrigin::Alloca { root: src_r, .. } => stored_in_alloca
                                    .iter()
                                    .filter(|((r, _), _)| *r == src_r)
                                    .map(|(_, &p)| p)
                                    .collect(),
                                PtrOrigin::Param { idx: src_pi, .. } => incoming_mem
                                    .iter()
                                    .chain(stored_in_param.iter())
                                    .filter(|((pi, _), _)| *pi == src_pi)
                                    .map(|(_, &p)| p)
                                    .collect(),
                                PtrOrigin::Multi(roots) => {
                                    let mut out = Vec::new();
                                    for r in roots {
                                        match r {
                                            PtrRoot::Alloca(src_r) => {
                                                for (&(ar, _), &p) in &stored_in_alloca {
                                                    if ar == src_r {
                                                        out.push(p);
                                                    }
                                                }
                                            }
                                            PtrRoot::Param(src_pi) => {
                                                for (&(pi, _), &p) in
                                                    incoming_mem.iter().chain(stored_in_param.iter())
                                                {
                                                    if pi == src_pi {
                                                        out.push(p);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    out
                                }
                                PtrOrigin::Unknown | PtrOrigin::Other => Vec::new(),
                            };
                            if !src_provs.is_empty() {
                                match operand_origin(&args[0], &origin) {
                                    PtrOrigin::Alloca { root: dst_r, .. } => {
                                        for sp in src_provs {
                                            let prev = stored_in_alloca
                                                .get(&(dst_r, None))
                                                .copied()
                                                .unwrap_or(Provenance::Unknown);
                                            let joined = prev.join(sp);
                                            if joined != prev {
                                                stored_in_alloca.insert((dst_r, None), joined);
                                                changed = true;
                                            }
                                        }
                                    }
                                    PtrOrigin::Param { idx: dst_pi, .. }
                                        if ctx
                                            .param_provs
                                            .get(dst_pi)
                                            .copied()
                                            .unwrap_or(Provenance::Unknown)
                                            .is_private() =>
                                    {
                                        for sp in src_provs {
                                            let prev = stored_in_param
                                                .get(&(dst_pi, None))
                                                .copied()
                                                .unwrap_or(Provenance::Unknown);
                                            let joined = prev.join(sp);
                                            if joined != prev {
                                                stored_in_param.insert((dst_pi, None), joined);
                                                changed = true;
                                            }
                                        }
                                    }
                                    PtrOrigin::Multi(roots) => {
                                        for r in roots {
                                            match r {
                                                PtrRoot::Alloca(dst_r) => {
                                                    for &sp in &src_provs {
                                                        let prev = stored_in_alloca
                                                            .get(&(dst_r, None))
                                                            .copied()
                                                            .unwrap_or(Provenance::Unknown);
                                                        let joined = prev.join(sp);
                                                        if joined != prev {
                                                            stored_in_alloca
                                                                .insert((dst_r, None), joined);
                                                            changed = true;
                                                        }
                                                    }
                                                }
                                                PtrRoot::Param(dst_pi)
                                                    if ctx
                                                        .param_provs
                                                        .get(dst_pi)
                                                        .copied()
                                                        .unwrap_or(Provenance::Unknown)
                                                        .is_private() =>
                                                {
                                                    for &sp in &src_provs {
                                                        let prev = stored_in_param
                                                            .get(&(dst_pi, None))
                                                            .copied()
                                                            .unwrap_or(Provenance::Unknown);
                                                        let joined = prev.join(sp);
                                                        if joined != prev {
                                                            stored_in_param
                                                                .insert((dst_pi, None), joined);
                                                            changed = true;
                                                        }
                                                    }
                                                }
                                                PtrRoot::Param(_) => {}
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }

                        if let Callee::Direct(target_fid) = callee {
                            let target_fn = module.func(*target_fid);
                            if !target_fn.is_declaration {
                                let mut callee_param_provs =
                                    Vec::with_capacity(target_fn.params.len());
                                let mut call_mem = ParamMemMap::new();
                                for (pi, p) in target_fn.params.iter().enumerate() {
                                    if module.ty(p.ty).is_pointer() {
                                        let arg_p = args
                                            .get(pi)
                                            .map_or(Provenance::Unknown, |a| {
                                                let ap = operand_prov(module, a, &prov);
                                                // Escaped alloca passed as param is PrivateScratch.
                                                if ap == Provenance::TypedLocal {
                                                    Provenance::PrivateScratch
                                                } else {
                                                    ap
                                                }
                                            });
                                        callee_param_provs.push(arg_p);
                                        // Top-down: pass caller's stored-pointer provenances for
                                        // PrivateScratch arguments into the callee's frame.
                                        if arg_p.is_private()
                                            && let Some(arg) = args.get(pi)
                                        {
                                            match operand_origin(arg, &origin) {
                                                PtrOrigin::Alloca {
                                                    root,
                                                    const_offset: arg_off,
                                                    ..
                                                } => {
                                                    for (&(r, store_off), &sp) in &stored_in_alloca
                                                    {
                                                        if r != root || sp == Provenance::Unknown {
                                                            continue;
                                                        }
                                                        let shifted = match (arg_off, store_off) {
                                                            (Some(base), Some(so)) => {
                                                                if so >= base {
                                                                    Some(so - base)
                                                                } else {
                                                                    continue;
                                                                }
                                                            }
                                                            _ => None,
                                                        };
                                                        let key = (pi, shifted);
                                                        let prev = call_mem
                                                            .get(&key)
                                                            .copied()
                                                            .unwrap_or(Provenance::Unknown);
                                                        call_mem.insert(key, prev.join(sp));
                                                    }
                                                }
                                                PtrOrigin::Param {
                                                    idx: caller_pi,
                                                    const_offset: arg_off,
                                                } => {
                                                    for (&(cpi, store_off), &sp) in incoming_mem
                                                        .iter()
                                                        .chain(stored_in_param.iter())
                                                    {
                                                        if cpi != caller_pi
                                                            || sp == Provenance::Unknown
                                                        {
                                                            continue;
                                                        }
                                                        let shifted = match (arg_off, store_off) {
                                                            (Some(base), Some(so)) => {
                                                                if so >= base {
                                                                    Some(so - base)
                                                                } else {
                                                                    continue;
                                                                }
                                                            }
                                                            _ => None,
                                                        };
                                                        let key = (pi, shifted);
                                                        let prev = call_mem
                                                            .get(&key)
                                                            .copied()
                                                            .unwrap_or(Provenance::Unknown);
                                                        call_mem.insert(key, prev.join(sp));
                                                    }
                                                }
                                                PtrOrigin::Multi(roots) => {
                                                    let key = (pi, None);
                                                    for r in roots {
                                                        match r {
                                                            PtrRoot::Alloca(root) => {
                                                                for (&(sr, _), &sp) in
                                                                    &stored_in_alloca
                                                                {
                                                                    if sr != root
                                                                        || sp == Provenance::Unknown
                                                                    {
                                                                        continue;
                                                                    }
                                                                    let prev = call_mem
                                                                        .get(&key)
                                                                        .copied()
                                                                        .unwrap_or(
                                                                            Provenance::Unknown,
                                                                        );
                                                                    call_mem
                                                                        .insert(key, prev.join(sp));
                                                                }
                                                            }
                                                            PtrRoot::Param(caller_pi) => {
                                                                for (&(cpi, _), &sp) in incoming_mem
                                                                    .iter()
                                                                    .chain(stored_in_param.iter())
                                                                {
                                                                    if cpi != caller_pi
                                                                        || sp == Provenance::Unknown
                                                                    {
                                                                        continue;
                                                                    }
                                                                    let prev = call_mem
                                                                        .get(&key)
                                                                        .copied()
                                                                        .unwrap_or(
                                                                            Provenance::Unknown,
                                                                        );
                                                                    call_mem
                                                                        .insert(key, prev.join(sp));
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                PtrOrigin::Unknown | PtrOrigin::Other => {}
                                            }
                                        }
                                    } else {
                                        callee_param_provs.push(Provenance::Unknown);
                                    }
                                }
                                let callee_ctx = FuncContext {
                                    func: *target_fid,
                                    param_provs: callee_param_provs,
                                };
                                // Bottom-up: propagate pointers stored by the callee into its
                                // parameters back into the caller's allocas/parameters.
                                if let Some(callee_state) = all_states.get(&callee_ctx) {
                                    for (&(callee_pi, callee_off), &sp) in
                                        &callee_state.stored_in_param
                                    {
                                        if sp == Provenance::Unknown {
                                            continue;
                                        }
                                        let Some(arg) = args.get(callee_pi) else {
                                            continue;
                                        };
                                        match operand_origin(arg, &origin) {
                                            PtrOrigin::Alloca {
                                                root,
                                                const_offset: arg_off,
                                                ..
                                            } => {
                                                let combined = match (arg_off, callee_off) {
                                                    (Some(a), Some(b)) => a.checked_add(b),
                                                    _ => None,
                                                };
                                                let key = (root, combined);
                                                let prev = stored_in_alloca
                                                    .get(&key)
                                                    .copied()
                                                    .unwrap_or(Provenance::Unknown);
                                                let joined = prev.join(sp);
                                                if joined != prev {
                                                    stored_in_alloca.insert(key, joined);
                                                    changed = true;
                                                }
                                            }
                                            PtrOrigin::Param {
                                                idx: caller_pi,
                                                const_offset: arg_off,
                                            } if ctx
                                                .param_provs
                                                .get(caller_pi)
                                                .copied()
                                                .unwrap_or(Provenance::Unknown)
                                                .is_private() =>
                                            {
                                                let combined = match (arg_off, callee_off) {
                                                    (Some(a), Some(b)) => a.checked_add(b),
                                                    _ => None,
                                                };
                                                let key = (caller_pi, combined);
                                                let prev = stored_in_param
                                                    .get(&key)
                                                    .copied()
                                                    .unwrap_or(Provenance::Unknown);
                                                let joined = prev.join(sp);
                                                if joined != prev {
                                                    stored_in_param.insert(key, joined);
                                                    changed = true;
                                                }
                                            }
                                            PtrOrigin::Multi(roots) => {
                                                for r in roots {
                                                    match r {
                                                        PtrRoot::Alloca(root) => {
                                                            let key = (root, None);
                                                            let prev = stored_in_alloca
                                                                .get(&key)
                                                                .copied()
                                                                .unwrap_or(Provenance::Unknown);
                                                            let joined = prev.join(sp);
                                                            if joined != prev {
                                                                stored_in_alloca
                                                                    .insert(key, joined);
                                                                changed = true;
                                                            }
                                                        }
                                                        PtrRoot::Param(caller_pi)
                                                            if ctx
                                                                .param_provs
                                                                .get(caller_pi)
                                                                .copied()
                                                                .unwrap_or(Provenance::Unknown)
                                                                .is_private() =>
                                                        {
                                                            let key = (caller_pi, None);
                                                            let prev = stored_in_param
                                                                .get(&key)
                                                                .copied()
                                                                .unwrap_or(Provenance::Unknown);
                                                            let joined = prev.join(sp);
                                                            if joined != prev {
                                                                stored_in_param.insert(key, joined);
                                                                changed = true;
                                                            }
                                                        }
                                                        PtrRoot::Param(_) => {}
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                if let Some(res) = inst.result
                                    && module.ty(*ret_ty).is_pointer()
                                {
                                    let ret_p = all_states
                                        .get(&callee_ctx)
                                        .map_or(Provenance::Unknown, |s| s.return_prov);
                                    if update_prov(&mut prov, res, ret_p) {
                                        changed = true;
                                    }
                                    let ret_orig = match all_states
                                        .get(&callee_ctx)
                                        .map(|s| s.return_origin)
                                    {
                                        Some(ReturnOrigin::Param(pi)) => {
                                            match args.get(pi).map(|a| operand_origin(a, &origin)) {
                                                Some(PtrOrigin::Alloca { root, .. }) => {
                                                    PtrOrigin::Alloca {
                                                        root,
                                                        const_offset: None,
                                                        typed_path: false,
                                                    }
                                                }
                                                Some(PtrOrigin::Param { idx, .. }) => {
                                                    PtrOrigin::Param {
                                                        idx,
                                                        const_offset: None,
                                                    }
                                                }
                                                Some(PtrOrigin::Multi(roots)) => {
                                                    PtrOrigin::Multi(roots)
                                                }
                                                _ => PtrOrigin::Other,
                                            }
                                        }
                                        _ => PtrOrigin::Other,
                                    };
                                    if origin.get(&res) != Some(&ret_orig) {
                                        origin.insert(res, ret_orig);
                                        changed = true;
                                    }
                                }
                                discovered_callees.push((callee_ctx, call_mem));
                            } else if let Some(res) = inst.result
                                && module.ty(*ret_ty).is_pointer()
                            {
                                let p = match module.ty(*ret_ty) {
                                    LlvmType::Pointer { addrspace: 3 } => Provenance::Workgroup,
                                    _ => Provenance::Psb,
                                };
                                if update_prov(&mut prov, res, p) {
                                    changed = true;
                                }
                                origin.entry(res).or_insert(PtrOrigin::Other);
                            }
                        }
                    }
                    _ => {}
                }
            }

            if let super::ir::Terminator::Ret(Some(op)) = &bb.term
                && module.ty(func.ret_ty).is_pointer()
            {
                let p = operand_prov(module, op, &prov);
                let next = return_prov.join(p);
                if next != return_prov {
                    return_prov = next;
                    changed = true;
                }
                if !is_trivial_null_or_undef_ptr(op) {
                    let ro = match operand_origin(op, &origin) {
                        PtrOrigin::Param { idx, .. } => ReturnOrigin::Param(idx),
                        _ => ReturnOrigin::Other,
                    };
                    let next_ro = return_origin.join(ro);
                    if next_ro != return_origin {
                        return_origin = next_ro;
                        changed = true;
                    }
                }
            }
        }

        // If Phase 2 (`fallback_psb = true`) discovered any new non-`Psb`
        // (e.g. `PrivateScratch`) stored pointer in a local alloca or private
        // parameter — for example via a callee whose `FuncContext` only matched
        // `all_states` once another argument defaulted to `Psb` — restart from
        // a clean `prov` map with those newly discovered non-`Psb` entries
        // pre-seeded so earlier loads do not retain a stale speculative `Psb`
        // that conflicts with the true `PrivateScratch` provenance.
        if fallback_psb && fb_restarts < 4 {
            let mut discovered_non_psb = false;
            for (&key, &p) in &stored_in_alloca {
                if matches!(
                    p,
                    Provenance::PrivateScratch | Provenance::Workgroup | Provenance::ConstGlobal
                ) {
                    let prev = clean_alloca_mem
                        .get(&key)
                        .copied()
                        .unwrap_or(Provenance::Unknown);
                    let joined = prev.join(p);
                    if joined != prev {
                        clean_alloca_mem.insert(key, joined);
                        discovered_non_psb = true;
                    }
                }
            }
            for (&key, &p) in &stored_in_param {
                if matches!(
                    p,
                    Provenance::PrivateScratch | Provenance::Workgroup | Provenance::ConstGlobal
                ) {
                    let prev = clean_param_mem
                        .get(&key)
                        .copied()
                        .unwrap_or(Provenance::Unknown);
                    let joined = prev.join(p);
                    if joined != prev {
                        clean_param_mem.insert(key, joined);
                        discovered_non_psb = true;
                    }
                }
            }
            if discovered_non_psb {
                fb_restarts += 1;
                stored_in_alloca = clean_alloca_mem.clone();
                stored_in_param = clean_param_mem.clone();
                prov.clear();
                for (p, &pp) in func.params.iter().zip(&ctx.param_provs) {
                    if module.ty(p.ty).is_pointer() {
                        prov.insert(p.value, pp);
                    }
                }
                for bb in &func.blocks {
                    for inst in &bb.insts {
                        if let (
                            Some(res),
                            InstKind::Alloca { addrspace, .. },
                        ) = (inst.result, &inst.kind)
                        {
                            if *addrspace == 3 {
                                prov.insert(res, Provenance::Workgroup);
                            } else {
                                let desired = if alloca_escaped.get(&res).copied().unwrap_or(false)
                                {
                                    Provenance::PrivateScratch
                                } else {
                                    Provenance::TypedLocal
                                };
                                prov.insert(res, desired);
                            }
                        }
                    }
                }
                return_prov = Provenance::Unknown;
                return_origin = ReturnOrigin::Unknown;
                fallback_psb = false;
                continue;
            }
        }

        if !changed {
            if !fallback_psb {
                clean_alloca_mem = stored_in_alloca.clone();
                clean_param_mem = stored_in_param.clone();
                fallback_psb = true;
                continue;
            }
            break;
        }
    }

    // Resolve any remaining `Provenance::Unknown` local pointer values (e.g.
    // Phis/Selects of `null`/`undef` created by CFG structurization or call-site
    // merging) backward from their pointer uses so SPIR-V lowering assigns the
    // matching pointer width (`u32` vs `u64`) instead of defaulting `Unknown`
    // to `Psb` (`u64`) inside a `PrivateScratch` `OpPhi`.
    let param_values: HashSet<ValueId> = func.params.iter().map(|p| p.value).collect();
    loop {
        let mut demand: HashMap<ValueId, Provenance> = HashMap::new();
        let mut record_demand = |op: &Operand, needed: Provenance| {
            if matches!(needed, Provenance::Unknown | Provenance::Conflict) {
                return;
            }
            let needed = if needed == Provenance::TypedLocal {
                Provenance::PrivateScratch
            } else {
                needed
            };
            if let Operand::Value(v) = op
                && !param_values.contains(v)
                && module.ty(func.value_ty(*v)).is_pointer()
                && prov.get(v).copied().unwrap_or(Provenance::Unknown) == Provenance::Unknown
            {
                let e = demand.entry(*v).or_insert(Provenance::Unknown);
                *e = e.join(needed);
            }
        };
        for bb in &func.blocks {
            for inst in &bb.insts {
                let Some(res) = inst.result else { continue };
                let res_p = prov.get(&res).copied().unwrap_or(Provenance::Unknown);
                match &inst.kind {
                    InstKind::Phi { incoming, .. } => {
                        for (op, _) in incoming {
                            record_demand(op, res_p);
                        }
                    }
                    InstKind::Select {
                        true_val,
                        false_val,
                        ..
                    } => {
                        record_demand(true_val, res_p);
                        record_demand(false_val, res_p);
                    }
                    InstKind::Gep { ptr, .. } | InstKind::Freeze { val: ptr, .. } => {
                        record_demand(ptr, res_p);
                    }
                    InstKind::Cast {
                        op: CastOp::BitCast | CastOp::AddrSpaceCast,
                        val,
                        ..
                    } => {
                        record_demand(val, res_p);
                    }
                    _ => {}
                }
            }
        }
        let mut back_changed = false;
        for (v, dp) in demand {
            if !matches!(dp, Provenance::Unknown | Provenance::Conflict) {
                prov.insert(v, dp);
                back_changed = true;
            }
        }
        if !back_changed {
            break;
        }
    }

    let alloca_class = alloca_escaped
        .into_iter()
        .map(|(v, esc)| {
            (
                v,
                if esc {
                    AllocaClass::PrivateScratch
                } else {
                    AllocaClass::TypedLocal
                },
            )
        })
        .collect();

    (
        FuncState {
            value_prov: prov,
            return_prov,
            return_origin,
            stored_in_param,
            alloca_class,
            conflicts,
        },
        discovered_callees,
    )
}

fn update_prov(map: &mut HashMap<ValueId, Provenance>, v: ValueId, new_p: Provenance) -> bool {
    let prev = map.get(&v).copied().unwrap_or(Provenance::Unknown);
    let joined = prev.join(new_p);
    if joined != prev || !map.contains_key(&v) {
        map.insert(v, joined);
        true
    } else {
        false
    }
}

fn operand_prov(
    module: &PsbModule,
    op: &Operand,
    prov: &HashMap<ValueId, Provenance>,
) -> Provenance {
    match op {
        Operand::Value(v) => prov.get(v).copied().unwrap_or(Provenance::Unknown),
        Operand::Const(c) => const_prov(module, c),
        Operand::Metadata => Provenance::Unknown,
    }
}

fn const_prov(module: &PsbModule, c: &Constant) -> Provenance {
    match c {
        Constant::Null(_) | Constant::Undef(_) | Constant::Poison(_) => Provenance::Unknown,
        Constant::GlobalRef { global, .. } => global_prov(module, *global),
        Constant::FuncRef { .. } => Provenance::ConstGlobal,
        Constant::ConstGep { base, .. } => const_prov(module, base),
        Constant::ConstCast { op, val, ty } => match op {
            CastOp::IntToPtr => Provenance::Psb,
            CastOp::AddrSpaceCast => match module.ty(*ty) {
                LlvmType::Pointer { addrspace: 3 } => Provenance::Workgroup,
                _ => const_prov(module, val),
            },
            _ => const_prov(module, val),
        },
        _ => Provenance::Unknown,
    }
}

fn global_prov(module: &PsbModule, gid: GlobalId) -> Provenance {
    let g = module.global(gid);
    if g.addrspace == 3 {
        Provenance::Workgroup
    } else {
        Provenance::ConstGlobal
    }
}

fn operand_origin(op: &Operand, origin: &HashMap<ValueId, PtrOrigin>) -> PtrOrigin {
    match op {
        Operand::Value(v) => origin.get(v).cloned().unwrap_or(PtrOrigin::Unknown),
        op if is_trivial_null_or_undef_ptr(op) => PtrOrigin::Unknown,
        _ => PtrOrigin::Other,
    }
}

fn is_trivial_null_or_undef_ptr(op: &Operand) -> bool {
    matches!(
        op,
        Operand::Const(Constant::Poison(_) | Constant::Undef(_) | Constant::Null(_))
    )
}

fn merge_ptr_origins(origins: &[PtrOrigin]) -> PtrOrigin {
    let mut non_unknown = origins
        .iter()
        .filter(|o| !matches!(o, PtrOrigin::Unknown));
    let Some(first) = non_unknown.next() else {
        return PtrOrigin::Unknown;
    };
    // Fast path: all origins share a single `Alloca` or `Param` root (keeps exact offset).
    match first {
        PtrOrigin::Alloca {
            root,
            const_offset,
            typed_path,
        } => {
            let mut merged_off = *const_offset;
            let mut merged_typed = *typed_path;
            let mut same_root = true;
            for o in non_unknown {
                match o {
                    PtrOrigin::Alloca {
                        root: r2,
                        const_offset: off2,
                        typed_path: tp2,
                    } if r2 == root => {
                        if merged_off != *off2 {
                            merged_off = None;
                            merged_typed = false;
                        } else {
                            merged_typed &= *tp2;
                        }
                    }
                    PtrOrigin::Other => return PtrOrigin::Other,
                    _ => {
                        same_root = false;
                        break;
                    }
                }
            }
            if same_root {
                return PtrOrigin::Alloca {
                    root: *root,
                    const_offset: merged_off,
                    typed_path: merged_typed,
                };
            }
        }
        PtrOrigin::Param { idx, const_offset } => {
            let mut merged_off = *const_offset;
            let mut same_root = true;
            for o in non_unknown {
                match o {
                    PtrOrigin::Param {
                        idx: i2,
                        const_offset: off2,
                    } if i2 == idx => {
                        if merged_off != *off2 {
                            merged_off = None;
                        }
                    }
                    PtrOrigin::Other => return PtrOrigin::Other,
                    _ => {
                        same_root = false;
                        break;
                    }
                }
            }
            if same_root {
                return PtrOrigin::Param {
                    idx: *idx,
                    const_offset: merged_off,
                };
            }
        }
        PtrOrigin::Other => return PtrOrigin::Other,
        PtrOrigin::Multi(_) | PtrOrigin::Unknown => {}
    }

    // Multi-root path: union distinct local/parameter roots up to `MAX_MULTI_PTR_ROOTS`.
    let mut roots: Vec<PtrRoot> = Vec::new();
    for o in origins {
        match o {
            PtrOrigin::Unknown => {}
            PtrOrigin::Other => return PtrOrigin::Other,
            PtrOrigin::Alloca { root, .. } => roots.push(PtrRoot::Alloca(*root)),
            PtrOrigin::Param { idx, .. } => roots.push(PtrRoot::Param(*idx)),
            PtrOrigin::Multi(rs) => roots.extend_from_slice(rs),
        }
    }
    roots.sort_unstable();
    roots.dedup();
    if roots.is_empty() {
        PtrOrigin::Unknown
    } else if roots.len() == 1 {
        match roots[0] {
            PtrRoot::Alloca(root) => PtrOrigin::Alloca {
                root,
                const_offset: None,
                typed_path: false,
            },
            PtrRoot::Param(idx) => PtrOrigin::Param {
                idx,
                const_offset: None,
            },
        }
    } else if roots.len() <= MAX_MULTI_PTR_ROOTS {
        PtrOrigin::Multi(roots)
    } else {
        PtrOrigin::Other
    }
}

fn is_struct_or_array_type(module: &PsbModule, ty: TypeId) -> bool {
    matches!(
        module.ty(ty),
        LlvmType::Struct { .. } | LlvmType::Array { .. }
    )
}

fn compute_const_gep_offset(
    module: &PsbModule,
    elem_ty: TypeId,
    indices: &[Operand],
) -> Option<i64> {
    let first = indices.first()?.as_const()?.as_u128()? as i64;
    let (elem_size, _) = module.type_size_align(elem_ty);
    let mut off = first.checked_mul(elem_size as i64)?;
    let mut cur_ty = elem_ty;
    for idx_op in &indices[1..] {
        let idx = idx_op.as_const()?.as_u128()? as i64;
        match module.ty(cur_ty) {
            LlvmType::Struct { fields, packed, .. } => {
                let fi = usize::try_from(idx).ok()?;
                if fi >= fields.len() {
                    return None;
                }
                let mut field_off = 0u64;
                for &ft in &fields[..fi] {
                    let (fs, fa) = module.type_size_align(ft);
                    let a = if *packed { 1 } else { fa };
                    field_off = align_up(field_off, a) + fs;
                }
                let (_, target_align) = module.type_size_align(fields[fi]);
                let a = if *packed { 1 } else { target_align };
                field_off = align_up(field_off, a);
                off = off.checked_add(field_off as i64)?;
                cur_ty = fields[fi];
            }
            LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                let (es, _) = module.type_size_align(*elem);
                off = off.checked_add(idx.checked_mul(es as i64)?)?;
                cur_ty = *elem;
            }
            _ => return None,
        }
    }
    Some(off)
}

fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

/// Eliminate mixed-provenance `phi ptr` / `select ptr` chains that Clang's
/// `SimplifyCFG` / `InstCombine` creates when sinking `load` instructions across
/// branches that select between a device (`Psb`) pointer and a local stack
/// (`PrivateScratch`) pointer.
///
/// Vulkan SPIR-V forbids mixing `PhysicalStorageBuffer` and `Function`/`Private`
/// pointers inside a single `OpPhi` or `OpSelect`. This pass hoists each
/// non-volatile, non-atomic `Load` back above its mixed `Phi` (splitting
/// critical edges so no untaken edge ever loads) and splits mixed `Select`
/// loads into a reducible diamond (`br cond -> load true / load false -> phi`),
/// preserving exact memory semantics (zero speculative loads) and verifying SSA
/// dominance and CFG reducibility on every modified function.
///
/// Returns the number of mixed-provenance pointer nodes eliminated.
pub fn unsink_mixed_pointer_loads(module: &mut PsbModule) -> Result<usize, TranslateError> {
    let mut total_eliminated = 0usize;
    for _round in 0..8 {
        let res = analyze_module(module);
        if res.conflicts.is_empty() {
            break;
        }
        let mut by_func: BTreeMap<FuncId, HashSet<ValueId>> = BTreeMap::new();
        for c in &res.conflicts {
            by_func.entry(c.func).or_default().insert(c.value);
        }
        let mut round_progress = 0usize;
        for (fid, conflict_vals) in by_func {
            let func = module.func_mut(fid);
            let mut fn_progress = 0usize;
            fn_progress += unsink_phi_loads_in_function(func, &conflict_vals);
            fn_progress += distribute_geps_through_selects(func, &conflict_vals);
            fn_progress += split_select_loads_in_function(func, &conflict_vals);
            if fn_progress > 0 {
                verify_function(func)?;
                round_progress += fn_progress;
            }
        }
        total_eliminated += round_progress;
        if round_progress == 0 {
            break;
        }
    }
    Ok(total_eliminated)
}

fn may_write_memory_inst(inst: &Inst) -> bool {
    matches!(
        &inst.kind,
        InstKind::Store { .. }
            | InstKind::AtomicRmw { .. }
            | InstKind::CmpXchg { .. }
            | InstKind::Fence { .. }
            | InstKind::Call { .. }
    )
}

fn collect_value_uses(func: &PsbFunction, target: ValueId) -> Vec<(usize, usize, bool)> {
    // Returns `(bb_idx, inst_idx, is_terminator)` for every use of `target`.
    let mut uses = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            let mut count = 0usize;
            inst.kind.visit_operands(|op| {
                if matches!(op, Operand::Value(v) if *v == target) {
                    count += 1;
                }
            });
            for _ in 0..count {
                uses.push((bi, ii, false));
            }
        }
        let mut tcount = 0usize;
        bb.term.visit_operands(|op| {
            if matches!(op, Operand::Value(v) if *v == target) {
                tcount += 1;
            }
        });
        for _ in 0..tcount {
            uses.push((bi, usize::MAX, true));
        }
    }
    uses
}

fn unsink_phi_loads_in_function(func: &mut PsbFunction, conflict_vals: &HashSet<ValueId>) -> usize {
    let mut eliminated = 0usize;
    loop {
        // Find a conflicting `Phi` in `func` whose ONLY uses are non-volatile,
        // non-atomic `Load`s in the same basic block with no intervening memory writes.
        let mut candidate: Option<(usize, ValueId, Vec<(Operand, BlockId)>, Vec<usize>)> = None;
        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                let (Some(phi_val), InstKind::Phi { incoming, .. }) = (inst.result, &inst.kind)
                else {
                    continue;
                };
                if !conflict_vals.contains(&phi_val) {
                    continue;
                }
                let uses = collect_value_uses(func, phi_val);
                if uses.is_empty() {
                    continue;
                }
                let mut load_indices = Vec::new();
                let mut all_valid_loads = true;
                for (ubi, uii, is_term) in uses {
                    if is_term || ubi != bi {
                        all_valid_loads = false;
                        break;
                    }
                    match &bb.insts[uii].kind {
                        InstKind::Load {
                            volatile: false,
                            atomic_ordering: None,
                            ptr: Operand::Value(p),
                            ..
                        } if *p == phi_val => {
                            if !load_indices.contains(&uii) {
                                load_indices.push(uii);
                            }
                        }
                        _ => {
                            all_valid_loads = false;
                            break;
                        }
                    }
                }
                if !all_valid_loads || load_indices.is_empty() {
                    continue;
                }
                let max_load_idx = *load_indices.iter().max().unwrap();
                let has_intervening_write = bb.insts[..max_load_idx]
                    .iter()
                    .any(may_write_memory_inst);
                if has_intervening_write {
                    continue;
                }
                load_indices.sort_unstable();
                candidate = Some((bi, phi_val, incoming.clone(), load_indices));
                break;
            }
            if candidate.is_some() {
                break;
            }
        }

        let Some((phi_bb_idx, phi_val, incoming, load_indices)) = candidate else {
            break;
        };
        let phi_bb_id = func.blocks[phi_bb_idx].id;

        // Gather the load specs before mutating `func.blocks`.
        let load_specs: Vec<(usize, ValueId, TypeId, u32)> = load_indices
            .iter()
            .filter_map(|&li| {
                let inst = &func.blocks[phi_bb_idx].insts[li];
                if let (
                    Some(res),
                    InstKind::Load {
                        ty,
                        align,
                        volatile: false,
                        atomic_ordering: None,
                        ..
                    },
                ) = (inst.result, &inst.kind)
                {
                    Some((li, res, *ty, *align))
                } else {
                    None
                }
            })
            .collect();

        // Deduplicate incoming edges by predecessor block ID while preserving order.
        let mut unique_edges: Vec<(Operand, BlockId)> = Vec::new();
        for (op, pred_bb) in &incoming {
            if !unique_edges.iter().any(|(_, b)| *b == *pred_bb) {
                unique_edges.push((op.clone(), *pred_bb));
            }
        }

        // For each incoming predecessor, determine (or create via critical-edge
        // splitting) the unique single-successor block that feeds `phi_bb_id`.
        let mut edge_targets: Vec<(Operand, BlockId)> = Vec::with_capacity(unique_edges.len());
        for (op, pred_bb_id) in unique_edges {
            let pred_idx = pred_bb_id.0 as usize;
            let is_uncond_direct =
                matches!(func.blocks[pred_idx].term, Terminator::Br(t) if t == phi_bb_id);
            let target_bb_id = if is_uncond_direct {
                pred_bb_id
            } else {
                // Split critical edge `pred_bb_id -> phi_bb_id`.
                let edge_bb_id = BlockId(func.blocks.len() as u32);
                func.blocks[pred_idx].term.visit_successors_mut(|s| {
                    if *s == phi_bb_id {
                        *s = edge_bb_id;
                    }
                });
                // Update every Phi in `phi_bb` to reference `edge_bb_id` instead of `pred_bb_id`.
                for pinst in &mut func.blocks[phi_bb_idx].insts {
                    if let InstKind::Phi {
                        incoming: p_inc, ..
                    } = &mut pinst.kind
                    {
                        let mut seen_new = false;
                        let mut new_inc = Vec::with_capacity(p_inc.len());
                        for (val, b) in p_inc.drain(..) {
                            if b == pred_bb_id {
                                if !seen_new {
                                    new_inc.push((val, edge_bb_id));
                                    seen_new = true;
                                }
                            } else {
                                new_inc.push((val, b));
                            }
                        }
                        *p_inc = new_inc;
                    }
                }
                func.blocks.push(BasicBlock {
                    id: edge_bb_id,
                    insts: Vec::new(),
                    term: Terminator::Br(phi_bb_id),
                });
                edge_bb_id
            };
            edge_targets.push((op, target_bb_id));
        }

        // Hoist each load into the incoming blocks and build replacement value Phis.
        let mut replacement_phis: Vec<Inst> = Vec::with_capacity(load_specs.len());
        for &(_li, load_res, load_ty, load_align) in &load_specs {
            let mut phi_in: Vec<(Operand, BlockId)> = Vec::with_capacity(edge_targets.len());
            for (ptr_op, target_bb_id) in &edge_targets {
                let loaded_op = match ptr_op {
                    Operand::Const(Constant::Undef(_) | Constant::Poison(_)) => {
                        Operand::Const(Constant::Poison(load_ty))
                    }
                    _ => {
                        let v = func.alloc_value(load_ty);
                        func.blocks[target_bb_id.0 as usize].insts.push(Inst {
                            result: Some(v),
                            kind: InstKind::Load {
                                ty: load_ty,
                                ptr: ptr_op.clone(),
                                align: load_align,
                                volatile: false,
                                atomic_ordering: None,
                            },
                        });
                        Operand::Value(v)
                    }
                };
                phi_in.push((loaded_op, *target_bb_id));
            }
            replacement_phis.push(Inst {
                result: Some(load_res),
                kind: InstKind::Phi {
                    ty: load_ty,
                    incoming: phi_in,
                },
            });
        }

        // Remove the hoisted loads and the dead pointer Phi, and insert replacement
        // value Phis at the top of `phi_bb`.
        let remove_load_set: HashSet<usize> = load_specs.iter().map(|&(li, ..)| li).collect();
        let old_insts = std::mem::take(&mut func.blocks[phi_bb_idx].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        // Keep existing Phis (minus `phi_val`), then append `replacement_phis`, then non-Phis.
        let mut non_phis = Vec::new();
        for (ii, inst) in old_insts.into_iter().enumerate() {
            if inst.result == Some(phi_val) || remove_load_set.contains(&ii) {
                continue;
            }
            if matches!(inst.kind, InstKind::Phi { .. }) {
                new_insts.push(inst);
            } else {
                non_phis.push(inst);
            }
        }
        new_insts.extend(replacement_phis);
        new_insts.extend(non_phis);
        func.blocks[phi_bb_idx].insts = new_insts;
        eliminated += 1;
    }
    eliminated
}

/// Push `getelementptr` through a conflicting pointer `select` so downstream
/// `split_select_loads_in_function` can split `select -> load` diamonds cleanly:
/// `gep (select c, a, b), idx` -> `select c, (gep a, idx), (gep b, idx)`.
fn distribute_geps_through_selects(
    func: &mut PsbFunction,
    conflict_vals: &HashSet<ValueId>,
) -> usize {
    let mut select_defs: HashMap<ValueId, (TypeId, Operand, Operand, Operand)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let (
                Some(res),
                InstKind::Select {
                    ty,
                    cond,
                    true_val,
                    false_val,
                },
            ) = (inst.result, &inst.kind)
                && conflict_vals.contains(&res)
            {
                select_defs.insert(
                    res,
                    (*ty, cond.clone(), true_val.clone(), false_val.clone()),
                );
            }
        }
    }
    if select_defs.is_empty() {
        return 0;
    }

    let mut distributed = 0usize;
    let mut touched_selects: HashSet<ValueId> = HashSet::new();
    for bi in 0..func.blocks.len() {
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            if let (
                Some(gep_res),
                InstKind::Gep {
                    elem_ty,
                    ptr: Operand::Value(base_v),
                    indices,
                    ..
                },
            ) = (inst.result, &inst.kind)
                && let Some((sel_ty, cond, p_t, p_f)) = select_defs.get(base_v)
            {
                let gep_ty = func.value_ty(gep_res);
                let v_t = func.alloc_value(gep_ty);
                let v_f = func.alloc_value(gep_ty);
                new_insts.push(Inst {
                    result: Some(v_t),
                    kind: InstKind::Gep {
                        elem_ty: *elem_ty,
                        ptr: p_t.clone(),
                        indices: indices.clone(),
                        inbounds: false,
                    },
                });
                new_insts.push(Inst {
                    result: Some(v_f),
                    kind: InstKind::Gep {
                        elem_ty: *elem_ty,
                        ptr: p_f.clone(),
                        indices: indices.clone(),
                        inbounds: false,
                    },
                });
                new_insts.push(Inst {
                    result: Some(gep_res),
                    kind: InstKind::Select {
                        ty: *sel_ty,
                        cond: cond.clone(),
                        true_val: Operand::Value(v_t),
                        false_val: Operand::Value(v_f),
                    },
                });
                touched_selects.insert(*base_v);
                distributed += 1;
                continue;
            }
            new_insts.push(inst);
        }
        func.blocks[bi].insts = new_insts;
    }

    // Remove any original select that now has zero uses.
    for sel_val in touched_selects {
        if collect_value_uses(func, sel_val).is_empty() {
            for bb in &mut func.blocks {
                bb.insts.retain(|inst| inst.result != Some(sel_val));
            }
        }
    }
    distributed
}

fn split_select_loads_in_function(
    func: &mut PsbFunction,
    conflict_vals: &HashSet<ValueId>,
) -> usize {
    let mut eliminated = 0usize;
    loop {
        // Find a conflicting `Select` whose ONLY uses are non-volatile, non-atomic `Load`s.
        let mut candidate: Option<(ValueId, Operand, Operand, Operand)> = None;
        for bb in &func.blocks {
            for inst in &bb.insts {
                let (
                    Some(sel_val),
                    InstKind::Select {
                        cond,
                        true_val,
                        false_val,
                        ..
                    },
                ) = (inst.result, &inst.kind)
                else {
                    continue;
                };
                if !conflict_vals.contains(&sel_val) {
                    continue;
                }
                let uses = collect_value_uses(func, sel_val);
                if uses.is_empty() {
                    continue;
                }
                let all_loads = uses.iter().all(|&(ubi, uii, is_term)| {
                    !is_term
                        && matches!(
                            &func.blocks[ubi].insts[uii].kind,
                            InstKind::Load {
                                volatile: false,
                                atomic_ordering: None,
                                ptr: Operand::Value(p),
                                ..
                            } if *p == sel_val
                        )
                });
                if all_loads {
                    candidate = Some((sel_val, cond.clone(), true_val.clone(), false_val.clone()));
                    break;
                }
            }
            if candidate.is_some() {
                break;
            }
        }

        let Some((sel_val, cond, true_ptr, false_ptr)) = candidate else {
            break;
        };

        // Split every `Load` using `sel_val` into a reducible diamond.
        loop {
            let mut next_load: Option<(usize, usize, ValueId, TypeId, u32)> = None;
            'search: for (bi, bb) in func.blocks.iter().enumerate() {
                for (ii, inst) in bb.insts.iter().enumerate() {
                    if let (
                        Some(res),
                        InstKind::Load {
                            ty,
                            ptr: Operand::Value(p),
                            align,
                            volatile: false,
                            atomic_ordering: None,
                        },
                    ) = (inst.result, &inst.kind)
                        && *p == sel_val
                    {
                        next_load = Some((bi, ii, res, *ty, *align));
                        break 'search;
                    }
                }
            }
            let Some((load_bb_idx, load_pos, load_res, load_ty, load_align)) = next_load else {
                break;
            };

            let load_bb_id = func.blocks[load_bb_idx].id;
            let bb_t_id = BlockId(func.blocks.len() as u32);
            let bb_f_id = BlockId(func.blocks.len() as u32 + 1);
            let bb_join_id = BlockId(func.blocks.len() as u32 + 2);

            let tail_insts: Vec<Inst> = func.blocks[load_bb_idx]
                .insts
                .drain(load_pos..)
                .skip(1)
                .collect();
            let old_term = std::mem::replace(
                &mut func.blocks[load_bb_idx].term,
                Terminator::CondBr {
                    cond: cond.clone(),
                    true_bb: bb_t_id,
                    false_bb: bb_f_id,
                },
            );

            // Update Phis in all old successors of `load_bb_id` to use `bb_join_id`.
            let old_succs = old_term.successors();
            for s in old_succs {
                for pinst in &mut func.blocks[s.0 as usize].insts {
                    if let InstKind::Phi { incoming, .. } = &mut pinst.kind {
                        for (_, inc_bb) in incoming.iter_mut() {
                            if *inc_bb == load_bb_id {
                                *inc_bb = bb_join_id;
                            }
                        }
                    }
                }
            }

            let v_t = func.alloc_value(load_ty);
            let v_f = func.alloc_value(load_ty);
            func.blocks.push(BasicBlock {
                id: bb_t_id,
                insts: vec![Inst {
                    result: Some(v_t),
                    kind: InstKind::Load {
                        ty: load_ty,
                        ptr: true_ptr.clone(),
                        align: load_align,
                        volatile: false,
                        atomic_ordering: None,
                    },
                }],
                term: Terminator::Br(bb_join_id),
            });
            func.blocks.push(BasicBlock {
                id: bb_f_id,
                insts: vec![Inst {
                    result: Some(v_f),
                    kind: InstKind::Load {
                        ty: load_ty,
                        ptr: false_ptr.clone(),
                        align: load_align,
                        volatile: false,
                        atomic_ordering: None,
                    },
                }],
                term: Terminator::Br(bb_join_id),
            });
            let mut join_insts = Vec::with_capacity(1 + tail_insts.len());
            join_insts.push(Inst {
                result: Some(load_res),
                kind: InstKind::Phi {
                    ty: load_ty,
                    incoming: vec![(Operand::Value(v_t), bb_t_id), (Operand::Value(v_f), bb_f_id)],
                },
            });
            join_insts.extend(tail_insts);
            func.blocks.push(BasicBlock {
                id: bb_join_id,
                insts: join_insts,
                term: old_term,
            });
        }

        // Remove the now-dead Select instruction.
        for bb in &mut func.blocks {
            bb.insts.retain(|inst| inst.result != Some(sel_val));
        }
        eliminated += 1;
    }
    eliminated
}
