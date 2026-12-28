//! Interprocedural `PrivateScratch` partitioning, trailing-array struct
//! head/tail splitting (e.g., Cycles `ShaderData`), constant-offset tracking,
//! and 4-byte alignment analysis.
//!
//! Putting every `PrivateScratch` alloca in a kernel into a single monolithic
//! `OpVariable Private [N x u32]` causes any dynamically indexed array (such as
//! Cycles' SVM `float stack[255]` or `ShaderData::closure[64]`) to poison the
//! entire variable so Mesa NIR's `nir_lower_vars_to_ssa` promotes 0% of it.
//!
//! This pass:
//! 1. Partitions all `PrivateScratch` allocas and pointer SSA values into
//!    provably disjoint equivalence classes via interprocedural Union-Find,
//!    giving each partition its own `StorageClass::Private` array.
//! 2. For single-alloca, non-escaping partitions whose LLVM type is a struct
//!    ending in a large trailing array (e.g. `ShaderData { ..., [64 x Closure] }`),
//!    proves via interprocedural `SplitRange` dataflow whether every access
//!    either stays strictly inside the header `[0, split_byte)` or strictly
//!    inside the trailing array `[split_byte, size)`. When proven, the header
//!    and trailing array get separate `OpVariable Private` arrays so dynamic
//!    indexing on the trailing array never poisons scalar/vector header fields.
//! 3. Computes sound constant byte offsets and 4-byte alignment facts per
//!    `PrivateScratch` pointer so `load`/`store`/`memcpy`/`memset` emit direct
//!    constant word indices and aligned 32-bit word transfers instead of
//!    byte-by-byte read-modify-writes.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::super::ir::{
    BinOp, Callee, CastOp, Constant, ICmpPred, InstKind, LlvmType, Operand, PsbFunction, PsbModule,
    Terminator, TypeId, ValueId, compute_idom, compute_reachable, dominates,
};
use super::super::provenance::{FuncContext, FuncProvenance, Provenance};
use super::{align_up_u32, alloca_uses_scratch, callee_context, is_noop_intrinsic, ptr_prov};

/// Minimum trailing array byte size to trigger head/tail struct splitting.
const MIN_SPLIT_TAIL_BYTES: u32 = 256;

/// Null-pointer guard bytes reserved at offset `0..16` of every partition's
/// address space so no valid `PrivateScratch` pointer ever aliases `0` (`nullptr`).
pub(super) const NULL_GUARD_BYTES: u32 = 16;

/// Layout of one disjoint `PrivateScratch` partition.
#[derive(Clone, Debug)]
pub(in crate::llvm_psb) enum PartitionLayout {
    /// Single `OpVariable Private [words x u32]` covering bytes `0..size_bytes`.
    Single { size_bytes: u32 },
    /// Single-alloca trailing-array struct split into two `OpVariable Private`
    /// arrays:
    /// - `head`: bytes `0..split_byte` relative to the alloca start.
    /// - `tail`: bytes `0..tail_bytes` corresponding to `[split_byte, split_byte + tail_bytes)`.
    ///
    /// Runtime pointer values remain `alloca_base + byte_off` everywhere (so
    /// `ICmp`, `Phi`, `Select`, and function ABIs are completely unchanged);
    /// memory operations redirect to `head` or `tail` based on [`SplitRange`].
    Split {
        alloca_base: u32,
        split_byte: u32,
        tail_bytes: u32,
    },
}

impl PartitionLayout {
    pub(super) fn total_bytes(&self) -> u32 {
        match *self {
            Self::Single { size_bytes } => size_bytes,
            Self::Split {
                split_byte,
                tail_bytes,
                ..
            } => align_up_u32(split_byte, 4) + align_up_u32(tail_bytes, 4),
        }
    }
}

/// Abstract byte-offset range of a pointer relative to a split partition's
/// primary alloca base (`alloca_base`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::llvm_psb) enum SplitRange {
    /// Unreachable / `null` / `undef`.
    Bot,
    /// `min <= off <= max` when `max` is `Some(hi)`, or `off >= min` when `None`.
    Range { min: u32, max: Option<u32> },
    /// Either a single exact constant byte offset inside `Head`
    /// (`head_exact < split_byte`), or an offset strictly inside `Tail`
    /// (`>= tail_min >= split_byte`). Valid only for non-volatile `Load`,
    /// which emits a constant-indexed `head` read and a clamped `tail` read
    /// combined via `OpSelect` (preserving 100% constant indexing on `head`).
    HeadExactOrTail { head_exact: u32, tail_min: u32 },
    /// Unknown / potentially negative / conflicting.
    Top,
}

impl SplitRange {
    pub(super) fn exact(off: u32) -> Self {
        Self::Range {
            min: off,
            max: Some(off),
        }
    }

    pub(super) fn as_exact(self) -> Option<u32> {
        match self {
            Self::Range {
                min,
                max: Some(hi),
            } if min == hi => Some(min),
            _ => None,
        }
    }

    pub(super) fn join_for_split(self, other: Self, split_byte: u32) -> Self {
        let max_join = |a: Option<u32>, b: Option<u32>| match (a, b) {
            (Some(ah), Some(bh)) => Some(ah.max(bh)),
            _ => None,
        };
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x,
            (Self::Top, _) | (_, Self::Top) => Self::Top,
            (
                Self::Range {
                    min: a_min,
                    max: a_max,
                },
                Self::Range {
                    min: b_min,
                    max: b_max,
                },
            ) => {
                if a_max == Some(a_min) && a_min < split_byte && b_min >= split_byte {
                    Self::HeadExactOrTail {
                        head_exact: a_min,
                        tail_min: b_min,
                    }
                } else if b_max == Some(b_min) && b_min < split_byte && a_min >= split_byte {
                    Self::HeadExactOrTail {
                        head_exact: b_min,
                        tail_min: a_min,
                    }
                } else {
                    Self::Range {
                        min: a_min.min(b_min),
                        max: max_join(a_max, b_max),
                    }
                }
            }
            (
                Self::HeadExactOrTail {
                    head_exact: h,
                    tail_min: t,
                },
                Self::Range {
                    min: b_min,
                    max: b_max,
                },
            )
            | (
                Self::Range {
                    min: b_min,
                    max: b_max,
                },
                Self::HeadExactOrTail {
                    head_exact: h,
                    tail_min: t,
                },
            ) => {
                if b_max == Some(b_min) && b_min == h {
                    Self::HeadExactOrTail {
                        head_exact: h,
                        tail_min: t,
                    }
                } else if b_min >= split_byte {
                    Self::HeadExactOrTail {
                        head_exact: h,
                        tail_min: t.min(b_min),
                    }
                } else {
                    Self::Top
                }
            }
            (
                Self::HeadExactOrTail {
                    head_exact: h1,
                    tail_min: t1,
                },
                Self::HeadExactOrTail {
                    head_exact: h2,
                    tail_min: t2,
                },
            ) => {
                if h1 == h2 {
                    Self::HeadExactOrTail {
                        head_exact: h1,
                        tail_min: t1.min(t2),
                    }
                } else {
                    Self::Top
                }
            }
        }
    }

    fn apply_gep(
        self,
        const_delta: i64,
        has_dyn: bool,
        all_dyn_nonneg: bool,
        split_byte: u32,
    ) -> Self {
        match self {
            Self::Bot => Self::Bot,
            Self::Top => Self::Top,
            Self::HeadExactOrTail {
                head_exact,
                tail_min,
            } => {
                if has_dyn {
                    return Self::Top;
                }
                let Some(nh) = i64::from(head_exact)
                    .checked_add(const_delta)
                    .and_then(|v| u32::try_from(v).ok())
                else {
                    return Self::Top;
                };
                let Some(nt) = i64::from(tail_min)
                    .checked_add(const_delta)
                    .and_then(|v| u32::try_from(v).ok())
                else {
                    return Self::Top;
                };
                if nh < split_byte && nt >= split_byte {
                    Self::HeadExactOrTail {
                        head_exact: nh,
                        tail_min: nt,
                    }
                } else {
                    Self::Top
                }
            }
            Self::Range { min, max } => {
                if has_dyn && !all_dyn_nonneg {
                    return Self::Top;
                }
                let new_min = if const_delta >= 0 {
                    let Some(d) = u32::try_from(const_delta).ok() else {
                        return Self::Top;
                    };
                    let Some(m) = min.checked_add(d) else {
                        return Self::Top;
                    };
                    m
                } else {
                    let Some(neg) = const_delta.checked_neg().and_then(|v| u32::try_from(v).ok())
                    else {
                        return Self::Top;
                    };
                    if min < neg {
                        return Self::Top;
                    }
                    min - neg
                };
                let new_max = if has_dyn {
                    None
                } else if let Some(hi) = max {
                    if const_delta >= 0 {
                        let d = u32::try_from(const_delta).ok();
                        d.and_then(|d| hi.checked_add(d))
                    } else {
                        let neg = const_delta.checked_neg().and_then(|v| u32::try_from(v).ok());
                        neg.and_then(|n| hi.checked_sub(n))
                    }
                } else {
                    None
                };
                Self::Range {
                    min: new_min,
                    max: new_max,
                }
            }
        }
    }
}

/// Exact constant byte offset lattice for any `PrivateScratch` pointer within
/// its partition's address space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConstAddr {
    Bot,
    Const(u32),
    Top,
}

impl ConstAddr {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            _ => Self::Top,
        }
    }
}

/// 4-byte alignment lattice for `PrivateScratch` pointers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Align4 {
    Bot,
    Aligned,
    Unaligned,
}

impl Align4 {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x,
            (Self::Aligned, Self::Aligned) => Self::Aligned,
            _ => Self::Unaligned,
        }
    }
}

/// Resolved placement of one `PrivateScratch` alloca in a [`FuncContext`].
#[derive(Clone, Copy, Debug)]
pub(in crate::llvm_psb) struct AllocaPlacement {
    #[allow(dead_code)]
    pub partition: u32,
    pub base_byte: u32,
}

/// Per-`FuncContext` scratch metadata consumed during SPIR-V emission.
#[derive(Clone, Debug, Default)]
pub(in crate::llvm_psb) struct ContextScratchInfo {
    /// Placement for each `PrivateScratch` alloca in this function context.
    pub allocas: HashMap<ValueId, AllocaPlacement>,
    /// Partition index for each `PrivateScratch` pointer SSA value in this context.
    pub val_partition: HashMap<ValueId, u32>,
    /// For values belonging to a `PartitionLayout::Split` partition, the
    /// proven offset range relative to the single alloca's start.
    pub val_split_range: HashMap<ValueId, SplitRange>,
    /// Exact constant byte address within the partition's address space (when
    /// statically known, e.g., `alloca_base + field_off`).
    pub val_const_addr: HashMap<ValueId, u32>,
    /// `true` if this `PrivateScratch` pointer is provably 4-byte aligned.
    pub val_align4: HashMap<ValueId, bool>,
}

/// Complete kernel-wide `PrivateScratch` partition and split plan.
#[derive(Clone, Debug)]
pub(in crate::llvm_psb) struct ScratchPlan {
    pub partitions: Vec<PartitionLayout>,
    pub per_context: HashMap<FuncContext, ContextScratchInfo>,
    pub total_scratch_bytes: u32,
}

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            // Keep the smaller root (so `SHARED_POOL = 0` always remains root 0).
            if ra < rb {
                self.parent[rb as usize] = ra;
            } else {
                self.parent[ra as usize] = rb;
            }
        }
    }
}

/// One `PrivateScratch` alloca discovered across reachable `FuncContext`s.
#[derive(Clone, Copy, Debug)]
struct AllocaRecord {
    ctx_idx: usize,
    val: ValueId,
    elem_ty: TypeId,
    count: u64,
    size_bytes: u32,
    align: u32,
}

impl ScratchPlan {
    /// Build a sound, partitioned (and trailing-array-split where provable)
    /// `PrivateScratch` plan across all reachable `FuncContext`s in `order`
    /// (post-order: callees before callers).
    pub(super) fn build(
        module: &PsbModule,
        all_provs: &BTreeMap<FuncContext, FuncProvenance>,
        order: &[FuncContext],
        callees_of: &HashMap<FuncContext, Vec<FuncContext>>,
    ) -> Self {
        let ctx_to_idx: HashMap<&FuncContext, usize> =
            order.iter().enumerate().map(|(i, c)| (c, i)).collect();

        // Step 1: Collect every `PrivateScratch` alloca and assign every
        // `(ctx_idx, ValueId)` with private pointer provenance a UF node ID.
        // Node `0` is reserved for `SHARED_POOL` (escaped/unknown private ptrs).
        const SHARED_NODE: u32 = 0;
        let debug_scratch = std::env::var_os("ROSEMARY_DEBUG_STRUCTURIZE").is_some();
        let mut shared_reasons: Vec<String> = Vec::new();
        let mut node_of: HashMap<(usize, ValueId), u32> = HashMap::new();
        let mut next_node: u32 = 1;
        let mut allocas: Vec<AllocaRecord> = Vec::new();
        let mut typed_local_set: HashMap<(usize, ValueId), ()> = HashMap::new();

        let alloc_node = |key: (usize, ValueId),
                          map: &mut HashMap<(usize, ValueId), u32>,
                          next: &mut u32|
         -> u32 {
            *map.entry(key).or_insert_with(|| {
                let id = *next;
                *next += 1;
                id
            })
        };

        for (ctx_idx, ctx) in order.iter().enumerate() {
            let func = module.func(ctx.func);
            let Some(fp) = all_provs.get(ctx) else {
                continue;
            };
            // Parameters with private provenance.
            for (pi, p) in func.params.iter().enumerate() {
                let pp = ctx
                    .param_provs
                    .get(pi)
                    .copied()
                    .unwrap_or(Provenance::Unknown);
                if pp.is_private() || fp.value_prov.get(&p.value).is_some_and(|x| x.is_private()) {
                    alloc_node((ctx_idx, p.value), &mut node_of, &mut next_node);
                }
            }
            // Instructions.
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let (
                        Some(res),
                        InstKind::Alloca {
                            elem_ty,
                            count,
                            align,
                            addrspace,
                        },
                    ) = (inst.result, &inst.kind)
                    {
                        if *addrspace == 3 {
                            continue;
                        }
                        if alloca_uses_scratch(module, res, *elem_ty, count, Some(fp)) {
                            let (esize, ealign) = module.type_size_align(*elem_ty);
                            let cnt =
                                count.as_const().and_then(Constant::as_u128).unwrap_or(1) as u64;
                            let a = u64::from(*align).max(ealign).max(4) as u32;
                            let sz = esize.saturating_mul(cnt).max(1) as u32;
                            allocas.push(AllocaRecord {
                                ctx_idx,
                                val: res,
                                elem_ty: *elem_ty,
                                count: cnt,
                                size_bytes: sz,
                                align: a,
                            });
                            alloc_node((ctx_idx, res), &mut node_of, &mut next_node);
                        } else {
                            typed_local_set.insert((ctx_idx, res), ());
                        }
                        continue;
                    }
                    if let Some(res) = inst.result
                        && fp.value_prov.get(&res).is_some_and(|p| p.is_private())
                    {
                        alloc_node((ctx_idx, res), &mut node_of, &mut next_node);
                    }
                }
            }
        }

        if allocas.is_empty() {
            return Self {
                partitions: Vec::new(),
                per_context: order
                    .iter()
                    .map(|c| (c.clone(), ContextScratchInfo::default()))
                    .collect(),
                total_scratch_bytes: 0,
            };
        }

        // Step 2: Interprocedural Union-Find over all private pointer values.
        let mut uf = UnionFind::new(next_node as usize);
        let mut priv_ptr_store_nodes: Vec<u32> = Vec::new();
        let mut priv_ptr_load_nodes: Vec<u32> = Vec::new();
        let mut agg_ptr_access_nodes: Vec<u32> = Vec::new();
        // `(dst_node, src_node, dst_null_or_undef, src_null_or_const)`
        let mut memcopy_edges: Vec<(Option<u32>, Option<u32>, bool, bool)> = Vec::new();
        let mut escaped_to_non_private = false;
        let mut any_non_private_priv_ptr_load = false;

        let val_node = |ctx_idx: usize, op: &Operand| -> Option<u32> {
            let v = op.as_value()?;
            if typed_local_set.contains_key(&(ctx_idx, v)) {
                return None;
            }
            node_of.get(&(ctx_idx, v)).copied()
        };

        for (ctx_idx, ctx) in order.iter().enumerate() {
            let func = module.func(ctx.func);
            let Some(fp) = all_provs.get(ctx) else {
                continue;
            };

            for bb in &func.blocks {
                for inst in &bb.insts {
                    let res_node = inst.result.and_then(|r| node_of.get(&(ctx_idx, r)).copied());
                    match &inst.kind {
                        InstKind::Alloca { .. } => {}
                        InstKind::Gep { ptr, .. } => {
                            if let Some(rn) = res_node {
                                if let Some(pn) = val_node(ctx_idx, ptr) {
                                    uf.union(rn, pn);
                                } else if !is_null_or_undef(ptr) {
                                    uf.union(rn, SHARED_NODE);
                                }
                            }
                        }
                        InstKind::Cast { op, val, .. } => match op {
                            CastOp::BitCast | CastOp::AddrSpaceCast => {
                                if let Some(rn) = res_node {
                                    if let Some(vn) = val_node(ctx_idx, val) {
                                        uf.union(rn, vn);
                                    } else if !is_null_or_undef(val) {
                                        uf.union(rn, SHARED_NODE);
                                    }
                                }
                            }
                            CastOp::IntToPtr => {
                                if let Some(rn) = res_node {
                                    uf.union(rn, SHARED_NODE);
                                    any_non_private_priv_ptr_load = true;
                                }
                            }
                            CastOp::PtrToInt | CastOp::PtrToAddr => {
                                if let Some(vn) = val_node(ctx_idx, val) {
                                    uf.union(vn, SHARED_NODE);
                                    escaped_to_non_private = true;
                                }
                            }
                            _ => {
                                if let Some(rn) = res_node {
                                    uf.union(rn, SHARED_NODE);
                                    any_non_private_priv_ptr_load = true;
                                }
                                if let Some(vn) = val_node(ctx_idx, val) {
                                    uf.union(vn, SHARED_NODE);
                                    escaped_to_non_private = true;
                                }
                            }
                        },
                        InstKind::Freeze { val, .. } => {
                            if let Some(rn) = res_node {
                                if let Some(vn) = val_node(ctx_idx, val) {
                                    uf.union(rn, vn);
                                } else if !is_null_or_undef(val) {
                                    uf.union(rn, SHARED_NODE);
                                }
                            }
                        }
                        InstKind::Phi { incoming, .. } => {
                            if let Some(rn) = res_node {
                                for (op, _) in incoming {
                                    if let Some(vn) = val_node(ctx_idx, op) {
                                        uf.union(rn, vn);
                                    } else if !is_null_or_undef(op) {
                                        uf.union(rn, SHARED_NODE);
                                    }
                                }
                            }
                        }
                        InstKind::Select {
                            true_val,
                            false_val,
                            ..
                        } => {
                            if let Some(rn) = res_node {
                                for op in [true_val, false_val] {
                                    if let Some(vn) = val_node(ctx_idx, op) {
                                        uf.union(rn, vn);
                                    } else if !is_null_or_undef(op) {
                                        uf.union(rn, SHARED_NODE);
                                    }
                                }
                            }
                        }
                        InstKind::ICmp { lhs, rhs, .. } => {
                            // Comparing two private pointers requires both to
                            // live in the same address space. Comparing one
                            // private pointer against `null` does NOT require
                            // merging because every partition reserves `0..16`.
                            if let (Some(ln), Some(rn)) =
                                (val_node(ctx_idx, lhs), val_node(ctx_idx, rhs))
                            {
                                uf.union(ln, rn);
                            }
                        }
                        InstKind::Load { ty, ptr, .. } => {
                            // Partition-aware load of a `PrivateScratch` pointer:
                            // if loaded from a `PrivateScratch` address `Q`, the
                            // loaded pointer shares `Q`'s partition; otherwise it
                            // joins `SHARED_NODE`.
                            if let Some(rn) = res_node {
                                if let Some(qn) = val_node(ctx_idx, ptr) {
                                    uf.union(rn, qn);
                                    priv_ptr_load_nodes.push(qn);
                                } else if !is_null_or_undef(ptr) {
                                    uf.union(rn, SHARED_NODE);
                                    any_non_private_priv_ptr_load = true;
                                }
                            } else if !module.ty(*ty).is_pointer()
                                && type_contains_pointer(module, *ty, 0)
                                && let Some(qn) = val_node(ctx_idx, ptr)
                            {
                                agg_ptr_access_nodes.push(qn);
                            }
                        }
                        InstKind::Store { ty, ptr, val, .. } => {
                            // Partition-aware store of a `PrivateScratch` pointer:
                            // storing `V` into a `PrivateScratch` address `P` keeps
                            // `P` and `V` in the same partition (no `SHARED_NODE`
                            // escape unless copied/stored to non-private memory).
                            if let Some(vn) = val_node(ctx_idx, val) {
                                if let Some(pn) = val_node(ctx_idx, ptr) {
                                    uf.union(pn, vn);
                                    priv_ptr_store_nodes.push(pn);
                                } else if !is_null_or_undef(ptr) {
                                    if debug_scratch && shared_reasons.len() < 8 {
                                        shared_reasons.push(format!(
                                            "Store ptr to non-private in {}: {:?}",
                                            func.name, inst.kind
                                        ));
                                    }
                                    uf.union(vn, SHARED_NODE);
                                    escaped_to_non_private = true;
                                }
                            } else if !module.ty(*ty).is_pointer()
                                && type_contains_pointer(module, *ty, 0)
                                && let Some(pn) = val_node(ctx_idx, ptr)
                            {
                                agg_ptr_access_nodes.push(pn);
                            }
                        }
                        InstKind::Call {
                            callee: Callee::Direct(cid),
                            args,
                            ..
                        } => {
                            let target = module.func(*cid);
                            if !target.is_declaration {
                                let child_ctx = callee_context(module, target, args, Some(fp));
                                if let Some(&child_idx) = ctx_to_idx.get(&child_ctx) {
                                    // Union passed private args with callee params.
                                    for (pi, arg) in args.iter().enumerate() {
                                        if let Some(param) = target.params.get(pi)
                                            && let Some(&pn) =
                                                node_of.get(&(child_idx, param.value))
                                        {
                                            if let Some(an) = val_node(ctx_idx, arg) {
                                                uf.union(an, pn);
                                            } else if !is_null_or_undef(arg) {
                                                uf.union(pn, SHARED_NODE);
                                            }
                                        }
                                    }
                                    // Union returned private pointer with all
                                    // `Ret(Some(op))` operands in callee.
                                    if let Some(rn) = res_node {
                                        for cbb in &target.blocks {
                                            if let Terminator::Ret(Some(rop)) = &cbb.term {
                                                if let Some(rvn) = val_node(child_idx, rop) {
                                                    uf.union(rn, rvn);
                                                } else if !is_null_or_undef(rop) {
                                                    uf.union(rn, SHARED_NODE);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    // Unreachable/unknown callee context: conservative.
                                    for arg in args {
                                        if let Some(an) = val_node(ctx_idx, arg) {
                                            uf.union(an, SHARED_NODE);
                                            escaped_to_non_private = true;
                                        }
                                    }
                                    if let Some(rn) = res_node {
                                        uf.union(rn, SHARED_NODE);
                                        any_non_private_priv_ptr_load = true;
                                    }
                                }
                            } else {
                                let name = target.name.as_str();
                                if (name.starts_with("llvm.memcpy.")
                                    || name.starts_with("llvm.memmove."))
                                    && args.len() >= 2
                                {
                                    let dst_n = val_node(ctx_idx, &args[0]);
                                    let src_n = val_node(ctx_idx, &args[1]);
                                    let dst_null = is_null_or_undef(&args[0]);
                                    let src_null_or_const = is_null_or_undef(&args[1])
                                        || ptr_prov(module, &args[1], fp)
                                            == Provenance::ConstGlobal;
                                    memcopy_edges.push((dst_n, src_n, dst_null, src_null_or_const));
                                }
                                // Known safe declarations that only dereference
                                // their private pointer arguments without
                                // aliasing them across arguments or escaping them.
                                let safe_intrinsic = is_noop_intrinsic(name)
                                    || name.starts_with("llvm.memcpy.")
                                    || name.starts_with("llvm.memmove.")
                                    || name.starts_with("llvm.memset.")
                                    || (name.starts_with("_ZN5metal") && name.contains("sincos"))
                                    || name.contains("simd_ballot")
                                    || (name.contains("texture2d") && name.contains("sample"))
                                    || name.contains("atomic_");
                                if !safe_intrinsic {
                                    for arg in args {
                                        if let Some(an) = val_node(ctx_idx, arg) {
                                            uf.union(an, SHARED_NODE);
                                            escaped_to_non_private = true;
                                        }
                                    }
                                    if let Some(rn) = res_node {
                                        uf.union(rn, SHARED_NODE);
                                        any_non_private_priv_ptr_load = true;
                                    }
                                } else if let Some(rn) = res_node {
                                    // No safe intrinsic returns a private ptr.
                                    uf.union(rn, SHARED_NODE);
                                    any_non_private_priv_ptr_load = true;
                                }
                            }
                        }
                        _ => {
                            // Any other instruction referencing or producing a
                            // private pointer (InsertValue/ExtractValue/Indirect
                            // call/Atomics/etc.) conservatively joins SHARED_POOL.
                            let mut hit = false;
                            if let Some(rn) = res_node {
                                uf.union(rn, SHARED_NODE);
                                any_non_private_priv_ptr_load = true;
                                hit = true;
                            }
                            inst.kind.visit_operands(|op| {
                                if let Some(vn) = val_node(ctx_idx, op) {
                                    uf.union(vn, SHARED_NODE);
                                    escaped_to_non_private = true;
                                    hit = true;
                                }
                            });
                            if hit && debug_scratch && shared_reasons.len() < 8 {
                                shared_reasons
                                    .push(format!("Other in {}: {:?}", func.name, inst.kind));
                            }
                        }
                    }
                }
            }
        }

        // Fixed-point propagation of stored `PrivateScratch` pointers across
        // `memcpy`/`memmove`, aggregate pointer accesses, and non-private escapes.
        let mut has_stored_priv_ptr: HashSet<u32> = HashSet::new();
        for &pn in &priv_ptr_store_nodes {
            has_stored_priv_ptr.insert(uf.find(pn));
        }
        let mut can_load_priv_ptr: HashSet<u32> = HashSet::new();
        for &qn in &priv_ptr_load_nodes {
            can_load_priv_ptr.insert(uf.find(qn));
        }
        for &an in &agg_ptr_access_nodes {
            can_load_priv_ptr.insert(uf.find(an));
        }
        for &(dst_n, src_n, dst_null, _) in &memcopy_edges {
            if dst_n.is_none()
                && !dst_null
                && let Some(sn) = src_n
            {
                can_load_priv_ptr.insert(uf.find(sn));
            }
        }
        let mut fp_changed = true;
        while fp_changed {
            fp_changed = false;
            let s_roots: Vec<u32> = has_stored_priv_ptr.iter().map(|&r| uf.find(r)).collect();
            has_stored_priv_ptr.clear();
            has_stored_priv_ptr.extend(s_roots);
            let l_roots: Vec<u32> = can_load_priv_ptr.iter().map(|&r| uf.find(r)).collect();
            can_load_priv_ptr.clear();
            can_load_priv_ptr.extend(l_roots);

            if any_non_private_priv_ptr_load {
                for &pn in &priv_ptr_store_nodes {
                    if uf.find(pn) != SHARED_NODE {
                        uf.union(pn, SHARED_NODE);
                        escaped_to_non_private = true;
                        has_stored_priv_ptr.insert(SHARED_NODE);
                        fp_changed = true;
                    }
                }
            }

            for &an in &agg_ptr_access_nodes {
                let ra = uf.find(an);
                if has_stored_priv_ptr.contains(&ra) && ra != SHARED_NODE {
                    uf.union(an, SHARED_NODE);
                    escaped_to_non_private = true;
                    has_stored_priv_ptr.insert(SHARED_NODE);
                    fp_changed = true;
                }
            }

            for &qn in &priv_ptr_load_nodes {
                let rq = uf.find(qn);
                if !has_stored_priv_ptr.contains(&rq) {
                    if rq != SHARED_NODE {
                        uf.union(qn, SHARED_NODE);
                        fp_changed = true;
                    }
                    if !any_non_private_priv_ptr_load {
                        any_non_private_priv_ptr_load = true;
                        fp_changed = true;
                    }
                }
            }

            for &(dst_n, src_n, dst_null, src_null_or_const) in &memcopy_edges {
                match (dst_n, src_n) {
                    (Some(dn), Some(sn)) => {
                        let rd = uf.find(dn);
                        let rs = uf.find(sn);
                        if can_load_priv_ptr.contains(&rd) && can_load_priv_ptr.insert(rs) {
                            fp_changed = true;
                        }
                        if has_stored_priv_ptr.contains(&rs) && can_load_priv_ptr.contains(&rd) {
                            if rd != rs {
                                uf.union(dn, sn);
                                fp_changed = true;
                            }
                            let nr = uf.find(dn);
                            if has_stored_priv_ptr.insert(nr) {
                                fp_changed = true;
                            }
                        }
                    }
                    (None, Some(sn)) if !dst_null => {
                        let rs = uf.find(sn);
                        if has_stored_priv_ptr.contains(&rs) {
                            if rs != SHARED_NODE {
                                uf.union(sn, SHARED_NODE);
                                has_stored_priv_ptr.insert(SHARED_NODE);
                                fp_changed = true;
                            }
                            if !escaped_to_non_private {
                                escaped_to_non_private = true;
                                fp_changed = true;
                            }
                        }
                    }
                    (Some(dn), None) if !src_null_or_const => {
                        let rd = uf.find(dn);
                        if escaped_to_non_private && can_load_priv_ptr.contains(&rd) {
                            if rd != SHARED_NODE {
                                uf.union(dn, SHARED_NODE);
                                fp_changed = true;
                            }
                            if has_stored_priv_ptr.insert(SHARED_NODE) {
                                fp_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let s_roots: Vec<u32> = has_stored_priv_ptr.iter().map(|&r| uf.find(r)).collect();
        has_stored_priv_ptr.clear();
        has_stored_priv_ptr.extend(s_roots);

        // Step 3: Compact non-empty partitions (roots that contain >= 1 alloca)
        // into dense PartitionIds `0..num_partitions` in deterministic order.
        let mut root_to_part: HashMap<u32, u32> = HashMap::new();
        let mut part_allocas: Vec<Vec<AllocaRecord>> = Vec::new();
        let mut part_stores_priv_ptr: Vec<bool> = Vec::new();
        let mut shared_part_id: Option<u32> = None;

        for rec in &allocas {
            let n = node_of[&(rec.ctx_idx, rec.val)];
            let r = uf.find(n);
            let pid = *root_to_part.entry(r).or_insert_with(|| {
                let id = part_allocas.len() as u32;
                part_allocas.push(Vec::new());
                part_stores_priv_ptr.push(has_stored_priv_ptr.contains(&r));
                if r == SHARED_NODE {
                    shared_part_id = Some(id);
                }
                id
            });
            part_allocas[pid as usize].push(*rec);
        }

        let num_parts = part_allocas.len();
        let mut val_part_by_ctx: Vec<HashMap<ValueId, u32>> = vec![HashMap::new(); order.len()];
        for (&(ctx_idx, val), &n) in &node_of {
            let r = uf.find(n);
            if let Some(&pid) = root_to_part.get(&r) {
                val_part_by_ctx[ctx_idx].insert(val, pid);
            }
        }

        // Step 4: Per-partition DAG max-depth frame placement.
        // For each partition, place allocas within each `FuncContext`, then
        // assign disjoint caller/descendant base bytes (starting at `NULL_GUARD_BYTES`).
        let mut alloca_placements: Vec<HashMap<ValueId, AllocaPlacement>> =
            vec![HashMap::new(); order.len()];
        let mut part_layouts: Vec<PartitionLayout> = Vec::with_capacity(num_parts);

        for (pid, recs) in part_allocas.iter().enumerate() {
            let pid_u32 = pid as u32;
            let mut own_local: HashMap<usize, (u32, Vec<(ValueId, u32)>)> = HashMap::new();
            // Place splittable trailing-array structs first within each context
            // so any sibling allocas in the same partition naturally sit at
            // `>= alloca_base + split_byte` (inside `Tail`).
            let is_splittable = |rec: &AllocaRecord| -> bool {
                rec.count == 1
                    && trailing_array_split_info(module, rec.elem_ty).is_some_and(
                        |(split_byte, own_tail)| {
                            split_byte > 0
                                && split_byte.is_multiple_of(4)
                                && own_tail >= MIN_SPLIT_TAIL_BYTES
                        },
                    )
            };
            for rec in recs
                .iter()
                .filter(|r| is_splittable(r))
                .chain(recs.iter().filter(|r| !is_splittable(r)))
            {
                let entry = own_local.entry(rec.ctx_idx).or_insert_with(|| (0, Vec::new()));
                let off = align_up_u32(entry.0, rec.align);
                entry.1.push((rec.val, off));
                entry.0 = off.saturating_add(rec.size_bytes);
            }
            for (sz, _) in own_local.values_mut() {
                *sz = align_up_u32(*sz, 16);
            }

            let mut base_by_ctx: Vec<u32> = vec![NULL_GUARD_BYTES; order.len()];
            for (ctx_idx, ctx) in order.iter().enumerate().rev() {
                let own_sz = own_local.get(&ctx_idx).map_or(0, |e| e.0);
                let my_end = base_by_ctx[ctx_idx].saturating_add(own_sz);
                if let Some(children) = callees_of.get(ctx) {
                    for child in children {
                        if let Some(&cidx) = ctx_to_idx.get(child)
                            && my_end > base_by_ctx[cidx]
                        {
                            base_by_ctx[cidx] = my_end;
                        }
                    }
                }
            }

            let mut max_end = 0u32;
            for (&ctx_idx, (own_sz, locals)) in &own_local {
                let base = base_by_ctx[ctx_idx];
                max_end = max_end.max(base.saturating_add(*own_sz));
                for &(val, local_off) in locals {
                    alloca_placements[ctx_idx].insert(
                        val,
                        AllocaPlacement {
                            partition: pid_u32,
                            base_byte: base.saturating_add(local_off),
                        },
                    );
                }
            }
            max_end = align_up_u32(max_end, 4);
            part_layouts.push(PartitionLayout::Single {
                size_bytes: max_end,
            });
        }

        // Precompute which partitions have an alloca in each context or any of
        // its transitive callees (used by sound store-to-load forwarding in
        // `compute_split_ranges`).
        let mut ctx_alloca_parts: Vec<HashSet<u32>> = vec![HashSet::new(); order.len()];
        for (pid, recs) in part_allocas.iter().enumerate() {
            for rec in recs {
                ctx_alloca_parts[rec.ctx_idx].insert(pid as u32);
            }
        }
        let mut sub_changed = true;
        while sub_changed {
            sub_changed = false;
            for (ctx_idx, ctx) in order.iter().enumerate() {
                if let Some(children) = callees_of.get(ctx) {
                    let mut to_add: Vec<u32> = Vec::new();
                    for child in children {
                        if let Some(&cidx) = ctx_to_idx.get(child) {
                            for &p in &ctx_alloca_parts[cidx] {
                                if !ctx_alloca_parts[ctx_idx].contains(&p) {
                                    to_add.push(p);
                                }
                            }
                        }
                    }
                    if !to_add.is_empty() {
                        ctx_alloca_parts[ctx_idx].extend(to_add);
                        sub_changed = true;
                    }
                }
            }
        }

        // Step 5: Trailing-array struct head/tail splitting (Part 1B).
        // Eligible iff:
        // - partition is NOT `SHARED_POOL`
        // - partition contains a primary alloca with `count == 1` whose type is
        //   `LlvmType::Struct` ending in `LlvmType::Array` (`split_byte > 0`,
        //   `split_byte % 4 == 0`, `tail_bytes >= MIN_SPLIT_TAIL_BYTES`),
        // - EVERY other alloca in the partition (e.g. callee stack closures
        //   aliased with `&sd->closure[...]`) is placed strictly at or after
        //   `alloca_base + split_byte`, so only the primary alloca's header
        //   inhabits `[alloca_base, alloca_base + split_byte)`.
        let mut val_split_range_by_ctx: Vec<HashMap<ValueId, SplitRange>> =
            vec![HashMap::new(); order.len()];

        for (pid, recs) in part_allocas.iter().enumerate() {
            let pid_u32 = pid as u32;
            let part_sz = part_layouts[pid].total_bytes();
            if shared_part_id == Some(pid_u32) {
                if debug_scratch && part_sz >= 1024 {
                    eprintln!(
                        "  scratch_part[p{pid}] bytes={part_sz} shared=true allocas={} (first_fn={} first_sz={})",
                        recs.len(),
                        module.func(order[recs[0].ctx_idx].func).name,
                        recs[0].size_bytes,
                    );
                    for r in &shared_reasons {
                        eprintln!("    shared_reason: {r}");
                    }
                }
                continue;
            }
            // Pick the unique candidate primary trailing-array struct alloca
            // placed strictly below all other allocas' bases (so all other
            // allocas start at `>= alloca_base + split_byte`).
            let candidate = recs.iter().enumerate().find_map(|(idx, &rec)| {
                if rec.count != 1 {
                    return None;
                }
                let (split_byte, own_tail) = trailing_array_split_info(module, rec.elem_ty)?;
                if split_byte == 0
                    || !split_byte.is_multiple_of(4)
                    || own_tail < MIN_SPLIT_TAIL_BYTES
                {
                    return None;
                }
                let alloca_base = alloca_placements[rec.ctx_idx][&rec.val].base_byte;
                let split_abs = alloca_base.checked_add(split_byte)?;
                let all_others_in_tail = recs.iter().enumerate().all(|(j, other)| {
                    j == idx || alloca_placements[other.ctx_idx][&other.val].base_byte >= split_abs
                });
                if !all_others_in_tail {
                    return None;
                }
                let total_tail = part_sz.checked_sub(split_abs)?;
                if total_tail < MIN_SPLIT_TAIL_BYTES {
                    return None;
                }
                Some((rec, alloca_base, split_byte, align_up_u32(total_tail, 4)))
            });
            let Some((rec, alloca_base, split_byte, tail_bytes)) = candidate else {
                if debug_scratch && part_sz >= 1024 {
                    eprintln!(
                        "  scratch_part[p{pid}] bytes={part_sz} skip: no splittable primary alloca (allocas={}, first_fn={} first_ty={:?})",
                        recs.len(),
                        module.func(order[recs[0].ctx_idx].func).name,
                        module.ty(recs[0].elem_ty),
                    );
                }
                continue;
            };

            let stores_priv_ptr = part_stores_priv_ptr[pid];
            let mut ranges = compute_split_ranges(
                module,
                all_provs,
                order,
                &ctx_to_idx,
                &val_part_by_ctx,
                &alloca_placements,
                &ctx_alloca_parts,
                shared_part_id,
                pid_u32,
                alloca_base,
                split_byte,
                stores_priv_ptr,
                recs,
                &[],
            );

            let mut verified = verify_split_partition(
                module,
                all_provs,
                order,
                &val_part_by_ctx,
                &ranges,
                pid_u32,
                split_byte,
                tail_bytes,
                stores_priv_ptr,
                false,
            );

            if !verified {
                // Attempt sound co-inductive proof of non-negative header
                // counter fields (e.g., `ShaderData::num_closure` at offset 84)
                // when dynamic tail-array GEPs fail only on loads of a header
                // integer field that is never written with a negative value.
                let mut candidates = collect_nonneg_field_candidates(
                    module,
                    order,
                    &val_part_by_ctx,
                    &ranges,
                    pid_u32,
                    split_byte,
                );
                if debug_scratch && !candidates.is_empty() {
                    eprintln!("  scratch_part[p{pid}] nonneg_field candidates={candidates:?}");
                }
                let mut printed_reject = false;
                while !candidates.is_empty() {
                    let next_ranges = compute_split_ranges(
                        module,
                        all_provs,
                        order,
                        &ctx_to_idx,
                        &val_part_by_ctx,
                        &alloca_placements,
                        &ctx_alloca_parts,
                        shared_part_id,
                        pid_u32,
                        alloca_base,
                        split_byte,
                        stores_priv_ptr,
                        recs,
                        &candidates,
                    );
                    let surviving: Vec<(u32, TypeId)> = candidates
                        .iter()
                        .copied()
                        .filter(|&(foff, fty)| {
                            verify_nonneg_field(
                                module,
                                all_provs,
                                order,
                                &ctx_to_idx,
                                &val_part_by_ctx,
                                &ctx_alloca_parts,
                                shared_part_id,
                                &next_ranges,
                                pid_u32,
                                foff,
                                fty,
                                &candidates,
                                debug_scratch,
                            )
                        })
                        .collect();
                    if surviving.len() == candidates.len() {
                        ranges = next_ranges;
                        verified = verify_split_partition(
                            module,
                            all_provs,
                            order,
                            &val_part_by_ctx,
                            &ranges,
                            pid_u32,
                            split_byte,
                            tail_bytes,
                            stores_priv_ptr,
                            debug_scratch,
                        );
                        printed_reject = !verified && debug_scratch;
                        break;
                    }
                    candidates = surviving;
                }
                if !verified && debug_scratch && !printed_reject {
                    // Emit diagnostic rejection trace when no candidate helped.
                    let _ = verify_split_partition(
                        module,
                        all_provs,
                        order,
                        &val_part_by_ctx,
                        &ranges,
                        pid_u32,
                        split_byte,
                        tail_bytes,
                        stores_priv_ptr,
                        true,
                    );
                }
            }

            if verified {
                if debug_scratch {
                    eprintln!(
                        "  scratch_part[p{pid}] SPLIT head={split_byte} tail={tail_bytes} allocas={} fn={}",
                        recs.len(),
                        module.func(order[rec.ctx_idx].func).name
                    );
                }
                part_layouts[pid] = PartitionLayout::Split {
                    alloca_base,
                    split_byte,
                    tail_bytes,
                };
                for (ctx_idx, rmap) in ranges.into_iter().enumerate() {
                    for (v, r) in rmap {
                        val_split_range_by_ctx[ctx_idx].insert(v, r);
                    }
                }
            }
        }

        // Step 6: Compute exact constant byte addresses (`ConstAddr`) and
        // proven 4-byte alignment (`Align4`) for every `PrivateScratch` value.
        let (const_addrs, align4_map) = compute_const_addr_and_align4(
            module,
            all_provs,
            order,
            &ctx_to_idx,
            &alloca_placements,
            &val_part_by_ctx,
        );

        let total_scratch_bytes: u32 = part_layouts.iter().map(PartitionLayout::total_bytes).sum();

        let mut per_context: HashMap<FuncContext, ContextScratchInfo> =
            HashMap::with_capacity(order.len());
        for (ctx_idx, ctx) in order.iter().enumerate() {
            let mut val_const_addr = HashMap::new();
            for (&v, &ca) in &const_addrs[ctx_idx] {
                if let ConstAddr::Const(addr) = ca {
                    val_const_addr.insert(v, addr);
                }
            }
            let mut val_align4 = HashMap::new();
            for (&v, &al) in &align4_map[ctx_idx] {
                if al == Align4::Aligned {
                    val_align4.insert(v, true);
                }
            }
            per_context.insert(
                ctx.clone(),
                ContextScratchInfo {
                    allocas: std::mem::take(&mut alloca_placements[ctx_idx]),
                    val_partition: std::mem::take(&mut val_part_by_ctx[ctx_idx]),
                    val_split_range: std::mem::take(&mut val_split_range_by_ctx[ctx_idx]),
                    val_const_addr,
                    val_align4,
                },
            );
        }

        Self {
            partitions: part_layouts,
            per_context,
            total_scratch_bytes,
        }
    }
}

fn is_null_or_undef(op: &Operand) -> bool {
    matches!(
        op,
        Operand::Const(Constant::Null(_) | Constant::Undef(_) | Constant::Poison(_))
    )
}

fn type_contains_pointer(module: &PsbModule, ty: TypeId, depth: u32) -> bool {
    if depth > 16 {
        return true;
    }
    match module.ty(ty) {
        LlvmType::Pointer { .. } => true,
        LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
            type_contains_pointer(module, *elem, depth + 1)
        }
        LlvmType::Struct { fields, .. } => fields
            .iter()
            .any(|&f| type_contains_pointer(module, f, depth + 1)),
        _ => false,
    }
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

/// If `ty` is a struct ending in a trailing `Array` field, return
/// `(split_byte, tail_bytes)` where `split_byte` is the byte offset of that
/// trailing array and `tail_bytes` is the remaining size of the struct.
fn trailing_array_split_info(module: &PsbModule, ty: TypeId) -> Option<(u32, u32)> {
    let LlvmType::Struct { fields, packed, .. } = module.ty(ty) else {
        return None;
    };
    let (&last_ft, head_fields) = fields.split_last()?;
    let LlvmType::Array { .. } = module.ty(last_ft) else {
        return None;
    };
    let mut off = 0u64;
    for &ft in head_fields {
        let (fs, fa) = module.type_size_align(ft);
        let a = if *packed { 1 } else { fa };
        off = align_up_u64(off, a) + fs;
    }
    let (_, last_a) = module.type_size_align(last_ft);
    let a = if *packed { 1 } else { last_a };
    let split_off = align_up_u64(off, a);
    let (total_sz, _) = module.type_size_align(ty);
    if total_sz <= split_off {
        return None;
    }
    Some((
        u32::try_from(split_off).ok()?,
        u32::try_from(total_sz - split_off).ok()?,
    ))
}

/// Sign-extend a constant integer GEP index from its LLVM bitwidth to `i64`.
fn const_gep_index_i64(module: &PsbModule, idx_op: &Operand) -> Option<i64> {
    let c = idx_op.as_const()?;
    let raw = c.as_u128()? as u64;
    let bits = match module.ty(c.ty()) {
        LlvmType::Integer(b) => *b,
        _ => 64,
    };
    if bits == 0 || bits >= 64 {
        Some(raw as i64)
    } else {
        let shift = 64 - bits;
        Some(((raw << shift) as i64) >> shift)
    }
}

/// Unsigned bit pattern of a constant integer operand, masked to its bitwidth.
fn const_int_u64(module: &PsbModule, op: &Operand) -> Option<(u64, u32)> {
    let c = op.as_const()?;
    let raw = c.as_u128()? as u64;
    let bits = match module.ty(c.ty()) {
        LlvmType::Integer(b) => *b,
        _ => return None,
    };
    if bits == 0 || bits > 64 {
        return None;
    }
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    Some((raw & mask, bits))
}

/// Precomputed CFG / dominator info for a single [`PsbFunction`].
struct FuncCfgInfo {
    preds: Vec<Vec<usize>>,
    reachable: Vec<bool>,
    idom: Vec<Option<usize>>,
}

impl FuncCfgInfo {
    fn build(func: &PsbFunction) -> Self {
        let n = func.blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, bb) in func.blocks.iter().enumerate() {
            for s in bb.term.successors() {
                let si = s.0 as usize;
                if si < n {
                    succs[b].push(si);
                    preds[si].push(b);
                }
            }
        }
        let reachable = compute_reachable(n, &succs);
        let idom = compute_idom(n, &preds, &succs, &reachable);
        Self {
            preds,
            reachable,
            idom,
        }
    }
}

/// Context for sound non-negativity proofs (dominator `ICmp` guards +
/// non-shared `PrivateScratch` dominating store-to-load forwarding +
/// co-inductively verified non-negative header counter fields).
struct NonNegCtx<'a> {
    cfg: &'a FuncCfgInfo,
    ctx_idx: usize,
    fp: &'a FuncProvenance,
    ctx_to_idx: &'a HashMap<&'a FuncContext, usize>,
    val_part_by_ctx: &'a [HashMap<ValueId, u32>],
    ctx_alloca_parts: &'a [HashSet<u32>],
    shared_part_id: Option<u32>,
    split_pid: u32,
    cur_ranges: &'a HashMap<ValueId, SplitRange>,
    assumed_nonneg_fields: &'a [(u32, TypeId)],
}

/// Parsed byte-offset properties of a `Gep` instruction.
struct GepOffsetInfo {
    const_delta: i64,
    has_dyn: bool,
    all_dyn_nonneg: bool,
    all_dyn_aligned4: bool,
}

fn analyze_gep_offsets(
    module: &PsbModule,
    func: &PsbFunction,
    elem_ty: TypeId,
    indices: &[Operand],
    inbounds: bool,
    def_inst: &HashMap<ValueId, (usize, usize)>,
    use_bb: usize,
    nonneg_ctx: Option<&NonNegCtx<'_>>,
) -> Option<GepOffsetInfo> {
    let mut const_delta: i64 = 0;
    let mut has_dyn = false;
    let mut all_dyn_nonneg = true;
    let mut all_dyn_aligned4 = true;
    let mut cur_ty = elem_ty;

    for (i, idx_op) in indices.iter().enumerate() {
        if i == 0 {
            let (esize, _) = module.type_size_align(cur_ty);
            if esize == 0 {
                continue;
            }
            if let Some(c) = const_gep_index_i64(module, idx_op) {
                const_delta = const_delta.checked_add(c.checked_mul(esize as i64)?)?;
            } else {
                has_dyn = true;
                if !esize.is_multiple_of(4) {
                    all_dyn_aligned4 = false;
                }
                if !inbounds
                    || !is_provably_nonneg_int(
                        module, func, idx_op, def_inst, use_bb, nonneg_ctx, 0,
                    )
                {
                    all_dyn_nonneg = false;
                }
            }
        } else {
            match module.ty(cur_ty) {
                LlvmType::Struct { fields, packed, .. } => {
                    let fi_i64 = const_gep_index_i64(module, idx_op)?;
                    let fi = usize::try_from(fi_i64).ok()?;
                    if fi >= fields.len() {
                        return None;
                    }
                    let mut foff = 0u64;
                    for &ft in &fields[..fi] {
                        let (fs, fa) = module.type_size_align(ft);
                        let a = if *packed { 1 } else { fa };
                        foff = align_up_u64(foff, a) + fs;
                    }
                    let (_, ta) = module.type_size_align(fields[fi]);
                    let a = if *packed { 1 } else { ta };
                    foff = align_up_u64(foff, a);
                    const_delta = const_delta.checked_add(i64::try_from(foff).ok()?)?;
                    cur_ty = fields[fi];
                }
                LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                    let next_ty = *elem;
                    let (esize, _) = module.type_size_align(next_ty);
                    if esize > 0 {
                        if let Some(c) = const_gep_index_i64(module, idx_op) {
                            const_delta = const_delta.checked_add(c.checked_mul(esize as i64)?)?;
                        } else {
                            has_dyn = true;
                            if !esize.is_multiple_of(4) {
                                all_dyn_aligned4 = false;
                            }
                            if !inbounds
                                || !is_provably_nonneg_int(
                                    module, func, idx_op, def_inst, use_bb, nonneg_ctx, 0,
                                )
                            {
                                all_dyn_nonneg = false;
                            }
                        }
                    }
                    cur_ty = next_ty;
                }
                _ => return None,
            }
        }
    }

    Some(GepOffsetInfo {
        const_delta,
        has_dyn,
        all_dyn_nonneg,
        all_dyn_aligned4,
    })
}

fn negate_icmp_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
    }
}

fn swap_icmp_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
    }
}

/// Returns `true` iff every path from function entry `0` to `use_bb` must
/// traverse the unique CFG edge `pred_bb -> target_bb`.
fn edge_dominates_block(
    cfg: &FuncCfgInfo,
    pred_bb: usize,
    target_bb: usize,
    use_bb: usize,
) -> bool {
    if pred_bb >= cfg.reachable.len()
        || target_bb >= cfg.reachable.len()
        || use_bb >= cfg.reachable.len()
    {
        return false;
    }
    if !cfg.reachable[pred_bb] || !cfg.reachable[target_bb] || !cfg.reachable[use_bb] {
        return false;
    }
    if !dominates(&cfg.idom, target_bb, use_bb) {
        return false;
    }
    // Every reachable predecessor of `target_bb` must either be `pred_bb` or a
    // backedge from inside `target_bb`'s dominated region.
    cfg.preds[target_bb]
        .iter()
        .all(|&q| !cfg.reachable[q] || q == pred_bb || dominates(&cfg.idom, target_bb, q))
}

/// Check whether `cond == want_true` soundly implies `target >= 0` (as a signed
/// integer of `target`'s bitwidth).
fn cond_implies_nonneg(
    module: &PsbModule,
    func: &PsbFunction,
    cond: &Operand,
    want_true: bool,
    target: ValueId,
    def_inst: &HashMap<ValueId, (usize, usize)>,
    depth: u32,
) -> bool {
    if depth > 4 {
        return false;
    }
    let Some(cv) = cond.as_value() else {
        return false;
    };
    let Some(&(bi, ii)) = def_inst.get(&cv) else {
        return false;
    };
    match &func.blocks[bi].insts[ii].kind {
        InstKind::ICmp { pred, lhs, rhs, .. } => {
            let eff_pred = if want_true {
                *pred
            } else {
                negate_icmp_pred(*pred)
            };
            let (norm_pred, const_op) = if lhs.as_value() == Some(target) {
                (eff_pred, rhs)
            } else if rhs.as_value() == Some(target) {
                (swap_icmp_pred(eff_pred), lhs)
            } else {
                return false;
            };
            match norm_pred {
                ICmpPred::Sge | ICmpPred::Eq => {
                    const_gep_index_i64(module, const_op).is_some_and(|c| c >= 0)
                }
                ICmpPred::Sgt => const_gep_index_i64(module, const_op).is_some_and(|c| c >= -1),
                ICmpPred::Ult => {
                    if let Some((cu, bits)) = const_int_u64(module, const_op)
                        && bits >= 2
                    {
                        cu <= (1u64 << (bits - 1))
                    } else {
                        false
                    }
                }
                ICmpPred::Ule => {
                    if let Some((cu, bits)) = const_int_u64(module, const_op)
                        && bits >= 2
                    {
                        cu < (1u64 << (bits - 1))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }
        InstKind::BinOp {
            op: BinOp::And,
            lhs,
            rhs,
            ..
        } if want_true => {
            cond_implies_nonneg(module, func, lhs, true, target, def_inst, depth + 1)
                || cond_implies_nonneg(module, func, rhs, true, target, def_inst, depth + 1)
        }
        InstKind::BinOp {
            op: BinOp::Or,
            lhs,
            rhs,
            ..
        } if !want_true => {
            cond_implies_nonneg(module, func, lhs, false, target, def_inst, depth + 1)
                || cond_implies_nonneg(module, func, rhs, false, target, def_inst, depth + 1)
        }
        InstKind::BinOp {
            op: BinOp::Xor,
            lhs,
            rhs,
            ..
        } => {
            if const_int_u64(module, rhs).is_some_and(|(v, b)| b == 1 && v == 1) {
                cond_implies_nonneg(module, func, lhs, !want_true, target, def_inst, depth + 1)
            } else if const_int_u64(module, lhs).is_some_and(|(v, b)| b == 1 && v == 1) {
                cond_implies_nonneg(module, func, rhs, !want_true, target, def_inst, depth + 1)
            } else {
                false
            }
        }
        InstKind::Select {
            cond: sc,
            true_val,
            false_val,
            ..
        } if want_true => {
            // `select sc, true_val, false` is true iff both `sc` and `true_val` are true.
            if const_int_u64(module, false_val).is_some_and(|(v, _)| v == 0) {
                cond_implies_nonneg(module, func, sc, true, target, def_inst, depth + 1)
                    || cond_implies_nonneg(module, func, true_val, true, target, def_inst, depth + 1)
            } else {
                false
            }
        }
        InstKind::Freeze { val, .. } => {
            cond_implies_nonneg(module, func, val, want_true, target, def_inst, depth + 1)
        }
        _ => false,
    }
}

/// Check if any dominating conditional branch in `func` proves `target >= 0` at `use_bb`.
fn is_nonneg_by_dom_icmp(
    module: &PsbModule,
    func: &PsbFunction,
    target: ValueId,
    def_inst: &HashMap<ValueId, (usize, usize)>,
    use_bb: usize,
    cfg: &FuncCfgInfo,
) -> bool {
    if use_bb >= cfg.idom.len() || !cfg.reachable[use_bb] {
        return false;
    }
    let mut cur = use_bb;
    let mut steps = 0usize;
    while steps < cfg.idom.len() {
        let Some(p) = cfg.idom[cur] else {
            break;
        };
        if p == cur {
            break;
        }
        if let Terminator::CondBr {
            cond,
            true_bb,
            false_bb,
        } = &func.blocks[p].term
        {
            let tb = true_bb.0 as usize;
            let fb = false_bb.0 as usize;
            if tb != fb {
                if edge_dominates_block(cfg, p, tb, use_bb)
                    && cond_implies_nonneg(module, func, cond, true, target, def_inst, 0)
                {
                    return true;
                }
                if edge_dominates_block(cfg, p, fb, use_bb)
                    && cond_implies_nonneg(module, func, cond, false, target, def_inst, 0)
                {
                    return true;
                }
            }
        }
        cur = p;
        steps += 1;
    }
    false
}

/// Resolve an intra-function pointer `op` to `(base_val, byte_offset)` along a
/// constant-offset GEP / BitCast / AddrSpaceCast / Freeze chain.
fn resolve_local_const_ptr_offset(
    module: &PsbModule,
    func: &PsbFunction,
    op: &Operand,
    def_inst: &HashMap<ValueId, (usize, usize)>,
) -> Option<(ValueId, i64)> {
    let mut cur = op.as_value()?;
    let mut total_off: i64 = 0;
    for _ in 0..16 {
        let Some(&(bi, ii)) = def_inst.get(&cur) else {
            return Some((cur, total_off));
        };
        match &func.blocks[bi].insts[ii].kind {
            InstKind::Gep {
                elem_ty,
                ptr,
                indices,
                ..
            } => {
                let info = analyze_gep_offsets(
                    module, func, *elem_ty, indices, false, def_inst, bi, None,
                )?;
                if info.has_dyn {
                    return None;
                }
                total_off = total_off.checked_add(info.const_delta)?;
                cur = ptr.as_value()?;
            }
            InstKind::Cast {
                op: CastOp::BitCast | CastOp::AddrSpaceCast,
                val,
                ..
            }
            | InstKind::Freeze { val, .. } => {
                cur = val.as_value()?;
            }
            _ => return Some((cur, total_off)),
        }
    }
    None
}

/// Sound backwards must-alias store-to-load forwarding for a non-volatile
/// `Load` from a non-shared `PrivateScratch` partition.
///
/// Returns `true` iff every path from function entry to `(load_bb, load_ii)`
/// hits a must-alias `Store` of the exact same `(base, off, ty)` with zero
/// intervening may-alias clobbers, and every such stored value is provably
/// non-negative.
fn is_nonneg_by_private_store_forward<'a>(
    module: &PsbModule,
    func: &'a PsbFunction,
    load_bb: usize,
    load_ii: usize,
    load_ty: TypeId,
    load_ptr: &Operand,
    def_inst: &HashMap<ValueId, (usize, usize)>,
    nctx: &NonNegCtx<'_>,
    depth: u32,
) -> bool {
    let Some(load_ptr_v) = load_ptr.as_value() else {
        return false;
    };
    let Some(&lp) = nctx.val_part_by_ctx[nctx.ctx_idx].get(&load_ptr_v) else {
        return false;
    };
    if nctx.shared_part_id == Some(lp) {
        return false;
    }
    let load_sz = module.type_size_align(load_ty).0 as i64;
    if load_sz <= 0 {
        return false;
    }
    let Some((base_v, load_off)) =
        resolve_local_const_ptr_offset(module, func, load_ptr, def_inst)
    else {
        return false;
    };
    let Some(load_end) = load_off.checked_add(load_sz) else {
        return false;
    };

    enum InstEffect<'a> {
        NoAlias,
        MustAliasStore(&'a Operand),
        Clobber,
    }

    let check_inst = |inst_kind: &'a InstKind| -> InstEffect<'a> {
        match inst_kind {
            InstKind::Store { ty, ptr, val, .. } => {
                let Some(pv) = ptr.as_value() else {
                    return InstEffect::NoAlias;
                };
                if nctx.val_part_by_ctx[nctx.ctx_idx].get(&pv) != Some(&lp) {
                    return InstEffect::NoAlias;
                }
                let Some((sb, soff)) =
                    resolve_local_const_ptr_offset(module, func, ptr, def_inst)
                else {
                    return InstEffect::Clobber;
                };
                if sb != base_v {
                    return InstEffect::Clobber;
                }
                let ssz = module.type_size_align(*ty).0 as i64;
                let Some(send) = soff.checked_add(ssz) else {
                    return InstEffect::Clobber;
                };
                if soff == load_off && *ty == load_ty {
                    InstEffect::MustAliasStore(val)
                } else if send <= load_off || soff >= load_end {
                    InstEffect::NoAlias
                } else {
                    InstEffect::Clobber
                }
            }
            InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                if ptr
                    .as_value()
                    .is_some_and(|pv| nctx.val_part_by_ctx[nctx.ctx_idx].get(&pv) == Some(&lp))
                {
                    InstEffect::Clobber
                } else {
                    InstEffect::NoAlias
                }
            }
            InstKind::Call { callee, args, .. } => {
                let Callee::Direct(cid) = callee else {
                    return InstEffect::Clobber;
                };
                let target = module.func(*cid);
                if target.is_declaration {
                    let name = target.name.as_str();
                    if is_noop_intrinsic(name) {
                        return InstEffect::NoAlias;
                    }
                    if (name.starts_with("llvm.memcpy.")
                        || name.starts_with("llvm.memmove.")
                        || name.starts_with("llvm.memset."))
                        && args.len() >= 3
                    {
                        let Some(dv) = args[0].as_value() else {
                            return InstEffect::NoAlias;
                        };
                        if nctx.val_part_by_ctx[nctx.ctx_idx].get(&dv) != Some(&lp) {
                            return InstEffect::NoAlias;
                        }
                        if let Some((db, doff)) =
                            resolve_local_const_ptr_offset(module, func, &args[0], def_inst)
                            && db == base_v
                            && let Some(len) = args[2]
                                .as_const()
                                .and_then(Constant::as_u128)
                                .and_then(|v| i64::try_from(v).ok())
                            && let Some(dend) = doff.checked_add(len)
                            && (dend <= load_off || doff >= load_end)
                        {
                            return InstEffect::NoAlias;
                        }
                        return InstEffect::Clobber;
                    }
                    // For any other declaration, since `lp` is non-shared and
                    // declarations never allocate private allocas, it cannot
                    // touch `lp` unless an argument belongs to `lp`.
                    if args.iter().any(|a| {
                        a.as_value()
                            .is_some_and(|v| nctx.val_part_by_ctx[nctx.ctx_idx].get(&v) == Some(&lp))
                    }) {
                        InstEffect::Clobber
                    } else {
                        InstEffect::NoAlias
                    }
                } else {
                    // Internal function call: safe iff no arg belongs to `lp`
                    // AND `callee` (and its descendants) hold no alloca in `lp`.
                    if args.iter().any(|a| {
                        a.as_value()
                            .is_some_and(|v| nctx.val_part_by_ctx[nctx.ctx_idx].get(&v) == Some(&lp))
                    }) {
                        return InstEffect::Clobber;
                    }
                    let child_ctx = callee_context(module, target, args, Some(nctx.fp));
                    let Some(&child_idx) = nctx.ctx_to_idx.get(&child_ctx) else {
                        return InstEffect::Clobber;
                    };
                    if nctx.ctx_alloca_parts[child_idx].contains(&lp) {
                        InstEffect::Clobber
                    } else {
                        InstEffect::NoAlias
                    }
                }
            }
            _ => InstEffect::NoAlias,
        }
    };

    // Scan `load_bb` backwards before `load_ii`.
    for ii in (0..load_ii).rev() {
        match check_inst(&func.blocks[load_bb].insts[ii].kind) {
            InstEffect::NoAlias => {}
            InstEffect::Clobber => return false,
            InstEffect::MustAliasStore(sval) => {
                return is_provably_nonneg_int(
                    module,
                    func,
                    sval,
                    def_inst,
                    load_bb,
                    Some(nctx),
                    depth + 1,
                );
            }
        }
    }

    // Walk backwards across reachable predecessor blocks; every path from entry
    // must hit a must-alias store with no intervening clobber.
    if load_bb == 0 || nctx.cfg.preds[load_bb].is_empty() {
        return false;
    }
    let mut worklist: Vec<usize> = Vec::new();
    let mut visited: HashSet<usize> = HashSet::new();
    for &p in &nctx.cfg.preds[load_bb] {
        if !nctx.cfg.reachable[p] {
            continue;
        }
        if p == load_bb {
            return false;
        }
        if visited.insert(p) {
            worklist.push(p);
        }
    }
    if worklist.is_empty() {
        return false;
    }

    let mut found_stores: Vec<(usize, &Operand)> = Vec::new();
    while let Some(b) = worklist.pop() {
        if visited.len() > 32 {
            return false;
        }
        let mut killed = false;
        for inst in func.blocks[b].insts.iter().rev() {
            match check_inst(&inst.kind) {
                InstEffect::NoAlias => {}
                InstEffect::Clobber => return false,
                InstEffect::MustAliasStore(sval) => {
                    found_stores.push((b, sval));
                    killed = true;
                    break;
                }
            }
        }
        if !killed {
            if b == 0 {
                return false;
            }
            let mut had_pred = false;
            for &p in &nctx.cfg.preds[b] {
                if !nctx.cfg.reachable[p] {
                    continue;
                }
                had_pred = true;
                if p == load_bb {
                    return false;
                }
                if visited.insert(p) {
                    worklist.push(p);
                }
            }
            if !had_pred {
                return false;
            }
        }
    }

    !found_stores.is_empty()
        && found_stores.iter().all(|&(sbb, sval)| {
            is_provably_nonneg_int(module, func, sval, def_inst, sbb, Some(nctx), depth + 1)
        })
}

/// Sound check that an integer GEP index operand is provably non-negative
/// (`>= 0` as a signed integer of its own bitwidth) at basic block `use_bb`.
fn is_provably_nonneg_int(
    module: &PsbModule,
    func: &PsbFunction,
    op: &Operand,
    def_inst: &HashMap<ValueId, (usize, usize)>,
    use_bb: usize,
    nonneg_ctx: Option<&NonNegCtx<'_>>,
    depth: u32,
) -> bool {
    if depth > 8 {
        return false;
    }
    if let Some(c) = const_gep_index_i64(module, op) {
        return c >= 0;
    }
    let Operand::Value(v) = op else {
        return false;
    };
    if let Some(nctx) = nonneg_ctx
        && is_nonneg_by_dom_icmp(module, func, *v, def_inst, use_bb, nctx.cfg)
    {
        return true;
    }
    let Some(&(bi, ii)) = def_inst.get(v) else {
        return false;
    };
    let inst = &func.blocks[bi].insts[ii];
    match &inst.kind {
        InstKind::Cast {
            op: CastOp::ZExt,
            val,
            dst_ty,
        } => {
            let src_bits = val.ty(func).and_then(|t| match module.ty(t) {
                LlvmType::Integer(b) => Some(*b),
                _ => None,
            });
            let dst_bits = match module.ty(*dst_ty) {
                LlvmType::Integer(b) => Some(*b),
                _ => None,
            };
            matches!((src_bits, dst_bits), (Some(s), Some(d)) if s < d)
        }
        InstKind::Cast {
            op: CastOp::SExt,
            val,
            ..
        } => is_provably_nonneg_int(module, func, val, def_inst, use_bb, nonneg_ctx, depth + 1),
        InstKind::Freeze { val, .. } => {
            is_provably_nonneg_int(module, func, val, def_inst, use_bb, nonneg_ctx, depth + 1)
        }
        InstKind::BinOp {
            op: BinOp::And,
            lhs,
            rhs,
            ..
        } => {
            const_gep_index_i64(module, lhs).is_some_and(|c| c >= 0)
                || const_gep_index_i64(module, rhs).is_some_and(|c| c >= 0)
        }
        InstKind::BinOp {
            op: BinOp::LShr,
            rhs,
            ..
        } => const_gep_index_i64(module, rhs).is_some_and(|c| c >= 1),
        InstKind::BinOp {
            op: BinOp::Add,
            lhs,
            rhs,
            flags,
            ..
        } if (flags & 0x2) != 0 => {
            // `add nsw` of two provably non-negative integers cannot wrap negative.
            is_provably_nonneg_int(module, func, lhs, def_inst, use_bb, nonneg_ctx, depth + 1)
                && is_provably_nonneg_int(
                    module,
                    func,
                    rhs,
                    def_inst,
                    use_bb,
                    nonneg_ctx,
                    depth + 1,
                )
        }
        InstKind::Select {
            cond,
            true_val,
            false_val,
            ..
        } => {
            let t_ok = is_provably_nonneg_int(
                module,
                func,
                true_val,
                def_inst,
                use_bb,
                nonneg_ctx,
                depth + 1,
            ) || true_val
                .as_value()
                .is_some_and(|tv| cond_implies_nonneg(module, func, cond, true, tv, def_inst, 0));
            let f_ok = is_provably_nonneg_int(
                module,
                func,
                false_val,
                def_inst,
                use_bb,
                nonneg_ctx,
                depth + 1,
            ) || false_val
                .as_value()
                .is_some_and(|fv| cond_implies_nonneg(module, func, cond, false, fv, def_inst, 0));
            t_ok && f_ok
        }
        InstKind::Call {
            callee: Callee::Direct(cid),
            args,
            ..
        } => {
            let target = module.func(*cid);
            if target.is_declaration && target.name.starts_with("llvm.smax.") && args.len() == 2 {
                is_provably_nonneg_int(
                    module,
                    func,
                    &args[0],
                    def_inst,
                    use_bb,
                    nonneg_ctx,
                    depth + 1,
                ) || is_provably_nonneg_int(
                    module,
                    func,
                    &args[1],
                    def_inst,
                    use_bb,
                    nonneg_ctx,
                    depth + 1,
                )
            } else {
                false
            }
        }
        InstKind::Load {
            ty,
            ptr,
            volatile: false,
            ..
        } => {
            if let Some(nctx) = nonneg_ctx {
                if !nctx.assumed_nonneg_fields.is_empty()
                    && let Some(pv) = ptr.as_value()
                    && nctx.val_part_by_ctx[nctx.ctx_idx].get(&pv) == Some(&nctx.split_pid)
                    && let Some(off) = nctx.cur_ranges.get(&pv).and_then(|r| r.as_exact())
                    && nctx.assumed_nonneg_fields.contains(&(off, *ty))
                {
                    return true;
                }
                is_nonneg_by_private_store_forward(
                    module, func, bi, ii, *ty, ptr, def_inst, nctx, depth,
                )
            } else {
                false
            }
        }
        InstKind::Phi { incoming, .. } => {
            // Classic non-negative induction variable: every incoming value is
            // either non-negative (at its incoming block), undef/poison, or
            // `add nsw %v, <nonneg_const>`.
            incoming.iter().all(|(inc_op, inc_bb)| {
                if is_null_or_undef(inc_op) {
                    return true;
                }
                if let Operand::Value(iv) = inc_op
                    && *iv == *v
                {
                    return true;
                }
                if let Operand::Value(iv) = inc_op
                    && let Some(&(ibi, iii)) = def_inst.get(iv)
                    && let InstKind::BinOp {
                        op: BinOp::Add,
                        lhs,
                        rhs,
                        flags,
                        ..
                    } = &func.blocks[ibi].insts[iii].kind
                    && (flags & 0x2) != 0
                {
                    // `add nsw %phi, <const >= 0>` cannot wrap negative.
                    if lhs.as_value() == Some(*v)
                        && const_gep_index_i64(module, rhs).is_some_and(|c| c >= 0)
                    {
                        return true;
                    }
                    if rhs.as_value() == Some(*v)
                        && const_gep_index_i64(module, lhs).is_some_and(|c| c >= 0)
                    {
                        return true;
                    }
                }
                let ib = inc_bb.0 as usize;
                // Check if the branch edge `inc_bb -> bi` directly guards `inc_op >= 0`.
                if ib < func.blocks.len()
                    && let Some(iv) = inc_op.as_value()
                    && let Terminator::CondBr {
                        cond,
                        true_bb,
                        false_bb,
                    } = &func.blocks[ib].term
                    && true_bb != false_bb
                {
                    if true_bb.0 as usize == bi
                        && cond_implies_nonneg(module, func, cond, true, iv, def_inst, 0)
                    {
                        return true;
                    }
                    if false_bb.0 as usize == bi
                        && cond_implies_nonneg(module, func, cond, false, iv, def_inst, 0)
                    {
                        return true;
                    }
                }
                is_provably_nonneg_int(module, func, inc_op, def_inst, ib, nonneg_ctx, depth + 1)
            })
        }
        _ => false,
    }
}

fn build_def_map(func: &PsbFunction) -> HashMap<ValueId, (usize, usize)> {
    let mut map = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(res) = inst.result {
                map.insert(res, (bi, ii));
            }
        }
    }
    map
}

/// Interprocedural fixed-point `SplitRange` analysis for one split candidate
/// partition `pid`.
#[allow(clippy::too_many_arguments)]
fn compute_split_ranges(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    order: &[FuncContext],
    ctx_to_idx: &HashMap<&FuncContext, usize>,
    val_part_by_ctx: &[HashMap<ValueId, u32>],
    alloca_placements: &[HashMap<ValueId, AllocaPlacement>],
    ctx_alloca_parts: &[HashSet<u32>],
    shared_part_id: Option<u32>,
    pid: u32,
    alloca_base: u32,
    split_byte: u32,
    stores_priv_ptr: bool,
    recs: &[AllocaRecord],
    assumed_nonneg_fields: &[(u32, TypeId)],
) -> Vec<HashMap<ValueId, SplitRange>> {
    let def_maps: Vec<HashMap<ValueId, (usize, usize)>> = order
        .iter()
        .map(|ctx| build_def_map(module.func(ctx.func)))
        .collect();
    let cfg_infos: Vec<Option<FuncCfgInfo>> = order
        .iter()
        .enumerate()
        .map(|(ctx_idx, ctx)| {
            // Only build CFG/dominators for contexts that actually touch `pid`.
            if val_part_by_ctx[ctx_idx].values().any(|&p| p == pid) {
                Some(FuncCfgInfo::build(module.func(ctx.func)))
            } else {
                None
            }
        })
        .collect();

    let mut ranges: Vec<HashMap<ValueId, SplitRange>> = vec![HashMap::new(); order.len()];
    for rec in recs {
        let rel = alloca_placements[rec.ctx_idx][&rec.val].base_byte - alloca_base;
        ranges[rec.ctx_idx].insert(rec.val, SplitRange::exact(rel));
    }

    let op_range = |ctx_idx: usize,
                    op: &Operand,
                    ranges: &[HashMap<ValueId, SplitRange>]|
     -> SplitRange {
        if is_null_or_undef(op) {
            return SplitRange::Bot;
        }
        let Some(v) = op.as_value() else {
            return SplitRange::Top;
        };
        if val_part_by_ctx[ctx_idx].get(&v) != Some(&pid) {
            return SplitRange::Top;
        }
        ranges[ctx_idx].get(&v).copied().unwrap_or(SplitRange::Bot)
    };

    let mut changed = true;
    while changed {
        changed = false;
        // Visit callers before callees (reverse post-order) so caller ranges
        // propagate into callees on the first sweep.
        for (ctx_idx, ctx) in order.iter().enumerate().rev() {
            let func = module.func(ctx.func);
            let Some(fp) = all_provs.get(ctx) else {
                continue;
            };
            let def_inst = &def_maps[ctx_idx];

            for (bi, bb) in func.blocks.iter().enumerate() {
                for inst in &bb.insts {
                    let res_in_part = inst
                        .result
                        .filter(|r| val_part_by_ctx[ctx_idx].get(r) == Some(&pid));

                    match &inst.kind {
                        InstKind::Alloca { .. } => {}
                        InstKind::Gep {
                            elem_ty,
                            ptr,
                            indices,
                            inbounds,
                        } => {
                            if let Some(res) = res_in_part {
                                let base = op_range(ctx_idx, ptr, &ranges);
                                let next = if base == SplitRange::Bot {
                                    SplitRange::Bot
                                } else {
                                    let nctx = cfg_infos[ctx_idx].as_ref().map(|cfg| NonNegCtx {
                                        cfg,
                                        ctx_idx,
                                        fp,
                                        ctx_to_idx,
                                        val_part_by_ctx,
                                        ctx_alloca_parts,
                                        shared_part_id,
                                        split_pid: pid,
                                        cur_ranges: &ranges[ctx_idx],
                                        assumed_nonneg_fields,
                                    });
                                    match analyze_gep_offsets(
                                        module,
                                        func,
                                        *elem_ty,
                                        indices,
                                        *inbounds,
                                        def_inst,
                                        bi,
                                        nctx.as_ref(),
                                    ) {
                                        Some(info) => base.apply_gep(
                                            info.const_delta,
                                            info.has_dyn,
                                            info.all_dyn_nonneg,
                                            split_byte,
                                        ),
                                        None => SplitRange::Top,
                                    }
                                };
                                let cur = ranges[ctx_idx]
                                    .get(&res)
                                    .copied()
                                    .unwrap_or(SplitRange::Bot);
                                let joined = cur.join_for_split(next, split_byte);
                                if joined != cur {
                                    ranges[ctx_idx].insert(res, joined);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Load { ptr, .. } => {
                            if let Some(res) = res_in_part {
                                // Inductive hypothesis verified in `verify_split_partition`:
                                // when every private-pointer `Store` in `pid` writes a
                                // `Tail` pointer into a `Tail` address (and no `memcpy`
                                // crosses head/tail), any `Load` from a `Tail` address
                                // yields a pointer strictly in `Tail`.
                                let next = if stores_priv_ptr {
                                    match op_range(ctx_idx, ptr, &ranges) {
                                        SplitRange::Bot => SplitRange::Bot,
                                        SplitRange::Range { min, .. } if min >= split_byte => {
                                            SplitRange::Range {
                                                min: split_byte,
                                                max: None,
                                            }
                                        }
                                        _ => SplitRange::Top,
                                    }
                                } else {
                                    SplitRange::Top
                                };
                                let cur = ranges[ctx_idx]
                                    .get(&res)
                                    .copied()
                                    .unwrap_or(SplitRange::Bot);
                                let joined = cur.join_for_split(next, split_byte);
                                if joined != cur {
                                    ranges[ctx_idx].insert(res, joined);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Cast {
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            val,
                            ..
                        }
                        | InstKind::Freeze { val, .. } => {
                            if let Some(res) = res_in_part {
                                let next = op_range(ctx_idx, val, &ranges);
                                let cur = ranges[ctx_idx]
                                    .get(&res)
                                    .copied()
                                    .unwrap_or(SplitRange::Bot);
                                let joined = cur.join_for_split(next, split_byte);
                                if joined != cur {
                                    ranges[ctx_idx].insert(res, joined);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Phi { incoming, .. } => {
                            if let Some(res) = res_in_part {
                                let mut acc = ranges[ctx_idx]
                                    .get(&res)
                                    .copied()
                                    .unwrap_or(SplitRange::Bot);
                                let orig = acc;
                                for (op, _) in incoming {
                                    acc = acc.join_for_split(
                                        op_range(ctx_idx, op, &ranges),
                                        split_byte,
                                    );
                                }
                                if acc != orig {
                                    ranges[ctx_idx].insert(res, acc);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Select {
                            true_val,
                            false_val,
                            ..
                        } => {
                            if let Some(res) = res_in_part {
                                let cur = ranges[ctx_idx]
                                    .get(&res)
                                    .copied()
                                    .unwrap_or(SplitRange::Bot);
                                let acc = cur
                                    .join_for_split(op_range(ctx_idx, true_val, &ranges), split_byte)
                                    .join_for_split(
                                        op_range(ctx_idx, false_val, &ranges),
                                        split_byte,
                                    );
                                if acc != cur {
                                    ranges[ctx_idx].insert(res, acc);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Call {
                            callee: Callee::Direct(cid),
                            args,
                            ..
                        } => {
                            let target = module.func(*cid);
                            if !target.is_declaration {
                                let child_ctx = callee_context(module, target, args, Some(fp));
                                if let Some(&child_idx) = ctx_to_idx.get(&child_ctx) {
                                    for (pi, arg) in args.iter().enumerate() {
                                        if let Some(param) = target.params.get(pi)
                                            && val_part_by_ctx[child_idx].get(&param.value)
                                                == Some(&pid)
                                        {
                                            let arg_r = op_range(ctx_idx, arg, &ranges);
                                            let cur = ranges[child_idx]
                                                .get(&param.value)
                                                .copied()
                                                .unwrap_or(SplitRange::Bot);
                                            let joined = cur.join_for_split(arg_r, split_byte);
                                            if joined != cur {
                                                ranges[child_idx].insert(param.value, joined);
                                                changed = true;
                                            }
                                        }
                                    }
                                    if let Some(res) = res_in_part {
                                        let mut acc = ranges[ctx_idx]
                                            .get(&res)
                                            .copied()
                                            .unwrap_or(SplitRange::Bot);
                                        let orig = acc;
                                        for cbb in &target.blocks {
                                            if let Terminator::Ret(Some(rop)) = &cbb.term {
                                                acc = acc.join_for_split(
                                                    op_range(child_idx, rop, &ranges),
                                                    split_byte,
                                                );
                                            }
                                        }
                                        if acc != orig {
                                            ranges[ctx_idx].insert(res, acc);
                                            changed = true;
                                        }
                                    }
                                } else if let Some(res) = res_in_part {
                                    let cur = ranges[ctx_idx]
                                        .get(&res)
                                        .copied()
                                        .unwrap_or(SplitRange::Bot);
                                    if cur != SplitRange::Top {
                                        ranges[ctx_idx].insert(res, SplitRange::Top);
                                        changed = true;
                                    }
                                }
                            } else if let Some(res) = res_in_part {
                                let cur = ranges[ctx_idx]
                                    .get(&res)
                                    .copied()
                                    .unwrap_or(SplitRange::Bot);
                                if cur != SplitRange::Top {
                                    ranges[ctx_idx].insert(res, SplitRange::Top);
                                    changed = true;
                                }
                            }
                        }
                        _ => {
                            if let Some(res) = res_in_part {
                                let cur = ranges[ctx_idx]
                                    .get(&res)
                                    .copied()
                                    .unwrap_or(SplitRange::Bot);
                                if cur != SplitRange::Top {
                                    ranges[ctx_idx].insert(res, SplitRange::Top);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    ranges
}

/// Discover candidate header integer fields `(field_off, field_ty)` in
/// partition `pid` whose loads are used as dynamic indices into a `Tail` GEP
/// that currently degraded to `SplitRange::Top`.
fn collect_nonneg_field_candidates(
    module: &PsbModule,
    order: &[FuncContext],
    val_part_by_ctx: &[HashMap<ValueId, u32>],
    ranges: &[HashMap<ValueId, SplitRange>],
    pid: u32,
    split_byte: u32,
) -> Vec<(u32, TypeId)> {
    let mut out: Vec<(u32, TypeId)> = Vec::new();
    for (ctx_idx, ctx) in order.iter().enumerate() {
        if !val_part_by_ctx[ctx_idx].values().any(|&p| p == pid) {
            continue;
        }
        let func = module.func(ctx.func);
        let def_map = build_def_map(func);
        for bb in &func.blocks {
            for inst in &bb.insts {
                let Some(res) = inst.result else {
                    continue;
                };
                if val_part_by_ctx[ctx_idx].get(&res) != Some(&pid) {
                    continue;
                }
                if ranges[ctx_idx].get(&res) != Some(&SplitRange::Top) {
                    continue;
                }
                let InstKind::Gep {
                    ptr,
                    indices,
                    inbounds: true,
                    ..
                } = &inst.kind
                else {
                    continue;
                };
                let ptr_is_tail = ptr.as_value().is_some_and(|pv| {
                    matches!(
                        ranges[ctx_idx].get(&pv),
                        Some(SplitRange::Range { min, .. }) if *min >= split_byte
                    )
                });
                if !ptr_is_tail {
                    continue;
                }
                for idx_op in indices {
                    let mut cur = idx_op.as_value();
                    for _ in 0..4 {
                        let Some(cv) = cur else { break };
                        let Some(&(bi, ii)) = def_map.get(&cv) else {
                            break;
                        };
                        match &func.blocks[bi].insts[ii].kind {
                            InstKind::Cast {
                                op: CastOp::SExt,
                                val,
                                ..
                            }
                            | InstKind::Freeze { val, .. } => {
                                cur = val.as_value();
                            }
                            InstKind::Load {
                                ty,
                                ptr: lptr,
                                volatile: false,
                                ..
                            } => {
                                if let LlvmType::Integer(bits) = module.ty(*ty)
                                    && (8..=64).contains(bits)
                                    && let Some(lpv) = lptr.as_value()
                                    && val_part_by_ctx[ctx_idx].get(&lpv) == Some(&pid)
                                    && let Some(off) =
                                        ranges[ctx_idx].get(&lpv).and_then(|r| r.as_exact())
                                {
                                    let sz = module.type_size_align(*ty).0 as u32;
                                    if sz > 0
                                        && off.checked_add(sz).is_some_and(|e| e <= split_byte)
                                        && !out.contains(&(off, *ty))
                                    {
                                        out.push((off, *ty));
                                        if out.len() >= 4 {
                                            return out;
                                        }
                                    }
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                }
            }
        }
    }
    out
}

fn is_disjoint_from_field(
    r: SplitRange,
    access_sz: Option<u32>,
    field_off: u32,
    field_end: u32,
) -> bool {
    match r {
        SplitRange::Bot => true,
        SplitRange::Range { min, .. } if min >= field_end => true,
        SplitRange::Range {
            max: Some(hi), ..
        } => access_sz.is_some_and(|sz| hi.checked_add(sz).is_some_and(|e| e <= field_off)),
        SplitRange::HeadExactOrTail {
            head_exact,
            tail_min,
        } => {
            tail_min >= field_end
                && (head_exact >= field_end
                    || access_sz
                        .is_some_and(|sz| head_exact.checked_add(sz).is_some_and(|e| e <= field_off)))
        }
        _ => false,
    }
}

enum FieldWriteEffect<'a> {
    NoWrite,
    MustStore(&'a Operand),
    Clobber,
}

#[allow(clippy::too_many_arguments)]
fn inst_field_write_effect<'a>(
    module: &PsbModule,
    fp: &FuncProvenance,
    ctx_to_idx: &HashMap<&FuncContext, usize>,
    val_part: &HashMap<ValueId, u32>,
    ctx_ranges: &HashMap<ValueId, SplitRange>,
    may_write_field: &[bool],
    pid: u32,
    field_off: u32,
    field_end: u32,
    field_ty: TypeId,
    kind: &'a InstKind,
) -> FieldWriteEffect<'a> {
    match kind {
        InstKind::Store { ty, ptr, val, .. } => {
            let Some(pv) = ptr.as_value() else {
                return FieldWriteEffect::NoWrite;
            };
            if val_part.get(&pv) != Some(&pid) {
                return FieldWriteEffect::NoWrite;
            }
            let r = ctx_ranges.get(&pv).copied().unwrap_or(SplitRange::Bot);
            let sz = module.type_size_align(*ty).0 as u32;
            if is_disjoint_from_field(r, Some(sz), field_off, field_end) {
                return FieldWriteEffect::NoWrite;
            }
            if r.as_exact() == Some(field_off) && *ty == field_ty {
                FieldWriteEffect::MustStore(val)
            } else {
                FieldWriteEffect::Clobber
            }
        }
        InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
            if ptr
                .as_value()
                .is_some_and(|pv| val_part.get(&pv) == Some(&pid))
            {
                FieldWriteEffect::Clobber
            } else {
                FieldWriteEffect::NoWrite
            }
        }
        InstKind::Call {
            callee: Callee::Direct(cid),
            ret_ty,
            args,
            ..
        } => {
            let target = module.func(*cid);
            if !target.is_declaration {
                let child_ctx = callee_context(module, target, args, Some(fp));
                if let Some(&child_idx) = ctx_to_idx.get(&child_ctx)
                    && !may_write_field[child_idx]
                {
                    return FieldWriteEffect::NoWrite;
                }
                return FieldWriteEffect::Clobber;
            }
            let name = target.name.as_str();
            if is_noop_intrinsic(name) {
                return FieldWriteEffect::NoWrite;
            }
            if (name.starts_with("llvm.memcpy.")
                || name.starts_with("llvm.memmove.")
                || name.starts_with("llvm.memset."))
                && args.len() >= 3
            {
                if let Some(dv) = args[0].as_value()
                    && val_part.get(&dv) == Some(&pid)
                {
                    let len = args[2]
                        .as_const()
                        .and_then(Constant::as_u128)
                        .and_then(|v| u32::try_from(v).ok());
                    let r = ctx_ranges.get(&dv).copied().unwrap_or(SplitRange::Bot);
                    if !is_disjoint_from_field(r, len, field_off, field_end) {
                        return FieldWriteEffect::Clobber;
                    }
                }
                return FieldWriteEffect::NoWrite;
            }
            if name.starts_with("_ZN5metal") && name.contains("sincos") && args.len() >= 2 {
                if let Some(dv) = args[1].as_value()
                    && val_part.get(&dv) == Some(&pid)
                {
                    let sz = module.type_size_align(*ret_ty).0 as u32;
                    let r = ctx_ranges.get(&dv).copied().unwrap_or(SplitRange::Bot);
                    if !is_disjoint_from_field(r, Some(sz), field_off, field_end) {
                        return FieldWriteEffect::Clobber;
                    }
                }
                return FieldWriteEffect::NoWrite;
            }
            if name.contains("simd_ballot") && args.len() >= 2 {
                if let Some(dv) = args[0].as_value()
                    && val_part.get(&dv) == Some(&pid)
                {
                    let r = ctx_ranges.get(&dv).copied().unwrap_or(SplitRange::Bot);
                    if !is_disjoint_from_field(r, Some(8), field_off, field_end) {
                        return FieldWriteEffect::Clobber;
                    }
                }
                return FieldWriteEffect::NoWrite;
            }
            if name.contains("atomic_") && args.len() >= 2 {
                if let Some(dv) = args[1].as_value()
                    && val_part.get(&dv) == Some(&pid)
                {
                    let r = ctx_ranges.get(&dv).copied().unwrap_or(SplitRange::Bot);
                    if !is_disjoint_from_field(r, Some(4), field_off, field_end) {
                        return FieldWriteEffect::Clobber;
                    }
                }
                return FieldWriteEffect::NoWrite;
            }
            if args
                .iter()
                .any(|a| a.as_value().is_some_and(|v| val_part.get(&v) == Some(&pid)))
                && !(name.contains("texture2d") && name.contains("sample"))
            {
                FieldWriteEffect::Clobber
            } else {
                FieldWriteEffect::NoWrite
            }
        }
        InstKind::Call {
            callee: Callee::Indirect(_),
            ..
        } => FieldWriteEffect::Clobber,
        _ => FieldWriteEffect::NoWrite,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_may_write_field(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    order: &[FuncContext],
    ctx_to_idx: &HashMap<&FuncContext, usize>,
    val_part_by_ctx: &[HashMap<ValueId, u32>],
    ranges: &[HashMap<ValueId, SplitRange>],
    pid: u32,
    field_off: u32,
    field_end: u32,
    field_ty: TypeId,
) -> Vec<bool> {
    let mut may_write = vec![false; order.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (ctx_idx, ctx) in order.iter().enumerate() {
            if may_write[ctx_idx] {
                continue;
            }
            if !val_part_by_ctx[ctx_idx].values().any(|&p| p == pid) {
                continue;
            }
            let Some(fp) = all_provs.get(ctx) else {
                may_write[ctx_idx] = true;
                changed = true;
                continue;
            };
            let func = module.func(ctx.func);
            'func_loop: for bb in &func.blocks {
                for inst in &bb.insts {
                    if !matches!(
                        inst_field_write_effect(
                            module,
                            fp,
                            ctx_to_idx,
                            &val_part_by_ctx[ctx_idx],
                            &ranges[ctx_idx],
                            &may_write,
                            pid,
                            field_off,
                            field_end,
                            field_ty,
                            &inst.kind,
                        ),
                        FieldWriteEffect::NoWrite
                    ) {
                        may_write[ctx_idx] = true;
                        changed = true;
                        break 'func_loop;
                    }
                }
            }
        }
    }
    may_write
}

/// Sound check that an integer operand is provably strictly positive (`>= 1` as
/// a signed integer of its own bitwidth) at basic block `use_bb`.
fn is_provably_pos_int(
    module: &PsbModule,
    func: &PsbFunction,
    op: &Operand,
    def_inst: &HashMap<ValueId, (usize, usize)>,
    use_bb: usize,
    nonneg_ctx: Option<&NonNegCtx<'_>>,
    depth: u32,
) -> bool {
    if depth > 6 {
        return false;
    }
    if let Some(c) = const_gep_index_i64(module, op) {
        return c >= 1;
    }
    let Operand::Value(v) = op else {
        return false;
    };
    let Some(&(bi, ii)) = def_inst.get(v) else {
        return false;
    };
    match &func.blocks[bi].insts[ii].kind {
        InstKind::Cast {
            op: CastOp::SExt,
            val,
            ..
        }
        | InstKind::Freeze { val, .. } => {
            is_provably_pos_int(module, func, val, def_inst, use_bb, nonneg_ctx, depth + 1)
        }
        InstKind::BinOp {
            op: BinOp::Add,
            lhs,
            rhs,
            flags,
            ..
        } if (flags & 0x2) != 0 => {
            // `add nsw` of a non-negative integer and a positive integer is `>= 1`.
            (is_provably_nonneg_int(module, func, lhs, def_inst, use_bb, nonneg_ctx, depth + 1)
                && is_provably_pos_int(module, func, rhs, def_inst, use_bb, nonneg_ctx, depth + 1))
                || (is_provably_pos_int(module, func, lhs, def_inst, use_bb, nonneg_ctx, depth + 1)
                    && is_provably_nonneg_int(
                        module,
                        func,
                        rhs,
                        def_inst,
                        use_bb,
                        nonneg_ctx,
                        depth + 1,
                    ))
        }
        InstKind::Select {
            true_val,
            false_val,
            ..
        } => {
            is_provably_pos_int(
                module,
                func,
                true_val,
                def_inst,
                use_bb,
                nonneg_ctx,
                depth + 1,
            ) && is_provably_pos_int(
                module,
                func,
                false_val,
                def_inst,
                use_bb,
                nonneg_ctx,
                depth + 1,
            )
        }
        InstKind::Phi { incoming, .. } => incoming.iter().all(|(inc_op, inc_bb)| {
            is_null_or_undef(inc_op)
                || is_provably_pos_int(
                    module,
                    func,
                    inc_op,
                    def_inst,
                    inc_bb.0 as usize,
                    nonneg_ctx,
                    depth + 1,
                )
        }),
        _ => false,
    }
}

/// Sound backwards intraprocedural + interprocedural check proving that at
/// program point `(start_bb, start_ii)` in `ctx_idx`, the header field
/// `(field_off, field_ty)` in partition `pid` holds a value `>= 1` along every
/// execution path (under the co-inductive hypothesis `assumed_nonneg_fields`).
#[allow(clippy::too_many_arguments)]
fn field_provably_ge_one_at(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    order: &[FuncContext],
    ctx_to_idx: &HashMap<&FuncContext, usize>,
    val_part_by_ctx: &[HashMap<ValueId, u32>],
    ctx_alloca_parts: &[HashSet<u32>],
    shared_part_id: Option<u32>,
    ranges: &[HashMap<ValueId, SplitRange>],
    may_write_field: &[bool],
    pid: u32,
    field_off: u32,
    field_end: u32,
    field_ty: TypeId,
    assumed_nonneg_fields: &[(u32, TypeId)],
    ctx_idx: usize,
    start_bb: usize,
    start_ii: usize,
    call_stack: &mut Vec<usize>,
    debug: bool,
) -> bool {
    let ctx = &order[ctx_idx];
    let Some(fp) = all_provs.get(ctx) else {
        return false;
    };
    let func = module.func(ctx.func);
    let def_map = build_def_map(func);
    let cfg = FuncCfgInfo::build(func);
    let nctx = NonNegCtx {
        cfg: &cfg,
        ctx_idx,
        fp,
        ctx_to_idx,
        val_part_by_ctx,
        ctx_alloca_parts,
        shared_part_id,
        split_pid: pid,
        cur_ranges: &ranges[ctx_idx],
        assumed_nonneg_fields,
    };

    let mut found_stores: Vec<(usize, &Operand)> = Vec::new();
    let mut killed_in_start = false;
    for inst in func.blocks[start_bb].insts[..start_ii].iter().rev() {
        match inst_field_write_effect(
            module,
            fp,
            ctx_to_idx,
            &val_part_by_ctx[ctx_idx],
            &ranges[ctx_idx],
            may_write_field,
            pid,
            field_off,
            field_end,
            field_ty,
            &inst.kind,
        ) {
            FieldWriteEffect::NoWrite => {}
            FieldWriteEffect::Clobber => {
                if debug {
                    eprintln!(
                        "      ge_one clobber in {} start_bb={start_bb}: {:?}",
                        func.name, inst.kind
                    );
                }
                return false;
            }
            FieldWriteEffect::MustStore(sval) => {
                found_stores.push((start_bb, sval));
                killed_in_start = true;
                break;
            }
        }
    }

    let mut reaches_entry = false;
    if !killed_in_start {
        if start_bb == 0 {
            reaches_entry = true;
        } else {
            let mut worklist: Vec<usize> = Vec::new();
            let mut visited: HashSet<usize> = HashSet::new();
            for &p in &cfg.preds[start_bb] {
                if cfg.reachable[p] && visited.insert(p) {
                    worklist.push(p);
                }
            }
            while let Some(b) = worklist.pop() {
                if visited.len() > 512 {
                    if debug {
                        eprintln!("      ge_one visited cap in {} bb={b}", func.name);
                    }
                    return false;
                }
                let mut killed = false;
                for inst in func.blocks[b].insts.iter().rev() {
                    match inst_field_write_effect(
                        module,
                        fp,
                        ctx_to_idx,
                        &val_part_by_ctx[ctx_idx],
                        &ranges[ctx_idx],
                        may_write_field,
                        pid,
                        field_off,
                        field_end,
                        field_ty,
                        &inst.kind,
                    ) {
                        FieldWriteEffect::NoWrite => {}
                        FieldWriteEffect::Clobber => {
                            if debug {
                                eprintln!(
                                    "      ge_one clobber in {} bb={b}: {:?}",
                                    func.name, inst.kind
                                );
                            }
                            return false;
                        }
                        FieldWriteEffect::MustStore(sval) => {
                            found_stores.push((b, sval));
                            killed = true;
                            break;
                        }
                    }
                }
                if !killed {
                    if b == 0 {
                        reaches_entry = true;
                    } else {
                        for &p in &cfg.preds[b] {
                            if cfg.reachable[p] && visited.insert(p) {
                                worklist.push(p);
                            }
                        }
                    }
                }
            }
        }
    }

    for &(sbb, sval) in &found_stores {
        if !is_provably_pos_int(module, func, sval, &def_map, sbb, Some(&nctx), 0) {
            if debug {
                eprintln!(
                    "      ge_one store not >=1 in {} bb={sbb}: sval={sval:?}",
                    func.name
                );
            }
            return false;
        }
    }

    if !reaches_entry {
        return !found_stores.is_empty();
    }

    // Reached entry of `ctx_idx`: must NOT be the kernel root, and every
    // reachable callsite of `ctx_idx` must itself have `field >= 1`.
    if ctx_idx + 1 == order.len() || call_stack.len() >= 2 || call_stack.contains(&ctx_idx) {
        if debug {
            eprintln!(
                "      ge_one reached entry of {} (root={} depth={})",
                func.name,
                ctx_idx + 1 == order.len(),
                call_stack.len()
            );
        }
        return false;
    }

    call_stack.push(ctx_idx);
    let mut callsite_count = 0usize;
    let mut all_callsites_ok = true;
    'callers: for (caller_idx, caller_ctx) in order.iter().enumerate() {
        let Some(cfp) = all_provs.get(caller_ctx) else {
            all_callsites_ok = false;
            break;
        };
        let cfunc = module.func(caller_ctx.func);
        for (cbi, cbb) in cfunc.blocks.iter().enumerate() {
            for (cii, cinst) in cbb.insts.iter().enumerate() {
                if matches!(
                    cinst.kind,
                    InstKind::Call {
                        callee: Callee::Indirect(_),
                        ..
                    }
                ) {
                    all_callsites_ok = false;
                    break 'callers;
                }
                if let InstKind::Call {
                    callee: Callee::Direct(cid),
                    args,
                    ..
                } = &cinst.kind
                    && *cid == ctx.func
                {
                    let target = module.func(*cid);
                    let child_ctx = callee_context(module, target, args, Some(cfp));
                    if &child_ctx == ctx {
                        callsite_count += 1;
                        if !field_provably_ge_one_at(
                            module,
                            all_provs,
                            order,
                            ctx_to_idx,
                            val_part_by_ctx,
                            ctx_alloca_parts,
                            shared_part_id,
                            ranges,
                            may_write_field,
                            pid,
                            field_off,
                            field_end,
                            field_ty,
                            assumed_nonneg_fields,
                            caller_idx,
                            cbi,
                            cii,
                            call_stack,
                            debug,
                        ) {
                            all_callsites_ok = false;
                            break 'callers;
                        }
                    }
                }
            }
        }
    }
    call_stack.pop();
    all_callsites_ok && callsite_count > 0
}

/// Co-inductive soundness verifier for a candidate non-negative header field
/// `(field_off, field_ty)` in non-shared partition `pid`.
///
/// Returns `true` iff every memory-writing operation touching `pid` across all
/// reachable contexts either:
/// - is provably disjoint from `[field_off, field_off + field_sz)`, OR
/// - is an exact-type `Store` to `exact(field_off)` whose stored value is
///   provably `>= 0` (under `assumed_nonneg_fields`), OR
/// - is an exact-type decrement `field := load(field) - 1` (`nsw`) whose load
///   point is provably preceded along every path by a write `>= 1` to `field`
///   with no intervening clobber, OR
/// - is a zero-byte `llvm.memset` covering `[field_off, field_off + field_sz)`.
#[allow(clippy::too_many_arguments)]
fn verify_nonneg_field(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    order: &[FuncContext],
    ctx_to_idx: &HashMap<&FuncContext, usize>,
    val_part_by_ctx: &[HashMap<ValueId, u32>],
    ctx_alloca_parts: &[HashSet<u32>],
    shared_part_id: Option<u32>,
    ranges: &[HashMap<ValueId, SplitRange>],
    pid: u32,
    field_off: u32,
    field_ty: TypeId,
    assumed_nonneg_fields: &[(u32, TypeId)],
    debug: bool,
) -> bool {
    let field_sz = module.type_size_align(field_ty).0 as u32;
    let Some(field_end) = field_off.checked_add(field_sz) else {
        return false;
    };
    if field_sz == 0 {
        return false;
    }

    let is_disjoint_range = |r: SplitRange, access_sz: Option<u32>| -> bool {
        is_disjoint_from_field(r, access_sz, field_off, field_end)
    };
    let may_write_field = compute_may_write_field(
        module,
        all_provs,
        order,
        ctx_to_idx,
        val_part_by_ctx,
        ranges,
        pid,
        field_off,
        field_end,
        field_ty,
    );

    for (ctx_idx, ctx) in order.iter().enumerate() {
        if !val_part_by_ctx[ctx_idx].values().any(|&p| p == pid) {
            continue;
        }
        let Some(fp) = all_provs.get(ctx) else {
            return false;
        };
        let func = module.func(ctx.func);
        let def_map = build_def_map(func);
        let cfg = FuncCfgInfo::build(func);
        let nctx = NonNegCtx {
            cfg: &cfg,
            ctx_idx,
            fp,
            ctx_to_idx,
            val_part_by_ctx,
            ctx_alloca_parts,
            shared_part_id,
            split_pid: pid,
            cur_ranges: &ranges[ctx_idx],
            assumed_nonneg_fields,
        };

        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                match &inst.kind {
                    InstKind::Store { ty, ptr, val, .. } => {
                        let Some(pv) = ptr.as_value() else {
                            continue;
                        };
                        if val_part_by_ctx[ctx_idx].get(&pv) != Some(&pid) {
                            continue;
                        }
                        let r = ranges[ctx_idx].get(&pv).copied().unwrap_or(SplitRange::Bot);
                        let sz = module.type_size_align(*ty).0 as u32;
                        if is_disjoint_range(r, Some(sz)) {
                            continue;
                        }
                        if r.as_exact() == Some(field_off) && *ty == field_ty {
                            if is_provably_nonneg_int(
                                module,
                                func,
                                val,
                                &def_map,
                                bi,
                                Some(&nctx),
                                0,
                            ) {
                                continue;
                            }
                            // Check sound single-decrement pattern:
                            // `store (add nsw (load field), -1), field` or
                            // `store (sub nsw (load field), 1), field`
                            // where `field >= 1` is provably established at the load point.
                            let dec_load_pt = val.as_value().and_then(|vv| {
                                let &(vbi, vii) = def_map.get(&vv)?;
                                let base_op = match &func.blocks[vbi].insts[vii].kind {
                                    InstKind::BinOp {
                                        op: BinOp::Add,
                                        lhs,
                                        rhs,
                                        flags,
                                        ..
                                    } if (flags & 0x2) != 0 => {
                                        if const_gep_index_i64(module, rhs) == Some(-1) {
                                            Some(lhs)
                                        } else if const_gep_index_i64(module, lhs) == Some(-1) {
                                            Some(rhs)
                                        } else {
                                            None
                                        }
                                    }
                                    InstKind::BinOp {
                                        op: BinOp::Sub,
                                        lhs,
                                        rhs,
                                        flags,
                                        ..
                                    } if (flags & 0x2) != 0
                                        && const_gep_index_i64(module, rhs) == Some(1) =>
                                    {
                                        Some(lhs)
                                    }
                                    _ => None,
                                }?;
                                let lv = base_op.as_value()?;
                                let &(lbi, lii) = def_map.get(&lv)?;
                                if let InstKind::Load {
                                    ty: lty,
                                    ptr: lptr,
                                    volatile: false,
                                    ..
                                } = &func.blocks[lbi].insts[lii].kind
                                    && *lty == field_ty
                                    && let Some(lpv) = lptr.as_value()
                                    && val_part_by_ctx[ctx_idx].get(&lpv) == Some(&pid)
                                    && ranges[ctx_idx].get(&lpv).and_then(|lr| lr.as_exact())
                                        == Some(field_off)
                                {
                                    Some((lbi, lii))
                                } else {
                                    None
                                }
                            });
                            if let Some((lbi, lii)) = dec_load_pt {
                                let mut call_stack = Vec::new();
                                if field_provably_ge_one_at(
                                    module,
                                    all_provs,
                                    order,
                                    ctx_to_idx,
                                    val_part_by_ctx,
                                    ctx_alloca_parts,
                                    shared_part_id,
                                    ranges,
                                    &may_write_field,
                                    pid,
                                    field_off,
                                    field_end,
                                    field_ty,
                                    assumed_nonneg_fields,
                                    ctx_idx,
                                    lbi,
                                    lii,
                                    &mut call_stack,
                                    debug,
                                ) {
                                    continue;
                                }
                            }
                        }
                        if debug {
                            let val_def = val
                                .as_value()
                                .and_then(|v| def_map.get(&v).map(|&(dbi, dii)| &func.blocks[dbi].insts[dii].kind));
                            eprintln!(
                                "    nonneg_field_reject(off={field_off}) store in {} bb={bi}: ptr={pv:?} range={r:?} ty={ty:?} (want {field_ty:?}) val={val:?} def={val_def:?}",
                                func.name
                            );
                        }
                        return false;
                    }
                    InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                        if let Some(pv) = ptr.as_value()
                            && val_part_by_ctx[ctx_idx].get(&pv) == Some(&pid)
                        {
                            if debug {
                                eprintln!(
                                    "    nonneg_field_reject(off={field_off}) atomic in {}: ptr={pv:?}",
                                    func.name
                                );
                            }
                            return false;
                        }
                    }
                    InstKind::Call {
                        callee: Callee::Direct(cid),
                        ret_ty,
                        args,
                        ..
                    } => {
                        let target = module.func(*cid);
                        if !target.is_declaration {
                            continue;
                        }
                        let name = target.name.as_str();
                        if is_noop_intrinsic(name) {
                            continue;
                        }
                        if (name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove."))
                            && args.len() >= 3
                        {
                            if let Some(dv) = args[0].as_value()
                                && val_part_by_ctx[ctx_idx].get(&dv) == Some(&pid)
                            {
                                let len = args[2]
                                    .as_const()
                                    .and_then(Constant::as_u128)
                                    .and_then(|v| u32::try_from(v).ok());
                                let r =
                                    ranges[ctx_idx].get(&dv).copied().unwrap_or(SplitRange::Bot);
                                if !is_disjoint_range(r, len) {
                                    if debug {
                                        eprintln!(
                                            "    nonneg_field_reject(off={field_off}) memcpy in {}: dst={dv:?} range={r:?} len={len:?}",
                                            func.name
                                        );
                                    }
                                    return false;
                                }
                            }
                        } else if name.starts_with("llvm.memset.") && args.len() >= 3 {
                            if let Some(dv) = args[0].as_value()
                                && val_part_by_ctx[ctx_idx].get(&dv) == Some(&pid)
                            {
                                let len = args[2]
                                    .as_const()
                                    .and_then(Constant::as_u128)
                                    .and_then(|v| u32::try_from(v).ok());
                                let r =
                                    ranges[ctx_idx].get(&dv).copied().unwrap_or(SplitRange::Bot);
                                if is_disjoint_range(r, len) {
                                    continue;
                                }
                                // Zero-fill `memset` covering the full field sets it to `0 >= 0`.
                                let is_zero_fill =
                                    args[1].as_const().and_then(Constant::as_u128) == Some(0);
                                let covers_field = r.as_exact().is_some_and(|off| {
                                    len.is_some_and(|l| {
                                        off <= field_off
                                            && off.checked_add(l).is_some_and(|e| e >= field_end)
                                    })
                                });
                                if !(is_zero_fill && covers_field) {
                                    if debug {
                                        eprintln!(
                                            "    nonneg_field_reject(off={field_off}) memset in {}: dst={dv:?} range={r:?} len={len:?}",
                                            func.name
                                        );
                                    }
                                    return false;
                                }
                            }
                        } else if name.starts_with("_ZN5metal")
                            && name.contains("sincos")
                            && args.len() >= 2
                        {
                            if let Some(dv) = args[1].as_value()
                                && val_part_by_ctx[ctx_idx].get(&dv) == Some(&pid)
                            {
                                let sz = module.type_size_align(*ret_ty).0 as u32;
                                let r =
                                    ranges[ctx_idx].get(&dv).copied().unwrap_or(SplitRange::Bot);
                                if !is_disjoint_range(r, Some(sz)) {
                                    if debug {
                                        eprintln!(
                                            "    nonneg_field_reject(off={field_off}) sincos in {}: dst={dv:?} range={r:?}",
                                            func.name
                                        );
                                    }
                                    return false;
                                }
                            }
                        } else if name.contains("simd_ballot") && args.len() >= 2 {
                            if let Some(dv) = args[0].as_value()
                                && val_part_by_ctx[ctx_idx].get(&dv) == Some(&pid)
                            {
                                let r =
                                    ranges[ctx_idx].get(&dv).copied().unwrap_or(SplitRange::Bot);
                                if !is_disjoint_range(r, Some(8)) {
                                    if debug {
                                        eprintln!(
                                            "    nonneg_field_reject(off={field_off}) simd_ballot in {}: dst={dv:?} range={r:?}",
                                            func.name
                                        );
                                    }
                                    return false;
                                }
                            }
                        } else if name.contains("atomic_") && args.len() >= 2 {
                            if let Some(dv) = args[1].as_value()
                                && val_part_by_ctx[ctx_idx].get(&dv) == Some(&pid)
                            {
                                let r =
                                    ranges[ctx_idx].get(&dv).copied().unwrap_or(SplitRange::Bot);
                                if !is_disjoint_range(r, Some(4)) {
                                    if debug {
                                        eprintln!(
                                            "    nonneg_field_reject(off={field_off}) metal_atomic in {}: dst={dv:?} range={r:?}",
                                            func.name
                                        );
                                    }
                                    return false;
                                }
                            }
                        } else if args.iter().any(|a| {
                            a.as_value()
                                .is_some_and(|v| val_part_by_ctx[ctx_idx].get(&v) == Some(&pid))
                        }) {
                            // Any other declaration taking a pointer in `pid` (except
                            // read-only `texture2d` sample): conservatively reject.
                            if !(name.contains("texture2d") && name.contains("sample")) {
                                if debug {
                                    eprintln!(
                                        "    nonneg_field_reject(off={field_off}) decl {name} in {}",
                                        func.name
                                    );
                                }
                                return false;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

/// Verify that every memory operation touching partition `pid` is cleanly
/// provable as strictly `Head` (`off + sz <= split_byte`), strictly `Tail`
/// (`min >= split_byte`), a non-volatile `Load` on `HeadExactOrTail`, or a
/// constant-offset `memset` split cleanly at `split_byte`. Returns `false`
/// (aborting the split) on any ambiguous access.
#[allow(clippy::too_many_arguments)]
fn verify_split_partition(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    order: &[FuncContext],
    val_part_by_ctx: &[HashMap<ValueId, u32>],
    ranges: &[HashMap<ValueId, SplitRange>],
    pid: u32,
    split_byte: u32,
    tail_bytes: u32,
    stores_priv_ptr: bool,
    debug: bool,
) -> bool {
    let is_strictly_tail = |ctx_idx: usize, op: &Operand| -> bool {
        if is_null_or_undef(op) {
            return true;
        }
        let Some(v) = op.as_value() else {
            return false;
        };
        if val_part_by_ctx[ctx_idx].get(&v) != Some(&pid) {
            return false;
        }
        match ranges[ctx_idx].get(&v).copied().unwrap_or(SplitRange::Bot) {
            SplitRange::Bot => true,
            SplitRange::Range { min, .. } if min >= split_byte => true,
            _ => false,
        }
    };

    let check_access = |ctx_idx: usize,
                        op: &Operand,
                        size: Option<u32>,
                        allow_const_straddle: bool,
                        allow_head_or_tail_load: bool,
                        what: &str|
     -> bool {
        let Some(v) = op.as_value() else {
            return true;
        };
        if val_part_by_ctx[ctx_idx].get(&v) != Some(&pid) {
            return true;
        }
        let r = ranges[ctx_idx].get(&v).copied().unwrap_or(SplitRange::Bot);
        let ok = match r {
            SplitRange::Bot => true,
            SplitRange::Range { min, .. } if min >= split_byte => true,
            SplitRange::Range {
                max: Some(hi), ..
            } => match size {
                Some(sz) if hi.checked_add(sz).is_some_and(|end| end <= split_byte) => true,
                Some(_) if allow_const_straddle && r.as_exact().is_some() => true,
                _ => false,
            },
            SplitRange::HeadExactOrTail {
                head_exact,
                tail_min,
            } if allow_head_or_tail_load => match size {
                Some(sz)
                    if sz > 0
                        && head_exact.checked_add(sz).is_some_and(|end| end <= split_byte)
                        && tail_min >= split_byte
                        && sz <= tail_bytes =>
                {
                    true
                }
                _ => false,
            },
            _ => false,
        };
        if !ok && debug {
            let func = module.func(order[ctx_idx].func);
            eprintln!(
                "  scratch_part[p{pid}] split_reject {what} in {} val={:?} range={:?} size={:?} split_byte={split_byte}",
                func.name, v, r, size,
            );
            let def_map = build_def_map(func);
            let mut cur = Some(v);
            for step in 0..6 {
                let Some(cv) = cur else { break };
                if let Some(&(bi, ii)) = def_map.get(&cv) {
                    let inst = &func.blocks[bi].insts[ii];
                    eprintln!(
                        "    chain[{step}] {:?} (range={:?}): {:?}",
                        cv,
                        ranges[ctx_idx].get(&cv),
                        inst.kind
                    );
                    if let InstKind::Gep { indices, .. } = &inst.kind {
                        for idx_op in indices {
                            if let Some(iv) = idx_op.as_value() {
                                let mut icur = Some(iv);
                                for istep in 0..4 {
                                    let Some(icv) = icur else { break };
                                    if let Some(&(ibi, iii)) = def_map.get(&icv) {
                                        let iinst = &func.blocks[ibi].insts[iii];
                                        eprintln!("      idx[{istep}] {:?}: {:?}", icv, iinst.kind);
                                        icur = match &iinst.kind {
                                            InstKind::Cast { val, .. }
                                            | InstKind::Freeze { val, .. } => val.as_value(),
                                            InstKind::BinOp { lhs, .. } => lhs.as_value(),
                                            _ => None,
                                        };
                                    } else {
                                        eprintln!("      idx[{istep}] {:?}: param", icv);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    cur = match &inst.kind {
                        InstKind::Gep { ptr, .. } => ptr.as_value(),
                        InstKind::Cast { val, .. } | InstKind::Freeze { val, .. } => val.as_value(),
                        _ => None,
                    };
                } else {
                    eprintln!(
                        "    chain[{step}] {:?} (param, range={:?})",
                        cv,
                        ranges[ctx_idx].get(&cv)
                    );
                    break;
                }
            }
        }
        ok
    };

    for (ctx_idx, ctx) in order.iter().enumerate() {
        let func = module.func(ctx.func);
        let Some(fp) = all_provs.get(ctx) else {
            continue;
        };
        for bb in &func.blocks {
            for inst in &bb.insts {
                match &inst.kind {
                    InstKind::Load {
                        ty,
                        ptr,
                        volatile,
                        ..
                    } => {
                        if ptr_prov(module, ptr, fp).is_private() {
                            let sz = module.type_size_align(*ty).0 as u32;
                            if !check_access(ctx_idx, ptr, Some(sz), false, !*volatile, "load") {
                                return false;
                            }
                        }
                        if let Some(res) = inst.result
                            && val_part_by_ctx[ctx_idx].get(&res) == Some(&pid)
                            && !is_strictly_tail(ctx_idx, ptr)
                        {
                            if debug {
                                eprintln!(
                                    "  scratch_part[p{pid}] split_reject load_priv_ptr in {} ptr={:?}",
                                    func.name, ptr
                                );
                            }
                            return false;
                        }
                    }
                    InstKind::Store { ty, ptr, val, .. } => {
                        if ptr_prov(module, ptr, fp).is_private() {
                            let sz = module.type_size_align(*ty).0 as u32;
                            if !check_access(ctx_idx, ptr, Some(sz), false, false, "store") {
                                return false;
                            }
                        }
                        // Verify intra-tail invariant for stored private pointers:
                        // both the destination address and stored pointer value must
                        // lie strictly in `Tail`.
                        if val
                            .as_value()
                            .is_some_and(|v| val_part_by_ctx[ctx_idx].get(&v) == Some(&pid))
                            && (!is_strictly_tail(ctx_idx, ptr) || !is_strictly_tail(ctx_idx, val))
                        {
                            if debug {
                                eprintln!(
                                    "  scratch_part[p{pid}] split_reject store_priv_ptr in {} ptr={:?} val={:?}",
                                    func.name, ptr, val
                                );
                            }
                            return false;
                        }
                        if stores_priv_ptr
                            && !module.ty(*ty).is_pointer()
                            && type_contains_pointer(module, *ty, 0)
                            && ptr
                                .as_value()
                                .is_some_and(|v| val_part_by_ctx[ctx_idx].get(&v) == Some(&pid))
                        {
                            if debug {
                                eprintln!(
                                    "  scratch_part[p{pid}] split_reject agg_ptr_store in {}",
                                    func.name
                                );
                            }
                            return false;
                        }
                    }
                    InstKind::AtomicRmw { ptr, .. } | InstKind::CmpXchg { ptr, .. } => {
                        if let Some(v) = ptr.as_value()
                            && val_part_by_ctx[ctx_idx].get(&v) == Some(&pid)
                        {
                            if debug {
                                eprintln!(
                                    "  scratch_part[p{pid}] split_reject atomic in {}",
                                    func.name
                                );
                            }
                            return false;
                        }
                    }
                    InstKind::Call {
                        callee: Callee::Direct(cid),
                        ret_ty,
                        args,
                        ..
                    } => {
                        let target = module.func(*cid);
                        if !target.is_declaration {
                            continue;
                        }
                        let name = target.name.as_str();
                        if (name.starts_with("llvm.memcpy.") || name.starts_with("llvm.memmove."))
                            && args.len() >= 3
                        {
                            let len = args[2]
                                .as_const()
                                .and_then(Constant::as_u128)
                                .and_then(|v| u32::try_from(v).ok());
                            if !check_access(ctx_idx, &args[0], len, false, false, "memcpy_dst")
                                || !check_access(ctx_idx, &args[1], len, false, false, "memcpy_src")
                            {
                                return false;
                            }
                            if stores_priv_ptr {
                                let dst_in = args[0]
                                    .as_value()
                                    .is_some_and(|v| val_part_by_ctx[ctx_idx].get(&v) == Some(&pid));
                                let src_in = args[1]
                                    .as_value()
                                    .is_some_and(|v| val_part_by_ctx[ctx_idx].get(&v) == Some(&pid));
                                if dst_in && src_in {
                                    let dst_tail = is_strictly_tail(ctx_idx, &args[0]);
                                    let src_tail = is_strictly_tail(ctx_idx, &args[1]);
                                    if dst_tail != src_tail {
                                        if debug {
                                            eprintln!(
                                                "  scratch_part[p{pid}] split_reject cross_head_tail_memcpy in {}",
                                                func.name
                                            );
                                        }
                                        return false;
                                    }
                                }
                            }
                        } else if name.starts_with("llvm.memset.") && args.len() >= 3 {
                            let len = args[2]
                                .as_const()
                                .and_then(Constant::as_u128)
                                .and_then(|v| u32::try_from(v).ok());
                            if !check_access(ctx_idx, &args[0], len, true, false, "memset") {
                                return false;
                            }
                        } else if name.starts_with("_ZN5metal")
                            && name.contains("sincos")
                            && args.len() >= 2
                        {
                            let sz = module.type_size_align(*ret_ty).0 as u32;
                            if !check_access(ctx_idx, &args[1], Some(sz), false, false, "sincos") {
                                return false;
                            }
                        } else if name.contains("simd_ballot") && args.len() >= 2 {
                            if !check_access(ctx_idx, &args[0], Some(8), false, false, "simd_ballot")
                            {
                                return false;
                            }
                        } else if name.contains("texture2d")
                            && name.contains("sample")
                            && args.len() >= 2
                        {
                            if !check_access(
                                ctx_idx,
                                &args[0],
                                Some(4),
                                false,
                                false,
                                "tex_sample0",
                            ) || !check_access(
                                ctx_idx,
                                &args[1],
                                Some(4),
                                false,
                                false,
                                "tex_sample1",
                            ) {
                                return false;
                            }
                        } else if name.contains("atomic_") && args.len() >= 2 {
                            if !check_access(
                                ctx_idx,
                                &args[1],
                                Some(4),
                                false,
                                false,
                                "metal_atomic",
                            ) {
                                return false;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

/// Interprocedural fixed-point for exact constant byte addresses (`ConstAddr`)
/// and proven 4-byte alignment (`Align4`) across all `PrivateScratch` pointers.
fn compute_const_addr_and_align4(
    module: &PsbModule,
    all_provs: &BTreeMap<FuncContext, FuncProvenance>,
    order: &[FuncContext],
    ctx_to_idx: &HashMap<&FuncContext, usize>,
    alloca_placements: &[HashMap<ValueId, AllocaPlacement>],
    val_part_by_ctx: &[HashMap<ValueId, u32>],
) -> (Vec<HashMap<ValueId, ConstAddr>>, Vec<HashMap<ValueId, Align4>>) {
    let def_maps: Vec<HashMap<ValueId, (usize, usize)>> = order
        .iter()
        .map(|ctx| build_def_map(module.func(ctx.func)))
        .collect();

    let mut consts: Vec<HashMap<ValueId, ConstAddr>> = vec![HashMap::new(); order.len()];
    let mut aligns: Vec<HashMap<ValueId, Align4>> = vec![HashMap::new(); order.len()];

    for (ctx_idx, placements) in alloca_placements.iter().enumerate() {
        for (&v, p) in placements {
            consts[ctx_idx].insert(v, ConstAddr::Const(p.base_byte));
            aligns[ctx_idx].insert(
                v,
                if p.base_byte.is_multiple_of(4) {
                    Align4::Aligned
                } else {
                    Align4::Unaligned
                },
            );
        }
    }

    let get_c = |ctx_idx: usize, op: &Operand, map: &[HashMap<ValueId, ConstAddr>]| -> ConstAddr {
        if is_null_or_undef(op) {
            return ConstAddr::Bot;
        }
        let Some(v) = op.as_value() else {
            return ConstAddr::Top;
        };
        map[ctx_idx].get(&v).copied().unwrap_or(ConstAddr::Bot)
    };
    let get_a = |ctx_idx: usize, op: &Operand, map: &[HashMap<ValueId, Align4>]| -> Align4 {
        if is_null_or_undef(op) {
            return Align4::Bot;
        }
        let Some(v) = op.as_value() else {
            return Align4::Unaligned;
        };
        map[ctx_idx].get(&v).copied().unwrap_or(Align4::Bot)
    };

    let mut changed = true;
    while changed {
        changed = false;
        for (ctx_idx, ctx) in order.iter().enumerate() {
            let func = module.func(ctx.func);
            let Some(fp) = all_provs.get(ctx) else {
                continue;
            };
            let def_inst = &def_maps[ctx_idx];

            for (bi, bb) in func.blocks.iter().enumerate() {
                for inst in &bb.insts {
                    let res_priv = inst
                        .result
                        .filter(|r| val_part_by_ctx[ctx_idx].contains_key(r));

                    match &inst.kind {
                        InstKind::Alloca { .. } => {}
                        InstKind::Gep {
                            elem_ty,
                            ptr,
                            indices,
                            inbounds,
                        } => {
                            if let Some(res) = res_priv {
                                let bc = get_c(ctx_idx, ptr, &consts);
                                let ba = get_a(ctx_idx, ptr, &aligns);
                                let (nc, na) = match analyze_gep_offsets(
                                    module, func, *elem_ty, indices, *inbounds, def_inst, bi, None,
                                ) {
                                    Some(info) => {
                                        let nc = if info.has_dyn {
                                            ConstAddr::Top
                                        } else {
                                            match bc {
                                                ConstAddr::Bot => ConstAddr::Bot,
                                                ConstAddr::Top => ConstAddr::Top,
                                                ConstAddr::Const(b) => {
                                                    let sum = i64::from(b)
                                                        .checked_add(info.const_delta);
                                                    match sum.and_then(|s| u32::try_from(s).ok()) {
                                                        Some(v) => ConstAddr::Const(v),
                                                        None => ConstAddr::Top,
                                                    }
                                                }
                                            }
                                        };
                                        let na = match ba {
                                            Align4::Bot => Align4::Bot,
                                            Align4::Unaligned => Align4::Unaligned,
                                            Align4::Aligned => {
                                                if info.const_delta.rem_euclid(4) == 0
                                                    && info.all_dyn_aligned4
                                                {
                                                    Align4::Aligned
                                                } else {
                                                    Align4::Unaligned
                                                }
                                            }
                                        };
                                        (nc, na)
                                    }
                                    None => (ConstAddr::Top, Align4::Unaligned),
                                };
                                let cur_c =
                                    consts[ctx_idx].get(&res).copied().unwrap_or(ConstAddr::Bot);
                                let jc = cur_c.join(nc);
                                if jc != cur_c {
                                    consts[ctx_idx].insert(res, jc);
                                    changed = true;
                                }
                                let cur_a =
                                    aligns[ctx_idx].get(&res).copied().unwrap_or(Align4::Bot);
                                let ja = cur_a.join(na);
                                if ja != cur_a {
                                    aligns[ctx_idx].insert(res, ja);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Cast {
                            op: CastOp::BitCast | CastOp::AddrSpaceCast,
                            val,
                            ..
                        }
                        | InstKind::Freeze { val, .. } => {
                            if let Some(res) = res_priv {
                                let nc = get_c(ctx_idx, val, &consts);
                                let cur_c =
                                    consts[ctx_idx].get(&res).copied().unwrap_or(ConstAddr::Bot);
                                let jc = cur_c.join(nc);
                                if jc != cur_c {
                                    consts[ctx_idx].insert(res, jc);
                                    changed = true;
                                }
                                let na = get_a(ctx_idx, val, &aligns);
                                let cur_a =
                                    aligns[ctx_idx].get(&res).copied().unwrap_or(Align4::Bot);
                                let ja = cur_a.join(na);
                                if ja != cur_a {
                                    aligns[ctx_idx].insert(res, ja);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Phi { incoming, .. } => {
                            if let Some(res) = res_priv {
                                let mut ac =
                                    consts[ctx_idx].get(&res).copied().unwrap_or(ConstAddr::Bot);
                                let mut aa =
                                    aligns[ctx_idx].get(&res).copied().unwrap_or(Align4::Bot);
                                let (oc, oa) = (ac, aa);
                                for (op, _) in incoming {
                                    ac = ac.join(get_c(ctx_idx, op, &consts));
                                    aa = aa.join(get_a(ctx_idx, op, &aligns));
                                }
                                if ac != oc {
                                    consts[ctx_idx].insert(res, ac);
                                    changed = true;
                                }
                                if aa != oa {
                                    aligns[ctx_idx].insert(res, aa);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Select {
                            true_val,
                            false_val,
                            ..
                        } => {
                            if let Some(res) = res_priv {
                                let cur_c =
                                    consts[ctx_idx].get(&res).copied().unwrap_or(ConstAddr::Bot);
                                let jc = cur_c
                                    .join(get_c(ctx_idx, true_val, &consts))
                                    .join(get_c(ctx_idx, false_val, &consts));
                                if jc != cur_c {
                                    consts[ctx_idx].insert(res, jc);
                                    changed = true;
                                }
                                let cur_a =
                                    aligns[ctx_idx].get(&res).copied().unwrap_or(Align4::Bot);
                                let ja = cur_a
                                    .join(get_a(ctx_idx, true_val, &aligns))
                                    .join(get_a(ctx_idx, false_val, &aligns));
                                if ja != cur_a {
                                    aligns[ctx_idx].insert(res, ja);
                                    changed = true;
                                }
                            }
                        }
                        InstKind::Call {
                            callee: Callee::Direct(cid),
                            args,
                            ..
                        } => {
                            let target = module.func(*cid);
                            if !target.is_declaration {
                                let child_ctx = callee_context(module, target, args, Some(fp));
                                if let Some(&child_idx) = ctx_to_idx.get(&child_ctx) {
                                    for (pi, arg) in args.iter().enumerate() {
                                        if let Some(param) = target.params.get(pi)
                                            && val_part_by_ctx[child_idx]
                                                .contains_key(&param.value)
                                        {
                                            let ac = get_c(ctx_idx, arg, &consts);
                                            let cur_c = consts[child_idx]
                                                .get(&param.value)
                                                .copied()
                                                .unwrap_or(ConstAddr::Bot);
                                            let jc = cur_c.join(ac);
                                            if jc != cur_c {
                                                consts[child_idx].insert(param.value, jc);
                                                changed = true;
                                            }
                                            let aa = get_a(ctx_idx, arg, &aligns);
                                            let cur_a = aligns[child_idx]
                                                .get(&param.value)
                                                .copied()
                                                .unwrap_or(Align4::Bot);
                                            let ja = cur_a.join(aa);
                                            if ja != cur_a {
                                                aligns[child_idx].insert(param.value, ja);
                                                changed = true;
                                            }
                                        }
                                    }
                                    if let Some(res) = res_priv {
                                        let mut ac = consts[ctx_idx]
                                            .get(&res)
                                            .copied()
                                            .unwrap_or(ConstAddr::Bot);
                                        let mut aa = aligns[ctx_idx]
                                            .get(&res)
                                            .copied()
                                            .unwrap_or(Align4::Bot);
                                        let (oc, oa) = (ac, aa);
                                        for cbb in &target.blocks {
                                            if let Terminator::Ret(Some(rop)) = &cbb.term {
                                                ac = ac.join(get_c(child_idx, rop, &consts));
                                                aa = aa.join(get_a(child_idx, rop, &aligns));
                                            }
                                        }
                                        if ac != oc {
                                            consts[ctx_idx].insert(res, ac);
                                            changed = true;
                                        }
                                        if aa != oa {
                                            aligns[ctx_idx].insert(res, aa);
                                            changed = true;
                                        }
                                    }
                                } else if let Some(res) = res_priv {
                                    if consts[ctx_idx].insert(res, ConstAddr::Top)
                                        != Some(ConstAddr::Top)
                                    {
                                        changed = true;
                                    }
                                    if aligns[ctx_idx].insert(res, Align4::Unaligned)
                                        != Some(Align4::Unaligned)
                                    {
                                        changed = true;
                                    }
                                }
                            } else if let Some(res) = res_priv {
                                if consts[ctx_idx].insert(res, ConstAddr::Top)
                                    != Some(ConstAddr::Top)
                                {
                                    changed = true;
                                }
                                if aligns[ctx_idx].insert(res, Align4::Unaligned)
                                    != Some(Align4::Unaligned)
                                {
                                    changed = true;
                                }
                            }
                        }
                        _ => {
                            if let Some(res) = res_priv {
                                if consts[ctx_idx].insert(res, ConstAddr::Top)
                                    != Some(ConstAddr::Top)
                                {
                                    changed = true;
                                }
                                if aligns[ctx_idx].insert(res, Align4::Unaligned)
                                    != Some(Align4::Unaligned)
                                {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (consts, aligns)
}
