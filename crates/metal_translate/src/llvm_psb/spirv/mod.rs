//! Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V emitter for decoded,
//! provenance-verified, call-site-merged LLVM 22 IR (`llvm_psb`).

pub(in crate::llvm_psb) mod memory;
mod ops;
mod readonly;
mod scratch;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand as SpvOp};
use rspirv::spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, Dim, ExecutionMode, ExecutionModel,
    FunctionControl, ImageFormat, LoopControl, MemoryModel, Op, SelectionControl, StorageClass,
};

use super::cache as psb_cache;
use super::decode::decode_bitcode;
use super::ir::{
    BasicBlock, BinOp, BlockId, Callee, CastOp, Constant, FuncId, GlobalId, ICmpPred, Inst,
    InstKind, LlvmType, Operand, PsbFunction, PsbModule, Terminator, TypeId, ValueId,
    compute_idom, compute_reachable, dominates, verify_function,
};
use super::merge_calls::{MergeConfig, extract_kernel_module, merge_call_sites};
use super::provenance::{
    AllocaClass, FuncContext, FuncProvenance, Provenance, analyze_module,
    unsink_mixed_pointer_loads,
};
use super::specialize::{specialize_psb_module, validate_psb_constants};
use super::structurize::{StructuredMerge, structurize_function};
use readonly::ReadOnlyPlan;
use scratch::{ContextScratchInfo, PartitionLayout, ScratchPlan};
use crate::sha256;
use crate::{
    Diagnostic, FunctionConstantInfo, FunctionConstantValues, PSB_BINDLESS_SET, Phase,
    TranslateError, WORKGROUP_MEM_SPEC_ID, WORKGROUP_SIZE_SPEC_IDS, clang_msl,
};

/// Translated Vulkan 1.3 `PhysicalStorageBuffer64` compute shader artifact for
/// a single Metal kernel.
#[derive(Clone, Debug)]
pub struct PsbKernelArtifact {
    pub name: String,
    pub words: Vec<u32>,
    pub uses_workgroup_mem: bool,
    pub uses_bindless_textures: bool,
    pub uses_atomic_float_add: bool,
    pub uses_subgroups: bool,
    pub uses_ray_query: bool,
    pub scratch_bytes: u32,
    pub const_bytes: u32,
}

/// Compiled and provenance-prepared MSL library supporting lazy per-kernel PSB
/// SPIR-V translation.
#[derive(Clone, Debug)]
pub struct PsbCompiledLibrary {
    module: PsbModule,
    bc_digest: [u8; 32],
    intersection_functions: Vec<String>,
}

impl PsbCompiledLibrary {
    /// Compile MSL source with Clang SPIR-64, decode LLVM 22 bitcode, and
    /// unsink mixed-provenance pointer loads. Individual kernels are translated
    /// lazily via [`Self::translate_kernel`] or [`Self::translate_kernel_cached`].
    pub fn compile(source: &str, macros: &[(String, String)]) -> Result<Self, TranslateError> {
        let intersection_functions =
            clang_msl::preprocess::extract_intersection_function_names(source);
        let bc = clang_msl::compile_msl_to_bc(source, macros)?;
        let bc_digest = sha256::digest(&bc);
        let mut module = decode_bitcode(&bc)?;
        unsink_mixed_pointer_loads(&mut module)?;
        Ok(Self {
            module,
            bc_digest,
            intersection_functions,
        })
    }

    /// SHA-256 digest of the compiled LLVM bitcode backing this library.
    pub fn bc_digest(&self) -> &[u8; 32] {
        &self.bc_digest
    }

    /// Names of all compute kernels in this library.
    pub fn kernel_names(&self) -> Vec<String> {
        self.module.kernels().map(|f| f.name.clone()).collect()
    }

    /// Names of all `[[intersection(...)]]` functions declared in the MSL
    /// source of this library.
    pub fn intersection_function_names(&self) -> &[String] {
        &self.intersection_functions
    }

    pub fn is_intersection_function(&self, name: &str) -> bool {
        self.intersection_functions.iter().any(|n| n == name)
    }

    pub fn has_kernel(&self, name: &str) -> bool {
        self.module
            .find_function(name)
            .is_some_and(|fid| self.module.func(fid).is_kernel)
    }

    pub fn module(&self) -> &PsbModule {
        &self.module
    }

    /// All `[[function_constant(N)]]` globals declared in this library.
    pub fn function_constants(&self) -> Vec<FunctionConstantInfo> {
        self.module
            .function_constants
            .iter()
            .map(|fc| FunctionConstantInfo {
                index: fc.index,
                name: fc.name.clone(),
                encoding: fc.encoding.clone(),
            })
            .collect()
    }

    /// Function constants referenced by `kernel_name` (transitively across its
    /// reachable call graph).
    pub fn function_constants_for(&self, kernel_name: &str) -> Vec<FunctionConstantInfo> {
        if self.module.function_constants.is_empty() {
            return Vec::new();
        }
        let Some(kid) = self.module.find_function(kernel_name) else {
            return Vec::new();
        };
        let mut visited = HashSet::new();
        let mut stack = vec![kid];
        visited.insert(kid);
        let mut referenced_globals = BTreeSet::new();
        while let Some(fid) = stack.pop() {
            let f = self.module.func(fid);
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let InstKind::Call {
                        callee: Callee::Direct(cid),
                        ..
                    } = &inst.kind
                        && visited.insert(*cid)
                    {
                        stack.push(*cid);
                    }
                    inst.kind.visit_operands(|op| {
                        if let Operand::Const(c) = op {
                            collect_const_globals(c, &mut referenced_globals);
                        }
                    });
                }
                bb.term.visit_operands(|op| {
                    if let Operand::Const(c) = op {
                        collect_const_globals(c, &mut referenced_globals);
                    }
                });
            }
        }
        self.module
            .function_constants
            .iter()
            .filter(|fc| referenced_globals.contains(&fc.global))
            .map(|fc| FunctionConstantInfo {
                index: fc.index,
                name: fc.name.clone(),
                encoding: fc.encoding.clone(),
            })
            .collect()
    }

    /// Validate that `constants` contains compatible `MTLDataType` values for
    /// this library's declared function constants without emitting SPIR-V.
    pub fn validate_constants(
        &self,
        constants: &FunctionConstantValues,
    ) -> Result<(), TranslateError> {
        validate_psb_constants(&self.module, constants)
    }

    /// Translate one kernel to Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V
    /// with default (empty) function constants.
    pub fn translate_kernel(&self, kernel_name: &str) -> Result<PsbKernelArtifact, TranslateError> {
        translate_llvm_psb_kernel(&self.module, kernel_name)
    }

    /// Translate one kernel specialized with `constants` (bypassing disk cache).
    pub fn translate_kernel_with_constants(
        &self,
        kernel_name: &str,
        constants: &FunctionConstantValues,
    ) -> Result<PsbKernelArtifact, TranslateError> {
        translate_llvm_psb_kernel_with_constants(&self.module, kernel_name, constants)
    }

    /// Translate one kernel specialized with `constants`, using the on-disk
    /// PSB SPIR-V cache when enabled.
    pub fn translate_kernel_cached(
        &self,
        kernel_name: &str,
        constants: &FunctionConstantValues,
    ) -> Result<PsbKernelArtifact, TranslateError> {
        psb_cache::get_or_emit(&self.bc_digest, kernel_name, constants, || {
            translate_llvm_psb_kernel_with_constants(&self.module, kernel_name, constants)
        })
    }
}

/// Compile an MSL library into a [`PsbCompiledLibrary`] for lazy per-kernel
/// `PhysicalStorageBuffer64` SPIR-V translation.
pub fn compile_msl_psb_library(
    source: &str,
    macros: &[(String, String)],
) -> Result<PsbCompiledLibrary, TranslateError> {
    PsbCompiledLibrary::compile(source, macros)
}

/// Extract, call-site-merge, provenance-verify, structurize, and emit Vulkan
/// 1.3 `PhysicalStorageBuffer64` SPIR-V for a single kernel in `module`.
pub fn translate_llvm_psb_kernel(
    module: &PsbModule,
    kernel_name: &str,
) -> Result<PsbKernelArtifact, TranslateError> {
    translate_llvm_psb_kernel_with_constants(module, kernel_name, &FunctionConstantValues::new())
}

/// Extract, specialize function constants (folding constants and pruning dead
/// branches), unsink mixed pointers, call-site-merge, structurize, and emit
/// Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V for a single kernel in `module`.
pub fn translate_llvm_psb_kernel_with_constants(
    module: &PsbModule,
    kernel_name: &str,
    constants: &FunctionConstantValues,
) -> Result<PsbKernelArtifact, TranslateError> {
    let kernel_id = module.find_function(kernel_name).ok_or_else(|| {
        emit_err(format!(
            "kernel `{kernel_name}` not found in LLVM PSB module"
        ))
    })?;
    let (mut sub, sub_kernel) = extract_kernel_module(module, kernel_id);
    specialize_psb_module(&mut sub, constants)?;
    // Ensure mixed pointer loads are unsunk even if the caller passed a freshly
    // decoded module directly without running `unsink_mixed_pointer_loads`.
    unsink_mixed_pointer_loads(&mut sub)?;
    let merge_rep = merge_call_sites(&mut sub, sub_kernel, &MergeConfig::default())?;
    if std::env::var_os("ROSEMARY_DEBUG_STRUCTURIZE").is_some() {
        eprintln!(
            "merge_calls {}: before={} ({}L) -> after={} ({}L) (uniq={}, merged={:?}, inlined_wrappers={})",
            merge_rep.kernel_name,
            merge_rep.before_inlined_insts,
            merge_rep.before_inlined_loops,
            merge_rep.after_inlined_insts,
            merge_rep.after_inlined_loops,
            merge_rep.unique_insts,
            merge_rep.merged_callees,
            merge_rep.inlined_wrappers,
        );
    }
    emit_kernel_spirv(&mut sub, sub_kernel)
}

/// Emit Vulkan 1.3 `PhysicalStorageBuffer64` SPIR-V for `kernel_id` inside an
/// already-extracted, call-site-merged [`PsbModule`].
pub fn emit_kernel_spirv(
    module: &mut PsbModule,
    kernel_id: FuncId,
) -> Result<PsbKernelArtifact, TranslateError> {
    let i32_ty = module.get_or_intern_type(LlvmType::Integer(32));
    let i1_ty = module.get_or_intern_type(LlvmType::Integer(1));

    // Structurize every defined function reachable from `kernel_id` BEFORE
    // running provenance analysis, so any cloned instructions or inserted Phi
    // values created during structurization receive exact provenance (skipping
    // dead wrapper functions that `merge_calls` already inlined away).
    let mut reachable_fns: Vec<FuncId> = Vec::new();
    let mut seen_fns: HashSet<FuncId> = HashSet::new();
    let mut fn_stack: Vec<FuncId> = vec![kernel_id];
    while let Some(fid) = fn_stack.pop() {
        if !seen_fns.insert(fid) {
            continue;
        }
        let f = module.func(fid);
        if f.is_declaration {
            continue;
        }
        reachable_fns.push(fid);
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let InstKind::Call {
                    callee: Callee::Direct(cid),
                    ..
                } = &inst.kind
                    && !module.func(*cid).is_declaration
                {
                    fn_stack.push(*cid);
                }
            }
        }
    }
    let mut structurized_cfgs: HashMap<FuncId, super::structurize::StructurizedCfg> =
        HashMap::with_capacity(reachable_fns.len());
    for fid in reachable_fns {
        let mut cloned = module.func(fid).clone();
        canonicalize_rq_proceed_loops(module, &mut cloned, i1_ty)?;
        let cfg = structurize_function(module, &mut cloned, i32_ty, i1_ty)?;
        module.functions[fid.0 as usize] = cloned;
        structurized_cfgs.insert(fid, cfg);
    }

    let prov = analyze_module(module);
    if !prov.is_conflict_free() {
        let first = prov
            .conflicts
            .iter()
            .find(|c| c.lhs != Provenance::Conflict && c.rhs != Provenance::Conflict)
            .unwrap_or(&prov.conflicts[0]);
        return Err(emit_err(format!(
            "provenance conflict in {} ({:?}: {:?} vs {:?}: {})",
            first.func_name, first.value, first.lhs, first.rhs, first.reason
        )));
    }

    let kernel_fn = module.func(kernel_id);
    let kernel_name = kernel_fn.name.clone();
    let kernel_ctx = FuncContext {
        func: kernel_id,
        param_provs: kernel_fn
            .params
            .iter()
            .map(|p| match module.ty(p.ty) {
                LlvmType::Pointer { addrspace: 3 } => Provenance::Workgroup,
                LlvmType::Pointer { .. } => Provenance::Psb,
                _ => Provenance::Unknown,
            })
            .collect(),
    };

    // Discover all reachable FuncContexts in topological order (callees before callers)
    // and collect kernel-wide feature usage, constant globals, and scratch frames.
    let plan = KernelPlan::build(module, &prov.contexts, &kernel_ctx)?;

    let mut emitter = PsbEmitter::new(module, &plan, &prov.contexts);
    emitter.declare_module_header(&kernel_name)?;

    // Pre-allocate SPIR-V function IDs for every specialized FuncContext.
    for ctx in &plan.contexts {
        let spv_id = emitter.builder.id();
        emitter.func_ids.insert(ctx.clone(), spv_id);
    }

    // Emit every reachable specialized function (callees first, then kernel).
    for ctx in &plan.contexts {
        let func = module.func(ctx.func);
        let cfg = &structurized_cfgs[&ctx.func];
        emitter.emit_function(ctx, func, cfg)?;
    }

    // Emit the GLCompute entry-point wrapper function (push constants +
    // exact `dispatchThreads` bounds guard + call to kernel function).
    let entry_id = emitter.emit_entry_wrapper(&kernel_ctx, module.func(kernel_id))?;

    // Finalize EntryPoint and ExecutionModeId.
    let interface = emitter.interface.clone();
    emitter.builder.entry_point(
        ExecutionModel::GLCompute,
        entry_id,
        &kernel_name,
        interface,
    );
    emitter.builder.execution_mode_id(
        entry_id,
        ExecutionMode::LocalSizeId,
        emitter.local_size_spec_ids,
    );

    let words = emitter.builder.module().assemble();
    Ok(PsbKernelArtifact {
        name: kernel_name,
        words,
        uses_workgroup_mem: plan.uses_workgroup_mem,
        uses_bindless_textures: plan.uses_bindless_textures,
        uses_atomic_float_add: emitter.uses_atomic_float_add,
        uses_subgroups: emitter.uses_subgroups,
        uses_ray_query: plan.uses_ray_query,
        scratch_bytes: plan.scratch.total_scratch_bytes,
        const_bytes: plan.total_const_bytes,
    })
}

struct RqProceedBranch {
    call_idx: usize,
    cmp_idx: Option<usize>,
    callee_fid: FuncId,
    fn_ty: TypeId,
    ret_ty: TypeId,
    rq_arg: Operand,
    on_true: usize,
    on_false: usize,
}

fn is_pure_non_mem_inst(inst: &Inst) -> bool {
    match &inst.kind {
        InstKind::Gep { .. }
        | InstKind::UnOp { .. }
        | InstKind::Cast { .. }
        | InstKind::ICmp { .. }
        | InstKind::FCmp { .. }
        | InstKind::Select { .. }
        | InstKind::ExtractElement { .. }
        | InstKind::InsertElement { .. }
        | InstKind::ShuffleVector { .. }
        | InstKind::ExtractValue { .. }
        | InstKind::InsertValue { .. }
        | InstKind::Freeze { .. } => true,
        InstKind::BinOp { op, .. } => !matches!(
            op,
            BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem
        ),
        InstKind::Alloca { .. }
        | InstKind::Load { .. }
        | InstKind::Store { .. }
        | InstKind::Phi { .. }
        | InstKind::Fence { .. }
        | InstKind::AtomicRmw { .. }
        | InstKind::CmpXchg { .. }
        | InstKind::Call { .. } => false,
    }
}

fn match_rq_proceed_branch(
    module: &PsbModule,
    func: &PsbFunction,
    bb_idx: usize,
    use_counts: &[u32],
) -> Option<RqProceedBranch> {
    let bb = &func.blocks[bb_idx];
    let Terminator::CondBr {
        cond: Operand::Value(cond_v),
        true_bb,
        false_bb,
    } = bb.term
    else {
        return None;
    };
    if true_bb == false_bb || *use_counts.get(cond_v.0 as usize)? != 1 {
        return None;
    }

    let cond_idx = bb.insts.iter().position(|inst| inst.result == Some(cond_v))?;
    let (call_idx, cmp_idx, invert) = match &bb.insts[cond_idx].kind {
        InstKind::Call { .. } => (cond_idx, None, false),
        InstKind::ICmp {
            pred: pred @ (ICmpPred::Ne | ICmpPred::Eq),
            lhs,
            rhs,
            ..
        } => {
            let call_v = if rhs.as_const().and_then(Constant::as_u128) == Some(0) {
                lhs.as_value()?
            } else if lhs.as_const().and_then(Constant::as_u128) == Some(0) {
                rhs.as_value()?
            } else {
                return None;
            };
            if *use_counts.get(call_v.0 as usize)? != 1 {
                return None;
            }
            let cidx = bb.insts[..cond_idx]
                .iter()
                .position(|inst| inst.result == Some(call_v))?;
            (cidx, Some(cond_idx), *pred == ICmpPred::Eq)
        }
        InstKind::Cast {
            op: CastOp::Trunc,
            val,
            ..
        } => {
            let call_v = val.as_value()?;
            if *use_counts.get(call_v.0 as usize)? != 1 {
                return None;
            }
            let cidx = bb.insts[..cond_idx]
                .iter()
                .position(|inst| inst.result == Some(call_v))?;
            (cidx, Some(cond_idx), false)
        }
        _ => return None,
    };

    let InstKind::Call {
        callee: Callee::Direct(callee_fid),
        fn_ty,
        ret_ty,
        args,
        ..
    } = &bb.insts[call_idx].kind
    else {
        return None;
    };
    if module.func(*callee_fid).name != "__rosemary_rq_proceed" || args.len() != 1 {
        return None;
    }

    // Any instruction scheduled after `__rosemary_rq_proceed` in this block must
    // be pure and non-memory so moving the proceed call into the canonical loop
    // header cannot reorder side effects or RayQuery state reads.
    for (idx, inst) in bb.insts.iter().enumerate().skip(call_idx + 1) {
        if cmp_idx == Some(idx) {
            continue;
        }
        if !is_pure_non_mem_inst(inst) {
            return None;
        }
    }

    let (on_true, on_false) = if invert {
        (false_bb.0 as usize, true_bb.0 as usize)
    } else {
        (true_bb.0 as usize, false_bb.0 as usize)
    };
    Some(RqProceedBranch {
        call_idx,
        cmp_idx,
        callee_fid: *callee_fid,
        fn_ty: *fn_ty,
        ret_ty: *ret_ty,
        rq_arg: args[0].clone(),
        on_true,
        on_false,
    })
}

/// Un-rotate Clang `-O2`'s loop-rotated ray-query traversal pattern:
///
///   `if (__rosemary_rq_proceed(rq)) { [pure prehdr] do { body } while (__rosemary_rq_proceed(rq)); }`
///
/// back into a canonical single-proceed `while (__rosemary_rq_proceed(rq))` loop
/// with an empty continue latch so Mesa's AGX `gen1_rq_proceed_loop_after_init`
/// matches directly without duplicating `continue_ray_gen1` or inflating GPRs.
fn canonicalize_rq_proceed_loops(
    module: &PsbModule,
    func: &mut PsbFunction,
    i1_ty: TypeId,
) -> Result<bool, TranslateError> {
    let has_rq_proceed = func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                &inst.kind,
                InstKind::Call { callee: Callee::Direct(fid), .. }
                    if module.func(*fid).name == "__rosemary_rq_proceed"
            )
        })
    });
    if !has_rq_proceed {
        return Ok(false);
    }

    let mut changed = false;
    for _iter in 0..64 {
        let n = func.blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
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

        let mut use_counts: Vec<u32> = vec![0; func.values.len()];
        let mut def_block: Vec<Option<usize>> = vec![None; func.values.len()];
        for p in &func.params {
            def_block[p.value.0 as usize] = Some(0);
        }
        for (b, bb) in func.blocks.iter().enumerate() {
            if !reachable[b] {
                continue;
            }
            for inst in &bb.insts {
                if let Some(res) = inst.result {
                    def_block[res.0 as usize] = Some(b);
                }
                inst.kind.visit_operands(|op| {
                    if let Some(v) = op.as_value() {
                        use_counts[v.0 as usize] = use_counts[v.0 as usize].saturating_add(1);
                    }
                });
            }
            bb.term.visit_operands(|op| {
                if let Some(v) = op.as_value() {
                    use_counts[v.0 as usize] = use_counts[v.0 as usize].saturating_add(1);
                }
            });
        }

        let mut did_one = false;
        for pre in 0..n {
            if !reachable[pre] {
                continue;
            }
            let Some(pre_br) = match_rq_proceed_branch(module, func, pre, &use_counts) else {
                continue;
            };
            let enter = pre_br.on_true;
            let exit = pre_br.on_false;
            if enter == exit || enter == pre || exit == pre {
                continue;
            }

            // Detect an optional pure loop preheader between `pre` and `hdr`.
            let (prehdr, enter_pred, hdr) = if preds[enter].len() == 1
                && preds[enter][0] == pre
                && let Terminator::Br(target) = func.blocks[enter].term
                && {
                    let t = target.0 as usize;
                    t != enter
                        && t != pre
                        && t != exit
                        && preds[t].len() == 2
                        && preds[t].contains(&enter)
                        && func.blocks[enter]
                            .insts
                            .iter()
                            .all(is_pure_non_mem_inst)
                } {
                let Terminator::Br(target) = func.blocks[enter].term else {
                    unreachable!()
                };
                (Some(enter), enter, target.0 as usize)
            } else {
                (None, pre, enter)
            };

            if hdr == exit || hdr == pre || preds[hdr].len() != 2 || !preds[hdr].contains(&enter_pred)
            {
                continue;
            }
            let latch = if preds[hdr][0] == enter_pred {
                preds[hdr][1]
            } else {
                preds[hdr][0]
            };
            if latch == pre
                || latch == exit
                || latch == enter_pred
                || prehdr == Some(latch)
                || !dominates(&idom, hdr, latch)
                || dominates(&idom, hdr, pre)
            {
                continue;
            }

            let Some(latch_br) = match_rq_proceed_branch(module, func, latch, &use_counts) else {
                continue;
            };
            if latch_br.on_true != hdr
                || latch_br.on_false != exit
                || latch_br.callee_fid != pre_br.callee_fid
                || latch_br.rq_arg != pre_br.rq_arg
            {
                continue;
            }
            if let Some(v) = pre_br.rq_arg.as_value() {
                let Some(db) = def_block[v.0 as usize] else {
                    continue;
                };
                if !dominates(&idom, db, pre) {
                    continue;
                }
            }

            // Verify every Phi in `exit` has incoming edges for both `pre` and `latch`.
            let pre_bid = BlockId(pre as u32);
            let latch_bid = BlockId(latch as u32);
            let enter_pred_bid = BlockId(enter_pred as u32);
            let exit_phis_ok = func.blocks[exit]
                .insts
                .iter()
                .take_while(|inst| matches!(inst.kind, InstKind::Phi { .. }))
                .all(|inst| {
                    if let InstKind::Phi { incoming, .. } = &inst.kind {
                        incoming.iter().any(|&(_, b)| b == pre_bid)
                            && incoming.iter().any(|&(_, b)| b == latch_bid)
                    } else {
                        true
                    }
                });
            if !exit_phis_ok {
                continue;
            }

            // 1. Remove `pre`'s proceed call (and optional cmp), then hoist pure `prehdr`.
            if let Some(ci) = pre_br.cmp_idx {
                func.blocks[pre].insts.remove(ci);
            }
            func.blocks[pre].insts.remove(pre_br.call_idx);
            if let Some(ph) = prehdr {
                let mut hoisted = std::mem::take(&mut func.blocks[ph].insts);
                func.blocks[pre].insts.append(&mut hoisted);
                func.blocks[ph].term = Terminator::Unreachable;
            }

            // 2. Remove `latch`'s proceed call (and optional cmp).
            if let Some(ci) = latch_br.cmp_idx {
                func.blocks[latch].insts.remove(ci);
            }
            func.blocks[latch].insts.remove(latch_br.call_idx);

            // 3. Extract `hdr`'s leading Phis (to be moved into `new_hdr`).
            let phi_end = func.blocks[hdr]
                .insts
                .iter()
                .position(|inst| !matches!(inst.kind, InstKind::Phi { .. }))
                .unwrap_or(func.blocks[hdr].insts.len());
            let mut hdr_phis: Vec<Inst> = func.blocks[hdr].insts.drain(..phi_end).collect();

            // 4. Allocate `new_hdr` and an empty continue latch if `latch` is non-empty.
            let new_hdr_id = BlockId(func.blocks.len() as u32);
            let need_empty_backedge = !func.blocks[latch].insts.is_empty();
            let backedge_id = if need_empty_backedge {
                BlockId(new_hdr_id.0 + 1)
            } else {
                latch_bid
            };

            let mut new_hdr_insts: Vec<Inst> = Vec::with_capacity(hdr_phis.len() + 4);
            for inst in &mut hdr_phis {
                if let InstKind::Phi { incoming, .. } = &mut inst.kind {
                    for (_, inc_bb) in incoming {
                        if *inc_bb == enter_pred_bid {
                            *inc_bb = pre_bid;
                        } else if *inc_bb == latch_bid {
                            *inc_bb = backedge_id;
                        }
                    }
                }
            }
            new_hdr_insts.append(&mut hdr_phis);

            // 5. Rewrite `exit`'s Phis, lifting differing `(pre, latch)` values into `new_hdr`.
            let exit_phi_count = func.blocks[exit]
                .insts
                .iter()
                .take_while(|inst| matches!(inst.kind, InstKind::Phi { .. }))
                .count();
            for pi in 0..exit_phi_count {
                let (phi_ty, v_pre, v_latch) = {
                    let InstKind::Phi { ty, incoming } = &func.blocks[exit].insts[pi].kind else {
                        unreachable!()
                    };
                    let vp = incoming
                        .iter()
                        .find(|&&(_, b)| b == pre_bid)
                        .unwrap()
                        .0
                        .clone();
                    let vl = incoming
                        .iter()
                        .find(|&&(_, b)| b == latch_bid)
                        .unwrap()
                        .0
                        .clone();
                    (*ty, vp, vl)
                };
                let replacement_op = if v_pre == v_latch {
                    v_pre
                } else {
                    let lifted = func.alloc_value(phi_ty);
                    new_hdr_insts.push(Inst {
                        result: Some(lifted),
                        kind: InstKind::Phi {
                            ty: phi_ty,
                            incoming: vec![(v_pre, pre_bid), (v_latch, backedge_id)],
                        },
                    });
                    Operand::Value(lifted)
                };
                if let InstKind::Phi { incoming, .. } = &mut func.blocks[exit].insts[pi].kind {
                    incoming.retain(|&(_, b)| b != pre_bid && b != latch_bid);
                    incoming.push((replacement_op, new_hdr_id));
                }
            }

            // 6. Emit the single `__rosemary_rq_proceed` call + `CondBr` in `new_hdr`.
            let call_val = func.alloc_value(pre_br.ret_ty);
            new_hdr_insts.push(Inst {
                result: Some(call_val),
                kind: InstKind::Call {
                    callee: Callee::Direct(pre_br.callee_fid),
                    fn_ty: pre_br.fn_ty,
                    ret_ty: pre_br.ret_ty,
                    args: vec![pre_br.rq_arg],
                    arg_aligns: [0, 0],
                    is_tail: false,
                },
            });
            let cond_val = if pre_br.ret_ty == i1_ty {
                call_val
            } else {
                let cv = func.alloc_value(i1_ty);
                new_hdr_insts.push(Inst {
                    result: Some(cv),
                    kind: InstKind::ICmp {
                        pred: ICmpPred::Ne,
                        ty: pre_br.ret_ty,
                        lhs: Operand::Value(call_val),
                        rhs: Operand::Const(Constant::Int {
                            ty: pre_br.ret_ty,
                            value: 0,
                        }),
                    },
                });
                cv
            };

            func.blocks[pre].term = Terminator::Br(new_hdr_id);
            func.blocks.push(BasicBlock {
                id: new_hdr_id,
                insts: new_hdr_insts,
                term: Terminator::CondBr {
                    cond: Operand::Value(cond_val),
                    true_bb: BlockId(hdr as u32),
                    false_bb: BlockId(exit as u32),
                },
            });
            if need_empty_backedge {
                func.blocks[latch].term = Terminator::Br(backedge_id);
                func.blocks.push(BasicBlock {
                    id: backedge_id,
                    insts: Vec::new(),
                    term: Terminator::Br(new_hdr_id),
                });
            } else {
                func.blocks[latch].term = Terminator::Br(new_hdr_id);
            }

            changed = true;
            did_one = true;
            break;
        }
        if !did_one {
            break;
        }
    }

    if changed {
        verify_function(func)?;
    }
    Ok(changed)
}

pub(super) fn emit_err(msg: impl Into<String>) -> TranslateError {
    TranslateError::one(Diagnostic::new(Phase::SpirvEmission, msg))
}

/// Map an LLVM integer bit width (`2..=64`) to its next legal SPIR-V integer
/// storage width (`8`, `16`, `32`, or `64`). `i1` is represented as `Bool`.
pub(super) fn spv_storage_int_bits(bits: u32) -> Option<u32> {
    match bits {
        2..=8 => Some(8),
        9..=16 => Some(16),
        17..=32 => Some(32),
        33..=64 => Some(64),
        _ => None,
    }
}

/// Bitmask covering the valid low `bits` of an LLVM integer (`1..=64`).
pub(super) fn llvm_int_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    }
}

/// Canonical SPIR-V scalar/vector/aggregate value type key (signless integers,
/// normalized `<1 x T>` -> `T`, wide bitcast vectors -> `[W x u32]`/`v4u32`).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum SpvType {
    Void,
    Bool,
    Int(u32),
    Float(u32),
    Vector(Box<SpvType>, u32),
    Array(Box<SpvType>, u32),
    Struct(Vec<SpvType>),
}

impl SpvType {
    pub(super) fn u32() -> Self {
        Self::Int(32)
    }

    pub(super) fn u64() -> Self {
        Self::Int(64)
    }

    pub(super) fn f32() -> Self {
        Self::Float(32)
    }

    pub(super) fn v2u32() -> Self {
        Self::Vector(Box::new(Self::Int(32)), 2)
    }

    pub(super) fn v3u32() -> Self {
        Self::Vector(Box::new(Self::Int(32)), 3)
    }

    pub(super) fn v4u32() -> Self {
        Self::Vector(Box::new(Self::Int(32)), 4)
    }

    pub(super) fn v4f32() -> Self {
        Self::Vector(Box::new(Self::Float(32)), 4)
    }

    pub(super) fn is_bool_or_bvec(&self) -> bool {
        match self {
            Self::Bool => true,
            Self::Vector(e, _) => matches!(**e, Self::Bool),
            _ => false,
        }
    }

    pub(super) fn is_float_or_fvec(&self) -> bool {
        match self {
            Self::Float(_) => true,
            Self::Vector(e, _) => matches!(**e, Self::Float(_)),
            _ => false,
        }
    }

    pub(super) fn vec_lanes(&self) -> Option<u32> {
        match self {
            Self::Vector(_, n) => Some(*n),
            _ => None,
        }
    }

    pub(super) fn scalar_elem(&self) -> &Self {
        match self {
            Self::Vector(e, _) => e,
            other => other,
        }
    }
}

/// Pre-evaluated terminator operands ready for emission immediately after
/// `OpSelectionMerge` / `OpLoopMerge`.
enum PreparedTerminator {
    RetVoid,
    RetValue(u32),
    Br(BlockId),
    CondBr {
        cond_id: u32,
        true_bb: BlockId,
        false_bb: BlockId,
    },
    Switch {
        sel_id: u32,
        default_bb: BlockId,
        targets: Vec<(SpvOp, BlockId)>,
    },
    Unreachable,
}

/// Kernel-wide pre-analysis driving capability selection, partitioned `Private`
/// scratch layout, `ConstGlobal` packing, and `dispatchThreads` handling.
pub(super) struct KernelPlan {
    pub contexts: Vec<FuncContext>,
    pub scratch: ScratchPlan,
    readonly: ReadOnlyPlan,
    /// Byte offset inside the packed read-only `ConstGlobal` table for each
    /// referenced initialized global variable.
    pub const_global_offsets: HashMap<GlobalId, u32>,
    pub const_words: Vec<u32>,
    pub total_const_bytes: u32,
    pub uses_sync: bool,
    pub uses_workgroup_mem: bool,
    pub uses_bindless_textures: bool,
    pub uses_ray_query: bool,
    pub ray_query_slots: BTreeSet<u32>,
}

impl KernelPlan {
    fn build(
        module: &PsbModule,
        all_provs: &BTreeMap<FuncContext, FuncProvenance>,
        root: &FuncContext,
    ) -> Result<Self, TranslateError> {
        // 1. Discover reachable FuncContexts in post-order (callees before callers)
        //    and record direct context-to-context call edges.
        let mut visited: HashSet<FuncContext> = HashSet::new();
        let mut order: Vec<FuncContext> = Vec::new();
        let mut callees_of: HashMap<FuncContext, Vec<FuncContext>> = HashMap::new();
        let mut referenced_globals: BTreeSet<GlobalId> = BTreeSet::new();
        let mut uses_sync = false;
        let mut uses_workgroup_mem = false;
        let mut uses_bindless_textures = false;
        let mut uses_ray_query = false;
        let mut ray_query_slots: BTreeSet<u32> = BTreeSet::new();

        fn dfs(
            module: &PsbModule,
            all_provs: &BTreeMap<FuncContext, FuncProvenance>,
            ctx: &FuncContext,
            visited: &mut HashSet<FuncContext>,
            order: &mut Vec<FuncContext>,
            callees_of: &mut HashMap<FuncContext, Vec<FuncContext>>,
            referenced_globals: &mut BTreeSet<GlobalId>,
            uses_sync: &mut bool,
            uses_workgroup_mem: &mut bool,
            uses_bindless_textures: &mut bool,
            uses_ray_query: &mut bool,
            ray_query_slots: &mut BTreeSet<u32>,
        ) {
            if !visited.insert(ctx.clone()) {
                return;
            }
            let func = module.func(ctx.func);
            if func.is_declaration {
                return;
            }
            let fp = all_provs.get(ctx);
            let mut my_callees: Vec<FuncContext> = Vec::new();

            for bb in &func.blocks {
                for inst in &bb.insts {
                    // Track referenced initialized globals (excluding metadata annotations).
                    let is_noop = matches!(
                        &inst.kind,
                        InstKind::Call { callee: Callee::Direct(cid), .. }
                            if is_noop_intrinsic(&module.func(*cid).name)
                    );
                    if !is_noop {
                        inst.kind.visit_operands(|op| {
                            if let Operand::Const(c) = op {
                                collect_const_globals(c, referenced_globals);
                            }
                        });
                    }

                    match &inst.kind {
                        InstKind::Load { ptr, .. }
                        | InstKind::Store { ptr, .. }
                        | InstKind::AtomicRmw { ptr, .. }
                        | InstKind::CmpXchg { ptr, .. } => {
                            if let Some(fp) = fp
                                && ptr_prov(module, ptr, fp) == Provenance::Workgroup
                            {
                                *uses_workgroup_mem = true;
                            }
                        }
                        InstKind::Call {
                            callee: Callee::Direct(cid),
                            args,
                            ..
                        } => {
                            let target = module.func(*cid);
                            let name = target.name.as_str();
                            if name.contains("threadgroup_barrier") || name.contains("simd_ballot")
                            {
                                *uses_sync = true;
                            }
                            if name.contains("texture2d") && name.contains("sample") {
                                *uses_bindless_textures = true;
                            }
                            if name.starts_with("__rosemary_rq_") {
                                *uses_ray_query = true;
                                let slot = args
                                    .first()
                                    .and_then(Operand::as_const)
                                    .and_then(Constant::as_u128)
                                    .unwrap_or(0) as u32;
                                ray_query_slots.insert(slot);
                            }
                            if (name.contains("atomic_")
                                || name.starts_with("llvm.memcpy.")
                                || name.starts_with("llvm.memmove.")
                                || name.starts_with("llvm.memset."))
                                && let Some(fp) = fp
                                && args
                                    .iter()
                                    .any(|a| ptr_prov(module, a, fp) == Provenance::Workgroup)
                            {
                                *uses_workgroup_mem = true;
                            }
                            if !target.is_declaration {
                                let child_ctx = callee_context(module, target, args, fp);
                                if !my_callees.contains(&child_ctx) {
                                    my_callees.push(child_ctx.clone());
                                }
                                dfs(
                                    module,
                                    all_provs,
                                    &child_ctx,
                                    visited,
                                    order,
                                    callees_of,
                                    referenced_globals,
                                    uses_sync,
                                    uses_workgroup_mem,
                                    uses_bindless_textures,
                                    uses_ray_query,
                                    ray_query_slots,
                                );
                            }
                        }
                        _ => {}
                    }
                }
                bb.term.visit_operands(|op| {
                    if let Operand::Const(c) = op {
                        collect_const_globals(c, referenced_globals);
                    }
                });
            }

            callees_of.insert(ctx.clone(), my_callees);
            order.push(ctx.clone());
        }

        dfs(
            module,
            all_provs,
            root,
            &mut visited,
            &mut order,
            &mut callees_of,
            &mut referenced_globals,
            &mut uses_sync,
            &mut uses_workgroup_mem,
            &mut uses_bindless_textures,
            &mut uses_ray_query,
            &mut ray_query_slots,
        );

        // 2-3. Build interprocedurally partitioned (and trailing-array-split
        //      where provable) `PrivateScratch` layout across all reachable
        //      `FuncContext`s.
        let scratch = ScratchPlan::build(module, all_provs, &order, &callees_of);
        let readonly = ReadOnlyPlan::build(module, all_provs, root, &order);
        if std::env::var_os("ROSEMARY_DEBUG_STRUCTURIZE").is_some() {
            let n_split = scratch
                .partitions
                .iter()
                .filter(|p| matches!(p, PartitionLayout::Split { .. }))
                .count();
            let kname = &module.func(root.func).name;
            eprintln!(
                "scratch_plan {kname}: partitions={} (split={n_split}), total_bytes={}",
                scratch.partitions.len(),
                scratch.total_scratch_bytes
            );
            for (i, p) in scratch.partitions.iter().enumerate() {
                match p {
                    PartitionLayout::Single { size_bytes } if *size_bytes >= 256 => {
                        eprintln!("  part[{i}]: Single({size_bytes} B)");
                    }
                    PartitionLayout::Split {
                        split_byte,
                        tail_bytes,
                        ..
                    } => {
                        eprintln!("  part[{i}]: Split(head={split_byte} B, tail={tail_bytes} B)");
                    }
                    _ => {}
                }
            }
        }

        // 4. Pack all referenced initialized ConstGlobals into one `u32` array.
        let mut const_global_offsets = HashMap::new();
        let mut const_bytes_buf: Vec<u8> = Vec::new();
        for gid in referenced_globals {
            let g = module.global(gid);
            if g.is_external || g.initializer.is_none() {
                continue;
            }
            if g.section.as_deref() == Some("llvm.metadata") {
                continue;
            }
            let (_, galign) = module.type_size_align(g.value_ty);
            let align = (galign as usize).max(4);
            while !const_bytes_buf.len().is_multiple_of(align) {
                const_bytes_buf.push(0);
            }
            const_global_offsets.insert(gid, const_bytes_buf.len() as u32);
            let init = g.initializer.as_ref().unwrap();
            memory::serialize_constant_bytes(module, init, g.value_ty, &mut const_bytes_buf);
        }
        while !const_bytes_buf.len().is_multiple_of(4) {
            const_bytes_buf.push(0);
        }
        let total_const_bytes = const_bytes_buf.len() as u32;
        let const_words: Vec<u32> = const_bytes_buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();

        Ok(Self {
            contexts: order,
            scratch,
            readonly,
            const_global_offsets,
            const_words,
            total_const_bytes,
            uses_sync,
            uses_workgroup_mem,
            uses_bindless_textures,
            uses_ray_query,
            ray_query_slots,
        })
    }
}

pub(super) fn alloca_uses_scratch(
    module: &PsbModule,
    val: ValueId,
    elem_ty: TypeId,
    count: &Operand,
    fp: Option<&FuncProvenance>,
) -> bool {
    if count.as_const().and_then(Constant::as_u128) != Some(1) {
        return true;
    }
    if let Some(fp) = fp
        && fp.alloca_class.get(&val) == Some(&AllocaClass::PrivateScratch)
    {
        return true;
    }
    // Route aggregates, opaque pointers, and non-SPIR-V-native vector widths
    // through `PrivateScratch` so `OpVariable Function` stays purely scalar/vec.
    !is_native_typed_local(module, elem_ty)
}

fn is_native_typed_local(module: &PsbModule, ty: TypeId) -> bool {
    match module.ty(ty) {
        LlvmType::Integer(1 | 8 | 16 | 32 | 64) | LlvmType::Half | LlvmType::Float => true,
        LlvmType::Vector { elem, lanes } if (1..=4).contains(lanes) => matches!(
            module.ty(*elem),
            LlvmType::Integer(1 | 8 | 16 | 32 | 64) | LlvmType::Half | LlvmType::Float
        ),
        _ => false,
    }
}

pub(super) fn is_noop_intrinsic(name: &str) -> bool {
    name.starts_with("llvm.lifetime.")
        || name.starts_with("llvm.experimental.noalias")
        || name.starts_with("llvm.var.annotation")
        || name.starts_with("llvm.assume")
        || name.starts_with("llvm.dbg.")
}

fn collect_const_globals(c: &Constant, out: &mut BTreeSet<GlobalId>) {
    match c {
        Constant::GlobalRef { global, .. } => {
            out.insert(*global);
        }
        Constant::Aggregate { elements, .. } => {
            for e in elements {
                collect_const_globals(e, out);
            }
        }
        Constant::ConstGep { base, indices, .. } => {
            collect_const_globals(base, out);
            for i in indices {
                collect_const_globals(i, out);
            }
        }
        Constant::ConstCast { val, .. } | Constant::ConstUnOp { val, .. } => {
            collect_const_globals(val, out);
        }
        Constant::ConstBinOp { lhs, rhs, .. } => {
            collect_const_globals(lhs, out);
            collect_const_globals(rhs, out);
        }
        _ => {}
    }
}

pub(super) fn callee_context(
    module: &PsbModule,
    target: &PsbFunction,
    args: &[Operand],
    caller_fp: Option<&FuncProvenance>,
) -> FuncContext {
    let param_provs = target
        .params
        .iter()
        .enumerate()
        .map(|(pi, p)| {
            if module.ty(p.ty).is_pointer() {
                args.get(pi)
                    .and_then(|a| caller_fp.map(|fp| ptr_prov(module, a, fp)))
                    .map(|p| {
                        if p == Provenance::TypedLocal {
                            Provenance::PrivateScratch
                        } else {
                            p
                        }
                    })
                    .unwrap_or(Provenance::Unknown)
            } else {
                Provenance::Unknown
            }
        })
        .collect();
    FuncContext {
        func: target.id,
        param_provs,
    }
}

pub(super) fn ptr_prov(module: &PsbModule, op: &Operand, fp: &FuncProvenance) -> Provenance {
    match op {
        Operand::Value(v) => fp.value_prov.get(v).copied().unwrap_or(Provenance::Unknown),
        Operand::Const(c) => const_ptr_prov(module, c),
        Operand::Metadata => Provenance::Unknown,
    }
}

pub(super) fn const_ptr_prov(module: &PsbModule, c: &Constant) -> Provenance {
    match c {
        Constant::GlobalRef { global, .. } => {
            if module.global(*global).addrspace == 3 {
                Provenance::Workgroup
            } else {
                Provenance::ConstGlobal
            }
        }
        Constant::ConstGep { base, .. } => const_ptr_prov(module, base),
        Constant::ConstCast { op, val, ty } => match op {
            super::ir::CastOp::IntToPtr => Provenance::Psb,
            super::ir::CastOp::AddrSpaceCast => match module.ty(*ty) {
                LlvmType::Pointer { addrspace: 3 } => Provenance::Workgroup,
                _ => const_ptr_prov(module, val),
            },
            _ => const_ptr_prov(module, val),
        },
        _ => Provenance::Unknown,
    }
}

pub(super) fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

/// SPIR-V `OpVariable Private` ID(s) allocated for one `PrivateScratch` partition.
#[derive(Clone, Copy, Debug)]
pub(super) enum ScratchPartitionVar {
    Single(u32),
    Split { head: u32, tail: u32 },
}

/// Per-function emission context.
pub(super) struct FnEmitCtx<'a> {
    pub ctx: &'a FuncContext,
    pub func: &'a PsbFunction,
    pub prov: &'a FuncProvenance,
    pub scratch: &'a ContextScratchInfo,
    /// SPIR-V value ID for each local LLVM `ValueId` (for non-TypedLocal values).
    pub values: HashMap<ValueId, u32>,
    /// SPIR-V `OpVariable Function` ID + element [`SpvType`] for each `TypedLocal` alloca.
    pub typed_locals: HashMap<ValueId, (u32, SpvType)>,
    /// SPIR-V entry label for each IR [`BlockId`].
    pub block_entry_labels: HashMap<BlockId, u32>,
    /// SPIR-V exit label for each IR [`BlockId`] (updated whenever mid-block
    /// control flow such as `memcpy` loops or null-texture guards splits a block).
    pub block_exit_labels: HashMap<BlockId, u32>,
    /// Current SPIR-V block label during emission.
    pub current_spv_block: u32,
    /// Deferred `OpPhi` patches `(phi_spv_id, phi_result_ty, incoming_pairs)`
    /// resolved once every IR block's `block_exit_labels` is known.
    pub pending_phis: Vec<(u32, SpvType, Vec<(Operand, BlockId)>, TypeId, Provenance)>,
}

/// Core SPIR-V module emitter for one Metal kernel.
pub(super) struct PsbEmitter<'a> {
    pub module: &'a PsbModule,
    pub plan: &'a KernelPlan,
    pub all_provs: &'a BTreeMap<FuncContext, FuncProvenance>,
    pub builder: Builder,
    pub glsl_std_450: u32,
    capabilities: HashSet<Capability>,
    extensions: HashSet<&'static str>,
    types: HashMap<SpvType, u32>,
    ptr_types: HashMap<(StorageClass, SpvType), u32>,
    ro_block_ptr_types: HashMap<SpvType, u32>,
    fn_types: HashMap<(SpvType, Vec<SpvType>), u32>,
    const_u32: HashMap<u32, u32>,
    const_u64: HashMap<u64, u32>,
    const_u16: HashMap<u16, u32>,
    const_u8: HashMap<u8, u32>,
    const_f32: HashMap<u32, u32>,
    const_f16: HashMap<u16, u32>,
    const_bool: [Option<u32>; 2],
    undefs: HashMap<SpvType, u32>,
    nulls: HashMap<SpvType, u32>,
    pub interface: Vec<u32>,
    pub local_size_spec_ids: [u32; 3],
    pub pc_var: u32,
    pub scratch_vars: Vec<ScratchPartitionVar>,
    pub const_var: Option<u32>,
    pub workgroup_var: Option<u32>,
    pub bindless_tex_var: Option<u32>,
    pub bindless_samp_var: Option<u32>,
    pub img2d_ty: Option<u32>,
    pub sampler_ty: Option<u32>,
    pub sampled_img_ty: Option<u32>,
    pub as_ty: Option<u32>,
    pub rq_ty: Option<u32>,
    pub ray_query_vars: HashMap<u32, u32>,
    pub mat4x3_ty: Option<u32>,
    pub builtins: HashMap<BuiltIn, u32>,
    pub func_ids: HashMap<FuncContext, u32>,
    pub uses_atomic_float_add: bool,
    pub uses_subgroups: bool,
}

impl<'a> PsbEmitter<'a> {
    fn new(
        module: &'a PsbModule,
        plan: &'a KernelPlan,
        all_provs: &'a BTreeMap<FuncContext, FuncProvenance>,
    ) -> Self {
        let mut builder = Builder::new();
        // SPIR-V 1.6 is the native Vulkan 1.3 SPIR-V version (core PSB64,
        // LocalSizeId, NonUniform, descriptor indexing).
        builder.set_version(1, 6);
        builder.capability(Capability::Shader);
        builder.capability(Capability::Int64);
        builder.capability(Capability::PhysicalStorageBufferAddresses);
        let glsl_std_450 = builder.ext_inst_import("GLSL.std.450");
        builder.memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::GLSL450);

        let capabilities = HashSet::from([
            Capability::Shader,
            Capability::Int64,
            Capability::PhysicalStorageBufferAddresses,
        ]);

        Self {
            module,
            plan,
            all_provs,
            builder,
            glsl_std_450,
            capabilities,
            extensions: HashSet::new(),
            types: HashMap::new(),
            ptr_types: HashMap::new(),
            ro_block_ptr_types: HashMap::new(),
            fn_types: HashMap::new(),
            const_u32: HashMap::new(),
            const_u64: HashMap::new(),
            const_u16: HashMap::new(),
            const_u8: HashMap::new(),
            const_f32: HashMap::new(),
            const_f16: HashMap::new(),
            const_bool: [None; 2],
            undefs: HashMap::new(),
            nulls: HashMap::new(),
            interface: Vec::new(),
            local_size_spec_ids: [0; 3],
            pc_var: 0,
            scratch_vars: Vec::new(),
            const_var: None,
            workgroup_var: None,
            bindless_tex_var: None,
            bindless_samp_var: None,
            img2d_ty: None,
            sampler_ty: None,
            sampled_img_ty: None,
            as_ty: None,
            rq_ty: None,
            ray_query_vars: HashMap::new(),
            mat4x3_ty: None,
            builtins: HashMap::new(),
            func_ids: HashMap::new(),
            uses_atomic_float_add: false,
            uses_subgroups: false,
        }
    }

    pub(super) fn require_capability(&mut self, cap: Capability) {
        if self.capabilities.insert(cap) {
            self.builder.capability(cap);
        }
        if matches!(
            cap,
            Capability::GroupNonUniform | Capability::GroupNonUniformBallot
        ) {
            self.uses_subgroups = true;
        }
        if cap == Capability::AtomicFloat32AddEXT {
            self.uses_atomic_float_add = true;
            self.require_extension("SPV_EXT_shader_atomic_float_add");
        }
    }

    pub(super) fn require_extension(&mut self, ext: &'static str) {
        if self.extensions.insert(ext) {
            self.builder.extension(ext);
        }
    }

    fn declare_module_header(&mut self, _kernel_name: &str) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let u64_ty = self.spv_type_id(&SpvType::u64());
        let v3u32_ty = self.spv_type_id(&SpvType::v3u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);

        // SpecIds 0, 1, 2 for LocalSizeId (defaults: 64, 1, 1).
        let defaults = [64u32, 1, 1];
        for i in 0..3 {
            let sc = self.builder.spec_constant_bit32(u32_ty, defaults[i]);
            self.builder.decorate(
                sc,
                Decoration::SpecId,
                [SpvOp::LiteralBit32(WORKGROUP_SIZE_SPEC_IDS[i])],
            );
            self.local_size_spec_ids[i] = sc;
        }

        // 48-byte PushConstant block matching `PsbPushConstants`.
        let pc_struct = self
            .builder
            .type_struct([u64_ty, u64_ty, u64_ty, u64_ty, v3u32_ty, u32_ty]);
        self.builder
            .decorate(pc_struct, Decoration::Block, std::iter::empty::<SpvOp>());
        let offsets = [0u32, 8, 16, 24, 32, 44];
        for (member, off) in offsets.iter().enumerate() {
            self.builder.member_decorate(
                pc_struct,
                member as u32,
                Decoration::Offset,
                [SpvOp::LiteralBit32(*off)],
            );
        }
        let pc_ptr = self.builder.type_pointer(None, StorageClass::PushConstant, pc_struct);
        let pc_var = self
            .builder
            .variable(pc_ptr, None, StorageClass::PushConstant, None);
        self.pc_var = pc_var;
        self.interface.push(pc_var);

        // Per-invocation disjoint `Private` scratch u32 arrays (with +1 padding
        // word each so unaligned 32-bit tail loads never read out of bounds).
        for layout in &self.plan.scratch.partitions {
            match *layout {
                PartitionLayout::Single { size_bytes } => {
                    let word_count = size_bytes.div_ceil(4) + 1;
                    let arr_ty = SpvType::Array(Box::new(SpvType::u32()), word_count);
                    let arr_ptr = self.ptr_type_id(StorageClass::Private, &arr_ty);
                    let var = self
                        .builder
                        .variable(arr_ptr, None, StorageClass::Private, None);
                    self.scratch_vars.push(ScratchPartitionVar::Single(var));
                    self.interface.push(var);
                }
                PartitionLayout::Split {
                    split_byte,
                    tail_bytes,
                    ..
                } => {
                    let head_words = split_byte.div_ceil(4) + 1;
                    let head_ty = SpvType::Array(Box::new(SpvType::u32()), head_words);
                    let head_ptr = self.ptr_type_id(StorageClass::Private, &head_ty);
                    let head_var =
                        self.builder
                            .variable(head_ptr, None, StorageClass::Private, None);
                    self.interface.push(head_var);

                    let tail_words = tail_bytes.div_ceil(4) + 1;
                    let tail_ty = SpvType::Array(Box::new(SpvType::u32()), tail_words);
                    let tail_ptr = self.ptr_type_id(StorageClass::Private, &tail_ty);
                    let tail_var =
                        self.builder
                            .variable(tail_ptr, None, StorageClass::Private, None);
                    self.interface.push(tail_var);

                    self.scratch_vars.push(ScratchPartitionVar::Split {
                        head: head_var,
                        tail: tail_var,
                    });
                }
            }
        }

        // Packed read-only `Private` constant table for initialized `ConstGlobal`s.
        if !self.plan.const_words.is_empty() {
            let n = self.plan.const_words.len() as u32;
            let arr_ty = SpvType::Array(Box::new(SpvType::u32()), n);
            let arr_ty_id = self.spv_type_id(&arr_ty);
            let elems: Vec<u32> = self
                .plan
                .const_words
                .iter()
                .map(|&w| self.const_u32(w))
                .collect();
            let init = self.builder.constant_composite(arr_ty_id, elems);
            let arr_ptr = self.ptr_type_id(StorageClass::Private, &arr_ty);
            let var = self
                .builder
                .variable(arr_ptr, None, StorageClass::Private, Some(init));
            self.const_var = Some(var);
            self.interface.push(var);
        }

        // Dynamic `Workgroup` shared memory array sized by SpecId 3 (clamped >= 1).
        if self.plan.uses_workgroup_mem {
            let c0 = self.const_u32(0);
            let c1 = self.const_u32(1);
            let wg_spec = self.builder.spec_constant_bit32(u32_ty, 8192);
            self.builder.decorate(
                wg_spec,
                Decoration::SpecId,
                [SpvOp::LiteralBit32(WORKGROUP_MEM_SPEC_ID)],
            );
            let wg_gt0 = self.emit_spec_constant_op(
                bool_ty,
                Op::UGreaterThan,
                vec![SpvOp::IdRef(wg_spec), SpvOp::IdRef(c0)],
            );
            let wg_len = self.emit_spec_constant_op(
                u32_ty,
                Op::Select,
                vec![SpvOp::IdRef(wg_gt0), SpvOp::IdRef(wg_spec), SpvOp::IdRef(c1)],
            );
            let wg_arr_ty = self.builder.type_array(u32_ty, wg_len);
            let wg_ptr_ty = self
                .builder
                .type_pointer(None, StorageClass::Workgroup, wg_arr_ty);
            let wg_var = self
                .builder
                .variable(wg_ptr_ty, None, StorageClass::Workgroup, None);
            self.workgroup_var = Some(wg_var);
            self.interface.push(wg_var);
        }

        // Global bindless 2D texture table (Set 0 Binding 0) + 8 static samplers (Set 0 Binding 1).
        if self.plan.uses_bindless_textures {
            self.require_capability(Capability::RuntimeDescriptorArray);
            self.require_capability(Capability::SampledImageArrayNonUniformIndexing);
            self.require_capability(Capability::ShaderNonUniform);

            let f32_ty = self.spv_type_id(&SpvType::f32());
            let img2d = self
                .builder
                .type_image(f32_ty, Dim::Dim2D, 0, 0, 0, 1, ImageFormat::Unknown, None);
            let img_rta = self.builder.type_runtime_array(img2d);
            let img_arr_ptr =
                self.builder
                    .type_pointer(None, StorageClass::UniformConstant, img_rta);
            let tex_var =
                self.builder
                    .variable(img_arr_ptr, None, StorageClass::UniformConstant, None);
            self.builder.decorate(
                tex_var,
                Decoration::DescriptorSet,
                [SpvOp::LiteralBit32(PSB_BINDLESS_SET)],
            );
            self.builder
                .decorate(tex_var, Decoration::Binding, [SpvOp::LiteralBit32(0)]);
            self.interface.push(tex_var);

            let samp_ty = self.builder.type_sampler();
            let c8 = self.const_u32(8);
            let samp_arr = self.builder.type_array(samp_ty, c8);
            let samp_arr_ptr =
                self.builder
                    .type_pointer(None, StorageClass::UniformConstant, samp_arr);
            let samp_var =
                self.builder
                    .variable(samp_arr_ptr, None, StorageClass::UniformConstant, None);
            self.builder.decorate(
                samp_var,
                Decoration::DescriptorSet,
                [SpvOp::LiteralBit32(PSB_BINDLESS_SET)],
            );
            self.builder
                .decorate(samp_var, Decoration::Binding, [SpvOp::LiteralBit32(1)]);
            self.interface.push(samp_var);

            let sampled_img_ty = self.builder.type_sampled_image(img2d);
            self.img2d_ty = Some(img2d);
            self.sampler_ty = Some(samp_ty);
            self.sampled_img_ty = Some(sampled_img_ty);
            self.bindless_tex_var = Some(tex_var);
            self.bindless_samp_var = Some(samp_var);
        }

        // Ray query capability, extension, and opaque types (emitted ONLY when
        // this kernel actually invokes `__rosemary_rq_*` intrinsics).
        // Allocate `OpTypeRayQueryKHR` variables in `StorageClass::Private` so
        // non-inlined helpers (e.g. IFT dispatchers or traversal wrappers) share
        // the exact same ray-query state as their caller!
        if self.plan.uses_ray_query {
            self.require_capability(Capability::RayQueryKHR);
            self.require_extension("SPV_KHR_ray_query");
            let as_ty = self.builder.type_acceleration_structure_khr();
            let rq_ty = self.builder.type_ray_query_khr();
            let ptr_priv_rq_ty = self
                .builder
                .type_pointer(None, StorageClass::Private, rq_ty);
            self.as_ty = Some(as_ty);
            self.rq_ty = Some(rq_ty);
            for &slot in &self.plan.ray_query_slots {
                let var = self
                    .builder
                    .variable(ptr_priv_rq_ty, None, StorageClass::Private, None);
                self.ray_query_vars.insert(slot, var);
                self.interface.push(var);
            }
        }

        Ok(())
    }

    pub(super) fn mat4x3_type_id(&mut self) -> u32 {
        if let Some(id) = self.mat4x3_ty {
            return id;
        }
        let v3f32_ty = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::f32()), 3));
        let id = self.builder.type_matrix(v3f32_ty, 4);
        self.mat4x3_ty = Some(id);
        id
    }

    fn emit_spec_constant_op(
        &mut self,
        result_ty: u32,
        opcode: Op,
        extra_ops: Vec<SpvOp>,
    ) -> u32 {
        let id = self.builder.id();
        let mut operands = Vec::with_capacity(1 + extra_ops.len());
        operands.push(SpvOp::LiteralSpecConstantOpInteger(opcode));
        operands.extend(extra_ops);
        let inst = Instruction::new(Op::SpecConstantOp, Some(result_ty), Some(id), operands);
        self.builder.module_mut().types_global_values.push(inst);
        id
    }

    pub(super) fn spv_type_id(&mut self, ty: &SpvType) -> u32 {
        if let Some(&id) = self.types.get(ty) {
            return id;
        }
        let id = match ty {
            SpvType::Void => self.builder.type_void(),
            SpvType::Bool => self.builder.type_bool(),
            SpvType::Int(bits) => {
                match bits {
                    8 => self.require_capability(Capability::Int8),
                    16 => self.require_capability(Capability::Int16),
                    64 => self.require_capability(Capability::Int64),
                    _ => {}
                }
                self.builder.type_int(*bits, 0)
            }
            SpvType::Float(bits) => {
                if *bits == 16 {
                    self.require_capability(Capability::Float16);
                }
                self.builder.type_float(*bits, None)
            }
            SpvType::Vector(elem, lanes) => {
                let e = self.spv_type_id(elem);
                self.builder.type_vector(e, *lanes)
            }
            SpvType::Array(elem, len) => {
                let e = self.spv_type_id(elem);
                let l = self.const_u32(*len);
                self.builder.type_array(e, l)
            }
            SpvType::Struct(fields) => {
                let fs: Vec<u32> = fields.iter().map(|f| self.spv_type_id(f)).collect();
                self.builder.type_struct(fs)
            }
        };
        self.types.insert(ty.clone(), id);
        id
    }

    pub(super) fn ptr_type_id(&mut self, storage: StorageClass, elem: &SpvType) -> u32 {
        let key = (storage, elem.clone());
        if let Some(&id) = self.ptr_types.get(&key) {
            return id;
        }
        let elem_id = self.spv_type_id(elem);
        let id = self.builder.type_pointer(None, storage, elem_id);
        self.ptr_types.insert(key, id);
        id
    }

    /// Intern a `PhysicalStorageBuffer` pointer to a 1-member `Block` struct
    /// whose member 0 is decorated with `Offset 0` and `NonWritable`.
    ///
    /// Mesa's `spirv_to_nir` (`spirv_to_nir.c` / `vtn_variables.c`) reads
    /// `SpvDecorationNonWritable` from the `Block` struct member via
    /// `OpAccessChain` and propagates `ACCESS_NON_WRITEABLE` ->
    /// `ACCESS_CAN_REORDER` -> `load_global_constant` / `load_constant_agx`.
    pub(super) fn ro_psb_block_ptr_type_id(&mut self, elem: &SpvType) -> u32 {
        if let Some(&id) = self.ro_block_ptr_types.get(elem) {
            return id;
        }
        let elem_id = self.spv_type_id(elem);
        let blk_ty = self.builder.type_struct([elem_id]);
        self.builder
            .decorate(blk_ty, Decoration::Block, std::iter::empty::<SpvOp>());
        self.builder.member_decorate(
            blk_ty,
            0,
            Decoration::Offset,
            [SpvOp::LiteralBit32(0)],
        );
        self.builder.member_decorate(
            blk_ty,
            0,
            Decoration::NonWritable,
            std::iter::empty::<SpvOp>(),
        );
        let ptr_ty =
            self.builder
                .type_pointer(None, StorageClass::PhysicalStorageBuffer, blk_ty);
        self.ro_block_ptr_types.insert(elem.clone(), ptr_ty);
        ptr_ty
    }

    pub(super) fn fn_type_id(&mut self, ret: &SpvType, params: &[SpvType]) -> u32 {
        let key = (ret.clone(), params.to_vec());
        if let Some(&id) = self.fn_types.get(&key) {
            return id;
        }
        let ret_id = self.spv_type_id(ret);
        let param_ids: Vec<u32> = params.iter().map(|p| self.spv_type_id(p)).collect();
        let id = self.builder.type_function(ret_id, param_ids);
        self.fn_types.insert(key, id);
        id
    }

    /// Lower an LLVM [`TypeId`] (together with its pointer [`Provenance`] if
    /// it is an opaque pointer) to a canonical [`SpvType`].
    pub(super) fn lower_llvm_type(&self, ty: TypeId, prov: Provenance) -> Result<SpvType, TranslateError> {
        match self.module.ty(ty) {
            LlvmType::Void => Ok(SpvType::Void),
            LlvmType::Half => Ok(SpvType::Float(16)),
            LlvmType::Float => Ok(SpvType::Float(32)),
            LlvmType::Double => Ok(SpvType::Float(32)),
            LlvmType::Integer(1) => Ok(SpvType::Bool),
            LlvmType::Integer(bits) => {
                if let Some(storage) = spv_storage_int_bits(*bits) {
                    Ok(SpvType::Int(storage))
                } else {
                    Err(emit_err(format!("unsupported integer width i{bits}")))
                }
            }
            LlvmType::Pointer { addrspace } => {
                let effective = if prov != Provenance::Unknown {
                    prov
                } else if *addrspace == 3 {
                    Provenance::Workgroup
                } else {
                    Provenance::Psb
                };
                match effective {
                    Provenance::Psb => Ok(SpvType::u64()),
                    Provenance::PrivateScratch
                    | Provenance::TypedLocal
                    | Provenance::Workgroup
                    | Provenance::ConstGlobal
                    | Provenance::Unknown
                    | Provenance::Conflict => Ok(SpvType::u32()),
                }
            }
            LlvmType::Vector { elem, lanes } => {
                if *lanes == 1 {
                    return self.lower_llvm_type(*elem, Provenance::Unknown);
                }
                if (2..=4).contains(lanes) {
                    let e = self.lower_llvm_type(*elem, Provenance::Unknown)?;
                    return Ok(SpvType::Vector(Box::new(e), *lanes));
                }
                // Wide bitcast vectors (e.g. `<16 x i8>`, `<128 x i1>`): pack
                // into `<W x u32>` (when W in 2..=4), `u32` (W == 1), or `[W x u32]`.
                let elem_bits = match self.module.ty(*elem) {
                    LlvmType::Integer(b) => *b,
                    LlvmType::Half => 16,
                    LlvmType::Float => 32,
                    other => {
                        return Err(emit_err(format!(
                            "unsupported wide vector element type {other:?}"
                        )));
                    }
                };
                let total_bits = elem_bits.saturating_mul(*lanes);
                let words = total_bits.div_ceil(32).max(1);
                match words {
                    1 => Ok(SpvType::u32()),
                    2..=4 => Ok(SpvType::Vector(Box::new(SpvType::u32()), words)),
                    _ => Ok(SpvType::Array(Box::new(SpvType::u32()), words)),
                }
            }
            LlvmType::Array { elem, count } => {
                let e = self.lower_llvm_type(*elem, Provenance::Unknown)?;
                Ok(SpvType::Array(Box::new(e), *count as u32))
            }
            LlvmType::Struct { fields, .. } => {
                let mut fs = Vec::with_capacity(fields.len());
                for &f in fields {
                    fs.push(self.lower_llvm_type(f, Provenance::Psb)?);
                }
                Ok(SpvType::Struct(fs))
            }
            other => Err(emit_err(format!("cannot lower LLVM type {other:?} to SPIR-V"))),
        }
    }

    pub(super) fn const_bool(&mut self, val: bool) -> u32 {
        let idx = usize::from(val);
        if let Some(id) = self.const_bool[idx] {
            return id;
        }
        let ty = self.spv_type_id(&SpvType::Bool);
        let id = if val {
            self.builder.constant_true(ty)
        } else {
            self.builder.constant_false(ty)
        };
        self.const_bool[idx] = Some(id);
        id
    }

    pub(super) fn const_u8(&mut self, val: u8) -> u32 {
        if let Some(&id) = self.const_u8.get(&val) {
            return id;
        }
        let ty = self.spv_type_id(&SpvType::Int(8));
        let id = self.builder.constant_bit32(ty, u32::from(val));
        self.const_u8.insert(val, id);
        id
    }

    pub(super) fn const_u16(&mut self, val: u16) -> u32 {
        if let Some(&id) = self.const_u16.get(&val) {
            return id;
        }
        let ty = self.spv_type_id(&SpvType::Int(16));
        let id = self.builder.constant_bit32(ty, u32::from(val));
        self.const_u16.insert(val, id);
        id
    }

    pub(super) fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.const_u32.get(&val) {
            return id;
        }
        let ty = self.spv_type_id(&SpvType::u32());
        let id = self.builder.constant_bit32(ty, val);
        self.const_u32.insert(val, id);
        id
    }

    pub(super) fn const_u64(&mut self, val: u64) -> u32 {
        if let Some(&id) = self.const_u64.get(&val) {
            return id;
        }
        let ty = self.spv_type_id(&SpvType::u64());
        let id = self.builder.constant_bit64(ty, val);
        self.const_u64.insert(val, id);
        id
    }

    /// Return `(llvm_bits, spv_storage_bits)` if `ty` is a narrow non-power-of-two
    /// integer scalar or 1..=4 lane vector of narrow integers (`2 <= bits < storage`).
    pub(super) fn narrow_int_info(&self, ty: TypeId) -> Option<(u32, u32)> {
        let elem = match self.module.ty(ty) {
            LlvmType::Vector { elem, lanes } if *lanes <= 4 => self.module.ty(*elem),
            other => other,
        };
        if let LlvmType::Integer(bits) = *elem
            && let Some(storage) = spv_storage_int_bits(bits)
            && bits < storage
        {
            return Some((bits, storage));
        }
        None
    }

    /// Mask a narrow integer value (scalar or 2..=4 lane vector) to its valid
    /// low `llvm_bits` so upper padding bits in its SPIR-V storage type are 0.
    pub(super) fn mask_narrow_int(&mut self, ty: TypeId, val: u32) -> Result<u32, TranslateError> {
        let Some((bits, storage)) = self.narrow_int_info(ty) else {
            return Ok(val);
        };
        let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
        let st_id = self.spv_type_id(&st);
        let mask_s = self.const_int(storage, llvm_int_mask(bits));
        let mask = self.splat_scalar(mask_s, &st)?;
        self.builder
            .bitwise_and(st_id, None, val, mask)
            .map_err(|e| emit_err(format!("mask_narrow_int i{bits}: {e}")))
    }

    /// Sign-extend a narrow integer value (scalar or 2..=4 lane vector) from
    /// bit `llvm_bits - 1` across its full SPIR-V storage width (`storage`).
    pub(super) fn sext_narrow_int(&mut self, ty: TypeId, val: u32) -> Result<u32, TranslateError> {
        let Some((bits, storage)) = self.narrow_int_info(ty) else {
            return Ok(val);
        };
        let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
        let st_id = self.spv_type_id(&st);
        let shift_amt = u64::from(storage - bits);
        let shift_s = self.const_int(storage, shift_amt);
        let shift = self.splat_scalar(shift_s, &st)?;
        let shl = self
            .builder
            .shift_left_logical(st_id, None, val, shift)
            .map_err(|e| emit_err(format!("sext_narrow_int shl i{bits}: {e}")))?;
        self.builder
            .shift_right_arithmetic(st_id, None, shl, shift)
            .map_err(|e| emit_err(format!("sext_narrow_int ashr i{bits}: {e}")))
    }

    pub(super) fn const_int(&mut self, bits: u32, val: u64) -> u32 {
        if bits == 1 {
            return self.const_bool((val & 1) != 0);
        }
        let masked = val & llvm_int_mask(bits);
        match spv_storage_int_bits(bits) {
            Some(8) => self.const_u8(masked as u8),
            Some(16) => self.const_u16(masked as u16),
            Some(32) => self.const_u32(masked as u32),
            Some(64) => self.const_u64(masked),
            _ => self.const_u32(val as u32),
        }
    }

    pub(super) fn const_f16_bits(&mut self, bits: u16) -> u32 {
        if let Some(&id) = self.const_f16.get(&bits) {
            return id;
        }
        let ty = self.spv_type_id(&SpvType::Float(16));
        let id = self.builder.constant_bit32(ty, u32::from(bits));
        self.const_f16.insert(bits, id);
        id
    }

    pub(super) fn const_f32_bits(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.const_f32.get(&bits) {
            return id;
        }
        let ty = self.spv_type_id(&SpvType::f32());
        let id = self.builder.constant_bit32(ty, bits);
        self.const_f32.insert(bits, id);
        id
    }

    pub(super) fn const_f32(&mut self, val: f32) -> u32 {
        self.const_f32_bits(val.to_bits())
    }

    pub(super) fn const_null(&mut self, ty: &SpvType) -> u32 {
        if let Some(&id) = self.nulls.get(ty) {
            return id;
        }
        let ty_id = self.spv_type_id(ty);
        let id = self.builder.constant_null(ty_id);
        self.nulls.insert(ty.clone(), id);
        id
    }

    pub(super) fn undef(&mut self, ty: &SpvType) -> u32 {
        if let Some(&id) = self.undefs.get(ty) {
            return id;
        }
        let ty_id = self.spv_type_id(ty);
        let id = self.builder.id();
        self.builder
            .module_mut()
            .types_global_values
            .push(Instruction::new(Op::Undef, Some(ty_id), Some(id), vec![]));
        self.undefs.insert(ty.clone(), id);
        id
    }

    pub(super) fn splat_scalar(&mut self, scalar_id: u32, vec_ty: &SpvType) -> Result<u32, TranslateError> {
        let SpvType::Vector(_, lanes) = vec_ty else {
            return Ok(scalar_id);
        };
        let ty_id = self.spv_type_id(vec_ty);
        let comps = vec![scalar_id; *lanes as usize];
        self.builder
            .composite_construct(ty_id, None, comps)
            .map_err(|e| emit_err(format!("splat_scalar failed: {e}")))
    }

    pub(super) fn get_builtin_var(&mut self, builtin: BuiltIn) -> u32 {
        if let Some(&var) = self.builtins.get(&builtin) {
            return var;
        }
        let ty = match builtin {
            BuiltIn::GlobalInvocationId
            | BuiltIn::LocalInvocationId
            | BuiltIn::WorkgroupId
            | BuiltIn::NumWorkgroups => SpvType::v3u32(),
            BuiltIn::SubgroupSize
            | BuiltIn::SubgroupLocalInvocationId
            | BuiltIn::SubgroupId
            | BuiltIn::NumSubgroups => {
                self.require_capability(Capability::GroupNonUniform);
                SpvType::u32()
            }
            _ => SpvType::u32(),
        };
        let ptr_ty = self.ptr_type_id(StorageClass::Input, &ty);
        let var = self.builder.id();
        self.builder
            .module_mut()
            .types_global_values
            .push(Instruction::new(
                Op::Variable,
                Some(ptr_ty),
                Some(var),
                vec![SpvOp::StorageClass(StorageClass::Input)],
            ));
        self.builder
            .decorate(var, Decoration::BuiltIn, [SpvOp::BuiltIn(builtin)]);
        self.interface.push(var);
        self.builtins.insert(builtin, var);
        var
    }

    pub(super) fn load_pc_u64(&mut self, field_idx: u32) -> Result<u32, TranslateError> {
        let ptr_ty = self.ptr_type_id(StorageClass::PushConstant, &SpvType::u64());
        let u64_ty = self.spv_type_id(&SpvType::u64());
        let c_idx = self.const_u32(field_idx);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, self.pc_var, [c_idx])
            .map_err(|e| emit_err(format!("load_pc_u64 access_chain: {e}")))?;
        self.builder
            .load(u64_ty, None, ptr, None, [])
            .map_err(|e| emit_err(format!("load_pc_u64 load: {e}")))
    }

    pub(super) fn load_pc_grid_size(&mut self) -> Result<u32, TranslateError> {
        let ptr_ty = self.ptr_type_id(StorageClass::PushConstant, &SpvType::v3u32());
        let v3_ty = self.spv_type_id(&SpvType::v3u32());
        let c4 = self.const_u32(4);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, self.pc_var, [c4])
            .map_err(|e| emit_err(format!("load_pc_grid_size access_chain: {e}")))?;
        self.builder
            .load(v3_ty, None, ptr, None, [])
            .map_err(|e| emit_err(format!("load_pc_grid_size load: {e}")))
    }

    pub(super) fn load_pc_flags(&mut self) -> Result<u32, TranslateError> {
        let ptr_ty = self.ptr_type_id(StorageClass::PushConstant, &SpvType::u32());
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let c5 = self.const_u32(5);
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, self.pc_var, [c5])
            .map_err(|e| emit_err(format!("load_pc_flags access_chain: {e}")))?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|e| emit_err(format!("load_pc_flags load: {e}")))
    }

    /// Compute `effective_local_size.x` (`u32`) for `uses_sync` kernels under
    /// exact `dispatchThreads` (`flags & 1 != 0`).
    pub(super) fn compute_effective_local_size_x(&mut self) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let v3_ty = self.spv_type_id(&SpvType::v3u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let lx = self.local_size_spec_ids[0];
        if !self.plan.uses_sync {
            return Ok(lx);
        }
        let flags = self.load_pc_flags()?;
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let bit0 = self
            .builder
            .bitwise_and(u32_ty, None, flags, c1)
            .map_err(|e| emit_err(format!("eff_local_size and: {e}")))?;
        let is_exact = self
            .builder
            .i_not_equal(bool_ty, None, bit0, c0)
            .map_err(|e| emit_err(format!("eff_local_size ne: {e}")))?;

        let grid = self.load_pc_grid_size()?;
        let grid_x = self
            .builder
            .composite_extract(u32_ty, None, grid, [0])
            .map_err(|e| emit_err(format!("eff_local_size grid_x: {e}")))?;
        let wg_var = self.get_builtin_var(BuiltIn::WorkgroupId);
        let wg_vec = self
            .builder
            .load(v3_ty, None, wg_var, None, [])
            .map_err(|e| emit_err(format!("eff_local_size wg_id: {e}")))?;
        let wg_x = self
            .builder
            .composite_extract(u32_ty, None, wg_vec, [0])
            .map_err(|e| emit_err(format!("eff_local_size wg_x: {e}")))?;
        let base = self
            .builder
            .i_mul(u32_ty, None, wg_x, lx)
            .map_err(|e| emit_err(format!("eff_local_size base: {e}")))?;
        let gt = self
            .builder
            .u_greater_than(bool_ty, None, grid_x, base)
            .map_err(|e| emit_err(format!("eff_local_size gt: {e}")))?;
        let diff = self
            .builder
            .i_sub(u32_ty, None, grid_x, base)
            .map_err(|e| emit_err(format!("eff_local_size diff: {e}")))?;
        let rem = self
            .builder
            .select(u32_ty, None, gt, diff, c0)
            .map_err(|e| emit_err(format!("eff_local_size rem: {e}")))?;
        let clamped = self
            .builder
            .ext_inst(
                u32_ty,
                None,
                self.glsl_std_450,
                rspirv::spirv::GlslStd450Op::UMin as u32,
                [SpvOp::IdRef(lx), SpvOp::IdRef(rem)],
            )
            .map_err(|e| emit_err(format!("eff_local_size umin: {e}")))?;
        self.builder
            .select(u32_ty, None, is_exact, clamped, lx)
            .map_err(|e| emit_err(format!("eff_local_size select: {e}")))
    }

    fn emit_entry_wrapper(
        &mut self,
        kernel_ctx: &FuncContext,
        kernel_func: &PsbFunction,
    ) -> Result<u32, TranslateError> {
        let void_ty = self.spv_type_id(&SpvType::Void);
        let fn_ty = self.fn_type_id(&SpvType::Void, &[]);
        let entry_id = self
            .builder
            .begin_function(void_ty, None, FunctionControl::NONE, fn_ty)
            .map_err(|e| emit_err(format!("entry begin_function: {e}")))?;
        let _entry_bb = self
            .builder
            .begin_block(None)
            .map_err(|e| emit_err(format!("entry begin_block: {e}")))?;

        let kernel_spv_id = self.func_ids[kernel_ctx];

        if !self.plan.uses_sync {
            // Exact `dispatchThreads` bounds guard: skip invocation if
            // `(flags & 1) != 0 && any(gid >= grid_size)`.
            let u32_ty = self.spv_type_id(&SpvType::u32());
            let v3_ty = self.spv_type_id(&SpvType::v3u32());
            let bool_ty = self.spv_type_id(&SpvType::Bool);
            let bvec3_ty = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::Bool), 3));
            let c0 = self.const_u32(0);
            let c1 = self.const_u32(1);

            let flags = self.load_pc_flags()?;
            let bit0 = self
                .builder
                .bitwise_and(u32_ty, None, flags, c1)
                .map_err(|e| emit_err(format!("guard and: {e}")))?;
            let is_exact = self
                .builder
                .i_not_equal(bool_ty, None, bit0, c0)
                .map_err(|e| emit_err(format!("guard ne: {e}")))?;
            let grid = self.load_pc_grid_size()?;
            let gid_var = self.get_builtin_var(BuiltIn::GlobalInvocationId);
            let gid = self
                .builder
                .load(v3_ty, None, gid_var, None, [])
                .map_err(|e| emit_err(format!("guard gid: {e}")))?;
            let cmp = self
                .builder
                .u_greater_than_equal(bvec3_ty, None, gid, grid)
                .map_err(|e| emit_err(format!("guard ge: {e}")))?;
            let any_oob = self
                .builder
                .any(bool_ty, None, cmp)
                .map_err(|e| emit_err(format!("guard any: {e}")))?;
            let skip = self
                .builder
                .logical_and(bool_ty, None, is_exact, any_oob)
                .map_err(|e| emit_err(format!("guard logical_and: {e}")))?;

            let body_bb = self.builder.id();
            let exit_bb = self.builder.id();
            self.builder
                .selection_merge(exit_bb, SelectionControl::NONE)
                .map_err(|e| emit_err(format!("guard selection_merge: {e}")))?;
            self.builder
                .branch_conditional(skip, exit_bb, body_bb, [])
                .map_err(|e| emit_err(format!("guard branch_cond: {e}")))?;

            self.builder
                .begin_block(Some(body_bb))
                .map_err(|e| emit_err(format!("guard body_bb: {e}")))?;
            let call_args = self.build_kernel_call_args(kernel_func)?;
            self.builder
                .function_call(void_ty, None, kernel_spv_id, call_args)
                .map_err(|e| emit_err(format!("entry call: {e}")))?;
            self.builder
                .branch(exit_bb)
                .map_err(|e| emit_err(format!("guard br exit: {e}")))?;

            self.builder
                .begin_block(Some(exit_bb))
                .map_err(|e| emit_err(format!("guard exit_bb: {e}")))?;
            self.builder
                .ret()
                .map_err(|e| emit_err(format!("entry ret: {e}")))?;
        } else {
            // Barrier/ballot kernel: keep all invocations active across barriers.
            let call_args = self.build_kernel_call_args(kernel_func)?;
            self.builder
                .function_call(void_ty, None, kernel_spv_id, call_args)
                .map_err(|e| emit_err(format!("entry call: {e}")))?;
            self.builder
                .ret()
                .map_err(|e| emit_err(format!("entry ret: {e}")))?;
        }

        self.builder
            .end_function()
            .map_err(|e| emit_err(format!("entry end_function: {e}")))?;
        Ok(entry_id)
    }

    fn build_kernel_call_args(&mut self, kernel_func: &PsbFunction) -> Result<Vec<u32>, TranslateError> {
        // Extract `[[buffer(N)]]` and `[[thread_position_in_grid]]` etc.
        // annotations emitted by Clang as `llvm.var.annotation` calls in the
        // entry block (preserving parameter declaration order).
        let mut buffer_slots: Vec<u32> = Vec::new();
        let mut builtin_names: Vec<String> = Vec::new();
        if let Some(entry_bb) = kernel_func.blocks.first() {
            for inst in &entry_bb.insts {
                let InstKind::Call {
                    callee: Callee::Direct(fid),
                    args,
                    ..
                } = &inst.kind
                else {
                    continue;
                };
                if !self.module.func(*fid).name.starts_with("llvm.var.annotation") {
                    continue;
                }
                let Some(annot_gid) = args
                    .get(1)
                    .and_then(Operand::as_const)
                    .and_then(Constant::base_global)
                else {
                    continue;
                };
                let Some(annot_init) = &self.module.global(annot_gid).initializer else {
                    continue;
                };
                let Some(annot) = super::decode::constant_to_cstr(annot_init) else {
                    continue;
                };
                if let Some(rest) = annot.strip_prefix("msl:buffer:") {
                    if let Ok(slot) = rest.parse::<u32>() {
                        buffer_slots.push(slot);
                    }
                } else if let Some(bname) = annot.strip_prefix("msl:builtin:") {
                    builtin_names.push(bname.to_owned());
                }
            }
        }

        // Collect which parameter SSA values are actually referenced in the
        // kernel body so unused Cycles macro builtin parameters (e.g. subgroup
        // builtins on simple kernels) don't spuriously pull in capabilities.
        let mut used_values: HashSet<ValueId> = HashSet::new();
        for bb in &kernel_func.blocks {
            for inst in &bb.insts {
                inst.kind.visit_operands(|op| {
                    if let Operand::Value(v) = op {
                        used_values.insert(*v);
                    }
                });
            }
            bb.term.visit_operands(|op| {
                if let Operand::Value(v) = op {
                    used_values.insert(*v);
                }
            });
        }

        let total_dev_ptrs = kernel_func
            .params
            .iter()
            .filter(|p| matches!(self.module.ty(p.ty), LlvmType::Pointer { addrspace } if *addrspace != 3))
            .count();
        let use_explicit_buf_slots = buffer_slots.len() == total_dev_ptrs;

        let mut args = Vec::with_capacity(kernel_func.params.len());
        let mut ptr_idx = 0usize;
        let mut scalar_idx = 0usize;
        for p in &kernel_func.params {
            match self.module.ty(p.ty) {
                LlvmType::Pointer { addrspace: 3 } => {
                    args.push(self.const_u32(0));
                }
                LlvmType::Pointer { .. } => {
                    let slot = if use_explicit_buf_slots {
                        buffer_slots[ptr_idx]
                    } else {
                        ptr_idx as u32
                    };
                    if slot < 4 {
                        args.push(self.load_pc_u64(slot)?);
                    } else {
                        args.push(self.const_u64(0));
                    }
                    ptr_idx += 1;
                }
                _ => {
                    let bname = builtin_names.get(scalar_idx).map(String::as_str);
                    scalar_idx += 1;
                    if let Some(bname) = bname
                        && used_values.contains(&p.value)
                    {
                        args.push(self.emit_external_builtin_load(bname, p.ty)?);
                    } else {
                        let st = self.lower_llvm_type(p.ty, Provenance::Unknown)?;
                        args.push(self.const_null(&st));
                    }
                }
            }
        }
        Ok(args)
    }

    fn emit_function(
        &mut self,
        ctx: &FuncContext,
        func: &PsbFunction,
        cfg: &super::structurize::StructurizedCfg,
    ) -> Result<(), TranslateError> {
        let fp = self
            .all_provs
            .get(ctx)
            .ok_or_else(|| emit_err(format!("missing provenance for context {:?}", ctx)))?;
        let scratch = &self.plan.scratch.per_context[ctx];

        let ret_spv_ty = self.lower_llvm_type(func.ret_ty, fp.return_prov)?;
        let mut param_spv_tys = Vec::with_capacity(func.params.len());
        for (pi, p) in func.params.iter().enumerate() {
            let pp = ctx.param_provs.get(pi).copied().unwrap_or(Provenance::Unknown);
            param_spv_tys.push(self.lower_llvm_type(p.ty, pp)?);
        }

        let spv_fn_id = self.func_ids[ctx];
        let ret_ty_id = self.spv_type_id(&ret_spv_ty);
        let fn_ty_id = self.fn_type_id(&ret_spv_ty, &param_spv_tys);

        self.builder
            .begin_function(ret_ty_id, Some(spv_fn_id), FunctionControl::NONE, fn_ty_id)
            .map_err(|e| emit_err(format!("begin_function {}: {e}", func.name)))?;

        let mut fn_ctx = FnEmitCtx {
            ctx,
            func,
            prov: fp,
            scratch,
            values: HashMap::with_capacity(func.values.len()),
            typed_locals: HashMap::new(),
            block_entry_labels: HashMap::with_capacity(func.blocks.len()),
            block_exit_labels: HashMap::with_capacity(func.blocks.len()),
            current_spv_block: 0,
            pending_phis: Vec::new(),
        };

        for (p, p_ty) in func.params.iter().zip(&param_spv_tys) {
            let p_ty_id = self.spv_type_id(p_ty);
            let pid = self
                .builder
                .function_parameter(p_ty_id)
                .map_err(|e| emit_err(format!("function_parameter {}: {e}", func.name)))?;
            fn_ctx.values.insert(p.value, pid);
        }

        // Pre-allocate SPIR-V label IDs for every block in emission order.
        for &bid in &cfg.order {
            let lbl = self.builder.id();
            fn_ctx.block_entry_labels.insert(bid, lbl);
        }

        // Pre-allocate SPIR-V result IDs for all `Phi` instructions so forward
        // references across loop back-edges resolve cleanly.
        for &bid in &cfg.order {
            let bb = &func.blocks[bid.0 as usize];
            for inst in &bb.insts {
                if let (Some(res), InstKind::Phi { .. }) = (inst.result, &inst.kind) {
                    let id = self.builder.id();
                    fn_ctx.values.insert(res, id);
                }
            }
        }

        // Count SSA uses across the function so same-block single-use
        // `contract` `FMul` + `FAdd` pairs can fuse directly into
        // `GLSL.std.450 Fma` without leaving a dead `OpFMul`.
        let mut use_counts = vec![0u32; func.values.len()];
        for &bid in &cfg.order {
            let bb = &func.blocks[bid.0 as usize];
            for inst in &bb.insts {
                inst.kind.visit_operands(|op| {
                    if let Operand::Value(v) = op
                        && let Some(cnt) = use_counts.get_mut(v.0 as usize)
                    {
                        *cnt = cnt.saturating_add(1);
                    }
                });
            }
            bb.term.visit_operands(|op| {
                if let Operand::Value(v) = op
                    && let Some(cnt) = use_counts.get_mut(v.0 as usize)
                {
                    *cnt = cnt.saturating_add(1);
                }
            });
        }

        // Emit blocks in valid reverse post-order.
        for (ord_idx, &bid) in cfg.order.iter().enumerate() {
            let entry_lbl = fn_ctx.block_entry_labels[&bid];
            self.builder
                .begin_block(Some(entry_lbl))
                .map_err(|e| emit_err(format!("begin_block bb{}: {e}", bid.0)))?;
            fn_ctx.current_spv_block = entry_lbl;

            // On entry block, declare all `TypedLocal` OpVariables first (SPIR-V
            // requires every Function OpVariable at the top of the entry block!).
            if ord_idx == 0 {
                for b in &func.blocks {
                    for inst in &b.insts {
                        if let (
                            Some(res),
                            InstKind::Alloca {
                                elem_ty,
                                count,
                                addrspace,
                                ..
                            },
                        ) = (inst.result, &inst.kind)
                            && *addrspace != 3
                            && !alloca_uses_scratch(self.module, res, *elem_ty, count, Some(fp))
                        {
                            let elem_spv = self.lower_llvm_type(*elem_ty, Provenance::Unknown)?;
                            let ptr_ty_id = self.ptr_type_id(StorageClass::Function, &elem_spv);
                            let var = self.builder.variable(
                                ptr_ty_id,
                                None,
                                StorageClass::Function,
                                None,
                            );
                            fn_ctx.typed_locals.insert(res, (var, elem_spv));
                        }
                    }
                }
            }

            let bb = &func.blocks[bid.0 as usize];

            // Emit Phi placeholders first (operands patched after all blocks finish).
            for inst in &bb.insts {
                if let (Some(res), InstKind::Phi { ty, incoming }) = (inst.result, &inst.kind) {
                    let p = fp.value_prov.get(&res).copied().unwrap_or(Provenance::Unknown);
                    let spv_ty = self.lower_llvm_type(*ty, p)?;
                    let spv_ty_id = self.spv_type_id(&spv_ty);
                    let res_id = fn_ctx.values[&res];
                    self.builder
                        .phi(spv_ty_id, Some(res_id), std::iter::empty::<(u32, u32)>())
                        .map_err(|e| emit_err(format!("phi placeholder: {e}")))?;
                    fn_ctx
                        .pending_phis
                        .push((res_id, spv_ty, incoming.clone(), *ty, p));
                }
            }

            // Detect same-block single-use `AllowContract` (`1 << 5`)
            // `FAdd(FMul(a, b), c)` / `FAdd(c, FMul(a, b))` pairs to emit
            // `GLSL.std.450 Fma(a, b, c)` directly.
            const FMF_CONTRACT: u32 = 1 << 5;
            let mut block_contract_fmul: HashMap<ValueId, (Operand, Operand)> = HashMap::new();
            let mut skip_fmul: HashSet<ValueId> = HashSet::new();
            let mut fused_fma: HashMap<ValueId, (TypeId, Operand, Operand, Operand)> =
                HashMap::new();
            for inst in &bb.insts {
                let Some(res) = inst.result else { continue };
                match &inst.kind {
                    InstKind::BinOp {
                        op: BinOp::FMul,
                        lhs,
                        rhs,
                        flags,
                        ..
                    } if (*flags & FMF_CONTRACT) != 0
                        && use_counts.get(res.0 as usize).copied().unwrap_or(0) == 1 =>
                    {
                        block_contract_fmul.insert(res, (lhs.clone(), rhs.clone()));
                    }
                    InstKind::BinOp {
                        op: BinOp::FAdd,
                        ty,
                        lhs,
                        rhs,
                        flags,
                    } if (*flags & FMF_CONTRACT) != 0 => {
                        if let Operand::Value(lv) = lhs
                            && let Some((a, b)) = block_contract_fmul.remove(lv)
                        {
                            skip_fmul.insert(*lv);
                            fused_fma.insert(res, (*ty, a, b, rhs.clone()));
                        } else if let Operand::Value(rv) = rhs
                            && let Some((a, b)) = block_contract_fmul.remove(rv)
                        {
                            skip_fmul.insert(*rv);
                            fused_fma.insert(res, (*ty, a, b, lhs.clone()));
                        }
                    }
                    _ => {}
                }
            }

            // Emit non-Phi instructions.
            for inst in &bb.insts {
                if matches!(inst.kind, InstKind::Phi { .. }) {
                    continue;
                }
                if let Some(res) = inst.result {
                    if skip_fmul.contains(&res) {
                        continue;
                    }
                    if let Some((ty, a, b, c)) = fused_fma.get(&res) {
                        let st = self.lower_llvm_type(*ty, Provenance::Unknown)?;
                        let st_id = self.spv_type_id(&st);
                        let a_id = self.emit_operand(&fn_ctx, a, Provenance::Unknown)?;
                        let b_id = self.emit_operand(&fn_ctx, b, Provenance::Unknown)?;
                        let c_id = self.emit_operand(&fn_ctx, c, Provenance::Unknown)?;
                        let fma_id = self
                            .builder
                            .ext_inst(
                                st_id,
                                None,
                                self.glsl_std_450,
                                rspirv::spirv::GlslStd450Op::Fma as u32,
                                [SpvOp::IdRef(a_id), SpvOp::IdRef(b_id), SpvOp::IdRef(c_id)],
                            )
                            .map_err(|e| emit_err(format!("contract Fma: {e}")))?;
                        fn_ctx.values.insert(res, fma_id);
                        continue;
                    }
                }
                self.emit_inst(&mut fn_ctx, inst)?;
            }

            // Pre-evaluate terminator operands (including any `u_convert` for
            // narrow `Switch` selectors) BEFORE emitting `OpSelectionMerge` /
            // `OpLoopMerge`, because SPIR-V requires a merge instruction to be
            // the second-to-last instruction in its block, immediately
            // preceding `OpBranch` / `OpBranchConditional` / `OpSwitch`.
            let prepared_term = self.prepare_terminator(&mut fn_ctx, &bb.term, &ret_spv_ty)?;

            // Record the actual exit SPIR-V block label BEFORE emitting the
            // terminator (which may have been shifted by mid-block splits).
            let exit_lbl = fn_ctx.current_spv_block;
            fn_ctx.block_exit_labels.insert(bid, exit_lbl);

            // Emit structured merge instruction if this block is a header.
            if let Some(&merge) = cfg.merges.get(&bid) {
                match merge {
                    StructuredMerge::Selection { merge: m } => {
                        let m_lbl = fn_ctx.block_entry_labels[&m];
                        self.builder
                            .selection_merge(m_lbl, SelectionControl::NONE)
                            .map_err(|e| emit_err(format!("selection_merge: {e}")))?;
                    }
                    StructuredMerge::Loop {
                        merge: m,
                        continue_target: c,
                    } => {
                        if exit_lbl != entry_lbl {
                            return Err(emit_err(format!(
                                "loop header bb{} in {} split across SPIR-V blocks (%{} -> %{})",
                                bid.0, func.name, entry_lbl, exit_lbl
                            )));
                        }
                        let m_lbl = fn_ctx.block_entry_labels[&m];
                        let c_lbl = fn_ctx.block_entry_labels[&c];
                        // Mark loops that call user functions (including
                        // `merge_calls` state-machine dispatchers) or exceed
                        // 200 IR instructions as `DONT_UNROLL`: Clang `-O2`
                        // has already unrolled profitable small loops, and
                        // letting Mesa's `nir_opt_loop_unroll` unroll merged
                        // call dispatchers or giant SVM loops duplicates huge
                        // subtrees and triggers multi-GB compile blowups in
                        // `nir_rematerialize_derefs_in_use_blocks_impl`.
                        let loop_ctrl = if loop_should_dont_unroll(func, self.module, bid, m) {
                            LoopControl::DONT_UNROLL
                        } else {
                            LoopControl::NONE
                        };
                        self.builder
                            .loop_merge(m_lbl, c_lbl, loop_ctrl, [])
                            .map_err(|e| emit_err(format!("loop_merge: {e}")))?;
                    }
                }
            }

            // Emit terminator (zero non-terminator instructions emitted here).
            self.emit_prepared_terminator(&fn_ctx, prepared_term)?;
        }

        // Patch all OpPhi instructions with resolved `(value_id, pred_exit_label)`.
        self.patch_phis(&mut fn_ctx)?;

        self.builder
            .end_function()
            .map_err(|e| emit_err(format!("end_function {}: {e}", func.name)))?;
        Ok(())
    }

    fn prepare_terminator(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        term: &Terminator,
        ret_spv_ty: &SpvType,
    ) -> Result<PreparedTerminator, TranslateError> {
        Ok(match term {
            Terminator::Ret(None) => PreparedTerminator::RetVoid,
            Terminator::Ret(Some(op)) => {
                let val = self.emit_operand(fn_ctx, op, fn_ctx.prov.return_prov)?;
                let coerced = self.coerce_for_return(val, op, fn_ctx, ret_spv_ty)?;
                PreparedTerminator::RetValue(coerced)
            }
            Terminator::Br(target) => PreparedTerminator::Br(*target),
            Terminator::CondBr {
                cond,
                true_bb,
                false_bb,
            } => {
                let c_id = self.emit_operand(fn_ctx, cond, Provenance::Unknown)?;
                PreparedTerminator::CondBr {
                    cond_id: c_id,
                    true_bb: *true_bb,
                    false_bb: *false_bb,
                }
            }
            Terminator::Switch {
                cond,
                default_bb,
                cases,
            } => {
                let mut sel_id = self.emit_operand(fn_ctx, cond, Provenance::Unknown)?;
                let cond_ty_opt = cond.ty(fn_ctx.func);
                let cond_bits = cond_ty_opt
                    .map(|t| match self.module.ty(t) {
                        LlvmType::Integer(b) => *b,
                        _ => 32,
                    })
                    .unwrap_or(32);
                if let Some(cond_ty) = cond_ty_opt {
                    sel_id = self.mask_narrow_int(cond_ty, sel_id)?;
                }
                // Promote narrow integer selectors (`i1`..`i16`) to `u32` BEFORE
                // `OpSelectionMerge` so literal case values match cleanly in
                // SPIR-V and `OpSelectionMerge` immediately precedes `OpSwitch`.
                let storage_bits = spv_storage_int_bits(cond_bits).unwrap_or(32);
                let switch_bits = if cond_bits == 1 {
                    let u32_ty = self.spv_type_id(&SpvType::u32());
                    let c1 = self.const_u32(1);
                    let c0 = self.const_u32(0);
                    sel_id = self
                        .builder
                        .select(u32_ty, None, sel_id, c1, c0)
                        .map_err(|e| emit_err(format!("switch i1 select: {e}")))?;
                    32
                } else if storage_bits < 32 {
                    let u32_ty = self.spv_type_id(&SpvType::u32());
                    sel_id = self
                        .builder
                        .u_convert(u32_ty, None, sel_id)
                        .map_err(|e| emit_err(format!("switch u_convert: {e}")))?;
                    32
                } else {
                    storage_bits
                };
                let mask = llvm_int_mask(cond_bits);
                let mut targets: Vec<(SpvOp, BlockId)> = Vec::with_capacity(cases.len());
                for &(lit, bb) in cases {
                    let masked_lit = (lit as u64) & mask;
                    let op = if switch_bits == 64 {
                        SpvOp::LiteralBit64(masked_lit)
                    } else {
                        SpvOp::LiteralBit32(masked_lit as u32)
                    };
                    targets.push((op, bb));
                }
                PreparedTerminator::Switch {
                    sel_id,
                    default_bb: *default_bb,
                    targets,
                }
            }
            Terminator::Unreachable => PreparedTerminator::Unreachable,
        })
    }

    fn emit_prepared_terminator(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        term: PreparedTerminator,
    ) -> Result<(), TranslateError> {
        match term {
            PreparedTerminator::RetVoid => {
                self.builder
                    .ret()
                    .map_err(|e| emit_err(format!("ret: {e}")))?;
            }
            PreparedTerminator::RetValue(coerced) => {
                self.builder
                    .ret_value(coerced)
                    .map_err(|e| emit_err(format!("ret_value: {e}")))?;
            }
            PreparedTerminator::Br(target) => {
                let lbl = fn_ctx.block_entry_labels[&target];
                self.builder
                    .branch(lbl)
                    .map_err(|e| emit_err(format!("branch: {e}")))?;
            }
            PreparedTerminator::CondBr {
                cond_id,
                true_bb,
                false_bb,
            } => {
                let t_lbl = fn_ctx.block_entry_labels[&true_bb];
                let f_lbl = fn_ctx.block_entry_labels[&false_bb];
                self.builder
                    .branch_conditional(cond_id, t_lbl, f_lbl, [])
                    .map_err(|e| emit_err(format!("branch_conditional: {e}")))?;
            }
            PreparedTerminator::Switch {
                sel_id,
                default_bb,
                targets,
            } => {
                let def_lbl = fn_ctx.block_entry_labels[&default_bb];
                let spv_targets: Vec<(SpvOp, u32)> = targets
                    .into_iter()
                    .map(|(lit, bb)| (lit, fn_ctx.block_entry_labels[&bb]))
                    .collect();
                self.builder
                    .switch(sel_id, def_lbl, spv_targets)
                    .map_err(|e| emit_err(format!("switch: {e}")))?;
            }
            PreparedTerminator::Unreachable => {
                self.builder
                    .unreachable()
                    .map_err(|e| emit_err(format!("unreachable: {e}")))?;
            }
        }
        Ok(())
    }

    fn coerce_for_return(
        &mut self,
        val: u32,
        op: &Operand,
        fn_ctx: &FnEmitCtx<'_>,
        ret_spv_ty: &SpvType,
    ) -> Result<u32, TranslateError> {
        let Some(op_ty) = op.ty(fn_ctx.func) else {
            return Ok(val);
        };
        let op_prov = if self.module.ty(op_ty).is_pointer() {
            ptr_prov(self.module, op, fn_ctx.prov)
        } else {
            Provenance::Unknown
        };
        let src_ty = self.lower_llvm_type(op_ty, op_prov)?;
        if src_ty == *ret_spv_ty {
            return Ok(val);
        }
        match (&src_ty, ret_spv_ty) {
            (SpvType::Int(32), SpvType::Int(64)) => {
                let u64_ty = self.spv_type_id(&SpvType::u64());
                self.builder
                    .u_convert(u64_ty, None, val)
                    .map_err(|e| emit_err(format!("coerce_for_return u32->u64: {e}")))
            }
            (SpvType::Int(64), SpvType::Int(32)) => {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                self.builder
                    .u_convert(u32_ty, None, val)
                    .map_err(|e| emit_err(format!("coerce_for_return u64->u32: {e}")))
            }
            _ => Ok(val),
        }
    }

    fn patch_phis(&mut self, fn_ctx: &mut FnEmitCtx<'_>) -> Result<(), TranslateError> {
        let pending = std::mem::take(&mut fn_ctx.pending_phis);
        let mut patches: HashMap<u32, Vec<SpvOp>> = HashMap::with_capacity(pending.len());
        for (phi_id, spv_ty, incoming, _llvm_ty, prov) in pending {
            let mut ops = Vec::with_capacity(incoming.len() * 2);
            for (op, inc_bb) in incoming {
                let Some(&pred_exit_lbl) = fn_ctx.block_exit_labels.get(&inc_bb) else {
                    continue;
                };
                let val_id = match &op {
                    Operand::Value(v) => match fn_ctx.values.get(v) {
                        Some(&id) => id,
                        None => self.undef(&spv_ty),
                    },
                    Operand::Const(c) => self.emit_constant(c, prov)?,
                    Operand::Metadata => self.undef(&spv_ty),
                };
                ops.push(SpvOp::IdRef(val_id));
                ops.push(SpvOp::IdRef(pred_exit_lbl));
            }
            patches.insert(phi_id, ops);
        }

        if patches.is_empty() {
            return Ok(());
        }

        // Update the `OpPhi` instructions inside the last function being built.
        if let Some(func_dr) = self.builder.module_mut().functions.last_mut() {
            for bb in &mut func_dr.blocks {
                for inst in &mut bb.instructions {
                    if inst.class.opcode == Op::Phi
                        && let Some(rid) = inst.result_id
                        && let Some(ops) = patches.remove(&rid)
                    {
                        inst.operands = ops;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_operand(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        op: &Operand,
        expected_ptr_prov: Provenance,
    ) -> Result<u32, TranslateError> {
        match op {
            Operand::Value(v) => {
                if let Some(&id) = fn_ctx.values.get(v) {
                    return Ok(id);
                }
                let ty = fn_ctx.func.value_ty(*v);
                let p = fn_ctx
                    .prov
                    .value_prov
                    .get(v)
                    .copied()
                    .unwrap_or(expected_ptr_prov);
                let st = self.lower_llvm_type(ty, p)?;
                Ok(self.undef(&st))
            }
            Operand::Const(c) => self.emit_constant(c, expected_ptr_prov),
            Operand::Metadata => Ok(self.const_u32(0)),
        }
    }

    pub(super) fn emit_constant(
        &mut self,
        c: &Constant,
        expected_ptr_prov: Provenance,
    ) -> Result<u32, TranslateError> {
        let ty = c.ty();
        match c {
            Constant::Null(_) => {
                let p = if self.module.ty(ty).is_pointer() {
                    expected_ptr_prov
                } else {
                    Provenance::Unknown
                };
                let st = self.lower_llvm_type(ty, p)?;
                Ok(self.const_null(&st))
            }
            Constant::Undef(_) | Constant::Poison(_) => {
                let p = if self.module.ty(ty).is_pointer() {
                    expected_ptr_prov
                } else {
                    Provenance::Unknown
                };
                let st = self.lower_llvm_type(ty, p)?;
                Ok(self.undef(&st))
            }
            Constant::Int { value, .. } => match self.module.ty(ty).clone() {
                LlvmType::Integer(bits) => Ok(self.const_int(bits, *value as u64)),
                LlvmType::Vector { elem, lanes: 1 } => {
                    Ok(self.emit_raw_scalar_const(elem, *value as u64))
                }
                LlvmType::Vector { elem, lanes } if lanes <= 4 => {
                    let scalar = self.emit_raw_scalar_const(elem, *value as u64);
                    let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                    let st_id = self.spv_type_id(&st);
                    Ok(self
                        .builder
                        .constant_composite(st_id, vec![scalar; lanes as usize]))
                }
                LlvmType::Vector { elem, lanes } => {
                    let expanded = Constant::Aggregate {
                        ty,
                        elements: vec![
                            Constant::Int {
                                ty: elem,
                                value: *value,
                            };
                            lanes as usize
                        ],
                    };
                    self.emit_wide_vector_const(&expanded, ty, elem, lanes)
                }
                _ => Ok(self.const_u32(*value as u32)),
            },
            Constant::Float { bits, .. } => match self.module.ty(ty).clone() {
                LlvmType::Half => Ok(self.const_f16_bits(*bits as u16)),
                LlvmType::Float => Ok(self.const_f32_bits(*bits as u32)),
                LlvmType::Double => {
                    let f = f64::from_bits(*bits) as f32;
                    Ok(self.const_f32(f))
                }
                LlvmType::Vector { elem, lanes: 1 } => {
                    Ok(self.emit_raw_scalar_const(elem, *bits))
                }
                LlvmType::Vector { elem, lanes } if lanes <= 4 => {
                    let scalar = self.emit_raw_scalar_const(elem, *bits);
                    let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                    let st_id = self.spv_type_id(&st);
                    Ok(self
                        .builder
                        .constant_composite(st_id, vec![scalar; lanes as usize]))
                }
                LlvmType::Vector { elem, lanes } => {
                    let expanded = Constant::Aggregate {
                        ty,
                        elements: vec![Constant::Float { ty: elem, bits: *bits }; lanes as usize],
                    };
                    self.emit_wide_vector_const(&expanded, ty, elem, lanes)
                }
                _ => Ok(self.const_f32_bits(*bits as u32)),
            },
            Constant::GlobalRef { global, .. } => {
                if let Some(&byte_off) = self.plan.const_global_offsets.get(global) {
                    Ok(self.const_u32(byte_off))
                } else {
                    Ok(self.const_u32(0))
                }
            }
            Constant::FuncRef { .. } => Ok(self.const_u64(0)),
            Constant::Aggregate { elements, .. } => {
                match self.module.ty(ty) {
                    LlvmType::Vector { lanes: 1, .. } => {
                        return self.emit_constant(&elements[0], Provenance::Unknown);
                    }
                    LlvmType::Vector { elem, lanes } if *lanes > 4 => {
                        return self.emit_wide_vector_const(c, ty, *elem, *lanes);
                    }
                    _ => {}
                }
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                let st_id = self.spv_type_id(&st);
                let mut ids = Vec::with_capacity(elements.len());
                for e in elements {
                    let ep = if self.module.ty(e.ty()).is_pointer() {
                        Provenance::Psb
                    } else {
                        Provenance::Unknown
                    };
                    ids.push(self.emit_constant(e, ep)?);
                }
                Ok(self.builder.constant_composite(st_id, ids))
            }
            Constant::Data { elements, .. } => match self.module.ty(ty) {
                LlvmType::Vector { elem, lanes: 1 } => {
                    let e = elements.first().copied().unwrap_or(0);
                    Ok(self.emit_raw_scalar_const(*elem, e))
                }
                LlvmType::Vector { elem, lanes } if *lanes > 4 => {
                    self.emit_wide_vector_const(c, ty, *elem, *lanes)
                }
                LlvmType::Vector { elem, .. } | LlvmType::Array { elem, .. } => {
                    let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                    let st_id = self.spv_type_id(&st);
                    let ids: Vec<u32> = elements
                        .iter()
                        .map(|&raw| self.emit_raw_scalar_const(*elem, raw))
                        .collect();
                    Ok(self.builder.constant_composite(st_id, ids))
                }
                _ => Ok(self.const_u32(0)),
            },
            Constant::Bytes { data, .. } => match self.module.ty(ty) {
                LlvmType::Vector { elem, lanes } if *lanes > 4 => {
                    self.emit_wide_vector_const(c, ty, *elem, *lanes)
                }
                _ => {
                    let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                    let st_id = self.spv_type_id(&st);
                    let ids: Vec<u32> = data.iter().map(|&b| self.const_u8(b)).collect();
                    Ok(self.builder.constant_composite(st_id, ids))
                }
            },
            Constant::ConstGep {
                elem_ty,
                base,
                indices,
                ..
            } => {
                let p = const_ptr_prov(self.module, c);
                let eff_p = if p != Provenance::Unknown {
                    p
                } else if expected_ptr_prov != Provenance::Unknown {
                    expected_ptr_prov
                } else if matches!(self.module.ty(ty), LlvmType::Pointer { addrspace: 3 }) {
                    Provenance::Workgroup
                } else {
                    Provenance::Psb
                };
                let base_id = self.emit_constant(base, eff_p)?;
                let byte_off = memory::compute_const_gep_bytes(self.module, *elem_ty, indices);
                if byte_off == 0 {
                    return Ok(base_id);
                }
                match eff_p {
                    Provenance::Psb => {
                        let u64_ty = self.spv_type_id(&SpvType::u64());
                        let off_id = self.const_u64(byte_off as u64);
                        self.builder
                            .i_add(u64_ty, None, base_id, off_id)
                            .map_err(|e| emit_err(format!("ConstGep psb add: {e}")))
                    }
                    _ => {
                        let u32_ty = self.spv_type_id(&SpvType::u32());
                        let off_id = self.const_u32(byte_off as u32);
                        self.builder
                            .i_add(u32_ty, None, base_id, off_id)
                            .map_err(|e| emit_err(format!("ConstGep u32 add: {e}")))
                    }
                }
            }
            Constant::ConstCast { op, val, .. } => {
                let src_prov = const_ptr_prov(self.module, val);
                let src_id = self.emit_constant(val, src_prov)?;
                self.emit_cast_ids(*op, val.ty(), ty, src_id, src_prov, expected_ptr_prov)
            }
            Constant::ConstBinOp { op, lhs, rhs, .. } => {
                let l = self.emit_constant(lhs, Provenance::Unknown)?;
                let r = self.emit_constant(rhs, Provenance::Unknown)?;
                self.emit_binop_ids(*op, ty, l, r)
            }
            Constant::ConstUnOp { op, val, .. } => {
                let v = self.emit_constant(val, Provenance::Unknown)?;
                self.emit_unop_ids(*op, ty, v)
            }
        }
    }

    fn emit_raw_scalar_const(&mut self, elem: TypeId, raw: u64) -> u32 {
        match self.module.ty(elem) {
            LlvmType::Integer(bits) => self.const_int(*bits, raw),
            LlvmType::Half => self.const_f16_bits(raw as u16),
            LlvmType::Float => self.const_f32_bits(raw as u32),
            LlvmType::Double => self.const_f32(f64::from_bits(raw) as f32),
            _ => self.const_u32(raw as u32),
        }
    }

    fn emit_wide_vector_const(
        &mut self,
        c: &Constant,
        ty: TypeId,
        _elem: TypeId,
        _lanes: u32,
    ) -> Result<u32, TranslateError> {
        let mut bytes = Vec::new();
        memory::serialize_constant_bytes(self.module, c, ty, &mut bytes);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&ch| u32::from_le_bytes(ch))
            .collect();
        let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
        if words.len() == 1 {
            return Ok(self.const_u32(words[0]));
        }
        let st_id = self.spv_type_id(&st);
        let ids: Vec<u32> = words.into_iter().map(|w| self.const_u32(w)).collect();
        Ok(self.builder.constant_composite(st_id, ids))
    }
}

/// Decide whether a structured loop starting at `header` (merging at `merge`)
/// should carry `OpLoopMerge ... DontUnroll`.
///
/// Any loop containing a direct call to a defined helper function (which
/// includes every `merge_calls` state-machine dispatcher loop) or exceeding
/// 200 IR instructions must not be unrolled by Mesa's `nir_opt_loop_unroll`:
/// Clang `-O2` already unrolled profitable small loops, whereas unrolling a
/// call dispatcher or huge SVM loop undoes call-site merging and triggers
/// multi-GB compile blowups in `nir_rematerialize_derefs_in_use_blocks_impl`.
fn loop_should_dont_unroll(
    func: &PsbFunction,
    module: &PsbModule,
    header: BlockId,
    merge: BlockId,
) -> bool {
    const MAX_UNROLLABLE_LOOP_INSTS: usize = 1_000;
    let mut visited: HashSet<BlockId> = HashSet::new();
    let mut stack: Vec<BlockId> = vec![header];
    visited.insert(header);
    let mut total_insts: usize = 0;

    while let Some(bid) = stack.pop() {
        let Some(bb) = func.blocks.get(bid.0 as usize) else {
            continue;
        };
        total_insts += bb.insts.len();
        if total_insts > MAX_UNROLLABLE_LOOP_INSTS {
            return true;
        }
        for inst in &bb.insts {
            if let InstKind::Call {
                callee: Callee::Direct(cid),
                ..
            } = &inst.kind
                && !module.func(*cid).is_declaration
            {
                return true;
            }
        }
        let mut push_succ = |succ: BlockId| {
            if succ != merge && visited.insert(succ) {
                stack.push(succ);
            }
        };
        match &bb.term {
            Terminator::Br(t) => push_succ(*t),
            Terminator::CondBr {
                true_bb, false_bb, ..
            } => {
                push_succ(*true_bb);
                push_succ(*false_bb);
            }
            Terminator::Switch {
                default_bb, cases, ..
            } => {
                push_succ(*default_bb);
                for &(_, cbb) in cases {
                    push_succ(cbb);
                }
            }
            Terminator::Ret(_) | Terminator::Unreachable => {}
        }
    }
    false
}
