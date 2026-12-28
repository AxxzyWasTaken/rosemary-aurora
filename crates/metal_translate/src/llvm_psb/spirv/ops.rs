//! Instruction, arithmetic, vector, atomic, subgroup, and Metal/LLVM intrinsic
//! lowering for the `PhysicalStorageBuffer64` SPIR-V emitter.

use rspirv::dr::Operand as SpvOp;
use rspirv::spirv::{
    Capability, Decoration, GlslStd450Op, MemorySemantics, Scope, SelectionControl, StorageClass,
};

use super::super::ir::{
    AtomicOrdering, AtomicRmwOp, BinOp, Callee, CastOp, Constant, FCmpPred, ICmpPred, Inst,
    InstKind, LlvmType, Operand, TypeId, UnOp,
};
use super::super::provenance::Provenance;
use super::{
    FnEmitCtx, PsbEmitter, SpvType, callee_context, emit_err, is_noop_intrinsic, ptr_prov,
    spv_storage_int_bits,
};
use crate::TranslateError;

impl<'a> PsbEmitter<'a> {
    pub(super) fn emit_inst(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        inst: &Inst,
    ) -> Result<(), TranslateError> {
        let res_prov = inst
            .result
            .and_then(|v| fn_ctx.prov.value_prov.get(&v).copied())
            .unwrap_or(Provenance::Unknown);

        let val_opt: Option<u32> = match &inst.kind {
            InstKind::Alloca { addrspace, .. } => {
                if let Some(res) = inst.result {
                    if *addrspace == 3 {
                        Some(self.const_u32(0))
                    } else if fn_ctx.typed_locals.contains_key(&res) {
                        None
                    } else if let Some(&local_off) = fn_ctx.frame.alloca_offsets.get(&res) {
                        Some(self.const_u32(fn_ctx.frame.base_byte + local_off))
                    } else {
                        Some(self.const_u32(fn_ctx.frame.base_byte))
                    }
                } else {
                    None
                }
            }
            InstKind::Load { ty, ptr, align, .. } => {
                Some(self.emit_load(fn_ctx, *ty, ptr, *align, res_prov)?)
            }
            InstKind::Store {
                ty, ptr, val, align, ..
            } => {
                self.emit_store(fn_ctx, *ty, ptr, val, *align)?;
                None
            }
            InstKind::Gep {
                elem_ty,
                ptr,
                indices,
                ..
            } => Some(self.emit_gep(fn_ctx, *elem_ty, ptr, indices, res_prov)?),
            InstKind::BinOp {
                op, ty, lhs, rhs, ..
            } => {
                let l = self.emit_operand(fn_ctx, lhs, Provenance::Unknown)?;
                let r = self.emit_operand(fn_ctx, rhs, Provenance::Unknown)?;
                Some(self.emit_binop_ids(*op, *ty, l, r)?)
            }
            InstKind::UnOp { op, ty, val, .. } => {
                let v = self.emit_operand(fn_ctx, val, Provenance::Unknown)?;
                Some(self.emit_unop_ids(*op, *ty, v)?)
            }
            InstKind::Cast { op, dst_ty, val } => {
                let src_ty = val
                    .ty(fn_ctx.func)
                    .ok_or_else(|| emit_err("cast operand has no type"))?;
                let src_prov = if self.module.ty(src_ty).is_pointer() {
                    ptr_prov(self.module, val, fn_ctx.prov)
                } else {
                    Provenance::Unknown
                };
                let src_id = self.emit_operand(fn_ctx, val, src_prov)?;
                Some(self.emit_cast_ids(*op, src_ty, *dst_ty, src_id, src_prov, res_prov)?)
            }
            InstKind::ICmp {
                pred,
                ty: _,
                lhs,
                rhs,
            } => {
                let op_ty = lhs
                    .ty(fn_ctx.func)
                    .or_else(|| rhs.ty(fn_ctx.func))
                    .ok_or_else(|| emit_err("icmp operand has no type"))?;
                let lp = if self.module.ty(op_ty).is_pointer() {
                    let p1 = ptr_prov(self.module, lhs, fn_ctx.prov);
                    let p2 = ptr_prov(self.module, rhs, fn_ctx.prov);
                    if p1 != Provenance::Unknown { p1 } else { p2 }
                } else {
                    Provenance::Unknown
                };
                let l = self.emit_operand(fn_ctx, lhs, lp)?;
                let r = self.emit_operand(fn_ctx, rhs, lp)?;
                Some(self.emit_icmp_ids(*pred, op_ty, lp, l, r)?)
            }
            InstKind::FCmp {
                pred,
                ty: _,
                lhs,
                rhs,
            } => {
                let op_ty = lhs
                    .ty(fn_ctx.func)
                    .or_else(|| rhs.ty(fn_ctx.func))
                    .ok_or_else(|| emit_err("fcmp operand has no type"))?;
                let l = self.emit_operand(fn_ctx, lhs, Provenance::Unknown)?;
                let r = self.emit_operand(fn_ctx, rhs, Provenance::Unknown)?;
                Some(self.emit_fcmp_ids(*pred, op_ty, l, r)?)
            }
            InstKind::Select {
                ty,
                cond,
                true_val,
                false_val,
            } => {
                let c = self.emit_operand(fn_ctx, cond, Provenance::Unknown)?;
                let t = self.emit_operand(fn_ctx, true_val, res_prov)?;
                let f = self.emit_operand(fn_ctx, false_val, res_prov)?;
                let st = self.lower_llvm_type(*ty, res_prov)?;
                let st_id = self.spv_type_id(&st);
                let cond_is_scalar = cond
                    .ty(fn_ctx.func)
                    .is_some_and(|ct| matches!(self.module.ty(ct), LlvmType::Integer(1)));
                let eff_c = if cond_is_scalar && let Some(lanes) = st.vec_lanes() {
                    let bvec = SpvType::Vector(Box::new(SpvType::Bool), lanes);
                    self.splat_scalar(c, &bvec)?
                } else {
                    c
                };
                Some(
                    self.builder
                        .select(st_id, None, eff_c, t, f)
                        .map_err(|e| emit_err(format!("OpSelect: {e}")))?,
                )
            }
            InstKind::ExtractElement { ty, vec, idx } => {
                Some(self.emit_extract_element(fn_ctx, *ty, vec, idx)?)
            }
            InstKind::InsertElement { ty, vec, elem, idx } => {
                Some(self.emit_insert_element(fn_ctx, *ty, vec, elem, idx)?)
            }
            InstKind::ShuffleVector { ty, v1, v2, mask } => {
                Some(self.emit_shuffle_vector(fn_ctx, *ty, v1, v2, mask)?)
            }
            InstKind::ExtractValue { ty, agg, indices } => {
                let a = self.emit_operand(fn_ctx, agg, Provenance::Unknown)?;
                let st = self.lower_llvm_type(*ty, res_prov)?;
                let st_id = self.spv_type_id(&st);
                Some(
                    self.builder
                        .composite_extract(st_id, None, a, indices.iter().copied())
                        .map_err(|e| emit_err(format!("OpCompositeExtract: {e}")))?,
                )
            }
            InstKind::InsertValue {
                ty,
                agg,
                elem,
                indices,
            } => {
                let a = self.emit_operand(fn_ctx, agg, Provenance::Unknown)?;
                let e = self.emit_operand(fn_ctx, elem, Provenance::Unknown)?;
                let st = self.lower_llvm_type(*ty, res_prov)?;
                let st_id = self.spv_type_id(&st);
                Some(
                    self.builder
                        .composite_insert(st_id, None, e, a, indices.iter().copied())
                        .map_err(|e| emit_err(format!("OpCompositeInsert: {e}")))?,
                )
            }
            InstKind::Freeze { val, .. } => Some(self.emit_operand(fn_ctx, val, res_prov)?),
            InstKind::Fence { ordering } => {
                let scope = self.const_u32(Scope::Device as u32);
                let sem = self.const_u32(
                    (ordering_to_semantics(*ordering)
                        | MemorySemantics::UNIFORM_MEMORY
                        | MemorySemantics::WORKGROUP_MEMORY)
                        .bits(),
                );
                self.builder
                    .memory_barrier(scope, sem)
                    .map_err(|e| emit_err(format!("OpMemoryBarrier: {e}")))?;
                None
            }
            InstKind::AtomicRmw {
                op,
                ty,
                ptr,
                val,
                ordering,
                ..
            } => Some(self.emit_llvm_atomic_rmw(fn_ctx, *op, *ty, ptr, val, *ordering)?),
            InstKind::CmpXchg {
                ty,
                ptr,
                cmp,
                new_val,
                success_ordering,
                failure_ordering,
                ..
            } => Some(self.emit_llvm_cmpxchg(
                fn_ctx,
                *ty,
                ptr,
                cmp,
                new_val,
                *success_ordering,
                *failure_ordering,
            )?),
            InstKind::Call {
                callee,
                ret_ty,
                args,
                ..
            } => self.emit_call(fn_ctx, callee, *ret_ty, args, res_prov)?,
            InstKind::Phi { .. } => None,
        };

        if let (Some(res), Some(spv_id)) = (inst.result, val_opt) {
            fn_ctx.values.insert(res, spv_id);
        }
        Ok(())
    }

    pub(super) fn emit_binop_ids(
        &mut self,
        op: BinOp,
        ty: TypeId,
        l: u32,
        r: u32,
    ) -> Result<u32, TranslateError> {
        let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
        let st_id = self.spv_type_id(&st);
        if st.is_bool_or_bvec() {
            return match op {
                BinOp::And | BinOp::Mul => self
                    .builder
                    .logical_and(st_id, None, l, r)
                    .map_err(|e| emit_err(format!("bool and: {e}"))),
                BinOp::Or => self
                    .builder
                    .logical_or(st_id, None, l, r)
                    .map_err(|e| emit_err(format!("bool or: {e}"))),
                BinOp::Xor | BinOp::Add | BinOp::Sub => self
                    .builder
                    .logical_not_equal(st_id, None, l, r)
                    .map_err(|e| emit_err(format!("bool xor: {e}"))),
                _ => self
                    .builder
                    .logical_and(st_id, None, l, r)
                    .map_err(|e| emit_err(format!("bool fallback: {e}"))),
            };
        }
        let is_narrow = self.narrow_int_info(ty).is_some();
        let (eff_l, eff_r) = if is_narrow {
            match op {
                BinOp::UDiv | BinOp::URem | BinOp::LShr => {
                    (self.mask_narrow_int(ty, l)?, self.mask_narrow_int(ty, r)?)
                }
                BinOp::SDiv | BinOp::SRem => {
                    (self.sext_narrow_int(ty, l)?, self.sext_narrow_int(ty, r)?)
                }
                BinOp::AShr => (self.sext_narrow_int(ty, l)?, self.mask_narrow_int(ty, r)?),
                BinOp::Shl => (l, self.mask_narrow_int(ty, r)?),
                _ => (l, r),
            }
        } else {
            (l, r)
        };
        let b = &mut self.builder;
        let res = match op {
            BinOp::Add => b.i_add(st_id, None, eff_l, eff_r),
            BinOp::Sub => b.i_sub(st_id, None, eff_l, eff_r),
            BinOp::Mul => b.i_mul(st_id, None, eff_l, eff_r),
            BinOp::UDiv => b.u_div(st_id, None, eff_l, eff_r),
            BinOp::SDiv => b.s_div(st_id, None, eff_l, eff_r),
            BinOp::URem => b.u_mod(st_id, None, eff_l, eff_r),
            BinOp::SRem => b.s_rem(st_id, None, eff_l, eff_r),
            BinOp::Shl => b.shift_left_logical(st_id, None, eff_l, eff_r),
            BinOp::LShr => b.shift_right_logical(st_id, None, eff_l, eff_r),
            BinOp::AShr => b.shift_right_arithmetic(st_id, None, eff_l, eff_r),
            BinOp::And => b.bitwise_and(st_id, None, eff_l, eff_r),
            BinOp::Or => b.bitwise_or(st_id, None, eff_l, eff_r),
            BinOp::Xor => b.bitwise_xor(st_id, None, eff_l, eff_r),
            BinOp::FAdd => b.f_add(st_id, None, eff_l, eff_r),
            BinOp::FSub => b.f_sub(st_id, None, eff_l, eff_r),
            BinOp::FMul => b.f_mul(st_id, None, eff_l, eff_r),
            BinOp::FDiv => b.f_div(st_id, None, eff_l, eff_r),
            BinOp::FRem => b.f_rem(st_id, None, eff_l, eff_r),
        }
        .map_err(|e| emit_err(format!("binop {op:?}: {e}")))?;
        if is_narrow
            && matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::SDiv
                    | BinOp::SRem
                    | BinOp::Shl
                    | BinOp::AShr
                    | BinOp::And
                    | BinOp::Or
                    | BinOp::Xor
            )
        {
            self.mask_narrow_int(ty, res)
        } else {
            Ok(res)
        }
    }

    pub(super) fn emit_unop_ids(
        &mut self,
        op: UnOp,
        ty: TypeId,
        v: u32,
    ) -> Result<u32, TranslateError> {
        let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
        let st_id = self.spv_type_id(&st);
        match op {
            UnOp::FNeg => self
                .builder
                .f_negate(st_id, None, v)
                .map_err(|e| emit_err(format!("fneg: {e}"))),
        }
    }

    pub(super) fn emit_cast_ids(
        &mut self,
        op: CastOp,
        src_ty: TypeId,
        dst_ty: TypeId,
        src_id: u32,
        src_prov: Provenance,
        dst_prov: Provenance,
    ) -> Result<u32, TranslateError> {
        let src_st = self.lower_llvm_type(src_ty, src_prov)?;
        let dst_st = self.lower_llvm_type(dst_ty, dst_prov)?;
        let dst_id = self.spv_type_id(&dst_st);

        match op {
            CastOp::Trunc => {
                if dst_st.is_bool_or_bvec() {
                    let elem_bits = match src_st.scalar_elem() {
                        SpvType::Int(b) => *b,
                        _ => 32,
                    };
                    let c1_s = self.const_int(elem_bits, 1);
                    let c0_s = self.const_int(elem_bits, 0);
                    let c1 = self.splat_scalar(c1_s, &src_st)?;
                    let c0 = self.splat_scalar(c0_s, &src_st)?;
                    let src_id_ty = self.spv_type_id(&src_st);
                    let masked = self
                        .builder
                        .bitwise_and(src_id_ty, None, src_id, c1)
                        .map_err(|e| emit_err(format!("trunc->bool and: {e}")))?;
                    self.builder
                        .i_not_equal(dst_id, None, masked, c0)
                        .map_err(|e| emit_err(format!("trunc->bool ne: {e}")))
                } else {
                    let narrowed = if src_st == dst_st {
                        src_id
                    } else {
                        self.builder
                            .u_convert(dst_id, None, src_id)
                            .map_err(|e| emit_err(format!("trunc uconvert: {e}")))?
                    };
                    self.mask_narrow_int(dst_ty, narrowed)
                }
            }
            CastOp::ZExt => {
                if src_st.is_bool_or_bvec() {
                    let elem_bits = match dst_st.scalar_elem() {
                        SpvType::Int(b) => *b,
                        _ => 32,
                    };
                    let c1_s = self.const_int(elem_bits, 1);
                    let c0_s = self.const_int(elem_bits, 0);
                    let c1 = self.splat_scalar(c1_s, &dst_st)?;
                    let c0 = self.splat_scalar(c0_s, &dst_st)?;
                    self.builder
                        .select(dst_id, None, src_id, c1, c0)
                        .map_err(|e| emit_err(format!("zext bool: {e}")))
                } else {
                    let clean = self.mask_narrow_int(src_ty, src_id)?;
                    if src_st == dst_st {
                        Ok(clean)
                    } else {
                        self.builder
                            .u_convert(dst_id, None, clean)
                            .map_err(|e| emit_err(format!("zext uconvert: {e}")))
                    }
                }
            }
            CastOp::SExt => {
                if src_st.is_bool_or_bvec() {
                    let elem_bits = match dst_st.scalar_elem() {
                        SpvType::Int(b) => *b,
                        _ => 32,
                    };
                    let all_ones_s = self.const_int(elem_bits, u64::MAX);
                    let c0_s = self.const_int(elem_bits, 0);
                    let all_ones = self.splat_scalar(all_ones_s, &dst_st)?;
                    let c0 = self.splat_scalar(c0_s, &dst_st)?;
                    let res = self
                        .builder
                        .select(dst_id, None, src_id, all_ones, c0)
                        .map_err(|e| emit_err(format!("sext bool: {e}")))?;
                    self.mask_narrow_int(dst_ty, res)
                } else {
                    let sext_src = self.sext_narrow_int(src_ty, src_id)?;
                    let wide = if src_st == dst_st {
                        sext_src
                    } else {
                        self.builder
                            .s_convert(dst_id, None, sext_src)
                            .map_err(|e| emit_err(format!("sext sconvert: {e}")))?
                    };
                    self.mask_narrow_int(dst_ty, wide)
                }
            }
            CastOp::FPToUI => {
                let res = self
                    .builder
                    .convert_f_to_u(dst_id, None, src_id)
                    .map_err(|e| emit_err(format!("fptoui: {e}")))?;
                self.mask_narrow_int(dst_ty, res)
            }
            CastOp::FPToSI => {
                let res = self
                    .builder
                    .convert_f_to_s(dst_id, None, src_id)
                    .map_err(|e| emit_err(format!("fptosi: {e}")))?;
                self.mask_narrow_int(dst_ty, res)
            }
            CastOp::UIToFP => {
                if src_st.is_bool_or_bvec() {
                    let f1_s = if matches!(dst_st.scalar_elem(), SpvType::Float(16)) {
                        self.const_f16_bits(0x3c00)
                    } else {
                        self.const_f32(1.0)
                    };
                    let f0_s = if matches!(dst_st.scalar_elem(), SpvType::Float(16)) {
                        self.const_f16_bits(0)
                    } else {
                        self.const_f32(0.0)
                    };
                    let f1 = self.splat_scalar(f1_s, &dst_st)?;
                    let f0 = self.splat_scalar(f0_s, &dst_st)?;
                    self.builder
                        .select(dst_id, None, src_id, f1, f0)
                        .map_err(|e| emit_err(format!("uitofp bool: {e}")))
                } else {
                    let clean = self.mask_narrow_int(src_ty, src_id)?;
                    self.builder
                        .convert_u_to_f(dst_id, None, clean)
                        .map_err(|e| emit_err(format!("uitofp: {e}")))
                }
            }
            CastOp::SIToFP => {
                if src_st.is_bool_or_bvec() {
                    let fm1_s = if matches!(dst_st.scalar_elem(), SpvType::Float(16)) {
                        self.const_f16_bits(0xbc00)
                    } else {
                        self.const_f32(-1.0)
                    };
                    let f0_s = if matches!(dst_st.scalar_elem(), SpvType::Float(16)) {
                        self.const_f16_bits(0)
                    } else {
                        self.const_f32(0.0)
                    };
                    let fm1 = self.splat_scalar(fm1_s, &dst_st)?;
                    let f0 = self.splat_scalar(f0_s, &dst_st)?;
                    self.builder
                        .select(dst_id, None, src_id, fm1, f0)
                        .map_err(|e| emit_err(format!("sitofp bool: {e}")))
                } else {
                    let sext_src = self.sext_narrow_int(src_ty, src_id)?;
                    self.builder
                        .convert_s_to_f(dst_id, None, sext_src)
                        .map_err(|e| emit_err(format!("sitofp: {e}")))
                }
            }
            CastOp::FPTrunc | CastOp::FPExt => {
                if src_st == dst_st {
                    Ok(src_id)
                } else {
                    self.builder
                        .f_convert(dst_id, None, src_id)
                        .map_err(|e| emit_err(format!("fconvert: {e}")))
                }
            }
            CastOp::PtrToInt | CastOp::IntToPtr | CastOp::PtrToAddr | CastOp::AddrSpaceCast => {
                let clean = self.mask_narrow_int(src_ty, src_id)?;
                let conv = if src_st == dst_st {
                    clean
                } else {
                    self.builder
                        .u_convert(dst_id, None, clean)
                        .map_err(|e| emit_err(format!("ptr/int cast uconvert: {e}")))?
                };
                self.mask_narrow_int(dst_ty, conv)
            }
            CastOp::BitCast => self.emit_llvm_bitcast(src_ty, dst_ty, &src_st, &dst_st, src_id),
        }
    }

    fn llvm_type_bit_width(&self, ty: TypeId) -> Option<u32> {
        match self.module.ty(ty) {
            LlvmType::Integer(b) => Some(*b),
            LlvmType::Half => Some(16),
            LlvmType::Float => Some(32),
            LlvmType::Double => Some(64),
            LlvmType::Vector { elem, lanes } => self.llvm_type_bit_width(*elem)?.checked_mul(*lanes),
            _ => None,
        }
    }

    fn emit_llvm_bitcast(
        &mut self,
        src_ty: TypeId,
        dst_ty: TypeId,
        src_st: &SpvType,
        dst_st: &SpvType,
        src_id: u32,
    ) -> Result<u32, TranslateError> {
        if src_ty == dst_ty {
            return Ok(src_id);
        }
        let is_wide_vec = |ty: TypeId| {
            matches!(self.module.ty(ty), LlvmType::Vector { lanes, .. } if *lanes > 4)
        };
        let needs_bitpack = src_st.is_bool_or_bvec()
            || dst_st.is_bool_or_bvec()
            || self.narrow_int_info(src_ty).is_some()
            || self.narrow_int_info(dst_ty).is_some()
            || ((is_wide_vec(src_ty) || is_wide_vec(dst_ty)) && src_st != dst_st);
        if needs_bitpack
            && let Some(tb) = self
                .llvm_type_bit_width(src_ty)
                .or_else(|| self.llvm_type_bit_width(dst_ty))
            && tb <= 64
        {
            let pack_bits = if tb <= 32 { 32 } else { 64 };
            let packed = self.pack_llvm_val_to_int(src_ty, src_id, pack_bits)?;
            return self.unpack_int_to_llvm_val(dst_ty, packed, pack_bits);
        }
        self.emit_bitcast_checked(src_st, dst_st, src_id)
    }

    fn pack_llvm_val_to_int(
        &mut self,
        ty: TypeId,
        val_id: u32,
        pack_bits: u32,
    ) -> Result<u32, TranslateError> {
        let pack_st = SpvType::Int(pack_bits);
        let pack_ty = self.spv_type_id(&pack_st);
        match self.module.ty(ty).clone() {
            LlvmType::Integer(1) => {
                let c1 = self.const_int(pack_bits, 1);
                let c0 = self.const_int(pack_bits, 0);
                self.builder
                    .select(pack_ty, None, val_id, c1, c0)
                    .map_err(|e| emit_err(format!("bitpack i1 select: {e}")))
            }
            LlvmType::Integer(bits) => {
                let clean = self.mask_narrow_int(ty, val_id)?;
                let storage = spv_storage_int_bits(bits).unwrap_or(32);
                if storage == pack_bits {
                    Ok(clean)
                } else {
                    self.builder
                        .u_convert(pack_ty, None, clean)
                        .map_err(|e| emit_err(format!("bitpack i{bits} uconvert: {e}")))
                }
            }
            LlvmType::Half => {
                let u16_ty = self.spv_type_id(&SpvType::Int(16));
                let raw = self
                    .builder
                    .bitcast(u16_ty, None, val_id)
                    .map_err(|e| emit_err(format!("bitpack half bc: {e}")))?;
                self.builder
                    .u_convert(pack_ty, None, raw)
                    .map_err(|e| emit_err(format!("bitpack half uconvert: {e}")))
            }
            LlvmType::Float => {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let raw = self
                    .builder
                    .bitcast(u32_ty, None, val_id)
                    .map_err(|e| emit_err(format!("bitpack f32 bc: {e}")))?;
                if pack_bits == 32 {
                    Ok(raw)
                } else {
                    self.builder
                        .u_convert(pack_ty, None, raw)
                        .map_err(|e| emit_err(format!("bitpack f32 uconvert: {e}")))
                }
            }
            LlvmType::Vector { elem, lanes: 1 } => self.pack_llvm_val_to_int(elem, val_id, pack_bits),
            LlvmType::Vector { elem, lanes } if lanes <= 4 => {
                let elem_bits = self
                    .llvm_type_bit_width(elem)
                    .ok_or_else(|| emit_err("bitpack vector element has no bit width"))?;
                let elem_st = self.lower_llvm_type(elem, Provenance::Unknown)?;
                let elem_ty_id = self.spv_type_id(&elem_st);
                let mut acc = self.const_int(pack_bits, 0);
                for i in 0..lanes {
                    let lane_val = self
                        .builder
                        .composite_extract(elem_ty_id, None, val_id, [i])
                        .map_err(|e| emit_err(format!("bitpack vec extract lane {i}: {e}")))?;
                    let lane_packed = self.pack_llvm_val_to_int(elem, lane_val, pack_bits)?;
                    let part = if i == 0 {
                        lane_packed
                    } else {
                        let sh = self.const_int(pack_bits, u64::from(i * elem_bits));
                        self.builder
                            .shift_left_logical(pack_ty, None, lane_packed, sh)
                            .map_err(|e| emit_err(format!("bitpack vec shl lane {i}: {e}")))?
                    };
                    acc = if i == 0 {
                        part
                    } else {
                        self.builder
                            .bitwise_or(pack_ty, None, acc, part)
                            .map_err(|e| emit_err(format!("bitpack vec or lane {i}: {e}")))?
                    };
                }
                Ok(acc)
            }
            LlvmType::Vector { .. } => {
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                match st {
                    SpvType::Int(32) => {
                        if pack_bits == 32 {
                            Ok(val_id)
                        } else {
                            self.builder
                                .u_convert(pack_ty, None, val_id)
                                .map_err(|e| emit_err(format!("bitpack wide u32->u64: {e}")))
                        }
                    }
                    SpvType::Vector(elem, 2) if matches!(*elem, SpvType::Int(32)) => {
                        let packed64 = self.emit_bitcast_checked(&SpvType::Vector(elem, 2), &SpvType::u64(), val_id)?;
                        if pack_bits == 64 {
                            Ok(packed64)
                        } else {
                            self.builder
                                .u_convert(pack_ty, None, packed64)
                                .map_err(|e| emit_err(format!("bitpack wide v2u32->u32: {e}")))
                        }
                    }
                    other => Err(emit_err(format!(
                        "unsupported bitpack source wide vector {other:?}"
                    ))),
                }
            }
            other => Err(emit_err(format!("unsupported bitpack source type {other:?}"))),
        }
    }

    fn unpack_int_to_llvm_val(
        &mut self,
        ty: TypeId,
        packed_id: u32,
        pack_bits: u32,
    ) -> Result<u32, TranslateError> {
        let pack_st = SpvType::Int(pack_bits);
        let pack_ty = self.spv_type_id(&pack_st);
        match self.module.ty(ty).clone() {
            LlvmType::Integer(1) => {
                let bty = self.spv_type_id(&SpvType::Bool);
                let c1 = self.const_int(pack_bits, 1);
                let c0 = self.const_int(pack_bits, 0);
                let bit = self
                    .builder
                    .bitwise_and(pack_ty, None, packed_id, c1)
                    .map_err(|e| emit_err(format!("bitunpack i1 and: {e}")))?;
                self.builder
                    .i_not_equal(bty, None, bit, c0)
                    .map_err(|e| emit_err(format!("bitunpack i1 ne: {e}")))
            }
            LlvmType::Integer(bits) => {
                let storage = spv_storage_int_bits(bits).unwrap_or(32);
                let raw = if storage == pack_bits {
                    packed_id
                } else {
                    let dst_ty = self.spv_type_id(&SpvType::Int(storage));
                    self.builder
                        .u_convert(dst_ty, None, packed_id)
                        .map_err(|e| emit_err(format!("bitunpack i{bits} uconvert: {e}")))?
                };
                self.mask_narrow_int(ty, raw)
            }
            LlvmType::Half => {
                let u16_ty = self.spv_type_id(&SpvType::Int(16));
                let f16_ty = self.spv_type_id(&SpvType::Float(16));
                let raw = self
                    .builder
                    .u_convert(u16_ty, None, packed_id)
                    .map_err(|e| emit_err(format!("bitunpack half uconvert: {e}")))?;
                self.builder
                    .bitcast(f16_ty, None, raw)
                    .map_err(|e| emit_err(format!("bitunpack half bc: {e}")))
            }
            LlvmType::Float => {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let f32_ty = self.spv_type_id(&SpvType::f32());
                let raw = if pack_bits == 32 {
                    packed_id
                } else {
                    self.builder
                        .u_convert(u32_ty, None, packed_id)
                        .map_err(|e| emit_err(format!("bitunpack f32 uconvert: {e}")))?
                };
                self.builder
                    .bitcast(f32_ty, None, raw)
                    .map_err(|e| emit_err(format!("bitunpack f32 bc: {e}")))
            }
            LlvmType::Vector { elem, lanes: 1 } => {
                self.unpack_int_to_llvm_val(elem, packed_id, pack_bits)
            }
            LlvmType::Vector { elem, lanes } if lanes <= 4 => {
                let elem_bits = self
                    .llvm_type_bit_width(elem)
                    .ok_or_else(|| emit_err("bitunpack vector element has no bit width"))?;
                let mut comps = Vec::with_capacity(lanes as usize);
                for i in 0..lanes {
                    let shifted = if i == 0 {
                        packed_id
                    } else {
                        let sh = self.const_int(pack_bits, u64::from(i * elem_bits));
                        self.builder
                            .shift_right_logical(pack_ty, None, packed_id, sh)
                            .map_err(|e| emit_err(format!("bitunpack vec shr lane {i}: {e}")))?
                    };
                    comps.push(self.unpack_int_to_llvm_val(elem, shifted, pack_bits)?);
                }
                let dst_st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                let dst_ty_id = self.spv_type_id(&dst_st);
                self.builder
                    .composite_construct(dst_ty_id, None, comps)
                    .map_err(|e| emit_err(format!("bitunpack vec construct: {e}")))
            }
            LlvmType::Vector { .. } => {
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                match st {
                    SpvType::Int(32) => {
                        if pack_bits == 32 {
                            Ok(packed_id)
                        } else {
                            let u32_ty = self.spv_type_id(&SpvType::u32());
                            self.builder
                                .u_convert(u32_ty, None, packed_id)
                                .map_err(|e| emit_err(format!("bitunpack wide u64->u32: {e}")))
                        }
                    }
                    SpvType::Vector(elem, 2) if matches!(*elem, SpvType::Int(32)) => {
                        let p64 = if pack_bits == 64 {
                            packed_id
                        } else {
                            let u64_ty = self.spv_type_id(&SpvType::u64());
                            self.builder
                                .u_convert(u64_ty, None, packed_id)
                                .map_err(|e| emit_err(format!("bitunpack wide u32->u64: {e}")))?
                        };
                        self.emit_bitcast_checked(&SpvType::u64(), &SpvType::Vector(elem, 2), p64)
                    }
                    other => Err(emit_err(format!(
                        "unsupported bitunpack target wide vector {other:?}"
                    ))),
                }
            }
            other => Err(emit_err(format!("unsupported bitunpack target type {other:?}"))),
        }
    }

    fn emit_bitcast_checked(
        &mut self,
        src_st: &SpvType,
        dst_st: &SpvType,
        src_id: u32,
    ) -> Result<u32, TranslateError> {
        if src_st == dst_st {
            return Ok(src_id);
        }
        // Handle bitcasts between scalars and vectors of different lane counts
        // (e.g. `u64` <-> `<2 x f32>` / `<2 x u32>` / `<4 x u16>` / `<4 x f16>`
        // or `u32` <-> `<4 x u8>` / `<2 x u16>` / `<2 x f16>`).
        let dst_id = self.spv_type_id(dst_st);
        match (src_st, dst_st) {
            (SpvType::Int(64), SpvType::Vector(elem, 2))
                if matches!(**elem, SpvType::Int(32) | SpvType::Float(32)) =>
            {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let u64_ty = self.spv_type_id(&SpvType::u64());
                let lo = self
                    .builder
                    .u_convert(u32_ty, None, src_id)
                    .map_err(|e| emit_err(format!("bc64 lo: {e}")))?;
                let c32 = self.const_u64(32);
                let hi64 = self
                    .builder
                    .shift_right_logical(u64_ty, None, src_id, c32)
                    .map_err(|e| emit_err(format!("bc64 shr: {e}")))?;
                let hi = self
                    .builder
                    .u_convert(u32_ty, None, hi64)
                    .map_err(|e| emit_err(format!("bc64 hi: {e}")))?;
                let v2u = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::u32()), 2));
                let pair = self
                    .builder
                    .composite_construct(v2u, None, [lo, hi])
                    .map_err(|e| emit_err(format!("bc64 pair: {e}")))?;
                if matches!(**elem, SpvType::Float(32)) {
                    self.builder
                        .bitcast(dst_id, None, pair)
                        .map_err(|e| emit_err(format!("bc64 f32: {e}")))
                } else {
                    Ok(pair)
                }
            }
            (SpvType::Vector(elem, 2), SpvType::Int(64))
                if matches!(**elem, SpvType::Int(32) | SpvType::Float(32)) =>
            {
                let pair = if matches!(**elem, SpvType::Float(32)) {
                    let v2u = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::u32()), 2));
                    self.builder
                        .bitcast(v2u, None, src_id)
                        .map_err(|e| emit_err(format!("bc2->64 u32: {e}")))?
                } else {
                    src_id
                };
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let lo32 = self
                    .builder
                    .composite_extract(u32_ty, None, pair, [0])
                    .map_err(|e| emit_err(format!("bc2->64 lo: {e}")))?;
                let hi32 = self
                    .builder
                    .composite_extract(u32_ty, None, pair, [1])
                    .map_err(|e| emit_err(format!("bc2->64 hi: {e}")))?;
                let lo64 = self
                    .builder
                    .u_convert(dst_id, None, lo32)
                    .map_err(|e| emit_err(format!("bc2->64 lo64: {e}")))?;
                let hi64 = self
                    .builder
                    .u_convert(dst_id, None, hi32)
                    .map_err(|e| emit_err(format!("bc2->64 hi64: {e}")))?;
                let c32 = self.const_u64(32);
                let hi_sh = self
                    .builder
                    .shift_left_logical(dst_id, None, hi64, c32)
                    .map_err(|e| emit_err(format!("bc2->64 shl: {e}")))?;
                self.builder
                    .bitwise_or(dst_id, None, lo64, hi_sh)
                    .map_err(|e| emit_err(format!("bc2->64 or: {e}")))
            }
            (SpvType::Int(32), SpvType::Vector(elem, 4))
                if matches!(**elem, SpvType::Int(8)) =>
            {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let u8_ty = self.spv_type_id(&SpvType::Int(8));
                let mut lanes = Vec::with_capacity(4);
                for i in 0..4u32 {
                    let s = if i == 0 {
                        src_id
                    } else {
                        let c = self.const_u32(i * 8);
                        self.builder
                            .shift_right_logical(u32_ty, None, src_id, c)
                            .map_err(|e| emit_err(format!("bc32->v4u8 shr: {e}")))?
                    };
                    lanes.push(
                        self.builder
                            .u_convert(u8_ty, None, s)
                            .map_err(|e| emit_err(format!("bc32->v4u8 conv: {e}")))?,
                    );
                }
                self.builder
                    .composite_construct(dst_id, None, lanes)
                    .map_err(|e| emit_err(format!("bc32->v4u8 construct: {e}")))
            }
            (SpvType::Vector(elem, 4), SpvType::Int(32))
                if matches!(**elem, SpvType::Int(8)) =>
            {
                let u8_ty = self.spv_type_id(&SpvType::Int(8));
                let mut acc = self.const_u32(0);
                for i in 0..4u32 {
                    let b = self
                        .builder
                        .composite_extract(u8_ty, None, src_id, [i])
                        .map_err(|e| emit_err(format!("bcv4u8->32 ext: {e}")))?;
                    let b32 = self
                        .builder
                        .u_convert(dst_id, None, b)
                        .map_err(|e| emit_err(format!("bcv4u8->32 conv: {e}")))?;
                    let part = if i == 0 {
                        b32
                    } else {
                        let c = self.const_u32(i * 8);
                        self.builder
                            .shift_left_logical(dst_id, None, b32, c)
                            .map_err(|e| emit_err(format!("bcv4u8->32 shl: {e}")))?
                    };
                    acc = if i == 0 {
                        part
                    } else {
                        self.builder
                            .bitwise_or(dst_id, None, acc, part)
                            .map_err(|e| emit_err(format!("bcv4u8->32 or: {e}")))?
                    };
                }
                Ok(acc)
            }
            (SpvType::Int(32), SpvType::Vector(elem, 2))
                if matches!(**elem, SpvType::Int(16) | SpvType::Float(16)) =>
            {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let u16_ty = self.spv_type_id(&SpvType::Int(16));
                let c16 = self.const_u32(16);
                let lo = self
                    .builder
                    .u_convert(u16_ty, None, src_id)
                    .map_err(|e| emit_err(format!("bc32->v2h lo: {e}")))?;
                let hi32 = self
                    .builder
                    .shift_right_logical(u32_ty, None, src_id, c16)
                    .map_err(|e| emit_err(format!("bc32->v2h shr: {e}")))?;
                let hi = self
                    .builder
                    .u_convert(u16_ty, None, hi32)
                    .map_err(|e| emit_err(format!("bc32->v2h hi: {e}")))?;
                let v2u16 = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::Int(16)), 2));
                let pair = self
                    .builder
                    .composite_construct(v2u16, None, [lo, hi])
                    .map_err(|e| emit_err(format!("bc32->v2h construct: {e}")))?;
                if matches!(**elem, SpvType::Float(16)) {
                    self.builder
                        .bitcast(dst_id, None, pair)
                        .map_err(|e| emit_err(format!("bc32->v2h bc: {e}")))
                } else {
                    Ok(pair)
                }
            }
            (SpvType::Vector(elem, 2), SpvType::Int(32))
                if matches!(**elem, SpvType::Int(16) | SpvType::Float(16)) =>
            {
                let pair = if matches!(**elem, SpvType::Float(16)) {
                    let v2u16 =
                        self.spv_type_id(&SpvType::Vector(Box::new(SpvType::Int(16)), 2));
                    self.builder
                        .bitcast(v2u16, None, src_id)
                        .map_err(|e| emit_err(format!("bcv2h->32 bc: {e}")))?
                } else {
                    src_id
                };
                let u16_ty = self.spv_type_id(&SpvType::Int(16));
                let lo = self
                    .builder
                    .composite_extract(u16_ty, None, pair, [0])
                    .map_err(|e| emit_err(format!("bcv2h->32 lo: {e}")))?;
                let hi = self
                    .builder
                    .composite_extract(u16_ty, None, pair, [1])
                    .map_err(|e| emit_err(format!("bcv2h->32 hi: {e}")))?;
                let lo32 = self
                    .builder
                    .u_convert(dst_id, None, lo)
                    .map_err(|e| emit_err(format!("bcv2h->32 lo32: {e}")))?;
                let hi32 = self
                    .builder
                    .u_convert(dst_id, None, hi)
                    .map_err(|e| emit_err(format!("bcv2h->32 hi32: {e}")))?;
                let c16 = self.const_u32(16);
                let hi_sh = self
                    .builder
                    .shift_left_logical(dst_id, None, hi32, c16)
                    .map_err(|e| emit_err(format!("bcv2h->32 shl: {e}")))?;
                self.builder
                    .bitwise_or(dst_id, None, lo32, hi_sh)
                    .map_err(|e| emit_err(format!("bcv2h->32 or: {e}")))
            }
            (SpvType::Int(64), SpvType::Vector(elem, 4))
                if matches!(**elem, SpvType::Int(16) | SpvType::Float(16)) =>
            {
                let v2u = SpvType::Vector(Box::new(SpvType::u32()), 2);
                let pair = self.emit_bitcast_checked(src_st, &v2u, src_id)?;
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let w0 = self
                    .builder
                    .composite_extract(u32_ty, None, pair, [0])
                    .map_err(|e| emit_err(format!("bc64->v4h w0: {e}")))?;
                let w1 = self
                    .builder
                    .composite_extract(u32_ty, None, pair, [1])
                    .map_err(|e| emit_err(format!("bc64->v4h w1: {e}")))?;
                let v2e = SpvType::Vector(elem.clone(), 2);
                let lo2 = self.emit_bitcast_checked(&SpvType::u32(), &v2e, w0)?;
                let hi2 = self.emit_bitcast_checked(&SpvType::u32(), &v2e, w1)?;
                self.builder
                    .vector_shuffle(dst_id, None, lo2, hi2, [0, 1, 2, 3])
                    .map_err(|e| emit_err(format!("bc64->v4h shuf: {e}")))
            }
            (SpvType::Vector(elem, 4), SpvType::Int(64))
                if matches!(**elem, SpvType::Int(16) | SpvType::Float(16)) =>
            {
                let v2e = SpvType::Vector(elem.clone(), 2);
                let v2e_id = self.spv_type_id(&v2e);
                let lo2 = self
                    .builder
                    .vector_shuffle(v2e_id, None, src_id, src_id, [0, 1])
                    .map_err(|e| emit_err(format!("bcv4h->64 lo2: {e}")))?;
                let hi2 = self
                    .builder
                    .vector_shuffle(v2e_id, None, src_id, src_id, [2, 3])
                    .map_err(|e| emit_err(format!("bcv4h->64 hi2: {e}")))?;
                let w0 = self.emit_bitcast_checked(&v2e, &SpvType::u32(), lo2)?;
                let w1 = self.emit_bitcast_checked(&v2e, &SpvType::u32(), hi2)?;
                let v2u = SpvType::Vector(Box::new(SpvType::u32()), 2);
                let v2u_id = self.spv_type_id(&v2u);
                let pair = self
                    .builder
                    .composite_construct(v2u_id, None, [w0, w1])
                    .map_err(|e| emit_err(format!("bcv4h->64 pair: {e}")))?;
                self.emit_bitcast_checked(&v2u, &SpvType::Int(64), pair)
            }
            _ => self
                .builder
                .bitcast(dst_id, None, src_id)
                .map_err(|e| emit_err(format!("bitcast {src_st:?} -> {dst_st:?}: {e}"))),
        }
    }

    fn emit_icmp_ids(
        &mut self,
        pred: ICmpPred,
        op_ty: TypeId,
        ptr_p: Provenance,
        l: u32,
        r: u32,
    ) -> Result<u32, TranslateError> {
        let st = self.lower_llvm_type(op_ty, ptr_p)?;
        let res_spv = match st.vec_lanes() {
            Some(n) => SpvType::Vector(Box::new(SpvType::Bool), n),
            None => SpvType::Bool,
        };
        let res_id = self.spv_type_id(&res_spv);
        if st.is_bool_or_bvec() {
            return match pred {
                ICmpPred::Eq => self
                    .builder
                    .logical_equal(res_id, None, l, r)
                    .map_err(|e| emit_err(format!("icmp bool eq: {e}"))),
                ICmpPred::Ne => self
                    .builder
                    .logical_not_equal(res_id, None, l, r)
                    .map_err(|e| emit_err(format!("icmp bool ne: {e}"))),
                ICmpPred::Ugt | ICmpPred::Slt => {
                    let nr = self
                        .builder
                        .logical_not(res_id, None, r)
                        .map_err(|e| emit_err(format!("icmp bool not: {e}")))?;
                    self.builder
                        .logical_and(res_id, None, l, nr)
                        .map_err(|e| emit_err(format!("icmp bool ugt: {e}")))
                }
                ICmpPred::Uge | ICmpPred::Sle => {
                    let nr = self
                        .builder
                        .logical_not(res_id, None, r)
                        .map_err(|e| emit_err(format!("icmp bool not: {e}")))?;
                    self.builder
                        .logical_or(res_id, None, l, nr)
                        .map_err(|e| emit_err(format!("icmp bool uge: {e}")))
                }
                ICmpPred::Ult | ICmpPred::Sgt => {
                    let nl = self
                        .builder
                        .logical_not(res_id, None, l)
                        .map_err(|e| emit_err(format!("icmp bool not: {e}")))?;
                    self.builder
                        .logical_and(res_id, None, nl, r)
                        .map_err(|e| emit_err(format!("icmp bool ult: {e}")))
                }
                ICmpPred::Ule | ICmpPred::Sge => {
                    let nl = self
                        .builder
                        .logical_not(res_id, None, l)
                        .map_err(|e| emit_err(format!("icmp bool not: {e}")))?;
                    self.builder
                        .logical_or(res_id, None, nl, r)
                        .map_err(|e| emit_err(format!("icmp bool ule: {e}")))
                }
            };
        }
        let (eff_l, eff_r) = if self.narrow_int_info(op_ty).is_some() {
            match pred {
                ICmpPred::Sgt | ICmpPred::Sge | ICmpPred::Slt | ICmpPred::Sle => (
                    self.sext_narrow_int(op_ty, l)?,
                    self.sext_narrow_int(op_ty, r)?,
                ),
                ICmpPred::Eq
                | ICmpPred::Ne
                | ICmpPred::Ugt
                | ICmpPred::Uge
                | ICmpPred::Ult
                | ICmpPred::Ule => (
                    self.mask_narrow_int(op_ty, l)?,
                    self.mask_narrow_int(op_ty, r)?,
                ),
            }
        } else {
            (l, r)
        };
        let b = &mut self.builder;
        match pred {
            ICmpPred::Eq => b.i_equal(res_id, None, eff_l, eff_r),
            ICmpPred::Ne => b.i_not_equal(res_id, None, eff_l, eff_r),
            ICmpPred::Ugt => b.u_greater_than(res_id, None, eff_l, eff_r),
            ICmpPred::Uge => b.u_greater_than_equal(res_id, None, eff_l, eff_r),
            ICmpPred::Ult => b.u_less_than(res_id, None, eff_l, eff_r),
            ICmpPred::Ule => b.u_less_than_equal(res_id, None, eff_l, eff_r),
            ICmpPred::Sgt => b.s_greater_than(res_id, None, eff_l, eff_r),
            ICmpPred::Sge => b.s_greater_than_equal(res_id, None, eff_l, eff_r),
            ICmpPred::Slt => b.s_less_than(res_id, None, eff_l, eff_r),
            ICmpPred::Sle => b.s_less_than_equal(res_id, None, eff_l, eff_r),
        }
        .map_err(|e| emit_err(format!("icmp {pred:?}: {e}")))
    }

    fn emit_fcmp_ids(
        &mut self,
        pred: FCmpPred,
        op_ty: TypeId,
        l: u32,
        r: u32,
    ) -> Result<u32, TranslateError> {
        let st = self.lower_llvm_type(op_ty, Provenance::Unknown)?;
        let res_spv = match st.vec_lanes() {
            Some(n) => SpvType::Vector(Box::new(SpvType::Bool), n),
            None => SpvType::Bool,
        };
        let res_id = self.spv_type_id(&res_spv);
        match pred {
            FCmpPred::False => {
                let f = self.const_bool(false);
                self.splat_scalar(f, &res_spv)
            }
            FCmpPred::True => {
                let t = self.const_bool(true);
                self.splat_scalar(t, &res_spv)
            }
            FCmpPred::Oeq => self
                .builder
                .f_ord_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp oeq: {e}"))),
            FCmpPred::Ogt => self
                .builder
                .f_ord_greater_than(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp ogt: {e}"))),
            FCmpPred::Oge => self
                .builder
                .f_ord_greater_than_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp oge: {e}"))),
            FCmpPred::Olt => self
                .builder
                .f_ord_less_than(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp olt: {e}"))),
            FCmpPred::Ole => self
                .builder
                .f_ord_less_than_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp ole: {e}"))),
            FCmpPred::One => self
                .builder
                .f_ord_not_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp one: {e}"))),
            FCmpPred::Ord => self
                .builder
                .ordered(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp ord: {e}"))),
            FCmpPred::Uno => self
                .builder
                .unordered(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp uno: {e}"))),
            FCmpPred::Ueq => self
                .builder
                .f_unord_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp ueq: {e}"))),
            FCmpPred::Ugt => self
                .builder
                .f_unord_greater_than(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp ugt: {e}"))),
            FCmpPred::Uge => self
                .builder
                .f_unord_greater_than_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp uge: {e}"))),
            FCmpPred::Ult => self
                .builder
                .f_unord_less_than(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp ult: {e}"))),
            FCmpPred::Ule => self
                .builder
                .f_unord_less_than_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp ule: {e}"))),
            FCmpPred::Une => self
                .builder
                .f_unord_not_equal(res_id, None, l, r)
                .map_err(|e| emit_err(format!("fcmp une: {e}"))),
        }
    }

    fn emit_extract_element(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        res_ty: TypeId,
        vec: &Operand,
        idx: &Operand,
    ) -> Result<u32, TranslateError> {
        let vec_ty = vec
            .ty(fn_ctx.func)
            .ok_or_else(|| emit_err("extractelement vec has no type"))?;
        let vec_id = self.emit_operand(fn_ctx, vec, Provenance::Unknown)?;
        let (elem_ty, lanes) = match self.module.ty(vec_ty) {
            LlvmType::Vector { elem, lanes } => (*elem, *lanes),
            _ => return Ok(vec_id),
        };
        if lanes == 1 {
            return Ok(vec_id);
        }
        // Wide bitcast vectors (`<16 x i8>`, `<128 x i1>`): unpack from `<W x u32>`.
        if lanes > 4 {
            return self.emit_wide_extract_element(fn_ctx, vec_ty, elem_ty, res_ty, vec_id, idx);
        }

        let res_st = self.lower_llvm_type(res_ty, Provenance::Unknown)?;
        let res_st_id = self.spv_type_id(&res_st);
        if let Some(c) = idx.as_const().and_then(Constant::as_u128) {
            let lane = (c as u32).min(lanes - 1);
            self.builder
                .composite_extract(res_st_id, None, vec_id, [lane])
                .map_err(|e| emit_err(format!("extractelement const: {e}")))
        } else {
            let idx_id = self.emit_operand(fn_ctx, idx, Provenance::Unknown)?;
            let idx_u32 = self.coerce_idx_u32(idx_id, idx, fn_ctx)?;
            self.builder
                .vector_extract_dynamic(res_st_id, None, vec_id, idx_u32)
                .map_err(|e| emit_err(format!("extractelement dyn: {e}")))
        }
    }

    fn emit_wide_extract_element(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        vec_ty: TypeId,
        elem_ty: TypeId,
        res_ty: TypeId,
        vec_id: u32,
        idx: &Operand,
    ) -> Result<u32, TranslateError> {
        let vec_st = self.lower_llvm_type(vec_ty, Provenance::Unknown)?;
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let elem_bits = match self.module.ty(elem_ty) {
            LlvmType::Integer(b) => *b,
            LlvmType::Half => 16,
            LlvmType::Float => 32,
            _ => 32,
        };
        let elems_per_word = 32 / elem_bits;
        let idx_val = if let Some(c) = idx.as_const().and_then(Constant::as_u128) {
            let i = c as u32;
            let word_idx = i / elems_per_word;
            let bit_shift = (i % elems_per_word) * elem_bits;
            let word = match &vec_st {
                SpvType::Int(32) => vec_id,
                _ => self
                    .builder
                    .composite_extract(u32_ty, None, vec_id, [word_idx])
                    .map_err(|e| emit_err(format!("wide extract word: {e}")))?,
            };
            if bit_shift == 0 {
                word
            } else {
                let cs = self.const_u32(bit_shift);
                self.builder
                    .shift_right_logical(u32_ty, None, word, cs)
                    .map_err(|e| emit_err(format!("wide extract shr: {e}")))?
            }
        } else {
            let raw_idx = self.emit_operand(fn_ctx, idx, Provenance::Unknown)?;
            let idx_u32 = self.coerce_idx_u32(raw_idx, idx, fn_ctx)?;
            let epw = self.const_u32(elems_per_word);
            let word_idx = self
                .builder
                .u_div(u32_ty, None, idx_u32, epw)
                .map_err(|e| emit_err(format!("wide dyn word_idx: {e}")))?;
            let sub = self
                .builder
                .u_mod(u32_ty, None, idx_u32, epw)
                .map_err(|e| emit_err(format!("wide dyn sub: {e}")))?;
            let eb = self.const_u32(elem_bits);
            let bit_shift = self
                .builder
                .i_mul(u32_ty, None, sub, eb)
                .map_err(|e| emit_err(format!("wide dyn shift: {e}")))?;
            let word = match &vec_st {
                SpvType::Int(32) => vec_id,
                SpvType::Vector(_, _) => self
                    .builder
                    .vector_extract_dynamic(u32_ty, None, vec_id, word_idx)
                    .map_err(|e| emit_err(format!("wide dyn extract: {e}")))?,
                _ => vec_id,
            };
            self.builder
                .shift_right_logical(u32_ty, None, word, bit_shift)
                .map_err(|e| emit_err(format!("wide dyn shr: {e}")))?
        };

        match self.module.ty(res_ty) {
            LlvmType::Integer(1) => {
                let bty = self.spv_type_id(&SpvType::Bool);
                let c1 = self.const_u32(1);
                let c0 = self.const_u32(0);
                let bit = self
                    .builder
                    .bitwise_and(u32_ty, None, idx_val, c1)
                    .map_err(|e| emit_err(format!("wide extract i1 and: {e}")))?;
                self.builder
                    .i_not_equal(bty, None, bit, c0)
                    .map_err(|e| emit_err(format!("wide extract i1 ne: {e}")))
            }
            LlvmType::Integer(bits) if (2..=64).contains(bits) => {
                let storage = spv_storage_int_bits(*bits).unwrap();
                let conv = if storage == 32 {
                    idx_val
                } else {
                    let dst_ty = self.spv_type_id(&SpvType::Int(storage));
                    self.builder
                        .u_convert(dst_ty, None, idx_val)
                        .map_err(|e| emit_err(format!("wide extract i{bits}: {e}")))?
                };
                self.mask_narrow_int(res_ty, conv)
            }
            LlvmType::Half => {
                let u16_ty = self.spv_type_id(&SpvType::Int(16));
                let f16_ty = self.spv_type_id(&SpvType::Float(16));
                let h = self
                    .builder
                    .u_convert(u16_ty, None, idx_val)
                    .map_err(|e| emit_err(format!("wide extract half u16: {e}")))?;
                self.builder
                    .bitcast(f16_ty, None, h)
                    .map_err(|e| emit_err(format!("wide extract half bc: {e}")))
            }
            LlvmType::Float => {
                let f32_ty = self.spv_type_id(&SpvType::f32());
                self.builder
                    .bitcast(f32_ty, None, idx_val)
                    .map_err(|e| emit_err(format!("wide extract f32 bc: {e}")))
            }
            _ => Ok(idx_val),
        }
    }

    fn emit_insert_element(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        res_ty: TypeId,
        vec: &Operand,
        elem: &Operand,
        idx: &Operand,
    ) -> Result<u32, TranslateError> {
        let elem_id = self.emit_operand(fn_ctx, elem, Provenance::Unknown)?;
        let lanes = match self.module.ty(res_ty) {
            LlvmType::Vector { lanes, .. } => *lanes,
            _ => return Ok(elem_id),
        };
        if lanes == 1 {
            return Ok(elem_id);
        }
        let vec_id = self.emit_operand(fn_ctx, vec, Provenance::Unknown)?;
        let res_st = self.lower_llvm_type(res_ty, Provenance::Unknown)?;
        let res_st_id = self.spv_type_id(&res_st);
        if let Some(c) = idx.as_const().and_then(Constant::as_u128) {
            let lane = (c as u32).min(lanes - 1);
            self.builder
                .composite_insert(res_st_id, None, elem_id, vec_id, [lane])
                .map_err(|e| emit_err(format!("insertelement const: {e}")))
        } else {
            let idx_id = self.emit_operand(fn_ctx, idx, Provenance::Unknown)?;
            let idx_u32 = self.coerce_idx_u32(idx_id, idx, fn_ctx)?;
            self.builder
                .vector_insert_dynamic(res_st_id, None, vec_id, elem_id, idx_u32)
                .map_err(|e| emit_err(format!("insertelement dyn: {e}")))
        }
    }

    fn emit_shuffle_vector(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        res_ty: TypeId,
        v1: &Operand,
        v2: &Operand,
        mask: &[i32],
    ) -> Result<u32, TranslateError> {
        let v1_ty = v1
            .ty(fn_ctx.func)
            .ok_or_else(|| emit_err("shufflevector v1 has no type"))?;
        let (elem_ty, in_lanes) = match self.module.ty(v1_ty) {
            LlvmType::Vector { elem, lanes } => (*elem, *lanes),
            _ => return Err(emit_err("shufflevector v1 is not a vector")),
        };
        let v1_id = self.emit_operand(fn_ctx, v1, Provenance::Unknown)?;
        let v2_id = self.emit_operand(fn_ctx, v2, Provenance::Unknown)?;

        let out_lanes = mask.len() as u32;
        let elem_spv = self.lower_llvm_type(elem_ty, Provenance::Unknown)?;
        let elem_spv_id = self.spv_type_id(&elem_spv);

        if out_lanes == 1 {
            let m = mask[0];
            if m < 0 {
                return Ok(self.undef(&elem_spv));
            }
            let mu = m as u32;
            if in_lanes == 1 {
                return Ok(if mu == 0 { v1_id } else { v2_id });
            }
            let (src, lane) = if mu < in_lanes {
                (v1_id, mu)
            } else {
                (v2_id, mu - in_lanes)
            };
            return self
                .builder
                .composite_extract(elem_spv_id, None, src, [lane])
                .map_err(|e| emit_err(format!("shuffle out1 extract: {e}")));
        }

        let res_st = self.lower_llvm_type(res_ty, Provenance::Unknown)?;
        let res_st_id = self.spv_type_id(&res_st);

        // If inputs are `<1 x T>` (lowered to scalar `T`), construct output vector directly!
        if in_lanes == 1 {
            let mut comps = Vec::with_capacity(mask.len());
            for &m in mask {
                if m < 0 {
                    comps.push(self.undef(&elem_spv));
                } else if m == 0 {
                    comps.push(v1_id);
                } else {
                    comps.push(v2_id);
                }
            }
            return self
                .builder
                .composite_construct(res_st_id, None, comps)
                .map_err(|e| emit_err(format!("shuffle from v1 construct: {e}")));
        }

        let spv_mask: Vec<u32> = mask
            .iter()
            .map(|&m| if m < 0 { u32::MAX } else { m as u32 })
            .collect();
        self.builder
            .vector_shuffle(res_st_id, None, v1_id, v2_id, spv_mask)
            .map_err(|e| emit_err(format!("OpVectorShuffle: {e}")))
    }

    fn coerce_idx_u32(
        &mut self,
        idx_id: u32,
        idx: &Operand,
        fn_ctx: &FnEmitCtx<'_>,
    ) -> Result<u32, TranslateError> {
        let idx_ty_opt = idx.ty(fn_ctx.func);
        let bits = idx_ty_opt
            .map(|t| match self.module.ty(t) {
                LlvmType::Integer(b) => *b,
                _ => 32,
            })
            .unwrap_or(32);
        let u32_ty = self.spv_type_id(&SpvType::u32());
        if bits == 1 {
            let c1 = self.const_u32(1);
            let c0 = self.const_u32(0);
            return self
                .builder
                .select(u32_ty, None, idx_id, c1, c0)
                .map_err(|e| emit_err(format!("coerce_idx_u32 i1: {e}")));
        }
        let clean = if let Some(t) = idx_ty_opt {
            self.mask_narrow_int(t, idx_id)?
        } else {
            idx_id
        };
        let storage = spv_storage_int_bits(bits).unwrap_or(32);
        if storage == 32 {
            return Ok(clean);
        }
        self.builder
            .u_convert(u32_ty, None, clean)
            .map_err(|e| emit_err(format!("coerce_idx_u32: {e}")))
    }

    fn emit_call(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        callee: &Callee,
        ret_ty: TypeId,
        args: &[Operand],
        res_prov: Provenance,
    ) -> Result<Option<u32>, TranslateError> {
        let Callee::Direct(callee_id) = callee else {
            return Err(emit_err("indirect function calls are not supported in SPIR-V"));
        };
        let target = self.module.func(*callee_id);
        let name = target.name.clone();

        if !target.is_declaration {
            let child_ctx = callee_context(self.module, target, args, Some(fn_ctx.prov));
            let spv_fn_id = self
                .func_ids
                .get(&child_ctx)
                .copied()
                .ok_or_else(|| emit_err(format!("missing SPIR-V function for context {child_ctx:?}")))?;
            let child_fp = self.all_provs.get(&child_ctx);
            let child_ret_prov = child_fp.map_or(res_prov, |fp| fp.return_prov);
            let ret_spv = self.lower_llvm_type(ret_ty, child_ret_prov)?;
            let ret_spv_id = self.spv_type_id(&ret_spv);
            let mut spv_args = Vec::with_capacity(args.len());
            for (i, arg) in args.iter().enumerate() {
                let ap = child_ctx
                    .param_provs
                    .get(i)
                    .copied()
                    .unwrap_or(Provenance::Unknown);
                spv_args.push(self.emit_operand(fn_ctx, arg, ap)?);
            }
            let call_res = self
                .builder
                .function_call(ret_spv_id, None, spv_fn_id, spv_args)
                .map_err(|e| emit_err(format!("OpFunctionCall {name}: {e}")))?;
            return Ok(if matches!(ret_spv, SpvType::Void) {
                None
            } else {
                Some(call_res)
            });
        }

        // External declarations and intrinsics.
        if is_noop_intrinsic(&name) {
            return Ok(None);
        }

        // Memory intrinsics.
        if name.starts_with("llvm.memcpy.") && args.len() >= 3 {
            self.emit_memcpy_or_memmove(fn_ctx, &args[0], &args[1], &args[2], false)?;
            return Ok(None);
        }
        if name.starts_with("llvm.memmove.") && args.len() >= 3 {
            self.emit_memcpy_or_memmove(fn_ctx, &args[0], &args[1], &args[2], true)?;
            return Ok(None);
        }
        if name.starts_with("llvm.memset.") && args.len() >= 3 {
            self.emit_memset(fn_ctx, &args[0], &args[1], &args[2])?;
            return Ok(None);
        }

        // LLVM scalar/vector math & bit intrinsics.
        if name.starts_with("llvm.") {
            return self.emit_llvm_intrinsic(fn_ctx, &name, ret_ty, args);
        }

        // Metal synchronization, subgroup, texture, and atomic declarations.
        if name.contains("threadgroup_barrier") {
            let mem_flags = args
                .first()
                .and_then(Operand::as_const)
                .and_then(Constant::as_u128)
                .unwrap_or(2) as u32;
            let mut sem = MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY;
            if (mem_flags & 1) != 0 {
                sem |= MemorySemantics::UNIFORM_MEMORY;
            }
            let scope_wg = self.const_u32(Scope::Workgroup as u32);
            let sem_id = self.const_u32(sem.bits());
            self.builder
                .control_barrier(scope_wg, scope_wg, sem_id)
                .map_err(|e| emit_err(format!("OpControlBarrier: {e}")))?;
            return Ok(None);
        }

        if name.contains("simd_ballot") {
            return self.emit_simd_ballot(fn_ctx, args);
        }

        if name.contains("texture2d") && name.contains("sample") {
            return Ok(Some(self.emit_texture2d_sample(fn_ctx, args)?));
        }

        if name.contains("atomic_") {
            return self.emit_metal_atomic(fn_ctx, &name, ret_ty, args);
        }

        // Rosemary MetalRT -> Vulkan VK_KHR_ray_query intrinsics.
        if name.starts_with("__rosemary_rq_") {
            return self.emit_ray_query_intrinsic(fn_ctx, &name, ret_ty, args);
        }

        // Metal stdlib math/vector functions (`_ZN5metal...` and `_ZN5metal4fast...`).
        if name.starts_with("_ZN5metal") {
            return self.emit_metal_stdlib_call(fn_ctx, &name, ret_ty, args);
        }

        Err(emit_err(format!(
            "unhandled external declaration `{name}`"
        )))
    }

    fn emit_llvm_intrinsic(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        name: &str,
        ret_ty: TypeId,
        args: &[Operand],
    ) -> Result<Option<u32>, TranslateError> {
        let st = self.lower_llvm_type(ret_ty, Provenance::Unknown)?;
        let st_id = self.spv_type_id(&st);

        if name.starts_with("llvm.fmuladd.") || name.starts_with("llvm.fma.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let c = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Fma, &[a, b, c])?));
        }
        if name.starts_with("llvm.fabs.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::FAbs, &[x])?));
        }
        if name.starts_with("llvm.copysign.") {
            let mag = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let sgn = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            return Ok(Some(self.emit_copysign(&st, mag, sgn)?));
        }
        if name.starts_with("llvm.fshl.") || name.starts_with("llvm.fshr.") {
            let is_left = name.starts_with("llvm.fshl.");
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let s = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
            return Ok(Some(self.emit_funnel_shift(&st, is_left, a, b, s)?));
        }
        if name.starts_with("llvm.scmp.") || name.starts_with("llvm.ucmp.") {
            let is_signed = name.starts_with("llvm.scmp.");
            let arg_ty = args[0]
                .ty(fn_ctx.func)
                .ok_or_else(|| emit_err(format!("{name}: missing operand type")))?;
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let gt = self.emit_icmp_ids(
                if is_signed {
                    ICmpPred::Sgt
                } else {
                    ICmpPred::Ugt
                },
                arg_ty,
                Provenance::Unknown,
                a,
                b,
            )?;
            let lt = self.emit_icmp_ids(
                if is_signed {
                    ICmpPred::Slt
                } else {
                    ICmpPred::Ult
                },
                arg_ty,
                Provenance::Unknown,
                a,
                b,
            )?;
            let ret_llvm_bits = match self.module.ty(ret_ty) {
                LlvmType::Integer(bits) => *bits,
                LlvmType::Vector { elem, .. } => match self.module.ty(*elem) {
                    LlvmType::Integer(bits) => *bits,
                    _ => 32,
                },
                _ => 32,
            };
            let c1_s = self.const_int(ret_llvm_bits, 1);
            let c0_s = self.const_int(ret_llvm_bits, 0);
            let cm1_s = self.const_int(ret_llvm_bits, u64::MAX);
            let c1 = self.splat_scalar(c1_s, &st)?;
            let c0 = self.splat_scalar(c0_s, &st)?;
            let cm1 = self.splat_scalar(cm1_s, &st)?;
            let lt_or_eq = self
                .builder
                .select(st_id, None, lt, cm1, c0)
                .map_err(|e| emit_err(format!("{name} select lt: {e}")))?;
            let res = self
                .builder
                .select(st_id, None, gt, c1, lt_or_eq)
                .map_err(|e| emit_err(format!("{name} select gt: {e}")))?;
            return Ok(Some(res));
        }
        if name.starts_with("llvm.ctpop.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let x = self.mask_narrow_int(ret_ty, x)?;
            return Ok(Some(self.emit_popcount(&st, x)?));
        }
        if name.starts_with("llvm.ctlz.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.emit_clz_u32(x)?));
        }
        if name.starts_with("llvm.cttz.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.emit_ctz_u32(x)?));
        }
        if name.starts_with("llvm.bitreverse.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(
                self.builder
                    .bit_reverse(st_id, None, x)
                    .map_err(|e| emit_err(format!("bitreverse: {e}")))?,
            ));
        }
        if name.starts_with("llvm.abs.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let x = self.sext_narrow_int(ret_ty, x)?;
            let res = self.glsl_op(st_id, GlslStd450Op::SAbs, &[x])?;
            return Ok(Some(self.mask_narrow_int(ret_ty, res)?));
        }
        if name.starts_with("llvm.smin.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let a = self.sext_narrow_int(ret_ty, a)?;
            let b = self.sext_narrow_int(ret_ty, b)?;
            let res = self.glsl_op(st_id, GlslStd450Op::SMin, &[a, b])?;
            return Ok(Some(self.mask_narrow_int(ret_ty, res)?));
        }
        if name.starts_with("llvm.smax.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let a = self.sext_narrow_int(ret_ty, a)?;
            let b = self.sext_narrow_int(ret_ty, b)?;
            let res = self.glsl_op(st_id, GlslStd450Op::SMax, &[a, b])?;
            return Ok(Some(self.mask_narrow_int(ret_ty, res)?));
        }
        if name.starts_with("llvm.umin.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let a = self.mask_narrow_int(ret_ty, a)?;
            let b = self.mask_narrow_int(ret_ty, b)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::UMin, &[a, b])?));
        }
        if name.starts_with("llvm.umax.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let a = self.mask_narrow_int(ret_ty, a)?;
            let b = self.mask_narrow_int(ret_ty, b)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::UMax, &[a, b])?));
        }
        if name.starts_with("llvm.minnum.") || name.starts_with("llvm.minimum.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::NMin, &[a, b])?));
        }
        if name.starts_with("llvm.maxnum.") || name.starts_with("llvm.maximum.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::NMax, &[a, b])?));
        }
        if name.starts_with("llvm.floor.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Floor, &[x])?));
        }
        if name.starts_with("llvm.ceil.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Ceil, &[x])?));
        }
        if name.starts_with("llvm.round.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Round, &[x])?));
        }
        if name.starts_with("llvm.trunc.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Trunc, &[x])?));
        }
        if name.starts_with("llvm.sqrt.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Sqrt, &[x])?));
        }
        if name.starts_with("llvm.sin.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Sin, &[x])?));
        }
        if name.starts_with("llvm.cos.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Cos, &[x])?));
        }
        if name.starts_with("llvm.exp.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Exp, &[x])?));
        }
        if name.starts_with("llvm.exp2.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Exp2, &[x])?));
        }
        if name.starts_with("llvm.log.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Log, &[x])?));
        }
        if name.starts_with("llvm.log2.") {
            let x = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Log2, &[x])?));
        }
        if name.starts_with("llvm.pow.") {
            let a = self.emit_operand(fn_ctx, &args[0], Provenance::Unknown)?;
            let b = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            return Ok(Some(self.glsl_op(st_id, GlslStd450Op::Pow, &[a, b])?));
        }

        Err(emit_err(format!("unsupported LLVM intrinsic `{name}`")))
    }

    fn emit_metal_stdlib_call(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        mangled: &str,
        ret_ty: TypeId,
        args: &[Operand],
    ) -> Result<Option<u32>, TranslateError> {
        let (fn_name, param_suffix) = parse_metal_mangled(mangled)
            .ok_or_else(|| emit_err(format!("cannot parse metal symbol `{mangled}`")))?;
        let ret_st = self.lower_llvm_type(ret_ty, Provenance::Unknown)?;
        let ret_st_id = self.spv_type_id(&ret_st);

        let mut a0 = || self.emit_operand(fn_ctx, &args[0], Provenance::Unknown);

        let res = match fn_name {
            "sin" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Sin, &[x])?
            }
            "cos" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Cos, &[x])?
            }
            "tan" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Tan, &[x])?
            }
            "asin" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Asin, &[x])?
            }
            "acos" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Acos, &[x])?
            }
            "atan" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Atan, &[x])?
            }
            "atan2" => {
                let y = a0()?;
                let x = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::Atan2, &[y, x])?
            }
            "sinh" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Sinh, &[x])?
            }
            "cosh" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Cosh, &[x])?
            }
            "tanh" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Tanh, &[x])?
            }
            "exp" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Exp, &[x])?
            }
            "log" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Log, &[x])?
            }
            "log2" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Log2, &[x])?
            }
            "sqrt" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Sqrt, &[x])?
            }
            "rsqrt" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::InverseSqrt, &[x])?
            }
            "pow" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::Pow, &[x, y])?
            }
            "floor" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Floor, &[x])?
            }
            "ceil" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Ceil, &[x])?
            }
            "round" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Round, &[x])?
            }
            "fabs" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::FAbs, &[x])?
            }
            "abs" => {
                let x = a0()?;
                let op = if ret_st.is_float_or_fvec() {
                    GlslStd450Op::FAbs
                } else {
                    GlslStd450Op::SAbs
                };
                self.glsl_op(ret_st_id, op, &[x])?
            }
            "fmax" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::NMax, &[x, y])?
            }
            "fmin" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::NMin, &[x, y])?
            }
            "max" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let op = if ret_st.is_float_or_fvec() {
                    GlslStd450Op::FMax
                } else if is_unsigned_mangled_suffix(param_suffix) {
                    GlslStd450Op::UMax
                } else {
                    GlslStd450Op::SMax
                };
                self.glsl_op(ret_st_id, op, &[x, y])?
            }
            "min" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let op = if ret_st.is_float_or_fvec() {
                    GlslStd450Op::FMin
                } else if is_unsigned_mangled_suffix(param_suffix) {
                    GlslStd450Op::UMin
                } else {
                    GlslStd450Op::SMin
                };
                self.glsl_op(ret_st_id, op, &[x, y])?
            }
            "clamp" => {
                let x = a0()?;
                let lo_raw = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let hi_raw = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                let lo = self.maybe_splat_arg(&args[1], lo_raw, fn_ctx, &ret_st)?;
                let hi = self.maybe_splat_arg(&args[2], hi_raw, fn_ctx, &ret_st)?;
                let op = if ret_st.is_float_or_fvec() {
                    GlslStd450Op::FClamp
                } else if is_unsigned_mangled_suffix(param_suffix) {
                    GlslStd450Op::UClamp
                } else {
                    GlslStd450Op::SClamp
                };
                self.glsl_op(ret_st_id, op, &[x, lo, hi])?
            }
            "saturate" => {
                let x = a0()?;
                let zero_s = if matches!(ret_st.scalar_elem(), SpvType::Float(16)) {
                    self.const_f16_bits(0)
                } else {
                    self.const_f32(0.0)
                };
                let one_s = if matches!(ret_st.scalar_elem(), SpvType::Float(16)) {
                    self.const_f16_bits(0x3c00)
                } else {
                    self.const_f32(1.0)
                };
                let lo = self.splat_scalar(zero_s, &ret_st)?;
                let hi = self.splat_scalar(one_s, &ret_st)?;
                self.glsl_op(ret_st_id, GlslStd450Op::FClamp, &[x, lo, hi])?
            }
            "mix" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let t_raw = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                let t = self.maybe_splat_arg(&args[2], t_raw, fn_ctx, &ret_st)?;
                self.glsl_op(ret_st_id, GlslStd450Op::FMix, &[x, y, t])?
            }
            "smoothstep" => {
                let e0 = a0()?;
                let e1 = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let x = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::SmoothStep, &[e0, e1, x])?
            }
            "fmod" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.builder
                    .f_rem(ret_st_id, None, x, y)
                    .map_err(|e| emit_err(format!("metal::fmod FRem: {e}")))?
            }
            "copysign" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.emit_copysign(&ret_st, x, y)?
            }
            "ldexp" => {
                let x = a0()?;
                let exp = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::Ldexp, &[x, exp])?
            }
            "hypot" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let xx = self
                    .builder
                    .f_mul(ret_st_id, None, x, x)
                    .map_err(|e| emit_err(format!("hypot xx: {e}")))?;
                let yy = self
                    .builder
                    .f_mul(ret_st_id, None, y, y)
                    .map_err(|e| emit_err(format!("hypot yy: {e}")))?;
                let sum = self
                    .builder
                    .f_add(ret_st_id, None, xx, yy)
                    .map_err(|e| emit_err(format!("hypot add: {e}")))?;
                self.glsl_op(ret_st_id, GlslStd450Op::Sqrt, &[sum])?
            }
            "dot" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.builder
                    .dot(ret_st_id, None, x, y)
                    .map_err(|e| emit_err(format!("OpDot: {e}")))?
            }
            "cross" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::Cross, &[x, y])?
            }
            "distance" => {
                let x = a0()?;
                let y = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::Distance, &[x, y])?
            }
            "normalize" => {
                let x = a0()?;
                self.glsl_op(ret_st_id, GlslStd450Op::Normalize, &[x])?
            }
            "faceforward" => {
                let n = a0()?;
                let i = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let nref = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::FaceForward, &[n, i, nref])?
            }
            "reflect" => {
                let i = a0()?;
                let n = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::Reflect, &[i, n])?
            }
            "refract" => {
                let i = a0()?;
                let n = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let eta = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                self.glsl_op(ret_st_id, GlslStd450Op::Refract, &[i, n, eta])?
            }
            "sincos" => {
                let x = a0()?;
                let sin_val = self.glsl_op(ret_st_id, GlslStd450Op::Sin, &[x])?;
                let cos_val = self.glsl_op(ret_st_id, GlslStd450Op::Cos, &[x])?;
                // Store `cos_val` into out-pointer `args[1]`.
                let out_p = ptr_prov(self.module, &args[1], fn_ctx.prov);
                let out_addr = self.emit_operand(fn_ctx, &args[1], out_p)?;
                let (_, align) = self.module.type_size_align(ret_ty);
                match out_p {
                    Provenance::Psb => {
                        self.emit_psb_store(ret_ty, out_addr, cos_val, align as u32, Provenance::Unknown)?;
                    }
                    Provenance::PrivateScratch | Provenance::TypedLocal => {
                        if let Operand::Value(pv) = &args[1]
                            && let Some(&(var_id, _)) = fn_ctx.typed_locals.get(pv)
                        {
                            self.builder
                                .store(var_id, cos_val, None, [])
                                .map_err(|e| emit_err(format!("sincos local store: {e}")))?;
                        } else if let Some(var) = self.scratch_var {
                            self.emit_word_array_store(
                                var,
                                StorageClass::Private,
                                ret_ty,
                                out_addr,
                                cos_val,
                                align as u32,
                                Provenance::Unknown,
                            )?;
                        }
                    }
                    Provenance::Workgroup => {
                        if let Some(var) = self.workgroup_var {
                            self.emit_word_array_store(
                                var,
                                StorageClass::Workgroup,
                                ret_ty,
                                out_addr,
                                cos_val,
                                align as u32,
                                Provenance::Unknown,
                            )?;
                        }
                    }
                    _ => {}
                }
                sin_val
            }
            "isfinite" => {
                let x = a0()?;
                let is_nan = self
                    .builder
                    .is_nan(ret_st_id, None, x)
                    .map_err(|e| emit_err(format!("isfinite isnan: {e}")))?;
                let is_inf = self
                    .builder
                    .is_inf(ret_st_id, None, x)
                    .map_err(|e| emit_err(format!("isfinite isinf: {e}")))?;
                let bad = self
                    .builder
                    .logical_or(ret_st_id, None, is_nan, is_inf)
                    .map_err(|e| emit_err(format!("isfinite or: {e}")))?;
                self.builder
                    .logical_not(ret_st_id, None, bad)
                    .map_err(|e| emit_err(format!("isfinite not: {e}")))?
            }
            "isnan" => {
                let x = a0()?;
                self.builder
                    .is_nan(ret_st_id, None, x)
                    .map_err(|e| emit_err(format!("isnan: {e}")))?
            }
            "all" => {
                let v = a0()?;
                let arg_ty = args[0]
                    .ty(fn_ctx.func)
                    .ok_or_else(|| emit_err("metal::all missing arg type"))?;
                let arg_st = self.lower_llvm_type(arg_ty, Provenance::Unknown)?;
                if arg_st == SpvType::Bool {
                    v
                } else if let SpvType::Vector(elem, lanes) = &arg_st {
                    let bvec_spv = SpvType::Vector(Box::new(SpvType::Bool), *lanes);
                    let bvec_id = self.spv_type_id(&bvec_spv);
                    let bvec = if matches!(**elem, SpvType::Bool) {
                        v
                    } else {
                        let zero = self.const_null(&arg_st);
                        self.builder
                            .i_not_equal(bvec_id, None, v, zero)
                            .map_err(|e| emit_err(format!("metal::all ne0: {e}")))?
                    };
                    self.builder
                        .all(ret_st_id, None, bvec)
                        .map_err(|e| emit_err(format!("OpAll: {e}")))?
                } else {
                    let zero = self.const_null(&arg_st);
                    self.builder
                        .i_not_equal(ret_st_id, None, v, zero)
                        .map_err(|e| emit_err(format!("metal::all scalar ne0: {e}")))?
                }
            }
            "select" => {
                // MSL `metal::select(false_val, true_val, cond)` returns `cond ? true_val : false_val`.
                let false_v = a0()?;
                let true_v = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let cond_raw = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                let cond_ty = args[2]
                    .ty(fn_ctx.func)
                    .ok_or_else(|| emit_err("metal::select cond missing type"))?;
                let cond_st = self.lower_llvm_type(cond_ty, Provenance::Unknown)?;
                let bcond = if cond_st.is_bool_or_bvec() {
                    cond_raw
                } else {
                    let b_spv = match cond_st.vec_lanes() {
                        Some(n) => SpvType::Vector(Box::new(SpvType::Bool), n),
                        None => SpvType::Bool,
                    };
                    let b_id = self.spv_type_id(&b_spv);
                    let zero = self.const_null(&cond_st);
                    self.builder
                        .i_not_equal(b_id, None, cond_raw, zero)
                        .map_err(|e| emit_err(format!("metal::select cond ne0: {e}")))?
                };
                self.builder
                    .select(ret_st_id, None, bcond, true_v, false_v)
                    .map_err(|e| emit_err(format!("metal::select OpSelect: {e}")))?
            }
            "popcount" => {
                let x = a0()?;
                self.emit_popcount(&ret_st, x)?
            }
            "clz" => {
                let x = a0()?;
                self.emit_clz_u32(x)?
            }
            "ctz" => {
                let x = a0()?;
                self.emit_ctz_u32(x)?
            }
            "reverse_bits" => {
                let x = a0()?;
                self.builder
                    .bit_reverse(ret_st_id, None, x)
                    .map_err(|e| emit_err(format!("reverse_bits: {e}")))?
            }
            other => {
                return Err(emit_err(format!(
                    "unsupported metal stdlib call `{other}` ({mangled})"
                )));
            }
        };

        Ok(Some(res))
    }

    fn emit_simd_ballot(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        args: &[Operand],
    ) -> Result<Option<u32>, TranslateError> {
        self.require_capability(Capability::GroupNonUniform);
        self.require_capability(Capability::GroupNonUniformBallot);

        // Signature: `void _ZN5metal11simd_ballotEb(ptr sret %out, i1 %pred)`.
        let pred_op = if args.len() >= 2 { &args[1] } else { &args[0] };
        let pred = self.emit_operand(fn_ctx, pred_op, Provenance::Unknown)?;
        let scope_sg = self.const_u32(Scope::Subgroup as u32);
        let v4u_ty = self.spv_type_id(&SpvType::v4u32());
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let u64_ty = self.spv_type_id(&SpvType::u64());

        let ballot = self
            .builder
            .group_non_uniform_ballot(v4u_ty, None, scope_sg, pred)
            .map_err(|e| emit_err(format!("OpGroupNonUniformBallot: {e}")))?;
        let lo32 = self
            .builder
            .composite_extract(u32_ty, None, ballot, [0])
            .map_err(|e| emit_err(format!("ballot lo32: {e}")))?;
        let hi32 = self
            .builder
            .composite_extract(u32_ty, None, ballot, [1])
            .map_err(|e| emit_err(format!("ballot hi32: {e}")))?;
        let lo64 = self
            .builder
            .u_convert(u64_ty, None, lo32)
            .map_err(|e| emit_err(format!("ballot lo64: {e}")))?;
        let hi64 = self
            .builder
            .u_convert(u64_ty, None, hi32)
            .map_err(|e| emit_err(format!("ballot hi64: {e}")))?;
        let c32 = self.const_u64(32);
        let hi_sh = self
            .builder
            .shift_left_logical(u64_ty, None, hi64, c32)
            .map_err(|e| emit_err(format!("ballot shl: {e}")))?;
        let vote_u64 = self
            .builder
            .bitwise_or(u64_ty, None, lo64, hi_sh)
            .map_err(|e| emit_err(format!("ballot or: {e}")))?;

        if args.len() >= 2 {
            let out_p = ptr_prov(self.module, &args[0], fn_ctx.prov);
            let out_addr = self.emit_operand(fn_ctx, &args[0], out_p)?;
            // Store 64-bit vote into `sret` destination (typically PrivateScratch).
            match out_p {
                Provenance::Psb => self.emit_psb_raw_store(&SpvType::u64(), out_addr, vote_u64, 8)?,
                Provenance::PrivateScratch | Provenance::TypedLocal => {
                    if let Some(var) = self.scratch_var {
                        let lo = self
                            .builder
                            .u_convert(u32_ty, None, vote_u64)
                            .map_err(|e| emit_err(format!("ballot store lo: {e}")))?;
                        let hi_s = self
                            .builder
                            .shift_right_logical(u64_ty, None, vote_u64, c32)
                            .map_err(|e| emit_err(format!("ballot store shr: {e}")))?;
                        let hi = self
                            .builder
                            .u_convert(u32_ty, None, hi_s)
                            .map_err(|e| emit_err(format!("ballot store hi: {e}")))?;
                        let c2 = self.const_u32(2);
                        let w0 = self
                            .builder
                            .shift_right_logical(u32_ty, None, out_addr, c2)
                            .map_err(|e| emit_err(format!("ballot w0: {e}")))?;
                        let c1 = self.const_u32(1);
                        let w1 = self
                            .builder
                            .i_add(u32_ty, None, w0, c1)
                            .map_err(|e| emit_err(format!("ballot w1: {e}")))?;
                        self.store_u32_word(var, StorageClass::Private, w0, lo)?;
                        self.store_u32_word(var, StorageClass::Private, w1, hi)?;
                    }
                }
                _ => {}
            }
            Ok(None)
        } else {
            Ok(Some(vote_u64))
        }
    }

    /// Lower `metal::texture2d<float, access::sample>::sample(this_tex, sampler_byval, uv)`
    /// via Set 0 Binding 0 (runtime 2D image array) + Binding 1 (8 static samplers),
    /// with null-handle guard (`tid == 0` -> `vec4(0.0)`).
    fn emit_texture2d_sample(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        args: &[Operand],
    ) -> Result<u32, TranslateError> {
        let tex_var = self
            .bindless_tex_var
            .ok_or_else(|| emit_err("texture2d::sample without bindless texture table"))?;
        let samp_var = self
            .bindless_samp_var
            .ok_or_else(|| emit_err("texture2d::sample without bindless sampler array"))?;
        let img2d_ty = self.img2d_ty.unwrap();
        let samp_ty = self.sampler_ty.unwrap();
        let sampled_img_ty = self.sampled_img_ty.unwrap();

        let u32_ty = self.spv_type_id(&SpvType::u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let v4f_ty = self.spv_type_id(&SpvType::v4f32());

        // arg0: pointer to `texture2d { uint64_t handle; }` -> load low 32-bit slot `tid`.
        let tex_p = ptr_prov(self.module, &args[0], fn_ctx.prov);
        let tex_addr = self.emit_operand(fn_ctx, &args[0], tex_p)?;
        let tid = self.read_raw_u32(tex_p, tex_addr, 4)?;

        // arg1: pointer to `metal::sampler { uint32_t state; }` -> load `state`
        // and map `(state & 3) | ((state >> 6) & 4)` -> `sid` in `0..7`.
        let samp_p = ptr_prov(self.module, &args[1], fn_ctx.prov);
        let samp_addr = self.emit_operand(fn_ctx, &args[1], samp_p)?;
        let state = self.read_raw_u32(samp_p, samp_addr, 4)?;
        let c3 = self.const_u32(3);
        let c4 = self.const_u32(4);
        let c6 = self.const_u32(6);
        let addr_bits = self
            .builder
            .bitwise_and(u32_ty, None, state, c3)
            .map_err(|e| emit_err(format!("sampler addr_bits: {e}")))?;
        let filt_sh = self
            .builder
            .shift_right_logical(u32_ty, None, state, c6)
            .map_err(|e| emit_err(format!("sampler filt_sh: {e}")))?;
        let filt_bit = self
            .builder
            .bitwise_and(u32_ty, None, filt_sh, c4)
            .map_err(|e| emit_err(format!("sampler filt_bit: {e}")))?;
        let sid = self
            .builder
            .bitwise_or(u32_ty, None, addr_bits, filt_bit)
            .map_err(|e| emit_err(format!("sampler sid: {e}")))?;

        // arg2: `float2 uv`.
        let uv = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;

        // Guard `tid == 0` -> return `vec4(0.0)` without touching descriptor slot 0.
        let c0 = self.const_u32(0);
        let is_valid = self
            .builder
            .i_not_equal(bool_ty, None, tid, c0)
            .map_err(|e| emit_err(format!("tex tid!=0: {e}")))?;

        let pre_bb = fn_ctx.current_spv_block;
        let sample_bb = self.builder.id();
        let merge_bb = self.builder.id();

        self.builder
            .selection_merge(merge_bb, SelectionControl::NONE)
            .map_err(|e| emit_err(format!("tex selection_merge: {e}")))?;
        self.builder
            .branch_conditional(is_valid, sample_bb, merge_bb, [])
            .map_err(|e| emit_err(format!("tex br_cond: {e}")))?;

        self.builder
            .begin_block(Some(sample_bb))
            .map_err(|e| emit_err(format!("tex sample_bb: {e}")))?;

        let tid_nu = self
            .builder
            .copy_object(u32_ty, None, tid)
            .map_err(|e| emit_err(format!("tex tid copy: {e}")))?;
        self.builder
            .decorate(tid_nu, Decoration::NonUniform, std::iter::empty::<SpvOp>());

        let img_ptr_ty =
            self.builder
                .type_pointer(None, StorageClass::UniformConstant, img2d_ty);
        let img_ptr = self
            .builder
            .access_chain(img_ptr_ty, None, tex_var, [tid_nu])
            .map_err(|e| emit_err(format!("tex access_chain: {e}")))?;
        self.builder
            .decorate(img_ptr, Decoration::NonUniform, std::iter::empty::<SpvOp>());
        let img_val = self
            .builder
            .load(img2d_ty, None, img_ptr, None, [])
            .map_err(|e| emit_err(format!("tex img load: {e}")))?;
        self.builder
            .decorate(img_val, Decoration::NonUniform, std::iter::empty::<SpvOp>());

        let sid_nu = self
            .builder
            .copy_object(u32_ty, None, sid)
            .map_err(|e| emit_err(format!("samp sid copy: {e}")))?;
        self.builder
            .decorate(sid_nu, Decoration::NonUniform, std::iter::empty::<SpvOp>());

        let samp_ptr_ty =
            self.builder
                .type_pointer(None, StorageClass::UniformConstant, samp_ty);
        let samp_ptr = self
            .builder
            .access_chain(samp_ptr_ty, None, samp_var, [sid_nu])
            .map_err(|e| emit_err(format!("samp access_chain: {e}")))?;
        self.builder
            .decorate(samp_ptr, Decoration::NonUniform, std::iter::empty::<SpvOp>());
        let samp_val = self
            .builder
            .load(samp_ty, None, samp_ptr, None, [])
            .map_err(|e| emit_err(format!("samp load: {e}")))?;
        self.builder
            .decorate(samp_val, Decoration::NonUniform, std::iter::empty::<SpvOp>());

        let sampled_img = self
            .builder
            .sampled_image(sampled_img_ty, None, img_val, samp_val)
            .map_err(|e| emit_err(format!("OpSampledImage: {e}")))?;
        let lod0 = self.const_f32(0.0);
        let sampled = self
            .builder
            .image_sample_explicit_lod(
                v4f_ty,
                None,
                sampled_img,
                uv,
                rspirv::spirv::ImageOperands::LOD,
                [SpvOp::IdRef(lod0)],
            )
            .map_err(|e| emit_err(format!("OpImageSampleExplicitLod: {e}")))?;
        self.builder
            .branch(merge_bb)
            .map_err(|e| emit_err(format!("tex br merge: {e}")))?;

        self.builder
            .begin_block(Some(merge_bb))
            .map_err(|e| emit_err(format!("tex merge_bb: {e}")))?;
        fn_ctx.current_spv_block = merge_bb;

        let zero_v4 = self.const_null(&SpvType::v4f32());
        self.builder
            .phi(v4f_ty, None, [(sampled, sample_bb), (zero_v4, pre_bb)])
            .map_err(|e| emit_err(format!("tex phi: {e}")))
    }

    fn emit_metal_atomic(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        name: &str,
        ret_ty: TypeId,
        args: &[Operand],
    ) -> Result<Option<u32>, TranslateError> {
        let ptr_p = ptr_prov(self.module, &args[0], fn_ctx.prov);
        let addr = self.emit_operand(fn_ctx, &args[0], ptr_p)?;
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let f32_ty = self.spv_type_id(&SpvType::f32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);

        let (scope_val, is_wg) = match ptr_p {
            Provenance::Workgroup => (self.const_u32(Scope::Workgroup as u32), true),
            _ => (self.const_u32(Scope::Device as u32), false),
        };
        let sem_none = self.const_u32(MemorySemantics::empty().bits());

        let make_atomic_ptr = |this: &mut Self, elem: &SpvType| -> Result<u32, TranslateError> {
            if is_wg {
                let wg_var = this
                    .workgroup_var
                    .ok_or_else(|| emit_err("workgroup atomic without workgroup_var"))?;
                let c2 = this.const_u32(2);
                let word_idx = this
                    .builder
                    .shift_right_logical(u32_ty, None, addr, c2)
                    .map_err(|e| emit_err(format!("wg atomic word_idx: {e}")))?;
                let ptr_ty = this.ptr_type_id(StorageClass::Workgroup, &SpvType::u32());
                this.builder
                    .access_chain(ptr_ty, None, wg_var, [word_idx])
                    .map_err(|e| emit_err(format!("wg atomic access_chain: {e}")))
            } else {
                let ptr_ty = this.ptr_type_id(StorageClass::PhysicalStorageBuffer, elem);
                this.builder
                    .convert_u_to_ptr(ptr_ty, None, addr)
                    .map_err(|e| emit_err(format!("psb atomic convert_u_to_ptr: {e}")))
            }
        };

        if name.contains("atomic_load_explicit") {
            let ptr = make_atomic_ptr(self, &SpvType::u32())?;
            let res = self
                .builder
                .atomic_load(u32_ty, None, ptr, scope_val, sem_none)
                .map_err(|e| emit_err(format!("OpAtomicLoad: {e}")))?;
            return Ok(Some(res));
        }

        if name.contains("atomic_store_explicit") {
            let val = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let ptr = make_atomic_ptr(self, &SpvType::u32())?;
            self.builder
                .atomic_store(ptr, scope_val, sem_none, val)
                .map_err(|e| emit_err(format!("OpAtomicStore: {e}")))?;
            return Ok(None);
        }

        if name.contains("atomic_fetch_add_explicit") {
            let val = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            if matches!(self.module.ty(ret_ty), LlvmType::Float) {
                self.require_capability(Capability::AtomicFloat32AddEXT);
                let ptr = make_atomic_ptr(self, &SpvType::f32())?;
                let res = self
                    .builder
                    .atomic_f_add_ext(f32_ty, None, ptr, scope_val, sem_none, val)
                    .map_err(|e| emit_err(format!("OpAtomicFAddEXT: {e}")))?;
                return Ok(Some(res));
            }
            let ptr = make_atomic_ptr(self, &SpvType::u32())?;
            let res = self
                .builder
                .atomic_i_add(u32_ty, None, ptr, scope_val, sem_none, val)
                .map_err(|e| emit_err(format!("OpAtomicIAdd: {e}")))?;
            return Ok(Some(res));
        }

        if name.contains("atomic_fetch_sub_explicit") {
            let val = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let ptr = make_atomic_ptr(self, &SpvType::u32())?;
            let res = self
                .builder
                .atomic_i_sub(u32_ty, None, ptr, scope_val, sem_none, val)
                .map_err(|e| emit_err(format!("OpAtomicISub: {e}")))?;
            return Ok(Some(res));
        }

        if name.contains("atomic_fetch_or_explicit") {
            let val = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
            let ptr = make_atomic_ptr(self, &SpvType::u32())?;
            let res = self
                .builder
                .atomic_or(u32_ty, None, ptr, scope_val, sem_none, val)
                .map_err(|e| emit_err(format!("OpAtomicOr: {e}")))?;
            return Ok(Some(res));
        }

        if name.contains("atomic_compare_exchange_weak_explicit") {
            // `(atomic_T *obj, T *expected, T desired, mem_order succ, mem_order fail) -> bool`
            let is_float = name.contains("atomic_float");
            let exp_p = ptr_prov(self.module, &args[1], fn_ctx.prov);
            let exp_addr = self.emit_operand(fn_ctx, &args[1], exp_p)?;
            let exp_u32 = if let Operand::Value(ev) = &args[1]
                && let Some(&(var_id, ref elem_spv)) = fn_ctx.typed_locals.get(ev)
            {
                let ety = self.spv_type_id(elem_spv);
                let loaded = self
                    .builder
                    .load(ety, None, var_id, None, [])
                    .map_err(|e| emit_err(format!("cmpxchg load expected local: {e}")))?;
                if is_float {
                    self.builder
                        .bitcast(u32_ty, None, loaded)
                        .map_err(|e| emit_err(format!("cmpxchg bc exp: {e}")))?
                } else {
                    loaded
                }
            } else {
                self.read_raw_u32(exp_p, exp_addr, 4)?
            };

            let desired_raw = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
            let des_u32 = if is_float {
                self.builder
                    .bitcast(u32_ty, None, desired_raw)
                    .map_err(|e| emit_err(format!("cmpxchg bc des: {e}")))?
            } else {
                desired_raw
            };

            let ptr = make_atomic_ptr(self, &SpvType::u32())?;
            let orig_u32 = self
                .builder
                .atomic_compare_exchange(
                    u32_ty, None, ptr, scope_val, sem_none, sem_none, des_u32, exp_u32,
                )
                .map_err(|e| emit_err(format!("OpAtomicCompareExchange: {e}")))?;

            // Write `orig` back to `*expected`.
            if let Operand::Value(ev) = &args[1]
                && let Some(&(var_id, _)) = fn_ctx.typed_locals.get(ev)
            {
                let store_v = if is_float {
                    self.builder
                        .bitcast(f32_ty, None, orig_u32)
                        .map_err(|e| emit_err(format!("cmpxchg bc orig: {e}")))?
                } else {
                    orig_u32
                };
                self.builder
                    .store(var_id, store_v, None, [])
                    .map_err(|e| emit_err(format!("cmpxchg store expected local: {e}")))?;
            } else {
                self.write_raw_u32(exp_p, exp_addr, orig_u32, 4)?;
            }

            let ok = self
                .builder
                .i_equal(bool_ty, None, orig_u32, exp_u32)
                .map_err(|e| emit_err(format!("cmpxchg ok: {e}")))?;
            return Ok(Some(ok));
        }

        Err(emit_err(format!("unsupported Metal atomic `{name}`")))
    }

    fn emit_llvm_atomic_rmw(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        op: AtomicRmwOp,
        ty: TypeId,
        ptr: &Operand,
        val: &Operand,
        ordering: AtomicOrdering,
    ) -> Result<u32, TranslateError> {
        let ptr_p = ptr_prov(self.module, ptr, fn_ctx.prov);
        let addr = self.emit_operand(fn_ctx, ptr, ptr_p)?;
        let val_id = self.emit_operand(fn_ctx, val, Provenance::Unknown)?;
        let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
        let st_id = self.spv_type_id(&st);
        let u32_ty = self.spv_type_id(&SpvType::u32());

        let (scope, spv_ptr) = if ptr_p == Provenance::Workgroup {
            let wg = self
                .workgroup_var
                .ok_or_else(|| emit_err("atomicrmw workgroup without workgroup_var"))?;
            let c2 = self.const_u32(2);
            let idx = self
                .builder
                .shift_right_logical(u32_ty, None, addr, c2)
                .map_err(|e| emit_err(format!("atomicrmw wg idx: {e}")))?;
            let pty = self.ptr_type_id(StorageClass::Workgroup, &SpvType::u32());
            let p = self
                .builder
                .access_chain(pty, None, wg, [idx])
                .map_err(|e| emit_err(format!("atomicrmw wg ptr: {e}")))?;
            (self.const_u32(Scope::Workgroup as u32), p)
        } else {
            let pty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, &st);
            let p = self
                .builder
                .convert_u_to_ptr(pty, None, addr)
                .map_err(|e| emit_err(format!("atomicrmw psb ptr: {e}")))?;
            (self.const_u32(Scope::Device as u32), p)
        };
        let sem = self.const_u32(ordering_to_semantics(ordering).bits());

        match op {
            AtomicRmwOp::Xchg => self.builder.atomic_exchange(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::Add => self.builder.atomic_i_add(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::Sub => self.builder.atomic_i_sub(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::And => self.builder.atomic_and(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::Or => self.builder.atomic_or(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::Xor => self.builder.atomic_xor(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::Max => self.builder.atomic_s_max(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::Min => self.builder.atomic_s_min(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::UMax => self.builder.atomic_u_max(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::UMin => self.builder.atomic_u_min(st_id, None, spv_ptr, scope, sem, val_id),
            AtomicRmwOp::FAdd => {
                self.require_capability(Capability::AtomicFloat32AddEXT);
                self.builder.atomic_f_add_ext(st_id, None, spv_ptr, scope, sem, val_id)
            }
            other => return Err(emit_err(format!("unsupported atomicrmw op {other:?}"))),
        }
        .map_err(|e| emit_err(format!("atomicrmw {op:?}: {e}")))
    }

    fn emit_llvm_cmpxchg(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        ty: TypeId,
        ptr: &Operand,
        cmp: &Operand,
        new_val: &Operand,
        succ: AtomicOrdering,
        fail: AtomicOrdering,
    ) -> Result<u32, TranslateError> {
        let ptr_p = ptr_prov(self.module, ptr, fn_ctx.prov);
        let addr = self.emit_operand(fn_ctx, ptr, ptr_p)?;
        let cmp_id = self.emit_operand(fn_ctx, cmp, Provenance::Unknown)?;
        let new_id = self.emit_operand(fn_ctx, new_val, Provenance::Unknown)?;
        let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
        let st_id = self.spv_type_id(&st);
        let pty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, &st);
        let spv_ptr = self
            .builder
            .convert_u_to_ptr(pty, None, addr)
            .map_err(|e| emit_err(format!("cmpxchg ptr: {e}")))?;
        let scope = self.const_u32(Scope::Device as u32);
        let sem_eq = self.const_u32(ordering_to_semantics(succ).bits());
        let sem_neq = self.const_u32(ordering_to_semantics(fail).bits());
        let orig = self
            .builder
            .atomic_compare_exchange(st_id, None, spv_ptr, scope, sem_eq, sem_neq, new_id, cmp_id)
            .map_err(|e| emit_err(format!("cmpxchg op: {e}")))?;
        let bty = self.spv_type_id(&SpvType::Bool);
        let ok = self
            .builder
            .i_equal(bty, None, orig, cmp_id)
            .map_err(|e| emit_err(format!("cmpxchg eq: {e}")))?;
        let pair_ty = self.spv_type_id(&SpvType::Struct(vec![st, SpvType::Bool]));
        self.builder
            .composite_construct(pair_ty, None, [orig, ok])
            .map_err(|e| emit_err(format!("cmpxchg pair: {e}")))
    }

    fn glsl_op(&mut self, res_ty: u32, op: GlslStd450Op, args: &[u32]) -> Result<u32, TranslateError> {
        let ops: Vec<SpvOp> = args.iter().map(|&id| SpvOp::IdRef(id)).collect();
        self.builder
            .ext_inst(res_ty, None, self.glsl_std_450, op as u32, ops)
            .map_err(|e| emit_err(format!("GLSL.std.450 {op:?}: {e}")))
    }

    fn maybe_splat_arg(
        &mut self,
        arg: &Operand,
        arg_id: u32,
        fn_ctx: &FnEmitCtx<'_>,
        target_ty: &SpvType,
    ) -> Result<u32, TranslateError> {
        if target_ty.vec_lanes().is_some()
            && arg
                .ty(fn_ctx.func)
                .is_some_and(|t| !matches!(self.module.ty(t), LlvmType::Vector { .. }))
        {
            self.splat_scalar(arg_id, target_ty)
        } else {
            Ok(arg_id)
        }
    }

    fn emit_copysign(&mut self, st: &SpvType, mag: u32, sgn: u32) -> Result<u32, TranslateError> {
        let (bits, sign_mask, abs_mask) = match st.scalar_elem() {
            SpvType::Float(16) => (16u32, 0x8000u64, 0x7fffu64),
            _ => (32u32, 0x8000_0000u64, 0x7fff_ffffu64),
        };
        let int_st = match st.vec_lanes() {
            Some(n) => SpvType::Vector(Box::new(SpvType::Int(bits)), n),
            None => SpvType::Int(bits),
        };
        let int_ty = self.spv_type_id(&int_st);
        let f_ty = self.spv_type_id(st);
        let mag_i = self
            .builder
            .bitcast(int_ty, None, mag)
            .map_err(|e| emit_err(format!("copysign bc mag: {e}")))?;
        let sgn_i = self
            .builder
            .bitcast(int_ty, None, sgn)
            .map_err(|e| emit_err(format!("copysign bc sgn: {e}")))?;
        let sm_s = self.const_int(bits, sign_mask);
        let am_s = self.const_int(bits, abs_mask);
        let sm = self.splat_scalar(sm_s, &int_st)?;
        let am = self.splat_scalar(am_s, &int_st)?;
        let m_part = self
            .builder
            .bitwise_and(int_ty, None, mag_i, am)
            .map_err(|e| emit_err(format!("copysign and mag: {e}")))?;
        let s_part = self
            .builder
            .bitwise_and(int_ty, None, sgn_i, sm)
            .map_err(|e| emit_err(format!("copysign and sgn: {e}")))?;
        let comb = self
            .builder
            .bitwise_or(int_ty, None, m_part, s_part)
            .map_err(|e| emit_err(format!("copysign or: {e}")))?;
        self.builder
            .bitcast(f_ty, None, comb)
            .map_err(|e| emit_err(format!("copysign bc res: {e}")))
    }

    fn emit_funnel_shift(
        &mut self,
        st: &SpvType,
        is_left: bool,
        a: u32,
        b: u32,
        s: u32,
    ) -> Result<u32, TranslateError> {
        let bits = match st.scalar_elem() {
            SpvType::Int(w) => *w,
            _ => 32,
        };
        let st_id = self.spv_type_id(st);
        let bool_st = match st.vec_lanes() {
            Some(n) => SpvType::Vector(Box::new(SpvType::Bool), n),
            None => SpvType::Bool,
        };
        let bool_ty = self.spv_type_id(&bool_st);
        let mask_s = self.const_int(bits, u64::from(bits - 1));
        let width_s = self.const_int(bits, u64::from(bits));
        let zero_s = self.const_int(bits, 0);
        let mask = self.splat_scalar(mask_s, st)?;
        let width = self.splat_scalar(width_s, st)?;
        let zero = self.splat_scalar(zero_s, st)?;

        let s_mod = self
            .builder
            .bitwise_and(st_id, None, s, mask)
            .map_err(|e| emit_err(format!("fsh s_mod: {e}")))?;
        let is_zero = self
            .builder
            .i_equal(bool_ty, None, s_mod, zero)
            .map_err(|e| emit_err(format!("fsh eq0: {e}")))?;
        let inv = self
            .builder
            .i_sub(st_id, None, width, s_mod)
            .map_err(|e| emit_err(format!("fsh inv: {e}")))?;
        let safe_inv = self
            .builder
            .select(st_id, None, is_zero, zero, inv)
            .map_err(|e| emit_err(format!("fsh safe_inv: {e}")))?;

        let (p1, p2_raw) = if is_left {
            let hi = self
                .builder
                .shift_left_logical(st_id, None, a, s_mod)
                .map_err(|e| emit_err(format!("fshl hi: {e}")))?;
            let lo = self
                .builder
                .shift_right_logical(st_id, None, b, safe_inv)
                .map_err(|e| emit_err(format!("fshl lo: {e}")))?;
            (hi, lo)
        } else {
            let lo = self
                .builder
                .shift_right_logical(st_id, None, b, s_mod)
                .map_err(|e| emit_err(format!("fshr lo: {e}")))?;
            let hi = self
                .builder
                .shift_left_logical(st_id, None, a, safe_inv)
                .map_err(|e| emit_err(format!("fshr hi: {e}")))?;
            (lo, hi)
        };
        let p2 = self
            .builder
            .select(st_id, None, is_zero, zero, p2_raw)
            .map_err(|e| emit_err(format!("fsh sel p2: {e}")))?;
        self.builder
            .bitwise_or(st_id, None, p1, p2)
            .map_err(|e| emit_err(format!("fsh or: {e}")))
    }

    fn emit_popcount(&mut self, st: &SpvType, x: u32) -> Result<u32, TranslateError> {
        if *st == SpvType::u64() {
            let u32_ty = self.spv_type_id(&SpvType::u32());
            let u64_ty = self.spv_type_id(&SpvType::u64());
            let lo = self
                .builder
                .u_convert(u32_ty, None, x)
                .map_err(|e| emit_err(format!("popcount64 lo: {e}")))?;
            let c32 = self.const_u64(32);
            let hi64 = self
                .builder
                .shift_right_logical(u64_ty, None, x, c32)
                .map_err(|e| emit_err(format!("popcount64 shr: {e}")))?;
            let hi = self
                .builder
                .u_convert(u32_ty, None, hi64)
                .map_err(|e| emit_err(format!("popcount64 hi: {e}")))?;
            let clo = self
                .builder
                .bit_count(u32_ty, None, lo)
                .map_err(|e| emit_err(format!("popcount64 clo: {e}")))?;
            let chi = self
                .builder
                .bit_count(u32_ty, None, hi)
                .map_err(|e| emit_err(format!("popcount64 chi: {e}")))?;
            let sum = self
                .builder
                .i_add(u32_ty, None, clo, chi)
                .map_err(|e| emit_err(format!("popcount64 sum: {e}")))?;
            self.builder
                .u_convert(u64_ty, None, sum)
                .map_err(|e| emit_err(format!("popcount64 u64: {e}")))
        } else {
            let st_id = self.spv_type_id(st);
            self.builder
                .bit_count(st_id, None, x)
                .map_err(|e| emit_err(format!("OpBitCount: {e}")))
        }
    }

    fn emit_clz_u32(&mut self, x: u32) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let msb = self.glsl_op(u32_ty, GlslStd450Op::FindUMsb, &[x])?;
        let c31 = self.const_u32(31);
        self.builder
            .i_sub(u32_ty, None, c31, msb)
            .map_err(|e| emit_err(format!("clz sub: {e}")))
    }

    fn emit_ctz_u32(&mut self, x: u32) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let lsb = self.glsl_op(u32_ty, GlslStd450Op::FindILsb, &[x])?;
        let c0 = self.const_u32(0);
        let c32 = self.const_u32(32);
        let is_zero = self
            .builder
            .i_equal(bool_ty, None, x, c0)
            .map_err(|e| emit_err(format!("ctz eq0: {e}")))?;
        self.builder
            .select(u32_ty, None, is_zero, c32, lsb)
            .map_err(|e| emit_err(format!("ctz select: {e}")))
    }

    /// Lower Rosemary MetalRT `__rosemary_rq_*` C-linkage intrinsics into
    /// Vulkan 1.3 `SPV_KHR_ray_query` instructions (`OpRayQuery*KHR` +
    /// `OpConvertUToAccelerationStructureKHR`).
    fn emit_ray_query_intrinsic(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        name: &str,
        ret_ty: TypeId,
        args: &[Operand],
    ) -> Result<Option<u32>, TranslateError> {
        let slot = args
            .first()
            .and_then(Operand::as_const)
            .and_then(Constant::as_u128)
            .unwrap_or(0) as u32;
        let rq_var = fn_ctx
            .ray_query_vars
            .get(&slot)
            .or_else(|| fn_ctx.ray_query_vars.get(&0))
            .copied()
            .ok_or_else(|| {
                emit_err(format!(
                    "missing OpTypeRayQueryKHR slot {slot} for `{name}`"
                ))
            })?;

        let u32_ty = self.spv_type_id(&SpvType::u32());
        let f32_ty = self.spv_type_id(&SpvType::f32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let v2f32_ty = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::f32()), 2));
        let v3f32_ty = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::f32()), 3));

        let coerce_bool_ret = |this: &mut Self, b_id: u32| -> Result<u32, TranslateError> {
            match this.module.ty(ret_ty) {
                LlvmType::Integer(1) => Ok(b_id),
                LlvmType::Integer(bits) => {
                    let storage = spv_storage_int_bits(*bits).unwrap_or(32);
                    let dst_ty = this.spv_type_id(&SpvType::Int(storage));
                    let c1 = this.const_int(storage, 1);
                    let c0 = this.const_int(storage, 0);
                    this.builder
                        .select(dst_ty, None, b_id, c1, c0)
                        .map_err(|e| emit_err(format!("{name} bool select: {e}")))
                }
                _ => Ok(b_id),
            }
        };

        match name {
            "__rosemary_rq_init" => {
                if args.len() < 8 {
                    return Err(emit_err(format!(
                        "__rosemary_rq_init expects 8 arguments, got {}",
                        args.len()
                    )));
                }
                let as_ty = self
                    .as_ty
                    .ok_or_else(|| emit_err("__rosemary_rq_init without OpTypeAccelerationStructureKHR"))?;
                let as_bda = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let as_val = self
                    .builder
                    .convert_u_to_acceleration_structure_khr(as_ty, None, as_bda)
                    .map_err(|e| emit_err(format!("OpConvertUToAccelerationStructureKHR: {e}")))?;
                let flags = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                let mask = self.emit_operand(fn_ctx, &args[3], Provenance::Unknown)?;
                let origin = self.emit_operand(fn_ctx, &args[4], Provenance::Unknown)?;
                let tmin = self.emit_operand(fn_ctx, &args[5], Provenance::Unknown)?;
                let dir = self.emit_operand(fn_ctx, &args[6], Provenance::Unknown)?;
                let tmax = self.emit_operand(fn_ctx, &args[7], Provenance::Unknown)?;
                self.builder
                    .ray_query_initialize_khr(rq_var, as_val, flags, mask, origin, tmin, dir, tmax)
                    .map_err(|e| emit_err(format!("OpRayQueryInitializeKHR: {e}")))?;
                Ok(None)
            }
            "__rosemary_rq_proceed" => {
                let res = self
                    .builder
                    .ray_query_proceed_khr(bool_ty, None, rq_var)
                    .map_err(|e| emit_err(format!("OpRayQueryProceedKHR: {e}")))?;
                Ok(Some(coerce_bool_ret(self, res)?))
            }
            "__rosemary_rq_confirm" => {
                self.builder
                    .ray_query_confirm_intersection_khr(rq_var)
                    .map_err(|e| emit_err(format!("OpRayQueryConfirmIntersectionKHR: {e}")))?;
                Ok(None)
            }
            "__rosemary_rq_generate" => {
                let t_hit = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                self.builder
                    .ray_query_generate_intersection_khr(rq_var, t_hit)
                    .map_err(|e| emit_err(format!("OpRayQueryGenerateIntersectionKHR: {e}")))?;
                Ok(None)
            }
            "__rosemary_rq_terminate" => {
                self.builder
                    .ray_query_terminate_khr(rq_var)
                    .map_err(|e| emit_err(format!("OpRayQueryTerminateKHR: {e}")))?;
                Ok(None)
            }
            "__rosemary_rq_commit_type" => {
                let c1 = self.const_u32(1);
                let res = self
                    .builder
                    .ray_query_get_intersection_type_khr(u32_ty, None, rq_var, c1)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionTypeKHR(committed): {e}")))?;
                Ok(Some(res))
            }
            "__rosemary_rq_cand_type" => {
                let c0 = self.const_u32(0);
                let res = self
                    .builder
                    .ray_query_get_intersection_type_khr(u32_ty, None, rq_var, c0)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionTypeKHR(candidate): {e}")))?;
                Ok(Some(res))
            }
            "__rosemary_rq_t" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_tkhr(f32_ty, None, rq_var, committed)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionTKHR: {e}")))?;
                Ok(Some(res))
            }
            "__rosemary_rq_bary" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_barycentrics_khr(v2f32_ty, None, rq_var, committed)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionBarycentricsKHR: {e}")))?;
                Ok(Some(res))
            }
            "__rosemary_rq_front_facing" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_front_face_khr(bool_ty, None, rq_var, committed)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionFrontFaceKHR: {e}")))?;
                Ok(Some(coerce_bool_ret(self, res)?))
            }
            "__rosemary_rq_prim_id" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_primitive_index_khr(u32_ty, None, rq_var, committed)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionPrimitiveIndexKHR: {e}")))?;
                Ok(Some(res))
            }
            "__rosemary_rq_geom_id" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_geometry_index_khr(u32_ty, None, rq_var, committed)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionGeometryIndexKHR: {e}")))?;
                Ok(Some(res))
            }
            "__rosemary_rq_inst_id" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_instance_id_khr(u32_ty, None, rq_var, committed)
                    .map_err(|e| emit_err(format!("OpRayQueryGetIntersectionInstanceIdKHR: {e}")))?;
                Ok(Some(res))
            }
            "__rosemary_rq_inst_custom_idx" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_instance_custom_index_khr(
                        u32_ty, None, rq_var, committed,
                    )
                    .map_err(|e| {
                        emit_err(format!(
                            "OpRayQueryGetIntersectionInstanceCustomIndexKHR: {e}"
                        ))
                    })?;
                Ok(Some(res))
            }
            "__rosemary_rq_inst_sbt_offset" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let res = self
                    .builder
                    .ray_query_get_intersection_instance_shader_binding_table_record_offset_khr(
                        u32_ty, None, rq_var, committed,
                    )
                    .map_err(|e| {
                        emit_err(format!(
                            "OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR: {e}"
                        ))
                    })?;
                Ok(Some(res))
            }
            "__rosemary_rq_obj_to_world" | "__rosemary_rq_world_to_obj" => {
                let committed = self.emit_operand(fn_ctx, &args[1], Provenance::Unknown)?;
                let mat_ty = self.mat4x3_type_id();
                let mat = if name == "__rosemary_rq_obj_to_world" {
                    self.builder
                        .ray_query_get_intersection_object_to_world_khr(
                            mat_ty, None, rq_var, committed,
                        )
                        .map_err(|e| {
                            emit_err(format!("OpRayQueryGetIntersectionObjectToWorldKHR: {e}"))
                        })?
                } else {
                    self.builder
                        .ray_query_get_intersection_world_to_object_khr(
                            mat_ty, None, rq_var, committed,
                        )
                        .map_err(|e| {
                            emit_err(format!("OpRayQueryGetIntersectionWorldToObjectKHR: {e}"))
                        })?
                };
                if let Some(c) = args
                    .get(2)
                    .and_then(Operand::as_const)
                    .and_then(Constant::as_u128)
                {
                    let col_idx = (c as u32).min(3);
                    let col = self
                        .builder
                        .composite_extract(v3f32_ty, None, mat, [col_idx])
                        .map_err(|e| emit_err(format!("{name} extract col {col_idx}: {e}")))?;
                    return Ok(Some(col));
                }
                let col_id = self.emit_operand(fn_ctx, &args[2], Provenance::Unknown)?;
                let c0 = self
                    .builder
                    .composite_extract(v3f32_ty, None, mat, [0])
                    .map_err(|e| emit_err(format!("{name} col0: {e}")))?;
                let c1 = self
                    .builder
                    .composite_extract(v3f32_ty, None, mat, [1])
                    .map_err(|e| emit_err(format!("{name} col1: {e}")))?;
                let c2 = self
                    .builder
                    .composite_extract(v3f32_ty, None, mat, [2])
                    .map_err(|e| emit_err(format!("{name} col2: {e}")))?;
                let c3 = self
                    .builder
                    .composite_extract(v3f32_ty, None, mat, [3])
                    .map_err(|e| emit_err(format!("{name} col3: {e}")))?;
                let bvec3_ty = SpvType::Vector(Box::new(SpvType::Bool), 3);
                let mut acc = c0;
                for (idx, col_val) in [(1u32, c1), (2u32, c2), (3u32, c3)] {
                    let k = self.const_u32(idx);
                    let eq = self
                        .builder
                        .i_equal(bool_ty, None, col_id, k)
                        .map_err(|e| emit_err(format!("{name} eq {idx}: {e}")))?;
                    let eq_v3 = self.splat_scalar(eq, &bvec3_ty)?;
                    acc = self
                        .builder
                        .select(v3f32_ty, None, eq_v3, col_val, acc)
                        .map_err(|e| emit_err(format!("{name} select {idx}: {e}")))?;
                }
                Ok(Some(acc))
            }
            _ => Err(emit_err(format!("unknown ray query intrinsic `{name}`"))),
        }
    }
}

fn ordering_to_semantics(ordering: AtomicOrdering) -> MemorySemantics {
    match ordering {
        AtomicOrdering::NotAtomic | AtomicOrdering::Unordered | AtomicOrdering::Monotonic => {
            MemorySemantics::empty()
        }
        AtomicOrdering::Acquire => MemorySemantics::ACQUIRE,
        AtomicOrdering::Release => MemorySemantics::RELEASE,
        AtomicOrdering::AcqRel => MemorySemantics::ACQUIRE_RELEASE,
        AtomicOrdering::SeqCst => MemorySemantics::SEQUENTIALLY_CONSISTENT,
    }
}

/// Extract `(function_name, parameter_mangling_suffix)` from an Itanium-mangled
/// `_ZN5metal...` or `_ZN5metal4fast...` symbol.
fn parse_metal_mangled(mangled: &str) -> Option<(&str, &str)> {
    let mut rest = mangled.strip_prefix("_ZN5metal")?;
    if let Some(after_fast) = rest.strip_prefix("4fast") {
        rest = after_fast;
    }
    let digits_end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_end == 0 {
        return None;
    }
    let len: usize = rest[..digits_end].parse().ok()?;
    let after_len = &rest[digits_end..];
    if after_len.len() < len {
        return None;
    }
    let name = &after_len[..len];
    let suffix = &after_len[len..];
    Some((name, suffix))
}

fn is_unsigned_mangled_suffix(suffix: &str) -> bool {
    // Itanium C++ mangling: `Ej` = uint, `Em` = ulong, `Eh` = uchar, `Et` = ushort.
    let s = suffix.strip_prefix('E').unwrap_or(suffix);
    if let Some(after_vec) = s.strip_prefix("Dv") {
        // e.g. `Dv4_j`
        if let Some(pos) = after_vec.find('_') {
            return matches!(
                after_vec.as_bytes().get(pos + 1),
                Some(b'j' | b'm' | b'h' | b't')
            );
        }
    }
    matches!(s.as_bytes().first(), Some(b'j' | b'm' | b'h' | b't'))
}
