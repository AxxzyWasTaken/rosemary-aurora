//! Memory, GEP, constant-table serialization, and `memcpy`/`memmove`/`memset`
//! lowering for the `PhysicalStorageBuffer64` SPIR-V emitter.

use rspirv::dr::Operand as SpvOp;
use rspirv::spirv::{BuiltIn, LoopControl, MemoryAccess, SelectionControl, StorageClass};

use super::super::ir::{Constant, LlvmType, Operand, PsbModule, TypeId};
use super::super::provenance::Provenance;
use super::scratch::{PartitionLayout, SplitRange};
use super::{
    FnEmitCtx, PsbEmitter, ScratchPartitionVar, SpvType, emit_err, ptr_prov, spv_storage_int_bits,
};
use crate::TranslateError;

/// Byte-offset address into a `[N x u32]` word array (`Private` or `Workgroup`),
/// carrying an optional compile-time constant byte offset so constant-indexed
/// accesses emit literal `OpConstant` word indices with zero shift/mask ALU.
#[derive(Clone, Copy, Debug)]
pub(super) struct WordArrayAddr {
    pub dyn_id: u32,
    pub const_byte: Option<u32>,
}

impl WordArrayAddr {
    pub(super) fn dynamic(dyn_id: u32) -> Self {
        Self {
            dyn_id,
            const_byte: None,
        }
    }
}

/// Resolved storage target for a memory operation (`Load`, `Store`, `memcpy`,
/// `memset`, `sincos`, `simd_ballot`, `texture2d::sample`, `atomic_*`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MemTarget {
    Psb,
    WordArray { var: u32, sc: StorageClass },
    Ignore,
}

/// Resolved memory target + adjusted address + proven 4-byte alignment.
#[derive(Clone, Copy, Debug)]
pub(super) struct ResolvedMem {
    pub target: MemTarget,
    pub addr: WordArrayAddr,
    pub align4: bool,
}

/// Compute constant byte offset for a `ConstGep`.
pub(in crate::llvm_psb) fn compute_const_gep_bytes(
    module: &PsbModule,
    elem_ty: TypeId,
    indices: &[Constant],
) -> i64 {
    let Some(first) = indices.first().and_then(Constant::as_u128) else {
        return 0;
    };
    let (esize, _) = module.type_size_align(elem_ty);
    let mut off = (first as i64).wrapping_mul(esize as i64);
    let mut cur_ty = elem_ty;
    for idx_c in &indices[1..] {
        let idx = idx_c.as_u128().unwrap_or(0) as i64;
        match module.ty(cur_ty) {
            LlvmType::Struct { fields, packed, .. } => {
                let fi = idx as usize;
                if fi >= fields.len() {
                    break;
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
                off = off.wrapping_add(foff as i64);
                cur_ty = fields[fi];
            }
            LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                let (es, _) = module.type_size_align(*elem);
                off = off.wrapping_add(idx.wrapping_mul(es as i64));
                cur_ty = *elem;
            }
            _ => break,
        }
    }
    off
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

/// Normalize an alignment value to a power of two (`>= 1`).
fn norm_align(align: u32) -> u32 {
    if align == 0 {
        1
    } else {
        1u32 << align.trailing_zeros()
    }
}

/// Proven byte alignment at `base + off` given base alignment `base_align`.
fn offset_align(base_align: u32, off: u32) -> u32 {
    if off == 0 {
        base_align
    } else {
        base_align.min(1u32 << off.trailing_zeros())
    }
}

/// Largest scalar element byte size of a [`SpvType`] (minimum required
/// `Aligned` operand for Vulkan 1.3 `PhysicalStorageBuffer64` OpLoad/OpStore).
fn spv_scalar_byte_size(st: &SpvType) -> u32 {
    match st {
        SpvType::Bool => 1,
        SpvType::Int(bits) | SpvType::Float(bits) => (bits / 8).max(1),
        SpvType::Vector(elem, _) | SpvType::Array(elem, _) => spv_scalar_byte_size(elem),
        SpvType::Struct(fields) => fields
            .iter()
            .map(spv_scalar_byte_size)
            .max()
            .unwrap_or(1),
        SpvType::Void => 1,
    }
}

/// Serialize an LLVM [`Constant`] into exact little-endian bytes according to
/// `spir64-unknown-unknown` data layout.
pub(in crate::llvm_psb) fn serialize_constant_bytes(
    module: &PsbModule,
    c: &Constant,
    ty: TypeId,
    out: &mut Vec<u8>,
) {
    let (size, _) = module.type_size_align(ty);
    let start = out.len();
    match c {
        Constant::Null(_) | Constant::Undef(_) | Constant::Poison(_) => {
            out.resize(start + size as usize, 0);
        }
        Constant::Int { value, .. } => {
            let bytes = value.to_le_bytes();
            let n = (size as usize).min(bytes.len());
            out.extend_from_slice(&bytes[..n]);
            while out.len() < start + size as usize {
                out.push(0);
            }
        }
        Constant::Float { bits, .. } => match module.ty(ty) {
            LlvmType::Half => out.extend_from_slice(&(*bits as u16).to_le_bytes()),
            LlvmType::Float => out.extend_from_slice(&(*bits as u32).to_le_bytes()),
            LlvmType::Double => out.extend_from_slice(&bits.to_le_bytes()),
            _ => out.extend_from_slice(&(*bits as u32).to_le_bytes()),
        },
        Constant::Bytes { data, .. } => {
            out.extend_from_slice(data);
            while out.len() < start + size as usize {
                out.push(0);
            }
        }
        Constant::Data { elements, .. } => match module.ty(ty) {
            LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                let (es, _) = module.type_size_align(*elem);
                for &raw in elements {
                    let b = raw.to_le_bytes();
                    out.extend_from_slice(&b[..(es as usize).min(8)]);
                }
                while out.len() < start + size as usize {
                    out.push(0);
                }
            }
            _ => out.resize(start + size as usize, 0),
        },
        Constant::Aggregate { elements, .. } => match module.ty(ty) {
            LlvmType::Struct { fields, packed, .. } => {
                for (e, &ft) in elements.iter().zip(fields.iter()) {
                    let (_, fa) = module.type_size_align(ft);
                    let align = if *packed { 1 } else { fa as usize };
                    while align > 1 && !(out.len() - start).is_multiple_of(align) {
                        out.push(0);
                    }
                    serialize_constant_bytes(module, e, ft, out);
                }
                while out.len() < start + size as usize {
                    out.push(0);
                }
            }
            LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                for e in elements {
                    serialize_constant_bytes(module, e, *elem, out);
                }
                while out.len() < start + size as usize {
                    out.push(0);
                }
            }
            _ => out.resize(start + size as usize, 0),
        },
        _ => out.resize(start + size as usize, 0),
    }
}

impl<'a> PsbEmitter<'a> {
    /// Emit a `getelementptr` byte-offset addition (`u64` for `Psb`, `u32` for
    /// `PrivateScratch`/`Workgroup`/`ConstGlobal`).
    pub(super) fn emit_gep(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        elem_ty: TypeId,
        ptr: &Operand,
        indices: &[Operand],
        res_prov: Provenance,
    ) -> Result<u32, TranslateError> {
        let ptr_addrspace = ptr
            .ty(fn_ctx.func)
            .map(|t| match self.module.ty(t) {
                LlvmType::Pointer { addrspace } => *addrspace,
                _ => 0,
            })
            .unwrap_or(0);
        let eff_res_prov = if res_prov != Provenance::Unknown {
            res_prov
        } else if ptr_addrspace == 3 {
            Provenance::Workgroup
        } else {
            Provenance::Psb
        };
        let is_64 = eff_res_prov == Provenance::Psb;
        let ptr_ty_spv = if is_64 {
            SpvType::u64()
        } else {
            SpvType::u32()
        };
        let ptr_ty_id = self.spv_type_id(&ptr_ty_spv);
        let mut cur_ptr = self.emit_operand(fn_ctx, ptr, eff_res_prov)?;
        if let Operand::Value(pv) = ptr {
            let src_prov = fn_ctx
                .prov
                .value_prov
                .get(pv)
                .copied()
                .unwrap_or(Provenance::Unknown);
            let eff_src_prov = if src_prov != Provenance::Unknown {
                src_prov
            } else if ptr_addrspace == 3 {
                Provenance::Workgroup
            } else {
                Provenance::Psb
            };
            let src_is_64 = eff_src_prov == Provenance::Psb;
            if src_is_64 != is_64 {
                cur_ptr = self
                    .builder
                    .u_convert(ptr_ty_id, None, cur_ptr)
                    .map_err(|e| emit_err(format!("gep ptr width coerce: {e}")))?;
            }
        }

        let mut const_off: i64 = 0;
        let mut dyn_terms: Vec<u32> = Vec::new();
        let mut cur_ty = elem_ty;

        for (i, idx_op) in indices.iter().enumerate() {
            if i == 0 {
                let (esize, _) = self.module.type_size_align(cur_ty);
                if esize == 0 {
                    continue;
                }
                if let Some(c) = idx_op.as_const().and_then(Constant::as_u128) {
                    const_off = const_off.wrapping_add((c as i64).wrapping_mul(esize as i64));
                } else {
                    let idx_val = self.emit_index_as_ptr_int(fn_ctx, idx_op, is_64)?;
                    let scaled = if esize == 1 {
                        idx_val
                    } else {
                        let s_const = if is_64 {
                            self.const_u64(esize)
                        } else {
                            self.const_u32(esize as u32)
                        };
                        self.builder
                            .i_mul(ptr_ty_id, None, idx_val, s_const)
                            .map_err(|e| emit_err(format!("gep imul: {e}")))?
                    };
                    dyn_terms.push(scaled);
                }
            } else {
                match self.module.ty(cur_ty) {
                    LlvmType::Struct { fields, packed, .. } => {
                        let fi = idx_op.as_const().and_then(Constant::as_u128).unwrap_or(0)
                            as usize;
                        if fi >= fields.len() {
                            return Err(emit_err(format!(
                                "struct GEP field index {fi} out of bounds ({})",
                                fields.len()
                            )));
                        }
                        let mut foff = 0u64;
                        for &ft in &fields[..fi] {
                            let (fs, fa) = self.module.type_size_align(ft);
                            let a = if *packed { 1 } else { fa };
                            foff = align_up_u64(foff, a) + fs;
                        }
                        let (_, ta) = self.module.type_size_align(fields[fi]);
                        let a = if *packed { 1 } else { ta };
                        foff = align_up_u64(foff, a);
                        const_off = const_off.wrapping_add(foff as i64);
                        cur_ty = fields[fi];
                    }
                    LlvmType::Array { elem, .. } | LlvmType::Vector { elem, .. } => {
                        let next_ty = *elem;
                        let (esize, _) = self.module.type_size_align(next_ty);
                        if esize > 0 {
                            if let Some(c) = idx_op.as_const().and_then(Constant::as_u128) {
                                const_off =
                                    const_off.wrapping_add((c as i64).wrapping_mul(esize as i64));
                            } else {
                                let idx_val =
                                    self.emit_index_as_ptr_int(fn_ctx, idx_op, is_64)?;
                                let scaled = if esize == 1 {
                                    idx_val
                                } else {
                                    let s_const = if is_64 {
                                        self.const_u64(esize)
                                    } else {
                                        self.const_u32(esize as u32)
                                    };
                                    self.builder
                                        .i_mul(ptr_ty_id, None, idx_val, s_const)
                                        .map_err(|e| emit_err(format!("gep arr imul: {e}")))?
                                };
                                dyn_terms.push(scaled);
                            }
                        }
                        cur_ty = next_ty;
                    }
                    other => {
                        return Err(emit_err(format!(
                            "GEP cannot index into non-aggregate type {other:?}"
                        )));
                    }
                }
            }
        }

        if const_off != 0 {
            let off_id = if is_64 {
                self.const_u64(const_off as u64)
            } else {
                self.const_u32(const_off as u32)
            };
            cur_ptr = self
                .builder
                .i_add(ptr_ty_id, None, cur_ptr, off_id)
                .map_err(|e| emit_err(format!("gep const iadd: {e}")))?;
        }
        for term in dyn_terms {
            cur_ptr = self
                .builder
                .i_add(ptr_ty_id, None, cur_ptr, term)
                .map_err(|e| emit_err(format!("gep dyn iadd: {e}")))?;
        }
        Ok(cur_ptr)
    }

    fn emit_index_as_ptr_int(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        idx_op: &Operand,
        is_64: bool,
    ) -> Result<u32, TranslateError> {
        let val = self.emit_operand(fn_ctx, idx_op, Provenance::Unknown)?;
        let idx_ty_opt = idx_op.ty(fn_ctx.func);
        let bits = idx_ty_opt
            .map(|t| match self.module.ty(t) {
                LlvmType::Integer(b) => *b,
                _ => 32,
            })
            .unwrap_or(32);
        let dst_bits = if is_64 { 64 } else { 32 };
        if bits == dst_bits {
            return Ok(val);
        }
        let dst_ty = self.spv_type_id(&SpvType::Int(dst_bits));
        if bits == 1 {
            let c1 = self.const_int(dst_bits, 1);
            let c0 = self.const_int(dst_bits, 0);
            self.builder
                .select(dst_ty, None, val, c1, c0)
                .map_err(|e| emit_err(format!("gep idx bool select: {e}")))
        } else if bits < dst_bits {
            let sext_val = if let Some(t) = idx_ty_opt {
                self.sext_narrow_int(t, val)?
            } else {
                val
            };
            let storage = spv_storage_int_bits(bits).unwrap_or(32);
            if storage == dst_bits {
                Ok(sext_val)
            } else {
                self.builder
                    .s_convert(dst_ty, None, sext_val)
                    .map_err(|e| emit_err(format!("gep idx sconvert: {e}")))
            }
        } else {
            let storage = spv_storage_int_bits(bits).unwrap_or(64);
            if storage == dst_bits {
                Ok(val)
            } else {
                self.builder
                    .u_convert(dst_ty, None, val)
                    .map_err(|e| emit_err(format!("gep idx uconvert: {e}")))
            }
        }
    }

    /// Resolve a pointer operand to its concrete storage target (`Psb`,
    /// `Workgroup`, `ConstGlobal`, or the exact `PrivateScratch` partition /
    /// head-or-tail split variable), adjusted address, and proven 4-byte alignment.
    pub(super) fn resolve_mem_target(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        ptr_op: &Operand,
        is_write: bool,
    ) -> Result<ResolvedMem, TranslateError> {
        let p = ptr_prov(self.module, ptr_op, fn_ctx.prov);
        match p {
            Provenance::Psb => {
                let addr_id = self.emit_operand(fn_ctx, ptr_op, p)?;
                Ok(ResolvedMem {
                    target: MemTarget::Psb,
                    addr: WordArrayAddr::dynamic(addr_id),
                    align4: false,
                })
            }
            Provenance::Workgroup => {
                let var = self.workgroup_var.ok_or_else(|| {
                    emit_err("Workgroup access without allocated workgroup array")
                })?;
                let addr_id = self.emit_operand(fn_ctx, ptr_op, p)?;
                Ok(ResolvedMem {
                    target: MemTarget::WordArray {
                        var,
                        sc: StorageClass::Workgroup,
                    },
                    addr: WordArrayAddr::dynamic(addr_id),
                    align4: false,
                })
            }
            Provenance::ConstGlobal => {
                if is_write {
                    return Ok(ResolvedMem {
                        target: MemTarget::Ignore,
                        addr: WordArrayAddr::dynamic(0),
                        align4: false,
                    });
                }
                let var = self
                    .const_var
                    .ok_or_else(|| emit_err("ConstGlobal load without packed constant table"))?;
                let addr_id = self.emit_operand(fn_ctx, ptr_op, p)?;
                Ok(ResolvedMem {
                    target: MemTarget::WordArray {
                        var,
                        sc: StorageClass::Private,
                    },
                    addr: WordArrayAddr::dynamic(addr_id),
                    align4: false,
                })
            }
            Provenance::PrivateScratch | Provenance::TypedLocal => {
                let Operand::Value(v) = ptr_op else {
                    return Ok(ResolvedMem {
                        target: MemTarget::Ignore,
                        addr: WordArrayAddr::dynamic(0),
                        align4: false,
                    });
                };
                let Some(&pid) = fn_ctx.scratch.val_partition.get(v) else {
                    return Ok(ResolvedMem {
                        target: MemTarget::Ignore,
                        addr: WordArrayAddr::dynamic(0),
                        align4: false,
                    });
                };
                let layout = &self.plan.scratch.partitions[pid as usize];
                let pvar = self.scratch_vars[pid as usize];
                let mut align4 = fn_ctx.scratch.val_align4.get(v).copied().unwrap_or(false);
                match (layout, pvar) {
                    (PartitionLayout::Single { .. }, ScratchPartitionVar::Single(var)) => {
                        let const_byte = fn_ctx.scratch.val_const_addr.get(v).copied();
                        let dyn_id = if let Some(c) = const_byte {
                            if c.is_multiple_of(4) {
                                align4 = true;
                            }
                            self.const_u32(c)
                        } else {
                            self.emit_operand(fn_ctx, ptr_op, p)?
                        };
                        Ok(ResolvedMem {
                            target: MemTarget::WordArray {
                                var,
                                sc: StorageClass::Private,
                            },
                            addr: WordArrayAddr { dyn_id, const_byte },
                            align4,
                        })
                    }
                    (
                        PartitionLayout::Split {
                            alloca_base,
                            split_byte,
                            ..
                        },
                        ScratchPartitionVar::Split { head, tail },
                    ) => {
                        let r = fn_ctx
                            .scratch
                            .val_split_range
                            .get(v)
                            .copied()
                            .unwrap_or(SplitRange::Bot);
                        match r {
                            SplitRange::Bot => Ok(ResolvedMem {
                                target: MemTarget::Ignore,
                                addr: WordArrayAddr::dynamic(0),
                                align4: false,
                            }),
                            SplitRange::Range { min, .. } if min >= *split_byte => {
                                let (dyn_id, const_byte) = if let Some(exact) = r.as_exact() {
                                    let adj = exact - *split_byte;
                                    if adj.is_multiple_of(4) {
                                        align4 = true;
                                    }
                                    (self.const_u32(adj), Some(adj))
                                } else {
                                    let raw = self.emit_operand(fn_ctx, ptr_op, p)?;
                                    let u32_ty = self.spv_type_id(&SpvType::u32());
                                    let sub = self.const_u32(alloca_base + split_byte);
                                    let adj = self
                                        .builder
                                        .i_sub(u32_ty, None, raw, sub)
                                        .map_err(|e| emit_err(format!("split tail sub: {e}")))?;
                                    (adj, None)
                                };
                                Ok(ResolvedMem {
                                    target: MemTarget::WordArray {
                                        var: tail,
                                        sc: StorageClass::Private,
                                    },
                                    addr: WordArrayAddr { dyn_id, const_byte },
                                    align4,
                                })
                            }
                            SplitRange::Range { max: Some(_), .. } => {
                                let (dyn_id, const_byte) = if let Some(exact) = r.as_exact() {
                                    if exact.is_multiple_of(4) {
                                        align4 = true;
                                    }
                                    (self.const_u32(exact), Some(exact))
                                } else {
                                    let raw = self.emit_operand(fn_ctx, ptr_op, p)?;
                                    let u32_ty = self.spv_type_id(&SpvType::u32());
                                    let sub = self.const_u32(*alloca_base);
                                    let adj = self
                                        .builder
                                        .i_sub(u32_ty, None, raw, sub)
                                        .map_err(|e| emit_err(format!("split head sub: {e}")))?;
                                    (adj, None)
                                };
                                Ok(ResolvedMem {
                                    target: MemTarget::WordArray {
                                        var: head,
                                        sc: StorageClass::Private,
                                    },
                                    addr: WordArrayAddr { dyn_id, const_byte },
                                    align4,
                                })
                            }
                            _ => Err(emit_err(format!(
                                "unclassified split-partition access on {:?} (range {:?})",
                                v, r
                            ))),
                        }
                    }
                    _ => Err(emit_err("mismatched ScratchPartitionVar and PartitionLayout")),
                }
            }
            Provenance::Unknown | Provenance::Conflict => Ok(ResolvedMem {
                target: MemTarget::Ignore,
                addr: WordArrayAddr::dynamic(0),
                align4: false,
            }),
        }
    }

    fn offset_word_addr(
        &mut self,
        addr: WordArrayAddr,
        delta: u32,
    ) -> Result<WordArrayAddr, TranslateError> {
        if delta == 0 {
            return Ok(addr);
        }
        if let Some(c) = addr.const_byte {
            let next = c.wrapping_add(delta);
            return Ok(WordArrayAddr {
                dyn_id: self.const_u32(next),
                const_byte: Some(next),
            });
        }
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let cd = self.const_u32(delta);
        let dyn_id = self
            .builder
            .i_add(u32_ty, None, addr.dyn_id, cd)
            .map_err(|e| emit_err(format!("offset_word_addr iadd: {e}")))?;
        Ok(WordArrayAddr {
            dyn_id,
            const_byte: None,
        })
    }

    /// Emit a typed `Load` from any storage provenance (including Metal builtin
    /// external globals).
    pub(super) fn emit_load(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        ty: TypeId,
        ptr: &Operand,
        align: u32,
        volatile: bool,
        res_prov: Provenance,
    ) -> Result<u32, TranslateError> {
        // Intercept direct loads from external Metal builtin globals.
        if let Operand::Const(Constant::GlobalRef { global, .. }) = ptr {
            let g = self.module.global(*global);
            if g.is_external {
                return self.emit_external_builtin_load(&g.name, ty);
            }
        }

        // Direct `TypedLocal` OpVariable Function load.
        if let Operand::Value(pv) = ptr
            && let Some(&(var_id, ref elem_spv)) = fn_ctx.typed_locals.get(pv)
        {
            let elem_ty_id = self.spv_type_id(elem_spv);
            return self
                .builder
                .load(elem_ty_id, None, var_id, None, [])
                .map_err(|e| emit_err(format!("typed local load: {e}")));
        }

        // Handle `SplitRange::HeadExactOrTail` on a `PartitionLayout::Split`
        // partition (e.g., `select cond, &sd->N, &sc->N`): load the constant
        // offset from `head` (keeping `head` 100% constant-indexed for NIR
        // `nir_lower_vars_to_ssa`) and a bounds-clamped offset from `tail`,
        // then combine with `OpSelect`.
        if let Operand::Value(v) = ptr
            && ptr_prov(self.module, ptr, fn_ctx.prov).is_private()
            && let Some(&pid) = fn_ctx.scratch.val_partition.get(v)
            && let (
                PartitionLayout::Split {
                    alloca_base,
                    split_byte,
                    ..
                },
                ScratchPartitionVar::Split { head, tail },
            ) = (
                &self.plan.scratch.partitions[pid as usize],
                self.scratch_vars[pid as usize],
            )
            && let Some(SplitRange::HeadExactOrTail { head_exact, .. }) =
                fn_ctx.scratch.val_split_range.get(v).copied()
        {
            let eff_align = if align > 0 {
                align
            } else {
                self.module.type_size_align(ty).1.max(1) as u32
            };
            let head_addr = WordArrayAddr {
                dyn_id: self.const_u32(head_exact),
                const_byte: Some(head_exact),
            };
            let head_align = if head_exact.is_multiple_of(4) {
                eff_align.max(4)
            } else {
                eff_align
            };
            let head_val = self.emit_word_array_load(
                head,
                StorageClass::Private,
                ty,
                head_addr,
                head_align,
                res_prov,
            )?;

            let raw = self.emit_operand(fn_ctx, ptr, Provenance::PrivateScratch)?;
            let u32_ty = self.spv_type_id(&SpvType::u32());
            let bool_ty = self.spv_type_id(&SpvType::Bool);
            let thresh = self.const_u32(alloca_base + split_byte);
            let is_head = self
                .builder
                .u_less_than(bool_ty, None, raw, thresh)
                .map_err(|e| emit_err(format!("split select lt: {e}")))?;
            let sub = self
                .builder
                .i_sub(u32_ty, None, raw, thresh)
                .map_err(|e| emit_err(format!("split select sub: {e}")))?;
            let zero = self.const_u32(0);
            let tail_off = self
                .builder
                .select(u32_ty, None, is_head, zero, sub)
                .map_err(|e| emit_err(format!("split select clamp: {e}")))?;
            let tail_align4 = fn_ctx.scratch.val_align4.get(v).copied().unwrap_or(false);
            let tail_align = if tail_align4 {
                eff_align.max(4)
            } else {
                eff_align
            };
            let tail_val = self.emit_word_array_load(
                tail,
                StorageClass::Private,
                ty,
                WordArrayAddr::dynamic(tail_off),
                tail_align,
                res_prov,
            )?;

            let val_spv = self.lower_llvm_type(ty, res_prov)?;
            let val_ty_id = self.spv_type_id(&val_spv);
            return self
                .builder
                .select(val_ty_id, None, is_head, head_val, tail_val)
                .map_err(|e| emit_err(format!("split head/tail select: {e}")));
        }

        let resolved = self.resolve_mem_target(fn_ctx, ptr, false)?;
        let eff_align = if align > 0 {
            align
        } else {
            self.module.type_size_align(ty).1.max(1) as u32
        };

        match resolved.target {
            MemTarget::Psb => {
                let readonly =
                    !volatile && self.plan.readonly.is_readonly_operand(fn_ctx.ctx, ptr);
                self.emit_psb_load(ty, resolved.addr.dyn_id, eff_align, res_prov, readonly)
            }
            MemTarget::WordArray { var, sc } => {
                let eff_a = if resolved.align4 { eff_align.max(4) } else { eff_align };
                self.emit_word_array_load(var, sc, ty, resolved.addr, eff_a, res_prov)
            }
            MemTarget::Ignore => {
                // Unclassified null/undef pointer load (e.g. dead path): return undef.
                let st = self.lower_llvm_type(ty, res_prov)?;
                Ok(self.undef(&st))
            }
        }
    }

    /// Emit a typed `Store` to any storage provenance.
    pub(super) fn emit_store(
        &mut self,
        fn_ctx: &FnEmitCtx<'_>,
        ty: TypeId,
        ptr: &Operand,
        val: &Operand,
        align: u32,
    ) -> Result<(), TranslateError> {
        let val_prov = if self.module.ty(ty).is_pointer() {
            ptr_prov(self.module, val, fn_ctx.prov)
        } else {
            Provenance::Unknown
        };
        let val_id = self.emit_operand(fn_ctx, val, val_prov)?;

        // Direct `TypedLocal` OpVariable Function store.
        if let Operand::Value(pv) = ptr
            && let Some(&(var_id, _)) = fn_ctx.typed_locals.get(pv)
        {
            self.builder
                .store(var_id, val_id, None, [])
                .map_err(|e| emit_err(format!("typed local store: {e}")))?;
            return Ok(());
        }

        let resolved = self.resolve_mem_target(fn_ctx, ptr, true)?;
        let eff_align = if align > 0 {
            align
        } else {
            self.module.type_size_align(ty).1.max(1) as u32
        };

        match resolved.target {
            MemTarget::Psb => {
                self.emit_psb_store(ty, resolved.addr.dyn_id, val_id, eff_align, val_prov)
            }
            MemTarget::WordArray { var, sc } => {
                let eff_a = if resolved.align4 { eff_align.max(4) } else { eff_align };
                self.emit_word_array_store(var, sc, ty, resolved.addr, val_id, eff_a, val_prov)
            }
            MemTarget::Ignore => Ok(()),
        }
    }

    pub(super) fn emit_external_builtin_load(&mut self, name: &str, ty: TypeId) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let v3_ty = self.spv_type_id(&SpvType::v3u32());

        let raw_u32_or_vec = match name {
            "metal_global_id" | "thread_position_in_grid" => {
                let var = self.get_builtin_var(BuiltIn::GlobalInvocationId);
                let vec = self
                    .builder
                    .load(v3_ty, None, var, None, [])
                    .map_err(|e| emit_err(format!("load GlobalInvocationId: {e}")))?;
                return self.adapt_vec3_builtin(vec, ty);
            }
            "metal_local_id" | "thread_position_in_threadgroup" => {
                let var = self.get_builtin_var(BuiltIn::LocalInvocationId);
                let vec = self
                    .builder
                    .load(v3_ty, None, var, None, [])
                    .map_err(|e| emit_err(format!("load LocalInvocationId: {e}")))?;
                return self.adapt_vec3_builtin(vec, ty);
            }
            "metal_grid_id" | "threadgroup_position_in_grid" => {
                let var = self.get_builtin_var(BuiltIn::WorkgroupId);
                let vec = self
                    .builder
                    .load(v3_ty, None, var, None, [])
                    .map_err(|e| emit_err(format!("load WorkgroupId: {e}")))?;
                return self.adapt_vec3_builtin(vec, ty);
            }
            "metal_local_size" | "threads_per_threadgroup" => {
                self.compute_effective_local_size_x()?
            }
            "simdgroup_size" | "threads_per_simdgroup" => {
                let var = self.get_builtin_var(BuiltIn::SubgroupSize);
                self.builder
                    .load(u32_ty, None, var, None, [])
                    .map_err(|e| emit_err(format!("load SubgroupSize: {e}")))?
            }
            "simd_lane_index" | "thread_index_in_simdgroup" => {
                let var = self.get_builtin_var(BuiltIn::SubgroupLocalInvocationId);
                self.builder
                    .load(u32_ty, None, var, None, [])
                    .map_err(|e| emit_err(format!("load SubgroupLocalInvocationId: {e}")))?
            }
            "simd_group_index" | "simdgroup_index_in_threadgroup" => {
                let var = self.get_builtin_var(BuiltIn::SubgroupId);
                self.builder
                    .load(u32_ty, None, var, None, [])
                    .map_err(|e| emit_err(format!("load SubgroupId: {e}")))?
            }
            "num_simd_groups" | "simdgroups_per_threadgroup" => {
                if self.plan.uses_sync {
                    // `(effective_local_size + subgroup_size - 1) / subgroup_size`
                    let eff = self.compute_effective_local_size_x()?;
                    let sg_var = self.get_builtin_var(BuiltIn::SubgroupSize);
                    let sg = self
                        .builder
                        .load(u32_ty, None, sg_var, None, [])
                        .map_err(|e| emit_err(format!("load SubgroupSize: {e}")))?;
                    let c1 = self.const_u32(1);
                    let sum = self
                        .builder
                        .i_add(u32_ty, None, eff, sg)
                        .map_err(|e| emit_err(format!("num_simd_groups add: {e}")))?;
                    let num = self
                        .builder
                        .i_sub(u32_ty, None, sum, c1)
                        .map_err(|e| emit_err(format!("num_simd_groups sub: {e}")))?;
                    self.builder
                        .u_div(u32_ty, None, num, sg)
                        .map_err(|e| emit_err(format!("num_simd_groups udiv: {e}")))?
                } else {
                    let var = self.get_builtin_var(BuiltIn::NumSubgroups);
                    self.builder
                        .load(u32_ty, None, var, None, [])
                        .map_err(|e| emit_err(format!("load NumSubgroups: {e}")))?
                }
            }
            "threads_per_grid" => {
                let grid = self.load_pc_grid_size()?;
                return self.adapt_vec3_builtin(grid, ty);
            }
            "threadgroups_per_grid" => {
                let var = self.get_builtin_var(BuiltIn::NumWorkgroups);
                let vec = self
                    .builder
                    .load(v3_ty, None, var, None, [])
                    .map_err(|e| emit_err(format!("load NumWorkgroups: {e}")))?;
                return self.adapt_vec3_builtin(vec, ty);
            }
            _ => {
                // Unknown external global (e.g. unspecialized function constant):
                // default to zero of the loaded type.
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                return Ok(self.const_null(&st));
            }
        };

        self.convert_u32_to_llvm_int(raw_u32_or_vec, ty)
    }

    fn adapt_vec3_builtin(&mut self, vec3_id: u32, ty: TypeId) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        match self.module.ty(ty) {
            LlvmType::Vector { lanes: 3, .. } => Ok(vec3_id),
            LlvmType::Vector { lanes: 2, .. } => {
                let v2_ty = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::u32()), 2));
                self.builder
                    .vector_shuffle(v2_ty, None, vec3_id, vec3_id, [0, 1])
                    .map_err(|e| emit_err(format!("builtin v2 shuffle: {e}")))
            }
            _ => {
                let x = self
                    .builder
                    .composite_extract(u32_ty, None, vec3_id, [0])
                    .map_err(|e| emit_err(format!("builtin extract x: {e}")))?;
                self.convert_u32_to_llvm_int(x, ty)
            }
        }
    }

    fn convert_u32_to_llvm_int(&mut self, val: u32, ty: TypeId) -> Result<u32, TranslateError> {
        match self.module.ty(ty) {
            LlvmType::Integer(32) => Ok(val),
            LlvmType::Integer(1) => {
                let bty = self.spv_type_id(&SpvType::Bool);
                let c0 = self.const_u32(0);
                self.builder
                    .i_not_equal(bty, None, val, c0)
                    .map_err(|e| emit_err(format!("builtin bool ne: {e}")))
            }
            LlvmType::Integer(bits) => {
                let Some(storage) = spv_storage_int_bits(*bits) else {
                    return Ok(val);
                };
                let conv = if storage == 32 {
                    val
                } else {
                    let dst = self.spv_type_id(&SpvType::Int(storage));
                    self.builder
                        .u_convert(dst, None, val)
                        .map_err(|e| emit_err(format!("builtin uconvert i{bits}: {e}")))?
                };
                self.mask_narrow_int(ty, conv)
            }
            _ => Ok(val),
        }
    }

    pub(super) fn emit_psb_load(
        &mut self,
        ty: TypeId,
        addr: u32,
        align: u32,
        res_prov: Provenance,
        readonly: bool,
    ) -> Result<u32, TranslateError> {
        match self.module.ty(ty).clone() {
            LlvmType::Integer(1) => {
                let u8_spv = SpvType::Int(8);
                let byte = self.emit_psb_raw_load(&u8_spv, addr, 1, readonly)?;
                let bty = self.spv_type_id(&SpvType::Bool);
                let c0 = self.const_u8(0);
                self.builder
                    .i_not_equal(bty, None, byte, c0)
                    .map_err(|e| emit_err(format!("psb load i1 ne: {e}")))
            }
            LlvmType::Integer(bits) if (2..=64).contains(&bits) => {
                let storage = spv_storage_int_bits(bits).unwrap();
                let bytes = bits.div_ceil(8);
                let raw = if bytes == storage / 8 {
                    self.emit_psb_raw_load(&SpvType::Int(storage), addr, align, readonly)?
                } else {
                    // Non-power-of-two byte count (3, 5, 6, 7 bytes): read exact bytes.
                    let u64_ty = self.spv_type_id(&SpvType::u64());
                    let dst_ty = self.spv_type_id(&SpvType::Int(storage));
                    let mut acc = self.const_int(storage, 0);
                    for i in 0..bytes {
                        let baddr = if i == 0 {
                            addr
                        } else {
                            let off = self.const_u64(u64::from(i));
                            self.builder
                                .i_add(u64_ty, None, addr, off)
                                .map_err(|e| emit_err(format!("psb load i{bits} addr: {e}")))?
                        };
                        let b = self.emit_psb_raw_load(&SpvType::Int(8), baddr, 1, readonly)?;
                        let b_ext = self
                            .builder
                            .u_convert(dst_ty, None, b)
                            .map_err(|e| emit_err(format!("psb load i{bits} zext: {e}")))?;
                        let part = if i == 0 {
                            b_ext
                        } else {
                            let sh = self.const_int(storage, u64::from(i * 8));
                            self.builder
                                .shift_left_logical(dst_ty, None, b_ext, sh)
                                .map_err(|e| emit_err(format!("psb load i{bits} shl: {e}")))?
                        };
                        acc = if i == 0 {
                            part
                        } else {
                            self.builder
                                .bitwise_or(dst_ty, None, acc, part)
                                .map_err(|e| emit_err(format!("psb load i{bits} or: {e}")))?
                        };
                    }
                    acc
                };
                self.mask_narrow_int(ty, raw)
            }
            LlvmType::Pointer { .. } => {
                let st = self.lower_llvm_type(ty, res_prov)?;
                if st == SpvType::u64() {
                    self.emit_psb_raw_load(&SpvType::u64(), addr, align.clamp(1, 8), readonly)
                } else {
                    // Pointer with non-PSB provenance loaded from PSB (rare): load u64 and trunc.
                    let raw =
                        self.emit_psb_raw_load(&SpvType::u64(), addr, align.clamp(1, 8), readonly)?;
                    let u32_ty = self.spv_type_id(&SpvType::u32());
                    self.builder
                        .u_convert(u32_ty, None, raw)
                        .map_err(|e| emit_err(format!("psb load ptr trunc: {e}")))
                }
            }
            LlvmType::Vector { elem, lanes: 1 } => {
                self.emit_psb_load(elem, addr, align, Provenance::Unknown, readonly)
            }
            LlvmType::Vector { elem, lanes } if matches!(self.module.ty(elem), LlvmType::Integer(1)) && lanes <= 4 => {
                let mut comps = Vec::with_capacity(lanes as usize);
                let u64_ty = self.spv_type_id(&SpvType::u64());
                for i in 0..lanes {
                    let elem_addr = if i == 0 {
                        addr
                    } else {
                        let off = self.const_u64(u64::from(i));
                        self.builder
                            .i_add(u64_ty, None, addr, off)
                            .map_err(|e| emit_err(format!("psb load bvec add: {e}")))?
                    };
                    comps.push(self.emit_psb_load(
                        elem,
                        elem_addr,
                        1,
                        Provenance::Unknown,
                        readonly,
                    )?);
                }
                let vty = self.spv_type_id(&SpvType::Vector(Box::new(SpvType::Bool), lanes));
                self.builder
                    .composite_construct(vty, None, comps)
                    .map_err(|e| emit_err(format!("psb load bvec construct: {e}")))
            }
            LlvmType::Struct { fields, packed, .. } => {
                let u64_ty = self.spv_type_id(&SpvType::u64());
                let mut foff = 0u64;
                let mut elems = Vec::with_capacity(fields.len());
                let mut spv_fields = Vec::with_capacity(fields.len());
                for &ft in &fields {
                    let (fs, fa) = self.module.type_size_align(ft);
                    let a = if packed { 1 } else { fa };
                    foff = align_up_u64(foff, a);
                    let faddr = if foff == 0 {
                        addr
                    } else {
                        let off_id = self.const_u64(foff);
                        self.builder
                            .i_add(u64_ty, None, addr, off_id)
                            .map_err(|e| emit_err(format!("psb struct load add: {e}")))?
                    };
                    let fp = if self.module.ty(ft).is_pointer() {
                        Provenance::Psb
                    } else {
                        Provenance::Unknown
                    };
                    spv_fields.push(self.lower_llvm_type(ft, fp)?);
                    elems.push(self.emit_psb_load(
                        ft,
                        faddr,
                        (a as u32).min(align),
                        fp,
                        readonly,
                    )?);
                    foff += fs;
                }
                let st_id = self.spv_type_id(&SpvType::Struct(spv_fields));
                self.builder
                    .composite_construct(st_id, None, elems)
                    .map_err(|e| emit_err(format!("psb struct construct: {e}")))
            }
            LlvmType::Array { elem, count } => {
                let u64_ty = self.spv_type_id(&SpvType::u64());
                let (es, ea) = self.module.type_size_align(elem);
                let mut elems = Vec::with_capacity(count as usize);
                for i in 0..count {
                    let eoff = i * es;
                    let eaddr = if eoff == 0 {
                        addr
                    } else {
                        let off_id = self.const_u64(eoff);
                        self.builder
                            .i_add(u64_ty, None, addr, off_id)
                            .map_err(|e| emit_err(format!("psb array load add: {e}")))?
                    };
                    elems.push(self.emit_psb_load(
                        elem,
                        eaddr,
                        (ea as u32).min(align),
                        Provenance::Unknown,
                        readonly,
                    )?);
                }
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                let st_id = self.spv_type_id(&st);
                self.builder
                    .composite_construct(st_id, None, elems)
                    .map_err(|e| emit_err(format!("psb array construct: {e}")))
            }
            _ => {
                let st = self.lower_llvm_type(ty, res_prov)?;
                self.emit_psb_raw_load(&st, addr, align, readonly)
            }
        }
    }

    pub(super) fn emit_psb_raw_load(
        &mut self,
        st: &SpvType,
        addr: u32,
        align: u32,
        readonly: bool,
    ) -> Result<u32, TranslateError> {
        // Vulkan 1.3 VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314:
        // Aligned operand must be >= the largest scalar element size of `st`
        // and a power of two. For under-aligned accesses, split into aligned
        // smaller loads and reconstruct.
        let eff_align = norm_align(align);
        let scalar_bytes = spv_scalar_byte_size(st);
        if eff_align < scalar_bytes {
            return self.emit_psb_unaligned_load(st, addr, eff_align, readonly);
        }
        let val_ty = self.spv_type_id(st);
        let ptr = if readonly && !matches!(st, SpvType::Array(_, _) | SpvType::Struct(_)) {
            let blk_ptr_ty = self.ro_psb_block_ptr_type_id(st);
            let elem_ptr_ty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, st);
            let blk_ptr = self
                .builder
                .convert_u_to_ptr(blk_ptr_ty, None, addr)
                .map_err(|e| emit_err(format!("psb ro convert_u_to_ptr: {e}")))?;
            let c0 = self.const_u32(0);
            self.builder
                .access_chain(elem_ptr_ty, None, blk_ptr, [c0])
                .map_err(|e| emit_err(format!("psb ro access_chain: {e}")))?
        } else {
            let ptr_ty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, st);
            self.builder
                .convert_u_to_ptr(ptr_ty, None, addr)
                .map_err(|e| emit_err(format!("psb convert_u_to_ptr: {e}")))?
        };
        self.builder
            .load(
                val_ty,
                None,
                ptr,
                Some(MemoryAccess::ALIGNED),
                [SpvOp::LiteralBit32(eff_align)],
            )
            .map_err(|e| emit_err(format!("psb OpLoad: {e}")))
    }

    fn emit_psb_unaligned_load(
        &mut self,
        st: &SpvType,
        addr: u32,
        eff_align: u32,
        readonly: bool,
    ) -> Result<u32, TranslateError> {
        let u64_ty = self.spv_type_id(&SpvType::u64());
        match st {
            SpvType::Vector(elem, lanes) => {
                let esize = u64::from(spv_scalar_byte_size(elem));
                let mut comps = Vec::with_capacity(*lanes as usize);
                for i in 0..*lanes {
                    let eaddr = if i == 0 {
                        addr
                    } else {
                        let off = self.const_u64(u64::from(i) * esize);
                        self.builder
                            .i_add(u64_ty, None, addr, off)
                            .map_err(|e| emit_err(format!("psb unaligned vec add: {e}")))?
                    };
                    comps.push(self.emit_psb_raw_load(elem, eaddr, eff_align, readonly)?);
                }
                let vty = self.spv_type_id(st);
                self.builder
                    .composite_construct(vty, None, comps)
                    .map_err(|e| emit_err(format!("psb unaligned vec construct: {e}")))
            }
            SpvType::Float(bits) => {
                let raw = self.emit_psb_raw_load(&SpvType::Int(*bits), addr, eff_align, readonly)?;
                let fty = self.spv_type_id(st);
                self.builder
                    .bitcast(fty, None, raw)
                    .map_err(|e| emit_err(format!("psb unaligned float bitcast: {e}")))
            }
            SpvType::Int(bits) => {
                // Split into two half-width integer loads (little-endian).
                let half_bits = bits / 2;
                let half_bytes = u64::from(half_bits / 8);
                let half_st = SpvType::Int(half_bits);
                let lo = self.emit_psb_raw_load(&half_st, addr, eff_align, readonly)?;
                let off = self.const_u64(half_bytes);
                let hi_addr = self
                    .builder
                    .i_add(u64_ty, None, addr, off)
                    .map_err(|e| emit_err(format!("psb unaligned int hi addr: {e}")))?;
                let hi = self.emit_psb_raw_load(&half_st, hi_addr, eff_align, readonly)?;
                let full_ty = self.spv_type_id(st);
                let lo_ext = self
                    .builder
                    .u_convert(full_ty, None, lo)
                    .map_err(|e| emit_err(format!("psb unaligned lo zext: {e}")))?;
                let hi_ext = self
                    .builder
                    .u_convert(full_ty, None, hi)
                    .map_err(|e| emit_err(format!("psb unaligned hi zext: {e}")))?;
                let sh = self.const_int(*bits, u64::from(half_bits));
                let hi_sh = self
                    .builder
                    .shift_left_logical(full_ty, None, hi_ext, sh)
                    .map_err(|e| emit_err(format!("psb unaligned hi shl: {e}")))?;
                self.builder
                    .bitwise_or(full_ty, None, lo_ext, hi_sh)
                    .map_err(|e| emit_err(format!("psb unaligned int or: {e}")))
            }
            _ => Err(emit_err(format!(
                "unsupported unaligned PSB load of type {st:?} (align {eff_align})"
            ))),
        }
    }

    pub(super) fn emit_psb_store(
        &mut self,
        ty: TypeId,
        addr: u32,
        val: u32,
        align: u32,
        val_prov: Provenance,
    ) -> Result<(), TranslateError> {
        match self.module.ty(ty).clone() {
            LlvmType::Integer(1) => {
                let u8_ty = self.spv_type_id(&SpvType::Int(8));
                let c1 = self.const_u8(1);
                let c0 = self.const_u8(0);
                let b = self
                    .builder
                    .select(u8_ty, None, val, c1, c0)
                    .map_err(|e| emit_err(format!("psb store i1 select: {e}")))?;
                self.emit_psb_raw_store(&SpvType::Int(8), addr, b, 1)
            }
            LlvmType::Integer(bits) if (2..=64).contains(&bits) => {
                let storage = spv_storage_int_bits(bits).unwrap();
                let bytes = bits.div_ceil(8);
                let masked = self.mask_narrow_int(ty, val)?;
                if bytes == storage / 8 {
                    self.emit_psb_raw_store(&SpvType::Int(storage), addr, masked, align)
                } else {
                    let u64_ty = self.spv_type_id(&SpvType::u64());
                    let u8_ty = self.spv_type_id(&SpvType::Int(8));
                    let src_ty = self.spv_type_id(&SpvType::Int(storage));
                    for i in 0..bytes {
                        let baddr = if i == 0 {
                            addr
                        } else {
                            let off = self.const_u64(u64::from(i));
                            self.builder
                                .i_add(u64_ty, None, addr, off)
                                .map_err(|e| emit_err(format!("psb store i{bits} addr: {e}")))?
                        };
                        let shifted = if i == 0 {
                            masked
                        } else {
                            let sh = self.const_int(storage, u64::from(i * 8));
                            self.builder
                                .shift_right_logical(src_ty, None, masked, sh)
                                .map_err(|e| emit_err(format!("psb store i{bits} shr: {e}")))?
                        };
                        let b = self
                            .builder
                            .u_convert(u8_ty, None, shifted)
                            .map_err(|e| emit_err(format!("psb store i{bits} trunc: {e}")))?;
                        self.emit_psb_raw_store(&SpvType::Int(8), baddr, b, 1)?;
                    }
                    Ok(())
                }
            }
            LlvmType::Pointer { .. } => {
                let st = self.lower_llvm_type(ty, val_prov)?;
                let v64 = if st == SpvType::u64() {
                    val
                } else {
                    let u64_ty = self.spv_type_id(&SpvType::u64());
                    self.builder
                        .u_convert(u64_ty, None, val)
                        .map_err(|e| emit_err(format!("psb store ptr zext: {e}")))?
                };
                self.emit_psb_raw_store(&SpvType::u64(), addr, v64, align.clamp(1, 8))
            }
            LlvmType::Vector { elem, lanes: 1 } => {
                self.emit_psb_store(elem, addr, val, align, Provenance::Unknown)
            }
            LlvmType::Struct { fields, packed, .. } => {
                let u64_ty = self.spv_type_id(&SpvType::u64());
                let mut foff = 0u64;
                for (i, &ft) in fields.iter().enumerate() {
                    let (fs, fa) = self.module.type_size_align(ft);
                    let a = if packed { 1 } else { fa };
                    foff = align_up_u64(foff, a);
                    let faddr = if foff == 0 {
                        addr
                    } else {
                        let off_id = self.const_u64(foff);
                        self.builder
                            .i_add(u64_ty, None, addr, off_id)
                            .map_err(|e| emit_err(format!("psb struct store add: {e}")))?
                    };
                    let fp = if self.module.ty(ft).is_pointer() {
                        Provenance::Psb
                    } else {
                        Provenance::Unknown
                    };
                    let fst = self.lower_llvm_type(ft, fp)?;
                    let fst_id = self.spv_type_id(&fst);
                    let fv = self
                        .builder
                        .composite_extract(fst_id, None, val, [i as u32])
                        .map_err(|e| emit_err(format!("psb struct store extract: {e}")))?;
                    self.emit_psb_store(ft, faddr, fv, (a as u32).min(align), fp)?;
                    foff += fs;
                }
                Ok(())
            }
            LlvmType::Array { elem, count } => {
                let u64_ty = self.spv_type_id(&SpvType::u64());
                let (es, ea) = self.module.type_size_align(elem);
                let est = self.lower_llvm_type(elem, Provenance::Unknown)?;
                let est_id = self.spv_type_id(&est);
                for i in 0..count {
                    let eoff = i * es;
                    let eaddr = if eoff == 0 {
                        addr
                    } else {
                        let off_id = self.const_u64(eoff);
                        self.builder
                            .i_add(u64_ty, None, addr, off_id)
                            .map_err(|e| emit_err(format!("psb array store add: {e}")))?
                    };
                    let ev = self
                        .builder
                        .composite_extract(est_id, None, val, [i as u32])
                        .map_err(|e| emit_err(format!("psb array store extract: {e}")))?;
                    self.emit_psb_store(
                        elem,
                        eaddr,
                        ev,
                        (ea as u32).min(align),
                        Provenance::Unknown,
                    )?;
                }
                Ok(())
            }
            _ => {
                let st = self.lower_llvm_type(ty, val_prov)?;
                self.emit_psb_raw_store(&st, addr, val, align)
            }
        }
    }

    pub(super) fn emit_psb_raw_store(
        &mut self,
        st: &SpvType,
        addr: u32,
        val: u32,
        align: u32,
    ) -> Result<(), TranslateError> {
        let eff_align = if align == 0 {
            1
        } else {
            1u32 << align.trailing_zeros()
        };
        let scalar_bytes = spv_scalar_byte_size(st);
        if eff_align < scalar_bytes {
            return self.emit_psb_unaligned_store(st, addr, val, eff_align);
        }
        let ptr_ty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, st);
        let ptr = self
            .builder
            .convert_u_to_ptr(ptr_ty, None, addr)
            .map_err(|e| emit_err(format!("psb store convert_u_to_ptr: {e}")))?;
        self.builder
            .store(
                ptr,
                val,
                Some(MemoryAccess::ALIGNED),
                [SpvOp::LiteralBit32(eff_align)],
            )
            .map_err(|e| emit_err(format!("psb OpStore: {e}")))
    }

    fn emit_psb_unaligned_store(
        &mut self,
        st: &SpvType,
        addr: u32,
        val: u32,
        eff_align: u32,
    ) -> Result<(), TranslateError> {
        let u64_ty = self.spv_type_id(&SpvType::u64());
        match st {
            SpvType::Vector(elem, lanes) => {
                let esize = u64::from(spv_scalar_byte_size(elem));
                let ety = self.spv_type_id(elem);
                for i in 0..*lanes {
                    let eaddr = if i == 0 {
                        addr
                    } else {
                        let off = self.const_u64(u64::from(i) * esize);
                        self.builder
                            .i_add(u64_ty, None, addr, off)
                            .map_err(|e| emit_err(format!("psb unaligned vec store add: {e}")))?
                    };
                    let comp = self
                        .builder
                        .composite_extract(ety, None, val, [i])
                        .map_err(|e| emit_err(format!("psb unaligned vec store extract: {e}")))?;
                    self.emit_psb_raw_store(elem, eaddr, comp, eff_align)?;
                }
                Ok(())
            }
            SpvType::Float(bits) => {
                let ity = self.spv_type_id(&SpvType::Int(*bits));
                let raw = self
                    .builder
                    .bitcast(ity, None, val)
                    .map_err(|e| emit_err(format!("psb unaligned float store bitcast: {e}")))?;
                self.emit_psb_raw_store(&SpvType::Int(*bits), addr, raw, eff_align)
            }
            SpvType::Int(bits) => {
                let half_bits = bits / 2;
                let half_bytes = u64::from(half_bits / 8);
                let half_st = SpvType::Int(half_bits);
                let half_ty = self.spv_type_id(&half_st);
                let full_ty = self.spv_type_id(st);
                let lo = self
                    .builder
                    .u_convert(half_ty, None, val)
                    .map_err(|e| emit_err(format!("psb unaligned store lo trunc: {e}")))?;
                let sh = self.const_int(*bits, u64::from(half_bits));
                let hi_full = self
                    .builder
                    .shift_right_logical(full_ty, None, val, sh)
                    .map_err(|e| emit_err(format!("psb unaligned store hi shr: {e}")))?;
                let hi = self
                    .builder
                    .u_convert(half_ty, None, hi_full)
                    .map_err(|e| emit_err(format!("psb unaligned store hi trunc: {e}")))?;
                self.emit_psb_raw_store(&half_st, addr, lo, eff_align)?;
                let off = self.const_u64(half_bytes);
                let hi_addr = self
                    .builder
                    .i_add(u64_ty, None, addr, off)
                    .map_err(|e| emit_err(format!("psb unaligned store hi addr: {e}")))?;
                self.emit_psb_raw_store(&half_st, hi_addr, hi, eff_align)
            }
            _ => Err(emit_err(format!(
                "unsupported unaligned PSB store of type {st:?} (align {eff_align})"
            ))),
        }
    }

    /// Load a `u32` word at word index `word_idx` from a `[N x u32]` variable.
    pub(super) fn load_u32_word(
        &mut self,
        var: u32,
        sc: StorageClass,
        word_idx: u32,
    ) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let ptr_ty = self.ptr_type_id(sc, &SpvType::u32());
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, var, [word_idx])
            .map_err(|e| emit_err(format!("word_array load access_chain: {e}")))?;
        self.builder
            .load(u32_ty, None, ptr, None, [])
            .map_err(|e| emit_err(format!("word_array load: {e}")))
    }

    /// Store a `u32` word at word index `word_idx` into a `[N x u32]` variable.
    pub(super) fn store_u32_word(
        &mut self,
        var: u32,
        sc: StorageClass,
        word_idx: u32,
        val: u32,
    ) -> Result<(), TranslateError> {
        let ptr_ty = self.ptr_type_id(sc, &SpvType::u32());
        let ptr = self
            .builder
            .access_chain(ptr_ty, None, var, [word_idx])
            .map_err(|e| emit_err(format!("word_array store access_chain: {e}")))?;
        self.builder
            .store(ptr, val, None, [])
            .map_err(|e| emit_err(format!("word_array store: {e}")))
    }

    fn load_u32_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        addr: WordArrayAddr,
        align: u32,
    ) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        if let Some(c) = addr.const_byte {
            let idx0 = self.const_u32(c >> 2);
            let w0 = self.load_u32_word(var, sc, idx0)?;
            let rem = c & 3;
            if rem == 0 {
                return Ok(w0);
            }
            let idx1 = self.const_u32((c >> 2) + 1);
            let w1 = self.load_u32_word(var, sc, idx1)?;
            let shift = self.const_u32(rem * 8);
            let inv = self.const_u32(32 - rem * 8);
            let lo = self
                .builder
                .shift_right_logical(u32_ty, None, w0, shift)
                .map_err(|e| emit_err(format!("const unaligned lo: {e}")))?;
            let hi = self
                .builder
                .shift_left_logical(u32_ty, None, w1, inv)
                .map_err(|e| emit_err(format!("const unaligned hi: {e}")))?;
            return self
                .builder
                .bitwise_or(u32_ty, None, lo, hi)
                .map_err(|e| emit_err(format!("const unaligned or: {e}")));
        }
        let byte_off = addr.dyn_id;
        let c2 = self.const_u32(2);
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_off, c2)
            .map_err(|e| emit_err(format!("word_idx shr: {e}")))?;
        let w0 = self.load_u32_word(var, sc, word_idx)?;
        if align >= 4 {
            return Ok(w0);
        }
        // Unaligned 32-bit read across two adjacent words (shift-by-32 UB-free).
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c3 = self.const_u32(3);
        let c32 = self.const_u32(32);
        let rem = self
            .builder
            .bitwise_and(u32_ty, None, byte_off, c3)
            .map_err(|e| emit_err(format!("unaligned rem: {e}")))?;
        let shift = self
            .builder
            .shift_left_logical(u32_ty, None, rem, c3)
            .map_err(|e| emit_err(format!("unaligned shift: {e}")))?;
        let is_zero = self
            .builder
            .i_equal(bool_ty, None, shift, c0)
            .map_err(|e| emit_err(format!("unaligned eq0: {e}")))?;
        let next_idx = self
            .builder
            .i_add(u32_ty, None, word_idx, c1)
            .map_err(|e| emit_err(format!("unaligned next_idx: {e}")))?;
        let w1 = self.load_u32_word(var, sc, next_idx)?;
        let lo = self
            .builder
            .shift_right_logical(u32_ty, None, w0, shift)
            .map_err(|e| emit_err(format!("unaligned lo: {e}")))?;
        let inv = self
            .builder
            .i_sub(u32_ty, None, c32, shift)
            .map_err(|e| emit_err(format!("unaligned inv: {e}")))?;
        let safe_inv = self
            .builder
            .select(u32_ty, None, is_zero, c0, inv)
            .map_err(|e| emit_err(format!("unaligned safe_inv: {e}")))?;
        let hi_raw = self
            .builder
            .shift_left_logical(u32_ty, None, w1, safe_inv)
            .map_err(|e| emit_err(format!("unaligned hi_raw: {e}")))?;
        let hi = self
            .builder
            .select(u32_ty, None, is_zero, c0, hi_raw)
            .map_err(|e| emit_err(format!("unaligned hi: {e}")))?;
        self.builder
            .bitwise_or(u32_ty, None, lo, hi)
            .map_err(|e| emit_err(format!("unaligned or: {e}")))
    }

    fn store_u32_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        addr: WordArrayAddr,
        val: u32,
        align: u32,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        if let Some(c) = addr.const_byte
            && c.is_multiple_of(4)
        {
            let word_idx = self.const_u32(c >> 2);
            return self.store_u32_word(var, sc, word_idx, val);
        }
        let byte_off = addr.dyn_id;
        let c2 = self.const_u32(2);
        if align >= 4 && addr.const_byte.is_none() {
            let word_idx = self
                .builder
                .shift_right_logical(u32_ty, None, byte_off, c2)
                .map_err(|e| emit_err(format!("store word_idx shr: {e}")))?;
            return self.store_u32_word(var, sc, word_idx, val);
        }
        // Unaligned 32-bit store: store 4 bytes cleanly via byte store.
        let u8_ty = self.spv_type_id(&SpvType::Int(8));
        for b in 0..4u32 {
            let off = self.offset_word_addr(addr, b)?;
            let shifted = if b == 0 {
                val
            } else {
                let cs = self.const_u32(b * 8);
                self.builder
                    .shift_right_logical(u32_ty, None, val, cs)
                    .map_err(|e| emit_err(format!("unaligned store shr: {e}")))?
            };
            let byte_val = self
                .builder
                .u_convert(u8_ty, None, shifted)
                .map_err(|e| emit_err(format!("unaligned store u8: {e}")))?;
            self.store_u8_at_byte(var, sc, off, byte_val)?;
        }
        Ok(())
    }

    fn load_u8_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        addr: WordArrayAddr,
    ) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let u8_ty = self.spv_type_id(&SpvType::Int(8));
        if let Some(c) = addr.const_byte {
            let word_idx = self.const_u32(c >> 2);
            let w = self.load_u32_word(var, sc, word_idx)?;
            let shift_bits = (c & 3) * 8;
            let shifted = if shift_bits == 0 {
                w
            } else {
                let sh = self.const_u32(shift_bits);
                self.builder
                    .shift_right_logical(u32_ty, None, w, sh)
                    .map_err(|e| emit_err(format!("const load_u8 shr: {e}")))?
            };
            return self
                .builder
                .u_convert(u8_ty, None, shifted)
                .map_err(|e| emit_err(format!("const load_u8 uconvert: {e}")));
        }
        let byte_off = addr.dyn_id;
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_off, c2)
            .map_err(|e| emit_err(format!("load_u8 word_idx: {e}")))?;
        let w = self.load_u32_word(var, sc, word_idx)?;
        let rem = self
            .builder
            .bitwise_and(u32_ty, None, byte_off, c3)
            .map_err(|e| emit_err(format!("load_u8 rem: {e}")))?;
        let shift = self
            .builder
            .shift_left_logical(u32_ty, None, rem, c3)
            .map_err(|e| emit_err(format!("load_u8 shift: {e}")))?;
        let shifted = self
            .builder
            .shift_right_logical(u32_ty, None, w, shift)
            .map_err(|e| emit_err(format!("load_u8 shr: {e}")))?;
        self.builder
            .u_convert(u8_ty, None, shifted)
            .map_err(|e| emit_err(format!("load_u8 uconvert: {e}")))
    }

    fn store_u8_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        addr: WordArrayAddr,
        val_u8: u32,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        if let Some(c) = addr.const_byte {
            let word_idx = self.const_u32(c >> 2);
            let old = self.load_u32_word(var, sc, word_idx)?;
            let shift_bits = (c & 3) * 8;
            let mask = self.const_u32(!(0xffu32 << shift_bits));
            let cleared = self
                .builder
                .bitwise_and(u32_ty, None, old, mask)
                .map_err(|e| emit_err(format!("const store_u8 cleared: {e}")))?;
            let v32 = self
                .builder
                .u_convert(u32_ty, None, val_u8)
                .map_err(|e| emit_err(format!("const store_u8 u32: {e}")))?;
            let ins = if shift_bits == 0 {
                v32
            } else {
                let sh = self.const_u32(shift_bits);
                self.builder
                    .shift_left_logical(u32_ty, None, v32, sh)
                    .map_err(|e| emit_err(format!("const store_u8 ins: {e}")))?
            };
            let new_w = self
                .builder
                .bitwise_or(u32_ty, None, cleared, ins)
                .map_err(|e| emit_err(format!("const store_u8 or: {e}")))?;
            return self.store_u32_word(var, sc, word_idx, new_w);
        }
        let byte_off = addr.dyn_id;
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let cff = self.const_u32(0xff);
        let word_idx = self
            .builder
            .shift_right_logical(u32_ty, None, byte_off, c2)
            .map_err(|e| emit_err(format!("store_u8 word_idx: {e}")))?;
        let old = self.load_u32_word(var, sc, word_idx)?;
        let rem = self
            .builder
            .bitwise_and(u32_ty, None, byte_off, c3)
            .map_err(|e| emit_err(format!("store_u8 rem: {e}")))?;
        let shift = self
            .builder
            .shift_left_logical(u32_ty, None, rem, c3)
            .map_err(|e| emit_err(format!("store_u8 shift: {e}")))?;
        let mask_hi = self
            .builder
            .shift_left_logical(u32_ty, None, cff, shift)
            .map_err(|e| emit_err(format!("store_u8 mask_hi: {e}")))?;
        let mask = self
            .builder
            .not(u32_ty, None, mask_hi)
            .map_err(|e| emit_err(format!("store_u8 not: {e}")))?;
        let cleared = self
            .builder
            .bitwise_and(u32_ty, None, old, mask)
            .map_err(|e| emit_err(format!("store_u8 cleared: {e}")))?;
        let v32 = self
            .builder
            .u_convert(u32_ty, None, val_u8)
            .map_err(|e| emit_err(format!("store_u8 u32: {e}")))?;
        let ins = self
            .builder
            .shift_left_logical(u32_ty, None, v32, shift)
            .map_err(|e| emit_err(format!("store_u8 ins: {e}")))?;
        let new_w = self
            .builder
            .bitwise_or(u32_ty, None, cleared, ins)
            .map_err(|e| emit_err(format!("store_u8 or: {e}")))?;
        self.store_u32_word(var, sc, word_idx, new_w)
    }

    fn load_u16_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        addr: WordArrayAddr,
        align: u32,
    ) -> Result<u32, TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let u16_ty = self.spv_type_id(&SpvType::Int(16));
        if let Some(c) = addr.const_byte
            && c.is_multiple_of(2)
        {
            let word_idx = self.const_u32(c >> 2);
            let w = self.load_u32_word(var, sc, word_idx)?;
            let shift_bits = (c & 2) * 8;
            let shifted = if shift_bits == 0 {
                w
            } else {
                let sh = self.const_u32(shift_bits);
                self.builder
                    .shift_right_logical(u32_ty, None, w, sh)
                    .map_err(|e| emit_err(format!("const load_u16 shr: {e}")))?
            };
            return self
                .builder
                .u_convert(u16_ty, None, shifted)
                .map_err(|e| emit_err(format!("const load_u16 uconvert: {e}")));
        }
        let byte_off = addr.dyn_id;
        if align >= 2 && addr.const_byte.is_none() {
            let c2 = self.const_u32(2);
            let c3 = self.const_u32(3);
            let word_idx = self
                .builder
                .shift_right_logical(u32_ty, None, byte_off, c2)
                .map_err(|e| emit_err(format!("load_u16 word_idx: {e}")))?;
            let w = self.load_u32_word(var, sc, word_idx)?;
            let rem = self
                .builder
                .bitwise_and(u32_ty, None, byte_off, c2)
                .map_err(|e| emit_err(format!("load_u16 rem: {e}")))?;
            let shift = self
                .builder
                .shift_left_logical(u32_ty, None, rem, c3)
                .map_err(|e| emit_err(format!("load_u16 shift: {e}")))?;
            let shifted = self
                .builder
                .shift_right_logical(u32_ty, None, w, shift)
                .map_err(|e| emit_err(format!("load_u16 shr: {e}")))?;
            self.builder
                .u_convert(u16_ty, None, shifted)
                .map_err(|e| emit_err(format!("load_u16 uconvert: {e}")))
        } else {
            let b0 = self.load_u8_at_byte(var, sc, addr)?;
            let off1 = self.offset_word_addr(addr, 1)?;
            let b1 = self.load_u8_at_byte(var, sc, off1)?;
            let u0 = self
                .builder
                .u_convert(u16_ty, None, b0)
                .map_err(|e| emit_err(format!("load_u16 u0: {e}")))?;
            let u1 = self
                .builder
                .u_convert(u16_ty, None, b1)
                .map_err(|e| emit_err(format!("load_u16 u1: {e}")))?;
            let c8 = self.const_u16(8);
            let hi = self
                .builder
                .shift_left_logical(u16_ty, None, u1, c8)
                .map_err(|e| emit_err(format!("load_u16 hi: {e}")))?;
            self.builder
                .bitwise_or(u16_ty, None, u0, hi)
                .map_err(|e| emit_err(format!("load_u16 or: {e}")))
        }
    }

    fn store_u16_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        addr: WordArrayAddr,
        val_u16: u32,
        align: u32,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        if let Some(c) = addr.const_byte
            && c.is_multiple_of(2)
        {
            let word_idx = self.const_u32(c >> 2);
            let old = self.load_u32_word(var, sc, word_idx)?;
            let shift_bits = (c & 2) * 8;
            let mask = self.const_u32(!(0xffffu32 << shift_bits));
            let cleared = self
                .builder
                .bitwise_and(u32_ty, None, old, mask)
                .map_err(|e| emit_err(format!("const store_u16 cleared: {e}")))?;
            let v32 = self
                .builder
                .u_convert(u32_ty, None, val_u16)
                .map_err(|e| emit_err(format!("const store_u16 u32: {e}")))?;
            let ins = if shift_bits == 0 {
                v32
            } else {
                let sh = self.const_u32(shift_bits);
                self.builder
                    .shift_left_logical(u32_ty, None, v32, sh)
                    .map_err(|e| emit_err(format!("const store_u16 ins: {e}")))?
            };
            let new_w = self
                .builder
                .bitwise_or(u32_ty, None, cleared, ins)
                .map_err(|e| emit_err(format!("const store_u16 or: {e}")))?;
            return self.store_u32_word(var, sc, word_idx, new_w);
        }
        let byte_off = addr.dyn_id;
        if align >= 2 && addr.const_byte.is_none() {
            let c2 = self.const_u32(2);
            let c3 = self.const_u32(3);
            let cffff = self.const_u32(0xffff);
            let word_idx = self
                .builder
                .shift_right_logical(u32_ty, None, byte_off, c2)
                .map_err(|e| emit_err(format!("store_u16 word_idx: {e}")))?;
            let old = self.load_u32_word(var, sc, word_idx)?;
            let rem = self
                .builder
                .bitwise_and(u32_ty, None, byte_off, c2)
                .map_err(|e| emit_err(format!("store_u16 rem: {e}")))?;
            let shift = self
                .builder
                .shift_left_logical(u32_ty, None, rem, c3)
                .map_err(|e| emit_err(format!("store_u16 shift: {e}")))?;
            let mask_hi = self
                .builder
                .shift_left_logical(u32_ty, None, cffff, shift)
                .map_err(|e| emit_err(format!("store_u16 mask_hi: {e}")))?;
            let mask = self
                .builder
                .not(u32_ty, None, mask_hi)
                .map_err(|e| emit_err(format!("store_u16 not: {e}")))?;
            let cleared = self
                .builder
                .bitwise_and(u32_ty, None, old, mask)
                .map_err(|e| emit_err(format!("store_u16 cleared: {e}")))?;
            let v32 = self
                .builder
                .u_convert(u32_ty, None, val_u16)
                .map_err(|e| emit_err(format!("store_u16 u32: {e}")))?;
            let ins = self
                .builder
                .shift_left_logical(u32_ty, None, v32, shift)
                .map_err(|e| emit_err(format!("store_u16 ins: {e}")))?;
            let new_w = self
                .builder
                .bitwise_or(u32_ty, None, cleared, ins)
                .map_err(|e| emit_err(format!("store_u16 or: {e}")))?;
            self.store_u32_word(var, sc, word_idx, new_w)
        } else {
            let u8_ty = self.spv_type_id(&SpvType::Int(8));
            let u16_ty = self.spv_type_id(&SpvType::Int(16));
            let b0 = self
                .builder
                .u_convert(u8_ty, None, val_u16)
                .map_err(|e| emit_err(format!("store_u16 b0: {e}")))?;
            let c8 = self.const_u16(8);
            let hi = self
                .builder
                .shift_right_logical(u16_ty, None, val_u16, c8)
                .map_err(|e| emit_err(format!("store_u16 hi: {e}")))?;
            let b1 = self
                .builder
                .u_convert(u8_ty, None, hi)
                .map_err(|e| emit_err(format!("store_u16 b1: {e}")))?;
            self.store_u8_at_byte(var, sc, addr, b0)?;
            let off1 = self.offset_word_addr(addr, 1)?;
            self.store_u8_at_byte(var, sc, off1, b1)
        }
    }

    pub(super) fn emit_word_array_load(
        &mut self,
        var: u32,
        sc: StorageClass,
        ty: TypeId,
        byte_off: WordArrayAddr,
        align: u32,
        res_prov: Provenance,
    ) -> Result<u32, TranslateError> {
        match self.module.ty(ty).clone() {
            LlvmType::Integer(1) => {
                let b = self.load_u8_at_byte(var, sc, byte_off)?;
                let bty = self.spv_type_id(&SpvType::Bool);
                let c0 = self.const_u8(0);
                self.builder
                    .i_not_equal(bty, None, b, c0)
                    .map_err(|e| emit_err(format!("wa load i1: {e}")))
            }
            LlvmType::Integer(bits) if (2..=64).contains(&bits) => {
                let storage = spv_storage_int_bits(bits).unwrap();
                let bytes = bits.div_ceil(8);
                let raw = match bytes {
                    1 => self.load_u8_at_byte(var, sc, byte_off)?,
                    2 => self.load_u16_at_byte(var, sc, byte_off, align)?,
                    4 => self.load_u32_at_byte(var, sc, byte_off, align)?,
                    8 => self.load_u64_at_byte(var, sc, byte_off, align)?,
                    _ => {
                        let dst_ty = self.spv_type_id(&SpvType::Int(storage));
                        let mut acc = self.const_int(storage, 0);
                        for i in 0..bytes {
                            let off = self.offset_word_addr(byte_off, i)?;
                            let b = self.load_u8_at_byte(var, sc, off)?;
                            let b_ext = self
                                .builder
                                .u_convert(dst_ty, None, b)
                                .map_err(|e| emit_err(format!("wa load i{bits} zext: {e}")))?;
                            let part = if i == 0 {
                                b_ext
                            } else {
                                let sh = self.const_int(storage, u64::from(i * 8));
                                self.builder
                                    .shift_left_logical(dst_ty, None, b_ext, sh)
                                    .map_err(|e| emit_err(format!("wa load i{bits} shl: {e}")))?
                            };
                            acc = if i == 0 {
                                part
                            } else {
                                self.builder
                                    .bitwise_or(dst_ty, None, acc, part)
                                    .map_err(|e| emit_err(format!("wa load i{bits} or: {e}")))?
                            };
                        }
                        acc
                    }
                };
                self.mask_narrow_int(ty, raw)
            }
            LlvmType::Half => {
                let u16_val = self.load_u16_at_byte(var, sc, byte_off, align)?;
                let f16_ty = self.spv_type_id(&SpvType::Float(16));
                self.builder
                    .bitcast(f16_ty, None, u16_val)
                    .map_err(|e| emit_err(format!("wa load half bitcast: {e}")))
            }
            LlvmType::Float | LlvmType::Double => {
                let w = self.load_u32_at_byte(var, sc, byte_off, align)?;
                let f32_ty = self.spv_type_id(&SpvType::f32());
                self.builder
                    .bitcast(f32_ty, None, w)
                    .map_err(|e| emit_err(format!("wa load f32 bitcast: {e}")))
            }
            LlvmType::Pointer { .. } => {
                let st = self.lower_llvm_type(ty, res_prov)?;
                if st == SpvType::u64() {
                    self.load_u64_at_byte(var, sc, byte_off, align)
                } else {
                    self.load_u32_at_byte(var, sc, byte_off, align)
                }
            }
            LlvmType::Vector { elem, lanes: 1 } => {
                self.emit_word_array_load(var, sc, elem, byte_off, align, Provenance::Unknown)
            }
            LlvmType::Vector { elem, lanes } if lanes <= 4 => {
                let (es, ea) = self.module.type_size_align(elem);
                let mut elems = Vec::with_capacity(lanes as usize);
                for i in 0..lanes {
                    let off = self.offset_word_addr(byte_off, i * es as u32)?;
                    elems.push(self.emit_word_array_load(
                        var,
                        sc,
                        elem,
                        off,
                        align.min(ea as u32).max(1),
                        Provenance::Unknown,
                    )?);
                }
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                let st_id = self.spv_type_id(&st);
                self.builder
                    .composite_construct(st_id, None, elems)
                    .map_err(|e| emit_err(format!("wa vec construct: {e}")))
            }
            LlvmType::Vector { .. } => {
                // Wide vector packed into u32 words.
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                let word_count = match &st {
                    SpvType::Int(32) => 1u32,
                    SpvType::Vector(_, w) | SpvType::Array(_, w) => *w,
                    _ => 1,
                };
                if word_count == 1 {
                    return self.load_u32_at_byte(var, sc, byte_off, align);
                }
                let mut words = Vec::with_capacity(word_count as usize);
                for i in 0..word_count {
                    let off = self.offset_word_addr(byte_off, i * 4)?;
                    words.push(self.load_u32_at_byte(var, sc, off, align)?);
                }
                let st_id = self.spv_type_id(&st);
                self.builder
                    .composite_construct(st_id, None, words)
                    .map_err(|e| emit_err(format!("wa wide vec construct: {e}")))
            }
            LlvmType::Struct { fields, packed, .. } => {
                let mut foff = 0u64;
                let mut elems = Vec::with_capacity(fields.len());
                let mut spv_fields = Vec::with_capacity(fields.len());
                for &ft in &fields {
                    let (fs, fa) = self.module.type_size_align(ft);
                    let a = if packed { 1 } else { fa };
                    foff = align_up_u64(foff, a);
                    let off = self.offset_word_addr(byte_off, foff as u32)?;
                    let fp = if self.module.ty(ft).is_pointer() {
                        Provenance::Psb
                    } else {
                        Provenance::Unknown
                    };
                    spv_fields.push(self.lower_llvm_type(ft, fp)?);
                    elems.push(self.emit_word_array_load(
                        var,
                        sc,
                        ft,
                        off,
                        align.min(a as u32).max(1),
                        fp,
                    )?);
                    foff += fs;
                }
                let st_id = self.spv_type_id(&SpvType::Struct(spv_fields));
                self.builder
                    .composite_construct(st_id, None, elems)
                    .map_err(|e| emit_err(format!("wa struct construct: {e}")))
            }
            LlvmType::Array { elem, count } => {
                let (es, ea) = self.module.type_size_align(elem);
                let mut elems = Vec::with_capacity(count as usize);
                for i in 0..count {
                    let off = self.offset_word_addr(byte_off, (i * es) as u32)?;
                    elems.push(self.emit_word_array_load(
                        var,
                        sc,
                        elem,
                        off,
                        align.min(ea as u32).max(1),
                        Provenance::Unknown,
                    )?);
                }
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                let st_id = self.spv_type_id(&st);
                self.builder
                    .composite_construct(st_id, None, elems)
                    .map_err(|e| emit_err(format!("wa arr construct: {e}")))
            }
            other => Err(emit_err(format!(
                "unsupported word-array load type {other:?}"
            ))),
        }
    }

    fn load_u64_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        byte_off: WordArrayAddr,
        align: u32,
    ) -> Result<u32, TranslateError> {
        let u64_ty = self.spv_type_id(&SpvType::u64());
        let lo32 = self.load_u32_at_byte(var, sc, byte_off, align)?;
        let off4 = self.offset_word_addr(byte_off, 4)?;
        let hi32 = self.load_u32_at_byte(var, sc, off4, align)?;
        let lo64 = self
            .builder
            .u_convert(u64_ty, None, lo32)
            .map_err(|e| emit_err(format!("load_u64 lo64: {e}")))?;
        let hi64 = self
            .builder
            .u_convert(u64_ty, None, hi32)
            .map_err(|e| emit_err(format!("load_u64 hi64: {e}")))?;
        let c32 = self.const_u64(32);
        let hi_sh = self
            .builder
            .shift_left_logical(u64_ty, None, hi64, c32)
            .map_err(|e| emit_err(format!("load_u64 shl: {e}")))?;
        self.builder
            .bitwise_or(u64_ty, None, lo64, hi_sh)
            .map_err(|e| emit_err(format!("load_u64 or: {e}")))
    }

    pub(super) fn store_u64_at_byte(
        &mut self,
        var: u32,
        sc: StorageClass,
        byte_off: WordArrayAddr,
        val64: u32,
        align: u32,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let u64_ty = self.spv_type_id(&SpvType::u64());
        let lo32 = self
            .builder
            .u_convert(u32_ty, None, val64)
            .map_err(|e| emit_err(format!("store_u64 lo32: {e}")))?;
        let c32 = self.const_u64(32);
        let hi64 = self
            .builder
            .shift_right_logical(u64_ty, None, val64, c32)
            .map_err(|e| emit_err(format!("store_u64 shr: {e}")))?;
        let hi32 = self
            .builder
            .u_convert(u32_ty, None, hi64)
            .map_err(|e| emit_err(format!("store_u64 hi32: {e}")))?;
        self.store_u32_at_byte(var, sc, byte_off, lo32, align)?;
        let off4 = self.offset_word_addr(byte_off, 4)?;
        self.store_u32_at_byte(var, sc, off4, hi32, align)
    }

    pub(super) fn emit_word_array_store(
        &mut self,
        var: u32,
        sc: StorageClass,
        ty: TypeId,
        byte_off: WordArrayAddr,
        val: u32,
        align: u32,
        val_prov: Provenance,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        match self.module.ty(ty).clone() {
            LlvmType::Integer(1) => {
                let u8_ty = self.spv_type_id(&SpvType::Int(8));
                let c1 = self.const_u8(1);
                let c0 = self.const_u8(0);
                let b = self
                    .builder
                    .select(u8_ty, None, val, c1, c0)
                    .map_err(|e| emit_err(format!("wa store i1: {e}")))?;
                self.store_u8_at_byte(var, sc, byte_off, b)
            }
            LlvmType::Integer(bits) if (2..=64).contains(&bits) => {
                let storage = spv_storage_int_bits(bits).unwrap();
                let bytes = bits.div_ceil(8);
                let masked = self.mask_narrow_int(ty, val)?;
                match bytes {
                    1 => self.store_u8_at_byte(var, sc, byte_off, masked),
                    2 => self.store_u16_at_byte(var, sc, byte_off, masked, align),
                    4 => self.store_u32_at_byte(var, sc, byte_off, masked, align),
                    8 => self.store_u64_at_byte(var, sc, byte_off, masked, align),
                    _ => {
                        let u8_ty = self.spv_type_id(&SpvType::Int(8));
                        let src_ty = self.spv_type_id(&SpvType::Int(storage));
                        for i in 0..bytes {
                            let off = self.offset_word_addr(byte_off, i)?;
                            let shifted = if i == 0 {
                                masked
                            } else {
                                let sh = self.const_int(storage, u64::from(i * 8));
                                self.builder
                                    .shift_right_logical(src_ty, None, masked, sh)
                                    .map_err(|e| emit_err(format!("wa store i{bits} shr: {e}")))?
                            };
                            let b = self
                                .builder
                                .u_convert(u8_ty, None, shifted)
                                .map_err(|e| emit_err(format!("wa store i{bits} trunc: {e}")))?;
                            self.store_u8_at_byte(var, sc, off, b)?;
                        }
                        Ok(())
                    }
                }
            }
            LlvmType::Half => {
                let u16_ty = self.spv_type_id(&SpvType::Int(16));
                let bits = self
                    .builder
                    .bitcast(u16_ty, None, val)
                    .map_err(|e| emit_err(format!("wa store half bitcast: {e}")))?;
                self.store_u16_at_byte(var, sc, byte_off, bits, align)
            }
            LlvmType::Float | LlvmType::Double => {
                let bits = self
                    .builder
                    .bitcast(u32_ty, None, val)
                    .map_err(|e| emit_err(format!("wa store f32 bitcast: {e}")))?;
                self.store_u32_at_byte(var, sc, byte_off, bits, align)
            }
            LlvmType::Pointer { .. } => {
                let st = self.lower_llvm_type(ty, val_prov)?;
                if st == SpvType::u64() {
                    self.store_u64_at_byte(var, sc, byte_off, val, align)
                } else {
                    self.store_u32_at_byte(var, sc, byte_off, val, align)
                }
            }
            LlvmType::Vector { elem, lanes: 1 } => {
                self.emit_word_array_store(var, sc, elem, byte_off, val, align, Provenance::Unknown)
            }
            LlvmType::Vector { elem, lanes } if lanes <= 4 => {
                let (es, ea) = self.module.type_size_align(elem);
                let est = self.lower_llvm_type(elem, Provenance::Unknown)?;
                let est_id = self.spv_type_id(&est);
                for i in 0..lanes {
                    let off = self.offset_word_addr(byte_off, i * es as u32)?;
                    let ev = self
                        .builder
                        .composite_extract(est_id, None, val, [i])
                        .map_err(|e| emit_err(format!("wa vec store extract: {e}")))?;
                    self.emit_word_array_store(
                        var,
                        sc,
                        elem,
                        off,
                        ev,
                        align.min(ea as u32).max(1),
                        Provenance::Unknown,
                    )?;
                }
                Ok(())
            }
            LlvmType::Vector { .. } => {
                let st = self.lower_llvm_type(ty, Provenance::Unknown)?;
                let word_count = match &st {
                    SpvType::Int(32) => 1u32,
                    SpvType::Vector(_, w) | SpvType::Array(_, w) => *w,
                    _ => 1,
                };
                if word_count == 1 {
                    return self.store_u32_at_byte(var, sc, byte_off, val, align);
                }
                for i in 0..word_count {
                    let off = self.offset_word_addr(byte_off, i * 4)?;
                    let w = self
                        .builder
                        .composite_extract(u32_ty, None, val, [i])
                        .map_err(|e| emit_err(format!("wa wide vec store extract: {e}")))?;
                    self.store_u32_at_byte(var, sc, off, w, align)?;
                }
                Ok(())
            }
            LlvmType::Struct { fields, packed, .. } => {
                let mut foff = 0u64;
                for (i, &ft) in fields.iter().enumerate() {
                    let (fs, fa) = self.module.type_size_align(ft);
                    let a = if packed { 1 } else { fa };
                    foff = align_up_u64(foff, a);
                    let off = self.offset_word_addr(byte_off, foff as u32)?;
                    let fp = if self.module.ty(ft).is_pointer() {
                        Provenance::Psb
                    } else {
                        Provenance::Unknown
                    };
                    let fst = self.lower_llvm_type(ft, fp)?;
                    let fst_id = self.spv_type_id(&fst);
                    let fv = self
                        .builder
                        .composite_extract(fst_id, None, val, [i as u32])
                        .map_err(|e| emit_err(format!("wa struct store extract: {e}")))?;
                    self.emit_word_array_store(
                        var,
                        sc,
                        ft,
                        off,
                        fv,
                        align.min(a as u32).max(1),
                        fp,
                    )?;
                    foff += fs;
                }
                Ok(())
            }
            LlvmType::Array { elem, count } => {
                let (es, ea) = self.module.type_size_align(elem);
                let est = self.lower_llvm_type(elem, Provenance::Unknown)?;
                let est_id = self.spv_type_id(&est);
                for i in 0..count {
                    let off = self.offset_word_addr(byte_off, (i * es) as u32)?;
                    let ev = self
                        .builder
                        .composite_extract(est_id, None, val, [i as u32])
                        .map_err(|e| emit_err(format!("wa arr store extract: {e}")))?;
                    self.emit_word_array_store(
                        var,
                        sc,
                        elem,
                        off,
                        ev,
                        align.min(ea as u32).max(1),
                        Provenance::Unknown,
                    )?;
                }
                Ok(())
            }
            other => Err(emit_err(format!(
                "unsupported word-array store type {other:?}"
            ))),
        }
    }

    /// Lower `llvm.memcpy.*` and `llvm.memmove.*`.
    pub(super) fn emit_memcpy_or_memmove(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        dst_op: &Operand,
        src_op: &Operand,
        len_op: &Operand,
        call_arg_aligns: [u32; 2],
        is_memmove: bool,
    ) -> Result<(), TranslateError> {
        let dst = self.resolve_mem_target(fn_ctx, dst_op, true)?;
        let src = self.resolve_mem_target(fn_ctx, src_op, false)?;
        if dst.target == MemTarget::Ignore || src.target == MemTarget::Ignore {
            return Ok(());
        }
        let dst_align = norm_align(call_arg_aligns[0]).max(if dst.align4 { 4 } else { 1 });
        let src_align = norm_align(call_arg_aligns[1]).max(if src.align4 { 4 } else { 1 });
        let src_readonly = self.plan.readonly.is_readonly_operand(fn_ctx.ctx, src_op);

        if let Some(const_len) = len_op.as_const().and_then(Constant::as_u128) {
            let len = const_len as u32;
            if len == 0 {
                return Ok(());
            }
            if len <= 64 {
                let any_psb = dst.target == MemTarget::Psb || src.target == MemTarget::Psb;
                // Plan aligned chunks (16B `v4u32` / 8B `v2u32` / 4B `u32` / 1B `u8`)
                // when at least one side is PSB with wide call-site alignment.
                let mut chunks: Vec<(u32, u32)> = Vec::new();
                let mut off = 0u32;
                while off < len {
                    let rem = len - off;
                    let da = offset_align(dst_align, off);
                    let sa = offset_align(src_align, off);
                    let can_v4 = any_psb
                        && rem >= 16
                        && ((src.target == MemTarget::Psb && sa >= 16)
                            || (dst.target == MemTarget::Psb && da >= 16));
                    let can_v2 = any_psb
                        && rem >= 8
                        && ((src.target == MemTarget::Psb && sa >= 8)
                            || (dst.target == MemTarget::Psb && da >= 8));
                    let size = if can_v4 {
                        16
                    } else if can_v2 {
                        8
                    } else if rem >= 4 {
                        4
                    } else {
                        1
                    };
                    chunks.push((off, size));
                    off += size;
                }

                if is_memmove && dst.target == src.target {
                    // Read all chunks first so overlapping regions never clobber.
                    let mut vals: Vec<(u32, u32, u32)> = Vec::with_capacity(chunks.len());
                    for &(off, size) in &chunks {
                        let s_addr = self.add_mem_const_offset(src.target, src.addr, off)?;
                        let sa = offset_align(src_align, off);
                        let v = match size {
                            16 => self.read_raw_v4u32(src.target, s_addr, sa, src_readonly)?,
                            8 => self.read_raw_v2u32(src.target, s_addr, sa, src_readonly)?,
                            4 => self.read_raw_u32(src.target, s_addr, sa.min(4), src_readonly)?,
                            _ => self.read_raw_u8(src.target, s_addr, src_readonly)?,
                        };
                        vals.push((off, size, v));
                    }
                    for (off, size, v) in vals {
                        let d_addr = self.add_mem_const_offset(dst.target, dst.addr, off)?;
                        let da = offset_align(dst_align, off);
                        match size {
                            16 => self.write_raw_v4u32(dst.target, d_addr, v, da)?,
                            8 => self.write_raw_v2u32(dst.target, d_addr, v, da)?,
                            4 => self.write_raw_u32(dst.target, d_addr, v, da.min(4))?,
                            _ => self.write_raw_u8(dst.target, d_addr, v)?,
                        }
                    }
                } else {
                    for (off, size) in chunks {
                        let s_addr = self.add_mem_const_offset(src.target, src.addr, off)?;
                        let d_addr = self.add_mem_const_offset(dst.target, dst.addr, off)?;
                        let sa = offset_align(src_align, off);
                        let da = offset_align(dst_align, off);
                        match size {
                            16 => {
                                let v =
                                    self.read_raw_v4u32(src.target, s_addr, sa, src_readonly)?;
                                self.write_raw_v4u32(dst.target, d_addr, v, da)?;
                            }
                            8 => {
                                let v =
                                    self.read_raw_v2u32(src.target, s_addr, sa, src_readonly)?;
                                self.write_raw_v2u32(dst.target, d_addr, v, da)?;
                            }
                            4 => {
                                let w = self.read_raw_u32(
                                    src.target,
                                    s_addr,
                                    sa.min(4),
                                    src_readonly,
                                )?;
                                self.write_raw_u32(dst.target, d_addr, w, da.min(4))?;
                            }
                            _ => {
                                let b = self.read_raw_u8(src.target, s_addr, src_readonly)?;
                                self.write_raw_u8(dst.target, d_addr, b)?;
                            }
                        }
                    }
                }
                return Ok(());
            }
            // Large constant copy (> 64 bytes): emit compact inline 4-byte loop + tail bytes!
            // Loop stride is 4 bytes, so per-iteration alignment is clamped to <= 4.
            let words = len / 4;
            let tail = len % 4;
            let backward = if is_memmove && dst.target == src.target {
                Some(self.ptr_greater_than(dst.addr.dyn_id, src.addr.dyn_id)?)
            } else {
                None
            };
            self.emit_copy_loop_words(
                fn_ctx,
                dst.addr.dyn_id,
                dst.target,
                dst_align.min(4),
                src.addr.dyn_id,
                src.target,
                src_align.min(4),
                src_readonly,
                words,
                backward,
            )?;
            for j in 0..tail {
                let off = words * 4 + j;
                let s_addr = self.add_mem_const_offset(src.target, src.addr, off)?;
                let d_addr = self.add_mem_const_offset(dst.target, dst.addr, off)?;
                let b = self.read_raw_u8(src.target, s_addr, src_readonly)?;
                self.write_raw_u8(dst.target, d_addr, b)?;
            }
            return Ok(());
        }

        // Dynamic-length memcpy/memmove: compact byte-by-byte loop.
        let len_id = self.emit_operand(fn_ctx, len_op, Provenance::Unknown)?;
        let len_u32 = self.coerce_len_to_u32(len_id, len_op, fn_ctx)?;
        self.emit_copy_loop_bytes(
            fn_ctx,
            dst.addr.dyn_id,
            dst.target,
            src.addr.dyn_id,
            src.target,
            src_readonly,
            len_u32,
        )
    }

    /// Lower `llvm.memset.*`.
    pub(super) fn emit_memset(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        dst_op: &Operand,
        val_op: &Operand,
        len_op: &Operand,
        call_dst_align: u32,
    ) -> Result<(), TranslateError> {
        let byte_val = self.emit_operand(fn_ctx, val_op, Provenance::Unknown)?;
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let b32 = self
            .builder
            .u_convert(u32_ty, None, byte_val)
            .map_err(|e| emit_err(format!("memset b32: {e}")))?;
        let splat_mul = self.const_u32(0x0101_0101);
        let word_val = self
            .builder
            .i_mul(u32_ty, None, b32, splat_mul)
            .map_err(|e| emit_err(format!("memset splat: {e}")))?;

        // Handle constant-offset `memset` straddling a `PartitionLayout::Split`
        // boundary (e.g. `memset(&sd, 0, sizeof(ShaderData))`) by splitting
        // cleanly across `head` and `tail`.
        if let Some(const_len) = len_op.as_const().and_then(Constant::as_u128)
            && let Operand::Value(v) = dst_op
            && let Some(&pid) = fn_ctx.scratch.val_partition.get(v)
            && let (
                PartitionLayout::Split { split_byte, .. },
                ScratchPartitionVar::Split { head, tail },
            ) = (
                &self.plan.scratch.partitions[pid as usize],
                self.scratch_vars[pid as usize],
            )
            && let Some(off) = fn_ctx
                .scratch
                .val_split_range
                .get(v)
                .and_then(|r| r.as_exact())
        {
            let len = const_len as u32;
            let split_byte = *split_byte;
            if off < split_byte && off.saturating_add(len) > split_byte {
                let head_len = split_byte - off;
                let tail_len = len - head_len;
                let head_target = MemTarget::WordArray {
                    var: head,
                    sc: StorageClass::Private,
                };
                let head_addr = WordArrayAddr {
                    dyn_id: self.const_u32(off),
                    const_byte: Some(off),
                };
                self.emit_memset_const_len(
                    fn_ctx,
                    head_target,
                    head_addr,
                    if off.is_multiple_of(4) { 4 } else { 1 },
                    byte_val,
                    word_val,
                    head_len,
                )?;
                let tail_target = MemTarget::WordArray {
                    var: tail,
                    sc: StorageClass::Private,
                };
                let tail_addr = WordArrayAddr {
                    dyn_id: self.const_u32(0),
                    const_byte: Some(0),
                };
                return self.emit_memset_const_len(
                    fn_ctx,
                    tail_target,
                    tail_addr,
                    4,
                    byte_val,
                    word_val,
                    tail_len,
                );
            }
        }

        let dst = self.resolve_mem_target(fn_ctx, dst_op, true)?;
        if dst.target == MemTarget::Ignore {
            return Ok(());
        }
        let dst_align = norm_align(call_dst_align).max(if dst.align4 { 4 } else { 1 });

        if let Some(const_len) = len_op.as_const().and_then(Constant::as_u128) {
            return self.emit_memset_const_len(
                fn_ctx,
                dst.target,
                dst.addr,
                dst_align,
                byte_val,
                word_val,
                const_len as u32,
            );
        }

        let len_id = self.emit_operand(fn_ctx, len_op, Provenance::Unknown)?;
        let len_u32 = self.coerce_len_to_u32(len_id, len_op, fn_ctx)?;
        self.emit_memset_loop_bytes(fn_ctx, dst.addr.dyn_id, dst.target, byte_val, len_u32)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_memset_const_len(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        dst_target: MemTarget,
        dst_addr: WordArrayAddr,
        dst_align: u32,
        byte_val: u32,
        word_val: u32,
        len: u32,
    ) -> Result<(), TranslateError> {
        if len == 0 {
            return Ok(());
        }
        if len <= 64 {
            let mut v4_val: Option<u32> = None;
            let mut v2_val: Option<u32> = None;
            let mut off = 0u32;
            while off < len {
                let rem = len - off;
                let da = offset_align(dst_align, off);
                let d_addr = self.add_mem_const_offset(dst_target, dst_addr, off)?;
                if dst_target == MemTarget::Psb && rem >= 16 && da >= 16 {
                    let v4 = match v4_val {
                        Some(v) => v,
                        None => {
                            let v4_ty = self.spv_type_id(&SpvType::v4u32());
                            let v = self
                                .builder
                                .composite_construct(
                                    v4_ty,
                                    None,
                                    [word_val, word_val, word_val, word_val],
                                )
                                .map_err(|e| emit_err(format!("memset v4 construct: {e}")))?;
                            v4_val = Some(v);
                            v
                        }
                    };
                    self.emit_psb_raw_store(&SpvType::v4u32(), d_addr.dyn_id, v4, da)?;
                    off += 16;
                } else if dst_target == MemTarget::Psb && rem >= 8 && da >= 8 {
                    let v2 = match v2_val {
                        Some(v) => v,
                        None => {
                            let v2_ty = self.spv_type_id(&SpvType::v2u32());
                            let v = self
                                .builder
                                .composite_construct(v2_ty, None, [word_val, word_val])
                                .map_err(|e| emit_err(format!("memset v2 construct: {e}")))?;
                            v2_val = Some(v);
                            v
                        }
                    };
                    self.emit_psb_raw_store(&SpvType::v2u32(), d_addr.dyn_id, v2, da)?;
                    off += 8;
                } else if rem >= 4 {
                    self.write_raw_u32(dst_target, d_addr, word_val, da.min(4))?;
                    off += 4;
                } else {
                    self.write_raw_u8(dst_target, d_addr, byte_val)?;
                    off += 1;
                }
            }
            return Ok(());
        }

        let words = len / 4;
        let tail = len % 4;
        self.emit_memset_loop_words(
            fn_ctx,
            dst_addr.dyn_id,
            dst_target,
            dst_align.min(4),
            word_val,
            words,
        )?;
        for j in 0..tail {
            let d_addr = self.add_mem_const_offset(dst_target, dst_addr, words * 4 + j)?;
            self.write_raw_u8(dst_target, d_addr, byte_val)?;
        }
        Ok(())
    }

    fn coerce_len_to_u32(
        &mut self,
        len_id: u32,
        len_op: &Operand,
        fn_ctx: &FnEmitCtx<'_>,
    ) -> Result<u32, TranslateError> {
        let len_ty_opt = len_op.ty(fn_ctx.func);
        let bits = len_ty_opt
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
                .select(u32_ty, None, len_id, c1, c0)
                .map_err(|e| emit_err(format!("coerce_len_to_u32 i1: {e}")));
        }
        let clean = if let Some(t) = len_ty_opt {
            self.mask_narrow_int(t, len_id)?
        } else {
            len_id
        };
        let storage = spv_storage_int_bits(bits).unwrap_or(32);
        if storage == 32 {
            return Ok(clean);
        }
        self.builder
            .u_convert(u32_ty, None, clean)
            .map_err(|e| emit_err(format!("coerce_len_to_u32: {e}")))
    }

    fn ptr_greater_than(&mut self, a: u32, b: u32) -> Result<u32, TranslateError> {
        let bty = self.spv_type_id(&SpvType::Bool);
        self.builder
            .u_greater_than(bty, None, a, b)
            .map_err(|e| emit_err(format!("ptr_greater_than: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_copy_loop_words(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        dst_base: u32,
        dst_target: MemTarget,
        dst_align: u32,
        src_base: u32,
        src_target: MemTarget,
        src_align: u32,
        src_readonly: bool,
        word_count: u32,
        backward_cond: Option<u32>,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c_cnt = self.const_u32(word_count);
        let c_last = self.const_u32(word_count.saturating_sub(1));

        let pre_bb = fn_ctx.current_spv_block;
        let hdr_bb = self.builder.id();
        let body_bb = self.builder.id();
        let cont_bb = self.builder.id();
        let exit_bb = self.builder.id();
        let idx_phi = self.builder.id();
        let next_idx = self.builder.id();

        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("copy loop br hdr: {e}")))?;

        self.builder
            .begin_block(Some(hdr_bb))
            .map_err(|e| emit_err(format!("copy loop hdr: {e}")))?;
        self.builder
            .phi(u32_ty, Some(idx_phi), [(c0, pre_bb), (next_idx, cont_bb)])
            .map_err(|e| emit_err(format!("copy loop phi: {e}")))?;
        let cond = self
            .builder
            .u_less_than(bool_ty, None, idx_phi, c_cnt)
            .map_err(|e| emit_err(format!("copy loop cmp: {e}")))?;
        self.builder
            .loop_merge(exit_bb, cont_bb, LoopControl::NONE, [])
            .map_err(|e| emit_err(format!("copy loop merge: {e}")))?;
        self.builder
            .branch_conditional(cond, body_bb, exit_bb, [])
            .map_err(|e| emit_err(format!("copy loop br_cond: {e}")))?;

        self.builder
            .begin_block(Some(body_bb))
            .map_err(|e| emit_err(format!("copy loop body: {e}")))?;
        let eff_idx = if let Some(bwd) = backward_cond {
            let rev = self
                .builder
                .i_sub(u32_ty, None, c_last, idx_phi)
                .map_err(|e| emit_err(format!("copy loop rev: {e}")))?;
            self.builder
                .select(u32_ty, None, bwd, rev, idx_phi)
                .map_err(|e| emit_err(format!("copy loop sel: {e}")))?
        } else {
            idx_phi
        };
        let byte_off = self
            .builder
            .shift_left_logical(u32_ty, None, eff_idx, c2)
            .map_err(|e| emit_err(format!("copy loop shl: {e}")))?;
        let s_addr = self.add_mem_dyn_u32_offset(src_base, src_target, byte_off)?;
        let d_addr = self.add_mem_dyn_u32_offset(dst_base, dst_target, byte_off)?;
        let w = self.read_raw_u32(
            src_target,
            WordArrayAddr::dynamic(s_addr),
            src_align,
            src_readonly,
        )?;
        self.write_raw_u32(dst_target, WordArrayAddr::dynamic(d_addr), w, dst_align)?;
        self.builder
            .branch(cont_bb)
            .map_err(|e| emit_err(format!("copy loop br cont: {e}")))?;

        self.builder
            .begin_block(Some(cont_bb))
            .map_err(|e| emit_err(format!("copy loop cont: {e}")))?;
        self.builder
            .i_add(u32_ty, Some(next_idx), idx_phi, c1)
            .map_err(|e| emit_err(format!("copy loop inc: {e}")))?;
        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("copy loop back: {e}")))?;

        self.builder
            .begin_block(Some(exit_bb))
            .map_err(|e| emit_err(format!("copy loop exit: {e}")))?;
        fn_ctx.current_spv_block = exit_bb;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_copy_loop_bytes(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        dst_base: u32,
        dst_target: MemTarget,
        src_base: u32,
        src_target: MemTarget,
        src_readonly: bool,
        len_u32: u32,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);

        let pre_bb = fn_ctx.current_spv_block;
        let hdr_bb = self.builder.id();
        let body_bb = self.builder.id();
        let cont_bb = self.builder.id();
        let exit_bb = self.builder.id();
        let idx_phi = self.builder.id();
        let next_idx = self.builder.id();

        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("bcopy br hdr: {e}")))?;
        self.builder
            .begin_block(Some(hdr_bb))
            .map_err(|e| emit_err(format!("bcopy hdr: {e}")))?;
        self.builder
            .phi(u32_ty, Some(idx_phi), [(c0, pre_bb), (next_idx, cont_bb)])
            .map_err(|e| emit_err(format!("bcopy phi: {e}")))?;
        let cond = self
            .builder
            .u_less_than(bool_ty, None, idx_phi, len_u32)
            .map_err(|e| emit_err(format!("bcopy cmp: {e}")))?;
        self.builder
            .loop_merge(exit_bb, cont_bb, LoopControl::NONE, [])
            .map_err(|e| emit_err(format!("bcopy merge: {e}")))?;
        self.builder
            .branch_conditional(cond, body_bb, exit_bb, [])
            .map_err(|e| emit_err(format!("bcopy br_cond: {e}")))?;

        self.builder
            .begin_block(Some(body_bb))
            .map_err(|e| emit_err(format!("bcopy body: {e}")))?;
        let s_addr = self.add_mem_dyn_u32_offset(src_base, src_target, idx_phi)?;
        let d_addr = self.add_mem_dyn_u32_offset(dst_base, dst_target, idx_phi)?;
        let b = self.read_raw_u8(src_target, WordArrayAddr::dynamic(s_addr), src_readonly)?;
        self.write_raw_u8(dst_target, WordArrayAddr::dynamic(d_addr), b)?;
        self.builder
            .branch(cont_bb)
            .map_err(|e| emit_err(format!("bcopy br cont: {e}")))?;

        self.builder
            .begin_block(Some(cont_bb))
            .map_err(|e| emit_err(format!("bcopy cont: {e}")))?;
        self.builder
            .i_add(u32_ty, Some(next_idx), idx_phi, c1)
            .map_err(|e| emit_err(format!("bcopy inc: {e}")))?;
        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("bcopy back: {e}")))?;

        self.builder
            .begin_block(Some(exit_bb))
            .map_err(|e| emit_err(format!("bcopy exit: {e}")))?;
        fn_ctx.current_spv_block = exit_bb;
        Ok(())
    }

    fn emit_memset_loop_words(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        dst_base: u32,
        dst_target: MemTarget,
        dst_align: u32,
        word_val: u32,
        word_count: u32,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c_cnt = self.const_u32(word_count);

        let pre_bb = fn_ctx.current_spv_block;
        let hdr_bb = self.builder.id();
        let body_bb = self.builder.id();
        let cont_bb = self.builder.id();
        let exit_bb = self.builder.id();
        let idx_phi = self.builder.id();
        let next_idx = self.builder.id();

        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("mset br hdr: {e}")))?;
        self.builder
            .begin_block(Some(hdr_bb))
            .map_err(|e| emit_err(format!("mset hdr: {e}")))?;
        self.builder
            .phi(u32_ty, Some(idx_phi), [(c0, pre_bb), (next_idx, cont_bb)])
            .map_err(|e| emit_err(format!("mset phi: {e}")))?;
        let cond = self
            .builder
            .u_less_than(bool_ty, None, idx_phi, c_cnt)
            .map_err(|e| emit_err(format!("mset cmp: {e}")))?;
        self.builder
            .loop_merge(exit_bb, cont_bb, LoopControl::NONE, [])
            .map_err(|e| emit_err(format!("mset merge: {e}")))?;
        self.builder
            .branch_conditional(cond, body_bb, exit_bb, [])
            .map_err(|e| emit_err(format!("mset br_cond: {e}")))?;

        self.builder
            .begin_block(Some(body_bb))
            .map_err(|e| emit_err(format!("mset body: {e}")))?;
        let byte_off = self
            .builder
            .shift_left_logical(u32_ty, None, idx_phi, c2)
            .map_err(|e| emit_err(format!("mset shl: {e}")))?;
        let d_addr = self.add_mem_dyn_u32_offset(dst_base, dst_target, byte_off)?;
        self.write_raw_u32(dst_target, WordArrayAddr::dynamic(d_addr), word_val, dst_align)?;
        self.builder
            .branch(cont_bb)
            .map_err(|e| emit_err(format!("mset br cont: {e}")))?;

        self.builder
            .begin_block(Some(cont_bb))
            .map_err(|e| emit_err(format!("mset cont: {e}")))?;
        self.builder
            .i_add(u32_ty, Some(next_idx), idx_phi, c1)
            .map_err(|e| emit_err(format!("mset inc: {e}")))?;
        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("mset back: {e}")))?;

        self.builder
            .begin_block(Some(exit_bb))
            .map_err(|e| emit_err(format!("mset exit: {e}")))?;
        fn_ctx.current_spv_block = exit_bb;
        Ok(())
    }

    fn emit_memset_loop_bytes(
        &mut self,
        fn_ctx: &mut FnEmitCtx<'_>,
        dst_base: u32,
        dst_target: MemTarget,
        byte_val: u32,
        len_u32: u32,
    ) -> Result<(), TranslateError> {
        let u32_ty = self.spv_type_id(&SpvType::u32());
        let bool_ty = self.spv_type_id(&SpvType::Bool);
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);

        let pre_bb = fn_ctx.current_spv_block;
        let hdr_bb = self.builder.id();
        let body_bb = self.builder.id();
        let cont_bb = self.builder.id();
        let exit_bb = self.builder.id();
        let idx_phi = self.builder.id();
        let next_idx = self.builder.id();

        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("bmset br hdr: {e}")))?;
        self.builder
            .begin_block(Some(hdr_bb))
            .map_err(|e| emit_err(format!("bmset hdr: {e}")))?;
        self.builder
            .phi(u32_ty, Some(idx_phi), [(c0, pre_bb), (next_idx, cont_bb)])
            .map_err(|e| emit_err(format!("bmset phi: {e}")))?;
        let cond = self
            .builder
            .u_less_than(bool_ty, None, idx_phi, len_u32)
            .map_err(|e| emit_err(format!("bmset cmp: {e}")))?;
        self.builder
            .loop_merge(exit_bb, cont_bb, LoopControl::NONE, [])
            .map_err(|e| emit_err(format!("bmset merge: {e}")))?;
        self.builder
            .branch_conditional(cond, body_bb, exit_bb, [])
            .map_err(|e| emit_err(format!("bmset br_cond: {e}")))?;

        self.builder
            .begin_block(Some(body_bb))
            .map_err(|e| emit_err(format!("bmset body: {e}")))?;
        let d_addr = self.add_mem_dyn_u32_offset(dst_base, dst_target, idx_phi)?;
        self.write_raw_u8(dst_target, WordArrayAddr::dynamic(d_addr), byte_val)?;
        self.builder
            .branch(cont_bb)
            .map_err(|e| emit_err(format!("bmset br cont: {e}")))?;

        self.builder
            .begin_block(Some(cont_bb))
            .map_err(|e| emit_err(format!("bmset cont: {e}")))?;
        self.builder
            .i_add(u32_ty, Some(next_idx), idx_phi, c1)
            .map_err(|e| emit_err(format!("bmset inc: {e}")))?;
        self.builder
            .branch(hdr_bb)
            .map_err(|e| emit_err(format!("bmset back: {e}")))?;

        self.builder
            .begin_block(Some(exit_bb))
            .map_err(|e| emit_err(format!("bmset exit: {e}")))?;
        fn_ctx.current_spv_block = exit_bb;
        Ok(())
    }

    fn add_mem_const_offset(
        &mut self,
        target: MemTarget,
        base: WordArrayAddr,
        off: u32,
    ) -> Result<WordArrayAddr, TranslateError> {
        if off == 0 {
            return Ok(base);
        }
        if target == MemTarget::Psb {
            let ty = self.spv_type_id(&SpvType::u64());
            let c = self.const_u64(u64::from(off));
            let id = self
                .builder
                .i_add(ty, None, base.dyn_id, c)
                .map_err(|e| emit_err(format!("add_mem_const_offset u64: {e}")))?;
            Ok(WordArrayAddr::dynamic(id))
        } else {
            self.offset_word_addr(base, off)
        }
    }

    fn add_mem_dyn_u32_offset(
        &mut self,
        base: u32,
        target: MemTarget,
        off_u32: u32,
    ) -> Result<u32, TranslateError> {
        if target == MemTarget::Psb {
            let ty = self.spv_type_id(&SpvType::u64());
            let off64 = self
                .builder
                .u_convert(ty, None, off_u32)
                .map_err(|e| emit_err(format!("add_mem_dyn u64 conv: {e}")))?;
            self.builder
                .i_add(ty, None, base, off64)
                .map_err(|e| emit_err(format!("add_mem_dyn u64 add: {e}")))
        } else {
            let ty = self.spv_type_id(&SpvType::u32());
            self.builder
                .i_add(ty, None, base, off_u32)
                .map_err(|e| emit_err(format!("add_mem_dyn u32 add: {e}")))
        }
    }

    fn read_raw_v4u32(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        align: u32,
        readonly: bool,
    ) -> Result<u32, TranslateError> {
        let v4_ty = self.spv_type_id(&SpvType::v4u32());
        match target {
            MemTarget::Psb if align >= 16 => {
                self.emit_psb_raw_load(&SpvType::v4u32(), addr.dyn_id, align, readonly)
            }
            MemTarget::Psb if align >= 8 => {
                let lo = self.emit_psb_raw_load(&SpvType::v2u32(), addr.dyn_id, align, readonly)?;
                let hi_addr = self.add_mem_const_offset(target, addr, 8)?;
                let hi = self.emit_psb_raw_load(
                    &SpvType::v2u32(),
                    hi_addr.dyn_id,
                    offset_align(align, 8),
                    readonly,
                )?;
                self.builder
                    .vector_shuffle(v4_ty, None, lo, hi, [0, 1, 2, 3])
                    .map_err(|e| emit_err(format!("read_raw_v4u32 shuffle: {e}")))
            }
            MemTarget::Ignore => Ok(self.const_null(&SpvType::v4u32())),
            _ => {
                let mut lanes = [0u32; 4];
                for (i, slot) in lanes.iter_mut().enumerate() {
                    let off = (i as u32) * 4;
                    let a = self.add_mem_const_offset(target, addr, off)?;
                    *slot = self.read_raw_u32(
                        target,
                        a,
                        offset_align(align, off).min(4),
                        readonly,
                    )?;
                }
                self.builder
                    .composite_construct(v4_ty, None, lanes)
                    .map_err(|e| emit_err(format!("read_raw_v4u32 construct: {e}")))
            }
        }
    }

    fn write_raw_v4u32(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        val: u32,
        align: u32,
    ) -> Result<(), TranslateError> {
        match target {
            MemTarget::Psb if align >= 16 => {
                self.emit_psb_raw_store(&SpvType::v4u32(), addr.dyn_id, val, align)
            }
            MemTarget::Psb if align >= 8 => {
                let v2_ty = self.spv_type_id(&SpvType::v2u32());
                let lo = self
                    .builder
                    .vector_shuffle(v2_ty, None, val, val, [0, 1])
                    .map_err(|e| emit_err(format!("write_raw_v4u32 lo shuffle: {e}")))?;
                let hi = self
                    .builder
                    .vector_shuffle(v2_ty, None, val, val, [2, 3])
                    .map_err(|e| emit_err(format!("write_raw_v4u32 hi shuffle: {e}")))?;
                self.emit_psb_raw_store(&SpvType::v2u32(), addr.dyn_id, lo, align)?;
                let hi_addr = self.add_mem_const_offset(target, addr, 8)?;
                self.emit_psb_raw_store(
                    &SpvType::v2u32(),
                    hi_addr.dyn_id,
                    hi,
                    offset_align(align, 8),
                )
            }
            MemTarget::Ignore => Ok(()),
            _ => {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                for i in 0..4u32 {
                    let lane = self
                        .builder
                        .composite_extract(u32_ty, None, val, [i])
                        .map_err(|e| emit_err(format!("write_raw_v4u32 extract: {e}")))?;
                    let off = i * 4;
                    let a = self.add_mem_const_offset(target, addr, off)?;
                    self.write_raw_u32(target, a, lane, offset_align(align, off).min(4))?;
                }
                Ok(())
            }
        }
    }

    fn read_raw_v2u32(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        align: u32,
        readonly: bool,
    ) -> Result<u32, TranslateError> {
        let v2_ty = self.spv_type_id(&SpvType::v2u32());
        match target {
            MemTarget::Psb if align >= 8 => {
                self.emit_psb_raw_load(&SpvType::v2u32(), addr.dyn_id, align, readonly)
            }
            MemTarget::Ignore => Ok(self.const_null(&SpvType::v2u32())),
            _ => {
                let lo = self.read_raw_u32(target, addr, align.min(4), readonly)?;
                let hi_addr = self.add_mem_const_offset(target, addr, 4)?;
                let hi = self.read_raw_u32(
                    target,
                    hi_addr,
                    offset_align(align, 4).min(4),
                    readonly,
                )?;
                self.builder
                    .composite_construct(v2_ty, None, [lo, hi])
                    .map_err(|e| emit_err(format!("read_raw_v2u32 construct: {e}")))
            }
        }
    }

    fn write_raw_v2u32(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        val: u32,
        align: u32,
    ) -> Result<(), TranslateError> {
        match target {
            MemTarget::Psb if align >= 8 => {
                self.emit_psb_raw_store(&SpvType::v2u32(), addr.dyn_id, val, align)
            }
            MemTarget::Ignore => Ok(()),
            _ => {
                let u32_ty = self.spv_type_id(&SpvType::u32());
                let lo = self
                    .builder
                    .composite_extract(u32_ty, None, val, [0])
                    .map_err(|e| emit_err(format!("write_raw_v2u32 lo extract: {e}")))?;
                let hi = self
                    .builder
                    .composite_extract(u32_ty, None, val, [1])
                    .map_err(|e| emit_err(format!("write_raw_v2u32 hi extract: {e}")))?;
                self.write_raw_u32(target, addr, lo, align.min(4))?;
                let hi_addr = self.add_mem_const_offset(target, addr, 4)?;
                self.write_raw_u32(target, hi_addr, hi, offset_align(align, 4).min(4))
            }
        }
    }

    pub(super) fn read_raw_u32(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        align: u32,
        readonly: bool,
    ) -> Result<u32, TranslateError> {
        match target {
            MemTarget::Psb => self.emit_psb_raw_load(&SpvType::u32(), addr.dyn_id, align, readonly),
            MemTarget::WordArray { var, sc } => self.load_u32_at_byte(var, sc, addr, align),
            MemTarget::Ignore => Ok(self.const_u32(0)),
        }
    }

    pub(super) fn write_raw_u32(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        val: u32,
        align: u32,
    ) -> Result<(), TranslateError> {
        match target {
            MemTarget::Psb => self.emit_psb_raw_store(&SpvType::u32(), addr.dyn_id, val, align),
            MemTarget::WordArray { var, sc } => self.store_u32_at_byte(var, sc, addr, val, align),
            MemTarget::Ignore => Ok(()),
        }
    }

    pub(super) fn read_raw_u8(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        readonly: bool,
    ) -> Result<u32, TranslateError> {
        match target {
            MemTarget::Psb => self.emit_psb_raw_load(&SpvType::Int(8), addr.dyn_id, 1, readonly),
            MemTarget::WordArray { var, sc } => self.load_u8_at_byte(var, sc, addr),
            MemTarget::Ignore => Ok(self.const_u8(0)),
        }
    }

    pub(super) fn write_raw_u8(
        &mut self,
        target: MemTarget,
        addr: WordArrayAddr,
        val: u32,
    ) -> Result<(), TranslateError> {
        match target {
            MemTarget::Psb => self.emit_psb_raw_store(&SpvType::Int(8), addr.dyn_id, val, 1),
            MemTarget::WordArray { var, sc } => self.store_u8_at_byte(var, sc, addr, val),
            MemTarget::Ignore => Ok(()),
        }
    }

    /// Unused helper kept only if selection_merge is needed in memory.rs.
    #[allow(dead_code)]
    fn _keep_selection_import() -> SelectionControl {
        SelectionControl::NONE
    }
}
