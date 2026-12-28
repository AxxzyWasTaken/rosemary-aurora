//! Lowering of `__rosemary_*` graphics intrinsics and standard `llvm.*`
//! intrinsics into [`crate::ir::InstructionKind`].

use super::lower::{
    ByteOff, LowerCtx, LoweredVal, PtrBase, PtrLoc, llvm_ty_to_ir, lower_err, zero_operand,
};
use crate::ir::{
    ConvertOp, FloatBinaryOp, FloatUnaryOp, InlineSampler, InstructionKind, IntegerBinaryOp,
    IntegerPredicate, IntegerUnaryOp, Operand, Stage, TextureType, Type, ValueId,
};
use crate::llvm_psb::ir::{
    Callee, Constant, Operand as POperand, TypeId, ValueId as PValueId,
};
use crate::TranslateError;

pub(super) fn lower_call(
    ctx: &mut LowerCtx<'_>,
    result: Option<PValueId>,
    callee: &Callee,
    ret_ty: TypeId,
    args: &[POperand],
) -> Result<(), TranslateError> {
    let Callee::Direct(fid) = callee else {
        return Err(lower_err("indirect calls are not supported in graphics shaders"));
    };
    let name = ctx.psb.func(*fid).name.clone();

    // 1. No-op LLVM metadata / lifetime intrinsics.
    if name.starts_with("llvm.lifetime.")
        || name.starts_with("llvm.dbg.")
        || name.starts_with("llvm.experimental.noalias.")
        || name.starts_with("llvm.invariant.")
        || name == "llvm.assume"
    {
        return Ok(());
    }

    // 2. Output emission intrinsics (`__rosemary_out_*`).
    if let Some(suffix) = name.strip_prefix("__rosemary_out_") {
        let idx = args
            .first()
            .and_then(POperand::as_const)
            .and_then(Constant::as_u128)
            .ok_or_else(|| lower_err("__rosemary_out_* requires constant output index"))?
            as usize;
        let val = ctx.lower_scalar_operand(&args[1])?;
        let signed = suffix.contains("i32") || suffix.contains("i16") || suffix.contains("i8");
        let (local_ptr, dst_ty) = ctx
            .output_locals
            .get(idx)
            .cloned()
            .ok_or_else(|| lower_err(format!("output index {idx} out of range")))?;
        let converted = ctx.convert_to_type(val, &dst_ty, signed)?;
        ctx.emit(
            None,
            InstructionKind::Store {
                pointer: Operand::Value(local_ptr),
                value: converted,
            },
        );
        return Ok(());
    }

    // 3. Fragment discard.
    if name == "__rosemary_discard_fragment" {
        ctx.emit(None, InstructionKind::DiscardFragment);
        return Ok(());
    }

    // 4. `is_function_constant_defined`.
    if name == "__rosemary_is_fc_defined" {
        let res = result.unwrap();
        let loc = ctx.lower_ptr_operand(&args[0])?;
        let out = match loc.base {
            PtrBase::FunctionConstant { global_idx, ty } => ctx.emit_val(
                Type::Bool,
                InstructionKind::FunctionConstantDefined {
                    constant: Operand::Global {
                        index: global_idx,
                        ty: Type::Pointer {
                            space: crate::ir::AddressSpace::Constant,
                            pointee: Box::new(ty),
                        },
                    },
                },
            ),
            _ => Operand::Bool(false),
        };
        ctx.val_map.insert(res, LoweredVal::Scalar(out));
        return Ok(());
    }

    // 5. Math intrinsics (`__rosemary_m_*`).
    if let Some(rest) = name.strip_prefix("__rosemary_m_") {
        return lower_rosemary_math(ctx, result, rest, ret_ty, args);
    }

    // 6. Texture intrinsics (`__rosemary_tex_*`).
    if let Some(rest) = name.strip_prefix("__rosemary_tex_") {
        return lower_rosemary_tex(ctx, result, rest, ret_ty, args);
    }

    // 7. Standard LLVM intrinsics (`llvm.*`).
    if let Some(rest) = name.strip_prefix("llvm.") {
        return lower_llvm_intrinsic(ctx, result, rest, ret_ty, args);
    }

    Err(lower_err(format!(
        "unsupported external call `{name}` in graphics shader"
    )))
}

fn lower_rosemary_math(
    ctx: &mut LowerCtx<'_>,
    result: Option<PValueId>,
    rest: &str,
    ret_ty: TypeId,
    args: &[POperand],
) -> Result<(), TranslateError> {
    let res = result.unwrap();
    let ir_ty = llvm_ty_to_ir(ctx.psb, ret_ty)?;
    // Strip trailing type suffix (`_f32`, `_v2f32`, `_v3f32`, `_v4f32`, `_f16`, `_u32`, etc.).
    let op_name = rest
        .rsplit_once('_')
        .map(|(l, _)| l)
        .unwrap_or(rest);

    let out = match op_name {
        "sin" => emit_fu(ctx, ir_ty, FloatUnaryOp::Sin, &args[0])?,
        "cos" => emit_fu(ctx, ir_ty, FloatUnaryOp::Cos, &args[0])?,
        "tan" => emit_fu(ctx, ir_ty, FloatUnaryOp::Tan, &args[0])?,
        "asin" => emit_fu(ctx, ir_ty, FloatUnaryOp::Asin, &args[0])?,
        "acos" => emit_fu(ctx, ir_ty, FloatUnaryOp::Acos, &args[0])?,
        "atan" => emit_fu(ctx, ir_ty, FloatUnaryOp::Atan, &args[0])?,
        "exp" => emit_fu(ctx, ir_ty, FloatUnaryOp::Exp, &args[0])?,
        "exp2" => emit_fu(ctx, ir_ty, FloatUnaryOp::Exp2, &args[0])?,
        "log" => emit_fu(ctx, ir_ty, FloatUnaryOp::Log, &args[0])?,
        "log2" => emit_fu(ctx, ir_ty, FloatUnaryOp::Log2, &args[0])?,
        "sqrt" => emit_fu(ctx, ir_ty, FloatUnaryOp::Sqrt, &args[0])?,
        "rsqrt" => emit_fu(ctx, ir_ty, FloatUnaryOp::InverseSqrt, &args[0])?,
        "fabs" => emit_fu(ctx, ir_ty, FloatUnaryOp::Absolute, &args[0])?,
        "floor" => emit_fu(ctx, ir_ty, FloatUnaryOp::Floor, &args[0])?,
        "ceil" => emit_fu(ctx, ir_ty, FloatUnaryOp::Ceil, &args[0])?,
        "round" => emit_fu(ctx, ir_ty, FloatUnaryOp::Round, &args[0])?,
        "rint" => emit_fu(ctx, ir_ty, FloatUnaryOp::RoundEven, &args[0])?,
        "trunc" => emit_fu(ctx, ir_ty, FloatUnaryOp::Truncate, &args[0])?,
        "fract" => emit_fu(ctx, ir_ty, FloatUnaryOp::Fract, &args[0])?,
        "sign" => emit_fu(ctx, ir_ty, FloatUnaryOp::Sign, &args[0])?,
        "dfdx" => emit_fu(ctx, ir_ty, FloatUnaryOp::DerivativeX, &args[0])?,
        "dfdy" => emit_fu(ctx, ir_ty, FloatUnaryOp::DerivativeY, &args[0])?,
        "fwidth" => emit_fu(ctx, ir_ty, FloatUnaryOp::DerivativeWidth, &args[0])?,
        "pow" => emit_fb(ctx, ir_ty, FloatBinaryOp::Power, &args[0], &args[1])?,
        "atan2" => emit_fb(ctx, ir_ty, FloatBinaryOp::Atan2, &args[0], &args[1])?,
        "fmin" => emit_fb(ctx, ir_ty, FloatBinaryOp::Minimum, &args[0], &args[1])?,
        "fmax" => emit_fb(ctx, ir_ty, FloatBinaryOp::Maximum, &args[0], &args[1])?,
        "step" => emit_fb(ctx, ir_ty, FloatBinaryOp::Step, &args[0], &args[1])?,
        "fma" => {
            let a = ctx.lower_scalar_operand(&args[0])?;
            let b = ctx.lower_scalar_operand(&args[1])?;
            let c = ctx.lower_scalar_operand(&args[2])?;
            ctx.emit_val(
                ir_ty,
                InstructionKind::FloatFma {
                    first: a,
                    second: b,
                    addend: c,
                },
            )
        }
        "dot" => {
            let a = ctx.lower_scalar_operand(&args[0])?;
            let b = ctx.lower_scalar_operand(&args[1])?;
            ctx.emit_val(ir_ty, InstructionKind::FloatDot { lhs: a, rhs: b })
        }
        "refract" => {
            let i = ctx.lower_scalar_operand(&args[0])?;
            let n = ctx.lower_scalar_operand(&args[1])?;
            let r = ctx.lower_scalar_operand(&args[2])?;
            ctx.emit_val(
                ir_ty,
                InstructionKind::FloatRefract {
                    incident: i,
                    normal: n,
                    ratio: r,
                },
            )
        }
        "clz" => {
            let a = ctx.lower_scalar_operand(&args[0])?;
            ctx.emit_val(
                ir_ty,
                InstructionKind::IntegerUnary {
                    op: IntegerUnaryOp::CountLeadingZeros,
                    value: a,
                },
            )
        }
        "ctz" => {
            let a = ctx.lower_scalar_operand(&args[0])?;
            ctx.emit_val(
                ir_ty,
                InstructionKind::IntegerUnary {
                    op: IntegerUnaryOp::CountTrailingZeros,
                    value: a,
                },
            )
        }
        "popcount" => {
            let a = ctx.lower_scalar_operand(&args[0])?;
            ctx.emit_val(
                ir_ty,
                InstructionKind::IntegerUnary {
                    op: IntegerUnaryOp::PopulationCount,
                    value: a,
                },
            )
        }
        other => {
            return Err(lower_err(format!("unsupported __rosemary_m_{other}")));
        }
    };
    ctx.val_map.insert(res, LoweredVal::Scalar(out));
    Ok(())
}

fn emit_fu(
    ctx: &mut LowerCtx<'_>,
    ir_ty: Type,
    op: FloatUnaryOp,
    arg: &POperand,
) -> Result<Operand, TranslateError> {
    let v = ctx.lower_scalar_operand(arg)?;
    Ok(ctx.emit_val(ir_ty, InstructionKind::FloatUnary { op, value: v }))
}

fn emit_fb(
    ctx: &mut LowerCtx<'_>,
    ir_ty: Type,
    op: FloatBinaryOp,
    a: &POperand,
    b: &POperand,
) -> Result<Operand, TranslateError> {
    let lhs = ctx.lower_scalar_operand(a)?;
    let rhs = ctx.lower_scalar_operand(b)?;
    Ok(ctx.emit_val(ir_ty, InstructionKind::FloatBinary { op, lhs, rhs }))
}

fn resolve_tex_handle(ctx: &LowerCtx<'_>, op: &POperand) -> Result<(ValueId, TextureType), TranslateError> {
    if let POperand::Value(v) = op {
        if let Some(LoweredVal::TexHandle {
            param_val,
            tex_type,
        }) = ctx.val_map.get(v)
        {
            return Ok((*param_val, tex_type.clone()));
        }
    }
    Err(lower_err("texture intrinsic operand is not a texture handle parameter"))
}

enum ResolvedSampler {
    Param(ValueId),
    /// Inline `constexpr sampler` decoded from the shim's bit-packed `state`.
    Inline {
        sampler: InlineSampler,
        is_pixel_nearest: bool,
    },
}

fn resolve_sampler_handle(ctx: &LowerCtx<'_>, op: &POperand) -> Result<ResolvedSampler, TranslateError> {
    match op {
        POperand::Value(v) => {
            if let Some(LoweredVal::SampHandle(pv)) = ctx.val_map.get(v) {
                return Ok(ResolvedSampler::Param(*pv));
            }
            Err(lower_err("sampler intrinsic operand is not a sampler parameter or constexpr sampler"))
        }
        POperand::Const(c) => {
            let state = c.as_u128().unwrap_or(0) as u32;
            let addr = (state & 0xff) as u8;
            let filt = ((state >> 8) & 0xff) as u8;
            let coord = ((state >> 16) & 0xff) as u8;
            let is_pixel = coord == 1;
            let sampler = InlineSampler {
                min_filter: filt,
                mag_filter: filt,
                mip_filter: 0,
                address: [addr, addr, addr],
                normalized_coordinates: !is_pixel,
                ..InlineSampler::default()
            };
            Ok(ResolvedSampler::Inline {
                sampler,
                is_pixel_nearest: is_pixel && filt == 0,
            })
        }
        POperand::Metadata => Err(lower_err("unexpected metadata sampler")),
    }
}

fn is_zero_const_vec(op: &Operand) -> bool {
    match op {
        Operand::Composite { elements, .. } => elements
            .iter()
            .all(|e| matches!(e, Operand::Integer { value: 0, .. })),
        Operand::Integer { value: 0, .. } => true,
        _ => false,
    }
}

fn lower_rosemary_tex(
    ctx: &mut LowerCtx<'_>,
    result: Option<PValueId>,
    rest: &str,
    ret_ty: TypeId,
    args: &[POperand],
) -> Result<(), TranslateError> {
    if rest == "size" {
        let res = result.unwrap();
        let (tex_val, _) = resolve_tex_handle(ctx, &args[0])?;
        let lod = ctx.lower_scalar_operand(&args[1])?;
        let comp = args[2]
            .as_const()
            .and_then(Constant::as_u128)
            .unwrap_or(0) as u32;
        let out = ctx.emit_val(
            Type::u32(),
            InstructionKind::TextureQuerySize {
                texture: Operand::Value(tex_val),
                lod: Some(lod),
                component: comp,
            },
        );
        ctx.val_map.insert(res, LoweredVal::Scalar(out));
        return Ok(());
    }

    if let Some(sub) = rest.strip_prefix("sample_") {
        let res = result.unwrap();
        let ir_ty = llvm_ty_to_ir(ctx.psb, ret_ty)?;
        let (tex_val, tex_type) = resolve_tex_handle(ctx, &args[0])?;
        let samp = resolve_sampler_handle(ctx, &args[1])?;
        let uv = ctx.lower_scalar_operand(&args[2])?;

        let (array_index, mut lod, offset, bias, gradient) = match sub {
            "1d_f" | "2d_f" | "2d_i" | "2d_u" | "3d_f" | "cube_f" => {
                (None, None, None, None, None)
            }
            "1d_lod_f" | "2d_lod_f" | "2d_lod_i" | "2d_lod_u" | "3d_lod_f" | "cube_lod_f" => {
                (None, Some(ctx.lower_scalar_operand(&args[3])?), None, None, None)
            }
            "2d_lod_off_f" | "2d_lod_off_i" | "2d_lod_off_u" => {
                let l = ctx.lower_scalar_operand(&args[3])?;
                let off = ctx.lower_scalar_operand(&args[4])?;
                let off_opt = if is_zero_const_vec(&off) { None } else { Some(off) };
                (None, Some(l), off_opt, None, None)
            }
            "2d_bias_f" => {
                let b = ctx.lower_scalar_operand(&args[3])?;
                (None, None, None, Some(b), None)
            }
            "2d_grad_f" => {
                let dx = ctx.lower_scalar_operand(&args[3])?;
                let dy = ctx.lower_scalar_operand(&args[4])?;
                (None, None, None, None, Some(Box::new((dx, dy))))
            }
            "2da_f" => {
                let layer = ctx.lower_scalar_operand(&args[3])?;
                (Some(layer), None, None, None, None)
            }
            "2da_lod_f" => {
                let layer = ctx.lower_scalar_operand(&args[3])?;
                let l = ctx.lower_scalar_operand(&args[4])?;
                (Some(layer), Some(l), None, None, None)
            }
            other => {
                return Err(lower_err(format!("unsupported __rosemary_tex_sample_{other}")));
            }
        };

        // Blender implements `texelFetch` via `texture.sample(_mtl_fetch_samp, float2(coord), level(lod), int2(0))`
        // where `_mtl_fetch_samp` is `constexpr sampler(clamp_to_zero, nearest, coord::pixel)`.
        // Lower directly to `TextureRead` (`OpImageFetch`)!
        if let ResolvedSampler::Inline {
            is_pixel_nearest: true,
            ..
        } = &samp
        {
            let coord_ty = match ctx.operand_ty(&uv) {
                Type::Vector { lanes, .. } => Type::Vector {
                    element: Box::new(Type::u32()),
                    lanes,
                },
                _ => Type::u32(),
            };
            let mut icoord = ctx.emit_val(
                coord_ty.clone(),
                InstructionKind::Convert {
                    op: ConvertOp::FloatToSigned,
                    value: uv,
                },
            );
            if let Some(off) = offset {
                icoord = ctx.emit_val(
                    coord_ty,
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::Add,
                        lhs: icoord,
                        rhs: off,
                    },
                );
            }
            let ilod = match lod {
                Some(l) => Some(ctx.emit_val(
                    Type::u32(),
                    InstructionKind::Convert {
                        op: ConvertOp::FloatToUnsigned,
                        value: l,
                    },
                )),
                None => Some(Operand::u32(0)),
            };
            let texel_vec_ty = Type::Vector {
                element: tex_type.texel.clone(),
                lanes: 4,
            };
            let fetched = ctx.emit_val(
                texel_vec_ty,
                InstructionKind::TextureRead {
                    texture: Operand::Value(tex_val),
                    coordinate: icoord,
                    array_index,
                    lod: ilod,
                    sample: None,
                },
            );
            let final_val = ctx.convert_to_type(fetched, &ir_ty, tex_type.signed)?;
            ctx.val_map.insert(res, LoweredVal::Scalar(final_val));
            return Ok(());
        }

        // In non-fragment stages, Vulkan requires explicit LOD (OpImageSampleImplicitLod is invalid).
        if ctx.desc.stage != Stage::Fragment && lod.is_none() && gradient.is_none() {
            lod = Some(Operand::f32(0.0));
        }

        let samp_val = match samp {
            ResolvedSampler::Param(v) => v,
            ResolvedSampler::Inline { sampler, .. } => ctx.get_or_add_inline_sampler(sampler),
        };

        let texel_vec_ty = Type::Vector {
            element: tex_type.texel.clone(),
            lanes: 4,
        };
        let bias_opt = if lod.is_none() && ctx.desc.stage == Stage::Fragment {
            bias
        } else {
            None
        };
        let sampled = ctx.emit_val(
            texel_vec_ty,
            InstructionKind::TextureSample {
                texture: Operand::Value(tex_val),
                sampler: Operand::Value(samp_val),
                coordinate: uv,
                array_index,
                offset,
                lod,
                gradient,
                bias: bias_opt,
                gather: None,
                compare: None,
            },
        );
        let final_val = ctx.convert_to_type(sampled, &ir_ty, tex_type.signed)?;
        ctx.val_map.insert(res, LoweredVal::Scalar(final_val));
        return Ok(());
    }

    if rest == "gather_2d_f" {
        let res = result.unwrap();
        let ir_ty = llvm_ty_to_ir(ctx.psb, ret_ty)?;
        let (tex_val, tex_type) = resolve_tex_handle(ctx, &args[0])?;
        let samp_val = match resolve_sampler_handle(ctx, &args[1])? {
            ResolvedSampler::Param(v) => v,
            ResolvedSampler::Inline { sampler, .. } => ctx.get_or_add_inline_sampler(sampler),
        };
        let uv = ctx.lower_scalar_operand(&args[2])?;
        let off = ctx.lower_scalar_operand(&args[3])?;
        let off_opt = if is_zero_const_vec(&off) { None } else { Some(off) };
        let comp = args[4]
            .as_const()
            .and_then(Constant::as_u128)
            .unwrap_or(0) as u32;
        let texel_vec_ty = Type::Vector {
            element: tex_type.texel.clone(),
            lanes: 4,
        };
        let gathered = ctx.emit_val(
            texel_vec_ty,
            InstructionKind::TextureSample {
                texture: Operand::Value(tex_val),
                sampler: Operand::Value(samp_val),
                coordinate: uv,
                array_index: None,
                offset: off_opt,
                lod: None,
                gradient: None,
                bias: None,
                gather: Some(comp),
                compare: None,
            },
        );
        let final_val = ctx.convert_to_type(gathered, &ir_ty, tex_type.signed)?;
        ctx.val_map.insert(res, LoweredVal::Scalar(final_val));
        return Ok(());
    }

    if rest.starts_with("read_") {
        let res = result.unwrap();
        let ir_ty = llvm_ty_to_ir(ctx.psb, ret_ty)?;
        let (tex_val, tex_type) = resolve_tex_handle(ctx, &args[0])?;
        let coord = ctx.lower_scalar_operand(&args[1])?;
        let lod = ctx.lower_scalar_operand(&args[2])?;
        let texel_vec_ty = Type::Vector {
            element: tex_type.texel.clone(),
            lanes: 4,
        };
        let fetched = ctx.emit_val(
            texel_vec_ty,
            InstructionKind::TextureRead {
                texture: Operand::Value(tex_val),
                coordinate: coord,
                array_index: None,
                lod: Some(lod),
                sample: None,
            },
        );
        let final_val = ctx.convert_to_type(fetched, &ir_ty, tex_type.signed)?;
        ctx.val_map.insert(res, LoweredVal::Scalar(final_val));
        return Ok(());
    }

    if rest.starts_with("write_") {
        let (tex_val, _) = resolve_tex_handle(ctx, &args[0])?;
        let coord = ctx.lower_scalar_operand(&args[1])?;
        let val = ctx.lower_scalar_operand(&args[2])?;
        ctx.emit(
            None,
            InstructionKind::TextureWrite {
                texture: Operand::Value(tex_val),
                coordinate: coord,
                array_index: None,
                value: val,
            },
        );
        return Ok(());
    }

    Err(lower_err(format!("unsupported __rosemary_tex_{rest}")))
}

fn lower_llvm_intrinsic(
    ctx: &mut LowerCtx<'_>,
    result: Option<PValueId>,
    rest: &str,
    ret_ty: TypeId,
    args: &[POperand],
) -> Result<(), TranslateError> {
    // `llvm.memcpy.p0.p0.i64(dst, src, len, isvolatile)`
    if rest.starts_with("memcpy.") {
        let dst = ctx.lower_ptr_operand(&args[0])?;
        let src = ctx.lower_ptr_operand(&args[1])?;
        let len = args[2]
            .as_const()
            .and_then(Constant::as_u128)
            .ok_or_else(|| lower_err("llvm.memcpy with non-constant length is unsupported"))?
            as usize;
        let words = len / 4;
        let rem = len % 4;
        for w in 0..words {
            let delta = ByteOff::Const((w * 4) as i64);
            let s_off = ctx.add_byte_offset(src.offset.clone(), delta.clone());
            let d_off = ctx.add_byte_offset(dst.offset.clone(), delta);
            let s_loc = PtrLoc {
                base: src.base.clone(),
                offset: s_off,
            };
            let d_loc = PtrLoc {
                base: dst.base.clone(),
                offset: d_off,
            };
            let w_val = match &s_loc.offset {
                ByteOff::Const(c) if *c >= 0 && (*c % 4) == 0 => {
                    ctx.load_u32_word(&s_loc.base, Operand::u32((*c / 4) as u32))?
                }
                _ => {
                    let u32_off = ctx.byte_off_to_u32(&s_loc.offset);
                    let widx = ctx.emit_val(
                        Type::u32(),
                        InstructionKind::IntegerBinary {
                            op: IntegerBinaryOp::ShiftRightLogical,
                            lhs: u32_off,
                            rhs: Operand::u32(2),
                        },
                    );
                    ctx.load_u32_word(&s_loc.base, widx)?
                }
            };
            let d_widx = match &d_loc.offset {
                ByteOff::Const(c) if *c >= 0 && (*c % 4) == 0 => Operand::u32((*c / 4) as u32),
                _ => {
                    let u32_off = ctx.byte_off_to_u32(&d_loc.offset);
                    ctx.emit_val(
                        Type::u32(),
                        InstructionKind::IntegerBinary {
                            op: IntegerBinaryOp::ShiftRightLogical,
                            lhs: u32_off,
                            rhs: Operand::u32(2),
                        },
                    )
                }
            };
            ctx.store_u32_word(&d_loc.base, d_widx, w_val)?;
        }
        if rem > 0 {
            let i8_ty = ctx
                .psb
                .types
                .iter()
                .position(|t| *t == crate::llvm_psb::ir::LlvmType::Integer(8));
            if let Some(tid) = i8_ty {
                let tid = TypeId(tid as u32);
                for b in 0..rem {
                    let delta = ByteOff::Const((words * 4 + b) as i64);
                    let s_off = ctx.add_byte_offset(src.offset.clone(), delta.clone());
                    let d_off = ctx.add_byte_offset(dst.offset.clone(), delta);
                    let byte = ctx.load_typed(
                        tid,
                        &PtrLoc {
                            base: src.base.clone(),
                            offset: s_off,
                        },
                    )?;
                    ctx.store_typed(
                        tid,
                        &PtrLoc {
                            base: dst.base.clone(),
                            offset: d_off,
                        },
                        byte,
                    )?;
                }
            }
        }
        return Ok(());
    }

    // `llvm.memset.p0.i64(dst, val, len, isvolatile)`
    if rest.starts_with("memset.") {
        let dst = ctx.lower_ptr_operand(&args[0])?;
        let byte_val = args[1]
            .as_const()
            .and_then(Constant::as_u128)
            .unwrap_or(0) as u8;
        let len = args[2]
            .as_const()
            .and_then(Constant::as_u128)
            .ok_or_else(|| lower_err("llvm.memset with non-constant length is unsupported"))?
            as usize;
        let word_fill = u32::from_le_bytes([byte_val; 4]);
        let words = len.div_ceil(4);
        for w in 0..words {
            let d_off = ctx.add_byte_offset(dst.offset.clone(), ByteOff::Const((w * 4) as i64));
            let d_widx = match &d_off {
                ByteOff::Const(c) => Operand::u32((*c / 4) as u32),
                ByteOff::Dyn(d) => ctx.emit_val(
                    Type::u32(),
                    InstructionKind::IntegerBinary {
                        op: IntegerBinaryOp::ShiftRightLogical,
                        lhs: d.clone(),
                        rhs: Operand::u32(2),
                    },
                ),
            };
            ctx.store_u32_word(&dst.base, d_widx, Operand::u32(word_fill))?;
        }
        return Ok(());
    }

    let res = result.ok_or_else(|| lower_err(format!("unexpected void intrinsic llvm.{rest}")))?;
    let ir_ty = llvm_ty_to_ir(ctx.psb, ret_ty)?;

    let out = if rest.starts_with("fmuladd.") || rest.starts_with("fma.") {
        let a = ctx.lower_scalar_operand(&args[0])?;
        let b = ctx.lower_scalar_operand(&args[1])?;
        let c = ctx.lower_scalar_operand(&args[2])?;
        ctx.emit_val(
            ir_ty,
            InstructionKind::FloatFma {
                first: a,
                second: b,
                addend: c,
            },
        )
    } else if rest.starts_with("fabs.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Absolute, &args[0])?
    } else if rest.starts_with("sqrt.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Sqrt, &args[0])?
    } else if rest.starts_with("sin.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Sin, &args[0])?
    } else if rest.starts_with("cos.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Cos, &args[0])?
    } else if rest.starts_with("exp.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Exp, &args[0])?
    } else if rest.starts_with("exp2.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Exp2, &args[0])?
    } else if rest.starts_with("log.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Log, &args[0])?
    } else if rest.starts_with("log2.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Log2, &args[0])?
    } else if rest.starts_with("floor.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Floor, &args[0])?
    } else if rest.starts_with("ceil.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Ceil, &args[0])?
    } else if rest.starts_with("trunc.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Truncate, &args[0])?
    } else if rest.starts_with("round.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::Round, &args[0])?
    } else if rest.starts_with("rint.") || rest.starts_with("nearbyint.") || rest.starts_with("roundeven.") {
        emit_fu(ctx, ir_ty, FloatUnaryOp::RoundEven, &args[0])?
    } else if rest.starts_with("minnum.") || rest.starts_with("minimum.") {
        emit_fb(ctx, ir_ty, FloatBinaryOp::Minimum, &args[0], &args[1])?
    } else if rest.starts_with("maxnum.") || rest.starts_with("maximum.") {
        emit_fb(ctx, ir_ty, FloatBinaryOp::Maximum, &args[0], &args[1])?
    } else if rest.starts_with("pow.") {
        emit_fb(ctx, ir_ty, FloatBinaryOp::Power, &args[0], &args[1])?
    } else if rest.starts_with("smin.") {
        emit_ib(ctx, ir_ty, IntegerBinaryOp::MinimumSigned, &args[0], &args[1])?
    } else if rest.starts_with("smax.") {
        emit_ib(ctx, ir_ty, IntegerBinaryOp::MaximumSigned, &args[0], &args[1])?
    } else if rest.starts_with("umin.") {
        emit_ib(ctx, ir_ty, IntegerBinaryOp::MinimumUnsigned, &args[0], &args[1])?
    } else if rest.starts_with("umax.") {
        emit_ib(ctx, ir_ty, IntegerBinaryOp::MaximumUnsigned, &args[0], &args[1])?
    } else if rest.starts_with("abs.") {
        let a = ctx.lower_scalar_operand(&args[0])?;
        ctx.emit_val(
            ir_ty,
            InstructionKind::IntegerUnary {
                op: IntegerUnaryOp::AbsoluteSigned,
                value: a,
            },
        )
    } else if rest.starts_with("ctlz.") {
        let a = ctx.lower_scalar_operand(&args[0])?;
        ctx.emit_val(
            ir_ty,
            InstructionKind::IntegerUnary {
                op: IntegerUnaryOp::CountLeadingZeros,
                value: a,
            },
        )
    } else if rest.starts_with("cttz.") {
        let a = ctx.lower_scalar_operand(&args[0])?;
        ctx.emit_val(
            ir_ty,
            InstructionKind::IntegerUnary {
                op: IntegerUnaryOp::CountTrailingZeros,
                value: a,
            },
        )
    } else if rest.starts_with("ctpop.") {
        let a = ctx.lower_scalar_operand(&args[0])?;
        ctx.emit_val(
            ir_ty,
            InstructionKind::IntegerUnary {
                op: IntegerUnaryOp::PopulationCount,
                value: a,
            },
        )
    } else if rest.starts_with("copysign.") {
        let mag = ctx.lower_scalar_operand(&args[0])?;
        let sgn = ctx.lower_scalar_operand(&args[1])?;
        let u32_ty = match &ir_ty {
            Type::Vector { lanes, .. } => Type::Vector {
                element: Box::new(Type::u32()),
                lanes: *lanes,
            },
            _ => Type::u32(),
        };
        let mag_u = ctx.emit_val(
            u32_ty.clone(),
            InstructionKind::Convert {
                op: ConvertOp::Bitcast,
                value: mag,
            },
        );
        let sgn_u = ctx.emit_val(
            u32_ty.clone(),
            InstructionKind::Convert {
                op: ConvertOp::Bitcast,
                value: sgn,
            },
        );
        let splat = |v: u32| match &u32_ty {
            Type::Vector { lanes, .. } => Operand::Composite {
                ty: u32_ty.clone(),
                elements: vec![Operand::u32(v); usize::from(*lanes)],
            },
            _ => Operand::u32(v),
        };
        let lo = ctx.emit_val(
            u32_ty.clone(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::And,
                lhs: mag_u,
                rhs: splat(0x7fff_ffff),
            },
        );
        let hi = ctx.emit_val(
            u32_ty.clone(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::And,
                lhs: sgn_u,
                rhs: splat(0x8000_0000),
            },
        );
        let comb = ctx.emit_val(
            u32_ty,
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::Or,
                lhs: lo,
                rhs: hi,
            },
        );
        ctx.emit_val(
            ir_ty,
            InstructionKind::Convert {
                op: ConvertOp::Bitcast,
                value: comb,
            },
        )
    } else if rest.starts_with("fshl.") || rest.starts_with("fshr.") {
        let is_left = rest.starts_with("fshl.");
        let a = ctx.lower_scalar_operand(&args[0])?;
        let b = ctx.lower_scalar_operand(&args[1])?;
        let c = ctx.lower_scalar_operand(&args[2])?;
        let sh = ctx.emit_val(
            ir_ty.clone(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::And,
                lhs: c,
                rhs: Operand::Integer {
                    ty: ir_ty.clone(),
                    value: 31,
                },
            },
        );
        let inv = ctx.emit_val(
            ir_ty.clone(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::Subtract,
                lhs: Operand::Integer {
                    ty: ir_ty.clone(),
                    value: 32,
                },
                rhs: sh.clone(),
            },
        );
        let inv_m = ctx.emit_val(
            ir_ty.clone(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::And,
                lhs: inv,
                rhs: Operand::Integer {
                    ty: ir_ty.clone(),
                    value: 31,
                },
            },
        );
        let is_zero = ctx.emit_val(
            Type::Bool,
            InstructionKind::IntegerCompare {
                predicate: IntegerPredicate::Equal,
                lhs: sh.clone(),
                rhs: zero_operand(&ir_ty),
            },
        );
        let (p1, p2) = if is_left {
            let l = ctx.emit_val(
                ir_ty.clone(),
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::ShiftLeft,
                    lhs: a.clone(),
                    rhs: sh,
                },
            );
            let r = ctx.emit_val(
                ir_ty.clone(),
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::ShiftRightLogical,
                    lhs: b,
                    rhs: inv_m,
                },
            );
            (a, ctx.emit_val(
                ir_ty.clone(),
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::Or,
                    lhs: l,
                    rhs: r,
                },
            ))
        } else {
            let r = ctx.emit_val(
                ir_ty.clone(),
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::ShiftRightLogical,
                    lhs: b.clone(),
                    rhs: sh,
                },
            );
            let l = ctx.emit_val(
                ir_ty.clone(),
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::ShiftLeft,
                    lhs: a,
                    rhs: inv_m,
                },
            );
            (b, ctx.emit_val(
                ir_ty.clone(),
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::Or,
                    lhs: l,
                    rhs: r,
                },
            ))
        };
        ctx.emit_val(
            ir_ty,
            InstructionKind::Select {
                condition: is_zero,
                on_true: p1,
                on_false: p2,
            },
        )
    } else if rest.starts_with("usub.sat.") {
        let a = ctx.lower_scalar_operand(&args[0])?;
        let b = ctx.lower_scalar_operand(&args[1])?;
        let gt = ctx.emit_val(
            Type::Bool,
            InstructionKind::IntegerCompare {
                predicate: IntegerPredicate::UnsignedGreaterThan,
                lhs: a.clone(),
                rhs: b.clone(),
            },
        );
        let diff = ctx.emit_val(
            ir_ty.clone(),
            InstructionKind::IntegerBinary {
                op: IntegerBinaryOp::Subtract,
                lhs: a,
                rhs: b,
            },
        );
        let z = zero_operand(&ir_ty);
        ctx.emit_val(
            ir_ty,
            InstructionKind::Select {
                condition: gt,
                on_true: diff,
                on_false: z,
            },
        )
    } else if rest.starts_with("vector.reduce.") {
        let vec = ctx.lower_scalar_operand(&args[0])?;
        let Type::Vector { element, lanes } = ctx.operand_ty(&vec) else {
            return Err(lower_err("vector.reduce on non-vector"));
        };
        let mut acc = ctx.emit_val(
            (*element).clone(),
            InstructionKind::CompositeExtract {
                composite: vec.clone(),
                index: 0,
            },
        );
        for lane in 1..lanes {
            let el = ctx.emit_val(
                (*element).clone(),
                InstructionKind::CompositeExtract {
                    composite: vec.clone(),
                    index: u32::from(lane),
                },
            );
            let kind = if rest.starts_with("vector.reduce.and.") {
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::And,
                    lhs: acc,
                    rhs: el,
                }
            } else if rest.starts_with("vector.reduce.or.") {
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::Or,
                    lhs: acc,
                    rhs: el,
                }
            } else if rest.starts_with("vector.reduce.add.") {
                InstructionKind::IntegerBinary {
                    op: IntegerBinaryOp::Add,
                    lhs: acc,
                    rhs: el,
                }
            } else if rest.starts_with("vector.reduce.fadd.") {
                InstructionKind::FloatBinary {
                    op: FloatBinaryOp::Add,
                    lhs: acc,
                    rhs: el,
                }
            } else {
                return Err(lower_err(format!("unsupported llvm.{rest}")));
            };
            acc = ctx.emit_val((*element).clone(), kind);
        }
        acc
    } else {
        return Err(lower_err(format!("unsupported LLVM intrinsic llvm.{rest}")));
    };

    ctx.val_map.insert(res, LoweredVal::Scalar(out));
    Ok(())
}

fn emit_ib(
    ctx: &mut LowerCtx<'_>,
    ir_ty: Type,
    op: IntegerBinaryOp,
    a: &POperand,
    b: &POperand,
) -> Result<Operand, TranslateError> {
    let lhs = ctx.lower_scalar_operand(a)?;
    let rhs = ctx.lower_scalar_operand(b)?;
    Ok(ctx.emit_val(ir_ty, InstructionKind::IntegerBinary { op, lhs, rhs }))
}
