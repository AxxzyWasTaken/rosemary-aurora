//! Opaque-pointer LLVM 22 bitcode decoder built on `llvm-bitcode` 0.4.2
//! (zero `libLLVM` dependency).

use std::collections::HashMap;

use llvm_bitcode::Bitcode;
use llvm_bitcode::bitcode::{BitcodeElement, Block as BitcodeBlock, Payload, Record};

use super::ir::{
    AtomicOrdering, AtomicRmwOp, BasicBlock, BinOp, BlockId, Callee, CastOp, Constant, FCmpPred,
    FuncId, GlobalId, GlobalVar, ICmpPred, Inst, InstKind, LlvmType, Operand, Param, ParamAttrs,
    PsbFunction, PsbFunctionConstant, PsbModule, Terminator, TypeId, UnOp, ValueId,
};
use crate::{Diagnostic, Phase, TranslateError};

// Block IDs (`LLVMBitCodes.h`)
const MODULE_BLOCK_ID: u32 = 8;
const PARAMATTR_BLOCK_ID: u32 = 9;
const PARAMATTR_GROUP_BLOCK_ID: u32 = 10;
const CONSTANTS_BLOCK_ID: u32 = 11;
const FUNCTION_BLOCK_ID: u32 = 12;
const VALUE_SYMTAB_BLOCK_ID: u32 = 14;
const TYPE_BLOCK_ID_NEW: u32 = 17;
const STRTAB_BLOCK_ID: u32 = 23;

// Paramattr record codes & attribute kind IDs (`LLVMBitCodes.h`)
const PARAMATTR_CODE_ENTRY_OLD: u64 = 1;
const PARAMATTR_CODE_ENTRY: u64 = 2;
const PARAMATTR_GRP_CODE_ENTRY: u64 = 3;
const ATTR_KIND_ALIGNMENT: u64 = 1;
const ATTR_KIND_NO_ALIAS: u64 = 9;
const ATTR_KIND_NO_INLINE: u64 = 14;
const ATTR_KIND_READ_NONE: u64 = 20;
const ATTR_KIND_READ_ONLY: u64 = 21;

// Module record codes
const MODULE_CODE_VERSION: u64 = 1;
const MODULE_CODE_TRIPLE: u64 = 2;
const MODULE_CODE_DATALAYOUT: u64 = 3;
const MODULE_CODE_SECTIONNAME: u64 = 5;
const MODULE_CODE_GLOBALVAR: u64 = 7;
const MODULE_CODE_FUNCTION: u64 = 8;
const MODULE_CODE_ALIAS_OLD: u64 = 9;
const MODULE_CODE_ALIAS: u64 = 14;
const MODULE_CODE_IFUNC: u64 = 18;

// Type record codes
const TYPE_CODE_NUMENTRY: u64 = 1;
const TYPE_CODE_VOID: u64 = 2;
const TYPE_CODE_FLOAT: u64 = 3;
const TYPE_CODE_DOUBLE: u64 = 4;
const TYPE_CODE_LABEL: u64 = 5;
const TYPE_CODE_OPAQUE: u64 = 6;
const TYPE_CODE_INTEGER: u64 = 7;
const TYPE_CODE_POINTER: u64 = 8;
const TYPE_CODE_FUNCTION_OLD: u64 = 9;
const TYPE_CODE_HALF: u64 = 10;
const TYPE_CODE_ARRAY: u64 = 11;
const TYPE_CODE_VECTOR: u64 = 12;
const TYPE_CODE_METADATA: u64 = 16;
const TYPE_CODE_STRUCT_ANON: u64 = 18;
const TYPE_CODE_STRUCT_NAME: u64 = 19;
const TYPE_CODE_STRUCT_NAMED: u64 = 20;
const TYPE_CODE_FUNCTION: u64 = 21;
const TYPE_CODE_TOKEN: u64 = 22;
const TYPE_CODE_BFLOAT: u64 = 23;
const TYPE_CODE_OPAQUE_POINTER: u64 = 25;

// Constants record codes
const CST_CODE_SETTYPE: u64 = 1;
const CST_CODE_NULL: u64 = 2;
const CST_CODE_UNDEF: u64 = 3;
const CST_CODE_INTEGER: u64 = 4;
const CST_CODE_WIDE_INTEGER: u64 = 5;
const CST_CODE_FLOAT: u64 = 6;
const CST_CODE_AGGREGATE: u64 = 7;
const CST_CODE_STRING: u64 = 8;
const CST_CODE_CSTRING: u64 = 9;
const CST_CODE_CE_BINOP: u64 = 10;
const CST_CODE_CE_CAST: u64 = 11;
const CST_CODE_CE_GEP_OLD: u64 = 12;
const CST_CODE_CE_INBOUNDS_GEP: u64 = 20;
const CST_CODE_DATA: u64 = 22;
const CST_CODE_CE_UNOP: u64 = 25;
const CST_CODE_POISON: u64 = 26;
const CST_CODE_CE_GEP_WITH_INRANGE: u64 = 31;
const CST_CODE_CE_GEP: u64 = 32;

// Function body record codes
const FUNC_CODE_DECLAREBLOCKS: u64 = 1;
const FUNC_CODE_INST_BINOP: u64 = 2;
const FUNC_CODE_INST_CAST: u64 = 3;
const FUNC_CODE_INST_SELECT: u64 = 5;
const FUNC_CODE_INST_EXTRACTELT: u64 = 6;
const FUNC_CODE_INST_INSERTELT: u64 = 7;
const FUNC_CODE_INST_SHUFFLEVEC: u64 = 8;
const FUNC_CODE_INST_CMP: u64 = 9;
const FUNC_CODE_INST_RET: u64 = 10;
const FUNC_CODE_INST_BR: u64 = 11;
const FUNC_CODE_INST_SWITCH: u64 = 12;
const FUNC_CODE_INST_UNREACHABLE: u64 = 15;
const FUNC_CODE_INST_PHI: u64 = 16;
const FUNC_CODE_INST_ALLOCA: u64 = 19;
const FUNC_CODE_INST_LOAD: u64 = 20;
const FUNC_CODE_INST_EXTRACTVAL: u64 = 26;
const FUNC_CODE_INST_INSERTVAL: u64 = 27;
const FUNC_CODE_INST_CMP2: u64 = 28;
const FUNC_CODE_INST_VSELECT: u64 = 29;
const FUNC_CODE_DEBUG_LOC_AGAIN: u64 = 33;
const FUNC_CODE_INST_CALL: u64 = 34;
const FUNC_CODE_DEBUG_LOC: u64 = 35;
const FUNC_CODE_INST_FENCE: u64 = 36;
const FUNC_CODE_INST_LOADATOMIC: u64 = 41;
const FUNC_CODE_INST_GEP: u64 = 43;
const FUNC_CODE_INST_STORE: u64 = 44;
const FUNC_CODE_INST_STOREATOMIC: u64 = 45;
const FUNC_CODE_INST_CMPXCHG: u64 = 46;
const FUNC_CODE_OPERAND_BUNDLE: u64 = 55;
const FUNC_CODE_INST_UNOP: u64 = 56;
const FUNC_CODE_INST_FREEZE: u64 = 58;
const FUNC_CODE_INST_ATOMICRMW: u64 = 59;
const FUNC_CODE_DEBUG_RECORD_VALUE: u64 = 61;
const FUNC_CODE_DEBUG_RECORD_DECLARE: u64 = 62;
const FUNC_CODE_DEBUG_RECORD_ASSIGN: u64 = 63;
const FUNC_CODE_DEBUG_RECORD_VALUE_SIMPLE: u64 = 64;
const FUNC_CODE_DEBUG_RECORD_LABEL: u64 = 65;
const FUNC_CODE_DEBUG_RECORD_DECLARE_VALUE: u64 = 66;

fn err(msg: impl Into<String>) -> TranslateError {
    TranslateError::one(Diagnostic::new(Phase::AirSemantics, msg))
}

/// Decode an LLVM bitcode buffer (supporting LLVM 22 opaque pointers) into a
/// [`PsbModule`].
pub fn decode_bitcode(bytes: &[u8]) -> Result<PsbModule, TranslateError> {
    let bitcode = Bitcode::new(bytes).map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("invalid LLVM bitcode: {e}"),
        ))
    })?;
    decode_parsed_bitcode(&bitcode)
}

#[derive(Clone, Debug)]
enum RawConst {
    Resolved(Constant),
    Aggregate {
        ty: TypeId,
        elem_ids: Vec<usize>,
    },
    CeBinOp {
        ty: TypeId,
        op_code: u64,
        lhs_id: usize,
        rhs_id: usize,
    },
    CeUnOp {
        ty: TypeId,
        op_code: u64,
        val_id: usize,
    },
    CeCast {
        ty: TypeId,
        op_code: u64,
        val_id: usize,
    },
    CeGep {
        ty: TypeId,
        elem_ty: TypeId,
        inbounds: bool,
        base_id: usize,
        idx_ids: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
struct ValueSlot {
    ty: TypeId,
    operand: Option<Operand>,
    raw_const: Option<RawConst>,
}

fn decode_parsed_bitcode(bitcode: &Bitcode) -> Result<PsbModule, TranslateError> {
    let module_block = find_child_block(&bitcode.elements, MODULE_BLOCK_ID)
        .ok_or_else(|| err("LLVM bitcode has no MODULE_BLOCK"))?;

    let strtab = find_descendant_block(&bitcode.elements, STRTAB_BLOCK_ID)
        .and_then(|b| first_record_payload(b, 1))
        .map(payload_to_bytes);

    let version = module_block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_record)
        .find(|r| r.id == MODULE_CODE_VERSION)
        .and_then(|r| record_fields(r).first().copied())
        .unwrap_or(0);
    if version > 2 {
        return Err(err(format!("unsupported LLVM module version {version}")));
    }
    let relative = version >= 1;
    let strtab_prefix = if version >= 2 { 2usize } else { 0usize };

    let mut triple = String::new();
    let mut datalayout = String::new();
    let mut sections: Vec<String> = Vec::new();
    for rec in module_block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_record)
    {
        match rec.id {
            MODULE_CODE_TRIPLE => triple = record_to_string(rec),
            MODULE_CODE_DATALAYOUT => datalayout = record_to_string(rec),
            MODULE_CODE_SECTIONNAME => sections.push(record_to_string(rec)),
            _ => {}
        }
    }

    let type_block = find_child_block(&module_block.elements, TYPE_BLOCK_ID_NEW)
        .ok_or_else(|| err("LLVM module has no TYPE_BLOCK"))?;
    let mut types = decode_type_table(type_block)?;

    let symtab_names = decode_module_symtab(module_block, strtab.as_deref());
    let param_attr_lists = decode_param_attrs(module_block);

    let mut module = PsbModule {
        triple,
        datalayout,
        types: Vec::new(),
        globals: Vec::new(),
        functions: Vec::new(),
        function_constants: Vec::new(),
    };
    module.types = std::mem::take(&mut types);

    let mut mod_values: Vec<ValueSlot> = Vec::new();
    let mut pending_global_inits: Vec<(GlobalId, usize)> = Vec::new();
    let mut defined_func_ids: Vec<FuncId> = Vec::new();

    for rec in module_block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_record)
    {
        match rec.id {
            MODULE_CODE_GLOBALVAR => {
                let fields = record_fields(rec);
                let val_id = mod_values.len();
                let name = resolve_module_name(
                    &fields,
                    val_id,
                    strtab_prefix,
                    strtab.as_deref(),
                    &symtab_names,
                );
                let raw_ty = *fields
                    .get(strtab_prefix)
                    .ok_or_else(|| err("GLOBALVAR missing type field"))?
                    as usize;
                let flags = fields.get(strtab_prefix + 1).copied().unwrap_or(0);
                let init_id = fields.get(strtab_prefix + 2).copied().unwrap_or(0) as usize;
                let section_idx = fields.get(strtab_prefix + 5).copied().unwrap_or(0) as usize;
                let section = section_idx
                    .checked_sub(1)
                    .and_then(|i| sections.get(i).cloned());

                let is_const = (flags & 1) != 0;
                let explicit_type = (flags & 2) != 0;
                let (value_ty, addrspace) = if explicit_type {
                    (TypeId(raw_ty as u32), (flags >> 2) as u32)
                } else {
                    let as_id = module
                        .types
                        .get(raw_ty)
                        .and_then(LlvmType::pointer_addrspace)
                        .unwrap_or(0);
                    (TypeId(raw_ty as u32), as_id)
                };
                let ptr_ty = module.get_or_intern_type(LlvmType::Pointer { addrspace });

                let gid = GlobalId(module.globals.len() as u32);
                module.globals.push(GlobalVar {
                    id: gid,
                    name,
                    value_ty,
                    ptr_ty,
                    addrspace,
                    is_const,
                    is_external: init_id == 0,
                    initializer: None,
                    section,
                });
                if init_id > 0 {
                    pending_global_inits.push((gid, init_id - 1));
                }
                let c = Constant::GlobalRef {
                    global: gid,
                    ty: ptr_ty,
                };
                mod_values.push(ValueSlot {
                    ty: ptr_ty,
                    operand: Some(Operand::Const(c.clone())),
                    raw_const: Some(RawConst::Resolved(c)),
                });
            }
            MODULE_CODE_FUNCTION => {
                let fields = record_fields(rec);
                let val_id = mod_values.len();
                let name = resolve_module_name(
                    &fields,
                    val_id,
                    strtab_prefix,
                    strtab.as_deref(),
                    &symtab_names,
                );
                let fn_ty_idx = *fields
                    .get(strtab_prefix)
                    .ok_or_else(|| err("FUNCTION missing type field"))?
                    as usize;
                let fn_ty = TypeId(fn_ty_idx as u32);
                let is_proto = fields.get(strtab_prefix + 2).copied().unwrap_or(0) != 0;
                let param_attr_idx = fields.get(strtab_prefix + 4).copied().unwrap_or(0) as usize;
                let fn_param_attrs = param_attr_idx
                    .checked_sub(1)
                    .and_then(|i| param_attr_lists.get(i));
                let addrspace = fields.get(strtab_prefix + 11).copied().unwrap_or(0) as u32;
                let ptr_ty = module.get_or_intern_type(LlvmType::Pointer { addrspace });

                let (ret_ty, param_tys) = match module.types.get(fn_ty_idx) {
                    Some(LlvmType::Function { ret, params, .. }) => (*ret, params.clone()),
                    other => {
                        return Err(err(format!(
                            "FUNCTION {name} type {fn_ty_idx} is not a function type: {other:?}"
                        )));
                    }
                };

                let fid = FuncId(module.functions.len() as u32);
                let mut values = Vec::with_capacity(param_tys.len());
                let mut params = Vec::with_capacity(param_tys.len());
                for (pi, &pty) in param_tys.iter().enumerate() {
                    let vid = ValueId(pi as u32);
                    values.push(pty);
                    let attrs = fn_param_attrs
                        .and_then(|a| a.params.get(&(pi as u32)).copied())
                        .unwrap_or_default();
                    params.push(Param {
                        value: vid,
                        ty: pty,
                        attrs,
                    });
                }

                module.functions.push(PsbFunction {
                    id: fid,
                    name,
                    fn_ty,
                    ret_ty,
                    params,
                    is_declaration: is_proto,
                    is_kernel: false,
                    is_noinline: fn_param_attrs.is_some_and(|a| a.fn_noinline),
                    values,
                    blocks: Vec::new(),
                });
                if !is_proto {
                    defined_func_ids.push(fid);
                }
                let c = Constant::FuncRef {
                    func: fid,
                    ty: ptr_ty,
                };
                mod_values.push(ValueSlot {
                    ty: ptr_ty,
                    operand: Some(Operand::Const(c.clone())),
                    raw_const: Some(RawConst::Resolved(c)),
                });
            }
            MODULE_CODE_ALIAS_OLD | MODULE_CODE_ALIAS | MODULE_CODE_IFUNC => {
                return Err(err(format!(
                    "unsupported module alias/ifunc record code {}",
                    rec.id
                )));
            }
            _ => {}
        }
    }

    // Decode module-level CONSTANTS_BLOCKs.
    for block in module_block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_block)
        .filter(|b| b.id == CONSTANTS_BLOCK_ID)
    {
        decode_constants_block(block, &module.types, &mut mod_values)?;
    }

    // Resolve global variable initializers.
    for (gid, init_val_id) in pending_global_inits {
        let init = resolve_constant(&mod_values, &module.types, init_val_id, 0)?;
        module.globals[gid.0 as usize].initializer = Some(init);
    }

    // Mark entry-point kernels from `@llvm.compiler.used` or `@llvm.used`.
    mark_kernels_from_used_globals(&mut module);

    // Extract Metal `[[function_constant(N)]]` metadata from `@llvm.global.annotations`.
    extract_function_constants_from_annotations(&mut module);

    // Decode every defined FUNCTION_BLOCK in order.
    let func_blocks: Vec<&BitcodeBlock> = module_block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_block)
        .filter(|b| b.id == FUNCTION_BLOCK_ID)
        .collect();
    if func_blocks.len() != defined_func_ids.len() {
        return Err(err(format!(
            "defined FUNCTION records ({}) != FUNCTION_BLOCK count ({})",
            defined_func_ids.len(),
            func_blocks.len()
        )));
    }

    for (fid, fblock) in defined_func_ids.into_iter().zip(func_blocks) {
        decode_function_body(
            &mut module,
            fid,
            fblock,
            &mod_values,
            &param_attr_lists,
            relative,
        )?;
    }

    Ok(module)
}

fn mark_kernels_from_used_globals(module: &mut PsbModule) {
    let mut kernel_ids: Vec<FuncId> = Vec::new();
    for g in &module.globals {
        if (g.name == "llvm.compiler.used" || g.name == "llvm.used")
            && let Some(init) = &g.initializer {
                collect_func_refs(init, &mut kernel_ids);
            }
    }
    for fid in kernel_ids {
        module.functions[fid.0 as usize].is_kernel = true;
    }
}

fn collect_func_refs(c: &Constant, out: &mut Vec<FuncId>) {
    match c {
        Constant::FuncRef { func, .. } => out.push(*func),
        Constant::Aggregate { elements, .. } => {
            for e in elements {
                collect_func_refs(e, out);
            }
        }
        Constant::ConstCast { val, .. } => collect_func_refs(val, out),
        _ => {}
    }
}

pub(in crate::llvm_psb) fn constant_to_cstr(c: &Constant) -> Option<String> {
    let mut bytes = Vec::new();
    match c {
        Constant::Bytes { data, .. } => bytes.extend_from_slice(data),
        Constant::Data { elements, .. } => {
            for &e in elements {
                bytes.push(e as u8);
            }
        }
        Constant::Aggregate { elements, .. } => {
            for e in elements {
                if let Some(v) = e.as_u128() {
                    bytes.push(v as u8);
                }
            }
        }
        _ => return None,
    }
    if let Some(nul) = bytes.iter().position(|&b| b == 0) {
        bytes.truncate(nul);
    }
    String::from_utf8(bytes).ok()
}

fn llvm_type_fc_encoding(module: &PsbModule, ty: TypeId) -> Option<String> {
    let scalar = |t: TypeId| -> Option<&'static str> {
        match module.ty(t) {
            LlvmType::Integer(1 | 8) => Some("b"),
            LlvmType::Integer(16) => Some("s"),
            LlvmType::Integer(32) => Some("i"),
            LlvmType::Integer(64) => Some("m"),
            LlvmType::Half => Some("Dh"),
            LlvmType::Float => Some("f"),
            _ => None,
        }
    };
    match module.ty(ty) {
        LlvmType::Vector { elem, lanes } if (2..=4).contains(lanes) => {
            Some(format!("Dv{lanes}_{}", scalar(*elem)?))
        }
        _ => scalar(ty).map(str::to_owned),
    }
}

fn extract_function_constants_from_annotations(module: &mut PsbModule) {
    let mut found = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for g in &module.globals {
        if g.name != "llvm.global.annotations" {
            continue;
        }
        let Some(Constant::Aggregate { elements, .. }) = &g.initializer else {
            continue;
        };
        for entry in elements {
            let Constant::Aggregate {
                elements: fields, ..
            } = entry
            else {
                continue;
            };
            if fields.len() < 2 {
                continue;
            }
            let Some(target_gid) = fields[0].base_global() else {
                continue;
            };
            let Some(annot_gid) = fields[1].base_global() else {
                continue;
            };
            let Some(annot_init) = &module.global(annot_gid).initializer else {
                continue;
            };
            let Some(annot) = constant_to_cstr(annot_init) else {
                continue;
            };
            let index = if annot == "msl:fc" {
                fields
                    .get(4)
                    .and_then(Constant::base_global)
                    .and_then(|args_gid| module.global(args_gid).initializer.as_ref())
                    .and_then(|args_init| match args_init {
                        Constant::Null(_) => Some(0u32),
                        Constant::Int { value, .. } => Some(*value as u32),
                        Constant::Aggregate { elements, .. } => elements
                            .first()
                            .and_then(Constant::as_u128)
                            .map(|v| v as u32),
                        _ => None,
                    })
                    .unwrap_or(0)
            } else if let Some(rest) = annot.strip_prefix("msl:fc:") {
                let Ok(idx) = rest.parse::<u32>() else {
                    continue;
                };
                idx
            } else {
                continue;
            };
            if !seen.insert(target_gid) {
                continue;
            }
            let target = module.global(target_gid);
            let encoding = llvm_type_fc_encoding(module, target.value_ty)
                .unwrap_or_else(|| "i".to_owned());
            found.push(PsbFunctionConstant {
                global: target_gid,
                index,
                name: target.name.clone(),
                value_ty: target.value_ty,
                encoding,
            });
        }
    }
    module.function_constants = found;
}

fn decode_type_table(block: &BitcodeBlock) -> Result<Vec<LlvmType>, TranslateError> {
    let mut types = Vec::new();
    let mut pending_struct_name: Option<String> = None;

    for rec in block.elements.iter().filter_map(BitcodeElement::as_record) {
        let fields = record_fields(rec);
        match rec.id {
            TYPE_CODE_NUMENTRY => {
                if let Some(&n) = fields.first() {
                    types.reserve(n as usize);
                }
            }
            TYPE_CODE_VOID => types.push(LlvmType::Void),
            TYPE_CODE_FLOAT => types.push(LlvmType::Float),
            TYPE_CODE_DOUBLE => types.push(LlvmType::Double),
            TYPE_CODE_HALF => types.push(LlvmType::Half),
            TYPE_CODE_BFLOAT => types.push(LlvmType::Half),
            TYPE_CODE_LABEL => types.push(LlvmType::Label),
            TYPE_CODE_METADATA | TYPE_CODE_TOKEN => types.push(LlvmType::Metadata),
            TYPE_CODE_OPAQUE => {
                let name = pending_struct_name.take().unwrap_or_default();
                types.push(LlvmType::Opaque(name));
            }
            TYPE_CODE_INTEGER => {
                let bits = *fields
                    .first()
                    .ok_or_else(|| err("TYPE_CODE_INTEGER missing width"))?;
                types.push(LlvmType::Integer(bits as u32));
            }
            TYPE_CODE_POINTER => {
                let addrspace = fields.get(1).copied().unwrap_or(0) as u32;
                types.push(LlvmType::Pointer { addrspace });
            }
            TYPE_CODE_OPAQUE_POINTER => {
                let addrspace = fields.first().copied().unwrap_or(0) as u32;
                types.push(LlvmType::Pointer { addrspace });
            }
            TYPE_CODE_ARRAY => {
                if fields.len() < 2 {
                    return Err(err("TYPE_CODE_ARRAY requires 2 fields"));
                }
                types.push(LlvmType::Array {
                    count: fields[0],
                    elem: TypeId(fields[1] as u32),
                });
            }
            TYPE_CODE_VECTOR => {
                if fields.len() < 2 {
                    return Err(err("TYPE_CODE_VECTOR requires 2 fields"));
                }
                types.push(LlvmType::Vector {
                    lanes: fields[0] as u32,
                    elem: TypeId(fields[1] as u32),
                });
            }
            TYPE_CODE_STRUCT_ANON => {
                let packed = fields.first().copied().unwrap_or(0) != 0;
                let elem_tys = fields
                    .get(1..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&id| TypeId(id as u32))
                    .collect();
                types.push(LlvmType::Struct {
                    name: None,
                    fields: elem_tys,
                    packed,
                });
            }
            TYPE_CODE_STRUCT_NAME => {
                pending_struct_name = Some(record_to_string(rec));
            }
            TYPE_CODE_STRUCT_NAMED => {
                let name = pending_struct_name.take();
                let packed = fields.first().copied().unwrap_or(0) != 0;
                let elem_tys = fields
                    .get(1..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&id| TypeId(id as u32))
                    .collect();
                types.push(LlvmType::Struct {
                    name,
                    fields: elem_tys,
                    packed,
                });
            }
            TYPE_CODE_FUNCTION => {
                if fields.len() < 2 {
                    return Err(err("TYPE_CODE_FUNCTION requires at least 2 fields"));
                }
                let vararg = fields[0] != 0;
                let ret = TypeId(fields[1] as u32);
                let params = fields[2..].iter().map(|&id| TypeId(id as u32)).collect();
                types.push(LlvmType::Function {
                    ret,
                    params,
                    vararg,
                });
            }
            TYPE_CODE_FUNCTION_OLD => {
                if fields.len() < 3 {
                    return Err(err("TYPE_CODE_FUNCTION_OLD requires at least 3 fields"));
                }
                let vararg = fields[0] != 0;
                let ret = TypeId(fields[2] as u32);
                let params = fields[3..].iter().map(|&id| TypeId(id as u32)).collect();
                types.push(LlvmType::Function {
                    ret,
                    params,
                    vararg,
                });
            }
            other => {
                return Err(err(format!("unsupported LLVM type record code {other}")));
            }
        }
    }

    Ok(types)
}

fn decode_constants_block(
    block: &BitcodeBlock,
    types: &[LlvmType],
    values: &mut Vec<ValueSlot>,
) -> Result<(), TranslateError> {
    let start = values.len();
    let mut cur_ty: Option<TypeId> = None;

    for rec in block.elements.iter().filter_map(BitcodeElement::as_record) {
        let fields = record_fields(rec);
        if rec.id == CST_CODE_SETTYPE {
            let tid = *fields
                .first()
                .ok_or_else(|| err("CST_CODE_SETTYPE missing type id"))?;
            cur_ty = Some(TypeId(tid as u32));
            continue;
        }
        let ty = cur_ty.ok_or_else(|| err("constant record precedes CST_CODE_SETTYPE"))?;
        let raw = match rec.id {
            CST_CODE_NULL => RawConst::Resolved(Constant::Null(ty)),
            CST_CODE_UNDEF => RawConst::Resolved(Constant::Undef(ty)),
            CST_CODE_POISON => RawConst::Resolved(Constant::Poison(ty)),
            CST_CODE_INTEGER => {
                let raw_val = *fields
                    .first()
                    .ok_or_else(|| err("CST_CODE_INTEGER missing value"))?;
                let signed = decode_sign_rotated(raw_val);
                let resolved = match types[ty.0 as usize] {
                    LlvmType::Vector { elem, lanes } => {
                        let val = mask_int_width(signed as i128 as u128, &types[elem.0 as usize]);
                        Constant::Aggregate {
                            ty,
                            elements: vec![Constant::Int { ty: elem, value: val }; lanes as usize],
                        }
                    }
                    _ => {
                        let val = mask_int_width(signed as i128 as u128, &types[ty.0 as usize]);
                        Constant::Int { ty, value: val }
                    }
                };
                RawConst::Resolved(resolved)
            }
            CST_CODE_WIDE_INTEGER => {
                let mut acc: u128 = 0;
                for (i, &w) in fields.iter().take(2).enumerate() {
                    let word = decode_sign_rotated(w) as u64;
                    acc |= u128::from(word) << (i * 64);
                }
                let resolved = match types[ty.0 as usize] {
                    LlvmType::Vector { elem, lanes } => {
                        let val = mask_int_width(acc, &types[elem.0 as usize]);
                        Constant::Aggregate {
                            ty,
                            elements: vec![Constant::Int { ty: elem, value: val }; lanes as usize],
                        }
                    }
                    _ => {
                        let val = mask_int_width(acc, &types[ty.0 as usize]);
                        Constant::Int { ty, value: val }
                    }
                };
                RawConst::Resolved(resolved)
            }
            CST_CODE_FLOAT => {
                let bits = *fields
                    .first()
                    .ok_or_else(|| err("CST_CODE_FLOAT missing bits"))?;
                let resolved = match types[ty.0 as usize] {
                    LlvmType::Vector { elem, lanes } => Constant::Aggregate {
                        ty,
                        elements: vec![Constant::Float { ty: elem, bits }; lanes as usize],
                    },
                    _ => Constant::Float { ty, bits },
                };
                RawConst::Resolved(resolved)
            }
            CST_CODE_AGGREGATE => RawConst::Aggregate {
                ty,
                elem_ids: fields.iter().map(|&v| v as usize).collect(),
            },
            CST_CODE_STRING => {
                let data: Vec<u8> = fields.iter().map(|&b| b as u8).collect();
                RawConst::Resolved(Constant::Bytes { ty, data })
            }
            CST_CODE_CSTRING => {
                let mut data: Vec<u8> = fields.iter().map(|&b| b as u8).collect();
                data.push(0);
                RawConst::Resolved(Constant::Bytes { ty, data })
            }
            CST_CODE_DATA => RawConst::Resolved(Constant::Data {
                ty,
                elements: fields,
            }),
            CST_CODE_CE_BINOP => {
                if fields.len() < 3 {
                    return Err(err("CST_CODE_CE_BINOP requires 3 fields"));
                }
                RawConst::CeBinOp {
                    ty,
                    op_code: fields[0],
                    lhs_id: fields[1] as usize,
                    rhs_id: fields[2] as usize,
                }
            }
            CST_CODE_CE_UNOP => {
                if fields.len() < 2 {
                    return Err(err("CST_CODE_CE_UNOP requires 2 fields"));
                }
                RawConst::CeUnOp {
                    ty,
                    op_code: fields[0],
                    val_id: fields[1] as usize,
                }
            }
            CST_CODE_CE_CAST => {
                if fields.len() < 3 {
                    return Err(err("CST_CODE_CE_CAST requires 3 fields"));
                }
                RawConst::CeCast {
                    ty,
                    op_code: fields[0],
                    val_id: fields[2] as usize,
                }
            }
            CST_CODE_CE_GEP => {
                // [elem_ty, flags, base_ty, base_val, idx0_ty, idx0_val, ...]
                if fields.len() < 4 || !(fields.len() - 2).is_multiple_of(2) {
                    return Err(err(format!(
                        "malformed CST_CODE_CE_GEP fields: {fields:?}"
                    )));
                }
                let elem_ty = TypeId(fields[0] as u32);
                let inbounds = (fields[1] & 1) != 0;
                let base_id = fields[3] as usize;
                let mut idx_ids = Vec::new();
                for pair in fields[4..].as_chunks::<2>().0 {
                    idx_ids.push(pair[1] as usize);
                }
                RawConst::CeGep {
                    ty,
                    elem_ty,
                    inbounds,
                    base_id,
                    idx_ids,
                }
            }
            CST_CODE_CE_GEP_WITH_INRANGE => {
                // [elem_ty, flags, range_lo, range_hi, base_ty, base_val, idx0_ty, idx0_val, ...]
                if fields.len() < 6 || !(fields.len() - 4).is_multiple_of(2) {
                    return Err(err(format!(
                        "malformed CST_CODE_CE_GEP_WITH_INRANGE fields: {fields:?}"
                    )));
                }
                let elem_ty = TypeId(fields[0] as u32);
                let inbounds = (fields[1] & 1) != 0;
                let base_id = fields[5] as usize;
                let mut idx_ids = Vec::new();
                for pair in fields[6..].as_chunks::<2>().0 {
                    idx_ids.push(pair[1] as usize);
                }
                RawConst::CeGep {
                    ty,
                    elem_ty,
                    inbounds,
                    base_id,
                    idx_ids,
                }
            }
            CST_CODE_CE_GEP_OLD | CST_CODE_CE_INBOUNDS_GEP => {
                let inbounds = rec.id == CST_CODE_CE_INBOUNDS_GEP;
                let (elem_ty, start_pairs) = if fields.len() % 2 == 1 {
                    (TypeId(fields[0] as u32), 1usize)
                } else {
                    (ty, 0usize)
                };
                if fields.len() < start_pairs + 2 {
                    return Err(err("malformed legacy CE_GEP"));
                }
                let base_id = fields[start_pairs + 1] as usize;
                let mut idx_ids = Vec::new();
                for pair in fields[start_pairs + 2..].as_chunks::<2>().0 {
                    idx_ids.push(pair[1] as usize);
                }
                RawConst::CeGep {
                    ty,
                    elem_ty,
                    inbounds,
                    base_id,
                    idx_ids,
                }
            }
            other => {
                return Err(err(format!("unsupported LLVM constant record code {other}")));
            }
        };
        let resolved_op = match &raw {
            RawConst::Resolved(c) => Some(Operand::Const(c.clone())),
            _ => None,
        };
        values.push(ValueSlot {
            ty,
            operand: resolved_op,
            raw_const: Some(raw),
        });
    }

    // Materialize all unresolved composite/expression constants in this block.
    for id in start..values.len() {
        if values[id].operand.is_none() {
            let c = resolve_constant(values, types, id, 0)?;
            values[id].operand = Some(Operand::Const(c.clone()));
            values[id].raw_const = Some(RawConst::Resolved(c));
        }
    }

    Ok(())
}

fn resolve_constant(
    values: &[ValueSlot],
    types: &[LlvmType],
    id: usize,
    depth: usize,
) -> Result<Constant, TranslateError> {
    if depth > 64 {
        return Err(err("cyclic or overly deep LLVM constant expression"));
    }
    let slot = values
        .get(id)
        .ok_or_else(|| err(format!("constant refers to missing value id {id}")))?;
    let raw = slot
        .raw_const
        .as_ref()
        .ok_or_else(|| err(format!("value id {id} is not a constant")))?;
    match raw {
        RawConst::Resolved(c) => Ok(c.clone()),
        RawConst::Aggregate { ty, elem_ids } => {
            let mut elems = Vec::with_capacity(elem_ids.len());
            for &eid in elem_ids {
                elems.push(resolve_constant(values, types, eid, depth + 1)?);
            }
            Ok(Constant::Aggregate {
                ty: *ty,
                elements: elems,
            })
        }
        RawConst::CeBinOp {
            ty,
            op_code,
            lhs_id,
            rhs_id,
        } => {
            let lhs = resolve_constant(values, types, *lhs_id, depth + 1)?;
            let rhs = resolve_constant(values, types, *rhs_id, depth + 1)?;
            let op = decode_binop(*op_code, *ty, types)?;
            Ok(Constant::ConstBinOp {
                ty: *ty,
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        RawConst::CeUnOp {
            ty,
            op_code,
            val_id,
        } => {
            let val = resolve_constant(values, types, *val_id, depth + 1)?;
            let op = decode_unop(*op_code)?;
            Ok(Constant::ConstUnOp {
                ty: *ty,
                op,
                val: Box::new(val),
            })
        }
        RawConst::CeCast {
            ty,
            op_code,
            val_id,
        } => {
            let val = resolve_constant(values, types, *val_id, depth + 1)?;
            let op = decode_cast_op(*op_code)?;
            Ok(Constant::ConstCast {
                ty: *ty,
                op,
                val: Box::new(val),
            })
        }
        RawConst::CeGep {
            ty,
            elem_ty,
            inbounds,
            base_id,
            idx_ids,
        } => {
            let base = resolve_constant(values, types, *base_id, depth + 1)?;
            let mut indices = Vec::with_capacity(idx_ids.len());
            for &iid in idx_ids {
                indices.push(resolve_constant(values, types, iid, depth + 1)?);
            }
            Ok(Constant::ConstGep {
                ty: *ty,
                elem_ty: *elem_ty,
                inbounds: *inbounds,
                base: Box::new(base),
                indices,
            })
        }
    }
}

struct FuncDecoder<'a> {
    module: &'a mut PsbModule,
    fid: FuncId,
    relative: bool,
    values: Vec<ValueSlot>,
    forward_slots: HashMap<usize, (ValueId, TypeId)>,
    phi_fixups: Vec<(usize, usize, Vec<(usize, BlockId)>)>,
}

impl<'a> FuncDecoder<'a> {
    fn resolve_rel_id(&self, encoded: u64) -> usize {
        let next = self.values.len() as u32;
        if self.relative {
            next.wrapping_sub(encoded as u32) as usize
        } else {
            encoded as usize
        }
    }

    fn read_val_type_pair(
        &mut self,
        fields: &[u64],
        idx: &mut usize,
    ) -> Result<(Operand, TypeId), TranslateError> {
        let encoded = *fields
            .get(*idx)
            .ok_or_else(|| err("truncated LLVM instruction operand"))?;
        *idx += 1;
        let id = self.resolve_rel_id(encoded);
        if id < self.values.len() {
            let slot = &self.values[id];
            let op = slot
                .operand
                .clone()
                .ok_or_else(|| err(format!("LLVM value {id} has no operand")))?;
            Ok((op, slot.ty))
        } else {
            let ty_raw = *fields.get(*idx).ok_or_else(|| {
                err(format!(
                    "forward-referenced LLVM operand missing explicit type (fn={}, id={}, values_len={}, encoded={}, idx={}, fields={:?})",
                    self.module.func(self.fid).name,
                    id,
                    self.values.len(),
                    encoded,
                    *idx,
                    fields
                ))
            })?;
            *idx += 1;
            let ty = TypeId(ty_raw as u32);
            let vid = self.reserve_forward(id, ty);
            Ok((Operand::Value(vid), ty))
        }
    }

    fn read_val_with_known_ty(
        &mut self,
        fields: &[u64],
        idx: &mut usize,
        known_ty: TypeId,
    ) -> Result<Operand, TranslateError> {
        let encoded = *fields
            .get(*idx)
            .ok_or_else(|| err("truncated LLVM instruction operand"))?;
        *idx += 1;
        let id = self.resolve_rel_id(encoded);
        if id < self.values.len() {
            let slot = &self.values[id];
            slot.operand
                .clone()
                .ok_or_else(|| err(format!("LLVM value {id} has no operand")))
        } else {
            let vid = self.reserve_forward(id, known_ty);
            Ok(Operand::Value(vid))
        }
    }

    fn read_abs_val(&self, abs_id: usize) -> Result<(Operand, TypeId), TranslateError> {
        let slot = self
            .values
            .get(abs_id)
            .ok_or_else(|| err(format!("absolute value id {abs_id} out of range")))?;
        let op = slot
            .operand
            .clone()
            .ok_or_else(|| err(format!("absolute value id {abs_id} has no operand")))?;
        Ok((op, slot.ty))
    }

    fn reserve_forward(&mut self, llvm_id: usize, ty: TypeId) -> ValueId {
        if let Some(&(vid, _)) = self.forward_slots.get(&llvm_id) {
            return vid;
        }
        let vid = self.module.func_mut(self.fid).alloc_value(ty);
        self.forward_slots.insert(llvm_id, (vid, ty));
        vid
    }

    fn define_value(&mut self, ty: TypeId) -> ValueId {
        let llvm_id = self.values.len();
        let vid = if let Some((existing, _)) = self.forward_slots.remove(&llvm_id) {
            existing
        } else {
            self.module.func_mut(self.fid).alloc_value(ty)
        };
        self.values.push(ValueSlot {
            ty,
            operand: Some(Operand::Value(vid)),
            raw_const: None,
        });
        vid
    }
}

fn decode_function_body(
    module: &mut PsbModule,
    fid: FuncId,
    body: &BitcodeBlock,
    mod_values: &[ValueSlot],
    param_attr_lists: &[DecodedAttrList],
    relative: bool,
) -> Result<(), TranslateError> {
    let mut values = mod_values.to_vec();
    // Append function parameters to the value table.
    let params = module.func(fid).params.clone();
    for p in &params {
        values.push(ValueSlot {
            ty: p.ty,
            operand: Some(Operand::Value(p.value)),
            raw_const: None,
        });
    }
    // Decode function-local CONSTANTS_BLOCK(s).
    for sub in body
        .elements
        .iter()
        .filter_map(BitcodeElement::as_block)
        .filter(|b| b.id == CONSTANTS_BLOCK_ID)
    {
        decode_constants_block(sub, &module.types, &mut values)?;
    }

    let records: Vec<&Record> = body
        .elements
        .iter()
        .filter_map(BitcodeElement::as_record)
        .collect();
    let Some((first, rest)) = records.split_first() else {
        return Err(err(format!(
            "function {} body is empty",
            module.func(fid).name
        )));
    };
    if first.id != FUNC_CODE_DECLAREBLOCKS {
        return Err(err(format!(
            "function {} body does not begin with DECLAREBLOCKS",
            module.func(fid).name
        )));
    }
    let block_count = *record_fields(first)
        .first()
        .ok_or_else(|| err("DECLAREBLOCKS missing count"))? as usize;
    if block_count == 0 {
        return Err(err(format!(
            "function {} declares 0 basic blocks",
            module.func(fid).name
        )));
    }

    let mut dec = FuncDecoder {
        module,
        fid,
        relative,
        values,
        forward_slots: HashMap::new(),
        phi_fixups: Vec::new(),
    };

    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(block_count);
    let mut cur_insts: Vec<Inst> = Vec::new();
    let mut cur_bb: usize = 0;

    for rec in rest {
        // Ignore debug-location / debug-record / operand-bundle annotations.
        match rec.id {
            FUNC_CODE_DEBUG_LOC
            | FUNC_CODE_DEBUG_LOC_AGAIN
            | FUNC_CODE_OPERAND_BUNDLE
            | FUNC_CODE_DEBUG_RECORD_VALUE
            | FUNC_CODE_DEBUG_RECORD_DECLARE
            | FUNC_CODE_DEBUG_RECORD_ASSIGN
            | FUNC_CODE_DEBUG_RECORD_VALUE_SIMPLE
            | FUNC_CODE_DEBUG_RECORD_LABEL
            | FUNC_CODE_DEBUG_RECORD_DECLARE_VALUE => continue,
            _ => {}
        }

        let fields = record_fields(rec);
        let mut idx = 0usize;

        match rec.id {
            FUNC_CODE_INST_BINOP => {
                let (lhs, ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let rhs = dec.read_val_with_known_ty(&fields, &mut idx, ty)?;
                let op_code = *fields
                    .get(idx)
                    .ok_or_else(|| err("INST_BINOP missing opcode"))?;
                let flags = fields.get(idx + 1).copied().unwrap_or(0) as u32;
                let op = decode_binop(op_code, ty, &dec.module.types)?;
                let res = dec.define_value(ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::BinOp {
                        op,
                        ty,
                        lhs,
                        rhs,
                        flags,
                    },
                });
            }
            FUNC_CODE_INST_UNOP => {
                let (val, ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let op_code = *fields
                    .get(idx)
                    .ok_or_else(|| err("INST_UNOP missing opcode"))?;
                let flags = fields.get(idx + 1).copied().unwrap_or(0) as u32;
                let op = decode_unop(op_code)?;
                let res = dec.define_value(ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::UnOp {
                        op,
                        ty,
                        val,
                        flags,
                    },
                });
            }
            FUNC_CODE_INST_CAST => {
                let (val, _src_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let dst_ty = TypeId(
                    *fields
                        .get(idx)
                        .ok_or_else(|| err("INST_CAST missing dest type"))?
                        as u32,
                );
                let op_code = *fields
                    .get(idx + 1)
                    .ok_or_else(|| err("INST_CAST missing opcode"))?;
                let op = decode_cast_op(op_code)?;
                let res = dec.define_value(dst_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Cast { op, dst_ty, val },
                });
            }
            FUNC_CODE_INST_CMP | FUNC_CODE_INST_CMP2 => {
                let (lhs, ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let rhs = dec.read_val_with_known_ty(&fields, &mut idx, ty)?;
                let pred_raw = *fields
                    .get(idx)
                    .ok_or_else(|| err("INST_CMP2 missing predicate"))?;
                let i1_ty = dec.module.get_or_intern_type(LlvmType::Integer(1));
                let (is_fp, res_ty) = match dec.module.ty(ty).clone() {
                    LlvmType::Vector { elem, lanes } => {
                        let fp = matches!(
                            dec.module.ty(elem),
                            LlvmType::Half | LlvmType::Float | LlvmType::Double
                        );
                        let vty = dec.module.get_or_intern_type(LlvmType::Vector {
                            elem: i1_ty,
                            lanes,
                        });
                        (fp, vty)
                    }
                    LlvmType::Half | LlvmType::Float | LlvmType::Double => (true, i1_ty),
                    _ => (false, i1_ty),
                };
                let res = dec.define_value(res_ty);
                let kind = if is_fp {
                    InstKind::FCmp {
                        pred: decode_fcmp_pred(pred_raw)?,
                        ty: res_ty,
                        lhs,
                        rhs,
                    }
                } else {
                    InstKind::ICmp {
                        pred: decode_icmp_pred(pred_raw)?,
                        ty: res_ty,
                        lhs,
                        rhs,
                    }
                };
                cur_insts.push(Inst {
                    result: Some(res),
                    kind,
                });
            }
            FUNC_CODE_INST_SELECT => {
                let (true_val, ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let false_val = dec.read_val_with_known_ty(&fields, &mut idx, ty)?;
                let i1_ty = dec.module.get_or_intern_type(LlvmType::Integer(1));
                let cond = dec.read_val_with_known_ty(&fields, &mut idx, i1_ty)?;
                let res = dec.define_value(ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Select {
                        ty,
                        cond,
                        true_val,
                        false_val,
                    },
                });
            }
            FUNC_CODE_INST_VSELECT => {
                let (true_val, ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let false_val = dec.read_val_with_known_ty(&fields, &mut idx, ty)?;
                let (cond, _cond_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let res = dec.define_value(ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Select {
                        ty,
                        cond,
                        true_val,
                        false_val,
                    },
                });
            }
            FUNC_CODE_INST_EXTRACTELT => {
                let (vec, vec_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let (index, _idx_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let elem_ty = match dec.module.ty(vec_ty) {
                    LlvmType::Vector { elem, .. } => *elem,
                    other => {
                        return Err(err(format!(
                            "INST_EXTRACTELT operand is not a vector: {other:?}"
                        )));
                    }
                };
                let res = dec.define_value(elem_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::ExtractElement {
                        ty: elem_ty,
                        vec,
                        idx: index,
                    },
                });
            }
            FUNC_CODE_INST_INSERTELT => {
                let (vec, vec_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let elem_ty = match dec.module.ty(vec_ty) {
                    LlvmType::Vector { elem, .. } => *elem,
                    other => {
                        return Err(err(format!(
                            "INST_INSERTELT operand is not a vector: {other:?}"
                        )));
                    }
                };
                let elem = dec.read_val_with_known_ty(&fields, &mut idx, elem_ty)?;
                let (index, _idx_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let res = dec.define_value(vec_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::InsertElement {
                        ty: vec_ty,
                        vec,
                        elem,
                        idx: index,
                    },
                });
            }
            FUNC_CODE_INST_SHUFFLEVEC => {
                let (v1, v1_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let v2 = dec.read_val_with_known_ty(&fields, &mut idx, v1_ty)?;
                let (mask_op, mask_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let mask = extract_shuffle_mask(&mask_op, mask_ty, &dec.module.types)?;
                let elem_ty = match dec.module.ty(v1_ty) {
                    LlvmType::Vector { elem, .. } => *elem,
                    other => {
                        return Err(err(format!(
                            "INST_SHUFFLEVEC operand is not a vector: {other:?}"
                        )));
                    }
                };
                let res_ty = dec.module.get_or_intern_type(LlvmType::Vector {
                    elem: elem_ty,
                    lanes: mask.len() as u32,
                });
                let res = dec.define_value(res_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::ShuffleVector {
                        ty: res_ty,
                        v1,
                        v2,
                        mask,
                    },
                });
            }
            FUNC_CODE_INST_EXTRACTVAL => {
                let (agg, agg_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let indices: Vec<u32> = fields[idx..].iter().map(|&v| v as u32).collect();
                let res_ty = aggregate_indexed_type(&dec.module.types, agg_ty, &indices)?;
                let res = dec.define_value(res_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::ExtractValue {
                        ty: res_ty,
                        agg,
                        indices,
                    },
                });
            }
            FUNC_CODE_INST_INSERTVAL => {
                let (agg, agg_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let (elem, _elem_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let indices: Vec<u32> = fields[idx..].iter().map(|&v| v as u32).collect();
                let res = dec.define_value(agg_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::InsertValue {
                        ty: agg_ty,
                        agg,
                        elem,
                        indices,
                    },
                });
            }
            FUNC_CODE_INST_ALLOCA => {
                if fields.len() < 4 {
                    return Err(err("INST_ALLOCA requires at least 4 fields"));
                }
                let elem_ty = TypeId(fields[0] as u32);
                let _size_ty = TypeId(fields[1] as u32);
                let size_abs_id = fields[2] as usize;
                let (count, _) = dec.read_abs_val(size_abs_id)?;
                let align_flags = fields[3];
                let align_raw = (align_flags & 0x1f) | (((align_flags >> 8) & 0x7) << 5);
                let align = decode_align(align_raw);
                let addrspace = fields.get(4).copied().unwrap_or(0) as u32;
                let ptr_ty = dec
                    .module
                    .get_or_intern_type(LlvmType::Pointer { addrspace });
                let res = dec.define_value(ptr_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Alloca {
                        elem_ty,
                        count,
                        align,
                        addrspace,
                    },
                });
            }
            FUNC_CODE_INST_LOAD | FUNC_CODE_INST_LOADATOMIC => {
                let is_atomic = rec.id == FUNC_CODE_INST_LOADATOMIC;
                let (ptr, _ptr_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let rem = &fields[idx..];
                let (load_ty, align_raw, vol_raw, ordering) = if is_atomic {
                    if rem.len() < 5 {
                        return Err(err("INST_LOADATOMIC missing fields"));
                    }
                    (
                        TypeId(rem[0] as u32),
                        rem[1],
                        rem[2],
                        Some(decode_atomic_ordering(rem[3])?),
                    )
                } else {
                    if rem.len() < 3 {
                        return Err(err("INST_LOAD missing explicit type/align/vol fields"));
                    }
                    (TypeId(rem[0] as u32), rem[1], rem[2], None)
                };
                let res = dec.define_value(load_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Load {
                        ty: load_ty,
                        ptr,
                        align: decode_align(align_raw),
                        volatile: vol_raw != 0,
                        atomic_ordering: ordering,
                    },
                });
            }
            FUNC_CODE_INST_STORE | FUNC_CODE_INST_STOREATOMIC => {
                let is_atomic = rec.id == FUNC_CODE_INST_STOREATOMIC;
                let (ptr, _ptr_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let (val, val_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let rem = &fields[idx..];
                if rem.len() < if is_atomic { 4 } else { 2 } {
                    return Err(err("INST_STORE missing align/vol fields"));
                }
                let align = decode_align(rem[0]);
                let volatile = rem[1] != 0;
                let ordering = if is_atomic {
                    Some(decode_atomic_ordering(rem[2])?)
                } else {
                    None
                };
                cur_insts.push(Inst {
                    result: None,
                    kind: InstKind::Store {
                        ty: val_ty,
                        ptr,
                        val,
                        align,
                        volatile,
                        atomic_ordering: ordering,
                    },
                });
            }
            FUNC_CODE_INST_GEP => {
                if fields.len() < 3 {
                    return Err(err("INST_GEP requires at least 3 fields"));
                }
                let flags = fields[0];
                let inbounds = (flags & 1) != 0;
                let elem_ty = TypeId(fields[1] as u32);
                idx = 2;
                let (ptr, ptr_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let mut indices = Vec::new();
                while idx < fields.len() {
                    let (idx_op, _idx_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                    indices.push(idx_op);
                }
                let res = dec.define_value(ptr_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Gep {
                        elem_ty,
                        ptr,
                        indices,
                        inbounds,
                    },
                });
            }
            FUNC_CODE_INST_PHI => {
                if fields.is_empty() {
                    return Err(err("malformed INST_PHI record"));
                }
                let ty = TypeId(fields[0] as u32);
                // LLVM appends an optional trailing fast-math flags word on FP
                // `phi` instructions (making `fields.len() - 1` odd).
                let pair_end = 1 + ((fields.len() - 1) & !1);
                let next_id = dec.values.len() as i64;
                let mut pairs = Vec::with_capacity((pair_end - 1) / 2);
                for chunk in fields[1..pair_end].as_chunks::<2>().0 {
                    let delta = decode_sign_rotated(chunk[0]);
                    let target_id = if dec.relative {
                        usize::try_from(next_id - delta)
                            .map_err(|_| err("INST_PHI negative value id"))?
                    } else {
                        chunk[0] as usize
                    };
                    let inc_bb = BlockId(chunk[1] as u32);
                    pairs.push((target_id, inc_bb));
                }
                let res = dec.define_value(ty);
                let inst_idx = cur_insts.len();
                dec.phi_fixups.push((cur_bb, inst_idx, pairs));
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Phi {
                        ty,
                        incoming: Vec::new(),
                    },
                });
            }
            FUNC_CODE_INST_FREEZE => {
                let (val, ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let res = dec.define_value(ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::Freeze { ty, val },
                });
            }
            FUNC_CODE_INST_FENCE => {
                let ordering = decode_atomic_ordering(fields.first().copied().unwrap_or(0))?;
                cur_insts.push(Inst {
                    result: None,
                    kind: InstKind::Fence { ordering },
                });
            }
            FUNC_CODE_INST_ATOMICRMW => {
                let (ptr, _ptr_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let (val, val_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let rem = &fields[idx..];
                if rem.len() < 4 {
                    return Err(err("INST_ATOMICRMW missing trailing fields"));
                }
                let op = decode_rmw_op(rem[0])?;
                let (volatile, ordering, align) = if rem.len() >= 5 {
                    // LLVM 15+ encoding: [op, vol, ordering, syncscope, align]
                    (
                        rem[1] != 0,
                        decode_atomic_ordering(rem[2])?,
                        decode_align(rem[4]),
                    )
                } else {
                    (rem[1] != 0, decode_atomic_ordering(rem[2])?, 0)
                };
                let res = dec.define_value(val_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::AtomicRmw {
                        op,
                        ty: val_ty,
                        ptr,
                        val,
                        align,
                        volatile,
                        ordering,
                    },
                });
            }
            FUNC_CODE_INST_CMPXCHG => {
                let (ptr, _ptr_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let (cmp, val_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let new_val = dec.read_val_with_known_ty(&fields, &mut idx, val_ty)?;
                let rem = &fields[idx..];
                if rem.len() < 4 {
                    return Err(err("INST_CMPXCHG missing trailing fields"));
                }
                let volatile = rem[0] != 0;
                let success_ordering = decode_atomic_ordering(rem[1])?;
                let failure_ordering = decode_atomic_ordering(rem[3])?;
                let weak = rem.get(4).copied().unwrap_or(0) != 0;
                let i1_ty = dec.module.get_or_intern_type(LlvmType::Integer(1));
                let res_ty = dec.module.get_or_intern_type(LlvmType::Struct {
                    name: None,
                    fields: vec![val_ty, i1_ty],
                    packed: false,
                });
                let res = dec.define_value(res_ty);
                cur_insts.push(Inst {
                    result: Some(res),
                    kind: InstKind::CmpXchg {
                        ty: res_ty,
                        ptr,
                        cmp,
                        new_val,
                        volatile,
                        success_ordering,
                        failure_ordering,
                        weak,
                    },
                });
            }
            FUNC_CODE_INST_CALL => {
                if fields.len() < 3 {
                    return Err(err("INST_CALL requires at least 3 fields"));
                }
                let param_attr_idx = fields[0] as usize;
                let call_param_attrs = param_attr_idx
                    .checked_sub(1)
                    .and_then(|i| param_attr_lists.get(i));
                let arg_aligns = [
                    call_param_attrs
                        .and_then(|a| a.params.get(&0))
                        .map_or(0, |a| a.align),
                    call_param_attrs
                        .and_then(|a| a.params.get(&1))
                        .map_or(0, |a| a.align),
                ];
                let cc_flags = fields[1];
                let is_tail = (cc_flags & 1) != 0 || ((cc_flags >> 14) & 1) != 0;
                let has_explicit_type = ((cc_flags >> 15) & 1) != 0;
                let has_fmf = ((cc_flags >> 17) & 1) != 0;
                idx = 2;
                if has_fmf {
                    idx += 1;
                }
                let explicit_fn_ty = if has_explicit_type {
                    let tid = TypeId(
                        *fields
                            .get(idx)
                            .ok_or_else(|| err("INST_CALL missing explicit function type"))?
                            as u32,
                    );
                    idx += 1;
                    Some(tid)
                } else {
                    None
                };
                let (callee_op, _callee_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                let callee = match &callee_op {
                    Operand::Const(Constant::FuncRef { func, .. }) => Callee::Direct(*func),
                    _ => Callee::Indirect(callee_op.clone()),
                };
                let fn_ty = match (explicit_fn_ty, &callee) {
                    (Some(t), _) => t,
                    (None, Callee::Direct(target_fid)) => dec.module.func(*target_fid).fn_ty,
                    (None, Callee::Indirect(_)) => {
                        return Err(err("indirect INST_CALL missing explicit function type"));
                    }
                };
                let (ret_ty, param_tys) = match dec.module.ty(fn_ty).clone() {
                    LlvmType::Function { ret, params, .. } => (ret, params),
                    other => {
                        return Err(err(format!(
                            "INST_CALL function type {fn_ty:?} is not a function: {other:?}"
                        )));
                    }
                };
                let mut args = Vec::with_capacity(param_tys.len());
                for &pt in &param_tys {
                    if idx >= fields.len() {
                        break;
                    }
                    if matches!(dec.module.ty(pt), LlvmType::Metadata) {
                        idx += 1;
                        args.push(Operand::Metadata);
                    } else {
                        let arg_op = dec.read_val_with_known_ty(&fields, &mut idx, pt)?;
                        args.push(arg_op);
                    }
                }
                // Any trailing varargs carry explicit value-type pairs if forward-referenced.
                while idx < fields.len() {
                    let (arg_op, _arg_ty) = dec.read_val_type_pair(&fields, &mut idx)?;
                    args.push(arg_op);
                }
                let result = if matches!(dec.module.ty(ret_ty), LlvmType::Void) {
                    None
                } else {
                    Some(dec.define_value(ret_ty))
                };
                cur_insts.push(Inst {
                    result,
                    kind: InstKind::Call {
                        callee,
                        fn_ty,
                        ret_ty,
                        args,
                        arg_aligns,
                        is_tail,
                    },
                });
            }
            // Terminators
            FUNC_CODE_INST_RET => {
                let ret_op = if fields.is_empty() {
                    None
                } else {
                    let (v, _) = dec.read_val_type_pair(&fields, &mut idx)?;
                    Some(v)
                };
                blocks.push(BasicBlock {
                    id: BlockId(cur_bb as u32),
                    insts: std::mem::take(&mut cur_insts),
                    term: Terminator::Ret(ret_op),
                });
                cur_bb += 1;
            }
            FUNC_CODE_INST_BR => {
                let term = match fields.as_slice() {
                    [target] => Terminator::Br(BlockId(*target as u32)),
                    [t_bb, f_bb, cond_enc] => {
                        let i1_ty = dec.module.get_or_intern_type(LlvmType::Integer(1));
                        let mut cidx = 0usize;
                        let cond = dec.read_val_with_known_ty(&[*cond_enc], &mut cidx, i1_ty)?;
                        Terminator::CondBr {
                            cond,
                            true_bb: BlockId(*t_bb as u32),
                            false_bb: BlockId(*f_bb as u32),
                        }
                    }
                    _ => return Err(err(format!("malformed INST_BR fields: {fields:?}"))),
                };
                blocks.push(BasicBlock {
                    id: BlockId(cur_bb as u32),
                    insts: std::mem::take(&mut cur_insts),
                    term,
                });
                cur_bb += 1;
            }
            FUNC_CODE_INST_SWITCH => {
                if fields.len() < 3 || !(fields.len() - 3).is_multiple_of(2) {
                    return Err(err("malformed INST_SWITCH record"));
                }
                let cond_ty = TypeId(fields[0] as u32);
                let mut cidx = 1usize;
                let cond = dec.read_val_with_known_ty(&fields, &mut cidx, cond_ty)?;
                let default_bb = BlockId(fields[2] as u32);
                let mut cases = Vec::with_capacity((fields.len() - 3) / 2);
                for pair in fields[3..].as_chunks::<2>().0 {
                    let (case_op, _) = dec.read_abs_val(pair[0] as usize)?;
                    let val = case_op
                        .as_const()
                        .and_then(Constant::as_u128)
                        .ok_or_else(|| err("INST_SWITCH case is not an integer constant"))?;
                    cases.push((val, BlockId(pair[1] as u32)));
                }
                blocks.push(BasicBlock {
                    id: BlockId(cur_bb as u32),
                    insts: std::mem::take(&mut cur_insts),
                    term: Terminator::Switch {
                        cond,
                        default_bb,
                        cases,
                    },
                });
                cur_bb += 1;
            }
            FUNC_CODE_INST_UNREACHABLE => {
                blocks.push(BasicBlock {
                    id: BlockId(cur_bb as u32),
                    insts: std::mem::take(&mut cur_insts),
                    term: Terminator::Unreachable,
                });
                cur_bb += 1;
            }
            other => {
                return Err(err(format!(
                    "unsupported LLVM instruction record code {other} in function {}",
                    dec.module.func(fid).name
                )));
            }
        }
    }

    if !cur_insts.is_empty() || blocks.len() != block_count {
        return Err(err(format!(
            "function {} decoded {} blocks, expected {block_count} (trailing insts: {})",
            dec.module.func(fid).name,
            blocks.len(),
            cur_insts.len()
        )));
    }
    if !dec.forward_slots.is_empty() {
        return Err(err(format!(
            "function {} has {} unresolved forward value reference(s)",
            dec.module.func(fid).name,
            dec.forward_slots.len()
        )));
    }

    // Populate deferred PHI incoming operands.
    for (bb_idx, inst_idx, pairs) in dec.phi_fixups {
        let mut incoming = Vec::with_capacity(pairs.len());
        for (llvm_id, inc_bb) in pairs {
            let op = dec
                .values
                .get(llvm_id)
                .and_then(|s| s.operand.clone())
                .ok_or_else(|| {
                    err(format!(
                        "function {} PHI refers to missing value id {llvm_id}",
                        dec.module.func(fid).name
                    ))
                })?;
            incoming.push((op, inc_bb));
        }
        if let InstKind::Phi {
            incoming: slot, ..
        } = &mut blocks[bb_idx].insts[inst_idx].kind
        {
            *slot = incoming;
        }
    }

    dec.module.func_mut(fid).blocks = blocks;
    Ok(())
}

fn extract_shuffle_mask(
    mask_op: &Operand,
    mask_ty: TypeId,
    types: &[LlvmType],
) -> Result<Vec<i32>, TranslateError> {
    let lanes = match types.get(mask_ty.0 as usize) {
        Some(LlvmType::Vector { lanes, .. }) => *lanes as usize,
        _ => return Err(err("SHUFFLEVEC mask is not a vector type")),
    };
    let Some(c) = mask_op.as_const() else {
        return Err(err("SHUFFLEVEC mask is not a constant"));
    };
    match c {
        Constant::Null(_) => Ok(vec![0; lanes]),
        Constant::Undef(_) | Constant::Poison(_) => Ok(vec![-1; lanes]),
        Constant::Data { elements, .. } => Ok(elements.iter().map(|&v| v as u32 as i32).collect()),
        Constant::Aggregate { elements, .. } => {
            let mut out = Vec::with_capacity(elements.len());
            for e in elements {
                match e {
                    Constant::Int { value, .. } => out.push(*value as u32 as i32),
                    Constant::Null(_) => out.push(0),
                    Constant::Undef(_) | Constant::Poison(_) => out.push(-1),
                    _ => return Err(err("unsupported element in SHUFFLEVEC mask")),
                }
            }
            Ok(out)
        }
        _ => Err(err(format!("unsupported SHUFFLEVEC mask constant: {c:?}"))),
    }
}

fn aggregate_indexed_type(
    types: &[LlvmType],
    mut ty: TypeId,
    indices: &[u32],
) -> Result<TypeId, TranslateError> {
    for &idx in indices {
        ty = match types.get(ty.0 as usize) {
            Some(LlvmType::Struct { fields, .. }) => *fields
                .get(idx as usize)
                .ok_or_else(|| err("aggregate struct index out of bounds"))?,
            Some(LlvmType::Array { elem, .. }) | Some(LlvmType::Vector { elem, .. }) => *elem,
            other => {
                return Err(err(format!(
                    "cannot index into non-aggregate type {other:?}"
                )));
            }
        };
    }
    Ok(ty)
}

fn decode_binop(code: u64, ty: TypeId, types: &[LlvmType]) -> Result<BinOp, TranslateError> {
    let scalar = match types.get(ty.0 as usize) {
        Some(LlvmType::Vector { elem, .. }) => types.get(elem.0 as usize),
        other => other,
    };
    let is_fp = matches!(
        scalar,
        Some(LlvmType::Half | LlvmType::Float | LlvmType::Double)
    );
    if is_fp {
        match code {
            0 => Ok(BinOp::FAdd),
            1 => Ok(BinOp::FSub),
            2 => Ok(BinOp::FMul),
            4 => Ok(BinOp::FDiv),
            6 => Ok(BinOp::FRem),
            _ => Err(err(format!("unsupported FP binary opcode {code}"))),
        }
    } else {
        match code {
            0 => Ok(BinOp::Add),
            1 => Ok(BinOp::Sub),
            2 => Ok(BinOp::Mul),
            3 => Ok(BinOp::UDiv),
            4 => Ok(BinOp::SDiv),
            5 => Ok(BinOp::URem),
            6 => Ok(BinOp::SRem),
            7 => Ok(BinOp::Shl),
            8 => Ok(BinOp::LShr),
            9 => Ok(BinOp::AShr),
            10 => Ok(BinOp::And),
            11 => Ok(BinOp::Or),
            12 => Ok(BinOp::Xor),
            _ => Err(err(format!("unsupported integer binary opcode {code}"))),
        }
    }
}

fn decode_unop(code: u64) -> Result<UnOp, TranslateError> {
    match code {
        0 => Ok(UnOp::FNeg),
        _ => Err(err(format!("unsupported unary opcode {code}"))),
    }
}

fn decode_cast_op(code: u64) -> Result<CastOp, TranslateError> {
    match code {
        0 => Ok(CastOp::Trunc),
        1 => Ok(CastOp::ZExt),
        2 => Ok(CastOp::SExt),
        3 => Ok(CastOp::FPToUI),
        4 => Ok(CastOp::FPToSI),
        5 => Ok(CastOp::UIToFP),
        6 => Ok(CastOp::SIToFP),
        7 => Ok(CastOp::FPTrunc),
        8 => Ok(CastOp::FPExt),
        9 => Ok(CastOp::PtrToInt),
        10 => Ok(CastOp::IntToPtr),
        11 => Ok(CastOp::BitCast),
        12 => Ok(CastOp::AddrSpaceCast),
        13 => Ok(CastOp::PtrToAddr),
        _ => Err(err(format!("unsupported cast opcode {code}"))),
    }
}

fn decode_icmp_pred(pred: u64) -> Result<ICmpPred, TranslateError> {
    match pred {
        32 => Ok(ICmpPred::Eq),
        33 => Ok(ICmpPred::Ne),
        34 => Ok(ICmpPred::Ugt),
        35 => Ok(ICmpPred::Uge),
        36 => Ok(ICmpPred::Ult),
        37 => Ok(ICmpPred::Ule),
        38 => Ok(ICmpPred::Sgt),
        39 => Ok(ICmpPred::Sge),
        40 => Ok(ICmpPred::Slt),
        41 => Ok(ICmpPred::Sle),
        _ => Err(err(format!("unsupported ICmp predicate {pred}"))),
    }
}

fn decode_fcmp_pred(pred: u64) -> Result<FCmpPred, TranslateError> {
    match pred {
        0 => Ok(FCmpPred::False),
        1 => Ok(FCmpPred::Oeq),
        2 => Ok(FCmpPred::Ogt),
        3 => Ok(FCmpPred::Oge),
        4 => Ok(FCmpPred::Olt),
        5 => Ok(FCmpPred::Ole),
        6 => Ok(FCmpPred::One),
        7 => Ok(FCmpPred::Ord),
        8 => Ok(FCmpPred::Uno),
        9 => Ok(FCmpPred::Ueq),
        10 => Ok(FCmpPred::Ugt),
        11 => Ok(FCmpPred::Uge),
        12 => Ok(FCmpPred::Ult),
        13 => Ok(FCmpPred::Ule),
        14 => Ok(FCmpPred::Une),
        15 => Ok(FCmpPred::True),
        _ => Err(err(format!("unsupported FCmp predicate {pred}"))),
    }
}

fn decode_atomic_ordering(code: u64) -> Result<AtomicOrdering, TranslateError> {
    match code {
        0 => Ok(AtomicOrdering::NotAtomic),
        1 => Ok(AtomicOrdering::Unordered),
        2 => Ok(AtomicOrdering::Monotonic),
        3 => Ok(AtomicOrdering::Acquire),
        4 => Ok(AtomicOrdering::Release),
        5 => Ok(AtomicOrdering::AcqRel),
        6 => Ok(AtomicOrdering::SeqCst),
        _ => Err(err(format!("unsupported atomic ordering code {code}"))),
    }
}

fn decode_rmw_op(code: u64) -> Result<AtomicRmwOp, TranslateError> {
    match code {
        0 => Ok(AtomicRmwOp::Xchg),
        1 => Ok(AtomicRmwOp::Add),
        2 => Ok(AtomicRmwOp::Sub),
        3 => Ok(AtomicRmwOp::And),
        4 => Ok(AtomicRmwOp::Nand),
        5 => Ok(AtomicRmwOp::Or),
        6 => Ok(AtomicRmwOp::Xor),
        7 => Ok(AtomicRmwOp::Max),
        8 => Ok(AtomicRmwOp::Min),
        9 => Ok(AtomicRmwOp::UMax),
        10 => Ok(AtomicRmwOp::UMin),
        11 => Ok(AtomicRmwOp::FAdd),
        12 => Ok(AtomicRmwOp::FSub),
        13 => Ok(AtomicRmwOp::FMax),
        14 => Ok(AtomicRmwOp::FMin),
        15 => Ok(AtomicRmwOp::UIncWrap),
        16 => Ok(AtomicRmwOp::UDecWrap),
        17 => Ok(AtomicRmwOp::USubCond),
        18 => Ok(AtomicRmwOp::USubSat),
        19 => Ok(AtomicRmwOp::FMaximum),
        20 => Ok(AtomicRmwOp::FMinimum),
        _ => Err(err(format!("unsupported atomicrmw op {code}"))),
    }
}

fn decode_align(raw: u64) -> u32 {
    if raw == 0 {
        0
    } else {
        1u32.checked_shl((raw - 1) as u32).unwrap_or(0)
    }
}

fn decode_sign_rotated(v: u64) -> i64 {
    if v == 1 {
        i64::MIN
    } else if (v & 1) != 0 {
        -((v >> 1) as i64)
    } else {
        (v >> 1) as i64
    }
}

fn mask_int_width(val: u128, ty: &LlvmType) -> u128 {
    match *ty {
        LlvmType::Integer(bits) if bits > 0 && bits < 128 => val & ((1u128 << bits) - 1),
        _ => val,
    }
}

fn find_child_block(elements: &[BitcodeElement], id: u32) -> Option<&BitcodeBlock> {
    elements
        .iter()
        .filter_map(BitcodeElement::as_block)
        .find(|b| b.id == id)
}

fn find_descendant_block(elements: &[BitcodeElement], id: u32) -> Option<&BitcodeBlock> {
    for el in elements {
        if let BitcodeElement::Block(b) = el {
            if b.id == id {
                return Some(b);
            }
            if let Some(found) = find_descendant_block(&b.elements, id) {
                return Some(found);
            }
        }
    }
    None
}

fn first_record_payload(block: &BitcodeBlock, rec_id: u64) -> Option<Payload> {
    block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_record)
        .find(|r| r.id == rec_id)
        .and_then(|r| r.clone().take_payload())
}

fn payload_to_bytes(payload: Payload) -> Vec<u8> {
    match payload {
        Payload::Array(v) => v.into_iter().map(|x| x as u8).collect(),
        Payload::Char6String(s) => s.into_bytes(),
        Payload::Blob(b) => b,
    }
}

fn record_fields(rec: &Record) -> Vec<u64> {
    let mut out = rec.fields().to_vec();
    if let Some(payload) = rec.clone().take_payload() {
        match payload {
            Payload::Array(v) => out.extend(v),
            Payload::Char6String(s) => out.extend(s.bytes().map(u64::from)),
            Payload::Blob(b) => out.extend(b.into_iter().map(u64::from)),
        }
    }
    out
}

fn record_to_string(rec: &Record) -> String {
    let bytes: Vec<u8> = record_fields(rec).into_iter().map(|v| v as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[derive(Clone, Debug, Default)]
struct DecodedAttrList {
    params: HashMap<u32, ParamAttrs>,
    fn_noinline: bool,
}

fn decode_param_attrs(module_block: &BitcodeBlock) -> Vec<DecodedAttrList> {
    let mut groups: HashMap<u64, (u64, ParamAttrs, bool)> = HashMap::new();
    for block in module_block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_block)
        .filter(|b| b.id == PARAMATTR_GROUP_BLOCK_ID)
    {
        for rec in block.elements.iter().filter_map(BitcodeElement::as_record) {
            if rec.id != PARAMATTR_GRP_CODE_ENTRY {
                continue;
            }
            let fields = record_fields(rec);
            if fields.len() < 2 {
                continue;
            }
            let grpid = fields[0];
            let slot_idx = fields[1];
            let mut attrs = ParamAttrs::default();
            let mut noinline = false;
            let mut i = 2usize;
            while i < fields.len() {
                match fields[i] {
                    0 => {
                        // Enum attribute: [0, kind]
                        if i + 1 >= fields.len() {
                            break;
                        }
                        match fields[i + 1] {
                            ATTR_KIND_NO_ALIAS => attrs.noalias = true,
                            ATTR_KIND_NO_INLINE => noinline = true,
                            ATTR_KIND_READ_ONLY | ATTR_KIND_READ_NONE => attrs.readonly = true,
                            _ => {}
                        }
                        i += 2;
                    }
                    1 => {
                        // Integer attribute: [1, kind, value]
                        if i + 2 >= fields.len() {
                            break;
                        }
                        if fields[i + 1] == ATTR_KIND_ALIGNMENT {
                            let val = fields[i + 2];
                            if val > 0 && val <= (1u64 << 29) {
                                attrs.align = attrs.align.max(val as u32);
                            }
                        }
                        i += 3;
                    }
                    3 => {
                        // String attribute: [3, chars..., 0]
                        i += 1;
                        while i < fields.len() && fields[i] != 0 {
                            i += 1;
                        }
                        i += 1;
                    }
                    4 => {
                        // String + value attribute: [4, chars..., 0, chars..., 0]
                        i += 1;
                        while i < fields.len() && fields[i] != 0 {
                            i += 1;
                        }
                        i += 1;
                        while i < fields.len() && fields[i] != 0 {
                            i += 1;
                        }
                        i += 1;
                    }
                    5 => {
                        // Type attribute without explicit type: [5, kind]
                        i += 2;
                    }
                    6 => {
                        // Type attribute with explicit type: [6, kind, type_id]
                        i += 3;
                    }
                    7 => {
                        // ConstantRange attribute: [7, kind, bitwidth, lo_words..., hi_words...]
                        if i + 2 >= fields.len() {
                            break;
                        }
                        let bw = (fields[i + 2] as usize).max(1);
                        let nwords = bw.div_ceil(64);
                        i += 3 + 2 * nwords;
                    }
                    8 => {
                        // ConstantRangeList attribute: [8, kind, num_ranges, bitwidth, ...]
                        if i + 3 >= fields.len() {
                            break;
                        }
                        let nr = fields[i + 2] as usize;
                        let bw = (fields[i + 3] as usize).max(1);
                        let nwords = bw.div_ceil(64);
                        i += 4 + nr.saturating_mul(2 * nwords);
                    }
                    _ => break,
                }
            }
            groups.insert(grpid, (slot_idx, attrs, noinline));
        }
    }

    let mut lists: Vec<DecodedAttrList> = Vec::new();
    for block in module_block
        .elements
        .iter()
        .filter_map(BitcodeElement::as_block)
        .filter(|b| b.id == PARAMATTR_BLOCK_ID)
    {
        for rec in block.elements.iter().filter_map(BitcodeElement::as_record) {
            match rec.id {
                PARAMATTR_CODE_ENTRY => {
                    let fields = record_fields(rec);
                    let mut list = DecodedAttrList::default();
                    for grpid in fields {
                        if let Some(&(slot_idx, attrs, noinline)) = groups.get(&grpid) {
                            if slot_idx == 0xffff_ffff {
                                list.fn_noinline |= noinline;
                            } else if slot_idx >= 1 {
                                let entry = list.params.entry((slot_idx - 1) as u32).or_default();
                                entry.noalias |= attrs.noalias;
                                entry.readonly |= attrs.readonly;
                                entry.align = entry.align.max(attrs.align);
                            }
                        }
                    }
                    lists.push(list);
                }
                PARAMATTR_CODE_ENTRY_OLD => {
                    lists.push(DecodedAttrList::default());
                }
                _ => {}
            }
        }
    }
    lists
}

fn decode_module_symtab(
    module_block: &BitcodeBlock,
    strtab: Option<&[u8]>,
) -> HashMap<usize, String> {
    let mut map = HashMap::new();
    let Some(vst) = find_child_block(&module_block.elements, VALUE_SYMTAB_BLOCK_ID) else {
        return map;
    };
    for rec in vst.elements.iter().filter_map(BitcodeElement::as_record) {
        let fields = record_fields(rec);
        match rec.id {
            1 => {
                // VST_CODE_ENTRY: [valueid, name...]
                if fields.len() >= 2 {
                    let vid = fields[0] as usize;
                    let bytes: Vec<u8> = fields[1..].iter().map(|&b| b as u8).collect();
                    map.insert(vid, String::from_utf8_lossy(&bytes).into_owned());
                }
            }
            3 => {
                // VST_CODE_FNENTRY: [valueid, offset, (name... or strtab_off, strtab_len)]
                if fields.len() >= 3 {
                    let vid = fields[0] as usize;
                    if let Some(st) = strtab
                        && fields.len() == 4
                    {
                        let off = fields[2] as usize;
                        let len = fields[3] as usize;
                        if let Some(slice) = st.get(off..off + len) {
                            map.insert(vid, String::from_utf8_lossy(slice).into_owned());
                            continue;
                        }
                    }
                    let bytes: Vec<u8> = fields[2..].iter().map(|&b| b as u8).collect();
                    map.insert(vid, String::from_utf8_lossy(&bytes).into_owned());
                }
            }
            _ => {}
        }
    }
    map
}

fn resolve_module_name(
    fields: &[u64],
    val_id: usize,
    strtab_prefix: usize,
    strtab: Option<&[u8]>,
    symtab: &HashMap<usize, String>,
) -> String {
    if strtab_prefix == 2
        && let Some(st) = strtab
        && fields.len() >= 2
    {
        let off = fields[0] as usize;
        let len = fields[1] as usize;
        if let Some(slice) = st.get(off..off + len) {
            return String::from_utf8_lossy(slice).into_owned();
        }
    }
    symtab
        .get(&val_id)
        .cloned()
        .unwrap_or_else(|| format!("v{val_id}"))
}
