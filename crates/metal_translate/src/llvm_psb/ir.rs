//! Opaque-pointer LLVM IR representation for the PhysicalStorageBuffer (PSB)
//! compilation pipeline.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::{Diagnostic, Phase, TranslateError};

/// Index into [`PsbModule::types`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TypeId(pub u32);

/// Index into [`PsbModule::globals`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GlobalId(pub u32);

/// Index into [`PsbModule::functions`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FuncId(pub u32);

/// Local SSA value identifier inside one [`PsbFunction`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ValueId(pub u32);

/// Basic block identifier inside one [`PsbFunction`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BlockId(pub u32);

/// One decoded LLVM type (including LLVM 22 opaque pointers).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum LlvmType {
    Void,
    Half,
    Float,
    Double,
    Integer(u32),
    /// Opaque pointer (`TYPE_CODE_OPAQUE_POINTER = 25`), parameterized only by
    /// address space.
    Pointer {
        addrspace: u32,
    },
    Vector {
        elem: TypeId,
        lanes: u32,
    },
    Array {
        elem: TypeId,
        count: u64,
    },
    Struct {
        name: Option<String>,
        fields: Vec<TypeId>,
        packed: bool,
    },
    Function {
        ret: TypeId,
        params: Vec<TypeId>,
        vararg: bool,
    },
    Label,
    Metadata,
    Opaque(String),
}

impl LlvmType {
    pub fn is_pointer(&self) -> bool {
        matches!(self, Self::Pointer { .. })
    }

    pub fn pointer_addrspace(&self) -> Option<u32> {
        match *self {
            Self::Pointer { addrspace } => Some(addrspace),
            _ => None,
        }
    }
}

/// Binary arithmetic and bitwise opcodes (LLVM bitcode `BinaryOpcodes`, split
/// into integer vs floating-point by operand type).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    UDiv,
    SDiv,
    URem,
    SRem,
    Shl,
    LShr,
    AShr,
    And,
    Or,
    Xor,
    FAdd,
    FSub,
    FMul,
    FDiv,
    FRem,
}

/// Unary opcodes (`UnaryOpcodes`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum UnOp {
    FNeg,
}

/// Cast opcodes (`CastOpcodes`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CastOp {
    Trunc,
    ZExt,
    SExt,
    FPToUI,
    FPToSI,
    UIToFP,
    SIToFP,
    FPTrunc,
    FPExt,
    PtrToInt,
    IntToPtr,
    BitCast,
    AddrSpaceCast,
    PtrToAddr,
}

/// Integer comparison predicates (LLVM `ICmpInst::Predicate`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ICmpPred {
    Eq,
    Ne,
    Ugt,
    Uge,
    Ult,
    Ule,
    Sgt,
    Sge,
    Slt,
    Sle,
}

/// Floating-point comparison predicates (LLVM `FCmpInst::Predicate`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FCmpPred {
    False,
    Oeq,
    Ogt,
    Oge,
    Olt,
    Ole,
    One,
    Ord,
    Uno,
    Ueq,
    Ugt,
    Uge,
    Ult,
    Ule,
    Une,
    True,
}

/// Atomic memory ordering (`AtomicOrderingCodes`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum AtomicOrdering {
    NotAtomic,
    Unordered,
    Monotonic,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

/// Atomic read-modify-write operations (`RMWOperations`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum AtomicRmwOp {
    Xchg,
    Add,
    Sub,
    And,
    Nand,
    Or,
    Xor,
    Max,
    Min,
    UMax,
    UMin,
    FAdd,
    FSub,
    FMax,
    FMin,
    UIncWrap,
    UDecWrap,
    USubCond,
    USubSat,
    FMaximum,
    FMinimum,
}

/// A decoded LLVM constant value or constant expression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Constant {
    Null(TypeId),
    Undef(TypeId),
    Poison(TypeId),
    Int {
        ty: TypeId,
        value: u128,
    },
    Float {
        ty: TypeId,
        /// Raw IEEE bit pattern (low 16 bits for half, low 32 for f32, all 64 for f64).
        bits: u64,
    },
    Aggregate {
        ty: TypeId,
        elements: Vec<Constant>,
    },
    Bytes {
        ty: TypeId,
        data: Vec<u8>,
    },
    Data {
        ty: TypeId,
        elements: Vec<u64>,
    },
    GlobalRef {
        global: GlobalId,
        ty: TypeId,
    },
    FuncRef {
        func: FuncId,
        ty: TypeId,
    },
    ConstGep {
        ty: TypeId,
        elem_ty: TypeId,
        inbounds: bool,
        base: Box<Constant>,
        indices: Vec<Constant>,
    },
    ConstCast {
        ty: TypeId,
        op: CastOp,
        val: Box<Constant>,
    },
    ConstBinOp {
        ty: TypeId,
        op: BinOp,
        lhs: Box<Constant>,
        rhs: Box<Constant>,
    },
    ConstUnOp {
        ty: TypeId,
        op: UnOp,
        val: Box<Constant>,
    },
}

impl Constant {
    pub fn ty(&self) -> TypeId {
        match self {
            Self::Null(ty)
            | Self::Undef(ty)
            | Self::Poison(ty)
            | Self::Int { ty, .. }
            | Self::Float { ty, .. }
            | Self::Aggregate { ty, .. }
            | Self::Bytes { ty, .. }
            | Self::Data { ty, .. }
            | Self::GlobalRef { ty, .. }
            | Self::FuncRef { ty, .. }
            | Self::ConstGep { ty, .. }
            | Self::ConstCast { ty, .. }
            | Self::ConstBinOp { ty, .. }
            | Self::ConstUnOp { ty, .. } => *ty,
        }
    }

    pub fn as_u128(&self) -> Option<u128> {
        match self {
            Self::Int { value, .. } => Some(*value),
            Self::Null(_) => Some(0),
            _ => None,
        }
    }

    /// Extract the root global variable referenced by a constant or constant
    /// GEP/cast chain, if any.
    pub fn base_global(&self) -> Option<GlobalId> {
        match self {
            Self::GlobalRef { global, .. } => Some(*global),
            Self::ConstGep { base, .. } => base.base_global(),
            Self::ConstCast { val, .. } => val.base_global(),
            _ => None,
        }
    }
}

/// An operand to an instruction or terminator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Operand {
    Value(ValueId),
    Const(Constant),
    /// Metadata-typed intrinsic argument (e.g. `llvm.experimental.noalias.scope.decl`).
    Metadata,
}

impl Operand {
    pub fn as_value(&self) -> Option<ValueId> {
        match *self {
            Self::Value(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_const(&self) -> Option<&Constant> {
        match self {
            Self::Const(c) => Some(c),
            _ => None,
        }
    }

    pub fn ty(&self, func: &PsbFunction) -> Option<TypeId> {
        match self {
            Self::Value(v) => func.values.get(v.0 as usize).copied(),
            Self::Const(c) => Some(c.ty()),
            Self::Metadata => None,
        }
    }
}

/// Call target: direct function reference or indirect pointer operand.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Callee {
    Direct(FuncId),
    Indirect(Operand),
}

/// One non-terminator LLVM instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Inst {
    pub result: Option<ValueId>,
    pub kind: InstKind,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InstKind {
    Alloca {
        elem_ty: TypeId,
        count: Operand,
        align: u32,
        addrspace: u32,
    },
    Load {
        ty: TypeId,
        ptr: Operand,
        align: u32,
        volatile: bool,
        atomic_ordering: Option<AtomicOrdering>,
    },
    Store {
        ty: TypeId,
        ptr: Operand,
        val: Operand,
        align: u32,
        volatile: bool,
        atomic_ordering: Option<AtomicOrdering>,
    },
    Gep {
        elem_ty: TypeId,
        ptr: Operand,
        indices: Vec<Operand>,
        inbounds: bool,
    },
    BinOp {
        op: BinOp,
        ty: TypeId,
        lhs: Operand,
        rhs: Operand,
        flags: u32,
    },
    UnOp {
        op: UnOp,
        ty: TypeId,
        val: Operand,
        flags: u32,
    },
    Cast {
        op: CastOp,
        dst_ty: TypeId,
        val: Operand,
    },
    ICmp {
        pred: ICmpPred,
        ty: TypeId,
        lhs: Operand,
        rhs: Operand,
    },
    FCmp {
        pred: FCmpPred,
        ty: TypeId,
        lhs: Operand,
        rhs: Operand,
    },
    Phi {
        ty: TypeId,
        incoming: Vec<(Operand, BlockId)>,
    },
    Select {
        ty: TypeId,
        cond: Operand,
        true_val: Operand,
        false_val: Operand,
    },
    ExtractElement {
        ty: TypeId,
        vec: Operand,
        idx: Operand,
    },
    InsertElement {
        ty: TypeId,
        vec: Operand,
        elem: Operand,
        idx: Operand,
    },
    ShuffleVector {
        ty: TypeId,
        v1: Operand,
        v2: Operand,
        /// Lane indices; `-1` represents undef/poison.
        mask: Vec<i32>,
    },
    ExtractValue {
        ty: TypeId,
        agg: Operand,
        indices: Vec<u32>,
    },
    InsertValue {
        ty: TypeId,
        agg: Operand,
        elem: Operand,
        indices: Vec<u32>,
    },
    Freeze {
        ty: TypeId,
        val: Operand,
    },
    Fence {
        ordering: AtomicOrdering,
    },
    AtomicRmw {
        op: AtomicRmwOp,
        ty: TypeId,
        ptr: Operand,
        val: Operand,
        align: u32,
        volatile: bool,
        ordering: AtomicOrdering,
    },
    CmpXchg {
        ty: TypeId,
        ptr: Operand,
        cmp: Operand,
        new_val: Operand,
        volatile: bool,
        success_ordering: AtomicOrdering,
        failure_ordering: AtomicOrdering,
        weak: bool,
    },
    Call {
        callee: Callee,
        fn_ty: TypeId,
        ret_ty: TypeId,
        args: Vec<Operand>,
        /// Call-site byte alignment attributes decoded from LLVM
        /// `PARAMATTR_BLOCK` for arguments 0 and 1 (`0` = unspecified).
        arg_aligns: [u32; 2],
        is_tail: bool,
    },
}

impl InstKind {
    pub fn visit_operands(&self, mut f: impl FnMut(&Operand)) {
        match self {
            Self::Alloca { count, .. } => f(count),
            Self::Load { ptr, .. } => f(ptr),
            Self::Store { ptr, val, .. } => {
                f(ptr);
                f(val);
            }
            Self::Gep { ptr, indices, .. } => {
                f(ptr);
                for idx in indices {
                    f(idx);
                }
            }
            Self::BinOp { lhs, rhs, .. }
            | Self::ICmp { lhs, rhs, .. }
            | Self::FCmp { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Self::UnOp { val, .. } | Self::Cast { val, .. } | Self::Freeze { val, .. } => f(val),
            Self::Phi { incoming, .. } => {
                for (op, _) in incoming {
                    f(op);
                }
            }
            Self::Select {
                cond,
                true_val,
                false_val,
                ..
            } => {
                f(cond);
                f(true_val);
                f(false_val);
            }
            Self::ExtractElement { vec, idx, .. } => {
                f(vec);
                f(idx);
            }
            Self::InsertElement { vec, elem, idx, .. } => {
                f(vec);
                f(elem);
                f(idx);
            }
            Self::ShuffleVector { v1, v2, .. } => {
                f(v1);
                f(v2);
            }
            Self::ExtractValue { agg, .. } => f(agg),
            Self::InsertValue { agg, elem, .. } => {
                f(agg);
                f(elem);
            }
            Self::Fence { .. } => {}
            Self::AtomicRmw { ptr, val, .. } => {
                f(ptr);
                f(val);
            }
            Self::CmpXchg {
                ptr, cmp, new_val, ..
            } => {
                f(ptr);
                f(cmp);
                f(new_val);
            }
            Self::Call { callee, args, .. } => {
                if let Callee::Indirect(op) = callee {
                    f(op);
                }
                for a in args {
                    f(a);
                }
            }
        }
    }

    pub fn visit_operands_mut(&mut self, mut f: impl FnMut(&mut Operand)) {
        match self {
            Self::Alloca { count, .. } => f(count),
            Self::Load { ptr, .. } => f(ptr),
            Self::Store { ptr, val, .. } => {
                f(ptr);
                f(val);
            }
            Self::Gep { ptr, indices, .. } => {
                f(ptr);
                for idx in indices {
                    f(idx);
                }
            }
            Self::BinOp { lhs, rhs, .. }
            | Self::ICmp { lhs, rhs, .. }
            | Self::FCmp { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Self::UnOp { val, .. } | Self::Cast { val, .. } | Self::Freeze { val, .. } => f(val),
            Self::Phi { incoming, .. } => {
                for (op, _) in incoming {
                    f(op);
                }
            }
            Self::Select {
                cond,
                true_val,
                false_val,
                ..
            } => {
                f(cond);
                f(true_val);
                f(false_val);
            }
            Self::ExtractElement { vec, idx, .. } => {
                f(vec);
                f(idx);
            }
            Self::InsertElement { vec, elem, idx, .. } => {
                f(vec);
                f(elem);
                f(idx);
            }
            Self::ShuffleVector { v1, v2, .. } => {
                f(v1);
                f(v2);
            }
            Self::ExtractValue { agg, .. } => f(agg),
            Self::InsertValue { agg, elem, .. } => {
                f(agg);
                f(elem);
            }
            Self::Fence { .. } => {}
            Self::AtomicRmw { ptr, val, .. } => {
                f(ptr);
                f(val);
            }
            Self::CmpXchg {
                ptr, cmp, new_val, ..
            } => {
                f(ptr);
                f(cmp);
                f(new_val);
            }
            Self::Call { callee, args, .. } => {
                if let Callee::Indirect(op) = callee {
                    f(op);
                }
                for a in args {
                    f(a);
                }
            }
        }
    }
}

/// Basic block terminator instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Terminator {
    Ret(Option<Operand>),
    Br(BlockId),
    CondBr {
        cond: Operand,
        true_bb: BlockId,
        false_bb: BlockId,
    },
    Switch {
        cond: Operand,
        default_bb: BlockId,
        cases: Vec<(u128, BlockId)>,
    },
    Unreachable,
}

impl Terminator {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Self::Ret(_) | Self::Unreachable => Vec::new(),
            Self::Br(bb) => vec![*bb],
            Self::CondBr {
                true_bb, false_bb, ..
            } => vec![*true_bb, *false_bb],
            Self::Switch {
                default_bb, cases, ..
            } => {
                let mut out = Vec::with_capacity(1 + cases.len());
                out.push(*default_bb);
                for &(_, bb) in cases {
                    out.push(bb);
                }
                out
            }
        }
    }

    pub fn visit_operands(&self, mut f: impl FnMut(&Operand)) {
        match self {
            Self::Ret(Some(op)) => f(op),
            Self::CondBr { cond, .. } | Self::Switch { cond, .. } => f(cond),
            Self::Ret(None) | Self::Br(_) | Self::Unreachable => {}
        }
    }

    pub fn visit_operands_mut(&mut self, mut f: impl FnMut(&mut Operand)) {
        match self {
            Self::Ret(Some(op)) => f(op),
            Self::CondBr { cond, .. } | Self::Switch { cond, .. } => f(cond),
            Self::Ret(None) | Self::Br(_) | Self::Unreachable => {}
        }
    }

    pub fn visit_successors_mut(&mut self, mut f: impl FnMut(&mut BlockId)) {
        match self {
            Self::Ret(_) | Self::Unreachable => {}
            Self::Br(bb) => f(bb),
            Self::CondBr {
                true_bb, false_bb, ..
            } => {
                f(true_bb);
                f(false_bb);
            }
            Self::Switch {
                default_bb, cases, ..
            } => {
                f(default_bb);
                for (_, bb) in cases {
                    f(bb);
                }
            }
        }
    }
}

/// One basic block in a [`PsbFunction`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BasicBlock {
    pub id: BlockId,
    pub insts: Vec<Inst>,
    pub term: Terminator,
}

impl BasicBlock {
    /// Number of instructions in this block, counting the terminator as 1.
    pub fn inst_count(&self) -> usize {
        self.insts.len() + 1
    }
}

/// Decoded LLVM parameter attributes relevant to PSB codegen.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ParamAttrs {
    pub noalias: bool,
    pub readonly: bool,
    pub align: u32,
}

/// A function parameter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Param {
    pub value: ValueId,
    pub ty: TypeId,
    pub attrs: ParamAttrs,
}

/// A decoded LLVM function (either a definition with basic blocks or an
/// external declaration/intrinsic).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PsbFunction {
    pub id: FuncId,
    pub name: String,
    pub fn_ty: TypeId,
    pub ret_ty: TypeId,
    pub params: Vec<Param>,
    pub is_declaration: bool,
    pub is_kernel: bool,
    pub is_noinline: bool,
    /// Type of each local [`ValueId`], indexed by `ValueId.0`.
    pub values: Vec<TypeId>,
    pub blocks: Vec<BasicBlock>,
}

impl PsbFunction {
    /// Total instructions across all basic blocks (including terminators).
    pub fn inst_count(&self) -> usize {
        self.blocks.iter().map(BasicBlock::inst_count).sum()
    }

    pub fn alloc_value(&mut self, ty: TypeId) -> ValueId {
        let id = ValueId(self.values.len() as u32);
        self.values.push(ty);
        id
    }

    pub fn value_ty(&self, v: ValueId) -> TypeId {
        self.values[v.0 as usize]
    }
}

/// A module-scope global variable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GlobalVar {
    pub id: GlobalId,
    pub name: String,
    pub value_ty: TypeId,
    pub ptr_ty: TypeId,
    pub addrspace: u32,
    pub is_const: bool,
    pub is_external: bool,
    pub initializer: Option<Constant>,
    pub section: Option<String>,
}

/// A Metal `[[function_constant(index)]]` global decoded from
/// `@llvm.global.annotations`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PsbFunctionConstant {
    pub global: GlobalId,
    pub index: u32,
    pub name: String,
    pub value_ty: TypeId,
    /// Best-effort Itanium type encoding for `MTLFunctionConstant` reflection.
    pub encoding: String,
}

/// A complete decoded LLVM module ready for provenance analysis, call-site
/// merging, and SPIR-V PhysicalStorageBuffer emission.
#[derive(Clone, Debug)]
pub struct PsbModule {
    pub triple: String,
    pub datalayout: String,
    pub types: Vec<LlvmType>,
    pub globals: Vec<GlobalVar>,
    pub functions: Vec<PsbFunction>,
    pub function_constants: Vec<PsbFunctionConstant>,
}

impl PsbModule {
    pub fn ty(&self, id: TypeId) -> &LlvmType {
        &self.types[id.0 as usize]
    }

    pub fn func(&self, id: FuncId) -> &PsbFunction {
        &self.functions[id.0 as usize]
    }

    pub fn func_mut(&mut self, id: FuncId) -> &mut PsbFunction {
        &mut self.functions[id.0 as usize]
    }

    pub fn global(&self, id: GlobalId) -> &GlobalVar {
        &self.globals[id.0 as usize]
    }

    pub fn find_function(&self, name: &str) -> Option<FuncId> {
        self.functions
            .iter()
            .find(|f| f.name == name)
            .map(|f| f.id)
    }

    pub fn kernels(&self) -> impl Iterator<Item = &PsbFunction> {
        self.functions
            .iter()
            .filter(|f| f.is_kernel && !f.is_declaration)
    }

    pub fn defined_functions(&self) -> impl Iterator<Item = &PsbFunction> {
        self.functions.iter().filter(|f| !f.is_declaration)
    }

    pub fn get_or_intern_type(&mut self, ty: LlvmType) -> TypeId {
        if let Some(pos) = self.types.iter().position(|t| *t == ty) {
            return TypeId(pos as u32);
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(ty);
        id
    }

    /// Compute `(alloc_size_bytes, align_bytes)` under `spir64-unknown-unknown`
    /// data layout (`e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-...`).
    pub fn type_size_align(&self, id: TypeId) -> (u64, u64) {
        match self.ty(id) {
            LlvmType::Void | LlvmType::Label | LlvmType::Metadata | LlvmType::Function { .. } => {
                (0, 1)
            }
            LlvmType::Opaque(_) => (0, 1),
            LlvmType::Half => (2, 2),
            LlvmType::Float => (4, 4),
            LlvmType::Double => (8, 8),
            LlvmType::Pointer { .. } => (8, 8),
            LlvmType::Integer(bits) => {
                let bytes = u64::from(*bits).div_ceil(8).max(1);
                let align = bytes.next_power_of_two().min(8);
                (bytes, align)
            }
            LlvmType::Vector { elem, lanes } => {
                let (es, _) = self.type_size_align(*elem);
                let raw = es * u64::from(*lanes);
                let align = raw.next_power_of_two();
                let alloc = align_up(raw, align);
                (alloc, align)
            }
            LlvmType::Array { elem, count } => {
                let (es, ea) = self.type_size_align(*elem);
                (es * *count, ea)
            }
            LlvmType::Struct { fields, packed, .. } => {
                let mut offset = 0u64;
                let mut max_align = 1u64;
                for &f in fields {
                    let (fs, fa) = self.type_size_align(f);
                    let align = if *packed { 1 } else { fa };
                    max_align = max_align.max(align);
                    offset = align_up(offset, align) + fs;
                }
                (align_up(offset, max_align), max_align)
            }
        }
    }

    /// Verify SSA dominance, phi predecessor matching, CFG targets, and CFG
    /// reducibility for a defined function.
    pub fn verify_function(&self, func_id: FuncId) -> Result<(), TranslateError> {
        verify_function(self.func(func_id))
    }
}

fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 { val } else { val + (align - rem) }
}

/// Verify SSA dominance, phi predecessor integrity, valid CFG edges, and CFG
/// reducibility for one [`PsbFunction`].
pub fn verify_function(func: &PsbFunction) -> Result<(), TranslateError> {
    if func.is_declaration {
        return Ok(());
    }
    let n = func.blocks.len();
    if n == 0 {
        return Err(verify_err(format!(
            "function {} has no basic blocks",
            func.name
        )));
    }
    for (idx, bb) in func.blocks.iter().enumerate() {
        if bb.id.0 as usize != idx {
            return Err(verify_err(format!(
                "function {} block {idx} has mismatched id {:?}",
                func.name, bb.id
            )));
        }
    }

    // Build CFG predecessors and validate successor bounds.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, bb) in func.blocks.iter().enumerate() {
        for s in bb.term.successors() {
            let si = s.0 as usize;
            if si >= n {
                return Err(verify_err(format!(
                    "function {} block {b} branches to out-of-range block {si}",
                    func.name
                )));
            }
            succs[b].push(si);
            preds[si].push(b);
        }
    }

    // Reachability from entry (block 0) and DFS tree for reducibility check.
    let reachable = compute_reachable(n, &succs);

    // Compute dominators on reachable blocks.
    let idom = compute_idom(n, &preds, &succs, &reachable);

    // Reducibility check: every backedge `u -> v` (where `v` is an ancestor of
    // `u` in DFS spanning tree) or any edge entering an SCC must satisfy
    // `v` dominates `u`. Standard Tarjan / DFS back-edge + cross-edge check:
    // a CFG is reducible iff every cycle has a single entry, which holds iff
    // removing all edges `u -> v` where `v` dominates `u` leaves a DAG.
    let mut non_back_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        if !reachable[b] {
            continue;
        }
        for &s in &succs[b] {
            if !dominates(&idom, s, b) {
                non_back_succs[b].push(s);
            }
        }
    }
    if has_cycle(n, &reachable, &non_back_succs) {
        return Err(verify_err(format!(
            "function {} has an irreducible CFG cycle",
            func.name
        )));
    }

    // Map each SSA ValueId to its defining block (None for params -> entry 0).
    let mut def_block: Vec<Option<usize>> = vec![None; func.values.len()];
    for p in &func.params {
        def_block[p.value.0 as usize] = Some(0);
    }
    for (b, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let Some(res) = inst.result {
                if def_block[res.0 as usize].is_some() {
                    return Err(verify_err(format!(
                        "function {} defines value {:?} more than once",
                        func.name, res
                    )));
                }
                def_block[res.0 as usize] = Some(b);
            }
        }
    }

    // Check phi incoming sets and SSA dominance on reachable blocks.
    for (b, bb) in func.blocks.iter().enumerate() {
        if !reachable[b] {
            continue;
        }
        let reach_preds: HashSet<usize> = preds[b]
            .iter()
            .copied()
            .filter(|&p| reachable[p])
            .collect();
        let mut seen_non_phi = false;
        let mut seen_in_block: HashSet<ValueId> = HashSet::new();
        if b == 0 {
            for p in &func.params {
                seen_in_block.insert(p.value);
            }
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            match &inst.kind {
                InstKind::Phi { incoming, .. } => {
                    if seen_non_phi {
                        return Err(verify_err(format!(
                            "function {} block {b} has phi after non-phi at index {ii}",
                            func.name
                        )));
                    }
                    let mut phi_preds: HashSet<usize> = HashSet::new();
                    for (op, inc_bb) in incoming {
                        let p = inc_bb.0 as usize;
                        if !reachable[p] {
                            continue;
                        }
                        phi_preds.insert(p);
                        if !reach_preds.contains(&p) {
                            return Err(verify_err(format!(
                                "function {} block {b} phi references non-predecessor block {p}",
                                func.name
                            )));
                        }
                        if let Some(v) = op.as_value() {
                            let Some(db) = def_block.get(v.0 as usize).copied().flatten() else {
                                return Err(verify_err(format!(
                                    "function {} block {b} phi uses undefined value {:?}",
                                    func.name, v
                                )));
                            };
                            if !dominates(&idom, db, p) {
                                return Err(verify_err(format!(
                                    "function {} block {b} phi value {:?} (def bb{db}) does not dominate incoming bb{p}",
                                    func.name, v
                                )));
                            }
                        }
                    }
                    for &rp in &reach_preds {
                        if !phi_preds.contains(&rp) {
                            return Err(verify_err(format!(
                                "function {} block {b} phi missing reachable predecessor bb{rp}",
                                func.name
                            )));
                        }
                    }
                }
                _ => {
                    seen_non_phi = true;
                    let mut err: Option<TranslateError> = None;
                    inst.kind.visit_operands(|op| {
                        if err.is_some() {
                            return;
                        }
                        if let Some(v) = op.as_value() {
                            let Some(db) = def_block.get(v.0 as usize).copied().flatten() else {
                                err = Some(verify_err(format!(
                                    "function {} block {b} uses undefined value {:?}",
                                    func.name, v
                                )));
                                return;
                            };
                            let ok = if db == b {
                                seen_in_block.contains(&v)
                            } else {
                                dominates(&idom, db, b)
                            };
                            if !ok {
                                err = Some(verify_err(format!(
                                    "function {} block {b} inst {ii} uses {:?} (def bb{db}) not dominating bb{b}",
                                    func.name, v
                                )));
                            }
                        }
                    });
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
            }
            if let Some(res) = inst.result {
                seen_in_block.insert(res);
            }
        }
        let mut err: Option<TranslateError> = None;
        bb.term.visit_operands(|op| {
            if err.is_some() {
                return;
            }
            if let Some(v) = op.as_value() {
                let Some(db) = def_block.get(v.0 as usize).copied().flatten() else {
                    err = Some(verify_err(format!(
                        "function {} block {b} terminator uses undefined value {:?}",
                        func.name, v
                    )));
                    return;
                };
                let ok = if db == b {
                    seen_in_block.contains(&v)
                } else {
                    dominates(&idom, db, b)
                };
                if !ok {
                    err = Some(verify_err(format!(
                        "function {} block {b} terminator uses {:?} (def bb{db}) not dominating bb{b}",
                        func.name, v
                    )));
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    }

    Ok(())
}

fn verify_err(msg: String) -> TranslateError {
    TranslateError::one(Diagnostic::new(Phase::IrVerification, msg))
}

pub(crate) fn compute_reachable(n: usize, succs: &[Vec<usize>]) -> Vec<bool> {
    let mut reachable = vec![false; n];
    if n == 0 {
        return reachable;
    }
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if v < n && !reachable[v] {
                reachable[v] = true;
                stack.push(v);
            }
        }
    }
    reachable
}

/// Cooper-Harvey-Kennedy iterative dominator tree on reachable blocks.
pub(crate) fn compute_idom(
    n: usize,
    preds: &[Vec<usize>],
    succs: &[Vec<usize>],
    reachable: &[bool],
) -> Vec<Option<usize>> {
    // Compute reverse post-order via iterative DFS from entry 0.
    let mut postorder = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    if n > 0 && reachable[0] {
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((u, next_idx)) = stack.last_mut() {
            let u_val = *u;
            if *next_idx < succs[u_val].len() {
                let v = succs[u_val][*next_idx];
                *next_idx += 1;
                if v < n && !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                postorder.push(u_val);
                stack.pop();
            }
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let mut rpo_num: HashMap<usize, usize> = HashMap::with_capacity(rpo.len());
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_num.insert(b, idx);
    }

    let mut idom: Vec<Option<usize>> = vec![None; n];
    if n > 0 && reachable[0] {
        idom[0] = Some(0);
    }

    let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
        while b1 != b2 {
            while rpo_num[&b1] > rpo_num[&b2] {
                b1 = idom[b1].unwrap();
            }
            while rpo_num[&b2] > rpo_num[&b1] {
                b2 = idom[b2].unwrap();
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom),
                    });
                }
            }
            if idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

pub(crate) fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    if idom[a].is_none() || idom[b].is_none() {
        return false;
    }
    loop {
        if a == b {
            return true;
        }
        let Some(parent) = idom[b] else {
            return false;
        };
        if parent == b {
            return false;
        }
        b = parent;
    }
}

fn has_cycle(n: usize, reachable: &[bool], succs: &[Vec<usize>]) -> bool {
    // 0 = unvisited, 1 = on stack, 2 = done
    let mut color = vec![0u8; n];
    for start in 0..n {
        if !reachable[start] || color[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        color[start] = 1;
        while let Some((u, idx)) = stack.last_mut() {
            let u_val = *u;
            if *idx < succs[u_val].len() {
                let v = succs[u_val][*idx];
                *idx += 1;
                if color[v] == 1 {
                    return true;
                }
                if color[v] == 0 {
                    color[v] = 1;
                    stack.push((v, 0));
                }
            } else {
                color[u_val] = 2;
                stack.pop();
            }
        }
    }
    false
}

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bb{}", self.0)
    }
}
