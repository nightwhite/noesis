//! Canonical Typed SSA/CFG Intermediate Representation (`NIR`).
//!
//! `NIR` eliminates the dual-IR split between `!N1` (compact reflex capsules)
//! and `!N2` (general systems dialect) by unifying both into a single typed,
//! explicit-CFG basic-block SSA representation with native inline `@Q8`
//! [`ReflexCell`] tables, columnar [`NirSchema`] definitions, and linear
//! capability types (`ro<T>`, `mut<T>`, `soa_ro<S>`, `soa_mut<S>`, `arena`).

use std::fmt;

use crate::ir::ReflexCell;
use crate::nir::codec::encode_canonical_payload;
use crate::nir::hash::{blake3_256, digest_to_hex};
use crate::sys::ast::{
    is_valid_align, is_valid_simd_spec, CmpOp, ContractClause, ReduceKind, ScalarType, SimdBinOp,
    SimdCmpOp, SimdReduceOp,
};

/// Origin dialect of a lowered `NirModule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NirDialect {
    /// Lowered from `!N1` reflex capsule (total-arithmetic reflex ops + inline `@Q8` cells).
    ReflexN1,
    /// Lowered from `!N2` general-purpose native systems dialect.
    SystemsN2,
}

impl NirDialect {
    pub fn name(self) -> &'static str {
        match self {
            Self::ReflexN1 => "reflex-n1",
            Self::SystemsN2 => "systems-n2",
        }
    }
}

/// Typed SSA value identifier (`%v0`, `%v1`, ...), densely indexed into `NirFunction::value_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

/// Typed mutable local stack slot identifier (`$s0`, `$s1`, ...), densely indexed into `NirFunction::slots`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u32);

/// Explicit CFG basic block identifier (`bb0`, `bb1`, ...), densely indexed into `NirFunction::blocks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

/// Single columnar field in a `NirSchema`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NirSchemaField {
    pub name: String,
    pub ty: ScalarType,
}

/// Top-level columnar Struct-of-Arrays (SoA) data layout schema.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NirSchema {
    pub name: String,
    pub align: Option<u16>,
    pub fields: Vec<NirSchemaField>,
}

impl NirSchema {
    pub fn field(&self, name: &str) -> Option<&NirSchemaField> {
        self.fields.iter().find(|f| f.name == name)
    }
}

/// Unified static type system for `NIR`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum NirType {
    /// Machine scalar primitive (`i8`..`i128`, `u8`..`u128`, `usize`, `f16`, `bf16`, `f32`, `f64`, `bool`).
    Scalar(ScalarType),
    /// Portable fixed-width SIMD vector (`vec<T, Lanes>`).
    Vec(ScalarType, u16),
    /// Immutable linear slice capability (`ro<T>`).
    RoSlice(ScalarType),
    /// Exclusive mutable linear slice capability (`mut<T>`).
    MutSlice(ScalarType),
    /// Linear move-only heap buffer capability (`own<T>`).
    Own(ScalarType),
    /// Immutable columnar SoA table capability (`soa_ro<Schema>`).
    SoaRo(String),
    /// Exclusive mutable columnar SoA table capability (`soa_mut<Schema>`).
    SoaMut(String),
    /// Zero-unwind register algebraic result (`res<T, E>`).
    Res(ScalarType, ScalarType),
    /// Linear bump-allocation memory region (`arena`).
    Arena,
    /// Void return type.
    Void,
    /// 1D dense `f64` vector produced by `!N1` reflex operations (`L`, `W`, `V`, 1D `G`).
    ReflexVec,
    /// 2D dense `f64` sequence/trajectory produced by `!N1` nested `G` generators.
    ReflexSeq,
    /// Mutable builder buffer slot backing lowered `!N1` `G` generator loops.
    ReflexBuf,
    /// Polymorphic `!N1` reflex value when dynamic branches return mixed scalar/vec ranks.
    ReflexDyn,
}

impl NirType {
    pub fn display_name(&self) -> String {
        match self {
            Self::Scalar(s) => s.name().to_string(),
            Self::Vec(s, lanes) => format!("vec<{}, {lanes}>", s.name()),
            Self::RoSlice(s) => format!("ro<{}>", s.name()),
            Self::MutSlice(s) => format!("mut<{}>", s.name()),
            Self::Own(s) => format!("own<{}>", s.name()),
            Self::SoaRo(name) => format!("soa_ro<{name}>"),
            Self::SoaMut(name) => format!("soa_mut<{name}>"),
            Self::Res(ok, err) => format!("res<{}, {}>", ok.name(), err.name()),
            Self::Arena => "arena".to_string(),
            Self::Void => "void".to_string(),
            Self::ReflexVec => "vec<f64>".to_string(),
            Self::ReflexSeq => "seq<f64>".to_string(),
            Self::ReflexBuf => "buf<f64>".to_string(),
            Self::ReflexDyn => "dyn<reflex>".to_string(),
        }
    }

    pub fn slice_elem(&self) -> Option<ScalarType> {
        match self {
            Self::RoSlice(t) | Self::MutSlice(t) | Self::Own(t) => Some(*t),
            _ => None,
        }
    }
}

/// Strictly typed immediate constant operand in `NIR`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NirConst {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    U128(u128),
    Usize(u64),
    /// IEEE-754 binary16 raw bit pattern.
    F16(u16),
    /// BFloat16 raw bit pattern.
    BF16(u16),
    F32(f32),
    F64(f64),
    Bool(bool),
}

impl NirConst {
    pub fn ty(self) -> NirType {
        NirType::Scalar(match self {
            Self::I8(_) => ScalarType::I8,
            Self::I16(_) => ScalarType::I16,
            Self::I32(_) => ScalarType::I32,
            Self::I64(_) => ScalarType::I64,
            Self::I128(_) => ScalarType::I128,
            Self::U8(_) => ScalarType::U8,
            Self::U16(_) => ScalarType::U16,
            Self::U32(_) => ScalarType::U32,
            Self::U64(_) => ScalarType::U64,
            Self::U128(_) => ScalarType::U128,
            Self::Usize(_) => ScalarType::Usize,
            Self::F16(_) => ScalarType::F16,
            Self::BF16(_) => ScalarType::BF16,
            Self::F32(_) => ScalarType::F32,
            Self::F64(_) => ScalarType::F64,
            Self::Bool(_) => ScalarType::Bool,
        })
    }

    pub fn format_short(self) -> String {
        match self {
            Self::I8(v) => format!("{v}i8"),
            Self::I16(v) => format!("{v}i16"),
            Self::I32(v) => format!("{v}i32"),
            Self::I64(v) => format!("{v}i64"),
            Self::I128(v) => format!("{v}i128"),
            Self::U8(v) => format!("{v}u8"),
            Self::U16(v) => format!("{v}u16"),
            Self::U32(v) => format!("{v}u32"),
            Self::U64(v) => format!("{v}u64"),
            Self::U128(v) => format!("{v}u128"),
            Self::Usize(v) => format!("{v}usize"),
            Self::F16(bits) => format!("0x{bits:04x}f16"),
            Self::BF16(bits) => format!("0x{bits:04x}bf16"),
            Self::F32(v) => format!("{v}f32"),
            Self::F64(v) => format!("{v}f64"),
            Self::Bool(v) => format!("{v}"),
        }
    }
}

/// Operand in an `NIR` instruction or terminator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NirOperand {
    Value(ValueId),
    Const(NirConst),
}

impl NirOperand {
    pub fn format_short(self) -> String {
        match self {
            Self::Value(v) => format!("%v{}", v.0),
            Self::Const(c) => c.format_short(),
        }
    }
}

/// Unified binary operations across `!N1` and `!N2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NirBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    /// Euclidean floor-modulo in `[0, |b|)` (`!N1` `M`).
    EuclidMod,
    /// Safe power `pow(a, b)` (`!N1` `P`).
    Pow,
    Min,
    Max,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Atan2,
    /// Inner product `dot(vec_a, vec_b)` -> `f64` (`!N1` `D`).
    Dot,
    /// Wrapped Euclidean vector element lookup `vec[floor(idx) rem len]` (`!N1` `X`).
    VecIndex,
    /// Float-valued strict greater-than (`1.0` / `0.0`, broadcasts over `ReflexVec`; `!N1` `>`).
    GtFloat,
    /// Float-valued strict less-than (`1.0` / `0.0`, broadcasts over `ReflexVec`; `!N1` `<`).
    LtFloat,
    /// Zero-UB bitwise rotate-left.
    Rotl,
    /// Zero-UB bitwise rotate-right.
    Rotr,
    /// Zero-UB saturating integer addition.
    AddSat,
    /// Zero-UB saturating integer subtraction.
    SubSat,
    /// Widening integer multiplication high half.
    MulHi,
}

impl NirBinOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Rem => "rem",
            Self::EuclidMod => "euclid_mod",
            Self::Pow => "pow",
            Self::Min => "min",
            Self::Max => "max",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::Atan2 => "atan2",
            Self::Dot => "dot",
            Self::VecIndex => "vec_index",
            Self::GtFloat => "gt_f64",
            Self::LtFloat => "lt_f64",
            Self::Rotl => "rotl",
            Self::Rotr => "rotr",
            Self::AddSat => "add_sat",
            Self::SubSat => "sub_sat",
            Self::MulHi => "mul_hi",
        }
    }
}

/// Unified unary operations across `!N1` and `!N2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NirUnaryOp {
    Neg,
    Abs,
    Not,
    Sqrt,
    Sin,
    Cos,
    Tanh,
    Exp,
    Floor,
    Popcnt,
    /// ArgMax index over `ReflexVec` -> `f64` (`!N1` `R`).
    ArgMax,
    /// Sum reduction over `ReflexVec` -> `f64` (`!N1` `Z`).
    Sum,
    /// Zero-UB count leading zeros.
    Clz,
    /// Zero-UB count trailing zeros.
    Ctz,
    /// Byte swap.
    Bswap,
    /// Bit reverse.
    Bitrev,
}

impl NirUnaryOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Not => "not",
            Self::Sqrt => "sqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Exp => "exp",
            Self::Floor => "floor",
            Self::Popcnt => "popcnt",
            Self::ArgMax => "argmax",
            Self::Sum => "sum",
            Self::Clz => "clz",
            Self::Ctz => "ctz",
            Self::Bswap => "bswap",
            Self::Bitrev => "bitrev",
        }
    }
}

fn cmp_name(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "eq",
        CmpOp::Ne => "ne",
        CmpOp::Lt => "lt",
        CmpOp::Le => "le",
        CmpOp::Gt => "gt",
        CmpOp::Ge => "ge",
    }
}

/// Single SSA or effectful instruction inside a [`NirBlock`].
///
/// The type of every destination `ValueId` is recorded authoritatively in
/// `NirFunction::value_types[dst.0]`.
#[derive(Debug, Clone, PartialEq)]
pub enum NirInst {
    /// Materialize a constant or copy an SSA value.
    Copy { dst: ValueId, src: NirOperand },
    /// Load current value from a mutable local stack slot (`$sN`).
    SlotLoad { dst: ValueId, slot: SlotId },
    /// Store a value into a mutable local stack slot (`$sN`).
    SlotStore { slot: SlotId, value: NirOperand },
    /// Query length of a slice or SoA table capability -> `usize`.
    Len { dst: ValueId, src: ValueId },
    /// Overflow-checked `usize` multiplication (`mul_checked`).
    MulChecked {
        dst: ValueId,
        lhs: NirOperand,
        rhs: NirOperand,
    },
    /// Binary arithmetic, bitwise, or reflex vector operation.
    BinOp {
        dst: ValueId,
        op: NirBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    },
    /// Fused multiply-add `a * b + c`.
    Fma {
        dst: ValueId,
        a: NirOperand,
        b: NirOperand,
        c: NirOperand,
    },
    /// Clamp `x` to `[lo, hi]`.
    Clamp {
        dst: ValueId,
        x: NirOperand,
        lo: NirOperand,
        hi: NirOperand,
    },
    /// Unary arithmetic, math intrinsic, or reflex vector reduction.
    UnaryOp {
        dst: ValueId,
        op: NirUnaryOp,
        src: NirOperand,
    },
    /// Typed scalar comparison -> `bool`.
    Cmp {
        dst: ValueId,
        op: CmpOp,
        lhs: NirOperand,
        rhs: NirOperand,
    },
    /// Eager branchless select `cond ? on_true : on_false`.
    Select {
        dst: ValueId,
        cond: NirOperand,
        on_true: NirOperand,
        on_false: NirOperand,
    },
    /// Explicit numeric/bool conversion to `value_types[dst]`.
    Cast { dst: ValueId, src: NirOperand },
    /// Proven-in-bounds slice element load (`ld`).
    SliceLoad {
        dst: ValueId,
        slice: ValueId,
        index: NirOperand,
    },
    /// Proven-in-bounds mutable slice element store (`st`).
    SliceStore {
        slice: ValueId,
        index: NirOperand,
        value: NirOperand,
    },
    /// Architectural non-faulting cache prefetch hint (`prefetch`).
    Prefetch { slice: ValueId, index: NirOperand },
    /// Entry/control proof guard `guard <= lhs rhs` (returns safe zero/void if violated).
    GuardLe { lhs: NirOperand, rhs: NirOperand },
    /// Entry/control power-of-2 proof guard `guard_pow2 op`.
    GuardPow2 { op: NirOperand },
    /// Linear bump allocation from an `arena` capability (`arena_alloc`).
    ArenaAlloc {
        dst: ValueId,
        arena: ValueId,
        count: NirOperand,
        align: Option<u16>,
    },
    /// Disjoint mutable slice partition (`split_mut`).
    SplitMut {
        src: ValueId,
        mid: NirOperand,
        left: ValueId,
        right: ValueId,
    },
    /// Zero-cost immutable columnar projection from `soa_ro`/`soa_mut` (`col_ro`).
    ColRo {
        dst: ValueId,
        table: ValueId,
        field: String,
    },
    /// Zero-cost exclusive mutable columnar projection from `soa_mut` (`col_mut`).
    ColMut {
        dst: ValueId,
        table: ValueId,
        field: String,
    },
    /// Construct successful `res<T, E>` value (`ok`).
    ResOk { dst: ValueId, value: NirOperand },
    /// Construct error `res<T, E>` value (`err`).
    ResErr { dst: ValueId, error: NirOperand },
    /// Inspect `res<T, E>` discriminant (`is_ok`) -> `bool`.
    ResIsOk { dst: ValueId, res: ValueId },
    /// Extract `ok` payload from `res<T, E>` (`unwrap_ok`).
    ResUnwrapOk { dst: ValueId, res: ValueId },
    /// Extract `err` payload from `res<T, E>` (`unwrap_err`).
    ResUnwrapErr { dst: ValueId, res: ValueId },
    /// Internal function call (`call`).
    Call {
        dst: Option<ValueId>,
        callee: String,
        args: Vec<NirOperand>,
    },
    /// Element-level `@Q8` Reflex Cell dequantized load (`!N2` `q8_ld`) -> `f32`.
    Q8Load {
        dst: ValueId,
        cell_id: u16,
        row: NirOperand,
        col: NirOperand,
    },
    /// Row-level `@Q8` Reflex Cell dequantized lookup (`!N1` `L ~id idx`) -> `vec<f64>`.
    CellLookup {
        dst: ValueId,
        cell_id: u16,
        row_index: NirOperand,
    },
    /// Quantized `@Q8` matrix-vector product (`!N1` `W ~id vec`) -> `vec<f64>`.
    CellMatVec {
        dst: ValueId,
        cell_id: u16,
        vector: NirOperand,
    },
    /// Fixed-length dense `f64` vector construction (`!N1` `V n ...`) -> `vec<f64>`.
    VecPack {
        dst: ValueId,
        items: Vec<NirOperand>,
    },
    /// Initialize a bounded reflex generator sequence buffer in `slot`.
    SeqBufNew { slot: SlotId, capacity: u16 },
    /// Append one scalar or vector element to a reflex generator sequence buffer.
    SeqBufPush { slot: SlotId, elem: NirOperand },
    /// Finalize a reflex generator sequence buffer into `vec<f64>` or `seq<f64>`.
    SeqBufFinish { dst: ValueId, slot: SlotId },
    /// Function precondition contract (`requires`).
    Requires(ContractClause),
    /// Function postcondition contract (`ensures`).
    Ensures(ContractClause),
    /// Linear move-only heap allocation (`own_alloc`).
    OwnAlloc {
        dst: ValueId,
        count: NirOperand,
        align: Option<u16>,
    },
    /// Non-aliasing read-only borrow of a live `own<T>` (`own_ro`).
    OwnRo { dst: ValueId, owner: ValueId },
    /// Non-aliasing exclusive mutable borrow of a live `own<T>` (`own_mut`).
    OwnMut { dst: ValueId, owner: ValueId },
    /// Linear ownership move transfer (`own_move`).
    OwnMove { dst: ValueId, src: ValueId },
    /// Linear heap deallocation consuming an `own<T>` (`own_free`).
    OwnFree { owner: ValueId },
    /// Portable SIMD broadcast (`v_splat`): target `NirType::Vec(T, L)` stored in `value_types[dst]`.
    VSplat { dst: ValueId, value: NirOperand },
    /// Proven-in-bounds SIMD vector load (`v_load`).
    VLoad {
        dst: ValueId,
        slice: ValueId,
        index: NirOperand,
    },
    /// Proven-in-bounds SIMD vector store (`v_store`).
    VStore {
        slice: ValueId,
        index: NirOperand,
        value: NirOperand,
    },
    /// Elementwise binary SIMD ALU op (`v_add`..`v_xor`).
    VBinOp {
        dst: ValueId,
        op: SimdBinOp,
        lhs: NirOperand,
        rhs: NirOperand,
    },
    /// Elementwise SIMD FMA (`v_fma`).
    VFma {
        dst: ValueId,
        a: NirOperand,
        b: NirOperand,
        c: NirOperand,
    },
    /// Elementwise SIMD comparison (`v_cmp_*`).
    VCmp {
        dst: ValueId,
        op: SimdCmpOp,
        lhs: NirOperand,
        rhs: NirOperand,
    },
    /// Masked SIMD lane select (`v_select`).
    VSelect {
        dst: ValueId,
        mask: NirOperand,
        on_true: NirOperand,
        on_false: NirOperand,
    },
    /// Horizontal SIMD reduction (`v_hadd`, `v_hmax`, `v_hmin`).
    VReduce {
        dst: ValueId,
        op: SimdReduceOp,
        vec: NirOperand,
    },
    /// Statically checked SIMD lane extraction (`v_extract`).
    VExtract {
        dst: ValueId,
        vec: NirOperand,
        lane: u16,
    },
    /// Statically checked two-vector SIMD shuffle (`v_shuffle`).
    VShuffle {
        dst: ValueId,
        lhs: NirOperand,
        rhs: NirOperand,
        indices: Vec<u16>,
    },
}

impl NirInst {
    /// Returns every `ValueId` defined by this instruction (0, 1, or 2 for `SplitMut`).
    pub fn defined_values(&self) -> Vec<ValueId> {
        match self {
            Self::Copy { dst, .. }
            | Self::SlotLoad { dst, .. }
            | Self::Len { dst, .. }
            | Self::MulChecked { dst, .. }
            | Self::BinOp { dst, .. }
            | Self::Fma { dst, .. }
            | Self::Clamp { dst, .. }
            | Self::UnaryOp { dst, .. }
            | Self::Cmp { dst, .. }
            | Self::Select { dst, .. }
            | Self::Cast { dst, .. }
            | Self::SliceLoad { dst, .. }
            | Self::ArenaAlloc { dst, .. }
            | Self::OwnAlloc { dst, .. }
            | Self::OwnRo { dst, .. }
            | Self::OwnMut { dst, .. }
            | Self::OwnMove { dst, .. }
            | Self::ColRo { dst, .. }
            | Self::ColMut { dst, .. }
            | Self::ResOk { dst, .. }
            | Self::ResErr { dst, .. }
            | Self::ResIsOk { dst, .. }
            | Self::ResUnwrapOk { dst, .. }
            | Self::ResUnwrapErr { dst, .. }
            | Self::Q8Load { dst, .. }
            | Self::CellLookup { dst, .. }
            | Self::CellMatVec { dst, .. }
            | Self::VecPack { dst, .. }
            | Self::SeqBufFinish { dst, .. }
            | Self::VSplat { dst, .. }
            | Self::VLoad { dst, .. }
            | Self::VBinOp { dst, .. }
            | Self::VFma { dst, .. }
            | Self::VCmp { dst, .. }
            | Self::VSelect { dst, .. }
            | Self::VReduce { dst, .. }
            | Self::VExtract { dst, .. }
            | Self::VShuffle { dst, .. } => vec![*dst],
            Self::SplitMut { left, right, .. } => vec![*left, *right],
            Self::Call { dst, .. } => dst.iter().copied().collect(),
            Self::SlotStore { .. }
            | Self::SliceStore { .. }
            | Self::VStore { .. }
            | Self::Prefetch { .. }
            | Self::GuardLe { .. }
            | Self::GuardPow2 { .. }
            | Self::Requires(_)
            | Self::Ensures(_)
            | Self::OwnFree { .. }
            | Self::SeqBufNew { .. }
            | Self::SeqBufPush { .. } => Vec::new(),
        }
    }
}

/// Explicit CFG block terminator.
#[derive(Debug, Clone, PartialEq)]
pub enum NirTerminator {
    Jump(BlockId),
    CondBranch {
        cond: NirOperand,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Return(Option<NirOperand>),
    Unreachable,
}

/// Basic block in a [`NirFunction`] CFG.
#[derive(Debug, Clone, PartialEq)]
pub struct NirBlock {
    pub id: BlockId,
    pub insts: Vec<NirInst>,
    pub terminator: NirTerminator,
}

/// Function formal parameter binding an entry SSA `ValueId`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NirParam {
    pub value: ValueId,
    pub ty: NirType,
}

/// Typed mutable local stack slot.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NirSlot {
    pub id: SlotId,
    pub ty: NirType,
}

/// Structured loop classification metadata preserved on CFG loops for vectorizers & provers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NirLoopKind {
    ForRange {
        parallel: bool,
    },
    WhileLt,
    Reduce {
        kind: ReduceKind,
        acc_type: ScalarType,
    },
    ReflexGenerate {
        count: u16,
    },
}

/// Metadata linking explicit CFG blocks (`header`, `latch`, `exit`) back to a structured loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NirLoopHint {
    pub header: BlockId,
    pub latch: BlockId,
    pub exit: BlockId,
    pub kind: NirLoopKind,
}

/// Canonical typed SSA/CFG function in `NIR`.
#[derive(Debug, Clone, PartialEq)]
pub struct NirFunction {
    pub name: String,
    pub params: Vec<NirParam>,
    pub ret_type: NirType,
    /// When `true`, arithmetic ops use `!N1` total-arithmetic sanitization & broadcasting.
    pub total_arith: bool,
    /// Authoritative SSA value type table indexed by `ValueId.0`.
    pub value_types: Vec<NirType>,
    /// Mutable local stack slots indexed by `SlotId.0`.
    pub slots: Vec<NirSlot>,
    /// Explicit CFG basic blocks (`blocks[0]` is always entry `BlockId(0)`).
    pub blocks: Vec<NirBlock>,
    /// Structured loop annotations (`par_for`, `reduce_*`, `for_range`, `while_lt`, `G`).
    pub loop_hints: Vec<NirLoopHint>,
}

impl NirFunction {
    pub fn total_insts(&self) -> usize {
        self.blocks.iter().map(|b| b.insts.len()).sum()
    }
}

/// External C-ABI function declaration carried on a [`NirModule`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NirExternFn {
    pub name: String,
    pub params: Vec<NirType>,
    pub ret_type: NirType,
}

/// Complete unified Noesis Intermediate Representation (`NIR`) module.
#[derive(Debug, Clone, PartialEq)]
pub struct NirModule {
    pub dialect: NirDialect,
    pub schemas: Vec<NirSchema>,
    pub cells: Vec<ReflexCell>,
    pub extern_fns: Vec<NirExternFn>,
    pub functions: Vec<NirFunction>,
    /// Optional entry function index (`Some(0)` for `!N1` reflex capsules).
    pub entry: Option<u32>,
}

impl NirModule {
    /// Finds a `ReflexCell` by its numeric cell ID (`~<id>`).
    pub fn cell(&self, id: u16) -> Option<&ReflexCell> {
        self.cells.iter().find(|c| c.id == id)
    }

    /// Finds a `NirSchema` by name.
    pub fn schema(&self, name: &str) -> Option<&NirSchema> {
        self.schemas.iter().find(|s| s.name == name)
    }

    /// Finds a `NirExternFn` by name.
    pub fn extern_fn(&self, name: &str) -> Option<&NirExternFn> {
        self.extern_fns.iter().find(|f| f.name == name)
    }

    /// Finds a `NirFunction` by name.
    pub fn function(&self, name: &str) -> Option<&NirFunction> {
        self.functions.iter().find(|f| f.name == name)
    }

    /// Returns the entry function if present.
    pub fn entry_function(&self) -> Option<&NirFunction> {
        self.entry
            .and_then(|idx| self.functions.get(idx as usize))
            .or_else(|| self.functions.first())
    }

    /// Computes the deterministic 32-byte BLAKE3-256 structural hash of this module's
    /// canonical NIR semantics (invariant to comments/whitespace, sensitive to every
    /// semantic, opcode, type, schema, CFG, or weight change).
    pub fn structural_hash(&self) -> [u8; 32] {
        let canonical_payload = encode_canonical_payload(self);
        blake3_256(&canonical_payload)
    }

    /// Returns the 64-character lowercase hex string of [`Self::structural_hash`].
    pub fn structural_hash_hex(&self) -> String {
        digest_to_hex(&self.structural_hash())
    }

    /// Total number of basic blocks across all functions.
    pub fn total_blocks(&self) -> usize {
        self.functions.iter().map(|f| f.blocks.len()).sum()
    }

    /// Total number of SSA instructions across all functions.
    pub fn total_insts(&self) -> usize {
        self.functions.iter().map(NirFunction::total_insts).sum()
    }

    /// Validates structural well-formedness of this `NirModule` (CFG edges, dense indices,
    /// SSA single-definition invariant, cell & schema references, and call arities).
    pub fn validate(&self) -> Result<(), String> {
        if let Some(entry_idx) = self.entry {
            if (entry_idx as usize) >= self.functions.len() {
                return Err(format!(
                    "entry function index {entry_idx} out of bounds (functions: {})",
                    self.functions.len()
                ));
            }
        }

        // Validate inline Reflex Cells
        for (i, cell) in self.cells.iter().enumerate() {
            if cell.rows == 0 || cell.cols == 0 {
                return Err(format!("reflex cell ~{} has zero dimension", cell.id));
            }
            if cell.weights.len() != cell.expected_len() {
                return Err(format!(
                    "reflex cell ~{} weight length mismatch: got {}, expected {}",
                    cell.id,
                    cell.weights.len(),
                    cell.expected_len()
                ));
            }
            if !cell.scale.is_finite() || !cell.bias.is_finite() {
                return Err(format!(
                    "reflex cell ~{} has non-finite scale or bias",
                    cell.id
                ));
            }
            if self.cells[..i].iter().any(|prev| prev.id == cell.id) {
                return Err(format!("duplicate reflex cell id ~{}", cell.id));
            }
        }

        // Validate Schemas
        for (i, schema) in self.schemas.iter().enumerate() {
            if schema.fields.is_empty() {
                return Err(format!("schema `{}` has no fields", schema.name));
            }
            if self.schemas[..i].iter().any(|s| s.name == schema.name) {
                return Err(format!("duplicate schema `{}`", schema.name));
            }
        }

        // Validate External C-ABI Declarations
        for (i, ext) in self.extern_fns.iter().enumerate() {
            if self.extern_fns[..i]
                .iter()
                .any(|prev| prev.name == ext.name)
            {
                return Err(format!("duplicate extern function `{}`", ext.name));
            }
            if self.functions.iter().any(|f| f.name == ext.name) {
                return Err(format!(
                    "extern function `{}` collides with defined function",
                    ext.name
                ));
            }
            for p in &ext.params {
                if !matches!(
                    p,
                    NirType::Scalar(_) | NirType::RoSlice(_) | NirType::MutSlice(_)
                ) {
                    return Err(format!(
                        "extern function `{}` has unsupported parameter type `{}`",
                        ext.name,
                        p.display_name()
                    ));
                }
            }
            if !matches!(ext.ret_type, NirType::Void | NirType::Scalar(_)) {
                return Err(format!(
                    "extern function `{}` has unsupported return type `{}`",
                    ext.name,
                    ext.ret_type.display_name()
                ));
            }
        }

        // Validate Functions
        for (fn_idx, func) in self.functions.iter().enumerate() {
            if self.functions[..fn_idx]
                .iter()
                .any(|prev| prev.name == func.name)
            {
                return Err(format!("duplicate function `{}`", func.name));
            }
            if func.blocks.is_empty() {
                return Err(format!("function `{}` has no basic blocks", func.name));
            }
            self.validate_type(&func.ret_type, &func.name)?;
            for ty in &func.value_types {
                self.validate_type(ty, &func.name)?;
            }
            for (slot_idx, slot) in func.slots.iter().enumerate() {
                if slot.id.0 as usize != slot_idx {
                    return Err(format!(
                        "function `{}` slot index mismatch: expected {}, got {}",
                        func.name, slot_idx, slot.id.0
                    ));
                }
                self.validate_type(&slot.ty, &func.name)?;
            }

            let mut defined = vec![false; func.value_types.len()];
            for param in &func.params {
                let idx = param.value.0 as usize;
                if idx >= func.value_types.len() {
                    return Err(format!(
                        "function `{}` param %v{} out of bounds",
                        func.name, idx
                    ));
                }
                if func.value_types[idx] != param.ty {
                    return Err(format!(
                        "function `{}` param %v{} type mismatch",
                        func.name, idx
                    ));
                }
                if defined[idx] {
                    return Err(format!(
                        "function `{}` duplicate definition of %v{}",
                        func.name, idx
                    ));
                }
                defined[idx] = true;
            }

            let n_blocks = func.blocks.len();
            let n_vals = func.value_types.len();
            let n_slots = func.slots.len();

            let check_val = |v: ValueId, ctx: &str| -> Result<(), String> {
                if (v.0 as usize) >= n_vals {
                    Err(format!(
                        "function `{}` {ctx}: value %v{} out of bounds (max {n_vals})",
                        func.name, v.0
                    ))
                } else {
                    Ok(())
                }
            };
            let check_op = |op: &NirOperand, ctx: &str| -> Result<(), String> {
                if let NirOperand::Value(v) = op {
                    check_val(*v, ctx)?;
                }
                Ok(())
            };
            let check_slot = |s: SlotId, ctx: &str| -> Result<(), String> {
                if (s.0 as usize) >= n_slots {
                    Err(format!(
                        "function `{}` {ctx}: slot $s{} out of bounds (max {n_slots})",
                        func.name, s.0
                    ))
                } else {
                    Ok(())
                }
            };
            let check_bb = |b: BlockId, ctx: &str| -> Result<(), String> {
                if (b.0 as usize) >= n_blocks {
                    Err(format!(
                        "function `{}` {ctx}: block bb{} out of bounds (max {n_blocks})",
                        func.name, b.0
                    ))
                } else {
                    Ok(())
                }
            };

            for (bb_idx, block) in func.blocks.iter().enumerate() {
                if block.id.0 as usize != bb_idx {
                    return Err(format!(
                        "function `{}` block index mismatch: expected bb{}, got bb{}",
                        func.name, bb_idx, block.id.0
                    ));
                }
                for inst in &block.insts {
                    for dv in inst.defined_values() {
                        check_val(dv, "def")?;
                        if defined[dv.0 as usize] {
                            return Err(format!(
                                "function `{}` SSA violation: %v{} defined more than once",
                                func.name, dv.0
                            ));
                        }
                        defined[dv.0 as usize] = true;
                    }
                    match inst {
                        NirInst::Copy { src, .. }
                        | NirInst::UnaryOp { src, .. }
                        | NirInst::Cast { src, .. } => check_op(src, "src")?,
                        NirInst::SlotLoad { slot, .. } => check_slot(*slot, "slot_load")?,
                        NirInst::SlotStore { slot, value } => {
                            check_slot(*slot, "slot_store")?;
                            check_op(value, "slot_store")?;
                        }
                        NirInst::Len { src, .. } => check_val(*src, "len")?,
                        NirInst::MulChecked { lhs, rhs, .. }
                        | NirInst::BinOp { lhs, rhs, .. }
                        | NirInst::Cmp { lhs, rhs, .. }
                        | NirInst::GuardLe { lhs, rhs } => {
                            check_op(lhs, "lhs")?;
                            check_op(rhs, "rhs")?;
                        }
                        NirInst::Fma { a, b, c, .. } => {
                            check_op(a, "fma.a")?;
                            check_op(b, "fma.b")?;
                            check_op(c, "fma.c")?;
                        }
                        NirInst::Clamp { x, lo, hi, .. } => {
                            check_op(x, "clamp.x")?;
                            check_op(lo, "clamp.lo")?;
                            check_op(hi, "clamp.hi")?;
                        }
                        NirInst::Select {
                            cond,
                            on_true,
                            on_false,
                            ..
                        } => {
                            check_op(cond, "select.cond")?;
                            check_op(on_true, "select.true")?;
                            check_op(on_false, "select.false")?;
                        }
                        NirInst::SliceLoad { slice, index, .. }
                        | NirInst::Prefetch { slice, index } => {
                            check_val(*slice, "slice")?;
                            check_op(index, "index")?;
                        }
                        NirInst::SliceStore {
                            slice,
                            index,
                            value,
                        } => {
                            check_val(*slice, "slice_store")?;
                            check_op(index, "slice_store.index")?;
                            check_op(value, "slice_store.value")?;
                        }
                        NirInst::GuardPow2 { op } => check_op(op, "guard_pow2")?,
                        NirInst::Requires(_) | NirInst::Ensures(_) => {}
                        NirInst::ArenaAlloc {
                            arena,
                            count,
                            align,
                            ..
                        } => {
                            if let Some(a) = align {
                                if !is_valid_align(*a) {
                                    return Err(format!(
                                        "function `{}` arena_alloc has invalid alignment {a}",
                                        func.name
                                    ));
                                }
                            }
                            check_val(*arena, "arena_alloc")?;
                            check_op(count, "arena_alloc.count")?;
                        }
                        NirInst::OwnAlloc { count, align, .. } => {
                            if let Some(a) = align {
                                if !is_valid_align(*a) {
                                    return Err(format!(
                                        "function `{}` own_alloc has invalid alignment {a}",
                                        func.name
                                    ));
                                }
                            }
                            check_op(count, "own_alloc.count")?;
                        }
                        NirInst::OwnRo { owner, .. }
                        | NirInst::OwnMut { owner, .. }
                        | NirInst::OwnFree { owner } => {
                            check_val(*owner, "own")?;
                        }
                        NirInst::OwnMove { src, .. } => {
                            check_val(*src, "own_move")?;
                        }
                        NirInst::VSplat { value, .. } => {
                            check_op(value, "v_splat.value")?;
                        }
                        NirInst::VLoad { slice, index, .. } => {
                            check_val(*slice, "v_load.slice")?;
                            check_op(index, "v_load.index")?;
                        }
                        NirInst::VStore {
                            slice,
                            index,
                            value,
                        } => {
                            check_val(*slice, "v_store.slice")?;
                            check_op(index, "v_store.index")?;
                            check_op(value, "v_store.value")?;
                        }
                        NirInst::VBinOp { lhs, rhs, .. } | NirInst::VCmp { lhs, rhs, .. } => {
                            check_op(lhs, "v_op.lhs")?;
                            check_op(rhs, "v_op.rhs")?;
                        }
                        NirInst::VFma { a, b, c, .. } => {
                            check_op(a, "v_fma.a")?;
                            check_op(b, "v_fma.b")?;
                            check_op(c, "v_fma.c")?;
                        }
                        NirInst::VSelect {
                            mask,
                            on_true,
                            on_false,
                            ..
                        } => {
                            check_op(mask, "v_select.mask")?;
                            check_op(on_true, "v_select.true")?;
                            check_op(on_false, "v_select.false")?;
                        }
                        NirInst::VReduce { vec, .. } | NirInst::VExtract { vec, .. } => {
                            check_op(vec, "v_vec")?;
                        }
                        NirInst::VShuffle { lhs, rhs, .. } => {
                            check_op(lhs, "v_shuffle.lhs")?;
                            check_op(rhs, "v_shuffle.rhs")?;
                        }
                        NirInst::SplitMut { src, mid, .. } => {
                            check_val(*src, "split_mut")?;
                            check_op(mid, "split_mut.mid")?;
                        }
                        NirInst::ColRo { table, field, .. }
                        | NirInst::ColMut { table, field, .. } => {
                            check_val(*table, "col_proj")?;
                            let schema_name = match &func.value_types[table.0 as usize] {
                                NirType::SoaRo(s) | NirType::SoaMut(s) => s.as_str(),
                                other => {
                                    return Err(format!(
                                        "function `{}` col_proj on non-SoA type `{}`",
                                        func.name,
                                        other.display_name()
                                    ));
                                }
                            };
                            let schema = self.schema(schema_name).ok_or_else(|| {
                                format!(
                                    "function `{}` references unknown schema `{schema_name}`",
                                    func.name
                                )
                            })?;
                            if schema.field(field).is_none() {
                                return Err(format!(
                                    "function `{}` references unknown field `{field}` on schema `{schema_name}`",
                                    func.name
                                ));
                            }
                        }
                        NirInst::ResOk { value, .. } => check_op(value, "res_ok")?,
                        NirInst::ResErr { error, .. } => check_op(error, "res_err")?,
                        NirInst::ResIsOk { res, .. }
                        | NirInst::ResUnwrapOk { res, .. }
                        | NirInst::ResUnwrapErr { res, .. } => check_val(*res, "res")?,
                        NirInst::Call { callee, args, .. } => {
                            let expected_params = if let Some(target) = self.function(callee) {
                                target.params.len()
                            } else if let Some(ext) = self.extern_fn(callee) {
                                ext.params.len()
                            } else {
                                return Err(format!(
                                    "function `{}` calls undefined function `{callee}`",
                                    func.name
                                ));
                            };
                            if args.len() != expected_params {
                                return Err(format!(
                                    "function `{}` call to `{callee}` arity mismatch: got {}, expected {}",
                                    func.name,
                                    args.len(),
                                    expected_params
                                ));
                            }
                            for arg in args {
                                check_op(arg, "call.arg")?;
                            }
                        }
                        NirInst::Q8Load {
                            cell_id, row, col, ..
                        } => {
                            if self.cell(*cell_id).is_none() {
                                return Err(format!(
                                    "function `{}` q8_ld references undefined cell ~{cell_id}",
                                    func.name
                                ));
                            }
                            check_op(row, "q8_ld.row")?;
                            check_op(col, "q8_ld.col")?;
                        }
                        NirInst::CellLookup {
                            cell_id, row_index, ..
                        } => {
                            if self.cell(*cell_id).is_none() {
                                return Err(format!(
                                    "function `{}` cell_lookup references undefined cell ~{cell_id}",
                                    func.name
                                ));
                            }
                            check_op(row_index, "cell_lookup.row_index")?;
                        }
                        NirInst::CellMatVec {
                            cell_id, vector, ..
                        } => {
                            if self.cell(*cell_id).is_none() {
                                return Err(format!(
                                    "function `{}` cell_matvec references undefined cell ~{cell_id}",
                                    func.name
                                ));
                            }
                            check_op(vector, "cell_matvec.vector")?;
                        }
                        NirInst::VecPack { items, .. } => {
                            for item in items {
                                check_op(item, "vec_pack.item")?;
                            }
                        }
                        NirInst::SeqBufNew { slot, .. } => check_slot(*slot, "seq_buf_new")?,
                        NirInst::SeqBufPush { slot, elem } => {
                            check_slot(*slot, "seq_buf_push")?;
                            check_op(elem, "seq_buf_push.elem")?;
                        }
                        NirInst::SeqBufFinish { slot, .. } => check_slot(*slot, "seq_buf_finish")?,
                    }
                }
                match &block.terminator {
                    NirTerminator::Jump(target) => check_bb(*target, "jump")?,
                    NirTerminator::CondBranch {
                        cond,
                        then_bb,
                        else_bb,
                    } => {
                        check_op(cond, "br.cond")?;
                        check_bb(*then_bb, "br.then")?;
                        check_bb(*else_bb, "br.else")?;
                    }
                    NirTerminator::Return(Some(op)) => check_op(op, "ret")?,
                    NirTerminator::Return(None) | NirTerminator::Unreachable => {}
                }
            }

            for hint in &func.loop_hints {
                check_bb(hint.header, "loop_hint.header")?;
                check_bb(hint.latch, "loop_hint.latch")?;
                check_bb(hint.exit, "loop_hint.exit")?;
            }
        }

        Ok(())
    }

    fn validate_type(&self, ty: &NirType, fn_name: &str) -> Result<(), String> {
        match ty {
            NirType::SoaRo(s) | NirType::SoaMut(s) if self.schema(s).is_none() => {
                return Err(format!(
                    "function `{fn_name}` references undefined SoA schema `{s}`"
                ));
            }
            NirType::Vec(elem, lanes) if !is_valid_simd_spec(*elem, *lanes) => {
                return Err(format!(
                    "function `{fn_name}` uses invalid SIMD vector type `vec<{}, {lanes}>`",
                    elem.name()
                ));
            }
            _ => {}
        }
        Ok(())
    }

    /// Renders this `NirModule` in canonical, human-inspectable SSA/CFG text format.
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "; NIR v2 module | dialect={} | blake3={}\n",
            self.dialect.name(),
            self.structural_hash_hex()
        ));
        if let Some(entry) = self.entry {
            out.push_str(&format!("; entry=fn#{entry}\n"));
        }

        for schema in &self.schemas {
            if let Some(a) = schema.align {
                out.push_str(&format!("\nschema align({a}) {} {{\n", schema.name));
            } else {
                out.push_str(&format!("\nschema {} {{\n", schema.name));
            }
            for f in &schema.fields {
                out.push_str(&format!("  {}: {}\n", f.name, f.ty.name()));
            }
            out.push_str("}\n");
        }

        for cell in &self.cells {
            out.push_str(&format!(
                "\ncell ~{}: {}x{} scale={} bias={} bytes={}\n",
                cell.id,
                cell.rows,
                cell.cols,
                cell.scale,
                cell.bias,
                cell.weights.len()
            ));
        }

        for ext in &self.extern_fns {
            let params: Vec<String> = ext.params.iter().map(NirType::display_name).collect();
            out.push_str(&format!(
                "\nextern fn {}({}) -> {}\n",
                ext.name,
                params.join(", "),
                ext.ret_type.display_name()
            ));
        }

        for func in &self.functions {
            out.push('\n');
            let params: Vec<String> = func
                .params
                .iter()
                .map(|p| format!("%v{}: {}", p.value.0, p.ty.display_name()))
                .collect();
            let mode = if func.total_arith {
                " [total_arith]"
            } else {
                ""
            };
            out.push_str(&format!(
                "fn {}({}) -> {}{} {{\n",
                func.name,
                params.join(", "),
                func.ret_type.display_name(),
                mode
            ));
            if !func.slots.is_empty() {
                let slot_list: Vec<String> = func
                    .slots
                    .iter()
                    .map(|s| format!("$s{}: {}", s.id.0, s.ty.display_name()))
                    .collect();
                out.push_str(&format!("  ; slots: {}\n", slot_list.join(", ")));
            }
            if !func.loop_hints.is_empty() {
                for h in &func.loop_hints {
                    let kind = match h.kind {
                        NirLoopKind::ForRange { parallel: true } => "par_for".to_string(),
                        NirLoopKind::ForRange { parallel: false } => "for_range".to_string(),
                        NirLoopKind::WhileLt => "while_lt".to_string(),
                        NirLoopKind::Reduce { kind, acc_type } => {
                            format!("reduce_{kind:?}<{}>", acc_type.name())
                        }
                        NirLoopKind::ReflexGenerate { count } => format!("reflex_gen({count})"),
                    };
                    out.push_str(&format!(
                        "  ; loop {kind}: header=bb{} latch=bb{} exit=bb{}\n",
                        h.header.0, h.latch.0, h.exit.0
                    ));
                }
            }
            for block in &func.blocks {
                out.push_str(&format!("  bb{}:\n", block.id.0));
                for inst in &block.insts {
                    out.push_str("    ");
                    format_inst(&mut out, func, inst);
                    out.push('\n');
                }
                out.push_str("    ");
                match &block.terminator {
                    NirTerminator::Jump(bb) => out.push_str(&format!("jmp bb{}", bb.0)),
                    NirTerminator::CondBranch {
                        cond,
                        then_bb,
                        else_bb,
                    } => out.push_str(&format!(
                        "br {}, bb{}, bb{}",
                        cond.format_short(),
                        then_bb.0,
                        else_bb.0
                    )),
                    NirTerminator::Return(Some(v)) => {
                        out.push_str(&format!("ret {}", v.format_short()))
                    }
                    NirTerminator::Return(None) => out.push_str("ret"),
                    NirTerminator::Unreachable => out.push_str("unreachable"),
                }
                out.push('\n');
            }
            out.push_str("}\n");
        }
        out
    }
}

fn format_inst(out: &mut String, func: &NirFunction, inst: &NirInst) {
    let ty_of = |v: ValueId| -> String {
        func.value_types
            .get(v.0 as usize)
            .map(NirType::display_name)
            .unwrap_or_else(|| "?".to_string())
    };
    match inst {
        NirInst::Copy { dst, src } => {
            out.push_str(&format!(
                "%v{}: {} = copy {}",
                dst.0,
                ty_of(*dst),
                src.format_short()
            ));
        }
        NirInst::SlotLoad { dst, slot } => {
            out.push_str(&format!(
                "%v{}: {} = slot_load $s{}",
                dst.0,
                ty_of(*dst),
                slot.0
            ));
        }
        NirInst::SlotStore { slot, value } => {
            out.push_str(&format!(
                "slot_store $s{}, {}",
                slot.0,
                value.format_short()
            ));
        }
        NirInst::Len { dst, src } => {
            out.push_str(&format!("%v{}: {} = len %v{}", dst.0, ty_of(*dst), src.0));
        }
        NirInst::MulChecked { dst, lhs, rhs } => {
            out.push_str(&format!(
                "%v{}: {} = mul_checked {}, {}",
                dst.0,
                ty_of(*dst),
                lhs.format_short(),
                rhs.format_short()
            ));
        }
        NirInst::BinOp { dst, op, lhs, rhs } => {
            out.push_str(&format!(
                "%v{}: {} = {} {}, {}",
                dst.0,
                ty_of(*dst),
                op.name(),
                lhs.format_short(),
                rhs.format_short()
            ));
        }
        NirInst::Fma { dst, a, b, c } => {
            out.push_str(&format!(
                "%v{}: {} = fma {}, {}, {}",
                dst.0,
                ty_of(*dst),
                a.format_short(),
                b.format_short(),
                c.format_short()
            ));
        }
        NirInst::Clamp { dst, x, lo, hi } => {
            out.push_str(&format!(
                "%v{}: {} = clamp {}, {}, {}",
                dst.0,
                ty_of(*dst),
                x.format_short(),
                lo.format_short(),
                hi.format_short()
            ));
        }
        NirInst::UnaryOp { dst, op, src } => {
            out.push_str(&format!(
                "%v{}: {} = {} {}",
                dst.0,
                ty_of(*dst),
                op.name(),
                src.format_short()
            ));
        }
        NirInst::Cmp { dst, op, lhs, rhs } => {
            out.push_str(&format!(
                "%v{}: {} = cmp.{} {}, {}",
                dst.0,
                ty_of(*dst),
                cmp_name(*op),
                lhs.format_short(),
                rhs.format_short()
            ));
        }
        NirInst::Select {
            dst,
            cond,
            on_true,
            on_false,
        } => {
            out.push_str(&format!(
                "%v{}: {} = sel {}, {}, {}",
                dst.0,
                ty_of(*dst),
                cond.format_short(),
                on_true.format_short(),
                on_false.format_short()
            ));
        }
        NirInst::Cast { dst, src } => {
            out.push_str(&format!(
                "%v{}: {} = cast {}",
                dst.0,
                ty_of(*dst),
                src.format_short()
            ));
        }
        NirInst::SliceLoad { dst, slice, index } => {
            out.push_str(&format!(
                "%v{}: {} = ld %v{}[{}]",
                dst.0,
                ty_of(*dst),
                slice.0,
                index.format_short()
            ));
        }
        NirInst::SliceStore {
            slice,
            index,
            value,
        } => {
            out.push_str(&format!(
                "st %v{}[{}], {}",
                slice.0,
                index.format_short(),
                value.format_short()
            ));
        }
        NirInst::Prefetch { slice, index } => {
            out.push_str(&format!("prefetch %v{}[{}]", slice.0, index.format_short()));
        }
        NirInst::GuardLe { lhs, rhs } => {
            out.push_str(&format!(
                "guard_le {}, {}",
                lhs.format_short(),
                rhs.format_short()
            ));
        }
        NirInst::GuardPow2 { op } => {
            out.push_str(&format!("guard_pow2 {}", op.format_short()));
        }
        NirInst::Requires(clause) => {
            out.push_str(&format!("requires {clause}"));
        }
        NirInst::Ensures(clause) => {
            out.push_str(&format!("ensures {clause}"));
        }
        NirInst::ArenaAlloc {
            dst,
            arena,
            count,
            align,
        } => {
            let align_s = align.map_or(String::new(), |a| format!(" align({a})"));
            out.push_str(&format!(
                "%v{}: {} = arena_alloc{align_s} %v{}, {}",
                dst.0,
                ty_of(*dst),
                arena.0,
                count.format_short()
            ));
        }
        NirInst::OwnAlloc { dst, count, align } => {
            let align_s = align.map_or(String::new(), |a| format!(" align({a})"));
            out.push_str(&format!(
                "%v{}: {} = own_alloc{align_s} {}",
                dst.0,
                ty_of(*dst),
                count.format_short()
            ));
        }
        NirInst::OwnRo { dst, owner } => {
            out.push_str(&format!(
                "%v{}: {} = own_ro %v{}",
                dst.0,
                ty_of(*dst),
                owner.0
            ));
        }
        NirInst::OwnMut { dst, owner } => {
            out.push_str(&format!(
                "%v{}: {} = own_mut %v{}",
                dst.0,
                ty_of(*dst),
                owner.0
            ));
        }
        NirInst::OwnMove { dst, src } => {
            out.push_str(&format!(
                "%v{}: {} = own_move %v{}",
                dst.0,
                ty_of(*dst),
                src.0
            ));
        }
        NirInst::OwnFree { owner } => {
            out.push_str(&format!("own_free %v{}", owner.0));
        }
        NirInst::VSplat { dst, value } => {
            out.push_str(&format!(
                "%v{}: {} = v_splat {}",
                dst.0,
                ty_of(*dst),
                value.format_short()
            ));
        }
        NirInst::VLoad { dst, slice, index } => {
            out.push_str(&format!(
                "%v{}: {} = v_load %v{}[{}]",
                dst.0,
                ty_of(*dst),
                slice.0,
                index.format_short()
            ));
        }
        NirInst::VStore {
            slice,
            index,
            value,
        } => {
            out.push_str(&format!(
                "v_store %v{}[{}], {}",
                slice.0,
                index.format_short(),
                value.format_short()
            ));
        }
        NirInst::VBinOp { dst, op, lhs, rhs } => {
            out.push_str(&format!(
                "%v{}: {} = {} {}, {}",
                dst.0,
                ty_of(*dst),
                op.name(),
                lhs.format_short(),
                rhs.format_short()
            ));
        }
        NirInst::VFma { dst, a, b, c } => {
            out.push_str(&format!(
                "%v{}: {} = v_fma {}, {}, {}",
                dst.0,
                ty_of(*dst),
                a.format_short(),
                b.format_short(),
                c.format_short()
            ));
        }
        NirInst::VCmp { dst, op, lhs, rhs } => {
            out.push_str(&format!(
                "%v{}: {} = {} {}, {}",
                dst.0,
                ty_of(*dst),
                op.name(),
                lhs.format_short(),
                rhs.format_short()
            ));
        }
        NirInst::VSelect {
            dst,
            mask,
            on_true,
            on_false,
        } => {
            out.push_str(&format!(
                "%v{}: {} = v_select {}, {}, {}",
                dst.0,
                ty_of(*dst),
                mask.format_short(),
                on_true.format_short(),
                on_false.format_short()
            ));
        }
        NirInst::VReduce { dst, op, vec } => {
            out.push_str(&format!(
                "%v{}: {} = {} {}",
                dst.0,
                ty_of(*dst),
                op.name(),
                vec.format_short()
            ));
        }
        NirInst::VExtract { dst, vec, lane } => {
            out.push_str(&format!(
                "%v{}: {} = v_extract {}, {lane}",
                dst.0,
                ty_of(*dst),
                vec.format_short()
            ));
        }
        NirInst::VShuffle {
            dst,
            lhs,
            rhs,
            indices,
        } => {
            let idx_s: Vec<String> = indices.iter().map(|i| i.to_string()).collect();
            out.push_str(&format!(
                "%v{}: {} = v_shuffle {}, {}, [{}]",
                dst.0,
                ty_of(*dst),
                lhs.format_short(),
                rhs.format_short(),
                idx_s.join(",")
            ));
        }
        NirInst::SplitMut {
            src,
            mid,
            left,
            right,
        } => {
            out.push_str(&format!(
                "(%v{}: {}, %v{}: {}) = split_mut %v{}, {}",
                left.0,
                ty_of(*left),
                right.0,
                ty_of(*right),
                src.0,
                mid.format_short()
            ));
        }
        NirInst::ColRo { dst, table, field } => {
            out.push_str(&format!(
                "%v{}: {} = col_ro %v{}.{field}",
                dst.0,
                ty_of(*dst),
                table.0
            ));
        }
        NirInst::ColMut { dst, table, field } => {
            out.push_str(&format!(
                "%v{}: {} = col_mut %v{}.{field}",
                dst.0,
                ty_of(*dst),
                table.0
            ));
        }
        NirInst::ResOk { dst, value } => {
            out.push_str(&format!(
                "%v{}: {} = res_ok {}",
                dst.0,
                ty_of(*dst),
                value.format_short()
            ));
        }
        NirInst::ResErr { dst, error } => {
            out.push_str(&format!(
                "%v{}: {} = res_err {}",
                dst.0,
                ty_of(*dst),
                error.format_short()
            ));
        }
        NirInst::ResIsOk { dst, res } => {
            out.push_str(&format!("%v{}: {} = is_ok %v{}", dst.0, ty_of(*dst), res.0));
        }
        NirInst::ResUnwrapOk { dst, res } => {
            out.push_str(&format!(
                "%v{}: {} = unwrap_ok %v{}",
                dst.0,
                ty_of(*dst),
                res.0
            ));
        }
        NirInst::ResUnwrapErr { dst, res } => {
            out.push_str(&format!(
                "%v{}: {} = unwrap_err %v{}",
                dst.0,
                ty_of(*dst),
                res.0
            ));
        }
        NirInst::Call { dst, callee, args } => {
            let arg_s: Vec<String> = args.iter().map(|a| a.format_short()).collect();
            if let Some(d) = dst {
                out.push_str(&format!(
                    "%v{}: {} = call {callee}({})",
                    d.0,
                    ty_of(*d),
                    arg_s.join(", ")
                ));
            } else {
                out.push_str(&format!("call {callee}({})", arg_s.join(", ")));
            }
        }
        NirInst::Q8Load {
            dst,
            cell_id,
            row,
            col,
        } => {
            out.push_str(&format!(
                "%v{}: {} = q8_ld ~{cell_id}[{}, {}]",
                dst.0,
                ty_of(*dst),
                row.format_short(),
                col.format_short()
            ));
        }
        NirInst::CellLookup {
            dst,
            cell_id,
            row_index,
        } => {
            out.push_str(&format!(
                "%v{}: {} = cell_lookup ~{cell_id}[{}]",
                dst.0,
                ty_of(*dst),
                row_index.format_short()
            ));
        }
        NirInst::CellMatVec {
            dst,
            cell_id,
            vector,
        } => {
            out.push_str(&format!(
                "%v{}: {} = cell_matvec ~{cell_id}, {}",
                dst.0,
                ty_of(*dst),
                vector.format_short()
            ));
        }
        NirInst::VecPack { dst, items } => {
            let parts: Vec<String> = items.iter().map(|a| a.format_short()).collect();
            out.push_str(&format!(
                "%v{}: {} = vec_pack [{}]",
                dst.0,
                ty_of(*dst),
                parts.join(", ")
            ));
        }
        NirInst::SeqBufNew { slot, capacity } => {
            out.push_str(&format!("seq_buf_new $s{}, cap={capacity}", slot.0));
        }
        NirInst::SeqBufPush { slot, elem } => {
            out.push_str(&format!(
                "seq_buf_push $s{}, {}",
                slot.0,
                elem.format_short()
            ));
        }
        NirInst::SeqBufFinish { dst, slot } => {
            out.push_str(&format!(
                "%v{}: {} = seq_buf_finish $s{}",
                dst.0,
                ty_of(*dst),
                slot.0
            ));
        }
    }
}

impl fmt::Display for NirModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_text())
    }
}
