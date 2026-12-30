//! Pure-Rust E-Graph Equality Saturation Engine over `NIR`.
//!
//! Implements a zero-dependency, deterministic e-graph with:
//! - Union-Find equivalence classes (`Id`) with path compression
//! - Hash-consing memoization map (`ENode -> Id`) for automatic CSE
//! - Worklist-driven congruence closure (`rebuild()`)
//! - Lightweight constant e-class analysis (`const_val: Option<ConstKey>`)
//! - Weighted bottom-up cost-model extraction (`CostModel`, `ExtractionTable`)
//! - Barrier-respecting `NirBlock` lifting, saturation, and DAG re-emission

use std::collections::{HashMap, HashSet};

use crate::nir::ir::{
    NirBinOp, NirBlock, NirConst, NirFunction, NirInst, NirOperand, NirTerminator, NirType,
    NirUnaryOp, SlotId, ValueId,
};
use crate::nir::opt::rules::{saturate_egraph, SaturationStats};
use crate::nir::opt::OptConfig;
use crate::sys::ast::{CmpOp, ScalarType, SimdBinOp, SimdCmpOp, SimdReduceOp};

/// Dense identifier for an equivalence class (e-class) inside an [`EGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Id(pub u32);

/// Bit-exact, hashable, equality-comparable key for [`NirConst`] (distinguishing
/// IEEE-754 `+0.0`, `-0.0`, and NaN bit patterns).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConstKey {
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
    F16(u16),
    BF16(u16),
    F32(u32),
    F64(u64),
    Bool(bool),
}

impl From<NirConst> for ConstKey {
    fn from(c: NirConst) -> Self {
        match c {
            NirConst::I8(v) => Self::I8(v),
            NirConst::I16(v) => Self::I16(v),
            NirConst::I32(v) => Self::I32(v),
            NirConst::I64(v) => Self::I64(v),
            NirConst::I128(v) => Self::I128(v),
            NirConst::U8(v) => Self::U8(v),
            NirConst::U16(v) => Self::U16(v),
            NirConst::U32(v) => Self::U32(v),
            NirConst::U64(v) => Self::U64(v),
            NirConst::U128(v) => Self::U128(v),
            NirConst::Usize(v) => Self::Usize(v),
            NirConst::F16(b) => Self::F16(b),
            NirConst::BF16(b) => Self::BF16(b),
            NirConst::F32(v) => Self::F32(v.to_bits()),
            NirConst::F64(v) => Self::F64(v.to_bits()),
            NirConst::Bool(v) => Self::Bool(v),
        }
    }
}

impl ConstKey {
    pub fn to_nir_const(self) -> NirConst {
        match self {
            Self::I8(v) => NirConst::I8(v),
            Self::I16(v) => NirConst::I16(v),
            Self::I32(v) => NirConst::I32(v),
            Self::I64(v) => NirConst::I64(v),
            Self::I128(v) => NirConst::I128(v),
            Self::U8(v) => NirConst::U8(v),
            Self::U16(v) => NirConst::U16(v),
            Self::U32(v) => NirConst::U32(v),
            Self::U64(v) => NirConst::U64(v),
            Self::U128(v) => NirConst::U128(v),
            Self::Usize(v) => NirConst::Usize(v),
            Self::F16(b) => NirConst::F16(b),
            Self::BF16(b) => NirConst::BF16(b),
            Self::F32(b) => NirConst::F32(f32::from_bits(b)),
            Self::F64(b) => NirConst::F64(f64::from_bits(b)),
            Self::Bool(v) => NirConst::Bool(v),
        }
    }

    pub fn scalar_type(self) -> ScalarType {
        match self {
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
        }
    }

    pub fn nir_type(self) -> NirType {
        NirType::Scalar(self.scalar_type())
    }

    /// Zero constant of a scalar type (`0`, `+0.0`, or `false`).
    pub fn zero(ty: ScalarType) -> Self {
        match ty {
            ScalarType::I8 => Self::I8(0),
            ScalarType::I16 => Self::I16(0),
            ScalarType::I32 => Self::I32(0),
            ScalarType::I64 => Self::I64(0),
            ScalarType::I128 => Self::I128(0),
            ScalarType::U8 => Self::U8(0),
            ScalarType::U16 => Self::U16(0),
            ScalarType::U32 => Self::U32(0),
            ScalarType::U64 => Self::U64(0),
            ScalarType::U128 => Self::U128(0),
            ScalarType::Usize => Self::Usize(0),
            ScalarType::F16 => Self::F16(0x0000),
            ScalarType::BF16 => Self::BF16(0x0000),
            ScalarType::F32 => Self::F32(0.0_f32.to_bits()),
            ScalarType::F64 => Self::F64(0.0_f64.to_bits()),
            ScalarType::Bool => Self::Bool(false),
        }
    }

    /// One constant of a scalar type (`1`, `1.0`, or `true`).
    pub fn one(ty: ScalarType) -> Self {
        match ty {
            ScalarType::I8 => Self::I8(1),
            ScalarType::I16 => Self::I16(1),
            ScalarType::I32 => Self::I32(1),
            ScalarType::I64 => Self::I64(1),
            ScalarType::I128 => Self::I128(1),
            ScalarType::U8 => Self::U8(1),
            ScalarType::U16 => Self::U16(1),
            ScalarType::U32 => Self::U32(1),
            ScalarType::U64 => Self::U64(1),
            ScalarType::U128 => Self::U128(1),
            ScalarType::Usize => Self::Usize(1),
            ScalarType::F16 => Self::F16(0x3C00),
            ScalarType::BF16 => Self::BF16(0x3F80),
            ScalarType::F32 => Self::F32(1.0_f32.to_bits()),
            ScalarType::F64 => Self::F64(1.0_f64.to_bits()),
            ScalarType::Bool => Self::Bool(true),
        }
    }

    /// All-ones bitmask for an integer or bool type (`-1`, `uN::MAX`, or `true`).
    pub fn all_ones(ty: ScalarType) -> Option<Self> {
        Some(match ty {
            ScalarType::I8 => Self::I8(-1),
            ScalarType::I16 => Self::I16(-1),
            ScalarType::I32 => Self::I32(-1),
            ScalarType::I64 => Self::I64(-1),
            ScalarType::I128 => Self::I128(-1),
            ScalarType::U8 => Self::U8(u8::MAX),
            ScalarType::U16 => Self::U16(u16::MAX),
            ScalarType::U32 => Self::U32(u32::MAX),
            ScalarType::U64 => Self::U64(u64::MAX),
            ScalarType::U128 => Self::U128(u128::MAX),
            ScalarType::Usize => Self::Usize(u64::MAX),
            ScalarType::Bool => Self::Bool(true),
            ScalarType::F16 | ScalarType::BF16 | ScalarType::F32 | ScalarType::F64 => return None,
        })
    }

    /// Construct an integer constant of `ty` from `v` (wrapping in two's complement).
    pub fn from_int(ty: ScalarType, v: i128) -> Option<Self> {
        Some(match ty {
            ScalarType::I8 => Self::I8(v as i8),
            ScalarType::I16 => Self::I16(v as i16),
            ScalarType::I32 => Self::I32(v as i32),
            ScalarType::I64 => Self::I64(v as i64),
            ScalarType::I128 => Self::I128(v),
            ScalarType::U8 => Self::U8(v as u8),
            ScalarType::U16 => Self::U16(v as u16),
            ScalarType::U32 => Self::U32(v as u32),
            ScalarType::U64 => Self::U64(v as u64),
            ScalarType::U128 => Self::U128(v as u128),
            ScalarType::Usize => Self::Usize(v as u64),
            ScalarType::Bool => Self::Bool(v != 0),
            ScalarType::F16 | ScalarType::BF16 | ScalarType::F32 | ScalarType::F64 => return None,
        })
    }

    /// Bit-width of integer scalar types.
    pub fn int_bit_width(ty: ScalarType) -> Option<u32> {
        Some(match ty {
            ScalarType::I8 | ScalarType::U8 => 8,
            ScalarType::I16 | ScalarType::U16 => 16,
            ScalarType::I32 | ScalarType::U32 => 32,
            ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => 64,
            ScalarType::I128 | ScalarType::U128 => 128,
            ScalarType::F16
            | ScalarType::BF16
            | ScalarType::F32
            | ScalarType::F64
            | ScalarType::Bool => return None,
        })
    }

    pub fn is_unsigned_int(ty: ScalarType) -> bool {
        matches!(
            ty,
            ScalarType::U8
                | ScalarType::U16
                | ScalarType::U32
                | ScalarType::U64
                | ScalarType::U128
                | ScalarType::Usize
        )
    }

    pub fn is_signed_int(ty: ScalarType) -> bool {
        matches!(
            ty,
            ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 | ScalarType::I128
        )
    }

    pub fn as_i128(self) -> Option<i128> {
        Some(match self {
            Self::I8(v) => i128::from(v),
            Self::I16(v) => i128::from(v),
            Self::I32(v) => i128::from(v),
            Self::I64(v) => i128::from(v),
            Self::I128(v) => v,
            Self::U8(v) => i128::from(v),
            Self::U16(v) => i128::from(v),
            Self::U32(v) => i128::from(v),
            Self::U64(v) | Self::Usize(v) => i128::from(v),
            Self::U128(v) => i128::try_from(v).ok()?,
            Self::Bool(b) => i128::from(b),
            Self::F16(_) | Self::BF16(_) | Self::F32(_) | Self::F64(_) => return None,
        })
    }

    pub fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// True if numerically zero (including `-0.0` for floats and `false` for bool).
    pub fn is_zero(self) -> bool {
        match self {
            Self::I8(0)
            | Self::I16(0)
            | Self::I32(0)
            | Self::I64(0)
            | Self::I128(0)
            | Self::U8(0)
            | Self::U16(0)
            | Self::U32(0)
            | Self::U64(0)
            | Self::U128(0)
            | Self::Usize(0)
            | Self::Bool(false) => true,
            Self::F16(b) | Self::BF16(b) => (b & 0x7FFF) == 0,
            Self::F32(b) => f32::from_bits(b) == 0.0,
            Self::F64(b) => f64::from_bits(b) == 0.0,
            _ => false,
        }
    }

    /// True if strictly positive zero (`0`, `+0.0`, or `false`) — excludes IEEE-754 `-0.0`.
    pub fn is_pos_zero(self) -> bool {
        match self {
            Self::F16(b) | Self::BF16(b) => b == 0,
            Self::F32(b) => b == 0.0_f32.to_bits(),
            Self::F64(b) => b == 0.0_f64.to_bits(),
            other => other.is_zero(),
        }
    }

    /// True if numerically one (`1`, `1.0`, or `true`).
    pub fn is_one(self) -> bool {
        match self {
            Self::I8(1)
            | Self::I16(1)
            | Self::I32(1)
            | Self::I64(1)
            | Self::I128(1)
            | Self::U8(1)
            | Self::U16(1)
            | Self::U32(1)
            | Self::U64(1)
            | Self::U128(1)
            | Self::Usize(1)
            | Self::Bool(true) => true,
            Self::F16(0x3C00) | Self::BF16(0x3F80) => true,
            Self::F32(b) => f32::from_bits(b) == 1.0,
            Self::F64(b) => f64::from_bits(b) == 1.0,
            _ => false,
        }
    }

    /// True if `-1` (signed integer or float).
    pub fn is_neg_one(self) -> bool {
        match self {
            Self::I8(-1) | Self::I16(-1) | Self::I32(-1) | Self::I64(-1) | Self::I128(-1) => true,
            Self::F16(0xBC00) | Self::BF16(0xBF80) => true,
            Self::F32(b) => f32::from_bits(b) == -1.0,
            Self::F64(b) => f64::from_bits(b) == -1.0,
            _ => false,
        }
    }

    /// True if all bits are set (`-1`, `uN::MAX`, or `true`).
    pub fn is_all_ones(self) -> bool {
        matches!(
            self,
            Self::I8(-1)
                | Self::I16(-1)
                | Self::I32(-1)
                | Self::I64(-1)
                | Self::I128(-1)
                | Self::U8(u8::MAX)
                | Self::U16(u16::MAX)
                | Self::U32(u32::MAX)
                | Self::U64(u64::MAX)
                | Self::U128(u128::MAX)
                | Self::Usize(u64::MAX)
                | Self::Bool(true)
        )
    }

    /// If this integer constant is an exact power of two `2^k` with `1 <= k < bit_width`,
    /// returns `Some(k)`.
    pub fn power_of_two_shift(self) -> Option<u32> {
        let ty = self.scalar_type();
        let width = Self::int_bit_width(ty)?;
        let val = self.as_i128()?;
        if val <= 1 {
            return None;
        }
        let u = val as u128;
        if u.is_power_of_two() {
            let k = u.trailing_zeros();
            if k >= 1 && k < width {
                return Some(k);
            }
        }
        None
    }
}

/// Pure expression e-node inside an [`EGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ENode {
    /// External/anchored SSA value (function parameter, value from another block,
    /// or result of an effectful/barrier instruction).
    Opaque(ValueId),
    /// Strictly typed immediate constant.
    Const(ConstKey),
    /// Binary operation.
    BinOp(NirBinOp, Id, Id),
    /// Unary operation.
    UnaryOp(NirUnaryOp, Id),
    /// Fused multiply-add `a * b + c`.
    Fma(Id, Id, Id),
    /// Clamp `x` to `[lo, hi]`.
    Clamp(Id, Id, Id),
    /// Scalar comparison -> `bool`.
    Cmp(CmpOp, Id, Id),
    /// Branchless select `cond ? on_true : on_false`.
    Select(Id, Id, Id),
    /// Explicit numeric/bool cast to target `NirType`.
    Cast(NirType, Id),
    /// Length query of a slice or SoA table -> `usize`.
    Len(Id),
    /// Immutable columnar SoA projection (`col_ro`).
    ColRo(Id, String),
    /// Construct successful `res<T, E>` value.
    ResOk(Id),
    /// Construct error `res<T, E>` value.
    ResErr(Id),
    /// Inspect `res<T, E>` discriminant.
    ResIsOk(Id),
    /// Extract `ok` payload from `res<T, E>`.
    ResUnwrapOk(Id),
    /// Extract `err` payload from `res<T, E>`.
    ResUnwrapErr(Id),
}

impl std::hash::Hash for ENode {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Opaque(v) => v.hash(state),
            Self::Const(c) => c.hash(state),
            Self::BinOp(op, a, b) => {
                op.hash(state);
                a.hash(state);
                b.hash(state);
            }
            Self::UnaryOp(op, a) => {
                op.hash(state);
                a.hash(state);
            }
            Self::Fma(a, b, c) | Self::Clamp(a, b, c) | Self::Select(a, b, c) => {
                a.hash(state);
                b.hash(state);
                c.hash(state);
            }
            Self::Cmp(op, a, b) => {
                let tag: u8 = match op {
                    CmpOp::Eq => 0,
                    CmpOp::Ne => 1,
                    CmpOp::Lt => 2,
                    CmpOp::Le => 3,
                    CmpOp::Gt => 4,
                    CmpOp::Ge => 5,
                };
                tag.hash(state);
                a.hash(state);
                b.hash(state);
            }
            Self::Cast(ty, a) => {
                ty.hash(state);
                a.hash(state);
            }
            Self::ColRo(t, f) => {
                t.hash(state);
                f.hash(state);
            }
            Self::Len(a)
            | Self::ResOk(a)
            | Self::ResErr(a)
            | Self::ResIsOk(a)
            | Self::ResUnwrapOk(a)
            | Self::ResUnwrapErr(a) => a.hash(state),
        }
    }
}

impl ENode {
    /// Visits every child e-class [`Id`] of this e-node.
    pub fn for_each_child(&self, mut f: impl FnMut(Id)) {
        match *self {
            Self::Opaque(_) | Self::Const(_) => {}
            Self::UnaryOp(_, a)
            | Self::Cast(_, a)
            | Self::Len(a)
            | Self::ColRo(a, _)
            | Self::ResOk(a)
            | Self::ResErr(a)
            | Self::ResIsOk(a)
            | Self::ResUnwrapOk(a)
            | Self::ResUnwrapErr(a) => f(a),
            Self::BinOp(_, a, b) | Self::Cmp(_, a, b) => {
                f(a);
                f(b);
            }
            Self::Fma(a, b, c) | Self::Clamp(a, b, c) | Self::Select(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
        }
    }

    /// Rewrites every child e-class [`Id`] in-place using `f`.
    pub fn map_children_mut(&mut self, mut f: impl FnMut(Id) -> Id) {
        match self {
            Self::Opaque(_) | Self::Const(_) => {}
            Self::UnaryOp(_, a)
            | Self::Cast(_, a)
            | Self::Len(a)
            | Self::ColRo(a, _)
            | Self::ResOk(a)
            | Self::ResErr(a)
            | Self::ResIsOk(a)
            | Self::ResUnwrapOk(a)
            | Self::ResUnwrapErr(a) => {
                *a = f(*a);
            }
            Self::BinOp(_, a, b) | Self::Cmp(_, a, b) => {
                *a = f(*a);
                *b = f(*b);
            }
            Self::Fma(a, b, c) | Self::Clamp(a, b, c) | Self::Select(a, b, c) => {
                *a = f(*a);
                *b = f(*b);
                *c = f(*c);
            }
        }
    }
}

/// Hardware-aware weighted cost model guiding e-graph extraction.
///
/// Calibrated so that:
/// - `Const` (0) < `Opaque` (1) < shifts/masks/ALU (2) < `mul` (5) = `fma` (5) < `mul + add` (7) < `div`/`rem` (15).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CostModel {
    pub const_cost: u64,
    pub opaque_cost: u64,
    pub cheap_alu_cost: u64,
    pub cast_cost: u64,
    pub select_cost: u64,
    pub mul_cost: u64,
    pub fma_cost: u64,
    pub div_rem_cost: u64,
    pub math_cost: u64,
    pub proj_cost: u64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            const_cost: 0,
            opaque_cost: 1,
            cheap_alu_cost: 2,
            cast_cost: 2,
            select_cost: 3,
            mul_cost: 5,
            fma_cost: 5,
            div_rem_cost: 15,
            math_cost: 12,
            proj_cost: 2,
        }
    }
}

impl CostModel {
    /// Local instruction cost of a single [`ENode`] (excluding child subexpression costs).
    pub fn node_cost(&self, node: &ENode) -> u64 {
        match node {
            ENode::Const(_) => self.const_cost,
            ENode::Opaque(_) => self.opaque_cost,
            ENode::Fma(_, _, _) => self.fma_cost,
            ENode::Select(_, _, _) | ENode::Clamp(_, _, _) => self.select_cost,
            ENode::Cast(_, _) => self.cast_cost,
            ENode::Cmp(_, _, _) => self.cheap_alu_cost,
            ENode::Len(_)
            | ENode::ColRo(_, _)
            | ENode::ResOk(_)
            | ENode::ResErr(_)
            | ENode::ResIsOk(_)
            | ENode::ResUnwrapOk(_)
            | ENode::ResUnwrapErr(_) => self.proj_cost,
            ENode::UnaryOp(op, _) => match op {
                NirUnaryOp::Neg | NirUnaryOp::Abs | NirUnaryOp::Not => self.cheap_alu_cost,
                NirUnaryOp::Popcnt
                | NirUnaryOp::Clz
                | NirUnaryOp::Ctz
                | NirUnaryOp::Bswap
                | NirUnaryOp::Bitrev
                | NirUnaryOp::Floor => self.select_cost,
                NirUnaryOp::Sqrt
                | NirUnaryOp::Sin
                | NirUnaryOp::Cos
                | NirUnaryOp::Tanh
                | NirUnaryOp::Exp
                | NirUnaryOp::ArgMax
                | NirUnaryOp::Sum => self.math_cost,
            },
            ENode::BinOp(op, _, _) => match op {
                NirBinOp::Add
                | NirBinOp::Sub
                | NirBinOp::And
                | NirBinOp::Or
                | NirBinOp::Xor
                | NirBinOp::Shl
                | NirBinOp::Shr
                | NirBinOp::Rotl
                | NirBinOp::Rotr
                | NirBinOp::GtFloat
                | NirBinOp::LtFloat => self.cheap_alu_cost,
                NirBinOp::Min
                | NirBinOp::Max
                | NirBinOp::AddSat
                | NirBinOp::SubSat
                | NirBinOp::VecIndex => self.select_cost,
                NirBinOp::Mul | NirBinOp::MulHi => self.mul_cost,
                NirBinOp::Div | NirBinOp::Rem | NirBinOp::EuclidMod => self.div_rem_cost,
                NirBinOp::Pow | NirBinOp::Atan2 | NirBinOp::Dot => self.math_cost,
            },
        }
    }
}

/// Union-Find disjoint-set forest with deterministic smaller-ID root preference.
#[derive(Debug, Clone, Default)]
pub struct UnionFind {
    parents: Vec<Id>,
}

impl UnionFind {
    pub fn new() -> Self {
        Self {
            parents: Vec::new(),
        }
    }

    pub fn make_set(&mut self) -> Id {
        let id = Id(self.parents.len() as u32);
        self.parents.push(id);
        id
    }

    /// Non-mutating find (follows parent chain to canonical root).
    pub fn find(&self, mut id: Id) -> Id {
        while self.parents[id.0 as usize] != id {
            id = self.parents[id.0 as usize];
        }
        id
    }

    /// Path-compressing find.
    pub fn find_mut(&mut self, id: Id) -> Id {
        let mut root = id;
        while self.parents[root.0 as usize] != root {
            root = self.parents[root.0 as usize];
        }
        let mut cur = id;
        while self.parents[cur.0 as usize] != root {
            let next = self.parents[cur.0 as usize];
            self.parents[cur.0 as usize] = root;
            cur = next;
        }
        root
    }

    /// Merges the sets of `a` and `b`, returning `(new_root, merged_other)` if distinct.
    pub fn union(&mut self, a: Id, b: Id) -> Option<(Id, Id)> {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return None;
        }
        // Keep smaller ID as canonical root for deterministic extraction & hashing.
        let (root, other) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.parents[other.0 as usize] = root;
        Some((root, other))
    }

    pub fn len(&self) -> usize {
        self.parents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parents.is_empty()
    }
}

/// Equivalence class storing all equivalent e-nodes, static [`NirType`], parent links
/// for congruence closure, and optional folded constant analysis value.
#[derive(Debug, Clone)]
pub struct EClass {
    pub id: Id,
    pub ty: NirType,
    pub nodes: Vec<ENode>,
    pub parents: Vec<(ENode, Id)>,
    pub const_val: Option<ConstKey>,
}

/// Deterministic Pure-Rust E-Graph over typed NIR expressions.
#[derive(Debug, Clone, Default)]
pub struct EGraph {
    uf: UnionFind,
    classes: Vec<Option<EClass>>,
    memo: HashMap<ENode, Id>,
    worklist: Vec<Id>,
    total_enodes: usize,
}

impl EGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Canonicalizes an e-class [`Id`] without mutating path compression.
    pub fn find(&self, id: Id) -> Id {
        self.uf.find(id)
    }

    /// Canonicalizes an e-class [`Id`] with path compression.
    pub fn find_mut(&mut self, id: Id) -> Id {
        self.uf.find_mut(id)
    }

    /// Returns the live e-class for `id` (after canonicalization).
    pub fn class(&self, id: Id) -> &EClass {
        let root = self.find(id);
        self.classes[root.0 as usize]
            .as_ref()
            .expect("canonical e-class root must exist")
    }

    /// Returns the authoritative [`NirType`] of the e-class containing `id`.
    pub fn class_ty(&self, id: Id) -> &NirType {
        &self.class(id).ty
    }

    /// Returns the constant value of the e-class if any constant belongs to it.
    pub fn class_const(&self, id: Id) -> Option<ConstKey> {
        self.class(id).const_val
    }

    /// Lists all live canonical e-class IDs in deterministic ascending order.
    pub fn live_class_ids(&self) -> Vec<Id> {
        self.classes
            .iter()
            .filter_map(|c| c.as_ref().map(|ec| ec.id))
            .collect()
    }

    /// Total number of e-nodes currently stored across live e-classes.
    pub fn total_nodes(&self) -> usize {
        self.total_enodes
    }

    /// Number of currently live equivalence classes.
    pub fn num_classes(&self) -> usize {
        self.classes.iter().filter(|c| c.is_some()).count()
    }

    /// Hash-conses `node` into the e-graph with static type `ty`, returning its canonical e-class [`Id`].
    pub fn add(&mut self, mut node: ENode, ty: NirType) -> Id {
        node.map_children_mut(|c| self.uf.find_mut(c));
        if let Some(&existing) = self.memo.get(&node) {
            return self.uf.find_mut(existing);
        }

        let id = self.uf.make_set();
        let const_val = match &node {
            ENode::Const(c) => Some(*c),
            _ => None,
        };

        let mut child_ids = Vec::new();
        node.for_each_child(|c| child_ids.push(c));
        for child in child_ids {
            let root = self.uf.find_mut(child);
            if let Some(ec) = self.classes[root.0 as usize].as_mut() {
                ec.parents.push((node.clone(), id));
            }
        }

        self.memo.insert(node.clone(), id);
        self.classes.push(Some(EClass {
            id,
            ty,
            nodes: vec![node],
            parents: Vec::new(),
            const_val,
        }));
        self.total_enodes += 1;
        id
    }

    /// Convenience helper to intern a [`NirConst`] into the e-graph.
    pub fn add_const(&mut self, c: NirConst) -> Id {
        let key = ConstKey::from(c);
        self.add(ENode::Const(key), c.ty())
    }

    /// Unions two e-classes of identical [`NirType`]. Returns `true` if they were previously distinct.
    pub fn union(&mut self, a: Id, b: Id) -> bool {
        let ra = self.uf.find_mut(a);
        let rb = self.uf.find_mut(b);
        if ra == rb {
            return false;
        }
        // Strict type safety: never union e-classes with mismatched NIR types.
        let ty_a = &self.classes[ra.0 as usize]
            .as_ref()
            .expect("live e-class")
            .ty;
        let ty_b = &self.classes[rb.0 as usize]
            .as_ref()
            .expect("live e-class")
            .ty;
        if ty_a != ty_b {
            return false;
        }

        let Some((root, other)) = self.uf.union(ra, rb) else {
            return false;
        };

        let other_class = self.classes[other.0 as usize]
            .take()
            .expect("merged e-class must exist");
        let root_class = self.classes[root.0 as usize]
            .as_mut()
            .expect("root e-class must exist");

        let merged_const = root_class.const_val.or(other_class.const_val);
        root_class.const_val = merged_const;
        root_class.nodes.extend(other_class.nodes);
        root_class.parents.extend(other_class.parents);
        self.worklist.push(root);
        true
    }

    /// Restores the e-graph hash-consing and congruence-closure invariants after unions.
    pub fn rebuild(&mut self) {
        while !self.worklist.is_empty() {
            let mut todo: Vec<Id> = self
                .worklist
                .drain(..)
                .map(|id| self.uf.find_mut(id))
                .collect();
            todo.sort_unstable();
            todo.dedup();
            for id in todo {
                self.repair(id);
            }
        }
        // Canonicalize & deduplicate node lists across live classes for clean matching & extraction.
        let mut total = 0usize;
        let n = self.classes.len();
        for idx in 0..n {
            let Some(mut ec) = self.classes[idx].take() else {
                continue;
            };
            let mut seen = HashSet::with_capacity(ec.nodes.len());
            let mut deduped = Vec::with_capacity(ec.nodes.len());
            for mut node in ec.nodes {
                node.map_children_mut(|c| self.uf.find_mut(c));
                if seen.insert(node.clone()) {
                    self.memo.insert(node.clone(), ec.id);
                    deduped.push(node);
                }
            }
            total += deduped.len();
            ec.nodes = deduped;
            self.classes[idx] = Some(ec);
        }
        self.total_enodes = total;
    }

    fn repair(&mut self, id: Id) {
        let root = self.uf.find_mut(id);
        let Some(ec) = self.classes[root.0 as usize].as_mut() else {
            return;
        };
        let parents = std::mem::take(&mut ec.parents);

        // Step 1: Re-canonicalize parent e-nodes in the hash-consing memo map.
        let mut canonical_parents = Vec::with_capacity(parents.len());
        for (old_node, p_class) in parents {
            self.memo.remove(&old_node);
            let mut canon_node = old_node;
            canon_node.map_children_mut(|c| self.uf.find_mut(c));
            let canon_class = self.uf.find_mut(p_class);
            self.memo.insert(canon_node.clone(), canon_class);
            canonical_parents.push((canon_node, canon_class));
        }

        // Step 2: Detect congruence collisions among canonicalized parent e-nodes.
        let mut new_parents_map: HashMap<ENode, Id> =
            HashMap::with_capacity(canonical_parents.len());
        let mut new_parents_order: Vec<ENode> = Vec::with_capacity(canonical_parents.len());
        for (canon_node, p_class) in canonical_parents {
            let cur_class = self.uf.find_mut(p_class);
            if let Some(&existing_class) = new_parents_map.get(&canon_node) {
                let existing_root = self.uf.find_mut(existing_class);
                self.union(cur_class, existing_root);
                let unified = self.uf.find_mut(cur_class);
                new_parents_map.insert(canon_node.clone(), unified);
                self.memo.insert(canon_node, unified);
            } else {
                new_parents_map.insert(canon_node.clone(), cur_class);
                new_parents_order.push(canon_node);
            }
        }

        let final_root = self.uf.find_mut(root);
        if let Some(final_ec) = self.classes[final_root.0 as usize].as_mut() {
            for node in new_parents_order {
                let p_cls = self.uf.find_mut(new_parents_map[&node]);
                final_ec.parents.push((node, p_cls));
            }
        }
    }

    /// Computes minimum-cost acyclic representative [`ENode`] for every live e-class.
    pub fn extract_all(&self, cost_model: &CostModel) -> ExtractionTable {
        let mut best: Vec<Option<(u64, ENode)>> = vec![None; self.classes.len()];
        let live_ids = self.live_class_ids();

        loop {
            let mut changed = false;
            for &cid in &live_ids {
                let ec = self.class(cid);
                for node in &ec.nodes {
                    let mut total_cost = cost_model.node_cost(node);
                    let mut ready = true;
                    node.for_each_child(|child| {
                        let croot = self.find(child);
                        if let Some((ccost, _)) = &best[croot.0 as usize] {
                            total_cost = total_cost.saturating_add(*ccost);
                        } else {
                            ready = false;
                        }
                    });
                    if !ready {
                        continue;
                    }
                    let should_update = match &best[cid.0 as usize] {
                        None => true,
                        Some((old_cost, _)) => total_cost < *old_cost,
                    };
                    if should_update {
                        best[cid.0 as usize] = Some((total_cost, node.clone()));
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        ExtractionTable { best }
    }
}

/// Extracted minimum-cost [`ENode`] per e-class.
#[derive(Debug, Clone)]
pub struct ExtractionTable {
    best: Vec<Option<(u64, ENode)>>,
}

impl ExtractionTable {
    pub fn best_node(&self, egraph: &EGraph, id: Id) -> Option<&ENode> {
        let root = egraph.find(id);
        self.best
            .get(root.0 as usize)
            .and_then(|entry| entry.as_ref().map(|(_, n)| n))
    }

    pub fn best_cost(&self, egraph: &EGraph, id: Id) -> Option<u64> {
        let root = egraph.find(id);
        self.best
            .get(root.0 as usize)
            .and_then(|entry| entry.as_ref().map(|(c, _)| *c))
    }
}

// ---------------------------------------------------------------------------
// Barrier-Aware NirBlock Lifting, Equality Saturation & DAG Extraction
// ---------------------------------------------------------------------------

/// Telemetry returned by [`optimize_function_egraph`].
#[derive(Debug, Clone, Default)]
pub struct FnEGraphStats {
    pub rewrites: usize,
    pub iters: usize,
    pub nodes_peak: usize,
    pub fma_fusions: usize,
    pub strength_reductions: usize,
    pub const_folds: usize,
    pub cse_eliminated: usize,
}

enum AnchoredEvent {
    SlotStore {
        slot: SlotId,
        value: Id,
    },
    SlotLoad {
        dst: ValueId,
        slot: SlotId,
        eclass: Id,
    },
    SliceLoad {
        dst: ValueId,
        slice: Id,
        index: Id,
        eclass: Id,
    },
    SliceStore {
        slice: Id,
        index: Id,
        value: Id,
    },
    Prefetch {
        slice: Id,
        index: Id,
    },
    GuardLe {
        lhs: Id,
        rhs: Id,
    },
    GuardPow2 {
        op: Id,
    },
    MulChecked {
        dst: ValueId,
        lhs: Id,
        rhs: Id,
        eclass: Id,
    },
    ArenaAlloc {
        dst: ValueId,
        arena: Id,
        count: Id,
        align: Option<u16>,
        eclass: Id,
    },
    OwnAlloc {
        dst: ValueId,
        count: Id,
        align: Option<u16>,
        eclass: Id,
    },
    OwnRo {
        dst: ValueId,
        owner: Id,
        eclass: Id,
    },
    OwnMut {
        dst: ValueId,
        owner: Id,
        eclass: Id,
    },
    OwnMove {
        dst: ValueId,
        src: Id,
        eclass: Id,
    },
    OwnFree {
        owner: Id,
    },
    SplitMut {
        src: Id,
        mid: Id,
        left: ValueId,
        right: ValueId,
        left_ec: Id,
        right_ec: Id,
    },
    ColMut {
        dst: ValueId,
        table: Id,
        field: String,
        eclass: Id,
    },
    Call {
        dst: Option<ValueId>,
        callee: String,
        args: Vec<Id>,
        eclass: Option<Id>,
    },
    Q8Load {
        dst: ValueId,
        cell_id: u16,
        row: Id,
        col: Id,
        eclass: Id,
    },
    CellLookup {
        dst: ValueId,
        cell_id: u16,
        row_index: Id,
        eclass: Id,
    },
    CellMatVec {
        dst: ValueId,
        cell_id: u16,
        vector: Id,
        eclass: Id,
    },
    VecPack {
        dst: ValueId,
        items: Vec<Id>,
        eclass: Id,
    },
    SeqBufNew {
        slot: SlotId,
        capacity: u16,
    },
    SeqBufPush {
        slot: SlotId,
        elem: Id,
    },
    SeqBufFinish {
        dst: ValueId,
        slot: SlotId,
        eclass: Id,
    },
    VSplat {
        dst: ValueId,
        value: Id,
        eclass: Id,
    },
    VLoad {
        dst: ValueId,
        slice: Id,
        index: Id,
        eclass: Id,
    },
    VStore {
        slice: Id,
        index: Id,
        value: Id,
    },
    VBinOp {
        dst: ValueId,
        op: SimdBinOp,
        lhs: Id,
        rhs: Id,
        eclass: Id,
    },
    VFma {
        dst: ValueId,
        a: Id,
        b: Id,
        c: Id,
        eclass: Id,
    },
    VCmp {
        dst: ValueId,
        op: SimdCmpOp,
        lhs: Id,
        rhs: Id,
        eclass: Id,
    },
    VSelect {
        dst: ValueId,
        mask: Id,
        on_true: Id,
        on_false: Id,
        eclass: Id,
    },
    VReduce {
        dst: ValueId,
        op: SimdReduceOp,
        vec: Id,
        eclass: Id,
    },
    VExtract {
        dst: ValueId,
        vec: Id,
        lane: u16,
        eclass: Id,
    },
    VShuffle {
        dst: ValueId,
        lhs: Id,
        rhs: Id,
        indices: Vec<u16>,
        eclass: Id,
    },
    Passthrough(NirInst),
}

enum LiftedTerminator {
    Jump(crate::nir::ir::BlockId),
    CondBranch {
        cond: Id,
        then_bb: crate::nir::ir::BlockId,
        else_bb: crate::nir::ir::BlockId,
    },
    Return(Option<Id>),
    Unreachable,
}

/// Runs E-Graph equality saturation, hardware-aware algebraic rewriting, FMA fusion,
/// bitmask/shift strength reduction, `Select` canonicalization, store-to-load forwarding,
/// and CSE over every basic block of `func`.
pub fn optimize_function_egraph(func: &mut NirFunction, config: &OptConfig) -> FnEGraphStats {
    let mut stats = FnEGraphStats::default();
    if func.blocks.is_empty() {
        return stats;
    }

    // Precompute which SSA ValueIds are used outside their defining block so we know
    // which pure values are live-out of each basic block.
    let live_out_by_block = compute_cross_block_live_outs(func);

    // Traverse reachable blocks in Reverse Post-Order so dominating blocks populate
    // `global_subst` before dominated blocks, then process any remaining blocks.
    let cfg = crate::nir::opt::pass::CfgInfo::build(func);
    let mut order = cfg.rpo;
    let mut visited = vec![false; func.blocks.len()];
    for &b in &order {
        visited[b] = true;
    }
    for (b, &seen) in visited.iter().enumerate() {
        if !seen {
            order.push(b);
        }
    }

    // Function-wide value substitution table populated as pure definitions get rewritten
    // or CSE'd across blocks.
    let mut global_subst: HashMap<ValueId, NirOperand> = HashMap::new();

    for bb_idx in order {
        let block_clone = func.blocks[bb_idx].clone();
        let live_outs = &live_out_by_block[bb_idx];

        let (new_block, bb_stats, local_subst) = optimize_single_block(
            &block_clone,
            &mut func.value_types,
            &func.slots,
            func.total_arith,
            live_outs,
            &global_subst,
            config,
        );

        func.blocks[bb_idx] = new_block;
        stats.rewrites += bb_stats.rewrites;
        stats.iters += bb_stats.iters;
        stats.nodes_peak = stats.nodes_peak.max(bb_stats.nodes_peak);
        stats.fma_fusions += bb_stats.fma_fusions;
        stats.strength_reductions += bb_stats.strength_reductions;
        stats.const_folds += bb_stats.const_folds;
        stats.cse_eliminated += bb_stats.cse_eliminated;

        for (k, v) in local_subst {
            global_subst.insert(k, v);
        }
    }

    // Apply all recorded global substitutions across every block so cross-block uses of
    // rewritten/eliminated pure ValueIds point directly to their canonical operands.
    if !global_subst.is_empty() {
        apply_global_subst(func, &global_subst);
    }

    stats
}

fn resolve_subst(mut op: NirOperand, subst: &HashMap<ValueId, NirOperand>) -> NirOperand {
    let mut hops = 0usize;
    while let NirOperand::Value(v) = op {
        if let Some(&next) = subst.get(&v) {
            if next == op || hops > 64 {
                break;
            }
            op = next;
            hops += 1;
        } else {
            break;
        }
    }
    op
}

fn resolve_val_subst(mut v: ValueId, subst: &HashMap<ValueId, NirOperand>) -> ValueId {
    let mut hops = 0usize;
    while let Some(&NirOperand::Value(next)) = subst.get(&v) {
        if next == v || hops > 64 {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

fn optimize_single_block(
    block: &NirBlock,
    value_types: &mut Vec<NirType>,
    slots: &[crate::nir::ir::NirSlot],
    total_arith: bool,
    live_outs: &HashSet<ValueId>,
    global_subst: &HashMap<ValueId, NirOperand>,
    config: &OptConfig,
) -> (NirBlock, FnEGraphStats, Vec<(ValueId, NirOperand)>) {
    let mut eg = EGraph::new();
    let mut val_to_ec: HashMap<ValueId, Id> = HashMap::new();
    let mut pure_defs: Vec<(ValueId, Id)> = Vec::new();
    let mut anchored: Vec<AnchoredEvent> = Vec::new();

    // Intra-block forwarding / CSE caches (invalidated conservatively at barriers):
    let mut slot_known: HashMap<SlotId, Id> = HashMap::new();
    let mut slice_load_cache: HashMap<(Id, Id), Id> = HashMap::new();
    let mut lift_cse_hits = 0usize;

    let lift_op = |op: NirOperand,
                   eg: &mut EGraph,
                   val_to_ec: &mut HashMap<ValueId, Id>,
                   value_types: &[NirType]|
     -> Id {
        let resolved = resolve_subst(op, global_subst);
        match resolved {
            NirOperand::Const(c) => eg.add_const(c),
            NirOperand::Value(v) => {
                if let Some(&id) = val_to_ec.get(&v) {
                    eg.find_mut(id)
                } else {
                    let ty = value_types[v.0 as usize].clone();
                    let id = eg.add(ENode::Opaque(v), ty);
                    val_to_ec.insert(v, id);
                    id
                }
            }
        }
    };

    let mut pure_insts_in = 0usize;

    for inst in &block.insts {
        match inst {
            NirInst::Copy { dst, src } => {
                pure_insts_in += 1;
                let s_id = lift_op(*src, &mut eg, &mut val_to_ec, value_types);
                if eg.class_ty(s_id) == &value_types[dst.0 as usize] {
                    val_to_ec.insert(*dst, s_id);
                    pure_defs.push((*dst, s_id));
                } else {
                    let ty = value_types[dst.0 as usize].clone();
                    let ec = eg.add(ENode::Opaque(*dst), ty);
                    val_to_ec.insert(*dst, ec);
                    anchored.push(AnchoredEvent::Passthrough(inst.clone()));
                }
            }
            NirInst::BinOp { dst, op, lhs, rhs } => {
                pure_insts_in += 1;
                let l_id = lift_op(*lhs, &mut eg, &mut val_to_ec, value_types);
                let r_id = lift_op(*rhs, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::BinOp(*op, l_id, r_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::Fma { dst, a, b, c } => {
                pure_insts_in += 1;
                let a_id = lift_op(*a, &mut eg, &mut val_to_ec, value_types);
                let b_id = lift_op(*b, &mut eg, &mut val_to_ec, value_types);
                let c_id = lift_op(*c, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::Fma(a_id, b_id, c_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::Clamp { dst, x, lo, hi } => {
                pure_insts_in += 1;
                let x_id = lift_op(*x, &mut eg, &mut val_to_ec, value_types);
                let lo_id = lift_op(*lo, &mut eg, &mut val_to_ec, value_types);
                let hi_id = lift_op(*hi, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::Clamp(x_id, lo_id, hi_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::UnaryOp { dst, op, src } => {
                pure_insts_in += 1;
                let s_id = lift_op(*src, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::UnaryOp(*op, s_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::Cmp { dst, op, lhs, rhs } => {
                pure_insts_in += 1;
                let l_id = lift_op(*lhs, &mut eg, &mut val_to_ec, value_types);
                let r_id = lift_op(*rhs, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::Cmp(*op, l_id, r_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::Select {
                dst,
                cond,
                on_true,
                on_false,
            } => {
                pure_insts_in += 1;
                let c_id = lift_op(*cond, &mut eg, &mut val_to_ec, value_types);
                let t_id = lift_op(*on_true, &mut eg, &mut val_to_ec, value_types);
                let f_id = lift_op(*on_false, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::Select(c_id, t_id, f_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::Cast { dst, src } => {
                pure_insts_in += 1;
                let s_id = lift_op(*src, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::Cast(ty.clone(), s_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::Len { dst, src } => {
                pure_insts_in += 1;
                let s_id = lift_op(
                    NirOperand::Value(*src),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::Len(s_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::ColRo { dst, table, field } => {
                pure_insts_in += 1;
                let t_id = lift_op(
                    NirOperand::Value(*table),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::ColRo(t_id, field.clone()), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::ResOk { dst, value } => {
                pure_insts_in += 1;
                let v_id = lift_op(*value, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::ResOk(v_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::ResErr { dst, error } => {
                pure_insts_in += 1;
                let e_id = lift_op(*error, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::ResErr(e_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::ResIsOk { dst, res } => {
                pure_insts_in += 1;
                let r_id = lift_op(
                    NirOperand::Value(*res),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::ResIsOk(r_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::ResUnwrapOk { dst, res } => {
                pure_insts_in += 1;
                let r_id = lift_op(
                    NirOperand::Value(*res),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::ResUnwrapOk(r_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }
            NirInst::ResUnwrapErr { dst, res } => {
                pure_insts_in += 1;
                let r_id = lift_op(
                    NirOperand::Value(*res),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let before = eg.total_nodes();
                let ec = eg.add(ENode::ResUnwrapErr(r_id), ty);
                if eg.total_nodes() == before {
                    lift_cse_hits += 1;
                }
                val_to_ec.insert(*dst, ec);
                pure_defs.push((*dst, ec));
            }

            // --- Slot access with sound intra-block store-to-load & load-to-load CSE ---
            NirInst::SlotLoad { dst, slot } => {
                let dst_ty = value_types[dst.0 as usize].clone();
                if let Some(&known_ec) = slot_known.get(slot) {
                    if eg.class_ty(known_ec) == &dst_ty {
                        // Reuse exact earlier load or forwarded stored value!
                        val_to_ec.insert(*dst, known_ec);
                        pure_defs.push((*dst, known_ec));
                        lift_cse_hits += 1;
                        continue;
                    }
                }
                let ec = eg.add(ENode::Opaque(*dst), dst_ty);
                val_to_ec.insert(*dst, ec);
                slot_known.insert(*slot, ec);
                anchored.push(AnchoredEvent::SlotLoad {
                    dst: *dst,
                    slot: *slot,
                    eclass: ec,
                });
            }
            NirInst::SlotStore { slot, value } => {
                let v_id = lift_op(*value, &mut eg, &mut val_to_ec, value_types);
                if eg.class_ty(v_id) == &slots[slot.0 as usize].ty {
                    slot_known.insert(*slot, v_id);
                } else {
                    slot_known.remove(slot);
                }
                anchored.push(AnchoredEvent::SlotStore {
                    slot: *slot,
                    value: v_id,
                });
            }

            // --- Slice loads (CSE within same memory epoch) & barriers ---
            NirInst::SliceLoad { dst, slice, index } => {
                let s_id = lift_op(
                    NirOperand::Value(*slice),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let idx_id = lift_op(*index, &mut eg, &mut val_to_ec, value_types);
                let key = (eg.find_mut(s_id), eg.find_mut(idx_id));
                let dst_ty = value_types[dst.0 as usize].clone();
                if let Some(&cached_ec) = slice_load_cache.get(&key) {
                    if eg.class_ty(cached_ec) == &dst_ty {
                        val_to_ec.insert(*dst, cached_ec);
                        pure_defs.push((*dst, cached_ec));
                        lift_cse_hits += 1;
                        continue;
                    }
                }
                let ec = eg.add(ENode::Opaque(*dst), dst_ty);
                val_to_ec.insert(*dst, ec);
                slice_load_cache.insert(key, ec);
                anchored.push(AnchoredEvent::SliceLoad {
                    dst: *dst,
                    slice: s_id,
                    index: idx_id,
                    eclass: ec,
                });
            }
            NirInst::SliceStore {
                slice,
                index,
                value,
            } => {
                let s_id = lift_op(
                    NirOperand::Value(*slice),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let idx_id = lift_op(*index, &mut eg, &mut val_to_ec, value_types);
                let val_id = lift_op(*value, &mut eg, &mut val_to_ec, value_types);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::SliceStore {
                    slice: s_id,
                    index: idx_id,
                    value: val_id,
                });
            }
            NirInst::Prefetch { slice, index } => {
                let s_id = lift_op(
                    NirOperand::Value(*slice),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let idx_id = lift_op(*index, &mut eg, &mut val_to_ec, value_types);
                anchored.push(AnchoredEvent::Prefetch {
                    slice: s_id,
                    index: idx_id,
                });
            }
            NirInst::GuardLe { lhs, rhs } => {
                let l_id = lift_op(*lhs, &mut eg, &mut val_to_ec, value_types);
                let r_id = lift_op(*rhs, &mut eg, &mut val_to_ec, value_types);
                // Do not let SliceLoad CSE cross guards (guards establish bounds proofs).
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::GuardLe {
                    lhs: l_id,
                    rhs: r_id,
                });
            }
            NirInst::GuardPow2 { op } => {
                let o_id = lift_op(*op, &mut eg, &mut val_to_ec, value_types);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::GuardPow2 { op: o_id });
            }
            NirInst::MulChecked { dst, lhs, rhs } => {
                let l_id = lift_op(*lhs, &mut eg, &mut val_to_ec, value_types);
                let r_id = lift_op(*rhs, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::MulChecked {
                    dst: *dst,
                    lhs: l_id,
                    rhs: r_id,
                    eclass: ec,
                });
            }
            NirInst::ArenaAlloc {
                dst,
                arena,
                count,
                align,
            } => {
                let a_id = lift_op(
                    NirOperand::Value(*arena),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let c_id = lift_op(*count, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::ArenaAlloc {
                    dst: *dst,
                    arena: a_id,
                    count: c_id,
                    align: *align,
                    eclass: ec,
                });
            }
            NirInst::OwnAlloc { dst, count, align } => {
                let c_id = lift_op(*count, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::OwnAlloc {
                    dst: *dst,
                    count: c_id,
                    align: *align,
                    eclass: ec,
                });
            }
            NirInst::OwnRo { dst, owner } => {
                let o_id = lift_op(
                    NirOperand::Value(*owner),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::OwnRo {
                    dst: *dst,
                    owner: o_id,
                    eclass: ec,
                });
            }
            NirInst::OwnMut { dst, owner } => {
                let o_id = lift_op(
                    NirOperand::Value(*owner),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::OwnMut {
                    dst: *dst,
                    owner: o_id,
                    eclass: ec,
                });
            }
            NirInst::OwnMove { dst, src } => {
                let s_id = lift_op(
                    NirOperand::Value(*src),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::OwnMove {
                    dst: *dst,
                    src: s_id,
                    eclass: ec,
                });
            }
            NirInst::OwnFree { owner } => {
                let o_id = lift_op(
                    NirOperand::Value(*owner),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::OwnFree { owner: o_id });
            }
            NirInst::SplitMut {
                src,
                mid,
                left,
                right,
            } => {
                let s_id = lift_op(
                    NirOperand::Value(*src),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let mid_id = lift_op(*mid, &mut eg, &mut val_to_ec, value_types);
                let lty = value_types[left.0 as usize].clone();
                let rty = value_types[right.0 as usize].clone();
                let left_ec = eg.add(ENode::Opaque(*left), lty);
                let right_ec = eg.add(ENode::Opaque(*right), rty);
                val_to_ec.insert(*left, left_ec);
                val_to_ec.insert(*right, right_ec);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::SplitMut {
                    src: s_id,
                    mid: mid_id,
                    left: *left,
                    right: *right,
                    left_ec,
                    right_ec,
                });
            }
            NirInst::ColMut { dst, table, field } => {
                let t_id = lift_op(
                    NirOperand::Value(*table),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::ColMut {
                    dst: *dst,
                    table: t_id,
                    field: field.clone(),
                    eclass: ec,
                });
            }
            NirInst::Call { dst, callee, args } => {
                let arg_ids: Vec<Id> = args
                    .iter()
                    .map(|a| lift_op(*a, &mut eg, &mut val_to_ec, value_types))
                    .collect();
                slice_load_cache.clear();
                let eclass = dst.map(|d| {
                    let ty = value_types[d.0 as usize].clone();
                    let ec = eg.add(ENode::Opaque(d), ty);
                    val_to_ec.insert(d, ec);
                    ec
                });
                anchored.push(AnchoredEvent::Call {
                    dst: *dst,
                    callee: callee.clone(),
                    args: arg_ids,
                    eclass,
                });
            }
            NirInst::Q8Load {
                dst,
                cell_id,
                row,
                col,
            } => {
                let r_id = lift_op(*row, &mut eg, &mut val_to_ec, value_types);
                let c_id = lift_op(*col, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::Q8Load {
                    dst: *dst,
                    cell_id: *cell_id,
                    row: r_id,
                    col: c_id,
                    eclass: ec,
                });
            }
            NirInst::CellLookup {
                dst,
                cell_id,
                row_index,
            } => {
                let r_id = lift_op(*row_index, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::CellLookup {
                    dst: *dst,
                    cell_id: *cell_id,
                    row_index: r_id,
                    eclass: ec,
                });
            }
            NirInst::CellMatVec {
                dst,
                cell_id,
                vector,
            } => {
                let v_id = lift_op(*vector, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::CellMatVec {
                    dst: *dst,
                    cell_id: *cell_id,
                    vector: v_id,
                    eclass: ec,
                });
            }
            NirInst::VecPack { dst, items } => {
                let item_ids: Vec<Id> = items
                    .iter()
                    .map(|it| lift_op(*it, &mut eg, &mut val_to_ec, value_types))
                    .collect();
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VecPack {
                    dst: *dst,
                    items: item_ids,
                    eclass: ec,
                });
            }
            NirInst::SeqBufNew { slot, capacity } => {
                slot_known.remove(slot);
                anchored.push(AnchoredEvent::SeqBufNew {
                    slot: *slot,
                    capacity: *capacity,
                });
            }
            NirInst::SeqBufPush { slot, elem } => {
                let e_id = lift_op(*elem, &mut eg, &mut val_to_ec, value_types);
                slot_known.remove(slot);
                anchored.push(AnchoredEvent::SeqBufPush {
                    slot: *slot,
                    elem: e_id,
                });
            }
            NirInst::SeqBufFinish { dst, slot } => {
                slot_known.remove(slot);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::SeqBufFinish {
                    dst: *dst,
                    slot: *slot,
                    eclass: ec,
                });
            }
            NirInst::Requires(_) | NirInst::Ensures(_) => {
                anchored.push(AnchoredEvent::Passthrough(inst.clone()));
            }
            NirInst::VSplat { dst, value } => {
                let v_id = lift_op(*value, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VSplat {
                    dst: *dst,
                    value: v_id,
                    eclass: ec,
                });
            }
            NirInst::VLoad { dst, slice, index } => {
                let s_id = lift_op(
                    NirOperand::Value(*slice),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let i_id = lift_op(*index, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VLoad {
                    dst: *dst,
                    slice: s_id,
                    index: i_id,
                    eclass: ec,
                });
            }
            NirInst::VStore {
                slice,
                index,
                value,
            } => {
                let s_id = lift_op(
                    NirOperand::Value(*slice),
                    &mut eg,
                    &mut val_to_ec,
                    value_types,
                );
                let i_id = lift_op(*index, &mut eg, &mut val_to_ec, value_types);
                let v_id = lift_op(*value, &mut eg, &mut val_to_ec, value_types);
                slice_load_cache.clear();
                anchored.push(AnchoredEvent::VStore {
                    slice: s_id,
                    index: i_id,
                    value: v_id,
                });
            }
            NirInst::VBinOp { dst, op, lhs, rhs } => {
                let l_id = lift_op(*lhs, &mut eg, &mut val_to_ec, value_types);
                let r_id = lift_op(*rhs, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VBinOp {
                    dst: *dst,
                    op: *op,
                    lhs: l_id,
                    rhs: r_id,
                    eclass: ec,
                });
            }
            NirInst::VFma { dst, a, b, c } => {
                let a_id = lift_op(*a, &mut eg, &mut val_to_ec, value_types);
                let b_id = lift_op(*b, &mut eg, &mut val_to_ec, value_types);
                let c_id = lift_op(*c, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VFma {
                    dst: *dst,
                    a: a_id,
                    b: b_id,
                    c: c_id,
                    eclass: ec,
                });
            }
            NirInst::VCmp { dst, op, lhs, rhs } => {
                let l_id = lift_op(*lhs, &mut eg, &mut val_to_ec, value_types);
                let r_id = lift_op(*rhs, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VCmp {
                    dst: *dst,
                    op: *op,
                    lhs: l_id,
                    rhs: r_id,
                    eclass: ec,
                });
            }
            NirInst::VSelect {
                dst,
                mask,
                on_true,
                on_false,
            } => {
                let m_id = lift_op(*mask, &mut eg, &mut val_to_ec, value_types);
                let t_id = lift_op(*on_true, &mut eg, &mut val_to_ec, value_types);
                let f_id = lift_op(*on_false, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VSelect {
                    dst: *dst,
                    mask: m_id,
                    on_true: t_id,
                    on_false: f_id,
                    eclass: ec,
                });
            }
            NirInst::VReduce { dst, op, vec } => {
                let v_id = lift_op(*vec, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VReduce {
                    dst: *dst,
                    op: *op,
                    vec: v_id,
                    eclass: ec,
                });
            }
            NirInst::VExtract { dst, vec, lane } => {
                let v_id = lift_op(*vec, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VExtract {
                    dst: *dst,
                    vec: v_id,
                    lane: *lane,
                    eclass: ec,
                });
            }
            NirInst::VShuffle {
                dst,
                lhs,
                rhs,
                indices,
            } => {
                let l_id = lift_op(*lhs, &mut eg, &mut val_to_ec, value_types);
                let r_id = lift_op(*rhs, &mut eg, &mut val_to_ec, value_types);
                let ty = value_types[dst.0 as usize].clone();
                let ec = eg.add(ENode::Opaque(*dst), ty);
                val_to_ec.insert(*dst, ec);
                anchored.push(AnchoredEvent::VShuffle {
                    dst: *dst,
                    lhs: l_id,
                    rhs: r_id,
                    indices: indices.clone(),
                    eclass: ec,
                });
            }
        }
    }

    let lifted_term = match &block.terminator {
        NirTerminator::Jump(bb) => LiftedTerminator::Jump(*bb),
        NirTerminator::CondBranch {
            cond,
            then_bb,
            else_bb,
        } => LiftedTerminator::CondBranch {
            cond: lift_op(*cond, &mut eg, &mut val_to_ec, value_types),
            then_bb: *then_bb,
            else_bb: *else_bb,
        },
        NirTerminator::Return(Some(op)) => {
            LiftedTerminator::Return(Some(lift_op(*op, &mut eg, &mut val_to_ec, value_types)))
        }
        NirTerminator::Return(None) => LiftedTerminator::Return(None),
        NirTerminator::Unreachable => LiftedTerminator::Unreachable,
    };

    // Run bounded equality saturation with algebraic, FMA, shift/bitmask, and select rules.
    let sat: SaturationStats = saturate_egraph(&mut eg, config, total_arith);

    // Extract minimal-cost representative e-node per e-class.
    let table = eg.extract_all(&config.cost_model);

    // Materialize optimized instructions in barrier-respecting topological order.
    let mut new_insts: Vec<NirInst> = Vec::with_capacity(block.insts.len());
    let mut emitted_ec: HashMap<Id, NirOperand> = HashMap::new();
    let mut pure_insts_out = 0usize;

    let materialize = |target: Id,
                       out_insts: &mut Vec<NirInst>,
                       emitted: &mut HashMap<Id, NirOperand>,
                       vtypes: &mut Vec<NirType>,
                       pure_out: &mut usize|
     -> NirOperand {
        materialize_eclass(target, &eg, &table, out_insts, emitted, vtypes, pure_out)
    };
    let materialize_val = |target: Id,
                           out_insts: &mut Vec<NirInst>,
                           emitted: &mut HashMap<Id, NirOperand>,
                           vtypes: &mut Vec<NirType>,
                           pure_out: &mut usize|
     -> ValueId {
        match materialize_eclass(target, &eg, &table, out_insts, emitted, vtypes, pure_out) {
            NirOperand::Value(v) => v,
            NirOperand::Const(c) => {
                unreachable!("non-scalar capability/res operand materialized to const {c:?}")
            }
        }
    };

    for event in anchored {
        match event {
            AnchoredEvent::SlotStore { slot, value } => {
                let v = materialize(
                    value,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::SlotStore { slot, value: v });
            }
            AnchoredEvent::SlotLoad { dst, slot, eclass } => {
                new_insts.push(NirInst::SlotLoad { dst, slot });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::SliceLoad {
                dst,
                slice,
                index,
                eclass,
            } => {
                let s = materialize_val(
                    slice,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let idx = materialize(
                    index,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::SliceLoad {
                    dst,
                    slice: s,
                    index: idx,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::SliceStore {
                slice,
                index,
                value,
            } => {
                let s = materialize_val(
                    slice,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let idx = materialize(
                    index,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let val = materialize(
                    value,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::SliceStore {
                    slice: s,
                    index: idx,
                    value: val,
                });
            }
            AnchoredEvent::Prefetch { slice, index } => {
                let s = materialize_val(
                    slice,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let idx = materialize(
                    index,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::Prefetch {
                    slice: s,
                    index: idx,
                });
            }
            AnchoredEvent::GuardLe { lhs, rhs } => {
                let l = materialize(
                    lhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let r = materialize(
                    rhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::GuardLe { lhs: l, rhs: r });
            }
            AnchoredEvent::GuardPow2 { op } => {
                let o = materialize(
                    op,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::GuardPow2 { op: o });
            }
            AnchoredEvent::MulChecked {
                dst,
                lhs,
                rhs,
                eclass,
            } => {
                let l = materialize(
                    lhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let r = materialize(
                    rhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::MulChecked {
                    dst,
                    lhs: l,
                    rhs: r,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::ArenaAlloc {
                dst,
                arena,
                count,
                align,
                eclass,
            } => {
                let a = materialize_val(
                    arena,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let c = materialize(
                    count,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::ArenaAlloc {
                    dst,
                    arena: a,
                    count: c,
                    align,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::OwnAlloc {
                dst,
                count,
                align,
                eclass,
            } => {
                let c = materialize(
                    count,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::OwnAlloc {
                    dst,
                    count: c,
                    align,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::OwnRo { dst, owner, eclass } => {
                let o = materialize_val(
                    owner,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::OwnRo { dst, owner: o });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::OwnMut { dst, owner, eclass } => {
                let o = materialize_val(
                    owner,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::OwnMut { dst, owner: o });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::OwnMove { dst, src, eclass } => {
                let s = materialize_val(
                    src,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::OwnMove { dst, src: s });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::OwnFree { owner } => {
                let o = materialize_val(
                    owner,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::OwnFree { owner: o });
            }
            AnchoredEvent::SplitMut {
                src,
                mid,
                left,
                right,
                left_ec,
                right_ec,
            } => {
                let s = materialize_val(
                    src,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let m = materialize(
                    mid,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::SplitMut {
                    src: s,
                    mid: m,
                    left,
                    right,
                });
                let lroot = eg.find(left_ec);
                let rroot = eg.find(right_ec);
                emitted_ec.entry(lroot).or_insert(NirOperand::Value(left));
                emitted_ec.entry(rroot).or_insert(NirOperand::Value(right));
            }
            AnchoredEvent::ColMut {
                dst,
                table,
                field,
                eclass,
            } => {
                let t = materialize_val(
                    table,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::ColMut {
                    dst,
                    table: t,
                    field,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::Call {
                dst,
                callee,
                args,
                eclass,
            } => {
                let mat_args: Vec<NirOperand> = args
                    .into_iter()
                    .map(|a| {
                        materialize(
                            a,
                            &mut new_insts,
                            &mut emitted_ec,
                            value_types,
                            &mut pure_insts_out,
                        )
                    })
                    .collect();
                new_insts.push(NirInst::Call {
                    dst,
                    callee,
                    args: mat_args,
                });
                if let (Some(d), Some(ec)) = (dst, eclass) {
                    let root = eg.find(ec);
                    emitted_ec.entry(root).or_insert(NirOperand::Value(d));
                }
            }
            AnchoredEvent::Q8Load {
                dst,
                cell_id,
                row,
                col,
                eclass,
            } => {
                let r = materialize(
                    row,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let c = materialize(
                    col,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::Q8Load {
                    dst,
                    cell_id,
                    row: r,
                    col: c,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::CellLookup {
                dst,
                cell_id,
                row_index,
                eclass,
            } => {
                let r = materialize(
                    row_index,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::CellLookup {
                    dst,
                    cell_id,
                    row_index: r,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::CellMatVec {
                dst,
                cell_id,
                vector,
                eclass,
            } => {
                let v = materialize(
                    vector,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::CellMatVec {
                    dst,
                    cell_id,
                    vector: v,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VecPack { dst, items, eclass } => {
                let mat_items: Vec<NirOperand> = items
                    .into_iter()
                    .map(|it| {
                        materialize(
                            it,
                            &mut new_insts,
                            &mut emitted_ec,
                            value_types,
                            &mut pure_insts_out,
                        )
                    })
                    .collect();
                new_insts.push(NirInst::VecPack {
                    dst,
                    items: mat_items,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::SeqBufNew { slot, capacity } => {
                new_insts.push(NirInst::SeqBufNew { slot, capacity });
            }
            AnchoredEvent::SeqBufPush { slot, elem } => {
                let e = materialize(
                    elem,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::SeqBufPush { slot, elem: e });
            }
            AnchoredEvent::SeqBufFinish { dst, slot, eclass } => {
                new_insts.push(NirInst::SeqBufFinish { dst, slot });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VSplat { dst, value, eclass } => {
                let v = materialize(
                    value,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VSplat { dst, value: v });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VLoad {
                dst,
                slice,
                index,
                eclass,
            } => {
                let s = materialize_val(
                    slice,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let i = materialize(
                    index,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VLoad {
                    dst,
                    slice: s,
                    index: i,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VStore {
                slice,
                index,
                value,
            } => {
                let s = materialize_val(
                    slice,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let i = materialize(
                    index,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let v = materialize(
                    value,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VStore {
                    slice: s,
                    index: i,
                    value: v,
                });
            }
            AnchoredEvent::VBinOp {
                dst,
                op,
                lhs,
                rhs,
                eclass,
            } => {
                let l = materialize(
                    lhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let r = materialize(
                    rhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VBinOp {
                    dst,
                    op,
                    lhs: l,
                    rhs: r,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VFma {
                dst,
                a,
                b,
                c,
                eclass,
            } => {
                let av = materialize(
                    a,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let bv = materialize(
                    b,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let cv = materialize(
                    c,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VFma {
                    dst,
                    a: av,
                    b: bv,
                    c: cv,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VCmp {
                dst,
                op,
                lhs,
                rhs,
                eclass,
            } => {
                let l = materialize(
                    lhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let r = materialize(
                    rhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VCmp {
                    dst,
                    op,
                    lhs: l,
                    rhs: r,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VSelect {
                dst,
                mask,
                on_true,
                on_false,
                eclass,
            } => {
                let m = materialize(
                    mask,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let t = materialize(
                    on_true,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let f = materialize(
                    on_false,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VSelect {
                    dst,
                    mask: m,
                    on_true: t,
                    on_false: f,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VReduce {
                dst,
                op,
                vec,
                eclass,
            } => {
                let v = materialize(
                    vec,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VReduce { dst, op, vec: v });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VExtract {
                dst,
                vec,
                lane,
                eclass,
            } => {
                let v = materialize(
                    vec,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VExtract { dst, vec: v, lane });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::VShuffle {
                dst,
                lhs,
                rhs,
                indices,
                eclass,
            } => {
                let l = materialize(
                    lhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                let r = materialize(
                    rhs,
                    &mut new_insts,
                    &mut emitted_ec,
                    value_types,
                    &mut pure_insts_out,
                );
                new_insts.push(NirInst::VShuffle {
                    dst,
                    lhs: l,
                    rhs: r,
                    indices,
                });
                let root = eg.find(eclass);
                emitted_ec.entry(root).or_insert(NirOperand::Value(dst));
            }
            AnchoredEvent::Passthrough(inst) => {
                new_insts.push(inst);
            }
        }
    }

    // Materialize every pure definition that is live-out to another basic block and record
    // its global substitution mapping (`orig_dst -> materialized_operand`).
    let mut local_subst = Vec::new();
    for (orig_dst, ec_id) in pure_defs {
        if live_outs.contains(&orig_dst) {
            let op = materialize(
                ec_id,
                &mut new_insts,
                &mut emitted_ec,
                value_types,
                &mut pure_insts_out,
            );
            local_subst.push((orig_dst, op));
        }
    }

    // Materialize the block terminator.
    let new_term = match lifted_term {
        LiftedTerminator::Jump(bb) => NirTerminator::Jump(bb),
        LiftedTerminator::CondBranch {
            cond,
            then_bb,
            else_bb,
        } => {
            let c = materialize(
                cond,
                &mut new_insts,
                &mut emitted_ec,
                value_types,
                &mut pure_insts_out,
            );
            // Constant branch folding: `br true, T, E -> jmp T`; `br false, T, E -> jmp E`.
            match c {
                NirOperand::Const(NirConst::Bool(true)) => NirTerminator::Jump(then_bb),
                NirOperand::Const(NirConst::Bool(false)) => NirTerminator::Jump(else_bb),
                _ if then_bb == else_bb => NirTerminator::Jump(then_bb),
                _ => NirTerminator::CondBranch {
                    cond: c,
                    then_bb,
                    else_bb,
                },
            }
        }
        LiftedTerminator::Return(Some(op)) => {
            let v = materialize(
                op,
                &mut new_insts,
                &mut emitted_ec,
                value_types,
                &mut pure_insts_out,
            );
            NirTerminator::Return(Some(v))
        }
        LiftedTerminator::Return(None) => NirTerminator::Return(None),
        LiftedTerminator::Unreachable => NirTerminator::Unreachable,
    };

    // Count CSE eliminations: lift-time hash-consing hits + extra deduplication from saturation.
    let sat_cse_extra = pure_insts_in
        .saturating_sub(pure_insts_out)
        .saturating_sub(sat.const_folds)
        .saturating_sub(sat.fma_fusions);
    let cse_eliminated = lift_cse_hits.max(sat_cse_extra);

    let bb_stats = FnEGraphStats {
        rewrites: sat.rewrites,
        iters: sat.iters,
        nodes_peak: sat.peak_nodes,
        fma_fusions: sat.fma_fusions,
        strength_reductions: sat.strength_reductions,
        const_folds: sat.const_folds,
        cse_eliminated,
    };

    (
        NirBlock {
            id: block.id,
            insts: new_insts,
            terminator: new_term,
        },
        bb_stats,
        local_subst,
    )
}

fn materialize_eclass(
    id: Id,
    eg: &EGraph,
    table: &ExtractionTable,
    out_insts: &mut Vec<NirInst>,
    emitted: &mut HashMap<Id, NirOperand>,
    value_types: &mut Vec<NirType>,
    pure_out: &mut usize,
) -> NirOperand {
    let root = eg.find(id);
    if let Some(&op) = emitted.get(&root) {
        return op;
    }

    let best = table
        .best_node(eg, root)
        .expect("every live e-class must have a finite-cost representative")
        .clone();

    let alloc_val = |vtypes: &mut Vec<NirType>, ty: NirType| -> ValueId {
        let vid = ValueId(vtypes.len() as u32);
        vtypes.push(ty);
        vid
    };

    let ty = eg.class_ty(root).clone();
    let result_op = match best {
        ENode::Opaque(v) => NirOperand::Value(v),
        ENode::Const(c) => NirOperand::Const(c.to_nir_const()),
        ENode::BinOp(op, a, b) => {
            let lhs = materialize_eclass(a, eg, table, out_insts, emitted, value_types, pure_out);
            let rhs = materialize_eclass(b, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::BinOp { dst, op, lhs, rhs });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::UnaryOp(op, a) => {
            let src = materialize_eclass(a, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::UnaryOp { dst, op, src });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::Fma(a, b, c) => {
            let av = materialize_eclass(a, eg, table, out_insts, emitted, value_types, pure_out);
            let bv = materialize_eclass(b, eg, table, out_insts, emitted, value_types, pure_out);
            let cv = materialize_eclass(c, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::Fma {
                dst,
                a: av,
                b: bv,
                c: cv,
            });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::Clamp(x, lo, hi) => {
            let xv = materialize_eclass(x, eg, table, out_insts, emitted, value_types, pure_out);
            let lov = materialize_eclass(lo, eg, table, out_insts, emitted, value_types, pure_out);
            let hiv = materialize_eclass(hi, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::Clamp {
                dst,
                x: xv,
                lo: lov,
                hi: hiv,
            });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::Cmp(op, a, b) => {
            let lhs = materialize_eclass(a, eg, table, out_insts, emitted, value_types, pure_out);
            let rhs = materialize_eclass(b, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::Cmp { dst, op, lhs, rhs });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::Select(c, t, f) => {
            let cond = materialize_eclass(c, eg, table, out_insts, emitted, value_types, pure_out);
            let on_true =
                materialize_eclass(t, eg, table, out_insts, emitted, value_types, pure_out);
            let on_false =
                materialize_eclass(f, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::Select {
                dst,
                cond,
                on_true,
                on_false,
            });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::Cast(target_ty, a) => {
            let src = materialize_eclass(a, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, target_ty);
            out_insts.push(NirInst::Cast { dst, src });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::Len(src_ec) => {
            let NirOperand::Value(src) =
                materialize_eclass(src_ec, eg, table, out_insts, emitted, value_types, pure_out)
            else {
                unreachable!("len operand must be a ValueId");
            };
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::Len { dst, src });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::ColRo(table_ec, field) => {
            let NirOperand::Value(table_v) = materialize_eclass(
                table_ec,
                eg,
                table,
                out_insts,
                emitted,
                value_types,
                pure_out,
            ) else {
                unreachable!("col_ro table operand must be a ValueId");
            };
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::ColRo {
                dst,
                table: table_v,
                field,
            });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::ResOk(a) => {
            let value = materialize_eclass(a, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::ResOk { dst, value });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::ResErr(a) => {
            let error = materialize_eclass(a, eg, table, out_insts, emitted, value_types, pure_out);
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::ResErr { dst, error });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::ResIsOk(res_ec) => {
            let NirOperand::Value(res) =
                materialize_eclass(res_ec, eg, table, out_insts, emitted, value_types, pure_out)
            else {
                unreachable!("is_ok operand must be a ValueId");
            };
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::ResIsOk { dst, res });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::ResUnwrapOk(res_ec) => {
            let NirOperand::Value(res) =
                materialize_eclass(res_ec, eg, table, out_insts, emitted, value_types, pure_out)
            else {
                unreachable!("unwrap_ok operand must be a ValueId");
            };
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::ResUnwrapOk { dst, res });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
        ENode::ResUnwrapErr(res_ec) => {
            let NirOperand::Value(res) =
                materialize_eclass(res_ec, eg, table, out_insts, emitted, value_types, pure_out)
            else {
                unreachable!("unwrap_err operand must be a ValueId");
            };
            let dst = alloc_val(value_types, ty);
            out_insts.push(NirInst::ResUnwrapErr { dst, res });
            *pure_out += 1;
            NirOperand::Value(dst)
        }
    };

    emitted.insert(root, result_op);
    result_op
}

/// Computes, for each basic block `bb`, the set of SSA [`ValueId`]s defined inside `bb`
/// that are referenced by at least one OTHER basic block `bb2 != bb`.
fn compute_cross_block_live_outs(func: &NirFunction) -> Vec<HashSet<ValueId>> {
    let mut def_bb: Vec<Option<usize>> = vec![None; func.value_types.len()];
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        for inst in &block.insts {
            for dv in inst.defined_values() {
                def_bb[dv.0 as usize] = Some(bb_idx);
            }
        }
    }

    let mut live_outs = vec![HashSet::new(); func.blocks.len()];
    for (bb_idx, block) in func.blocks.iter().enumerate() {
        let mut mark_use = |v: ValueId| {
            if let Some(d_bb) = def_bb.get(v.0 as usize).copied().flatten() {
                if d_bb != bb_idx {
                    live_outs[d_bb].insert(v);
                }
            }
        };
        for inst in &block.insts {
            for_each_used_value(inst, &mut mark_use);
        }
        match &block.terminator {
            NirTerminator::CondBranch {
                cond: NirOperand::Value(v),
                ..
            }
            | NirTerminator::Return(Some(NirOperand::Value(v))) => mark_use(*v),
            _ => {}
        }
    }
    live_outs
}

/// Visits every [`ValueId`] read by `inst`.
pub(crate) fn for_each_used_value(inst: &NirInst, mut f: impl FnMut(ValueId)) {
    fn visit_op(op: &NirOperand, f: &mut impl FnMut(ValueId)) {
        if let NirOperand::Value(v) = op {
            f(*v);
        }
    }
    match inst {
        NirInst::Copy { src, .. } | NirInst::UnaryOp { src, .. } | NirInst::Cast { src, .. } => {
            visit_op(src, &mut f);
        }
        NirInst::SlotLoad { .. }
        | NirInst::Requires(_)
        | NirInst::Ensures(_)
        | NirInst::SeqBufNew { .. }
        | NirInst::SeqBufFinish { .. } => {}
        NirInst::SlotStore { value, .. } | NirInst::ResOk { value, .. } => visit_op(value, &mut f),
        NirInst::ResErr { error, .. } => visit_op(error, &mut f),
        NirInst::Len { src, .. } | NirInst::OwnMove { src, .. } => f(*src),
        NirInst::MulChecked { lhs, rhs, .. }
        | NirInst::BinOp { lhs, rhs, .. }
        | NirInst::Cmp { lhs, rhs, .. }
        | NirInst::GuardLe { lhs, rhs } => {
            visit_op(lhs, &mut f);
            visit_op(rhs, &mut f);
        }
        NirInst::Fma { a, b, c, .. } => {
            visit_op(a, &mut f);
            visit_op(b, &mut f);
            visit_op(c, &mut f);
        }
        NirInst::Clamp { x, lo, hi, .. } => {
            visit_op(x, &mut f);
            visit_op(lo, &mut f);
            visit_op(hi, &mut f);
        }
        NirInst::Select {
            cond,
            on_true,
            on_false,
            ..
        } => {
            visit_op(cond, &mut f);
            visit_op(on_true, &mut f);
            visit_op(on_false, &mut f);
        }
        NirInst::SliceLoad { slice, index, .. } | NirInst::Prefetch { slice, index } => {
            f(*slice);
            visit_op(index, &mut f);
        }
        NirInst::SliceStore {
            slice,
            index,
            value,
        } => {
            f(*slice);
            visit_op(index, &mut f);
            visit_op(value, &mut f);
        }
        NirInst::GuardPow2 { op } => visit_op(op, &mut f),
        NirInst::ArenaAlloc { arena, count, .. } => {
            f(*arena);
            visit_op(count, &mut f);
        }
        NirInst::OwnAlloc { count, .. } => visit_op(count, &mut f),
        NirInst::OwnRo { owner, .. }
        | NirInst::OwnMut { owner, .. }
        | NirInst::OwnFree { owner } => f(*owner),
        NirInst::SplitMut { src, mid, .. } => {
            f(*src);
            visit_op(mid, &mut f);
        }
        NirInst::ColRo { table, .. } | NirInst::ColMut { table, .. } => f(*table),
        NirInst::ResIsOk { res, .. }
        | NirInst::ResUnwrapOk { res, .. }
        | NirInst::ResUnwrapErr { res, .. } => f(*res),
        NirInst::Call { args, .. } => {
            for a in args {
                visit_op(a, &mut f);
            }
        }
        NirInst::Q8Load { row, col, .. } => {
            visit_op(row, &mut f);
            visit_op(col, &mut f);
        }
        NirInst::CellLookup { row_index, .. } => visit_op(row_index, &mut f),
        NirInst::CellMatVec { vector, .. } => visit_op(vector, &mut f),
        NirInst::VecPack { items, .. } => {
            for it in items {
                visit_op(it, &mut f);
            }
        }
        NirInst::SeqBufPush { elem, .. } => visit_op(elem, &mut f),
        NirInst::VSplat { value, .. } => visit_op(value, &mut f),
        NirInst::VLoad { slice, index, .. } => {
            f(*slice);
            visit_op(index, &mut f);
        }
        NirInst::VStore {
            slice,
            index,
            value,
        } => {
            f(*slice);
            visit_op(index, &mut f);
            visit_op(value, &mut f);
        }
        NirInst::VBinOp { lhs, rhs, .. }
        | NirInst::VCmp { lhs, rhs, .. }
        | NirInst::VShuffle { lhs, rhs, .. } => {
            visit_op(lhs, &mut f);
            visit_op(rhs, &mut f);
        }
        NirInst::VFma { a, b, c, .. } => {
            visit_op(a, &mut f);
            visit_op(b, &mut f);
            visit_op(c, &mut f);
        }
        NirInst::VSelect {
            mask,
            on_true,
            on_false,
            ..
        } => {
            visit_op(mask, &mut f);
            visit_op(on_true, &mut f);
            visit_op(on_false, &mut f);
        }
        NirInst::VReduce { vec, .. } | NirInst::VExtract { vec, .. } => visit_op(vec, &mut f),
    }
}

/// Applies transitive SSA value substitutions across every instruction & terminator in `func`.
pub(crate) fn apply_global_subst(func: &mut NirFunction, subst: &HashMap<ValueId, NirOperand>) {
    let sub_op = |op: &mut NirOperand| {
        *op = resolve_subst(*op, subst);
    };
    let sub_val = |v: &mut ValueId| {
        *v = resolve_val_subst(*v, subst);
    };

    for block in &mut func.blocks {
        for inst in &mut block.insts {
            match inst {
                NirInst::Copy { src, .. }
                | NirInst::UnaryOp { src, .. }
                | NirInst::Cast { src, .. } => sub_op(src),
                NirInst::SlotLoad { .. }
                | NirInst::Requires(_)
                | NirInst::Ensures(_)
                | NirInst::SeqBufNew { .. }
                | NirInst::SeqBufFinish { .. } => {}
                NirInst::SlotStore { value, .. } | NirInst::ResOk { value, .. } => sub_op(value),
                NirInst::ResErr { error, .. } => sub_op(error),
                NirInst::Len { src, .. } | NirInst::OwnMove { src, .. } => sub_val(src),
                NirInst::MulChecked { lhs, rhs, .. }
                | NirInst::BinOp { lhs, rhs, .. }
                | NirInst::Cmp { lhs, rhs, .. }
                | NirInst::GuardLe { lhs, rhs } => {
                    sub_op(lhs);
                    sub_op(rhs);
                }
                NirInst::Fma { a, b, c, .. } => {
                    sub_op(a);
                    sub_op(b);
                    sub_op(c);
                }
                NirInst::Clamp { x, lo, hi, .. } => {
                    sub_op(x);
                    sub_op(lo);
                    sub_op(hi);
                }
                NirInst::Select {
                    cond,
                    on_true,
                    on_false,
                    ..
                } => {
                    sub_op(cond);
                    sub_op(on_true);
                    sub_op(on_false);
                }
                NirInst::SliceLoad { slice, index, .. } | NirInst::Prefetch { slice, index } => {
                    sub_val(slice);
                    sub_op(index);
                }
                NirInst::SliceStore {
                    slice,
                    index,
                    value,
                } => {
                    sub_val(slice);
                    sub_op(index);
                    sub_op(value);
                }
                NirInst::GuardPow2 { op } => sub_op(op),
                NirInst::ArenaAlloc { arena, count, .. } => {
                    sub_val(arena);
                    sub_op(count);
                }
                NirInst::OwnAlloc { count, .. } => sub_op(count),
                NirInst::OwnRo { owner, .. }
                | NirInst::OwnMut { owner, .. }
                | NirInst::OwnFree { owner } => sub_val(owner),
                NirInst::SplitMut { src, mid, .. } => {
                    sub_val(src);
                    sub_op(mid);
                }
                NirInst::ColRo { table, .. } | NirInst::ColMut { table, .. } => sub_val(table),
                NirInst::ResIsOk { res, .. }
                | NirInst::ResUnwrapOk { res, .. }
                | NirInst::ResUnwrapErr { res, .. } => sub_val(res),
                NirInst::Call { args, .. } => {
                    for a in args {
                        sub_op(a);
                    }
                }
                NirInst::Q8Load { row, col, .. } => {
                    sub_op(row);
                    sub_op(col);
                }
                NirInst::CellLookup { row_index, .. } => sub_op(row_index),
                NirInst::CellMatVec { vector, .. } => sub_op(vector),
                NirInst::VecPack { items, .. } => {
                    for it in items {
                        sub_op(it);
                    }
                }
                NirInst::SeqBufPush { elem, .. } => sub_op(elem),
                NirInst::VSplat { value, .. } => sub_op(value),
                NirInst::VLoad { slice, index, .. } => {
                    sub_val(slice);
                    sub_op(index);
                }
                NirInst::VStore {
                    slice,
                    index,
                    value,
                } => {
                    sub_val(slice);
                    sub_op(index);
                    sub_op(value);
                }
                NirInst::VBinOp { lhs, rhs, .. }
                | NirInst::VCmp { lhs, rhs, .. }
                | NirInst::VShuffle { lhs, rhs, .. } => {
                    sub_op(lhs);
                    sub_op(rhs);
                }
                NirInst::VFma { a, b, c, .. } => {
                    sub_op(a);
                    sub_op(b);
                    sub_op(c);
                }
                NirInst::VSelect {
                    mask,
                    on_true,
                    on_false,
                    ..
                } => {
                    sub_op(mask);
                    sub_op(on_true);
                    sub_op(on_false);
                }
                NirInst::VReduce { vec, .. } | NirInst::VExtract { vec, .. } => sub_op(vec),
            }
        }
        match &mut block.terminator {
            NirTerminator::CondBranch { cond, .. } => sub_op(cond),
            NirTerminator::Return(Some(op)) => sub_op(op),
            NirTerminator::Jump(_) | NirTerminator::Return(None) | NirTerminator::Unreachable => {}
        }
    }
}
