//! AST and Type System for Noesis `!N2` — The General-Purpose Post-Human Systems Dialect.
//!
//! Design invariants:
//! 1. **100% Model-Agnostic Zero-Shot Primitives**: Every type and opcode uses standard
//!    single-token systems vocabulary (`i32`, `u64`, `f32`, `usize`, `ro<T>`, `mut<T>`,
//!    `add`, `mul`, `fma`, `ld`, `st`, `sel`, `for_range`, `reduce_add`) present in
//!    every LLM's pretraining distribution.
//! 2. **Zero Syntactic Sugar / Zero Implicit Rules**: Explicit typed SSA registers (`%0`, `%1`...),
//!    explicit type casts, zero lifetime elision puzzles, zero operator precedence tables.
//! 3. **Proof-Carrying Memory Safety**: Every slice load (`ld`) and store (`st`) must be
//!    discharged at compile time by the Symbolic Bounds Prover (`prover.rs`), emitting
//!    zero runtime bounds checks without an `unsafe` keyword.

use crate::ir::ReflexCell;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarType {
    I8,
    I16,
    I32,
    I64,
    I128,
    U8,
    U16,
    U32,
    U64,
    U128,
    Usize,
    F16,
    BF16,
    F32,
    F64,
    Bool,
}

impl ScalarType {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "i8" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "i64" => Some(Self::I64),
            "i128" => Some(Self::I128),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" => Some(Self::U32),
            "u64" => Some(Self::U64),
            "u128" => Some(Self::U128),
            "usize" => Some(Self::Usize),
            "f16" => Some(Self::F16),
            "bf16" => Some(Self::BF16),
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            "bool" => Some(Self::Bool),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::I128 => "i128",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::U128 => "u128",
            Self::Usize => "usize",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
        }
    }

    pub fn c_type(self) -> &'static str {
        match self {
            Self::I8 => "int8_t",
            Self::I16 => "int16_t",
            Self::I32 => "int32_t",
            Self::I64 => "int64_t",
            Self::I128 => "__int128",
            Self::U8 => "uint8_t",
            Self::U16 => "uint16_t",
            Self::U32 => "uint32_t",
            Self::U64 => "uint64_t",
            Self::U128 => "unsigned __int128",
            Self::Usize => "size_t",
            Self::F16 => "uint16_t",
            Self::BF16 => "uint16_t",
            Self::F32 => "float",
            Self::F64 => "double",
            Self::Bool => "bool",
        }
    }

    pub fn rust_type(self) -> &'static str {
        match self {
            Self::F16 | Self::BF16 => "u16",
            _ => self.name(),
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    pub fn is_soft_float(self) -> bool {
        matches!(self, Self::F16 | Self::BF16)
    }

    pub fn is_integer(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::I128
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::U128
                | Self::Usize
        )
    }

    pub fn is_unsigned(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::U128 | Self::Usize
        )
    }

    pub fn is_signed_int(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128
        )
    }

    pub fn is_numeric(self) -> bool {
        self.is_float() || self.is_integer()
    }

    pub fn is_simd_lane_type(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::F32
                | Self::F64
        )
    }

    /// Returns the signed integer element type matching Clang's vector comparison mask
    /// semantics for SIMD vectors with element type `self`.
    pub fn simd_mask_elem(self) -> Option<Self> {
        match self {
            Self::I8 | Self::U8 => Some(Self::I8),
            Self::I16 | Self::U16 => Some(Self::I16),
            Self::I32 | Self::U32 | Self::F32 => Some(Self::I32),
            Self::I64 | Self::U64 | Self::F64 => Some(Self::I64),
            _ => None,
        }
    }

    /// Returns the fixed byte width of `self`, or `None` for target-dependent `usize`.
    pub fn byte_size(self) -> Option<u16> {
        match self {
            Self::I8 | Self::U8 | Self::Bool => Some(1),
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => Some(2),
            Self::I32 | Self::U32 | Self::F32 => Some(4),
            Self::I64 | Self::U64 | Self::F64 => Some(8),
            Self::I128 | Self::U128 => Some(16),
            Self::Usize => None,
        }
    }

    pub fn zero_c_literal(self) -> &'static str {
        match self {
            Self::F16 | Self::BF16 => "((uint16_t)0U)",
            Self::I128 => "((__int128)0)",
            Self::U128 => "((unsigned __int128)0)",
            Self::F32 => "0.0f",
            Self::F64 => "0.0",
            Self::Bool => "false",
            _ => "0",
        }
    }

    pub fn zero_rust_literal(self) -> &'static str {
        match self {
            Self::F16 | Self::BF16 => "0_u16",
            Self::F32 => "0.0_f32",
            Self::F64 => "0.0_f64",
            Self::Bool => "false",
            _ => "0",
        }
    }
}

/// Validates an explicit cache-line / SIMD alignment specifier (`align(16|32|64)`).
pub fn is_valid_align(n: u16) -> bool {
    matches!(n, 16 | 32 | 64)
}

/// Validates an explicit portable SIMD lane count (`2, 4, 8, 16, 32, 64`).
pub fn is_valid_simd_lanes(lanes: u16) -> bool {
    matches!(lanes, 2 | 4 | 8 | 16 | 32 | 64)
}

/// Validates a portable SIMD vector specification `vec<elem, lanes>`.
pub fn is_valid_simd_spec(elem: ScalarType, lanes: u16) -> bool {
    elem.is_simd_lane_type() && is_valid_simd_lanes(lanes)
}

/// Converts IEEE-754 `f32` to exact round-to-nearest-even `f16` (binary16) bit pattern.
pub fn f32_to_f16_bits(f: f32) -> u16 {
    let u = f.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = (u >> 23) & 0xFF;
    let frac = u & 0x007F_FFFF;
    if exp == 0xFF {
        if frac != 0 {
            return sign | 0x7E00 | ((frac >> 13) as u16);
        }
        return sign | 0x7C00;
    }
    let unbiased = (exp as i32) - 127;
    let mut h_exp = unbiased + 15;
    if h_exp >= 31 {
        return sign | 0x7C00;
    }
    if h_exp <= 0 {
        if h_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - h_exp) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let mut res = mant >> shift;
        if rem > half_lsb || (rem == half_lsb && (res & 1) != 0) {
            res += 1;
        }
        return sign | (res as u16);
    }
    let round_bits = frac & 0x1FFF;
    let mut h_mant = frac >> 13;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((h_exp as u16) << 10) | (h_mant as u16)
}

/// Converts an IEEE-754 `f16` (binary16) bit pattern to exact `f32`.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mut frac = u32::from(h & 0x03FF);
    let u = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127i32 - 15 + 1;
            while (frac & 0x0400) == 0 {
                frac <<= 1;
                e -= 1;
            }
            frac &= 0x03FF;
            sign | ((e as u32) << 23) | (frac << 13)
        }
    } else if exp == 31 {
        let mut bits = sign | 0x7F80_0000 | (frac << 13);
        if frac != 0 {
            bits |= 0x0040_0000;
        }
        bits
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(u)
}

/// Converts IEEE-754 `f32` to exact round-to-nearest-even `bf16` (bfloat16) bit pattern.
pub fn f32_to_bf16_bits(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7F80_0000) == 0x7F80_0000 && (u & 0x007F_FFFF) != 0 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (u.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts a `bf16` (bfloat16) bit pattern to exact `f32`.
pub fn bf16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Validates an `!N2` identifier (schema name, field name, or function name).
pub fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Single column field in a top-level `schema` declaration (`<name>:<ScalarType>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaField {
    pub name: String,
    pub ty: ScalarType,
}

/// Top-level columnar data layout schema (`schema [align(N)] Name ... end`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaDef {
    pub name: String,
    pub align: Option<u16>,
    pub fields: Vec<SchemaField>,
}

impl SchemaDef {
    pub fn field(&self, name: &str) -> Option<&SchemaField> {
        self.fields.iter().find(|f| f.name == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SysType {
    Scalar(ScalarType),
    /// Explicit portable fixed-width SIMD vector (`vec<T, Lanes>`), `Lanes in {2, 4, 8, 16, 32, 64}`.
    Vec(ScalarType, u16),
    /// Immutable linear slice capability (`*const T, len`), guaranteed `noalias` against `MutSlice`.
    RoSlice(ScalarType),
    /// Exclusive mutable linear slice capability (`*mut T, len`), guaranteed `restrict` (`noalias`).
    MutSlice(ScalarType),
    /// Immutable native columnar SoA table capability (`soa_ro<SchemaName>`).
    SoaRo(String),
    /// Exclusive mutable native columnar SoA table capability (`soa_mut<SchemaName>`).
    SoaMut(String),
    /// Zero-unwind algebraic Result value (`res<T, E>`), returned by value in registers.
    Res(ScalarType, ScalarType),
    /// Linear bump-allocation memory region (`*mut u8, len` + function-local offset cursor).
    Arena,
    /// Linear move-only heap-allocated buffer capability (`own<T>`): exact-once consumption.
    Own(ScalarType),
    /// Void return type for side-effecting buffer kernels.
    Void,
}

impl SysType {
    pub fn parse(s: &str) -> Option<Self> {
        if s == "void" {
            return Some(Self::Void);
        }
        if s == "arena" {
            return Some(Self::Arena);
        }
        if let Some(inner) = s.strip_prefix("vec<").and_then(|x| x.strip_suffix('>')) {
            let (ty_s, lanes_s) = inner.split_once(',')?;
            let elem = ScalarType::parse(ty_s.trim())?;
            let lanes: u16 = lanes_s.trim().parse().ok()?;
            if is_valid_simd_spec(elem, lanes) {
                return Some(Self::Vec(elem, lanes));
            }
            return None;
        }
        if let Some(inner) = s.strip_prefix("ro<").and_then(|x| x.strip_suffix('>')) {
            return ScalarType::parse(inner).map(Self::RoSlice);
        }
        if let Some(inner) = s.strip_prefix("mut<").and_then(|x| x.strip_suffix('>')) {
            return ScalarType::parse(inner).map(Self::MutSlice);
        }
        if let Some(inner) = s.strip_prefix("own<").and_then(|x| x.strip_suffix('>')) {
            return ScalarType::parse(inner).map(Self::Own);
        }
        if let Some(inner) = s.strip_prefix("soa_ro<").and_then(|x| x.strip_suffix('>')) {
            let name = inner.trim();
            if is_valid_ident(name) {
                return Some(Self::SoaRo(name.to_string()));
            }
            return None;
        }
        if let Some(inner) = s.strip_prefix("soa_mut<").and_then(|x| x.strip_suffix('>')) {
            let name = inner.trim();
            if is_valid_ident(name) {
                return Some(Self::SoaMut(name.to_string()));
            }
            return None;
        }
        if let Some(inner) = s.strip_prefix("res<").and_then(|x| x.strip_suffix('>')) {
            let (ok_s, err_s) = inner.split_once(',')?;
            let ok_ty = ScalarType::parse(ok_s.trim())?;
            let err_ty = ScalarType::parse(err_s.trim())?;
            return Some(Self::Res(ok_ty, err_ty));
        }
        ScalarType::parse(s).map(Self::Scalar)
    }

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
        }
    }

    pub fn vec_spec(&self) -> Option<(ScalarType, u16)> {
        match self {
            Self::Vec(elem, lanes) => Some((*elem, *lanes)),
            _ => None,
        }
    }

    pub fn slice_elem(&self) -> Option<ScalarType> {
        match self {
            Self::RoSlice(t) | Self::MutSlice(t) => Some(*t),
            _ => None,
        }
    }

    pub fn own_elem(&self) -> Option<ScalarType> {
        match self {
            Self::Own(t) => Some(*t),
            _ => None,
        }
    }

    pub fn is_value_type(&self) -> bool {
        matches!(self, Self::Scalar(_) | Self::Res(_, _) | Self::Vec(_, _))
    }

    pub fn has_len(&self) -> bool {
        matches!(
            self,
            Self::RoSlice(_) | Self::MutSlice(_) | Self::Own(_) | Self::SoaRo(_) | Self::SoaMut(_)
        )
    }
}

/// Operand in an `!N2` SSA instruction: either an SSA register `%k` or an immediate literal.
#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    Reg(u32),
    IntLit(i128),
    /// Unsigned integer literal exceeding `i128::MAX` (for full-range `u128` constants).
    UIntLit(u128),
    FloatLit(f64),
    BoolLit(bool),
}

impl Operand {
    pub fn as_reg(&self) -> Option<u32> {
        match self {
            Self::Reg(r) => Some(*r),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinAluOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Atan2,
    /// Bitwise rotate-left (zero-UB for all shift amounts).
    Rotl,
    /// Bitwise rotate-right (zero-UB for all shift amounts).
    Rotr,
    /// Saturating integer addition (zero-UB across signed and unsigned widths).
    AddSat,
    /// Saturating integer subtraction (zero-UB across signed and unsigned widths).
    SubSat,
    /// High half of widening integer multiplication `((2W)a * (2W)b) >> W`.
    MulHi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryAluOp {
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
    /// Count leading zero bits (zero-UB: `clz(0) == bit_width`).
    Clz,
    /// Count trailing zero bits (zero-UB: `ctz(0) == bit_width`).
    Ctz,
    /// Byte-order swap (`bswap`).
    Bswap,
    /// Bit-order reversal (`bitrev`).
    Bitrev,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceKind {
    Add,
    Max,
    Min,
    Xor,
}

/// Elementwise binary SIMD vector operation over `vec<T, Lanes>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    And,
    Or,
    Xor,
}

impl SimdBinOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "v_add",
            Self::Sub => "v_sub",
            Self::Mul => "v_mul",
            Self::Div => "v_div",
            Self::Min => "v_min",
            Self::Max => "v_max",
            Self::And => "v_and",
            Self::Or => "v_or",
            Self::Xor => "v_xor",
        }
    }
}

/// Elementwise SIMD comparison producing a same-width signed integer mask vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdCmpOp {
    Lt,
    Le,
    Eq,
    Gt,
}

impl SimdCmpOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Lt => "v_cmp_lt",
            Self::Le => "v_cmp_le",
            Self::Eq => "v_cmp_eq",
            Self::Gt => "v_cmp_gt",
        }
    }
}

/// Horizontal SIMD vector reduction returning scalar element type `T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdReduceOp {
    Add,
    Max,
    Min,
}

impl SimdReduceOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "v_hadd",
            Self::Max => "v_hmax",
            Self::Min => "v_hmin",
        }
    }
}

/// Right-hand side of a pure SSA value binding (`%dst:ty = <Rhs>`).
#[derive(Debug, Clone, PartialEq)]
pub enum Rhs {
    /// Constant/register copy `const <op>`
    Const(Operand),
    /// Slice or SoA table length `len %slice_or_tbl` -> `usize`
    Len(u32),
    /// Overflow-checked `usize` product `mul_checked %a %b` (returns 0 or guards against overflow,
    /// establishing 2D affine proof `rows * cols <= cap`!).
    MulChecked(Operand, Operand),
    /// Binary arithmetic / bitwise op
    BinOp(BinAluOp, Operand, Operand),
    /// Fused multiply-add `fma a b c` (`a * b + c`)
    Fma(Operand, Operand, Operand),
    /// Clamp `clamp x lo hi`
    Clamp(Operand, Operand, Operand),
    /// Unary arithmetic / math intrinsic
    UnaryOp(UnaryAluOp, Operand),
    /// Comparison `eq/ne/lt/le/gt/ge a b` -> `bool`
    Cmp(CmpOp, Operand, Operand),
    /// Branchless select `sel %cond_bool a b`
    Select(Operand, Operand, Operand),
    /// Explicit numeric/bool cast `cast <ScalarType> <op>`
    Cast(ScalarType, Operand),
    /// Proven-in-bounds slice load `ld %slice <idx_op>`
    Load { slice_reg: u32, index: Operand },
    /// Proven-in-bounds inline `@Q8` Reflex Cell dequantized load `q8_ld ~<id> <row> <col>` -> `f32`
    Q8Load {
        cell_id: u16,
        row: Operand,
        col: Operand,
    },
    /// Broadcast scalar into SIMD vector: `%v:vec<T, L> = v_splat T L <scalar_op>`
    VSplat {
        elem_ty: ScalarType,
        lanes: u16,
        value: Operand,
    },
    /// Proven-in-bounds SIMD vector load: `%v:vec<T, L> = v_load %slice <idx_op>`
    VLoad { slice_reg: u32, index: Operand },
    /// Elementwise binary SIMD vector ALU op (`v_add`..`v_xor`)
    VBinOp(SimdBinOp, Operand, Operand),
    /// Elementwise SIMD fused multiply-add: `v_fma %a %b %c` (`a * b + c`)
    VFma(Operand, Operand, Operand),
    /// Elementwise SIMD comparison: `v_cmp_{lt,le,eq,gt} %a %b` -> mask vector
    VCmp(SimdCmpOp, Operand, Operand),
    /// Lane-wise masked SIMD select: `v_select %mask %a %b`
    VSelect(Operand, Operand, Operand),
    /// Horizontal SIMD reduction (`v_hadd`, `v_hmax`, `v_hmin`) -> scalar `T`
    VReduce(SimdReduceOp, Operand),
    /// Compile-time-checked SIMD lane extraction: `v_extract %v <lane_u16>` -> scalar `T`
    VExtract { vec: Operand, lane: u16 },
    /// Compile-time-checked two-vector shuffle: `v_shuffle %a %b <i0,i1,...>` -> `vec<T, L>`
    VShuffle {
        lhs: Operand,
        rhs: Operand,
        indices: Vec<u16>,
    },
    /// Construct successful `res<T, E>` value: `%r:res<T, E> = ok <val_op>`
    Ok(Operand),
    /// Construct error `res<T, E>` value: `%r:res<T, E> = err <err_op>`
    Err(Operand),
    /// Test whether a `res<T, E>` register holds `ok`: `%b:bool = is_ok %r`
    IsOk(u32),
    /// Extract the `ok` payload from a `res<T, E>` register: `%v:T = unwrap_ok %r`
    UnwrapOk(u32),
    /// Extract the `err` payload from a `res<T, E>` register: `%e:E = unwrap_err %r`
    UnwrapErr(u32),
    /// Internal function call `call <fn_name> <args...>`
    Call { callee: String, args: Vec<Operand> },
    /// Associative SIMD data-parallel reduction:
    /// `%dst:T = reduce_add T <init> <trip_count> %idx_reg ... yield <val>`
    Reduce {
        kind: ReduceKind,
        acc_type: ScalarType,
        init: Operand,
        count: Operand,
        idx_reg: u32,
        body: Vec<Stmt>,
        yield_op: Operand,
    },
}

/// Comparison operator used in `requires` / `ensures` function contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractCmp {
    Le,
    Lt,
    Ge,
    Gt,
    Eq,
}

impl ContractCmp {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Le => "<=",
            Self::Lt => "<",
            Self::Ge => ">=",
            Self::Gt => ">",
            Self::Eq => "==",
        }
    }
}

/// Term appearing in a `requires` or `ensures` contract clause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractExpr {
    /// Formal parameter register `%r` (must be `:usize`)
    Param(u32),
    /// Non-negative integer literal constant
    IntLit(u64),
    /// Length of a slice, SoA table, or `own<T>` parameter: `len(%r)`
    Len(u32),
    /// Return value of the function (`ret`, valid only in `ensures`)
    RetVal,
    /// Length of an `own<T>` return value (`len(ret)`, valid only in `ensures`)
    RetLen,
}

impl std::fmt::Display for ContractExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Param(r) => write!(f, "%{r}"),
            Self::IntLit(v) => write!(f, "{v}"),
            Self::Len(r) => write!(f, "len(%{r})"),
            Self::RetVal => write!(f, "ret"),
            Self::RetLen => write!(f, "len(ret)"),
        }
    }
}

/// Single function precondition (`requires`) or postcondition (`ensures`) predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractClause {
    Cmp {
        op: ContractCmp,
        lhs: ContractExpr,
        rhs: ContractExpr,
    },
    Pow2(ContractExpr),
}

impl std::fmt::Display for ContractClause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cmp { op, lhs, rhs } => write!(f, "{} {} {}", lhs, op.symbol(), rhs),
            Self::Pow2(e) => write!(f, "pow2({e})"),
        }
    }
}

/// Statement in an `!N2` function or loop block.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// Function header precondition contract:
    /// `requires <=|<|>=|>|== <expr> <expr>` or `requires pow2 <expr>`
    Requires(ContractClause),
    /// Function header postcondition contract:
    /// `ensures <=|<|>=|>|== ret|len(ret) <expr>`
    Ensures(ContractClause),
    /// Entry/control guard `guard <= <lhs> <rhs>`: emits a single branch outside hot loops
    /// returning safe zero/void if violated, and grants the Symbolic Bounds Prover `lhs <= rhs`!
    GuardLe { lhs: Operand, rhs: Operand },
    /// Entry/control guard `guard_pow2 <usize_op>`: verifies `x >= 1 && (x & (x - 1)) == 0`,
    /// returning safe zero/void if violated, and grants the prover `pow2(x)` and `1 <= x`.
    GuardPow2 { op: Operand },
    /// Linear bump allocation from an `arena` capability region:
    /// `arena_alloc [align(N)] %dst:mut<T> %arena <count_op>`
    ArenaAlloc {
        dst_reg: u32,
        elem_ty: ScalarType,
        arena_reg: u32,
        count: Operand,
        align: Option<u16>,
    },
    /// Linear heap allocation of a zeroed move-only buffer:
    /// `own_alloc [align(N)] %dst:own<T> <count_op>`
    OwnAlloc {
        dst_reg: u32,
        elem_ty: ScalarType,
        count: Operand,
        align: Option<u16>,
    },
    /// Non-aliasing read-only slice borrow of a live `own<T>`:
    /// `own_ro %slice:ro<T> %owner`
    OwnRo {
        dst_reg: u32,
        elem_ty: ScalarType,
        owner_reg: u32,
    },
    /// Non-aliasing exclusive mutable slice borrow of a live `own<T>`:
    /// `own_mut %slice:mut<T> %owner`
    OwnMut {
        dst_reg: u32,
        elem_ty: ScalarType,
        owner_reg: u32,
    },
    /// Linear ownership transfer from `%src` to `%dst` (`%src` becomes consumed):
    /// `own_move %dst:own<T> %src`
    OwnMove {
        dst_reg: u32,
        elem_ty: ScalarType,
        src_reg: u32,
    },
    /// Linear deallocation consuming `%owner`:
    /// `own_free %owner`
    OwnFree { owner_reg: u32 },
    /// Disjoint linear mutable slice partitioning:
    /// `split_mut %src <mid_op> -> %left %right`
    /// Consumes `%src` (`mut<T>`) and yields two disjoint `mut<T>` slices.
    SplitMut {
        src_reg: u32,
        mid: Operand,
        left_reg: u32,
        right_reg: u32,
    },
    /// Zero-cost immutable column projection from `soa_ro<S>` or `soa_mut<S>`:
    /// `col_ro %dst:ro<T> %tbl <field_name>`
    ColRo {
        dst_reg: u32,
        elem_ty: ScalarType,
        table_reg: u32,
        field: String,
    },
    /// Zero-cost exclusive mutable column projection from `soa_mut<S>`:
    /// `col_mut %dst:mut<T> %tbl <field_name>`
    ColMut {
        dst_reg: u32,
        elem_ty: ScalarType,
        table_reg: u32,
        field: String,
    },
    /// Zero-unwind error propagation (Rust `?` operator):
    /// `try_ret %dst:T %r`
    /// Inside a function returning `res<_, E>`, immediately returns `err(r.err)` if `!r.is_ok`,
    /// otherwise binds `%dst:T = r.ok`.
    TryRet {
        dst_reg: u32,
        dst_ty: ScalarType,
        res_reg: u32,
    },
    /// Side-effecting call to a `void`-returning internal function: `call <fn_name> [args...]`
    CallVoid { callee: String, args: Vec<Operand> },
    /// SSA immutable value binding `%reg:ValueType = <Rhs>` (`Scalar`, `Vec`, `Res`, or `Own` from `call`)
    Let { reg: u32, ty: SysType, rhs: Rhs },
    /// Explicit mutable stack binding `var %reg:ValueType = <init_op>` (Rust `let mut` equivalent;
    /// zero heap allocation, promoted to SSA phi registers by LLVM mem2reg).
    Var {
        reg: u32,
        ty: SysType,
        init: Operand,
    },
    /// Mutate an explicit `var` stack slot `set %reg = <val_op>`
    Set { reg: u32, value: Operand },
    /// Proven-in-bounds mutable slice store `st %mut_slice <idx_op> <val_op>`
    Store {
        slice_reg: u32,
        index: Operand,
        value: Operand,
    },
    /// Proven-in-bounds SIMD vector store `v_store %mut_slice <idx_op> %vec`
    VStore {
        slice_reg: u32,
        index: Operand,
        value: Operand,
    },
    /// Safe architectural non-faulting cache prefetch hint `prefetch %slice <idx_op>`
    Prefetch { slice_reg: u32, index: Operand },
    /// Statically bounded counted loop `for_range %idx_reg <start> <end> ... end`
    ForRange {
        idx_reg: u32,
        start: Operand,
        end: Operand,
        /// Whether iterations are independent (`par_for` vs `for_range`) for SIMD vectorization
        parallel: bool,
        body: Vec<Stmt>,
    },
    /// General imperative loop `while_lt <lhs_op> <rhs_op> ... end` (executes while `lhs < rhs`)
    WhileLt {
        lhs: Operand,
        rhs: Operand,
        body: Vec<Stmt>,
    },
    /// Structured conditional `if_cond %bool_op ... [else_br ...] end`
    If {
        cond: Operand,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    /// Structured loop exit `break_loop` (valid inside `for_range` and `while_lt`, forbidden in `reduce_*`).
    Break,
    /// Structured loop continuation `continue_loop` (valid inside `for_range` and `while_lt`, forbidden in `reduce_*`).
    Continue,
    /// Function return `ret [<op>]`
    Return(Option<Operand>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub reg: u32,
    pub ty: SysType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_type: SysType,
    pub body: Vec<Stmt>,
}

impl Function {
    /// Returns all leading `requires` contract clauses declared in this function header.
    pub fn requires_clauses(&self) -> Vec<&ContractClause> {
        self.body
            .iter()
            .take_while(|s| matches!(s, Stmt::Requires(_) | Stmt::Ensures(_)))
            .filter_map(|s| match s {
                Stmt::Requires(c) => Some(c),
                _ => None,
            })
            .collect()
    }

    /// Returns all leading `ensures` contract clauses declared in this function header.
    pub fn ensures_clauses(&self) -> Vec<&ContractClause> {
        self.body
            .iter()
            .take_while(|s| matches!(s, Stmt::Requires(_) | Stmt::Ensures(_)))
            .filter_map(|s| match s {
                Stmt::Ensures(c) => Some(c),
                _ => None,
            })
            .collect()
    }

    /// Returns the executable body slice after leading header contract clauses.
    pub fn executable_body(&self) -> &[Stmt] {
        let start = self
            .body
            .iter()
            .take_while(|s| matches!(s, Stmt::Requires(_) | Stmt::Ensures(_)))
            .count();
        &self.body[start..]
    }
}

/// External C-ABI function declaration (`extern fn <name> [<T0> <T1> ...] -> <RetTy>`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExternFnDecl {
    pub name: String,
    pub params: Vec<SysType>,
    pub ret_ty: Option<ScalarType>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SysModule {
    pub schemas: Vec<SchemaDef>,
    pub cells: Vec<ReflexCell>,
    pub extern_fns: Vec<ExternFnDecl>,
    pub functions: Vec<Function>,
}
