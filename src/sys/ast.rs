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
    U8,
    U16,
    U32,
    U64,
    Usize,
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
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" => Some(Self::U32),
            "u64" => Some(Self::U64),
            "usize" => Some(Self::Usize),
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
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Usize => "usize",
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
            Self::U8 => "uint8_t",
            Self::U16 => "uint16_t",
            Self::U32 => "uint32_t",
            Self::U64 => "uint64_t",
            Self::Usize => "size_t",
            Self::F32 => "float",
            Self::F64 => "double",
            Self::Bool => "bool",
        }
    }

    pub fn rust_type(self) -> &'static str {
        self.name()
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    pub fn is_integer(self) -> bool {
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
                | Self::Usize
        )
    }

    pub fn is_numeric(self) -> bool {
        self.is_float() || self.is_integer()
    }

    pub fn zero_c_literal(self) -> &'static str {
        match self {
            Self::F32 => "0.0f",
            Self::F64 => "0.0",
            Self::Bool => "false",
            _ => "0",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SysType {
    Scalar(ScalarType),
    /// Immutable linear slice capability (`*const T, len`), guaranteed `noalias` against `MutSlice`.
    RoSlice(ScalarType),
    /// Exclusive mutable linear slice capability (`*mut T, len`), guaranteed `restrict` (`noalias`).
    MutSlice(ScalarType),
    /// Linear bump-allocation memory region (`*mut u8, len` + function-local offset cursor).
    Arena,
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
        if let Some(inner) = s.strip_prefix("ro<").and_then(|x| x.strip_suffix('>')) {
            return ScalarType::parse(inner).map(Self::RoSlice);
        }
        if let Some(inner) = s.strip_prefix("mut<").and_then(|x| x.strip_suffix('>')) {
            return ScalarType::parse(inner).map(Self::MutSlice);
        }
        ScalarType::parse(s).map(Self::Scalar)
    }

    pub fn display_name(self) -> String {
        match self {
            Self::Scalar(s) => s.name().to_string(),
            Self::RoSlice(s) => format!("ro<{}>", s.name()),
            Self::MutSlice(s) => format!("mut<{}>", s.name()),
            Self::Arena => "arena".to_string(),
            Self::Void => "void".to_string(),
        }
    }

    pub fn slice_elem(self) -> Option<ScalarType> {
        match self {
            Self::RoSlice(t) | Self::MutSlice(t) => Some(t),
            _ => None,
        }
    }
}

/// Operand in an `!N2` SSA instruction: either an SSA register `%k` or an immediate literal.
#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    Reg(u32),
    IntLit(i128),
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

/// Right-hand side of a pure SSA value binding (`%dst:ty = <Rhs>`).
#[derive(Debug, Clone, PartialEq)]
pub enum Rhs {
    /// Constant/register copy `const <op>`
    Const(Operand),
    /// Slice length `len %slice` -> `usize`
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

/// Statement in an `!N2` function or loop block.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// Entry/control guard `guard <= <lhs> <rhs>`: emits a single branch outside hot loops
    /// returning safe zero/void if violated, and grants the Symbolic Bounds Prover `lhs <= rhs`!
    GuardLe { lhs: Operand, rhs: Operand },
    /// Entry/control guard `guard_pow2 <usize_op>`: verifies `x >= 1 && (x & (x - 1)) == 0`,
    /// returning safe zero/void if violated, and grants the prover `pow2(x)` and `1 <= x`.
    GuardPow2 { op: Operand },
    /// Linear bump allocation from an `arena` capability region:
    /// `arena_alloc %dst:mut<T> %arena <count_op>`
    ArenaAlloc {
        dst_reg: u32,
        elem_ty: ScalarType,
        arena_reg: u32,
        count: Operand,
    },
    /// Disjoint linear mutable slice partitioning:
    /// `split_mut %src <mid_op> -> %left %right`
    /// Consumes `%src` (`mut<T>`) and yields two disjoint `mut<T>` slices.
    SplitMut {
        src_reg: u32,
        mid: Operand,
        left_reg: u32,
        right_reg: u32,
    },
    /// SSA immutable value binding `%reg:ScalarType = <Rhs>`
    Let { reg: u32, ty: ScalarType, rhs: Rhs },
    /// Explicit mutable stack binding `var %reg:ScalarType = <init_op>` (Rust `let mut` equivalent;
    /// zero heap allocation, promoted to SSA phi registers by LLVM mem2reg).
    Var {
        reg: u32,
        ty: ScalarType,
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

#[derive(Debug, Clone, PartialEq)]
pub struct SysModule {
    pub cells: Vec<ReflexCell>,
    pub functions: Vec<Function>,
}
