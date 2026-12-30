//! `!N2` Parallel & Atomic Extension Parser and Compile-Time Data-Race Freedom Verifier.
//!
//! Parses and statically verifies `!N2` modules extended with:
//! - Types: `ro<T>`, `mut<T>`, `atomic<u32>`, `atomic<u64>`, and standard `!N2` scalars.
//! - Parallel constructs: `par_for %i <start> <end> ... end`,
//!   `%acc:T = par_reduce <op> <init> <count> %i ... yield %v`,
//!   `par_join ... || ... end`, and disjoint `split_mut %src <mid> -> %left %right`.
//! - Atomic operations: `atomic_load`, `atomic_store`, `atomic_fetch_{add,sub,and,or,xor}`,
//!   `atomic_cas` with explicit `relaxed` / `acq_rel` / `seq_cst` memory orderings.
//!
//! # Compile-Time Data-Race Freedom Proof (`E3007`)
//! Every parallel region (`par_for`, `par_reduce`, `par_join`) is statically verified before
//! native code generation:
//! - **Allowed**: `ro<T>` slices, immutable scalars, `atomic<u32>`/`atomic<u64>`, thread-local
//!   `var`s declared inside the parallel region, disjoint `split_mut` halves passed to separate
//!   arms of `par_join`, and `mut<T>` writes in `par_for` whose index is a provably injective
//!   function of the parallel loop variable (with pairwise-disjoint accesses across iterations).
//! - **Rejected (`E3007`)**: writing to an unpartitioned `mut<T>` at a constant, loop-invariant,
//!   or non-injective/aliased index inside `par_for`; overlapping neighbor reads/writes to a
//!   mutated `mut<T>` in `par_for`; mutating an outer `var` across threads; capturing overlapping
//!   `mut<T>` slices in both arms of `par_join`; passing unpartitioned `mut<T>` to a `call`
//!   inside `par_for`; or mutating outer `mut<T>` inside `par_reduce`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::parallel::atomic::MemOrder;
use crate::parallel::pool::ReduceOpTag;

// ============================================================================
// AST Types
// ============================================================================

/// Scalar value types supported by `!N2` parallel/atomic kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParScalar {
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

impl ParScalar {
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

    pub fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    pub fn is_unsigned_int(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::Usize
        )
    }

    pub fn is_numeric(self) -> bool {
        self.is_float() || self.is_integer()
    }
}

/// Type of a parameter, local binding, or function return in `!N2` parallel/atomic modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParType {
    Scalar(ParScalar),
    RoSlice(ParScalar),
    MutSlice(ParScalar),
    AtomicU32,
    AtomicU64,
    Void,
}

impl ParType {
    pub fn parse(s: &str) -> Option<Self> {
        if s == "void" {
            return Some(Self::Void);
        }
        if s == "atomic<u32>" {
            return Some(Self::AtomicU32);
        }
        if s == "atomic<u64>" {
            return Some(Self::AtomicU64);
        }
        if let Some(inner) = s.strip_prefix("ro<").and_then(|x| x.strip_suffix('>')) {
            return ParScalar::parse(inner.trim()).map(Self::RoSlice);
        }
        if let Some(inner) = s.strip_prefix("mut<").and_then(|x| x.strip_suffix('>')) {
            return ParScalar::parse(inner.trim()).map(Self::MutSlice);
        }
        ParScalar::parse(s).map(Self::Scalar)
    }

    pub fn display_name(self) -> String {
        match self {
            Self::Scalar(s) => s.name().to_string(),
            Self::RoSlice(s) => format!("ro<{}>", s.name()),
            Self::MutSlice(s) => format!("mut<{}>", s.name()),
            Self::AtomicU32 => "atomic<u32>".to_string(),
            Self::AtomicU64 => "atomic<u64>".to_string(),
            Self::Void => "void".to_string(),
        }
    }

    pub fn atomic_scalar(self) -> Option<ParScalar> {
        match self {
            Self::AtomicU32 => Some(ParScalar::U32),
            Self::AtomicU64 => Some(ParScalar::U64),
            _ => None,
        }
    }
}

/// Typed register or literal operand.
#[derive(Debug, Clone, PartialEq)]
pub enum ParOperand {
    Reg(String),
    IntLit(i128),
    FloatLit(f64),
    BoolLit(bool),
}

/// Binary arithmetic/bitwise operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Min,
    Max,
}

impl ParBinOp {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "div" => Some(Self::Div),
            "rem" => Some(Self::Rem),
            "and" => Some(Self::And),
            "or" => Some(Self::Or),
            "xor" => Some(Self::Xor),
            "shl" => Some(Self::Shl),
            "shr" => Some(Self::Shr),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            _ => None,
        }
    }
}

/// Unary operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParUnaryOp {
    Neg,
    Abs,
    Sqrt,
    Not,
}

impl ParUnaryOp {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "neg" => Some(Self::Neg),
            "abs" => Some(Self::Abs),
            "sqrt" => Some(Self::Sqrt),
            "not" => Some(Self::Not),
            _ => None,
        }
    }
}

/// Comparison operators (for `eq`/`lt`/etc. and `guard`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParCmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl ParCmpOp {
    pub fn parse_word(s: &str) -> Option<Self> {
        match s {
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            _ => None,
        }
    }

    pub fn parse_symbol(s: &str) -> Option<Self> {
        match s {
            "==" => Some(Self::Eq),
            "!=" => Some(Self::Ne),
            "<" => Some(Self::Lt),
            "<=" => Some(Self::Le),
            ">" => Some(Self::Gt),
            ">=" => Some(Self::Ge),
            _ => None,
        }
    }

    pub fn c_symbol(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

/// Associative parallel reduction operator for `par_reduce`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParReduceOp {
    Add,
    Mul,
    Min,
    Max,
    And,
    Or,
    Xor,
}

impl ParReduceOp {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "add" => Some(Self::Add),
            "mul" => Some(Self::Mul),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "and" => Some(Self::And),
            "or" => Some(Self::Or),
            "xor" => Some(Self::Xor),
            _ => None,
        }
    }

    pub fn abi_tag(self) -> ReduceOpTag {
        match self {
            Self::Add => ReduceOpTag::Add,
            Self::Mul => ReduceOpTag::Mul,
            Self::Min => ReduceOpTag::Min,
            Self::Max => ReduceOpTag::Max,
            Self::And => ReduceOpTag::BitAnd,
            Self::Or => ReduceOpTag::BitOr,
            Self::Xor => ReduceOpTag::BitXor,
        }
    }
}

/// Atomic read-modify-write operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicRmwOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

impl AtomicRmwOp {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "atomic_fetch_add" => Some(Self::Add),
            "atomic_fetch_sub" => Some(Self::Sub),
            "atomic_fetch_and" => Some(Self::And),
            "atomic_fetch_or" => Some(Self::Or),
            "atomic_fetch_xor" => Some(Self::Xor),
            _ => None,
        }
    }

    pub fn c_builtin(self) -> &'static str {
        match self {
            Self::Add => "__atomic_fetch_add",
            Self::Sub => "__atomic_fetch_sub",
            Self::And => "__atomic_fetch_and",
            Self::Or => "__atomic_fetch_or",
            Self::Xor => "__atomic_fetch_xor",
        }
    }
}

/// Right-hand side of a typed SSA binding `%dst:T = <rhs>`.
#[derive(Debug, Clone, PartialEq)]
pub enum ParRhs {
    Copy(ParOperand),
    Len(String),
    Load {
        slice: String,
        index: ParOperand,
    },
    BinAlu {
        op: ParBinOp,
        a: ParOperand,
        b: ParOperand,
    },
    UnaryAlu {
        op: ParUnaryOp,
        a: ParOperand,
    },
    Cast {
        ty: ParScalar,
        a: ParOperand,
    },
    Fma {
        a: ParOperand,
        b: ParOperand,
        c: ParOperand,
    },
    Select {
        cond: ParOperand,
        then_val: ParOperand,
        else_val: ParOperand,
    },
    Cmp {
        op: ParCmpOp,
        a: ParOperand,
        b: ParOperand,
    },
    Call {
        callee: String,
        args: Vec<ParOperand>,
    },
    AtomicLoad {
        atom: String,
        order: MemOrder,
    },
    AtomicRmw {
        op: AtomicRmwOp,
        atom: String,
        val: ParOperand,
        order: MemOrder,
    },
    AtomicCas {
        atom: String,
        expected: ParOperand,
        desired: ParOperand,
        order: MemOrder,
    },
    ParReduce {
        op: ParReduceOp,
        init: ParOperand,
        start: ParOperand,
        end: ParOperand,
        idx_var: String,
        body: Vec<ParStmt>,
        yield_val: ParOperand,
    },
}

/// Statement in a `!N2` parallel/atomic function body.
#[derive(Debug, Clone, PartialEq)]
pub enum ParStmt {
    Let {
        line: usize,
        dst: String,
        ty: ParScalar,
        rhs: ParRhs,
    },
    Var {
        line: usize,
        name: String,
        ty: ParScalar,
        init: ParOperand,
    },
    Set {
        line: usize,
        name: String,
        val: ParOperand,
    },
    Store {
        line: usize,
        slice: String,
        index: ParOperand,
        val: ParOperand,
    },
    AtomicStore {
        line: usize,
        atom: String,
        val: ParOperand,
        order: MemOrder,
    },
    AtomicRmwVoid {
        line: usize,
        op: AtomicRmwOp,
        atom: String,
        val: ParOperand,
        order: MemOrder,
    },
    Guard {
        line: usize,
        op: ParCmpOp,
        a: ParOperand,
        b: ParOperand,
    },
    SplitMut {
        line: usize,
        src: String,
        mid: ParOperand,
        left: String,
        right: String,
    },
    CallVoid {
        line: usize,
        callee: String,
        args: Vec<ParOperand>,
    },
    ForRange {
        line: usize,
        idx_var: String,
        start: ParOperand,
        end: ParOperand,
        body: Vec<ParStmt>,
    },
    ParFor {
        line: usize,
        idx_var: String,
        start: ParOperand,
        end: ParOperand,
        body: Vec<ParStmt>,
    },
    WhileLt {
        line: usize,
        a: ParOperand,
        b: ParOperand,
        body: Vec<ParStmt>,
    },
    IfCond {
        line: usize,
        cond: ParOperand,
        then_body: Vec<ParStmt>,
        else_body: Vec<ParStmt>,
    },
    ParJoin {
        line: usize,
        left_body: Vec<ParStmt>,
        right_body: Vec<ParStmt>,
    },
    Ret {
        line: usize,
        val: Option<ParOperand>,
    },
}

/// Function parameter (`%name:Type`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParParam {
    pub name: String,
    pub ty: ParType,
}

/// Function definition in a `!N2` parallel/atomic module.
#[derive(Debug, Clone, PartialEq)]
pub struct ParFunction {
    pub name: String,
    pub line: usize,
    pub params: Vec<ParParam>,
    pub ret_ty: ParType,
    pub body: Vec<ParStmt>,
}

/// Parsed `!N2` parallel/atomic module.
#[derive(Debug, Clone, PartialEq)]
pub struct ParallelModule {
    pub functions: Vec<ParFunction>,
}

// ============================================================================
// Structured Diagnostics (`E3007` Data-Race Freedom & Proof Certificate)
// ============================================================================

/// Classification of compile-time data-race freedom violations (`E3007`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataRaceKind {
    /// Store to an outer `mut<T>` inside `par_for` at a non-injective / loop-invariant / aliased index.
    NonInjectiveParallelStore,
    /// Overlapping read/write or multiple conflicting stores to the same `mut<T>` inside `par_for`.
    OverlappingMutSliceAccess,
    /// Passing an unpartitioned outer `mut<T>` slice into a function call inside `par_for` or `par_reduce`.
    UnpartitionedMutSliceCapture,
    /// Splitting an outer `mut<T>` inside `par_for` or `par_reduce` (each thread would alias the same slice).
    SharedMutSplitInLoop,
    /// Writing to an outer mutable `var` across parallel threads (`par_for`, `par_reduce`, or `par_join`).
    SharedVarMutation,
    /// Capturing the same or overlapping `mut<T>` slice in both arms of `par_join`.
    SharedMutInParJoin,
    /// Mutating an outer `mut<T>` slice inside `par_reduce`.
    MutSliceWriteInParReduce,
}

/// Structured diagnostic returned by [`parse_parallel_module`] or [`verify_parallel_module`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelDiagnostic {
    pub code: &'static str,
    pub phase: &'static str,
    pub func: Option<Box<str>>,
    pub line: usize,
    pub race_kind: Option<DataRaceKind>,
    pub message: Box<str>,
    pub hint: Box<str>,
    pub fix_template: Option<Box<str>>,
}

impl ParallelDiagnostic {
    /// Diagnostic severity (`"error"`).
    pub const fn severity(&self) -> &'static str {
        "error"
    }

    /// Serializes this diagnostic as a single-line RFC 8259 JSON object (`--diag json` style).
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push('{');
        out.push_str("\"code\":\"");
        push_json_escaped(&mut out, self.code);
        out.push_str("\",\"severity\":\"");
        push_json_escaped(&mut out, self.severity());
        out.push_str("\",\"phase\":\"");
        push_json_escaped(&mut out, self.phase);
        out.push('"');
        if let Some(ref f) = self.func {
            out.push_str(",\"func\":\"");
            push_json_escaped(&mut out, f);
            out.push('"');
        }
        out.push_str(&format!(",\"line\":{}", self.line));
        if let Some(kind) = self.race_kind {
            out.push_str(&format!(",\"race_kind\":\"{kind:?}\""));
        }
        out.push_str(",\"message\":\"");
        push_json_escaped(&mut out, &self.message);
        out.push_str("\",\"hint\":\"");
        push_json_escaped(&mut out, &self.hint);
        out.push('"');
        if let Some(ref fix) = self.fix_template {
            out.push_str(",\"fix_template\":\"");
            push_json_escaped(&mut out, fix);
            out.push('"');
        }
        out.push('}');
        out
    }
}

impl fmt::Display for ParallelDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(ref func) = self.func {
            write!(
                f,
                "[{}] in `{}` (line {}): {} (hint: {})",
                self.code, func, self.line, self.message, self.hint
            )
        } else {
            write!(
                f,
                "[{}] (line {}): {} (hint: {})",
                self.code, self.line, self.message, self.hint
            )
        }
    }
}

impl std::error::Error for ParallelDiagnostic {}

/// Proof certificate produced when [`verify_parallel_module`] proves a module 100% data-race-free.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParallelProofCertificate {
    pub functions_verified: usize,
    pub par_for_verified: usize,
    pub par_reduce_verified: usize,
    pub par_join_verified: usize,
    pub atomic_ops_verified: usize,
    pub disjoint_splits_verified: usize,
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}

// ============================================================================
// Parser (`parse_parallel_module`)
// ============================================================================

fn parse_err(line: usize, msg: impl Into<String>, hint: impl Into<String>) -> ParallelDiagnostic {
    ParallelDiagnostic {
        code: "E1001",
        phase: "parallel_parser",
        func: None,
        line,
        race_kind: None,
        message: msg.into().into_boxed_str(),
        hint: hint.into().into_boxed_str(),
        fix_template: None,
    }
}

fn tokenize_line(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut angle_depth = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() && angle_depth == 0 {
                break;
            }
            if b == b'<'
                && i > start
                && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
            {
                angle_depth += 1;
            } else if b == b'>' && angle_depth > 0 {
                angle_depth -= 1;
            }
            i += 1;
        }
        out.push(&line[start..i]);
    }
    out
}

fn is_valid_ident(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn parse_reg(line: usize, tok: &str) -> Result<String, ParallelDiagnostic> {
    let Some(name) = tok.strip_prefix('%') else {
        return Err(parse_err(
            line,
            format!("expected register starting with `%`, found `{tok}`"),
            "Prefix SSA registers with `%`, e.g. `%0`, `%i`, `%out`.",
        ));
    };
    if !is_valid_ident(name) {
        return Err(parse_err(
            line,
            format!("invalid register identifier `{tok}`"),
            "Register names must be alphanumeric/underscore identifiers after `%`.",
        ));
    }
    Ok(name.to_string())
}

fn parse_typed_reg(line: usize, tok: &str) -> Result<(String, ParScalar), ParallelDiagnostic> {
    let Some((reg_part, ty_part)) = tok.split_once(':') else {
        return Err(parse_err(
            line,
            format!("expected typed register `%name:Type`, found `{tok}`"),
            "Annotate bindings with an explicit scalar type, e.g. `%val:f64`.",
        ));
    };
    let name = parse_reg(line, reg_part)?;
    let ty = ParScalar::parse(ty_part).ok_or_else(|| {
        parse_err(
            line,
            format!("unknown scalar type `{ty_part}` in `{tok}`"),
            "Supported scalar types: i8..i64, u8..u64, usize, f32, f64, bool.",
        )
    })?;
    Ok((name, ty))
}

fn parse_operand(line: usize, tok: &str) -> Result<ParOperand, ParallelDiagnostic> {
    if tok.starts_with('%') {
        return Ok(ParOperand::Reg(parse_reg(line, tok)?));
    }
    if tok == "true" {
        return Ok(ParOperand::BoolLit(true));
    }
    if tok == "false" {
        return Ok(ParOperand::BoolLit(false));
    }
    if tok.contains('.') || tok.contains('e') || tok.contains('E') {
        if let Ok(v) = tok.parse::<f64>() {
            return Ok(ParOperand::FloatLit(v));
        }
    }
    if let Ok(v) = tok.parse::<i128>() {
        return Ok(ParOperand::IntLit(v));
    }
    Err(parse_err(
        line,
        format!("invalid operand `{tok}`"),
        "Operands must be `%reg`, integer literal, float literal, or `true`/`false`.",
    ))
}

fn parse_mem_order(line: usize, tok: &str) -> Result<MemOrder, ParallelDiagnostic> {
    MemOrder::parse(tok).ok_or_else(|| {
        parse_err(
            line,
            format!("invalid atomic memory ordering `{tok}`"),
            "Explicit atomic orderings must be one of: `relaxed`, `acq_rel`, `seq_cst`.",
        )
    })
}

/// Parses a `!N2` source string using the parallel/atomic extension syntax into a [`ParallelModule`].
pub fn parse_parallel_module(src: &str) -> Result<ParallelModule, ParallelDiagnostic> {
    let mut lines: Vec<(usize, Vec<&str>)> = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        let clean = match trimmed.split_once("//") {
            Some((before, _)) => before.trim(),
            None => trimmed,
        };
        if clean.is_empty() {
            continue;
        }
        lines.push((idx + 1, tokenize_line(clean)));
    }

    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(parse_err(
            lines.first().map_or(1, |x| x.0),
            "expected `!N2` header on first active line",
            "Start every parallel module with `!N2` on the first non-comment line.",
        ));
    }

    let mut pos = 1usize;
    let mut functions = Vec::new();

    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if toks[0] != "fn" {
            return Err(parse_err(
                line_no,
                format!("unexpected top-level token `{}` (expected `fn`)", toks[0]),
                "Top-level items in parallel `!N2` modules must be `fn` definitions.",
            ));
        }
        functions.push(parse_function(&lines, &mut pos)?);
    }

    Ok(ParallelModule { functions })
}

fn parse_function(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<ParFunction, ParallelDiagnostic> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 4 {
        return Err(parse_err(
            line_no,
            "malformed `fn` signature",
            "Syntax: `fn <name> %0:<Type> ... -> <RetType>`.",
        ));
    }
    let name = toks[1];
    if !is_valid_ident(name) {
        return Err(parse_err(
            line_no,
            format!("invalid function name `{name}`"),
            "Function names must be alphanumeric/underscore identifiers.",
        ));
    }
    let arrow_idx = toks.iter().position(|t| *t == "->").ok_or_else(|| {
        parse_err(
            line_no,
            format!("missing `-> <RetType>` in signature of `{name}`"),
            "Syntax: `fn <name> %0:<Type> ... -> <RetType>`.",
        )
    })?;
    if arrow_idx + 2 != toks.len() {
        return Err(parse_err(
            line_no,
            format!("expected single return type after `->` in `{name}`"),
            "Specify `void` or a single scalar return type after `->`.",
        ));
    }

    let mut params = Vec::new();
    for tok in &toks[2..arrow_idx] {
        let Some((p_reg, p_ty)) = tok.split_once(':') else {
            return Err(parse_err(
                line_no,
                format!("malformed parameter `{tok}` in `{name}`"),
                "Parameters use `%name:Type`, e.g. `%0:ro<f64>`, `%1:mut<f64>`, `%2:atomic<u64>`.",
            ));
        };
        let pname = parse_reg(line_no, p_reg)?;
        let pty = ParType::parse(p_ty).ok_or_else(|| {
            parse_err(
                line_no,
                format!("unknown parameter type `{p_ty}` in `{tok}`"),
                "Supported parameter types: `ro<T>`, `mut<T>`, `atomic<u32>`, `atomic<u64>`, or scalar.",
            )
        })?;
        if pty == ParType::Void {
            return Err(parse_err(
                line_no,
                format!("parameter `%{pname}` cannot have type `void`"),
                "Use a concrete scalar, slice, or atomic type.",
            ));
        }
        params.push(ParParam {
            name: pname,
            ty: pty,
        });
    }

    let ret_ty = ParType::parse(toks[arrow_idx + 1]).ok_or_else(|| {
        parse_err(
            line_no,
            format!("unknown return type `{}` in `{name}`", toks[arrow_idx + 1]),
            "Return type must be `void` or a scalar type.",
        )
    })?;
    if !matches!(ret_ty, ParType::Void | ParType::Scalar(_)) {
        return Err(parse_err(
            line_no,
            format!(
                "unsupported return type `{}` in `{name}` (must be `void` or scalar)",
                ret_ty.display_name()
            ),
            "Return `void` or a scalar type.",
        ));
    }

    *pos += 1;
    let (body, term) = parse_block(lines, pos, &["end"])?;
    if term != "end" {
        return Err(parse_err(
            line_no,
            format!("unclosed function `{name}` (missing `end`)"),
            "Terminate every `fn` block with `end`.",
        ));
    }

    Ok(ParFunction {
        name: name.to_string(),
        line: line_no,
        params,
        ret_ty,
        body,
    })
}

fn parse_block<'a>(
    lines: &[(usize, Vec<&'a str>)],
    pos: &mut usize,
    terminators: &[&str],
) -> Result<(Vec<ParStmt>, &'a str), ParallelDiagnostic> {
    let mut stmts = Vec::new();
    while *pos < lines.len() {
        let (line_no, ref toks) = lines[*pos];
        let head = toks[0];
        if terminators.contains(&head) {
            *pos += 1;
            return Ok((stmts, head));
        }

        match head {
            "var" => {
                // `var %x:T = <init>`
                if toks.len() != 4 || toks[2] != "=" {
                    return Err(parse_err(
                        line_no,
                        "malformed `var` declaration",
                        "Syntax: `var %name:Type = <operand>`.",
                    ));
                }
                let (name, ty) = parse_typed_reg(line_no, toks[1])?;
                let init = parse_operand(line_no, toks[3])?;
                stmts.push(ParStmt::Var {
                    line: line_no,
                    name,
                    ty,
                    init,
                });
                *pos += 1;
            }
            "set" => {
                // `set %x = <val>`
                if toks.len() != 4 || toks[2] != "=" {
                    return Err(parse_err(
                        line_no,
                        "malformed `set` statement",
                        "Syntax: `set %var = <operand>`.",
                    ));
                }
                let name = parse_reg(line_no, toks[1])?;
                let val = parse_operand(line_no, toks[3])?;
                stmts.push(ParStmt::Set {
                    line: line_no,
                    name,
                    val,
                });
                *pos += 1;
            }
            "st" => {
                // `st %slice <idx> <val>`
                if toks.len() != 4 {
                    return Err(parse_err(
                        line_no,
                        "malformed `st` statement",
                        "Syntax: `st %mut_slice <index> <value>`.",
                    ));
                }
                let slice = parse_reg(line_no, toks[1])?;
                let index = parse_operand(line_no, toks[2])?;
                let val = parse_operand(line_no, toks[3])?;
                stmts.push(ParStmt::Store {
                    line: line_no,
                    slice,
                    index,
                    val,
                });
                *pos += 1;
            }
            "atomic_store" => {
                // `atomic_store %a <val> <order>`
                if toks.len() != 4 {
                    return Err(parse_err(
                        line_no,
                        "malformed `atomic_store` statement",
                        "Syntax: `atomic_store %atom <value> <relaxed|acq_rel|seq_cst>`.",
                    ));
                }
                let atom = parse_reg(line_no, toks[1])?;
                let val = parse_operand(line_no, toks[2])?;
                let order = parse_mem_order(line_no, toks[3])?;
                stmts.push(ParStmt::AtomicStore {
                    line: line_no,
                    atom,
                    val,
                    order,
                });
                *pos += 1;
            }
            h if AtomicRmwOp::parse(h).is_some() => {
                // Void-discarded `atomic_fetch_* %a <val> <order>`
                let op = AtomicRmwOp::parse(h).unwrap();
                if toks.len() != 4 {
                    return Err(parse_err(
                        line_no,
                        format!("malformed `{h}` statement"),
                        format!("Syntax: `{h} %atom <value> <relaxed|acq_rel|seq_cst>`."),
                    ));
                }
                let atom = parse_reg(line_no, toks[1])?;
                let val = parse_operand(line_no, toks[2])?;
                let order = parse_mem_order(line_no, toks[3])?;
                stmts.push(ParStmt::AtomicRmwVoid {
                    line: line_no,
                    op,
                    atom,
                    val,
                    order,
                });
                *pos += 1;
            }
            "guard" => {
                // `guard <= <a> <b>` (also accepts `<`, `==`, `!=`, `>=`, `>`)
                if toks.len() != 4 {
                    return Err(parse_err(
                        line_no,
                        "malformed `guard` statement",
                        "Syntax: `guard <= <lhs> <rhs>`.",
                    ));
                }
                let op = ParCmpOp::parse_symbol(toks[1]).ok_or_else(|| {
                    parse_err(
                        line_no,
                        format!("invalid `guard` operator `{}`", toks[1]),
                        "Use `<=`, `<`, `==`, `!=`, `>=`, or `>`.",
                    )
                })?;
                let a = parse_operand(line_no, toks[2])?;
                let b = parse_operand(line_no, toks[3])?;
                stmts.push(ParStmt::Guard {
                    line: line_no,
                    op,
                    a,
                    b,
                });
                *pos += 1;
            }
            "split_mut" => {
                // `split_mut %src <mid> -> %left %right`
                if toks.len() != 6 || toks[3] != "->" {
                    return Err(parse_err(
                        line_no,
                        "malformed `split_mut` statement",
                        "Syntax: `split_mut %src <mid> -> %left %right`.",
                    ));
                }
                let src = parse_reg(line_no, toks[1])?;
                let mid = parse_operand(line_no, toks[2])?;
                let left = parse_reg(line_no, toks[4])?;
                let right = parse_reg(line_no, toks[5])?;
                stmts.push(ParStmt::SplitMut {
                    line: line_no,
                    src,
                    mid,
                    left,
                    right,
                });
                *pos += 1;
            }
            "call" => {
                // Void function call: `call <callee> <args...>`
                if toks.len() < 2 {
                    return Err(parse_err(
                        line_no,
                        "malformed `call` statement",
                        "Syntax: `call <fn_name> <arg1> ...`.",
                    ));
                }
                let callee = toks[1];
                if !is_valid_ident(callee) {
                    return Err(parse_err(
                        line_no,
                        format!("invalid callee name `{callee}`"),
                        "Provide a valid function identifier after `call`.",
                    ));
                }
                let mut args = Vec::with_capacity(toks.len() - 2);
                for tok in &toks[2..] {
                    args.push(parse_operand(line_no, tok)?);
                }
                stmts.push(ParStmt::CallVoid {
                    line: line_no,
                    callee: callee.to_string(),
                    args,
                });
                *pos += 1;
            }
            "for_range" | "par_for" => {
                // `for_range %i <start> <end>` or `par_for %i <start> <end>`
                let is_par = head == "par_for";
                if toks.len() != 4 {
                    return Err(parse_err(
                        line_no,
                        format!("malformed `{head}` header"),
                        format!("Syntax: `{head} %i <start> <end> ... end`."),
                    ));
                }
                let idx_var = parse_reg(line_no, toks[1])?;
                let start = parse_operand(line_no, toks[2])?;
                let end = parse_operand(line_no, toks[3])?;
                *pos += 1;
                let (body, term) = parse_block(lines, pos, &["end"])?;
                if term != "end" {
                    return Err(parse_err(
                        line_no,
                        format!("unclosed `{head}` block (missing `end`)"),
                        format!("Close `{head}` with `end`."),
                    ));
                }
                if is_par {
                    stmts.push(ParStmt::ParFor {
                        line: line_no,
                        idx_var,
                        start,
                        end,
                        body,
                    });
                } else {
                    stmts.push(ParStmt::ForRange {
                        line: line_no,
                        idx_var,
                        start,
                        end,
                        body,
                    });
                }
            }
            "while_lt" => {
                if toks.len() != 3 {
                    return Err(parse_err(
                        line_no,
                        "malformed `while_lt` header",
                        "Syntax: `while_lt <a> <b> ... end`.",
                    ));
                }
                let a = parse_operand(line_no, toks[1])?;
                let b = parse_operand(line_no, toks[2])?;
                *pos += 1;
                let (body, term) = parse_block(lines, pos, &["end"])?;
                if term != "end" {
                    return Err(parse_err(
                        line_no,
                        "unclosed `while_lt` block (missing `end`)",
                        "Close `while_lt` with `end`.",
                    ));
                }
                stmts.push(ParStmt::WhileLt {
                    line: line_no,
                    a,
                    b,
                    body,
                });
            }
            "if_cond" => {
                if toks.len() != 2 {
                    return Err(parse_err(
                        line_no,
                        "malformed `if_cond` header",
                        "Syntax: `if_cond <bool_operand> ... [else ...] end`.",
                    ));
                }
                let cond = parse_operand(line_no, toks[1])?;
                *pos += 1;
                let (then_body, term) = parse_block(lines, pos, &["else", "end"])?;
                let else_body = if term == "else" {
                    let (eb, term2) = parse_block(lines, pos, &["end"])?;
                    if term2 != "end" {
                        return Err(parse_err(
                            line_no,
                            "unclosed `else` block (missing `end`)",
                            "Close `if_cond ... else ...` with `end`.",
                        ));
                    }
                    eb
                } else if term == "end" {
                    Vec::new()
                } else {
                    return Err(parse_err(
                        line_no,
                        "unclosed `if_cond` block (missing `end`)",
                        "Close `if_cond` with `end`.",
                    ));
                };
                stmts.push(ParStmt::IfCond {
                    line: line_no,
                    cond,
                    then_body,
                    else_body,
                });
            }
            "par_join" => {
                if toks.len() != 1 {
                    return Err(parse_err(
                        line_no,
                        "unexpected tokens after `par_join`",
                        "Syntax: `par_join <left_stmts> || <right_stmts> end`.",
                    ));
                }
                *pos += 1;
                let (left_body, sep) = parse_block(lines, pos, &["||"])?;
                if sep != "||" {
                    return Err(parse_err(
                        line_no,
                        "missing `||` arm separator inside `par_join`",
                        "Separate the two parallel arms of `par_join` with a `||` line.",
                    ));
                }
                let (right_body, term) = parse_block(lines, pos, &["end"])?;
                if term != "end" {
                    return Err(parse_err(
                        line_no,
                        "unclosed `par_join` block (missing `end`)",
                        "Close `par_join ... || ...` with `end`.",
                    ));
                }
                stmts.push(ParStmt::ParJoin {
                    line: line_no,
                    left_body,
                    right_body,
                });
            }
            "ret" => {
                if toks.len() == 1 {
                    stmts.push(ParStmt::Ret {
                        line: line_no,
                        val: None,
                    });
                } else if toks.len() == 2 {
                    let val = parse_operand(line_no, toks[1])?;
                    stmts.push(ParStmt::Ret {
                        line: line_no,
                        val: Some(val),
                    });
                } else {
                    return Err(parse_err(
                        line_no,
                        "malformed `ret` statement",
                        "Syntax: `ret` or `ret <operand>`.",
                    ));
                }
                *pos += 1;
            }
            tok if tok.starts_with('%') => {
                // Typed SSA binding: `%dst:T = <rhs>`
                if toks.len() < 3 || toks[1] != "=" {
                    return Err(parse_err(
                        line_no,
                        "malformed SSA binding",
                        "Syntax: `%dst:Type = <op> <args...>`.",
                    ));
                }
                let (dst, ty) = parse_typed_reg(line_no, toks[0])?;
                let rhs = parse_rhs(lines, pos, line_no, &toks[2..])?;
                stmts.push(ParStmt::Let {
                    line: line_no,
                    dst,
                    ty,
                    rhs,
                });
            }
            other => {
                return Err(parse_err(
                    line_no,
                    format!("unrecognized statement `{other}`"),
                    "Check `!N2` parallel syntax (`par_for`, `par_reduce`, `par_join`, `split_mut`, `atomic_*`, `ld`, `st`, `guard`, `var`, `set`, `ret`).",
                ));
            }
        }
    }

    Ok((stmts, ""))
}

fn parse_rhs(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    line_no: usize,
    rhs_toks: &[&str],
) -> Result<ParRhs, ParallelDiagnostic> {
    let op = rhs_toks[0];
    match op {
        "par_reduce" => {
            // `%acc:T = par_reduce <op> <init> <count> %i`
            // OR `%acc:T = par_reduce <op> <init> <start> <end> %i`
            let (red_op, init, start, end, idx_var) = if rhs_toks.len() == 5 {
                let rop = ParReduceOp::parse(rhs_toks[1]).ok_or_else(|| {
                    parse_err(
                        line_no,
                        format!("unknown `par_reduce` op `{}`", rhs_toks[1]),
                        "Supported `par_reduce` ops: `add`, `mul`, `min`, `max`, `and`, `or`, `xor`.",
                    )
                })?;
                let init = parse_operand(line_no, rhs_toks[2])?;
                let count = parse_operand(line_no, rhs_toks[3])?;
                let idx_var = parse_reg(line_no, rhs_toks[4])?;
                (rop, init, ParOperand::IntLit(0), count, idx_var)
            } else if rhs_toks.len() == 6 {
                let rop = ParReduceOp::parse(rhs_toks[1]).ok_or_else(|| {
                    parse_err(
                        line_no,
                        format!("unknown `par_reduce` op `{}`", rhs_toks[1]),
                        "Supported `par_reduce` ops: `add`, `mul`, `min`, `max`, `and`, `or`, `xor`.",
                    )
                })?;
                let init = parse_operand(line_no, rhs_toks[2])?;
                let start = parse_operand(line_no, rhs_toks[3])?;
                let end = parse_operand(line_no, rhs_toks[4])?;
                let idx_var = parse_reg(line_no, rhs_toks[5])?;
                (rop, init, start, end, idx_var)
            } else {
                return Err(parse_err(
                    line_no,
                    "malformed `par_reduce` header",
                    "Syntax: `%acc:T = par_reduce <op> <init> <count> %i ... yield %v`.",
                ));
            };

            *pos += 1;
            let (body, term) = parse_block(lines, pos, &["yield"])?;
            if term != "yield" {
                return Err(parse_err(
                    line_no,
                    "unclosed `par_reduce` block (missing `yield <operand>`)",
                    "End every `par_reduce` block with `yield <operand>`.",
                ));
            }
            let (yield_line, ref yield_toks) = lines[*pos - 1];
            if yield_toks.len() != 2 {
                return Err(parse_err(
                    yield_line,
                    "malformed `yield` statement",
                    "Syntax: `yield <operand>`.",
                ));
            }
            let yield_val = parse_operand(yield_line, yield_toks[1])?;
            Ok(ParRhs::ParReduce {
                op: red_op,
                init,
                start,
                end,
                idx_var,
                body,
                yield_val,
            })
        }
        "len" => {
            if rhs_toks.len() != 2 {
                return Err(parse_err(
                    line_no,
                    "malformed `len`",
                    "Syntax: `len %slice`.",
                ));
            }
            let slice = parse_reg(line_no, rhs_toks[1])?;
            *pos += 1;
            Ok(ParRhs::Len(slice))
        }
        "ld" => {
            if rhs_toks.len() != 3 {
                return Err(parse_err(
                    line_no,
                    "malformed `ld`",
                    "Syntax: `ld %slice <index>`.",
                ));
            }
            let slice = parse_reg(line_no, rhs_toks[1])?;
            let index = parse_operand(line_no, rhs_toks[2])?;
            *pos += 1;
            Ok(ParRhs::Load { slice, index })
        }
        "copy" => {
            if rhs_toks.len() != 2 {
                return Err(parse_err(
                    line_no,
                    "malformed `copy`",
                    "Syntax: `copy <operand>`.",
                ));
            }
            let op = parse_operand(line_no, rhs_toks[1])?;
            *pos += 1;
            Ok(ParRhs::Copy(op))
        }
        "cast" => {
            if rhs_toks.len() != 3 {
                return Err(parse_err(
                    line_no,
                    "malformed `cast`",
                    "Syntax: `cast <ScalarType> <operand>`.",
                ));
            }
            let ty = ParScalar::parse(rhs_toks[1]).ok_or_else(|| {
                parse_err(
                    line_no,
                    format!("unknown cast target type `{}`", rhs_toks[1]),
                    "Provide a valid scalar target type.",
                )
            })?;
            let a = parse_operand(line_no, rhs_toks[2])?;
            *pos += 1;
            Ok(ParRhs::Cast { ty, a })
        }
        "fma" => {
            if rhs_toks.len() != 4 {
                return Err(parse_err(
                    line_no,
                    "malformed `fma`",
                    "Syntax: `fma <a> <b> <c>`.",
                ));
            }
            let a = parse_operand(line_no, rhs_toks[1])?;
            let b = parse_operand(line_no, rhs_toks[2])?;
            let c = parse_operand(line_no, rhs_toks[3])?;
            *pos += 1;
            Ok(ParRhs::Fma { a, b, c })
        }
        "sel" => {
            if rhs_toks.len() != 4 {
                return Err(parse_err(
                    line_no,
                    "malformed `sel`",
                    "Syntax: `sel <cond> <then_val> <else_val>`.",
                ));
            }
            let cond = parse_operand(line_no, rhs_toks[1])?;
            let then_val = parse_operand(line_no, rhs_toks[2])?;
            let else_val = parse_operand(line_no, rhs_toks[3])?;
            *pos += 1;
            Ok(ParRhs::Select {
                cond,
                then_val,
                else_val,
            })
        }
        "call" => {
            if rhs_toks.len() < 2 {
                return Err(parse_err(
                    line_no,
                    "malformed `call`",
                    "Syntax: `call <fn_name> <args...>`.",
                ));
            }
            let callee = rhs_toks[1];
            if !is_valid_ident(callee) {
                return Err(parse_err(
                    line_no,
                    format!("invalid callee name `{callee}`"),
                    "Provide a valid function identifier after `call`.",
                ));
            }
            let mut args = Vec::with_capacity(rhs_toks.len() - 2);
            for tok in &rhs_toks[2..] {
                args.push(parse_operand(line_no, tok)?);
            }
            *pos += 1;
            Ok(ParRhs::Call {
                callee: callee.to_string(),
                args,
            })
        }
        "atomic_load" => {
            if rhs_toks.len() != 3 {
                return Err(parse_err(
                    line_no,
                    "malformed `atomic_load`",
                    "Syntax: `atomic_load %atom <relaxed|acq_rel|seq_cst>`.",
                ));
            }
            let atom = parse_reg(line_no, rhs_toks[1])?;
            let order = parse_mem_order(line_no, rhs_toks[2])?;
            *pos += 1;
            Ok(ParRhs::AtomicLoad { atom, order })
        }
        "atomic_cas" => {
            if rhs_toks.len() != 5 {
                return Err(parse_err(
                    line_no,
                    "malformed `atomic_cas`",
                    "Syntax: `atomic_cas %atom <expected> <desired> <relaxed|acq_rel|seq_cst>`.",
                ));
            }
            let atom = parse_reg(line_no, rhs_toks[1])?;
            let expected = parse_operand(line_no, rhs_toks[2])?;
            let desired = parse_operand(line_no, rhs_toks[3])?;
            let order = parse_mem_order(line_no, rhs_toks[4])?;
            *pos += 1;
            Ok(ParRhs::AtomicCas {
                atom,
                expected,
                desired,
                order,
            })
        }
        h if AtomicRmwOp::parse(h).is_some() => {
            let rmw_op = AtomicRmwOp::parse(h).unwrap();
            if rhs_toks.len() != 4 {
                return Err(parse_err(
                    line_no,
                    format!("malformed `{h}`"),
                    format!("Syntax: `{h} %atom <value> <relaxed|acq_rel|seq_cst>`."),
                ));
            }
            let atom = parse_reg(line_no, rhs_toks[1])?;
            let val = parse_operand(line_no, rhs_toks[2])?;
            let order = parse_mem_order(line_no, rhs_toks[3])?;
            *pos += 1;
            Ok(ParRhs::AtomicRmw {
                op: rmw_op,
                atom,
                val,
                order,
            })
        }
        h if ParBinOp::parse(h).is_some() => {
            let bop = ParBinOp::parse(h).unwrap();
            if rhs_toks.len() != 3 {
                return Err(parse_err(
                    line_no,
                    format!("malformed binary op `{h}`"),
                    format!("Syntax: `{h} <a> <b>`."),
                ));
            }
            let a = parse_operand(line_no, rhs_toks[1])?;
            let b = parse_operand(line_no, rhs_toks[2])?;
            *pos += 1;
            Ok(ParRhs::BinAlu { op: bop, a, b })
        }
        h if ParUnaryOp::parse(h).is_some() => {
            let uop = ParUnaryOp::parse(h).unwrap();
            if rhs_toks.len() != 2 {
                return Err(parse_err(
                    line_no,
                    format!("malformed unary op `{h}`"),
                    format!("Syntax: `{h} <a>`."),
                ));
            }
            let a = parse_operand(line_no, rhs_toks[1])?;
            *pos += 1;
            Ok(ParRhs::UnaryAlu { op: uop, a })
        }
        h if ParCmpOp::parse_word(h).is_some() => {
            let cop = ParCmpOp::parse_word(h).unwrap();
            if rhs_toks.len() != 3 {
                return Err(parse_err(
                    line_no,
                    format!("malformed comparison `{h}`"),
                    format!("Syntax: `{h} <a> <b>`."),
                ));
            }
            let a = parse_operand(line_no, rhs_toks[1])?;
            let b = parse_operand(line_no, rhs_toks[2])?;
            *pos += 1;
            Ok(ParRhs::Cmp { op: cop, a, b })
        }
        _ if rhs_toks.len() == 1 => {
            let val = parse_operand(line_no, rhs_toks[0])?;
            *pos += 1;
            Ok(ParRhs::Copy(val))
        }
        other => Err(parse_err(
            line_no,
            format!("unknown expression opcode `{other}`"),
            "Use a supported `!N2` scalar, slice, parallel, or atomic opcode.",
        )),
    }
}

// ============================================================================
// Compile-Time Data-Race Freedom Verifier (`verify_parallel_module`)
// ============================================================================

/// Side in a binary `split_mut` partition tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum SplitSide {
    Left,
    Right,
}

/// Disjointness lineage for every `mut<T>` slice.
///
/// Two mutable slices `(r1, p1)` and `(r2, p2)` are provably disjoint iff `r1 != r2` OR there
/// exists an index `k` where `p1[k] != p2[k]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SliceLineage {
    root_param: String,
    path: Vec<SplitSide>,
}

impl SliceLineage {
    fn root(param: &str) -> Self {
        Self {
            root_param: param.to_string(),
            path: Vec::new(),
        }
    }

    fn split(&self) -> (Self, Self) {
        let mut l = self.path.clone();
        l.push(SplitSide::Left);
        let mut r = self.path.clone();
        r.push(SplitSide::Right);
        (
            Self {
                root_param: self.root_param.clone(),
                path: l,
            },
            Self {
                root_param: self.root_param.clone(),
                path: r,
            },
        )
    }

    fn is_disjoint_from(&self, other: &Self) -> bool {
        if self.root_param != other.root_param {
            return true;
        }
        for (a, b) in self.path.iter().zip(other.path.iter()) {
            if a != b {
                return true;
            }
        }
        false
    }
}

/// Symbolic index expression used to prove disjointness of `st`/`ld` on `mut<T>` in `par_for`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum IndexExpr {
    Const(i128),
    Invariant(String),
    Affine {
        par_var: String,
        scale: i128,
        const_off: i128,
        sym_off: Option<String>,
    },
    ParMulSym {
        par_var: String,
        stride: String,
    },
    InnerLoopVar {
        var: String,
        bound: Option<String>,
    },
    RowMajor2D {
        par_var: String,
        stride: String,
        inner_var: String,
    },
    NonInjective,
}

impl IndexExpr {
    fn is_injective_in(&self, target_par_var: &str) -> bool {
        match self {
            Self::Affine { par_var, scale, .. } => par_var == target_par_var && *scale != 0,
            Self::RowMajor2D { par_var, .. } => par_var == target_par_var,
            _ => false,
        }
    }

    /// Checks whether two accesses at `self` (in iteration `i1`) and `other` (in iteration `i2`)
    /// can NEVER alias when `i1 != i2` for `target_par_var`.
    fn is_disjoint_across_iters(&self, other: &Self, target_par_var: &str) -> bool {
        if !self.is_injective_in(target_par_var) || !other.is_injective_in(target_par_var) {
            return false;
        }
        if self == other {
            return true;
        }
        match (self, other) {
            (
                Self::Affine {
                    par_var: p1,
                    scale: k1,
                    const_off: c1,
                    sym_off: s1,
                },
                Self::Affine {
                    par_var: p2,
                    scale: k2,
                    const_off: c2,
                    sym_off: s2,
                },
            ) if p1 == target_par_var && p2 == target_par_var && k1 == k2 && s1 == s2 => {
                // `k * i1 + c1 == k * i2 + c2` => `k * (i1 - i2) == c2 - c1`.
                // For `i1 != i2`, `|k * (i1 - i2)| >= |k|`. If `|c2 - c1| < |k|`, impossible!
                let diff = (c2 - c1).abs();
                diff < k1.abs()
            }
            (
                Self::RowMajor2D {
                    par_var: p1,
                    stride: s1,
                    ..
                },
                Self::RowMajor2D {
                    par_var: p2,
                    stride: s2,
                    ..
                },
            ) if p1 == target_par_var && p2 == target_par_var && s1 == s2 => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
struct MutAccessRecord {
    slice_reg: String,
    lineage: SliceLineage,
    is_write: bool,
    idx_expr: IndexExpr,
    line: usize,
}

/// Captures recorded inside a single arm of `par_join` for cross-arm disjointness verification.
#[derive(Debug, Default)]
struct ArmCaptureSummary {
    mut_slices: Vec<(String, SliceLineage, usize)>,
    outer_vars_written: BTreeMap<String, usize>,
    outer_vars_read: BTreeMap<String, usize>,
}

/// Scope tracking for a single function verification pass.
#[derive(Clone)]
struct VerifyEnv {
    func_name: String,
    types: HashMap<String, ParType>,
    mutable_vars: HashSet<String>,
    /// Depth at which each `var` was declared (0 = function top-level; increases per parallel scope).
    var_par_depth: HashMap<String, usize>,
    /// Current parallel nesting depth.
    par_depth: usize,
    /// Active `mut<T>` slice lineages (root parameter + `split_mut` path).
    lineages: HashMap<String, SliceLineage>,
    /// `mut<T>` slices already consumed by `split_mut` (cannot be reused linearly).
    consumed_splits: HashSet<String>,
    /// Symbolic index expressions for SSA values inside parallel loops.
    index_exprs: HashMap<String, IndexExpr>,
    /// Active parallel loop variables from outermost to innermost.
    active_par_vars: Vec<String>,
    /// Whether currently inside a `par_reduce` body (forbids outer `mut<T>` writes).
    in_par_reduce: bool,
}

struct VerifyCounters {
    par_for_verified: usize,
    par_reduce_verified: usize,
    par_join_verified: usize,
    atomic_ops_verified: usize,
    disjoint_splits_verified: usize,
}

/// Verifies a parsed [`ParallelModule`] for type soundness, linear `split_mut` discipline,
/// `ro<T>` immutability, explicit atomic memory orderings, and **compile-time data-race freedom**.
///
/// Returns a [`ParallelProofCertificate`] on success or a structured [`ParallelDiagnostic`]
/// (`E3007` on any potential data race).
pub fn verify_parallel_module(
    module: &ParallelModule,
) -> Result<ParallelProofCertificate, ParallelDiagnostic> {
    let mut sigs: HashMap<String, (&[ParParam], ParType)> = HashMap::new();
    for f in &module.functions {
        if sigs.contains_key(&f.name) {
            return Err(verifier_err(
                "E2001",
                &f.name,
                f.line,
                format!("duplicate function definition `{}`", f.name),
                "Give each function in a module a unique name.",
            ));
        }
        sigs.insert(f.name.clone(), (&f.params, f.ret_ty));
    }

    let mut counters = VerifyCounters {
        par_for_verified: 0,
        par_reduce_verified: 0,
        par_join_verified: 0,
        atomic_ops_verified: 0,
        disjoint_splits_verified: 0,
    };

    for func in &module.functions {
        verify_function(func, &sigs, &mut counters)?;
    }

    Ok(ParallelProofCertificate {
        functions_verified: module.functions.len(),
        par_for_verified: counters.par_for_verified,
        par_reduce_verified: counters.par_reduce_verified,
        par_join_verified: counters.par_join_verified,
        atomic_ops_verified: counters.atomic_ops_verified,
        disjoint_splits_verified: counters.disjoint_splits_verified,
    })
}

/// Convenience helper: parses and verifies a `!N2` parallel/atomic source string in one call.
pub fn parse_and_verify_parallel(
    src: &str,
) -> Result<(ParallelModule, ParallelProofCertificate), ParallelDiagnostic> {
    let module = parse_parallel_module(src)?;
    let cert = verify_parallel_module(&module)?;
    Ok((module, cert))
}

fn verify_function(
    func: &ParFunction,
    sigs: &HashMap<String, (&[ParParam], ParType)>,
    counters: &mut VerifyCounters,
) -> Result<(), ParallelDiagnostic> {
    let mut env = VerifyEnv {
        func_name: func.name.clone(),
        types: HashMap::new(),
        mutable_vars: HashSet::new(),
        var_par_depth: HashMap::new(),
        par_depth: 0,
        lineages: HashMap::new(),
        consumed_splits: HashSet::new(),
        index_exprs: HashMap::new(),
        active_par_vars: Vec::new(),
        in_par_reduce: false,
    };

    for p in &func.params {
        if env.types.contains_key(&p.name) {
            return Err(verifier_err(
                "E2001",
                &func.name,
                func.line,
                format!("duplicate parameter `%{}`", p.name),
                "Use distinct parameter register names.",
            ));
        }
        env.types.insert(p.name.clone(), p.ty);
        if matches!(p.ty, ParType::MutSlice(_)) {
            env.lineages
                .insert(p.name.clone(), SliceLineage::root(&p.name));
        } else if matches!(p.ty, ParType::Scalar(_)) {
            env.index_exprs
                .insert(p.name.clone(), IndexExpr::Invariant(p.name.clone()));
        }
    }

    let mut dummy_accesses = Vec::new();
    let mut dummy_arm = None;
    verify_stmts(
        &func.body,
        func.ret_ty,
        sigs,
        &mut env,
        counters,
        &mut dummy_accesses,
        &mut dummy_arm,
        &HashSet::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_stmts(
    stmts: &[ParStmt],
    ret_ty: ParType,
    sigs: &HashMap<String, (&[ParParam], ParType)>,
    env: &mut VerifyEnv,
    counters: &mut VerifyCounters,
    par_mut_accesses: &mut Vec<MutAccessRecord>,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) -> Result<(), ParallelDiagnostic> {
    for stmt in stmts {
        match stmt {
            ParStmt::Let { line, dst, ty, rhs } => {
                let expr = verify_rhs(
                    *line,
                    *ty,
                    rhs,
                    ret_ty,
                    sigs,
                    env,
                    counters,
                    par_mut_accesses,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
                env.types.insert(dst.clone(), ParType::Scalar(*ty));
                env.index_exprs.insert(dst.clone(), expr);
            }
            ParStmt::Var {
                line,
                name,
                ty,
                init,
            } => {
                check_operand_scalar(*line, init, *ty, env, arm_capture, outer_vars_at_arm_entry)?;
                env.types.insert(name.clone(), ParType::Scalar(*ty));
                env.mutable_vars.insert(name.clone());
                env.var_par_depth.insert(name.clone(), env.par_depth);
                env.index_exprs
                    .insert(name.clone(), IndexExpr::NonInjective);
            }
            ParStmt::Set { line, name, val } => {
                let Some(var_ty) = env.types.get(name).copied() else {
                    return Err(undef_err(&env.func_name, *line, name));
                };
                if !env.mutable_vars.contains(name) {
                    return Err(verifier_err(
                        "E3003",
                        &env.func_name,
                        *line,
                        format!(
                            "cannot `set` immutable SSA register `%{name}` (declare with `var`)"
                        ),
                        format!("Declare `%{name}` with `var %{name}:T = ...` to mutate it."),
                    ));
                }
                let ParType::Scalar(sty) = var_ty else {
                    return Err(type_err(
                        &env.func_name,
                        *line,
                        format!("cannot `set` non-scalar `%{name}`"),
                    ));
                };
                check_operand_scalar(*line, val, sty, env, arm_capture, outer_vars_at_arm_entry)?;

                let decl_depth = env.var_par_depth.get(name).copied().unwrap_or(0);
                // If inside `par_for` or `par_reduce` (active_par_vars non-empty) and var was
                // declared strictly outside that parallel loop -> DATA RACE (`E3007`)!
                if !env.active_par_vars.is_empty() && decl_depth < env.par_depth {
                    return Err(race_err(
                        &env.func_name,
                        *line,
                        DataRaceKind::SharedVarMutation,
                        format!(
                            "DATA RACE: `set %{name}` mutates outer shared `var` inside parallel loop"
                        ),
                        format!(
                            "Replace shared `var %{name}` mutation with `par_reduce` or `atomic<u64>` (`atomic_fetch_add`), or declare a thread-local `var` inside the loop body."
                        ),
                        Some(format!(
                            "// Use `par_reduce` or `atomic<u64>` instead of mutating `%{name}` across threads"
                        )),
                    ));
                }
                if let Some(ref mut cap) = arm_capture {
                    if outer_vars_at_arm_entry.contains(name) {
                        cap.outer_vars_written.entry(name.clone()).or_insert(*line);
                    }
                }
            }
            ParStmt::Store {
                line,
                slice,
                index,
                val,
            } => {
                check_not_consumed(*line, slice, env)?;
                let Some(slice_ty) = env.types.get(slice).copied() else {
                    return Err(undef_err(&env.func_name, *line, slice));
                };
                let elem_ty = match slice_ty {
                    ParType::MutSlice(t) => t,
                    ParType::RoSlice(_) => {
                        return Err(verifier_err(
                            "E3004",
                            &env.func_name,
                            *line,
                            format!(
                                "cannot store (`st`) into read-only slice `%{slice}` (`{}`)",
                                slice_ty.display_name()
                            ),
                            format!("Change `%{slice}` to `mut<T>` if mutation is intended."),
                        ));
                    }
                    _ => {
                        return Err(type_err(
                            &env.func_name,
                            *line,
                            format!(
                                "`st` target `%{slice}` has type `{}`, expected `mut<T>`",
                                slice_ty.display_name()
                            ),
                        ));
                    }
                };
                check_operand_usize(*line, index, env, arm_capture, outer_vars_at_arm_entry)?;
                check_operand_scalar(
                    *line,
                    val,
                    elem_ty,
                    env,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;

                let lineage = env
                    .lineages
                    .get(slice)
                    .cloned()
                    .unwrap_or_else(|| SliceLineage::root(slice));

                if env.in_par_reduce {
                    return Err(race_err(
                        &env.func_name,
                        *line,
                        DataRaceKind::MutSliceWriteInParReduce,
                        format!(
                            "DATA RACE: `st %{slice}` mutates shared `mut<{}>` slice inside `par_reduce`",
                            elem_ty.name()
                        ),
                        "Remove `st` from `par_reduce` (keep reductions pure or use `atomic<T>`), or use `par_for` with disjoint loop-indexed writes.".to_string(),
                        None,
                    ));
                }

                if !env.active_par_vars.is_empty() {
                    let idx_expr = eval_operand_index_expr(index, env);
                    par_mut_accesses.push(MutAccessRecord {
                        slice_reg: slice.clone(),
                        lineage: lineage.clone(),
                        is_write: true,
                        idx_expr,
                        line: *line,
                    });
                }

                if let Some(ref mut cap) = arm_capture {
                    cap.mut_slices.push((slice.clone(), lineage, *line));
                }
            }
            ParStmt::AtomicStore {
                line,
                atom,
                val,
                order: _,
            } => {
                let elem_ty = check_atomic_reg(*line, atom, env)?;
                check_operand_scalar(
                    *line,
                    val,
                    elem_ty,
                    env,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
                counters.atomic_ops_verified += 1;
            }
            ParStmt::AtomicRmwVoid {
                line,
                op: _,
                atom,
                val,
                order: _,
            } => {
                let elem_ty = check_atomic_reg(*line, atom, env)?;
                check_operand_scalar(
                    *line,
                    val,
                    elem_ty,
                    env,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
                counters.atomic_ops_verified += 1;
            }
            ParStmt::Guard { line, op: _, a, b } => {
                check_cmp_operands(*line, a, b, env, arm_capture, outer_vars_at_arm_entry)?;
            }
            ParStmt::SplitMut {
                line,
                src,
                mid,
                left,
                right,
            } => {
                check_not_consumed(*line, src, env)?;
                let Some(src_ty) = env.types.get(src).copied() else {
                    return Err(undef_err(&env.func_name, *line, src));
                };
                let elem_ty = match src_ty {
                    ParType::MutSlice(t) => t,
                    ParType::RoSlice(_) => {
                        return Err(verifier_err(
                            "E3004",
                            &env.func_name,
                            *line,
                            format!("cannot `split_mut` read-only slice `%{src}`"),
                            "Only `mut<T>` slices can be partitioned with `split_mut`.",
                        ));
                    }
                    _ => {
                        return Err(type_err(
                            &env.func_name,
                            *line,
                            format!(
                                "`split_mut` source `%{src}` has type `{}`, expected `mut<T>`",
                                src_ty.display_name()
                            ),
                        ));
                    }
                };
                check_operand_usize(*line, mid, env, arm_capture, outer_vars_at_arm_entry)?;
                if left == right {
                    return Err(verifier_err(
                        "E3002",
                        &env.func_name,
                        *line,
                        format!(
                            "`split_mut` left and right outputs must be distinct registers (`%{left}`)"
                        ),
                        "Bind distinct registers for the two halves, e.g. `-> %left %right`.",
                    ));
                }
                if !env.active_par_vars.is_empty() {
                    return Err(race_err(
                        &env.func_name,
                        *line,
                        DataRaceKind::SharedMutSplitInLoop,
                        format!(
                            "DATA RACE: `split_mut %{src}` inside parallel loop aliases the same `mut<T>` slice across threads"
                        ),
                        "Hoist `split_mut` outside `par_for` and pair with `par_join`, or write disjoint loop-indexed elements `st %slice %i %val`.".to_string(),
                        None,
                    ));
                }

                let src_lineage = env
                    .lineages
                    .get(src)
                    .cloned()
                    .unwrap_or_else(|| SliceLineage::root(src));

                if let Some(ref mut cap) = arm_capture {
                    cap.mut_slices
                        .push((src.clone(), src_lineage.clone(), *line));
                }

                let (l_lin, r_lin) = src_lineage.split();
                env.consumed_splits.insert(src.clone());
                env.types.insert(left.clone(), ParType::MutSlice(elem_ty));
                env.types.insert(right.clone(), ParType::MutSlice(elem_ty));
                env.lineages.insert(left.clone(), l_lin);
                env.lineages.insert(right.clone(), r_lin);
                counters.disjoint_splits_verified += 1;
            }
            ParStmt::CallVoid { line, callee, args } => {
                let cal_ret = verify_call(
                    *line,
                    callee,
                    args,
                    sigs,
                    env,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
                if cal_ret != ParType::Void {
                    return Err(type_err(
                        &env.func_name,
                        *line,
                        format!(
                            "void `call {callee}` ignores non-void return type `{}`",
                            cal_ret.display_name()
                        ),
                    ));
                }
            }
            ParStmt::ForRange {
                line,
                idx_var,
                start,
                end,
                body,
            } => {
                check_operand_usize(*line, start, env, arm_capture, outer_vars_at_arm_entry)?;
                check_operand_usize(*line, end, env, arm_capture, outer_vars_at_arm_entry)?;

                let mut inner_env = env.clone();
                inner_env
                    .types
                    .insert(idx_var.clone(), ParType::Scalar(ParScalar::Usize));
                let bound_reg = match (start, end) {
                    (ParOperand::IntLit(0), ParOperand::Reg(b)) => Some(b.clone()),
                    _ => None,
                };
                inner_env.index_exprs.insert(
                    idx_var.clone(),
                    IndexExpr::InnerLoopVar {
                        var: idx_var.clone(),
                        bound: bound_reg,
                    },
                );
                verify_stmts(
                    body,
                    ret_ty,
                    sigs,
                    &mut inner_env,
                    counters,
                    par_mut_accesses,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
            }
            ParStmt::ParFor {
                line,
                idx_var,
                start,
                end,
                body,
            } => {
                check_operand_usize(*line, start, env, arm_capture, outer_vars_at_arm_entry)?;
                check_operand_usize(*line, end, env, arm_capture, outer_vars_at_arm_entry)?;

                let mut loop_env = env.clone();
                loop_env.par_depth += 1;
                loop_env.active_par_vars.push(idx_var.clone());
                loop_env
                    .types
                    .insert(idx_var.clone(), ParType::Scalar(ParScalar::Usize));
                loop_env.index_exprs.insert(
                    idx_var.clone(),
                    IndexExpr::Affine {
                        par_var: idx_var.clone(),
                        scale: 1,
                        const_off: 0,
                        sym_off: None,
                    },
                );

                let mut local_accesses: Vec<MutAccessRecord> = Vec::new();
                verify_stmts(
                    body,
                    ret_ty,
                    sigs,
                    &mut loop_env,
                    counters,
                    &mut local_accesses,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;

                // Prove every `mut<T>` written inside `par_for %idx_var` has provably injective
                // and pairwise-disjoint accesses across distinct iterations of `%idx_var`!
                verify_par_for_disjointness(&env.func_name, idx_var, &local_accesses)?;

                // Propagate accesses upward if nested inside an outer `par_for`.
                if !env.active_par_vars.is_empty() {
                    par_mut_accesses.extend(local_accesses);
                }
                counters.par_for_verified += 1;
            }
            ParStmt::WhileLt { line, a, b, body } => {
                check_cmp_operands(*line, a, b, env, arm_capture, outer_vars_at_arm_entry)?;
                let mut inner_env = env.clone();
                verify_stmts(
                    body,
                    ret_ty,
                    sigs,
                    &mut inner_env,
                    counters,
                    par_mut_accesses,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
            }
            ParStmt::IfCond {
                line,
                cond,
                then_body,
                else_body,
            } => {
                check_operand_scalar(
                    *line,
                    cond,
                    ParScalar::Bool,
                    env,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
                let mut then_env = env.clone();
                verify_stmts(
                    then_body,
                    ret_ty,
                    sigs,
                    &mut then_env,
                    counters,
                    par_mut_accesses,
                    arm_capture,
                    outer_vars_at_arm_entry,
                )?;
                if !else_body.is_empty() {
                    let mut else_env = env.clone();
                    verify_stmts(
                        else_body,
                        ret_ty,
                        sigs,
                        &mut else_env,
                        counters,
                        par_mut_accesses,
                        arm_capture,
                        outer_vars_at_arm_entry,
                    )?;
                }
            }
            ParStmt::ParJoin {
                line: _,
                left_body,
                right_body,
            } => {
                let outer_vars: HashSet<String> = env.mutable_vars.clone();

                let mut left_env = env.clone();
                left_env.par_depth += 1;
                let mut left_cap = Some(ArmCaptureSummary::default());
                let mut left_accesses = Vec::new();
                verify_stmts(
                    left_body,
                    ret_ty,
                    sigs,
                    &mut left_env,
                    counters,
                    &mut left_accesses,
                    &mut left_cap,
                    &outer_vars,
                )?;

                let mut right_env = env.clone();
                right_env.par_depth += 1;
                let mut right_cap = Some(ArmCaptureSummary::default());
                let mut right_accesses = Vec::new();
                verify_stmts(
                    right_body,
                    ret_ty,
                    sigs,
                    &mut right_env,
                    counters,
                    &mut right_accesses,
                    &mut right_cap,
                    &outer_vars,
                )?;

                let lc = left_cap.unwrap();
                let rc = right_cap.unwrap();

                // 1. Check disjointness of ALL `mut<T>` slices captured by left vs right arm!
                for (l_reg, l_lin, l_line) in &lc.mut_slices {
                    for (r_reg, r_lin, r_line) in &rc.mut_slices {
                        if !l_lin.is_disjoint_from(r_lin) {
                            return Err(race_err(
                                &env.func_name,
                                (*l_line).max(*r_line),
                                DataRaceKind::SharedMutInParJoin,
                                format!(
                                    "DATA RACE: both arms of `par_join` capture overlapping mutable slice (`%{l_reg}` on line {l_line} and `%{r_reg}` on line {r_line}, root `%{}`)",
                                    l_lin.root_param
                                ),
                                format!(
                                    "Partition `%{}` with `split_mut %{} %mid -> %left %right` before `par_join` and pass `%left` and `%right` to separate arms.",
                                    l_lin.root_param, l_lin.root_param
                                ),
                                Some(format!(
                                    "split_mut %{} %mid -> %left %right\npar_join\n  // use %left\n||\n  // use %right\nend",
                                    l_lin.root_param
                                )),
                            ));
                        }
                    }
                }

                // 2. Check outer mutable `var` races between left and right arm!
                for (v, &l_line) in &lc.outer_vars_written {
                    if let Some(&r_line) = rc
                        .outer_vars_written
                        .get(v)
                        .or_else(|| rc.outer_vars_read.get(v))
                    {
                        return Err(race_err(
                            &env.func_name,
                            l_line.max(r_line),
                            DataRaceKind::SharedVarMutation,
                            format!(
                                "DATA RACE: outer `var %{v}` is mutated in left arm (line {l_line}) and concurrently accessed in right arm (line {r_line}) of `par_join`"
                            ),
                            format!(
                                "Use distinct `var` slots per arm, or use `atomic<u64>` for shared updates to `%{v}`."
                            ),
                            None,
                        ));
                    }
                }
                for (v, &r_line) in &rc.outer_vars_written {
                    if let Some(&l_line) = lc.outer_vars_read.get(v) {
                        return Err(race_err(
                            &env.func_name,
                            l_line.max(r_line),
                            DataRaceKind::SharedVarMutation,
                            format!(
                                "DATA RACE: outer `var %{v}` is read in left arm (line {l_line}) and concurrently mutated in right arm (line {r_line}) of `par_join`"
                            ),
                            format!(
                                "Use distinct `var` slots per arm, or use `atomic<u64>` for shared updates to `%{v}`."
                            ),
                            None,
                        ));
                    }
                }

                // Propagate nested captures upward to any enclosing `par_join` or `par_for`.
                if let Some(ref mut outer_cap) = arm_capture {
                    outer_cap.mut_slices.extend(lc.mut_slices);
                    outer_cap.mut_slices.extend(rc.mut_slices);
                    for (v, ln) in lc
                        .outer_vars_written
                        .into_iter()
                        .chain(rc.outer_vars_written)
                    {
                        if outer_vars_at_arm_entry.contains(&v) {
                            outer_cap.outer_vars_written.entry(v).or_insert(ln);
                        }
                    }
                    for (v, ln) in lc.outer_vars_read.into_iter().chain(rc.outer_vars_read) {
                        if outer_vars_at_arm_entry.contains(&v) {
                            outer_cap.outer_vars_read.entry(v).or_insert(ln);
                        }
                    }
                }
                if !env.active_par_vars.is_empty() {
                    par_mut_accesses.extend(left_accesses);
                    par_mut_accesses.extend(right_accesses);
                }

                counters.par_join_verified += 1;
            }
            ParStmt::Ret { line, val } => match (ret_ty, val) {
                (ParType::Void, None) => {}
                (ParType::Scalar(rt), Some(op)) => {
                    check_operand_scalar(*line, op, rt, env, arm_capture, outer_vars_at_arm_entry)?;
                }
                (ParType::Void, Some(_)) => {
                    return Err(type_err(
                        &env.func_name,
                        *line,
                        "`void` function cannot return a value".to_string(),
                    ));
                }
                (rt, None) => {
                    return Err(type_err(
                        &env.func_name,
                        *line,
                        format!(
                            "function returning `{}` must return a value",
                            rt.display_name()
                        ),
                    ));
                }
                _ => {}
            },
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_rhs(
    line: usize,
    dst_ty: ParScalar,
    rhs: &ParRhs,
    ret_ty: ParType,
    sigs: &HashMap<String, (&[ParParam], ParType)>,
    env: &mut VerifyEnv,
    counters: &mut VerifyCounters,
    par_mut_accesses: &mut Vec<MutAccessRecord>,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) -> Result<IndexExpr, ParallelDiagnostic> {
    match rhs {
        ParRhs::Copy(op) => {
            check_operand_scalar(line, op, dst_ty, env, arm_capture, outer_vars_at_arm_entry)?;
            Ok(eval_operand_index_expr(op, env))
        }
        ParRhs::Len(slice) => {
            check_not_consumed(line, slice, env)?;
            if dst_ty != ParScalar::Usize {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`len` result must have type `usize`, got `{}`",
                        dst_ty.name()
                    ),
                ));
            }
            let Some(sty) = env.types.get(slice).copied() else {
                return Err(undef_err(&env.func_name, line, slice));
            };
            if !matches!(sty, ParType::RoSlice(_) | ParType::MutSlice(_)) {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`len` expects `ro<T>` or `mut<T>`, got `{}`",
                        sty.display_name()
                    ),
                ));
            }
            // Length of a slice is loop-invariant inside any inner loop.
            Ok(IndexExpr::Invariant(format!("len({slice})")))
        }
        ParRhs::Load { slice, index } => {
            check_not_consumed(line, slice, env)?;
            let Some(sty) = env.types.get(slice).copied() else {
                return Err(undef_err(&env.func_name, line, slice));
            };
            let (elem_ty, is_mut) = match sty {
                ParType::RoSlice(t) => (t, false),
                ParType::MutSlice(t) => (t, true),
                _ => {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!(
                            "`ld` target `%{slice}` has type `{}`, expected slice",
                            sty.display_name()
                        ),
                    ));
                }
            };
            if elem_ty != dst_ty {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`ld %{slice}` yields `{}`, but binding declared `{}`",
                        elem_ty.name(),
                        dst_ty.name()
                    ),
                ));
            }
            check_operand_usize(line, index, env, arm_capture, outer_vars_at_arm_entry)?;

            if is_mut {
                let lineage = env
                    .lineages
                    .get(slice)
                    .cloned()
                    .unwrap_or_else(|| SliceLineage::root(slice));
                if !env.active_par_vars.is_empty() {
                    let idx_expr = eval_operand_index_expr(index, env);
                    par_mut_accesses.push(MutAccessRecord {
                        slice_reg: slice.clone(),
                        lineage: lineage.clone(),
                        is_write: false,
                        idx_expr,
                        line,
                    });
                }
                if let Some(ref mut cap) = arm_capture {
                    cap.mut_slices.push((slice.clone(), lineage, line));
                }
            }
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::BinAlu { op, a, b } => {
            if !dst_ty.is_numeric() && !matches!(op, ParBinOp::And | ParBinOp::Or | ParBinOp::Xor) {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!("binary op `{op:?}` invalid for type `{}`", dst_ty.name()),
                ));
            }
            check_operand_scalar(line, a, dst_ty, env, arm_capture, outer_vars_at_arm_entry)?;
            check_operand_scalar(line, b, dst_ty, env, arm_capture, outer_vars_at_arm_entry)?;
            let ea = eval_operand_index_expr(a, env);
            let eb = eval_operand_index_expr(b, env);
            Ok(combine_index_expr(*op, ea, eb))
        }
        ParRhs::UnaryAlu { op, a } => {
            check_operand_scalar(line, a, dst_ty, env, arm_capture, outer_vars_at_arm_entry)?;
            let _ = op;
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::Cast { ty, a } => {
            if *ty != dst_ty {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`cast {}` does not match binding type `{}`",
                        ty.name(),
                        dst_ty.name()
                    ),
                ));
            }
            check_any_scalar_operand(line, a, env, arm_capture, outer_vars_at_arm_entry)?;
            if *ty == ParScalar::Usize {
                Ok(eval_operand_index_expr(a, env))
            } else {
                Ok(IndexExpr::NonInjective)
            }
        }
        ParRhs::Fma { a, b, c } => {
            if !dst_ty.is_float() {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`fma` requires floating-point type, got `{}`",
                        dst_ty.name()
                    ),
                ));
            }
            check_operand_scalar(line, a, dst_ty, env, arm_capture, outer_vars_at_arm_entry)?;
            check_operand_scalar(line, b, dst_ty, env, arm_capture, outer_vars_at_arm_entry)?;
            check_operand_scalar(line, c, dst_ty, env, arm_capture, outer_vars_at_arm_entry)?;
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::Select {
            cond,
            then_val,
            else_val,
        } => {
            check_operand_scalar(
                line,
                cond,
                ParScalar::Bool,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            check_operand_scalar(
                line,
                then_val,
                dst_ty,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            check_operand_scalar(
                line,
                else_val,
                dst_ty,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::Cmp { op: _, a, b } => {
            if dst_ty != ParScalar::Bool {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "comparison result must have type `bool`, got `{}`",
                        dst_ty.name()
                    ),
                ));
            }
            check_cmp_operands(line, a, b, env, arm_capture, outer_vars_at_arm_entry)?;
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::Call { callee, args } => {
            let cal_ret = verify_call(
                line,
                callee,
                args,
                sigs,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            if cal_ret != ParType::Scalar(dst_ty) {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`call {callee}` returns `{}`, but binding expects `{}`",
                        cal_ret.display_name(),
                        dst_ty.name()
                    ),
                ));
            }
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::AtomicLoad { atom, order: _ } => {
            let elem_ty = check_atomic_reg(line, atom, env)?;
            if dst_ty != elem_ty {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`atomic_load %{atom}` yields `{}`, but binding expects `{}`",
                        elem_ty.name(),
                        dst_ty.name()
                    ),
                ));
            }
            counters.atomic_ops_verified += 1;
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::AtomicRmw {
            op: _,
            atom,
            val,
            order: _,
        } => {
            let elem_ty = check_atomic_reg(line, atom, env)?;
            if dst_ty != elem_ty {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "atomic RMW on `%{atom}` yields `{}`, but binding expects `{}`",
                        elem_ty.name(),
                        dst_ty.name()
                    ),
                ));
            }
            check_operand_scalar(
                line,
                val,
                elem_ty,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            counters.atomic_ops_verified += 1;
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::AtomicCas {
            atom,
            expected,
            desired,
            order: _,
        } => {
            let elem_ty = check_atomic_reg(line, atom, env)?;
            if dst_ty != ParScalar::Bool && dst_ty != elem_ty {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`atomic_cas %{atom}` result must be `bool` or `{}`, got `{}`",
                        elem_ty.name(),
                        dst_ty.name()
                    ),
                ));
            }
            check_operand_scalar(
                line,
                expected,
                elem_ty,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            check_operand_scalar(
                line,
                desired,
                elem_ty,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            counters.atomic_ops_verified += 1;
            Ok(IndexExpr::NonInjective)
        }
        ParRhs::ParReduce {
            op,
            init,
            start,
            end,
            idx_var,
            body,
            yield_val,
        } => {
            if !dst_ty.is_numeric() {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "`par_reduce` requires numeric accumulator type, got `{}`",
                        dst_ty.name()
                    ),
                ));
            }
            if dst_ty.is_float()
                && matches!(op, ParReduceOp::And | ParReduceOp::Or | ParReduceOp::Xor)
            {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "bitwise `par_reduce {:?}` is not valid for float `{}`",
                        op,
                        dst_ty.name()
                    ),
                ));
            }
            check_operand_scalar(
                line,
                init,
                dst_ty,
                env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            check_operand_usize(line, start, env, arm_capture, outer_vars_at_arm_entry)?;
            check_operand_usize(line, end, env, arm_capture, outer_vars_at_arm_entry)?;

            let mut red_env = env.clone();
            red_env.par_depth += 1;
            red_env.in_par_reduce = true;
            red_env.active_par_vars.push(idx_var.clone());
            red_env
                .types
                .insert(idx_var.clone(), ParType::Scalar(ParScalar::Usize));
            red_env.index_exprs.insert(
                idx_var.clone(),
                IndexExpr::Affine {
                    par_var: idx_var.clone(),
                    scale: 1,
                    const_off: 0,
                    sym_off: None,
                },
            );

            let mut red_accesses = Vec::new();
            verify_stmts(
                body,
                ret_ty,
                sigs,
                &mut red_env,
                counters,
                &mut red_accesses,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;
            check_operand_scalar(
                line,
                yield_val,
                dst_ty,
                &red_env,
                arm_capture,
                outer_vars_at_arm_entry,
            )?;

            counters.par_reduce_verified += 1;
            Ok(IndexExpr::NonInjective)
        }
    }
}

fn verify_call(
    line: usize,
    callee: &str,
    args: &[ParOperand],
    sigs: &HashMap<String, (&[ParParam], ParType)>,
    env: &VerifyEnv,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) -> Result<ParType, ParallelDiagnostic> {
    let Some(&(params, ret_ty)) = sigs.get(callee) else {
        return Err(verifier_err(
            "E2002",
            &env.func_name,
            line,
            format!("undefined function `{callee}`"),
            "Define the callee in this module before calling it.",
        ));
    };
    if args.len() != params.len() {
        return Err(type_err(
            &env.func_name,
            line,
            format!(
                "`call {callee}` expected {} arguments, got {}",
                params.len(),
                args.len()
            ),
        ));
    }

    // Track `mut<T>` arguments to detect linear aliasing across call arguments (`E3002`).
    let mut call_mut_lineages: Vec<(String, SliceLineage)> = Vec::new();
    let mut call_ro_regs: Vec<String> = Vec::new();

    for (arg, param) in args.iter().zip(params.iter()) {
        match param.ty {
            ParType::Scalar(s) => {
                check_operand_scalar(line, arg, s, env, arm_capture, outer_vars_at_arm_entry)?;
            }
            ParType::RoSlice(elem) => {
                let ParOperand::Reg(r) = arg else {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!("argument for `%{}` must be a slice register", param.name),
                    ));
                };
                check_not_consumed(line, r, env)?;
                let Some(actual) = env.types.get(r).copied() else {
                    return Err(undef_err(&env.func_name, line, r));
                };
                if actual != ParType::RoSlice(elem) && actual != ParType::MutSlice(elem) {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!(
                            "`call {callee}` param `%{}` expects `ro<{}>`, got `{}`",
                            param.name,
                            elem.name(),
                            actual.display_name()
                        ),
                    ));
                }
                if actual == ParType::MutSlice(elem) {
                    let lin = env
                        .lineages
                        .get(r)
                        .cloned()
                        .unwrap_or_else(|| SliceLineage::root(r));
                    if let Some(ref mut cap) = arm_capture {
                        cap.mut_slices.push((r.clone(), lin, line));
                    }
                }
                call_ro_regs.push(r.clone());
            }
            ParType::MutSlice(elem) => {
                let ParOperand::Reg(r) = arg else {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!(
                            "argument for `%{}` must be a `mut<{}>` register",
                            param.name,
                            elem.name()
                        ),
                    ));
                };
                check_not_consumed(line, r, env)?;
                let Some(actual) = env.types.get(r).copied() else {
                    return Err(undef_err(&env.func_name, line, r));
                };
                if actual != ParType::MutSlice(elem) {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!(
                            "`call {callee}` param `%{}` expects `mut<{}>`, got `{}`",
                            param.name,
                            elem.name(),
                            actual.display_name()
                        ),
                    ));
                }
                // Passing an unpartitioned outer `mut<T>` to a `call` inside `par_for`/`par_reduce`
                // allows arbitrary overlapping writes across iterations -> DATA RACE (`E3007`)!
                if !env.active_par_vars.is_empty() {
                    return Err(race_err(
                        &env.func_name,
                        line,
                        DataRaceKind::UnpartitionedMutSliceCapture,
                        format!(
                            "DATA RACE: `call {callee}` captures shared `mut<{}>` slice `%{r}` inside parallel loop",
                            elem.name()
                        ),
                        format!(
                            "Either inline loop-indexed writes `st %{r} %i %val` directly, or partition `%{r}` with `split_mut` and invoke `call {callee}` inside `par_join`."
                        ),
                        None,
                    ));
                }
                let lin = env
                    .lineages
                    .get(r)
                    .cloned()
                    .unwrap_or_else(|| SliceLineage::root(r));
                for (prev_r, prev_lin) in &call_mut_lineages {
                    if !lin.is_disjoint_from(prev_lin) {
                        return Err(verifier_err(
                            "E3002",
                            &env.func_name,
                            line,
                            format!(
                                "LINEAR ALIAS VIOLATION: `call {callee}` passes overlapping mutable slices `%{prev_r}` and `%{r}`"
                            ),
                            "Partition with `split_mut` before passing two `mut<T>` arguments.",
                        ));
                    }
                }
                call_mut_lineages.push((r.clone(), lin.clone()));
                if let Some(ref mut cap) = arm_capture {
                    cap.mut_slices.push((r.clone(), lin, line));
                }
            }
            ParType::AtomicU32 | ParType::AtomicU64 => {
                let ParOperand::Reg(r) = arg else {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!(
                            "argument for `%{}` must be an `{}` register",
                            param.name,
                            param.ty.display_name()
                        ),
                    ));
                };
                let Some(actual) = env.types.get(r).copied() else {
                    return Err(undef_err(&env.func_name, line, r));
                };
                if actual != param.ty {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!(
                            "`call {callee}` param `%{}` expects `{}`, got `{}`",
                            param.name,
                            param.ty.display_name(),
                            actual.display_name()
                        ),
                    ));
                }
            }
            ParType::Void => {}
        }
    }

    // Check mut + ro aliasing on the same root slice in a single call.
    for (mr, mlin) in &call_mut_lineages {
        for rr in &call_ro_regs {
            if let Some(rlin) = env.lineages.get(rr) {
                if !mlin.is_disjoint_from(rlin) {
                    return Err(verifier_err(
                        "E3002",
                        &env.func_name,
                        line,
                        format!(
                            "LINEAR ALIAS VIOLATION: `call {callee}` aliases mutable slice `%{mr}` with `%{rr}`"
                        ),
                        "Do not pass the same `mut<T>` slice as both mutable and read-only.",
                    ));
                }
            }
        }
    }

    Ok(ret_ty)
}

/// Verifies that every `mut<T>` slice written inside `par_for %par_var` is accessed exclusively
/// via provably injective, pairwise-disjoint indices across distinct parallel iterations.
fn verify_par_for_disjointness(
    func_name: &str,
    par_var: &str,
    accesses: &[MutAccessRecord],
) -> Result<(), ParallelDiagnostic> {
    // Group accesses by root mutable slice (any two slices with the same `root_param` could
    // overlap unless their lineages are disjoint).
    let mut by_root: BTreeMap<&str, Vec<&MutAccessRecord>> = BTreeMap::new();
    for rec in accesses {
        by_root
            .entry(&rec.lineage.root_param)
            .or_default()
            .push(rec);
    }

    for group in by_root.values() {
        let has_write = group.iter().any(|r| r.is_write);
        if !has_write {
            // Pure reads on a `mut<T>` slice during `par_for` cannot race.
            continue;
        }

        // Every write MUST have an injective index expression in `par_var`.
        for rec in group {
            if rec.is_write && !rec.idx_expr.is_injective_in(par_var) {
                return Err(race_err(
                    func_name,
                    rec.line,
                    DataRaceKind::NonInjectiveParallelStore,
                    format!(
                        "DATA RACE: `st %{}` inside `par_for %{par_var}` uses a loop-invariant or non-injective index (multiple threads may write the same element)",
                        rec.slice_reg
                    ),
                    format!(
                        "Index `%{}` by an injective function of `%{par_var}` (e.g. `st %{} %{par_var} %val` or `k * %{par_var} + r`), or switch to `par_reduce` / `atomic<u64>`.",
                        rec.slice_reg, rec.slice_reg
                    ),
                    Some(format!("st %{} %{par_var} %val", rec.slice_reg)),
                ));
            }
        }

        // Check every pair `(a, b)` where at least one is a write and lineages overlap:
        // their index expressions MUST be provably disjoint across distinct `par_var` iterations!
        for i in 0..group.len() {
            for j in i..group.len() {
                let a = group[i];
                let b = group[j];
                if !a.is_write && !b.is_write {
                    continue;
                }
                if a.lineage.is_disjoint_from(&b.lineage) {
                    continue;
                }
                if !a.idx_expr.is_disjoint_across_iters(&b.idx_expr, par_var) {
                    return Err(race_err(
                        func_name,
                        a.line.max(b.line),
                        DataRaceKind::OverlappingMutSliceAccess,
                        format!(
                            "DATA RACE: overlapping accesses to mutable slice `%{}` inside `par_for %{par_var}` (lines {} and {} may collide across threads)",
                            a.slice_reg, a.line, b.line
                        ),
                        format!(
                            "Ensure all reads and writes to `%{}` inside `par_for %{par_var}` access strictly disjoint per-iteration indices, or read from a separate `ro<T>` input slice.",
                            a.slice_reg
                        ),
                        None,
                    ));
                }
            }
        }
    }

    Ok(())
}

fn eval_operand_index_expr(op: &ParOperand, env: &VerifyEnv) -> IndexExpr {
    match op {
        ParOperand::IntLit(v) => IndexExpr::Const(*v),
        ParOperand::Reg(r) => env
            .index_exprs
            .get(r)
            .cloned()
            .unwrap_or(IndexExpr::NonInjective),
        ParOperand::FloatLit(_) | ParOperand::BoolLit(_) => IndexExpr::NonInjective,
    }
}

fn combine_index_expr(op: ParBinOp, a: IndexExpr, b: IndexExpr) -> IndexExpr {
    use IndexExpr::*;
    match op {
        ParBinOp::Add => match (a, b) {
            (Const(x), Const(y)) => x.checked_add(y).map_or(NonInjective, Const),
            (
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off,
                },
                Const(c),
            )
            | (
                Const(c),
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off,
                },
            ) => const_off.checked_add(c).map_or(NonInjective, |co| Affine {
                par_var,
                scale,
                const_off: co,
                sym_off,
            }),
            (
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off: None,
                },
                Invariant(s),
            )
            | (
                Invariant(s),
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off: None,
                },
            ) => Affine {
                par_var,
                scale,
                const_off,
                sym_off: Some(s),
            },
            (
                ParMulSym { par_var, stride },
                InnerLoopVar {
                    var,
                    bound: Some(bound),
                },
            )
            | (
                InnerLoopVar {
                    var,
                    bound: Some(bound),
                },
                ParMulSym { par_var, stride },
            ) if stride == bound => RowMajor2D {
                par_var,
                stride,
                inner_var: var,
            },
            _ => NonInjective,
        },
        ParBinOp::Sub => match (a, b) {
            (Const(x), Const(y)) => x.checked_sub(y).map_or(NonInjective, Const),
            (
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off,
                },
                Const(c),
            ) => const_off.checked_sub(c).map_or(NonInjective, |co| Affine {
                par_var,
                scale,
                const_off: co,
                sym_off,
            }),
            (
                Const(c),
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off: None,
                },
            ) => match (scale.checked_neg(), c.checked_sub(const_off)) {
                (Some(ns), Some(nc)) => Affine {
                    par_var,
                    scale: ns,
                    const_off: nc,
                    sym_off: None,
                },
                _ => NonInjective,
            },
            (
                Invariant(s),
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off: None,
                },
            ) => match (scale.checked_neg(), const_off.checked_neg()) {
                (Some(ns), Some(nc)) => Affine {
                    par_var,
                    scale: ns,
                    const_off: nc,
                    sym_off: Some(s),
                },
                _ => NonInjective,
            },
            _ => NonInjective,
        },
        ParBinOp::Mul => match (a, b) {
            (Const(x), Const(y)) => x.checked_mul(y).map_or(NonInjective, Const),
            (
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off: None,
                },
                Const(k),
            )
            | (
                Const(k),
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off: None,
                },
            ) if k != 0 => match (scale.checked_mul(k), const_off.checked_mul(k)) {
                (Some(ns), Some(nc)) => Affine {
                    par_var,
                    scale: ns,
                    const_off: nc,
                    sym_off: None,
                },
                _ => NonInjective,
            },
            (
                Affine {
                    par_var,
                    scale: 1,
                    const_off: 0,
                    sym_off: None,
                },
                Invariant(s),
            )
            | (
                Invariant(s),
                Affine {
                    par_var,
                    scale: 1,
                    const_off: 0,
                    sym_off: None,
                },
            ) => ParMulSym { par_var, stride: s },
            _ => NonInjective,
        },
        ParBinOp::Shl => match (a, b) {
            (
                Affine {
                    par_var,
                    scale,
                    const_off,
                    sym_off: None,
                },
                Const(k),
            ) if (0..63).contains(&k) => {
                let factor = 1i128 << (k as u32);
                match (scale.checked_mul(factor), const_off.checked_mul(factor)) {
                    (Some(ns), Some(nc)) => Affine {
                        par_var,
                        scale: ns,
                        const_off: nc,
                        sym_off: None,
                    },
                    _ => NonInjective,
                }
            }
            _ => NonInjective,
        },
        // `shr`, `div`, `rem`, `and`, `or`, `xor`, `min`, `max` are non-injective in general.
        _ => NonInjective,
    }
}

fn check_not_consumed(line: usize, reg: &str, env: &VerifyEnv) -> Result<(), ParallelDiagnostic> {
    if env.consumed_splits.contains(reg) {
        return Err(verifier_err(
            "E3002",
            &env.func_name,
            line,
            format!(
                "LINEAR ALIAS VIOLATION: slice `%{reg}` was consumed by `split_mut` and cannot be reused"
            ),
            "Use the disjoint output slices produced by `split_mut` instead.",
        ));
    }
    Ok(())
}

fn check_atomic_reg(
    line: usize,
    atom: &str,
    env: &VerifyEnv,
) -> Result<ParScalar, ParallelDiagnostic> {
    let Some(ty) = env.types.get(atom).copied() else {
        return Err(undef_err(&env.func_name, line, atom));
    };
    ty.atomic_scalar().ok_or_else(|| {
        type_err(
            &env.func_name,
            line,
            format!(
                "atomic operation target `%{atom}` has type `{}`, expected `atomic<u32>` or `atomic<u64>`",
                ty.display_name()
            ),
        )
    })
}

fn record_var_read(
    line: usize,
    reg: &str,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) {
    if let Some(ref mut cap) = arm_capture {
        if outer_vars_at_arm_entry.contains(reg) {
            cap.outer_vars_read.entry(reg.to_string()).or_insert(line);
        }
    }
}

fn check_operand_usize(
    line: usize,
    op: &ParOperand,
    env: &VerifyEnv,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) -> Result<(), ParallelDiagnostic> {
    check_operand_scalar(
        line,
        op,
        ParScalar::Usize,
        env,
        arm_capture,
        outer_vars_at_arm_entry,
    )
}

fn check_operand_scalar(
    line: usize,
    op: &ParOperand,
    expected: ParScalar,
    env: &VerifyEnv,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) -> Result<(), ParallelDiagnostic> {
    match op {
        ParOperand::Reg(r) => {
            let Some(ty) = env.types.get(r).copied() else {
                return Err(undef_err(&env.func_name, line, r));
            };
            if ty != ParType::Scalar(expected) {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "register `%{r}` has type `{}`, expected `{}`",
                        ty.display_name(),
                        expected.name()
                    ),
                ));
            }
            record_var_read(line, r, arm_capture, outer_vars_at_arm_entry);
            Ok(())
        }
        ParOperand::IntLit(v) => {
            if expected.is_integer() {
                if expected.is_unsigned_int() && *v < 0 {
                    return Err(type_err(
                        &env.func_name,
                        line,
                        format!(
                            "negative literal `{v}` cannot be used as `{}`",
                            expected.name()
                        ),
                    ));
                }
                Ok(())
            } else if expected.is_float() {
                Ok(())
            } else {
                Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "integer literal `{v}` cannot be used as `{}`",
                        expected.name()
                    ),
                ))
            }
        }
        ParOperand::FloatLit(v) => {
            if expected.is_float() {
                Ok(())
            } else {
                Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "float literal `{v}` cannot be used as `{}`",
                        expected.name()
                    ),
                ))
            }
        }
        ParOperand::BoolLit(b) => {
            if expected == ParScalar::Bool {
                Ok(())
            } else {
                Err(type_err(
                    &env.func_name,
                    line,
                    format!("bool literal `{b}` cannot be used as `{}`", expected.name()),
                ))
            }
        }
    }
}

fn check_any_scalar_operand(
    line: usize,
    op: &ParOperand,
    env: &VerifyEnv,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) -> Result<Option<ParScalar>, ParallelDiagnostic> {
    match op {
        ParOperand::Reg(r) => {
            let Some(ty) = env.types.get(r).copied() else {
                return Err(undef_err(&env.func_name, line, r));
            };
            let ParType::Scalar(s) = ty else {
                return Err(type_err(
                    &env.func_name,
                    line,
                    format!(
                        "expected scalar register for `%{r}`, got `{}`",
                        ty.display_name()
                    ),
                ));
            };
            record_var_read(line, r, arm_capture, outer_vars_at_arm_entry);
            Ok(Some(s))
        }
        ParOperand::BoolLit(_) => Ok(Some(ParScalar::Bool)),
        ParOperand::IntLit(_) | ParOperand::FloatLit(_) => Ok(None),
    }
}

fn check_cmp_operands(
    line: usize,
    a: &ParOperand,
    b: &ParOperand,
    env: &VerifyEnv,
    arm_capture: &mut Option<ArmCaptureSummary>,
    outer_vars_at_arm_entry: &HashSet<String>,
) -> Result<(), ParallelDiagnostic> {
    let ta = check_any_scalar_operand(line, a, env, arm_capture, outer_vars_at_arm_entry)?;
    let tb = check_any_scalar_operand(line, b, env, arm_capture, outer_vars_at_arm_entry)?;
    match (ta, tb) {
        (Some(sa), Some(sb)) if sa != sb => Err(type_err(
            &env.func_name,
            line,
            format!(
                "comparison operand type mismatch: `{}` vs `{}`",
                sa.name(),
                sb.name()
            ),
        )),
        (Some(sa), None) => {
            check_operand_scalar(line, b, sa, env, arm_capture, outer_vars_at_arm_entry)
        }
        (None, Some(sb)) => {
            check_operand_scalar(line, a, sb, env, arm_capture, outer_vars_at_arm_entry)
        }
        _ => Ok(()),
    }
}

fn verifier_err(
    code: &'static str,
    func: &str,
    line: usize,
    message: impl Into<String>,
    hint: impl Into<String>,
) -> ParallelDiagnostic {
    ParallelDiagnostic {
        code,
        phase: "parallel_verifier",
        func: Some(func.to_string().into_boxed_str()),
        line,
        race_kind: None,
        message: message.into().into_boxed_str(),
        hint: hint.into().into_boxed_str(),
        fix_template: None,
    }
}

fn undef_err(func: &str, line: usize, reg: &str) -> ParallelDiagnostic {
    verifier_err(
        "E2002",
        func,
        line,
        format!("undefined register `%{reg}`"),
        format!(
            "Bind `%{reg}` as a parameter, SSA instruction, `var`, `split_mut`, or loop variable before use."
        ),
    )
}

fn type_err(func: &str, line: usize, msg: String) -> ParallelDiagnostic {
    verifier_err(
        "E2001",
        func,
        line,
        msg,
        "Ensure operand types match the declared `!N2` instruction signature.",
    )
}

fn race_err(
    func: &str,
    line: usize,
    kind: DataRaceKind,
    message: String,
    hint: String,
    fix_template: Option<String>,
) -> ParallelDiagnostic {
    ParallelDiagnostic {
        code: "E3007",
        phase: "parallel_verifier",
        func: Some(func.to_string().into_boxed_str()),
        line,
        race_kind: Some(kind),
        message: message.into_boxed_str(),
        hint: hint.into_boxed_str(),
        fix_template: fix_template.map(String::into_boxed_str),
    }
}

/// Helper used by native codegen: collects all free variable register names referenced in `stmts`
/// along with whether each variable is mutated by `set` inside `stmts`.
pub(crate) fn collect_referenced_regs(stmts: &[ParStmt]) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut used = BTreeSet::new();
    let mut mutated_vars = BTreeSet::new();
    let mut defined = BTreeSet::new();
    collect_stmts_regs(stmts, &mut defined, &mut used, &mut mutated_vars);
    (used, mutated_vars)
}

pub(crate) fn collect_operand_reg(
    op: &ParOperand,
    defined: &BTreeSet<String>,
    used: &mut BTreeSet<String>,
) {
    if let ParOperand::Reg(r) = op {
        if !defined.contains(r) {
            used.insert(r.clone());
        }
    }
}

fn collect_stmts_regs(
    stmts: &[ParStmt],
    defined: &mut BTreeSet<String>,
    used: &mut BTreeSet<String>,
    mutated_vars: &mut BTreeSet<String>,
) {
    for stmt in stmts {
        match stmt {
            ParStmt::Let { dst, rhs, .. } => {
                match rhs {
                    ParRhs::Copy(op) => collect_operand_reg(op, defined, used),
                    ParRhs::Len(s) => {
                        if !defined.contains(s) {
                            used.insert(s.clone());
                        }
                    }
                    ParRhs::Load { slice, index } => {
                        if !defined.contains(slice) {
                            used.insert(slice.clone());
                        }
                        collect_operand_reg(index, defined, used);
                    }
                    ParRhs::BinAlu { a, b, .. } | ParRhs::Cmp { a, b, .. } => {
                        collect_operand_reg(a, defined, used);
                        collect_operand_reg(b, defined, used);
                    }
                    ParRhs::UnaryAlu { a, .. } | ParRhs::Cast { a, .. } => {
                        collect_operand_reg(a, defined, used);
                    }
                    ParRhs::Fma { a, b, c } => {
                        collect_operand_reg(a, defined, used);
                        collect_operand_reg(b, defined, used);
                        collect_operand_reg(c, defined, used);
                    }
                    ParRhs::Select {
                        cond,
                        then_val,
                        else_val,
                    } => {
                        collect_operand_reg(cond, defined, used);
                        collect_operand_reg(then_val, defined, used);
                        collect_operand_reg(else_val, defined, used);
                    }
                    ParRhs::Call { args, .. } => {
                        for a in args {
                            collect_operand_reg(a, defined, used);
                        }
                    }
                    ParRhs::AtomicLoad { atom, .. } => {
                        if !defined.contains(atom) {
                            used.insert(atom.clone());
                        }
                    }
                    ParRhs::AtomicRmw { atom, val, .. } => {
                        if !defined.contains(atom) {
                            used.insert(atom.clone());
                        }
                        collect_operand_reg(val, defined, used);
                    }
                    ParRhs::AtomicCas {
                        atom,
                        expected,
                        desired,
                        ..
                    } => {
                        if !defined.contains(atom) {
                            used.insert(atom.clone());
                        }
                        collect_operand_reg(expected, defined, used);
                        collect_operand_reg(desired, defined, used);
                    }
                    ParRhs::ParReduce {
                        init,
                        start,
                        end,
                        idx_var,
                        body,
                        yield_val,
                        ..
                    } => {
                        collect_operand_reg(init, defined, used);
                        collect_operand_reg(start, defined, used);
                        collect_operand_reg(end, defined, used);
                        let mut inner_def = defined.clone();
                        inner_def.insert(idx_var.clone());
                        collect_stmts_regs(body, &mut inner_def, used, mutated_vars);
                        collect_operand_reg(yield_val, &inner_def, used);
                    }
                }
                defined.insert(dst.clone());
            }
            ParStmt::Var { name, init, .. } => {
                collect_operand_reg(init, defined, used);
                defined.insert(name.clone());
            }
            ParStmt::Set { name, val, .. } => {
                if !defined.contains(name) {
                    used.insert(name.clone());
                    mutated_vars.insert(name.clone());
                }
                collect_operand_reg(val, defined, used);
            }
            ParStmt::Store {
                slice, index, val, ..
            } => {
                if !defined.contains(slice) {
                    used.insert(slice.clone());
                }
                collect_operand_reg(index, defined, used);
                collect_operand_reg(val, defined, used);
            }
            ParStmt::AtomicStore { atom, val, .. } | ParStmt::AtomicRmwVoid { atom, val, .. } => {
                if !defined.contains(atom) {
                    used.insert(atom.clone());
                }
                collect_operand_reg(val, defined, used);
            }
            ParStmt::Guard { a, b, .. } => {
                collect_operand_reg(a, defined, used);
                collect_operand_reg(b, defined, used);
            }
            ParStmt::SplitMut {
                src,
                mid,
                left,
                right,
                ..
            } => {
                if !defined.contains(src) {
                    used.insert(src.clone());
                }
                collect_operand_reg(mid, defined, used);
                defined.insert(left.clone());
                defined.insert(right.clone());
            }
            ParStmt::CallVoid { args, .. } => {
                for a in args {
                    collect_operand_reg(a, defined, used);
                }
            }
            ParStmt::ForRange {
                idx_var,
                start,
                end,
                body,
                ..
            }
            | ParStmt::ParFor {
                idx_var,
                start,
                end,
                body,
                ..
            } => {
                collect_operand_reg(start, defined, used);
                collect_operand_reg(end, defined, used);
                let mut inner_def = defined.clone();
                inner_def.insert(idx_var.clone());
                collect_stmts_regs(body, &mut inner_def, used, mutated_vars);
            }
            ParStmt::WhileLt { a, b, body, .. } => {
                collect_operand_reg(a, defined, used);
                collect_operand_reg(b, defined, used);
                let mut inner_def = defined.clone();
                collect_stmts_regs(body, &mut inner_def, used, mutated_vars);
            }
            ParStmt::IfCond {
                cond,
                then_body,
                else_body,
                ..
            } => {
                collect_operand_reg(cond, defined, used);
                let mut td = defined.clone();
                collect_stmts_regs(then_body, &mut td, used, mutated_vars);
                let mut ed = defined.clone();
                collect_stmts_regs(else_body, &mut ed, used, mutated_vars);
            }
            ParStmt::ParJoin {
                left_body,
                right_body,
                ..
            } => {
                let mut ld = defined.clone();
                collect_stmts_regs(left_body, &mut ld, used, mutated_vars);
                let mut rd = defined.clone();
                collect_stmts_regs(right_body, &mut rd, used, mutated_vars);
            }
            ParStmt::Ret { val, .. } => {
                if let Some(op) = val {
                    collect_operand_reg(op, defined, used);
                }
            }
        }
    }
}
