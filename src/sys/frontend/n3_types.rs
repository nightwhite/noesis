//! Noesis `!N3` Composite Type Desugaring Pass (`struct`, tagged `enum`, exhaustive `match`, `impl`).
//!
//! Zero-dependency compile-time desugaring pass that lowers high-level `!N3` composite types
//! into 100% pure canonical `!N3` source before [`super::n3::lower_n3_to_n2_with_map`] lowers
//! to `!N2`, Octagon formal verification (`verify_sys_module`), Tier-1 JIT (`JitModule`),
//! and Tier-2 LLVM (`compile_nir_llvm`).
//!
//! Supported features:
//! 1. **Structs (including arbitrarily nested structs & enum fields)**:
//!    `struct Point { x: i64, y: i64 }` (comma or newline separators), construction literals
//!    `Point { x: 10, y: 20 }` (including field shorthand `Point { x, y }`), field reads
//!    (`r.origin.y`), mutable `var` field writes & compound assignments (`p.x += 5`),
//!    scalarized function parameters (`r__origin__x: i64, ...`), and composite return values.
//! 2. **Tagged Enums (Algebraic Data Types / Sum Types)**:
//!    `enum OrderState { Pending, Paid(i64), Refunded(i64, i64), Cancelled }`,
//!    construction (`OrderState::Paid(500)`), scalarized parameters
//!    (`s__tag: i64, s__p0: i64, s__p1: i64`), and reassignment (`st = OrderState::Paid(100)`).
//! 3. **Compile-Time Exhaustive `match` (expression & statement forms)**:
//!    Verifies exhaustiveness on all enum variants when no wildcard `_` arm is present,
//!    rejecting missing variants, unknown variant names, duplicate arms, and wrong payload
//!    arities with structured [`FrontendError`] diagnostics.
//! 4. **`impl` Blocks**:
//!    Instance methods (`fn area(self) -> i64`, `fn scale(self, k: i64) -> i64`, mutable
//!    `var self`/`mut self` methods) and static associated functions (`Point::origin()`,
//!    plus explicit UFCS `OrderState::is_final(s)`), while keeping `!N3` built-in slice
//!    intrinsics (`buf.at`, `buf.at_ci`, `out.put`, `arr.swap`) completely untouched.

use std::collections::{HashMap, HashSet};

use super::{FrontendError, FrontendErrorKind};

/// Fast pre-check: returns `true` only if `!N3` source contains `struct`, `enum`, `impl`,
/// or `match` as a standalone keyword outside comments and string/char literals, so existing
/// pure `!N3` modules incur zero overhead and preserve exact line maps.
pub fn needs_composite_desugaring(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'"' || b == b'\'' {
            let q = b;
            i += 1;
            while i < bytes.len() && bytes[i] != q {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            i = (i + 1).min(bytes.len());
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if matches!(&src[start..i], "struct" | "enum" | "impl" | "match") {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

/// Desugars `!N3` composite types (`struct`, tagged `enum`, exhaustive `match`, `impl`)
/// into canonical pure `!N3` source.
pub fn desugar_n3_composite_types(src: &str) -> Result<String, FrontendError> {
    Ok(desugar_n3_composite_types_with_map(src)?.text)
}

/// Canonical rewritten N3 plus the original construct responsible for each line.
#[derive(Default)]
pub(super) struct CompositeRewrite {
    pub(super) text: String,
    pub(super) input_lines: Vec<usize>,
}

impl CompositeRewrite {
    pub(super) fn push(&mut self, line: &str, origin: usize) {
        self.text.push_str(line);
        self.text.push('\n');
        self.input_lines.push(origin);
    }
}

pub(super) fn desugar_n3_composite_types_with_map(
    src: &str,
) -> Result<CompositeRewrite, FrontendError> {
    desugar_n3_composite_types_without_stub_bodies(src, &HashSet::new(), &HashSet::new())
}

/// Lower with temporary extern signatures present for inference and validation,
/// but omit their synthetic bodies from the result. Names are supplied by the
/// parsed extern declarations, not extracted from rewritten text or line numbers.
pub(super) fn desugar_n3_composite_types_without_stub_bodies(
    src: &str,
    stub_names: &HashSet<String>,
    container_writes: &HashSet<&'static str>,
) -> Result<CompositeRewrite, FrontendError> {
    let toks = tokenize(src)?;
    let module = Parser::new(toks).parse_module()?;
    let types = TypeRegistry::build(&module)?;
    let fns = FnRegistry::build(&module, &types, stub_names, container_writes)?;
    let mut lowerer = ModuleLowerer::new(&types, &fns);
    lowerer.lower_module(&module, stub_names)
}

// ============================================================================
// Lexer
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident(String),
    Int(u64),
    Float(String),
    Char(u8),
    Str(Vec<u8>),
    Op(String),
    Nl,
    Eof,
}

#[derive(Debug, Clone)]
struct Tok {
    kind: TokKind,
    line: usize,
}

fn decode_escapes(raw: &str, line: usize) -> Result<Vec<u8>, FrontendError> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 >= bytes.len() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    "unterminated escape sequence in literal",
                ));
            }
            let esc = match bytes[i + 1] {
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'0' => 0u8,
                b'\\' => b'\\',
                b'"' => b'"',
                b'\'' => b'\'',
                other => other,
            };
            out.push(esc);
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn encode_str_literal(bs: &[u8]) -> String {
    let mut out = String::with_capacity(bs.len() + 2);
    out.push('"');
    for &b in bs {
        match b {
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0 => out.push_str("\\0"),
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            _ => out.push(b as char),
        }
    }
    out.push('"');
    out
}

fn encode_char_literal(b: u8) -> String {
    match b {
        b'\n' => "'\\n'".to_string(),
        b'\r' => "'\\r'".to_string(),
        b'\t' => "'\\t'".to_string(),
        0 => "'\\0'".to_string(),
        b'\\' => "'\\\\'".to_string(),
        b'\'' => "'\\''".to_string(),
        _ => format!("'{}'", b as char),
    }
}

fn tokenize(src: &str) -> Result<Vec<Tok>, FrontendError> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                toks.push(Tok {
                    kind: TokKind::Nl,
                    line,
                });
                line += 1;
                i += 1;
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                let mut closed = false;
                while i + 1 < bytes.len() {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        "unclosed block comment `/*`",
                    ));
                }
            }
            b'"' => {
                let start_line = line;
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\n' {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            start_line,
                            "unterminated string literal",
                        ));
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        start_line,
                        "unterminated string literal",
                    ));
                }
                let raw = &src[start..i];
                i += 1;
                let decoded = decode_escapes(raw, start_line)?;
                // An escaped physical newline is legal inside a string. It
                // belongs to the literal, not a statement separator.
                line += raw.bytes().filter(|&b| b == b'\n').count();
                toks.push(Tok {
                    kind: TokKind::Str(decoded),
                    line: start_line,
                });
            }
            b'\'' => {
                let start_line = line;
                i += 1;
                let start = i;
                if i < bytes.len() && bytes[i] == b'\\' {
                    i += 2;
                } else if i < bytes.len() {
                    i += 1;
                }
                if i >= bytes.len() || bytes[i] != b'\'' {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        start_line,
                        "invalid or unterminated ASCII char literal",
                    ));
                }
                let decoded = decode_escapes(&src[start..i], start_line)?;
                if decoded.len() != 1 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        start_line,
                        "char literal must decode to exactly 1 byte",
                    ));
                }
                line += bytes[start..i].iter().filter(|&&b| b == b'\n').count();
                i += 1;
                toks.push(Tok {
                    kind: TokKind::Char(decoded[0]),
                    line: start_line,
                });
            }
            b'0'..=b'9' => {
                let start = i;
                if b == b'0'
                    && i + 1 < bytes.len()
                    && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
                {
                    i += 2;
                    let hex_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                        i += 1;
                    }
                    let val = u64::from_str_radix(&src[hex_start..i], 16).map_err(|_| {
                        FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!("invalid hex literal `{}`", &src[start..i]),
                        )
                    })?;
                    toks.push(Tok {
                        kind: TokKind::Int(val),
                        line,
                    });
                } else {
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                        i += 1;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        toks.push(Tok {
                            kind: TokKind::Float(src[start..i].to_string()),
                            line,
                        });
                    } else {
                        let val = src[start..i].parse::<u64>().map_err(|_| {
                            FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                line,
                                format!("invalid integer literal `{}`", &src[start..i]),
                            )
                        })?;
                        toks.push(Tok {
                            kind: TokKind::Int(val),
                            line,
                        });
                    }
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                toks.push(Tok {
                    kind: TokKind::Ident(src[start..i].to_string()),
                    line,
                });
            }
            _ => {
                let matched_len = if i + 3 <= bytes.len() && matches!(&src[i..i + 3], "<<=" | ">>=")
                {
                    3
                } else if i + 2 <= bytes.len()
                    && matches!(
                        &src[i..i + 2],
                        "*?" | "+="
                            | "-="
                            | "*="
                            | "/="
                            | "%="
                            | "|="
                            | "&="
                            | "^="
                            | ".."
                            | "=>"
                            | "<="
                            | ">="
                            | "=="
                            | "!="
                            | "&&"
                            | "||"
                            | "<<"
                            | ">>"
                            | "->"
                            | "::"
                    )
                {
                    2
                } else if matches!(
                    b,
                    b'+' | b'-'
                        | b'*'
                        | b'/'
                        | b'%'
                        | b'&'
                        | b'|'
                        | b'^'
                        | b'!'
                        | b'<'
                        | b'>'
                        | b'='
                        | b'?'
                        | b':'
                        | b'.'
                        | b','
                        | b'#'
                        | b'['
                        | b']'
                        | b'('
                        | b')'
                        | b'{'
                        | b'}'
                        | b';'
                ) {
                    1
                } else {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("unexpected character `{}` in !N3 source", b as char),
                    ));
                };
                toks.push(Tok {
                    kind: TokKind::Op(src[i..i + matched_len].to_string()),
                    line,
                });
                i += matched_len;
            }
        }
    }

    toks.push(Tok {
        kind: TokKind::Eof,
        line,
    });
    Ok(toks)
}

// ============================================================================
// AST
// ============================================================================

struct Module {
    header_line: usize,
    uses: Vec<(String, usize)>,
    structs: Vec<StructDef>,
    enums: Vec<EnumDef>,
    impls: Vec<ImplBlock>,
    functions: Vec<FnDef>,
}

struct StructDef {
    name: String,
    fields: Vec<(String, String)>,
    line: usize,
}

struct EnumDef {
    name: String,
    variants: Vec<EnumVariantDef>,
    line: usize,
}

struct EnumVariantDef {
    name: String,
    payload_tys: Vec<String>,
    line: usize,
}

struct ImplBlock {
    target: String,
    methods: Vec<ImplMethod>,
    line: usize,
}

struct ImplMethod {
    pub_vis: bool,
    name: String,
    has_self: bool,
    mut_self: bool,
    params: Vec<(String, String)>,
    ret_ty: String,
    body: Vec<Stmt>,
    line: usize,
}

struct FnDef {
    pub_vis: bool,
    name: String,
    params: Vec<(String, String)>,
    ret_ty: String,
    body: Vec<Stmt>,
    line: usize,
}

#[derive(Clone)]
enum Stmt {
    Guard {
        line: usize,
        conds: Vec<Expr>,
    },
    Let {
        name: String,
        ty: Option<String>,
        expr: Expr,
        line: usize,
    },
    Var {
        name: String,
        ty: Option<String>,
        expr: Expr,
        line: usize,
    },
    Assign {
        lhs: Expr,
        op: Option<String>,
        rhs: Expr,
        line: usize,
    },
    For {
        line: usize,
        par: bool,
        iv: String,
        lo: Expr,
        hi: Expr,
        body: Vec<Stmt>,
    },
    While {
        line: usize,
        cond: Expr,
        body: Vec<Stmt>,
    },
    If {
        line: usize,
        cond: Expr,
        then_b: Vec<Stmt>,
        else_b: Option<Vec<Stmt>>,
    },
    Ret {
        expr: Option<Expr>,
        line: usize,
    },
    Break {
        line: usize,
    },
    Continue {
        line: usize,
    },
    Eval {
        expr: Expr,
    },
}

#[derive(Clone)]
struct Expr {
    kind: ExprKind,
    line: usize,
}

#[derive(Clone)]
enum ExprKind {
    Int(u64),
    Float(String),
    Char(u8),
    Str(Vec<u8>),
    Bool(bool),
    Var(String),
    Len(Box<Expr>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Idx(Box<Expr>, Box<Expr>),
    Bin(String, Box<Expr>, Box<Expr>),
    Sel(Box<Expr>, Box<Expr>, Box<Expr>),
    Cast(String, Box<Expr>),
    Call(String, Vec<Expr>),
    Method(Box<Expr>, String, Vec<Expr>),
    Field(Box<Expr>, String),
    Path(String, String),
    PathCall(String, String, Vec<Expr>),
    StructLit(String, Vec<(String, Expr)>),
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    ArenaAlloc(String, Box<Expr>, Box<Expr>),
    OkVal(Box<Expr>),
    ErrVal(Box<Expr>),
    Try(Box<Expr>),
    Reduce {
        op: String,
        iv: String,
        hi: Box<Expr>,
        body: Box<Expr>,
    },
}

#[derive(Clone)]
struct MatchArm {
    pat: MatchPat,
    body: ArmBody,
    line: usize,
}

#[derive(Clone)]
enum MatchPat {
    Wildcard,
    Variant {
        enum_name: String,
        variant: String,
        has_parens: bool,
        bindings: Vec<Option<String>>,
    },
    IntLit(i64),
    BoolLit(bool),
}

#[derive(Clone)]
enum ArmBody {
    Expr(Expr),
    Block(Vec<Stmt>),
    Stmt(Box<Stmt>),
}

// ============================================================================
// Parser
// ============================================================================

struct Parser {
    toks: Vec<Tok>,
    i: usize,
    allow_struct_lit: bool,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self {
            toks,
            i: 0,
            allow_struct_lit: true,
        }
    }

    fn cur(&self) -> &Tok {
        &self.toks[self.i]
    }

    fn peek(&self, off: usize) -> &Tok {
        let idx = (self.i + off).min(self.toks.len() - 1);
        &self.toks[idx]
    }

    fn skip_nl(&mut self) {
        while matches!(self.cur().kind, TokKind::Nl) {
            self.i += 1;
        }
    }

    fn is_op(&self, s: &str) -> bool {
        matches!(&self.cur().kind, TokKind::Op(op) if op == s)
    }

    fn is_ident(&self, s: &str) -> bool {
        matches!(&self.cur().kind, TokKind::Ident(id) if id == s)
    }

    fn match_op(&mut self, s: &str) -> bool {
        if self.is_op(s) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn eat_op(&mut self, s: &str) -> Result<usize, FrontendError> {
        let t = self.cur().clone();
        if matches!(&t.kind, TokKind::Op(op) if op == s) {
            self.i += 1;
            Ok(t.line)
        } else {
            Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("expected `{s}`, got `{:?}`", t.kind),
            ))
        }
    }

    fn eat_ident(&mut self) -> Result<(String, usize), FrontendError> {
        let t = self.cur().clone();
        if let TokKind::Ident(s) = t.kind {
            self.i += 1;
            Ok((s, t.line))
        } else {
            Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("expected identifier, got `{:?}`", t.kind),
            ))
        }
    }

    fn eat_kw(&mut self, kw: &str) -> Result<usize, FrontendError> {
        let (s, line) = self.eat_ident()?;
        if s == kw {
            Ok(line)
        } else {
            Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                format!("expected keyword `{kw}`, got `{s}`"),
            ))
        }
    }

    fn parse_type(&mut self) -> Result<String, FrontendError> {
        let (name, _) = self.eat_ident()?;
        if name == "ro" || name == "mut" {
            self.eat_op("<")?;
            let (inner, _) = self.eat_ident()?;
            self.eat_op(">")?;
            Ok(format!("{name}<{inner}>"))
        } else if name == "res" {
            self.eat_op("<")?;
            let (ok_t, _) = self.eat_ident()?;
            self.eat_op(",")?;
            let (err_t, _) = self.eat_ident()?;
            self.eat_op(">")?;
            Ok(format!("res<{ok_t}, {err_t}>"))
        } else {
            Ok(name)
        }
    }

    fn parse_module(&mut self) -> Result<Module, FrontendError> {
        self.skip_nl();
        let header_line = self.cur().line;
        if self.match_op("!") {
            let (hdr, line) = self.eat_ident()?;
            if hdr != "N3" {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    format!("expected `!N3` header, got `!{hdr}`"),
                ));
            }
            self.skip_nl();
        }

        let mut uses = Vec::new();
        let mut structs = Vec::new();
        let mut enums = Vec::new();
        let mut impls = Vec::new();
        let mut functions = Vec::new();

        while !matches!(self.cur().kind, TokKind::Eof) {
            self.skip_nl();
            if matches!(self.cur().kind, TokKind::Eof) {
                break;
            }
            if self.is_ident("use") {
                let line = self.cur().line;
                uses.push((self.parse_use()?, line));
            } else if self.is_ident("struct")
                || (self.is_ident("pub")
                    && matches!(&self.peek(1).kind, TokKind::Ident(s) if s == "struct"))
            {
                structs.push(self.parse_struct()?);
            } else if self.is_ident("enum")
                || (self.is_ident("pub")
                    && matches!(&self.peek(1).kind, TokKind::Ident(s) if s == "enum"))
            {
                enums.push(self.parse_enum()?);
            } else if self.is_ident("impl") {
                impls.push(self.parse_impl()?);
            } else {
                functions.push(self.parse_fn()?);
            }
            self.skip_nl();
        }

        Ok(Module {
            header_line,
            uses,
            structs,
            enums,
            impls,
            functions,
        })
    }

    fn parse_use(&mut self) -> Result<String, FrontendError> {
        self.eat_kw("use")?;
        let mut path = self.eat_ident()?.0;
        while self.match_op("::") {
            path.push_str("::");
            path.push_str(&self.eat_ident()?.0);
        }
        let (sym, _) = self.eat_ident()?;
        let mut raw = format!("use {path} {sym}");
        if self.is_ident("as") {
            self.i += 1;
            let (alias, _) = self.eat_ident()?;
            raw.push_str(" as ");
            raw.push_str(&alias);
        }
        let _ = self.match_op(";");
        Ok(raw)
    }

    fn parse_struct(&mut self) -> Result<StructDef, FrontendError> {
        let line = self.cur().line;
        if self.is_ident("pub") {
            self.i += 1;
        }
        self.eat_kw("struct")?;
        let (name, _) = self.eat_ident()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut fields = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    open_line,
                    format!("unclosed `struct {name}` definition"),
                ));
            }
            let (fname, _) = self.eat_ident()?;
            self.eat_op(":")?;
            let fty = self.parse_type()?;
            fields.push((fname, fty));
            if self.match_op(",") || self.match_op(";") {
                continue;
            }
            if matches!(self.cur().kind, TokKind::Nl) || self.is_op("}") {
                continue;
            }
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructDefinitionError,
                self.cur().line,
                format!("expected `,`, newline, or `}}` after field in `struct {name}`"),
            ));
        }
        Ok(StructDef { name, fields, line })
    }

    fn parse_enum(&mut self) -> Result<EnumDef, FrontendError> {
        let line = self.cur().line;
        if self.is_ident("pub") {
            self.i += 1;
        }
        self.eat_kw("enum")?;
        let (name, _) = self.eat_ident()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut variants = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    open_line,
                    format!("unclosed `enum {name}` definition"),
                ));
            }
            let (vname, vline) = self.eat_ident()?;
            let mut payload_tys = Vec::new();
            if self.match_op("(") {
                self.skip_nl();
                while !self.is_op(")") {
                    payload_tys.push(self.parse_type()?);
                    self.skip_nl();
                    if !self.match_op(",") {
                        break;
                    }
                    self.skip_nl();
                }
                self.eat_op(")")?;
            }
            variants.push(EnumVariantDef {
                name: vname,
                payload_tys,
                line: vline,
            });
            if self.match_op(",") || self.match_op(";") {
                continue;
            }
            if matches!(self.cur().kind, TokKind::Nl) || self.is_op("}") {
                continue;
            }
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                self.cur().line,
                format!("expected `,`, newline, or `}}` after variant in `enum {name}`"),
            ));
        }
        Ok(EnumDef {
            name,
            variants,
            line,
        })
    }

    fn parse_impl(&mut self) -> Result<ImplBlock, FrontendError> {
        let line = self.eat_kw("impl")?;
        let (target, _) = self.eat_ident()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut methods = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    format!("unclosed `impl {target}` block"),
                ));
            }
            methods.push(self.parse_impl_method(&target)?);
        }
        Ok(ImplBlock {
            target,
            methods,
            line,
        })
    }

    fn parse_impl_method(&mut self, target: &str) -> Result<ImplMethod, FrontendError> {
        let mut pub_vis = false;
        let line = self.cur().line;
        if self.is_ident("pub") {
            pub_vis = true;
            self.i += 1;
        }
        self.eat_kw("fn")?;
        let (name, _) = self.eat_ident()?;
        self.eat_op("(")?;
        self.skip_nl();

        let mut has_self = false;
        let mut mut_self = false;
        let mut params = Vec::new();
        let mut first = true;
        while !self.is_op(")") {
            self.skip_nl();
            if self.is_op(")") {
                break;
            }
            if first
                && ((self.is_ident("var") || self.is_ident("mut"))
                    && matches!(&self.peek(1).kind, TokKind::Ident(s) if s == "self"))
            {
                self.i += 2;
                has_self = true;
                mut_self = true;
                if self.match_op(":") {
                    let ty = self.parse_type()?;
                    if ty != target {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!(
                                "`self` type `{ty}` in `impl {target}` method `{name}` does not match `{target}`"
                            ),
                        ));
                    }
                }
            } else if first && self.is_ident("self") {
                self.i += 1;
                has_self = true;
                if self.match_op(":") {
                    let ty = self.parse_type()?;
                    if ty != target {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!(
                                "`self` type `{ty}` in `impl {target}` method `{name}` does not match `{target}`"
                            ),
                        ));
                    }
                }
            } else {
                let (pname, _) = self.eat_ident()?;
                self.eat_op(":")?;
                let pty = self.parse_type()?;
                params.push((pname, pty));
            }
            first = false;
            self.skip_nl();
            if !self.match_op(",") {
                break;
            }
            self.skip_nl();
        }
        self.eat_op(")")?;
        let ret_ty = if self.match_op("->") {
            self.parse_type()?
        } else {
            "void".to_string()
        };
        self.skip_nl();
        let body = self.parse_block()?;
        Ok(ImplMethod {
            pub_vis,
            name,
            has_self,
            mut_self,
            params,
            ret_ty,
            body,
            line,
        })
    }

    fn parse_fn(&mut self) -> Result<FnDef, FrontendError> {
        let mut pub_vis = false;
        let line = self.cur().line;
        if self.is_ident("pub") {
            pub_vis = true;
            self.i += 1;
        }
        self.eat_kw("fn")?;
        let (name, _) = self.eat_ident()?;
        self.eat_op("(")?;
        self.skip_nl();
        let mut params = Vec::new();
        while !self.is_op(")") {
            self.skip_nl();
            if self.is_op(")") {
                break;
            }
            let (pname, _) = self.eat_ident()?;
            self.eat_op(":")?;
            let pty = self.parse_type()?;
            params.push((pname, pty));
            self.skip_nl();
            if !self.match_op(",") {
                break;
            }
            self.skip_nl();
        }
        self.eat_op(")")?;
        let ret_ty = if self.match_op("->") {
            self.parse_type()?
        } else {
            "void".to_string()
        };
        self.skip_nl();
        let body = self.parse_block()?;
        Ok(FnDef {
            pub_vis,
            name,
            params,
            ret_ty,
            body,
            line,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, FrontendError> {
        let open_line = self.eat_op("{")?;
        let mut stmts = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    "unclosed `{` block",
                ));
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_expr_no_struct(&mut self) -> Result<Expr, FrontendError> {
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = false;
        let res = self.parse_expr();
        self.allow_struct_lit = prev;
        res
    }

    fn parse_expr_with_struct(&mut self) -> Result<Expr, FrontendError> {
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;
        let res = self.parse_expr();
        self.allow_struct_lit = prev;
        res
    }

    fn parse_stmt(&mut self) -> Result<Stmt, FrontendError> {
        let line = self.cur().line;
        if self.is_ident("guard") {
            self.i += 1;
            let mut conds = vec![self.parse_expr_with_struct()?];
            while self.match_op(",") {
                conds.push(self.parse_expr_with_struct()?);
            }
            return Ok(Stmt::Guard { conds, line });
        }
        if self.is_ident("let") || self.is_ident("var") {
            let is_var = self.is_ident("var");
            self.i += 1;
            let (name, _) = self.eat_ident()?;
            let ty = if self.match_op(":") {
                Some(self.parse_type()?)
            } else {
                None
            };
            self.eat_op("=")?;
            let expr = self.parse_expr_with_struct()?;
            return Ok(if is_var {
                Stmt::Var {
                    name,
                    ty,
                    expr,
                    line,
                }
            } else {
                Stmt::Let {
                    name,
                    ty,
                    expr,
                    line,
                }
            });
        }
        if self.is_ident("par") {
            self.i += 1;
            self.eat_kw("for")?;
            let (iv, _) = self.eat_ident()?;
            self.eat_kw("in")?;
            let lo = self.parse_expr_no_struct()?;
            self.eat_op("..")?;
            let hi = self.parse_expr_no_struct()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(Stmt::For {
                line,
                par: true,
                iv,
                lo,
                hi,
                body,
            });
        }
        if self.is_ident("for") {
            self.i += 1;
            let (iv, _) = self.eat_ident()?;
            self.eat_kw("in")?;
            let lo = self.parse_expr_no_struct()?;
            self.eat_op("..")?;
            let hi = self.parse_expr_no_struct()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(Stmt::For {
                line,
                par: false,
                iv,
                lo,
                hi,
                body,
            });
        }
        if self.is_ident("while") {
            self.i += 1;
            let cond = self.parse_expr_no_struct()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(Stmt::While { cond, body, line });
        }
        if self.is_ident("if") {
            self.i += 1;
            let cond = self.parse_expr_no_struct()?;
            self.skip_nl();
            let then_b = self.parse_block()?;
            self.skip_nl();
            let else_b = if self.is_ident("else") {
                self.i += 1;
                self.skip_nl();
                if self.is_ident("if") {
                    Some(vec![self.parse_stmt()?])
                } else {
                    Some(self.parse_block()?)
                }
            } else {
                None
            };
            return Ok(Stmt::If {
                line,
                cond,
                then_b,
                else_b,
            });
        }
        if self.is_ident("ret") || self.is_ident("return") {
            self.i += 1;
            if matches!(self.cur().kind, TokKind::Nl | TokKind::Eof)
                || self.is_op("}")
                || self.is_op(";")
                || self.is_op(",")
            {
                return Ok(Stmt::Ret { expr: None, line });
            }
            let expr = self.parse_expr_with_struct()?;
            return Ok(Stmt::Ret {
                expr: Some(expr),
                line,
            });
        }
        if self.is_ident("break") {
            self.i += 1;
            return Ok(Stmt::Break { line });
        }
        if self.is_ident("continue") {
            self.i += 1;
            return Ok(Stmt::Continue { line });
        }

        let lhs = self.parse_expr_with_struct()?;
        if self.match_op("=") {
            let rhs = self.parse_expr_with_struct()?;
            return Ok(Stmt::Assign {
                lhs,
                op: None,
                rhs,
                line,
            });
        }
        let compound_ops = ["+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "<<=", ">>="];
        for cop in compound_ops {
            if self.match_op(cop) {
                let rhs = self.parse_expr_with_struct()?;
                return Ok(Stmt::Assign {
                    lhs,
                    op: Some(cop.to_string()),
                    rhs,
                    line,
                });
            }
        }
        Ok(Stmt::Eval { expr: lhs })
    }

    fn parse_expr(&mut self) -> Result<Expr, FrontendError> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Expr, FrontendError> {
        let e = self.parse_or()?;
        if self.is_op("?") {
            let nxt = self.peek(1);
            let starts_expr = matches!(
                nxt.kind,
                TokKind::Ident(_)
                    | TokKind::Int(_)
                    | TokKind::Float(_)
                    | TokKind::Char(_)
                    | TokKind::Str(_)
            ) || matches!(&nxt.kind, TokKind::Op(o) if matches!(o.as_str(), "(" | "-" | "!" | "#"));
            if starts_expr {
                let saved = self.i;
                let line = self.cur().line;
                self.i += 1;
                if let Ok(t) = self.parse_expr() {
                    if self.match_op(":") {
                        let f = self.parse_ternary()?;
                        return Ok(Expr {
                            kind: ExprKind::Sel(Box::new(e), Box::new(t), Box::new(f)),
                            line,
                        });
                    }
                }
                self.i = saved;
            }
        }
        Ok(e)
    }

    fn parse_or(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_and()?;
        while self.match_op("||") {
            let line = e.line;
            let r = self.parse_and()?;
            e = Expr {
                kind: ExprKind::Bin("||".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_and(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_bitor()?;
        while self.match_op("&&") {
            let line = e.line;
            let r = self.parse_bitor()?;
            e = Expr {
                kind: ExprKind::Bin("&&".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_bitor(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_bitxor()?;
        while self.match_op("|") {
            let line = e.line;
            let r = self.parse_bitxor()?;
            e = Expr {
                kind: ExprKind::Bin("|".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_bitand()?;
        while self.match_op("^") {
            let line = e.line;
            let r = self.parse_bitand()?;
            e = Expr {
                kind: ExprKind::Bin("^".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_bitand(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_cmp()?;
        while self.match_op("&") {
            let line = e.line;
            let r = self.parse_cmp()?;
            e = Expr {
                kind: ExprKind::Bin("&".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_cmp(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_shift()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") => {
                    o.clone()
                }
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_shift()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_shift(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_add()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "<<" | ">>") => o.clone(),
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_add()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_add(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_mul()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "+" | "-") => o.clone(),
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_mul()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_mul(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_unary()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "*" | "*?" | "/" | "%") => o.clone(),
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_unary()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_unary(&mut self) -> Result<Expr, FrontendError> {
        let line = self.cur().line;
        if self.match_op("#") {
            let e = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Len(Box::new(e)),
                line,
            });
        }
        if self.match_op("-") {
            let e = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Neg(Box::new(e)),
                line,
            });
        }
        if self.match_op("!") {
            let e = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Not(Box::new(e)),
                line,
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_primary()?;
        loop {
            let line = self.cur().line;
            if self.match_op("[") {
                let idx = self.parse_expr_with_struct()?;
                self.eat_op("]")?;
                e = Expr {
                    kind: ExprKind::Idx(Box::new(e), Box::new(idx)),
                    line,
                };
            } else if self.match_op(".") {
                let (mname, _) = self.eat_ident()?;
                if self.match_op("(") {
                    let mut args = Vec::new();
                    self.skip_nl();
                    if !self.is_op(")") {
                        args.push(self.parse_expr_with_struct()?);
                        self.skip_nl();
                        while self.match_op(",") {
                            self.skip_nl();
                            if self.is_op(")") {
                                break;
                            }
                            args.push(self.parse_expr_with_struct()?);
                            self.skip_nl();
                        }
                    }
                    self.eat_op(")")?;
                    e = Expr {
                        kind: ExprKind::Method(Box::new(e), mname, args),
                        line,
                    };
                } else {
                    e = Expr {
                        kind: ExprKind::Field(Box::new(e), mname),
                        line,
                    };
                }
            } else if self.is_op("?") {
                let nxt = self.peek(1);
                let is_try_end = matches!(nxt.kind, TokKind::Nl | TokKind::Eof)
                    || matches!(&nxt.kind, TokKind::Op(o) if matches!(o.as_str(), ";" | "}" | ")" | "]" | ","));
                if is_try_end {
                    self.i += 1;
                    e = Expr {
                        kind: ExprKind::Try(Box::new(e)),
                        line,
                    };
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(e)
    }

    fn parse_primary(&mut self) -> Result<Expr, FrontendError> {
        let t = self.cur().clone();
        match t.kind {
            TokKind::Int(v) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Int(v),
                    line: t.line,
                })
            }
            TokKind::Float(s) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Float(s),
                    line: t.line,
                })
            }
            TokKind::Char(b) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Char(b),
                    line: t.line,
                })
            }
            TokKind::Str(bs) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Str(bs),
                    line: t.line,
                })
            }
            TokKind::Op(ref o) if o == "(" => {
                self.i += 1;
                let e = self.parse_expr_with_struct()?;
                self.eat_op(")")?;
                Ok(e)
            }
            TokKind::Ident(name) => {
                self.i += 1;
                if name == "true" {
                    return Ok(Expr {
                        kind: ExprKind::Bool(true),
                        line: t.line,
                    });
                }
                if name == "false" {
                    return Ok(Expr {
                        kind: ExprKind::Bool(false),
                        line: t.line,
                    });
                }
                if name == "match" {
                    return self.parse_match_expr(t.line);
                }
                if name == "arena_alloc" {
                    self.eat_op("<")?;
                    let (elem_ty, _) = self.eat_ident()?;
                    self.eat_op(">")?;
                    self.eat_op("(")?;
                    let ar = self.parse_expr_with_struct()?;
                    self.eat_op(",")?;
                    let cnt = self.parse_expr_with_struct()?;
                    self.eat_op(")")?;
                    return Ok(Expr {
                        kind: ExprKind::ArenaAlloc(elem_ty, Box::new(ar), Box::new(cnt)),
                        line: t.line,
                    });
                }
                if matches!(name.as_str(), "sum" | "rmax" | "rmin" | "rxor") && self.match_op("(") {
                    let (iv, _) = self.eat_ident()?;
                    self.eat_kw("in")?;
                    let first = self.parse_expr_with_struct()?;
                    let hi = if self.match_op("..") {
                        if !matches!(first.kind, ExprKind::Int(0)) {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                t.line,
                                "vectorized reduction range must start at `0` (e.g. `sum(i in 0..n => ...)`)",
                            ));
                        }
                        self.parse_expr_with_struct()?
                    } else {
                        first
                    };
                    self.eat_op("=>")?;
                    let body = self.parse_expr_with_struct()?;
                    self.eat_op(")")?;
                    return Ok(Expr {
                        kind: ExprKind::Reduce {
                            op: name,
                            iv,
                            hi: Box::new(hi),
                            body: Box::new(body),
                        },
                        line: t.line,
                    });
                }
                // Path expression: `TypeName::Member` or `TypeName::Member(args...)`
                if self.match_op("::") {
                    let (member, _) = self.eat_ident()?;
                    if self.match_op("(") {
                        let mut args = Vec::new();
                        self.skip_nl();
                        if !self.is_op(")") {
                            args.push(self.parse_expr_with_struct()?);
                            self.skip_nl();
                            while self.match_op(",") {
                                self.skip_nl();
                                if self.is_op(")") {
                                    break;
                                }
                                args.push(self.parse_expr_with_struct()?);
                                self.skip_nl();
                            }
                        }
                        self.eat_op(")")?;
                        return Ok(Expr {
                            kind: ExprKind::PathCall(name, member, args),
                            line: t.line,
                        });
                    }
                    return Ok(Expr {
                        kind: ExprKind::Path(name, member),
                        line: t.line,
                    });
                }
                // Struct literal: `StructName { field: expr, ... }`
                if self.allow_struct_lit && self.is_op("{") {
                    return self.parse_struct_lit(name, t.line);
                }
                // Function call or cast or ok/err
                if self.match_op("(") {
                    let mut args = Vec::new();
                    self.skip_nl();
                    if !self.is_op(")") {
                        args.push(self.parse_expr_with_struct()?);
                        self.skip_nl();
                        while self.match_op(",") {
                            self.skip_nl();
                            if self.is_op(")") {
                                break;
                            }
                            args.push(self.parse_expr_with_struct()?);
                            self.skip_nl();
                        }
                    }
                    self.eat_op(")")?;
                    if name == "ok" || name == "err" {
                        if args.len() != 1 {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                t.line,
                                format!("`{name}(...)` expects 1 argument"),
                            ));
                        }
                        let arg = args.into_iter().next().unwrap();
                        return Ok(Expr {
                            kind: if name == "ok" {
                                ExprKind::OkVal(Box::new(arg))
                            } else {
                                ExprKind::ErrVal(Box::new(arg))
                            },
                            line: t.line,
                        });
                    }
                    if is_scalar_type(&name) {
                        if args.len() != 1 {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                t.line,
                                format!("cast `{name}(...)` expects 1 argument"),
                            ));
                        }
                        return Ok(Expr {
                            kind: ExprKind::Cast(name, Box::new(args.into_iter().next().unwrap())),
                            line: t.line,
                        });
                    }
                    return Ok(Expr {
                        kind: ExprKind::Call(name, args),
                        line: t.line,
                    });
                }
                Ok(Expr {
                    kind: ExprKind::Var(name),
                    line: t.line,
                })
            }
            _ => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("unexpected token `{:?}` in expression", t.kind),
            )),
        }
    }

    fn parse_struct_lit(&mut self, name: String, line: usize) -> Result<Expr, FrontendError> {
        let open_line = self.eat_op("{")?;
        let mut fields = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    format!("unclosed struct literal `{name} {{ ... }}`"),
                ));
            }
            let (fname, fline) = self.eat_ident()?;
            let val = if self.match_op(":") {
                self.parse_expr_with_struct()?
            } else {
                // Shorthand `Point { x, y }` -> `Point { x: x, y: y }`
                Expr {
                    kind: ExprKind::Var(fname.clone()),
                    line: fline,
                }
            };
            fields.push((fname, val));
            if self.match_op(",") {
                continue;
            }
            if matches!(self.cur().kind, TokKind::Nl) || self.is_op("}") {
                continue;
            }
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                self.cur().line,
                format!("expected `,`, newline, or `}}` in struct literal `{name}`"),
            ));
        }
        Ok(Expr {
            kind: ExprKind::StructLit(name, fields),
            line,
        })
    }

    fn parse_match_expr(&mut self, line: usize) -> Result<Expr, FrontendError> {
        let scrutinee = self.parse_expr_no_struct()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut arms = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    "unclosed `match` block",
                ));
            }
            arms.push(self.parse_match_arm()?);
        }
        Ok(Expr {
            kind: ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
            },
            line,
        })
    }

    fn parse_match_arm(&mut self) -> Result<MatchArm, FrontendError> {
        let line = self.cur().line;
        let pat = self.parse_match_pat()?;
        self.eat_op("=>")?;
        self.skip_nl();
        let body = if self.is_op("{") {
            ArmBody::Block(self.parse_block()?)
        } else if self.is_ident("ret")
            || self.is_ident("return")
            || self.is_ident("break")
            || self.is_ident("continue")
        {
            ArmBody::Stmt(Box::new(self.parse_stmt()?))
        } else {
            let e = self.parse_expr_with_struct()?;
            if self.match_op("=") {
                let rhs = self.parse_expr_with_struct()?;
                ArmBody::Stmt(Box::new(Stmt::Assign {
                    lhs: e,
                    op: None,
                    rhs,
                    line,
                }))
            } else {
                let compound_ops = ["+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "<<=", ">>="];
                let mut found = None;
                for cop in compound_ops {
                    if self.match_op(cop) {
                        found = Some(cop.to_string());
                        break;
                    }
                }
                if let Some(op) = found {
                    let rhs = self.parse_expr_with_struct()?;
                    ArmBody::Stmt(Box::new(Stmt::Assign {
                        lhs: e,
                        op: Some(op),
                        rhs,
                        line,
                    }))
                } else {
                    ArmBody::Expr(e)
                }
            }
        };
        let _ = self.match_op(",");
        Ok(MatchArm { pat, body, line })
    }

    fn parse_match_pat(&mut self) -> Result<MatchPat, FrontendError> {
        let t = self.cur().clone();
        match t.kind {
            TokKind::Ident(ref s) if s == "_" => {
                self.i += 1;
                Ok(MatchPat::Wildcard)
            }
            TokKind::Ident(ref s) if s == "true" => {
                self.i += 1;
                Ok(MatchPat::BoolLit(true))
            }
            TokKind::Ident(ref s) if s == "false" => {
                self.i += 1;
                Ok(MatchPat::BoolLit(false))
            }
            TokKind::Int(v) => {
                self.i += 1;
                Ok(MatchPat::IntLit(v as i64))
            }
            TokKind::Op(ref o) if o == "-" => {
                self.i += 1;
                if let TokKind::Int(v) = self.cur().kind {
                    self.i += 1;
                    Ok(MatchPat::IntLit(-(v as i64)))
                } else {
                    Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        t.line,
                        "expected integer literal after `-` in match pattern",
                    ))
                }
            }
            TokKind::Ident(enum_name) => {
                self.i += 1;
                self.eat_op("::")?;
                let (variant, _) = self.eat_ident()?;
                let mut has_parens = false;
                let mut bindings = Vec::new();
                if self.match_op("(") {
                    has_parens = true;
                    self.skip_nl();
                    while !self.is_op(")") {
                        let (bname, _) = self.eat_ident()?;
                        if bname == "_" {
                            bindings.push(None);
                        } else {
                            bindings.push(Some(bname));
                        }
                        self.skip_nl();
                        if !self.match_op(",") {
                            break;
                        }
                        self.skip_nl();
                    }
                    self.eat_op(")")?;
                }
                Ok(MatchPat::Variant {
                    enum_name,
                    variant,
                    has_parens,
                    bindings,
                })
            }
            _ => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("invalid match pattern starting with `{:?}`", t.kind),
            )),
        }
    }
}

// ============================================================================
// Type Registry & Scalarized Layout Computation
// ============================================================================

fn is_scalar_type(s: &str) -> bool {
    matches!(
        s,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "f32"
            | "f64"
            | "bool"
            | "void"
    )
}

fn is_int_type(s: &str) -> bool {
    matches!(
        s,
        "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize"
    )
}

fn is_float_type(s: &str) -> bool {
    matches!(s, "f32" | "f64")
}

fn is_primitive_n3_type(s: &str) -> bool {
    is_scalar_type(s)
        || s == "arena"
        || parse_slice_type(s).is_some()
        || parse_res_type(s).is_some()
}

fn parse_slice_type(s: &str) -> Option<(bool, &str)> {
    if let Some(inner) = s.strip_prefix("ro<").and_then(|x| x.strip_suffix('>')) {
        Some((false, inner))
    } else if let Some(inner) = s.strip_prefix("mut<").and_then(|x| x.strip_suffix('>')) {
        Some((true, inner))
    } else {
        None
    }
}

fn parse_res_type(s: &str) -> Option<(&str, &str)> {
    let inner = s.strip_prefix("res<")?.strip_suffix('>')?;
    let (ok_t, err_t) = inner.split_once(',')?;
    Some((ok_t.trim(), err_t.trim()))
}

fn default_zero_expr(ty: &str) -> String {
    if ty == "bool" {
        "false".to_string()
    } else if is_float_type(ty) {
        "0.0".to_string()
    } else {
        "0".to_string()
    }
}

#[derive(Debug, Clone)]
struct FlatSlot {
    suffix: String,
    ty: String,
}

#[derive(Debug, Clone)]
struct StructFieldLayout {
    name: String,
    ty: String,
    slot_start: usize,
    slot_len: usize,
}

#[derive(Debug, Clone)]
struct StructLayout {
    fields: Vec<StructFieldLayout>,
    slots: Vec<FlatSlot>,
}

#[derive(Debug, Clone)]
struct EnumVariantLayout {
    name: String,
    tag: i64,
    payload_tys: Vec<String>,
    /// For each payload field `j`, the indices into `EnumLayout::slots` holding its flattened values.
    field_slot_indices: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
struct EnumLayout {
    variants: Vec<EnumVariantLayout>,
    slots: Vec<FlatSlot>,
}

#[derive(Debug, Clone)]
enum CompositeKind {
    Struct(StructLayout),
    Enum(EnumLayout),
}

struct TypeRegistry {
    types: HashMap<String, CompositeKind>,
}

impl TypeRegistry {
    fn build(module: &Module) -> Result<Self, FrontendError> {
        let mut raw_structs: HashMap<String, &StructDef> = HashMap::new();
        let mut raw_enums: HashMap<String, &EnumDef> = HashMap::new();

        for s in &module.structs {
            if is_primitive_n3_type(&s.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    s.line,
                    format!("struct `{}` collides with built-in type", s.name),
                ));
            }
            if raw_structs.insert(s.name.clone(), s).is_some() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    s.line,
                    format!("duplicate struct definition `{}`", s.name),
                ));
            }
        }
        for e in &module.enums {
            if is_primitive_n3_type(&e.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    e.line,
                    format!("enum `{}` collides with built-in type", e.name),
                ));
            }
            if raw_structs.contains_key(&e.name) || raw_enums.insert(e.name.clone(), e).is_some() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    e.line,
                    format!("duplicate type definition `{}`", e.name),
                ));
            }
            if e.variants.is_empty() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    e.line,
                    format!("enum `{}` must have at least one variant", e.name),
                ));
            }
        }

        let mut reg = Self {
            types: HashMap::new(),
        };
        let mut visiting = HashSet::new();

        for s in &module.structs {
            reg.resolve_type(&s.name, &raw_structs, &raw_enums, &mut visiting, s.line)?;
        }
        for e in &module.enums {
            reg.resolve_type(&e.name, &raw_structs, &raw_enums, &mut visiting, e.line)?;
        }
        Ok(reg)
    }

    fn resolve_type(
        &mut self,
        name: &str,
        raw_structs: &HashMap<String, &StructDef>,
        raw_enums: &HashMap<String, &EnumDef>,
        visiting: &mut HashSet<String>,
        line: usize,
    ) -> Result<(), FrontendError> {
        if self.types.contains_key(name) || is_primitive_n3_type(name) {
            return Ok(());
        }
        if !visiting.insert(name.to_string()) {
            let kind = if raw_enums.contains_key(name) {
                FrontendErrorKind::EnumDefinitionError
            } else {
                FrontendErrorKind::StructDefinitionError
            };
            return Err(FrontendError::at_line(
                kind,
                line,
                format!("recursive composite type cycle involving `{name}`"),
            ));
        }

        if let Some(&sdef) = raw_structs.get(name) {
            let mut seen_fields = HashSet::new();
            let mut fields = Vec::new();
            let mut slots = Vec::new();
            for (fname, fty) in &sdef.fields {
                if !seen_fields.insert(fname.clone()) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::StructDefinitionError,
                        sdef.line,
                        format!("duplicate field `{fname}` in struct `{}`", sdef.name),
                    ));
                }
                self.resolve_type(fty, raw_structs, raw_enums, visiting, sdef.line)?;
                let slot_start = slots.len();
                if let Some(comp) = self.types.get(fty) {
                    let sub_slots = comp.slots();
                    for sub in sub_slots {
                        slots.push(FlatSlot {
                            suffix: format!("{fname}__{}", sub.suffix),
                            ty: sub.ty.clone(),
                        });
                    }
                } else {
                    slots.push(FlatSlot {
                        suffix: fname.clone(),
                        ty: fty.clone(),
                    });
                }
                let slot_len = slots.len() - slot_start;
                fields.push(StructFieldLayout {
                    name: fname.clone(),
                    ty: fty.clone(),
                    slot_start,
                    slot_len,
                });
            }
            visiting.remove(name);
            self.types.insert(
                name.to_string(),
                CompositeKind::Struct(StructLayout { fields, slots }),
            );
            return Ok(());
        }

        if let Some(&edef) = raw_enums.get(name) {
            let mut seen_vars = HashSet::new();
            let mut slots = vec![FlatSlot {
                suffix: "tag".to_string(),
                ty: "i64".to_string(),
            }];
            let mut variants = Vec::new();

            for (tag_idx, vdef) in edef.variants.iter().enumerate() {
                if !seen_vars.insert(vdef.name.clone()) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumDefinitionError,
                        vdef.line,
                        format!("duplicate variant `{}` in enum `{}`", vdef.name, edef.name),
                    ));
                }
                let mut used_in_variant: HashSet<usize> = HashSet::new();
                let mut field_slot_indices = Vec::new();

                for pty in &vdef.payload_tys {
                    self.resolve_type(pty, raw_structs, raw_enums, visiting, vdef.line)?;
                    let scalar_tys: Vec<String> = if let Some(comp) = self.types.get(pty) {
                        comp.slots().iter().map(|s| s.ty.clone()).collect()
                    } else {
                        vec![pty.clone()]
                    };
                    let mut indices = Vec::with_capacity(scalar_tys.len());
                    for st in scalar_tys {
                        // Reuse an existing payload slot (index >= 1) of matching type not yet
                        // claimed by this variant, keeping homogeneous enums compact (`p0`, `p1`).
                        let found = (1..slots.len())
                            .find(|&idx| slots[idx].ty == st && !used_in_variant.contains(&idx));
                        let idx = if let Some(existing) = found {
                            existing
                        } else {
                            let p_idx = slots.len() - 1;
                            slots.push(FlatSlot {
                                suffix: format!("p{p_idx}"),
                                ty: st,
                            });
                            slots.len() - 1
                        };
                        used_in_variant.insert(idx);
                        indices.push(idx);
                    }
                    field_slot_indices.push(indices);
                }

                variants.push(EnumVariantLayout {
                    name: vdef.name.clone(),
                    tag: tag_idx as i64,
                    payload_tys: vdef.payload_tys.clone(),
                    field_slot_indices,
                });
            }

            visiting.remove(name);
            self.types.insert(
                name.to_string(),
                CompositeKind::Enum(EnumLayout { variants, slots }),
            );
            return Ok(());
        }

        visiting.remove(name);
        Err(FrontendError::at_line(
            FrontendErrorKind::UnknownSymbol,
            line,
            format!("unknown type `{name}`"),
        ))
    }

    fn is_composite(&self, name: &str) -> bool {
        self.types.contains_key(name)
    }

    fn get_struct(&self, name: &str) -> Option<&StructLayout> {
        match self.types.get(name) {
            Some(CompositeKind::Struct(s)) => Some(s),
            _ => None,
        }
    }

    fn get_enum(&self, name: &str) -> Option<&EnumLayout> {
        match self.types.get(name) {
            Some(CompositeKind::Enum(e)) => Some(e),
            _ => None,
        }
    }

    fn slots_of(&self, name: &str) -> Option<&[FlatSlot]> {
        self.types.get(name).map(|c| c.slots())
    }
}

impl CompositeKind {
    fn slots(&self) -> &[FlatSlot] {
        match self {
            CompositeKind::Struct(s) => &s.slots,
            CompositeKind::Enum(e) => &e.slots,
        }
    }
}

// ============================================================================
// Function & Method Registry
// ============================================================================

#[derive(Clone)]
struct CallableDef {
    line: usize,
    lowered_name: String,
    pub_vis: bool,
    params: Vec<(String, String)>,
    ret_ty: String,
    mut_self: bool,
    needs_inline: bool,
    // Only a synthetic extern stub backed by an unambiguous RAII operation.
    generated_container_write: bool,
    body: Vec<Stmt>,
}

struct FnRegistry {
    /// Standalone functions and lowered `Type__method` entries keyed by lowered name.
    by_name: HashMap<String, CallableDef>,
    /// Ordered list of all lowered non-inlined functions to emit.
    ordered_names: Vec<String>,
    /// Lookup `(TypeName, method_name)` -> lowered name (`TypeName__method_name`).
    methods: HashMap<(String, String), String>,
}

impl FnRegistry {
    fn build(
        module: &Module,
        types: &TypeRegistry,
        stub_names: &HashSet<String>,
        container_writes: &HashSet<&'static str>,
    ) -> Result<Self, FrontendError> {
        let mut by_name = HashMap::new();
        let mut ordered_names = Vec::new();
        let mut methods = HashMap::new();

        for imp in &module.impls {
            if !types.is_composite(&imp.target) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    imp.line,
                    format!("`impl {}`: unknown struct or enum type", imp.target),
                ));
            }
            for m in &imp.methods {
                let lowered_name = format!("{}__{}", imp.target, m.name);
                if by_name.contains_key(&lowered_name) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::DuplicateSymbol,
                        m.line,
                        format!("duplicate method `{}` in `impl {}`", m.name, imp.target),
                    ));
                }
                let mut params = Vec::new();
                if m.has_self {
                    params.push(("self".to_string(), imp.target.clone()));
                }
                params.extend(m.params.clone());
                Self::validate_sig(&params, &m.ret_ty, types, m.line)?;
                let needs_inline = types.is_composite(&m.ret_ty) || m.mut_self;
                let def = CallableDef {
                    line: m.line,
                    lowered_name: lowered_name.clone(),
                    pub_vis: m.pub_vis,
                    params,
                    ret_ty: m.ret_ty.clone(),
                    mut_self: m.mut_self,
                    needs_inline,
                    generated_container_write: false,
                    body: m.body.clone(),
                };
                methods.insert((imp.target.clone(), m.name.clone()), lowered_name.clone());
                by_name.insert(lowered_name.clone(), def);
                ordered_names.push(lowered_name);
            }
        }

        for f in &module.functions {
            if by_name.contains_key(&f.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::DuplicateSymbol,
                    f.line,
                    format!("duplicate function `{}`", f.name),
                ));
            }
            Self::validate_sig(&f.params, &f.ret_ty, types, f.line)?;
            let needs_inline = types.is_composite(&f.ret_ty);
            let def = CallableDef {
                line: f.line,
                lowered_name: f.name.clone(),
                pub_vis: f.pub_vis,
                params: f.params.clone(),
                ret_ty: f.ret_ty.clone(),
                mut_self: false,
                needs_inline,
                generated_container_write: stub_names.contains(&f.name)
                    && container_writes.contains(f.name.as_str()),
                body: f.body.clone(),
            };
            by_name.insert(f.name.clone(), def);
            ordered_names.push(f.name.clone());
        }

        Ok(Self {
            by_name,
            ordered_names,
            methods,
        })
    }

    fn validate_sig(
        params: &[(String, String)],
        ret_ty: &str,
        types: &TypeRegistry,
        line: usize,
    ) -> Result<(), FrontendError> {
        for (_, pty) in params {
            if !is_primitive_n3_type(pty) && !types.is_composite(pty) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    line,
                    format!("unknown parameter type `{pty}`"),
                ));
            }
        }
        if !is_primitive_n3_type(ret_ty) && !types.is_composite(ret_ty) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::UnknownSymbol,
                line,
                format!("unknown return type `{ret_ty}`"),
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Desugaring & Lowering to Pure Canonical !N3
// ============================================================================

#[derive(Clone)]
enum VarInfo {
    Scalar {
        lowered: String,
        ty: String,
        is_var: bool,
    },
    Composite {
        prefix: String,
        ty: String,
        is_var: bool,
    },
}

enum LoweredVal {
    Scalar { expr: String, ty: String },
    Composite { ty: String, slots: Vec<String> },
    Void,
}

#[derive(Clone, PartialEq, Eq)]
enum InferredTy {
    Concrete(String),
    IntLit,
    NegIntLit,
    FloatLit,
    CharLit,
    Never,
    Void,
}

struct InlineRetCtx {
    ret_ty: String,
    ret_slots: Vec<String>,
    done_flag: Option<String>,
}

struct ModuleLowerer<'a> {
    types: &'a TypeRegistry,
    fns: &'a FnRegistry,
}

impl<'a> ModuleLowerer<'a> {
    fn new(types: &'a TypeRegistry, fns: &'a FnRegistry) -> Self {
        Self { types, fns }
    }

    fn lower_module(
        &mut self,
        module: &Module,
        stub_names: &HashSet<String>,
    ) -> Result<CompositeRewrite, FrontendError> {
        let mut out = CompositeRewrite::default();
        out.push("!N3", module.header_line);
        for (use_line, origin) in &module.uses {
            out.push(use_line, *origin);
        }

        for name in &self.fns.ordered_names {
            let def = &self.fns.by_name[name];
            if def.needs_inline {
                // Validate body even if never called (catches non-exhaustive match in composite-returning fns!)
                let mut checker = FnDesugarer::new(self.types, self.fns, &def.ret_ty);
                checker.lower_fn_for_validation(def)?;
                continue;
            }
            let mut fn_lower = FnDesugarer::new(self.types, self.fns, &def.ret_ty);
            fn_lower.lower_top_fn(def)?;
            // The registry has already rejected duplicate callable names.
            // Preserve validation of the stub; only its output is discarded.
            if !stub_names.contains(name) {
                out.text.push_str(&fn_lower.output.text);
                out.input_lines.extend(fn_lower.output.input_lines);
            }
        }

        Ok(out)
    }
}

struct FnDesugarer<'a> {
    types: &'a TypeRegistry,
    fns: &'a FnRegistry,
    ret_ty: String,
    scopes: Vec<HashMap<String, VarInfo>>,
    used_names: HashSet<String>,
    output: CompositeRewrite,
    indent: usize,
    tmp_id: usize,
    inline_stack: Vec<String>,
    inline_ctx: Option<InlineRetCtx>,
}

impl<'a> FnDesugarer<'a> {
    fn new(types: &'a TypeRegistry, fns: &'a FnRegistry, ret_ty: &str) -> Self {
        Self {
            types,
            fns,
            ret_ty: ret_ty.to_string(),
            scopes: vec![HashMap::new()],
            used_names: HashSet::new(),
            output: CompositeRewrite::default(),
            indent: 0,
            tmp_id: 0,
            inline_stack: Vec::new(),
            inline_ctx: None,
        }
    }

    fn fresh_id(&mut self) -> usize {
        let id = self.tmp_id;
        self.tmp_id += 1;
        id
    }

    fn fresh_name(&mut self, prefix: &str) -> String {
        let id = self.fresh_id();
        let name = format!("__{prefix}_{id}");
        self.used_names.insert(name.clone());
        name
    }

    fn alloc_local_name(&mut self, desired: &str) -> String {
        if self.used_names.insert(desired.to_string()) {
            desired.to_string()
        } else {
            let id = self.fresh_id();
            let name = format!("__{desired}_{id}");
            self.used_names.insert(name.clone());
            name
        }
    }

    fn emit(&mut self, origin: usize, line: String) {
        let pad = " ".repeat(self.indent);
        self.output.push(&format!("{pad}{line}"), origin);
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn bind_var(&mut self, name: String, info: VarInfo) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, info);
        }
    }

    fn lookup_var(&self, name: &str) -> Option<&VarInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn lower_top_fn(&mut self, def: &CallableDef) -> Result<(), FrontendError> {
        let mut flat_params = Vec::new();
        for (pname, pty) in &def.params {
            self.used_names.insert(pname.clone());
            if let Some(slots) = self.types.slots_of(pty) {
                for s in slots {
                    let sname = format!("{pname}__{}", s.suffix);
                    self.used_names.insert(sname.clone());
                    flat_params.push(format!("{sname}: {}", s.ty));
                }
                self.bind_var(
                    pname.clone(),
                    VarInfo::Composite {
                        prefix: pname.clone(),
                        ty: pty.clone(),
                        is_var: false,
                    },
                );
            } else {
                flat_params.push(format!("{pname}: {pty}"));
                self.bind_var(
                    pname.clone(),
                    VarInfo::Scalar {
                        lowered: pname.clone(),
                        ty: pty.clone(),
                        is_var: false,
                    },
                );
            }
        }

        let vis = if def.pub_vis { "pub " } else { "" };
        let ret_part = if def.ret_ty == "void" {
            String::new()
        } else {
            format!(" -> {}", def.ret_ty)
        };
        self.emit(
            def.line,
            format!(
                "{vis}fn {}({}){} {{",
                def.lowered_name,
                flat_params.join(", "),
                ret_part
            ),
        );
        self.indent += 4;
        for st in &def.body {
            self.lower_stmt(st)?;
        }
        self.indent -= 4;
        self.emit(def.line, "}".to_string());
        Ok(())
    }

    fn lower_fn_for_validation(&mut self, def: &CallableDef) -> Result<(), FrontendError> {
        for (pname, pty) in &def.params {
            self.used_names.insert(pname.clone());
            if let Some(slots) = self.types.slots_of(pty) {
                for s in slots {
                    self.used_names.insert(format!("{pname}__{}", s.suffix));
                }
                self.bind_var(
                    pname.clone(),
                    VarInfo::Composite {
                        prefix: pname.clone(),
                        ty: pty.clone(),
                        is_var: def.mut_self && pname == "self",
                    },
                );
            } else {
                self.bind_var(
                    pname.clone(),
                    VarInfo::Scalar {
                        lowered: pname.clone(),
                        ty: pty.clone(),
                        is_var: false,
                    },
                );
            }
        }
        if let Some(slots) = self.types.slots_of(&def.ret_ty) {
            let ret_slots = slots
                .iter()
                .map(|s| format!("__check_ret__{}", s.suffix))
                .collect();
            self.inline_ctx = Some(InlineRetCtx {
                ret_ty: def.ret_ty.clone(),
                ret_slots,
                done_flag: None,
            });
        }
        self.inline_stack.push(def.lowered_name.clone());
        for st in &def.body {
            self.lower_stmt(st)?;
        }
        self.inline_stack.pop();
        self.inline_ctx = None;
        Ok(())
    }

    fn lower_stmt(&mut self, st: &Stmt) -> Result<(), FrontendError> {
        match st {
            Stmt::Guard { conds, line } => {
                let mut parts = Vec::with_capacity(conds.len());
                for c in conds {
                    let s = self.lower_scalar(c, Some("bool"))?;
                    parts.push(s.0);
                }
                self.emit(*line, format!("guard {}", parts.join(", ")));
            }
            Stmt::Let {
                name,
                ty,
                expr,
                line,
            }
            | Stmt::Var {
                name,
                ty,
                expr,
                line,
            } => {
                let is_var = matches!(st, Stmt::Var { .. });
                let kw = if is_var { "var" } else { "let" };
                if let Some(t) = ty {
                    if !is_primitive_n3_type(t) && !self.types.is_composite(t) {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::UnknownSymbol,
                            *line,
                            format!("unknown type `{t}`"),
                        ));
                    }
                }

                // Special case: `let buf = arena_alloc<T>(ar, n)`
                if let ExprKind::ArenaAlloc(elem_ty, ar, cnt) = &expr.kind {
                    let (ar_s, _) = self.lower_scalar(ar, None)?;
                    let (cnt_s, _) = self.lower_scalar(cnt, Some("usize"))?;
                    let lname = self.alloc_local_name(name);
                    self.emit(
                        *line,
                        format!("{kw} {lname} = arena_alloc<{elem_ty}>({ar_s}, {cnt_s})"),
                    );
                    self.bind_var(
                        name.clone(),
                        VarInfo::Scalar {
                            lowered: lname,
                            ty: format!("mut<{elem_ty}>"),
                            is_var,
                        },
                    );
                    return Ok(());
                }

                let val = self.lower_value(expr, ty.as_deref())?;
                match val {
                    LoweredVal::Composite {
                        ty: cty,
                        slots: slot_exprs,
                    } => {
                        if let Some(annot) = ty {
                            if annot != &cty {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::ParseError,
                                    *line,
                                    format!("type mismatch: expected `{annot}`, got `{cty}`"),
                                ));
                            }
                        }
                        let prefix = self.alloc_local_name(name);
                        let layout_slots = self.types.slots_of(&cty).unwrap().to_vec();
                        for (slot, expr_s) in layout_slots.iter().zip(slot_exprs.iter()) {
                            let sname = format!("{prefix}__{}", slot.suffix);
                            self.used_names.insert(sname.clone());
                            self.emit(*line, format!("{kw} {sname}: {} = {expr_s}", slot.ty));
                        }
                        self.bind_var(
                            name.clone(),
                            VarInfo::Composite {
                                prefix,
                                ty: cty,
                                is_var,
                            },
                        );
                    }
                    LoweredVal::Scalar {
                        expr: s_expr,
                        ty: sty,
                    } => {
                        let final_ty = ty.clone().unwrap_or(sty);
                        let lname = self.alloc_local_name(name);
                        if ty.is_some() || !final_ty.is_empty() {
                            self.emit(*line, format!("{kw} {lname}: {final_ty} = {s_expr}"));
                        } else {
                            self.emit(*line, format!("{kw} {lname} = {s_expr}"));
                        }
                        self.bind_var(
                            name.clone(),
                            VarInfo::Scalar {
                                lowered: lname,
                                ty: final_ty,
                                is_var,
                            },
                        );
                    }
                    LoweredVal::Void => {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            *line,
                            format!("cannot bind `{name}` to a `void` expression"),
                        ));
                    }
                }
            }
            Stmt::Assign { lhs, op, rhs, line } => {
                self.lower_assign(lhs, op.as_deref(), rhs, *line)?;
            }
            Stmt::For {
                line,
                par,
                iv,
                lo,
                hi,
                body,
            } => {
                let (lo_s, _) = self.lower_scalar(lo, Some("usize"))?;
                let (hi_s, _) = self.lower_scalar(hi, Some("usize"))?;
                let iv_low = self.alloc_local_name(iv);
                let kw = if *par { "par for" } else { "for" };
                self.emit(*line, format!("{kw} {iv_low} in {lo_s}..{hi_s} {{"));
                self.indent += 4;
                self.push_scope();
                self.bind_var(
                    iv.clone(),
                    VarInfo::Scalar {
                        lowered: iv_low,
                        ty: "usize".to_string(),
                        is_var: false,
                    },
                );
                for s in body {
                    self.lower_stmt(s)?;
                }
                self.pop_scope();
                self.indent -= 4;
                self.emit(*line, "}".to_string());
                if let Some(ref ctx) = self.inline_ctx {
                    if let Some(ref done) = ctx.done_flag {
                        self.emit(*line, format!("if {done} {{ break }}"));
                    }
                }
            }
            Stmt::While { cond, body, line } => {
                let (cond_s, _) = self.lower_scalar(cond, Some("bool"))?;
                self.emit(*line, format!("while {cond_s} {{"));
                self.indent += 4;
                self.push_scope();
                for s in body {
                    self.lower_stmt(s)?;
                }
                self.pop_scope();
                self.indent -= 4;
                self.emit(*line, "}".to_string());
                if let Some(ref ctx) = self.inline_ctx {
                    if let Some(ref done) = ctx.done_flag {
                        self.emit(*line, format!("if {done} {{ break }}"));
                    }
                }
            }
            Stmt::If {
                line,
                cond,
                then_b,
                else_b,
            } => {
                let (cond_s, _) = self.lower_scalar(cond, Some("bool"))?;
                self.emit(*line, format!("if {cond_s} {{"));
                self.indent += 4;
                self.push_scope();
                for s in then_b {
                    self.lower_stmt(s)?;
                }
                self.pop_scope();
                self.indent -= 4;
                if let Some(eb) = else_b {
                    self.emit(*line, "} else {".to_string());
                    self.indent += 4;
                    self.push_scope();
                    for s in eb {
                        self.lower_stmt(s)?;
                    }
                    self.pop_scope();
                    self.indent -= 4;
                }
                self.emit(*line, "}".to_string());
            }
            Stmt::Ret { expr, line } => {
                if self.inline_ctx.is_some() {
                    let expected_ty = self.inline_ctx.as_ref().unwrap().ret_ty.clone();
                    let target_slots = self.inline_ctx.as_ref().unwrap().ret_slots.clone();
                    let done_flag = self.inline_ctx.as_ref().unwrap().done_flag.clone();
                    if let Some(e) = expr {
                        let val = self.lower_value(e, Some(&expected_ty))?;
                        match val {
                            LoweredVal::Composite { ty, slots } => {
                                if ty != expected_ty {
                                    return Err(FrontendError::at_line(
                                        FrontendErrorKind::ParseError,
                                        *line,
                                        format!(
                                            "return type mismatch: expected `{expected_ty}`, got `{ty}`"
                                        ),
                                    ));
                                }
                                let layout_slots = self.types.slots_of(&ty).unwrap().to_vec();
                                let mut temps = Vec::with_capacity(slots.len());
                                for (s, sl) in slots.iter().zip(layout_slots.iter()) {
                                    let t = self.fresh_name("rval");
                                    self.emit(*line, format!("let {t}: {} = {s}", sl.ty));
                                    temps.push(t);
                                }
                                for (dst, src_t) in target_slots.iter().zip(temps.iter()) {
                                    self.emit(*line, format!("{dst} = {src_t}"));
                                }
                            }
                            LoweredVal::Scalar { expr: s, .. } => {
                                if let Some(dst) = target_slots.first() {
                                    self.emit(*line, format!("{dst} = {s}"));
                                }
                            }
                            LoweredVal::Void => {}
                        }
                    }
                    if let Some(done) = done_flag {
                        self.emit(*line, format!("{done} = true"));
                        self.emit(*line, "break".to_string());
                    }
                    return Ok(());
                }

                if let Some(e) = expr {
                    let rt = self.ret_ty.clone();
                    let (s, _) = self.lower_scalar(e, Some(&rt))?;
                    self.emit(*line, format!("ret {s}"));
                } else {
                    self.emit(*line, "ret".to_string());
                }
            }
            Stmt::Break { line } => self.emit(*line, "break".to_string()),
            Stmt::Continue { line } => self.emit(*line, "continue".to_string()),
            Stmt::Eval { expr } => {
                // Statement-position `match` lowers directly without allocating a result variable!
                if let ExprKind::Match { scrutinee, arms } = &expr.kind {
                    self.lower_match_stmt(scrutinee, arms, expr.line)?;
                    return Ok(());
                }
                let val = self.lower_value(expr, None)?;
                if let LoweredVal::Scalar { expr: s, .. } = val {
                    if !s.is_empty() {
                        self.emit(expr.line, s);
                    }
                }
            }
        }
        Ok(())
    }

    fn resolve_lvalue_path<'b>(&self, expr: &'b Expr) -> Option<(&'b str, Vec<&'b str>)> {
        match &expr.kind {
            ExprKind::Var(name) => Some((name.as_str(), Vec::new())),
            ExprKind::Field(base, fname) => {
                let (root, mut chain) = self.resolve_lvalue_path(base)?;
                chain.push(fname.as_str());
                Some((root, chain))
            }
            _ => None,
        }
    }

    fn lower_assign(
        &mut self,
        lhs: &Expr,
        op: Option<&str>,
        rhs: &Expr,
        line: usize,
    ) -> Result<(), FrontendError> {
        if let ExprKind::Idx(s_expr, i_expr) = &lhs.kind {
            let (sr, sty) = self.lower_scalar(s_expr, None)?;
            let elem_hint = parse_slice_type(&sty).map(|(_, e)| e.to_string());
            let (ir, _) = self.lower_scalar(i_expr, Some("usize"))?;
            let (vr, _) = self.lower_scalar(rhs, elem_hint.as_deref())?;
            let assign_op = op.unwrap_or("=");
            self.emit(line, format!("{sr}[{ir}] {assign_op} {vr}"));
            return Ok(());
        }

        let (root_name, chain) = self.resolve_lvalue_path(lhs).ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                "invalid assignment target",
            )
        })?;
        let info = self.lookup_var(root_name).cloned().ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::UnknownSymbol,
                line,
                format!("undefined variable `{root_name}`"),
            )
        })?;

        match info {
            VarInfo::Scalar {
                lowered,
                ty,
                is_var,
            } => {
                if !chain.is_empty() {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::StructFieldError,
                        line,
                        format!(
                            "cannot access field `{}` on non-struct type `{ty}`",
                            chain[0]
                        ),
                    ));
                }
                if !is_var {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("cannot assign to immutable `{root_name}` (declare with `var`)"),
                    ));
                }
                let (vr, _) = self.lower_scalar(rhs, Some(&ty))?;
                let assign_op = op.unwrap_or("=");
                self.emit(line, format!("{lowered} {assign_op} {vr}"));
            }
            VarInfo::Composite { prefix, ty, is_var } => {
                if !is_var {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("cannot assign to immutable `{root_name}` (declare with `var`)"),
                    ));
                }
                let mut cur_ty = ty.clone();
                let mut slot_offset = 0usize;
                for fname in &chain {
                    let sl = self.types.get_struct(&cur_ty).ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line,
                            format!("cannot access field `{fname}` on non-struct type `{cur_ty}`"),
                        )
                    })?;
                    let fl = sl.fields.iter().find(|f| f.name == *fname).ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line,
                            format!("struct `{cur_ty}` has no field `{fname}`"),
                        )
                    })?;
                    slot_offset += fl.slot_start;
                    cur_ty = fl.ty.clone();
                }

                let root_slots = self.types.slots_of(&ty).unwrap().to_vec();
                if let Some(target_slots) = self.types.slots_of(&cur_ty) {
                    if let Some(cop) = op {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!(
                                "compound assignment `{cop}` is not supported on composite type `{cur_ty}`"
                            ),
                        ));
                    }
                    let val = self.lower_value(rhs, Some(&cur_ty))?;
                    match val {
                        LoweredVal::Composite { ty: rty, slots } => {
                            if rty != cur_ty {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::ParseError,
                                    line,
                                    format!(
                                        "type mismatch in assignment: expected `{cur_ty}`, got `{rty}`"
                                    ),
                                ));
                            }
                            // Stage RHS slots into temporaries first so self-referential updates
                            // like `p = Point { x: p.y, y: p.x }` never alias!
                            let mut temps = Vec::with_capacity(slots.len());
                            for (s, fl) in slots.iter().zip(target_slots.iter()) {
                                let t = self.fresh_name("asg");
                                self.emit(line, format!("let {t}: {} = {s}", fl.ty));
                                temps.push(t);
                            }
                            for (k, t) in temps.iter().enumerate() {
                                let dst =
                                    format!("{prefix}__{}", root_slots[slot_offset + k].suffix);
                                self.emit(line, format!("{dst} = {t}"));
                            }
                        }
                        _ => {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                line,
                                format!("expected composite value of type `{cur_ty}`"),
                            ));
                        }
                    }
                } else {
                    let target_slot = &root_slots[slot_offset];
                    let dst = format!("{prefix}__{}", target_slot.suffix);
                    let (vr, _) = self.lower_scalar(rhs, Some(&target_slot.ty))?;
                    let assign_op = op.unwrap_or("=");
                    self.emit(line, format!("{dst} {assign_op} {vr}"));
                }
            }
        }
        Ok(())
    }

    fn lower_scalar(
        &mut self,
        expr: &Expr,
        hint: Option<&str>,
    ) -> Result<(String, String), FrontendError> {
        match self.lower_value(expr, hint)? {
            LoweredVal::Scalar { expr, ty } => Ok((expr, ty)),
            LoweredVal::Composite { ty, .. } => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                expr.line,
                format!("expected scalar expression, found composite value of type `{ty}`"),
            )),
            LoweredVal::Void => Ok((String::new(), "void".to_string())),
        }
    }

    fn lower_value(
        &mut self,
        expr: &Expr,
        hint: Option<&str>,
    ) -> Result<LoweredVal, FrontendError> {
        let line = expr.line;
        match &expr.kind {
            ExprKind::Int(v) => {
                let ty = hint.filter(|h| is_int_type(h)).unwrap_or("usize");
                Ok(LoweredVal::Scalar {
                    expr: v.to_string(),
                    ty: ty.to_string(),
                })
            }
            ExprKind::Float(s) => {
                let ty = hint.filter(|h| is_float_type(h)).unwrap_or("f32");
                Ok(LoweredVal::Scalar {
                    expr: s.clone(),
                    ty: ty.to_string(),
                })
            }
            ExprKind::Char(b) => {
                let ty = hint.filter(|h| is_int_type(h)).unwrap_or("u8");
                Ok(LoweredVal::Scalar {
                    expr: encode_char_literal(*b),
                    ty: ty.to_string(),
                })
            }
            ExprKind::Str(bs) => Ok(LoweredVal::Scalar {
                expr: encode_str_literal(bs),
                ty: "ro<u8>".to_string(),
            }),
            ExprKind::Bool(b) => Ok(LoweredVal::Scalar {
                expr: if *b { "true" } else { "false" }.to_string(),
                ty: "bool".to_string(),
            }),
            ExprKind::Var(name) => {
                let info = self.lookup_var(name).cloned().ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::UnknownSymbol,
                        line,
                        format!("undefined variable `{name}`"),
                    )
                })?;
                match info {
                    VarInfo::Scalar { lowered, ty, .. } => {
                        Ok(LoweredVal::Scalar { expr: lowered, ty })
                    }
                    VarInfo::Composite { prefix, ty, .. } => {
                        let slots = self
                            .types
                            .slots_of(&ty)
                            .unwrap()
                            .iter()
                            .map(|s| format!("{prefix}__{}", s.suffix))
                            .collect();
                        Ok(LoweredVal::Composite { ty, slots })
                    }
                }
            }
            ExprKind::Len(inner) => {
                let (s, _) = self.lower_scalar(inner, None)?;
                Ok(LoweredVal::Scalar {
                    expr: format!("#{s}"),
                    ty: "usize".to_string(),
                })
            }
            ExprKind::Neg(inner) => {
                let (s, ty) = if matches!(inner.kind, ExprKind::Int(_)) {
                    let t = hint.filter(|h| is_int_type(h)).unwrap_or("i64");
                    let (v, _) = self.lower_scalar(inner, Some(t))?;
                    (format!("-{v}"), t.to_string())
                } else {
                    let (v, t) = self.lower_scalar(inner, hint)?;
                    (format!("(-{v})"), t)
                };
                Ok(LoweredVal::Scalar { expr: s, ty })
            }
            ExprKind::Not(inner) => {
                let (s, _) = self.lower_scalar(inner, Some("bool"))?;
                Ok(LoweredVal::Scalar {
                    expr: format!("(!{s})"),
                    ty: "bool".to_string(),
                })
            }
            ExprKind::Idx(base, idx) => {
                let (bs, bty) = self.lower_scalar(base, None)?;
                let elem_ty = parse_slice_type(&bty)
                    .map(|(_, e)| e.to_string())
                    .unwrap_or_else(|| hint.unwrap_or("usize").to_string());
                let (is, _) = self.lower_scalar(idx, Some("usize"))?;
                Ok(LoweredVal::Scalar {
                    expr: format!("{bs}[{is}]"),
                    ty: elem_ty,
                })
            }
            ExprKind::Cast(dst_ty, inner) => {
                let (s, _) = self.lower_scalar(inner, None)?;
                Ok(LoweredVal::Scalar {
                    expr: format!("{dst_ty}({s})"),
                    ty: dst_ty.clone(),
                })
            }
            ExprKind::OkVal(inner) => {
                let res_ty = hint.unwrap_or(&self.ret_ty).to_string();
                let ok_h = parse_res_type(&res_ty).map(|(o, _)| o.to_string());
                let (s, _) = self.lower_scalar(inner, ok_h.as_deref())?;
                Ok(LoweredVal::Scalar {
                    expr: format!("ok({s})"),
                    ty: res_ty,
                })
            }
            ExprKind::ErrVal(inner) => {
                let res_ty = hint.unwrap_or(&self.ret_ty).to_string();
                let err_h = parse_res_type(&res_ty).map(|(_, e)| e.to_string());
                let (s, _) = self.lower_scalar(inner, err_h.as_deref())?;
                Ok(LoweredVal::Scalar {
                    expr: format!("err({s})"),
                    ty: res_ty,
                })
            }
            ExprKind::Try(inner) => {
                let (s, rty) = self.lower_scalar(inner, None)?;
                let ok_t = parse_res_type(&rty)
                    .map(|(o, _)| o.to_string())
                    .unwrap_or_else(|| hint.unwrap_or("usize").to_string());
                Ok(LoweredVal::Scalar {
                    expr: format!("{s}?"),
                    ty: ok_t,
                })
            }
            ExprKind::Bin(op, a, b) => {
                if matches!(op.as_str(), "&&" | "||") {
                    let (sa, _) = self.lower_scalar(a, Some("bool"))?;
                    let (sb, _) = self.lower_scalar(b, Some("bool"))?;
                    return Ok(LoweredVal::Scalar {
                        expr: format!("({sa} {op} {sb})"),
                        ty: "bool".to_string(),
                    });
                }
                if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
                    let ta = self.infer_expr_ty(a);
                    let tb = self.infer_expr_ty(b);
                    let cmp_hint = match (&ta, &tb) {
                        (InferredTy::Concrete(t), _) => Some(t.as_str()),
                        (_, InferredTy::Concrete(t)) => Some(t.as_str()),
                        (InferredTy::NegIntLit, _) | (_, InferredTy::NegIntLit) => Some("i64"),
                        (InferredTy::FloatLit, _) | (_, InferredTy::FloatLit) => Some("f32"),
                        (InferredTy::CharLit, _) | (_, InferredTy::CharLit) => Some("u8"),
                        _ => Some("usize"),
                    };
                    let (sa, _) = self.lower_scalar(a, cmp_hint)?;
                    let (sb, _) = self.lower_scalar(b, cmp_hint)?;
                    return Ok(LoweredVal::Scalar {
                        expr: format!("({sa} {op} {sb})"),
                        ty: "bool".to_string(),
                    });
                }
                let ty = self.resolve_inferred_scalar(self.infer_expr_ty(expr), hint);
                let (sa, _) = self.lower_scalar(a, Some(&ty))?;
                let (sb, _) = self.lower_scalar(b, Some(&ty))?;
                Ok(LoweredVal::Scalar {
                    expr: format!("({sa} {op} {sb})"),
                    ty,
                })
            }
            ExprKind::Sel(c, t, f) => {
                let (sc, _) = self.lower_scalar(c, Some("bool"))?;
                let tv = self.lower_value(t, hint)?;
                match tv {
                    LoweredVal::Composite {
                        ty: cty,
                        slots: t_slots,
                    } => {
                        let fv = self.lower_value(f, Some(&cty))?;
                        match fv {
                            LoweredVal::Composite {
                                ty: fty,
                                slots: f_slots,
                            } if fty == cty => {
                                let slots = t_slots
                                    .into_iter()
                                    .zip(f_slots)
                                    .map(|(ts, fs)| format!("({sc} ? {ts} : {fs})"))
                                    .collect();
                                Ok(LoweredVal::Composite { ty: cty, slots })
                            }
                            _ => Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                line,
                                format!("ternary branches must both have type `{cty}`"),
                            )),
                        }
                    }
                    LoweredVal::Scalar { expr: st, ty: tt } => {
                        let (sf, _) = self.lower_scalar(f, Some(&tt))?;
                        Ok(LoweredVal::Scalar {
                            expr: format!("({sc} ? {st} : {sf})"),
                            ty: tt,
                        })
                    }
                    LoweredVal::Void => Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        "ternary branch cannot be `void`",
                    )),
                }
            }
            ExprKind::Reduce { op, iv, hi, body } => {
                let (sh, _) = self.lower_scalar(hi, Some("usize"))?;
                let iv_low = self.alloc_local_name(iv);
                self.push_scope();
                self.bind_var(
                    iv.clone(),
                    VarInfo::Scalar {
                        lowered: iv_low.clone(),
                        ty: "usize".to_string(),
                        is_var: false,
                    },
                );
                let (sb, bty) = self.lower_scalar(body, hint)?;
                self.pop_scope();
                Ok(LoweredVal::Scalar {
                    expr: format!("{op}({iv_low} in 0..{sh} => {sb})"),
                    ty: hint.map(|s| s.to_string()).unwrap_or(bty),
                })
            }
            ExprKind::StructLit(name, field_inits) => {
                let layout = self
                    .types
                    .get_struct(name)
                    .ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::StructDefinitionError,
                            line,
                            format!("unknown struct `{name}`"),
                        )
                    })?
                    .clone();
                let mut init_map: HashMap<&str, &Expr> = HashMap::new();
                for (fname, fexpr) in field_inits {
                    if !layout.fields.iter().any(|f| f.name == *fname) {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            fexpr.line,
                            format!("struct `{name}` has no field `{fname}`"),
                        ));
                    }
                    if init_map.insert(fname.as_str(), fexpr).is_some() {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            fexpr.line,
                            format!("duplicate field `{fname}` in `{name}` literal"),
                        ));
                    }
                }
                let mut slots = Vec::with_capacity(layout.slots.len());
                for fl in &layout.fields {
                    let fexpr = init_map.get(fl.name.as_str()).ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line,
                            format!("missing field `{}` in `{name}` literal", fl.name),
                        )
                    })?;
                    let val = self.lower_value(fexpr, Some(&fl.ty))?;
                    match val {
                        LoweredVal::Composite {
                            ty: fty,
                            slots: fslots,
                        } => {
                            if fty != fl.ty {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::StructFieldError,
                                    fexpr.line,
                                    format!(
                                        "field `{}` of `{name}` expects `{}`, got `{fty}`",
                                        fl.name, fl.ty
                                    ),
                                ));
                            }
                            slots.extend(fslots);
                        }
                        LoweredVal::Scalar { expr: s, .. } => {
                            if self.types.is_composite(&fl.ty) {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::StructFieldError,
                                    fexpr.line,
                                    format!(
                                        "field `{}` of `{name}` expects composite `{}`",
                                        fl.name, fl.ty
                                    ),
                                ));
                            }
                            slots.push(s);
                        }
                        LoweredVal::Void => {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::StructFieldError,
                                fexpr.line,
                                format!("field `{}` cannot be initialized with `void`", fl.name),
                            ));
                        }
                    }
                }
                Ok(LoweredVal::Composite {
                    ty: name.clone(),
                    slots,
                })
            }
            ExprKind::Field(base, fname) => {
                let bv = self.lower_value(base, None)?;
                let (bty, bslots) = match bv {
                    LoweredVal::Composite { ty, slots } => (ty, slots),
                    LoweredVal::Scalar { ty, .. } => {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line,
                            format!("cannot access field `{fname}` on non-struct type `{ty}`"),
                        ));
                    }
                    LoweredVal::Void => {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line,
                            format!("cannot access field `{fname}` on `void`"),
                        ));
                    }
                };
                let sl = self.types.get_struct(&bty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::StructFieldError,
                        line,
                        format!("cannot access field `{fname}` on non-struct type `{bty}`"),
                    )
                })?;
                let fl = sl.fields.iter().find(|f| f.name == *fname).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::StructFieldError,
                        line,
                        format!("struct `{bty}` has no field `{fname}`"),
                    )
                })?;
                let sub = bslots[fl.slot_start..fl.slot_start + fl.slot_len].to_vec();
                if self.types.is_composite(&fl.ty) {
                    Ok(LoweredVal::Composite {
                        ty: fl.ty.clone(),
                        slots: sub,
                    })
                } else {
                    Ok(LoweredVal::Scalar {
                        expr: sub.into_iter().next().unwrap(),
                        ty: fl.ty.clone(),
                    })
                }
            }
            ExprKind::Path(ty_name, member) => {
                self.lower_enum_ctor(ty_name, member, &[], false, line)
            }
            ExprKind::PathCall(ty_name, member, args) => {
                // Check associated `impl` function/method FIRST, then enum variant constructor.
                if let Some(mangled) = self.fns.methods.get(&(ty_name.clone(), member.clone())) {
                    let mangled = mangled.clone();
                    return self.lower_callable_call(&mangled, None, args, line);
                }
                if self.types.get_enum(ty_name).is_some() {
                    return self.lower_enum_ctor(ty_name, member, args, true, line);
                }
                Err(FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    line,
                    format!("unknown associated function or enum variant `{ty_name}::{member}`"),
                ))
            }
            ExprKind::Call(name, args) => {
                // Built-in `min`, `max`, `fma`
                if (name == "min" || name == "max") && args.len() == 2 {
                    let ty = self.resolve_inferred_scalar(self.infer_expr_ty(&args[0]), hint);
                    let (a0, _) = self.lower_scalar(&args[0], Some(&ty))?;
                    let (a1, _) = self.lower_scalar(&args[1], Some(&ty))?;
                    return Ok(LoweredVal::Scalar {
                        expr: format!("{name}({a0}, {a1})"),
                        ty,
                    });
                }
                if name == "fma" && args.len() == 3 {
                    let ty = self.resolve_inferred_scalar(
                        self.infer_expr_ty(&args[0]),
                        hint.or(Some("f32")),
                    );
                    let (a0, _) = self.lower_scalar(&args[0], Some(&ty))?;
                    let (a1, _) = self.lower_scalar(&args[1], Some(&ty))?;
                    let (a2, _) = self.lower_scalar(&args[2], Some(&ty))?;
                    return Ok(LoweredVal::Scalar {
                        expr: format!("fma({a0}, {a1}, {a2})"),
                        ty,
                    });
                }
                if self.fns.by_name.contains_key(name) {
                    return self.lower_callable_call(name, None, args, line);
                }
                // External / imported `use` function: lower all args directly.
                let mut flat_args = Vec::new();
                for a in args {
                    match self.lower_value(a, None)? {
                        LoweredVal::Scalar { expr: s, .. } => flat_args.push(s),
                        LoweredVal::Composite { slots, .. } => flat_args.extend(slots),
                        LoweredVal::Void => {}
                    }
                }
                Ok(LoweredVal::Scalar {
                    expr: format!("{name}({})", flat_args.join(", ")),
                    ty: hint.unwrap_or("usize").to_string(),
                })
            }
            ExprKind::Method(recv, mname, args) => {
                // Determine if receiver is a composite type; if not, preserve built-in `!N3` methods!
                let recv_val = self.lower_value(recv, None)?;
                match recv_val {
                    LoweredVal::Composite { ty, slots } => {
                        let mangled = self
                            .fns
                            .methods
                            .get(&(ty.clone(), mname.clone()))
                            .cloned()
                            .ok_or_else(|| {
                                FrontendError::at_line(
                                    FrontendErrorKind::UnknownSymbol,
                                    line,
                                    format!("unknown method `{mname}` on type `{ty}`"),
                                )
                            })?;
                        let recv_lvalue = self.resolve_lvalue_path(recv).map(|(r, c)| {
                            (
                                r.to_string(),
                                c.into_iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                            )
                        });
                        self.lower_callable_call(
                            &mangled,
                            Some((ty, slots, recv_lvalue)),
                            args,
                            line,
                        )
                    }
                    LoweredVal::Scalar { expr: sr, .. } => {
                        // Preserve `!N3` built-in slice intrinsics (`.at`, `.at_ci`, `.put`, `.swap`)
                        let mut arg_strs = Vec::with_capacity(args.len());
                        for a in args {
                            let (s, _) = self.lower_scalar(a, None)?;
                            arg_strs.push(s);
                        }
                        let rty = match mname.as_str() {
                            "at" | "at_ci" | "swap" => "bool",
                            "put" => "usize",
                            _ => hint.unwrap_or("usize"),
                        };
                        Ok(LoweredVal::Scalar {
                            expr: format!("{sr}.{mname}({})", arg_strs.join(", ")),
                            ty: rty.to_string(),
                        })
                    }
                    LoweredVal::Void => Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("cannot call method `.{mname}` on `void`"),
                    )),
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.lower_match_expr(scrutinee, arms, hint, line)
            }
            ExprKind::ArenaAlloc(_, _, _) => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                "`arena_alloc<T>(ar, n)` must be bound with `let buf = arena_alloc<T>(ar, n)`",
            )),
        }
    }

    fn lower_enum_ctor(
        &mut self,
        enum_name: &str,
        variant_name: &str,
        args: &[Expr],
        has_parens: bool,
        line: usize,
    ) -> Result<LoweredVal, FrontendError> {
        let elayout = self
            .types
            .get_enum(enum_name)
            .ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    line,
                    format!("unknown enum `{enum_name}`"),
                )
            })?
            .clone();
        let vlayout = elayout
            .variants
            .iter()
            .find(|v| v.name == variant_name)
            .ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::UnknownEnumVariant,
                    line,
                    format!("unknown variant `{variant_name}` on enum `{enum_name}`"),
                )
            })?;

        if args.len() != vlayout.payload_tys.len() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumPayloadMismatch,
                line,
                format!(
                    "enum variant `{enum_name}::{variant_name}` expects {} payload field(s), got {}",
                    vlayout.payload_tys.len(),
                    args.len()
                ),
            ));
        }
        if has_parens && vlayout.payload_tys.is_empty() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumPayloadMismatch,
                line,
                format!(
                    "unit enum variant `{enum_name}::{variant_name}` takes no payload parentheses"
                ),
            ));
        }

        let mut slot_vals: Vec<String> = elayout
            .slots
            .iter()
            .map(|s| default_zero_expr(&s.ty))
            .collect();
        slot_vals[0] = vlayout.tag.to_string();

        for ((arg, expected_pty), dst_indices) in args
            .iter()
            .zip(vlayout.payload_tys.iter())
            .zip(vlayout.field_slot_indices.iter())
        {
            let av = self.lower_value(arg, Some(expected_pty))?;
            match av {
                LoweredVal::Composite { ty, slots } => {
                    if &ty != expected_pty {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::EnumPayloadMismatch,
                            arg.line,
                            format!(
                                "enum variant `{enum_name}::{variant_name}` payload expects `{expected_pty}`, got `{ty}`"
                            ),
                        ));
                    }
                    for (&dst_idx, val_s) in dst_indices.iter().zip(slots) {
                        slot_vals[dst_idx] = val_s;
                    }
                }
                LoweredVal::Scalar { expr: s, .. } => {
                    if self.types.is_composite(expected_pty) {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::EnumPayloadMismatch,
                            arg.line,
                            format!(
                                "enum variant `{enum_name}::{variant_name}` payload expects `{expected_pty}`"
                            ),
                        ));
                    }
                    slot_vals[dst_indices[0]] = s;
                }
                LoweredVal::Void => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        arg.line,
                        "enum payload cannot be `void`",
                    ));
                }
            }
        }

        Ok(LoweredVal::Composite {
            ty: enum_name.to_string(),
            slots: slot_vals,
        })
    }

    #[allow(clippy::type_complexity)]
    fn lower_callable_call(
        &mut self,
        name: &str,
        receiver: Option<(String, Vec<String>, Option<(String, Vec<String>)>)>,
        args: &[Expr],
        line: usize,
    ) -> Result<LoweredVal, FrontendError> {
        let def = self
            .fns
            .by_name
            .get(name)
            .ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    line,
                    format!("undefined function `{name}`"),
                )
            })?
            .clone();

        let expected_user_args = if receiver.is_some() {
            if def.params.is_empty() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    format!("associated function `{name}` does not take `self`"),
                ));
            }
            def.params.len() - 1
        } else {
            def.params.len()
        };

        if args.len() != expected_user_args {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                format!(
                    "`{name}` expects {expected_user_args} argument(s), got {}",
                    args.len()
                ),
            ));
        }

        // Evaluate receiver + user args into per-parameter LoweredVals.
        let mut param_vals: Vec<LoweredVal> = Vec::with_capacity(def.params.len());
        let mut recv_lvalue = None;
        let mut param_idx = 0usize;
        if let Some((rty, rslots, lval)) = receiver {
            let expected_self_ty = &def.params[0].1;
            if &rty != expected_self_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    format!("`{name}` expects receiver `{expected_self_ty}`, got `{rty}`"),
                ));
            }
            recv_lvalue = lval;
            param_vals.push(LoweredVal::Composite {
                ty: rty,
                slots: rslots,
            });
            param_idx = 1;
        }

        for (index, (arg, (_, pty))) in args.iter().zip(def.params[param_idx..].iter()).enumerate()
        {
            let val = self.lower_value(arg, Some(pty))?;
            if let LoweredVal::Composite { ref ty, .. } = val {
                if ty != pty {
                    // Only relabel this existing rejection for the stored
                    // value, never the receiver, index, key or a user call.
                    let operation = if def.generated_container_write && pty == "i64" {
                        match (name, param_idx + index) {
                            ("noesis_vec_push", 1) => Some("Vec::push"),
                            ("noesis_vec_set", 2) => Some("Vec::set"),
                            ("noesis_map_set", 2) => Some("Map::set"),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let message = if let Some(operation) = operation {
                        format!(
                            "`{operation}` stores scalar `i64` values; cannot store composite `{ty}`"
                        )
                    } else {
                        format!("argument to `{name}` expects `{pty}`, got `{ty}`")
                    };
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        arg.line,
                        message,
                    ));
                }
            } else if self.types.is_composite(pty) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    arg.line,
                    format!("argument to `{name}` expects composite `{pty}`"),
                ));
            }
            param_vals.push(val);
        }

        // Non-inlined functions: emit direct call with scalarized arguments!
        if !def.needs_inline {
            let mut flat_args = Vec::new();
            for v in param_vals {
                match v {
                    LoweredVal::Scalar { expr, .. } => flat_args.push(expr),
                    LoweredVal::Composite { slots, .. } => flat_args.extend(slots),
                    LoweredVal::Void => {}
                }
            }
            let call_expr = format!("{}({})", def.lowered_name, flat_args.join(", "));
            if def.ret_ty == "void" {
                self.emit(line, call_expr);
                return Ok(LoweredVal::Void);
            }
            return Ok(LoweredVal::Scalar {
                expr: call_expr,
                ty: def.ret_ty.clone(),
            });
        }

        // Inlined composite-returning or `mut self` call!
        if self.inline_stack.contains(&def.lowered_name) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                format!(
                    "recursive composite-returning function `{}` is not supported",
                    def.lowered_name
                ),
            ));
        }

        // Stage parameters into fresh local bindings so every argument is evaluated once.
        let mut staged_bindings: Vec<(String, VarInfo)> = Vec::new();
        let mut mut_self_prefix: Option<String> = None;
        for ((pname, pty), pval) in def.params.iter().zip(param_vals) {
            let is_mut_self = def.mut_self && pname == "self";
            let kw = if is_mut_self { "var" } else { "let" };
            match pval {
                LoweredVal::Composite { ty, slots } => {
                    let prefix = self.fresh_name(&format!("in_{pname}"));
                    let layout_slots = self.types.slots_of(&ty).unwrap().to_vec();
                    for (sl, sexpr) in layout_slots.iter().zip(slots.iter()) {
                        let sname = format!("{prefix}__{}", sl.suffix);
                        self.used_names.insert(sname.clone());
                        self.emit(line, format!("{kw} {sname}: {} = {sexpr}", sl.ty));
                    }
                    if is_mut_self {
                        mut_self_prefix = Some(prefix.clone());
                    }
                    staged_bindings.push((
                        pname.clone(),
                        VarInfo::Composite {
                            prefix,
                            ty,
                            is_var: is_mut_self,
                        },
                    ));
                }
                LoweredVal::Scalar { expr, .. } => {
                    let lname = self.fresh_name(&format!("in_{pname}"));
                    self.emit(line, format!("let {lname}: {pty} = {expr}"));
                    staged_bindings.push((
                        pname.clone(),
                        VarInfo::Scalar {
                            lowered: lname,
                            ty: pty.clone(),
                            is_var: false,
                        },
                    ));
                }
                LoweredVal::Void => {}
            }
        }

        // Declare mutable result slot(s) for the inlined return value.
        let ret_is_composite = self.types.is_composite(&def.ret_ty);
        let mut ret_slots = Vec::new();
        if ret_is_composite {
            let rprefix = self.fresh_name("ret");
            let layout_slots = self.types.slots_of(&def.ret_ty).unwrap().to_vec();
            for sl in &layout_slots {
                let sname = format!("{rprefix}__{}", sl.suffix);
                self.used_names.insert(sname.clone());
                self.emit(
                    line,
                    format!("var {sname}: {} = {}", sl.ty, default_zero_expr(&sl.ty)),
                );
                ret_slots.push(sname);
            }
        } else if def.ret_ty != "void" {
            let rname = self.fresh_name("ret");
            self.emit(
                line,
                format!(
                    "var {rname}: {} = {}",
                    def.ret_ty,
                    default_zero_expr(&def.ret_ty)
                ),
            );
            ret_slots.push(rname);
        }

        let needs_early_guard = has_non_tail_ret(&def.body);
        let done_flag = if needs_early_guard {
            let df = self.fresh_name("rdone");
            self.emit(line, format!("var {df}: bool = false"));
            let once = self.fresh_name("once");
            self.emit(line, format!("for {once} in 0..1 {{"));
            self.indent += 4;
            Some(df)
        } else {
            None
        };

        // Swap scope & inline context cleanly so the inlined function sees ONLY its own params.
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        let saved_ctx = self.inline_ctx.replace(InlineRetCtx {
            ret_ty: def.ret_ty.clone(),
            ret_slots: ret_slots.clone(),
            done_flag: done_flag.clone(),
        });
        for (k, v) in staged_bindings {
            self.bind_var(k, v);
        }
        self.inline_stack.push(def.lowered_name.clone());

        let body_res = (|| -> Result<(), FrontendError> {
            for st in &def.body {
                self.lower_stmt(st)?;
            }
            Ok(())
        })();

        self.inline_stack.pop();
        self.inline_ctx = saved_ctx;
        self.scopes = saved_scopes;
        body_res?;

        if done_flag.is_some() {
            self.indent -= 4;
            self.emit(line, "}".to_string());
        }

        // Write back mutated `self` slots into the caller's receiver lvalue!
        if def.mut_self {
            let (rname, chain) = recv_lvalue.ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    format!(
                        "mutating method `{}` requires a mutable variable receiver",
                        def.lowered_name
                    ),
                )
            })?;
            let rinfo = self.lookup_var(&rname).cloned().ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    line,
                    format!("undefined variable `{rname}`"),
                )
            })?;
            if let (
                Some(self_prefix),
                VarInfo::Composite {
                    prefix, ty, is_var, ..
                },
            ) = (mut_self_prefix, rinfo)
            {
                if !is_var {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!(
                            "cannot call mutating method `{}` on immutable `{rname}` (declare with `var`)",
                            def.lowered_name
                        ),
                    ));
                }
                let mut cur_ty = ty.clone();
                let mut offset = 0usize;
                for fname in &chain {
                    let sl = self.types.get_struct(&cur_ty).unwrap();
                    let fl = sl.fields.iter().find(|f| f.name == *fname).unwrap();
                    offset += fl.slot_start;
                    cur_ty = fl.ty.clone();
                }
                let root_slots = self.types.slots_of(&ty).unwrap().to_vec();
                let self_slots = self.types.slots_of(&cur_ty).unwrap().to_vec();
                for (k, ssl) in self_slots.iter().enumerate() {
                    let dst = format!("{prefix}__{}", root_slots[offset + k].suffix);
                    let src = format!("{self_prefix}__{}", ssl.suffix);
                    self.emit(line, format!("{dst} = {src}"));
                }
            }
        }

        if ret_is_composite {
            Ok(LoweredVal::Composite {
                ty: def.ret_ty,
                slots: ret_slots,
            })
        } else if def.ret_ty == "void" {
            Ok(LoweredVal::Void)
        } else {
            Ok(LoweredVal::Scalar {
                expr: ret_slots.into_iter().next().unwrap(),
                ty: def.ret_ty,
            })
        }
    }

    // ------------------------------------------------------------------------
    // Exhaustive `match` validation & lowering (statement + expression forms)
    // ------------------------------------------------------------------------

    fn validate_and_stage_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        line: usize,
    ) -> Result<(MatchScrutinee, Vec<ValidatedArm>), FrontendError> {
        if arms.is_empty() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::NonExhaustiveMatch,
                line,
                "empty `match` expression has no arms",
            ));
        }

        let sval = self.lower_value(scrutinee, None)?;
        match sval {
            LoweredVal::Composite { ty, slots } => {
                let elayout = self
                    .types
                    .get_enum(&ty)
                    .ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            scrutinee.line,
                            format!("`match` scrutinee `{ty}` is not an enum or scalar"),
                        )
                    })?
                    .clone();

                // Stage scrutinee into immutable locals if any slot is a non-identifier expression.
                let needs_stage = slots.iter().any(|s| !is_simple_ident(s));
                let staged_slots = if needs_stage {
                    let sp = self.fresh_name("scrut");
                    let mut v = Vec::with_capacity(slots.len());
                    for (slot_expr, fl) in slots.iter().zip(elayout.slots.iter()) {
                        let sname = format!("{sp}__{}", fl.suffix);
                        self.used_names.insert(sname.clone());
                        self.emit(
                            scrutinee.line,
                            format!("let {sname}: {} = {slot_expr}", fl.ty),
                        );
                        v.push(sname);
                    }
                    v
                } else {
                    slots
                };

                let mut seen_variants: HashSet<usize> = HashSet::new();
                let mut has_wildcard = false;
                let mut validated = Vec::with_capacity(arms.len());

                for (arm_idx, arm) in arms.iter().enumerate() {
                    if has_wildcard {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::DuplicateMatchArm,
                            arm.line,
                            "unreachable match arm after wildcard `_`",
                        ));
                    }
                    match &arm.pat {
                        MatchPat::Wildcard => {
                            has_wildcard = true;
                            validated.push(ValidatedArm {
                                cond: None,
                                bindings: Vec::new(),
                                arm_idx,
                            });
                        }
                        MatchPat::Variant {
                            enum_name,
                            variant,
                            has_parens,
                            bindings,
                        } => {
                            if enum_name != &ty {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::UnknownEnumVariant,
                                    arm.line,
                                    format!("match arm uses enum `{enum_name}`, expected `{ty}`"),
                                ));
                            }
                            let v_idx = elayout
                                .variants
                                .iter()
                                .position(|v| v.name == *variant)
                                .ok_or_else(|| {
                                    FrontendError::at_line(
                                        FrontendErrorKind::UnknownEnumVariant,
                                        arm.line,
                                        format!("unknown variant `{variant}` on enum `{ty}`"),
                                    )
                                })?;
                            let vlayout = &elayout.variants[v_idx];
                            if bindings.len() != vlayout.payload_tys.len() {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::EnumPayloadMismatch,
                                    arm.line,
                                    format!(
                                        "enum variant `{ty}::{variant}` expects {} payload field(s), got {}",
                                        vlayout.payload_tys.len(),
                                        bindings.len()
                                    ),
                                ));
                            }
                            if *has_parens && vlayout.payload_tys.is_empty() {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::EnumPayloadMismatch,
                                    arm.line,
                                    format!(
                                        "unit enum variant `{ty}::{variant}` takes no payload parentheses"
                                    ),
                                ));
                            }
                            if !seen_variants.insert(v_idx) {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::DuplicateMatchArm,
                                    arm.line,
                                    format!("duplicate match arm for `{ty}::{variant}`"),
                                ));
                            }

                            let mut arm_bindings = Vec::new();
                            for ((b_opt, pty), slot_indices) in bindings
                                .iter()
                                .zip(vlayout.payload_tys.iter())
                                .zip(vlayout.field_slot_indices.iter())
                            {
                                if let Some(bname) = b_opt {
                                    let src_slots: Vec<String> = slot_indices
                                        .iter()
                                        .map(|&idx| staged_slots[idx].clone())
                                        .collect();
                                    arm_bindings.push((bname.clone(), pty.clone(), src_slots));
                                }
                            }
                            validated.push(ValidatedArm {
                                cond: Some(format!("{} == {}", staged_slots[0], vlayout.tag)),
                                bindings: arm_bindings,
                                arm_idx,
                            });
                        }
                        _ => {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                arm.line,
                                format!("expected enum variant pattern for `{ty}` or `_`"),
                            ));
                        }
                    }
                }

                // CRITICAL COMPILER SAFETY CHECK: Compile-Time Exhaustiveness Verification!
                if !has_wildcard {
                    let missing: Vec<&str> = elayout
                        .variants
                        .iter()
                        .enumerate()
                        .filter(|(idx, _)| !seen_variants.contains(idx))
                        .map(|(_, v)| v.name.as_str())
                        .collect();
                    if !missing.is_empty() {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::NonExhaustiveMatch,
                            line,
                            format!(
                                "non-exhaustive match on enum '{ty}': missing variant(s): {}",
                                missing.join(", ")
                            ),
                        ));
                    }
                }

                Ok((MatchScrutinee::Enum, validated))
            }
            LoweredVal::Scalar { expr: s_expr, ty } => {
                let staged = if is_simple_ident(&s_expr) {
                    s_expr
                } else {
                    let name = self.fresh_name("scrut");
                    self.emit(scrutinee.line, format!("let {name}: {ty} = {s_expr}"));
                    name
                };
                let mut has_wildcard = false;
                let mut seen_true = false;
                let mut seen_false = false;
                let mut validated = Vec::with_capacity(arms.len());
                for (arm_idx, arm) in arms.iter().enumerate() {
                    if has_wildcard {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::DuplicateMatchArm,
                            arm.line,
                            "unreachable match arm after wildcard `_`",
                        ));
                    }
                    match &arm.pat {
                        MatchPat::Wildcard => {
                            has_wildcard = true;
                            validated.push(ValidatedArm {
                                cond: None,
                                bindings: Vec::new(),
                                arm_idx,
                            });
                        }
                        MatchPat::IntLit(v) => {
                            validated.push(ValidatedArm {
                                cond: Some(format!("{staged} == {v}")),
                                bindings: Vec::new(),
                                arm_idx,
                            });
                        }
                        MatchPat::BoolLit(b) => {
                            if *b {
                                seen_true = true;
                            } else {
                                seen_false = true;
                            }
                            let lit = if *b { "true" } else { "false" };
                            validated.push(ValidatedArm {
                                cond: Some(format!("{staged} == {lit}")),
                                bindings: Vec::new(),
                                arm_idx,
                            });
                        }
                        MatchPat::Variant {
                            enum_name, variant, ..
                        } => {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                arm.line,
                                format!(
                                    "cannot match scalar `{ty}` against enum variant `{enum_name}::{variant}`"
                                ),
                            ));
                        }
                    }
                }
                let bool_exhaustive = ty == "bool" && seen_true && seen_false;
                if !has_wildcard && !bool_exhaustive {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::NonExhaustiveMatch,
                        line,
                        format!("non-exhaustive match on `{ty}`: add a wildcard `_` arm"),
                    ));
                }
                Ok((MatchScrutinee::Scalar, validated))
            }
            LoweredVal::Void => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                "cannot `match` on a `void` expression",
            )),
        }
    }

    fn emit_arm_bindings(&mut self, bindings: &[(String, String, Vec<String>)], line: usize) {
        for (bname, pty, src_slots) in bindings {
            if let Some(layout_slots) = self.types.slots_of(pty) {
                let prefix = self.fresh_name(&format!("arm_{bname}"));
                let layout_slots = layout_slots.to_vec();
                for (fl, src_s) in layout_slots.iter().zip(src_slots.iter()) {
                    let sname = format!("{prefix}__{}", fl.suffix);
                    self.used_names.insert(sname.clone());
                    self.emit(line, format!("let {sname}: {} = {src_s}", fl.ty));
                }
                self.bind_var(
                    bname.clone(),
                    VarInfo::Composite {
                        prefix,
                        ty: pty.clone(),
                        is_var: false,
                    },
                );
            } else {
                let lname = self.fresh_name(&format!("arm_{bname}"));
                self.emit(line, format!("let {lname}: {pty} = {}", src_slots[0]));
                self.bind_var(
                    bname.clone(),
                    VarInfo::Scalar {
                        lowered: lname,
                        ty: pty.clone(),
                        is_var: false,
                    },
                );
            }
        }
    }

    fn lower_match_stmt(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        line: usize,
    ) -> Result<(), FrontendError> {
        let (_, validated) = self.validate_and_stage_match(scrutinee, arms, line)?;
        let n = validated.len();
        for (pos, varm) in validated.iter().enumerate() {
            let arm = &arms[varm.arm_idx];
            if n > 1 {
                if pos == 0 {
                    let cond = varm.cond.as_deref().unwrap_or("true");
                    self.emit(arm.line, format!("if {cond} {{"));
                } else if pos + 1 == n {
                    self.emit(arm.line, "} else {".to_string());
                } else {
                    let cond = varm.cond.as_deref().unwrap_or("true");
                    self.emit(arm.line, format!("}} else if {cond} {{"));
                }
                self.indent += 4;
            }
            self.push_scope();
            self.emit_arm_bindings(&varm.bindings, arm.line);
            match &arm.body {
                ArmBody::Block(stmts) => {
                    for s in stmts {
                        self.lower_stmt(s)?;
                    }
                }
                ArmBody::Stmt(st) => {
                    self.lower_stmt(st)?;
                }
                ArmBody::Expr(e) => {
                    let val = self.lower_value(e, None)?;
                    if let LoweredVal::Scalar { expr: s, .. } = val {
                        if !s.is_empty() {
                            self.emit(e.line, s);
                        }
                    }
                }
            }
            self.pop_scope();
            if n > 1 {
                self.indent -= 4;
            }
        }
        if n > 1 {
            self.emit(line, "}".to_string());
        }
        Ok(())
    }

    fn lower_match_expr(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        hint: Option<&str>,
        line: usize,
    ) -> Result<LoweredVal, FrontendError> {
        let (_, validated) = self.validate_and_stage_match(scrutinee, arms, line)?;

        // Determine match expression result type (hint takes priority, else infer across all arms).
        let res_ty = if let Some(h) = hint {
            h.to_string()
        } else {
            self.infer_match_result_ty(&validated, arms)
        };

        if res_ty == "void" {
            // Lower as statement-only match!
            let n = validated.len();
            for (pos, varm) in validated.iter().enumerate() {
                let arm = &arms[varm.arm_idx];
                if n > 1 {
                    if pos == 0 {
                        let cond = varm.cond.as_deref().unwrap_or("true");
                        self.emit(arm.line, format!("if {cond} {{"));
                    } else if pos + 1 == n {
                        self.emit(arm.line, "} else {".to_string());
                    } else {
                        let cond = varm.cond.as_deref().unwrap_or("true");
                        self.emit(arm.line, format!("}} else if {cond} {{"));
                    }
                    self.indent += 4;
                }
                self.push_scope();
                self.emit_arm_bindings(&varm.bindings, arm.line);
                match &arm.body {
                    ArmBody::Block(stmts) => {
                        for s in stmts {
                            self.lower_stmt(s)?;
                        }
                    }
                    ArmBody::Stmt(st) => self.lower_stmt(st)?,
                    ArmBody::Expr(e) => {
                        let _ = self.lower_value(e, None)?;
                    }
                }
                self.pop_scope();
                if n > 1 {
                    self.indent -= 4;
                }
            }
            if n > 1 {
                self.emit(line, "}".to_string());
            }
            return Ok(LoweredVal::Void);
        }

        // Allocate mutable accumulator variable(s) for the match expression result.
        let is_comp = self.types.is_composite(&res_ty);
        let mut res_slots = Vec::new();
        if is_comp {
            let prefix = self.fresh_name("match");
            let layout_slots = self.types.slots_of(&res_ty).unwrap().to_vec();
            for sl in &layout_slots {
                let sname = format!("{prefix}__{}", sl.suffix);
                self.used_names.insert(sname.clone());
                self.emit(
                    line,
                    format!("var {sname}: {} = {}", sl.ty, default_zero_expr(&sl.ty)),
                );
                res_slots.push(sname);
            }
        } else {
            let rname = self.fresh_name("match");
            self.emit(
                line,
                format!("var {rname}: {res_ty} = {}", default_zero_expr(&res_ty)),
            );
            res_slots.push(rname);
        }

        let n = validated.len();
        for (pos, varm) in validated.iter().enumerate() {
            let arm = &arms[varm.arm_idx];
            if n > 1 {
                if pos == 0 {
                    let cond = varm.cond.as_deref().unwrap_or("true");
                    self.emit(arm.line, format!("if {cond} {{"));
                } else if pos + 1 == n {
                    self.emit(arm.line, "} else {".to_string());
                } else {
                    let cond = varm.cond.as_deref().unwrap_or("true");
                    self.emit(arm.line, format!("}} else if {cond} {{"));
                }
                self.indent += 4;
            }
            self.push_scope();
            self.emit_arm_bindings(&varm.bindings, arm.line);
            match &arm.body {
                ArmBody::Expr(e) => {
                    self.assign_match_arm_result(e, &res_ty, &res_slots, line)?;
                }
                ArmBody::Stmt(st) => {
                    self.lower_stmt(st)?;
                }
                ArmBody::Block(stmts) => {
                    if let Some((last, prefix)) = stmts.split_last() {
                        for s in prefix {
                            self.lower_stmt(s)?;
                        }
                        if let Stmt::Eval { expr: tail } = last {
                            self.assign_match_arm_result(tail, &res_ty, &res_slots, tail.line)?;
                        } else {
                            self.lower_stmt(last)?;
                        }
                    }
                }
            }
            self.pop_scope();
            if n > 1 {
                self.indent -= 4;
            }
        }
        if n > 1 {
            self.emit(line, "}".to_string());
        }

        if is_comp {
            Ok(LoweredVal::Composite {
                ty: res_ty,
                slots: res_slots,
            })
        } else {
            Ok(LoweredVal::Scalar {
                expr: res_slots.into_iter().next().unwrap(),
                ty: res_ty,
            })
        }
    }

    fn assign_match_arm_result(
        &mut self,
        expr: &Expr,
        res_ty: &str,
        res_slots: &[String],
        line: usize,
    ) -> Result<(), FrontendError> {
        let val = self.lower_value(expr, Some(res_ty))?;
        match val {
            LoweredVal::Composite { ty, slots } => {
                if ty != res_ty {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("match arm type mismatch: expected `{res_ty}`, got `{ty}`"),
                    ));
                }
                for (dst, src) in res_slots.iter().zip(slots.iter()) {
                    self.emit(expr.line, format!("{dst} = {src}"));
                }
            }
            LoweredVal::Scalar { expr: s, .. } => {
                self.emit(expr.line, format!("{} = {s}", res_slots[0]));
            }
            LoweredVal::Void => {}
        }
        Ok(())
    }

    fn infer_match_result_ty(&mut self, validated: &[ValidatedArm], arms: &[MatchArm]) -> String {
        let mut best: Option<InferredTy> = None;
        for varm in validated {
            self.push_scope();
            for (bname, pty, _) in &varm.bindings {
                if self.types.is_composite(pty) {
                    self.bind_var(
                        bname.clone(),
                        VarInfo::Composite {
                            prefix: bname.clone(),
                            ty: pty.clone(),
                            is_var: false,
                        },
                    );
                } else {
                    self.bind_var(
                        bname.clone(),
                        VarInfo::Scalar {
                            lowered: bname.clone(),
                            ty: pty.clone(),
                            is_var: false,
                        },
                    );
                }
            }
            let arm_ty = match &arms[varm.arm_idx].body {
                ArmBody::Expr(e) => self.infer_expr_ty(e),
                ArmBody::Stmt(st) => match st.as_ref() {
                    Stmt::Ret { .. } | Stmt::Break { .. } | Stmt::Continue { .. } => {
                        InferredTy::Never
                    }
                    _ => InferredTy::Void,
                },
                ArmBody::Block(stmts) => match stmts.last() {
                    Some(Stmt::Eval { expr }) => self.infer_expr_ty(expr),
                    Some(Stmt::Ret { .. } | Stmt::Break { .. } | Stmt::Continue { .. }) => {
                        InferredTy::Never
                    }
                    _ => InferredTy::Void,
                },
            };
            self.pop_scope();

            match (&best, arm_ty) {
                (_, InferredTy::Never) => {}
                (Some(InferredTy::Concrete(_)), _) => {}
                (_, InferredTy::Concrete(t)) => best = Some(InferredTy::Concrete(t)),
                (None, other) => best = Some(other),
                (Some(InferredTy::IntLit), InferredTy::NegIntLit) => {
                    best = Some(InferredTy::NegIntLit)
                }
                _ => {}
            }
        }
        match best {
            Some(InferredTy::Concrete(t)) => t,
            Some(InferredTy::NegIntLit) => "i64".to_string(),
            Some(InferredTy::FloatLit) => "f32".to_string(),
            Some(InferredTy::CharLit) => "u8".to_string(),
            Some(InferredTy::IntLit) => "usize".to_string(),
            _ => "void".to_string(),
        }
    }

    fn resolve_inferred_scalar(&self, inf: InferredTy, hint: Option<&str>) -> String {
        match inf {
            InferredTy::Concrete(t) => t,
            InferredTy::IntLit => hint
                .filter(|h| is_int_type(h))
                .unwrap_or("usize")
                .to_string(),
            InferredTy::NegIntLit => hint.filter(|h| is_int_type(h)).unwrap_or("i64").to_string(),
            InferredTy::FloatLit => hint
                .filter(|h| is_float_type(h))
                .unwrap_or("f32")
                .to_string(),
            InferredTy::CharLit => hint.filter(|h| is_int_type(h)).unwrap_or("u8").to_string(),
            InferredTy::Never | InferredTy::Void => hint.unwrap_or("usize").to_string(),
        }
    }

    fn infer_expr_ty(&self, expr: &Expr) -> InferredTy {
        match &expr.kind {
            ExprKind::Int(_) => InferredTy::IntLit,
            ExprKind::Float(_) => InferredTy::FloatLit,
            ExprKind::Char(_) => InferredTy::CharLit,
            ExprKind::Str(_) => InferredTy::Concrete("ro<u8>".to_string()),
            ExprKind::Bool(_) | ExprKind::Not(_) => InferredTy::Concrete("bool".to_string()),
            ExprKind::Len(_) => InferredTy::Concrete("usize".to_string()),
            ExprKind::Cast(dst, _) => InferredTy::Concrete(dst.clone()),
            ExprKind::StructLit(name, _) => InferredTy::Concrete(name.clone()),
            ExprKind::Path(ty_name, _) => InferredTy::Concrete(ty_name.clone()),
            ExprKind::PathCall(ty_name, member, _) => {
                if let Some(mangled) = self.fns.methods.get(&(ty_name.clone(), member.clone())) {
                    if let Some(def) = self.fns.by_name.get(mangled) {
                        return InferredTy::Concrete(def.ret_ty.clone());
                    }
                }
                InferredTy::Concrete(ty_name.clone())
            }
            ExprKind::Var(name) => match self.lookup_var(name) {
                Some(VarInfo::Scalar { ty, .. }) | Some(VarInfo::Composite { ty, .. }) => {
                    InferredTy::Concrete(ty.clone())
                }
                None => InferredTy::IntLit,
            },
            ExprKind::Field(base, fname) => {
                if let InferredTy::Concrete(bty) = self.infer_expr_ty(base) {
                    if let Some(sl) = self.types.get_struct(&bty) {
                        if let Some(fl) = sl.fields.iter().find(|f| f.name == *fname) {
                            return InferredTy::Concrete(fl.ty.clone());
                        }
                    }
                }
                InferredTy::IntLit
            }
            ExprKind::Idx(base, _) => {
                if let InferredTy::Concrete(bty) = self.infer_expr_ty(base) {
                    if let Some((_, elem)) = parse_slice_type(&bty) {
                        return InferredTy::Concrete(elem.to_string());
                    }
                }
                InferredTy::IntLit
            }
            ExprKind::Neg(inner) => {
                if matches!(inner.kind, ExprKind::Int(_)) {
                    InferredTy::NegIntLit
                } else {
                    self.infer_expr_ty(inner)
                }
            }
            ExprKind::Sel(_, t, f) => match self.infer_expr_ty(t) {
                InferredTy::Concrete(c) => InferredTy::Concrete(c),
                other => match self.infer_expr_ty(f) {
                    InferredTy::Concrete(c) => InferredTy::Concrete(c),
                    _ => other,
                },
            },
            ExprKind::Bin(op, a, b) => {
                if matches!(
                    op.as_str(),
                    "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
                ) {
                    return InferredTy::Concrete("bool".to_string());
                }
                match (self.infer_expr_ty(a), self.infer_expr_ty(b)) {
                    (InferredTy::Concrete(t), _) | (_, InferredTy::Concrete(t)) => {
                        InferredTy::Concrete(t)
                    }
                    (InferredTy::NegIntLit, _) | (_, InferredTy::NegIntLit) => {
                        InferredTy::NegIntLit
                    }
                    (InferredTy::FloatLit, _) | (_, InferredTy::FloatLit) => InferredTy::FloatLit,
                    (InferredTy::CharLit, _) | (_, InferredTy::CharLit) => InferredTy::CharLit,
                    _ => InferredTy::IntLit,
                }
            }
            ExprKind::Call(name, args) => {
                if (name == "min" || name == "max") && !args.is_empty() {
                    return self.infer_expr_ty(&args[0]);
                }
                if name == "fma" && !args.is_empty() {
                    return self.infer_expr_ty(&args[0]);
                }
                if let Some(def) = self.fns.by_name.get(name) {
                    return InferredTy::Concrete(def.ret_ty.clone());
                }
                InferredTy::IntLit
            }
            ExprKind::Method(recv, mname, _) => {
                if let InferredTy::Concrete(rty) = self.infer_expr_ty(recv) {
                    if let Some(mangled) = self.fns.methods.get(&(rty, mname.clone())) {
                        if let Some(def) = self.fns.by_name.get(mangled) {
                            return InferredTy::Concrete(def.ret_ty.clone());
                        }
                    }
                }
                match mname.as_str() {
                    "at" | "at_ci" | "swap" => InferredTy::Concrete("bool".to_string()),
                    "put" => InferredTy::Concrete("usize".to_string()),
                    _ => InferredTy::IntLit,
                }
            }
            ExprKind::ArenaAlloc(elem, _, _) => InferredTy::Concrete(format!("mut<{elem}>")),
            ExprKind::OkVal(_) | ExprKind::ErrVal(_) => InferredTy::Concrete(self.ret_ty.clone()),
            ExprKind::Try(inner) => {
                if let InferredTy::Concrete(rty) = self.infer_expr_ty(inner) {
                    if let Some((ok_t, _)) = parse_res_type(&rty) {
                        return InferredTy::Concrete(ok_t.to_string());
                    }
                }
                InferredTy::IntLit
            }
            ExprKind::Reduce { body, .. } => self.infer_expr_ty(body),
            ExprKind::Match { arms, .. } => {
                for arm in arms {
                    let t = match &arm.body {
                        ArmBody::Expr(e) => self.infer_expr_ty(e),
                        ArmBody::Block(stmts) => match stmts.last() {
                            Some(Stmt::Eval { expr }) => self.infer_expr_ty(expr),
                            _ => InferredTy::Never,
                        },
                        ArmBody::Stmt(_) => InferredTy::Never,
                    };
                    if let InferredTy::Concrete(c) = t {
                        return InferredTy::Concrete(c);
                    }
                }
                InferredTy::IntLit
            }
        }
    }
}

enum MatchScrutinee {
    Enum,
    Scalar,
}

struct ValidatedArm {
    cond: Option<String>,
    /// `(binding_name, payload_type, source_slot_exprs)`
    bindings: Vec<(String, String, Vec<String>)>,
    arm_idx: usize,
}

fn is_simple_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !s.as_bytes()[0].is_ascii_digit()
}

/// Returns `true` if `stmts` contains a `ret` that is not in tail position (e.g. inside a loop
/// or followed by subsequent statements), requiring early-exit guarding when inlining.
fn has_non_tail_ret(stmts: &[Stmt]) -> bool {
    for (idx, st) in stmts.iter().enumerate() {
        let is_last = idx + 1 == stmts.len();
        match st {
            Stmt::Ret { expr, .. } => {
                if !is_last || expr.as_ref().is_some_and(expr_contains_ret) {
                    return true;
                }
            }
            Stmt::Let { expr, .. } | Stmt::Var { expr, .. } | Stmt::Assign { rhs: expr, .. } => {
                if expr_contains_ret(expr) {
                    return true;
                }
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => {
                if contains_any_ret(body) {
                    return true;
                }
            }
            Stmt::If { then_b, else_b, .. } => {
                if !is_last {
                    if contains_any_ret(then_b)
                        || else_b.as_ref().is_some_and(|e| contains_any_ret(e))
                    {
                        return true;
                    }
                } else if has_non_tail_ret(then_b)
                    || else_b.as_ref().is_some_and(|e| has_non_tail_ret(e))
                {
                    return true;
                }
            }
            Stmt::Eval { expr } => {
                if let ExprKind::Match { arms, .. } = &expr.kind {
                    for arm in arms {
                        let arm_has = match &arm.body {
                            ArmBody::Block(b) => {
                                if is_last {
                                    has_non_tail_ret(b)
                                } else {
                                    contains_any_ret(b)
                                }
                            }
                            ArmBody::Stmt(s) => !is_last && matches!(s.as_ref(), Stmt::Ret { .. }),
                            ArmBody::Expr(e) => expr_contains_ret(e),
                        };
                        if arm_has {
                            return true;
                        }
                    }
                } else if expr_contains_ret(expr) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn contains_any_ret(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|st| match st {
        Stmt::Ret { .. } => true,
        Stmt::Let { expr, .. }
        | Stmt::Var { expr, .. }
        | Stmt::Assign { rhs: expr, .. }
        | Stmt::Eval { expr } => expr_contains_ret(expr),
        Stmt::For { body, .. } | Stmt::While { body, .. } => contains_any_ret(body),
        Stmt::If { then_b, else_b, .. } => {
            contains_any_ret(then_b) || else_b.as_ref().is_some_and(|e| contains_any_ret(e))
        }
        _ => false,
    })
}

fn expr_contains_ret(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Match { scrutinee, arms } => {
            if expr_contains_ret(scrutinee) {
                return true;
            }
            for arm in arms {
                let has = match &arm.body {
                    ArmBody::Block(b) => contains_any_ret(b),
                    ArmBody::Stmt(s) => matches!(s.as_ref(), Stmt::Ret { .. }),
                    ArmBody::Expr(e) => expr_contains_ret(e),
                };
                if has {
                    return true;
                }
            }
            false
        }
        ExprKind::Len(e)
        | ExprKind::Neg(e)
        | ExprKind::Not(e)
        | ExprKind::Cast(_, e)
        | ExprKind::Field(e, _)
        | ExprKind::OkVal(e)
        | ExprKind::ErrVal(e)
        | ExprKind::Try(e) => expr_contains_ret(e),
        ExprKind::Idx(a, b) | ExprKind::Bin(_, a, b) | ExprKind::ArenaAlloc(_, a, b) => {
            expr_contains_ret(a) || expr_contains_ret(b)
        }
        ExprKind::Sel(c, t, f) => {
            expr_contains_ret(c) || expr_contains_ret(t) || expr_contains_ret(f)
        }
        ExprKind::Call(_, args) | ExprKind::PathCall(_, _, args) => {
            args.iter().any(expr_contains_ret)
        }
        ExprKind::Method(r, _, args) => expr_contains_ret(r) || args.iter().any(expr_contains_ret),
        ExprKind::StructLit(_, fields) => fields.iter().any(|(_, e)| expr_contains_ret(e)),
        ExprKind::Reduce { hi, body, .. } => expr_contains_ret(hi) || expr_contains_ret(body),
        _ => false,
    }
}

#[cfg(test)]
mod scalar_projection_token_tests {
    use super::{tokenize, TokKind};
    use crate::sys::frontend::n3;
    use crate::sys::frontend::n3_std_raii;

    #[test]
    fn m13_scalar_projection_preserves_significant_token_order() {
        let prelude =
            "!N3\nfn label_len() -> i64 {\n    let label = \"x\"\n    ret label.len()\n}\n\n";
        let mut samples = vec![
            format!("{prelude}fn probe(a: ro<u64>, i: usize, f: bool) -> u64 {{\n    ret match f {{\n        true =>\n            a[i],\n        _ => 0,\n    }}\n}}\n"),
            format!("{prelude}fn probe(a: ro<u64>, i: usize, f: bool) -> u64 {{\n    ret match f {{\n        _ => 0,\n        true => 1,\n    }}\n}}\n"),
        ];
        samples.extend(
            [
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/m13_scalar_match/nested.noe"
                )),
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/m13_scalar_match/cleanup.noe"
                )),
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/fixtures/m13_scalar_match/wrapped.noe"
                )),
            ]
            .into_iter()
            .map(str::to_owned),
        );
        let significant = |source: &str| {
            tokenize(source)
                .unwrap()
                .into_iter()
                .map(|tok| tok.kind)
                .filter(|kind| *kind != TokKind::Nl)
                .collect::<Vec<_>>()
        };
        for src in samples {
            let public = n3_std_raii::desugar_n3_std_raii(&src).unwrap();
            let rewritten = n3_std_raii::desugar_n3_std_raii_with_map(&src).unwrap();
            assert_eq!(public, rewritten.text);
            let view = rewritten.into_composite_view(src.lines().count()).unwrap();
            assert!(view.text.lines().count() > public.lines().count());
            assert_eq!(significant(&public), significant(&view.text));
            assert!(!n3_std_raii::needs_std_raii_desugaring(&view.text));
            // Both views must retain the real verdict and canonical N2 output.
            // Locations differ (the whole reason for the projection), not semantics.
            match (
                n3::lower_n3_to_n2_with_map(&public),
                n3::lower_n3_to_n2_with_map(&view.text),
            ) {
                (Ok(old), Ok(new)) => assert_eq!(old.n2_source, new.n2_source),
                (Err(old), Err(new)) => {
                    assert_eq!(old.kind, new.kind);
                    assert_eq!(old.message, new.message);
                }
                _ => panic!("scalar-match projection changed downstream verdict"),
            }
        }
    }
}
