//! `noesis-quickjs`: Dynamic `libquickjs` FFI Probe & Built-In Zero-Dependency
//! Deterministic JavaScript Sandbox Interpreter (`noesis::eco_pkgs::quickjs_sandbox`).
//!
//! Strictly enforces:
//! - `max_memory_bytes` -> [`SandboxError::MemoryLimitExceeded`]
//! - `max_stack_depth` -> [`SandboxError::StackOverflow`]
//! - `timeout` -> [`SandboxError::Timeout`]

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::time::{Duration, Instant};

// =============================================================================
// Dynamic `libquickjs` FFI Probe
// =============================================================================

/// Execution engine used by [`QuickJsSandbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsEngineKind {
    /// Built-in zero-dependency deterministic Rust JS interpreter.
    BuiltinDeterministic,
    /// Dynamically loaded system `libquickjs` shared library.
    DynamicLibQuickJs,
}

/// Result of probing the host system for `libquickjs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuickJsProbe {
    pub libquickjs_available: bool,
    pub library_name: Option<&'static str>,
    pub default_engine: JsEngineKind,
}

/// Probes the host dynamic loader for `libquickjs` (`libquickjs.so` /
/// `libquickjs.dylib` / `libquickjs.dll`) without failing when absent.
pub fn probe_libquickjs() -> QuickJsProbe {
    let candidates: &[&str] = if cfg!(target_os = "macos") {
        &["libquickjs.dylib", "libquickjs.so"]
    } else if cfg!(windows) {
        &["libquickjs.dll", "quickjs.dll"]
    } else {
        &["libquickjs.so", "libquickjs.so.0", "libquickjs.dylib"]
    };

    for &name in candidates {
        if dynamic_lib_exists(name) {
            return QuickJsProbe {
                libquickjs_available: true,
                library_name: Some(name),
                default_engine: JsEngineKind::BuiltinDeterministic,
            };
        }
    }

    QuickJsProbe {
        libquickjs_available: false,
        library_name: None,
        default_engine: JsEngineKind::BuiltinDeterministic,
    }
}

#[cfg(unix)]
fn dynamic_lib_exists(name: &str) -> bool {
    use std::ffi::{c_char, c_int, c_void, CString};

    const RTLD_LAZY: c_int = 1;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    let Ok(c_name) = CString::new(name) else {
        return false;
    };
    // SAFETY: `c_name` is a valid NUL-terminated string; non-null handle is
    // closed immediately via `dlclose`.
    unsafe {
        let handle = dlopen(c_name.as_ptr(), RTLD_LAZY);
        if !handle.is_null() {
            let _ = dlclose(handle);
            return true;
        }
    }
    false
}

#[cfg(windows)]
fn dynamic_lib_exists(name: &str) -> bool {
    use std::ffi::{c_char, c_void, CString};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    let Ok(c_name) = CString::new(name) else {
        return false;
    };
    // SAFETY: `c_name` is a valid NUL-terminated string; non-null HMODULE is
    // immediately freed with `FreeLibrary`.
    unsafe {
        let handle = LoadLibraryA(c_name.as_ptr());
        if !handle.is_null() {
            let _ = FreeLibrary(handle);
            return true;
        }
    }
    false
}

#[cfg(not(any(unix, windows)))]
fn dynamic_lib_exists(_name: &str) -> bool {
    false
}

// =============================================================================
// Public Sandbox Types
// =============================================================================

/// Resource limits for [`QuickJsSandbox`].
#[derive(Debug, Clone)]
pub struct SandboxConfig {
    pub max_memory_bytes: usize,
    pub max_stack_depth: usize,
    pub timeout: Duration,
    pub max_steps: Option<u64>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            max_memory_bytes: 1024 * 1024,
            max_stack_depth: 64,
            timeout: Duration::from_millis(500),
            max_steps: None,
        }
    }
}

/// Errors produced by [`QuickJsSandbox::eval`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxError {
    MemoryLimitExceeded { used: usize, limit: usize },
    StackOverflow { depth: usize, limit: usize },
    Timeout { elapsed: Duration, limit: Duration },
    SyntaxError(String),
    RuntimeError(String),
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MemoryLimitExceeded { used, limit } => {
                write!(f, "memory limit exceeded: {used} > {limit} bytes")
            }
            Self::StackOverflow { depth, limit } => {
                write!(f, "stack overflow: depth {depth} > limit {limit}")
            }
            Self::Timeout { elapsed, limit } => {
                write!(f, "execution timeout: {elapsed:?} > {limit:?}")
            }
            Self::SyntaxError(m) => write!(f, "SyntaxError: {m}"),
            Self::RuntimeError(m) => write!(f, "RuntimeError: {m}"),
        }
    }
}

impl std::error::Error for SandboxError {}

/// Function closure representation inside [`JsValue`].
#[derive(Debug, Clone, PartialEq)]
pub struct JsFunction {
    pub name: Option<String>,
    pub params: Vec<String>,
    body: Vec<Stmt>,
}

/// Runtime JavaScript value produced by [`QuickJsSandbox`].
#[derive(Debug, Clone, PartialEq)]
pub enum JsValue {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsValue>),
    Object(BTreeMap<String, JsValue>),
    Function(JsFunction),
}

impl JsValue {
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::Undefined | Self::Null => false,
            Self::Bool(b) => *b,
            Self::Number(n) => *n != 0.0 && !n.is_nan(),
            Self::String(s) => !s.is_empty(),
            Self::Array(_) | Self::Object(_) | Self::Function(_) => true,
        }
    }

    pub fn to_number(&self) -> f64 {
        match self {
            Self::Undefined => f64::NAN,
            Self::Null => 0.0,
            Self::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Number(n) => *n,
            Self::String(s) => {
                let t = s.trim();
                if t.is_empty() {
                    0.0
                } else {
                    t.parse::<f64>().unwrap_or(f64::NAN)
                }
            }
            Self::Array(a) if a.is_empty() => 0.0,
            Self::Array(a) if a.len() == 1 => a[0].to_number(),
            Self::Array(_) | Self::Object(_) | Self::Function(_) => f64::NAN,
        }
    }

    pub fn to_js_string(&self) -> String {
        match self {
            Self::Undefined => "undefined".to_string(),
            Self::Null => "null".to_string(),
            Self::Bool(b) => b.to_string(),
            Self::Number(n) => {
                if n.is_nan() {
                    "NaN".to_string()
                } else if n.is_infinite() {
                    if *n > 0.0 {
                        "Infinity".to_string()
                    } else {
                        "-Infinity".to_string()
                    }
                } else if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Self::String(s) => s.clone(),
            Self::Array(items) => items
                .iter()
                .map(JsValue::to_js_string)
                .collect::<Vec<_>>()
                .join(","),
            Self::Object(_) => "[object Object]".to_string(),
            Self::Function(f) => format!("function {}()", f.name.as_deref().unwrap_or("anonymous")),
        }
    }

    pub fn type_of(&self) -> &'static str {
        match self {
            Self::Undefined => "undefined",
            Self::Null => "object",
            Self::Bool(_) => "boolean",
            Self::Number(_) => "number",
            Self::String(_) => "string",
            Self::Array(_) | Self::Object(_) => "object",
            Self::Function(_) => "function",
        }
    }
}

// =============================================================================
// Lexer
// =============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Number(f64),
    String(String),
    Ident(String),
    Let,
    Const,
    Var,
    Function,
    Return,
    If,
    Else,
    While,
    For,
    Break,
    Continue,
    True,
    False,
    Null,
    Undefined,
    Typeof,
    New,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Dot,
    Colon,
    Question,
    Arrow,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    PercentAssign,
    EqEq,
    EqEqEq,
    BangEq,
    BangEqEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Eof,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, SandboxError> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < len {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(SandboxError::SyntaxError(
                    "unterminated block comment".into(),
                ));
            }
            continue;
        }

        // String literals ('...' or "...")
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < len {
                let c = bytes[i];
                if c == b'\\' {
                    i += 1;
                    if i >= len {
                        return Err(SandboxError::SyntaxError("unterminated escape".into()));
                    }
                    match bytes[i] {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        b'\'' => s.push('\''),
                        other => s.push(other as char),
                    }
                    i += 1;
                    continue;
                }
                if c == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                let ch = src[i..].chars().next().unwrap();
                s.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err(SandboxError::SyntaxError(
                    "unterminated string literal".into(),
                ));
            }
            out.push(Tok::String(s));
            continue;
        }

        // Numbers (decimal & 0x hex)
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < len && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                let hex_start = i;
                while i < len && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let val = u64::from_str_radix(&src[hex_start..i], 16)
                    .map_err(|_| SandboxError::SyntaxError("invalid hex number".into()))?;
                out.push(Tok::Number(val as f64));
                continue;
            }
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < len && bytes[i] == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let val = src[start..i]
                .parse::<f64>()
                .map_err(|_| SandboxError::SyntaxError("invalid number literal".into()))?;
            out.push(Tok::Number(val));
            continue;
        }

        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let start = i;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            let word = &src[start..i];
            let tok = match word {
                "let" => Tok::Let,
                "const" => Tok::Const,
                "var" => Tok::Var,
                "function" => Tok::Function,
                "return" => Tok::Return,
                "if" => Tok::If,
                "else" => Tok::Else,
                "while" => Tok::While,
                "for" => Tok::For,
                "break" => Tok::Break,
                "continue" => Tok::Continue,
                "true" => Tok::True,
                "false" => Tok::False,
                "null" => Tok::Null,
                "undefined" => Tok::Undefined,
                "typeof" => Tok::Typeof,
                "new" => Tok::New,
                _ => Tok::Ident(word.to_string()),
            };
            out.push(tok);
            continue;
        }

        // Multi-char operators
        let two = if i + 1 < len {
            Some((b, bytes[i + 1]))
        } else {
            None
        };
        let three = if i + 2 < len {
            Some((b, bytes[i + 1], bytes[i + 2]))
        } else {
            None
        };
        match three {
            Some((b'=', b'=', b'=')) => {
                out.push(Tok::EqEqEq);
                i += 3;
                continue;
            }
            Some((b'!', b'=', b'=')) => {
                out.push(Tok::BangEqEq);
                i += 3;
                continue;
            }
            _ => {}
        }
        match two {
            Some((b'=', b'>')) => {
                out.push(Tok::Arrow);
                i += 2;
                continue;
            }
            Some((b'=', b'=')) => {
                out.push(Tok::EqEq);
                i += 2;
                continue;
            }
            Some((b'!', b'=')) => {
                out.push(Tok::BangEq);
                i += 2;
                continue;
            }
            Some((b'<', b'=')) => {
                out.push(Tok::Le);
                i += 2;
                continue;
            }
            Some((b'>', b'=')) => {
                out.push(Tok::Ge);
                i += 2;
                continue;
            }
            Some((b'&', b'&')) => {
                out.push(Tok::AndAnd);
                i += 2;
                continue;
            }
            Some((b'|', b'|')) => {
                out.push(Tok::OrOr);
                i += 2;
                continue;
            }
            Some((b'+', b'+')) => {
                out.push(Tok::PlusPlus);
                i += 2;
                continue;
            }
            Some((b'-', b'-')) => {
                out.push(Tok::MinusMinus);
                i += 2;
                continue;
            }
            Some((b'+', b'=')) => {
                out.push(Tok::PlusAssign);
                i += 2;
                continue;
            }
            Some((b'-', b'=')) => {
                out.push(Tok::MinusAssign);
                i += 2;
                continue;
            }
            Some((b'*', b'=')) => {
                out.push(Tok::StarAssign);
                i += 2;
                continue;
            }
            Some((b'/', b'=')) => {
                out.push(Tok::SlashAssign);
                i += 2;
                continue;
            }
            Some((b'%', b'=')) => {
                out.push(Tok::PercentAssign);
                i += 2;
                continue;
            }
            _ => {}
        }

        let single = match b {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b'[' => Tok::LBracket,
            b']' => Tok::RBracket,
            b';' => Tok::Semi,
            b',' => Tok::Comma,
            b'.' => Tok::Dot,
            b':' => Tok::Colon,
            b'?' => Tok::Question,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'=' => Tok::Assign,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            b'!' => Tok::Bang,
            other => {
                return Err(SandboxError::SyntaxError(format!(
                    "unexpected character `{}`",
                    other as char
                )));
            }
        };
        out.push(single);
        i += 1;
    }

    out.push(Tok::Eof);
    Ok(out)
}

// =============================================================================
// AST & Recursive-Descent Parser
// =============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Stmt {
    VarDecl {
        name: String,
        init: Option<Expr>,
        is_const: bool,
    },
    FuncDecl {
        name: String,
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    Block(Vec<Stmt>),
    If {
        cond: Expr,
        then_br: Box<Stmt>,
        else_br: Option<Box<Stmt>>,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        update: Option<Expr>,
        body: Box<Stmt>,
    },
    Return(Option<Expr>),
    Break,
    Continue,
    Expr(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnOp {
    Neg,
    Pos,
    Not,
    Typeof,
}

#[derive(Debug, Clone, PartialEq)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Debug, Clone, PartialEq)]
enum Expr {
    Literal(JsValue),
    Ident(String),
    ArrayLit(Vec<Expr>),
    ObjectLit(Vec<(String, Expr)>),
    Function {
        name: Option<String>,
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    Unary {
        op: UnOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_e: Box<Expr>,
        else_e: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        target: Box<Expr>,
        value: Box<Expr>,
    },
    Update {
        target: Box<Expr>,
        inc: bool,
        prefix: bool,
    },
    Member {
        object: Box<Expr>,
        prop: String,
    },
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    NewArray(Box<Expr>),
}

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn new(tokens: Vec<Tok>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    fn peek(&self) -> &Tok {
        self.tokens.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn peek_at(&self, offset: usize) -> &Tok {
        self.tokens.get(self.pos + offset).unwrap_or(&Tok::Eof)
    }

    fn advance(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == expected {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), SandboxError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(SandboxError::SyntaxError(format!(
                "expected {expected:?}, found {:?}",
                self.peek()
            )))
        }
    }

    fn enter(&mut self) -> Result<(), SandboxError> {
        self.depth += 1;
        if self.depth > 128 {
            return Err(SandboxError::SyntaxError(
                "expression nesting depth exceeded".into(),
            ));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, SandboxError> {
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Tok::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, SandboxError> {
        self.enter()?;
        let res = match self.peek() {
            Tok::Let | Tok::Const | Tok::Var => self.parse_var_decl(true),
            Tok::Function => self.parse_func_decl(),
            Tok::LBrace => self.parse_block(),
            Tok::If => self.parse_if(),
            Tok::While => self.parse_while(),
            Tok::For => self.parse_for(),
            Tok::Return => {
                self.advance();
                let expr = if matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.eat(&Tok::Semi);
                Ok(Stmt::Return(expr))
            }
            Tok::Break => {
                self.advance();
                self.eat(&Tok::Semi);
                Ok(Stmt::Break)
            }
            Tok::Continue => {
                self.advance();
                self.eat(&Tok::Semi);
                Ok(Stmt::Continue)
            }
            Tok::Semi => {
                self.advance();
                Ok(Stmt::Block(Vec::new()))
            }
            _ => {
                let expr = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Expr(expr))
            }
        };
        self.leave();
        res
    }

    fn parse_var_decl(&mut self, consume_semi: bool) -> Result<Stmt, SandboxError> {
        let is_const = matches!(self.advance(), Tok::Const);
        let mut decls = Vec::new();
        loop {
            let name = match self.advance() {
                Tok::Ident(s) => s,
                other => {
                    return Err(SandboxError::SyntaxError(format!(
                        "expected variable name, got {other:?}"
                    )));
                }
            };
            let init = if self.eat(&Tok::Assign) {
                Some(self.parse_expr()?)
            } else {
                None
            };
            decls.push(Stmt::VarDecl {
                name,
                init,
                is_const,
            });
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        if consume_semi {
            self.eat(&Tok::Semi);
        }
        if decls.len() == 1 {
            Ok(decls.pop().unwrap())
        } else {
            Ok(Stmt::Block(decls))
        }
    }

    fn parse_func_decl(&mut self) -> Result<Stmt, SandboxError> {
        self.expect(&Tok::Function)?;
        let name = match self.advance() {
            Tok::Ident(s) => s,
            other => {
                return Err(SandboxError::SyntaxError(format!(
                    "expected function name, got {other:?}"
                )));
            }
        };
        let params = self.parse_param_list()?;
        let body = self.parse_block_stmts()?;
        Ok(Stmt::FuncDecl { name, params, body })
    }

    fn parse_param_list(&mut self) -> Result<Vec<String>, SandboxError> {
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        if !matches!(self.peek(), Tok::RParen) {
            loop {
                match self.advance() {
                    Tok::Ident(p) => params.push(p),
                    other => {
                        return Err(SandboxError::SyntaxError(format!(
                            "expected parameter name, got {other:?}"
                        )));
                    }
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        self.expect(&Tok::RParen)?;
        Ok(params)
    }

    fn parse_block(&mut self) -> Result<Stmt, SandboxError> {
        Ok(Stmt::Block(self.parse_block_stmts()?))
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, SandboxError> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_if(&mut self) -> Result<Stmt, SandboxError> {
        self.expect(&Tok::If)?;
        self.expect(&Tok::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&Tok::RParen)?;
        let then_br = Box::new(self.parse_stmt()?);
        let else_br = if self.eat(&Tok::Else) {
            Some(Box::new(self.parse_stmt()?))
        } else {
            None
        };
        Ok(Stmt::If {
            cond,
            then_br,
            else_br,
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, SandboxError> {
        self.expect(&Tok::While)?;
        self.expect(&Tok::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&Tok::RParen)?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::While { cond, body })
    }

    fn parse_for(&mut self) -> Result<Stmt, SandboxError> {
        self.expect(&Tok::For)?;
        self.expect(&Tok::LParen)?;
        let init = if matches!(self.peek(), Tok::Semi) {
            None
        } else if matches!(self.peek(), Tok::Let | Tok::Const | Tok::Var) {
            Some(Box::new(self.parse_var_decl(false)?))
        } else {
            Some(Box::new(Stmt::Expr(self.parse_expr()?)))
        };
        self.expect(&Tok::Semi)?;
        let cond = if matches!(self.peek(), Tok::Semi) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&Tok::Semi)?;
        let update = if matches!(self.peek(), Tok::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&Tok::RParen)?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::For {
            init,
            cond,
            update,
            body,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, SandboxError> {
        self.enter()?;
        let res = self.parse_assignment();
        self.leave();
        res
    }

    fn parse_assignment(&mut self) -> Result<Expr, SandboxError> {
        // Check arrow function: `x => ...` or `(a, b) => ...`
        if let Some(arrow) = self.try_parse_arrow_fn()? {
            return Ok(arrow);
        }
        let lhs = self.parse_ternary()?;
        let op = match self.peek() {
            Tok::Assign => Some(AssignOp::Set),
            Tok::PlusAssign => Some(AssignOp::Add),
            Tok::MinusAssign => Some(AssignOp::Sub),
            Tok::StarAssign => Some(AssignOp::Mul),
            Tok::SlashAssign => Some(AssignOp::Div),
            Tok::PercentAssign => Some(AssignOp::Mod),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            let rhs = self.parse_assignment()?;
            return Ok(Expr::Assign {
                op,
                target: Box::new(lhs),
                value: Box::new(rhs),
            });
        }
        Ok(lhs)
    }

    fn try_parse_arrow_fn(&mut self) -> Result<Option<Expr>, SandboxError> {
        // Single-ident arrow: `x => ...`
        if let (Tok::Ident(_), Tok::Arrow) = (self.peek(), self.peek_at(1)) {
            let Tok::Ident(p) = self.advance() else {
                unreachable!()
            };
            self.advance(); // =>
            let body = self.parse_arrow_body()?;
            return Ok(Some(Expr::Function {
                name: None,
                params: vec![p],
                body,
            }));
        }
        // Parenthesized params arrow: `(a, b) => ...`
        if matches!(self.peek(), Tok::LParen) {
            let saved = self.pos;
            let mut idx = self.pos + 1;
            let mut ok = true;
            let mut params = Vec::new();
            if self.tokens.get(idx) != Some(&Tok::RParen) {
                loop {
                    match self.tokens.get(idx) {
                        Some(Tok::Ident(p)) => {
                            params.push(p.clone());
                            idx += 1;
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                    match self.tokens.get(idx) {
                        Some(Tok::Comma) => idx += 1,
                        Some(Tok::RParen) => break,
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if ok
                && self.tokens.get(idx) == Some(&Tok::RParen)
                && self.tokens.get(idx + 1) == Some(&Tok::Arrow)
            {
                self.pos = idx + 2;
                let body = self.parse_arrow_body()?;
                return Ok(Some(Expr::Function {
                    name: None,
                    params,
                    body,
                }));
            }
            self.pos = saved;
        }
        Ok(None)
    }

    fn parse_arrow_body(&mut self) -> Result<Vec<Stmt>, SandboxError> {
        if matches!(self.peek(), Tok::LBrace) {
            self.parse_block_stmts()
        } else {
            let expr = self.parse_assignment()?;
            Ok(vec![Stmt::Return(Some(expr))])
        }
    }

    fn parse_ternary(&mut self) -> Result<Expr, SandboxError> {
        let cond = self.parse_or()?;
        if self.eat(&Tok::Question) {
            let then_e = self.parse_assignment()?;
            self.expect(&Tok::Colon)?;
            let else_e = self.parse_assignment()?;
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_e: Box::new(then_e),
                else_e: Box::new(else_e),
            });
        }
        Ok(cond)
    }

    fn parse_or(&mut self) -> Result<Expr, SandboxError> {
        let mut lhs = self.parse_and()?;
        while self.eat(&Tok::OrOr) {
            let rhs = self.parse_and()?;
            lhs = Expr::Binary {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, SandboxError> {
        let mut lhs = self.parse_equality()?;
        while self.eat(&Tok::AndAnd) {
            let rhs = self.parse_equality()?;
            lhs = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self) -> Result<Expr, SandboxError> {
        let mut lhs = self.parse_relational()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::BangEq => BinOp::Ne,
                Tok::EqEqEq => BinOp::StrictEq,
                Tok::BangEqEq => BinOp::StrictNe,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_relational()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_relational(&mut self) -> Result<Expr, SandboxError> {
        let mut lhs = self.parse_additive()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_additive()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self) -> Result<Expr, SandboxError> {
        let mut lhs = self.parse_multiplicative()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_multiplicative()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, SandboxError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, SandboxError> {
        match self.peek() {
            Tok::Minus => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnOp::Neg,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            Tok::Plus => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnOp::Pos,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            Tok::Bang => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnOp::Not,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            Tok::Typeof => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnOp::Typeof,
                    expr: Box::new(self.parse_unary()?),
                })
            }
            Tok::PlusPlus => {
                self.advance();
                Ok(Expr::Update {
                    target: Box::new(self.parse_postfix()?),
                    inc: true,
                    prefix: true,
                })
            }
            Tok::MinusMinus => {
                self.advance();
                Ok(Expr::Update {
                    target: Box::new(self.parse_postfix()?),
                    inc: false,
                    prefix: true,
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, SandboxError> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Tok::Dot => {
                    self.advance();
                    let prop = match self.advance() {
                        Tok::Ident(s) => s,
                        other => {
                            return Err(SandboxError::SyntaxError(format!(
                                "expected property name after `.`, got {other:?}"
                            )));
                        }
                    };
                    expr = Expr::Member {
                        object: Box::new(expr),
                        prop,
                    };
                }
                Tok::LBracket => {
                    self.advance();
                    let idx = self.parse_expr()?;
                    self.expect(&Tok::RBracket)?;
                    expr = Expr::Index {
                        object: Box::new(expr),
                        index: Box::new(idx),
                    };
                }
                Tok::LParen => {
                    self.advance();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Tok::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if !self.eat(&Tok::Comma) {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                    };
                }
                Tok::PlusPlus => {
                    self.advance();
                    expr = Expr::Update {
                        target: Box::new(expr),
                        inc: true,
                        prefix: false,
                    };
                }
                Tok::MinusMinus => {
                    self.advance();
                    expr = Expr::Update {
                        target: Box::new(expr),
                        inc: false,
                        prefix: false,
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, SandboxError> {
        match self.advance() {
            Tok::Number(n) => Ok(Expr::Literal(JsValue::Number(n))),
            Tok::String(s) => Ok(Expr::Literal(JsValue::String(s))),
            Tok::True => Ok(Expr::Literal(JsValue::Bool(true))),
            Tok::False => Ok(Expr::Literal(JsValue::Bool(false))),
            Tok::Null => Ok(Expr::Literal(JsValue::Null)),
            Tok::Undefined => Ok(Expr::Literal(JsValue::Undefined)),
            Tok::Ident(name) => Ok(Expr::Ident(name)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                let mut items = Vec::new();
                if !matches!(self.peek(), Tok::RBracket) {
                    loop {
                        if matches!(self.peek(), Tok::RBracket) {
                            break;
                        }
                        items.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Expr::ArrayLit(items))
            }
            Tok::LBrace => {
                let mut entries = Vec::new();
                if !matches!(self.peek(), Tok::RBrace) {
                    loop {
                        if matches!(self.peek(), Tok::RBrace) {
                            break;
                        }
                        let key = match self.advance() {
                            Tok::Ident(k) | Tok::String(k) => k,
                            Tok::Number(n) => JsValue::Number(n).to_js_string(),
                            other => {
                                return Err(SandboxError::SyntaxError(format!(
                                    "expected object key, got {other:?}"
                                )));
                            }
                        };
                        self.expect(&Tok::Colon)?;
                        let val = self.parse_expr()?;
                        entries.push((key, val));
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RBrace)?;
                Ok(Expr::ObjectLit(entries))
            }
            Tok::Function => {
                let name = if let Tok::Ident(n) = self.peek() {
                    let n = n.clone();
                    self.advance();
                    Some(n)
                } else {
                    None
                };
                let params = self.parse_param_list()?;
                let body = self.parse_block_stmts()?;
                Ok(Expr::Function { name, params, body })
            }
            Tok::New => match self.advance() {
                Tok::Ident(ref ctor) if ctor == "Array" => {
                    self.expect(&Tok::LParen)?;
                    let len_expr = if matches!(self.peek(), Tok::RParen) {
                        Expr::Literal(JsValue::Number(0.0))
                    } else {
                        self.parse_expr()?
                    };
                    self.expect(&Tok::RParen)?;
                    Ok(Expr::NewArray(Box::new(len_expr)))
                }
                other => Err(SandboxError::SyntaxError(format!(
                    "unsupported `new` constructor: {other:?}"
                ))),
            },
            other => Err(SandboxError::SyntaxError(format!(
                "unexpected token in expression: {other:?}"
            ))),
        }
    }
}

// =============================================================================
// Sandboxed Deterministic Evaluator
// =============================================================================

#[derive(Debug, Clone)]
struct Binding {
    value: JsValue,
    is_const: bool,
}

enum Control {
    Normal(JsValue),
    Return(JsValue),
    Break,
    Continue,
}

/// Deterministic JavaScript sandbox with strict memory, stack depth, and timeout limits.
pub struct QuickJsSandbox {
    config: SandboxConfig,
    scopes: Vec<HashMap<String, Binding>>,
    allocated_bytes: usize,
    call_depth: usize,
    steps: u64,
    start_time: Instant,
}

impl QuickJsSandbox {
    /// Creates a new sandboxed JS runtime with the given [`SandboxConfig`].
    pub fn new(config: SandboxConfig) -> Self {
        Self {
            config,
            scopes: vec![HashMap::new()],
            allocated_bytes: 0,
            call_depth: 0,
            steps: 0,
            start_time: Instant::now(),
        }
    }

    /// Reports the host `libquickjs` dynamic library probe result.
    pub fn engine_probe(&self) -> QuickJsProbe {
        probe_libquickjs()
    }

    /// Returns cumulative memory bytes accounted by the sandbox in the current evaluation.
    pub fn memory_used(&self) -> usize {
        self.allocated_bytes
    }

    /// Evaluates a JavaScript program string under strict memory, stack, and timeout enforcement.
    pub fn eval(&mut self, source: &str) -> Result<JsValue, SandboxError> {
        self.start_time = Instant::now();
        self.steps = 0;
        self.call_depth = 0;
        self.charge_memory(source.len())?;

        let tokens = tokenize(source)?;
        let mut parser = Parser::new(tokens);
        let stmts = parser.parse_program()?;

        // Hoist top-level function declarations
        for s in &stmts {
            if let Stmt::FuncDecl { name, params, body } = s {
                let func = JsValue::Function(JsFunction {
                    name: Some(name.clone()),
                    params: params.clone(),
                    body: body.clone(),
                });
                self.define_var(name.clone(), func, false)?;
            }
        }

        let mut last = JsValue::Undefined;
        for s in &stmts {
            match self.exec_stmt(s)? {
                Control::Normal(v) => last = v,
                Control::Return(v) => return Ok(v),
                Control::Break | Control::Continue => {
                    return Err(SandboxError::SyntaxError(
                        "break/continue outside loop".into(),
                    ));
                }
            }
        }
        Ok(last)
    }

    fn tick(&mut self) -> Result<(), SandboxError> {
        self.steps = self.steps.saturating_add(1);
        if let Some(max_steps) = self.config.max_steps {
            if self.steps > max_steps {
                return Err(SandboxError::Timeout {
                    elapsed: self.start_time.elapsed(),
                    limit: self.config.timeout,
                });
            }
        }
        // Check wall-clock timeout every 64 steps for negligible overhead + sub-ms accuracy.
        if (self.steps & 63) == 0 {
            let elapsed = self.start_time.elapsed();
            if elapsed >= self.config.timeout {
                return Err(SandboxError::Timeout {
                    elapsed,
                    limit: self.config.timeout,
                });
            }
        }
        Ok(())
    }

    fn charge_memory(&mut self, bytes: usize) -> Result<(), SandboxError> {
        let next = self.allocated_bytes.saturating_add(bytes);
        if next > self.config.max_memory_bytes {
            return Err(SandboxError::MemoryLimitExceeded {
                used: next,
                limit: self.config.max_memory_bytes,
            });
        }
        self.allocated_bytes = next;
        Ok(())
    }

    fn value_size_hint(v: &JsValue) -> usize {
        match v {
            JsValue::Undefined | JsValue::Null | JsValue::Bool(_) | JsValue::Number(_) => 16,
            JsValue::String(s) => 24 + s.len(),
            JsValue::Array(items) => 24 + items.iter().map(Self::value_size_hint).sum::<usize>(),
            JsValue::Object(map) => {
                32 + map
                    .iter()
                    .map(|(k, val)| 24 + k.len() + Self::value_size_hint(val))
                    .sum::<usize>()
            }
            JsValue::Function(_) => 64,
        }
    }

    fn define_var(
        &mut self,
        name: String,
        value: JsValue,
        is_const: bool,
    ) -> Result<(), SandboxError> {
        self.charge_memory(name.len() + 32)?;
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, Binding { value, is_const });
        }
        Ok(())
    }

    fn get_var(&self, name: &str) -> Option<JsValue> {
        for scope in self.scopes.iter().rev() {
            if let Some(b) = scope.get(name) {
                return Some(b.value.clone());
            }
        }
        None
    }

    fn set_var(&mut self, name: &str, value: JsValue) -> Result<(), SandboxError> {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(b) = scope.get_mut(name) {
                if b.is_const {
                    return Err(SandboxError::RuntimeError(format!(
                        "assignment to constant variable `{name}`"
                    )));
                }
                b.value = value;
                return Ok(());
            }
        }
        // JS non-strict fallback: assign in global scope
        self.define_var(name.to_string(), value, false)
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> Result<Control, SandboxError> {
        self.tick()?;
        match stmt {
            Stmt::VarDecl {
                name,
                init,
                is_const,
            } => {
                let val = match init {
                    Some(e) => self.eval_expr(e)?,
                    None => JsValue::Undefined,
                };
                self.define_var(name.clone(), val, *is_const)?;
                Ok(Control::Normal(JsValue::Undefined))
            }
            Stmt::FuncDecl { name, params, body } => {
                let func = JsValue::Function(JsFunction {
                    name: Some(name.clone()),
                    params: params.clone(),
                    body: body.clone(),
                });
                self.define_var(name.clone(), func, false)?;
                Ok(Control::Normal(JsValue::Undefined))
            }
            Stmt::Block(stmts) => {
                self.scopes.push(HashMap::new());
                let res = self.exec_stmt_list(stmts);
                self.scopes.pop();
                res
            }
            Stmt::If {
                cond,
                then_br,
                else_br,
            } => {
                if self.eval_expr(cond)?.is_truthy() {
                    self.exec_stmt(then_br)
                } else if let Some(eb) = else_br {
                    self.exec_stmt(eb)
                } else {
                    Ok(Control::Normal(JsValue::Undefined))
                }
            }
            Stmt::While { cond, body } => {
                let mut last = JsValue::Undefined;
                while self.eval_expr(cond)?.is_truthy() {
                    self.tick()?;
                    match self.exec_stmt(body)? {
                        Control::Normal(v) => last = v,
                        Control::Continue => continue,
                        Control::Break => break,
                        Control::Return(v) => return Ok(Control::Return(v)),
                    }
                }
                Ok(Control::Normal(last))
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                self.scopes.push(HashMap::new());
                let loop_res = (|| -> Result<Control, SandboxError> {
                    if let Some(init_stmt) = init {
                        self.exec_stmt(init_stmt)?;
                    }
                    let mut last = JsValue::Undefined;
                    loop {
                        self.tick()?;
                        if let Some(c) = cond {
                            if !self.eval_expr(c)?.is_truthy() {
                                break;
                            }
                        }
                        match self.exec_stmt(body)? {
                            Control::Normal(v) => last = v,
                            Control::Continue => {}
                            Control::Break => break,
                            Control::Return(v) => return Ok(Control::Return(v)),
                        }
                        if let Some(u) = update {
                            self.eval_expr(u)?;
                        }
                    }
                    Ok(Control::Normal(last))
                })();
                self.scopes.pop();
                loop_res
            }
            Stmt::Return(expr) => {
                let val = match expr {
                    Some(e) => self.eval_expr(e)?,
                    None => JsValue::Undefined,
                };
                Ok(Control::Return(val))
            }
            Stmt::Break => Ok(Control::Break),
            Stmt::Continue => Ok(Control::Continue),
            Stmt::Expr(expr) => Ok(Control::Normal(self.eval_expr(expr)?)),
        }
    }

    fn exec_stmt_list(&mut self, stmts: &[Stmt]) -> Result<Control, SandboxError> {
        let mut last = JsValue::Undefined;
        for s in stmts {
            match self.exec_stmt(s)? {
                Control::Normal(v) => last = v,
                other => return Ok(other),
            }
        }
        Ok(Control::Normal(last))
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<JsValue, SandboxError> {
        self.tick()?;
        match expr {
            Expr::Literal(v) => {
                if let JsValue::String(s) = v {
                    self.charge_memory(s.len())?;
                }
                Ok(v.clone())
            }
            Expr::Ident(name) => {
                if let Some(v) = self.get_var(name) {
                    return Ok(v);
                }
                match name.as_str() {
                    "Math" | "Object" | "Array" | "Number" | "String" | "parseInt" => {
                        Ok(JsValue::String(format!("__builtin_{name}__")))
                    }
                    _ => Err(SandboxError::RuntimeError(format!(
                        "ReferenceError: `{name}` is not defined"
                    ))),
                }
            }
            Expr::ArrayLit(items) => {
                self.charge_memory(24 + items.len() * 16)?;
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.eval_expr(it)?);
                }
                Ok(JsValue::Array(out))
            }
            Expr::ObjectLit(entries) => {
                self.charge_memory(32 + entries.len() * 32)?;
                let mut map = BTreeMap::new();
                for (k, v_expr) in entries {
                    let v = self.eval_expr(v_expr)?;
                    self.charge_memory(k.len())?;
                    map.insert(k.clone(), v);
                }
                Ok(JsValue::Object(map))
            }
            Expr::Function { name, params, body } => Ok(JsValue::Function(JsFunction {
                name: name.clone(),
                params: params.clone(),
                body: body.clone(),
            })),
            Expr::NewArray(len_expr) => {
                let n = self.eval_expr(len_expr)?.to_number();
                if !n.is_finite() || n < 0.0 {
                    return Err(SandboxError::RuntimeError("Invalid array length".into()));
                }
                let count = n as usize;
                let est = count.saturating_mul(24).saturating_add(24);
                self.charge_memory(est)?;
                Ok(JsValue::Array(vec![JsValue::Undefined; count]))
            }
            Expr::Unary { op, expr } => {
                let val = self.eval_expr(expr)?;
                Ok(match op {
                    UnOp::Neg => JsValue::Number(-val.to_number()),
                    UnOp::Pos => JsValue::Number(val.to_number()),
                    UnOp::Not => JsValue::Bool(!val.is_truthy()),
                    UnOp::Typeof => JsValue::String(val.type_of().to_string()),
                })
            }
            Expr::Binary { op, lhs, rhs } => self.eval_binary(*op, lhs, rhs),
            Expr::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                if self.eval_expr(cond)?.is_truthy() {
                    self.eval_expr(then_e)
                } else {
                    self.eval_expr(else_e)
                }
            }
            Expr::Assign { op, target, value } => {
                let rhs = self.eval_expr(value)?;
                let new_val = if matches!(op, AssignOp::Set) {
                    rhs
                } else {
                    let cur = self.eval_expr(target)?;
                    self.apply_compound_assign(op, cur, rhs)?
                };
                self.assign_target(target, new_val.clone())?;
                Ok(new_val)
            }
            Expr::Update {
                target,
                inc,
                prefix,
            } => {
                let cur = self.eval_expr(target)?.to_number();
                let next = if *inc { cur + 1.0 } else { cur - 1.0 };
                self.assign_target(target, JsValue::Number(next))?;
                Ok(JsValue::Number(if *prefix { next } else { cur }))
            }
            Expr::Member { object, prop } => {
                let obj = self.eval_expr(object)?;
                self.get_member(&obj, prop)
            }
            Expr::Index { object, index } => {
                let obj = self.eval_expr(object)?;
                let idx = self.eval_expr(index)?;
                self.get_index(&obj, &idx)
            }
            Expr::Call { callee, args } => self.eval_call(callee, args),
        }
    }

    fn apply_compound_assign(
        &mut self,
        op: &AssignOp,
        lhs: JsValue,
        rhs: JsValue,
    ) -> Result<JsValue, SandboxError> {
        match op {
            AssignOp::Set => Ok(rhs),
            AssignOp::Add => self.eval_add(lhs, rhs),
            AssignOp::Sub => Ok(JsValue::Number(lhs.to_number() - rhs.to_number())),
            AssignOp::Mul => Ok(JsValue::Number(lhs.to_number() * rhs.to_number())),
            AssignOp::Div => Ok(JsValue::Number(lhs.to_number() / rhs.to_number())),
            AssignOp::Mod => Ok(JsValue::Number(lhs.to_number() % rhs.to_number())),
        }
    }

    fn assign_target(&mut self, target: &Expr, value: JsValue) -> Result<(), SandboxError> {
        match target {
            Expr::Ident(name) => self.set_var(name, value),
            Expr::Member { object, prop } => {
                if let Expr::Ident(obj_name) = object.as_ref() {
                    let mut obj = self.get_var(obj_name).ok_or_else(|| {
                        SandboxError::RuntimeError(format!("undefined object `{obj_name}`"))
                    })?;
                    if let JsValue::Object(ref mut map) = obj {
                        self.charge_memory(prop.len() + Self::value_size_hint(&value))?;
                        map.insert(prop.clone(), value);
                        return self.set_var(obj_name, obj);
                    }
                }
                Err(SandboxError::RuntimeError(
                    "invalid property assignment target".into(),
                ))
            }
            Expr::Index { object, index } => {
                let idx_val = self.eval_expr(index)?;
                if let Expr::Ident(obj_name) = object.as_ref() {
                    let mut obj = self.get_var(obj_name).ok_or_else(|| {
                        SandboxError::RuntimeError(format!("undefined target `{obj_name}`"))
                    })?;
                    match obj {
                        JsValue::Array(ref mut items) => {
                            let idx = idx_val.to_number() as usize;
                            if idx >= items.len() {
                                let grow = idx + 1 - items.len();
                                self.charge_memory(grow.saturating_mul(24))?;
                                items.resize(idx + 1, JsValue::Undefined);
                            }
                            items[idx] = value;
                            return self.set_var(obj_name, obj);
                        }
                        JsValue::Object(ref mut map) => {
                            let k = idx_val.to_js_string();
                            self.charge_memory(k.len() + Self::value_size_hint(&value))?;
                            map.insert(k, value);
                            return self.set_var(obj_name, obj);
                        }
                        _ => {}
                    }
                }
                Err(SandboxError::RuntimeError(
                    "invalid index assignment target".into(),
                ))
            }
            _ => Err(SandboxError::RuntimeError(
                "invalid assignment target".into(),
            )),
        }
    }

    fn eval_add(&mut self, lhs: JsValue, rhs: JsValue) -> Result<JsValue, SandboxError> {
        if matches!(lhs, JsValue::String(_)) || matches!(rhs, JsValue::String(_)) {
            let ls = lhs.to_js_string();
            let rs = rhs.to_js_string();
            let total_len = ls.len().saturating_add(rs.len());
            self.charge_memory(total_len.saturating_add(24))?;
            let mut out = String::with_capacity(total_len);
            out.push_str(&ls);
            out.push_str(&rs);
            Ok(JsValue::String(out))
        } else {
            Ok(JsValue::Number(lhs.to_number() + rhs.to_number()))
        }
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        lhs_e: &Expr,
        rhs_e: &Expr,
    ) -> Result<JsValue, SandboxError> {
        if op == BinOp::And {
            let l = self.eval_expr(lhs_e)?;
            return if l.is_truthy() {
                self.eval_expr(rhs_e)
            } else {
                Ok(l)
            };
        }
        if op == BinOp::Or {
            let l = self.eval_expr(lhs_e)?;
            return if l.is_truthy() {
                Ok(l)
            } else {
                self.eval_expr(rhs_e)
            };
        }

        let l = self.eval_expr(lhs_e)?;
        let r = self.eval_expr(rhs_e)?;
        match op {
            BinOp::Add => self.eval_add(l, r),
            BinOp::Sub => Ok(JsValue::Number(l.to_number() - r.to_number())),
            BinOp::Mul => Ok(JsValue::Number(l.to_number() * r.to_number())),
            BinOp::Div => Ok(JsValue::Number(l.to_number() / r.to_number())),
            BinOp::Mod => Ok(JsValue::Number(l.to_number() % r.to_number())),
            BinOp::StrictEq => Ok(JsValue::Bool(strict_eq(&l, &r))),
            BinOp::StrictNe => Ok(JsValue::Bool(!strict_eq(&l, &r))),
            BinOp::Eq => Ok(JsValue::Bool(loose_eq(&l, &r))),
            BinOp::Ne => Ok(JsValue::Bool(!loose_eq(&l, &r))),
            BinOp::Lt => Ok(JsValue::Bool(compare_lt(&l, &r))),
            BinOp::Le => Ok(JsValue::Bool(compare_le(&l, &r))),
            BinOp::Gt => Ok(JsValue::Bool(compare_lt(&r, &l))),
            BinOp::Ge => Ok(JsValue::Bool(compare_le(&r, &l))),
            BinOp::And | BinOp::Or => unreachable!(),
        }
    }

    fn get_member(&self, obj: &JsValue, prop: &str) -> Result<JsValue, SandboxError> {
        match obj {
            JsValue::String(s) if prop == "length" => Ok(JsValue::Number(s.chars().count() as f64)),
            JsValue::Array(a) if prop == "length" => Ok(JsValue::Number(a.len() as f64)),
            JsValue::Object(map) => Ok(map.get(prop).cloned().unwrap_or(JsValue::Undefined)),
            _ => Ok(JsValue::Undefined),
        }
    }

    fn get_index(&self, obj: &JsValue, idx: &JsValue) -> Result<JsValue, SandboxError> {
        match obj {
            JsValue::Array(items) => {
                let n = idx.to_number();
                if n.is_finite() && n >= 0.0 && (n as usize) < items.len() {
                    Ok(items[n as usize].clone())
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            JsValue::String(s) => {
                let n = idx.to_number();
                if n.is_finite() && n >= 0.0 {
                    if let Some(ch) = s.chars().nth(n as usize) {
                        return Ok(JsValue::String(ch.to_string()));
                    }
                }
                Ok(JsValue::Undefined)
            }
            JsValue::Object(map) => Ok(map
                .get(&idx.to_js_string())
                .cloned()
                .unwrap_or(JsValue::Undefined)),
            _ => Ok(JsValue::Undefined),
        }
    }

    fn eval_call(&mut self, callee: &Expr, arg_exprs: &[Expr]) -> Result<JsValue, SandboxError> {
        // Method calls: `receiver.method(args...)`
        if let Expr::Member { object, prop } = callee {
            let mut args = Vec::with_capacity(arg_exprs.len());
            for a in arg_exprs {
                args.push(self.eval_expr(a)?);
            }
            return self.eval_method_call(object, prop, args);
        }

        let func_val = self.eval_expr(callee)?;
        let mut args = Vec::with_capacity(arg_exprs.len());
        for a in arg_exprs {
            args.push(self.eval_expr(a)?);
        }

        if let JsValue::String(ref tag) = func_val {
            match tag.as_str() {
                "__builtin_Number__" => {
                    let v = args.first().map_or(0.0, JsValue::to_number);
                    return Ok(JsValue::Number(v));
                }
                "__builtin_String__" => {
                    let s = args.first().map_or_else(String::new, JsValue::to_js_string);
                    self.charge_memory(s.len())?;
                    return Ok(JsValue::String(s));
                }
                "__builtin_parseInt__" => {
                    let s = args.first().map_or_else(String::new, JsValue::to_js_string);
                    let radix = args.get(1).map_or(10u32, |v| v.to_number() as u32);
                    let parsed = i64::from_str_radix(s.trim(), radix.clamp(2, 36))
                        .map(|n| n as f64)
                        .unwrap_or(f64::NAN);
                    return Ok(JsValue::Number(parsed));
                }
                _ => {}
            }
        }

        match func_val {
            JsValue::Function(f) => self.invoke_function(&f, args),
            other => Err(SandboxError::RuntimeError(format!(
                "TypeError: `{}` is not a function",
                other.to_js_string()
            ))),
        }
    }

    fn invoke_function(
        &mut self,
        func: &JsFunction,
        args: Vec<JsValue>,
    ) -> Result<JsValue, SandboxError> {
        self.call_depth += 1;
        if self.call_depth > self.config.max_stack_depth {
            let depth = self.call_depth;
            self.call_depth -= 1;
            return Err(SandboxError::StackOverflow {
                depth,
                limit: self.config.max_stack_depth,
            });
        }

        self.scopes.push(HashMap::new());
        let exec_res = (|| -> Result<JsValue, SandboxError> {
            for (idx, param) in func.params.iter().enumerate() {
                let val = args.get(idx).cloned().unwrap_or(JsValue::Undefined);
                self.define_var(param.clone(), val, false)?;
            }
            // Hoist nested function declarations
            for s in &func.body {
                if let Stmt::FuncDecl { name, params, body } = s {
                    let nested = JsValue::Function(JsFunction {
                        name: Some(name.clone()),
                        params: params.clone(),
                        body: body.clone(),
                    });
                    self.define_var(name.clone(), nested, false)?;
                }
            }
            match self.exec_stmt_list(&func.body)? {
                Control::Return(v) => Ok(v),
                Control::Normal(_) => Ok(JsValue::Undefined),
                Control::Break | Control::Continue => Err(SandboxError::SyntaxError(
                    "break/continue outside loop".into(),
                )),
            }
        })();

        self.scopes.pop();
        self.call_depth -= 1;
        exec_res
    }

    fn eval_method_call(
        &mut self,
        receiver_expr: &Expr,
        method: &str,
        args: Vec<JsValue>,
    ) -> Result<JsValue, SandboxError> {
        // Static builtins: Math.*, Object.*, Array.*
        if let Expr::Ident(name) = receiver_expr {
            if self.get_var(name).is_none() {
                match name.as_str() {
                    "Math" => return eval_math_method(method, &args),
                    "Object" if method == "keys" => {
                        if let Some(JsValue::Object(map)) = args.first() {
                            let keys: Vec<JsValue> =
                                map.keys().cloned().map(JsValue::String).collect();
                            self.charge_memory(keys.len() * 24)?;
                            return Ok(JsValue::Array(keys));
                        }
                        return Ok(JsValue::Array(Vec::new()));
                    }
                    "Array" if method == "isArray" => {
                        return Ok(JsValue::Bool(matches!(
                            args.first(),
                            Some(JsValue::Array(_))
                        )));
                    }
                    _ => {}
                }
            }
        }

        // Mutating array methods on identifier receivers: `a.push(...)`, `a.pop()`, `a.reverse()`
        if let Expr::Ident(var_name) = receiver_expr {
            if let Some(JsValue::Array(mut items)) = self.get_var(var_name) {
                match method {
                    "push" => {
                        for a in args {
                            self.charge_memory(Self::value_size_hint(&a).saturating_add(16))?;
                            items.push(a);
                        }
                        let new_len = items.len() as f64;
                        self.set_var(var_name, JsValue::Array(items))?;
                        return Ok(JsValue::Number(new_len));
                    }
                    "pop" => {
                        let popped = items.pop().unwrap_or(JsValue::Undefined);
                        self.set_var(var_name, JsValue::Array(items))?;
                        return Ok(popped);
                    }
                    "reverse" => {
                        items.reverse();
                        let res = JsValue::Array(items.clone());
                        self.set_var(var_name, JsValue::Array(items))?;
                        return Ok(res);
                    }
                    _ => {}
                }
            }
        }

        let receiver = self.eval_expr(receiver_expr)?;
        match receiver {
            JsValue::String(s) => self.eval_string_method(&s, method, &args),
            JsValue::Array(items) => self.eval_array_method(items, method, &args),
            JsValue::Object(map) => {
                if let Some(JsValue::Function(f)) = map.get(method) {
                    self.invoke_function(f, args)
                } else {
                    Err(SandboxError::RuntimeError(format!(
                        "TypeError: `{method}` is not a function on object"
                    )))
                }
            }
            _ => Err(SandboxError::RuntimeError(format!(
                "TypeError: cannot call method `{method}`"
            ))),
        }
    }

    fn eval_string_method(
        &mut self,
        s: &str,
        method: &str,
        args: &[JsValue],
    ) -> Result<JsValue, SandboxError> {
        match method {
            "toUpperCase" => {
                let out = s.to_uppercase();
                self.charge_memory(out.len())?;
                Ok(JsValue::String(out))
            }
            "toLowerCase" => {
                let out = s.to_lowercase();
                self.charge_memory(out.len())?;
                Ok(JsValue::String(out))
            }
            "trim" => {
                let out = s.trim().to_string();
                self.charge_memory(out.len())?;
                Ok(JsValue::String(out))
            }
            "repeat" => {
                let n = args.first().map_or(0.0, JsValue::to_number);
                if !n.is_finite() || n < 0.0 {
                    return Err(SandboxError::RuntimeError(
                        "RangeError: invalid repeat count".into(),
                    ));
                }
                let count = n as usize;
                let total_bytes = s.len().saturating_mul(count).saturating_add(24);
                // Enforce memory limit BEFORE allocating!
                self.charge_memory(total_bytes)?;
                Ok(JsValue::String(s.repeat(count)))
            }
            "split" => {
                let sep = args.first().map_or_else(String::new, JsValue::to_js_string);
                let parts: Vec<JsValue> = if sep.is_empty() {
                    s.chars().map(|c| JsValue::String(c.to_string())).collect()
                } else {
                    s.split(&sep)
                        .map(|p| JsValue::String(p.to_string()))
                        .collect()
                };
                self.charge_memory(parts.len() * 24 + s.len())?;
                Ok(JsValue::Array(parts))
            }
            "slice" => {
                let chars: Vec<char> = s.chars().collect();
                let len = chars.len() as isize;
                let start = normalize_slice_idx(args.first(), len, 0);
                let end = normalize_slice_idx(args.get(1), len, len);
                let out: String = if start < end {
                    chars[start as usize..end as usize].iter().collect()
                } else {
                    String::new()
                };
                self.charge_memory(out.len())?;
                Ok(JsValue::String(out))
            }
            "includes" => {
                let sub = args.first().map_or_else(String::new, JsValue::to_js_string);
                Ok(JsValue::Bool(s.contains(&sub)))
            }
            "startsWith" => {
                let p = args.first().map_or_else(String::new, JsValue::to_js_string);
                Ok(JsValue::Bool(s.starts_with(&p)))
            }
            "endsWith" => {
                let p = args.first().map_or_else(String::new, JsValue::to_js_string);
                Ok(JsValue::Bool(s.ends_with(&p)))
            }
            "indexOf" => {
                let sub = args.first().map_or_else(String::new, JsValue::to_js_string);
                let idx = s.find(&sub).map_or(-1.0, |i| i as f64);
                Ok(JsValue::Number(idx))
            }
            "replace" => {
                let from = args.first().map_or_else(String::new, JsValue::to_js_string);
                let to = args.get(1).map_or_else(String::new, JsValue::to_js_string);
                let out = s.replacen(&from, &to, 1);
                self.charge_memory(out.len())?;
                Ok(JsValue::String(out))
            }
            "charAt" => {
                let idx = args.first().map_or(0.0, JsValue::to_number) as usize;
                let out = s
                    .chars()
                    .nth(idx)
                    .map_or_else(String::new, |c| c.to_string());
                Ok(JsValue::String(out))
            }
            _ => Err(SandboxError::RuntimeError(format!(
                "TypeError: string method `{method}` not supported"
            ))),
        }
    }

    fn eval_array_method(
        &mut self,
        items: Vec<JsValue>,
        method: &str,
        args: &[JsValue],
    ) -> Result<JsValue, SandboxError> {
        match method {
            "join" => {
                let sep = args
                    .first()
                    .map_or_else(|| ",".to_string(), JsValue::to_js_string);
                let out = items
                    .iter()
                    .map(JsValue::to_js_string)
                    .collect::<Vec<_>>()
                    .join(&sep);
                self.charge_memory(out.len())?;
                Ok(JsValue::String(out))
            }
            "map" => {
                let Some(JsValue::Function(f)) = args.first() else {
                    return Err(SandboxError::RuntimeError("map expects a function".into()));
                };
                let mut out = Vec::with_capacity(items.len());
                for (i, item) in items.into_iter().enumerate() {
                    let v = self.invoke_function(f, vec![item, JsValue::Number(i as f64)])?;
                    self.charge_memory(Self::value_size_hint(&v))?;
                    out.push(v);
                }
                Ok(JsValue::Array(out))
            }
            "filter" => {
                let Some(JsValue::Function(f)) = args.first() else {
                    return Err(SandboxError::RuntimeError(
                        "filter expects a function".into(),
                    ));
                };
                let mut out = Vec::new();
                for (i, item) in items.into_iter().enumerate() {
                    let keep = self
                        .invoke_function(f, vec![item.clone(), JsValue::Number(i as f64)])?
                        .is_truthy();
                    if keep {
                        self.charge_memory(Self::value_size_hint(&item))?;
                        out.push(item);
                    }
                }
                Ok(JsValue::Array(out))
            }
            "reduce" => {
                let Some(JsValue::Function(f)) = args.first() else {
                    return Err(SandboxError::RuntimeError(
                        "reduce expects a function".into(),
                    ));
                };
                let mut iter = items.into_iter().enumerate();
                let mut acc = if let Some(init) = args.get(1) {
                    init.clone()
                } else if let Some((_, first)) = iter.next() {
                    first
                } else {
                    return Err(SandboxError::RuntimeError(
                        "Reduce of empty array with no initial value".into(),
                    ));
                };
                for (i, item) in iter {
                    acc = self.invoke_function(f, vec![acc, item, JsValue::Number(i as f64)])?;
                }
                Ok(acc)
            }
            "slice" => {
                let len = items.len() as isize;
                let start = normalize_slice_idx(args.first(), len, 0);
                let end = normalize_slice_idx(args.get(1), len, len);
                let out = if start < end {
                    items[start as usize..end as usize].to_vec()
                } else {
                    Vec::new()
                };
                self.charge_memory(out.len() * 16)?;
                Ok(JsValue::Array(out))
            }
            "concat" => {
                let mut out = items;
                for a in args {
                    match a {
                        JsValue::Array(other) => {
                            self.charge_memory(other.len().saturating_mul(24))?;
                            out.extend(other.iter().cloned());
                        }
                        other => {
                            self.charge_memory(Self::value_size_hint(other))?;
                            out.push(other.clone());
                        }
                    }
                }
                Ok(JsValue::Array(out))
            }
            "includes" => {
                let needle = args.first().cloned().unwrap_or(JsValue::Undefined);
                Ok(JsValue::Bool(items.iter().any(|x| strict_eq(x, &needle))))
            }
            "indexOf" => {
                let needle = args.first().cloned().unwrap_or(JsValue::Undefined);
                let idx = items
                    .iter()
                    .position(|x| strict_eq(x, &needle))
                    .map_or(-1.0, |i| i as f64);
                Ok(JsValue::Number(idx))
            }
            _ => Err(SandboxError::RuntimeError(format!(
                "TypeError: array method `{method}` not supported"
            ))),
        }
    }
}

fn eval_math_method(method: &str, args: &[JsValue]) -> Result<JsValue, SandboxError> {
    let n0 = args.first().map_or(f64::NAN, JsValue::to_number);
    let n1 = args.get(1).map_or(f64::NAN, JsValue::to_number);
    let res = match method {
        "floor" => n0.floor(),
        "ceil" => n0.ceil(),
        "round" => n0.round(),
        "abs" => n0.abs(),
        "sqrt" => n0.sqrt(),
        "pow" => n0.powf(n1),
        "min" => args
            .iter()
            .map(JsValue::to_number)
            .fold(f64::INFINITY, f64::min),
        "max" => args
            .iter()
            .map(JsValue::to_number)
            .fold(f64::NEG_INFINITY, f64::max),
        _ => {
            return Err(SandboxError::RuntimeError(format!(
                "TypeError: Math.{method} is not a function"
            )));
        }
    };
    Ok(JsValue::Number(res))
}

fn normalize_slice_idx(arg: Option<&JsValue>, len: isize, default: isize) -> isize {
    let Some(v) = arg else {
        return default;
    };
    if matches!(v, JsValue::Undefined) {
        return default;
    }
    let idx = v.to_number() as isize;
    if idx < 0 {
        (len + idx).max(0)
    } else {
        idx.min(len)
    }
}

fn strict_eq(a: &JsValue, b: &JsValue) -> bool {
    match (a, b) {
        (JsValue::Undefined, JsValue::Undefined) | (JsValue::Null, JsValue::Null) => true,
        (JsValue::Bool(x), JsValue::Bool(y)) => x == y,
        (JsValue::Number(x), JsValue::Number(y)) => x == y,
        (JsValue::String(x), JsValue::String(y)) => x == y,
        _ => false,
    }
}

fn loose_eq(a: &JsValue, b: &JsValue) -> bool {
    match (a, b) {
        (JsValue::Null, JsValue::Undefined) | (JsValue::Undefined, JsValue::Null) => true,
        (JsValue::String(x), JsValue::String(y)) => x == y,
        (JsValue::Bool(x), JsValue::Bool(y)) => x == y,
        (JsValue::Number(x), JsValue::Number(y)) => x == y,
        (JsValue::Number(_), JsValue::String(_))
        | (JsValue::String(_), JsValue::Number(_))
        | (JsValue::Bool(_), _)
        | (_, JsValue::Bool(_)) => a.to_number() == b.to_number(),
        _ => strict_eq(a, b),
    }
}

fn compare_lt(a: &JsValue, b: &JsValue) -> bool {
    match (a, b) {
        (JsValue::String(x), JsValue::String(y)) => x < y,
        _ => a.to_number() < b.to_number(),
    }
}

fn compare_le(a: &JsValue, b: &JsValue) -> bool {
    match (a, b) {
        (JsValue::String(x), JsValue::String(y)) => x <= y,
        _ => a.to_number() <= b.to_number(),
    }
}
