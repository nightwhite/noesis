//! NIR v2 Zero-`Pin` Coroutine Lowerer (`async fn` / `await` / `defer`) for Noesis `!N3`.
//!
//! Compiles `!N3` `async fn` definitions containing sequential, branched, and looped `await`
//! suspension points plus LIFO `defer { ... }` cleanup blocks into:
//! 1. A flat, self-contained **Zero-`Pin` Coroutine Frame Descriptor** ([`CoroFrameLayout`])
//!    containing only scalar `i64` slots (`__state`, `__cancelled`, `__defer_ran`, `__ret_val`,
//!    `__defer_mask`, parameters, and live-across-await / defer-referenced spilled locals) —
//!    zero `Pin`, zero lifetime annotations, zero self-referential pointers.
//! 2. A canonical `!N2` state-machine function:
//!    `poll_<name>(frame: mut<i64>, resume_val: i64, out_status: mut<i64>) -> i64`
//!    - `out_status[0] = 0`: `Pending`, with `out_status[1] = await_id`
//!    - `out_status[0] = 1`: `Ready`, returning the `i64` coroutine result
//!    - `out_status[0] = 2`: `Cancelled`, after executing all active `defer` blocks in LIFO order
//! 3. Formal Octagon bounds proof via [`parse_sys_noe`] + [`verify_sys_module`] (0 `unsafe`,
//!    0 `trusted`) and native W^X compilation via [`lower_n2_module`] + [`JitModule::compile`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::jit::{JitArg, JitModule};
use crate::nir::{lower_n2_module, NirModule};
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Frame slot index for coroutine state (`0` = entry, `k` = resume block `k`, `-1` = done, `-2` = cancelled).
pub const FRAME_SLOT_STATE: usize = 0;
/// Frame slot index for cancellation flag (`0` = running, `1` = cancel requested).
pub const FRAME_SLOT_CANCELLED: usize = 1;
/// Frame slot index for count of `defer` cleanup blocks executed.
pub const FRAME_SLOT_DEFER_RAN: usize = 2;
/// Frame slot index for stashed return value during `defer` unwind.
pub const FRAME_SLOT_RET_VAL: usize = 3;
/// Frame slot index for bitmask of registered active `defer` cleanup blocks.
pub const FRAME_SLOT_DEFER_MASK: usize = 4;
/// Number of fixed header slots at the start of every Zero-`Pin` coroutine frame.
pub const FRAME_HEADER_SLOTS: usize = 5;

/// `out_status[0]` value indicating the coroutine is suspended awaiting an external event.
pub const POLL_STATUS_PENDING: i64 = 0;
/// `out_status[0]` value indicating the coroutine completed normally.
pub const POLL_STATUS_READY: i64 = 1;
/// `out_status[0]` value indicating the coroutine was cancelled after running active `defer`s.
pub const POLL_STATUS_CANCELLED: i64 = 2;

/// Errors produced when parsing, lowering, verifying, or executing a `!N3` coroutine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoroLowerError {
    pub message: String,
}

impl CoroLowerError {
    fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl fmt::Display for CoroLowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "coroutine lower/exec error: {}", self.message)
    }
}

impl std::error::Error for CoroLowerError {}

/// Metadata for a single `await` suspension point discovered in an `async fn`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoroAwaitPoint {
    /// 1-based static suspension site ID.
    pub id: i64,
    /// CFG basic block ID resumed when this suspension completes.
    pub resume_state: i64,
    /// Optional symbolic callee name if the awaited expression is `callee(...)`.
    pub callee: Option<String>,
    /// True when `out_status[1]` carries a dynamically computed `i64` await-ID expression.
    pub is_dynamic_id: bool,
    /// Variable bound by `let x = await ...` / `x = await ...`, if any.
    pub bind_var: Option<String>,
}

/// Flat Zero-`Pin` coroutine frame descriptor (`[i64; total_slots]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoroFrameLayout {
    /// Always `false`: flat scalar `i64` frame with zero self-referential pointers.
    pub requires_pin: bool,
    /// Total number of `i64` slots in the frame (header + params + spilled locals).
    pub total_slots: usize,
    /// Total frame size in bytes (`total_slots * 8`).
    pub frame_bytes: usize,
    /// Parameter names in declaration order paired with their frame slot index.
    pub param_slots: Vec<(String, usize)>,
    /// All spilled non-header variables (params + spilled locals) mapped to slot index.
    pub var_slots: BTreeMap<String, usize>,
    /// Exact sorted list of variables computed as live across at least one `await`.
    pub live_across_await: Vec<String>,
    /// Variables spilled to the frame (live across await, live across CFG blocks, or used in `defer`).
    pub spilled_locals: Vec<String>,
    /// Locals kept strictly in SSA registers inside a single basic block (never spilled).
    pub non_spilled_locals: Vec<String>,
}

impl CoroFrameLayout {
    /// Allocates and initializes a flat Zero-`Pin` coroutine frame with function arguments.
    pub fn init_frame(&self, args: &[i64]) -> Result<Vec<i64>, CoroLowerError> {
        if args.len() != self.param_slots.len() {
            return Err(CoroLowerError::new(format!(
                "coroutine expects {} argument(s), got {}",
                self.param_slots.len(),
                args.len()
            )));
        }
        let mut frame = vec![0i64; self.total_slots];
        for ((_, slot), &val) in self.param_slots.iter().zip(args.iter()) {
            frame[*slot] = val;
        }
        Ok(frame)
    }

    /// Returns the frame slot index for a variable name, if spilled in the frame.
    pub fn slot_of(&self, name: &str) -> Option<usize> {
        self.var_slots.get(name).copied()
    }

    /// Reads a spilled variable's current `i64` value from `frame`.
    pub fn read_var(&self, frame: &[i64], name: &str) -> Option<i64> {
        let slot = self.slot_of(name)?;
        frame.get(slot).copied()
    }
}

/// Verified, lowered Zero-`Pin` coroutine bundle (`!N2` + Octagon proof + NIR v2).
#[derive(Debug, Clone)]
pub struct LoweredCoroutine {
    pub fn_name: String,
    pub poll_fn_name: String,
    pub layout: CoroFrameLayout,
    pub await_points: Vec<CoroAwaitPoint>,
    pub defer_count: usize,
    pub n2_source: String,
    pub nir: NirModule,
    pub eliminated_bounds_checks: usize,
}

/// JIT-compiled Zero-`Pin` coroutine ready to be driven by [`CoroExecutor`].
pub struct CompiledCoro {
    pub lowered: LoweredCoroutine,
    pub jit: JitModule,
}

impl CompiledCoro {
    /// Lowers `!N3` `async fn` source, proves bounds via Octagon, lowers to NIR, and JIT-compiles.
    pub fn from_n3(src: &str) -> Result<Self, CoroLowerError> {
        let lowered = lower_async_n3(src)?;
        let jit = JitModule::compile(&lowered.nir)
            .map_err(|e| CoroLowerError::new(format!("JIT compilation failed: {e}")))?;
        Ok(Self { lowered, jit })
    }
}

/// Status returned by a single poll of a lowered Zero-`Pin` coroutine state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoroPollStatus {
    /// Suspended at an `await` point (`out_status[0] == 0`, `out_status[1] == await_id`).
    Pending { await_id: i64 },
    /// Completed normally with return value (`out_status[0] == 1`).
    Ready(i64),
    /// Cancelled cleanly after running all active `defer` blocks (`out_status[0] == 2`).
    Cancelled,
}

/// Resolution returned by an await-resolver callback in [`CoroExecutor::run_jit_coro`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AwaitResolution {
    /// Resume the coroutine with this `i64` result value.
    Resume(i64),
    /// Request cancellation; next poll runs active `defer` blocks in LIFO order and returns `Cancelled`.
    Cancel,
}

/// Final outcome of driving a JIT-compiled coroutine through [`CoroExecutor::run_jit_coro`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoroRunResult {
    pub status: CoroPollStatus,
    pub polls: usize,
    pub awaits_encountered: Vec<i64>,
    pub defer_ran_count: i64,
    pub frame: Vec<i64>,
}

impl CoroRunResult {
    /// Reads a spilled variable from the final coroutine frame by name.
    pub fn frame_var(&self, layout: &CoroFrameLayout, name: &str) -> Option<i64> {
        layout.read_var(&self.frame, name)
    }
}

/// Executor for Zero-`Pin` JIT-compiled `!N2` coroutine state machines.
pub struct CoroExecutor;

impl CoroExecutor {
    /// Marks a coroutine frame as cancelled (`frame[FRAME_SLOT_CANCELLED] = 1`).
    pub fn request_cancel(frame: &mut [i64]) {
        if frame.len() > FRAME_SLOT_CANCELLED {
            frame[FRAME_SLOT_CANCELLED] = 1;
        }
    }

    /// Executes a single native JIT poll step on `compiled` with `frame` and `resume_val`.
    pub fn poll_once(
        compiled: &CompiledCoro,
        frame: &mut [i64],
        resume_val: i64,
    ) -> Result<CoroPollStatus, CoroLowerError> {
        if frame.len() < compiled.lowered.layout.total_slots {
            return Err(CoroLowerError::new(format!(
                "coroutine frame too small: got {} slots, need {}",
                frame.len(),
                compiled.lowered.layout.total_slots
            )));
        }
        let mut out_status = [0i64; 2];
        let ret = compiled
            .jit
            .call_i64(
                &compiled.lowered.poll_fn_name,
                &[
                    JitArg::mut_slice(frame),
                    JitArg::I64(resume_val),
                    JitArg::mut_slice(&mut out_status),
                ],
            )
            .map_err(|e| CoroLowerError::new(format!("JIT poll invocation failed: {e}")))?;
        match out_status[0] {
            POLL_STATUS_PENDING => Ok(CoroPollStatus::Pending {
                await_id: out_status[1],
            }),
            POLL_STATUS_READY => Ok(CoroPollStatus::Ready(ret)),
            POLL_STATUS_CANCELLED => Ok(CoroPollStatus::Cancelled),
            other => Err(CoroLowerError::new(format!(
                "invalid coroutine out_status[0] = {other}"
            ))),
        }
    }

    /// Drives a JIT-compiled `!N3` coroutine across arbitrary `await` suspension points
    /// until it reaches [`CoroPollStatus::Ready`] or [`CoroPollStatus::Cancelled`].
    pub fn run_jit_coro<F>(
        compiled: &CompiledCoro,
        args: &[i64],
        mut resolver: F,
    ) -> Result<CoroRunResult, CoroLowerError>
    where
        F: FnMut(i64, usize) -> AwaitResolution,
    {
        let mut frame = compiled.lowered.layout.init_frame(args)?;
        let mut resume_val = 0i64;
        let mut polls = 0usize;
        let mut awaits_encountered = Vec::new();
        const MAX_POLLS: usize = 100_000;

        loop {
            if polls >= MAX_POLLS {
                return Err(CoroLowerError::new(
                    "coroutine exceeded maximum poll budget (100_000)",
                ));
            }
            polls += 1;
            match Self::poll_once(compiled, &mut frame, resume_val)? {
                CoroPollStatus::Pending { await_id } => {
                    let step = awaits_encountered.len();
                    awaits_encountered.push(await_id);
                    match resolver(await_id, step) {
                        AwaitResolution::Resume(val) => {
                            resume_val = val;
                        }
                        AwaitResolution::Cancel => {
                            Self::request_cancel(&mut frame);
                            resume_val = 0;
                        }
                    }
                }
                status @ (CoroPollStatus::Ready(_) | CoroPollStatus::Cancelled) => {
                    return Ok(CoroRunResult {
                        status,
                        polls,
                        awaits_encountered,
                        defer_ran_count: frame[FRAME_SLOT_DEFER_RAN],
                        frame,
                    });
                }
            }
        }
    }
}

/// Lowers `!N3` source containing an `async fn` into a formally verified `!N2` state machine
/// and NIR v2 module with a flat Zero-`Pin` [`CoroFrameLayout`].
pub fn lower_async_n3(src: &str) -> Result<LoweredCoroutine, CoroLowerError> {
    let empty_callees = HashMap::new();
    let tokens = tokenize(src)?;
    let ast = Parser::new(&tokens).parse_async_fn()?;
    let cfg = build_cfg_with_callees(&ast, &empty_callees)?;
    let layout = compute_frame_layout(&ast, &cfg);
    let n2_source = emit_n2_with_callees(&ast, &cfg, &layout, &empty_callees, true)?;

    // Formally verify the emitted !N2 with the Octagon prover (0 unsafe, 0 trusted).
    let sys_mod = parse_sys_noe(&n2_source).map_err(|e| {
        CoroLowerError::new(format!(
            "internal !N2 parse error: {e}\n--- emitted !N2 ---\n{n2_source}"
        ))
    })?;
    let cert = verify_sys_module(&sys_mod).map_err(|e| {
        CoroLowerError::new(format!(
            "Octagon verification failed on lowered coroutine: {e}\n--- emitted !N2 ---\n{n2_source}"
        ))
    })?;
    let nir = lower_n2_module(&sys_mod)
        .map_err(|e| CoroLowerError::new(format!("NIR lowering failed: {e}")))?;

    Ok(LoweredCoroutine {
        fn_name: ast.name.clone(),
        poll_fn_name: format!("poll_{}", ast.name),
        layout,
        await_points: cfg.await_points,
        defer_count: cfg.defers.len(),
        n2_source,
        nir,
        eliminated_bounds_checks: cert.total_eliminated_bounds_checks(),
    })
}

/// Signature of a sibling function in the same `!N3` module that an `async fn` may invoke.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CalleeKind {
    /// Regular synchronous `!N3` function.
    Sync { params: Vec<String>, ret_ty: String },
    /// Another `async fn` in the same module, driven via its generated `__noesis_block_on_<name>`.
    Async {
        driver_name: String,
        param_count: usize,
    },
}

/// Unbundled lowered `!N2` fragment for a single `async fn` inside a multi-function `!N3` module.
#[derive(Debug, Clone)]
pub(crate) struct LoweredAsyncFnFragment {
    pub poll_fn_name: String,
    pub layout: CoroFrameLayout,
    pub poll_n2_body: String,
}

/// Lowers a single `async fn` from a multi-function `!N3` module with visibility into sibling
/// sync and async functions in `callees`. Returns the `fn poll_<name> ... end` `!N2` fragment
/// without a leading `!N2` header so [`super::n3_bridge`] can compose the full module.
pub(crate) fn lower_async_fn_in_module(
    src: &str,
    callees: &HashMap<String, CalleeKind>,
) -> Result<LoweredAsyncFnFragment, CoroLowerError> {
    let tokens = tokenize(src)?;
    let ast = Parser::new(&tokens).parse_async_fn()?;
    let cfg = build_cfg_with_callees(&ast, callees)?;
    let layout = compute_frame_layout(&ast, &cfg);
    let poll_n2_body = emit_n2_with_callees(&ast, &cfg, &layout, callees, false)?;
    Ok(LoweredAsyncFnFragment {
        poll_fn_name: format!("poll_{}", ast.name),
        layout,
        poll_n2_body,
    })
}

// =============================================================================
// Lexer & AST for `!N3` `async fn` / `await` / `defer`
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Int(i64),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Semi,
    Arrow,
    DotDot,
    Eq,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    PlusEq,
    Minus,
    MinusEq,
    Star,
    StarEq,
    Slash,
    SlashEq,
    Percent,
    Bang,
    Amp,
    AmpAmp,
    Pipe,
    PipePipe,
    Caret,
    Shl,
    Shr,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, CoroLowerError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();

    // Skip optional leading whitespace, comments, and `!N3` dialect header.
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if src[i..].starts_with("!N3") {
            i += 3;
            continue;
        }
        break;
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // Identifier / keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        // Integer literal (decimal or 0x...)
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                let hex_start = i;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
                let cleaned: String = src[hex_start..i].chars().filter(|&c| c != '_').collect();
                let v = i64::from_str_radix(&cleaned, 16)
                    .map_err(|_| CoroLowerError::new(format!("invalid hex literal `{cleaned}`")))?;
                out.push(Tok::Int(v));
            } else {
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                let cleaned: String = src[start..i].chars().filter(|&c| c != '_').collect();
                let v = cleaned
                    .parse::<i64>()
                    .map_err(|_| CoroLowerError::new(format!("invalid int literal `{cleaned}`")))?;
                out.push(Tok::Int(v));
            }
            continue;
        }

        // Two-character operators
        if i + 1 < bytes.len() {
            let pair = (b, bytes[i + 1]);
            let matched = match pair {
                (b'-', b'>') => Some(Tok::Arrow),
                (b'.', b'.') => Some(Tok::DotDot),
                (b'=', b'=') => Some(Tok::EqEq),
                (b'!', b'=') => Some(Tok::Ne),
                (b'<', b'=') => Some(Tok::Le),
                (b'>', b'=') => Some(Tok::Ge),
                (b'<', b'<') => Some(Tok::Shl),
                (b'>', b'>') => Some(Tok::Shr),
                (b'+', b'=') => Some(Tok::PlusEq),
                (b'-', b'=') => Some(Tok::MinusEq),
                (b'*', b'=') => Some(Tok::StarEq),
                (b'/', b'=') => Some(Tok::SlashEq),
                (b'&', b'&') => Some(Tok::AmpAmp),
                (b'|', b'|') => Some(Tok::PipePipe),
                _ => None,
            };
            if let Some(tok) = matched {
                out.push(tok);
                i += 2;
                continue;
            }
        }

        let single = match b {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b',' => Tok::Comma,
            b':' => Tok::Colon,
            b';' => Tok::Semi,
            b'=' => Tok::Eq,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'!' => Tok::Bang,
            b'&' => Tok::Amp,
            b'|' => Tok::Pipe,
            b'^' => Tok::Caret,
            other => {
                return Err(CoroLowerError::new(format!(
                    "unexpected character `{}` in !N3 async source",
                    other as char
                )));
            }
        };
        out.push(single);
        i += 1;
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct AsyncFnAst {
    name: String,
    params: Vec<String>,
    body: Vec<AsyncStmt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone)]
enum AsyncStmt {
    Let {
        name: String,
        init: AsyncExpr,
    },
    Var {
        name: String,
        init: AsyncExpr,
    },
    Assign {
        name: String,
        op: AssignOp,
        value: AsyncExpr,
    },
    Await {
        target: Option<String>,
        expr: AsyncExpr,
    },
    Defer {
        body: Vec<AsyncStmt>,
    },
    If {
        cond: AsyncExpr,
        then_body: Vec<AsyncStmt>,
        else_body: Vec<AsyncStmt>,
    },
    While {
        cond: AsyncExpr,
        body: Vec<AsyncStmt>,
    },
    ForRange {
        var: String,
        start: AsyncExpr,
        end: AsyncExpr,
        body: Vec<AsyncStmt>,
    },
    Break,
    Continue,
    Return(Option<AsyncExpr>),
    ExprStmt(AsyncExpr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LogAnd,
    LogOr,
}

#[derive(Debug, Clone)]
enum AsyncExpr {
    Int(i64),
    Bool(bool),
    Var(String),
    Unary(UnOp, Box<AsyncExpr>),
    Binary(BinOp, Box<AsyncExpr>, Box<AsyncExpr>),
    Call { name: String, args: Vec<AsyncExpr> },
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(toks: &'a [Tok]) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, n: usize) -> Option<&'a Tok> {
        self.toks.get(self.pos + n)
    }

    fn next(&mut self) -> Option<&'a Tok> {
        let t = self.toks.get(self.pos)?;
        self.pos += 1;
        Some(t)
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), CoroLowerError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(CoroLowerError::new(format!(
                "expected `{expected:?}`, found `{:?}`",
                self.peek()
            )))
        }
    }

    fn expect_ident(&mut self) -> Result<String, CoroLowerError> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s.clone()),
            other => Err(CoroLowerError::new(format!(
                "expected identifier, found `{other:?}`"
            ))),
        }
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(s)) if s == kw)
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn skip_semis(&mut self) {
        while self.eat(&Tok::Semi) {}
    }

    fn parse_async_fn(&mut self) -> Result<AsyncFnAst, CoroLowerError> {
        let _ = self.eat_kw("pub");
        if !self.eat_kw("async") {
            return Err(CoroLowerError::new(
                "expected `async fn` declaration in !N3 coroutine source",
            ));
        }
        if !self.eat_kw("fn") {
            return Err(CoroLowerError::new("expected `fn` after `async`"));
        }
        let name = self.expect_ident()?;
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(), Some(Tok::RParen) | None) {
            let pname = self.expect_ident()?;
            self.expect(&Tok::Colon)?;
            // Consume parameter type token (scalar type like i64/u64/i32/usize/bool)
            let _pty = self.expect_ident()?;
            params.push(pname);
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        if self.eat(&Tok::Arrow) {
            let _ret_ty = self.expect_ident()?;
        }
        let body = self.parse_block()?;
        Ok(AsyncFnAst { name, params, body })
    }

    fn parse_block(&mut self) -> Result<Vec<AsyncStmt>, CoroLowerError> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        loop {
            self.skip_semis();
            if self.eat(&Tok::RBrace) {
                break;
            }
            if self.peek().is_none() {
                return Err(CoroLowerError::new("unclosed `{` block in async fn"));
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<AsyncStmt, CoroLowerError> {
        self.skip_semis();
        if self.eat_kw("let") {
            let name = self.expect_ident()?;
            if self.eat(&Tok::Colon) {
                let _ty = self.expect_ident()?;
            }
            self.expect(&Tok::Eq)?;
            if self.eat_kw("await") {
                let expr = self.parse_expr()?;
                self.skip_semis();
                return Ok(AsyncStmt::Await {
                    target: Some(name),
                    expr,
                });
            }
            let init = self.parse_expr()?;
            self.skip_semis();
            return Ok(AsyncStmt::Let { name, init });
        }
        if self.eat_kw("var") {
            let name = self.expect_ident()?;
            if self.eat(&Tok::Colon) {
                let _ty = self.expect_ident()?;
            }
            self.expect(&Tok::Eq)?;
            if self.eat_kw("await") {
                let expr = self.parse_expr()?;
                self.skip_semis();
                return Ok(AsyncStmt::Await {
                    target: Some(name),
                    expr,
                });
            }
            let init = self.parse_expr()?;
            self.skip_semis();
            return Ok(AsyncStmt::Var { name, init });
        }
        if self.eat_kw("await") {
            let expr = self.parse_expr()?;
            self.skip_semis();
            return Ok(AsyncStmt::Await { target: None, expr });
        }
        if self.eat_kw("defer") {
            let body = if matches!(self.peek(), Some(Tok::LBrace)) {
                self.parse_block()?
            } else {
                vec![self.parse_stmt()?]
            };
            self.skip_semis();
            return Ok(AsyncStmt::Defer { body });
        }
        if self.eat_kw("if") {
            let cond = self.parse_expr()?;
            let then_body = self.parse_block()?;
            let else_body = if self.eat_kw("else") {
                if self.is_kw("if") {
                    vec![self.parse_stmt()?]
                } else {
                    self.parse_block()?
                }
            } else {
                Vec::new()
            };
            return Ok(AsyncStmt::If {
                cond,
                then_body,
                else_body,
            });
        }
        if self.eat_kw("while") {
            let cond = self.parse_expr()?;
            let body = self.parse_block()?;
            return Ok(AsyncStmt::While { cond, body });
        }
        if self.eat_kw("for") {
            let var = self.expect_ident()?;
            if !self.eat_kw("in") {
                return Err(CoroLowerError::new("expected `in` after `for <var>`"));
            }
            let start = self.parse_expr()?;
            self.expect(&Tok::DotDot)?;
            let end = self.parse_expr()?;
            let body = self.parse_block()?;
            return Ok(AsyncStmt::ForRange {
                var,
                start,
                end,
                body,
            });
        }
        if self.eat_kw("break") {
            self.skip_semis();
            return Ok(AsyncStmt::Break);
        }
        if self.eat_kw("continue") {
            self.skip_semis();
            return Ok(AsyncStmt::Continue);
        }
        if self.eat_kw("ret") || self.eat_kw("return") {
            let val = if matches!(self.peek(), Some(Tok::RBrace | Tok::Semi) | None) {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.skip_semis();
            return Ok(AsyncStmt::Return(val));
        }

        // Assignment (`x = ...`, `x += ...`, etc.) or `x = await ...`
        if let Some(Tok::Ident(_)) = self.peek() {
            if let Some(op) = match self.peek_n(1) {
                Some(Tok::Eq) => Some(AssignOp::Set),
                Some(Tok::PlusEq) => Some(AssignOp::Add),
                Some(Tok::MinusEq) => Some(AssignOp::Sub),
                Some(Tok::StarEq) => Some(AssignOp::Mul),
                Some(Tok::SlashEq) => Some(AssignOp::Div),
                _ => None,
            } {
                let name = self.expect_ident()?;
                self.next(); // consume assign op
                if op == AssignOp::Set && self.eat_kw("await") {
                    let expr = self.parse_expr()?;
                    self.skip_semis();
                    return Ok(AsyncStmt::Await {
                        target: Some(name),
                        expr,
                    });
                }
                let value = self.parse_expr()?;
                self.skip_semis();
                return Ok(AsyncStmt::Assign { name, op, value });
            }
        }

        let expr = self.parse_expr()?;
        self.skip_semis();
        Ok(AsyncStmt::ExprStmt(expr))
    }

    fn parse_expr(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        self.parse_log_or()
    }

    fn parse_log_or(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_log_and()?;
        while self.eat(&Tok::PipePipe) {
            let rhs = self.parse_log_and()?;
            lhs = AsyncExpr::Binary(BinOp::LogOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_log_and(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_bit_or()?;
        while self.eat(&Tok::AmpAmp) {
            let rhs = self.parse_bit_or()?;
            lhs = AsyncExpr::Binary(BinOp::LogAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_or(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_bit_xor()?;
        while self.eat(&Tok::Pipe) {
            let rhs = self.parse_bit_xor()?;
            lhs = AsyncExpr::Binary(BinOp::BitOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_xor(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_bit_and()?;
        while self.eat(&Tok::Caret) {
            let rhs = self.parse_bit_and()?;
            lhs = AsyncExpr::Binary(BinOp::BitXor, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_bit_and(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_equality()?;
        while self.eat(&Tok::Amp) {
            let rhs = self.parse_equality()?;
            lhs = AsyncExpr::Binary(BinOp::BitAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_comparison()?;
        loop {
            let op = if self.eat(&Tok::EqEq) {
                BinOp::Eq
            } else if self.eat(&Tok::Ne) {
                BinOp::Ne
            } else {
                break;
            };
            let rhs = self.parse_comparison()?;
            lhs = AsyncExpr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = if self.eat(&Tok::Lt) {
                BinOp::Lt
            } else if self.eat(&Tok::Le) {
                BinOp::Le
            } else if self.eat(&Tok::Gt) {
                BinOp::Gt
            } else if self.eat(&Tok::Ge) {
                BinOp::Ge
            } else {
                break;
            };
            let rhs = self.parse_shift()?;
            lhs = AsyncExpr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = if self.eat(&Tok::Shl) {
                BinOp::Shl
            } else if self.eat(&Tok::Shr) {
                BinOp::Shr
            } else {
                break;
            };
            let rhs = self.parse_add()?;
            lhs = AsyncExpr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = if self.eat(&Tok::Plus) {
                BinOp::Add
            } else if self.eat(&Tok::Minus) {
                BinOp::Sub
            } else {
                break;
            };
            let rhs = self.parse_mul()?;
            lhs = AsyncExpr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = if self.eat(&Tok::Star) {
                BinOp::Mul
            } else if self.eat(&Tok::Slash) {
                BinOp::Div
            } else if self.eat(&Tok::Percent) {
                BinOp::Rem
            } else {
                break;
            };
            let rhs = self.parse_unary()?;
            lhs = AsyncExpr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        if self.eat(&Tok::Minus) {
            let inner = self.parse_unary()?;
            if let AsyncExpr::Int(v) = inner {
                return Ok(AsyncExpr::Int(v.wrapping_neg()));
            }
            return Ok(AsyncExpr::Unary(UnOp::Neg, Box::new(inner)));
        }
        if self.eat(&Tok::Bang) {
            let inner = self.parse_unary()?;
            return Ok(AsyncExpr::Unary(UnOp::Not, Box::new(inner)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<AsyncExpr, CoroLowerError> {
        match self.next() {
            Some(Tok::Int(v)) => Ok(AsyncExpr::Int(*v)),
            Some(Tok::Ident(name)) if name == "true" => Ok(AsyncExpr::Bool(true)),
            Some(Tok::Ident(name)) if name == "false" => Ok(AsyncExpr::Bool(false)),
            Some(Tok::Ident(name)) => {
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    while !matches!(self.peek(), Some(Tok::RParen) | None) {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(AsyncExpr::Call {
                        name: name.clone(),
                        args,
                    })
                } else {
                    Ok(AsyncExpr::Var(name.clone()))
                }
            }
            Some(Tok::LParen) => {
                let inner = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(inner)
            }
            other => Err(CoroLowerError::new(format!(
                "unexpected token in expression: `{other:?}`"
            ))),
        }
    }
}

// =============================================================================
// Coroutine CFG Construction & Liveness Analysis
// =============================================================================

#[derive(Debug, Clone)]
enum AwaitYieldExpr {
    ConstId(i64),
    Dynamic(AsyncExpr),
}

#[derive(Debug, Clone)]
enum CfgInst {
    Assign { var: String, expr: AsyncExpr },
    RegisterDefer(usize),
    Eval(AsyncExpr),
}

#[derive(Debug, Clone)]
enum CfgTerm {
    Jump(usize),
    Branch {
        cond: AsyncExpr,
        then_bb: usize,
        else_bb: usize,
    },
    Await {
        yield_expr: AwaitYieldExpr,
        resume_bb: usize,
    },
    Return(Option<AsyncExpr>),
}

#[derive(Debug, Clone)]
struct CfgBlock {
    entry_bind: Option<String>,
    insts: Vec<CfgInst>,
    term: Option<CfgTerm>,
}

struct CoroCfg {
    blocks: Vec<CfgBlock>,
    defers: Vec<Vec<AsyncStmt>>,
    await_points: Vec<CoroAwaitPoint>,
    all_vars: BTreeSet<String>,
}

struct CfgBuilder<'a> {
    blocks: Vec<CfgBlock>,
    defers: Vec<Vec<AsyncStmt>>,
    await_points: Vec<CoroAwaitPoint>,
    all_vars: BTreeSet<String>,
    loop_stack: Vec<(usize, usize)>, // (continue_bb, break_bb)
    cur_bb: usize,
    for_counter: usize,
    callees: &'a HashMap<String, CalleeKind>,
}

impl<'a> CfgBuilder<'a> {
    fn new(params: &[String], callees: &'a HashMap<String, CalleeKind>) -> Self {
        let mut all_vars = BTreeSet::new();
        for p in params {
            all_vars.insert(p.clone());
        }
        Self {
            blocks: vec![CfgBlock {
                entry_bind: None,
                insts: Vec::new(),
                term: None,
            }],
            defers: Vec::new(),
            await_points: Vec::new(),
            all_vars,
            loop_stack: Vec::new(),
            cur_bb: 0,
            for_counter: 0,
            callees,
        }
    }

    fn alloc_block(&mut self, entry_bind: Option<String>) -> usize {
        let id = self.blocks.len();
        self.blocks.push(CfgBlock {
            entry_bind,
            insts: Vec::new(),
            term: None,
        });
        id
    }

    fn is_terminated(&self) -> bool {
        self.blocks[self.cur_bb].term.is_some()
    }

    fn terminate(&mut self, term: CfgTerm) {
        if self.blocks[self.cur_bb].term.is_none() {
            self.blocks[self.cur_bb].term = Some(term);
        }
    }

    fn emit(&mut self, inst: CfgInst) {
        if !self.is_terminated() {
            self.blocks[self.cur_bb].insts.push(inst);
        }
    }

    fn lower_stmts(&mut self, stmts: &[AsyncStmt]) -> Result<(), CoroLowerError> {
        for stmt in stmts {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &AsyncStmt) -> Result<(), CoroLowerError> {
        match stmt {
            AsyncStmt::Let { name, init } | AsyncStmt::Var { name, init } => {
                self.all_vars.insert(name.clone());
                self.emit(CfgInst::Assign {
                    var: name.clone(),
                    expr: init.clone(),
                });
            }
            AsyncStmt::Assign { name, op, value } => {
                self.all_vars.insert(name.clone());
                let rhs = match op {
                    AssignOp::Set => value.clone(),
                    AssignOp::Add => AsyncExpr::Binary(
                        BinOp::Add,
                        Box::new(AsyncExpr::Var(name.clone())),
                        Box::new(value.clone()),
                    ),
                    AssignOp::Sub => AsyncExpr::Binary(
                        BinOp::Sub,
                        Box::new(AsyncExpr::Var(name.clone())),
                        Box::new(value.clone()),
                    ),
                    AssignOp::Mul => AsyncExpr::Binary(
                        BinOp::Mul,
                        Box::new(AsyncExpr::Var(name.clone())),
                        Box::new(value.clone()),
                    ),
                    AssignOp::Div => AsyncExpr::Binary(
                        BinOp::Div,
                        Box::new(AsyncExpr::Var(name.clone())),
                        Box::new(value.clone()),
                    ),
                };
                self.emit(CfgInst::Assign {
                    var: name.clone(),
                    expr: rhs,
                });
            }
            AsyncStmt::Await { target, expr } => {
                if let Some(var) = target {
                    self.all_vars.insert(var.clone());
                }
                let resume_bb = self.alloc_block(target.clone());
                let static_id = (self.await_points.len() + 1) as i64;
                let (callee, is_dynamic_id, yield_expr) = match expr {
                    AsyncExpr::Call { name, args } => match self.callees.get(name) {
                        Some(CalleeKind::Sync { .. }) => (
                            Some(name.clone()),
                            true,
                            AwaitYieldExpr::Dynamic(expr.clone()),
                        ),
                        Some(CalleeKind::Async { driver_name, .. }) => (
                            Some(name.clone()),
                            true,
                            AwaitYieldExpr::Dynamic(AsyncExpr::Call {
                                name: driver_name.clone(),
                                args: args.clone(),
                            }),
                        ),
                        None => (
                            Some(name.clone()),
                            false,
                            AwaitYieldExpr::ConstId(static_id),
                        ),
                    },
                    other => (None, true, AwaitYieldExpr::Dynamic(other.clone())),
                };
                self.await_points.push(CoroAwaitPoint {
                    id: static_id,
                    resume_state: resume_bb as i64,
                    callee,
                    is_dynamic_id,
                    bind_var: target.clone(),
                });
                self.terminate(CfgTerm::Await {
                    yield_expr,
                    resume_bb,
                });
                self.cur_bb = resume_bb;
            }
            AsyncStmt::Defer { body } => {
                if self.defers.len() >= 62 {
                    return Err(CoroLowerError::new(
                        "at most 62 `defer` blocks per coroutine are supported",
                    ));
                }
                validate_defer_body(body)?;
                let defer_id = self.defers.len();
                self.defers.push(body.clone());
                self.emit(CfgInst::RegisterDefer(defer_id));
            }
            AsyncStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let then_bb = self.alloc_block(None);
                let else_bb = self.alloc_block(None);
                let join_bb = self.alloc_block(None);
                self.terminate(CfgTerm::Branch {
                    cond: cond.clone(),
                    then_bb,
                    else_bb,
                });

                self.cur_bb = then_bb;
                self.lower_stmts(then_body)?;
                self.terminate(CfgTerm::Jump(join_bb));

                self.cur_bb = else_bb;
                self.lower_stmts(else_body)?;
                self.terminate(CfgTerm::Jump(join_bb));

                self.cur_bb = join_bb;
            }
            AsyncStmt::While { cond, body } => {
                let cond_bb = self.alloc_block(None);
                let body_bb = self.alloc_block(None);
                let exit_bb = self.alloc_block(None);
                self.terminate(CfgTerm::Jump(cond_bb));

                self.cur_bb = cond_bb;
                self.terminate(CfgTerm::Branch {
                    cond: cond.clone(),
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                self.loop_stack.push((cond_bb, exit_bb));
                self.cur_bb = body_bb;
                self.lower_stmts(body)?;
                self.terminate(CfgTerm::Jump(cond_bb));
                self.loop_stack.pop();

                self.cur_bb = exit_bb;
            }
            AsyncStmt::ForRange {
                var,
                start,
                end,
                body,
            } => {
                let end_var = format!("__for_end_{}", self.for_counter);
                self.for_counter += 1;
                self.all_vars.insert(var.clone());
                self.all_vars.insert(end_var.clone());
                self.emit(CfgInst::Assign {
                    var: var.clone(),
                    expr: start.clone(),
                });
                self.emit(CfgInst::Assign {
                    var: end_var.clone(),
                    expr: end.clone(),
                });

                let cond_bb = self.alloc_block(None);
                let body_bb = self.alloc_block(None);
                let step_bb = self.alloc_block(None);
                let exit_bb = self.alloc_block(None);
                self.terminate(CfgTerm::Jump(cond_bb));

                self.cur_bb = cond_bb;
                self.terminate(CfgTerm::Branch {
                    cond: AsyncExpr::Binary(
                        BinOp::Lt,
                        Box::new(AsyncExpr::Var(var.clone())),
                        Box::new(AsyncExpr::Var(end_var)),
                    ),
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                self.loop_stack.push((step_bb, exit_bb));
                self.cur_bb = body_bb;
                self.lower_stmts(body)?;
                self.terminate(CfgTerm::Jump(step_bb));
                self.loop_stack.pop();

                self.cur_bb = step_bb;
                self.emit(CfgInst::Assign {
                    var: var.clone(),
                    expr: AsyncExpr::Binary(
                        BinOp::Add,
                        Box::new(AsyncExpr::Var(var.clone())),
                        Box::new(AsyncExpr::Int(1)),
                    ),
                });
                self.terminate(CfgTerm::Jump(cond_bb));

                self.cur_bb = exit_bb;
            }
            AsyncStmt::Break => {
                let &(_, break_bb) = self
                    .loop_stack
                    .last()
                    .ok_or_else(|| CoroLowerError::new("`break` outside loop"))?;
                self.terminate(CfgTerm::Jump(break_bb));
            }
            AsyncStmt::Continue => {
                let &(cont_bb, _) = self
                    .loop_stack
                    .last()
                    .ok_or_else(|| CoroLowerError::new("`continue` outside loop"))?;
                self.terminate(CfgTerm::Jump(cont_bb));
            }
            AsyncStmt::Return(expr) => {
                self.terminate(CfgTerm::Return(expr.clone()));
            }
            AsyncStmt::ExprStmt(expr) => {
                self.emit(CfgInst::Eval(expr.clone()));
            }
        }
        Ok(())
    }
}

fn validate_defer_body(stmts: &[AsyncStmt]) -> Result<(), CoroLowerError> {
    for stmt in stmts {
        match stmt {
            AsyncStmt::Await { .. } => {
                return Err(CoroLowerError::new(
                    "`await` is not permitted inside a `defer` cleanup block",
                ));
            }
            AsyncStmt::Return(_) => {
                return Err(CoroLowerError::new(
                    "`ret` is not permitted inside a `defer` cleanup block",
                ));
            }
            AsyncStmt::Defer { .. } => {
                return Err(CoroLowerError::new(
                    "nested `defer` inside `defer` is not permitted",
                ));
            }
            AsyncStmt::If {
                then_body,
                else_body,
                ..
            } => {
                validate_defer_body(then_body)?;
                validate_defer_body(else_body)?;
            }
            AsyncStmt::While { body, .. } | AsyncStmt::ForRange { body, .. } => {
                validate_defer_body(body)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn build_cfg_with_callees(
    ast: &AsyncFnAst,
    callees: &HashMap<String, CalleeKind>,
) -> Result<CoroCfg, CoroLowerError> {
    let mut builder = CfgBuilder::new(&ast.params, callees);
    builder.lower_stmts(&ast.body)?;
    if !builder.is_terminated() {
        builder.terminate(CfgTerm::Return(None));
    }
    // Ensure every allocated block has a valid terminator (e.g. unreachable join blocks).
    for blk in &mut builder.blocks {
        if blk.term.is_none() {
            blk.term = Some(CfgTerm::Return(None));
        }
    }
    Ok(CoroCfg {
        blocks: builder.blocks,
        defers: builder.defers,
        await_points: builder.await_points,
        all_vars: builder.all_vars,
    })
}

fn collect_expr_vars(expr: &AsyncExpr, out: &mut BTreeSet<String>) {
    match expr {
        AsyncExpr::Int(_) | AsyncExpr::Bool(_) => {}
        AsyncExpr::Var(v) => {
            out.insert(v.clone());
        }
        AsyncExpr::Unary(_, inner) => collect_expr_vars(inner, out),
        AsyncExpr::Binary(_, lhs, rhs) => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        AsyncExpr::Call { args, .. } => {
            for a in args {
                collect_expr_vars(a, out);
            }
        }
    }
}

fn collect_stmt_vars(stmts: &[AsyncStmt], out: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            AsyncStmt::Let { name, init } | AsyncStmt::Var { name, init } => {
                out.insert(name.clone());
                collect_expr_vars(init, out);
            }
            AsyncStmt::Assign { name, value, .. } => {
                out.insert(name.clone());
                collect_expr_vars(value, out);
            }
            AsyncStmt::Await { target, expr } => {
                if let Some(t) = target {
                    out.insert(t.clone());
                }
                collect_expr_vars(expr, out);
            }
            AsyncStmt::Defer { body } => collect_stmt_vars(body, out),
            AsyncStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_expr_vars(cond, out);
                collect_stmt_vars(then_body, out);
                collect_stmt_vars(else_body, out);
            }
            AsyncStmt::While { cond, body } => {
                collect_expr_vars(cond, out);
                collect_stmt_vars(body, out);
            }
            AsyncStmt::ForRange {
                var,
                start,
                end,
                body,
            } => {
                out.insert(var.clone());
                collect_expr_vars(start, out);
                collect_expr_vars(end, out);
                collect_stmt_vars(body, out);
            }
            AsyncStmt::Return(Some(e)) | AsyncStmt::ExprStmt(e) => collect_expr_vars(e, out),
            AsyncStmt::Break | AsyncStmt::Continue | AsyncStmt::Return(None) => {}
        }
    }
}

fn compute_frame_layout(ast: &AsyncFnAst, cfg: &CoroCfg) -> CoroFrameLayout {
    let n = cfg.blocks.len();
    let mut blk_use: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut blk_def: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (idx, blk) in cfg.blocks.iter().enumerate() {
        let mut defined = BTreeSet::new();
        let mut used = BTreeSet::new();
        if let Some(ref bind) = blk.entry_bind {
            defined.insert(bind.clone());
        }
        for inst in &blk.insts {
            match inst {
                CfgInst::Assign { var, expr } => {
                    let mut ev = BTreeSet::new();
                    collect_expr_vars(expr, &mut ev);
                    for v in ev {
                        if !defined.contains(&v) {
                            used.insert(v);
                        }
                    }
                    defined.insert(var.clone());
                }
                CfgInst::RegisterDefer(_) => {}
                CfgInst::Eval(expr) => {
                    let mut ev = BTreeSet::new();
                    collect_expr_vars(expr, &mut ev);
                    for v in ev {
                        if !defined.contains(&v) {
                            used.insert(v);
                        }
                    }
                }
            }
        }
        if let Some(ref term) = blk.term {
            match term {
                CfgTerm::Jump(t) => succs[idx].push(*t),
                CfgTerm::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let mut ev = BTreeSet::new();
                    collect_expr_vars(cond, &mut ev);
                    for v in ev {
                        if !defined.contains(&v) {
                            used.insert(v);
                        }
                    }
                    succs[idx].push(*then_bb);
                    succs[idx].push(*else_bb);
                }
                CfgTerm::Await {
                    yield_expr,
                    resume_bb,
                } => {
                    if let AwaitYieldExpr::Dynamic(expr) = yield_expr {
                        let mut ev = BTreeSet::new();
                        collect_expr_vars(expr, &mut ev);
                        for v in ev {
                            if !defined.contains(&v) {
                                used.insert(v);
                            }
                        }
                    }
                    succs[idx].push(*resume_bb);
                }
                CfgTerm::Return(Some(expr)) => {
                    let mut ev = BTreeSet::new();
                    collect_expr_vars(expr, &mut ev);
                    for v in ev {
                        if !defined.contains(&v) {
                            used.insert(v);
                        }
                    }
                }
                CfgTerm::Return(None) => {}
            }
        }
        blk_use[idx] = used;
        blk_def[idx] = defined;
    }

    // Standard backward dataflow fixed-point for block liveness
    let mut live_in: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut live_out: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut new_out = BTreeSet::new();
            for &s in &succs[b] {
                for v in &live_in[s] {
                    new_out.insert(v.clone());
                }
            }
            let mut new_in = blk_use[b].clone();
            for v in &new_out {
                if !blk_def[b].contains(v) {
                    new_in.insert(v.clone());
                }
            }
            if new_out != live_out[b] || new_in != live_in[b] {
                live_out[b] = new_out;
                live_in[b] = new_in;
                changed = true;
            }
        }
    }

    // Variables referenced inside any `defer` block must also be spilled into the frame.
    let mut defer_vars = BTreeSet::new();
    for d in &cfg.defers {
        collect_stmt_vars(d, &mut defer_vars);
    }

    // Exact set of variables live across at least one `await` suspension point.
    let mut live_across_await_set = BTreeSet::new();
    for blk in &cfg.blocks {
        if let Some(CfgTerm::Await { resume_bb, .. }) = blk.term {
            for v in &live_in[resume_bb] {
                live_across_await_set.insert(v.clone());
            }
            // Any variable referenced by defer blocks is also live across suspension points
            // for cancellation cleanup.
            for v in &defer_vars {
                live_across_await_set.insert(v.clone());
            }
        }
    }

    // Any variable crossing any CFG block boundary or used by defer must be spilled to frame.
    let mut spilled_set = BTreeSet::new();
    for b in 0..n {
        for v in &live_in[b] {
            spilled_set.insert(v.clone());
        }
        for v in &live_out[b] {
            spilled_set.insert(v.clone());
        }
    }
    for v in &defer_vars {
        spilled_set.insert(v.clone());
    }

    let mut var_slots = BTreeMap::new();
    let mut param_slots = Vec::with_capacity(ast.params.len());
    let mut next_slot = FRAME_HEADER_SLOTS;

    for p in &ast.params {
        param_slots.push((p.clone(), next_slot));
        var_slots.insert(p.clone(), next_slot);
        next_slot += 1;
    }

    let param_set: HashSet<&str> = ast.params.iter().map(String::as_str).collect();
    let mut spilled_locals = Vec::new();
    for v in &spilled_set {
        if !param_set.contains(v.as_str()) {
            var_slots.insert(v.clone(), next_slot);
            spilled_locals.push(v.clone());
            next_slot += 1;
        }
    }

    let non_spilled_locals: Vec<String> = cfg
        .all_vars
        .iter()
        .filter(|v| !var_slots.contains_key(*v))
        .cloned()
        .collect();

    CoroFrameLayout {
        requires_pin: false,
        total_slots: next_slot,
        frame_bytes: next_slot * 8,
        param_slots,
        var_slots,
        live_across_await: live_across_await_set.into_iter().collect(),
        spilled_locals,
        non_spilled_locals,
    }
}

// =============================================================================
// Canonical `!N2` State-Machine Emitter
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValKind {
    I64,
    Bool,
}

#[derive(Debug, Clone)]
struct TypedReg {
    reg: u32,
    kind: ValKind,
}

struct N2Emitter<'a> {
    out: String,
    next_reg: u32,
    layout: &'a CoroFrameLayout,
    callees: &'a HashMap<String, CalleeKind>,
    indent: usize,
}

impl<'a> N2Emitter<'a> {
    fn new(layout: &'a CoroFrameLayout, callees: &'a HashMap<String, CalleeKind>) -> Self {
        Self {
            out: String::new(),
            next_reg: 5, // %0=frame, %1=resume_val, %2=out_status, %3=len(frame), %4=len(out_status)
            layout,
            callees,
            indent: 1,
        }
    }

    fn alloc_reg(&mut self) -> u32 {
        let r = self.next_reg;
        self.next_reg += 1;
        r
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn coerce_i64(&mut self, v: TypedReg) -> u32 {
        match v.kind {
            ValKind::I64 => v.reg,
            ValKind::Bool => {
                let r = self.alloc_reg();
                self.line(&format!("%{r}:i64 = sel %{} 1 0", v.reg));
                r
            }
        }
    }

    fn coerce_bool(&mut self, v: TypedReg) -> u32 {
        match v.kind {
            ValKind::Bool => v.reg,
            ValKind::I64 => {
                let r = self.alloc_reg();
                self.line(&format!("%{r}:bool = ne %{} 0", v.reg));
                r
            }
        }
    }

    fn read_var(
        &mut self,
        name: &str,
        local_env: &HashMap<String, u32>,
    ) -> Result<TypedReg, CoroLowerError> {
        if let Some(&slot) = self.layout.var_slots.get(name) {
            let r = self.alloc_reg();
            self.line(&format!("%{r}:i64 = ld %0 {slot}"));
            return Ok(TypedReg {
                reg: r,
                kind: ValKind::I64,
            });
        }
        if let Some(&reg) = local_env.get(name) {
            return Ok(TypedReg {
                reg,
                kind: ValKind::I64,
            });
        }
        Err(CoroLowerError::new(format!(
            "use of undeclared variable `{name}` in async fn"
        )))
    }

    fn write_var(&mut self, name: &str, reg: u32, local_env: &mut HashMap<String, u32>) {
        if let Some(&slot) = self.layout.var_slots.get(name) {
            self.line(&format!("st %0 {slot} %{reg}"));
        } else {
            local_env.insert(name.to_string(), reg);
        }
    }

    fn emit_expr(
        &mut self,
        expr: &AsyncExpr,
        local_env: &HashMap<String, u32>,
    ) -> Result<TypedReg, CoroLowerError> {
        match expr {
            AsyncExpr::Int(v) => {
                let r = self.alloc_reg();
                self.line(&format!("%{r}:i64 = const {v}"));
                Ok(TypedReg {
                    reg: r,
                    kind: ValKind::I64,
                })
            }
            AsyncExpr::Bool(b) => {
                let r = self.alloc_reg();
                self.line(&format!("%{r}:bool = const {b}"));
                Ok(TypedReg {
                    reg: r,
                    kind: ValKind::Bool,
                })
            }
            AsyncExpr::Var(name) => self.read_var(name, local_env),
            AsyncExpr::Unary(op, inner) => {
                let v = self.emit_expr(inner, local_env)?;
                match op {
                    UnOp::Neg => {
                        let vi = self.coerce_i64(v);
                        let r = self.alloc_reg();
                        self.line(&format!("%{r}:i64 = neg %{vi}"));
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::I64,
                        })
                    }
                    UnOp::Not => {
                        let vb = self.coerce_bool(v);
                        let r = self.alloc_reg();
                        self.line(&format!("%{r}:bool = sel %{vb} false true"));
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::Bool,
                        })
                    }
                }
            }
            AsyncExpr::Binary(op, lhs, rhs) => {
                let lv = self.emit_expr(lhs, local_env)?;
                let rv = self.emit_expr(rhs, local_env)?;
                match op {
                    BinOp::LogAnd => {
                        let lb = self.coerce_bool(lv);
                        let rb = self.coerce_bool(rv);
                        let r = self.alloc_reg();
                        self.line(&format!("%{r}:bool = sel %{lb} %{rb} false"));
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::Bool,
                        })
                    }
                    BinOp::LogOr => {
                        let lb = self.coerce_bool(lv);
                        let rb = self.coerce_bool(rv);
                        let r = self.alloc_reg();
                        self.line(&format!("%{r}:bool = sel %{lb} true %{rb}"));
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::Bool,
                        })
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let li = self.coerce_i64(lv);
                        let ri = self.coerce_i64(rv);
                        let cmp_op = match op {
                            BinOp::Eq => "eq",
                            BinOp::Ne => "ne",
                            BinOp::Lt => "lt",
                            BinOp::Le => "le",
                            BinOp::Gt => "gt",
                            BinOp::Ge => "ge",
                            _ => unreachable!(),
                        };
                        let r = self.alloc_reg();
                        self.line(&format!("%{r}:bool = {cmp_op} %{li} %{ri}"));
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::Bool,
                        })
                    }
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr => {
                        let li = self.coerce_i64(lv);
                        let ri = self.coerce_i64(rv);
                        let alu = match op {
                            BinOp::Add => "add",
                            BinOp::Sub => "sub",
                            BinOp::Mul => "mul",
                            BinOp::Div => "div",
                            BinOp::Rem => "rem",
                            BinOp::BitAnd => "and",
                            BinOp::BitOr => "or",
                            BinOp::BitXor => "xor",
                            BinOp::Shl => "shl",
                            BinOp::Shr => "shr",
                            _ => unreachable!(),
                        };
                        let r = self.alloc_reg();
                        self.line(&format!("%{r}:i64 = {alu} %{li} %{ri}"));
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::I64,
                        })
                    }
                }
            }
            AsyncExpr::Call { name, args } => self.emit_call(name, args, local_env, false),
        }
    }

    fn emit_call(
        &mut self,
        name: &str,
        args: &[AsyncExpr],
        local_env: &HashMap<String, u32>,
        void_ctx: bool,
    ) -> Result<TypedReg, CoroLowerError> {
        // Support `block_on(other_async(...))` even if written inside an `async fn`.
        if name == "block_on" && args.len() == 1 {
            if let AsyncExpr::Call {
                name: target,
                args: inner_args,
            } = &args[0]
            {
                if let Some(CalleeKind::Async {
                    driver_name,
                    param_count,
                }) = self.callees.get(target)
                {
                    if inner_args.len() != *param_count {
                        return Err(CoroLowerError::new(format!(
                            "`block_on({target}(...))` expects {param_count} argument(s), got {}",
                            inner_args.len()
                        )));
                    }
                    let mut arg_regs = Vec::with_capacity(inner_args.len());
                    for a in inner_args {
                        let v = self.emit_expr(a, local_env)?;
                        arg_regs.push(format!("%{}", self.coerce_i64(v)));
                    }
                    let r = self.alloc_reg();
                    if arg_regs.is_empty() {
                        self.line(&format!("%{r}:i64 = call {driver_name}"));
                    } else {
                        self.line(&format!(
                            "%{r}:i64 = call {driver_name} {}",
                            arg_regs.join(" ")
                        ));
                    }
                    return Ok(TypedReg {
                        reg: r,
                        kind: ValKind::I64,
                    });
                }
            }
        }

        // Check generated `__noesis_block_on_<async_fn>` drivers lowered from `await other_async(...)`.
        if let Some(param_count) = self.callees.values().find_map(|c| match c {
            CalleeKind::Async {
                driver_name,
                param_count,
            } if driver_name == name => Some(*param_count),
            _ => None,
        }) {
            if args.len() != param_count {
                return Err(CoroLowerError::new(format!(
                    "awaited async call `{name}` expects {param_count} argument(s), got {}",
                    args.len()
                )));
            }
            let mut arg_regs = Vec::with_capacity(args.len());
            for a in args {
                let v = self.emit_expr(a, local_env)?;
                arg_regs.push(format!("%{}", self.coerce_i64(v)));
            }
            let r = self.alloc_reg();
            if arg_regs.is_empty() {
                self.line(&format!("%{r}:i64 = call {name}"));
            } else {
                self.line(&format!("%{r}:i64 = call {name} {}", arg_regs.join(" ")));
            }
            return Ok(TypedReg {
                reg: r,
                kind: ValKind::I64,
            });
        }

        match self.callees.get(name) {
            Some(CalleeKind::Sync { params, ret_ty }) => {
                if args.len() != params.len() {
                    return Err(CoroLowerError::new(format!(
                        "call to `{name}` expects {} argument(s), got {}",
                        params.len(),
                        args.len()
                    )));
                }
                let mut arg_regs = Vec::with_capacity(args.len());
                for (a, pty) in args.iter().zip(params.iter()) {
                    let v = self.emit_expr(a, local_env)?;
                    let r_arg = match pty.as_str() {
                        "i64" => self.coerce_i64(v),
                        "bool" => self.coerce_bool(v),
                        other if is_coro_int_scalar(other) => {
                            let vi = self.coerce_i64(v);
                            let rc = self.alloc_reg();
                            self.line(&format!("%{rc}:{other} = cast {other} %{vi}"));
                            rc
                        }
                        other => {
                            return Err(CoroLowerError::new(format!(
                                "call to `{name}` passes unsupported parameter type `{other}` from `async fn`"
                            )));
                        }
                    };
                    arg_regs.push(format!("%{r_arg}"));
                }
                let arg_str = arg_regs.join(" ");
                match ret_ty.as_str() {
                    "void" => {
                        if arg_str.is_empty() {
                            self.line(&format!("call {name}"));
                        } else {
                            self.line(&format!("call {name} {arg_str}"));
                        }
                        if void_ctx {
                            Ok(TypedReg {
                                reg: 0,
                                kind: ValKind::I64,
                            })
                        } else {
                            let r = self.alloc_reg();
                            self.line(&format!("%{r}:i64 = const 0"));
                            Ok(TypedReg {
                                reg: r,
                                kind: ValKind::I64,
                            })
                        }
                    }
                    "i64" => {
                        let r = self.alloc_reg();
                        if arg_str.is_empty() {
                            self.line(&format!("%{r}:i64 = call {name}"));
                        } else {
                            self.line(&format!("%{r}:i64 = call {name} {arg_str}"));
                        }
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::I64,
                        })
                    }
                    "bool" => {
                        let r = self.alloc_reg();
                        if arg_str.is_empty() {
                            self.line(&format!("%{r}:bool = call {name}"));
                        } else {
                            self.line(&format!("%{r}:bool = call {name} {arg_str}"));
                        }
                        Ok(TypedReg {
                            reg: r,
                            kind: ValKind::Bool,
                        })
                    }
                    other if is_coro_int_scalar(other) => {
                        let r = self.alloc_reg();
                        if arg_str.is_empty() {
                            self.line(&format!("%{r}:{other} = call {name}"));
                        } else {
                            self.line(&format!("%{r}:{other} = call {name} {arg_str}"));
                        }
                        let r64 = self.alloc_reg();
                        self.line(&format!("%{r64}:i64 = cast i64 %{r}"));
                        Ok(TypedReg {
                            reg: r64,
                            kind: ValKind::I64,
                        })
                    }
                    other => Err(CoroLowerError::new(format!(
                        "call to `{name}` returns unsupported type `{other}` inside `async fn`"
                    ))),
                }
            }
            Some(CalleeKind::Async { .. }) => Err(CoroLowerError::new(format!(
                "cannot call async fn `{name}` directly without `await` or `block_on`"
            ))),
            None => Err(CoroLowerError::new(format!(
                "direct non-awaited call `{name}(...)` is not supported inside coroutine expression"
            ))),
        }
    }

    fn emit_defer_stmts(
        &mut self,
        stmts: &[AsyncStmt],
        local_env: &mut HashMap<String, u32>,
    ) -> Result<(), CoroLowerError> {
        for stmt in stmts {
            match stmt {
                AsyncStmt::Let { name, init } | AsyncStmt::Var { name, init } => {
                    let v = self.emit_expr(init, local_env)?;
                    let vi = self.coerce_i64(v);
                    self.write_var(name, vi, local_env);
                }
                AsyncStmt::Assign { name, op, value } => {
                    let rhs_expr = match op {
                        AssignOp::Set => value.clone(),
                        AssignOp::Add => AsyncExpr::Binary(
                            BinOp::Add,
                            Box::new(AsyncExpr::Var(name.clone())),
                            Box::new(value.clone()),
                        ),
                        AssignOp::Sub => AsyncExpr::Binary(
                            BinOp::Sub,
                            Box::new(AsyncExpr::Var(name.clone())),
                            Box::new(value.clone()),
                        ),
                        AssignOp::Mul => AsyncExpr::Binary(
                            BinOp::Mul,
                            Box::new(AsyncExpr::Var(name.clone())),
                            Box::new(value.clone()),
                        ),
                        AssignOp::Div => AsyncExpr::Binary(
                            BinOp::Div,
                            Box::new(AsyncExpr::Var(name.clone())),
                            Box::new(value.clone()),
                        ),
                    };
                    let v = self.emit_expr(&rhs_expr, local_env)?;
                    let vi = self.coerce_i64(v);
                    self.write_var(name, vi, local_env);
                }
                AsyncStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let cv = self.emit_expr(cond, local_env)?;
                    let cb = self.coerce_bool(cv);
                    self.line(&format!("if_cond %{cb}"));
                    self.indent += 1;
                    self.emit_defer_stmts(then_body, local_env)?;
                    self.indent -= 1;
                    if !else_body.is_empty() {
                        self.line("else_br");
                        self.indent += 1;
                        self.emit_defer_stmts(else_body, local_env)?;
                        self.indent -= 1;
                    }
                    self.line("end");
                }
                AsyncStmt::ExprStmt(AsyncExpr::Call { name, args }) => {
                    let _ = self.emit_call(name, args, local_env, true)?;
                }
                AsyncStmt::ExprStmt(expr) => {
                    let _ = self.emit_expr(expr, local_env)?;
                }
                _ => {
                    return Err(CoroLowerError::new(
                        "unsupported control flow statement inside `defer` block",
                    ));
                }
            }
        }
        Ok(())
    }
}

fn is_coro_int_scalar(ty: &str) -> bool {
    matches!(
        ty,
        "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "i64" | "u64" | "usize"
    )
}

fn emit_n2_with_callees(
    ast: &AsyncFnAst,
    cfg: &CoroCfg,
    layout: &CoroFrameLayout,
    callees: &HashMap<String, CalleeKind>,
    include_header: bool,
) -> Result<String, CoroLowerError> {
    let mut e = N2Emitter::new(layout, callees);
    let unwind_state = cfg.blocks.len() as i64;

    if include_header {
        e.out.push_str("!N2\n");
    }
    e.out.push_str(&format!(
        "fn poll_{} %0:mut<i64> %1:i64 %2:mut<i64> -> i64\n",
        ast.name
    ));
    e.line("%3:usize = len %0");
    e.line("%4:usize = len %2");
    e.line(&format!("guard <= {} %3", layout.total_slots));
    e.line("guard <= 2 %4");

    // Load __state and __cancelled from Zero-Pin frame header.
    let r_state = e.alloc_reg();
    let r_canc = e.alloc_reg();
    e.line(&format!("%{r_state}:i64 = ld %0 {FRAME_SLOT_STATE}"));
    e.line(&format!("%{r_canc}:i64 = ld %0 {FRAME_SLOT_CANCELLED}"));

    // Terminal state fast-path: __state < 0 (-1 completed, -2 cancelled).
    let r_is_term = e.alloc_reg();
    e.line(&format!("%{r_is_term}:bool = lt %{r_state} 0"));
    e.line(&format!("if_cond %{r_is_term}"));
    e.indent += 1;
    let r_is_c_term = e.alloc_reg();
    e.line(&format!("%{r_is_c_term}:bool = eq %{r_state} -2"));
    e.line(&format!("if_cond %{r_is_c_term}"));
    e.indent += 1;
    e.line(&format!("st %2 0 {POLL_STATUS_CANCELLED}"));
    e.line("st %2 1 0");
    e.line("ret 0");
    e.indent -= 1;
    e.line("else_br");
    e.indent += 1;
    e.line(&format!("st %2 0 {POLL_STATUS_READY}"));
    e.line("st %2 1 0");
    let r_prev_ret = e.alloc_reg();
    e.line(&format!("%{r_prev_ret}:i64 = ld %0 {FRAME_SLOT_RET_VAL}"));
    e.line(&format!("ret %{r_prev_ret}"));
    e.indent -= 1;
    e.line("end");
    e.indent -= 1;
    e.line("end");

    // Route cancelled coroutines straight into UNWIND_STATE to run active defers in LIFO order.
    let r_want_cancel = e.alloc_reg();
    let r_init_cur = e.alloc_reg();
    e.line(&format!("%{r_want_cancel}:bool = ne %{r_canc} 0"));
    e.line(&format!(
        "%{r_init_cur}:i64 = sel %{r_want_cancel} {unwind_state} %{r_state}"
    ));

    let r_step = e.alloc_reg();
    let r_cur = e.alloc_reg();
    e.line(&format!("var %{r_step}:usize = 0"));
    e.line(&format!("var %{r_cur}:i64 = %{r_init_cur}"));
    e.line(&format!("while_lt %{r_step} 1000000"));
    e.indent += 1;
    let r_next_step = e.alloc_reg();
    e.line(&format!("%{r_next_step}:usize = add %{r_step} 1"));
    e.line(&format!("set %{r_step} = %{r_next_step}"));

    // Emit chained state dispatch over all CFG blocks + UNWIND_STATE.
    let mut open_ifs = 0usize;
    for (bb_id, blk) in cfg.blocks.iter().enumerate() {
        let r_cmp = e.alloc_reg();
        e.line(&format!("%{r_cmp}:bool = eq %{r_cur} {bb_id}"));
        e.line(&format!("if_cond %{r_cmp}"));
        e.indent += 1;

        let mut local_env = HashMap::new();
        if let Some(ref bind_var) = blk.entry_bind {
            e.write_var(bind_var, 1, &mut local_env);
        }

        for inst in &blk.insts {
            match inst {
                CfgInst::Assign { var, expr } => {
                    let v = e.emit_expr(expr, &local_env)?;
                    let vi = e.coerce_i64(v);
                    e.write_var(var, vi, &mut local_env);
                }
                CfgInst::RegisterDefer(defer_id) => {
                    let bit = 1i64 << (*defer_id as u32);
                    let r_m = e.alloc_reg();
                    let r_m2 = e.alloc_reg();
                    e.line(&format!("%{r_m}:i64 = ld %0 {FRAME_SLOT_DEFER_MASK}"));
                    e.line(&format!("%{r_m2}:i64 = or %{r_m} {bit}"));
                    e.line(&format!("st %0 {FRAME_SLOT_DEFER_MASK} %{r_m2}"));
                }
                CfgInst::Eval(AsyncExpr::Call { name, args }) => {
                    let _ = e.emit_call(name, args, &local_env, true)?;
                }
                CfgInst::Eval(expr) => {
                    let _ = e.emit_expr(expr, &local_env)?;
                }
            }
        }

        match blk.term.as_ref().expect("block must have terminator") {
            CfgTerm::Jump(target) => {
                e.line(&format!("set %{r_cur} = {target}"));
            }
            CfgTerm::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let cv = e.emit_expr(cond, &local_env)?;
                let cb = e.coerce_bool(cv);
                let r_tgt = e.alloc_reg();
                e.line(&format!("%{r_tgt}:i64 = sel %{cb} {then_bb} {else_bb}"));
                e.line(&format!("set %{r_cur} = %{r_tgt}"));
            }
            CfgTerm::Await {
                yield_expr,
                resume_bb,
            } => {
                let await_id_reg = match yield_expr {
                    AwaitYieldExpr::ConstId(id) => {
                        let r = e.alloc_reg();
                        e.line(&format!("%{r}:i64 = const {id}"));
                        r
                    }
                    AwaitYieldExpr::Dynamic(expr) => {
                        let v = e.emit_expr(expr, &local_env)?;
                        e.coerce_i64(v)
                    }
                };
                e.line(&format!("st %0 {FRAME_SLOT_STATE} {resume_bb}"));
                e.line(&format!("st %2 0 {POLL_STATUS_PENDING}"));
                e.line(&format!("st %2 1 %{await_id_reg}"));
                e.line("ret 0");
            }
            CfgTerm::Return(opt_expr) => {
                if let Some(expr) = opt_expr {
                    let v = e.emit_expr(expr, &local_env)?;
                    let vi = e.coerce_i64(v);
                    e.line(&format!("st %0 {FRAME_SLOT_RET_VAL} %{vi}"));
                } else {
                    e.line(&format!("st %0 {FRAME_SLOT_RET_VAL} 0"));
                }
                e.line(&format!("set %{r_cur} = {unwind_state}"));
            }
        }

        e.indent -= 1;
        e.line("else_br");
        e.indent += 1;
        open_ifs += 1;
    }

    // Final `else_br`: UNWIND_STATE (runs active `defer` blocks in LIFO order, then completes or cancels).
    for defer_id in (0..cfg.defers.len()).rev() {
        let bit = 1i64 << (defer_id as u32);
        let clear_mask = !bit;
        let r_mask = e.alloc_reg();
        let r_and = e.alloc_reg();
        let r_active = e.alloc_reg();
        e.line(&format!("%{r_mask}:i64 = ld %0 {FRAME_SLOT_DEFER_MASK}"));
        e.line(&format!("%{r_and}:i64 = and %{r_mask} {bit}"));
        e.line(&format!("%{r_active}:bool = ne %{r_and} 0"));
        e.line(&format!("if_cond %{r_active}"));
        e.indent += 1;

        let mut defer_env = HashMap::new();
        e.emit_defer_stmts(&cfg.defers[defer_id], &mut defer_env)?;

        // Clear executed defer bit and increment __defer_ran counter
        let r_m2 = e.alloc_reg();
        let r_m3 = e.alloc_reg();
        e.line(&format!("%{r_m2}:i64 = ld %0 {FRAME_SLOT_DEFER_MASK}"));
        e.line(&format!("%{r_m3}:i64 = and %{r_m2} {clear_mask}"));
        e.line(&format!("st %0 {FRAME_SLOT_DEFER_MASK} %{r_m3}"));

        let r_dr = e.alloc_reg();
        let r_dr2 = e.alloc_reg();
        e.line(&format!("%{r_dr}:i64 = ld %0 {FRAME_SLOT_DEFER_RAN}"));
        e.line(&format!("%{r_dr2}:i64 = add %{r_dr} 1"));
        e.line(&format!("st %0 {FRAME_SLOT_DEFER_RAN} %{r_dr2}"));

        e.indent -= 1;
        e.line("end");
    }

    let r_c2 = e.alloc_reg();
    let r_is_c2 = e.alloc_reg();
    e.line(&format!("%{r_c2}:i64 = ld %0 {FRAME_SLOT_CANCELLED}"));
    e.line(&format!("%{r_is_c2}:bool = ne %{r_c2} 0"));
    e.line(&format!("if_cond %{r_is_c2}"));
    e.indent += 1;
    e.line(&format!("st %0 {FRAME_SLOT_STATE} -2"));
    e.line(&format!("st %2 0 {POLL_STATUS_CANCELLED}"));
    e.line("st %2 1 0");
    e.line("ret 0");
    e.indent -= 1;
    e.line("else_br");
    e.indent += 1;
    e.line(&format!("st %0 {FRAME_SLOT_STATE} -1"));
    e.line(&format!("st %2 0 {POLL_STATUS_READY}"));
    e.line("st %2 1 0");
    let r_final = e.alloc_reg();
    e.line(&format!("%{r_final}:i64 = ld %0 {FRAME_SLOT_RET_VAL}"));
    e.line(&format!("ret %{r_final}"));
    e.indent -= 1;
    e.line("end");

    // Close all chained `if_cond ... else_br` blocks.
    for _ in 0..open_ifs {
        e.indent -= 1;
        e.line("end");
    }

    // Close `while_lt` loop.
    e.indent -= 1;
    e.line("end");

    // Fallback if step budget ever exhausted.
    e.line(&format!("st %0 {FRAME_SLOT_STATE} -2"));
    e.line(&format!("st %2 0 {POLL_STATUS_CANCELLED}"));
    e.line("st %2 1 -1");
    e.line("ret 0");
    e.out.push_str("end\n");

    Ok(e.out)
}
