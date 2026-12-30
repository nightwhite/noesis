//! Structured Machine-Readable JSON Counterexample Diagnostics for Coding Agents.
//!
//! Zero external crate dependencies: implements a strict RFC 8259 JSON string escaper
//! and single-line JSON serializer designed for 1-turn automated LLM self-healing.
//!
//! Diagnostic code taxonomy:
//! - `E0001`: Source I/O failure
//! - `E1001`: Syntax / parse error (`!N2` or `!N1`)
//! - `E2001`: Type mismatch, arity mismatch, or invalid signature
//! - `E2002`: Undefined register, slice, function, or reflex cell
//! - `E3001`: Unproven static memory bounds (includes concrete `min`/`guard <=`/`for_range` fix template)
//! - `E3002`: Linear mutable slice alias violation
//! - `E3003`: SSA single-assignment or immutability violation
//! - `E3004`: Attempted mutation of a read-only `ro<T>` slice
//! - `E3005`: Function `requires` / `ensures` contract violation
//! - `E3006`: Linear `own<T>` ownership violation (leak, double-free, use-after-move, dangling borrow)

use std::fmt::Write as _;

use crate::is_sys_dialect;
use crate::parser::{parse_noe, ParseError};
use crate::sys::parser::{parse_sys_noe, SysParseError};
use crate::sys::prover::{verify_sys_module, ProofCertificate, ProofError};

/// Single structured compiler diagnostic with actionable agent hint and fix template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub severity: &'static str,
    pub phase: &'static str,
    pub func: Option<String>,
    pub line: Option<usize>,
    pub message: String,
    pub hint: String,
    pub fix_template: Option<String>,
}

/// Top-level verification report returned by `noesis check --diag json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckReport {
    pub ok: bool,
    pub dialect: &'static str,
    pub path: String,
    pub functions_verified: usize,
    pub eliminated_bounds_checks: usize,
    pub diagnostics: Vec<Diagnostic>,
}

/// Escapes a UTF-8 string slice according to RFC 8259 JSON string rules (without outer quotes).
pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escaped(&mut out, s);
    out
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    push_json_escaped(out, s);
    out.push('"');
}

fn push_opt_string(out: &mut String, opt: Option<&str>) {
    match opt {
        Some(s) => push_json_string(out, s),
        None => out.push_str("null"),
    }
}

fn extract_slice_reg(msg: &str) -> Option<&str> {
    if let Some(after) = msg.split("len(").nth(1) {
        if let Some(reg) = after.split(')').next() {
            if reg.starts_with('%') && reg.len() > 1 {
                return Some(reg);
            }
        }
    }
    for tok in msg.split(|c: char| !c.is_ascii_alphanumeric() && c != '%') {
        if let Some(rest) = tok.strip_prefix('%') {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                return Some(tok);
            }
        }
    }
    None
}

impl Diagnostic {
    /// Converts a `!N2` [`SysParseError`] into a structured `E1001` parse diagnostic.
    pub fn from_sys_parse_error(err: &SysParseError) -> Self {
        let msg = err.message.as_str();
        let (hint, fix_template) = if msg.contains("!N2") && msg.contains("header") {
            (
                "Place `!N2` on the first active line of a Noesis systems module.".to_string(),
                Some("!N2\nfn kernel %0:ro<f32> -> f32\n  ret 0.0\nend".to_string()),
            )
        } else if msg.contains("must declare explicit type") || msg.contains("must have form") {
            (
                "Every SSA binding and parameter must specify an explicit type (`%<id>:<type>`)."
                    .to_string(),
                Some("%r:f32 = add %a %b".to_string()),
            )
        } else if msg.contains("reduce_") && msg.contains("side-effect-free") {
            (
                "Remove `st`, `ret`, and `guard` from inside `reduce_*`; use `for_range` or `par_for` for side-effecting loops.".to_string(),
                Some("par_for %i 0 %n\n  st %out %i %val\nend".to_string()),
            )
        } else if msg.contains("yield") || msg.contains("reduce_") {
            (
                "Close every `reduce_{add,max,min,xor}` block with `yield <operand>` (not `end`)."
                    .to_string(),
                Some(
                    "%acc:f32 = reduce_add 0.0 %n %i\n  %v:f32 = ld %0 %i\n  yield %v".to_string(),
                ),
            )
        } else if msg.contains("alignment") {
            (
                "Alignment specifiers must be `align(16)`, `align(32)`, or `align(64)`."
                    .to_string(),
                Some("own_alloc align(64) %buf:own<f32> %n".to_string()),
            )
        } else if msg.contains("SIMD")
            || msg.contains("vec<")
            || msg.contains("v_splat")
            || msg.contains("v_shuffle")
            || msg.contains("v_extract")
        {
            (
                "Portable SIMD uses `vec<T, L>` (`T` in `f32|f64|i8..i64|u8..u64`, `L` in `2|4|8|16|32|64`)."
                    .to_string(),
                Some("%v:vec<f32, 8> = v_splat f32 8 0.0".to_string()),
            )
        } else if msg.contains("guard") {
            (
                "Guard statements use `guard <= <lhs_operand> <rhs_operand>` with `usize` operands."
                    .to_string(),
                Some("guard <= %n %len".to_string()),
            )
        } else if msg.contains("unclosed") || msg.contains("unexpected EOF") {
            (
                "Close every `fn`, `for_range`, `par_for`, `while_lt`, and `if_cond` block with `end`."
                    .to_string(),
                Some("end".to_string()),
            )
        } else if msg.contains("unknown `!N2` opcode") || msg.contains("unrecognized statement") {
            (
                "Use only canonical `!N2` opcodes (run `noesis mask --format prompt` or `--format gbnf` for the full grammar)."
                    .to_string(),
                None,
            )
        } else {
            (
                "Fix `!N2` syntax on the reported line (1 instruction/line, zero brackets; run `noesis mask --format gbnf`)."
                    .to_string(),
                None,
            )
        };

        Self {
            code: "E1001",
            severity: "error",
            phase: "parse",
            func: None,
            line: Some(err.line),
            message: err.message.clone(),
            hint,
            fix_template,
        }
    }

    /// Converts a `!N1` [`ParseError`] into a structured `E1001` parse diagnostic.
    pub fn from_n1_parse_error(err: &ParseError) -> Self {
        Self {
            code: "E1001",
            severity: "error",
            phase: "parse",
            func: None,
            line: None,
            message: err.0.clone(),
            hint: "Verify `!N1` prefix-Polish syntax (`!N1 <arity>`, optional `~cell`, `= <expr>`, final `@ <expr>`), or use `!N2` for native systems modules.".to_string(),
            fix_template: Some("!N1 2\n= + r0 r1\n@ r2".to_string()),
        }
    }

    /// Converts a `!N2` [`ProofError`] into a structured diagnostic (`E2001`..`E3004`)
    /// with an actionable hint and concrete counterexample fix template.
    pub fn from_proof_error(err: &ProofError) -> Self {
        let msg = err.message.as_str();

        // E3001: Unproven static memory bounds
        if msg.contains("UNPROVEN BOUNDS") {
            let (hint, fix_template) = if msg.contains("q8_ld") {
                (
                    "Prover could not statically establish `row < rows` and `col < cols` for `q8_ld`. Clamp indices with `min`, add `guard <=`, or loop via `for_range`."
                        .to_string(),
                    Some(
                        "%r_lim:usize = min %n <rows>\n// or: guard <= %n <rows>\nfor_range %r 0 %r_lim\n  %w:f32 = q8_ld ~0 %r %c\nend"
                            .to_string(),
                    ),
                )
            } else if msg.contains("v_load") || msg.contains("v_store") {
                let slice = extract_slice_reg(msg).unwrap_or("%0");
                (
                    format!(
                        "Prover could not statically discharge `index + L <= len({slice})` for SIMD `v_load`/`v_store`. Loop over `div len L` with `idx = mul %k L`, or guard `idx + L <= len({slice})`."
                    ),
                    Some(format!(
                        "%len:usize = len {slice}\n%nv:usize = div %len 8\nfor_range %k 0 %nv\n  %idx:usize = mul %k 8\n  %v:vec<f32, 8> = v_load {slice} %idx\nend"
                    )),
                )
            } else {
                let slice = extract_slice_reg(msg).unwrap_or("%0");
                (
                    format!(
                        "Prover could not statically discharge `index < len({slice})`. Clamp loop bounds with `min`, add an entry `guard <=`, or iterate with `for_range`/`while_lt`."
                    ),
                    Some(format!(
                        "%len:usize = len {slice}\n%n:usize = min %bound %len\n// or: guard <= %bound %len\nfor_range %i 0 %n\n  // index %i is statically proven < len({slice})\nend"
                    )),
                )
            };

            return Self {
                code: "E3001",
                severity: "error",
                phase: "prover",
                func: Some(err.func.clone()),
                line: None,
                message: err.message.clone(),
                hint,
                fix_template,
            };
        }

        // E3002: Linear mutable slice aliasing violation
        if msg.contains("LINEAR ALIAS VIOLATION") {
            return Self {
                code: "E3002",
                severity: "error",
                phase: "prover",
                func: Some(err.func.clone()),
                line: None,
                message: err.message.clone(),
                hint: "Noesis enforces linear exclusive mutability (C `restrict` / Rust `&mut`): a `mut<T>` slice cannot alias another `mut<T>` or `ro<T>` argument in the same `call`.".to_string(),
                fix_template: Some(
                    "// Pass distinct slice registers, or refactor callee to take one `mut<T>` parameter:\nfn callee %0:mut<T> -> ...\n%res:T = call callee %0"
                        .to_string(),
                ),
            };
        }

        // E3003: SSA single-assignment / immutability violation
        if msg.contains("SSA single-assignment violation")
            || msg.contains("SSA violation")
            || msg.contains("duplicate parameter register")
            || msg.contains("already defined before `var`")
            || msg.contains("was not declared as mutable `var`")
        {
            let (hint, fix_template) = if msg.contains("was not declared as mutable `var`") {
                (
                    "Only stack slots declared with `var %r:T = <init>` can be updated via `set`. Declare with `var` or bind a fresh immutable SSA register.".to_string(),
                    Some("var %r:usize = 0\nset %r = %next".to_string()),
                )
            } else {
                (
                    "Every SSA register `%id` must be defined at most once per function. Allocate a fresh unused register ID, or use `var`/`set` for mutable loop state.".to_string(),
                    Some("%next:T = <op ...>  // pick an unused register id".to_string()),
                )
            };

            return Self {
                code: "E3003",
                severity: "error",
                phase: "prover",
                func: Some(err.func.clone()),
                line: None,
                message: err.message.clone(),
                hint,
                fix_template,
            };
        }

        // E3004: Read-only slice mutation violation
        if msg.contains("cannot mutate read-only slice") {
            let slice = extract_slice_reg(msg).unwrap_or("%0");
            return Self {
                code: "E3004",
                severity: "error",
                phase: "prover",
                func: Some(err.func.clone()),
                line: None,
                message: err.message.clone(),
                hint: format!(
                    "Slice `{slice}` is `ro<T>` (immutable). Stores (`st` / `v_store`) require an exclusive `mut<T>` capability."
                ),
                fix_template: Some(format!(
                    "// Change parameter `{slice}:ro<T>` to `{slice}:mut<T>` (or write to a separate `mut<T>` output slice)"
                )),
            };
        }

        // E3005: Cross-function `requires` / `ensures` contract violation
        if msg.contains("CONTRACT VIOLATION") {
            let (hint, fix_template) = if msg.contains("(requires)") {
                (
                    "Caller failed to prove a callee `requires` precondition. Establish the bound with `guard <=`, `guard_pow2`, `min`, or propagate it via the caller's own `requires` header.".to_string(),
                    Some(
                        "%len:usize = len %0\nguard <= %idx %len\n// or add `requires < %idx len(%0)` to caller header"
                            .to_string(),
                    ),
                )
            } else {
                (
                    "Callee could not prove an `ensures` postcondition at `ret` (or implicit early-exit guard). Clamp the returned value or strengthen `requires` preconditions.".to_string(),
                    Some(
                        "%len:usize = len %0\n%last:usize = sub %len 1\n%clamped:usize = min %idx %last\nret %clamped"
                            .to_string(),
                    ),
                )
            };
            return Self {
                code: "E3005",
                severity: "error",
                phase: "prover",
                func: Some(err.func.clone()),
                line: None,
                message: err.message.clone(),
                hint,
                fix_template,
            };
        }

        // E3006: Linear `own<T>` ownership violation (leak, double-free, use-after-move, branch divergence, dangling borrow)
        if msg.contains("OWNERSHIP VIOLATION") {
            let (hint, fix_template) = if msg.contains("memory leak") {
                (
                    "Every `own<T>` buffer must be consumed exact-once via `own_free`, `own_move`, `call`, or `ret` on every exit path (and place `guard` checks before `own_alloc`).".to_string(),
                    Some("own_free %owner\nret".to_string()),
                )
            } else if msg.contains("branch-divergent") {
                (
                    "Both branches of `if_cond`/`else_br` must leave outer `own<T>` buffers in the same ownership state (consume in both branches or after `end`).".to_string(),
                    Some("if_cond %c\n  ...\nend\nown_free %owner".to_string()),
                )
            } else if msg.contains("double-free") || msg.contains("use-after-") {
                (
                    "An `own<T>` buffer is linear (move-only): after `own_move`, `own_free`, `call`, or `ret`, the old register is consumed and cannot be used or freed again.".to_string(),
                    Some("own_move %dst:own<T> %src\nown_free %dst".to_string()),
                )
            } else {
                (
                    "Finish all uses of `own_ro`/`own_mut` borrowed slices before moving or freeing their owning `own<T>` buffer.".to_string(),
                    Some("own_ro %s:ro<T> %own\n%v:T = ld %s 0\nown_free %own".to_string()),
                )
            };
            return Self {
                code: "E3006",
                severity: "error",
                phase: "prover",
                func: Some(err.func.clone()),
                line: None,
                message: err.message.clone(),
                hint,
                fix_template,
            };
        }

        // E2002: Undefined register, slice, function, or reflex cell
        if msg.contains("undefined SSA register")
            || msg.contains("undefined slice")
            || msg.contains("undefined register")
            || msg.contains("undefined function")
            || msg.contains("undefined reflex cell")
        {
            let (hint, fix_template) = if msg.contains("undefined function") {
                (
                    "Declare the callee `fn <name> ...` in this module before calling it."
                        .to_string(),
                    Some("fn callee %0:f32 -> f32\n  ret %0\nend".to_string()),
                )
            } else if msg.contains("undefined reflex cell") {
                (
                    "Declare the `@Q8` reflex cell `~<id>:<R>x<C>:<scale>:<bias>|<base85>` at top-level after `!N2`.".to_string(),
                    Some("~0:1x4:0.1:0.0|<base85_payload>".to_string()),
                )
            } else {
                (
                    "Define every register before use (as a `fn` parameter, `%r:T = ...`, `var %r:T = ...`, or loop induction register).".to_string(),
                    Some("%r:usize = const 0  // bind before use".to_string()),
                )
            };

            return Self {
                code: "E2002",
                severity: "error",
                phase: "typecheck",
                func: Some(err.func.clone()),
                line: None,
                message: err.message.clone(),
                hint,
                fix_template,
            };
        }

        // E2001: Type mismatch, return mismatch, arity mismatch, or signature violation
        let (hint, fix_template) = if msg.contains("returning slice type") {
            (
                "Functions cannot return slice handles (`ro<T>`/`mut<T>`). Mutate a caller-supplied `mut<T>` parameter and return `void` or a scalar.".to_string(),
                Some("fn kernel %0:ro<f32> %1:mut<f32> -> void".to_string()),
            )
        } else if msg.contains("must end with `ret")
            || msg.contains("cannot return a value")
            || msg.contains("expected return operand")
        {
            (
                "Match `ret` with the function's declared return type (`ret` for `void`, `ret <operand>` for scalars).".to_string(),
                Some("ret %result".to_string()),
            )
        } else if msg.contains("not a slice") || msg.contains("not a `mut<T>` slice") {
            (
                "Slice operations (`len`, `ld`, `st`, `prefetch`) require a slice register (`ro<T>` or `mut<T>`; `st` requires `mut<T>`).".to_string(),
                Some("fn kernel %0:mut<f32> -> void".to_string()),
            )
        } else if msg.contains("expects") && msg.contains("args") {
            (
                "Pass the exact number and types of arguments declared in the callee's `fn` signature."
                    .to_string(),
                None,
            )
        } else if msg.contains("duplicate function definition") {
            (
                "Rename one of the duplicate `fn` declarations so each function name in the module is unique.".to_string(),
                None,
            )
        } else {
            (
                "Noesis `!N2` has zero implicit coercions: operands and targets must match exact scalar/slice types. Insert an explicit `cast <T> <op>` or match literal syntax (`0` vs `0.0`).".to_string(),
                Some("%converted:f32 = cast f32 %val".to_string()),
            )
        };

        Self {
            code: "E2001",
            severity: "error",
            phase: "typecheck",
            func: Some(err.func.clone()),
            line: None,
            message: err.message.clone(),
            hint,
            fix_template,
        }
    }

    /// Creates a structured `E0001` I/O diagnostic when the target `.noe` file cannot be read.
    pub fn from_io_error(path: &str, err: &std::io::Error) -> Self {
        Self {
            code: "E0001",
            severity: "error",
            phase: "io",
            func: None,
            line: None,
            message: format!("failed to read `{path}`: {err}"),
            hint: "Verify the file path exists and contains valid UTF-8 Noesis source.".to_string(),
            fix_template: None,
        }
    }

    /// Serializes this diagnostic as a compact single-line RFC 8259 JSON object.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        out.push_str("{\"code\":");
        push_json_string(out, self.code);
        out.push_str(",\"severity\":");
        push_json_string(out, self.severity);
        out.push_str(",\"phase\":");
        push_json_string(out, self.phase);
        out.push_str(",\"func\":");
        push_opt_string(out, self.func.as_deref());
        out.push_str(",\"line\":");
        match self.line {
            Some(l) => {
                let _ = write!(out, "{l}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"message\":");
        push_json_string(out, &self.message);
        out.push_str(",\"hint\":");
        push_json_string(out, &self.hint);
        out.push_str(",\"fix_template\":");
        push_opt_string(out, self.fix_template.as_deref());
        out.push('}');
    }
}

impl CheckReport {
    /// Builds a passing report for a verified `!N2` systems module.
    pub fn ok_n2(path: impl Into<String>, cert: &ProofCertificate) -> Self {
        Self {
            ok: true,
            dialect: "!N2",
            path: path.into(),
            functions_verified: cert.functions.len(),
            eliminated_bounds_checks: cert.total_eliminated_bounds_checks(),
            diagnostics: Vec::new(),
        }
    }

    /// Builds a passing report for a verified `!N1` reflex capsule.
    pub fn ok_n1(path: impl Into<String>) -> Self {
        Self {
            ok: true,
            dialect: "!N1",
            path: path.into(),
            functions_verified: 0,
            eliminated_bounds_checks: 0,
            diagnostics: Vec::new(),
        }
    }

    /// Builds a failing report carrying a single structured diagnostic.
    pub fn err(dialect: &'static str, path: impl Into<String>, diag: Diagnostic) -> Self {
        Self {
            ok: false,
            dialect,
            path: path.into(),
            functions_verified: 0,
            eliminated_bounds_checks: 0,
            diagnostics: vec![diag],
        }
    }

    /// Serializes the full report as valid single-line JSON for Coding Agent consumption.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.diagnostics.len() * 256);
        out.push_str("{\"ok\":");
        out.push_str(if self.ok { "true" } else { "false" });
        out.push_str(",\"dialect\":");
        push_json_string(&mut out, self.dialect);
        out.push_str(",\"path\":");
        push_json_string(&mut out, &self.path);
        let _ = write!(
            out,
            ",\"functions_verified\":{},\"eliminated_bounds_checks\":{},\"diagnostics\":[",
            self.functions_verified, self.eliminated_bounds_checks
        );
        for (idx, diag) in self.diagnostics.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            diag.write_json(&mut out);
        }
        out.push_str("]}");
        out
    }
}

/// Parses and verifies either a `!N2` systems module or a `!N1` reflex capsule,
/// returning a machine-readable [`CheckReport`].
pub fn check_source_report(path: impl Into<String>, src: &str) -> CheckReport {
    let path = path.into();
    if is_sys_dialect(src) {
        match parse_sys_noe(src) {
            Ok(sys_mod) => match verify_sys_module(&sys_mod) {
                Ok(cert) => CheckReport::ok_n2(path, &cert),
                Err(err) => CheckReport::err("!N2", path, Diagnostic::from_proof_error(&err)),
            },
            Err(err) => CheckReport::err("!N2", path, Diagnostic::from_sys_parse_error(&err)),
        }
    } else {
        match parse_noe(src) {
            Ok(_) => CheckReport::ok_n1(path),
            Err(err) => CheckReport::err("!N1", path, Diagnostic::from_n1_parse_error(&err)),
        }
    }
}
