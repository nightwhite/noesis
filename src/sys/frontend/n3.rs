//! Noesis `!N3` High-Density AI Surface Syntax Frontend.
//!
//! Zero-dependency lexer, precedence-climbing recursive-descent parser, local type inferrer,
//! and deterministic canonical `!N2` lowerer with 1:1 source line mapping.
//!
//! Key guarantees:
//! - **Zero manual SSA numbering:** Free short identifiers, nested infix expressions, local type
//!   inference, compound assignments (`+=`, `-=`, etc.), and implicit literal type adaptation.
//! - **Prover-friendly lowering:** Short-circuit `&&` expands to nested `if_cond`; early-exit `||`
//!   (`if a || b { break/ret/continue }`) splits into sequential guards; `let x = mut_var` emits a
//!   snapshot copy so mutable `var` updates never alias immutable `let` bindings.
//! - **Zero AVX-512 regression:** `sum`/`rmax`/`rmin`/`rxor(i in 0..n => expr)` lowers directly to
//!   canonical `!N2` `reduce_*` with automatic reduce-body slice-load CSE and literal cast folding.
//! - **Zero-cost compile-time byte/slice intrinsics:** `buf.at(pos, "lit")`, `buf.at_ci(pos, "lit")`,
//!   `out.put(pos, "lit")`, and `arr.swap(i, j)` expand directly into statically bounds-proven `!N2`.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::n3_types::{
    desugar_n3_composite_types_with_map, desugar_n3_composite_types_without_stub_bodies,
    CompositeRewrite,
};
use super::{FrontendError, FrontendErrorKind};

/// Output of lowering a `!N3` source module into canonical `!N2` IR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct N3LowerOutput {
    /// Deterministic canonical `!N2` source (starts with `!N2\n`).
    pub n2_source: String,
    /// 1:1 line map: `line_map[n2_line_1based - 1]` is the original 1-based `!N3` source line.
    pub line_map: Vec<usize>,
}

/// Returns `true` if `src` begins with the `!N3` version header (ignoring leading whitespace
/// and `//` line comments).
pub fn is_n3_source(src: &str) -> bool {
    for raw in src.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        return trimmed == "!N3" || trimmed.starts_with("!N3 ") || trimmed.starts_with("!N3\t");
    }
    false
}

/// Lowers a `!N3` source string into canonical `!N2` IR and returns both the `!N2` source and
/// its 1:1 `!N2 line -> !N3 line` source map.
pub fn lower_n3_to_n2_with_map(src: &str) -> Result<N3LowerOutput, FrontendError> {
    lower_n3(src, None, None)
}

/// Canonical N2 declaration line -> expected canonical declaration from the RAII catalog.
/// This sidecar, unlike an original source location, distinguishes generated and user externs.
pub(super) type GeneratedExterns = BTreeMap<usize, String>;

pub(super) fn lower_n3_for_resolver(
    src: &str,
) -> Result<(N3LowerOutput, GeneratedExterns), FrontendError> {
    let mut generated = GeneratedExterns::new();
    let lowered = lower_n3(src, Some(&mut generated), None)?;
    Ok((lowered, generated))
}

/// The async bridge copies the sync portion of rewritten N3 into a new module.
/// Keep the first-pass evidence (even when empty); scanning the new text
/// cannot distinguish runtime calls from user-written calls removed by the bridge.
pub(crate) fn lower_n3_sync_bridge(
    src: &str,
    container_writes: &HashSet<&'static str>,
) -> Result<N3LowerOutput, FrontendError> {
    lower_n3(src, None, Some(container_writes))
}

fn lower_n3(
    src: &str,
    generated: Option<&mut GeneratedExterns>,
    inherited_container_writes: Option<&HashSet<&'static str>>,
) -> Result<N3LowerOutput, FrontendError> {
    if !super::n3_std_raii::needs_std_raii_desugaring(src) {
        return lower_after_raii(src, inherited_container_writes.unwrap_or(&HashSet::new()));
    }
    // Parsing the RAII source already reports input coordinates. Only the
    // downstream result refers to rewritten text.
    let mut rewritten = super::n3_std_raii::desugar_n3_std_raii_with_map(src)?;
    let container_writes = inherited_container_writes
        .cloned()
        .unwrap_or_else(|| std::mem::take(&mut rewritten.container_writes));
    let count = src.lines().count();
    if rewritten.input_lines.len() != rewritten.text.lines().count()
        || rewritten
            .input_lines
            .iter()
            .flatten()
            .any(|line| !(1..=count).contains(line))
    {
        return Err(inconsistent_raii_map());
    }
    // Scalar arm coordinates are finer-grained than canonical RAII physical
    // lines. Only the ordinary composite path consumes their projected view;
    // the async bridge and all public text keep the original canonical input.
    let rewritten = if !crate::async_rt::has_async_or_defer_syntax(&rewritten.text)
        && super::n3_types::needs_composite_desugaring(&rewritten.text)
    {
        rewritten.into_composite_view(count)?
    } else {
        rewritten
    };
    let result = lower_after_raii(&rewritten.text, &container_writes);
    if let (Some(generated), Ok(out)) = (generated, &result) {
        // Project the emission marks BEFORE composition. Several generated and user
        // constructs may share an original location, but each catalog declaration
        // occupied its own physical line in rewritten N3.
        let mut marks = rewritten.generated_externs;
        for (i, (n2, intermediate)) in out.n2_source.lines().zip(&out.line_map).enumerate() {
            if let Some(catalog) = marks.remove(intermediate) {
                let expected = Parser::new(tokenize(catalog)?)
                    .parse_extern_fn()?
                    .canonical_declaration();
                if n2 != expected {
                    return Err(inconsistent_raii_map());
                }
                generated.insert(i + 1, expected);
            }
        }
        if !marks.is_empty() {
            return Err(inconsistent_raii_map());
        }
    }
    compose_raii_origins(result, &rewritten.input_lines, count)
}

fn inconsistent_raii_map() -> FrontendError {
    FrontendError::new(
        FrontendErrorKind::ParseError,
        "internal: inconsistent N3 RAII source map",
    )
}

fn compose_raii_origins(
    result: Result<N3LowerOutput, FrontendError>,
    input_lines: &[Option<usize>],
    original_line_count: usize,
) -> Result<N3LowerOutput, FrontendError> {
    let origin = |line: usize| {
        let mapped = line
            .checked_sub(1)
            .and_then(|index| input_lines.get(index))
            .copied()
            .ok_or_else(inconsistent_raii_map)?;
        if mapped.is_some_and(|line| !(1..=original_line_count).contains(&line)) {
            return Err(inconsistent_raii_map());
        }
        Ok(mapped)
    };
    match result {
        Ok(mut output) => {
            if output.line_map.len() != output.n2_source.lines().count() {
                return Err(inconsistent_raii_map());
            }
            for line in &mut output.line_map {
                *line = origin(*line)?.ok_or_else(inconsistent_raii_map)?;
            }
            Ok(output)
        }
        Err(mut error) => {
            if let Some(line) = error.line {
                error.line = origin(line)?;
            }
            Err(error)
        }
    }
}

fn lower_after_raii(
    src: &str,
    container_writes: &HashSet<&'static str>,
) -> Result<N3LowerOutput, FrontendError> {
    if crate::async_rt::has_async_or_defer_syntax(src) {
        return crate::async_rt::n3_bridge::lower_with_container_writes(src, container_writes);
    }
    if !super::n3_types::needs_composite_desugaring(src) {
        return lower_plain_n3(src);
    }

    // Errors in the composite pass already refer to its input. Only map errors
    // from the next pass, whose tokens refer to the rewritten N3.
    let rewritten = desugar_composite_preserving_externs(src, container_writes)?;
    if rewritten.input_lines.len() != rewritten.text.lines().count() {
        return Err(inconsistent_composite_map());
    }
    let origin = |line: usize| {
        line.checked_sub(1)
            .and_then(|i| rewritten.input_lines.get(i))
            .copied()
            .ok_or_else(inconsistent_composite_map)
    };
    let mut out = lower_plain_n3(&rewritten.text).map_err(|mut err| {
        if let Some(line) = err.line {
            match origin(line) {
                Ok(original) => err.line = Some(original),
                Err(missing) => return missing,
            }
        }
        err
    })?;
    for line in &mut out.line_map {
        *line = origin(*line)?;
    }
    Ok(out)
}

fn inconsistent_composite_map() -> FrontendError {
    FrontendError::new(
        FrontendErrorKind::ParseError,
        "internal: inconsistent N3 composite source map",
    )
}

fn lower_plain_n3(src: &str) -> Result<N3LowerOutput, FrontendError> {
    let toks = tokenize(src)?;
    let module = Parser::new(toks).parse_module()?;
    let mut fn_sigs: HashMap<String, FnSig> = HashMap::new();
    for ef in &module.extern_fns {
        fn_sigs.insert(
            ef.name.clone(),
            FnSig {
                params: ef.params.clone(),
                ret: ef.ret_ty.clone(),
            },
        );
    }
    for f in &module.functions {
        fn_sigs.insert(
            f.name.clone(),
            FnSig {
                params: f.params.iter().map(|(_, t)| t.clone()).collect(),
                ret: f.ret_ty.clone(),
            },
        );
    }

    let mut out_lines: Vec<String> = Vec::new();
    let mut line_map: Vec<usize> = Vec::new();

    out_lines.push("!N2".to_string());
    line_map.push(module.header_line);

    for imp in &module.uses {
        out_lines.push(imp.raw_n2.clone());
        line_map.push(imp.line);
    }

    for ef in &module.extern_fns {
        out_lines.push(ef.canonical_declaration());
        line_map.push(ef.line);
    }

    for f in &module.functions {
        let mut lowerer = FnLowerer::new(&fn_sigs);
        lowerer.lower_fn(f)?;
        for (l, src_line) in lowerer.lines.into_iter().zip(lowerer.line_map) {
            out_lines.push(l);
            line_map.push(src_line);
        }
    }

    let mut n2_source = out_lines.join("\n");
    n2_source.push('\n');
    Ok(N3LowerOutput {
        n2_source,
        line_map,
    })
}

/// Runs `n3_types::desugar_n3_composite_types` while preserving top-level `extern fn`
/// declarations and providing exact stub signatures so `n3_types` infers exact return types.
fn desugar_composite_preserving_externs(
    src: &str,
    container_writes: &HashSet<&'static str>,
) -> Result<CompositeRewrite, FrontendError> {
    let mut extern_lines = Vec::new();
    let mut stub_names = HashSet::new();
    let mut rewritten_lines: Vec<String> = Vec::new();

    for (i, raw_line) in src.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("extern fn ") {
            if let Ok(toks) = tokenize(trimmed) {
                let mut p = Parser::new(toks);
                if let Ok(ef) = p.parse_extern_fn() {
                    extern_lines.push((i + 1, trimmed));
                    stub_names.insert(ef.name.clone());
                    let params_str = ef
                        .params
                        .iter()
                        .enumerate()
                        .map(|(idx, ty)| format!("__p{idx}: {ty}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let stub = if ef.ret_ty == "void" {
                        format!("fn {}({params_str}) {{}}", ef.name)
                    } else if ef.ret_ty == "bool" {
                        format!("fn {}({params_str}) -> bool {{ ret false }}", ef.name)
                    } else if ef.ret_ty == "f32" || ef.ret_ty == "f64" {
                        format!(
                            "fn {}({params_str}) -> {} {{ ret 0.0 }}",
                            ef.name, ef.ret_ty
                        )
                    } else {
                        format!("fn {}({params_str}) -> {} {{ ret 0 }}", ef.name, ef.ret_ty)
                    };
                    rewritten_lines.push(stub);
                    continue;
                }
            }
        }
        rewritten_lines.push(raw_line.to_string());
    }

    if extern_lines.is_empty() {
        return desugar_n3_composite_types_with_map(src);
    }

    let mut stubbed = rewritten_lines.join("\n");
    stubbed.push('\n');
    let lowered =
        desugar_n3_composite_types_without_stub_bodies(&stubbed, &stub_names, container_writes)?;
    if lowered.input_lines.len() != lowered.text.lines().count() {
        return Err(inconsistent_composite_map());
    }

    // The composite lowerer has already omitted the synthetic callable bodies.
    // Reinsert the extern declarations and their original lines after the header.
    let mut out = CompositeRewrite::default();
    for (i, (text, line)) in lowered.text.lines().zip(lowered.input_lines).enumerate() {
        out.push(text, line);
        if i == 0 {
            for &(origin, declaration) in &extern_lines {
                out.push(declaration, origin);
            }
        }
    }
    Ok(out)
}

/// Convenience wrapper returning only the lowered canonical `!N2` source string.
pub fn lower_n3_to_n2(src: &str) -> Result<String, FrontendError> {
    Ok(lower_n3_to_n2_with_map(src)?.n2_source)
}

/// Remaps `line N` occurrences in downstream `!N2` parser/prover diagnostics back to original
/// `!N3` source line numbers using `line_map`.
pub fn remap_n2_error_line(msg: &str, line_map: &[usize]) -> String {
    if line_map.is_empty() {
        return msg.to_string();
    }
    let bytes = msg.as_bytes();
    let mut out = String::with_capacity(msg.len() + 16);
    let mut i = 0;
    while i < bytes.len() {
        if i + 5 <= bytes.len() && &bytes[i..i + 5] == b"line " {
            let mut j = i + 5;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 5 {
                if let Ok(n2_line) = msg[i + 5..j].parse::<usize>() {
                    if n2_line >= 1 && n2_line <= line_map.len() {
                        let n3_line = line_map[n2_line - 1];
                        out.push_str(&format!("line {n3_line}"));
                        i = j;
                        continue;
                    }
                }
            }
        }
        let ch = msg[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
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
                    // Float only if '.' followed by digit (not '..' range!)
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
                // Match 3-char, then 2-char, then 1-char operators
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

struct N3Module {
    header_line: usize,
    uses: Vec<N3Use>,
    extern_fns: Vec<N3ExternFn>,
    functions: Vec<N3Fn>,
}

struct N3Use {
    raw_n2: String,
    line: usize,
}

struct N3ExternFn {
    name: String,
    params: Vec<String>,
    ret_ty: String,
    line: usize,
}

impl N3ExternFn {
    fn canonical_declaration(&self) -> String {
        let mut tokens = vec!["extern", "fn", self.name.as_str()];
        tokens.extend(self.params.iter().map(String::as_str));
        tokens.extend(["->", self.ret_ty.as_str()]);
        tokens.join(" ")
    }
}

struct N3Fn {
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
        conds: Vec<Expr>,
        line: usize,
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
        rhs: Expr,
        line: usize,
    },
    For {
        par: bool,
        iv: String,
        lo: Expr,
        hi: Expr,
        body: Vec<Stmt>,
        line: usize,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
        line: usize,
    },
    If {
        cond: Expr,
        then_b: Vec<Stmt>,
        else_b: Option<Vec<Stmt>>,
        line: usize,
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

// ============================================================================
// Parser
// ============================================================================

struct Parser {
    toks: Vec<Tok>,
    i: usize,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self { toks, i: 0 }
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

    fn parse_module(&mut self) -> Result<N3Module, FrontendError> {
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
        let mut extern_fns = Vec::new();
        let mut functions = Vec::new();
        while !matches!(self.cur().kind, TokKind::Eof) {
            self.skip_nl();
            if matches!(self.cur().kind, TokKind::Eof) {
                break;
            }
            if self.is_ident("use") {
                uses.push(self.parse_use()?);
            } else if self.is_ident("extern") {
                extern_fns.push(self.parse_extern_fn()?);
            } else {
                functions.push(self.parse_fn()?);
            }
            self.skip_nl();
        }
        Ok(N3Module {
            header_line,
            uses,
            extern_fns,
            functions,
        })
    }

    fn parse_use(&mut self) -> Result<N3Use, FrontendError> {
        let line = self.eat_kw("use")?;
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
        Ok(N3Use { raw_n2: raw, line })
    }

    fn parse_extern_fn(&mut self) -> Result<N3ExternFn, FrontendError> {
        let line = self.eat_kw("extern")?;
        self.eat_kw("fn")?;
        let (name, _) = self.eat_ident()?;
        self.eat_op("(")?;
        let mut params = Vec::new();
        while !self.is_op(")") {
            self.skip_nl();
            if self.is_op(")") {
                break;
            }
            if matches!(&self.cur().kind, TokKind::Ident(_))
                && matches!(&self.peek(1).kind, TokKind::Op(op) if op == ":")
            {
                let _ = self.eat_ident()?;
                self.eat_op(":")?;
                let pty = self.parse_type()?;
                params.push(pty);
            } else {
                let pty = self.parse_type()?;
                params.push(pty);
            }
            self.skip_nl();
            if !self.match_op(",") {
                break;
            }
        }
        self.eat_op(")")?;
        let ret_ty = if self.match_op("->") {
            self.parse_type()?
        } else {
            "void".to_string()
        };
        let _ = self.match_op(";");
        Ok(N3ExternFn {
            name,
            params,
            ret_ty,
            line,
        })
    }

    fn parse_fn(&mut self) -> Result<N3Fn, FrontendError> {
        let mut pub_vis = false;
        let line = self.cur().line;
        if self.is_ident("pub") {
            pub_vis = true;
            self.i += 1;
        }
        self.eat_kw("fn")?;
        let (name, _) = self.eat_ident()?;
        self.eat_op("(")?;
        let mut params = Vec::new();
        while !self.is_op(")") {
            let (pname, _) = self.eat_ident()?;
            self.eat_op(":")?;
            let pty = self.parse_type()?;
            params.push((pname, pty));
            if !self.match_op(",") {
                break;
            }
        }
        self.eat_op(")")?;
        let ret_ty = if self.match_op("->") {
            self.parse_type()?
        } else {
            "void".to_string()
        };
        self.skip_nl();
        let body = self.parse_block()?;
        Ok(N3Fn {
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

    fn parse_stmt(&mut self) -> Result<Stmt, FrontendError> {
        let line = self.cur().line;
        if self.is_ident("guard") {
            self.i += 1;
            let mut conds = vec![self.parse_expr()?];
            while self.match_op(",") {
                conds.push(self.parse_expr()?);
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
            let expr = self.parse_expr()?;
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
            let lo = self.parse_expr()?;
            self.eat_op("..")?;
            let hi = self.parse_expr()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(Stmt::For {
                par: true,
                iv,
                lo,
                hi,
                body,
                line,
            });
        }
        if self.is_ident("for") {
            self.i += 1;
            let (iv, _) = self.eat_ident()?;
            self.eat_kw("in")?;
            let lo = self.parse_expr()?;
            self.eat_op("..")?;
            let hi = self.parse_expr()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(Stmt::For {
                par: false,
                iv,
                lo,
                hi,
                body,
                line,
            });
        }
        if self.is_ident("while") {
            self.i += 1;
            let cond = self.parse_expr()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(Stmt::While { cond, body, line });
        }
        if self.is_ident("if") {
            self.i += 1;
            let cond = self.parse_expr()?;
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
                cond,
                then_b,
                else_b,
                line,
            });
        }
        if self.is_ident("ret") || self.is_ident("return") {
            self.i += 1;
            if matches!(self.cur().kind, TokKind::Nl | TokKind::Eof)
                || self.is_op("}")
                || self.is_op(";")
            {
                return Ok(Stmt::Ret { expr: None, line });
            }
            let expr = self.parse_expr()?;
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

        let lhs = self.parse_expr()?;
        if self.match_op("=") {
            let rhs = self.parse_expr()?;
            return Ok(Stmt::Assign { lhs, rhs, line });
        }
        let compound_ops = [
            ("+=", "+"),
            ("-=", "-"),
            ("*=", "*"),
            ("/=", "/"),
            ("%=", "%"),
            ("|=", "|"),
            ("&=", "&"),
            ("^=", "^"),
            ("<<=", "<<"),
            (">>=", ">>"),
        ];
        for (cop, bop) in compound_ops {
            if self.match_op(cop) {
                let rhs = self.parse_expr()?;
                let bin = Expr {
                    kind: ExprKind::Bin(bop.to_string(), Box::new(lhs.clone()), Box::new(rhs)),
                    line,
                };
                return Ok(Stmt::Assign {
                    lhs,
                    rhs: bin,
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
                let idx = self.parse_expr()?;
                self.eat_op("]")?;
                e = Expr {
                    kind: ExprKind::Idx(Box::new(e), Box::new(idx)),
                    line,
                };
            } else if self.match_op(".") {
                let (mname, _) = self.eat_ident()?;
                self.eat_op("(")?;
                let mut args = Vec::new();
                if !self.is_op(")") {
                    args.push(self.parse_expr()?);
                    while self.match_op(",") {
                        args.push(self.parse_expr()?);
                    }
                }
                self.eat_op(")")?;
                e = Expr {
                    kind: ExprKind::Method(Box::new(e), mname, args),
                    line,
                };
            } else if self.is_op("?") {
                // Postfix `?` (try_ret) only when NOT followed by an expression + `:`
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
                let e = self.parse_expr()?;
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
                if name == "arena_alloc" {
                    self.eat_op("<")?;
                    let (elem_ty, _) = self.eat_ident()?;
                    self.eat_op(">")?;
                    self.eat_op("(")?;
                    let ar = self.parse_expr()?;
                    self.eat_op(",")?;
                    let cnt = self.parse_expr()?;
                    self.eat_op(")")?;
                    return Ok(Expr {
                        kind: ExprKind::ArenaAlloc(elem_ty, Box::new(ar), Box::new(cnt)),
                        line: t.line,
                    });
                }
                if matches!(name.as_str(), "sum" | "rmax" | "rmin" | "rxor") && self.match_op("(") {
                    let (iv, _) = self.eat_ident()?;
                    self.eat_kw("in")?;
                    let first = self.parse_expr()?;
                    let hi = if self.match_op("..") {
                        if !matches!(first.kind, ExprKind::Int(0)) {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                t.line,
                                "vectorized reduction range must start at `0` (e.g. `sum(i in 0..n => ...)`)",
                            ));
                        }
                        self.parse_expr()?
                    } else {
                        first
                    };
                    self.eat_op("=>")?;
                    let body = self.parse_expr()?;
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
                if self.match_op("(") {
                    let mut args = Vec::new();
                    if !self.is_op(")") {
                        args.push(self.parse_expr()?);
                        while self.match_op(",") {
                            args.push(self.parse_expr()?);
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
}

// ============================================================================
// Type Helpers & Lowering to Canonical !N2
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

struct FnSig {
    params: Vec<String>,
    ret: String,
}

#[derive(Clone)]
struct Binding {
    reg: String,
    ty: String,
    is_var: bool,
}

fn flatten_and(e: &Expr) -> Vec<&Expr> {
    if let ExprKind::Bin(ref op, ref a, ref b) = e.kind {
        if op == "&&" {
            let mut v = flatten_and(a);
            v.extend(flatten_and(b));
            return v;
        }
    }
    vec![e]
}

fn flatten_or(e: &Expr) -> Vec<&Expr> {
    if let ExprKind::Bin(ref op, ref a, ref b) = e.kind {
        if op == "||" {
            let mut v = flatten_or(a);
            v.extend(flatten_or(b));
            return v;
        }
    }
    vec![e]
}

struct FnLowerer<'a> {
    fn_sigs: &'a HashMap<String, FnSig>,
    next_reg: usize,
    env: HashMap<String, Binding>,
    lines: Vec<String>,
    line_map: Vec<usize>,
    indent: usize,
    ret_ty: String,
    len_cache: HashMap<String, String>,
    reduce_ld_cache: Option<HashMap<(String, String), String>>,
}

impl<'a> FnLowerer<'a> {
    fn new(fn_sigs: &'a HashMap<String, FnSig>) -> Self {
        Self {
            fn_sigs,
            next_reg: 0,
            env: HashMap::new(),
            lines: Vec::new(),
            line_map: Vec::new(),
            indent: 2,
            ret_ty: "void".to_string(),
            len_cache: HashMap::new(),
            reduce_ld_cache: None,
        }
    }

    fn fresh(&mut self) -> String {
        let r = format!("%{}", self.next_reg);
        self.next_reg += 1;
        r
    }

    fn emit(&mut self, text: String, src_line: usize) {
        let pad = " ".repeat(self.indent);
        self.lines.push(format!("{pad}{text}"));
        self.line_map.push(src_line);
    }

    fn get_len(&mut self, slice_reg: &str, src_line: usize) -> String {
        if self.indent == 2 {
            if let Some(cached) = self.len_cache.get(slice_reg) {
                return cached.clone();
            }
        }
        let r = self.fresh();
        self.emit(format!("{r}:usize = len {slice_reg}"), src_line);
        if self.indent == 2 {
            self.len_cache.insert(slice_reg.to_string(), r.clone());
        }
        r
    }

    fn lower_fn(&mut self, f: &N3Fn) -> Result<(), FrontendError> {
        self.ret_ty = f.ret_ty.clone();
        let mut p_parts = Vec::with_capacity(f.params.len());
        for (pname, pty) in &f.params {
            let r = self.fresh();
            self.env.insert(
                pname.clone(),
                Binding {
                    reg: r.clone(),
                    ty: pty.clone(),
                    is_var: false,
                },
            );
            p_parts.push(format!("{r}:{pty}"));
        }
        let prefix = if f.pub_vis { "pub fn" } else { "fn" };
        let header = if p_parts.is_empty() {
            format!("{prefix} {} -> {}", f.name, f.ret_ty)
        } else {
            format!("{prefix} {} {} -> {}", f.name, p_parts.join(" "), f.ret_ty)
        };
        self.lines.push(header);
        self.line_map.push(f.line);

        let mut ends_with_ret = false;
        for st in &f.body {
            ends_with_ret = matches!(st, Stmt::Ret { .. });
            self.lower_stmt(st)?;
        }
        if !ends_with_ret && f.ret_ty == "void" {
            self.emit("ret".to_string(), f.line);
        }
        self.lines.push("end".to_string());
        self.line_map.push(f.line);
        Ok(())
    }

    fn lower_if_chain(
        &mut self,
        parts: &[&Expr],
        then_b: &[Stmt],
        else_b: Option<&[Stmt]>,
        src_line: usize,
    ) -> Result<(), FrontendError> {
        if parts.len() == 1 {
            let (rc, _) = self.lower_expr(parts[0], Some("bool"))?;
            self.emit(format!("if_cond {rc}"), src_line);
            self.indent += 2;
            for s in then_b {
                self.lower_stmt(s)?;
            }
            self.indent -= 2;
            if let Some(eb) = else_b {
                self.emit("else_br".to_string(), src_line);
                self.indent += 2;
                for s in eb {
                    self.lower_stmt(s)?;
                }
                self.indent -= 2;
            }
            self.emit("end".to_string(), src_line);
            return Ok(());
        }

        if else_b.is_none() {
            let (rc, _) = self.lower_expr(parts[0], Some("bool"))?;
            self.emit(format!("if_cond {rc}"), src_line);
            self.indent += 2;
            self.lower_if_chain(&parts[1..], then_b, None, src_line)?;
            self.indent -= 2;
            self.emit("end".to_string(), src_line);
            return Ok(());
        }

        // With `else`: short-circuit evaluate `parts` while keeping bounds-checked accesses
        // inside nested `if_cond` so Octagon proves every access inside `then_b`!
        let took_then = self.fresh();
        self.emit(format!("var {took_then}:bool = false"), src_line);
        self.lower_nested_then_mark(parts, then_b, &took_then, src_line)?;
        let not_then = self.fresh();
        self.emit(format!("{not_then}:bool = not {took_then}"), src_line);
        self.emit(format!("if_cond {not_then}"), src_line);
        self.indent += 2;
        for s in else_b.unwrap() {
            self.lower_stmt(s)?;
        }
        self.indent -= 2;
        self.emit("end".to_string(), src_line);
        Ok(())
    }

    fn lower_nested_then_mark(
        &mut self,
        parts: &[&Expr],
        then_b: &[Stmt],
        took_then: &str,
        src_line: usize,
    ) -> Result<(), FrontendError> {
        if parts.is_empty() {
            self.emit(format!("set {took_then} = true"), src_line);
            for s in then_b {
                self.lower_stmt(s)?;
            }
            return Ok(());
        }
        let (rc, _) = self.lower_expr(parts[0], Some("bool"))?;
        self.emit(format!("if_cond {rc}"), src_line);
        self.indent += 2;
        self.lower_nested_then_mark(&parts[1..], then_b, took_then, src_line)?;
        self.indent -= 2;
        self.emit("end".to_string(), src_line);
        Ok(())
    }

    fn lower_stmt(&mut self, st: &Stmt) -> Result<(), FrontendError> {
        match st {
            Stmt::Guard { conds, line } => {
                for c in conds {
                    if let ExprKind::Bin(ref op, ref a, ref b) = c.kind {
                        let (norm_op, lhs, rhs) = match op.as_str() {
                            "<=" | "<" | "==" | "!=" => (op.as_str(), a.as_ref(), b.as_ref()),
                            ">=" => ("<=", b.as_ref(), a.as_ref()),
                            ">" => ("<", b.as_ref(), a.as_ref()),
                            _ => return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                *line,
                                "guard requires a comparison (`<=`, `<`, `>=`, `>`, `==`, `!=`)",
                            )),
                        };
                        let (ra, ta) = self.lower_expr(lhs, Some("usize"))?;
                        let (rb, _) = self.lower_expr(rhs, Some(&ta))?;
                        self.emit(format!("guard {norm_op} {ra} {rb}"), *line);
                    } else {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            *line,
                            "guard requires a comparison expression",
                        ));
                    }
                }
            }
            Stmt::Let {
                name,
                ty,
                expr,
                line,
            } => {
                if let ExprKind::ArenaAlloc(elem_ty, ar, cnt) = &expr.kind {
                    let (rar, _) = self.lower_expr(ar, None)?;
                    let (rcnt, _) = self.lower_expr(cnt, Some("usize"))?;
                    let r = self.fresh();
                    self.emit(
                        format!("arena_alloc {r}:mut<{elem_ty}> {rar} {rcnt}"),
                        *line,
                    );
                    self.env.insert(
                        name.clone(),
                        Binding {
                            reg: r,
                            ty: format!("mut<{elem_ty}>"),
                            is_var: false,
                        },
                    );
                    return Ok(());
                }
                let is_mut_alias = match &expr.kind {
                    ExprKind::Var(v) => self.env.get(v).map(|b| b.is_var).unwrap_or(false),
                    _ => false,
                };
                let (r, ety) = self.lower_expr(expr, ty.as_deref())?;
                let final_ty = ty.clone().unwrap_or(ety);
                if r.starts_with('%') && !is_mut_alias {
                    self.env.insert(
                        name.clone(),
                        Binding {
                            reg: r,
                            ty: final_ty,
                            is_var: false,
                        },
                    );
                } else {
                    // Snapshot copy so mutating the source `var` never mutates this immutable `let`!
                    let lr = self.fresh();
                    if final_ty == "bool" {
                        self.emit(format!("{lr}:bool = or {r} false"), *line);
                    } else if is_float_type(&final_ty) {
                        self.emit(format!("{lr}:{final_ty} = add {r} 0.0"), *line);
                    } else {
                        self.emit(format!("{lr}:{final_ty} = add {r} 0"), *line);
                    }
                    self.env.insert(
                        name.clone(),
                        Binding {
                            reg: lr,
                            ty: final_ty,
                            is_var: false,
                        },
                    );
                }
            }
            Stmt::Var {
                name,
                ty,
                expr,
                line,
            } => {
                let (r, ety) = self.lower_expr(expr, ty.as_deref())?;
                let final_ty = ty.clone().unwrap_or(ety);
                let vr = self.fresh();
                self.emit(format!("var {vr}:{final_ty} = {r}"), *line);
                self.env.insert(
                    name.clone(),
                    Binding {
                        reg: vr,
                        ty: final_ty,
                        is_var: true,
                    },
                );
            }
            Stmt::Assign { lhs, rhs, line } => match &lhs.kind {
                ExprKind::Var(vname) => {
                    let b = self.env.get(vname).cloned().ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::UnknownSymbol,
                            *line,
                            format!("undefined variable `{vname}`"),
                        )
                    })?;
                    if !b.is_var {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            *line,
                            format!("cannot assign to immutable `{vname}` (declare with `var`)"),
                        ));
                    }
                    let (rr, _) = self.lower_expr(rhs, Some(&b.ty))?;
                    self.emit(format!("set {} = {rr}", b.reg), *line);
                }
                ExprKind::Idx(s_expr, i_expr) => {
                    let (sr, sty) = self.lower_expr(s_expr, None)?;
                    let (is_mut, elem_ty) = parse_slice_type(&sty).ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            *line,
                            format!("cannot index-assign non-slice `{sty}`"),
                        )
                    })?;
                    if !is_mut {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            *line,
                            format!("cannot store into read-only slice `{sty}`"),
                        ));
                    }
                    let elem_ty = elem_ty.to_string();
                    let (ir, _) = self.lower_expr(i_expr, Some("usize"))?;
                    let (vr, _) = self.lower_expr(rhs, Some(&elem_ty))?;
                    self.emit(format!("st {sr} {ir} {vr}"), *line);
                }
                _ => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        *line,
                        "invalid assignment target",
                    ));
                }
            },
            Stmt::For {
                par,
                iv,
                lo,
                hi,
                body,
                line,
            } => {
                let (rlo, _) = self.lower_expr(lo, Some("usize"))?;
                let (rhi, _) = self.lower_expr(hi, Some("usize"))?;
                let iv_reg = self.fresh();
                let kw = if *par { "par_for" } else { "for_range" };
                self.emit(format!("{kw} {iv_reg} {rlo} {rhi}"), *line);
                let prev = self.env.insert(
                    iv.clone(),
                    Binding {
                        reg: iv_reg,
                        ty: "usize".to_string(),
                        is_var: false,
                    },
                );
                self.indent += 2;
                for s in body {
                    self.lower_stmt(s)?;
                }
                self.indent -= 2;
                match prev {
                    Some(b) => {
                        self.env.insert(iv.clone(), b);
                    }
                    None => {
                        self.env.remove(iv);
                    }
                }
                self.emit("end".to_string(), *line);
            }
            Stmt::While { cond, body, line } => {
                if let ExprKind::Bin(ref op, ref a, ref b) = cond.kind {
                    if op == "<" || op == ">" {
                        let (lhs, rhs) = if op == "<" {
                            (a.as_ref(), b.as_ref())
                        } else {
                            (b.as_ref(), a.as_ref())
                        };
                        let simple_lhs = matches!(lhs.kind, ExprKind::Var(_) | ExprKind::Int(_));
                        let simple_rhs = matches!(
                            rhs.kind,
                            ExprKind::Var(_) | ExprKind::Int(_) | ExprKind::Len(_)
                        );
                        if simple_lhs && simple_rhs {
                            let (ra, ta) = self.lower_expr(lhs, Some("usize"))?;
                            let (rb, _) = self.lower_expr(rhs, Some(&ta))?;
                            self.emit(format!("while_lt {ra} {rb}"), *line);
                            self.indent += 2;
                            for s in body {
                                self.lower_stmt(s)?;
                            }
                            self.indent -= 2;
                            self.emit("end".to_string(), *line);
                            return Ok(());
                        }
                    }
                }
                // General `while cond` -> `while_lt 0 1` + per-conjunct exit guards
                self.emit("while_lt 0 1".to_string(), *line);
                self.indent += 2;
                for p in flatten_and(cond) {
                    let (rc, _) = self.lower_expr(p, Some("bool"))?;
                    let rn = self.fresh();
                    self.emit(format!("{rn}:bool = not {rc}"), *line);
                    self.emit(format!("if_cond {rn}"), *line);
                    self.indent += 2;
                    self.emit("break_loop".to_string(), *line);
                    self.indent -= 2;
                    self.emit("end".to_string(), *line);
                }
                for s in body {
                    self.lower_stmt(s)?;
                }
                self.indent -= 2;
                self.emit("end".to_string(), *line);
            }
            Stmt::If {
                cond,
                then_b,
                else_b,
                line,
            } => {
                // Early-exit `if a || b { break/ret/continue }` -> sequential guards so Octagon
                // learns EVERY negated disjunct fact after the guard!
                let is_early_exit = else_b.is_none()
                    && then_b.len() == 1
                    && matches!(
                        then_b[0],
                        Stmt::Break { .. } | Stmt::Ret { .. } | Stmt::Continue { .. }
                    );
                if is_early_exit && matches!(&cond.kind, ExprKind::Bin(op, _, _) if op == "||") {
                    for disj in flatten_or(cond) {
                        let conj = flatten_and(disj);
                        self.lower_if_chain(&conj, then_b, None, *line)?;
                    }
                } else {
                    let parts = flatten_and(cond);
                    self.lower_if_chain(&parts, then_b, else_b.as_deref(), *line)?;
                }
            }
            Stmt::Ret { expr, line } => {
                if let Some(e) = expr {
                    let rt = self.ret_ty.clone();
                    let (r, _) = self.lower_expr(e, Some(&rt))?;
                    self.emit(format!("ret {r}"), *line);
                } else {
                    self.emit("ret".to_string(), *line);
                }
            }
            Stmt::Break { line } => self.emit("break_loop".to_string(), *line),
            Stmt::Continue { line } => self.emit("continue_loop".to_string(), *line),
            Stmt::Eval { expr, .. } => {
                let _ = self.lower_expr(expr, None)?;
            }
        }
        Ok(())
    }

    fn infer_type(&mut self, expr: &Expr, hint: Option<&str>) -> Result<String, FrontendError> {
        match &expr.kind {
            ExprKind::Int(_) => Ok(hint
                .filter(|h| is_int_type(h))
                .unwrap_or("usize")
                .to_string()),
            ExprKind::Char(_) => Ok(hint.filter(|h| is_int_type(h)).unwrap_or("u8").to_string()),
            ExprKind::Float(_) => Ok(hint
                .filter(|h| is_float_type(h))
                .unwrap_or("f32")
                .to_string()),
            ExprKind::Bool(_) | ExprKind::Not(_) => Ok("bool".to_string()),
            ExprKind::Len(_) => Ok("usize".to_string()),
            ExprKind::Str(_) => Ok("ro<u8>".to_string()),
            ExprKind::Var(name) => self.env.get(name).map(|b| b.ty.clone()).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    expr.line,
                    format!("undefined variable `{name}`"),
                )
            }),
            ExprKind::Cast(dst, _) => Ok(dst.clone()),
            ExprKind::Idx(s, _) => {
                let sty = self.infer_type(s, None)?;
                let (_, elem) = parse_slice_type(&sty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        expr.line,
                        format!("cannot index non-slice `{sty}`"),
                    )
                })?;
                Ok(elem.to_string())
            }
            ExprKind::Neg(inner) => {
                if matches!(inner.kind, ExprKind::Int(_)) {
                    Ok(hint.filter(|h| is_int_type(h)).unwrap_or("i64").to_string())
                } else {
                    self.infer_type(inner, hint)
                }
            }
            ExprKind::Sel(_, t, _) => self.infer_type(t, hint),
            ExprKind::Method(_, mname, _) => match mname.as_str() {
                "at" | "at_ci" | "swap" => Ok("bool".to_string()),
                "put" => Ok("usize".to_string()),
                _ => Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    expr.line,
                    format!("unknown built-in method `.{mname}`"),
                )),
            },
            ExprKind::ArenaAlloc(elem, _, _) => Ok(format!("mut<{elem}>")),
            ExprKind::OkVal(_) | ExprKind::ErrVal(_) => {
                Ok(hint.unwrap_or(&self.ret_ty).to_string())
            }
            ExprKind::Try(inner) => {
                let rty = self.infer_type(inner, None)?;
                let (ok_t, _) = parse_res_type(&rty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        expr.line,
                        format!("postfix `?` requires `res<T, E>`, got `{rty}`"),
                    )
                })?;
                Ok(ok_t.to_string())
            }
            ExprKind::Bin(op, a, b) => {
                if matches!(
                    op.as_str(),
                    "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
                ) {
                    return Ok("bool".to_string());
                }
                let a_lit = matches!(
                    a.kind,
                    ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Char(_)
                );
                let b_lit = matches!(
                    b.kind,
                    ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Char(_)
                );
                if !a_lit {
                    return self.infer_type(a, hint);
                }
                if !b_lit {
                    return self.infer_type(b, hint);
                }
                if matches!(a.kind, ExprKind::Char(_)) || matches!(b.kind, ExprKind::Char(_)) {
                    return Ok("u8".to_string());
                }
                if matches!(a.kind, ExprKind::Float(_)) || matches!(b.kind, ExprKind::Float(_)) {
                    return Ok(hint
                        .filter(|h| is_float_type(h))
                        .unwrap_or("f32")
                        .to_string());
                }
                Ok(hint.unwrap_or("usize").to_string())
            }
            ExprKind::Call(name, args) => {
                if name == "__noesis_str_from_lit" {
                    return Ok("i64".to_string());
                }
                if (name == "min" || name == "max") && !args.is_empty() {
                    return self.infer_type(&args[0], hint);
                }
                if name == "fma" && !args.is_empty() {
                    return self.infer_type(&args[0], hint.or(Some("f32")));
                }
                if let Some(sig) = self.fn_sigs.get(name) {
                    return Ok(sig.ret.clone());
                }
                Ok(hint.unwrap_or("usize").to_string())
            }
            ExprKind::Reduce { iv, body, .. } => {
                let prev = self.env.insert(
                    iv.clone(),
                    Binding {
                        reg: "%_iv".to_string(),
                        ty: "usize".to_string(),
                        is_var: false,
                    },
                );
                let bt = self.infer_type(body, hint);
                match prev {
                    Some(b) => {
                        self.env.insert(iv.clone(), b);
                    }
                    None => {
                        self.env.remove(iv);
                    }
                }
                let bt = bt?;
                Ok(hint.map(|s| s.to_string()).unwrap_or(bt))
            }
        }
    }

    fn lower_expr(
        &mut self,
        expr: &Expr,
        hint: Option<&str>,
    ) -> Result<(String, String), FrontendError> {
        let line = expr.line;
        match &expr.kind {
            ExprKind::Int(v) => {
                let ty = hint.filter(|h| is_int_type(h)).unwrap_or("usize");
                Ok((v.to_string(), ty.to_string()))
            }
            ExprKind::Char(b) => {
                let ty = hint.filter(|h| is_int_type(h)).unwrap_or("u8");
                Ok((b.to_string(), ty.to_string()))
            }
            ExprKind::Float(s) => {
                let ty = hint.filter(|h| is_float_type(h)).unwrap_or("f32");
                Ok((s.clone(), ty.to_string()))
            }
            ExprKind::Bool(b) => Ok((
                if *b { "true" } else { "false" }.to_string(),
                "bool".to_string(),
            )),
            ExprKind::Var(name) => {
                let b = self.env.get(name).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::UnknownSymbol,
                        line,
                        format!("undefined variable `{name}`"),
                    )
                })?;
                Ok((b.reg.clone(), b.ty.clone()))
            }
            ExprKind::Len(s) => {
                let (sr, _) = self.lower_expr(s, None)?;
                let r = self.get_len(&sr, line);
                Ok((r, "usize".to_string()))
            }
            ExprKind::Idx(s, idx) => {
                let (sr, sty) = self.lower_expr(s, None)?;
                let (_, elem_ty) = parse_slice_type(&sty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("cannot index non-slice `{sty}`"),
                    )
                })?;
                let elem_ty = elem_ty.to_string();
                let (ir, _) = self.lower_expr(idx, Some("usize"))?;
                let key = (sr.clone(), ir.clone());
                if let Some(ref cache) = self.reduce_ld_cache {
                    if let Some(cached) = cache.get(&key) {
                        return Ok((cached.clone(), elem_ty));
                    }
                }
                let r = self.fresh();
                self.emit(format!("{r}:{elem_ty} = ld {sr} {ir}"), line);
                if let Some(ref mut cache) = self.reduce_ld_cache {
                    cache.insert(key, r.clone());
                }
                Ok((r, elem_ty))
            }
            ExprKind::Cast(dst_ty, inner) => {
                // Fold literal casts (`u8(123)` -> `123`, `f32(2.0)` -> `2.0`) directly
                if is_int_type(dst_ty) {
                    match &inner.kind {
                        ExprKind::Int(v) => return Ok((v.to_string(), dst_ty.clone())),
                        ExprKind::Char(b) => return Ok((b.to_string(), dst_ty.clone())),
                        _ => {}
                    }
                }
                if is_float_type(dst_ty) {
                    if let ExprKind::Float(s) = &inner.kind {
                        return Ok((s.clone(), dst_ty.clone()));
                    }
                }
                let (sr, sty) = self.lower_expr(inner, None)?;
                if sty == *dst_ty {
                    return Ok((sr, dst_ty.clone()));
                }
                let r = self.fresh();
                self.emit(format!("{r}:{dst_ty} = cast {dst_ty} {sr}"), line);
                Ok((r, dst_ty.clone()))
            }
            ExprKind::Not(inner) => {
                let (sr, _) = self.lower_expr(inner, Some("bool"))?;
                let r = self.fresh();
                self.emit(format!("{r}:bool = not {sr}"), line);
                Ok((r, "bool".to_string()))
            }
            ExprKind::Neg(inner) => {
                if let ExprKind::Float(s) = &inner.kind {
                    let ty = hint.filter(|h| is_float_type(h)).unwrap_or("f32");
                    return Ok((format!("-{s}"), ty.to_string()));
                }
                if let ExprKind::Int(v) = &inner.kind {
                    let ty = hint.filter(|h| is_int_type(h)).unwrap_or("i64");
                    return Ok((format!("-{v}"), ty.to_string()));
                }
                let (sr, sty) = self.lower_expr(inner, hint)?;
                let r = self.fresh();
                self.emit(format!("{r}:{sty} = neg {sr}"), line);
                Ok((r, sty))
            }
            ExprKind::Sel(c, t, f) => {
                let (rc, _) = self.lower_expr(c, Some("bool"))?;
                let t_hint = match hint {
                    Some(h) => h.to_string(),
                    None => self.infer_type(t, None)?,
                };
                let (rt, tt) = self.lower_expr(t, Some(&t_hint))?;
                let (rf, _) = self.lower_expr(f, Some(&tt))?;
                let r = self.fresh();
                self.emit(format!("{r}:{tt} = sel {rc} {rt} {rf}"), line);
                Ok((r, tt))
            }
            ExprKind::OkVal(inner) | ExprKind::ErrVal(inner) => {
                let is_ok = matches!(expr.kind, ExprKind::OkVal(_));
                let res_ty = hint.unwrap_or(&self.ret_ty).to_string();
                let (ok_t, err_t) = parse_res_type(&res_ty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("`ok`/`err` requires `res<T, E>` context, got `{res_ty}`"),
                    )
                })?;
                let val_hint = if is_ok { ok_t } else { err_t }.to_string();
                let (rv, _) = self.lower_expr(inner, Some(&val_hint))?;
                let r = self.fresh();
                let kw = if is_ok { "ok" } else { "err" };
                self.emit(format!("{r}:{res_ty} = {kw} {rv}"), line);
                Ok((r, res_ty))
            }
            ExprKind::Try(inner) => {
                let (rv, rty) = self.lower_expr(inner, None)?;
                let (ok_t, _) = parse_res_type(&rty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("postfix `?` requires `res<T, E>`, got `{rty}`"),
                    )
                })?;
                let ok_t = ok_t.to_string();
                let r = self.fresh();
                self.emit(format!("try_ret {r}:{ok_t} {rv}"), line);
                Ok((r, ok_t))
            }
            ExprKind::Method(recv, mname, args) => self.lower_method(recv, mname, args, line),
            ExprKind::Bin(op, a, b) => {
                if op == "&&" || op == "||" {
                    let (ra, _) = self.lower_expr(a, Some("bool"))?;
                    let (rb, _) = self.lower_expr(b, Some("bool"))?;
                    let r = self.fresh();
                    let opc = if op == "&&" { "and" } else { "or" };
                    self.emit(format!("{r}:bool = {opc} {ra} {rb}"), line);
                    return Ok((r, "bool".to_string()));
                }
                if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
                    let a_lit = matches!(
                        a.kind,
                        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Char(_)
                    );
                    let b_lit = matches!(
                        b.kind,
                        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Char(_)
                    );
                    let cmp_ty = if !a_lit {
                        self.infer_type(a, None)?
                    } else if !b_lit {
                        self.infer_type(b, None)?
                    } else if matches!(a.kind, ExprKind::Char(_))
                        || matches!(b.kind, ExprKind::Char(_))
                    {
                        "u8".to_string()
                    } else {
                        "usize".to_string()
                    };
                    let (ra, ta) = self.lower_expr(a, Some(&cmp_ty))?;
                    let (rb, _) = self.lower_expr(b, Some(&ta))?;
                    let opc = match op.as_str() {
                        "==" => "eq",
                        "!=" => "ne",
                        "<" => "lt",
                        "<=" => "le",
                        ">" => "gt",
                        ">=" => "ge",
                        _ => unreachable!(),
                    };
                    let r = self.fresh();
                    self.emit(format!("{r}:bool = {opc} {ra} {rb}"), line);
                    return Ok((r, "bool".to_string()));
                }
                let op_ty = self.infer_type(expr, hint)?;
                let (ra, ta) = self.lower_expr(a, Some(&op_ty))?;
                let (rb, _) = self.lower_expr(b, Some(&ta))?;
                let opc = match op.as_str() {
                    "+" => "add",
                    "-" => "sub",
                    "*" => "mul",
                    "*?" => "mul_checked",
                    "/" => "div",
                    "%" => "rem",
                    "&" => "and",
                    "|" => "or",
                    "^" => "xor",
                    "<<" => "shl",
                    ">>" => "shr",
                    other => {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!("unsupported binary op `{other}`"),
                        ))
                    }
                };
                let r = self.fresh();
                self.emit(format!("{r}:{ta} = {opc} {ra} {rb}"), line);
                Ok((r, ta))
            }
            ExprKind::Call(name, args) => {
                if name == "__noesis_str_from_lit" {
                    if args.len() != 1 {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            "`__noesis_str_from_lit` expects 1 string literal argument",
                        ));
                    }
                    let bs = match &args[0].kind {
                        ExprKind::Str(bs) => bs.clone(),
                        _ => {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                line,
                                "`__noesis_str_from_lit` requires a string literal argument",
                            ));
                        }
                    };
                    if bs.is_empty() {
                        let r = self.fresh();
                        self.emit(format!("{r}:i64 = call noesis_str_empty"), line);
                        return Ok((r, "i64".to_string()));
                    }
                    let len = bs.len();
                    let r_own = self.fresh();
                    let r_mut = self.fresh();
                    let r_ro = self.fresh();
                    let r_str = self.fresh();
                    self.emit(format!("own_alloc {r_own}:own<u8> {len}"), line);
                    self.emit(format!("own_mut {r_mut}:mut<u8> {r_own}"), line);
                    for (idx, &b) in bs.iter().enumerate() {
                        self.emit(format!("st {r_mut} {idx} {b}"), line);
                    }
                    self.emit(format!("own_ro {r_ro}:ro<u8> {r_own}"), line);
                    self.emit(format!("{r_str}:i64 = call noesis_str_new {r_ro}"), line);
                    self.emit(format!("own_free {r_own}"), line);
                    return Ok((r_str, "i64".to_string()));
                }
                if (name == "min" || name == "max") && args.len() == 2 {
                    let ty = self.infer_type(&args[0], hint)?;
                    let (r0, ty) = self.lower_expr(&args[0], Some(&ty))?;
                    let (r1, _) = self.lower_expr(&args[1], Some(&ty))?;
                    let r = self.fresh();
                    self.emit(format!("{r}:{ty} = {name} {r0} {r1}"), line);
                    return Ok((r, ty));
                }
                if name == "fma" && args.len() == 3 {
                    let ty = self.infer_type(&args[0], hint.or(Some("f32")))?;
                    let (r0, ty) = self.lower_expr(&args[0], Some(&ty))?;
                    let (r1, _) = self.lower_expr(&args[1], Some(&ty))?;
                    let (r2, _) = self.lower_expr(&args[2], Some(&ty))?;
                    let r = self.fresh();
                    self.emit(format!("{r}:{ty} = fma {r0} {r1} {r2}"), line);
                    return Ok((r, ty));
                }
                let sig = self.fn_sigs.get(name);
                let mut rargs = Vec::with_capacity(args.len());
                for (idx, a) in args.iter().enumerate() {
                    let ph = sig.and_then(|s| s.params.get(idx)).map(|s| s.as_str());
                    let (ra, _) = self.lower_expr(a, ph)?;
                    rargs.push(ra);
                }
                let rty = sig
                    .map(|s| s.ret.clone())
                    .or_else(|| hint.map(|h| h.to_string()))
                    .unwrap_or_else(|| "void".to_string());
                let arg_str = rargs.join(" ");
                if rty == "void" {
                    if arg_str.is_empty() {
                        self.emit(format!("call {name}"), line);
                    } else {
                        self.emit(format!("call {name} {arg_str}"), line);
                    }
                    Ok((String::new(), "void".to_string()))
                } else {
                    let r = self.fresh();
                    if arg_str.is_empty() {
                        self.emit(format!("{r}:{rty} = call {name}"), line);
                    } else {
                        self.emit(format!("{r}:{rty} = call {name} {arg_str}"), line);
                    }
                    Ok((r, rty))
                }
            }
            ExprKind::Reduce { op, iv, hi, body } => {
                let (rhi, _) = self.lower_expr(hi, Some("usize"))?;
                let acc_ty = self.infer_type(expr, hint)?;
                let init = if is_float_type(&acc_ty) { "0.0" } else { "0" };
                let opc = match op.as_str() {
                    "sum" => "reduce_add",
                    "rmax" => "reduce_max",
                    "rmin" => "reduce_min",
                    "rxor" => "reduce_xor",
                    _ => unreachable!(),
                };
                let dst = self.fresh();
                let iv_reg = self.fresh();
                self.emit(
                    format!("{dst}:{acc_ty} = {opc} {init} {rhi} {iv_reg}"),
                    line,
                );
                let prev_env = self.env.insert(
                    iv.clone(),
                    Binding {
                        reg: iv_reg,
                        ty: "usize".to_string(),
                        is_var: false,
                    },
                );
                let prev_cache = self.reduce_ld_cache.replace(HashMap::new());
                self.indent += 2;
                let rb_res = self.lower_expr(body, Some(&acc_ty));
                self.reduce_ld_cache = prev_cache;
                let (mut rb, _) = rb_res?;
                if !rb.starts_with('%') {
                    let rtmp = self.fresh();
                    if is_float_type(&acc_ty) {
                        self.emit(format!("{rtmp}:{acc_ty} = add {rb} 0.0"), line);
                    } else {
                        self.emit(format!("{rtmp}:{acc_ty} = add {rb} 0"), line);
                    }
                    rb = rtmp;
                }
                self.emit(format!("yield {rb}"), line);
                self.indent -= 2;
                match prev_env {
                    Some(b) => {
                        self.env.insert(iv.clone(), b);
                    }
                    None => {
                        self.env.remove(iv);
                    }
                }
                Ok((dst, acc_ty))
            }
            ExprKind::Str(_) => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                "string literals are only valid as arguments to `.at`, `.at_ci`, or `.put`",
            )),
            ExprKind::ArenaAlloc(_, _, _) => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                "`arena_alloc<T>(ar, n)` must be bound with `let buf = arena_alloc<T>(ar, n)`",
            )),
        }
    }

    fn lower_method(
        &mut self,
        recv: &Expr,
        mname: &str,
        args: &[Expr],
        line: usize,
    ) -> Result<(String, String), FrontendError> {
        let (sr, sty) = self.lower_expr(recv, None)?;
        match mname {
            "at" | "at_ci" => {
                let ci = mname == "at_ci";
                if args.len() != 2 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("`.{mname}(pos, \"lit\")` requires 2 arguments"),
                    ));
                }
                let pat = match &args[1].kind {
                    ExprKind::Str(bs) => bs.clone(),
                    _ => {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!("`.{mname}(pos, \"lit\")` requires a string literal"),
                        ))
                    }
                };
                let (rpos, _) = self.lower_expr(&args[0], Some("usize"))?;
                let rlen = self.get_len(&sr, line);
                let vok = self.fresh();
                self.emit(format!("var {vok}:bool = false"), line);
                let n = pat.len();
                if n == 0 {
                    self.emit(format!("set {vok} = true"), line);
                    return Ok((vok, "bool".to_string()));
                }
                let rc1 = self.fresh();
                self.emit(format!("{rc1}:bool = le {n} {rlen}"), line);
                self.emit(format!("if_cond {rc1}"), line);
                self.indent += 2;
                let rlim = self.fresh();
                self.emit(format!("{rlim}:usize = sub {rlen} {n}"), line);
                let rc2 = self.fresh();
                self.emit(format!("{rc2}:bool = le {rpos} {rlim}"), line);
                self.emit(format!("if_cond {rc2}"), line);
                self.indent += 2;
                let acc = self.fresh();
                self.emit(format!("var {acc}:bool = true"), line);
                for (k, &bval) in pat.iter().enumerate() {
                    let ridx = if k == 0 {
                        rpos.clone()
                    } else {
                        let tmp = self.fresh();
                        self.emit(format!("{tmp}:usize = add {rpos} {k}"), line);
                        tmp
                    };
                    let rb = self.fresh();
                    self.emit(format!("{rb}:u8 = ld {sr} {ridx}"), line);
                    let req = if ci && bval.is_ascii_alphabetic() {
                        let lower_b = bval | 32;
                        let rl = self.fresh();
                        self.emit(format!("{rl}:u8 = or {rb} 32"), line);
                        let q = self.fresh();
                        self.emit(format!("{q}:bool = eq {rl} {lower_b}"), line);
                        q
                    } else {
                        let q = self.fresh();
                        self.emit(format!("{q}:bool = eq {rb} {bval}"), line);
                        q
                    };
                    let rn = self.fresh();
                    self.emit(format!("{rn}:bool = and {acc} {req}"), line);
                    self.emit(format!("set {acc} = {rn}"), line);
                }
                self.emit(format!("set {vok} = {acc}"), line);
                self.indent -= 2;
                self.emit("end".to_string(), line);
                self.indent -= 2;
                self.emit("end".to_string(), line);
                Ok((vok, "bool".to_string()))
            }
            "put" => {
                if args.len() != 2 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        "`.put(pos, \"lit\")` requires 2 arguments",
                    ));
                }
                let (is_mut, elem) = parse_slice_type(&sty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("`.put(...)` requires `mut<u8>`, got `{sty}`"),
                    )
                })?;
                if !is_mut || elem != "u8" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("`.put(...)` requires `mut<u8>`, got `{sty}`"),
                    ));
                }
                let pat = match &args[1].kind {
                    ExprKind::Str(bs) => bs.clone(),
                    _ => {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            "`.put(pos, \"lit\")` requires a string literal",
                        ))
                    }
                };
                let (rpos, _) = self.lower_expr(&args[0], Some("usize"))?;
                let rlen = self.get_len(&sr, line);
                let vnew = self.fresh();
                self.emit(format!("var {vnew}:usize = {rpos}"), line);
                let n = pat.len();
                if n == 0 {
                    return Ok((vnew, "usize".to_string()));
                }
                let rc1 = self.fresh();
                self.emit(format!("{rc1}:bool = le {n} {rlen}"), line);
                self.emit(format!("if_cond {rc1}"), line);
                self.indent += 2;
                let rlim = self.fresh();
                self.emit(format!("{rlim}:usize = sub {rlen} {n}"), line);
                let rc2 = self.fresh();
                self.emit(format!("{rc2}:bool = le {rpos} {rlim}"), line);
                self.emit(format!("if_cond {rc2}"), line);
                self.indent += 2;
                for (k, &bval) in pat.iter().enumerate() {
                    let ridx = if k == 0 {
                        rpos.clone()
                    } else {
                        let tmp = self.fresh();
                        self.emit(format!("{tmp}:usize = add {rpos} {k}"), line);
                        tmp
                    };
                    self.emit(format!("st {sr} {ridx} {bval}"), line);
                }
                let rend = self.fresh();
                self.emit(format!("{rend}:usize = add {rpos} {n}"), line);
                self.emit(format!("set {vnew} = {rend}"), line);
                self.indent -= 2;
                self.emit("end".to_string(), line);
                self.indent -= 2;
                self.emit("end".to_string(), line);
                Ok((vnew, "usize".to_string()))
            }
            "swap" => {
                if args.len() != 2 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        "`.swap(i, j)` requires 2 arguments",
                    ));
                }
                let (is_mut, elem) = parse_slice_type(&sty).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("`.swap(i, j)` requires `mut<T>`, got `{sty}`"),
                    )
                })?;
                if !is_mut {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        format!("`.swap(i, j)` requires `mut<T>`, got `{sty}`"),
                    ));
                }
                let elem = elem.to_string();
                let (ri, _) = self.lower_expr(&args[0], Some("usize"))?;
                let (rj, _) = self.lower_expr(&args[1], Some("usize"))?;
                let rlen = self.get_len(&sr, line);
                let vok = self.fresh();
                self.emit(format!("var {vok}:bool = false"), line);
                let ci = self.fresh();
                self.emit(format!("{ci}:bool = lt {ri} {rlen}"), line);
                self.emit(format!("if_cond {ci}"), line);
                self.indent += 2;
                let cj = self.fresh();
                self.emit(format!("{cj}:bool = lt {rj} {rlen}"), line);
                self.emit(format!("if_cond {cj}"), line);
                self.indent += 2;
                let va = self.fresh();
                let vb = self.fresh();
                self.emit(format!("{va}:{elem} = ld {sr} {ri}"), line);
                self.emit(format!("{vb}:{elem} = ld {sr} {rj}"), line);
                self.emit(format!("st {sr} {ri} {vb}"), line);
                self.emit(format!("st {sr} {rj} {va}"), line);
                self.emit(format!("set {vok} = true"), line);
                self.indent -= 2;
                self.emit("end".to_string(), line);
                self.indent -= 2;
                self.emit("end".to_string(), line);
                Ok((vok, "bool".to_string()))
            }
            _ => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                format!("unknown built-in method `.{mname}`"),
            )),
        }
    }
}

#[cfg(test)]
mod raii_origin_tests {
    use super::*;

    #[test]
    fn m13_raii_composition_rejects_missing_origin() {
        let origins = [Some(5), None, Some(0)];
        for line in [0, 2, 3, 4] {
            let output = N3LowerOutput {
                n2_source: "!N2\n".into(),
                line_map: vec![line],
            };
            let error = compose_raii_origins(Ok(output), &origins, 5).unwrap_err();
            assert_eq!(error.line, None);
            assert!(error.message.contains("inconsistent"));
        }
        for (line, inconsistent) in [(2, false), (4, true)] {
            let input =
                FrontendError::at_line(FrontendErrorKind::ParseError, line, "parse failure");
            let error = compose_raii_origins(Err(input), &origins, 5).unwrap_err();
            assert_eq!(error.line, None);
            assert_eq!(error.message.contains("inconsistent"), inconsistent);
        }
    }
}
