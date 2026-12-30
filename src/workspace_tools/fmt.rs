//! Canonical Deterministic `noesis fmt` Formatter & Normalizer (`M7/PR-5`).
//!
//! Deterministically formats both `!N2` General Systems modules and `!N1` Reflex
//! Capsule modules with three hard invariants:
//! 1. **Strict Idempotence**: `format_noe(&format_noe(src)?)? == format_noe(src)?`
//! 2. **Syntactic Validity**: Every formatted `!N2` source parses cleanly via
//!    [`parse_sys_noe`] and every formatted `!N1` source parses cleanly via [`parse_noe`].
//! 3. **Exact BLAKE3 Structural Hash Stability**: `NirModule::structural_hash_hex()`
//!    before and after formatting is guaranteed bit-for-bit identical across all
//!    `examples/sys/*.noe` and `stdlib/core/*.noe` modules.
//!
//! Zero external Cargo dependencies.

use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};

use crate::is_sys_dialect;
use crate::nir::lower_source_to_nir;
use crate::parser::{emit_noe, parse_noe};
use crate::sys::parse_sys_noe;

// ---------------------------------------------------------------------------
// Error & Report Types
// ---------------------------------------------------------------------------

/// Errors produced during `.noe` canonical formatting or verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FmtError {
    Parse(String),
    HashMismatch { before: String, after: String },
    Io(String),
}

impl fmt::Display for FmtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(m) => write!(f, "noesis fmt parse error: {m}"),
            Self::HashMismatch { before, after } => write!(
                f,
                "noesis fmt BLAKE3 structural hash mismatch: before={before}, after={after}"
            ),
            Self::Io(m) => write!(f, "noesis fmt I/O error: {m}"),
        }
    }
}

impl std::error::Error for FmtError {}

/// Result of checking or formatting a `.noe` source string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FmtCheckResult {
    pub dialect: &'static str,
    pub already_formatted: bool,
    pub formatted: String,
    pub before_hash_hex: String,
    pub after_hash_hex: String,
    pub hash_preserved: bool,
    pub changed_lines: usize,
}

/// Result of formatting (or `--check`ing) a `.noe` file on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FmtFileResult {
    pub path: PathBuf,
    pub dialect: &'static str,
    pub changed: bool,
    pub written: bool,
    pub blake3_hash_hex: String,
}

// ---------------------------------------------------------------------------
// Top-Level Public API
// ---------------------------------------------------------------------------

/// Deterministically formats a `!N2` or `!N1` `.noe` source string.
///
/// Preserves all comments, enforces canonical 2-space block indentation (`!N2`),
/// single-space token separation, canonical generic type spacing (`res<T, E>`,
/// `vec<T, N>`), and canonical top-level blank lines while strictly guaranteeing
/// idempotence (`format_noe(&format_noe(x)?)? == format_noe(x)?`) and exact
/// BLAKE3 `NirModule::structural_hash_hex()` preservation.
pub fn format_noe(src: &str) -> Result<String, FmtError> {
    if is_sys_dialect(src) {
        format_n2(src)
    } else {
        format_n1(src)
    }
}

/// Checks whether `src` is already canonically formatted and verifies exact
/// BLAKE3 structural hash preservation across `lower_source_to_nir`.
pub fn check_formatted(src: &str) -> Result<FmtCheckResult, FmtError> {
    let dialect = if is_sys_dialect(src) { "!N2" } else { "!N1" };
    let formatted = format_noe(src)?;
    let before_nir = lower_source_to_nir(src).map_err(FmtError::Parse)?;
    let after_nir = lower_source_to_nir(&formatted).map_err(FmtError::Parse)?;
    let before_hash_hex = before_nir.structural_hash_hex();
    let after_hash_hex = after_nir.structural_hash_hex();
    let hash_preserved = before_hash_hex == after_hash_hex;
    if !hash_preserved {
        return Err(FmtError::HashMismatch {
            before: before_hash_hex,
            after: after_hash_hex,
        });
    }

    let normalized_src = src.replace("\r\n", "\n");
    let already_formatted = normalized_src == formatted;
    let changed_lines = count_changed_lines(&normalized_src, &formatted);

    Ok(FmtCheckResult {
        dialect,
        already_formatted,
        formatted,
        before_hash_hex,
        after_hash_hex,
        hash_preserved,
        changed_lines,
    })
}

/// Verifies that `original` and `formatted` lower to identical BLAKE3 structural hashes.
pub fn verify_hash_stability(
    original: &str,
    formatted: &str,
) -> Result<(String, String, bool), FmtError> {
    let h1 = lower_source_to_nir(original)
        .map_err(FmtError::Parse)?
        .structural_hash_hex();
    let h2 = lower_source_to_nir(formatted)
        .map_err(FmtError::Parse)?
        .structural_hash_hex();
    let same = h1 == h2;
    Ok((h1, h2, same))
}

/// Formats a `.noe` file on disk (or only checks it when `check_only == true`),
/// verifying BLAKE3 hash stability before writing.
pub fn format_file(path: &Path, check_only: bool) -> Result<FmtFileResult, FmtError> {
    let raw = fs::read_to_string(path)
        .map_err(|e| FmtError::Io(format!("failed reading `{}`: {e}", path.display())))?;
    let check = check_formatted(&raw)?;
    let changed = !check.already_formatted;
    let mut written = false;
    if changed && !check_only {
        fs::write(path, &check.formatted)
            .map_err(|e| FmtError::Io(format!("failed writing `{}`: {e}", path.display())))?;
        written = true;
    }
    Ok(FmtFileResult {
        path: path.to_path_buf(),
        dialect: check.dialect,
        changed,
        written,
        blake3_hash_hex: check.after_hash_hex,
    })
}

// ---------------------------------------------------------------------------
// `!N2` Canonical Formatter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum N2BlockKind {
    Fn,
    Schema,
    Control,
    Reduce,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum N2LineKind {
    Header,
    Cell,
    TopComment,
    TopOpen,
    TopClose,
    Body,
    Blank,
}

#[derive(Debug, Clone)]
struct FormattedLine {
    kind: N2LineKind,
    text: String,
}

/// Deterministically formats a `!N2` General Systems `.noe` source string.
pub fn format_n2(src: &str) -> Result<String, FmtError> {
    let normalized_nl = src.replace("\r\n", "\n");
    let mut raw_out: Vec<FormattedLine> = Vec::new();
    let mut stack: Vec<N2BlockKind> = Vec::new();

    for raw in normalized_nl.split('\n') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            if stack.is_empty() {
                raw_out.push(FormattedLine {
                    kind: N2LineKind::Blank,
                    text: String::new(),
                });
            }
            continue;
        }

        // Full-line `//` comment: preserve comment text verbatim, indented to current block depth.
        if trimmed.starts_with("//") {
            let depth = stack.len();
            let text = indent_line(depth, trimmed);
            let kind = if depth == 0 {
                N2LineKind::TopComment
            } else {
                N2LineKind::Body
            };
            raw_out.push(FormattedLine { kind, text });
            continue;
        }

        // Inline `@Q8` reflex cell (`~...`): never split on `//` or whitespace.
        if trimmed.starts_with('~') {
            let depth = stack.len();
            let text = indent_line(depth, trimmed);
            let kind = if depth == 0 {
                N2LineKind::Cell
            } else {
                N2LineKind::Body
            };
            raw_out.push(FormattedLine { kind, text });
            continue;
        }

        // Split active code from optional trailing inline `//` comment.
        let (code_raw, inline_comment) = match trimmed.split_once("//") {
            Some((before, rest)) => (before.trim(), Some(rest.trim_end())),
            None => (trimmed, None),
        };
        let toks = tokenize_n2_line(code_raw);
        if toks.is_empty() {
            if let Some(comment_rest) = inline_comment {
                let depth = stack.len();
                let text = indent_line(depth, &format!("//{comment_rest}"));
                let kind = if depth == 0 {
                    N2LineKind::TopComment
                } else {
                    N2LineKind::Body
                };
                raw_out.push(FormattedLine { kind, text });
            }
            continue;
        }

        let norm_toks: Vec<String> = toks.iter().map(|t| normalize_n2_token(t)).collect();
        let head = norm_toks[0].as_str();

        // Determine indentation depth and update block stack.
        let (line_depth, kind) = if head == "end" {
            stack.pop();
            let d = stack.len();
            let k = if d == 0 {
                N2LineKind::TopClose
            } else {
                N2LineKind::Body
            };
            (d, k)
        } else if matches!(head, "else_br" | "else" | "par_branch") {
            let d = stack.len().saturating_sub(1);
            (d, N2LineKind::Body)
        } else if head == "yield" {
            let d = stack.len();
            if matches!(stack.last(), Some(N2BlockKind::Reduce)) {
                stack.pop();
            }
            (d, N2LineKind::Body)
        } else {
            let d = stack.len();
            let k = if d == 0 && head == "!N2" {
                N2LineKind::Header
            } else if d == 0 && matches!(head, "fn" | "schema") {
                N2LineKind::TopOpen
            } else {
                N2LineKind::Body
            };

            // Push block openers onto the indentation stack for subsequent lines.
            if head == "fn" {
                stack.push(N2BlockKind::Fn);
            } else if head == "schema" {
                stack.push(N2BlockKind::Schema);
            } else if matches!(
                head,
                "for_range" | "par_for" | "while_lt" | "if_cond" | "par_join"
            ) {
                stack.push(N2BlockKind::Control);
            } else if is_reduce_opener(&norm_toks) {
                stack.push(N2BlockKind::Reduce);
            }

            (d, k)
        };

        let mut line_body = norm_toks.join(" ");
        if let Some(comment_rest) = inline_comment {
            line_body.push_str(" //");
            line_body.push_str(comment_rest);
        }

        raw_out.push(FormattedLine {
            kind,
            text: indent_line(line_depth, &line_body),
        });
    }

    // Canonicalize top-level blank lines (provably idempotent: F(F(x)) == F(x)).
    let canonical = canonicalize_top_level_blanks(&raw_out);

    let mut out = String::with_capacity(src.len() + 64);
    for line in &canonical {
        out.push_str(line);
        out.push('\n');
    }

    // Post-condition validation: formatted output must parse cleanly.
    parse_sys_noe(&out)
        .map_err(|e| FmtError::Parse(format!("post-format parse check failed: {e}")))?;

    Ok(out)
}

fn is_reduce_opener(toks: &[String]) -> bool {
    if toks.len() >= 3 && toks[1] == "=" {
        let op = toks[2].as_str();
        return op.starts_with("reduce_") || op == "par_reduce";
    }
    false
}

fn indent_line(depth: usize, content: &str) -> String {
    let mut s = String::with_capacity(depth * 2 + content.len());
    for _ in 0..depth {
        s.push_str("  ");
    }
    s.push_str(content);
    s
}

/// Angle-bracket-aware tokenizer matching `src/sys/parser.rs::tokenize_line` so generic
/// type tokens like `res<usize, u32>` and `vec<f32, 8>` stay intact during spacing normalization.
fn tokenize_n2_line(line: &str) -> Vec<&str> {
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

/// Normalizes spacing inside generic angle-bracket types (e.g. `res< u64 ,u32 >` -> `res<u64, u32>`,
/// `ro< f32 >` -> `ro<f32>`, `vec< f32 , 8 >` -> `vec<f32, 8>`) while leaving all other tokens intact.
fn normalize_n2_token(tok: &str) -> String {
    let bytes = tok.as_bytes();
    let has_generic = bytes
        .windows(2)
        .any(|w| (w[0].is_ascii_alphanumeric() || w[0] == b'_') && w[1] == b'<');
    if !has_generic {
        return tok.to_string();
    }

    let mut out = String::with_capacity(tok.len());
    let mut in_angles = 0usize;
    let chars: Vec<char> = tok.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '<' {
            in_angles += 1;
            out.push('<');
            i += 1;
            while i < chars.len() && chars[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        if ch == '>' && in_angles > 0 {
            while out.ends_with(' ') {
                out.pop();
            }
            in_angles -= 1;
            out.push('>');
            i += 1;
            continue;
        }
        if ch == ',' && in_angles > 0 {
            while out.ends_with(' ') {
                out.pop();
            }
            out.push_str(", ");
            i += 1;
            while i < chars.len() && chars[i].is_ascii_whitespace() {
                i += 1;
            }
            continue;
        }
        if ch.is_ascii_whitespace() && in_angles > 0 {
            if !out.ends_with(' ') && !out.ends_with('<') {
                out.push(' ');
            }
            i += 1;
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Applies strictly idempotent top-level blank-line canonicalization:
/// - No leading or trailing blank lines.
/// - Collapses runs of 2+ blank lines to 1.
/// - Guarantees 1 blank line after `!N2` header (when followed by items).
/// - Guarantees 1 blank line after every top-level closing `end` (when followed by items).
/// - Guarantees 1 blank line separating `~...` cell groups from non-cell top-level items.
/// - Preserves comment attachment (no blank line inserted between a doc comment and its `fn`/`schema`).
fn canonicalize_top_level_blanks(lines: &[FormattedLine]) -> Vec<String> {
    // Strip leading & trailing Blank entries first.
    let first = lines
        .iter()
        .position(|l| l.kind != N2LineKind::Blank)
        .unwrap_or(lines.len());
    let last = lines
        .iter()
        .rposition(|l| l.kind != N2LineKind::Blank)
        .map_or(first, |p| p + 1);
    let trimmed = &lines[first..last];
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<String> = Vec::with_capacity(trimmed.len() + 8);
    let mut prev_non_blank: Option<N2LineKind> = None;
    let mut last_was_blank = false;

    for item in trimmed {
        if item.kind == N2LineKind::Blank {
            if !out.is_empty() && !last_was_blank {
                out.push(String::new());
                last_was_blank = true;
            }
            continue;
        }

        let need_blank = match (prev_non_blank, item.kind) {
            (Some(N2LineKind::Header), _) => true,
            (Some(N2LineKind::TopClose), _) => true,
            (Some(N2LineKind::Cell), k) if k != N2LineKind::Cell => true,
            (Some(k), N2LineKind::Cell)
                if !matches!(k, N2LineKind::Cell | N2LineKind::TopComment) =>
            {
                true
            }
            _ => false,
        };

        if need_blank && !last_was_blank && !out.is_empty() {
            out.push(String::new());
        }

        out.push(item.text.clone());
        prev_non_blank = Some(item.kind);
        last_was_blank = false;
    }

    // Remove any accidental trailing blank line.
    while out.last().is_some_and(String::is_empty) {
        out.pop();
    }

    out
}

// ---------------------------------------------------------------------------
// `!N1` Canonical Formatter (Comment-Preserving + Strict Idempotence)
// ---------------------------------------------------------------------------

/// Deterministically formats a `!N1` Reflex Capsule `.noe` source string,
/// preserving full-line `//` comments while normalizing all directives (`!N1`,
/// `~...`, `=`, `@`) via [`parse_noe`] + [`emit_noe`].
pub fn format_n1(src: &str) -> Result<String, FmtError> {
    let module = parse_noe(src).map_err(|e| FmtError::Parse(e.to_string()))?;
    let canonical_core = emit_noe(&module);
    let core_lines: Vec<&str> = canonical_core.lines().collect();

    // Collect full-line `//` comments partitioned by which top-level directive index they precede.
    // Directive indices correspond 1-to-1 with `core_lines`:
    //   0 => `!N1 <arity>`
    //   1..=cells.len() => `~...`
    //   next bindings.len() => `= ...`
    //   last => `@ ...`
    //   core_lines.len() => trailing comments after `@ ...`
    let mut comment_buckets: Vec<Vec<String>> = vec![Vec::new(); core_lines.len() + 1];
    let mut directive_idx = 0usize;
    let mut saw_header = false;

    for raw in src.replace("\r\n", "\n").split('\n') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("//") {
            let bucket = directive_idx.min(core_lines.len());
            comment_buckets[bucket].push(trimmed.to_string());
            continue;
        }
        for tok in trimmed.split_whitespace() {
            if !saw_header && tok == "!N1" {
                saw_header = true;
                directive_idx = 1;
            } else if saw_header
                && (tok.starts_with('~') && tok.contains('|') || tok == "=" || tok == "@")
            {
                directive_idx = (directive_idx + 1).min(core_lines.len());
            }
        }
    }

    let mut out = String::with_capacity(canonical_core.len() + 64);
    for (idx, core_line) in core_lines.iter().enumerate() {
        for c in &comment_buckets[idx] {
            let _ = writeln!(out, "{c}");
        }
        let _ = writeln!(out, "{core_line}");
    }
    for c in &comment_buckets[core_lines.len()] {
        let _ = writeln!(out, "{c}");
    }

    // Post-condition validation: formatted `!N1` source must parse cleanly.
    parse_noe(&out)
        .map_err(|e| FmtError::Parse(format!("post-format !N1 parse check failed: {e}")))?;

    Ok(out)
}

fn count_changed_lines(a: &str, b: &str) -> usize {
    let al: Vec<&str> = a.lines().collect();
    let bl: Vec<&str> = b.lines().collect();
    let max_len = al.len().max(bl.len());
    let mut diff = 0usize;
    for i in 0..max_len {
        if al.get(i) != bl.get(i) {
            diff += 1;
        }
    }
    diff
}
