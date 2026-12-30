//! Compile-Time Conditional Compilation (`cfg`) and Static `.rodata` Constants for `!N2`.
//!
//! Zero heap allocation, zero `unsafe`, zero runtime overhead:
//! - [`CfgEnv`] describes target `os`, `arch`, and enabled `features` (defaulting to the host
//!   via [`CfgEnv::host`]).
//! - [`strip_cfg_blocks`] evaluates `cfg <pred> ... [cfg_else ...] end` blocks per module
//!   BEFORE parsing/module resolution, stripping inactive branches cleanly while preserving
//!   original line numbers.
//! - [`lower_consts`] validates and lowers:
//!   - Scalar constants (`const PI:f64 = 3.141592653589793`, `pub const SCALE:f32 = 2.5`)
//!     via zero-cost compile-time inline substitution (including `[T; N]` array lengths).
//!   - Static `.rodata` tables (`const_table LUT:f32 = [1.0, 2.0, 4.0, 8.0]`) and static byte
//!     strings (`const_bytes MSG = "hello"`), accessed via `const_len NAME -> usize` and
//!     `const_ld NAME <idx> -> T` with compile-time constant OOB rejection and zero-allocation,
//!     branchless `sel` / binary-tree lookup lowering that LLVM `-O3` promotes to `.rodata`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::sys::ast::{is_valid_ident, ScalarType};
use crate::sys::frontend::{
    is_closure_opener, lex_frontend_lines, split_top_level_commas,
    strip_inline_comment_outside_strings, tokenize_frontend_line, validate_literal_for_scalar,
    FrontendError, FrontendErrorKind,
};

/// Compile-time target environment used to evaluate `cfg` conditional compilation guards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfgEnv {
    pub os: String,
    pub arch: String,
    pub features: BTreeSet<String>,
}

impl Default for CfgEnv {
    fn default() -> Self {
        Self::host()
    }
}

impl CfgEnv {
    /// Returns a [`CfgEnv`] populated with the current host target `os` and `arch` and no
    /// extra target features enabled.
    pub fn host() -> Self {
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            features: BTreeSet::new(),
        }
    }

    /// Constructs a [`CfgEnv`] for an explicit `(os, arch)` pair.
    pub fn new(os: impl Into<String>, arch: impl Into<String>) -> Self {
        Self {
            os: os.into(),
            arch: arch.into(),
            features: BTreeSet::new(),
        }
    }

    /// Overrides the target operating system name (e.g. `"linux"`, `"macos"`, `"windows"`).
    pub fn with_os(mut self, os: impl Into<String>) -> Self {
        self.os = os.into();
        self
    }

    /// Overrides the target CPU architecture name (e.g. `"x86_64"`, `"aarch64"`).
    pub fn with_arch(mut self, arch: impl Into<String>) -> Self {
        self.arch = arch.into();
        self
    }

    /// Enables a single compile-time feature flag (e.g. `"avx512"`, `"neon"`).
    pub fn with_feature(mut self, feature: impl Into<String>) -> Self {
        self.features.insert(feature.into());
        self
    }

    /// Enables multiple compile-time feature flags.
    pub fn with_features<I, S>(mut self, features: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for f in features {
            self.features.insert(f.into());
        }
        self
    }

    /// Returns `true` if `feature` is enabled in this environment.
    pub fn has_feature(&self, feature: &str) -> bool {
        self.features.contains(feature)
    }

    /// Evaluates a `cfg` predicate expression against this environment.
    ///
    /// Supported forms:
    /// - `os=linux` / `target_os=linux`
    /// - `arch=x86_64` / `target_arch=x86_64`
    /// - `feature=avx512`
    /// - `not <pred>` / `not(<pred>)`
    /// - `all(<p1>, <p2>, ...)` / `any(<p1>, <p2>, ...)`
    pub fn eval_predicate(&self, raw_expr: &str) -> Result<bool, String> {
        let mut s = raw_expr.trim();
        while s.starts_with('(') && s.ends_with(')') && has_matching_outer_parens(s) {
            s = s[1..s.len() - 1].trim();
        }
        if s.is_empty() {
            return Err("empty `cfg` predicate".to_string());
        }

        if let Some(inner) = strip_func_call(s, "not") {
            return Ok(!self.eval_predicate(inner)?);
        }
        if let Some(rest) = s
            .strip_prefix("not")
            .filter(|r| r.starts_with(char::is_whitespace))
        {
            return Ok(!self.eval_predicate(rest.trim())?);
        }
        if let Some(inner) = strip_func_call(s, "all") {
            let parts = split_top_level_commas(inner);
            if parts.is_empty() || parts.iter().any(|p| p.is_empty()) {
                return Err("`all(...)` requires at least one predicate".to_string());
            }
            for p in parts {
                if !self.eval_predicate(p)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        if let Some(inner) = strip_func_call(s, "any") {
            let parts = split_top_level_commas(inner);
            if parts.is_empty() || parts.iter().any(|p| p.is_empty()) {
                return Err("`any(...)` requires at least one predicate".to_string());
            }
            for p in parts {
                if self.eval_predicate(p)? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }

        let Some((key, raw_val)) = s.split_once('=') else {
            return Err(format!(
                "invalid `cfg` predicate `{s}` (expected `os=<v>`, `arch=<v>`, `feature=<v>`, `not <pred>`, `all(...)`, or `any(...)`)"
            ));
        };
        let key = key.trim();
        let val = raw_val
            .trim()
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .unwrap_or(raw_val.trim());
        if val.is_empty() {
            return Err(format!("empty value in `cfg` predicate `{s}`"));
        }
        match key {
            "os" | "target_os" => Ok(self.os == val),
            "arch" | "target_arch" => Ok(self.arch == val),
            "feature" => Ok(self.features.contains(val)),
            other => Err(format!(
                "unknown `cfg` key `{other}` (expected `os`, `arch`, or `feature`)"
            )),
        }
    }
}

fn has_matching_outer_parens(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'(' || bytes[bytes.len() - 1] != b')' {
        return false;
    }
    let mut depth = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            if depth == 0 {
                return false;
            }
            depth -= 1;
            if depth == 0 && i != bytes.len() - 1 {
                return false;
            }
        }
    }
    depth == 0
}

fn strip_func_call<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(name)?;
    if rest.starts_with('(') && rest.ends_with(')') && has_matching_outer_parens(rest) {
        Some(&rest[1..rest.len() - 1])
    } else {
        None
    }
}

#[derive(Debug, Clone)]
enum CfgBlockEntry {
    Interface,
    Normal,
    Cfg {
        parent_active: bool,
        cond: bool,
        active: bool,
        saw_else: bool,
        open_line: usize,
    },
}

/// Evaluates and strips all `cfg <pred> ... [cfg_else ...] end` blocks from `src` according to
/// `cfg`, preserving original line numbering by replacing stripped lines with blank lines.
pub fn strip_cfg_blocks(src: &str, cfg: &CfgEnv) -> Result<String, FrontendError> {
    let mut stack: Vec<CfgBlockEntry> = Vec::new();
    let mut out_lines: Vec<&str> = Vec::new();

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let is_active = stack.iter().rev().find_map(|e| match e {
            CfgBlockEntry::Cfg { active, .. } => Some(*active),
            _ => None,
        });
        let currently_active = is_active.unwrap_or(true);
        let in_interface = stack.iter().rev().find_map(|e| match e {
            CfgBlockEntry::Interface => Some(true),
            CfgBlockEntry::Normal => Some(false),
            CfgBlockEntry::Cfg { .. } => None,
        }) == Some(true);

        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            out_lines.push(if currently_active { raw_line } else { "" });
            continue;
        }
        let clean = if trimmed.starts_with('~') {
            trimmed
        } else {
            strip_inline_comment_outside_strings(trimmed).trim()
        };
        if clean.is_empty() {
            out_lines.push(if currently_active { raw_line } else { "" });
            continue;
        }

        let toks = tokenize_frontend_line(clean);
        if toks.is_empty() {
            out_lines.push(if currently_active { raw_line } else { "" });
            continue;
        }

        let head = toks[0];

        // 1. `cfg <pred>` or `cfg(<pred>)`
        if head == "cfg" || head.starts_with("cfg(") {
            let pred = if head == "cfg" {
                toks[1..].join(" ")
            } else {
                let first = head.strip_prefix("cfg").unwrap_or("");
                if toks.len() == 1 {
                    first.to_string()
                } else {
                    format!("{first} {}", toks[1..].join(" "))
                }
            };
            let cond = cfg
                .eval_predicate(&pred)
                .map_err(|msg| FrontendError::at_line(FrontendErrorKind::CfgError, line_no, msg))?;
            stack.push(CfgBlockEntry::Cfg {
                parent_active: currently_active,
                cond,
                active: currently_active && cond,
                saw_else: false,
                open_line: line_no,
            });
            out_lines.push("");
            continue;
        }

        // 2. `cfg_else`
        if head == "cfg_else" {
            if toks.len() != 1 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::CfgError,
                    line_no,
                    "`cfg_else` takes no arguments",
                ));
            }
            match stack.last_mut() {
                Some(CfgBlockEntry::Cfg {
                    parent_active,
                    cond,
                    active,
                    saw_else,
                    ..
                }) => {
                    if *saw_else {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::CfgError,
                            line_no,
                            "duplicate `cfg_else` in the same `cfg` block",
                        ));
                    }
                    *saw_else = true;
                    *active = *parent_active && !*cond;
                }
                _ => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::CfgError,
                        line_no,
                        "stray `cfg_else` outside of a `cfg` block",
                    ));
                }
            }
            out_lines.push("");
            continue;
        }

        // 3. `end`
        if head == "end" {
            match stack.last() {
                Some(CfgBlockEntry::Cfg { .. }) => {
                    stack.pop();
                    out_lines.push("");
                }
                Some(CfgBlockEntry::Normal | CfgBlockEntry::Interface) => {
                    stack.pop();
                    out_lines.push(if currently_active { raw_line } else { "" });
                }
                None => {
                    out_lines.push(raw_line);
                }
            }
            continue;
        }

        // 4. Non-`cfg` lines: track nested `end`-terminated blocks so `end` matches correctly.
        let rest = if head == "pub" && toks.len() > 1 {
            &toks[1..]
        } else {
            &toks[..]
        };
        let rhead = rest[0];
        if rhead == "interface" {
            stack.push(CfgBlockEntry::Interface);
        } else if rhead == "fn" {
            if !in_interface {
                stack.push(CfgBlockEntry::Normal);
            }
        } else if rhead == "struct" || rhead == "impl" {
            if rest.last() != Some(&"end") {
                stack.push(CfgBlockEntry::Normal);
            }
        } else if rhead == "schema" {
            if !(rest.len() > 2 && rest.last() == Some(&"end")) {
                stack.push(CfgBlockEntry::Normal);
            }
        } else if rhead == "enum" {
            let brace_mode = rest.contains(&"{");
            if !brace_mode {
                stack.push(CfgBlockEntry::Normal);
            }
        } else if matches!(
            head,
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
        ) || is_closure_opener(&toks)
        {
            stack.push(CfgBlockEntry::Normal);
        }

        out_lines.push(if currently_active { raw_line } else { "" });
    }

    for entry in stack.iter().rev() {
        if let CfgBlockEntry::Cfg { open_line, .. } = entry {
            return Err(FrontendError::at_line(
                FrontendErrorKind::CfgError,
                *open_line,
                "unclosed `cfg` block (missing `end`)",
            ));
        }
    }

    let mut out = out_lines.join("\n");
    if src.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct ScalarConstDef {
    ty: ScalarType,
    literal: String,
    usize_val: Option<usize>,
}

#[derive(Debug, Clone)]
struct TableConstDef {
    name: String,
    elem_ty: ScalarType,
    values: Vec<String>,
}

/// Validates and lowers all top-level `const`, `const_table`, and `const_bytes` declarations,
/// inline-substitutes scalar constants (including `[T; N]` array lengths), and lowers
/// `const_len` / `const_ld` operations into zero-allocation, 0-`unsafe` `!N2` code.
pub fn lower_consts(src: &str) -> Result<String, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            lines.first().map_or(1, |x| x.0),
            "expected `!N2` header on first active line",
        ));
    }

    let mut scalar_consts: BTreeMap<String, ScalarConstDef> = BTreeMap::new();
    let mut table_consts: BTreeMap<String, TableConstDef> = BTreeMap::new();
    let mut other_lines: Vec<(usize, Vec<String>)> = Vec::new();

    // First pass: collect top-level `const`, `const_table`, `const_bytes` and retain all other
    // top-level declarations verbatim for the second pass.
    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        let head = toks[0];
        if head == "const" {
            parse_scalar_const_decl(line_no, toks, &mut scalar_consts, &table_consts)?;
            pos += 1;
        } else if head == "const_table" {
            parse_table_const_decl(&lines, &mut pos, &scalar_consts, &mut table_consts)?;
        } else if head == "const_bytes" {
            parse_bytes_const_decl(line_no, toks, &scalar_consts, &mut table_consts)?;
            pos += 1;
        } else if head.starts_with('~') {
            other_lines.push((line_no, toks.iter().map(|s| (*s).to_string()).collect()));
            pos += 1;
        } else if matches!(
            head,
            "schema" | "enum" | "struct" | "interface" | "impl" | "fn"
        ) {
            let block = collect_top_level_block(&lines, &mut pos)?;
            other_lines.extend(block);
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{head}`"),
            ));
        }
    }

    if scalar_consts.is_empty() && table_consts.is_empty() {
        // Still validate that no stray `const_len` or `const_ld` references an undefined table.
        for (line_no, toks) in &other_lines {
            for t in toks {
                if t == "const_len" || t == "const_ld" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ConstError,
                        *line_no,
                        format!("`{t}` references an undefined static constant table"),
                    ));
                }
            }
        }
    }

    let mut needed_rodata_helpers: BTreeSet<String> = BTreeSet::new();
    let mut out_blocks: Vec<String> = Vec::new();
    let mut ro_counter: usize = 0;

    // Second pass: walk top-level items, substituting scalar consts in types & bodies, and
    // lowering `const_len` / `const_ld`.
    let mut idx = 0usize;
    while idx < other_lines.len() {
        let (line_no, ref toks) = other_lines[idx];
        let head = toks[0].as_str();
        if head.starts_with('~') {
            out_blocks.push(format!("{}\n", toks.join(" ")));
            idx += 1;
        } else if head == "schema" {
            let mut blk = String::new();
            blk.push_str(&toks.join(" "));
            blk.push('\n');
            if !(toks.len() > 2 && toks.last().map(String::as_str) == Some("end")) {
                idx += 1;
                while idx < other_lines.len() {
                    let (_, ref st) = other_lines[idx];
                    idx += 1;
                    if st[0] == "end" {
                        blk.push_str("end\n");
                        break;
                    }
                    blk.push_str(&format!("  {}\n", st.join(" ")));
                }
            } else {
                idx += 1;
            }
            out_blocks.push(blk);
        } else if head == "enum" {
            let mut blk = String::new();
            let brace_inline =
                toks.len() >= 4 && toks[2] == "{" && toks.last().map(String::as_str) == Some("}");
            let brace_multi = toks.len() == 3 && toks[2] == "{";
            blk.push_str(&toks.join(" "));
            blk.push('\n');
            idx += 1;
            if !brace_inline {
                let term = if brace_multi { "}" } else { "end" };
                while idx < other_lines.len() {
                    let (_, ref st) = other_lines[idx];
                    idx += 1;
                    if st[0] == term {
                        blk.push_str(&format!("{term}\n"));
                        break;
                    }
                    let rewritten: Vec<String> = st
                        .iter()
                        .map(|t| substitute_const_in_type_token(t, &scalar_consts))
                        .collect();
                    blk.push_str(&format!("  {}\n", rewritten.join(" ")));
                }
            }
            out_blocks.push(blk);
        } else if head == "struct" {
            let mut blk = String::new();
            blk.push_str(&toks.join(" "));
            blk.push('\n');
            idx += 1;
            while idx < other_lines.len() {
                let (_, ref st) = other_lines[idx];
                idx += 1;
                if st[0] == "end" {
                    blk.push_str("end\n");
                    break;
                }
                let rewritten: Vec<String> = st
                    .iter()
                    .map(|t| substitute_const_in_typed_binding(t, &scalar_consts))
                    .collect();
                blk.push_str(&format!("  {}\n", rewritten.join(" ")));
            }
            out_blocks.push(blk);
        } else if head == "interface" {
            let mut blk = String::new();
            blk.push_str(&toks.join(" "));
            blk.push('\n');
            idx += 1;
            while idx < other_lines.len() {
                let (_, ref st) = other_lines[idx];
                idx += 1;
                if st[0] == "end" {
                    blk.push_str("end\n");
                    break;
                }
                let rewritten = rewrite_fn_header_types(st, &scalar_consts);
                blk.push_str(&format!("  {}\n", rewritten.join(" ")));
            }
            out_blocks.push(blk);
        } else if head == "impl" {
            let mut blk = String::new();
            let rewritten_hdr: Vec<String> = toks
                .iter()
                .map(|t| substitute_const_in_type_token(t, &scalar_consts))
                .collect();
            blk.push_str(&rewritten_hdr.join(" "));
            blk.push('\n');
            idx += 1;
            while idx < other_lines.len() {
                let (ml, ref mt) = other_lines[idx];
                if mt[0] == "end" {
                    blk.push_str("end\n");
                    idx += 1;
                    break;
                }
                if mt[0] != "fn" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        ml,
                        format!(
                            "expected `fn` method or `end` inside `impl`, found `{}`",
                            mt[0]
                        ),
                    ));
                }
                let fn_str = lower_fn_consts(
                    &other_lines,
                    &mut idx,
                    &scalar_consts,
                    &table_consts,
                    &mut needed_rodata_helpers,
                    &mut ro_counter,
                    "  ",
                )?;
                blk.push_str(&fn_str);
            }
            out_blocks.push(blk);
        } else if head == "fn" {
            let fn_str = lower_fn_consts(
                &other_lines,
                &mut idx,
                &scalar_consts,
                &table_consts,
                &mut needed_rodata_helpers,
                &mut ro_counter,
                "",
            )?;
            out_blocks.push(fn_str);
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{head}`"),
            ));
        }
    }

    let mut out = String::new();
    out.push_str("!N2\n");
    // Emit any deduplicated `.rodata` lookup helpers for large tables (> 32 elements).
    for tname in &needed_rodata_helpers {
        let def = &table_consts[tname];
        out.push_str(&emit_rodata_helper_fn(def));
        out.push('\n');
    }
    for blk in out_blocks {
        out.push_str(&blk);
        out.push('\n');
    }
    Ok(out)
}

fn collect_top_level_block(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<Vec<(usize, Vec<String>)>, FrontendError> {
    let (start_line, ref toks) = lines[*pos];
    let head = toks[0];
    let mut out = vec![(start_line, toks.iter().map(|s| (*s).to_string()).collect())];
    *pos += 1;

    if head == "schema" && toks.len() > 2 && toks.last() == Some(&"end") {
        return Ok(out);
    }
    if head == "enum" {
        if toks.len() >= 4 && toks[2] == "{" && toks.last() == Some(&"}") {
            return Ok(out);
        }
        let brace_mode = toks.len() == 3 && toks[2] == "{";
        let term = if brace_mode { "}" } else { "end" };
        while *pos < lines.len() {
            let (l, ref t) = lines[*pos];
            *pos += 1;
            out.push((l, t.iter().map(|s| (*s).to_string()).collect()));
            if t[0] == term {
                return Ok(out);
            }
        }
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumDefinitionError,
            start_line,
            format!("unclosed `enum` block (missing `{term}`)"),
        ));
    }
    if head == "interface" || head == "schema" || head == "struct" {
        while *pos < lines.len() {
            let (l, ref t) = lines[*pos];
            *pos += 1;
            out.push((l, t.iter().map(|s| (*s).to_string()).collect()));
            if t[0] == "end" {
                return Ok(out);
            }
        }
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            start_line,
            format!("unclosed `{head}` block (missing `end`)"),
        ));
    }
    if head == "impl" {
        let mut depth = 0usize;
        while *pos < lines.len() {
            let (l, ref t) = lines[*pos];
            *pos += 1;
            out.push((l, t.iter().map(|s| (*s).to_string()).collect()));
            if t[0] == "end" {
                if depth == 0 {
                    return Ok(out);
                }
                depth -= 1;
            } else if matches!(
                t[0],
                "fn" | "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
            ) || is_closure_opener(t)
            {
                depth += 1;
            }
        }
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            start_line,
            "unclosed `impl` block (missing `end`)",
        ));
    }
    // `fn`
    let mut depth = 0usize;
    while *pos < lines.len() {
        let (l, ref t) = lines[*pos];
        *pos += 1;
        out.push((l, t.iter().map(|s| (*s).to_string()).collect()));
        if t[0] == "end" {
            if depth == 0 {
                return Ok(out);
            }
            depth -= 1;
        } else if matches!(
            t[0],
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
        ) || is_closure_opener(t)
        {
            depth += 1;
        }
    }
    Err(FrontendError::at_line(
        FrontendErrorKind::ParseError,
        start_line,
        "unclosed `fn` block (missing `end`)",
    ))
}

fn parse_scalar_const_decl(
    line_no: usize,
    toks: &[&str],
    scalar_consts: &mut BTreeMap<String, ScalarConstDef>,
    table_consts: &BTreeMap<String, TableConstDef>,
) -> Result<(), FrontendError> {
    if toks.len() != 4 || toks[2] != "=" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            "syntax: `const <NAME>:<ScalarType> = <literal>`",
        ));
    }
    let (name, ty_str) = toks[1].split_once(':').ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!(
                "`const` binding `{}` must have form `<NAME>:<ScalarType>`",
                toks[1]
            ),
        )
    })?;
    if !is_valid_ident(name) || ScalarType::parse(name).is_some() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("invalid constant identifier `{name}`"),
        ));
    }
    if scalar_consts.contains_key(name) || table_consts.contains_key(name) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::DuplicateSymbol,
            line_no,
            format!("duplicate constant `{name}`"),
        ));
    }
    let ty = ScalarType::parse(ty_str).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("unsupported scalar type `{ty_str}` on `const {name}`"),
        )
    })?;

    let val_tok = if let Some(prev) = scalar_consts.get(toks[3]) {
        if prev.ty != ty {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!(
                    "constant `{name}` expects `{}`, got constant `{}` of type `{}`",
                    ty.name(),
                    toks[3],
                    prev.ty.name()
                ),
            ));
        }
        prev.literal.clone()
    } else {
        validate_literal_for_scalar(toks[3], ty).map_err(|msg| {
            FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!("invalid initializer for `const {name}:{ty_str}`: {msg}"),
            )
        })?;
        toks[3].to_string()
    };

    let usize_val = if ty == ScalarType::Usize {
        parse_nonneg_int_lit(&val_tok).and_then(|v| usize::try_from(v).ok())
    } else {
        None
    };

    scalar_consts.insert(
        name.to_string(),
        ScalarConstDef {
            ty,
            literal: val_tok,
            usize_val,
        },
    );
    Ok(())
}

fn parse_table_const_decl(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
    table_consts: &mut BTreeMap<String, TableConstDef>,
) -> Result<(), FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 4 || toks[2] != "=" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            "syntax: `const_table <NAME>:<ScalarType> = [v0, v1, ...]`",
        ));
    }
    let (name, ty_str) = toks[1].split_once(':').ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!(
                "`const_table` binding `{}` must have form `<NAME>:<ScalarType>`",
                toks[1]
            ),
        )
    })?;
    if !is_valid_ident(name) || ScalarType::parse(name).is_some() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("invalid `const_table` identifier `{name}`"),
        ));
    }
    if scalar_consts.contains_key(name) || table_consts.contains_key(name) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::DuplicateSymbol,
            line_no,
            format!("duplicate constant `{name}`"),
        ));
    }
    let elem_ty = ScalarType::parse(ty_str).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("unsupported element type `{ty_str}` on `const_table {name}`"),
        )
    })?;

    *pos += 1;
    let list_owned = if toks.len() == 4 && toks[3].starts_with('[') && toks[3].ends_with(']') {
        toks[3].to_string()
    } else if toks[3].starts_with('[') {
        let mut buf = toks[3..].join(" ");
        let mut closed = buf.ends_with(']');
        while !closed && *pos < lines.len() {
            let (_, ref next_toks) = lines[*pos];
            *pos += 1;
            buf.push(' ');
            buf.push_str(&next_toks.join(" "));
            if next_toks.last().is_some_and(|t| t.ends_with(']')) {
                closed = true;
            }
        }
        if !closed {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!("unclosed `const_table {name}` initializer (missing `]`)"),
            ));
        }
        buf
    } else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("`const_table {name}` initializer must be bracketed `[...]`"),
        ));
    };

    let inner = list_owned
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!("`const_table {name}` initializer must be bracketed `[...]`"),
            )
        })?
        .trim();

    let mut values = Vec::new();
    if !inner.is_empty() {
        for (i, part) in split_top_level_commas(inner).into_iter().enumerate() {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let resolved = if let Some(sc) = scalar_consts.get(p) {
                if sc.ty != elem_ty {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ConstError,
                        line_no,
                        format!(
                            "element #{i} of `const_table {name}` expects `{}`, got constant `{p}` of type `{}`",
                            elem_ty.name(),
                            sc.ty.name()
                        ),
                    ));
                }
                sc.literal.clone()
            } else {
                validate_literal_for_scalar(p, elem_ty).map_err(|msg| {
                    FrontendError::at_line(
                        FrontendErrorKind::ConstError,
                        line_no,
                        format!("element #{i} of `const_table {name}`: {msg}"),
                    )
                })?;
                p.to_string()
            };
            values.push(resolved);
        }
    }

    table_consts.insert(
        name.to_string(),
        TableConstDef {
            name: name.to_string(),
            elem_ty,
            values,
        },
    );
    Ok(())
}

fn parse_bytes_const_decl(
    line_no: usize,
    toks: &[&str],
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
    table_consts: &mut BTreeMap<String, TableConstDef>,
) -> Result<(), FrontendError> {
    if toks.len() != 4 || toks[2] != "=" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            "syntax: `const_bytes <NAME> = \"...\"`",
        ));
    }
    let name = match toks[1].split_once(':') {
        Some((n, ty_s)) => {
            if ty_s != "u8" {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ConstError,
                    line_no,
                    format!("`const_bytes` element type must be `u8`, got `{ty_s}`"),
                ));
            }
            n
        }
        None => toks[1],
    };
    if !is_valid_ident(name) || ScalarType::parse(name).is_some() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("invalid `const_bytes` identifier `{name}`"),
        ));
    }
    if scalar_consts.contains_key(name) || table_consts.contains_key(name) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::DuplicateSymbol,
            line_no,
            format!("duplicate constant `{name}`"),
        ));
    }

    let bytes = decode_string_literal(toks[3]).map_err(|msg| {
        FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("invalid string literal on `const_bytes {name}`: {msg}"),
        )
    })?;

    let values = bytes.into_iter().map(|b| b.to_string()).collect();
    table_consts.insert(
        name.to_string(),
        TableConstDef {
            name: name.to_string(),
            elem_ty: ScalarType::U8,
            values,
        },
    );
    Ok(())
}

/// Decodes a double-quoted string literal (`"hello\n\x00"`) into raw UTF-8 / arbitrary bytes.
pub(crate) fn decode_string_literal(tok: &str) -> Result<Vec<u8>, String> {
    let inner = tok
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| format!("expected double-quoted string literal, got `{tok}`"))?;
    let mut out = Vec::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            let mut buf = [0u8; 4];
            let encoded = c.encode_utf8(&mut buf);
            out.extend_from_slice(encoded.as_bytes());
            continue;
        }
        let Some(esc) = chars.next() else {
            return Err("dangling backslash at end of string literal".to_string());
        };
        match esc {
            'n' => out.push(b'\n'),
            'r' => out.push(b'\r'),
            't' => out.push(b'\t'),
            '0' => out.push(0),
            '\\' => out.push(b'\\'),
            '"' => out.push(b'"'),
            'x' => {
                let Some(h1) = chars.next() else {
                    return Err("truncated `\\xHH` escape".to_string());
                };
                let Some(h2) = chars.next() else {
                    return Err("truncated `\\xHH` escape".to_string());
                };
                let hex = format!("{h1}{h2}");
                let byte = u8::from_str_radix(&hex, 16)
                    .map_err(|_| format!("invalid hex escape `\\x{hex}`"))?;
                out.push(byte);
            }
            other => return Err(format!("unknown escape sequence `\\{other}`")),
        }
    }
    Ok(out)
}

fn parse_nonneg_int_lit(tok: &str) -> Option<u128> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16).ok()
    } else if !tok.starts_with('-')
        && !tok.contains('.')
        && !tok.contains('e')
        && !tok.contains('E')
    {
        tok.parse::<u128>().ok()
    } else {
        None
    }
}

fn parse_signed_int_lit(tok: &str) -> Option<i128> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        i128::from_str_radix(hex, 16).ok()
    } else if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
        tok.parse::<i128>().ok()
    } else {
        None
    }
}

fn substitute_const_in_type_token(
    ty: &str,
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
) -> String {
    let t = ty.trim();
    if t.starts_with('[') && t.ends_with(']') {
        if let Some((elem, len_s)) = split_top_level_semicolon(&t[1..t.len() - 1]) {
            let new_elem = substitute_const_in_type_token(elem, scalar_consts);
            let len_trim = len_s.trim();
            let new_len = scalar_consts
                .get(len_trim)
                .and_then(|c| c.usize_val)
                .map(|n| n.to_string())
                .unwrap_or_else(|| len_trim.to_string());
            return format!("[{new_elem}; {new_len}]");
        }
    }
    if let Some((params_part, ret_part)) = split_fn_ptr_parts(t) {
        let new_params: Vec<String> = if params_part.trim().is_empty() {
            Vec::new()
        } else {
            split_top_level_commas(params_part)
                .into_iter()
                .map(|p| substitute_const_in_type_token(p, scalar_consts))
                .collect()
        };
        let new_ret = substitute_const_in_type_token(ret_part, scalar_consts);
        return format!("fn({}) -> {new_ret}", new_params.join(", "));
    }
    t.to_string()
}

fn substitute_const_in_typed_binding(
    tok: &str,
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
) -> String {
    if let Some((lhs, ty)) = tok.split_once(':') {
        format!(
            "{lhs}:{}",
            substitute_const_in_type_token(ty, scalar_consts)
        )
    } else {
        substitute_const_in_type_token(tok, scalar_consts)
    }
}

fn rewrite_fn_header_types(
    toks: &[String],
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
) -> Vec<String> {
    let mut out = Vec::with_capacity(toks.len());
    for (i, t) in toks.iter().enumerate() {
        if i <= 1 || t == "->" {
            if i == 1 && t.contains('(') && t.ends_with(')') {
                if let Some(open) = t.find('(') {
                    let prefix = &t[..open];
                    let inner = &t[open + 1..t.len() - 1];
                    let parts: Vec<String> = tokenize_frontend_line(inner)
                        .into_iter()
                        .map(|p| {
                            let has_comma = p.ends_with(',');
                            let clean = p.trim_end_matches(',');
                            let sub = substitute_const_in_typed_binding(clean, scalar_consts);
                            if has_comma {
                                format!("{sub},")
                            } else {
                                sub
                            }
                        })
                        .collect();
                    out.push(format!("{prefix}({})", parts.join(" ")));
                    continue;
                }
            }
            out.push(t.clone());
        } else if t.starts_with('(') && t.ends_with(')') {
            let inner = &t[1..t.len() - 1];
            let parts: Vec<String> = tokenize_frontend_line(inner)
                .into_iter()
                .map(|p| {
                    let has_comma = p.ends_with(',');
                    let clean = p.trim_end_matches(',');
                    let sub = substitute_const_in_typed_binding(clean, scalar_consts);
                    if has_comma {
                        format!("{sub},")
                    } else {
                        sub
                    }
                })
                .collect();
            out.push(format!("({})", parts.join(" ")));
        } else {
            out.push(substitute_const_in_typed_binding(t, scalar_consts));
        }
    }
    out
}

fn split_top_level_semicolon(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut bracket = 0usize;
    let mut paren = 0usize;
    let mut angle = 0usize;
    let mut found = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b';' if bracket == 0 && paren == 0 && angle == 0 => {
                found = Some(i);
            }
            _ => {}
        }
    }
    let idx = found?;
    Some((s[..idx].trim(), s[idx + 1..].trim()))
}

fn split_fn_ptr_parts(ty: &str) -> Option<(&str, &str)> {
    let rest = ty.strip_prefix("fn(")?;
    let bytes = rest.as_bytes();
    let mut depth = 1usize;
    let mut close_idx = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                close_idx = Some(i);
                break;
            }
        }
    }
    let idx = close_idx?;
    let params = &rest[..idx];
    let after = rest[idx + 1..].trim();
    let ret = after.strip_prefix("->")?.trim();
    Some((params, ret))
}

#[allow(clippy::too_many_arguments)]
fn lower_fn_consts(
    lines: &[(usize, Vec<String>)],
    idx: &mut usize,
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
    table_consts: &BTreeMap<String, TableConstDef>,
    needed_rodata_helpers: &mut BTreeSet<String>,
    ro_counter: &mut usize,
    indent: &str,
) -> Result<String, FrontendError> {
    let mut out = String::new();
    let (_, ref hdr_toks) = lines[*idx];
    let rewritten_hdr = rewrite_fn_header_types(hdr_toks, scalar_consts);
    out.push_str(indent);
    out.push_str(&rewritten_hdr.join(" "));
    out.push('\n');
    *idx += 1;

    let mut depth = 0usize;
    // Track simple constant integer SSA bindings `%k:usize = const 5` for compile-time OOB checks.
    let mut known_int_regs: HashMap<String, i128> = HashMap::new();
    let mut mutated_vars: HashSet<String> = HashSet::new();

    while *idx < lines.len() {
        let (bl, ref bt) = lines[*idx];
        *idx += 1;
        let head = bt[0].as_str();
        if head == "end" {
            if depth == 0 {
                out.push_str(indent);
                out.push_str("end\n");
                return Ok(out);
            }
            depth -= 1;
            out.push_str(indent);
            out.push_str("  end\n");
            continue;
        }
        let bt_refs: Vec<&str> = bt.iter().map(String::as_str).collect();
        if matches!(
            head,
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
        ) || is_closure_opener(&bt_refs)
        {
            depth += 1;
        }

        // Handle closure header line types
        if is_closure_opener(&bt_refs) {
            let mut new_toks = bt.clone();
            for t in new_toks.iter_mut().skip(3) {
                if t.starts_with('(') && t.ends_with(')') {
                    let inner = &t[1..t.len() - 1];
                    let parts: Vec<String> = tokenize_frontend_line(inner)
                        .into_iter()
                        .map(|p| {
                            let has_comma = p.ends_with(',');
                            let clean = p.trim_end_matches(',');
                            let sub = substitute_const_in_typed_binding(clean, scalar_consts);
                            if has_comma {
                                format!("{sub},")
                            } else {
                                sub
                            }
                        })
                        .collect();
                    *t = format!("({})", parts.join(" "));
                } else if t != "->" {
                    *t = substitute_const_in_type_token(t, scalar_consts);
                }
            }
            out.push_str(indent);
            out.push_str("  ");
            out.push_str(&new_toks.join(" "));
            out.push('\n');
            continue;
        }

        let lowered_lines = lower_stmt_consts(
            bl,
            bt,
            scalar_consts,
            table_consts,
            &mut known_int_regs,
            &mut mutated_vars,
            needed_rodata_helpers,
            ro_counter,
        )?;
        for l in lowered_lines {
            out.push_str(indent);
            out.push_str("  ");
            out.push_str(&l);
            out.push('\n');
        }
    }

    Err(FrontendError::at_line(
        FrontendErrorKind::ParseError,
        lines[idx.saturating_sub(1)].0,
        "unclosed `fn` block (missing `end`)",
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_stmt_consts(
    line_no: usize,
    toks: &[String],
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
    table_consts: &BTreeMap<String, TableConstDef>,
    known_int_regs: &mut HashMap<String, i128>,
    mutated_vars: &mut HashSet<String>,
    needed_rodata_helpers: &mut BTreeSet<String>,
    ro_counter: &mut usize,
) -> Result<Vec<String>, FrontendError> {
    let sub_op = |tok: &str| -> Result<String, FrontendError> {
        if let Some(sc) = scalar_consts.get(tok) {
            return Ok(sc.literal.clone());
        }
        if table_consts.contains_key(tok) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!(
                    "static table `{tok}` cannot be used as a scalar value (use `const_len {tok}` or `const_ld {tok} <idx>`)"
                ),
            ));
        }
        Ok(tok.to_string())
    };

    let head = toks[0].as_str();

    // `var %r:ty = <rhs...>`
    if head == "var" && toks.len() >= 4 && toks[2] == "=" {
        let lhs_sub = substitute_const_in_typed_binding(&toks[1], scalar_consts);
        if let Some((reg, ty)) = lhs_sub.split_once(':') {
            mutated_vars.insert(reg.to_string());
            known_int_regs.remove(reg);
            if toks[3] == "const_len" {
                let len_lit = resolve_const_len(line_no, &toks[3..], ty, table_consts)?;
                return Ok(vec![format!("var {lhs_sub} = {len_lit}")]);
            }
            if toks[3] == "const_ld" {
                let tmp = format!("%__ro_var_{}", *ro_counter);
                *ro_counter += 1;
                let mut lines = lower_const_ld_into(
                    line_no,
                    &tmp,
                    ty,
                    &toks[3..],
                    scalar_consts,
                    table_consts,
                    known_int_regs,
                    needed_rodata_helpers,
                    ro_counter,
                )?;
                lines.push(format!("var {lhs_sub} = {tmp}"));
                return Ok(lines);
            }
        }
        let rhs = rewrite_rhs_consts(line_no, &toks[3..], scalar_consts, table_consts)?;
        return Ok(vec![format!("var {lhs_sub} = {}", rhs.join(" "))]);
    }

    // `set %r = <rhs...>`
    if head == "set" && toks.len() >= 4 && toks[2] == "=" {
        known_int_regs.remove(&toks[1]);
        if toks[3] == "const_len" {
            let len_lit = resolve_const_len(line_no, &toks[3..], "usize", table_consts)?;
            return Ok(vec![format!("set {} = {len_lit}", toks[1])]);
        }
        if toks[3] == "const_ld" {
            if toks.len() != 6 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ConstError,
                    line_no,
                    "syntax: `set %dst = const_ld <NAME> <idx>`",
                ));
            }
            let tname = &toks[4];
            let def = table_consts.get(tname).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::ConstError,
                    line_no,
                    format!("unknown static table `{tname}` in `const_ld`"),
                )
            })?;
            let tmp = format!("%__ro_set_{}", *ro_counter);
            *ro_counter += 1;
            let mut lines = lower_const_ld_into(
                line_no,
                &tmp,
                def.elem_ty.name(),
                &toks[3..],
                scalar_consts,
                table_consts,
                known_int_regs,
                needed_rodata_helpers,
                ro_counter,
            )?;
            lines.push(format!("set {} = {tmp}", toks[1]));
            return Ok(lines);
        }
        let rhs = rewrite_rhs_consts(line_no, &toks[3..], scalar_consts, table_consts)?;
        return Ok(vec![format!("set {} = {}", toks[1], rhs.join(" "))]);
    }

    // SSA binding `%dst:ty = <rhs...>`
    if head.starts_with('%') && toks.len() >= 3 && toks[1] == "=" {
        let lhs_sub = substitute_const_in_typed_binding(head, scalar_consts);
        if let Some((reg, ty)) = lhs_sub.split_once(':') {
            if toks[2] == "const_len" {
                let len_lit = resolve_const_len(line_no, &toks[2..], ty, table_consts)?;
                if let Some(iv) = parse_signed_int_lit(&len_lit) {
                    if !mutated_vars.contains(reg) {
                        known_int_regs.insert(reg.to_string(), iv);
                    }
                }
                return Ok(vec![format!("{lhs_sub} = const {len_lit}")]);
            }
            if toks[2] == "const_ld" {
                return lower_const_ld_into(
                    line_no,
                    reg,
                    ty,
                    &toks[2..],
                    scalar_consts,
                    table_consts,
                    known_int_regs,
                    needed_rodata_helpers,
                    ro_counter,
                );
            }
            let rhs = rewrite_rhs_consts(line_no, &toks[2..], scalar_consts, table_consts)?;
            if rhs.len() == 2 && rhs[0] == "const" {
                if let Some(iv) = parse_signed_int_lit(&rhs[1]) {
                    if !mutated_vars.contains(reg) {
                        known_int_regs.insert(reg.to_string(), iv);
                    }
                }
            }
            return Ok(vec![format!("{lhs_sub} = {}", rhs.join(" "))]);
        }
        let rhs = rewrite_rhs_consts(line_no, &toks[2..], scalar_consts, table_consts)?;
        return Ok(vec![format!("{lhs_sub} = {}", rhs.join(" "))]);
    }

    // Other statements (`for_range`, `par_for`, `while_lt`, `if_cond`, `ret`, `yield`, `st`,
    // `guard`, `guard_pow2`, `call`, `call_fn`, `call_closure`, `call_dyn`, `call_method`,
    // `prefetch`, `split_mut`, `arena_alloc`, `own_alloc`, etc.)
    let mut out = toks.to_vec();
    match head {
        "for_range" | "par_for" if out.len() == 4 => {
            out[2] = sub_op(&out[2])?;
            out[3] = sub_op(&out[3])?;
        }
        "while_lt" if out.len() == 3 => {
            out[1] = sub_op(&out[1])?;
            out[2] = sub_op(&out[2])?;
        }
        "guard" if out.len() == 4 => {
            out[2] = sub_op(&out[2])?;
            out[3] = sub_op(&out[3])?;
        }
        "guard_pow2" | "if_cond" | "ret" | "yield" if out.len() == 2 => {
            out[1] = sub_op(&out[1])?;
        }
        "st" if out.len() == 4 => {
            out[2] = sub_op(&out[2])?;
            out[3] = sub_op(&out[3])?;
        }
        "prefetch" if out.len() == 3 => {
            out[2] = sub_op(&out[2])?;
        }
        "split_mut" if out.len() == 6 => {
            out[2] = sub_op(&out[2])?;
        }
        "arena_alloc" if out.len() == 4 => {
            out[1] = substitute_const_in_typed_binding(&out[1], scalar_consts);
            out[3] = sub_op(&out[3])?;
        }
        "own_alloc" if out.len() == 3 => {
            out[1] = substitute_const_in_typed_binding(&out[1], scalar_consts);
            out[2] = sub_op(&out[2])?;
        }
        "col_ro" | "col_mut" | "own_ro" | "own_mut" | "own_move" | "try_ret" if out.len() >= 2 => {
            out[1] = substitute_const_in_typed_binding(&out[1], scalar_consts);
        }
        "call" | "call_fn" | "call_closure" if out.len() >= 2 => {
            for t in out.iter_mut().skip(2) {
                *t = sub_op(t)?;
            }
        }
        "call_dyn" | "call_method" if out.len() >= 3 => {
            for t in out.iter_mut().skip(3) {
                *t = sub_op(t)?;
            }
        }
        _ => {}
    }
    Ok(vec![out.join(" ")])
}

fn rewrite_rhs_consts(
    line_no: usize,
    rhs: &[String],
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
    table_consts: &BTreeMap<String, TableConstDef>,
) -> Result<Vec<String>, FrontendError> {
    if rhs.is_empty() {
        return Ok(Vec::new());
    }
    let sub_op = |tok: &str| -> Result<String, FrontendError> {
        if let Some(sc) = scalar_consts.get(tok) {
            return Ok(sc.literal.clone());
        }
        if table_consts.contains_key(tok) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!(
                    "static table `{tok}` cannot be used as a scalar value (use `const_len {tok}` or `const_ld {tok} <idx>`)"
                ),
            ));
        }
        Ok(tok.to_string())
    };

    let mut out = rhs.to_vec();
    match out[0].as_str() {
        "struct_make" if out.len() >= 2 => {
            for t in out.iter_mut().skip(2) {
                *t = sub_op(t)?;
            }
        }
        "arr_make" if out.len() >= 2 => {
            out[1] = substitute_const_in_type_token(&out[1], scalar_consts);
            for t in out.iter_mut().skip(2) {
                *t = sub_op(t)?;
            }
        }
        "zero_val" if out.len() == 2 => {
            out[1] = substitute_const_in_type_token(&out[1], scalar_consts);
        }
        "field_get" => {}
        "field_set" if out.len() == 4 => {
            out[3] = sub_op(&out[3])?;
        }
        "arr_get" if out.len() == 3 => {
            out[2] = sub_op(&out[2])?;
        }
        "arr_set" if out.len() == 4 => {
            out[2] = sub_op(&out[2])?;
            out[3] = sub_op(&out[3])?;
        }
        "enum_make" if out.len() >= 2 => {
            if let Some(open) = out[1].find('(') {
                if out[1].ends_with(')') {
                    let prefix = &out[1][..open];
                    let inner = &out[1][open + 1..out[1].len() - 1];
                    let mut new_args = Vec::new();
                    for part in split_top_level_commas(inner) {
                        let p = part.trim();
                        if !p.is_empty() {
                            new_args.push(sub_op(p)?);
                        }
                    }
                    out[1] = format!("{prefix}({})", new_args.join(", "));
                }
            }
            for t in out.iter_mut().skip(2) {
                *t = sub_op(t)?;
            }
        }
        "make_dyn" if out.len() == 4 => {
            out[2] = substitute_const_in_type_token(&out[2], scalar_consts);
            out[3] = sub_op(&out[3])?;
        }
        "fn_ref" => {}
        "call" | "call_fn" | "call_closure" if out.len() >= 2 => {
            for t in out.iter_mut().skip(2) {
                *t = sub_op(t)?;
            }
        }
        "call_dyn" | "call_method" if out.len() >= 3 => {
            for t in out.iter_mut().skip(3) {
                *t = sub_op(t)?;
            }
        }
        "cast" if out.len() == 3 => {
            out[2] = sub_op(&out[2])?;
        }
        "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor" if out.len() == 4 => {
            out[1] = sub_op(&out[1])?;
            out[2] = sub_op(&out[2])?;
        }
        "q8_ld" if out.len() == 4 => {
            out[2] = sub_op(&out[2])?;
            out[3] = sub_op(&out[3])?;
        }
        _ => {
            // Single-token copy in `var`/`set` (`var %x:f32 = SCALE`) or standard scalar opcodes.
            if out.len() == 1 {
                out[0] = sub_op(&out[0])?;
            } else {
                for t in out.iter_mut().skip(1) {
                    *t = sub_op(t)?;
                }
            }
        }
    }
    Ok(out)
}

fn resolve_const_len(
    line_no: usize,
    rhs: &[String],
    dst_ty: &str,
    table_consts: &BTreeMap<String, TableConstDef>,
) -> Result<String, FrontendError> {
    if rhs.len() != 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            "syntax: `%dst:usize = const_len <NAME>`",
        ));
    }
    if dst_ty.trim() != "usize" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("`const_len` returns `usize`, got `{dst_ty}`"),
        ));
    }
    let name = &rhs[1];
    let def = table_consts.get(name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("unknown static table/bytes constant `{name}` in `const_len`"),
        )
    })?;
    Ok(def.values.len().to_string())
}

#[allow(clippy::too_many_arguments)]
fn lower_const_ld_into(
    line_no: usize,
    dst_reg: &str,
    dst_ty: &str,
    rhs: &[String],
    scalar_consts: &BTreeMap<String, ScalarConstDef>,
    table_consts: &BTreeMap<String, TableConstDef>,
    known_int_regs: &HashMap<String, i128>,
    needed_rodata_helpers: &mut BTreeSet<String>,
    ro_counter: &mut usize,
) -> Result<Vec<String>, FrontendError> {
    if rhs.len() != 3 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            "syntax: `%dst:<T> = const_ld <NAME> <idx>`",
        ));
    }
    let name = &rhs[1];
    let def = table_consts.get(name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("unknown static table/bytes constant `{name}` in `const_ld`"),
        )
    })?;
    if dst_ty.trim() != def.elem_ty.name() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!(
                "`const_ld {name}` produces `{}`, got destination type `{dst_ty}`",
                def.elem_ty.name()
            ),
        ));
    }

    let idx_raw = &rhs[2];
    let idx_tok = if let Some(sc) = scalar_consts.get(idx_raw) {
        if !sc.ty.is_integer() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!(
                    "`const_ld {name}` index constant `{idx_raw}` must be integer, got `{}`",
                    sc.ty.name()
                ),
            ));
        }
        sc.literal.as_str()
    } else {
        idx_raw.as_str()
    };

    // Compile-time constant index check (both literal and tracked constant register).
    let const_idx = if let Some(iv) = parse_signed_int_lit(idx_tok) {
        Some(iv)
    } else {
        known_int_regs.get(idx_tok).copied()
    };

    if let Some(iv) = const_idx {
        if iv < 0 || (iv as u128) >= def.values.len() as u128 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ConstError,
                line_no,
                format!(
                    "compile-time out-of-bounds `const_ld {name}`: index {iv} is out of bounds for length {}",
                    def.values.len()
                ),
            ));
        }
        let val = &def.values[iv as usize];
        return Ok(vec![format!("{dst_reg}:{dst_ty} = const {val}")]);
    }

    if !idx_tok.starts_with('%') {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("invalid index `{idx_tok}` in `const_ld {name}` (expected `usize` register or integer literal)"),
        ));
    }

    if def.values.is_empty() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ConstError,
            line_no,
            format!("cannot index empty static table `{name}` with `const_ld`"),
        ));
    }

    if def.values.len() == 1 {
        return Ok(vec![format!(
            "{dst_reg}:{dst_ty} = const {}",
            def.values[0]
        )]);
    }

    // Small/medium tables (<= 32 entries): inline branchless `sel` chain (works inside SIMD
    // `reduce_*`, `par_for`, and hot loops with zero branches and zero heap allocation).
    if def.values.len() <= 32 {
        let mut out = Vec::with_capacity(def.values.len() * 2);
        let id0 = *ro_counter;
        *ro_counter += 1;
        let mut acc = format!("%__ro_{id0}");
        out.push(format!("{acc}:{dst_ty} = const {}", def.values[0]));
        for (i, val) in def.values.iter().enumerate().skip(1) {
            let cid = *ro_counter;
            *ro_counter += 1;
            let cmp_reg = format!("%__roc_{cid}");
            out.push(format!("{cmp_reg}:bool = eq {idx_tok} {i}"));
            let is_last = i + 1 == def.values.len();
            let next_acc = if is_last {
                dst_reg.to_string()
            } else {
                let vid = *ro_counter;
                *ro_counter += 1;
                format!("%__ro_{vid}")
            };
            out.push(format!("{next_acc}:{dst_ty} = sel {cmp_reg} {val} {acc}"));
            acc = next_acc;
        }
        return Ok(out);
    }

    // Large tables (> 32 entries): emit a deduplicated O(log N) lookup helper function.
    needed_rodata_helpers.insert(def.name.clone());
    Ok(vec![format!(
        "{dst_reg}:{dst_ty} = call __noesis_rodata_{} {idx_tok}",
        def.name
    )])
}

fn emit_rodata_helper_fn(def: &TableConstDef) -> String {
    let mut out = String::new();
    let ty = def.elem_ty.name();
    out.push_str(&format!(
        "fn __noesis_rodata_{} %0:usize -> {ty}\n",
        def.name
    ));
    let mut next_id = 1u32;
    emit_rodata_tree(&def.values, 0, ty, &mut next_id, &mut out, 1);
    out.push_str("end\n");
    out
}

fn emit_rodata_tree(
    slice: &[String],
    base_idx: usize,
    ty: &str,
    next_id: &mut u32,
    out: &mut String,
    indent_level: usize,
) {
    let pad = "  ".repeat(indent_level);
    if slice.len() <= 8 {
        let mut acc = format!("%{}", *next_id);
        *next_id += 1;
        out.push_str(&format!("{pad}{acc}:{ty} = const {}\n", slice[0]));
        for (off, val) in slice.iter().enumerate().skip(1) {
            let cmp = format!("%{}", *next_id);
            *next_id += 1;
            let next_acc = format!("%{}", *next_id);
            *next_id += 1;
            out.push_str(&format!("{pad}{cmp}:bool = eq %0 {}\n", base_idx + off));
            out.push_str(&format!("{pad}{next_acc}:{ty} = sel {cmp} {val} {acc}\n"));
            acc = next_acc;
        }
        out.push_str(&format!("{pad}ret {acc}\n"));
        return;
    }

    let mid = slice.len() / 2;
    let pivot = base_idx + mid;
    let cmp = format!("%{}", *next_id);
    *next_id += 1;
    out.push_str(&format!("{pad}{cmp}:bool = lt %0 {pivot}\n"));
    out.push_str(&format!("{pad}if_cond {cmp}\n"));
    emit_rodata_tree(&slice[..mid], base_idx, ty, next_id, out, indent_level + 1);
    out.push_str(&format!("{pad}else_br\n"));
    emit_rodata_tree(&slice[mid..], pivot, ty, next_id, out, indent_level + 1);
    out.push_str(&format!("{pad}end\n"));
}
