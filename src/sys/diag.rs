//! Structured Machine-Readable JSON Counterexample Diagnostics (`--diag json v2`)
//! for 1-Turn Automated LLM Self-Healing.
//!
//! Zero external crate dependencies: implements a strict RFC 8259 JSON string escaper,
//! single-line JSON serializer, concrete counterexample witness serialization (`witness`),
//! exact 1-based statement line resolution, and minimal structured patch synthesis (`patch`
//! + [`apply_diagnostic_patch`]).
//!
//! Diagnostic code taxonomy:
//! - `E0001`: Source I/O failure
//! - `E1001`: Syntax / parse error (`!N2` or `!N1`)
//! - `E2001`: Type mismatch, arity mismatch, or invalid signature
//! - `E2002`: Undefined register, slice, function, or reflex cell
//! - `E3001`: Unproven static memory bounds (includes concrete `witness` & minimal `patch`)
//! - `E3002`: Linear mutable slice alias violation
//! - `E3003`: SSA single-assignment or immutability violation
//! - `E3004`: Attempted mutation of a read-only `ro<T>` slice
//! - `E3005`: Function `requires` / `ensures` contract violation (includes concrete `witness` & `patch`)
//! - `E3006`: Linear `own<T>` ownership violation (leak, double-free, use-after-move, dangling borrow)

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use crate::is_sys_dialect;
use crate::parser::{parse_noe, ParseError};
use crate::sys::ast::{
    BinAluOp, ContractClause, ContractCmp, ContractExpr, Function, Operand, ReduceKind, Rhs, Stmt,
    SysModule,
};
use crate::sys::parser::{parse_sys_noe, SysParseError};
use crate::sys::prover::{
    verify_sys_module, Affine2dContext, BoundsOpKind, DiagAtom, OwnershipViolationKind,
    ProofCertificate, ProofError, ProofFailureDetail, Q8Axis, SplitOriginContext, StmtPathStep,
    SubstContractObligation,
};

/// Minimal structured source patch emitted in `--diag json v2` for 1-turn LLM self-healing.
///
/// - When `replace_line` is `None`, [`apply_diagnostic_patch`] inserts `snippet` lines
///   immediately before 1-based line `insert_before_line`.
/// - When `replace_line` is `Some(line_no)`, [`apply_diagnostic_patch`] replaces 1-based
///   line `line_no` with `snippet` (which may span one or more lines).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticPatch {
    pub insert_before_line: usize,
    pub replace_line: Option<usize>,
    pub snippet: String,
    pub description: String,
}

/// Applies a [`DiagnosticPatch`] to `!N2` source text and returns the patched source.
pub fn apply_diagnostic_patch(src: &str, patch: &DiagnosticPatch) -> String {
    let had_trailing_newline = src.ends_with('\n');
    let mut lines: Vec<String> = src.lines().map(str::to_string).collect();
    let snippet_lines: Vec<String> = if patch.snippet.is_empty() {
        Vec::new()
    } else {
        patch.snippet.split('\n').map(str::to_string).collect()
    };

    if let Some(rep_line) = patch.replace_line {
        let idx = rep_line.saturating_sub(1);
        if idx < lines.len() {
            lines.splice(idx..=idx, snippet_lines);
        } else {
            lines.extend(snippet_lines);
        }
    } else {
        let idx = patch.insert_before_line.saturating_sub(1).min(lines.len());
        lines.splice(idx..idx, snippet_lines);
    }

    let mut out = lines.join("\n");
    if had_trailing_newline && !out.is_empty() {
        out.push('\n');
    }
    out
}

/// Single structured compiler diagnostic with actionable agent hint, fix template,
/// concrete counterexample witness (`witness`), and minimal 1-turn self-healing `patch`.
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
    pub witness: Option<BTreeMap<String, i128>>,
    pub patch: Option<DiagnosticPatch>,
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

fn push_opt_usize(out: &mut String, opt: Option<usize>) {
    match opt {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_witness(out: &mut String, witness: Option<&BTreeMap<String, i128>>) {
    match witness {
        Some(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_string(out, k);
                out.push(':');
                let _ = write!(out, "{v}");
            }
            out.push('}');
        }
        None => out.push_str("null"),
    }
}

fn push_opt_patch(out: &mut String, patch: Option<&DiagnosticPatch>) {
    match patch {
        Some(p) => {
            out.push_str("{\"insert_before_line\":");
            let _ = write!(out, "{}", p.insert_before_line);
            out.push_str(",\"replace_line\":");
            push_opt_usize(out, p.replace_line);
            out.push_str(",\"snippet\":");
            push_json_string(out, &p.snippet);
            out.push_str(",\"description\":");
            push_json_string(out, &p.description);
            out.push('}');
        }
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

// ---------------------------------------------------------------------------
// Exact 1-Based `!N2` Source Line Mapper (parser-isomorphic, zero AST changes)
// ---------------------------------------------------------------------------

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

#[derive(Debug, Clone)]
struct StmtLineNode {
    line: usize,
    end_line: Option<usize>,
    else_line: Option<usize>,
    body_children: Vec<StmtLineNode>,
    else_children: Vec<StmtLineNode>,
}

#[derive(Debug, Clone)]
struct FnLineMap {
    name: String,
    fn_line: usize,
    end_line: usize,
    exec_stmts: Vec<StmtLineNode>,
}

struct EnclosingFrame<'a> {
    stmt: &'a Stmt,
    node: &'a StmtLineNode,
}

fn scan_block_lines<'a>(
    lines: &[(usize, Vec<&'a str>)],
    pos: &mut usize,
    terminators: &[&str],
) -> (Vec<StmtLineNode>, usize, &'a str) {
    let mut nodes = Vec::new();
    while *pos < lines.len() {
        let (line_no, ref toks) = lines[*pos];
        let head = toks[0];
        if terminators.contains(&head) {
            *pos += 1;
            return (nodes, line_no, head);
        }
        match head {
            "for_range" | "par_for" | "while_lt" => {
                *pos += 1;
                let (children, end_line, _) = scan_block_lines(lines, pos, &["end"]);
                nodes.push(StmtLineNode {
                    line: line_no,
                    end_line: Some(end_line),
                    else_line: None,
                    body_children: children,
                    else_children: Vec::new(),
                });
            }
            "if_cond" => {
                *pos += 1;
                let (then_children, mid_line, term) =
                    scan_block_lines(lines, pos, &["else_br", "end"]);
                if term == "else_br" {
                    let (else_children, end_line, _) = scan_block_lines(lines, pos, &["end"]);
                    nodes.push(StmtLineNode {
                        line: line_no,
                        end_line: Some(end_line),
                        else_line: Some(mid_line),
                        body_children: then_children,
                        else_children,
                    });
                } else {
                    nodes.push(StmtLineNode {
                        line: line_no,
                        end_line: Some(mid_line),
                        else_line: None,
                        body_children: then_children,
                        else_children: Vec::new(),
                    });
                }
            }
            lhs if lhs.starts_with('%')
                && toks.get(2).is_some_and(|op| {
                    matches!(
                        *op,
                        "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
                    )
                }) =>
            {
                *pos += 1;
                let (children, yield_line, _) = scan_block_lines(lines, pos, &["yield"]);
                nodes.push(StmtLineNode {
                    line: line_no,
                    end_line: Some(yield_line),
                    else_line: None,
                    body_children: children,
                    else_children: Vec::new(),
                });
            }
            _ => {
                *pos += 1;
                nodes.push(StmtLineNode {
                    line: line_no,
                    end_line: None,
                    else_line: None,
                    body_children: Vec::new(),
                    else_children: Vec::new(),
                });
            }
        }
    }
    let last_line = lines.last().map_or(1, |x| x.0);
    (nodes, last_line, "")
}

fn scan_n2_functions(src: &str) -> Vec<FnLineMap> {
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
        lines.push((idx + 1, tokenize_n2_line(clean)));
    }
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Vec::new();
    }

    let mut pos = 1usize;
    let mut out = Vec::new();
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if toks[0].starts_with('~') {
            pos += 1;
        } else if toks[0] == "schema" {
            pos += 1;
            while pos < lines.len() {
                let is_end = lines[pos].1[0] == "end";
                pos += 1;
                if is_end {
                    break;
                }
            }
        } else if toks[0] == "fn" && toks.len() >= 2 {
            let name = toks[1].to_string();
            pos += 1;
            while pos < lines.len() && matches!(lines[pos].1[0], "requires" | "ensures") {
                pos += 1;
            }
            let (exec_stmts, end_line, _) = scan_block_lines(&lines, &mut pos, &["end"]);
            out.push(FnLineMap {
                name,
                fn_line: line_no,
                end_line,
                exec_stmts,
            });
        } else {
            pos += 1;
        }
    }
    out
}

impl FnLineMap {
    fn resolve_path(&self, path: &[StmtPathStep]) -> Option<&StmtLineNode> {
        let mut nodes = self.exec_stmts.as_slice();
        let mut current: Option<&StmtLineNode> = None;
        for &step in path {
            match step {
                StmtPathStep::Stmt(idx) => {
                    let node = nodes.get(idx)?;
                    current = Some(node);
                }
                StmtPathStep::LoopBody | StmtPathStep::IfThen | StmtPathStep::ReduceBody => {
                    nodes = current?.body_children.as_slice();
                }
                StmtPathStep::IfElse => {
                    nodes = current?.else_children.as_slice();
                }
            }
        }
        current
    }

    fn resolve_enclosing<'a>(
        &'a self,
        func: &'a Function,
        path: &[StmtPathStep],
    ) -> Vec<EnclosingFrame<'a>> {
        let mut frames = Vec::new();
        let mut stmts = func.executable_body();
        let mut nodes = self.exec_stmts.as_slice();
        let mut cur_stmt: Option<&Stmt> = None;
        let mut cur_node: Option<&StmtLineNode> = None;
        for &step in path {
            match step {
                StmtPathStep::Stmt(idx) => {
                    cur_stmt = stmts.get(idx);
                    cur_node = nodes.get(idx);
                }
                StmtPathStep::LoopBody => {
                    if let (Some(s), Some(n)) = (cur_stmt, cur_node) {
                        frames.push(EnclosingFrame { stmt: s, node: n });
                        match s {
                            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                                stmts = body.as_slice();
                                nodes = n.body_children.as_slice();
                            }
                            _ => break,
                        }
                    }
                }
                StmtPathStep::IfThen => {
                    if let (Some(s), Some(n)) = (cur_stmt, cur_node) {
                        frames.push(EnclosingFrame { stmt: s, node: n });
                        if let Stmt::If { then_body, .. } = s {
                            stmts = then_body.as_slice();
                            nodes = n.body_children.as_slice();
                        } else {
                            break;
                        }
                    }
                }
                StmtPathStep::IfElse => {
                    if let (Some(s), Some(n)) = (cur_stmt, cur_node) {
                        frames.push(EnclosingFrame { stmt: s, node: n });
                        if let Stmt::If { else_body, .. } = s {
                            stmts = else_body.as_slice();
                            nodes = n.else_children.as_slice();
                        } else {
                            break;
                        }
                    }
                }
                StmtPathStep::ReduceBody => {
                    if let (Some(s), Some(n)) = (cur_stmt, cur_node) {
                        frames.push(EnclosingFrame { stmt: s, node: n });
                        if let Stmt::Let {
                            rhs: Rhs::Reduce { body, .. },
                            ..
                        } = s
                        {
                            stmts = body.as_slice();
                            nodes = n.body_children.as_slice();
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        frames
    }

    fn find_reg_def_line(&self, func: &Function, target_reg: u32) -> Option<usize> {
        if func.params.iter().any(|p| p.reg == target_reg) {
            return Some(self.fn_line);
        }
        find_reg_def_line_in_block(func.executable_body(), &self.exec_stmts, target_reg)
    }

    fn find_first_own_alloc_line(&self, func: &Function) -> Option<usize> {
        find_first_own_alloc_in_block(func.executable_body(), &self.exec_stmts)
    }
}

fn find_reg_def_line_in_block(
    stmts: &[Stmt],
    nodes: &[StmtLineNode],
    target_reg: u32,
) -> Option<usize> {
    for (stmt, node) in stmts.iter().zip(nodes.iter()) {
        match stmt {
            Stmt::Let { reg, rhs, .. } => {
                if *reg == target_reg {
                    return Some(node.line);
                }
                if let Rhs::Reduce { idx_reg, body, .. } = rhs {
                    if *idx_reg == target_reg {
                        return Some(node.line);
                    }
                    if let Some(l) =
                        find_reg_def_line_in_block(body, &node.body_children, target_reg)
                    {
                        return Some(l);
                    }
                }
            }
            Stmt::Var { reg, .. } if *reg == target_reg => return Some(node.line),
            Stmt::ArenaAlloc { dst_reg, .. }
            | Stmt::OwnAlloc { dst_reg, .. }
            | Stmt::OwnRo { dst_reg, .. }
            | Stmt::OwnMut { dst_reg, .. }
            | Stmt::OwnMove { dst_reg, .. }
            | Stmt::ColRo { dst_reg, .. }
            | Stmt::ColMut { dst_reg, .. }
            | Stmt::TryRet { dst_reg, .. }
                if *dst_reg == target_reg =>
            {
                return Some(node.line);
            }
            Stmt::SplitMut {
                left_reg,
                right_reg,
                ..
            } if *left_reg == target_reg || *right_reg == target_reg => {
                return Some(node.line);
            }
            Stmt::ForRange { idx_reg, body, .. } => {
                if *idx_reg == target_reg {
                    return Some(node.line);
                }
                if let Some(l) = find_reg_def_line_in_block(body, &node.body_children, target_reg) {
                    return Some(l);
                }
            }
            Stmt::WhileLt { body, .. } => {
                if let Some(l) = find_reg_def_line_in_block(body, &node.body_children, target_reg) {
                    return Some(l);
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                if let Some(l) =
                    find_reg_def_line_in_block(then_body, &node.body_children, target_reg)
                {
                    return Some(l);
                }
                if let Some(l) =
                    find_reg_def_line_in_block(else_body, &node.else_children, target_reg)
                {
                    return Some(l);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_first_own_alloc_in_block(stmts: &[Stmt], nodes: &[StmtLineNode]) -> Option<usize> {
    for (stmt, node) in stmts.iter().zip(nodes.iter()) {
        match stmt {
            Stmt::OwnAlloc { .. } => return Some(node.line),
            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                if let Some(l) = find_first_own_alloc_in_block(body, &node.body_children) {
                    return Some(l);
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                if let Some(l) = find_first_own_alloc_in_block(then_body, &node.body_children) {
                    return Some(l);
                }
                if let Some(l) = find_first_own_alloc_in_block(else_body, &node.else_children) {
                    return Some(l);
                }
            }
            _ => {}
        }
    }
    None
}

fn stmt_defines_sub_of(stmts: &[Stmt], target_reg: u32) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Let {
            reg,
            rhs: Rhs::BinOp(BinAluOp::Sub, _, _),
            ..
        } => *reg == target_reg,
        Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
            stmt_defines_sub_of(body, target_reg)
        }
        Stmt::If {
            then_body,
            else_body,
            ..
        } => {
            stmt_defines_sub_of(then_body, target_reg) || stmt_defines_sub_of(else_body, target_reg)
        }
        _ => false,
    })
}

fn func_contains_own_free(stmts: &[Stmt], owner_reg: u32) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::OwnFree { owner_reg: r } => *r == owner_reg,
        Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
            func_contains_own_free(body, owner_reg)
        }
        Stmt::If {
            then_body,
            else_body,
            ..
        } => {
            func_contains_own_free(then_body, owner_reg)
                || func_contains_own_free(else_body, owner_reg)
        }
        _ => false,
    })
}

fn max_reg_in_operand(op: &Operand, max_r: &mut Option<u32>) {
    if let Operand::Reg(r) = *op {
        *max_r = Some(max_r.map_or(r, |m| m.max(r)));
    }
}

fn note_reg(r: u32, max_r: &mut Option<u32>) {
    *max_r = Some(max_r.map_or(r, |m| m.max(r)));
}

fn max_reg_in_rhs(rhs: &Rhs, max_r: &mut Option<u32>) {
    match rhs {
        Rhs::Const(a)
        | Rhs::UnaryOp(_, a)
        | Rhs::Cast(_, a)
        | Rhs::Ok(a)
        | Rhs::Err(a)
        | Rhs::VSplat { value: a, .. }
        | Rhs::VReduce(_, a)
        | Rhs::VExtract { vec: a, .. } => max_reg_in_operand(a, max_r),
        Rhs::Len(r) | Rhs::IsOk(r) | Rhs::UnwrapOk(r) | Rhs::UnwrapErr(r) => note_reg(*r, max_r),
        Rhs::MulChecked(a, b)
        | Rhs::BinOp(_, a, b)
        | Rhs::Cmp(_, a, b)
        | Rhs::VBinOp(_, a, b)
        | Rhs::VCmp(_, a, b)
        | Rhs::VShuffle { lhs: a, rhs: b, .. } => {
            max_reg_in_operand(a, max_r);
            max_reg_in_operand(b, max_r);
        }
        Rhs::Fma(a, b, c)
        | Rhs::Clamp(a, b, c)
        | Rhs::Select(a, b, c)
        | Rhs::VFma(a, b, c)
        | Rhs::VSelect(a, b, c) => {
            max_reg_in_operand(a, max_r);
            max_reg_in_operand(b, max_r);
            max_reg_in_operand(c, max_r);
        }
        Rhs::Load { slice_reg, index } | Rhs::VLoad { slice_reg, index } => {
            note_reg(*slice_reg, max_r);
            max_reg_in_operand(index, max_r);
        }
        Rhs::Q8Load { row, col, .. } => {
            max_reg_in_operand(row, max_r);
            max_reg_in_operand(col, max_r);
        }
        Rhs::Call { args, .. } => {
            for a in args {
                max_reg_in_operand(a, max_r);
            }
        }
        Rhs::Reduce {
            init,
            count,
            idx_reg,
            body,
            yield_op,
            ..
        } => {
            note_reg(*idx_reg, max_r);
            max_reg_in_operand(init, max_r);
            max_reg_in_operand(count, max_r);
            max_reg_in_stmts(body, max_r);
            max_reg_in_operand(yield_op, max_r);
        }
    }
}

fn max_reg_in_stmts(stmts: &[Stmt], max_r: &mut Option<u32>) {
    for stmt in stmts {
        match stmt {
            Stmt::Requires(_) | Stmt::Ensures(_) | Stmt::Break | Stmt::Continue => {}
            Stmt::GuardLe { lhs, rhs } => {
                max_reg_in_operand(lhs, max_r);
                max_reg_in_operand(rhs, max_r);
            }
            Stmt::GuardPow2 { op } => max_reg_in_operand(op, max_r),
            Stmt::ArenaAlloc {
                dst_reg,
                arena_reg,
                count,
                ..
            } => {
                note_reg(*dst_reg, max_r);
                note_reg(*arena_reg, max_r);
                max_reg_in_operand(count, max_r);
            }
            Stmt::OwnAlloc { dst_reg, count, .. } => {
                note_reg(*dst_reg, max_r);
                max_reg_in_operand(count, max_r);
            }
            Stmt::OwnRo {
                dst_reg, owner_reg, ..
            }
            | Stmt::OwnMut {
                dst_reg, owner_reg, ..
            } => {
                note_reg(*dst_reg, max_r);
                note_reg(*owner_reg, max_r);
            }
            Stmt::OwnMove {
                dst_reg, src_reg, ..
            } => {
                note_reg(*dst_reg, max_r);
                note_reg(*src_reg, max_r);
            }
            Stmt::OwnFree { owner_reg } => note_reg(*owner_reg, max_r),
            Stmt::SplitMut {
                src_reg,
                mid,
                left_reg,
                right_reg,
            } => {
                note_reg(*src_reg, max_r);
                max_reg_in_operand(mid, max_r);
                note_reg(*left_reg, max_r);
                note_reg(*right_reg, max_r);
            }
            Stmt::ColRo {
                dst_reg, table_reg, ..
            }
            | Stmt::ColMut {
                dst_reg, table_reg, ..
            } => {
                note_reg(*dst_reg, max_r);
                note_reg(*table_reg, max_r);
            }
            Stmt::TryRet {
                dst_reg, res_reg, ..
            } => {
                note_reg(*dst_reg, max_r);
                note_reg(*res_reg, max_r);
            }
            Stmt::CallVoid { args, .. } => {
                for a in args {
                    max_reg_in_operand(a, max_r);
                }
            }
            Stmt::Let { reg, rhs, .. } => {
                note_reg(*reg, max_r);
                max_reg_in_rhs(rhs, max_r);
            }
            Stmt::Var { reg, init, .. } => {
                note_reg(*reg, max_r);
                max_reg_in_operand(init, max_r);
            }
            Stmt::Set { reg, value } => {
                note_reg(*reg, max_r);
                max_reg_in_operand(value, max_r);
            }
            Stmt::Store {
                slice_reg,
                index,
                value,
            }
            | Stmt::VStore {
                slice_reg,
                index,
                value,
            } => {
                note_reg(*slice_reg, max_r);
                max_reg_in_operand(index, max_r);
                max_reg_in_operand(value, max_r);
            }
            Stmt::Prefetch { slice_reg, index } => {
                note_reg(*slice_reg, max_r);
                max_reg_in_operand(index, max_r);
            }
            Stmt::ForRange {
                idx_reg,
                start,
                end,
                body,
                ..
            } => {
                note_reg(*idx_reg, max_r);
                max_reg_in_operand(start, max_r);
                max_reg_in_operand(end, max_r);
                max_reg_in_stmts(body, max_r);
            }
            Stmt::WhileLt { lhs, rhs, body } => {
                max_reg_in_operand(lhs, max_r);
                max_reg_in_operand(rhs, max_r);
                max_reg_in_stmts(body, max_r);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                max_reg_in_operand(cond, max_r);
                max_reg_in_stmts(then_body, max_r);
                max_reg_in_stmts(else_body, max_r);
            }
            Stmt::Return(opt) => {
                if let Some(op) = opt {
                    max_reg_in_operand(op, max_r);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct FreshRegs {
    next: u32,
}

impl FreshRegs {
    fn for_function(func: &Function) -> Self {
        let mut max_r: Option<u32> = None;
        for p in &func.params {
            note_reg(p.reg, &mut max_r);
        }
        max_reg_in_stmts(&func.body, &mut max_r);
        Self {
            next: max_r.map_or(0, |m| m + 1),
        }
    }

    fn alloc(&mut self) -> u32 {
        let r = self.next;
        self.next += 1;
        r
    }
}

fn src_line(src: &str, line_no: usize) -> Option<&str> {
    if line_no == 0 {
        return None;
    }
    src.lines().nth(line_no - 1)
}

fn indent_of_line(src: &str, line_no: usize) -> String {
    match src_line(src, line_no) {
        Some(line) => line
            .chars()
            .take_while(|c| *c == ' ' || *c == '\t')
            .collect(),
        None => "  ".to_string(),
    }
}

fn format_operand(op: &Operand) -> String {
    match op {
        Operand::Reg(r) => format!("%{r}"),
        Operand::IntLit(v) => v.to_string(),
        Operand::UIntLit(v) => v.to_string(),
        Operand::FloatLit(f) => format!("{f:?}"),
        Operand::BoolLit(b) => b.to_string(),
    }
}

fn operand_defined_before(
    fn_map: &FnLineMap,
    func: &Function,
    op: &Operand,
    insert_line: usize,
) -> bool {
    match op {
        Operand::Reg(r) => fn_map
            .find_reg_def_line(func, *r)
            .is_some_and(|dl| dl < insert_line),
        _ => true,
    }
}

fn atom_defined_before(
    fn_map: &FnLineMap,
    func: &Function,
    atom: DiagAtom,
    insert_line: usize,
) -> bool {
    match atom {
        DiagAtom::Reg(r) | DiagAtom::SliceLen(r) => fn_map
            .find_reg_def_line(func, r)
            .is_some_and(|dl| dl < insert_line),
        DiagAtom::Const(_) => true,
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_len_reg_before(
    fn_map: &FnLineMap,
    func: &Function,
    slice_reg: u32,
    known_len_reg: Option<u32>,
    insert_line: usize,
    indent: &str,
    fresh: &mut FreshRegs,
    len_cache: &mut HashMap<u32, u32>,
    out_lines: &mut Vec<String>,
) -> u32 {
    if let Some(&cached) = len_cache.get(&slice_reg) {
        return cached;
    }
    if let Some(lr) = known_len_reg {
        if fn_map
            .find_reg_def_line(func, lr)
            .is_some_and(|dl| dl < insert_line)
        {
            len_cache.insert(slice_reg, lr);
            return lr;
        }
    }
    let lr = fresh.alloc();
    out_lines.push(format!("{indent}%{lr}:usize = len %{slice_reg}"));
    len_cache.insert(slice_reg, lr);
    lr
}

#[allow(clippy::too_many_arguments)]
fn materialize_diag_atom(
    fn_map: &FnLineMap,
    func: &Function,
    atom: DiagAtom,
    known_len_reg: Option<u32>,
    insert_line: usize,
    indent: &str,
    fresh: &mut FreshRegs,
    len_cache: &mut HashMap<u32, u32>,
    out_lines: &mut Vec<String>,
) -> String {
    match atom {
        DiagAtom::Const(c) => c.to_string(),
        DiagAtom::Reg(r) => format!("%{r}"),
        DiagAtom::SliceLen(s) => {
            let lr = resolve_len_reg_before(
                fn_map,
                func,
                s,
                known_len_reg,
                insert_line,
                indent,
                fresh,
                len_cache,
                out_lines,
            );
            format!("%{lr}")
        }
    }
}

fn patch_verifies(src: &str, patch: &DiagnosticPatch) -> bool {
    let patched = apply_diagnostic_patch(src, patch);
    match parse_sys_noe(&patched) {
        Ok(m) => verify_sys_module(&m).is_ok(),
        Err(_) => false,
    }
}

fn pick_best_patch(src: &str, candidates: Vec<DiagnosticPatch>) -> Option<DiagnosticPatch> {
    if candidates.is_empty() {
        return None;
    }
    for cand in &candidates {
        if patch_verifies(src, cand) {
            return Some(cand.clone());
        }
    }
    candidates.into_iter().next()
}

fn reduce_kind_kw(kind: ReduceKind) -> &'static str {
    match kind {
        ReduceKind::Add => "reduce_add",
        ReduceKind::Max => "reduce_max",
        ReduceKind::Min => "reduce_min",
        ReduceKind::Xor => "reduce_xor",
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_bounds_slice_patch(
    src: &str,
    fn_map: &FnLineMap,
    func: &Function,
    fail_line: usize,
    stmt_path: &[StmtPathStep],
    op: BoundsOpKind,
    slice_reg: u32,
    index: DiagAtom,
    lanes: u16,
    known_len_reg: Option<u32>,
    missing_pow2: Option<(DiagAtom, u32)>,
    add_const_base: Option<(DiagAtom, u64)>,
    affine_2d: Option<&Affine2dContext>,
    split_origin: Option<&SplitOriginContext>,
    len_ge_offset: bool,
    in_reduce: bool,
    has_live_owners: bool,
) -> Option<DiagnosticPatch> {
    let base_fresh = FreshRegs::for_function(func);
    let enclosing = fn_map.resolve_enclosing(func, stmt_path);
    let mut candidates: Vec<DiagnosticPatch> = Vec::new();

    // 1. Missing `guard_pow2` for bitmask `& (cap - 1)`
    if let Some((cap_atom, mask_reg)) = missing_pow2 {
        if !in_reduce && !has_live_owners {
            let insert_line = fn_map
                .find_reg_def_line(func, mask_reg)
                .unwrap_or(fail_line);
            let indent = indent_of_line(src, insert_line);
            let mut fresh = base_fresh;
            let mut len_cache = HashMap::new();
            let mut lines = Vec::new();
            let cap_str = materialize_diag_atom(
                fn_map,
                func,
                cap_atom,
                known_len_reg,
                insert_line,
                &indent,
                &mut fresh,
                &mut len_cache,
                &mut lines,
            );
            lines.push(format!("{indent}guard_pow2 {cap_str}"));
            let cap_is_slice_len = match cap_atom {
                DiagAtom::SliceLen(r) => r == slice_reg,
                DiagAtom::Reg(r) => known_len_reg == Some(r),
                DiagAtom::Const(_) => false,
            };
            if !cap_is_slice_len {
                let len_r = resolve_len_reg_before(
                    fn_map,
                    func,
                    slice_reg,
                    known_len_reg,
                    insert_line,
                    &indent,
                    &mut fresh,
                    &mut len_cache,
                    &mut lines,
                );
                lines.push(format!("{indent}guard <= {cap_str} %{len_r}"));
            }
            candidates.push(DiagnosticPatch {
                insert_before_line: insert_line,
                replace_line: None,
                snippet: lines.join("\n"),
                description: format!(
                    "Guard `{cap_str}` as a power of two before bitmask subtraction so `idx & (n - 1) < len(%{slice_reg})` proves statically"
                ),
            });
        }
    }

    // 2. Unproven `split_mut` split index (`guard <= mid len(src)` before `split_mut`)
    if let Some(sp) = split_origin {
        if !in_reduce && !has_live_owners {
            if let Some(split_node) = fn_map.resolve_path(&sp.split_stmt_path) {
                let insert_line = split_node.line;
                let indent = indent_of_line(src, insert_line);
                let mut fresh = base_fresh;
                let mut len_cache = HashMap::new();
                let mut lines = Vec::new();
                let src_len_r = resolve_len_reg_before(
                    fn_map,
                    func,
                    sp.src_reg,
                    sp.src_len_reg,
                    insert_line,
                    &indent,
                    &mut fresh,
                    &mut len_cache,
                    &mut lines,
                );
                if sp.is_left {
                    let mid_str = materialize_diag_atom(
                        fn_map,
                        func,
                        sp.mid,
                        None,
                        insert_line,
                        &indent,
                        &mut fresh,
                        &mut len_cache,
                        &mut lines,
                    );
                    lines.push(format!("{indent}guard <= {mid_str} %{src_len_r}"));
                } else {
                    match sp.mid {
                        DiagAtom::Const(c) => {
                            lines.push(format!(
                                "{indent}guard <= {} %{src_len_r}",
                                c.saturating_add(1)
                            ));
                        }
                        DiagAtom::Reg(mr) => {
                            let m1 = fresh.alloc();
                            lines.push(format!("{indent}%{m1}:usize = add %{mr} 1"));
                            lines.push(format!("{indent}guard <= %{m1} %{src_len_r}"));
                        }
                        DiagAtom::SliceLen(sr) => {
                            let mr = resolve_len_reg_before(
                                fn_map,
                                func,
                                sr,
                                None,
                                insert_line,
                                &indent,
                                &mut fresh,
                                &mut len_cache,
                                &mut lines,
                            );
                            let m1 = fresh.alloc();
                            lines.push(format!("{indent}%{m1}:usize = add %{mr} 1"));
                            lines.push(format!("{indent}guard <= %{m1} %{src_len_r}"));
                        }
                    }
                }
                candidates.push(DiagnosticPatch {
                    insert_before_line: insert_line,
                    replace_line: None,
                    snippet: lines.join("\n"),
                    description: format!(
                        "Guard `split_mut` split point against `len(%{})` before splitting",
                        sp.src_reg
                    ),
                });
            }
        }
    }

    // 3. 2D Affine (`row * stride + col`): hoist `mul_checked` + `guard <=` outside outer loop
    if lanes == 1 && !has_live_owners {
        if let Some(a2d) = affine_2d {
            if a2d.col_lt_stride_proven {
                let row_for = enclosing.iter().find_map(|f| match f.stmt {
                    Stmt::ForRange { idx_reg, end, .. } if a2d.row == DiagAtom::Reg(*idx_reg) => {
                        Some((f.node.line, end))
                    }
                    _ => None,
                });
                if let Some((row_loop_line, row_end)) = row_for {
                    let outer_loop_line = enclosing
                        .iter()
                        .find_map(|f| match f.stmt {
                            Stmt::ForRange { .. }
                            | Stmt::WhileLt { .. }
                            | Stmt::Let {
                                rhs: Rhs::Reduce { .. },
                                ..
                            } => Some(f.node.line),
                            _ => None,
                        })
                        .unwrap_or(row_loop_line);
                    if operand_defined_before(fn_map, func, row_end, outer_loop_line)
                        && atom_defined_before(fn_map, func, a2d.stride, outer_loop_line)
                    {
                        let indent = indent_of_line(src, outer_loop_line);
                        let mut fresh = base_fresh;
                        let mut len_cache = HashMap::new();
                        let mut lines = Vec::new();
                        let len_r = resolve_len_reg_before(
                            fn_map,
                            func,
                            slice_reg,
                            known_len_reg,
                            outer_loop_line,
                            &indent,
                            &mut fresh,
                            &mut len_cache,
                            &mut lines,
                        );
                        if let Some(cm_reg) = a2d.existing_checked_mul {
                            if fn_map
                                .find_reg_def_line(func, cm_reg)
                                .is_some_and(|dl| dl < outer_loop_line)
                            {
                                lines.push(format!("{indent}guard <= %{cm_reg} %{len_r}"));
                            } else {
                                let stride_str = materialize_diag_atom(
                                    fn_map,
                                    func,
                                    a2d.stride,
                                    None,
                                    outer_loop_line,
                                    &indent,
                                    &mut fresh,
                                    &mut len_cache,
                                    &mut lines,
                                );
                                let prod = fresh.alloc();
                                lines.push(format!(
                                    "{indent}%{prod}:usize = mul_checked {} {stride_str}",
                                    format_operand(row_end)
                                ));
                                lines.push(format!("{indent}guard <= %{prod} %{len_r}"));
                            }
                        } else if let (Operand::IntLit(rc), DiagAtom::Const(sc)) =
                            (row_end, a2d.stride)
                        {
                            if *rc >= 0 {
                                if let Some(prod_c) = (*rc as u64).checked_mul(sc) {
                                    lines.push(format!("{indent}guard <= {prod_c} %{len_r}"));
                                }
                            }
                        } else {
                            let stride_str = materialize_diag_atom(
                                fn_map,
                                func,
                                a2d.stride,
                                None,
                                outer_loop_line,
                                &indent,
                                &mut fresh,
                                &mut len_cache,
                                &mut lines,
                            );
                            let prod = fresh.alloc();
                            lines.push(format!(
                                "{indent}%{prod}:usize = mul_checked {} {stride_str}",
                                format_operand(row_end)
                            ));
                            lines.push(format!("{indent}guard <= %{prod} %{len_r}"));
                        }
                        if lines.len() >= 2
                            || lines.iter().any(|l| l.trim_start().starts_with("guard "))
                        {
                            candidates.push(DiagnosticPatch {
                                insert_before_line: outer_loop_line,
                                replace_line: None,
                                snippet: lines.join("\n"),
                                description: format!(
                                    "Establish overflow-checked 2D capacity `rows * stride <= len(%{slice_reg})` before outer loop"
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    // 4. Hoisted `for_range` / `par_for` / `while_lt` / `reduce_*` loop guard & sliding-window fix
    if !has_live_owners {
        for frame in enclosing.iter().rev() {
            match frame.stmt {
                Stmt::ForRange {
                    idx_reg,
                    start,
                    end,
                    parallel,
                    ..
                } => {
                    let loop_line = frame.node.line;
                    let indent = indent_of_line(src, loop_line);
                    let kw = if *parallel { "par_for" } else { "for_range" };
                    if lanes == 1 && index == DiagAtom::Reg(*idx_reg) {
                        if operand_defined_before(fn_map, func, end, loop_line) {
                            let mut fresh = base_fresh;
                            let mut len_cache = HashMap::new();
                            let mut lines = Vec::new();
                            let len_r = resolve_len_reg_before(
                                fn_map,
                                func,
                                slice_reg,
                                known_len_reg,
                                loop_line,
                                &indent,
                                &mut fresh,
                                &mut len_cache,
                                &mut lines,
                            );
                            lines
                                .push(format!("{indent}guard <= {} %{len_r}", format_operand(end)));
                            candidates.push(DiagnosticPatch {
                                insert_before_line: loop_line,
                                replace_line: None,
                                snippet: lines.join("\n"),
                                description: format!(
                                    "Guard loop upper bound `{} <= len(%{slice_reg})` before `{kw}`",
                                    format_operand(end)
                                ),
                            });
                        }
                    } else if lanes == 1 {
                        if let Some((DiagAtom::Reg(base_r), k)) = add_const_base {
                            if base_r == *idx_reg && k >= 1 {
                                let end_is_len_or_sub = match end {
                                    Operand::Reg(er) => {
                                        known_len_reg == Some(*er)
                                            || stmt_defines_sub_of(func.executable_body(), *er)
                                    }
                                    _ => false,
                                };

                                // Sliding-window loop upper-bound clamp: `sub %len k`
                                let mut fresh_sw = base_fresh;
                                let mut len_cache_sw = HashMap::new();
                                let mut sw_lines = Vec::new();
                                let len_r = resolve_len_reg_before(
                                    fn_map,
                                    func,
                                    slice_reg,
                                    known_len_reg,
                                    loop_line,
                                    &indent,
                                    &mut fresh_sw,
                                    &mut len_cache_sw,
                                    &mut sw_lines,
                                );
                                if !len_ge_offset {
                                    sw_lines.push(format!("{indent}guard <= {k} %{len_r}"));
                                }
                                let new_end = fresh_sw.alloc();
                                sw_lines
                                    .push(format!("{indent}%{new_end}:usize = sub %{len_r} {k}"));
                                sw_lines.push(format!(
                                    "{indent}{kw} %{idx_reg} {} %{new_end}",
                                    format_operand(start)
                                ));
                                let sw_patch = DiagnosticPatch {
                                    insert_before_line: loop_line,
                                    replace_line: Some(loop_line),
                                    snippet: sw_lines.join("\n"),
                                    description: format!(
                                        "Tighten `{kw}` upper bound to `len(%{slice_reg}) - {k}` so `%{idx_reg} + {k} < len(%{slice_reg})`"
                                    ),
                                };

                                // Hoisted `end + k <= len` guard (best when `end` is a parameter)
                                let hoist_patch = if !end_is_len_or_sub
                                    && operand_defined_before(fn_map, func, end, loop_line)
                                {
                                    let mut fresh_h = base_fresh;
                                    let mut len_cache_h = HashMap::new();
                                    let mut h_lines = Vec::new();
                                    let len_rh = resolve_len_reg_before(
                                        fn_map,
                                        func,
                                        slice_reg,
                                        known_len_reg,
                                        loop_line,
                                        &indent,
                                        &mut fresh_h,
                                        &mut len_cache_h,
                                        &mut h_lines,
                                    );
                                    match end {
                                        Operand::IntLit(ev) if *ev >= 0 => {
                                            h_lines.push(format!(
                                                "{indent}guard <= {} %{len_rh}",
                                                (*ev as u64).saturating_add(k)
                                            ));
                                        }
                                        _ => {
                                            let need = fresh_h.alloc();
                                            h_lines.push(format!(
                                                "{indent}%{need}:usize = add {} {k}",
                                                format_operand(end)
                                            ));
                                            h_lines.push(format!(
                                                "{indent}guard <= %{need} %{len_rh}"
                                            ));
                                        }
                                    }
                                    Some(DiagnosticPatch {
                                        insert_before_line: loop_line,
                                        replace_line: None,
                                        snippet: h_lines.join("\n"),
                                        description: format!(
                                            "Guard `{} + {k} <= len(%{slice_reg})` before `{kw}`",
                                            format_operand(end)
                                        ),
                                    })
                                } else {
                                    None
                                };

                                if end_is_len_or_sub {
                                    candidates.push(sw_patch);
                                    if let Some(hp) = hoist_patch {
                                        candidates.push(hp);
                                    }
                                } else {
                                    if let Some(hp) = hoist_patch {
                                        candidates.push(hp);
                                    }
                                    candidates.push(sw_patch);
                                }
                            }
                        }
                    }
                    break;
                }
                Stmt::WhileLt { lhs, rhs, .. } => {
                    let loop_line = frame.node.line;
                    let indent = indent_of_line(src, loop_line);
                    if lanes == 1
                        && matches!(lhs, Operand::Reg(lr) if index == DiagAtom::Reg(*lr))
                        && operand_defined_before(fn_map, func, rhs, loop_line)
                    {
                        let mut fresh = base_fresh;
                        let mut len_cache = HashMap::new();
                        let mut lines = Vec::new();
                        let len_r = resolve_len_reg_before(
                            fn_map,
                            func,
                            slice_reg,
                            known_len_reg,
                            loop_line,
                            &indent,
                            &mut fresh,
                            &mut len_cache,
                            &mut lines,
                        );
                        lines.push(format!("{indent}guard <= {} %{len_r}", format_operand(rhs)));
                        candidates.push(DiagnosticPatch {
                            insert_before_line: loop_line,
                            replace_line: None,
                            snippet: lines.join("\n"),
                            description: format!(
                                "Guard `while_lt` upper bound `{} <= len(%{slice_reg})` before loop",
                                format_operand(rhs)
                            ),
                        });
                    }
                    break;
                }
                Stmt::Let {
                    reg: red_dst,
                    ty: red_ty,
                    rhs:
                        Rhs::Reduce {
                            kind,
                            init,
                            count,
                            idx_reg,
                            ..
                        },
                } => {
                    let red_line = frame.node.line;
                    let indent = indent_of_line(src, red_line);
                    if index == DiagAtom::Reg(*idx_reg)
                        && operand_defined_before(fn_map, func, count, red_line)
                    {
                        let mut fresh = base_fresh;
                        let mut len_cache = HashMap::new();
                        let mut lines = Vec::new();
                        let len_r = resolve_len_reg_before(
                            fn_map,
                            func,
                            slice_reg,
                            known_len_reg,
                            red_line,
                            &indent,
                            &mut fresh,
                            &mut len_cache,
                            &mut lines,
                        );
                        if lanes == 1 {
                            lines.push(format!(
                                "{indent}guard <= {} %{len_r}",
                                format_operand(count)
                            ));
                        } else {
                            let need = fresh.alloc();
                            lines.push(format!(
                                "{indent}%{need}:usize = add {} {}",
                                format_operand(count),
                                u64::from(lanes - 1)
                            ));
                            lines.push(format!("{indent}guard <= %{need} %{len_r}"));
                        }
                        candidates.push(DiagnosticPatch {
                            insert_before_line: red_line,
                            replace_line: None,
                            snippet: lines.join("\n"),
                            description: format!(
                                "Guard `{}` trip count against `len(%{slice_reg})` before reduction",
                                reduce_kind_kw(*kind)
                            ),
                        });
                    } else if lanes == 1 {
                        if let Some((DiagAtom::Reg(base_r), k)) = add_const_base {
                            if base_r == *idx_reg && k >= 1 {
                                let mut fresh = base_fresh;
                                let mut len_cache = HashMap::new();
                                let mut lines = Vec::new();
                                let len_r = resolve_len_reg_before(
                                    fn_map,
                                    func,
                                    slice_reg,
                                    known_len_reg,
                                    red_line,
                                    &indent,
                                    &mut fresh,
                                    &mut len_cache,
                                    &mut lines,
                                );
                                if !len_ge_offset {
                                    lines.push(format!("{indent}guard <= {k} %{len_r}"));
                                }
                                let new_cnt = fresh.alloc();
                                lines.push(format!("{indent}%{new_cnt}:usize = sub %{len_r} {k}"));
                                lines.push(format!(
                                    "{indent}%{red_dst}:{} = {} {} %{new_cnt} %{idx_reg}",
                                    red_ty.display_name(),
                                    reduce_kind_kw(*kind),
                                    format_operand(init)
                                ));
                                candidates.push(DiagnosticPatch {
                                    insert_before_line: red_line,
                                    replace_line: Some(red_line),
                                    snippet: lines.join("\n"),
                                    description: format!(
                                        "Tighten `{}` trip count to `len(%{slice_reg}) - {k}`",
                                        reduce_kind_kw(*kind)
                                    ),
                                });
                            }
                        }
                    }
                    break;
                }
                _ => {}
            }
        }
    }

    // 5. Direct local guard before failing memory op (universal 1-turn fallback)
    if !in_reduce {
        let insert_line = if has_live_owners {
            fn_map
                .find_first_own_alloc_line(func)
                .filter(|&al| {
                    al < fail_line
                        && atom_defined_before(fn_map, func, index, al)
                        && fn_map
                            .find_reg_def_line(func, slice_reg)
                            .is_some_and(|dl| dl < al)
                })
                .unwrap_or(fail_line)
        } else {
            fail_line
        };
        let indent = indent_of_line(src, insert_line);
        let mut fresh = base_fresh;
        let mut len_cache = HashMap::new();
        let mut lines = Vec::new();
        let len_r = resolve_len_reg_before(
            fn_map,
            func,
            slice_reg,
            known_len_reg,
            insert_line,
            &indent,
            &mut fresh,
            &mut len_cache,
            &mut lines,
        );
        let offset = u64::from(lanes);
        match index {
            DiagAtom::Const(c) => {
                lines.push(format!(
                    "{indent}guard <= {} %{len_r}",
                    c.saturating_add(offset)
                ));
            }
            DiagAtom::Reg(r) => {
                let end_r = fresh.alloc();
                lines.push(format!("{indent}%{end_r}:usize = add %{r} {offset}"));
                lines.push(format!("{indent}guard <= %{end_r} %{len_r}"));
            }
            DiagAtom::SliceLen(sr) => {
                let sr_len = resolve_len_reg_before(
                    fn_map,
                    func,
                    sr,
                    None,
                    insert_line,
                    &indent,
                    &mut fresh,
                    &mut len_cache,
                    &mut lines,
                );
                let end_r = fresh.alloc();
                lines.push(format!("{indent}%{end_r}:usize = add %{sr_len} {offset}"));
                lines.push(format!("{indent}guard <= %{end_r} %{len_r}"));
            }
        }
        let op_name = match op {
            BoundsOpKind::Load => "ld",
            BoundsOpKind::Store => "st",
            BoundsOpKind::VLoad => "v_load",
            BoundsOpKind::VStore => "v_store",
        };
        let goal_desc = if lanes == 1 {
            format!("index < len(%{slice_reg})")
        } else {
            format!("index + {lanes} <= len(%{slice_reg})")
        };
        candidates.push(DiagnosticPatch {
            insert_before_line: insert_line,
            replace_line: None,
            snippet: lines.join("\n"),
            description: format!(
                "Insert compile-time proof guard `{goal_desc}` before `{op_name}`"
            ),
        });
    }

    pick_best_patch(src, candidates)
}

#[allow(clippy::too_many_arguments)]
fn synthesize_bounds_q8_patch(
    src: &str,
    fn_map: &FnLineMap,
    func: &Function,
    fail_line: usize,
    stmt_path: &[StmtPathStep],
    cell_id: u16,
    axis: Q8Axis,
    row: DiagAtom,
    col: DiagAtom,
    rows: u16,
    cols: u16,
    row_unproven: bool,
    col_unproven: bool,
    in_reduce: bool,
    has_live_owners: bool,
) -> Option<DiagnosticPatch> {
    let base_fresh = FreshRegs::for_function(func);
    let enclosing = fn_map.resolve_enclosing(func, stmt_path);
    let mut candidates = Vec::new();

    // If inside `for_range` and only the single failing axis matches the loop index, hoist guard
    if !has_live_owners && (row_unproven ^ col_unproven) {
        let (target_atom, dim) = if row_unproven {
            (row, rows)
        } else {
            (col, cols)
        };
        for frame in enclosing.iter().rev() {
            if let Stmt::ForRange { idx_reg, end, .. } = frame.stmt {
                if target_atom == DiagAtom::Reg(*idx_reg)
                    && operand_defined_before(fn_map, func, end, frame.node.line)
                {
                    let indent = indent_of_line(src, frame.node.line);
                    candidates.push(DiagnosticPatch {
                        insert_before_line: frame.node.line,
                        replace_line: None,
                        snippet: format!("{indent}guard <= {} {dim}", format_operand(end)),
                        description: format!(
                            "Guard `q8_ld ~{cell_id}` loop bound `{} <= {dim}` before `for_range`",
                            format_operand(end)
                        ),
                    });
                    break;
                }
            }
        }
    }

    if !in_reduce {
        let indent = indent_of_line(src, fail_line);
        let mut fresh = base_fresh;
        let mut lines = Vec::new();
        if row_unproven {
            match row {
                DiagAtom::Reg(r) => {
                    let r1 = fresh.alloc();
                    lines.push(format!("{indent}%{r1}:usize = add %{r} 1"));
                    lines.push(format!("{indent}guard <= %{r1} {rows}"));
                }
                DiagAtom::Const(c) => {
                    lines.push(format!("{indent}guard <= {} {rows}", c.saturating_add(1)));
                }
                DiagAtom::SliceLen(s) => {
                    let sl = fresh.alloc();
                    let r1 = fresh.alloc();
                    lines.push(format!("{indent}%{sl}:usize = len %{s}"));
                    lines.push(format!("{indent}%{r1}:usize = add %{sl} 1"));
                    lines.push(format!("{indent}guard <= %{r1} {rows}"));
                }
            }
        }
        if col_unproven {
            match col {
                DiagAtom::Reg(c) => {
                    let c1 = fresh.alloc();
                    lines.push(format!("{indent}%{c1}:usize = add %{c} 1"));
                    lines.push(format!("{indent}guard <= %{c1} {cols}"));
                }
                DiagAtom::Const(c) => {
                    lines.push(format!("{indent}guard <= {} {cols}", c.saturating_add(1)));
                }
                DiagAtom::SliceLen(s) => {
                    let sl = fresh.alloc();
                    let c1 = fresh.alloc();
                    lines.push(format!("{indent}%{sl}:usize = len %{s}"));
                    lines.push(format!("{indent}%{c1}:usize = add %{sl} 1"));
                    lines.push(format!("{indent}guard <= %{c1} {cols}"));
                }
            }
        }
        let axis_desc = match (row_unproven, col_unproven, axis) {
            (true, true, _) => format!("row < {rows}` and `col < {cols}"),
            (true, false, _) => format!("row < {rows}"),
            (false, true, _) => format!("col < {cols}"),
            (false, false, Q8Axis::Row) => format!("row < {rows}"),
            (false, false, Q8Axis::Col) => format!("col < {cols}"),
        };
        candidates.push(DiagnosticPatch {
            insert_before_line: fail_line,
            replace_line: None,
            snippet: lines.join("\n"),
            description: format!("Guard `{axis_desc}` before `q8_ld ~{cell_id}`"),
        });
    }

    pick_best_patch(src, candidates)
}

fn synthesize_requires_patch(
    src: &str,
    fn_map: &FnLineMap,
    func: &Function,
    fail_line: usize,
    callee: &str,
    clauses: &[SubstContractObligation],
    has_live_owners: bool,
) -> Option<DiagnosticPatch> {
    if clauses.is_empty() {
        return None;
    }
    let insert_line = if has_live_owners {
        fn_map
            .find_first_own_alloc_line(func)
            .filter(|&al| al < fail_line)
            .unwrap_or(fail_line)
    } else {
        fail_line
    };
    let indent = indent_of_line(src, insert_line);
    let mut fresh = FreshRegs::for_function(func);
    let mut len_cache = HashMap::new();
    let mut lines = Vec::new();

    for ob in clauses {
        match ob {
            SubstContractObligation::Pow2 {
                target,
                known_len_reg,
            } => {
                let t_str = materialize_diag_atom(
                    fn_map,
                    func,
                    *target,
                    *known_len_reg,
                    insert_line,
                    &indent,
                    &mut fresh,
                    &mut len_cache,
                    &mut lines,
                );
                lines.push(format!("{indent}guard_pow2 {t_str}"));
            }
            SubstContractObligation::Cmp {
                op,
                lhs,
                rhs,
                lhs_len_reg,
                rhs_len_reg,
                ..
            } => {
                let l_str = materialize_diag_atom(
                    fn_map,
                    func,
                    *lhs,
                    *lhs_len_reg,
                    insert_line,
                    &indent,
                    &mut fresh,
                    &mut len_cache,
                    &mut lines,
                );
                let r_str = materialize_diag_atom(
                    fn_map,
                    func,
                    *rhs,
                    *rhs_len_reg,
                    insert_line,
                    &indent,
                    &mut fresh,
                    &mut len_cache,
                    &mut lines,
                );
                match op {
                    ContractCmp::Le => {
                        lines.push(format!("{indent}guard <= {l_str} {r_str}"));
                    }
                    ContractCmp::Ge => {
                        lines.push(format!("{indent}guard <= {r_str} {l_str}"));
                    }
                    ContractCmp::Lt => {
                        if let DiagAtom::Const(c) = lhs {
                            lines.push(format!("{indent}guard <= {} {r_str}", c.saturating_add(1)));
                        } else {
                            let l1 = fresh.alloc();
                            lines.push(format!("{indent}%{l1}:usize = add {l_str} 1"));
                            lines.push(format!("{indent}guard <= %{l1} {r_str}"));
                        }
                    }
                    ContractCmp::Gt => {
                        if let DiagAtom::Const(c) = rhs {
                            lines.push(format!("{indent}guard <= {} {l_str}", c.saturating_add(1)));
                        } else {
                            let r1 = fresh.alloc();
                            lines.push(format!("{indent}%{r1}:usize = add {r_str} 1"));
                            lines.push(format!("{indent}guard <= %{r1} {l_str}"));
                        }
                    }
                    ContractCmp::Eq => {
                        lines.push(format!("{indent}guard <= {l_str} {r_str}"));
                        lines.push(format!("{indent}guard <= {r_str} {l_str}"));
                    }
                }
            }
        }
    }

    let primary = DiagnosticPatch {
        insert_before_line: insert_line,
        replace_line: None,
        snippet: lines.join("\n"),
        description: format!("Establish `{callee}` `requires` precondition guard(s) before `call`"),
    };
    pick_best_patch(src, vec![primary])
}

#[allow(clippy::too_many_arguments)]
fn synthesize_ensures_patch(
    src: &str,
    fn_map: &FnLineMap,
    func: &Function,
    fail_line: usize,
    obligation: &SubstContractObligation,
    is_early_exit: bool,
    ret_reg: Option<u32>,
    ret_const: Option<u64>,
    ret_is_own: bool,
    clause: &ContractClause,
) -> Option<DiagnosticPatch> {
    let mut candidates = Vec::new();

    if is_early_exit {
        // Early exit returns default `0`, which failed `ensures`: strengthen function `requires`
        if let ContractClause::Cmp { op, lhs, rhs } = clause {
            let other_expr = if matches!(lhs, ContractExpr::RetVal | ContractExpr::RetLen) {
                Some((*op, rhs))
            } else if matches!(rhs, ContractExpr::RetVal | ContractExpr::RetLen) {
                let flipped = match op {
                    ContractCmp::Le => ContractCmp::Ge,
                    ContractCmp::Lt => ContractCmp::Gt,
                    ContractCmp::Ge => ContractCmp::Le,
                    ContractCmp::Gt => ContractCmp::Lt,
                    ContractCmp::Eq => ContractCmp::Eq,
                };
                Some((flipped, lhs))
            } else {
                None
            };
            if let Some((ContractCmp::Lt, other)) = other_expr {
                let hdr_insert = fn_map.fn_line + 1;
                let indent = indent_of_line(src, hdr_insert);
                let ind = if indent.is_empty() {
                    "  ".to_string()
                } else {
                    indent
                };
                candidates.push(DiagnosticPatch {
                    insert_before_line: hdr_insert,
                    replace_line: None,
                    snippet: format!("{ind}requires <= 1 {other}"),
                    description: format!(
                        "Add `requires <= 1 {other}` so default early-exit `0` satisfies `ensures {clause}`"
                    ),
                });
            }
        }
        return pick_best_patch(src, candidates);
    }

    // Standard `ensures` failure at `ret <val>` (non-own `usize` return)
    if !ret_is_own {
        let ret_op_str = ret_reg
            .map(|r| format!("%{r}"))
            .or_else(|| ret_const.map(|c| c.to_string()))?;
        let indent = indent_of_line(src, fail_line);
        let base_fresh = FreshRegs::for_function(func);

        match (clause, obligation) {
            (
                ContractClause::Cmp {
                    op: raw_op,
                    lhs: raw_l,
                    rhs: raw_r,
                },
                SubstContractObligation::Cmp {
                    lhs,
                    rhs,
                    lhs_len_reg,
                    rhs_len_reg,
                    rhs_ge_one,
                    ..
                },
            ) => {
                let ret_on_left = matches!(raw_l, ContractExpr::RetVal);
                let (rel, other_atom, other_len_reg, other_expr) = if ret_on_left {
                    (*raw_op, *rhs, *rhs_len_reg, raw_r)
                } else {
                    let flipped = match raw_op {
                        ContractCmp::Le => ContractCmp::Ge,
                        ContractCmp::Lt => ContractCmp::Gt,
                        ContractCmp::Ge => ContractCmp::Le,
                        ContractCmp::Gt => ContractCmp::Lt,
                        ContractCmp::Eq => ContractCmp::Eq,
                    };
                    (flipped, *lhs, *lhs_len_reg, raw_l)
                };

                let mut fresh = base_fresh;
                let mut len_cache = HashMap::new();
                let mut lines = Vec::new();
                let other_str = materialize_diag_atom(
                    fn_map,
                    func,
                    other_atom,
                    other_len_reg,
                    fail_line,
                    &indent,
                    &mut fresh,
                    &mut len_cache,
                    &mut lines,
                );

                match rel {
                    ContractCmp::Le => {
                        let clamped = fresh.alloc();
                        lines.push(format!(
                            "{indent}%{clamped}:usize = min {ret_op_str} {other_str}"
                        ));
                        lines.push(format!("{indent}ret %{clamped}"));
                        candidates.push(DiagnosticPatch {
                            insert_before_line: fail_line,
                            replace_line: Some(fail_line),
                            snippet: lines.join("\n"),
                            description: format!(
                                "Clamp returned value with `min {ret_op_str} {other_str}` to satisfy `ensures {clause}`"
                            ),
                        });
                    }
                    ContractCmp::Lt => {
                        if ret_on_left && *rhs_ge_one
                            || matches!(other_atom, DiagAtom::Const(c) if c >= 1)
                        {
                            let clamped = fresh.alloc();
                            match other_atom {
                                DiagAtom::Const(c) if c >= 1 => {
                                    lines.push(format!(
                                        "{indent}%{clamped}:usize = min {ret_op_str} {}",
                                        c - 1
                                    ));
                                }
                                _ => {
                                    let max_idx = fresh.alloc();
                                    lines.push(format!(
                                        "{indent}%{max_idx}:usize = sub {other_str} 1"
                                    ));
                                    lines.push(format!(
                                        "{indent}%{clamped}:usize = min {ret_op_str} %{max_idx}"
                                    ));
                                }
                            }
                            lines.push(format!("{indent}ret %{clamped}"));
                            candidates.push(DiagnosticPatch {
                                insert_before_line: fail_line,
                                replace_line: Some(fail_line),
                                snippet: lines.join("\n"),
                                description: format!(
                                    "Clamp returned value below `{other_expr}` to satisfy `ensures {clause}`"
                                ),
                            });
                        } else {
                            let hdr_insert = fn_map.fn_line + 1;
                            let hdr_indent = "  ";
                            candidates.push(DiagnosticPatch {
                                insert_before_line: hdr_insert,
                                replace_line: None,
                                snippet: format!("{hdr_indent}requires <= 1 {other_expr}"),
                                description: format!(
                                    "Add `requires <= 1 {other_expr}` precondition for `ensures {clause}`"
                                ),
                            });
                        }
                    }
                    ContractCmp::Ge => {
                        let clamped = fresh.alloc();
                        lines.push(format!(
                            "{indent}%{clamped}:usize = max {ret_op_str} {other_str}"
                        ));
                        lines.push(format!("{indent}ret %{clamped}"));
                        candidates.push(DiagnosticPatch {
                            insert_before_line: fail_line,
                            replace_line: Some(fail_line),
                            snippet: lines.join("\n"),
                            description: format!(
                                "Clamp returned value with `max {ret_op_str} {other_str}` to satisfy `ensures {clause}`"
                            ),
                        });
                    }
                    ContractCmp::Gt => {
                        let clamped = fresh.alloc();
                        match other_atom {
                            DiagAtom::Const(c) => {
                                lines.push(format!(
                                    "{indent}%{clamped}:usize = max {ret_op_str} {}",
                                    c.saturating_add(1)
                                ));
                            }
                            _ => {
                                let lo = fresh.alloc();
                                lines.push(format!("{indent}%{lo}:usize = add {other_str} 1"));
                                lines.push(format!(
                                    "{indent}%{clamped}:usize = max {ret_op_str} %{lo}"
                                ));
                            }
                        }
                        lines.push(format!("{indent}ret %{clamped}"));
                        candidates.push(DiagnosticPatch {
                            insert_before_line: fail_line,
                            replace_line: Some(fail_line),
                            snippet: lines.join("\n"),
                            description: format!(
                                "Clamp returned value above `{other_expr}` to satisfy `ensures {clause}`"
                            ),
                        });
                    }
                    ContractCmp::Eq => {
                        lines.push(format!("{indent}ret {other_str}"));
                        candidates.push(DiagnosticPatch {
                            insert_before_line: fail_line,
                            replace_line: Some(fail_line),
                            snippet: lines.join("\n"),
                            description: format!(
                                "Return `{other_str}` directly to satisfy `ensures {clause}`"
                            ),
                        });
                    }
                }
            }
            (ContractClause::Pow2(_), SubstContractObligation::Pow2 { .. }) => {
                candidates.push(DiagnosticPatch {
                    insert_before_line: fail_line,
                    replace_line: Some(fail_line),
                    snippet: format!("{indent}ret 1"),
                    description: format!("Return power-of-two value to satisfy `ensures {clause}`"),
                });
            }
            _ => {}
        }
    }

    pick_best_patch(src, candidates)
}

fn synthesize_readonly_patch(
    src: &str,
    fn_map: &FnLineMap,
    func: &Function,
    slice_reg: u32,
    is_soa_table: bool,
) -> Option<DiagnosticPatch> {
    let def_line = fn_map.find_reg_def_line(func, slice_reg)?;
    let orig = src_line(src, def_line)?;
    if def_line == fn_map.fn_line {
        let (from_pat, to_pat) = if is_soa_table {
            (
                format!("%{slice_reg}:soa_ro<"),
                format!("%{slice_reg}:soa_mut<"),
            )
        } else {
            (format!("%{slice_reg}:ro<"), format!("%{slice_reg}:mut<"))
        };
        if orig.contains(&from_pat) {
            let replaced = orig.replacen(&from_pat, &to_pat, 1);
            return Some(DiagnosticPatch {
                insert_before_line: def_line,
                replace_line: Some(def_line),
                snippet: replaced,
                description: format!(
                    "Upgrade parameter `%{slice_reg}` from read-only to exclusive mutable capability"
                ),
            });
        }
    } else {
        let trimmed = orig.trim_start();
        if trimmed.starts_with("own_ro ") {
            let replaced = orig
                .replacen("own_ro ", "own_mut ", 1)
                .replacen(":ro<", ":mut<", 1);
            return Some(DiagnosticPatch {
                insert_before_line: def_line,
                replace_line: Some(def_line),
                snippet: replaced,
                description: format!(
                    "Upgrade borrow `%{slice_reg}` from `own_ro` to exclusive `own_mut`"
                ),
            });
        }
        if trimmed.starts_with("col_ro ") {
            let replaced = orig
                .replacen("col_ro ", "col_mut ", 1)
                .replacen(":ro<", ":mut<", 1);
            return Some(DiagnosticPatch {
                insert_before_line: def_line,
                replace_line: Some(def_line),
                snippet: replaced,
                description: format!(
                    "Upgrade column projection `%{slice_reg}` from `col_ro` to exclusive `col_mut`"
                ),
            });
        }
    }
    None
}

fn replace_reg_tokens_once_each(
    line: &str,
    target_reg: u32,
    first_rep: u32,
    second_rep: u32,
) -> Option<String> {
    let target = format!("%{target_reg}");
    let rep1 = format!("%{first_rep}");
    let rep2 = format!("%{second_rep}");
    let call_pos = line.find("call ")?;
    let (prefix, call_part) = line.split_at(call_pos);
    let mut out = String::from(prefix);
    let mut seen = 0usize;
    let bytes = call_part.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = &call_part[start..i];
        if tok == target {
            seen += 1;
            if seen == 1 {
                out.push_str(&rep1);
            } else if seen == 2 {
                out.push_str(&rep2);
            } else {
                out.push_str(tok);
            }
        } else {
            out.push_str(tok);
        }
    }
    (seen >= 2).then_some(out)
}

fn synthesize_linear_alias_patch(
    src: &str,
    func: &Function,
    fail_line: usize,
    aliased_reg: u32,
    is_call_self_alias: bool,
) -> Option<DiagnosticPatch> {
    let indent = indent_of_line(src, fail_line);
    if is_call_self_alias {
        if let Some(orig) = src_line(src, fail_line) {
            let mut fresh = FreshRegs::for_function(func);
            let len_r = fresh.alloc();
            let mid_r = fresh.alloc();
            let left_r = fresh.alloc();
            let right_r = fresh.alloc();
            if let Some(rewritten_call) =
                replace_reg_tokens_once_each(orig, aliased_reg, left_r, right_r)
            {
                let snippet = format!(
                    "{indent}%{len_r}:usize = len %{aliased_reg}\n\
                     {indent}%{mid_r}:usize = shr %{len_r} 1\n\
                     {indent}split_mut %{aliased_reg} %{mid_r} -> %{left_r} %{right_r}\n\
                     {rewritten_call}"
                );
                let cand = DiagnosticPatch {
                    insert_before_line: fail_line,
                    replace_line: Some(fail_line),
                    snippet,
                    description: format!(
                        "Split `%{aliased_reg}` via `split_mut` into disjoint `mut<T>` halves `%{left_r}` and `%{right_r}` before `call`"
                    ),
                };
                return Some(cand);
            }
        }
    }
    Some(DiagnosticPatch {
        insert_before_line: fail_line,
        replace_line: None,
        snippet: format!(
            "{indent}// Pass distinct non-aliasing slice registers instead of reusing %{aliased_reg}"
        ),
        description: format!(
            "Eliminate linear mutable slice aliasing on `%{aliased_reg}`"
        ),
    })
}

fn replace_operand_reg_token(line: &str, old_reg: u32, new_reg: u32) -> Option<String> {
    let old_tok = format!("%{old_reg}");
    let new_tok = format!("%{new_reg}");
    let mut out = String::with_capacity(line.len());
    let mut replaced = false;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut tok_idx = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = &line[start..i];
        // Replace operand occurrences (skip index 0 opcode or LHS `%dst:ty` binding)
        if tok_idx > 0 && tok == old_tok {
            out.push_str(&new_tok);
            replaced = true;
        } else {
            out.push_str(tok);
        }
        tok_idx += 1;
    }
    replaced.then_some(out)
}

#[allow(clippy::too_many_arguments)]
fn synthesize_ownership_patch(
    src: &str,
    fn_map: &FnLineMap,
    func: &Function,
    fail_line: usize,
    stmt_path: &[StmtPathStep],
    kind: OwnershipViolationKind,
    regs: &[u32],
    moved_to: Option<u32>,
) -> Option<DiagnosticPatch> {
    match kind {
        OwnershipViolationKind::LeakAtRet => {
            let indent = indent_of_line(src, fail_line);
            let snippet = regs
                .iter()
                .map(|r| format!("{indent}own_free %{r}"))
                .collect::<Vec<_>>()
                .join("\n");
            Some(DiagnosticPatch {
                insert_before_line: fail_line,
                replace_line: None,
                snippet,
                description: "Free leaked linear `own<T>` buffer(s) before exit".to_string(),
            })
        }
        OwnershipViolationKind::LeakAtFnExit => {
            let insert_line = fn_map.end_line;
            let base_indent = indent_of_line(src, fn_map.fn_line);
            let indent = format!("{base_indent}  ");
            let snippet = regs
                .iter()
                .map(|r| format!("{indent}own_free %{r}"))
                .collect::<Vec<_>>()
                .join("\n");
            Some(DiagnosticPatch {
                insert_before_line: insert_line,
                replace_line: None,
                snippet,
                description: "Free leaked linear `own<T>` buffer(s) before function `end`"
                    .to_string(),
            })
        }
        OwnershipViolationKind::LeakInIfThen => {
            let node = fn_map.resolve_path(stmt_path)?;
            let insert_line = node.else_line.or(node.end_line).unwrap_or(fail_line);
            let indent = format!("{}  ", indent_of_line(src, node.line));
            let snippet = regs
                .iter()
                .map(|r| format!("{indent}own_free %{r}"))
                .collect::<Vec<_>>()
                .join("\n");
            Some(DiagnosticPatch {
                insert_before_line: insert_line,
                replace_line: None,
                snippet,
                description: "Free branch-local `own<T>` buffer(s) before `if_cond` branch exit"
                    .to_string(),
            })
        }
        OwnershipViolationKind::LeakInIfElse | OwnershipViolationKind::LeakInLoop => {
            let node = fn_map.resolve_path(stmt_path)?;
            let insert_line = node.end_line.unwrap_or(fail_line);
            let indent = format!("{}  ", indent_of_line(src, node.line));
            let snippet = regs
                .iter()
                .map(|r| format!("{indent}own_free %{r}"))
                .collect::<Vec<_>>()
                .join("\n");
            Some(DiagnosticPatch {
                insert_before_line: insert_line,
                replace_line: None,
                snippet,
                description: "Free block-local `own<T>` buffer(s) before block `end`".to_string(),
            })
        }
        OwnershipViolationKind::DoubleFree => {
            let indent = indent_of_line(src, fail_line);
            let reg = regs.first().copied().unwrap_or(0);
            Some(DiagnosticPatch {
                insert_before_line: fail_line,
                replace_line: Some(fail_line),
                snippet: format!("{indent}// removed duplicate own_free %{reg}"),
                description: format!("Remove duplicate `own_free %{reg}`"),
            })
        }
        OwnershipViolationKind::UseAfterMove => {
            let indent = indent_of_line(src, fail_line);
            let old_reg = regs.first().copied().unwrap_or(0);
            if let (Some(dst_reg), Some(orig)) = (moved_to, src_line(src, fail_line)) {
                let is_free_line = orig.trim_start().starts_with("own_free ");
                if is_free_line && func_contains_own_free(&func.body, dst_reg) {
                    return Some(DiagnosticPatch {
                        insert_before_line: fail_line,
                        replace_line: Some(fail_line),
                        snippet: format!(
                            "{indent}// removed own_free on moved %{old_reg} (freed via %{dst_reg})"
                        ),
                        description: format!(
                            "Remove `own_free %{old_reg}` (ownership already moved to `%{dst_reg}`)"
                        ),
                    });
                }
                if let Some(rewritten) = replace_operand_reg_token(orig, old_reg, dst_reg) {
                    return Some(DiagnosticPatch {
                        insert_before_line: fail_line,
                        replace_line: Some(fail_line),
                        snippet: rewritten,
                        description: format!(
                            "Use moved destination `%{dst_reg}` instead of consumed `%{old_reg}`"
                        ),
                    });
                }
            }
            Some(DiagnosticPatch {
                insert_before_line: fail_line,
                replace_line: Some(fail_line),
                snippet: format!("{indent}// removed use-after-move of %{old_reg}"),
                description: format!("Remove use-after-move of consumed `own<T>` `%{old_reg}`"),
            })
        }
        OwnershipViolationKind::UseAfterFree => {
            let indent = indent_of_line(src, fail_line);
            let reg = regs.first().copied().unwrap_or(0);
            Some(DiagnosticPatch {
                insert_before_line: fail_line,
                replace_line: Some(fail_line),
                snippet: format!("{indent}// removed use-after-free of %{reg}"),
                description: format!("Remove use-after-free of already-freed `%{reg}`"),
            })
        }
        OwnershipViolationKind::LeakAtEarlyExit => {
            let alloc_line = fn_map.find_first_own_alloc_line(func).unwrap_or(fail_line);
            let indent = indent_of_line(src, alloc_line);
            let guard_text = src_line(src, fail_line)
                .map(str::trim)
                .unwrap_or("guard <= ...");
            Some(DiagnosticPatch {
                insert_before_line: alloc_line,
                replace_line: None,
                snippet: format!("{indent}{guard_text}"),
                description: "Move early-exit guard before `own_alloc` to prevent leak on failure"
                    .to_string(),
            })
        }
        OwnershipViolationKind::BranchDivergent => {
            let node = fn_map.resolve_path(stmt_path)?;
            let insert_line = node.end_line.unwrap_or(fail_line);
            let indent = indent_of_line(src, node.line);
            let snippet = regs
                .iter()
                .map(|r| format!("{indent}own_free %{r}"))
                .collect::<Vec<_>>()
                .join("\n");
            Some(DiagnosticPatch {
                insert_before_line: insert_line,
                replace_line: None,
                snippet,
                description: "Reconcile branch-divergent `own<T>` consumption so both paths match"
                    .to_string(),
            })
        }
        OwnershipViolationKind::LoopConsumption | OwnershipViolationKind::DanglingBorrow => {
            let indent = indent_of_line(src, fail_line);
            let reg = regs.first().copied().unwrap_or(0);
            Some(DiagnosticPatch {
                insert_before_line: fail_line,
                replace_line: None,
                snippet: format!("{indent}// Finish all borrows/loop uses before consuming %{reg}"),
                description: format!(
                    "Ensure `%{reg}` is not consumed while borrowed or across loop iterations"
                ),
            })
        }
    }
}

fn resolve_error_line_and_patch(
    err: &ProofError,
    src: &str,
    module: &SysModule,
) -> (Option<usize>, Option<DiagnosticPatch>) {
    let fn_maps = scan_n2_functions(src);
    let Some(fn_map) = fn_maps.iter().find(|m| m.name == err.func) else {
        return (None, None);
    };
    let Some(func) = module.functions.iter().find(|f| f.name == err.func) else {
        return (Some(fn_map.fn_line), None);
    };

    let resolved_line = if err.stmt_path.is_empty() {
        match err.detail.as_deref() {
            Some(ProofFailureDetail::Ownership {
                kind: OwnershipViolationKind::LeakAtFnExit,
                ..
            }) => fn_map.end_line,
            _ => fn_map.fn_line,
        }
    } else {
        fn_map
            .resolve_path(&err.stmt_path)
            .map_or(fn_map.fn_line, |n| n.line)
    };

    let patch = match err.detail.as_deref() {
        Some(ProofFailureDetail::BoundsSlice {
            op,
            slice_reg,
            index,
            lanes,
            known_len_reg,
            missing_pow2,
            add_const_base,
            affine_2d,
            split_origin,
            len_ge_offset,
            in_reduce,
            has_live_owners,
        }) => synthesize_bounds_slice_patch(
            src,
            fn_map,
            func,
            resolved_line,
            &err.stmt_path,
            *op,
            *slice_reg,
            *index,
            *lanes,
            *known_len_reg,
            *missing_pow2,
            *add_const_base,
            affine_2d.as_ref(),
            split_origin.as_ref(),
            *len_ge_offset,
            *in_reduce,
            *has_live_owners,
        ),
        Some(ProofFailureDetail::BoundsQ8 {
            cell_id,
            axis,
            row,
            col,
            rows,
            cols,
            row_unproven,
            col_unproven,
            in_reduce,
            has_live_owners,
        }) => synthesize_bounds_q8_patch(
            src,
            fn_map,
            func,
            resolved_line,
            &err.stmt_path,
            *cell_id,
            *axis,
            *row,
            *col,
            *rows,
            *cols,
            *row_unproven,
            *col_unproven,
            *in_reduce,
            *has_live_owners,
        ),
        Some(ProofFailureDetail::ContractRequires {
            callee,
            clauses,
            has_live_owners,
        }) => synthesize_requires_patch(
            src,
            fn_map,
            func,
            resolved_line,
            callee,
            clauses,
            *has_live_owners,
        ),
        Some(ProofFailureDetail::ContractEnsures {
            obligation,
            is_early_exit,
            ret_reg,
            ret_const,
            ret_is_own,
            clause,
            ..
        }) => synthesize_ensures_patch(
            src,
            fn_map,
            func,
            resolved_line,
            obligation,
            *is_early_exit,
            *ret_reg,
            *ret_const,
            *ret_is_own,
            clause,
        ),
        Some(ProofFailureDetail::ReadOnlyMutation {
            slice_reg,
            is_soa_table,
        }) => synthesize_readonly_patch(src, fn_map, func, *slice_reg, *is_soa_table),
        Some(ProofFailureDetail::LinearAlias {
            aliased_reg,
            is_call_self_alias,
            ..
        }) => synthesize_linear_alias_patch(
            src,
            func,
            resolved_line,
            *aliased_reg,
            *is_call_self_alias,
        ),
        Some(ProofFailureDetail::Ownership {
            kind,
            regs,
            moved_to,
        }) => synthesize_ownership_patch(
            src,
            fn_map,
            func,
            resolved_line,
            &err.stmt_path,
            *kind,
            regs,
            *moved_to,
        ),
        None => None,
    };

    (Some(resolved_line), patch)
}

// ---------------------------------------------------------------------------
// Diagnostic Constructors & JSON Serializer
// ---------------------------------------------------------------------------

impl Diagnostic {
    /// Converts a `!N2` [`SysParseError`] into a structured `E1001` parse diagnostic.
    pub fn from_sys_parse_error(err: &SysParseError) -> Self {
        Self::from_parse_message(&err.message, Some(err.line))
    }

    fn from_parse_message(msg: &str, line: Option<usize>) -> Self {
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
            line,
            message: msg.to_string(),
            hint,
            fix_template,
            witness: None,
            patch: None,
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
            witness: None,
            patch: None,
        }
    }

    /// Converts a `!N2` [`ProofError`] into a structured diagnostic (`E2001`..`E3006`)
    /// with an actionable hint, counterexample witness (for `E3001`/`E3005`), and fix template.
    pub fn from_proof_error(err: &ProofError) -> Self {
        let msg = err.message.as_str();
        let witness = err.witness.clone();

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
                witness,
                patch: None,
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
                witness: None,
                patch: None,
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
                witness: None,
                patch: None,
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
                witness: None,
                patch: None,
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
                witness,
                patch: None,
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
                witness: None,
                patch: None,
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
                witness: None,
                patch: None,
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
            witness: None,
            patch: None,
        }
    }

    /// Converts a `!N2` [`ProofError`] into a v2 diagnostic with exact 1-based `line`,
    /// concrete counterexample `witness`, and minimal 1-turn self-healing `patch`.
    pub fn from_proof_error_with_source(err: &ProofError, src: &str, module: &SysModule) -> Self {
        let mut diag = Self::from_proof_error(err);
        let (line, patch) = resolve_error_line_and_patch(err, src, module);
        diag.line = line;
        diag.patch = patch;
        diag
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
            witness: None,
            patch: None,
        }
    }

    /// Serializes this diagnostic as a compact single-line RFC 8259 JSON object (`--diag json v2`).
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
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
        push_opt_usize(out, self.line);
        out.push_str(",\"message\":");
        push_json_string(out, &self.message);
        out.push_str(",\"hint\":");
        push_json_string(out, &self.hint);
        out.push_str(",\"fix_template\":");
        push_opt_string(out, self.fix_template.as_deref());
        out.push_str(",\"witness\":");
        push_opt_witness(out, self.witness.as_ref());
        out.push_str(",\"patch\":");
        push_opt_patch(out, self.patch.as_ref());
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
        let mut out = String::with_capacity(384 + self.diagnostics.len() * 384);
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

fn check_n2_text(path: String, src: &str) -> CheckReport {
    match parse_sys_noe(src) {
        Ok(module) => match verify_sys_module(&module) {
            Ok(cert) => CheckReport::ok_n2(path, &cert),
            Err(err) => CheckReport::err(
                "!N2",
                path,
                Diagnostic::from_proof_error_with_source(&err, src, &module),
            ),
        },
        Err(err) => CheckReport::err("!N2", path, Diagnostic::from_sys_parse_error(&err)),
    }
}

#[derive(Clone, Copy)]
enum N3Input {
    Inline,
    File,
}

// SysParseError has no structured reason besides its text. Preserve facts
// about source types, but never forward native grammar examples or SSA edits.
fn lowered_parse_advice(message: &str, input: N3Input) -> (String, &'static str) {
    if matches!(input, N3Input::Inline) && message.starts_with("unexpected top-level token `use`") {
        return (
            "unexpected top-level token `use`: inline checking does not resolve imports".into(),
            "Check the entry file by path instead of supplying inline source to resolve its imports.",
        );
    }
    if message.starts_with("syntax: `guard ") {
        return (
            "The guard could not be checked. Review its comparison and both operands.".into(),
            "Check the original guard without weakening its boundary condition.",
        );
    }
    if message == "`!N2` module must define at least one `fn`" {
        return (
            "The module must define at least one function.".into(),
            "Add a function definition to the module.",
        );
    }
    if matches!(
        message,
        "`ensures` clause must refer to `ret` or `len(ret)`"
            | "`ensures pow2` must constrain `ret` or `len(ret)`"
    ) {
        return (
            "The postcondition must refer to the function's return value or its length.".into(),
            "Review what the original postcondition constrains.",
        );
    }
    // Both forms refer to a recognized type which the parser rejects for a
    // value binding (as opposed to an actually unknown type name).
    let non_value = message
        .strip_prefix("non-value type ")
        .and_then(|s| s.strip_suffix(" not valid in `var`"))
        .or_else(|| {
            message
                .strip_prefix("unknown value type ")
                .and_then(|s| s.strip_suffix(" in SSA binding"))
        });
    if let Some(ty) = non_value {
        return (
            format!("Type {ty} is not valid for this value binding."),
            "Choose a type that can hold the assigned value.",
        );
    }
    // Preserve declaration diagnostics, not the native example following the
    // reason. The quoted type/declaration is reported as-is, never reconstructed.
    let reason = message
        .split_once(" (expected ")
        .map_or(message, |(reason, _)| reason);
    if reason == "`void` is not valid as a parameter type" {
        return (
            reason.to_owned(),
            "Check the type in the original declaration.",
        );
    }
    if let Some((kind, subject)) = reason.rsplit_once(" `") {
        if subject
            .strip_suffix('`')
            .is_some_and(|name| !name.is_empty() && !name.contains(['%', '`']))
        {
            if (kind.starts_with("unknown ") && kind.ends_with(" type") && !kind.contains('`'))
                || matches!(
                    kind,
                    "unsupported `extern fn` parameter type"
                        | "unsupported `extern fn` return type"
                )
            {
                return (
                    reason.to_owned(),
                    "Check the type in the original declaration.",
                );
            }
            if kind == "duplicate extern function declaration" {
                return (
                    reason.to_owned(),
                    "Review the declarations of this external function.",
                );
            }
        }
    }
    (
        "The checker could not parse the lowered form of this construct.".into(),
        "Review the original declaration or statement; no source edit can be inferred from this error.",
    )
}

// Native parser hints and edit templates target numbered N2 registers. A line
// map locates an error, but cannot translate those edits into the author's source.
fn check_lowered_n3(path: String, lowered: &str, input: N3Input) -> CheckReport {
    let mut report = check_n2_text(path, lowered);
    report.dialect = "!N3";
    for d in &mut report.diagnostics {
        d.patch = None;
        match d.code {
            "E3001" => {
                d.message = "UNPROVEN BOUNDS: the verifier could not prove this access stays in bounds. Check that the full range fits before the access; for a scalar slice access, the index must be less than the slice length.".into();
                d.hint = "Establish the bounds on every path that reaches the access and for each dimension being indexed.".into();
                if d.witness.is_some() {
                    d.hint.push_str(" The witness uses lowered verifier names, not source variables; it is not a concrete execution of the original source.");
                }
                d.fix_template = None;
            }
            "E1001" => {
                let (message, hint) = lowered_parse_advice(&d.message, input);
                d.message = message;
                d.hint = hint.into();
                d.fix_template = None;
            }
            _ => {}
        }
    }
    report
}

fn n3_frontend_error(path: String, error: crate::sys::frontend::FrontendError) -> CheckReport {
    // A resolver failure may refer to a dependency written directly in N2.
    // Keep its reason and original location without assuming the file's dialect.
    let mut message = error.message;
    if message.starts_with("guard requires a comparison (") {
        // The N3 front end parses more relations than the verifier accepts.
        message = "A guard requires a supported comparison between two operands.".into();
    } else if message.starts_with("unexpected top-level token `") {
        if let Some(i) = message.find(" (expected ") {
            message.truncate(i);
        }
    }
    let hint = match error.kind {
        crate::sys::frontend::FrontendErrorKind::ModuleNotFound => {
            "Check the imported module path relative to the entry file."
        }
        _ => "Check the original declaration, expression, or import identified by this diagnostic.",
    };
    CheckReport::err(
        "!N3",
        path,
        Diagnostic {
            code: "E1001",
            severity: "error",
            phase: "parse",
            func: None,
            line: error.line,
            message,
            hint: hint.into(),
            fix_template: None,
            witness: None,
            patch: None,
        },
    )
}

fn check_inline_n3(path: String, src: &str) -> CheckReport {
    use crate::sys::frontend::n3;
    let lowered = match n3::lower_n3_to_n2_with_map(src) {
        Ok(out) => out,
        Err(err) => return n3_frontend_error(path, err),
    };
    let mut report = check_lowered_n3(path, &lowered.n2_source, N3Input::Inline);
    for d in &mut report.diagnostics {
        if let Some(line) = d
            .line
            .and_then(|l| l.checked_sub(1))
            .and_then(|i| lowered.line_map.get(i))
        {
            d.line = Some(*line);
        }
        d.message = n3::remap_n2_error_line(&d.message, &lowered.line_map);
    }
    report
}

/// Checks an already-read N3 entry file. Its imports resolve relative to the entry's parent.
pub fn check_n3_file_report(entry: &std::path::Path, src: &str) -> CheckReport {
    use crate::sys::frontend::{modules::resolve_n3_files_with_origins, n3};

    let mapped = match resolve_n3_files_with_origins(entry, src) {
        Ok(mapped) => mapped,
        Err(e) => return n3_frontend_error(e.path.display().to_string(), e.error),
    };
    let mut report = check_lowered_n3(entry.display().to_string(), &mapped.text, N3Input::File);
    for diagnostic in &mut report.diagnostics {
        let origin = diagnostic
            .line
            .and_then(|line| line.checked_sub(1))
            .and_then(|index| mapped.origins.get(index))
            .and_then(Option::as_ref);
        diagnostic.line = origin.map(|(_, line)| *line);
        if let Some((path, _)) = origin {
            report.path = path.display().to_string();
        }
        if !mapped.linked && diagnostic.message.contains("line ") {
            // Preserve the existing single-file diagnostic, including embedded line references.
            let lines: Vec<_> = mapped
                .origins
                .iter()
                .flatten()
                .map(|(_, line)| *line)
                .collect();
            diagnostic.message = n3::remap_n2_error_line(&diagnostic.message, &lines);
        }
    }
    report
}

/// Parses and verifies inline N3, N2 or N1. The display path does not authorize file reads.
pub fn check_source_report(path: impl Into<String>, src: &str) -> CheckReport {
    let path = path.into();
    if crate::sys::frontend::n3::is_n3_source(src) {
        check_inline_n3(path, src)
    } else if is_sys_dialect(src) {
        check_n2_text(path, src)
    } else {
        match parse_noe(src) {
            Ok(_) => CheckReport::ok_n1(path),
            Err(err) => CheckReport::err("!N1", path, Diagnostic::from_n1_parse_error(&err)),
        }
    }
}
