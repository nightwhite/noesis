//! Linear O(N) single-pass Prefix Polish SSA parser and canonical serializer for `.noe`.
//!
//! Syntax summary (zero brackets, zero commas, zero precedence rules):
//! - Header:   `!N1 <in_arity>`
//! - Cell:     `~<id>:<rows>x<cols>:<scale>:<bias>|<base85>`
//! - Binding:  `= <prefix_expr>`  (assigns next sequential SSA register `r{in_arity + k}`)
//! - Output:   `@ <prefix_expr>`  (defines module output expression)
//! - Optional line comments starting with `//` (never emitted in canonical mode).

use crate::base85;
use crate::ir::{BinaryOp, Expr, Module, ReflexCell, UnaryOp};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError(pub String);

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "noesis parse error: {}", self.0)
    }
}

impl std::error::Error for ParseError {}

/// Parses a `.noe` token-dense source string into a verified `Module`.
pub fn parse_noe(src: &str) -> Result<Module, ParseError> {
    let mut tokens: Vec<&str> = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        tokens.extend(trimmed.split_whitespace());
    }

    if tokens.len() < 4 {
        return Err(ParseError(
            "incomplete module: expected `!N1 <in_arity> ... @ <expr>`".to_string(),
        ));
    }
    if tokens[0] != "!N1" {
        return Err(ParseError(format!(
            "expected magic header `!N1`, found `{}`",
            tokens[0]
        )));
    }
    let in_arity: u16 = tokens[1]
        .parse()
        .map_err(|_| ParseError(format!("invalid input arity `{}`", tokens[1])))?;

    let mut cursor = 2usize;
    let mut cells: Vec<ReflexCell> = Vec::new();
    let mut bindings: Vec<Expr> = Vec::new();
    let mut output: Option<Expr> = None;

    while cursor < tokens.len() {
        let tok = tokens[cursor];
        if let Some(rest) = tok.strip_prefix('~') {
            cursor += 1;
            let cell = parse_cell(rest, &cells)?;
            cells.push(cell);
        } else if tok == "=" {
            cursor += 1;
            let max_reg = in_arity + bindings.len() as u16;
            let expr = parse_expr(&tokens, &mut cursor, max_reg, 0, &cells)?;
            bindings.push(expr);
        } else if tok == "@" {
            cursor += 1;
            let max_reg = in_arity + bindings.len() as u16;
            let expr = parse_expr(&tokens, &mut cursor, max_reg, 0, &cells)?;
            if cursor != tokens.len() {
                return Err(ParseError(format!(
                    "unexpected trailing token `{}` after `@` output expression",
                    tokens[cursor]
                )));
            }
            output = Some(expr);
            break;
        } else {
            return Err(ParseError(format!(
                "unexpected top-level token `{tok}` (expected `~...`, `=`, or `@`)"
            )));
        }
    }

    let output = output.ok_or_else(|| ParseError("missing `@` output expression".to_string()))?;

    Ok(Module {
        in_arity,
        cells,
        bindings,
        output,
    })
}

fn parse_cell(spec: &str, existing: &[ReflexCell]) -> Result<ReflexCell, ParseError> {
    let (meta, payload) = spec.split_once('|').ok_or_else(|| {
        ParseError(format!(
            "reflex cell `~{spec}` missing `|` payload separator"
        ))
    })?;
    let parts: Vec<&str> = meta.split(':').collect();
    if parts.len() != 4 {
        return Err(ParseError(format!(
            "reflex cell header `~{meta}` must be `<id>:<rows>x<cols>:<scale>:<bias>`"
        )));
    }
    let id: u16 = parts[0]
        .parse()
        .map_err(|_| ParseError(format!("invalid cell id `{}`", parts[0])))?;
    if existing.iter().any(|c| c.id == id) {
        return Err(ParseError(format!("duplicate reflex cell id `~{id}`")));
    }

    let (r_str, c_str) = parts[1]
        .split_once('x')
        .ok_or_else(|| ParseError(format!("invalid shape `{}` (expected RxC)", parts[1])))?;
    let rows: u16 = r_str
        .parse()
        .map_err(|_| ParseError(format!("invalid row count `{r_str}`")))?;
    let cols: u16 = c_str
        .parse()
        .map_err(|_| ParseError(format!("invalid col count `{c_str}`")))?;
    if rows == 0 || cols == 0 {
        return Err(ParseError(
            "reflex cell dimensions must be non-zero".to_string(),
        ));
    }

    let scale: f64 = parts[2]
        .parse()
        .map_err(|_| ParseError(format!("invalid cell scale `{}`", parts[2])))?;
    let bias: f64 = parts[3]
        .parse()
        .map_err(|_| ParseError(format!("invalid cell bias `{}`", parts[3])))?;

    let weights = base85::decode(payload).map_err(|e| ParseError(e.to_string()))?;
    let expected = usize::from(rows) * usize::from(cols);
    if weights.len() != expected {
        return Err(ParseError(format!(
            "reflex cell ~{id} ({rows}x{cols}) expected {expected} weight bytes, decoded {}",
            weights.len()
        )));
    }

    Ok(ReflexCell {
        id,
        rows,
        cols,
        scale,
        bias,
        weights,
    })
}

fn parse_cell_ref(tok: &str, cells: &[ReflexCell]) -> Result<u16, ParseError> {
    let id_str = tok
        .strip_prefix('~')
        .ok_or_else(|| ParseError(format!("expected cell reference `~<id>`, found `{tok}`")))?;
    let id: u16 = id_str
        .parse()
        .map_err(|_| ParseError(format!("invalid cell reference `{tok}`")))?;
    if !cells.iter().any(|c| c.id == id) {
        return Err(ParseError(format!(
            "reference to undefined reflex cell `~{id}`"
        )));
    }
    Ok(id)
}

fn parse_expr(
    tokens: &[&str],
    cursor: &mut usize,
    max_reg: u16,
    loop_depth: u8,
    cells: &[ReflexCell],
) -> Result<Expr, ParseError> {
    if *cursor >= tokens.len() {
        return Err(ParseError(
            "unexpected end of token stream in expression".to_string(),
        ));
    }
    let tok = tokens[*cursor];
    *cursor += 1;

    if let Some(uop) = UnaryOp::from_glyph(tok) {
        let arg = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
        return Ok(Expr::Unary(uop, Box::new(arg)));
    }

    if let Some(bop) = BinaryOp::from_glyph(tok) {
        let lhs = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
        let rhs = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
        return Ok(Expr::Binary(bop, Box::new(lhs), Box::new(rhs)));
    }

    match tok {
        "K" => {
            let x = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            let lo = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            let hi = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            Ok(Expr::Clamp(Box::new(x), Box::new(lo), Box::new(hi)))
        }
        "?" => {
            let cond = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            let t_branch = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            let f_branch = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            Ok(Expr::Select(
                Box::new(cond),
                Box::new(t_branch),
                Box::new(f_branch),
            ))
        }
        "L" => {
            if *cursor >= tokens.len() {
                return Err(ParseError("missing `~<id>` after `L`".to_string()));
            }
            let cell_tok = tokens[*cursor];
            *cursor += 1;
            let cell_id = parse_cell_ref(cell_tok, cells)?;
            let index = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            Ok(Expr::Lookup {
                cell_id,
                index: Box::new(index),
            })
        }
        "W" => {
            if *cursor >= tokens.len() {
                return Err(ParseError("missing `~<id>` after `W`".to_string()));
            }
            let cell_tok = tokens[*cursor];
            *cursor += 1;
            let cell_id = parse_cell_ref(cell_tok, cells)?;
            let vector = parse_expr(tokens, cursor, max_reg, loop_depth, cells)?;
            Ok(Expr::MatVec {
                cell_id,
                vector: Box::new(vector),
            })
        }
        "V" => {
            if *cursor >= tokens.len() {
                return Err(ParseError("missing length after `V`".to_string()));
            }
            let len_tok = tokens[*cursor];
            *cursor += 1;
            let len: usize = len_tok
                .parse()
                .map_err(|_| ParseError(format!("invalid vector length `{len_tok}`")))?;
            if len == 0 || len > 4096 {
                return Err(ParseError(format!(
                    "vector length `{len}` out of valid range 1..=4096"
                )));
            }
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(parse_expr(tokens, cursor, max_reg, loop_depth, cells)?);
            }
            Ok(Expr::VecPack(items))
        }
        "G" => {
            if *cursor >= tokens.len() {
                return Err(ParseError("missing iteration count after `G`".to_string()));
            }
            let cnt_tok = tokens[*cursor];
            *cursor += 1;
            let count: u16 = cnt_tok
                .parse()
                .map_err(|_| ParseError(format!("invalid loop count `{cnt_tok}`")))?;
            if count == 0 {
                return Err(ParseError("generator loop count must be >= 1".to_string()));
            }
            if loop_depth >= 8 {
                return Err(ParseError(
                    "generator loop nesting exceeds limit 8".to_string(),
                ));
            }
            let body = parse_expr(tokens, cursor, max_reg, loop_depth + 1, cells)?;
            Ok(Expr::Generate {
                count,
                body: Box::new(body),
            })
        }
        _ => {
            if let Some(reg_str) = tok.strip_prefix('r') {
                if let Ok(reg) = reg_str.parse::<u16>() {
                    if reg >= max_reg {
                        return Err(ParseError(format!(
                            "SSA register `r{reg}` out of bounds (available: r0..r{})",
                            max_reg.saturating_sub(1)
                        )));
                    }
                    return Ok(Expr::Reg(reg));
                }
            }
            if let Some(ivar_str) = tok.strip_prefix('i') {
                if let Ok(depth) = ivar_str.parse::<u8>() {
                    if depth >= loop_depth {
                        return Err(ParseError(format!(
                            "loop variable `i{depth}` referenced outside active loop depth {loop_depth}"
                        )));
                    }
                    return Ok(Expr::LoopVar(depth));
                }
            }
            let val: f64 = tok
                .parse()
                .map_err(|_| ParseError(format!("unrecognized opcode or literal `{tok}`")))?;
            if !val.is_finite() {
                return Err(ParseError(format!("non-finite literal `{tok}` forbidden")));
            }
            Ok(Expr::Const(val))
        }
    }
}

/// Serializes a `Module` into canonical, minimal `.noe` token-dense ASCII form.
pub fn emit_noe(module: &Module) -> String {
    let mut lines = Vec::with_capacity(2 + module.cells.len() + module.bindings.len());
    lines.push(format!("!N1 {}", module.in_arity));
    for cell in &module.cells {
        let payload = base85::encode(&cell.weights);
        lines.push(format!(
            "~{}:{}x{}:{}:{}|{}",
            cell.id,
            cell.rows,
            cell.cols,
            format_num(cell.scale),
            format_num(cell.bias),
            payload
        ));
    }
    for binding in &module.bindings {
        let mut toks = Vec::new();
        toks.push("=".to_string());
        emit_expr(binding, &mut toks);
        lines.push(toks.join(" "));
    }
    let mut out_toks = Vec::new();
    out_toks.push("@".to_string());
    emit_expr(&module.output, &mut out_toks);
    lines.push(out_toks.join(" "));
    lines.join("\n")
}

/// Emits only the discrete control topology (cell shapes without weight bytes)
/// for structural equivalence checking during Heuristic Learning weight mutations.
pub fn emit_topology_only(module: &Module) -> String {
    let mut lines = Vec::with_capacity(2 + module.cells.len() + module.bindings.len());
    lines.push(format!("!N1 {}", module.in_arity));
    for cell in &module.cells {
        lines.push(format!("~{}:{}x{}", cell.id, cell.rows, cell.cols));
    }
    for binding in &module.bindings {
        let mut toks = vec!["=".to_string()];
        emit_expr(binding, &mut toks);
        lines.push(toks.join(" "));
    }
    let mut out_toks = vec!["@".to_string()];
    emit_expr(&module.output, &mut out_toks);
    lines.push(out_toks.join(" "));
    lines.join("\n")
}

fn emit_expr(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Const(v) => out.push(format_num(*v)),
        Expr::Reg(r) => out.push(format!("r{r}")),
        Expr::LoopVar(d) => out.push(format!("i{d}")),
        Expr::Unary(op, a) => {
            out.push(op.glyph().to_string());
            emit_expr(a, out);
        }
        Expr::Binary(op, a, b) => {
            out.push(op.glyph().to_string());
            emit_expr(a, out);
            emit_expr(b, out);
        }
        Expr::Clamp(x, lo, hi) => {
            out.push("K".to_string());
            emit_expr(x, out);
            emit_expr(lo, out);
            emit_expr(hi, out);
        }
        Expr::Select(c, t, f) => {
            out.push("?".to_string());
            emit_expr(c, out);
            emit_expr(t, out);
            emit_expr(f, out);
        }
        Expr::Lookup { cell_id, index } => {
            out.push("L".to_string());
            out.push(format!("~{cell_id}"));
            emit_expr(index, out);
        }
        Expr::MatVec { cell_id, vector } => {
            out.push("W".to_string());
            out.push(format!("~{cell_id}"));
            emit_expr(vector, out);
        }
        Expr::VecPack(items) => {
            out.push("V".to_string());
            out.push(items.len().to_string());
            for item in items {
                emit_expr(item, out);
            }
        }
        Expr::Generate { count, body } => {
            out.push("G".to_string());
            out.push(count.to_string());
            emit_expr(body, out);
        }
    }
}

pub(crate) fn format_num(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    format!("{v}")
}
