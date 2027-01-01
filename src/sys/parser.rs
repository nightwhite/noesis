//! Linear single-pass parser for Noesis `!N2` General-Purpose Systems Modules.
//!
//! Designed for 100% Zero-Shot LLM fluency:
//! - Every line is a self-contained, bracket-free typed instruction or structured block header.
//! - Zero operator precedence ambiguity, zero macro rules, zero lifetime elision syntax.

use crate::base85;
use crate::ir::ReflexCell;
use crate::sys::ast::{
    is_valid_align, is_valid_ident, is_valid_simd_spec, BinAluOp, CmpOp, ContractClause,
    ContractCmp, ContractExpr, ExternFnDecl, Function, Operand, Param, ReduceKind, Rhs, ScalarType,
    SchemaDef, SchemaField, SimdBinOp, SimdCmpOp, SimdReduceOp, Stmt, SysModule, SysType,
    UnaryAluOp,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SysParseError {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for SysParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "noesis !N2 parse error (line {}): {}",
            self.line, self.message
        )
    }
}

impl std::error::Error for SysParseError {}

fn parse_align_spec(line_no: usize, tok: &str) -> Result<u16, SysParseError> {
    let Some(inner) = tok.strip_prefix("align(").and_then(|s| s.strip_suffix(')')) else {
        return Err(SysParseError {
            line: line_no,
            message: format!(
                "invalid alignment specifier `{tok}` (expected `align(16)`, `align(32)`, or `align(64)`)"
            ),
        });
    };
    let n: u16 = inner.trim().parse().map_err(|_| SysParseError {
        line: line_no,
        message: format!(
            "invalid alignment `{tok}` (expected power-of-2 alignment `align(16)`, `align(32)`, or `align(64)`)"
        ),
    })?;
    if !is_valid_align(n) {
        return Err(SysParseError {
            line: line_no,
            message: format!(
                "unsupported alignment `align({n})` (supported cache-line/SIMD alignments: `align(16)`, `align(32)`, `align(64)`)"
            ),
        });
    }
    Ok(n)
}

fn parse_sys_type_checked(
    line_no: usize,
    ty_part: &str,
    ctx: &str,
) -> Result<SysType, SysParseError> {
    if let Some(ty) = SysType::parse(ty_part) {
        return Ok(ty);
    }
    if let Some(inner) = ty_part
        .strip_prefix("vec<")
        .and_then(|x| x.strip_suffix('>'))
    {
        if let Some((elem_s, lanes_s)) = inner.split_once(',') {
            let elem = ScalarType::parse(elem_s.trim()).ok_or_else(|| SysParseError {
                line: line_no,
                message: format!(
                    "invalid SIMD element type `{}` in `{ty_part}` ({ctx})",
                    elem_s.trim()
                ),
            })?;
            let lanes: u16 = lanes_s.trim().parse().map_err(|_| SysParseError {
                line: line_no,
                message: format!(
                    "invalid SIMD lane count `{}` in `{ty_part}` (allowed lanes: 2, 4, 8, 16, 32, 64)",
                    lanes_s.trim()
                ),
            })?;
            if !is_valid_simd_spec(elem, lanes) {
                return Err(SysParseError {
                    line: line_no,
                    message: format!(
                        "unsupported SIMD vector type `{ty_part}` (allowed element types: f32/f64/i8..i64/u8..u64; allowed lane counts: 2, 4, 8, 16, 32, 64)"
                    ),
                });
            }
        }
        return Err(SysParseError {
            line: line_no,
            message: format!("malformed SIMD vector type `{ty_part}` (expected `vec<T, Lanes>`)"),
        });
    }
    Err(SysParseError {
        line: line_no,
        message: format!("unknown {ctx} type `{ty_part}`"),
    })
}

/// Splits an `!N2` source line on ASCII whitespace while keeping bracketed generic type
/// expressions (such as `res<u64, u32>`, `vec<f32, 8>`, `soa_ro<Tick>`, `ro<f32>`) as single tokens.
/// Standalone comparison operators like `<=` in `guard <= %a %b` remain separate tokens.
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

pub fn parse_sys_noe(src: &str) -> Result<SysModule, SysParseError> {
    let mut lines: Vec<(usize, Vec<&str>)> = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        // Strip trailing `//` comments on non-cell lines (`~` Base85 lines contain no `/` anyway)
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
        return Err(SysParseError {
            line: lines.first().map_or(1, |x| x.0),
            message: "expected `!N2` header on first active line".to_string(),
        });
    }

    let mut pos = 1usize;
    let mut schemas = Vec::new();
    let mut cells = Vec::new();
    let mut extern_fns = Vec::new();
    let mut functions = Vec::new();

    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if let Some(cell_spec) = toks[0].strip_prefix('~') {
            if toks.len() != 1 {
                return Err(SysParseError {
                    line: line_no,
                    message: "reflex cell definition must be a single whitespace-free token"
                        .to_string(),
                });
            }
            cells.push(parse_reflex_cell(line_no, cell_spec, &cells)?);
            pos += 1;
        } else if toks[0] == "schema" {
            schemas.push(parse_schema(&lines, &mut pos, &schemas)?);
        } else if toks[0] == "extern" {
            extern_fns.push(parse_extern_fn(line_no, toks, &extern_fns)?);
            pos += 1;
        } else if toks[0] == "fn" {
            functions.push(parse_function(&lines, &mut pos)?);
        } else {
            return Err(SysParseError {
                line: line_no,
                message: format!(
                    "unexpected top-level token `{}` (expected `~...`, `schema`, `extern fn`, or `fn`)",
                    toks[0]
                ),
            });
        }
    }

    if functions.is_empty() {
        return Err(SysParseError {
            line: 1,
            message: "`!N2` module must define at least one `fn`".to_string(),
        });
    }

    Ok(SysModule {
        schemas,
        cells,
        extern_fns,
        functions,
    })
}

/// Syntax: `extern fn <name> [<T0> <T1> ...] -> <RetTy>`
pub(super) fn parse_extern_fn(
    line_no: usize,
    toks: &[&str],
    existing: &[ExternFnDecl],
) -> Result<ExternFnDecl, SysParseError> {
    if toks.len() < 5 || toks[1] != "fn" {
        return Err(SysParseError {
            line: line_no,
            message: "invalid `extern fn` declaration: expected `extern fn <name> [<T0> ...] -> <ret_ty>`"
                .to_string(),
        });
    }
    let name = toks[2].to_string();
    if !is_valid_ident(&name) {
        return Err(SysParseError {
            line: line_no,
            message: format!("invalid extern function identifier `{name}`"),
        });
    }
    if existing.iter().any(|e| e.name == name) {
        return Err(SysParseError {
            line: line_no,
            message: format!("duplicate extern function declaration `{name}`"),
        });
    }

    let arrow_idx = toks[3..]
        .iter()
        .position(|&t| t == "->")
        .map(|i| i + 3)
        .ok_or_else(|| SysParseError {
            line: line_no,
            message: format!("extern function `{name}` missing `-> <ret_type>`"),
        })?;
    if arrow_idx + 2 != toks.len() {
        return Err(SysParseError {
            line: line_no,
            message: "expected exactly one return type token after `->` in `extern fn`".to_string(),
        });
    }

    let mut params = Vec::with_capacity(arrow_idx - 3);
    for &p_tok in &toks[3..arrow_idx] {
        let ty_part = if let Some((label, ty_s)) = p_tok.split_once(':') {
            if let Some(reg_s) = label.strip_prefix('%') {
                let _ = reg_s.parse::<u32>().map_err(|_| SysParseError {
                    line: line_no,
                    message: format!("invalid extern parameter register `{label}` in `{p_tok}`"),
                })?;
            } else if !is_valid_ident(label) {
                return Err(SysParseError {
                    line: line_no,
                    message: format!("invalid extern parameter name `{label}` in `{p_tok}`"),
                });
            }
            ty_s
        } else {
            p_tok
        };
        let ty = parse_sys_type_checked(line_no, ty_part, "extern fn parameter")?;
        if !matches!(
            ty,
            SysType::Scalar(_) | SysType::RoSlice(_) | SysType::MutSlice(_)
        ) {
            return Err(SysParseError {
                line: line_no,
                message: format!(
                    "unsupported `extern fn` parameter type `{}` (expected scalar, `ro<T>`, or `mut<T>`)",
                    ty.display_name()
                ),
            });
        }
        params.push(ty);
    }

    let ret_tok = toks[arrow_idx + 1];
    let ret_ty = if ret_tok == "void" {
        None
    } else if let Some(s) = ScalarType::parse(ret_tok) {
        Some(s)
    } else {
        return Err(SysParseError {
            line: line_no,
            message: format!(
                "unsupported `extern fn` return type `{ret_tok}` (expected `void` or scalar type)"
            ),
        });
    };

    Ok(ExternFnDecl {
        name,
        params,
        ret_ty,
    })
}

fn parse_schema(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    existing: &[SchemaDef],
) -> Result<SchemaDef, SysParseError> {
    let (line_no, ref toks) = lines[*pos];
    let (align, name) = if toks.len() == 2 {
        (None, toks[1].to_string())
    } else if toks.len() == 3 {
        let a = parse_align_spec(line_no, toks[1])?;
        (Some(a), toks[2].to_string())
    } else {
        return Err(SysParseError {
            line: line_no,
            message: "syntax: `schema [align(16|32|64)] <Name>` followed by `<field>:<ScalarType>` lines and `end`"
                .to_string(),
        });
    };
    if !is_valid_ident(&name)
        || ScalarType::parse(&name).is_some()
        || matches!(name.as_str(), "void" | "arena" | "end" | "fn" | "schema")
    {
        return Err(SysParseError {
            line: line_no,
            message: format!("invalid schema identifier `{name}`"),
        });
    }
    if existing.iter().any(|s| s.name == name) {
        return Err(SysParseError {
            line: line_no,
            message: format!("duplicate schema definition `{name}`"),
        });
    }
    *pos += 1;

    let mut fields: Vec<SchemaField> = Vec::new();
    while *pos < lines.len() {
        let (f_line, ref f_toks) = lines[*pos];
        if f_toks[0] == "end" {
            if f_toks.len() != 1 {
                return Err(SysParseError {
                    line: f_line,
                    message: "`end` takes no operands".to_string(),
                });
            }
            *pos += 1;
            if fields.is_empty() {
                return Err(SysParseError {
                    line: line_no,
                    message: format!("schema `{name}` must declare at least one field"),
                });
            }
            return Ok(SchemaDef {
                name,
                align,
                fields,
            });
        }
        if f_toks.len() != 1 {
            return Err(SysParseError {
                line: f_line,
                message: format!(
                    "schema `{name}` field must have form `<field>:<ScalarType>` (1 field per line)"
                ),
            });
        }
        let (fname, ty_part) = f_toks[0].split_once(':').ok_or_else(|| SysParseError {
            line: f_line,
            message: format!(
                "schema `{name}` field `{}` must have form `<field>:<ScalarType>`",
                f_toks[0]
            ),
        })?;
        if !is_valid_ident(fname) {
            return Err(SysParseError {
                line: f_line,
                message: format!("invalid field identifier `{fname}` in schema `{name}`"),
            });
        }
        if fields.iter().any(|f| f.name == fname) {
            return Err(SysParseError {
                line: f_line,
                message: format!("duplicate field `{fname}` in schema `{name}`"),
            });
        }
        let ty = ScalarType::parse(ty_part).ok_or_else(|| SysParseError {
            line: f_line,
            message: format!("unknown scalar field type `{ty_part}` in schema `{name}.{fname}`"),
        })?;
        fields.push(SchemaField {
            name: fname.to_string(),
            ty,
        });
        *pos += 1;
    }

    Err(SysParseError {
        line: line_no,
        message: format!("unclosed schema `{name}` (missing `end`)"),
    })
}

fn parse_reflex_cell(
    line_no: usize,
    spec: &str,
    existing: &[ReflexCell],
) -> Result<ReflexCell, SysParseError> {
    let (meta, payload) = spec.split_once('|').ok_or_else(|| SysParseError {
        line: line_no,
        message: "reflex cell missing `|` payload separator".to_string(),
    })?;
    let parts: Vec<&str> = meta.split(':').collect();
    if parts.len() != 4 {
        return Err(SysParseError {
            line: line_no,
            message: "reflex cell header must be `~<id>:<rows>x<cols>:<scale>:<bias>|<base85>`"
                .to_string(),
        });
    }
    let id: u16 = parts[0].parse().map_err(|_| SysParseError {
        line: line_no,
        message: format!("invalid cell id `{}`", parts[0]),
    })?;
    if existing.iter().any(|c| c.id == id) {
        return Err(SysParseError {
            line: line_no,
            message: format!("duplicate reflex cell `~{id}`"),
        });
    }
    let (r_s, c_s) = parts[1].split_once('x').ok_or_else(|| SysParseError {
        line: line_no,
        message: format!("invalid cell shape `{}`", parts[1]),
    })?;
    let rows: u16 = r_s.parse().map_err(|_| SysParseError {
        line: line_no,
        message: format!("invalid rows `{r_s}`"),
    })?;
    let cols: u16 = c_s.parse().map_err(|_| SysParseError {
        line: line_no,
        message: format!("invalid cols `{c_s}`"),
    })?;
    let scale: f64 = parts[2].parse().map_err(|_| SysParseError {
        line: line_no,
        message: format!("invalid scale `{}`", parts[2]),
    })?;
    let bias: f64 = parts[3].parse().map_err(|_| SysParseError {
        line: line_no,
        message: format!("invalid bias `{}`", parts[3]),
    })?;
    let weights = base85::decode(payload).map_err(|e| SysParseError {
        line: line_no,
        message: e.to_string(),
    })?;
    if weights.len() != usize::from(rows) * usize::from(cols) {
        return Err(SysParseError {
            line: line_no,
            message: format!(
                "reflex cell ~{id} ({rows}x{cols}) expected {} bytes, got {}",
                usize::from(rows) * usize::from(cols),
                weights.len()
            ),
        });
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

/// Header syntax:
/// `fn <name> [%0:<type> %1:<type> ...] -> <ret_type>`
fn parse_function(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<Function, SysParseError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 4 {
        return Err(SysParseError {
            line: line_no,
            message: "invalid `fn` signature: expected `fn <name> [%0:ty ...] -> <ret_ty>`"
                .to_string(),
        });
    }
    let name = toks[1].to_string();
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(SysParseError {
            line: line_no,
            message: format!("invalid function identifier `{name}`"),
        });
    }

    let arrow_idx = toks
        .iter()
        .position(|&t| t == "->")
        .ok_or_else(|| SysParseError {
            line: line_no,
            message: format!("function `{name}` missing `-> <ret_type>`"),
        })?;
    if arrow_idx + 2 != toks.len() {
        return Err(SysParseError {
            line: line_no,
            message: "expected exactly one return type token after `->`".to_string(),
        });
    }

    let mut params = Vec::new();
    for p_tok in &toks[2..arrow_idx] {
        let (reg_part, ty_part) = p_tok.split_once(':').ok_or_else(|| SysParseError {
            line: line_no,
            message: format!("parameter `{p_tok}` must have form `%<id>:<type>`"),
        })?;
        let reg = parse_reg_id(line_no, reg_part)?;
        let ty = SysType::parse(ty_part).ok_or_else(|| SysParseError {
            line: line_no,
            message: format!("unknown parameter type `{ty_part}`"),
        })?;
        if matches!(ty, SysType::Void) {
            return Err(SysParseError {
                line: line_no,
                message: "`void` is not valid as a parameter type".to_string(),
            });
        }
        params.push(Param { reg, ty });
    }

    let ret_type = SysType::parse(toks[arrow_idx + 1]).ok_or_else(|| SysParseError {
        line: line_no,
        message: format!("unknown return type `{}`", toks[arrow_idx + 1]),
    })?;

    *pos += 1;
    let mut contracts = Vec::new();
    while *pos < lines.len() {
        let (c_line, ref c_toks) = lines[*pos];
        match c_toks[0] {
            "requires" => {
                contracts.push(Stmt::Requires(parse_contract_clause(
                    c_line, c_toks, false,
                )?));
                *pos += 1;
            }
            "ensures" => {
                contracts.push(Stmt::Ensures(parse_contract_clause(c_line, c_toks, true)?));
                *pos += 1;
            }
            _ => break,
        }
    }

    let (mut body, term) = parse_block(lines, pos, &["end"])?;
    if term != "end" {
        return Err(SysParseError {
            line: line_no,
            message: format!("unclosed function `{name}` (missing `end`)"),
        });
    }
    if !contracts.is_empty() {
        contracts.append(&mut body);
        body = contracts;
    }

    Ok(Function {
        name,
        params,
        ret_type,
        body,
    })
}

fn parse_contract_clause(
    line_no: usize,
    toks: &[&str],
    is_ensures: bool,
) -> Result<ContractClause, SysParseError> {
    let kw = if is_ensures { "ensures" } else { "requires" };
    if toks.len() == 3 && toks[1] == "pow2" {
        let expr = parse_contract_expr(line_no, toks[2], is_ensures)?;
        if is_ensures && !matches!(expr, ContractExpr::RetVal | ContractExpr::RetLen) {
            return Err(SysParseError {
                line: line_no,
                message: "`ensures pow2` must constrain `ret` or `len(ret)`".to_string(),
            });
        }
        return Ok(ContractClause::Pow2(expr));
    }
    if toks.len() != 4 {
        return Err(SysParseError {
            line: line_no,
            message: if is_ensures {
                "syntax: `ensures <=|<|>=|>|== ret|len(ret) <expr>` or `ensures pow2 ret`"
                    .to_string()
            } else {
                "syntax: `requires <=|<|>=|>|== <expr> <expr>` or `requires pow2 <expr>`"
                    .to_string()
            },
        });
    }
    let op = match toks[1] {
        "<=" => ContractCmp::Le,
        "<" => ContractCmp::Lt,
        ">=" => ContractCmp::Ge,
        ">" => ContractCmp::Gt,
        "==" => ContractCmp::Eq,
        other => {
            return Err(SysParseError {
                line: line_no,
                message: format!(
                    "invalid `{kw}` operator `{other}` (expected `<=`, `<`, `>=`, `>`, `==`, or `pow2`)"
                ),
            });
        }
    };
    let lhs = parse_contract_expr(line_no, toks[2], is_ensures)?;
    let rhs = parse_contract_expr(line_no, toks[3], is_ensures)?;
    if is_ensures {
        let lhs_is_ret = matches!(lhs, ContractExpr::RetVal | ContractExpr::RetLen);
        let rhs_is_ret = matches!(rhs, ContractExpr::RetVal | ContractExpr::RetLen);
        if !lhs_is_ret && !rhs_is_ret {
            return Err(SysParseError {
                line: line_no,
                message: "`ensures` clause must refer to `ret` or `len(ret)`".to_string(),
            });
        }
    }
    Ok(ContractClause::Cmp { op, lhs, rhs })
}

fn parse_contract_expr(
    line_no: usize,
    tok: &str,
    allow_ret: bool,
) -> Result<ContractExpr, SysParseError> {
    if tok == "ret" {
        if !allow_ret {
            return Err(SysParseError {
                line: line_no,
                message: "`ret` is only valid in `ensures` clauses, not `requires`".to_string(),
            });
        }
        return Ok(ContractExpr::RetVal);
    }
    if tok == "len(ret)" {
        if !allow_ret {
            return Err(SysParseError {
                line: line_no,
                message: "`len(ret)` is only valid in `ensures` clauses, not `requires`"
                    .to_string(),
            });
        }
        return Ok(ContractExpr::RetLen);
    }
    if let Some(inner) = tok.strip_prefix("len(").and_then(|s| s.strip_suffix(')')) {
        let reg = parse_reg_id(line_no, inner)?;
        return Ok(ContractExpr::Len(reg));
    }
    if tok.starts_with('%') {
        let reg = parse_reg_id(line_no, tok)?;
        return Ok(ContractExpr::Param(reg));
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        let v = u64::from_str_radix(hex, 16).map_err(|_| SysParseError {
            line: line_no,
            message: format!("invalid unsigned hex contract literal `{tok}`"),
        })?;
        return Ok(ContractExpr::IntLit(v));
    }
    if let Ok(v) = tok.parse::<u64>() {
        return Ok(ContractExpr::IntLit(v));
    }
    Err(SysParseError {
        line: line_no,
        message: format!(
            "invalid contract expression `{tok}` (expected `%<id>`, non-negative int, `len(%<id>)`, or `ret`)"
        ),
    })
}

fn parse_block<'a>(
    lines: &[(usize, Vec<&'a str>)],
    pos: &mut usize,
    terminators: &[&str],
) -> Result<(Vec<Stmt>, &'a str), SysParseError> {
    let mut stmts = Vec::new();

    while *pos < lines.len() {
        let (line_no, ref toks) = lines[*pos];
        let head = toks[0];
        if terminators.contains(&head) {
            *pos += 1;
            return Ok((stmts, head));
        }

        match head {
            "requires" | "ensures" => {
                return Err(SysParseError {
                    line: line_no,
                    message: format!(
                        "`{head}` contract clauses must appear in the function header before any body statements"
                    ),
                });
            }
            "own_alloc" => {
                // `own_alloc [align(16|32|64)] %dst:own<T> <count_op>`
                let (align, target_tok, count_tok) = if toks.len() == 3 {
                    (None, toks[1], toks[2])
                } else if toks.len() == 4 {
                    (Some(parse_align_spec(line_no, toks[1])?), toks[2], toks[3])
                } else {
                    return Err(SysParseError {
                        line: line_no,
                        message:
                            "syntax: `own_alloc [align(16|32|64)] %dst:own<T> <count_operand>`"
                                .to_string(),
                    });
                };
                let (reg_part, ty_part) =
                    target_tok.split_once(':').ok_or_else(|| SysParseError {
                        line: line_no,
                        message: format!(
                            "`own_alloc` target `{target_tok}` must declare `%<id>:own<T>`"
                        ),
                    })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let elem_ty = match SysType::parse(ty_part) {
                    Some(SysType::Own(t)) => t,
                    _ => {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!(
                                "`own_alloc` target type `{ty_part}` must be `own<T>`"
                            ),
                        });
                    }
                };
                let count = parse_operand(line_no, count_tok)?;
                stmts.push(Stmt::OwnAlloc {
                    dst_reg,
                    elem_ty,
                    count,
                    align,
                });
                *pos += 1;
            }
            "own_ro" => {
                // `own_ro %slice:ro<T> %owner`
                if toks.len() != 3 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `own_ro %slice:ro<T> %owner`".to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("`own_ro` target `{}` must declare `%<id>:ro<T>`", toks[1]),
                })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let elem_ty = match SysType::parse(ty_part) {
                    Some(SysType::RoSlice(t)) => t,
                    _ => {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!("`own_ro` target type `{ty_part}` must be `ro<T>`"),
                        });
                    }
                };
                let owner_reg = parse_reg_id(line_no, toks[2])?;
                stmts.push(Stmt::OwnRo {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                });
                *pos += 1;
            }
            "own_mut" => {
                // `own_mut %slice:mut<T> %owner`
                if toks.len() != 3 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `own_mut %slice:mut<T> %owner`".to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("`own_mut` target `{}` must declare `%<id>:mut<T>`", toks[1]),
                })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let elem_ty = match SysType::parse(ty_part) {
                    Some(SysType::MutSlice(t)) => t,
                    _ => {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!("`own_mut` target type `{ty_part}` must be `mut<T>`"),
                        });
                    }
                };
                let owner_reg = parse_reg_id(line_no, toks[2])?;
                stmts.push(Stmt::OwnMut {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                });
                *pos += 1;
            }
            "own_move" => {
                // `own_move %dst:own<T> %src`
                if toks.len() != 3 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `own_move %dst:own<T> %src`".to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!(
                        "`own_move` target `{}` must declare `%<id>:own<T>`",
                        toks[1]
                    ),
                })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let elem_ty = match SysType::parse(ty_part) {
                    Some(SysType::Own(t)) => t,
                    _ => {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!("`own_move` target type `{ty_part}` must be `own<T>`"),
                        });
                    }
                };
                let src_reg = parse_reg_id(line_no, toks[2])?;
                stmts.push(Stmt::OwnMove {
                    dst_reg,
                    elem_ty,
                    src_reg,
                });
                *pos += 1;
            }
            "own_free" => {
                // `own_free %owner`
                if toks.len() != 2 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `own_free %owner`".to_string(),
                    });
                }
                let owner_reg = parse_reg_id(line_no, toks[1])?;
                stmts.push(Stmt::OwnFree { owner_reg });
                *pos += 1;
            }
            "call" => {
                // Standalone void call: `call <fn_name> [args...]`
                if toks.len() < 2 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `call <fn_name> [args...]`".to_string(),
                    });
                }
                let callee = toks[1].to_string();
                let mut args = Vec::with_capacity(toks.len() - 2);
                for &a in &toks[2..] {
                    args.push(parse_operand(line_no, a)?);
                }
                stmts.push(Stmt::CallVoid { callee, args });
                *pos += 1;
            }
            "guard" => {
                // `guard <= <lhs> <rhs>`
                if toks.len() != 4 || toks[1] != "<=" {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `guard <= <lhs_operand> <rhs_operand>`".to_string(),
                    });
                }
                let lhs = parse_operand(line_no, toks[2])?;
                let rhs = parse_operand(line_no, toks[3])?;
                stmts.push(Stmt::GuardLe { lhs, rhs });
                *pos += 1;
            }
            "guard_pow2" => {
                // `guard_pow2 <usize_op>`
                if toks.len() != 2 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `guard_pow2 <usize_operand>`".to_string(),
                    });
                }
                let op = parse_operand(line_no, toks[1])?;
                stmts.push(Stmt::GuardPow2 { op });
                *pos += 1;
            }
            "arena_alloc" => {
                // `arena_alloc [align(16|32|64)] %dst:mut<T> %arena <count_op>`
                let (align, target_tok, arena_tok, count_tok) = if toks.len() == 4 {
                    (None, toks[1], toks[2], toks[3])
                } else if toks.len() == 5 {
                    (
                        Some(parse_align_spec(line_no, toks[1])?),
                        toks[2],
                        toks[3],
                        toks[4],
                    )
                } else {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `arena_alloc [align(16|32|64)] %dst:mut<T> %arena <count_operand>`"
                            .to_string(),
                    });
                };
                let (reg_part, ty_part) =
                    target_tok.split_once(':').ok_or_else(|| SysParseError {
                        line: line_no,
                        message: format!(
                            "`arena_alloc` target `{target_tok}` must declare `%<id>:mut<T>`"
                        ),
                    })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let elem_ty = match SysType::parse(ty_part) {
                    Some(SysType::MutSlice(t)) => t,
                    _ => {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!(
                                "`arena_alloc` target type `{ty_part}` must be `mut<T>`"
                            ),
                        });
                    }
                };
                let arena_reg = parse_reg_id(line_no, arena_tok)?;
                let count = parse_operand(line_no, count_tok)?;
                stmts.push(Stmt::ArenaAlloc {
                    dst_reg,
                    elem_ty,
                    arena_reg,
                    count,
                    align,
                });
                *pos += 1;
            }
            "split_mut" => {
                // `split_mut %src <mid_op> -> %left %right`
                if toks.len() != 6 || toks[3] != "->" {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `split_mut %src <mid_operand> -> %left %right`"
                            .to_string(),
                    });
                }
                let src_reg = parse_reg_id(line_no, toks[1])?;
                let mid = parse_operand(line_no, toks[2])?;
                let left_reg = parse_reg_id(line_no, toks[4])?;
                let right_reg = parse_reg_id(line_no, toks[5])?;
                stmts.push(Stmt::SplitMut {
                    src_reg,
                    mid,
                    left_reg,
                    right_reg,
                });
                *pos += 1;
            }
            "col_ro" => {
                // `col_ro %dst:ro<T> %tbl <field_name>`
                if toks.len() != 4 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `col_ro %dst:ro<T> %tbl <field_name>`".to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("`col_ro` target `{}` must declare `%<id>:ro<T>`", toks[1]),
                })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let elem_ty = match SysType::parse(ty_part) {
                    Some(SysType::RoSlice(t)) => t,
                    _ => {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!("`col_ro` target type `{ty_part}` must be `ro<T>`"),
                        });
                    }
                };
                let table_reg = parse_reg_id(line_no, toks[2])?;
                let field = toks[3];
                if !is_valid_ident(field) {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!("invalid field name `{field}` in `col_ro`"),
                    });
                }
                stmts.push(Stmt::ColRo {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field: field.to_string(),
                });
                *pos += 1;
            }
            "col_mut" => {
                // `col_mut %dst:mut<T> %tbl <field_name>`
                if toks.len() != 4 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `col_mut %dst:mut<T> %tbl <field_name>`".to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("`col_mut` target `{}` must declare `%<id>:mut<T>`", toks[1]),
                })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let elem_ty = match SysType::parse(ty_part) {
                    Some(SysType::MutSlice(t)) => t,
                    _ => {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!("`col_mut` target type `{ty_part}` must be `mut<T>`"),
                        });
                    }
                };
                let table_reg = parse_reg_id(line_no, toks[2])?;
                let field = toks[3];
                if !is_valid_ident(field) {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!("invalid field name `{field}` in `col_mut`"),
                    });
                }
                stmts.push(Stmt::ColMut {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field: field.to_string(),
                });
                *pos += 1;
            }
            "try_ret" => {
                // `try_ret %dst:T %r`
                if toks.len() != 3 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `try_ret %dst:T %r`".to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!(
                        "`try_ret` target `{}` must declare `%<id>:<ScalarType>`",
                        toks[1]
                    ),
                })?;
                let dst_reg = parse_reg_id(line_no, reg_part)?;
                let dst_ty = ScalarType::parse(ty_part).ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("unknown scalar type `{ty_part}` in `try_ret`"),
                })?;
                let res_reg = parse_reg_id(line_no, toks[2])?;
                stmts.push(Stmt::TryRet {
                    dst_reg,
                    dst_ty,
                    res_reg,
                });
                *pos += 1;
            }
            "st" => {
                // `st %mut_slice <idx> <val>`
                if toks.len() != 4 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `st %mut_slice <index> <value>`".to_string(),
                    });
                }
                let slice_reg = parse_reg_id(line_no, toks[1])?;
                let index = parse_operand(line_no, toks[2])?;
                let value = parse_operand(line_no, toks[3])?;
                stmts.push(Stmt::Store {
                    slice_reg,
                    index,
                    value,
                });
                *pos += 1;
            }
            "v_store" => {
                // `v_store %mut_slice <idx> %vec`
                if toks.len() != 4 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `v_store %mut_slice <index> %vec`".to_string(),
                    });
                }
                let slice_reg = parse_reg_id(line_no, toks[1])?;
                let index = parse_operand(line_no, toks[2])?;
                let value = parse_operand(line_no, toks[3])?;
                stmts.push(Stmt::VStore {
                    slice_reg,
                    index,
                    value,
                });
                *pos += 1;
            }
            "prefetch" => {
                // `prefetch %slice <idx>`
                if toks.len() != 3 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `prefetch %slice <index>`".to_string(),
                    });
                }
                let slice_reg = parse_reg_id(line_no, toks[1])?;
                let index = parse_operand(line_no, toks[2])?;
                stmts.push(Stmt::Prefetch { slice_reg, index });
                *pos += 1;
            }
            "var" => {
                // `var %reg:ty = <init_op>`
                if toks.len() != 4 || toks[2] != "=" {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `var %<id>:<type> = <init_operand>`".to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("`var` target `{}` must declare `%<id>:<type>`", toks[1]),
                })?;
                let reg = parse_reg_id(line_no, reg_part)?;
                let ty = parse_sys_type_checked(line_no, ty_part, "value")?;
                if !ty.is_value_type() {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!("non-value type `{ty_part}` not valid in `var`"),
                    });
                }
                let init = parse_operand(line_no, toks[3])?;
                stmts.push(Stmt::Var { reg, ty, init });
                *pos += 1;
            }
            "set" => {
                // `set %reg = <val_op>`
                if toks.len() != 4 || toks[2] != "=" {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `set %<id> = <operand>`".to_string(),
                    });
                }
                let reg = parse_reg_id(line_no, toks[1])?;
                let value = parse_operand(line_no, toks[3])?;
                stmts.push(Stmt::Set { reg, value });
                *pos += 1;
            }
            "while_lt" => {
                // `while_lt <lhs_op> <rhs_op> ... end`
                if toks.len() != 3 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `while_lt <lhs_operand> <rhs_operand>`".to_string(),
                    });
                }
                let lhs = parse_operand(line_no, toks[1])?;
                let rhs = parse_operand(line_no, toks[2])?;
                *pos += 1;
                let (body, term) = parse_block(lines, pos, &["end"])?;
                if term != "end" {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!("unclosed `while_lt` at line {line_no}"),
                    });
                }
                stmts.push(Stmt::WhileLt { lhs, rhs, body });
            }
            "for_range" | "par_for" => {
                // `for_range %i <start> <end>` or `par_for %i <start> <end>`
                if toks.len() != 4 {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!("syntax: `{head} %idx_reg <start> <end>`"),
                    });
                }
                let parallel = head == "par_for";
                let idx_reg = parse_reg_id(line_no, toks[1])?;
                let start = parse_operand(line_no, toks[2])?;
                let end = parse_operand(line_no, toks[3])?;
                *pos += 1;
                let (body, term) = parse_block(lines, pos, &["end"])?;
                if term != "end" {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!("unclosed `{head}` at line {line_no}"),
                    });
                }
                stmts.push(Stmt::ForRange {
                    idx_reg,
                    start,
                    end,
                    parallel,
                    body,
                });
            }
            "if_cond" => {
                if toks.len() != 2 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `if_cond <bool_operand>`".to_string(),
                    });
                }
                let cond = parse_operand(line_no, toks[1])?;
                *pos += 1;
                let (then_body, term) = parse_block(lines, pos, &["else_br", "end"])?;
                let else_body = if term == "else_br" {
                    let (eb, term2) = parse_block(lines, pos, &["end"])?;
                    if term2 != "end" {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!("unclosed `else_br` for `if_cond` at line {line_no}"),
                        });
                    }
                    eb
                } else {
                    Vec::new()
                };
                stmts.push(Stmt::If {
                    cond,
                    then_body,
                    else_body,
                });
            }
            "break_loop" => {
                if toks.len() != 1 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `break_loop` takes no operands".to_string(),
                    });
                }
                stmts.push(Stmt::Break);
                *pos += 1;
            }
            "continue_loop" => {
                if toks.len() != 1 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `continue_loop` takes no operands".to_string(),
                    });
                }
                stmts.push(Stmt::Continue);
                *pos += 1;
            }
            "ret" => {
                if toks.len() == 1 {
                    stmts.push(Stmt::Return(None));
                } else if toks.len() == 2 {
                    stmts.push(Stmt::Return(Some(parse_operand(line_no, toks[1])?)));
                } else {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `ret [<operand>]`".to_string(),
                    });
                }
                *pos += 1;
            }
            lhs if lhs.starts_with('%') => {
                let (reg_part, ty_part) = lhs.split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!(
                        "SSA binding `{lhs}` must declare explicit type `%<id>:<type>`"
                    ),
                })?;
                let reg = parse_reg_id(line_no, reg_part)?;
                let ty = parse_sys_type_checked(line_no, ty_part, "value")?;
                if !(ty.is_value_type() || matches!(ty, SysType::Own(_))) {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!("unknown value type `{ty_part}` in SSA binding"),
                    });
                }
                if toks.len() < 3 || toks[1] != "=" {
                    return Err(SysParseError {
                        line: line_no,
                        message: "expected `=` after `%<id>:<type>`".to_string(),
                    });
                }
                let op_toks = &toks[2..];
                if matches!(ty, SysType::Own(_)) && op_toks[0] != "call" {
                    return Err(SysParseError {
                        line: line_no,
                        message: format!(
                            "`own<T>` binding via `=` is only valid for `call <fn> ...` (use `own_alloc` or `own_move`, not `{}`)",
                            op_toks[0]
                        ),
                    });
                }
                if let Some(reduce_kind) = parse_reduce_kind(op_toks[0]) {
                    // `%dst:T = reduce_add <init> <count> %idx_reg`
                    let SysType::Scalar(acc_type) = ty else {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!(
                                "`{}` requires a numeric scalar accumulator type, got `{ty_part}`",
                                op_toks[0]
                            ),
                        });
                    };
                    if op_toks.len() != 4 {
                        return Err(SysParseError {
                            line: line_no,
                            message: format!(
                                "syntax: `%dst:ty = {} <init> <trip_count> %idx_reg`",
                                op_toks[0]
                            ),
                        });
                    }
                    let init = parse_operand(line_no, op_toks[1])?;
                    let count = parse_operand(line_no, op_toks[2])?;
                    let idx_reg = parse_reg_id(line_no, op_toks[3])?;
                    *pos += 1;
                    let (body, yield_op) = parse_reduce_body(lines, pos, line_no)?;
                    stmts.push(Stmt::Let {
                        reg,
                        ty: SysType::Scalar(acc_type),
                        rhs: Rhs::Reduce {
                            kind: reduce_kind,
                            acc_type,
                            init,
                            count,
                            idx_reg,
                            body,
                            yield_op,
                        },
                    });
                } else {
                    let rhs = parse_rhs(line_no, op_toks)?;
                    stmts.push(Stmt::Let { reg, ty, rhs });
                    *pos += 1;
                }
            }
            other => {
                return Err(SysParseError {
                    line: line_no,
                    message: format!("unrecognized statement `{other}`"),
                });
            }
        }
    }

    Err(SysParseError {
        line: lines.last().map_or(1, |x| x.0),
        message: format!("unexpected EOF, expected one of {:?}", terminators),
    })
}

fn parse_reduce_kind(op: &str) -> Option<ReduceKind> {
    match op {
        "reduce_add" => Some(ReduceKind::Add),
        "reduce_max" => Some(ReduceKind::Max),
        "reduce_min" => Some(ReduceKind::Min),
        "reduce_xor" => Some(ReduceKind::Xor),
        _ => None,
    }
}

fn contains_side_effects(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Requires(_)
        | Stmt::Ensures(_)
        | Stmt::Store { .. }
        | Stmt::VStore { .. }
        | Stmt::Return(_)
        | Stmt::GuardLe { .. }
        | Stmt::GuardPow2 { .. }
        | Stmt::ArenaAlloc { .. }
        | Stmt::OwnAlloc { .. }
        | Stmt::OwnMut { .. }
        | Stmt::OwnMove { .. }
        | Stmt::OwnFree { .. }
        | Stmt::SplitMut { .. }
        | Stmt::ColMut { .. }
        | Stmt::TryRet { .. }
        | Stmt::CallVoid { .. }
        | Stmt::Break
        | Stmt::Continue => true,
        Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => contains_side_effects(body),
        Stmt::If {
            then_body,
            else_body,
            ..
        } => contains_side_effects(then_body) || contains_side_effects(else_body),
        _ => false,
    })
}

fn parse_reduce_body(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    open_line: usize,
) -> Result<(Vec<Stmt>, Operand), SysParseError> {
    let (body, term) = parse_block(lines, pos, &["yield"])?;
    if term != "yield" {
        return Err(SysParseError {
            line: open_line,
            message: "unclosed `reduce_*` block (missing `yield <operand>`)".to_string(),
        });
    }
    let (yield_line, ref yield_toks) = lines[*pos - 1];
    if yield_toks.len() != 2 {
        return Err(SysParseError {
            line: yield_line,
            message: "syntax: `yield <operand>` to close reduce block".to_string(),
        });
    }
    if contains_side_effects(&body) {
        return Err(SysParseError {
            line: open_line,
            message: "associative `reduce_*` body must be side-effect-free (`st`, `v_store`, `ret`, `guard`, `guard_pow2`, `arena_alloc`, `split_mut`, `col_mut`, `try_ret`, `break_loop`, `continue_loop` forbidden)"
                .to_string(),
        });
    }
    let y = parse_operand(yield_line, yield_toks[1])?;
    Ok((body, y))
}

fn parse_rhs(line_no: usize, toks: &[&str]) -> Result<Rhs, SysParseError> {
    let op = toks[0];
    let check_arity = |expected: usize| -> Result<(), SysParseError> {
        if toks.len() != expected + 1 {
            Err(SysParseError {
                line: line_no,
                message: format!(
                    "opcode `{op}` expects {expected} operand(s), got {}",
                    toks.len() - 1
                ),
            })
        } else {
            Ok(())
        }
    };

    if let Some(bin) = match op {
        "add" => Some(BinAluOp::Add),
        "sub" => Some(BinAluOp::Sub),
        "mul" => Some(BinAluOp::Mul),
        "div" => Some(BinAluOp::Div),
        "rem" => Some(BinAluOp::Rem),
        "min" => Some(BinAluOp::Min),
        "max" => Some(BinAluOp::Max),
        "and" => Some(BinAluOp::And),
        "or" => Some(BinAluOp::Or),
        "xor" => Some(BinAluOp::Xor),
        "shl" => Some(BinAluOp::Shl),
        "shr" => Some(BinAluOp::Shr),
        "atan2" => Some(BinAluOp::Atan2),
        "rotl" => Some(BinAluOp::Rotl),
        "rotr" => Some(BinAluOp::Rotr),
        "add_sat" => Some(BinAluOp::AddSat),
        "sub_sat" => Some(BinAluOp::SubSat),
        "mul_hi" => Some(BinAluOp::MulHi),
        _ => None,
    } {
        check_arity(2)?;
        return Ok(Rhs::BinOp(
            bin,
            parse_operand(line_no, toks[1])?,
            parse_operand(line_no, toks[2])?,
        ));
    }

    if let Some(un) = match op {
        "neg" => Some(UnaryAluOp::Neg),
        "abs" => Some(UnaryAluOp::Abs),
        "not" => Some(UnaryAluOp::Not),
        "sqrt" => Some(UnaryAluOp::Sqrt),
        "sin" => Some(UnaryAluOp::Sin),
        "cos" => Some(UnaryAluOp::Cos),
        "tanh" => Some(UnaryAluOp::Tanh),
        "exp" => Some(UnaryAluOp::Exp),
        "floor" => Some(UnaryAluOp::Floor),
        "popcnt" => Some(UnaryAluOp::Popcnt),
        "clz" => Some(UnaryAluOp::Clz),
        "ctz" => Some(UnaryAluOp::Ctz),
        "bswap" => Some(UnaryAluOp::Bswap),
        "bitrev" => Some(UnaryAluOp::Bitrev),
        _ => None,
    } {
        check_arity(1)?;
        return Ok(Rhs::UnaryOp(un, parse_operand(line_no, toks[1])?));
    }

    if let Some(cmp) = match op {
        "eq" => Some(CmpOp::Eq),
        "ne" => Some(CmpOp::Ne),
        "lt" => Some(CmpOp::Lt),
        "le" => Some(CmpOp::Le),
        "gt" => Some(CmpOp::Gt),
        "ge" => Some(CmpOp::Ge),
        _ => None,
    } {
        check_arity(2)?;
        return Ok(Rhs::Cmp(
            cmp,
            parse_operand(line_no, toks[1])?,
            parse_operand(line_no, toks[2])?,
        ));
    }

    if let Some(vbin) = match op {
        "v_add" => Some(SimdBinOp::Add),
        "v_sub" => Some(SimdBinOp::Sub),
        "v_mul" => Some(SimdBinOp::Mul),
        "v_div" => Some(SimdBinOp::Div),
        "v_min" => Some(SimdBinOp::Min),
        "v_max" => Some(SimdBinOp::Max),
        "v_and" => Some(SimdBinOp::And),
        "v_or" => Some(SimdBinOp::Or),
        "v_xor" => Some(SimdBinOp::Xor),
        _ => None,
    } {
        check_arity(2)?;
        return Ok(Rhs::VBinOp(
            vbin,
            parse_operand(line_no, toks[1])?,
            parse_operand(line_no, toks[2])?,
        ));
    }

    if let Some(vcmp) = match op {
        "v_cmp_lt" => Some(SimdCmpOp::Lt),
        "v_cmp_le" => Some(SimdCmpOp::Le),
        "v_cmp_eq" => Some(SimdCmpOp::Eq),
        "v_cmp_gt" => Some(SimdCmpOp::Gt),
        _ => None,
    } {
        check_arity(2)?;
        return Ok(Rhs::VCmp(
            vcmp,
            parse_operand(line_no, toks[1])?,
            parse_operand(line_no, toks[2])?,
        ));
    }

    if let Some(vred) = match op {
        "v_hadd" => Some(SimdReduceOp::Add),
        "v_hmax" => Some(SimdReduceOp::Max),
        "v_hmin" => Some(SimdReduceOp::Min),
        _ => None,
    } {
        check_arity(1)?;
        return Ok(Rhs::VReduce(vred, parse_operand(line_no, toks[1])?));
    }

    match op {
        "const" => {
            check_arity(1)?;
            Ok(Rhs::Const(parse_operand(line_no, toks[1])?))
        }
        "len" => {
            check_arity(1)?;
            Ok(Rhs::Len(parse_reg_id(line_no, toks[1])?))
        }
        "mul_checked" => {
            check_arity(2)?;
            Ok(Rhs::MulChecked(
                parse_operand(line_no, toks[1])?,
                parse_operand(line_no, toks[2])?,
            ))
        }
        "fma" => {
            check_arity(3)?;
            Ok(Rhs::Fma(
                parse_operand(line_no, toks[1])?,
                parse_operand(line_no, toks[2])?,
                parse_operand(line_no, toks[3])?,
            ))
        }
        "clamp" => {
            check_arity(3)?;
            Ok(Rhs::Clamp(
                parse_operand(line_no, toks[1])?,
                parse_operand(line_no, toks[2])?,
                parse_operand(line_no, toks[3])?,
            ))
        }
        "sel" => {
            check_arity(3)?;
            Ok(Rhs::Select(
                parse_operand(line_no, toks[1])?,
                parse_operand(line_no, toks[2])?,
                parse_operand(line_no, toks[3])?,
            ))
        }
        "cast" => {
            check_arity(2)?;
            let target = ScalarType::parse(toks[1]).ok_or_else(|| SysParseError {
                line: line_no,
                message: format!("unknown cast target type `{}`", toks[1]),
            })?;
            Ok(Rhs::Cast(target, parse_operand(line_no, toks[2])?))
        }
        "ld" => {
            check_arity(2)?;
            Ok(Rhs::Load {
                slice_reg: parse_reg_id(line_no, toks[1])?,
                index: parse_operand(line_no, toks[2])?,
            })
        }
        "v_splat" => {
            check_arity(3)?;
            let elem_ty = ScalarType::parse(toks[1]).ok_or_else(|| SysParseError {
                line: line_no,
                message: format!("unknown `v_splat` scalar type `{}`", toks[1]),
            })?;
            let lanes: u16 = toks[2].parse().map_err(|_| SysParseError {
                line: line_no,
                message: format!(
                    "invalid `v_splat` lane count `{}` (allowed: 2, 4, 8, 16, 32, 64)",
                    toks[2]
                ),
            })?;
            if !is_valid_simd_spec(elem_ty, lanes) {
                return Err(SysParseError {
                    line: line_no,
                    message: format!(
                        "unsupported `v_splat` vector spec `vec<{}, {lanes}>` (allowed element types: f32/f64/i8..i64/u8..u64; allowed lanes: 2, 4, 8, 16, 32, 64)",
                        elem_ty.name()
                    ),
                });
            }
            Ok(Rhs::VSplat {
                elem_ty,
                lanes,
                value: parse_operand(line_no, toks[3])?,
            })
        }
        "v_load" => {
            check_arity(2)?;
            Ok(Rhs::VLoad {
                slice_reg: parse_reg_id(line_no, toks[1])?,
                index: parse_operand(line_no, toks[2])?,
            })
        }
        "v_fma" => {
            check_arity(3)?;
            Ok(Rhs::VFma(
                parse_operand(line_no, toks[1])?,
                parse_operand(line_no, toks[2])?,
                parse_operand(line_no, toks[3])?,
            ))
        }
        "v_select" => {
            check_arity(3)?;
            Ok(Rhs::VSelect(
                parse_operand(line_no, toks[1])?,
                parse_operand(line_no, toks[2])?,
                parse_operand(line_no, toks[3])?,
            ))
        }
        "v_extract" => {
            check_arity(2)?;
            let vec = parse_operand(line_no, toks[1])?;
            let lane: u16 = toks[2].parse().map_err(|_| SysParseError {
                line: line_no,
                message: format!(
                    "invalid `v_extract` lane index `{}` (expected non-negative u16 constant)",
                    toks[2]
                ),
            })?;
            Ok(Rhs::VExtract { vec, lane })
        }
        "v_shuffle" => {
            if toks.len() < 4 {
                return Err(SysParseError {
                    line: line_no,
                    message: "syntax: `v_shuffle %a %b <i0,i1,...>`".to_string(),
                });
            }
            let lhs = parse_operand(line_no, toks[1])?;
            let rhs = parse_operand(line_no, toks[2])?;
            let raw_mask = toks[3..].join("");
            let mask_str = raw_mask
                .strip_prefix('<')
                .and_then(|s| s.strip_suffix('>'))
                .or_else(|| raw_mask.strip_prefix('[').and_then(|s| s.strip_suffix(']')))
                .unwrap_or(&raw_mask);
            if mask_str.is_empty() || !mask_str.contains(',') {
                return Err(SysParseError {
                    line: line_no,
                    message: format!(
                        "invalid `v_shuffle` lane mask `{raw_mask}` (expected comma-separated lane indices `i0,i1,...`)"
                    ),
                });
            }
            let mut indices = Vec::new();
            for part in mask_str.split(',') {
                let p = part.trim();
                let idx: u16 = p.parse().map_err(|_| SysParseError {
                    line: line_no,
                    message: format!(
                        "invalid `v_shuffle` lane index `{p}` in `{raw_mask}` (expected non-negative u16)"
                    ),
                })?;
                indices.push(idx);
            }
            Ok(Rhs::VShuffle { lhs, rhs, indices })
        }
        "q8_ld" => {
            check_arity(3)?;
            let cell_id_str = toks[1].strip_prefix('~').ok_or_else(|| SysParseError {
                line: line_no,
                message: format!("`q8_ld` expects `~<cell_id>`, got `{}`", toks[1]),
            })?;
            let cell_id: u16 = cell_id_str.parse().map_err(|_| SysParseError {
                line: line_no,
                message: format!("invalid cell id `{}`", toks[1]),
            })?;
            Ok(Rhs::Q8Load {
                cell_id,
                row: parse_operand(line_no, toks[2])?,
                col: parse_operand(line_no, toks[3])?,
            })
        }
        "ok" => {
            check_arity(1)?;
            Ok(Rhs::Ok(parse_operand(line_no, toks[1])?))
        }
        "err" => {
            check_arity(1)?;
            Ok(Rhs::Err(parse_operand(line_no, toks[1])?))
        }
        "is_ok" => {
            check_arity(1)?;
            Ok(Rhs::IsOk(parse_reg_id(line_no, toks[1])?))
        }
        "unwrap_ok" => {
            check_arity(1)?;
            Ok(Rhs::UnwrapOk(parse_reg_id(line_no, toks[1])?))
        }
        "unwrap_err" => {
            check_arity(1)?;
            Ok(Rhs::UnwrapErr(parse_reg_id(line_no, toks[1])?))
        }
        "call" => {
            if toks.len() < 2 {
                return Err(SysParseError {
                    line: line_no,
                    message: "`call` requires function name".to_string(),
                });
            }
            let callee = toks[1].to_string();
            let mut args = Vec::with_capacity(toks.len() - 2);
            for &a in &toks[2..] {
                args.push(parse_operand(line_no, a)?);
            }
            Ok(Rhs::Call { callee, args })
        }
        other => Err(SysParseError {
            line: line_no,
            message: format!("unknown `!N2` opcode `{other}`"),
        }),
    }
}

fn parse_reg_id(line_no: usize, tok: &str) -> Result<u32, SysParseError> {
    let s = tok.strip_prefix('%').ok_or_else(|| SysParseError {
        line: line_no,
        message: format!("expected SSA register `%<id>`, found `{tok}`"),
    })?;
    s.parse::<u32>().map_err(|_| SysParseError {
        line: line_no,
        message: format!("invalid SSA register id `{tok}`"),
    })
}

fn parse_operand(line_no: usize, tok: &str) -> Result<Operand, SysParseError> {
    if tok.starts_with('%') {
        return Ok(Operand::Reg(parse_reg_id(line_no, tok)?));
    }
    if tok == "true" {
        return Ok(Operand::BoolLit(true));
    }
    if tok == "false" {
        return Ok(Operand::BoolLit(false));
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        if let Ok(v) = i128::from_str_radix(hex, 16) {
            return Ok(Operand::IntLit(v));
        }
        let uv = u128::from_str_radix(hex, 16).map_err(|_| SysParseError {
            line: line_no,
            message: format!("invalid hex literal `{tok}`"),
        })?;
        return Ok(Operand::UIntLit(uv));
    }
    if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
        if let Ok(iv) = tok.parse::<i128>() {
            return Ok(Operand::IntLit(iv));
        }
        if !tok.starts_with('-') {
            if let Ok(uv) = tok.parse::<u128>() {
                return Ok(Operand::UIntLit(uv));
            }
        }
    }
    if let Ok(fv) = tok.parse::<f64>() {
        if fv.is_finite() {
            return Ok(Operand::FloatLit(fv));
        }
    }
    Err(SysParseError {
        line: line_no,
        message: format!("invalid operand `{tok}`"),
    })
}
