//! Linear single-pass parser for Noesis `!N2` General-Purpose Systems Modules.
//!
//! Designed for 100% Zero-Shot LLM fluency:
//! - Every line is a self-contained, bracket-free typed instruction or structured block header.
//! - Zero operator precedence ambiguity, zero macro rules, zero lifetime elision syntax.

use crate::base85;
use crate::ir::ReflexCell;
use crate::sys::ast::{
    BinAluOp, CmpOp, Function, Operand, Param, ReduceKind, Rhs, ScalarType, Stmt, SysModule,
    SysType, UnaryAluOp,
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
        lines.push((idx + 1, clean.split_whitespace().collect()));
    }

    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(SysParseError {
            line: lines.first().map_or(1, |x| x.0),
            message: "expected `!N2` header on first active line".to_string(),
        });
    }

    let mut pos = 1usize;
    let mut cells = Vec::new();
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
        } else if toks[0] == "fn" {
            functions.push(parse_function(&lines, &mut pos)?);
        } else {
            return Err(SysParseError {
                line: line_no,
                message: format!(
                    "unexpected top-level token `{}` (expected `~...` or `fn`)",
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

    Ok(SysModule { cells, functions })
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
    let (body, term) = parse_block(lines, pos, &["end"])?;
    if term != "end" {
        return Err(SysParseError {
            line: line_no,
            message: format!("unclosed function `{name}` (missing `end`)"),
        });
    }

    Ok(Function {
        name,
        params,
        ret_type,
        body,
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
                // `arena_alloc %dst:mut<T> %arena <count_op>`
                if toks.len() != 4 {
                    return Err(SysParseError {
                        line: line_no,
                        message: "syntax: `arena_alloc %dst:mut<T> %arena <count_operand>`"
                            .to_string(),
                    });
                }
                let (reg_part, ty_part) = toks[1].split_once(':').ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!(
                        "`arena_alloc` target `{}` must declare `%<id>:mut<T>`",
                        toks[1]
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
                let arena_reg = parse_reg_id(line_no, toks[2])?;
                let count = parse_operand(line_no, toks[3])?;
                stmts.push(Stmt::ArenaAlloc {
                    dst_reg,
                    elem_ty,
                    arena_reg,
                    count,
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
                let ty = ScalarType::parse(ty_part).ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("unknown scalar type `{ty_part}` in `var`"),
                })?;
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
                let ty = ScalarType::parse(ty_part).ok_or_else(|| SysParseError {
                    line: line_no,
                    message: format!("unknown scalar type `{ty_part}` in SSA binding"),
                })?;
                if toks.len() < 3 || toks[1] != "=" {
                    return Err(SysParseError {
                        line: line_no,
                        message: "expected `=` after `%<id>:<type>`".to_string(),
                    });
                }
                let op_toks = &toks[2..];
                if let Some(reduce_kind) = parse_reduce_kind(op_toks[0]) {
                    // `%dst:T = reduce_add <init> <count> %idx_reg`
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
                        ty,
                        rhs: Rhs::Reduce {
                            kind: reduce_kind,
                            acc_type: ty,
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
        Stmt::Store { .. }
        | Stmt::Return(_)
        | Stmt::GuardLe { .. }
        | Stmt::GuardPow2 { .. }
        | Stmt::ArenaAlloc { .. }
        | Stmt::SplitMut { .. }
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
            message: "associative `reduce_*` body must be side-effect-free (`st`, `ret`, `guard`, `guard_pow2`, `arena_alloc`, `split_mut`, `break_loop`, `continue_loop` forbidden)"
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
        let v = i128::from_str_radix(hex, 16).map_err(|_| SysParseError {
            line: line_no,
            message: format!("invalid hex literal `{tok}`"),
        })?;
        return Ok(Operand::IntLit(v));
    }
    if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
        if let Ok(iv) = tok.parse::<i128>() {
            return Ok(Operand::IntLit(iv));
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
