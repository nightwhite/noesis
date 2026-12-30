//! General Algebraic Tagged `enum` & Exhaustive `match` Lowering for the Noesis `!N2` Frontend.
//!
//! Supports multi-field scalar payload enums (`enum Token { num(f64), span(usize, usize), eof }`),
//! value construction (`enum_make Token::num %v`), mutable enum variables (`var`/`set`), enum
//! parameters, branchless `sel`/`const`, and compile-time exhaustive `match` dispatch.
//!
//! Lowering guarantees ZERO runtime heap allocation, ZERO unions/bitcasts, ZERO `unsafe`:
//! - Every enum type is scalarized into a `u8` discriminant tag + type-pooled typed payload
//!   registers (`ScalarType` slots).
//! - Every `match` lowers to a clean `if_cond` / `else_br` dispatch chain (omitting the
//!   redundant comparison on the final arm because exhaustiveness is proven statically).
//! - Rejects non-exhaustive `match`, duplicate arms, unknown variants, and payload arity or
//!   type mismatches at compile time.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::sys::ast::{is_valid_ident, ScalarType};
use crate::sys::frontend::{
    is_valid_reg_token, lex_frontend_lines, next_fresh_reg_id, parse_fn_header, parse_numeric_reg,
    split_top_level_commas, tokenize_frontend_line, validate_literal_for_scalar, zero_n2_literal,
    FrontendError, FrontendErrorKind, ParsedFnHeader,
};

#[derive(Debug, Clone)]
struct EnumVariant {
    name: String,
    tag: u8,
    fields: Vec<ScalarType>,
    /// Index into `EnumDef::slots` for each field in `fields`.
    slot_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
struct EnumDef {
    name: String,
    variants: Vec<EnumVariant>,
    /// Type-pooled flat scalar payload slots shared across mutually-exclusive variants.
    slots: Vec<ScalarType>,
}

impl EnumDef {
    fn variant(&self, name: &str) -> Option<&EnumVariant> {
        self.variants.iter().find(|v| v.name == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TrackedType {
    Scalar(ScalarType),
    Enum(String),
    Other(String),
}

#[derive(Debug, Clone)]
struct EnumBinding {
    enum_name: String,
    tag_reg: String,
    slot_regs: Vec<String>,
    is_mut: bool,
}

#[derive(Debug, Clone)]
struct RawFn {
    header: ParsedFnHeader,
    line: usize,
    body: Vec<(usize, Vec<String>)>,
    next_reg: u32,
}

/// Lowers all `enum` declarations, `enum_make` constructors, enum `var`/`set`/`const`/`sel`/params,
/// and exhaustive `match` blocks in `src` into standard `!N2` SSA code.
pub fn lower_enums(src: &str) -> Result<String, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            lines.first().map_or(1, |x| x.0),
            "expected `!N2` header on first active line",
        ));
    }

    let mut cells: Vec<String> = Vec::new();
    let mut schemas: Vec<Vec<String>> = Vec::new();
    let mut enums: BTreeMap<String, EnumDef> = BTreeMap::new();
    let mut funcs: Vec<RawFn> = Vec::new();

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if toks[0].starts_with('~') {
            cells.push(toks.join(" "));
            pos += 1;
        } else if toks[0] == "schema" {
            let mut slines = vec![toks.join(" ")];
            pos += 1;
            while pos < lines.len() {
                let (_, ref st) = lines[pos];
                pos += 1;
                if st[0] == "end" {
                    slines.push("end".to_string());
                    break;
                }
                slines.push(format!("  {}", st.join(" ")));
            }
            schemas.push(slines);
        } else if toks[0] == "enum" {
            let def = parse_enum_def(&lines, &mut pos)?;
            if enums.contains_key(&def.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    line_no,
                    format!("duplicate enum definition `{}`", def.name),
                ));
            }
            enums.insert(def.name.clone(), def);
        } else if toks[0] == "fn" {
            let fn_start = pos;
            let header = parse_fn_header(line_no, toks)?;
            pos += 1;
            let mut depth = 0usize;
            let mut body = Vec::new();
            while pos < lines.len() {
                let (bl, ref bt) = lines[pos];
                if bt[0] == "end" {
                    if depth == 0 {
                        pos += 1;
                        break;
                    }
                    depth -= 1;
                } else if matches!(
                    bt[0],
                    "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
                ) {
                    depth += 1;
                }
                body.push((bl, bt.iter().map(|s| (*s).to_string()).collect()));
                pos += 1;
            }
            let next_reg = next_fresh_reg_id(&lines[fn_start..pos]);
            funcs.push(RawFn {
                header,
                line: line_no,
                body,
                next_reg,
            });
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{}`", toks[0]),
            ));
        }
    }

    // Collect function parameter signatures so `call` sites know how to expand enum arguments.
    let mut fn_param_types: HashMap<String, Vec<String>> = HashMap::new();
    for f in &funcs {
        if enums.contains_key(&f.header.ret_type) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                f.line,
                format!(
                    "function `{}` cannot return enum `{}` directly in canonical `!N2`; match inside the function or pass enum values as parameters",
                    f.header.name_spec, f.header.ret_type
                ),
            ));
        }
        fn_param_types.insert(
            f.header.name_spec.clone(),
            f.header.params.iter().map(|(_, t)| t.clone()).collect(),
        );
    }

    let mut out = String::new();
    out.push_str("!N2\n");
    for c in cells {
        out.push_str(&c);
        out.push('\n');
    }
    for s in schemas {
        for l in s {
            out.push_str(&l);
            out.push('\n');
        }
        out.push('\n');
    }

    for f in funcs {
        let lowered_fn = lower_function(&f, &enums, &fn_param_types)?;
        out.push_str(&lowered_fn);
        out.push('\n');
    }

    Ok(out)
}

fn parse_enum_def(lines: &[(usize, Vec<&str>)], pos: &mut usize) -> Result<EnumDef, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumDefinitionError,
            line_no,
            "expected `enum <Name>`",
        ));
    }
    let name = toks[1].to_string();
    if !is_valid_ident(&name)
        || ScalarType::parse(&name).is_some()
        || matches!(
            name.as_str(),
            "void" | "arena" | "str" | "fn" | "schema" | "enum" | "end" | "match"
        )
    {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumDefinitionError,
            line_no,
            format!("invalid enum identifier `{name}`"),
        ));
    }

    let mut raw_variants: Vec<(usize, String)> = Vec::new();
    if toks.len() >= 4 && toks[2] == "{" && toks.last() == Some(&"}") {
        for &v in &toks[3..toks.len() - 1] {
            let cleaned = v.trim_end_matches(',').trim();
            if !cleaned.is_empty() {
                raw_variants.push((line_no, cleaned.to_string()));
            }
        }
        *pos += 1;
    } else {
        let brace_mode = toks.len() == 3 && toks[2] == "{";
        let term = if brace_mode { "}" } else { "end" };
        if !brace_mode && toks.len() != 2 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                line_no,
                format!("invalid header for enum `{name}`"),
            ));
        }
        *pos += 1;
        let mut closed = false;
        while *pos < lines.len() {
            let (vl, ref vt) = lines[*pos];
            *pos += 1;
            if vt[0] == term {
                closed = true;
                break;
            }
            for &item in vt {
                let cleaned = item.trim_end_matches(',').trim();
                if !cleaned.is_empty() {
                    raw_variants.push((vl, cleaned.to_string()));
                }
            }
        }
        if !closed {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                line_no,
                format!("unclosed enum `{name}` (missing `{term}`)"),
            ));
        }
    }

    if raw_variants.is_empty() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumDefinitionError,
            line_no,
            format!("enum `{name}` must declare at least one variant"),
        ));
    }
    if raw_variants.len() > 255 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumDefinitionError,
            line_no,
            format!("enum `{name}` exceeds maximum of 255 variants"),
        ));
    }

    let mut seen_variants = HashSet::new();
    let mut slots: Vec<ScalarType> = Vec::new();
    let mut variants = Vec::with_capacity(raw_variants.len());

    for (idx, (vl, spec)) in raw_variants.into_iter().enumerate() {
        let (vname, fields) = parse_variant_spec(vl, &name, &spec)?;
        if !seen_variants.insert(vname.clone()) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                vl,
                format!("duplicate variant `{vname}` in enum `{name}`"),
            ));
        }
        // Assign each payload field to a type-pooled slot index in `slots`.
        let mut per_ty_occ: HashMap<ScalarType, usize> = HashMap::new();
        let mut slot_indices = Vec::with_capacity(fields.len());
        for &fty in &fields {
            let occ = *per_ty_occ.entry(fty).or_insert(0);
            *per_ty_occ.get_mut(&fty).unwrap() += 1;
            let mut found_idx = None;
            let mut seen_of_ty = 0usize;
            for (s_idx, &s_ty) in slots.iter().enumerate() {
                if s_ty == fty {
                    if seen_of_ty == occ {
                        found_idx = Some(s_idx);
                        break;
                    }
                    seen_of_ty += 1;
                }
            }
            let slot_idx = match found_idx {
                Some(i) => i,
                None => {
                    slots.push(fty);
                    slots.len() - 1
                }
            };
            slot_indices.push(slot_idx);
        }

        variants.push(EnumVariant {
            name: vname,
            tag: idx as u8,
            fields,
            slot_indices,
        });
    }

    Ok(EnumDef {
        name,
        variants,
        slots,
    })
}

fn parse_variant_spec(
    line_no: usize,
    enum_name: &str,
    spec: &str,
) -> Result<(String, Vec<ScalarType>), FrontendError> {
    if let Some(open) = spec.find('(') {
        if !spec.ends_with(')') {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                line_no,
                format!("malformed variant `{spec}` in enum `{enum_name}`"),
            ));
        }
        let vname = &spec[..open];
        if !is_valid_ident(vname) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                line_no,
                format!("invalid variant name `{vname}` in enum `{enum_name}`"),
            ));
        }
        let inner = spec[open + 1..spec.len() - 1].trim();
        if inner.is_empty() {
            return Ok((vname.to_string(), Vec::new()));
        }
        let mut fields = Vec::new();
        for part in split_top_level_commas(inner) {
            let p = part.trim();
            let ty = ScalarType::parse(p).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    line_no,
                    format!(
                        "unsupported non-scalar payload type `{p}` in variant `{enum_name}::{vname}`"
                    ),
                )
            })?;
            fields.push(ty);
        }
        Ok((vname.to_string(), fields))
    } else {
        if !is_valid_ident(spec) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                line_no,
                format!("invalid variant name `{spec}` in enum `{enum_name}`"),
            ));
        }
        Ok((spec.to_string(), Vec::new()))
    }
}

struct FnLowerCtx<'a> {
    enums: &'a BTreeMap<String, EnumDef>,
    fn_param_types: &'a HashMap<String, Vec<String>>,
    next_reg: u32,
    ever_defined_numeric: HashSet<u32>,
}

impl<'a> FnLowerCtx<'a> {
    fn alloc_reg(&mut self) -> String {
        let id = self.next_reg;
        self.next_reg += 1;
        self.ever_defined_numeric.insert(id);
        format!("%{id}")
    }
}

#[derive(Debug, Clone)]
struct ScopeState {
    reg_types: HashMap<String, TrackedType>,
    enum_regs: HashMap<String, EnumBinding>,
    remaps: HashMap<String, String>,
}

impl ScopeState {
    fn remap(&self, tok: &str) -> String {
        self.remaps
            .get(tok)
            .cloned()
            .unwrap_or_else(|| tok.to_string())
    }
}

fn classify_type(ty: &str, enums: &BTreeMap<String, EnumDef>) -> TrackedType {
    if let Some(s) = ScalarType::parse(ty) {
        TrackedType::Scalar(s)
    } else if enums.contains_key(ty) {
        TrackedType::Enum(ty.to_string())
    } else {
        TrackedType::Other(ty.to_string())
    }
}

fn lower_function(
    f: &RawFn,
    enums: &BTreeMap<String, EnumDef>,
    fn_param_types: &HashMap<String, Vec<String>>,
) -> Result<String, FrontendError> {
    let mut ctx = FnLowerCtx {
        enums,
        fn_param_types,
        next_reg: f.next_reg,
        ever_defined_numeric: HashSet::new(),
    };
    let mut scope = ScopeState {
        reg_types: HashMap::new(),
        enum_regs: HashMap::new(),
        remaps: HashMap::new(),
    };

    let mut lowered_params = Vec::new();
    for (reg, ty) in &f.header.params {
        if let Some(id) = parse_numeric_reg(reg) {
            ctx.ever_defined_numeric.insert(id);
        }
        if let Some(edef) = enums.get(ty) {
            let tag_reg = if parse_numeric_reg(reg).is_some() {
                reg.clone()
            } else {
                ctx.alloc_reg()
            };
            lowered_params.push(format!("{tag_reg}:u8"));
            let mut slot_regs = Vec::with_capacity(edef.slots.len());
            for &s_ty in &edef.slots {
                let sreg = ctx.alloc_reg();
                lowered_params.push(format!("{sreg}:{}", s_ty.name()));
                slot_regs.push(sreg);
            }
            scope.enum_regs.insert(
                reg.clone(),
                EnumBinding {
                    enum_name: edef.name.clone(),
                    tag_reg,
                    slot_regs,
                    is_mut: false,
                },
            );
            scope
                .reg_types
                .insert(reg.clone(), TrackedType::Enum(edef.name.clone()));
        } else {
            scope
                .reg_types
                .insert(reg.clone(), classify_type(ty, enums));
            lowered_params.push(format!("{reg}:{ty}"));
        }
    }

    let mut out_lines: Vec<String> = Vec::new();
    let mut idx = 0usize;
    lower_stmts(
        &f.body,
        &mut idx,
        &mut ctx,
        &mut scope,
        &mut out_lines,
        false,
    )?;

    let p_str = lowered_params.join(" ");
    let p_sp = if p_str.is_empty() { "" } else { " " };
    let mut out = String::new();
    out.push_str(&format!(
        "fn {}{p_sp}{p_str} -> {}\n",
        f.header.name_spec, f.header.ret_type
    ));
    for l in out_lines {
        out.push_str("  ");
        out.push_str(&l);
        out.push('\n');
    }
    out.push_str("end\n");
    Ok(out)
}

fn lower_stmts(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    ctx: &mut FnLowerCtx<'_>,
    scope: &mut ScopeState,
    out: &mut Vec<String>,
    stop_on_block_end: bool,
) -> Result<(), FrontendError> {
    while *idx < stmts.len() {
        let (line_no, ref toks) = stmts[*idx];
        if toks.is_empty() {
            *idx += 1;
            continue;
        }
        let head = toks[0].as_str();

        if stop_on_block_end && matches!(head, "end" | "else_br" | "case") {
            return Ok(());
        }

        match head {
            "match" => {
                lower_match(stmts, idx, ctx, scope, out)?;
            }
            "if_cond" => {
                if toks.len() != 2 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        "syntax: `if_cond <bool_operand>`",
                    ));
                }
                let cond = scope.remap(&toks[1]);
                out.push(format!("if_cond {cond}"));
                *idx += 1;
                let mut then_scope = scope.clone();
                lower_stmts(stmts, idx, ctx, &mut then_scope, out, true)?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "else_br" {
                    out.push("else_br".to_string());
                    *idx += 1;
                    let mut else_scope = scope.clone();
                    lower_stmts(stmts, idx, ctx, &mut else_scope, out, true)?;
                }
                if *idx >= stmts.len() || stmts[*idx].1[0] != "end" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        "unclosed `if_cond` block",
                    ));
                }
                out.push("end".to_string());
                *idx += 1;
            }
            "for_range" | "par_for" => {
                if toks.len() != 4 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("syntax: `{head} %i <start> <end>`"),
                    ));
                }
                let idx_reg = toks[1].clone();
                if let Some(id) = parse_numeric_reg(&idx_reg) {
                    ctx.ever_defined_numeric.insert(id);
                }
                let start = scope.remap(&toks[2]);
                let end_op = scope.remap(&toks[3]);
                out.push(format!("{head} {idx_reg} {start} {end_op}"));
                *idx += 1;
                let mut body_scope = scope.clone();
                body_scope
                    .reg_types
                    .insert(idx_reg, TrackedType::Scalar(ScalarType::Usize));
                lower_stmts(stmts, idx, ctx, &mut body_scope, out, true)?;
                if *idx >= stmts.len() || stmts[*idx].1[0] != "end" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("unclosed `{head}` block"),
                    ));
                }
                out.push("end".to_string());
                *idx += 1;
            }
            "while_lt" => {
                if toks.len() != 3 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        "syntax: `while_lt <lhs> <rhs>`",
                    ));
                }
                let lhs = scope.remap(&toks[1]);
                let rhs = scope.remap(&toks[2]);
                out.push(format!("while_lt {lhs} {rhs}"));
                *idx += 1;
                let mut body_scope = scope.clone();
                lower_stmts(stmts, idx, ctx, &mut body_scope, out, true)?;
                if *idx >= stmts.len() || stmts[*idx].1[0] != "end" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        "unclosed `while_lt` block",
                    ));
                }
                out.push("end".to_string());
                *idx += 1;
            }
            "var" => {
                lower_var_stmt(line_no, toks, ctx, scope, out)?;
                *idx += 1;
            }
            "set" => {
                lower_set_stmt(line_no, toks, ctx, scope, out)?;
                *idx += 1;
            }
            "call" => {
                lower_standalone_call(line_no, toks, ctx, scope, out)?;
                *idx += 1;
            }
            lhs if lhs.starts_with('%') && toks.len() >= 3 && toks[1] == "=" => {
                lower_let_stmt(line_no, toks, ctx, scope, out)?;
                *idx += 1;
            }
            _ => {
                // Record types of non-`=` binding statements (`col_ro`, `col_mut`, `arena_alloc`, `try_ret`, `split_mut`).
                record_misc_binding_types(toks, ctx, scope);
                let mut mapped = Vec::with_capacity(toks.len());
                for (ti, t) in toks.iter().enumerate() {
                    if ti == 0 || t.contains(':') {
                        mapped.push(t.clone());
                    } else {
                        let m = scope.remap(t);
                        if scope.enum_regs.contains_key(t) {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::EnumPayloadMismatch,
                                line_no,
                                format!(
                                    "enum register `{t}` cannot be used directly in `{head}` (use `match` to inspect enum payloads)"
                                ),
                            ));
                        }
                        mapped.push(m);
                    }
                }
                out.push(mapped.join(" "));
                *idx += 1;
            }
        }
    }
    Ok(())
}

fn record_misc_binding_types(toks: &[String], ctx: &mut FnLowerCtx<'_>, scope: &mut ScopeState) {
    let head = toks[0].as_str();
    if matches!(head, "col_ro" | "col_mut" | "arena_alloc" | "try_ret") && toks.len() >= 2 {
        if let Some((reg, ty)) = toks[1].split_once(':') {
            if let Some(id) = parse_numeric_reg(reg) {
                ctx.ever_defined_numeric.insert(id);
            }
            scope
                .reg_types
                .insert(reg.to_string(), classify_type(ty, ctx.enums));
        }
    } else if head == "split_mut" && toks.len() == 6 {
        let src_ty = scope
            .reg_types
            .get(&toks[1])
            .cloned()
            .unwrap_or_else(|| TrackedType::Other("mut".to_string()));
        for r in [&toks[4], &toks[5]] {
            if let Some(id) = parse_numeric_reg(r) {
                ctx.ever_defined_numeric.insert(id);
            }
            scope.reg_types.insert(r.clone(), src_ty.clone());
        }
    }
}

type ParsedEnumMake = (String, u8, Vec<(usize, String)>);

fn parse_enum_make_rhs(
    line_no: usize,
    rhs_toks: &[String],
    ctx: &FnLowerCtx<'_>,
    scope: &ScopeState,
) -> Result<ParsedEnumMake, FrontendError> {
    if rhs_toks.len() < 2 || rhs_toks[0] != "enum_make" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "syntax: `enum_make <Enum>::<Variant> [args...]`",
        ));
    }
    let target = &rhs_toks[1];
    let Some((enum_name, variant_spec)) = target.split_once("::") else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("invalid `enum_make` target `{target}` (expected `<Enum>::<Variant>`)"),
        ));
    };
    let edef = ctx.enums.get(enum_name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::UnknownSymbol,
            line_no,
            format!("unknown enum `{enum_name}` in `enum_make`"),
        )
    })?;

    // Support both `enum_make Token::span %a %b` and `enum_make Token::span(%a, %b)`.
    let (variant_name, raw_args): (&str, Vec<String>) = if let Some(open) = variant_spec.find('(') {
        if !variant_spec.ends_with(')') || rhs_toks.len() != 2 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("malformed `enum_make` invocation `{target}`"),
            ));
        }
        let vn = &variant_spec[..open];
        let inner = variant_spec[open + 1..variant_spec.len() - 1].trim();
        let args = if inner.is_empty() {
            Vec::new()
        } else {
            split_top_level_commas(inner)
                .into_iter()
                .map(|s| s.trim().to_string())
                .collect()
        };
        (vn, args)
    } else {
        (variant_spec, rhs_toks[2..].to_vec())
    };

    let variant = edef.variant(variant_name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::UnknownEnumVariant,
            line_no,
            format!("enum `{enum_name}` has no variant `{variant_name}`"),
        )
    })?;

    if raw_args.len() != variant.fields.len() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumPayloadMismatch,
            line_no,
            format!(
                "variant `{enum_name}::{variant_name}` expects {} payload argument(s), got {}",
                variant.fields.len(),
                raw_args.len()
            ),
        ));
    }

    let mut assigned_slots = Vec::with_capacity(raw_args.len());
    for (arg_idx, (arg_tok, &expected_ty)) in raw_args.iter().zip(variant.fields.iter()).enumerate()
    {
        let mapped_arg = scope.remap(arg_tok);
        if arg_tok.starts_with('%') {
            let actual_ty = scope
                .reg_types
                .get(arg_tok)
                .or_else(|| scope.reg_types.get(&mapped_arg))
                .ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!(
                            "undefined register `{arg_tok}` passed as payload #{arg_idx} to `{enum_name}::{variant_name}`"
                        ),
                    )
                })?;
            match actual_ty {
                TrackedType::Scalar(s) if *s == expected_ty => {}
                TrackedType::Scalar(s) => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!(
                            "payload #{arg_idx} of `{enum_name}::{variant_name}` expects `{}`, got `{arg_tok}` of type `{}`",
                            expected_ty.name(),
                            s.name()
                        ),
                    ));
                }
                TrackedType::Enum(en) => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!(
                            "payload #{arg_idx} of `{enum_name}::{variant_name}` expects scalar `{}`, got enum `{en}`",
                            expected_ty.name()
                        ),
                    ));
                }
                TrackedType::Other(o) => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!(
                            "payload #{arg_idx} of `{enum_name}::{variant_name}` expects scalar `{}`, got `{o}`",
                            expected_ty.name()
                        ),
                    ));
                }
            }
        } else if let Err(msg) = validate_literal_for_scalar(&mapped_arg, expected_ty) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumPayloadMismatch,
                line_no,
                format!("payload #{arg_idx} of `{enum_name}::{variant_name}`: {msg}"),
            ));
        }
        assigned_slots.push((variant.slot_indices[arg_idx], mapped_arg));
    }

    Ok((enum_name.to_string(), variant.tag, assigned_slots))
}

fn lower_var_stmt(
    line_no: usize,
    toks: &[String],
    ctx: &mut FnLowerCtx<'_>,
    scope: &mut ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    if toks.len() < 4 || toks[2] != "=" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "syntax: `var %<id>:<type> = <init>`",
        ));
    }
    let (reg, ty) = toks[1].split_once(':').ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("`var` target `{}` must declare `%<id>:<type>`", toks[1]),
        )
    })?;
    if let Some(id) = parse_numeric_reg(reg) {
        ctx.ever_defined_numeric.insert(id);
    }

    if let Some(edef) = ctx.enums.get(ty) {
        let tag_reg = ctx.alloc_reg();
        let mut slot_regs = Vec::with_capacity(edef.slots.len());
        for _ in &edef.slots {
            slot_regs.push(ctx.alloc_reg());
        }

        if toks[3] == "enum_make" {
            let (made_enum, tag, assigned) = parse_enum_make_rhs(line_no, &toks[3..], ctx, scope)?;
            if made_enum != edef.name {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!("`var {reg}:{ty}` cannot be initialized from enum `{made_enum}`"),
                ));
            }
            out.push(format!("var {tag_reg}:u8 = {tag}"));
            for (s_idx, &s_ty) in edef.slots.iter().enumerate() {
                let init_val = assigned
                    .iter()
                    .find(|(idx, _)| *idx == s_idx)
                    .map_or_else(|| zero_n2_literal(s_ty).to_string(), |(_, v)| v.clone());
                out.push(format!(
                    "var {}:{} = {init_val}",
                    slot_regs[s_idx],
                    s_ty.name()
                ));
            }
        } else if toks.len() == 4 {
            let src = scope.enum_regs.get(&toks[3]).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "`var {reg}:{ty}` initializer `{}` is not of enum type `{ty}`",
                        toks[3]
                    ),
                )
            })?;
            if src.enum_name != edef.name {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "`var {reg}:{ty}` cannot be initialized from enum `{}`",
                        src.enum_name
                    ),
                ));
            }
            out.push(format!("var {tag_reg}:u8 = {}", src.tag_reg));
            for (s_idx, &s_ty) in edef.slots.iter().enumerate() {
                out.push(format!(
                    "var {}:{} = {}",
                    slot_regs[s_idx],
                    s_ty.name(),
                    src.slot_regs[s_idx]
                ));
            }
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("invalid initializer for enum `var {reg}:{ty}`"),
            ));
        }

        scope.enum_regs.insert(
            reg.to_string(),
            EnumBinding {
                enum_name: edef.name.clone(),
                tag_reg,
                slot_regs,
                is_mut: true,
            },
        );
        scope
            .reg_types
            .insert(reg.to_string(), TrackedType::Enum(edef.name.clone()));
        return Ok(());
    }

    if toks[3] == "enum_make" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumPayloadMismatch,
            line_no,
            format!("`enum_make` cannot initialize non-enum type `{ty}`"),
        ));
    }
    scope
        .reg_types
        .insert(reg.to_string(), classify_type(ty, ctx.enums));
    let mapped_init = scope.remap(&toks[3]);
    out.push(format!("var {} = {mapped_init}", toks[1]));
    Ok(())
}

fn lower_set_stmt(
    line_no: usize,
    toks: &[String],
    ctx: &mut FnLowerCtx<'_>,
    scope: &mut ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    if toks.len() < 4 || toks[2] != "=" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "syntax: `set %<id> = <val>`",
        ));
    }
    let dst = &toks[1];
    if let Some(binding) = scope.enum_regs.get(dst).cloned() {
        if !binding.is_mut {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumPayloadMismatch,
                line_no,
                format!("cannot `set` immutable SSA enum register `{dst}` (declare with `var`)"),
            ));
        }
        if toks[3] == "enum_make" {
            let (made_enum, tag, assigned) = parse_enum_make_rhs(line_no, &toks[3..], ctx, scope)?;
            if made_enum != binding.enum_name {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "cannot assign enum `{made_enum}` to `{dst}` of enum type `{}`",
                        binding.enum_name
                    ),
                ));
            }
            out.push(format!("set {} = {tag}", binding.tag_reg));
            for (s_idx, val) in assigned {
                out.push(format!("set {} = {val}", binding.slot_regs[s_idx]));
            }
        } else if toks.len() == 4 {
            let src = scope.enum_regs.get(&toks[3]).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "cannot assign non-enum `{}` to enum variable `{dst}`",
                        toks[3]
                    ),
                )
            })?;
            if src.enum_name != binding.enum_name {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "cannot assign enum `{}` to `{dst}` of enum type `{}`",
                        src.enum_name, binding.enum_name
                    ),
                ));
            }
            out.push(format!("set {} = {}", binding.tag_reg, src.tag_reg));
            for (d_slot, s_slot) in binding.slot_regs.iter().zip(src.slot_regs.iter()) {
                out.push(format!("set {d_slot} = {s_slot}"));
            }
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("invalid `set` RHS for enum `{dst}`"),
            ));
        }
        return Ok(());
    }

    if toks[3] == "enum_make" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumPayloadMismatch,
            line_no,
            format!("cannot `set` non-enum variable `{dst}` with `enum_make`"),
        ));
    }
    let val = scope.remap(&toks[3]);
    out.push(format!("set {dst} = {val}"));
    Ok(())
}

fn lower_let_stmt(
    line_no: usize,
    toks: &[String],
    ctx: &mut FnLowerCtx<'_>,
    scope: &mut ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    let (reg, ty) = toks[0].split_once(':').ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("SSA binding `{}` must declare `%<id>:<type>`", toks[0]),
        )
    })?;
    if let Some(id) = parse_numeric_reg(reg) {
        ctx.ever_defined_numeric.insert(id);
    }

    if let Some(edef) = ctx.enums.get(ty) {
        let op = toks[2].as_str();
        let tag_reg = ctx.alloc_reg();
        let mut slot_regs = Vec::with_capacity(edef.slots.len());
        for _ in &edef.slots {
            slot_regs.push(ctx.alloc_reg());
        }

        match op {
            "enum_make" => {
                let (made_enum, tag, assigned) =
                    parse_enum_make_rhs(line_no, &toks[2..], ctx, scope)?;
                if made_enum != edef.name {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!("binding `{reg}:{ty}` cannot hold `enum_make` of `{made_enum}`"),
                    ));
                }
                out.push(format!("{tag_reg}:u8 = const {tag}"));
                for (s_idx, &s_ty) in edef.slots.iter().enumerate() {
                    let val = assigned
                        .iter()
                        .find(|(idx, _)| *idx == s_idx)
                        .map_or_else(|| zero_n2_literal(s_ty).to_string(), |(_, v)| v.clone());
                    out.push(format!(
                        "{}:{} = const {val}",
                        slot_regs[s_idx],
                        s_ty.name()
                    ));
                }
            }
            "const" if toks.len() == 4 => {
                let src = scope.enum_regs.get(&toks[3]).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!("`const {}` is not an enum of type `{ty}`", toks[3]),
                    )
                })?;
                if src.enum_name != edef.name {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!("expected enum `{ty}`, got `{}`", src.enum_name),
                    ));
                }
                out.push(format!("{tag_reg}:u8 = const {}", src.tag_reg));
                for (s_idx, &s_ty) in edef.slots.iter().enumerate() {
                    out.push(format!(
                        "{}:{} = const {}",
                        slot_regs[s_idx],
                        s_ty.name(),
                        src.slot_regs[s_idx]
                    ));
                }
            }
            "sel" if toks.len() == 6 => {
                let cond = scope.remap(&toks[3]);
                let t_src = scope.enum_regs.get(&toks[4]).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!("`sel` true branch `{}` is not of enum type `{ty}`", toks[4]),
                    )
                })?;
                let f_src = scope.enum_regs.get(&toks[5]).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!(
                            "`sel` false branch `{}` is not of enum type `{ty}`",
                            toks[5]
                        ),
                    )
                })?;
                if t_src.enum_name != edef.name || f_src.enum_name != edef.name {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!("`sel` branches must both have enum type `{ty}`"),
                    ));
                }
                out.push(format!(
                    "{tag_reg}:u8 = sel {cond} {} {}",
                    t_src.tag_reg, f_src.tag_reg
                ));
                for (s_idx, &s_ty) in edef.slots.iter().enumerate() {
                    out.push(format!(
                        "{}:{} = sel {cond} {} {}",
                        slot_regs[s_idx],
                        s_ty.name(),
                        t_src.slot_regs[s_idx],
                        f_src.slot_regs[s_idx]
                    ));
                }
            }
            other => {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "unsupported operation `{other}` for enum type `{ty}` (expected `enum_make`, `const`, or `sel`)"
                    ),
                ));
            }
        }

        scope.enum_regs.insert(
            reg.to_string(),
            EnumBinding {
                enum_name: edef.name.clone(),
                tag_reg,
                slot_regs,
                is_mut: false,
            },
        );
        scope
            .reg_types
            .insert(reg.to_string(), TrackedType::Enum(edef.name.clone()));
        return Ok(());
    }

    if toks[2] == "enum_make" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumPayloadMismatch,
            line_no,
            format!("`enum_make` cannot be bound to non-enum type `{ty}`"),
        ));
    }

    // Track loop index register for `reduce_*`.
    if matches!(
        toks[2].as_str(),
        "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
    ) && toks.len() == 6
    {
        if let Some(id) = parse_numeric_reg(&toks[5]) {
            ctx.ever_defined_numeric.insert(id);
        }
        scope
            .reg_types
            .insert(toks[5].clone(), TrackedType::Scalar(ScalarType::Usize));
    }

    scope
        .reg_types
        .insert(reg.to_string(), classify_type(ty, ctx.enums));

    // Handle `call` with enum argument expansion!
    if toks[2] == "call" && toks.len() >= 4 {
        let callee = &toks[3];
        let expanded = expand_call_args(line_no, callee, &toks[4..], ctx, scope)?;
        let arg_str = expanded.join(" ");
        let sp = if arg_str.is_empty() { "" } else { " " };
        out.push(format!("{} = call {callee}{sp}{arg_str}", toks[0]));
        return Ok(());
    }

    let mut mapped = Vec::with_capacity(toks.len());
    mapped.push(toks[0].clone());
    mapped.push("=".to_string());
    mapped.push(toks[2].clone());
    for t in &toks[3..] {
        if scope.enum_regs.contains_key(t) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumPayloadMismatch,
                line_no,
                format!(
                    "enum register `{t}` cannot be used directly in `{}`",
                    toks[2]
                ),
            ));
        }
        mapped.push(scope.remap(t));
    }
    out.push(mapped.join(" "));
    Ok(())
}

fn lower_standalone_call(
    line_no: usize,
    toks: &[String],
    ctx: &FnLowerCtx<'_>,
    scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    if toks.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "`call` requires callee name",
        ));
    }
    let callee = &toks[1];
    let expanded = expand_call_args(line_no, callee, &toks[2..], ctx, scope)?;
    let arg_str = expanded.join(" ");
    let sp = if arg_str.is_empty() { "" } else { " " };
    out.push(format!("call {callee}{sp}{arg_str}"));
    Ok(())
}

fn expand_call_args(
    line_no: usize,
    callee: &str,
    args: &[String],
    ctx: &FnLowerCtx<'_>,
    scope: &ScopeState,
) -> Result<Vec<String>, FrontendError> {
    let param_tys = ctx.fn_param_types.get(callee);
    let mut expanded = Vec::with_capacity(args.len());
    for (i, arg) in args.iter().enumerate() {
        let expected_enum = param_tys
            .and_then(|pt| pt.get(i))
            .filter(|t| ctx.enums.contains_key(t.as_str()));
        if let Some(exp_enum) = expected_enum {
            let binding = scope.enum_regs.get(arg).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!("argument #{i} to `{callee}` expects enum `{exp_enum}`, got `{arg}`"),
                )
            })?;
            if binding.enum_name != *exp_enum {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "argument #{i} to `{callee}` expects enum `{exp_enum}`, got `{}`",
                        binding.enum_name
                    ),
                ));
            }
            expanded.push(binding.tag_reg.clone());
            expanded.extend(binding.slot_regs.iter().cloned());
        } else {
            if scope.enum_regs.contains_key(arg) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumPayloadMismatch,
                    line_no,
                    format!(
                        "argument #{i} (`{arg}`) is an enum, but parameter #{i} of `{callee}` is not an enum"
                    ),
                ));
            }
            expanded.push(scope.remap(arg));
        }
    }
    Ok(expanded)
}

#[derive(Debug, Clone)]
struct MatchArm {
    variant_name: String,
    tag: u8,
    binders: Vec<(String, ScalarType, usize)>, // (raw_binder_tok, field_ty, slot_idx)
    body: Vec<(usize, Vec<String>)>,
}

fn lower_match(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    ctx: &mut FnLowerCtx<'_>,
    scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    let (match_line, ref toks) = stmts[*idx];
    if toks.len() != 3 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            match_line,
            "syntax: `match %<val> <EnumName>`",
        ));
    }
    let scrutinee = &toks[1];
    let enum_name = &toks[2];

    let edef = ctx.enums.get(enum_name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::UnknownSymbol,
            match_line,
            format!("unknown enum `{enum_name}` in `match`"),
        )
    })?;
    let binding = scope.enum_regs.get(scrutinee).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::EnumPayloadMismatch,
            match_line,
            format!("`match` scrutinee `{scrutinee}` is not of enum type `{enum_name}`"),
        )
    })?;
    if binding.enum_name != *enum_name {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumPayloadMismatch,
            match_line,
            format!(
                "`match` scrutinee `{scrutinee}` has enum type `{}`, expected `{enum_name}`",
                binding.enum_name
            ),
        ));
    }

    *idx += 1;
    let mut arms: Vec<MatchArm> = Vec::new();
    let mut covered: HashSet<String> = HashSet::new();

    while *idx < stmts.len() {
        let (al, ref at) = stmts[*idx];
        if at[0] == "end" {
            *idx += 1;
            break;
        }
        if at[0] != "case" {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                al,
                format!(
                    "expected `case <variant>[(%binders...)]` or `end` in `match`, found `{}`",
                    at[0]
                ),
            ));
        }
        let (vname, raw_binders) = parse_case_header(al, at)?;
        let variant = edef.variant(&vname).ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::UnknownEnumVariant,
                al,
                format!("unknown variant `{vname}` in `match` on enum `{enum_name}`"),
            )
        })?;
        if !covered.insert(vname.clone()) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::DuplicateMatchArm,
                al,
                format!("duplicate `case {vname}` arm in `match` on enum `{enum_name}`"),
            ));
        }
        if raw_binders.len() != variant.fields.len() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumPayloadMismatch,
                al,
                format!(
                    "`case {vname}` binds {} payload field(s), but `{enum_name}::{vname}` has {}",
                    raw_binders.len(),
                    variant.fields.len()
                ),
            ));
        }

        let mut binders = Vec::with_capacity(raw_binders.len());
        let mut seen_binder = HashSet::new();
        for (bi, (b_reg, opt_ty)) in raw_binders.into_iter().enumerate() {
            let expected_ty = variant.fields[bi];
            if let Some(ty_str) = opt_ty {
                if ScalarType::parse(&ty_str) != Some(expected_ty) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        al,
                        format!(
                            "`case {vname}` binder `{b_reg}` annotated as `{ty_str}`, expected `{}`",
                            expected_ty.name()
                        ),
                    ));
                }
            }
            if !seen_binder.insert(b_reg.clone()) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::DuplicateSymbol,
                    al,
                    format!("duplicate binder `{b_reg}` in `case {vname}`"),
                ));
            }
            binders.push((b_reg, expected_ty, variant.slot_indices[bi]));
        }

        // Collect arm body up to next top-level `case` or `end`.
        *idx += 1;
        let mut depth = 0usize;
        let mut arm_body = Vec::new();
        while *idx < stmts.len() {
            let (bl, ref bt) = stmts[*idx];
            if depth == 0 && (bt[0] == "case" || bt[0] == "end") {
                break;
            }
            if matches!(
                bt[0].as_str(),
                "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
            ) {
                depth += 1;
            } else if bt[0] == "end" {
                depth -= 1;
            }
            arm_body.push((bl, bt.clone()));
            *idx += 1;
        }
        arms.push(MatchArm {
            variant_name: vname,
            tag: variant.tag,
            binders,
            body: arm_body,
        });
    }

    // Check exhaustiveness: EVERY declared variant of `enum_name` must be handled.
    let missing: Vec<&str> = edef
        .variants
        .iter()
        .filter(|v| !covered.contains(&v.name))
        .map(|v| v.name.as_str())
        .collect();
    if !missing.is_empty() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::NonExhaustiveMatch,
            match_line,
            format!(
                "non-exhaustive `match` on enum `{enum_name}`: missing variant(s): {}",
                missing.join(", ")
            ),
        ));
    }

    emit_match_chain(&arms, 0, binding, ctx, scope, out)
}

type ParsedCaseHeader = (String, Vec<(String, Option<String>)>);

fn parse_case_header(line_no: usize, toks: &[String]) -> Result<ParsedCaseHeader, FrontendError> {
    if toks.len() < 2 || toks[0] != "case" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "syntax: `case <variant>` or `case <variant>(%b1, %b2)`",
        ));
    }
    let pat = &toks[1];
    let (vname, inner_opt) = if let Some(open) = pat.find('(') {
        if !pat.ends_with(')') || toks.len() != 2 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("malformed `case` pattern `{pat}`"),
            ));
        }
        (&pat[..open], Some(&pat[open + 1..pat.len() - 1]))
    } else if toks.len() == 2 {
        (pat.as_str(), None)
    } else if toks.len() == 3 && toks[2].starts_with('(') && toks[2].ends_with(')') {
        (pat.as_str(), Some(&toks[2][1..toks[2].len() - 1]))
    } else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "syntax: `case <variant>` or `case <variant>(%b1, %b2)`",
        ));
    };

    if !is_valid_ident(vname) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::UnknownEnumVariant,
            line_no,
            format!("invalid variant name `{vname}` in `case`"),
        ));
    }

    let mut binders = Vec::new();
    if let Some(inner) = inner_opt {
        let trimmed = inner.trim();
        if !trimmed.is_empty() {
            // Support both comma-separated `(%s, %e)` and space-separated `(%s %e)`.
            let chunks: Vec<String> = if trimmed.contains(',') {
                split_top_level_commas(trimmed)
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .collect()
            } else {
                tokenize_frontend_line(trimmed)
                    .into_iter()
                    .map(str::to_string)
                    .collect()
            };
            for chunk in chunks {
                let (reg_part, opt_ty) = match chunk.split_once(':') {
                    Some((r, t)) => (r.trim(), Some(t.trim().to_string())),
                    None => (chunk.as_str(), None),
                };
                if !is_valid_reg_token(reg_part) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("invalid binder register `{reg_part}` in `case {vname}`"),
                    ));
                }
                binders.push((reg_part.to_string(), opt_ty));
            }
        }
    }

    Ok((vname.to_string(), binders))
}

fn emit_match_chain(
    arms: &[MatchArm],
    arm_idx: usize,
    binding: &EnumBinding,
    ctx: &mut FnLowerCtx<'_>,
    parent_scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    let arm = &arms[arm_idx];
    let is_last = arm_idx + 1 == arms.len();

    let emit_arm_body =
        |ctx: &mut FnLowerCtx<'_>, out: &mut Vec<String>| -> Result<(), FrontendError> {
            let mut arm_scope = parent_scope.clone();
            for (raw_binder, field_ty, slot_idx) in &arm.binders {
                let target_reg = match parse_numeric_reg(raw_binder) {
                    Some(id) if !ctx.ever_defined_numeric.contains(&id) => {
                        ctx.ever_defined_numeric.insert(id);
                        raw_binder.clone()
                    }
                    _ => {
                        let fresh = ctx.alloc_reg();
                        arm_scope.remaps.insert(raw_binder.clone(), fresh.clone());
                        fresh
                    }
                };
                out.push(format!(
                    "{target_reg}:{} = const {}",
                    field_ty.name(),
                    binding.slot_regs[*slot_idx]
                ));
                arm_scope
                    .reg_types
                    .insert(raw_binder.clone(), TrackedType::Scalar(*field_ty));
                arm_scope
                    .reg_types
                    .insert(target_reg, TrackedType::Scalar(*field_ty));
            }
            let mut body_idx = 0usize;
            let _ = &arm.variant_name;
            lower_stmts(&arm.body, &mut body_idx, ctx, &mut arm_scope, out, false)
        };

    if is_last {
        emit_arm_body(ctx, out)?;
    } else {
        let cmp_reg = ctx.alloc_reg();
        out.push(format!(
            "{cmp_reg}:bool = eq {} {}",
            binding.tag_reg, arm.tag
        ));
        out.push(format!("if_cond {cmp_reg}"));
        emit_arm_body(ctx, out)?;
        out.push("else_br".to_string());
        emit_match_chain(arms, arm_idx + 1, binding, ctx, parent_scope, out)?;
        out.push("end".to_string());
    }
    Ok(())
}
