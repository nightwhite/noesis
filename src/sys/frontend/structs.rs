//! Nested Value `struct` & Fixed-Size Array `[T; N]` Lowering for the Noesis `!N2` Frontend.
//!
//! Zero heap allocation, zero `unsafe`, zero runtime bounds-check overhead:
//! - Supports arbitrary nesting of scalars, other `struct`s, fixed arrays `[T; N]`, and `enum`s
//!   (plus `struct` / `[T; N]` payloads inside `enum` variants), rejecting cyclic/recursive
//!   definitions at compile time.
//! - Lowers `struct_make`, `arr_make`, `zero_val`, nested dot-path `field_get` / `field_set`
//!   (`min.x`, `a.b.c`), and static/dynamic `arr_get` / `arr_set` (with compile-time OOB
//!   rejection for constant indices and branchless `sel` chains for dynamic `usize` indices).
//! - Flattens by-value `struct` / `[T; N]` parameters on canonical functions to zero-cost
//!   scalar/enum SSA registers, and cleanly inlines internal helper functions that return
//!   value `struct`s or `[T; N]` arrays into local SSA registers / `var` slots.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::sys::ast::{is_valid_ident, ScalarType};
use crate::sys::frontend::{
    canonicalize_type_str, lex_frontend_lines, parse_fn_header, split_array_type,
    split_top_level_commas, tokenize_frontend_line, validate_literal_for_scalar, zero_n2_literal,
    FrontendError, FrontendErrorKind, ParsedFnHeader,
};

const MAX_FLATTENED_SLOTS: usize = 2048;
const MAX_INLINE_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
enum LeafType {
    Scalar(ScalarType),
    Enum(String),
}

impl LeafType {
    fn type_name(&self) -> &str {
        match self {
            Self::Scalar(s) => s.name(),
            Self::Enum(e) => e.as_str(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ValueType {
    Scalar(ScalarType),
    Enum(String),
    Struct(String),
    Array(Box<ValueType>, usize),
}

impl ValueType {
    fn is_composite(&self) -> bool {
        matches!(self, Self::Struct(_) | Self::Array(_, _))
    }

    fn display_name(&self) -> String {
        match self {
            Self::Scalar(s) => s.name().to_string(),
            Self::Enum(e) => e.clone(),
            Self::Struct(s) => s.clone(),
            Self::Array(elem, n) => format!("[{}; {n}]", elem.display_name()),
        }
    }
}

#[derive(Debug, Clone)]
struct RawStructDef {
    name: String,
    line: usize,
    raw_fields: Vec<(usize, String, String)>,
}

#[derive(Debug, Clone)]
struct StructDef {
    fields: Vec<(String, ValueType)>,
}

#[derive(Debug, Clone)]
struct EnumVariantInfo {
    name: String,
    orig_fields: Vec<ValueType>,
    /// Flattened scalar field types emitted into the lowered `enum` declaration.
    lowered_scalars: Vec<ScalarType>,
}

#[derive(Debug, Clone)]
struct EnumDefMeta {
    name: String,
    variants: Vec<EnumVariantInfo>,
}

impl EnumDefMeta {
    fn variant(&self, name: &str) -> Option<&EnumVariantInfo> {
        self.variants.iter().find(|v| v.name == name)
    }
}

#[derive(Debug, Clone)]
struct RawFn {
    header: ParsedFnHeader,
    line: usize,
    body: Vec<(usize, Vec<String>)>,
}

#[derive(Debug, Clone)]
struct CompositeBinding {
    ty: ValueType,
    leaf_regs: Vec<String>,
    leaf_types: Vec<LeafType>,
    is_mut: bool,
}

#[derive(Debug, Clone, Default)]
struct ScopeState {
    scalar_types: HashMap<String, String>,
    composites: HashMap<String, CompositeBinding>,
    remaps: HashMap<String, String>,
    /// Compile-time constant integer values bound to immutable `usize`/int SSA registers.
    const_ints: HashMap<String, i128>,
}

impl ScopeState {
    fn remap(&self, tok: &str) -> String {
        self.remaps
            .get(tok)
            .cloned()
            .unwrap_or_else(|| tok.to_string())
    }
}

#[derive(Debug, Clone)]
struct InlineRetTarget {
    ret_ty: ValueType,
    ret_slots: Vec<String>,
    done_flag: Option<String>,
}

struct LowerCtx<'a> {
    structs: &'a BTreeMap<String, StructDef>,
    enums: &'a BTreeMap<String, EnumDefMeta>,
    fn_param_types: &'a HashMap<String, Vec<String>>,
    composite_ret_fns: &'a HashMap<String, (RawFn, ValueType)>,
    fresh_counter: usize,
    inlining_stack: Vec<String>,
}

impl<'a> LowerCtx<'a> {
    fn alloc_reg(&mut self, prefix: &str) -> String {
        let id = self.fresh_counter;
        self.fresh_counter += 1;
        format!("%__{prefix}_{id}")
    }

    fn flatten_leaves(
        &self,
        vt: &ValueType,
        line_no: usize,
    ) -> Result<Vec<LeafType>, FrontendError> {
        let mut out = Vec::new();
        self.flatten_leaves_rec(vt, line_no, &mut out)?;
        Ok(out)
    }

    fn flatten_leaves_rec(
        &self,
        vt: &ValueType,
        line_no: usize,
        out: &mut Vec<LeafType>,
    ) -> Result<(), FrontendError> {
        if out.len() > MAX_FLATTENED_SLOTS {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!(
                    "composite value exceeds maximum flattened slot limit ({MAX_FLATTENED_SLOTS})"
                ),
            ));
        }
        match vt {
            ValueType::Scalar(s) => out.push(LeafType::Scalar(*s)),
            ValueType::Enum(e) => out.push(LeafType::Enum(e.clone())),
            ValueType::Struct(sname) => {
                let sdef = &self.structs[sname];
                for (_, fty) in &sdef.fields {
                    self.flatten_leaves_rec(fty, line_no, out)?;
                }
            }
            ValueType::Array(elem, n) => {
                let mut one = Vec::new();
                self.flatten_leaves_rec(elem, line_no, &mut one)?;
                if out.len().saturating_add(one.len().saturating_mul(*n)) > MAX_FLATTENED_SLOTS {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ArrayBoundsError,
                        line_no,
                        format!(
                            "fixed array `{}` exceeds maximum flattened slot limit ({MAX_FLATTENED_SLOTS})",
                            vt.display_name()
                        ),
                    ));
                }
                for _ in 0..*n {
                    out.extend(one.iter().cloned());
                }
            }
        }
        Ok(())
    }

    fn resolve_field_path(
        &self,
        root_ty: &ValueType,
        path: &str,
        line_no: usize,
    ) -> Result<(ValueType, usize, usize), FrontendError> {
        let mut cur_ty = root_ty.clone();
        let mut offset = 0usize;
        for seg in path.split('.') {
            if seg.is_empty() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!("malformed field path `{path}`"),
                ));
            }
            match &cur_ty {
                ValueType::Struct(sname) => {
                    let sdef = &self.structs[sname];
                    let mut found = None;
                    for (fname, fty) in &sdef.fields {
                        if fname == seg {
                            found = Some(fty.clone());
                            break;
                        }
                        offset += self.flatten_leaves(fty, line_no)?.len();
                    }
                    let Some(next_ty) = found else {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line_no,
                            format!("struct `{sname}` has no field `{seg}` (in path `{path}`)"),
                        ));
                    };
                    cur_ty = next_ty;
                }
                ValueType::Array(elem_ty, len) => {
                    let idx = seg.parse::<usize>().map_err(|_| {
                        FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line_no,
                            format!(
                                "cannot access field `{seg}` on fixed array `{}`",
                                cur_ty.display_name()
                            ),
                        )
                    })?;
                    if idx >= *len {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ArrayBoundsError,
                            line_no,
                            format!(
                                "compile-time out-of-bounds index `{idx}` on `{}` (in path `{path}`)",
                                cur_ty.display_name()
                            ),
                        ));
                    }
                    let elem_len = self.flatten_leaves(elem_ty, line_no)?.len();
                    offset += idx * elem_len;
                    cur_ty = (**elem_ty).clone();
                }
                other => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::StructFieldError,
                        line_no,
                        format!(
                            "cannot access field `{seg}` on non-struct type `{}` (in path `{path}`)",
                            other.display_name()
                        ),
                    ));
                }
            }
        }
        let count = self.flatten_leaves(&cur_ty, line_no)?.len();
        Ok((cur_ty, offset, count))
    }

    fn emit_zero_leaf_expr(
        &mut self,
        leaf: &LeafType,
        out: &mut Vec<String>,
    ) -> Result<String, FrontendError> {
        match leaf {
            LeafType::Scalar(s) => Ok(zero_n2_literal(*s).to_string()),
            LeafType::Enum(ename) => {
                let edef = &self.enums[ename];
                let first = &edef.variants[0];
                let zreg = self.alloc_reg("ez");
                let mut args = Vec::with_capacity(first.lowered_scalars.len());
                for &s in &first.lowered_scalars {
                    args.push(zero_n2_literal(s));
                }
                let sp = if args.is_empty() { "" } else { " " };
                out.push(format!(
                    "{zreg}:{ename} = enum_make {ename}::{}{sp}{}",
                    first.name,
                    args.join(" ")
                ));
                Ok(zreg)
            }
        }
    }
}

/// Lowers all `struct` declarations and `[T; N]` fixed arrays in `src` into scalar/enum `!N2`
/// ready for `enums::lower_enums`.
pub fn lower_structs_and_arrays(src: &str) -> Result<String, FrontendError> {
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
    type RawEnumDecl = (usize, String, Vec<(usize, String, Vec<String>)>);
    let mut raw_enums: Vec<RawEnumDecl> = Vec::new();
    let mut raw_structs: BTreeMap<String, RawStructDef> = BTreeMap::new();
    let mut raw_fns: Vec<RawFn> = Vec::new();

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        let head = toks[0];
        if head.starts_with('~') {
            cells.push(toks.join(" "));
            pos += 1;
        } else if head == "schema" {
            let mut slines = vec![toks.join(" ")];
            pos += 1;
            if !(toks.len() > 2 && toks.last() == Some(&"end")) {
                while pos < lines.len() {
                    let (_, ref st) = lines[pos];
                    pos += 1;
                    if st[0] == "end" {
                        slines.push("end".to_string());
                        break;
                    }
                    slines.push(format!("  {}", st.join(" ")));
                }
            }
            schemas.push(slines);
        } else if head == "enum" {
            let e = parse_raw_enum(&lines, &mut pos)?;
            raw_enums.push(e);
        } else if head == "struct" {
            let s = parse_raw_struct(&lines, &mut pos)?;
            if raw_structs.contains_key(&s.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::DuplicateSymbol,
                    s.line,
                    format!("duplicate struct definition `{}`", s.name),
                ));
            }
            raw_structs.insert(s.name.clone(), s);
        } else if head == "fn" {
            raw_fns.push(parse_raw_fn(&lines, &mut pos)?);
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{head}`"),
            ));
        }
    }

    // Build set of declared enum names first so struct fields can reference enums.
    let mut enum_names: HashSet<String> = HashSet::new();
    for (eline, ename, _) in &raw_enums {
        if raw_structs.contains_key(ename) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::DuplicateSymbol,
                *eline,
                format!("enum `{ename}` collides with a struct of the same name"),
            ));
        }
        enum_names.insert(ename.clone());
    }

    // Parse & validate all struct field types.
    let mut structs: BTreeMap<String, StructDef> = BTreeMap::new();
    for (sname, raw) in &raw_structs {
        if raw.raw_fields.is_empty() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructDefinitionError,
                raw.line,
                format!("struct `{sname}` must declare at least one field"),
            ));
        }
        let mut seen_fields = HashSet::new();
        let mut fields = Vec::with_capacity(raw.raw_fields.len());
        for (fl, fname, fty_s) in &raw.raw_fields {
            if !is_valid_ident(fname) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    *fl,
                    format!("invalid field identifier `{fname}` in struct `{sname}`"),
                ));
            }
            if !seen_fields.insert(fname.clone()) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    *fl,
                    format!("duplicate field `{fname}` in struct `{sname}`"),
                ));
            }
            let vt = parse_value_type(fty_s, *fl, &raw_structs, &enum_names)?.ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    *fl,
                    format!(
                        "unsupported field type `{fty_s}` on `{sname}.{fname}` (expected scalar, struct, `[T; N]`, or enum)"
                    ),
                )
            })?;
            fields.push((fname.clone(), vt));
        }
        structs.insert(sname.clone(), StructDef { fields });
    }

    // Detect cyclic/recursive struct definitions before flattening.
    detect_struct_cycles(&structs, &raw_structs)?;

    // Build flattened enum metadata (flattening any struct / `[T; N]` variant payloads to scalars).
    let mut enums: BTreeMap<String, EnumDefMeta> = BTreeMap::new();
    for (eline, ename, raw_variants) in &raw_enums {
        let mut variants = Vec::with_capacity(raw_variants.len());
        for (vl, vname, raw_field_tys) in raw_variants {
            let mut orig_fields = Vec::with_capacity(raw_field_tys.len());
            let mut lowered_scalars = Vec::new();
            for fty_s in raw_field_tys {
                let vt =
                    parse_value_type(fty_s, *vl, &raw_structs, &enum_names)?.ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::EnumDefinitionError,
                            *vl,
                            format!(
                                "unsupported payload type `{fty_s}` in variant `{ename}::{vname}`"
                            ),
                        )
                    })?;
                let mut flat_leaves = Vec::new();
                flatten_leaves_static(&vt, *vl, &structs, &mut flat_leaves)?;
                for leaf in flat_leaves {
                    match leaf {
                        LeafType::Scalar(s) => lowered_scalars.push(s),
                        LeafType::Enum(nested_e) => {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::EnumDefinitionError,
                                *vl,
                                format!(
                                    "variant `{ename}::{vname}` cannot embed nested enum `{nested_e}` inside payload `{fty_s}`"
                                ),
                            ));
                        }
                    }
                }
                orig_fields.push(vt);
            }
            variants.push(EnumVariantInfo {
                name: vname.clone(),
                orig_fields,
                lowered_scalars,
            });
        }
        if variants.is_empty() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::EnumDefinitionError,
                *eline,
                format!("enum `{ename}` must declare at least one variant"),
            ));
        }
        enums.insert(
            ename.clone(),
            EnumDefMeta {
                name: ename.clone(),
                variants,
            },
        );
    }

    // Partition functions into canonical-returning functions (emitted) vs composite-returning
    // internal helpers (inlined at call sites).
    let mut fn_param_types: HashMap<String, Vec<String>> = HashMap::new();
    let mut composite_ret_fns: HashMap<String, (RawFn, ValueType)> = HashMap::new();
    let mut emit_fns: Vec<RawFn> = Vec::new();

    for f in raw_fns {
        fn_param_types.insert(
            f.header.name_spec.clone(),
            f.header
                .params
                .iter()
                .map(|(_, t)| canonicalize_type_str(t))
                .collect(),
        );
        let ret_vt = parse_value_type(&f.header.ret_type, f.line, &raw_structs, &enum_names)?;
        if let Some(vt) = ret_vt.filter(ValueType::is_composite) {
            composite_ret_fns.insert(f.header.name_spec.clone(), (f, vt));
        } else {
            emit_fns.push(f);
        }
    }

    if emit_fns.is_empty() && !composite_ret_fns.is_empty() {
        return Err(FrontendError::new(
            FrontendErrorKind::StructDefinitionError,
            "module defines only struct/`[T; N]`-returning helper functions; add at least one C-ABI entry function returning a scalar, `res<T, E>`, or `void`",
        ));
    }

    let mut ctx = LowerCtx {
        structs: &structs,
        enums: &enums,
        fn_param_types: &fn_param_types,
        composite_ret_fns: &composite_ret_fns,
        fresh_counter: 0,
        inlining_stack: Vec::new(),
    };

    let mut emitted_fn_strs = Vec::with_capacity(emit_fns.len());
    for f in &emit_fns {
        emitted_fn_strs.push(lower_top_fn(f, &mut ctx)?);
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
    for edef in enums.values() {
        out.push_str(&format!("enum {}\n", edef.name));
        for v in &edef.variants {
            if v.lowered_scalars.is_empty() {
                out.push_str(&format!("  {}\n", v.name));
            } else {
                let fields: Vec<&str> = v.lowered_scalars.iter().map(|s| s.name()).collect();
                out.push_str(&format!("  {}({})\n", v.name, fields.join(", ")));
            }
        }
        out.push_str("end\n\n");
    }
    for f in emitted_fn_strs {
        out.push_str(&f);
        out.push('\n');
    }
    Ok(out)
}

fn parse_value_type(
    raw: &str,
    line_no: usize,
    raw_structs: &BTreeMap<String, RawStructDef>,
    enum_names: &HashSet<String>,
) -> Result<Option<ValueType>, FrontendError> {
    let t = raw.trim();
    if let Some(s) = ScalarType::parse(t) {
        return Ok(Some(ValueType::Scalar(s)));
    }
    if t.starts_with('[') && t.ends_with(']') {
        let Some((elem_s, len_s)) = split_array_type(t) else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!("malformed fixed array type `{t}` (expected `[<ElemType>; <N>]`)"),
            ));
        };
        let len = len_s.parse::<usize>().map_err(|_| {
            FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!(
                    "invalid fixed array length `{len_s}` in `{t}` (expected positive integer)"
                ),
            )
        })?;
        if len == 0 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!("fixed array `{t}` must have length >= 1"),
            ));
        }
        let elem_vt =
            parse_value_type(elem_s, line_no, raw_structs, enum_names)?.ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    line_no,
                    format!("unsupported fixed array element type `{elem_s}` in `{t}`"),
                )
            })?;
        return Ok(Some(ValueType::Array(Box::new(elem_vt), len)));
    }
    if raw_structs.contains_key(t) {
        return Ok(Some(ValueType::Struct(t.to_string())));
    }
    if enum_names.contains(t) {
        return Ok(Some(ValueType::Enum(t.to_string())));
    }
    Ok(None)
}

fn parse_value_type_ctx(
    raw: &str,
    line_no: usize,
    ctx: &LowerCtx<'_>,
) -> Result<Option<ValueType>, FrontendError> {
    let t = raw.trim();
    if let Some(s) = ScalarType::parse(t) {
        return Ok(Some(ValueType::Scalar(s)));
    }
    if t.starts_with('[') && t.ends_with(']') {
        let Some((elem_s, len_s)) = split_array_type(t) else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!("malformed fixed array type `{t}` (expected `[<ElemType>; <N>]`)"),
            ));
        };
        let len = len_s.parse::<usize>().map_err(|_| {
            FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!("invalid fixed array length `{len_s}` in `{t}`"),
            )
        })?;
        if len == 0 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!("fixed array `{t}` must have length >= 1"),
            ));
        }
        let elem_vt = parse_value_type_ctx(elem_s, line_no, ctx)?.ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::StructDefinitionError,
                line_no,
                format!("unsupported fixed array element type `{elem_s}` in `{t}`"),
            )
        })?;
        return Ok(Some(ValueType::Array(Box::new(elem_vt), len)));
    }
    if ctx.structs.contains_key(t) {
        return Ok(Some(ValueType::Struct(t.to_string())));
    }
    if ctx.enums.contains_key(t) {
        return Ok(Some(ValueType::Enum(t.to_string())));
    }
    Ok(None)
}

fn detect_struct_cycles(
    structs: &BTreeMap<String, StructDef>,
    raw_structs: &BTreeMap<String, RawStructDef>,
) -> Result<(), FrontendError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Color {
        White,
        Gray,
        Black,
    }
    let mut color: HashMap<&str, Color> =
        structs.keys().map(|k| (k.as_str(), Color::White)).collect();
    let mut stack: Vec<&str> = Vec::new();

    fn visit<'a>(
        name: &'a str,
        structs: &'a BTreeMap<String, StructDef>,
        raw_structs: &BTreeMap<String, RawStructDef>,
        color: &mut HashMap<&'a str, Color>,
        stack: &mut Vec<&'a str>,
    ) -> Result<(), FrontendError> {
        color.insert(name, Color::Gray);
        stack.push(name);
        let sdef = &structs[name];
        for (_, fty) in &sdef.fields {
            visit_type(fty, structs, raw_structs, color, stack)?;
        }
        stack.pop();
        color.insert(name, Color::Black);
        Ok(())
    }

    fn visit_type<'a>(
        vt: &'a ValueType,
        structs: &'a BTreeMap<String, StructDef>,
        raw_structs: &BTreeMap<String, RawStructDef>,
        color: &mut HashMap<&'a str, Color>,
        stack: &mut Vec<&'a str>,
    ) -> Result<(), FrontendError> {
        match vt {
            ValueType::Struct(target) => match color.get(target.as_str()).copied() {
                Some(Color::Gray) => {
                    let start = stack.iter().position(|&s| s == target).unwrap_or(0);
                    let mut chain: Vec<&str> = stack[start..].to_vec();
                    chain.push(target.as_str());
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::StructDefinitionError,
                        raw_structs[target].line,
                        format!(
                            "recursive/cyclic value struct definition detected: {}",
                            chain.join(" -> ")
                        ),
                    ));
                }
                Some(Color::White) => visit(target.as_str(), structs, raw_structs, color, stack)?,
                _ => {}
            },
            ValueType::Array(elem, _) => visit_type(elem, structs, raw_structs, color, stack)?,
            ValueType::Scalar(_) | ValueType::Enum(_) => {}
        }
        Ok(())
    }

    for name in structs.keys() {
        if color[name.as_str()] == Color::White {
            visit(name.as_str(), structs, raw_structs, &mut color, &mut stack)?;
        }
    }
    Ok(())
}

fn flatten_leaves_static(
    vt: &ValueType,
    line_no: usize,
    structs: &BTreeMap<String, StructDef>,
    out: &mut Vec<LeafType>,
) -> Result<(), FrontendError> {
    if out.len() > MAX_FLATTENED_SLOTS {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!("composite value exceeds maximum flattened slot limit ({MAX_FLATTENED_SLOTS})"),
        ));
    }
    match vt {
        ValueType::Scalar(s) => out.push(LeafType::Scalar(*s)),
        ValueType::Enum(e) => out.push(LeafType::Enum(e.clone())),
        ValueType::Struct(sname) => {
            for (_, fty) in &structs[sname].fields {
                flatten_leaves_static(fty, line_no, structs, out)?;
            }
        }
        ValueType::Array(elem, n) => {
            let mut one = Vec::new();
            flatten_leaves_static(elem, line_no, structs, &mut one)?;
            if out.len().saturating_add(one.len().saturating_mul(*n)) > MAX_FLATTENED_SLOTS {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    format!(
                        "fixed array `{}` exceeds maximum flattened slot limit ({MAX_FLATTENED_SLOTS})",
                        vt.display_name()
                    ),
                ));
            }
            for _ in 0..*n {
                out.extend(one.iter().cloned());
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Parsing Top-Level Structs, Enums, Functions
// ---------------------------------------------------------------------------

fn parse_raw_struct(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<RawStructDef, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructDefinitionError,
            line_no,
            "expected `struct <Name>`",
        ));
    }
    let name = toks[1].to_string();
    if !is_valid_ident(&name)
        || ScalarType::parse(&name).is_some()
        || matches!(
            name.as_str(),
            "void" | "arena" | "str" | "fn" | "schema" | "enum" | "struct" | "end" | "match"
        )
    {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructDefinitionError,
            line_no,
            format!("invalid struct identifier `{name}`"),
        ));
    }

    let mut raw_fields = Vec::new();
    if toks.len() > 2 && toks.last() == Some(&"end") {
        for &ft in &toks[2..toks.len() - 1] {
            let (fnm, fty) = ft.split_once(':').ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    line_no,
                    format!("struct `{name}` field `{ft}` must have form `<field>:<type>`"),
                )
            })?;
            raw_fields.push((line_no, fnm.to_string(), canonicalize_type_str(fty)));
        }
        *pos += 1;
        return Ok(RawStructDef {
            name,
            line: line_no,
            raw_fields,
        });
    }
    if toks.len() != 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructDefinitionError,
            line_no,
            format!("invalid header for struct `{name}`"),
        ));
    }
    *pos += 1;
    while *pos < lines.len() {
        let (fl, ref ft) = lines[*pos];
        *pos += 1;
        if ft[0] == "end" {
            return Ok(RawStructDef {
                name,
                line: line_no,
                raw_fields,
            });
        }
        if ft.len() != 1 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructDefinitionError,
                fl,
                format!("struct `{name}` field must have form `<field>:<type>`"),
            ));
        }
        let (fnm, fty) = ft[0].split_once(':').ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::StructDefinitionError,
                fl,
                format!(
                    "struct `{name}` field `{}` must have form `<field>:<type>`",
                    ft[0]
                ),
            )
        })?;
        raw_fields.push((fl, fnm.to_string(), canonicalize_type_str(fty)));
    }
    Err(FrontendError::at_line(
        FrontendErrorKind::StructDefinitionError,
        line_no,
        format!("unclosed struct `{name}` (missing `end`)"),
    ))
}

#[allow(clippy::type_complexity)]
fn parse_raw_enum(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<(usize, String, Vec<(usize, String, Vec<String>)>), FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumDefinitionError,
            line_no,
            "expected `enum <Name>`",
        ));
    }
    let name = toks[1].to_string();
    let mut raw_specs: Vec<(usize, String)> = Vec::new();
    if toks.len() >= 4 && toks[2] == "{" && toks.last() == Some(&"}") {
        for &v in &toks[3..toks.len() - 1] {
            let c = v.trim_end_matches(',').trim();
            if !c.is_empty() {
                raw_specs.push((line_no, c.to_string()));
            }
        }
        *pos += 1;
    } else {
        let brace_mode = toks.len() == 3 && toks[2] == "{";
        let term = if brace_mode { "}" } else { "end" };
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
                let c = item.trim_end_matches(',').trim();
                if !c.is_empty() {
                    raw_specs.push((vl, c.to_string()));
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

    let mut variants = Vec::with_capacity(raw_specs.len());
    for (vl, spec) in raw_specs {
        if let Some(open) = spec.find('(') {
            if !spec.ends_with(')') {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    vl,
                    format!("malformed variant `{spec}` in enum `{name}`"),
                ));
            }
            let vn = spec[..open].to_string();
            let inner = spec[open + 1..spec.len() - 1].trim();
            let fields: Vec<String> = if inner.is_empty() {
                Vec::new()
            } else {
                split_top_level_commas(inner)
                    .into_iter()
                    .map(|p| canonicalize_type_str(p.trim()))
                    .collect()
            };
            variants.push((vl, vn, fields));
        } else {
            variants.push((vl, spec, Vec::new()));
        }
    }
    Ok((line_no, name, variants))
}

fn parse_raw_fn(lines: &[(usize, Vec<&str>)], pos: &mut usize) -> Result<RawFn, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    let header = parse_fn_header(line_no, toks)?;
    *pos += 1;
    let mut depth = 0usize;
    let mut body = Vec::new();
    while *pos < lines.len() {
        let (bl, ref bt) = lines[*pos];
        *pos += 1;
        if bt[0] == "end" {
            if depth == 0 {
                return Ok(RawFn {
                    header,
                    line: line_no,
                    body,
                });
            }
            depth -= 1;
        } else if matches!(
            bt[0],
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
        ) {
            depth += 1;
        }
        body.push((bl, bt.iter().map(|s| (*s).to_string()).collect()));
    }
    Err(FrontendError::at_line(
        FrontendErrorKind::ParseError,
        line_no,
        format!("unclosed function `{}` (missing `end`)", header.name_spec),
    ))
}

// ---------------------------------------------------------------------------
// Function & Statement Lowering
// ---------------------------------------------------------------------------

fn lower_top_fn(f: &RawFn, ctx: &mut LowerCtx<'_>) -> Result<String, FrontendError> {
    let mut scope = ScopeState::default();
    let mut lowered_params = Vec::new();

    for (reg, raw_ty) in &f.header.params {
        let ty = canonicalize_type_str(raw_ty);
        if let Some(vt) = parse_value_type_ctx(&ty, f.line, ctx)?.filter(ValueType::is_composite) {
            let leaf_types = ctx.flatten_leaves(&vt, f.line)?;
            let mut leaf_regs = Vec::with_capacity(leaf_types.len());
            for lt in &leaf_types {
                let lr = ctx.alloc_reg("sp");
                lowered_params.push(format!("{lr}:{}", lt.type_name()));
                leaf_regs.push(lr);
            }
            scope.composites.insert(
                reg.clone(),
                CompositeBinding {
                    ty: vt,
                    leaf_regs,
                    leaf_types,
                    is_mut: false,
                },
            );
        } else {
            scope.scalar_types.insert(reg.clone(), ty.clone());
            lowered_params.push(format!("{reg}:{ty}"));
        }
    }

    let mut out_lines = Vec::new();
    let mut idx = 0usize;
    let _ = lower_stmts(
        &f.body,
        &mut idx,
        ctx,
        &mut scope,
        &mut out_lines,
        false,
        None,
        0,
        false,
    )?;

    let p_str = lowered_params.join(" ");
    let p_sp = if p_str.is_empty() { "" } else { " " };
    let mut out = String::new();
    out.push_str(&format!(
        "fn {}{p_sp}{p_str} -> {}\n",
        f.header.name_spec,
        canonicalize_type_str(&f.header.ret_type)
    ));
    for l in out_lines {
        out.push_str("  ");
        out.push_str(&l);
        out.push('\n');
    }
    out.push_str("end\n");
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn lower_stmts(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    ctx: &mut LowerCtx<'_>,
    scope: &mut ScopeState,
    out: &mut Vec<String>,
    stop_on_block_end: bool,
    inline_ret: Option<&InlineRetTarget>,
    loop_depth: usize,
    rename_defs: bool,
) -> Result<bool, FrontendError> {
    let mut may_have_returned = false;

    while *idx < stmts.len() {
        let (line_no, ref toks) = stmts[*idx];
        if toks.is_empty() {
            *idx += 1;
            continue;
        }
        let head = toks[0].as_str();
        if stop_on_block_end && matches!(head, "end" | "else_br" | "case") {
            return Ok(may_have_returned);
        }

        // If a previous sub-block inside an inlined function with `done_flag` may have executed
        // `ret`, guard all remaining statements in this block with `if_cond (not done_flag)`.
        if may_have_returned {
            if let Some(target) = inline_ret {
                if let Some(ref done_reg) = target.done_flag {
                    if loop_depth > 0 {
                        out.push(format!("if_cond {done_reg}"));
                        out.push("break_loop".to_string());
                        out.push("end".to_string());
                        may_have_returned = false;
                        continue;
                    }
                    let nd = ctx.alloc_reg("nd");
                    out.push(format!("{nd}:bool = not {done_reg}"));
                    out.push(format!("if_cond {nd}"));
                    let mut rest_scope = scope.clone();
                    let _ = lower_stmts(
                        stmts,
                        idx,
                        ctx,
                        &mut rest_scope,
                        out,
                        stop_on_block_end,
                        inline_ret,
                        loop_depth,
                        rename_defs,
                    )?;
                    out.push("end".to_string());
                    return Ok(true);
                }
            }
        }

        match head {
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
                let then_ret = lower_stmts(
                    stmts,
                    idx,
                    ctx,
                    &mut then_scope,
                    out,
                    true,
                    inline_ret,
                    loop_depth,
                    rename_defs,
                )?;
                let mut else_ret = false;
                if *idx < stmts.len() && stmts[*idx].1[0] == "else_br" {
                    out.push("else_br".to_string());
                    *idx += 1;
                    let mut else_scope = scope.clone();
                    else_ret = lower_stmts(
                        stmts,
                        idx,
                        ctx,
                        &mut else_scope,
                        out,
                        true,
                        inline_ret,
                        loop_depth,
                        rename_defs,
                    )?;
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
                if then_ret || else_ret {
                    may_have_returned = true;
                }
            }
            "for_range" | "par_for" => {
                if toks.len() != 4 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("syntax: `{head} %i <start> <end>`"),
                    ));
                }
                let orig_idx = toks[1].clone();
                let start = scope.remap(&toks[2]);
                let end_op = scope.remap(&toks[3]);
                let mut body_scope = scope.clone();
                let emitted_idx = if rename_defs {
                    let f = ctx.alloc_reg("li");
                    body_scope.remaps.insert(orig_idx.clone(), f.clone());
                    f
                } else {
                    orig_idx.clone()
                };
                body_scope
                    .scalar_types
                    .insert(orig_idx.clone(), "usize".to_string());
                body_scope
                    .scalar_types
                    .insert(emitted_idx.clone(), "usize".to_string());
                body_scope.const_ints.remove(&orig_idx);
                out.push(format!("{head} {emitted_idx} {start} {end_op}"));
                *idx += 1;
                let loop_ret = lower_stmts(
                    stmts,
                    idx,
                    ctx,
                    &mut body_scope,
                    out,
                    true,
                    inline_ret,
                    loop_depth + 1,
                    rename_defs,
                )?;
                if *idx >= stmts.len() || stmts[*idx].1[0] != "end" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("unclosed `{head}` block"),
                    ));
                }
                out.push("end".to_string());
                *idx += 1;
                if loop_ret {
                    may_have_returned = true;
                }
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
                let loop_ret = lower_stmts(
                    stmts,
                    idx,
                    ctx,
                    &mut body_scope,
                    out,
                    true,
                    inline_ret,
                    loop_depth + 1,
                    rename_defs,
                )?;
                if *idx >= stmts.len() || stmts[*idx].1[0] != "end" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        "unclosed `while_lt` block",
                    ));
                }
                out.push("end".to_string());
                *idx += 1;
                if loop_ret {
                    may_have_returned = true;
                }
            }
            "match" => {
                if toks.len() != 3 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        "syntax: `match %val <EnumName>`",
                    ));
                }
                let scrut = scope.remap(&toks[1]);
                let enum_name = toks[2].clone();
                out.push(format!("match {scrut} {enum_name}"));
                *idx += 1;
                while *idx < stmts.len() {
                    let (cl, ref ct) = stmts[*idx];
                    if ct[0] == "end" {
                        out.push("end".to_string());
                        *idx += 1;
                        break;
                    }
                    if ct[0] == "case" {
                        let mut arm_scope = scope.clone();
                        let emitted_case = lower_match_case_header(
                            cl,
                            ct,
                            &enum_name,
                            ctx,
                            &mut arm_scope,
                            rename_defs,
                        )?;
                        out.push(emitted_case);
                        *idx += 1;
                        let arm_ret = lower_stmts(
                            stmts,
                            idx,
                            ctx,
                            &mut arm_scope,
                            out,
                            true,
                            inline_ret,
                            loop_depth,
                            rename_defs,
                        )?;
                        if arm_ret {
                            may_have_returned = true;
                        }
                    } else {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            cl,
                            format!("expected `case` or `end` inside `match`, found `{}`", ct[0]),
                        ));
                    }
                }
            }
            "ret" => {
                if let Some(target) = inline_ret {
                    if toks.len() != 2 {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line_no,
                            format!(
                                "composite-returning helper expects `ret <{}>`",
                                target.ret_ty.display_name()
                            ),
                        ));
                    }
                    let ret_reg = &toks[1];
                    let binding = scope.composites.get(ret_reg).ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line_no,
                            format!(
                                "`ret {ret_reg}` is not a value of type `{}`",
                                target.ret_ty.display_name()
                            ),
                        )
                    })?;
                    if binding.ty != target.ret_ty {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line_no,
                            format!(
                                "`ret {ret_reg}` has type `{}`, expected `{}`",
                                binding.ty.display_name(),
                                target.ret_ty.display_name()
                            ),
                        ));
                    }
                    for (slot, val_reg) in target.ret_slots.iter().zip(binding.leaf_regs.iter()) {
                        out.push(format!("set {slot} = {val_reg}"));
                    }
                    if let Some(ref done_reg) = target.done_flag {
                        out.push(format!("set {done_reg} = true"));
                        if loop_depth > 0 {
                            out.push("break_loop".to_string());
                        }
                    }
                    *idx += 1;
                    // Skip any unreachable trailing statements in the same linear block.
                    skip_to_block_end(stmts, idx, stop_on_block_end);
                    return Ok(true);
                }

                if toks.len() == 2 {
                    if scope.composites.contains_key(&toks[1]) {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::StructFieldError,
                            line_no,
                            format!(
                                "cannot return composite `{}` from a scalar/void function",
                                toks[1]
                            ),
                        ));
                    }
                    out.push(format!("ret {}", scope.remap(&toks[1])));
                } else {
                    out.push(toks.join(" "));
                }
                *idx += 1;
            }
            "var" => {
                lower_var_stmt(line_no, toks, ctx, scope, out, rename_defs)?;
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
                lower_let_stmt(line_no, toks, ctx, scope, out, rename_defs)?;
                *idx += 1;
            }
            _ => {
                let emitted = lower_misc_stmt(line_no, toks, ctx, scope, rename_defs)?;
                out.push(emitted);
                *idx += 1;
            }
        }
    }

    Ok(may_have_returned)
}

fn skip_to_block_end(stmts: &[(usize, Vec<String>)], idx: &mut usize, stop_on_block_end: bool) {
    let mut depth = 0usize;
    while *idx < stmts.len() {
        let head = stmts[*idx].1[0].as_str();
        if depth == 0 && stop_on_block_end && matches!(head, "end" | "else_br" | "case") {
            return;
        }
        if matches!(
            head,
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
        ) {
            depth += 1;
        } else if head == "end" && depth > 0 {
            depth -= 1;
        }
        *idx += 1;
    }
}

fn lower_match_case_header(
    line_no: usize,
    toks: &[String],
    enum_name: &str,
    ctx: &mut LowerCtx<'_>,
    arm_scope: &mut ScopeState,
    rename_defs: bool,
) -> Result<String, FrontendError> {
    if toks.len() < 2 {
        return Ok(toks.join(" "));
    }
    let pat = &toks[1];
    let (vname, inner_opt) = if let Some(open) = pat.find('(') {
        if !pat.ends_with(')') {
            return Ok(toks.join(" "));
        }
        (&pat[..open], Some(&pat[open + 1..pat.len() - 1]))
    } else if toks.len() == 3 && toks[2].starts_with('(') && toks[2].ends_with(')') {
        (pat.as_str(), Some(&toks[2][1..toks[2].len() - 1]))
    } else {
        (pat.as_str(), None)
    };

    let Some(edef) = ctx.enums.get(enum_name) else {
        return Ok(toks.join(" "));
    };
    let Some(vinfo) = edef.variant(vname) else {
        return Ok(toks.join(" "));
    };
    let Some(inner) = inner_opt else {
        return Ok(toks.join(" "));
    };
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Ok(toks.join(" "));
    }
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

    if chunks.len() != vinfo.orig_fields.len() {
        // Let `enums.rs` emit its exact payload arity diagnostic.
        return Ok(toks.join(" "));
    }

    let mut emitted_binders: Vec<String> = Vec::new();
    for (chunk, fvt) in chunks.iter().zip(vinfo.orig_fields.iter()) {
        let (orig_reg, opt_ty) = match chunk.split_once(':') {
            Some((r, t)) => (r.trim(), Some(t.trim())),
            None => (chunk.as_str(), None),
        };
        if fvt.is_composite() {
            if let Some(ty_s) = opt_ty {
                if canonicalize_type_str(ty_s) != fvt.display_name() {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumPayloadMismatch,
                        line_no,
                        format!(
                            "`case {vname}` binder `{orig_reg}` annotated as `{ty_s}`, expected `{}`",
                            fvt.display_name()
                        ),
                    ));
                }
            }
            let leaves = ctx.flatten_leaves(fvt, line_no)?;
            let mut leaf_regs = Vec::with_capacity(leaves.len());
            for lt in &leaves {
                let breg = ctx.alloc_reg("cb");
                emitted_binders.push(format!("{breg}:{}", lt.type_name()));
                leaf_regs.push(breg);
            }
            arm_scope.composites.insert(
                orig_reg.to_string(),
                CompositeBinding {
                    ty: fvt.clone(),
                    leaf_regs,
                    leaf_types: leaves,
                    is_mut: false,
                },
            );
        } else {
            let emitted_reg = if rename_defs {
                let f = ctx.alloc_reg("cb");
                arm_scope.remaps.insert(orig_reg.to_string(), f.clone());
                f
            } else {
                orig_reg.to_string()
            };
            arm_scope
                .scalar_types
                .insert(orig_reg.to_string(), fvt.display_name());
            arm_scope
                .scalar_types
                .insert(emitted_reg.clone(), fvt.display_name());
            if let Some(ty_s) = opt_ty {
                emitted_binders.push(format!("{emitted_reg}:{ty_s}"));
            } else {
                emitted_binders.push(emitted_reg);
            }
        }
    }

    Ok(format!("case {vname}({})", emitted_binders.join(", ")))
}

fn lower_misc_stmt(
    line_no: usize,
    toks: &[String],
    ctx: &mut LowerCtx<'_>,
    scope: &mut ScopeState,
    rename_defs: bool,
) -> Result<String, FrontendError> {
    let head = toks[0].as_str();
    let mut out = toks.to_vec();
    if matches!(
        head,
        "col_ro"
            | "col_mut"
            | "arena_alloc"
            | "own_alloc"
            | "own_ro"
            | "own_mut"
            | "own_move"
            | "try_ret"
    ) && out.len() >= 2
    {
        for t in out.iter_mut().skip(2) {
            *t = scope.remap(t);
        }
        if let Some((orig_r, ty)) = out[1].split_once(':') {
            let orig_r_s = orig_r.to_string();
            let ty_s = canonicalize_type_str(ty);
            let emitted_r = if rename_defs {
                let f = ctx.alloc_reg("sr");
                scope.remaps.insert(orig_r_s.clone(), f.clone());
                f
            } else {
                orig_r_s.clone()
            };
            scope.scalar_types.insert(orig_r_s, ty_s.clone());
            scope.scalar_types.insert(emitted_r.clone(), ty_s.clone());
            out[1] = format!("{emitted_r}:{ty_s}");
        }
        return Ok(out.join(" "));
    }
    if head == "split_mut" && out.len() == 6 {
        let src_ty = scope
            .scalar_types
            .get(&out[1])
            .cloned()
            .unwrap_or_else(|| "mut<u8>".to_string());
        out[1] = scope.remap(&out[1]);
        out[2] = scope.remap(&out[2]);
        for slot in [4usize, 5usize] {
            let orig = out[slot].clone();
            let emitted = if rename_defs {
                let f = ctx.alloc_reg("sp");
                scope.remaps.insert(orig.clone(), f.clone());
                f
            } else {
                orig.clone()
            };
            scope.scalar_types.insert(orig, src_ty.clone());
            scope.scalar_types.insert(emitted.clone(), src_ty.clone());
            out[slot] = emitted;
        }
        return Ok(out.join(" "));
    }
    for (ti, t) in out.iter_mut().enumerate() {
        if ti == 0 || t.contains(':') {
            continue;
        }
        if scope.composites.contains_key(t.as_str()) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!("composite register `{t}` cannot be used directly in `{head}`"),
            ));
        }
        *t = scope.remap(t);
    }
    Ok(out.join(" "))
}

fn lower_var_stmt(
    line_no: usize,
    toks: &[String],
    ctx: &mut LowerCtx<'_>,
    scope: &mut ScopeState,
    out: &mut Vec<String>,
    rename_defs: bool,
) -> Result<(), FrontendError> {
    if toks.len() < 4 || toks[2] != "=" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "syntax: `var %<id>:<type> = <init>`",
        ));
    }
    let (orig_reg, raw_ty) = toks[1].split_once(':').ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("`var` binding `{}` must declare `%<id>:<type>`", toks[1]),
        )
    })?;
    let ty = canonicalize_type_str(raw_ty);
    let rhs = &toks[3..];

    if let Some(vt) = parse_value_type_ctx(&ty, line_no, ctx)?.filter(ValueType::is_composite) {
        let eval_vals = eval_composite_rhs(line_no, &vt, rhs, ctx, scope, out)?;
        let leaf_types = ctx.flatten_leaves(&vt, line_no)?;
        let mut var_regs = Vec::with_capacity(leaf_types.len());
        for (lt, val) in leaf_types.iter().zip(eval_vals) {
            let vr = ctx.alloc_reg("sv");
            out.push(format!("var {vr}:{} = {val}", lt.type_name()));
            var_regs.push(vr);
        }
        scope.composites.insert(
            orig_reg.to_string(),
            CompositeBinding {
                ty: vt,
                leaf_regs: var_regs,
                leaf_types,
                is_mut: true,
            },
        );
        return Ok(());
    }

    // Non-composite `var`: check if RHS uses `field_get`, `arr_get`, `zero_val`, `enum_make`, or `call`.
    let emitted_reg = if rename_defs {
        let f = ctx.alloc_reg("sv");
        scope.remaps.insert(orig_reg.to_string(), f.clone());
        f
    } else {
        orig_reg.to_string()
    };
    scope.scalar_types.insert(orig_reg.to_string(), ty.clone());
    scope.scalar_types.insert(emitted_reg.clone(), ty.clone());
    scope.const_ints.remove(orig_reg);

    match rhs[0].as_str() {
        "field_get" | "arr_get" | "zero_val" => {
            let tmp = ctx.alloc_reg("vt");
            lower_scalar_composite_op(line_no, &tmp, &ty, rhs, ctx, scope, out)?;
            out.push(format!("var {emitted_reg}:{ty} = {tmp}"));
        }
        "call" => {
            let tmp = ctx.alloc_reg("vc");
            let call_line = lower_value_call(line_no, &tmp, &ty, rhs, ctx, scope)?;
            out.push(call_line);
            out.push(format!("var {emitted_reg}:{ty} = {tmp}"));
        }
        "enum_make" => {
            let expanded = expand_enum_make_rhs(line_no, rhs, ctx, scope)?;
            out.push(format!("var {emitted_reg}:{ty} = {expanded}"));
        }
        _ => {
            if rhs.len() != 1 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    format!("invalid initializer for `var {orig_reg}:{ty}`"),
                ));
            }
            if scope.composites.contains_key(&rhs[0]) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "cannot initialize scalar/enum `var {orig_reg}:{ty}` from composite `{}`",
                        rhs[0]
                    ),
                ));
            }
            out.push(format!("var {emitted_reg}:{ty} = {}", scope.remap(&rhs[0])));
        }
    }
    Ok(())
}

fn lower_set_stmt(
    line_no: usize,
    toks: &[String],
    ctx: &mut LowerCtx<'_>,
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
    let rhs = &toks[3..];

    if let Some(binding) = scope.composites.get(dst).cloned() {
        if !binding.is_mut {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!("cannot `set` immutable composite register `{dst}` (declare with `var`)"),
            ));
        }
        // Evaluate RHS into fresh temporaries BEFORE mutating `binding.leaf_regs` so self-updates
        // like `set %r = field_set %r min.x %nx` never suffer read-after-write aliasing.
        let eval_vals = eval_composite_rhs(line_no, &binding.ty, rhs, ctx, scope, out)?;
        let mut tmps = Vec::with_capacity(eval_vals.len());
        for (lt, val) in binding.leaf_types.iter().zip(eval_vals) {
            let t = ctx.alloc_reg("st");
            out.push(format!("{t}:{} = const {val}", lt.type_name()));
            tmps.push(t);
        }
        for (dst_slot, tmp) in binding.leaf_regs.iter().zip(tmps) {
            out.push(format!("set {dst_slot} = {tmp}"));
        }
        return Ok(());
    }

    let mapped_dst = scope.remap(dst);
    let dst_ty = scope
        .scalar_types
        .get(dst)
        .or_else(|| scope.scalar_types.get(&mapped_dst))
        .cloned()
        .unwrap_or_default();

    match rhs[0].as_str() {
        "field_get" | "arr_get" | "zero_val" => {
            let tmp = ctx.alloc_reg("st");
            lower_scalar_composite_op(line_no, &tmp, &dst_ty, rhs, ctx, scope, out)?;
            out.push(format!("set {mapped_dst} = {tmp}"));
        }
        "call" => {
            let tmp = ctx.alloc_reg("sc");
            let call_line = lower_value_call(line_no, &tmp, &dst_ty, rhs, ctx, scope)?;
            out.push(call_line);
            out.push(format!("set {mapped_dst} = {tmp}"));
        }
        "enum_make" => {
            let expanded = expand_enum_make_rhs(line_no, rhs, ctx, scope)?;
            out.push(format!("set {mapped_dst} = {expanded}"));
        }
        _ => {
            if rhs.len() != 1 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    format!("invalid `set` RHS for `{dst}`"),
                ));
            }
            if scope.composites.contains_key(&rhs[0]) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "cannot `set` non-composite `{dst}` from composite `{}`",
                        rhs[0]
                    ),
                ));
            }
            out.push(format!("set {mapped_dst} = {}", scope.remap(&rhs[0])));
        }
    }
    Ok(())
}

fn lower_let_stmt(
    line_no: usize,
    toks: &[String],
    ctx: &mut LowerCtx<'_>,
    scope: &mut ScopeState,
    out: &mut Vec<String>,
    rename_defs: bool,
) -> Result<(), FrontendError> {
    let (orig_reg, raw_ty) = toks[0].split_once(':').ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("SSA binding `{}` must declare `%<id>:<type>`", toks[0]),
        )
    })?;
    let ty = canonicalize_type_str(raw_ty);
    let rhs = &toks[2..];

    if let Some(vt) = parse_value_type_ctx(&ty, line_no, ctx)?.filter(ValueType::is_composite) {
        let eval_vals = eval_composite_rhs(line_no, &vt, rhs, ctx, scope, out)?;
        let leaf_types = ctx.flatten_leaves(&vt, line_no)?;
        let mut ssa_regs = Vec::with_capacity(leaf_types.len());
        for (lt, val) in leaf_types.iter().zip(eval_vals) {
            let lr = ctx.alloc_reg("sl");
            out.push(format!("{lr}:{} = const {val}", lt.type_name()));
            ssa_regs.push(lr);
        }
        scope.composites.insert(
            orig_reg.to_string(),
            CompositeBinding {
                ty: vt,
                leaf_regs: ssa_regs,
                leaf_types,
                is_mut: false,
            },
        );
        return Ok(());
    }

    // Non-composite SSA binding.
    let emitted_reg = if rename_defs {
        let f = ctx.alloc_reg("sr");
        scope.remaps.insert(orig_reg.to_string(), f.clone());
        f
    } else {
        orig_reg.to_string()
    };
    scope.scalar_types.insert(orig_reg.to_string(), ty.clone());
    scope.scalar_types.insert(emitted_reg.clone(), ty.clone());

    match rhs[0].as_str() {
        "struct_make" | "arr_make" | "field_set" | "arr_set" => {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!(
                    "`{}` produces a composite value, cannot bind to `{ty}`",
                    rhs[0]
                ),
            ));
        }
        "field_get" | "arr_get" | "zero_val" => {
            lower_scalar_composite_op(line_no, &emitted_reg, &ty, rhs, ctx, scope, out)?;
            return Ok(());
        }
        "call" => {
            let call_line = lower_value_call(line_no, &emitted_reg, &ty, rhs, ctx, scope)?;
            out.push(call_line);
            return Ok(());
        }
        "enum_make" => {
            let expanded = expand_enum_make_rhs(line_no, rhs, ctx, scope)?;
            out.push(format!("{emitted_reg}:{ty} = {expanded}"));
            return Ok(());
        }
        _ => {}
    }

    // Track `reduce_*` index register and remap inside `reduce_*`.
    if matches!(
        rhs[0].as_str(),
        "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
    ) && rhs.len() == 4
    {
        let init_m = scope.remap(&rhs[1]);
        let cnt_m = scope.remap(&rhs[2]);
        let orig_idx = rhs[3].clone();
        let emitted_idx = if rename_defs {
            let f = ctx.alloc_reg("ri");
            scope.remaps.insert(orig_idx.clone(), f.clone());
            f
        } else {
            orig_idx.clone()
        };
        scope.scalar_types.insert(orig_idx, "usize".to_string());
        scope
            .scalar_types
            .insert(emitted_idx.clone(), "usize".to_string());
        out.push(format!(
            "{emitted_reg}:{ty} = {} {init_m} {cnt_m} {emitted_idx}",
            rhs[0]
        ));
        return Ok(());
    }

    // Track compile-time constant integer bindings (`%k:usize = const 4`) for OOB detection.
    if rhs.len() == 2 && rhs[0] == "const" && ty == "usize" {
        if let Some(iv) = parse_signed_int(&rhs[1]) {
            scope.const_ints.insert(orig_reg.to_string(), iv);
            scope.const_ints.insert(emitted_reg.clone(), iv);
        }
    }

    let mut mapped = vec![
        format!("{emitted_reg}:{ty}"),
        "=".to_string(),
        rhs[0].clone(),
    ];
    for t in &rhs[1..] {
        if scope.composites.contains_key(t) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!(
                    "composite register `{t}` cannot be used directly in `{}`",
                    rhs[0]
                ),
            ));
        }
        mapped.push(scope.remap(t));
    }
    out.push(mapped.join(" "));
    Ok(())
}

/// Evaluates any RHS expression expected to produce a composite `ValueType`, returning one
/// operand expression (register or literal) per flattened leaf slot of `expected_ty`.
fn eval_composite_rhs(
    line_no: usize,
    expected_ty: &ValueType,
    rhs: &[String],
    ctx: &mut LowerCtx<'_>,
    scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<Vec<String>, FrontendError> {
    if rhs.is_empty() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "missing RHS expression",
        ));
    }
    match rhs[0].as_str() {
        "struct_make" => {
            if rhs.len() < 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    "syntax: `struct_make <StructName> <field_vals...>`",
                ));
            }
            let sname = &rhs[1];
            let ValueType::Struct(exp_sname) = expected_ty else {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`struct_make {sname}` cannot bind to non-struct type `{}`",
                        expected_ty.display_name()
                    ),
                ));
            };
            if sname != exp_sname {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!("`struct_make {sname}` does not match expected struct `{exp_sname}`"),
                ));
            }
            let sdef = ctx.structs.get(sname).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    line_no,
                    format!("unknown struct `{sname}` in `struct_make`"),
                )
            })?;
            let args = &rhs[2..];
            if args.len() != sdef.fields.len() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`struct_make {sname}` expects {} field argument(s), got {}",
                        sdef.fields.len(),
                        args.len()
                    ),
                ));
            }
            let mut leaves_out = Vec::new();
            for ((fname, fty), arg) in sdef.fields.iter().zip(args.iter()) {
                append_arg_leaves(
                    line_no,
                    &format!("`struct_make {sname}` field `{fname}`"),
                    arg,
                    fty,
                    scope,
                    &mut leaves_out,
                )?;
            }
            Ok(leaves_out)
        }
        "arr_make" => {
            if rhs.len() < 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    "syntax: `arr_make [<T>; <N>] <e0> <e1> ...`",
                ));
            }
            let arr_ty_s = canonicalize_type_str(&rhs[1]);
            let parsed_ty = parse_value_type_ctx(&arr_ty_s, line_no, ctx)?.ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    format!("invalid array type `{arr_ty_s}` in `arr_make`"),
                )
            })?;
            let ValueType::Array(ref elem_ty, len) = parsed_ty else {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    format!("`arr_make` requires fixed array type `[T; N]`, got `{arr_ty_s}`"),
                ));
            };
            if &parsed_ty != expected_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    format!(
                        "`arr_make {arr_ty_s}` does not match expected type `{}`",
                        expected_ty.display_name()
                    ),
                ));
            }
            let elems = &rhs[2..];
            if elems.len() != len {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    format!(
                        "`arr_make {arr_ty_s}` expects {len} element(s), got {}",
                        elems.len()
                    ),
                ));
            }
            let mut leaves_out = Vec::new();
            for (ei, arg) in elems.iter().enumerate() {
                append_arg_leaves(
                    line_no,
                    &format!("`arr_make {arr_ty_s}` element #{ei}"),
                    arg,
                    elem_ty,
                    scope,
                    &mut leaves_out,
                )?;
            }
            Ok(leaves_out)
        }
        "zero_val" => {
            if rhs.len() != 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    "syntax: `zero_val <Type>`",
                ));
            }
            let req_ty_s = canonicalize_type_str(&rhs[1]);
            let req_vt = parse_value_type_ctx(&req_ty_s, line_no, ctx)?.ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    line_no,
                    format!("unsupported type `{req_ty_s}` in `zero_val`"),
                )
            })?;
            if &req_vt != expected_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`zero_val {req_ty_s}` does not match expected type `{}`",
                        expected_ty.display_name()
                    ),
                ));
            }
            let leaves = ctx.flatten_leaves(expected_ty, line_no)?;
            let mut vals = Vec::with_capacity(leaves.len());
            for lt in &leaves {
                vals.push(ctx.emit_zero_leaf_expr(lt, out)?);
            }
            Ok(vals)
        }
        "field_get" => {
            if rhs.len() != 3 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    "syntax: `field_get %struct <field[.nested...]>`",
                ));
            }
            let src = &rhs[1];
            let path = &rhs[2];
            let binding = scope.composites.get(src).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!("`field_get` receiver `{src}` is not a struct/array register"),
                )
            })?;
            let (fld_ty, off, cnt) = ctx.resolve_field_path(&binding.ty, path, line_no)?;
            if &fld_ty != expected_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`field_get {src} {path}` has type `{}`, expected `{}`",
                        fld_ty.display_name(),
                        expected_ty.display_name()
                    ),
                ));
            }
            Ok(binding.leaf_regs[off..off + cnt].to_vec())
        }
        "field_set" => {
            if rhs.len() != 4 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    "syntax: `field_set %struct <field[.nested...]> <new_val>`",
                ));
            }
            let src = &rhs[1];
            let path = &rhs[2];
            let new_val = &rhs[3];
            let binding = scope.composites.get(src).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!("`field_set` receiver `{src}` is not a struct/array register"),
                )
            })?;
            if &binding.ty != expected_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`field_set` produces `{}`, expected `{}`",
                        binding.ty.display_name(),
                        expected_ty.display_name()
                    ),
                ));
            }
            let (fld_ty, off, cnt) = ctx.resolve_field_path(&binding.ty, path, line_no)?;
            let mut val_leaves = Vec::with_capacity(cnt);
            append_arg_leaves(
                line_no,
                &format!("`field_set {src} {path}`"),
                new_val,
                &fld_ty,
                scope,
                &mut val_leaves,
            )?;
            let mut updated = binding.leaf_regs.clone();
            updated.splice(off..off + cnt, val_leaves);
            Ok(updated)
        }
        "arr_get" => {
            if rhs.len() != 3 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    "syntax: `arr_get %arr <idx>`",
                ));
            }
            eval_arr_get(line_no, &rhs[1], &rhs[2], expected_ty, ctx, scope, out)
        }
        "arr_set" => {
            if rhs.len() != 4 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    "syntax: `arr_set %arr <idx> <new_val>`",
                ));
            }
            eval_arr_set(
                line_no,
                &rhs[1],
                &rhs[2],
                &rhs[3],
                expected_ty,
                ctx,
                scope,
                out,
            )
        }
        "const" if rhs.len() == 2 => {
            let src = &rhs[1];
            let binding = scope.composites.get(src).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`const {src}` is not a value of type `{}`",
                        expected_ty.display_name()
                    ),
                )
            })?;
            if &binding.ty != expected_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "expected `{}`, got `{src}` of type `{}`",
                        expected_ty.display_name(),
                        binding.ty.display_name()
                    ),
                ));
            }
            Ok(binding.leaf_regs.clone())
        }
        "sel" if rhs.len() == 4 => {
            let cond = scope.remap(&rhs[1]);
            let t_bind = scope.composites.get(&rhs[2]).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`sel` true branch `{}` is not of type `{}`",
                        rhs[2],
                        expected_ty.display_name()
                    ),
                )
            })?;
            let f_bind = scope.composites.get(&rhs[3]).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`sel` false branch `{}` is not of type `{}`",
                        rhs[3],
                        expected_ty.display_name()
                    ),
                )
            })?;
            if &t_bind.ty != expected_ty || &f_bind.ty != expected_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`sel` branches must both have type `{}`",
                        expected_ty.display_name()
                    ),
                ));
            }
            let mut sel_regs = Vec::with_capacity(t_bind.leaf_regs.len());
            for ((lt, tr), fr) in t_bind
                .leaf_types
                .iter()
                .zip(t_bind.leaf_regs.iter())
                .zip(f_bind.leaf_regs.iter())
            {
                let sr = ctx.alloc_reg("ss");
                out.push(format!("{sr}:{} = sel {cond} {tr} {fr}", lt.type_name()));
                sel_regs.push(sr);
            }
            Ok(sel_regs)
        }
        "call" => {
            if rhs.len() < 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    "`call` requires callee name",
                ));
            }
            inline_composite_call(line_no, &rhs[1], &rhs[2..], expected_ty, ctx, scope, out)
        }
        single if rhs.len() == 1 && single.starts_with('%') => {
            // Direct copy in `var %dst:S = %src` or `set %dst = %src`.
            let binding = scope.composites.get(single).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`{single}` is not a value of type `{}`",
                        expected_ty.display_name()
                    ),
                )
            })?;
            if &binding.ty != expected_ty {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "expected `{}`, got `{single}` of type `{}`",
                        expected_ty.display_name(),
                        binding.ty.display_name()
                    ),
                ));
            }
            Ok(binding.leaf_regs.clone())
        }
        other => Err(FrontendError::at_line(
            FrontendErrorKind::StructFieldError,
            line_no,
            format!(
                "unsupported operation `{other}` for composite type `{}`",
                expected_ty.display_name()
            ),
        )),
    }
}

fn lower_scalar_composite_op(
    line_no: usize,
    dst_reg: &str,
    dst_ty: &str,
    rhs: &[String],
    ctx: &mut LowerCtx<'_>,
    scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    let dst_vt = parse_value_type_ctx(dst_ty, line_no, ctx)?.ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::StructFieldError,
            line_no,
            format!("`{}` cannot bind to non-value type `{dst_ty}`", rhs[0]),
        )
    })?;
    match rhs[0].as_str() {
        "field_get" => {
            if rhs.len() != 3 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    "syntax: `field_get %struct <field[.nested...]>`",
                ));
            }
            let src = &rhs[1];
            let path = &rhs[2];
            let binding = scope.composites.get(src).ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!("`field_get` receiver `{src}` is not a struct/array register"),
                )
            })?;
            let (fld_ty, off, cnt) = ctx.resolve_field_path(&binding.ty, path, line_no)?;
            if fld_ty != dst_vt || cnt != 1 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "`field_get {src} {path}` has type `{}`, got destination type `{dst_ty}`",
                        fld_ty.display_name()
                    ),
                ));
            }
            out.push(format!(
                "{dst_reg}:{dst_ty} = const {}",
                binding.leaf_regs[off]
            ));
            Ok(())
        }
        "arr_get" => {
            if rhs.len() != 3 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ArrayBoundsError,
                    line_no,
                    "syntax: `arr_get %arr <idx>`",
                ));
            }
            let vals = eval_arr_get(line_no, &rhs[1], &rhs[2], &dst_vt, ctx, scope, out)?;
            out.push(format!("{dst_reg}:{dst_ty} = const {}", vals[0]));
            Ok(())
        }
        "zero_val" => {
            if rhs.len() != 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    "syntax: `zero_val <Type>`",
                ));
            }
            let leaves = ctx.flatten_leaves(&dst_vt, line_no)?;
            let z = ctx.emit_zero_leaf_expr(&leaves[0], out)?;
            out.push(format!("{dst_reg}:{dst_ty} = const {z}"));
            Ok(())
        }
        _ => unreachable!(),
    }
}

fn eval_arr_get(
    line_no: usize,
    arr_reg: &str,
    idx_tok: &str,
    expected_elem_ty: &ValueType,
    ctx: &mut LowerCtx<'_>,
    scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<Vec<String>, FrontendError> {
    let binding = scope.composites.get(arr_reg).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!("`arr_get` target `{arr_reg}` is not a fixed array register"),
        )
    })?;
    let ValueType::Array(ref elem_ty, len) = binding.ty else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!(
                "`arr_get` requires fixed array `[T; N]`, got `{}`",
                binding.ty.display_name()
            ),
        ));
    };
    if elem_ty.as_ref() != expected_elem_ty {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!(
                "`arr_get {arr_reg}` produces `{}`, expected `{}`",
                elem_ty.display_name(),
                expected_elem_ty.display_name()
            ),
        ));
    }
    let elem_leaves = ctx.flatten_leaves(elem_ty, line_no)?;
    let stride = elem_leaves.len();

    // Compile-time constant index check (literal or tracked `const` `usize` register).
    let const_idx = parse_signed_int(idx_tok).or_else(|| scope.const_ints.get(idx_tok).copied());
    if let Some(iv) = const_idx {
        if iv < 0 || (iv as u128) >= len as u128 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!(
                    "compile-time out-of-bounds `arr_get` on `{}`: index {iv} is out of bounds for length {len}",
                    binding.ty.display_name()
                ),
            ));
        }
        let off = (iv as usize) * stride;
        return Ok(binding.leaf_regs[off..off + stride].to_vec());
    }

    let mapped_idx = verify_dynamic_array_index(line_no, "arr_get", idx_tok, scope)?;
    if len == 1 {
        return Ok(binding.leaf_regs[..stride].to_vec());
    }

    // Branchless `sel` chain across elements `0..len` (zero memory access, 0 `unsafe`, works
    // inside SIMD reductions and loops!).
    let mut eq_regs = Vec::with_capacity(len - 1);
    for k in 1..len {
        let eqr = ctx.alloc_reg("ae");
        out.push(format!("{eqr}:bool = eq {mapped_idx} {k}"));
        eq_regs.push(eqr);
    }

    let mut result_leaves = Vec::with_capacity(stride);
    for l in 0..stride {
        let lt = &elem_leaves[l];
        let mut acc = binding.leaf_regs[l].clone();
        for (k_off, eqr) in eq_regs.iter().enumerate() {
            let k = k_off + 1;
            let next = ctx.alloc_reg("ag");
            let elem_leaf = &binding.leaf_regs[k * stride + l];
            out.push(format!(
                "{next}:{} = sel {eqr} {elem_leaf} {acc}",
                lt.type_name()
            ));
            acc = next;
        }
        result_leaves.push(acc);
    }
    Ok(result_leaves)
}

#[allow(clippy::too_many_arguments)]
fn eval_arr_set(
    line_no: usize,
    arr_reg: &str,
    idx_tok: &str,
    val_tok: &str,
    expected_arr_ty: &ValueType,
    ctx: &mut LowerCtx<'_>,
    scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<Vec<String>, FrontendError> {
    let binding = scope.composites.get(arr_reg).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!("`arr_set` target `{arr_reg}` is not a fixed array register"),
        )
    })?;
    let ValueType::Array(ref elem_ty, len) = binding.ty else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!(
                "`arr_set` requires fixed array `[T; N]`, got `{}`",
                binding.ty.display_name()
            ),
        ));
    };
    if &binding.ty != expected_arr_ty {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!(
                "`arr_set` produces `{}`, expected `{}`",
                binding.ty.display_name(),
                expected_arr_ty.display_name()
            ),
        ));
    }

    let elem_leaves = ctx.flatten_leaves(elem_ty, line_no)?;
    let stride = elem_leaves.len();
    let mut new_val_leaves = Vec::with_capacity(stride);
    append_arg_leaves(
        line_no,
        &format!("`arr_set {arr_reg}` value"),
        val_tok,
        elem_ty,
        scope,
        &mut new_val_leaves,
    )?;

    let const_idx = parse_signed_int(idx_tok).or_else(|| scope.const_ints.get(idx_tok).copied());
    if let Some(iv) = const_idx {
        if iv < 0 || (iv as u128) >= len as u128 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!(
                    "compile-time out-of-bounds `arr_set` on `{}`: index {iv} is out of bounds for length {len}",
                    binding.ty.display_name()
                ),
            ));
        }
        let off = (iv as usize) * stride;
        let mut updated = binding.leaf_regs.clone();
        updated.splice(off..off + stride, new_val_leaves);
        return Ok(updated);
    }

    let mapped_idx = verify_dynamic_array_index(line_no, "arr_set", idx_tok, scope)?;
    let mut updated = Vec::with_capacity(binding.leaf_regs.len());
    for k in 0..len {
        let eqr = ctx.alloc_reg("as");
        out.push(format!("{eqr}:bool = eq {mapped_idx} {k}"));
        for l in 0..stride {
            let lt = &elem_leaves[l];
            let nr = ctx.alloc_reg("av");
            let old_leaf = &binding.leaf_regs[k * stride + l];
            let new_leaf = &new_val_leaves[l];
            out.push(format!(
                "{nr}:{} = sel {eqr} {new_leaf} {old_leaf}",
                lt.type_name()
            ));
            updated.push(nr);
        }
    }
    Ok(updated)
}

fn verify_dynamic_array_index(
    line_no: usize,
    op: &str,
    idx_tok: &str,
    scope: &ScopeState,
) -> Result<String, FrontendError> {
    if !idx_tok.starts_with('%') {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!("invalid index `{idx_tok}` in `{op}` (expected `usize` register or integer literal)"),
        ));
    }
    let mapped = scope.remap(idx_tok);
    let ty = scope
        .scalar_types
        .get(idx_tok)
        .or_else(|| scope.scalar_types.get(&mapped))
        .ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::ArrayBoundsError,
                line_no,
                format!("undefined index register `{idx_tok}` in `{op}`"),
            )
        })?;
    if ty != "usize" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ArrayBoundsError,
            line_no,
            format!("`{op}` dynamic index `{idx_tok}` must have type `usize`, got `{ty}`"),
        ));
    }
    Ok(mapped)
}

fn append_arg_leaves(
    line_no: usize,
    ctx_desc: &str,
    arg: &str,
    expected_ty: &ValueType,
    scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<(), FrontendError> {
    if expected_ty.is_composite() {
        let binding = scope.composites.get(arg).ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!(
                    "{ctx_desc}: expected value of type `{}`, got `{arg}`",
                    expected_ty.display_name()
                ),
            )
        })?;
        if &binding.ty != expected_ty {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!(
                    "{ctx_desc}: expected `{}`, got `{arg}` of type `{}`",
                    expected_ty.display_name(),
                    binding.ty.display_name()
                ),
            ));
        }
        out.extend(binding.leaf_regs.iter().cloned());
        return Ok(());
    }

    if arg.starts_with('%') {
        if let Some(comp) = scope.composites.get(arg) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!(
                    "{ctx_desc}: expected `{}`, got composite `{arg}` of type `{}`",
                    expected_ty.display_name(),
                    comp.ty.display_name()
                ),
            ));
        }
        let mapped = scope.remap(arg);
        let got_ty = scope
            .scalar_types
            .get(arg)
            .or_else(|| scope.scalar_types.get(&mapped))
            .ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!("{ctx_desc}: undefined register `{arg}`"),
                )
            })?;
        if got_ty != &expected_ty.display_name() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::StructFieldError,
                line_no,
                format!(
                    "{ctx_desc}: expected `{}`, got `{arg}` of type `{got_ty}`",
                    expected_ty.display_name()
                ),
            ));
        }
        out.push(mapped);
        return Ok(());
    }

    match expected_ty {
        ValueType::Scalar(s) => {
            validate_literal_for_scalar(arg, *s).map_err(|msg| {
                FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!("{ctx_desc}: {msg}"),
                )
            })?;
            out.push(arg.to_string());
            Ok(())
        }
        ValueType::Enum(e) => Err(FrontendError::at_line(
            FrontendErrorKind::StructFieldError,
            line_no,
            format!("{ctx_desc}: expected enum register of type `{e}`, got literal `{arg}`"),
        )),
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Function Calls & Composite-Return Inlining
// ---------------------------------------------------------------------------

fn inline_composite_call(
    line_no: usize,
    callee_name: &str,
    args: &[String],
    expected_ret_ty: &ValueType,
    ctx: &mut LowerCtx<'_>,
    caller_scope: &ScopeState,
    out: &mut Vec<String>,
) -> Result<Vec<String>, FrontendError> {
    let Some((callee_fn, callee_ret_ty)) = ctx.composite_ret_fns.get(callee_name).cloned() else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructFieldError,
            line_no,
            format!(
                "`call {callee_name}` does not return composite type `{}`",
                expected_ret_ty.display_name()
            ),
        ));
    };
    if &callee_ret_ty != expected_ret_ty {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructFieldError,
            line_no,
            format!(
                "callee `{callee_name}` returns `{}`, expected `{}`",
                callee_ret_ty.display_name(),
                expected_ret_ty.display_name()
            ),
        ));
    }
    if args.len() != callee_fn.header.params.len() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructFieldError,
            line_no,
            format!(
                "callee `{callee_name}` expects {} argument(s), got {}",
                callee_fn.header.params.len(),
                args.len()
            ),
        ));
    }
    if ctx.inlining_stack.contains(&callee_name.to_string())
        || ctx.inlining_stack.len() >= MAX_INLINE_DEPTH
    {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructDefinitionError,
            line_no,
            format!(
                "recursive call to value-returning helper `{callee_name}` cannot be flattened without heap allocation"
            ),
        ));
    }

    // Bind callee parameters into a fresh isolated `callee_scope`.
    let mut callee_scope = ScopeState::default();
    for ((preg, raw_pty), arg_tok) in callee_fn.header.params.iter().zip(args.iter()) {
        let pty = canonicalize_type_str(raw_pty);
        if let Some(pvt) = parse_value_type_ctx(&pty, line_no, ctx)?.filter(ValueType::is_composite)
        {
            let mut arg_leaves = Vec::new();
            append_arg_leaves(
                line_no,
                &format!("call `{callee_name}` parameter `{preg}`"),
                arg_tok,
                &pvt,
                caller_scope,
                &mut arg_leaves,
            )?;
            let leaf_types = ctx.flatten_leaves(&pvt, line_no)?;
            // Snapshot parameter leaves into immutable SSA registers for clean value semantics.
            let mut snap_regs = Vec::with_capacity(arg_leaves.len());
            for (lt, al) in leaf_types.iter().zip(arg_leaves) {
                let sr = ctx.alloc_reg("ip");
                out.push(format!("{sr}:{} = const {al}", lt.type_name()));
                snap_regs.push(sr);
            }
            callee_scope.composites.insert(
                preg.clone(),
                CompositeBinding {
                    ty: pvt,
                    leaf_regs: snap_regs,
                    leaf_types,
                    is_mut: false,
                },
            );
        } else if arg_tok.starts_with('%') {
            let mapped = caller_scope.remap(arg_tok);
            callee_scope.remaps.insert(preg.clone(), mapped.clone());
            callee_scope.scalar_types.insert(preg.clone(), pty.clone());
            callee_scope.scalar_types.insert(mapped, pty);
        } else {
            // Materialize scalar literal argument into a fresh SSA binding.
            let lr = ctx.alloc_reg("ip");
            out.push(format!("{lr}:{pty} = const {arg_tok}"));
            callee_scope.remaps.insert(preg.clone(), lr.clone());
            callee_scope.scalar_types.insert(preg.clone(), pty.clone());
            callee_scope.scalar_types.insert(lr, pty);
        }
    }

    // Allocate mutable `var` result slots initialized to zero values.
    let ret_leaves = ctx.flatten_leaves(&callee_ret_ty, line_no)?;
    let mut ret_slots = Vec::with_capacity(ret_leaves.len());
    for lt in &ret_leaves {
        let z = ctx.emit_zero_leaf_expr(lt, out)?;
        let slot = ctx.alloc_reg("ir");
        out.push(format!("var {slot}:{} = {z}", lt.type_name()));
        ret_slots.push(slot);
    }

    let done_flag = if body_has_non_tail_ret(&callee_fn.body) {
        let d = ctx.alloc_reg("id");
        out.push(format!("var {d}:bool = false"));
        Some(d)
    } else {
        None
    };

    let target = InlineRetTarget {
        ret_ty: callee_ret_ty,
        ret_slots: ret_slots.clone(),
        done_flag,
    };

    ctx.inlining_stack.push(callee_name.to_string());
    let mut bidx = 0usize;
    let lower_res = lower_stmts(
        &callee_fn.body,
        &mut bidx,
        ctx,
        &mut callee_scope,
        out,
        false,
        Some(&target),
        0,
        true,
    );
    ctx.inlining_stack.pop();
    lower_res?;

    Ok(ret_slots)
}

fn body_has_non_tail_ret(body: &[(usize, Vec<String>)]) -> bool {
    let mut idx = 0usize;
    check_non_tail_ret(body, &mut idx, false, false)
}

fn check_non_tail_ret(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    in_loop: bool,
    stop_on_block_end: bool,
) -> bool {
    let mut saw_ret_in_seq = false;
    while *idx < stmts.len() {
        let head = stmts[*idx].1[0].as_str();
        if stop_on_block_end && matches!(head, "end" | "else_br" | "case") {
            return false;
        }
        if saw_ret_in_seq {
            return true;
        }
        match head {
            "ret" => {
                if in_loop {
                    return true;
                }
                saw_ret_in_seq = true;
                *idx += 1;
            }
            "if_cond" => {
                let if_start = *idx;
                *idx += 1;
                if check_non_tail_ret(stmts, idx, in_loop, true) {
                    return true;
                }
                if *idx < stmts.len() && stmts[*idx].1[0] == "else_br" {
                    *idx += 1;
                    if check_non_tail_ret(stmts, idx, in_loop, true) {
                        return true;
                    }
                }
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    *idx += 1;
                }
                if block_contains_ret_in_range(stmts, if_start, *idx)
                    && *idx < stmts.len()
                    && !(stop_on_block_end
                        && matches!(stmts[*idx].1[0].as_str(), "end" | "else_br" | "case"))
                {
                    return true;
                }
            }
            "for_range" | "par_for" | "while_lt" => {
                *idx += 1;
                if check_non_tail_ret(stmts, idx, true, true) {
                    return true;
                }
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    *idx += 1;
                }
            }
            "match" => {
                let match_start = *idx;
                *idx += 1;
                while *idx < stmts.len() {
                    let ch = stmts[*idx].1[0].as_str();
                    if ch == "end" {
                        *idx += 1;
                        break;
                    }
                    if ch == "case" {
                        *idx += 1;
                        if check_non_tail_ret(stmts, idx, in_loop, true) {
                            return true;
                        }
                    } else {
                        *idx += 1;
                    }
                }
                if block_contains_ret_in_range(stmts, match_start, *idx)
                    && *idx < stmts.len()
                    && !(stop_on_block_end
                        && matches!(stmts[*idx].1[0].as_str(), "end" | "else_br" | "case"))
                {
                    return true;
                }
            }
            _ => {
                *idx += 1;
            }
        }
    }
    false
}

fn block_contains_ret_in_range(
    stmts: &[(usize, Vec<String>)],
    start_idx: usize,
    end_idx: usize,
) -> bool {
    let end = end_idx.min(stmts.len());
    let start = start_idx.min(end);
    stmts[start..end]
        .iter()
        .any(|(_, t)| t.first().map(String::as_str) == Some("ret"))
}

fn lower_value_call(
    line_no: usize,
    dst_reg: &str,
    dst_ty: &str,
    rhs: &[String],
    ctx: &LowerCtx<'_>,
    scope: &ScopeState,
) -> Result<String, FrontendError> {
    if rhs.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "`call` requires callee name",
        ));
    }
    let callee = &rhs[1];
    let expanded = expand_call_args(line_no, callee, &rhs[2..], ctx, scope)?;
    let arg_str = expanded.join(" ");
    let sp = if arg_str.is_empty() { "" } else { " " };
    Ok(format!("{dst_reg}:{dst_ty} = call {callee}{sp}{arg_str}"))
}

fn lower_standalone_call(
    line_no: usize,
    toks: &[String],
    ctx: &LowerCtx<'_>,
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
    ctx: &LowerCtx<'_>,
    scope: &ScopeState,
) -> Result<Vec<String>, FrontendError> {
    let param_tys = ctx.fn_param_types.get(callee);
    let mut expanded = Vec::with_capacity(args.len());
    for (i, arg) in args.iter().enumerate() {
        let exp_comp = match param_tys.and_then(|pt| pt.get(i)) {
            Some(pty) => parse_value_type_ctx(pty, line_no, ctx)?.filter(ValueType::is_composite),
            None => None,
        };
        if let Some(comp_vt) = exp_comp {
            append_arg_leaves(
                line_no,
                &format!("argument #{i} to `{callee}`"),
                arg,
                &comp_vt,
                scope,
                &mut expanded,
            )?;
        } else {
            if scope.composites.contains_key(arg) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructFieldError,
                    line_no,
                    format!(
                        "argument #{i} (`{arg}`) is a composite value, but parameter #{i} of `{callee}` does not expect that composite type"
                    ),
                ));
            }
            expanded.push(scope.remap(arg));
        }
    }
    Ok(expanded)
}

fn expand_enum_make_rhs(
    line_no: usize,
    rhs: &[String],
    ctx: &LowerCtx<'_>,
    scope: &ScopeState,
) -> Result<String, FrontendError> {
    if rhs.len() < 2 {
        return Ok(rhs.join(" "));
    }
    let target = &rhs[1];
    let Some((enum_name, variant_spec)) = target.split_once("::") else {
        return Ok(rhs.join(" "));
    };
    let (vname, raw_args): (&str, Vec<String>) = if let Some(open) = variant_spec.find('(') {
        if !variant_spec.ends_with(')') || rhs.len() != 2 {
            return Ok(rhs.join(" "));
        }
        let inner = variant_spec[open + 1..variant_spec.len() - 1].trim();
        let args = if inner.is_empty() {
            Vec::new()
        } else {
            split_top_level_commas(inner)
                .into_iter()
                .map(|s| s.trim().to_string())
                .collect()
        };
        (&variant_spec[..open], args)
    } else {
        (variant_spec, rhs[2..].to_vec())
    };

    let Some(vinfo) = ctx.enums.get(enum_name).and_then(|e| e.variant(vname)) else {
        // Let `enums.rs` emit its exact unknown enum / variant error.
        let mut mapped = vec!["enum_make".to_string(), format!("{enum_name}::{vname}")];
        for a in raw_args {
            mapped.push(scope.remap(&a));
        }
        return Ok(mapped.join(" "));
    };

    if raw_args.len() != vinfo.orig_fields.len() {
        // Let `enums.rs` report exact payload arity mismatch.
        let mut mapped = vec!["enum_make".to_string(), format!("{enum_name}::{vname}")];
        for a in raw_args {
            mapped.push(scope.remap(&a));
        }
        return Ok(mapped.join(" "));
    }

    let mut expanded_args = Vec::new();
    for (arg, fvt) in raw_args.iter().zip(vinfo.orig_fields.iter()) {
        if fvt.is_composite() {
            append_arg_leaves(
                line_no,
                &format!("`enum_make {enum_name}::{vname}`"),
                arg,
                fvt,
                scope,
                &mut expanded_args,
            )?;
        } else {
            expanded_args.push(scope.remap(arg));
        }
    }

    let sp = if expanded_args.is_empty() { "" } else { " " };
    Ok(format!(
        "enum_make {enum_name}::{vname}{sp}{}",
        expanded_args.join(" ")
    ))
}

fn parse_signed_int(tok: &str) -> Option<i128> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        i128::from_str_radix(hex, 16).ok()
    } else if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
        tok.parse::<i128>().ok()
    } else {
        None
    }
}
