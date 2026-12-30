//! Compile-Time Monomorphized Generics (`<T>`) for the Noesis `!N2` Frontend.
//!
//! Zero runtime dispatch, zero boxing, zero vtables:
//! - Generic functions (`fn max_val<T:Ord> (%0:T %1:T) -> T`, `fn slice_sum<T:Num> ...`,
//!   `fn swap_idx<T> ...`) with explicit trait-like scalar constraints:
//!   - `Ord`: numeric scalars (`i8..i64`, `u8..u64`, `usize`, `f32`, `f64`)
//!   - `Eq`: all scalars including `bool`
//!   - `Num`: integers + `usize` + floats
//!   - `Int`: integers + `usize`
//!   - `Float`: `f32`, `f64`
//!   - unconstrained `T`: any scalar type
//! - Generic columnar SoA schemas (`schema Pair<K, V> first:K second:V end`) usable in
//!   `soa_ro<Pair<u64, f32>>` / `soa_mut<Pair<u64, f32>>`, canonically mangled to
//!   `Pair__u64__f32` and deduplicated.
//! - Transitive, worklist-driven call-site specialization (`call max_val<f32> %a %b` ->
//!   `max_val__f32`), deduplicated across all call sites.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crate::sys::ast::{is_valid_ident, ScalarType};
use crate::sys::frontend::{
    canonicalize_type_str, is_closure_opener, lex_frontend_lines, mangle_type_ident,
    parse_fn_header, parse_fn_ptr_type, split_array_type, split_generic_angle,
    split_top_level_commas, tokenize_frontend_line, FrontendError, FrontendErrorKind,
    ParsedFnHeader,
};

const MAX_MONOMORPH_INSTANTIATIONS: usize = 1024;

/// Explicit compile-time scalar constraint on a generic type parameter (`<T:Ord>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeConstraint {
    /// Unconstrained scalar type (`<T>`).
    Any,
    /// Equality-comparable scalar (`i8..i64`, `u8..u64`, `usize`, `f32`, `f64`, `bool`).
    Eq,
    /// Ordered numeric scalar (`i8..i64`, `u8..u64`, `usize`, `f32`, `f64`; excludes `bool`).
    Ord,
    /// Numeric arithmetic scalar (integers, `usize`, floats; excludes `bool`).
    Num,
    /// Integer scalar (`i8..i64`, `u8..u64`, `usize`).
    Int,
    /// Floating-point scalar (`f32`, `f64`).
    Float,
}

impl TypeConstraint {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "Any" => Some(Self::Any),
            "Eq" => Some(Self::Eq),
            "Ord" => Some(Self::Ord),
            "Num" => Some(Self::Num),
            "Int" => Some(Self::Int),
            "Float" => Some(Self::Float),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Any => "Any",
            Self::Eq => "Eq",
            Self::Ord => "Ord",
            Self::Num => "Num",
            Self::Int => "Int",
            Self::Float => "Float",
        }
    }

    pub fn satisfies(self, ty: ScalarType) -> bool {
        match self {
            Self::Any | Self::Eq => true,
            Self::Ord | Self::Num => ty.is_numeric(),
            Self::Int => ty.is_integer(),
            Self::Float => ty.is_float(),
        }
    }
}

/// Canonically mangles a generic function or schema name with its concrete scalar type arguments,
/// e.g. `mangle_generic_name("Pair", &[ScalarType::U64, ScalarType::F32]) == "Pair__u64__f32"`.
pub fn mangle_generic_name(base: &str, args: &[ScalarType]) -> String {
    let mut out = String::from(base);
    for arg in args {
        out.push_str("__");
        out.push_str(arg.name());
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParamBound {
    Scalar(TypeConstraint),
    Interface(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeArg {
    Scalar(ScalarType),
    Named(String),
}

impl TypeArg {
    fn as_scalar(&self) -> Option<ScalarType> {
        match self {
            Self::Scalar(s) => Some(*s),
            Self::Named(_) => None,
        }
    }

    fn type_name(&self) -> String {
        match self {
            Self::Scalar(s) => s.name().to_string(),
            Self::Named(n) => n.clone(),
        }
    }

    fn mangle_part(&self) -> String {
        match self {
            Self::Scalar(s) => s.name().to_string(),
            Self::Named(n) => mangle_type_ident(n),
        }
    }
}

fn mangle_type_args(base: &str, args: &[TypeArg]) -> String {
    let mut out = String::from(base);
    for arg in args {
        out.push_str("__");
        out.push_str(&arg.mangle_part());
    }
    out
}

#[derive(Debug, Clone)]
struct TypeParam {
    name: String,
    bounds: Vec<ParamBound>,
}

#[derive(Debug, Clone)]
struct SchemaItem {
    name: String,
    type_params: Vec<TypeParam>,
    fields: Vec<(String, String)>,
    line: usize,
}

#[derive(Debug, Clone)]
struct RawFnParsed {
    name: String,
    raw_tp_spec: Option<String>,
    header: ParsedFnHeader,
    body: Vec<(usize, Vec<String>)>,
    line: usize,
}

#[derive(Debug, Clone)]
struct FnItem {
    name: String,
    type_params: Vec<TypeParam>,
    header: ParsedFnHeader,
    body: Vec<(usize, Vec<String>)>,
    line: usize,
}

#[derive(Debug, Clone)]
struct ImplBlock {
    interface_name: String,
    concrete_ty: String,
    methods: Vec<FnItem>,
}

/// Monomorphizes all generic functions (including interface-bounded `<S:Interface>`) and generic
/// schemas in `src`, returning extended `!N2` source with zero remaining generic templates.
pub fn monomorphize_source(src: &str) -> Result<String, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            lines.first().map_or(1, |x| x.0),
            "expected `!N2` header on first active line",
        ));
    }

    let mut cells: Vec<String> = Vec::new();
    let mut concrete_schemas: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut generic_schemas: BTreeMap<String, SchemaItem> = BTreeMap::new();
    let mut concrete_schema_order: Vec<String> = Vec::new();
    let mut enums: Vec<Vec<String>> = Vec::new();
    let mut structs: Vec<Vec<String>> = Vec::new();
    let mut interface_blocks: Vec<Vec<String>> = Vec::new();
    let mut interfaces: BTreeMap<String, HashSet<String>> = BTreeMap::new();
    let mut impl_blocks: Vec<ImplBlock> = Vec::new();
    let mut impl_pairs: HashSet<(String, String)> = HashSet::new();
    let mut known_named_types: HashSet<String> = HashSet::new();
    let mut raw_fns: Vec<RawFnParsed> = Vec::new();

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if toks[0].starts_with('~') {
            cells.push(toks.join(" "));
            pos += 1;
        } else if toks[0] == "schema" {
            let item = parse_schema_def(&lines, &mut pos)?;
            if item.type_params.is_empty() {
                if concrete_schemas.contains_key(&item.name)
                    || generic_schemas.contains_key(&item.name)
                {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::DuplicateSymbol,
                        item.line,
                        format!("duplicate schema `{}`", item.name),
                    ));
                }
                concrete_schema_order.push(item.name.clone());
                concrete_schemas.insert(item.name, item.fields);
            } else {
                if concrete_schemas.contains_key(&item.name)
                    || generic_schemas.contains_key(&item.name)
                {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::DuplicateSymbol,
                        item.line,
                        format!("duplicate schema `{}`", item.name),
                    ));
                }
                let tp_names: HashSet<&str> =
                    item.type_params.iter().map(|t| t.name.as_str()).collect();
                for (fname, fty) in &item.fields {
                    if ScalarType::parse(fty).is_none() && !tp_names.contains(fty.as_str()) {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::UnknownTypeParam,
                            item.line,
                            format!(
                                "unknown type `{fty}` on field `{fname}` of generic schema `{}`",
                                item.name
                            ),
                        ));
                    }
                }
                generic_schemas.insert(item.name.clone(), item);
            }
        } else if toks[0] == "enum" {
            if toks.len() >= 2 {
                known_named_types.insert(toks[1].to_string());
            }
            let mut elines = Vec::new();
            if toks.len() >= 4 && toks[2] == "{" && toks.last() == Some(&"}") {
                elines.push(format!("enum {}", toks[1]));
                for &v in &toks[3..toks.len() - 1] {
                    let cleaned = v.trim_end_matches(',').trim();
                    if !cleaned.is_empty() {
                        elines.push(format!("  {cleaned}"));
                    }
                }
                elines.push("end".to_string());
                pos += 1;
            } else {
                let brace_mode = toks.len() == 3 && toks[2] == "{";
                let term = if brace_mode { "}" } else { "end" };
                elines.push(format!("enum {}", toks[1]));
                pos += 1;
                let mut closed = false;
                while pos < lines.len() {
                    let (_, ref vt) = lines[pos];
                    pos += 1;
                    if vt[0] == term {
                        elines.push("end".to_string());
                        closed = true;
                        break;
                    }
                    elines.push(format!("  {}", vt.join(" ")));
                }
                if !closed {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::EnumDefinitionError,
                        line_no,
                        format!("unclosed enum `{}`", toks[1]),
                    ));
                }
            }
            enums.push(elines);
        } else if toks[0] == "struct" {
            if toks.len() < 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    line_no,
                    "expected `struct <Name>`",
                ));
            }
            let sname = toks[1].to_string();
            known_named_types.insert(sname.clone());
            let mut slines = Vec::new();
            if toks.len() > 2 && toks.last() == Some(&"end") {
                slines.push(format!("struct {sname}"));
                for &f in &toks[2..toks.len() - 1] {
                    slines.push(format!("  {f}"));
                }
                slines.push("end".to_string());
                pos += 1;
            } else {
                slines.push(toks.join(" "));
                pos += 1;
                let mut closed = false;
                while pos < lines.len() {
                    let (_, ref st) = lines[pos];
                    pos += 1;
                    if st[0] == "end" {
                        slines.push("end".to_string());
                        closed = true;
                        break;
                    }
                    slines.push(format!("  {}", st.join(" ")));
                }
                if !closed {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::StructDefinitionError,
                        line_no,
                        format!("unclosed struct `{sname}` (missing `end`)"),
                    ));
                }
            }
            structs.push(slines);
        } else if toks[0] == "interface" {
            if toks.len() != 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    line_no,
                    "syntax: `interface <Name>` ... `end`",
                ));
            }
            let iname = toks[1].to_string();
            let mut ilines = vec![toks.join(" ")];
            let mut mnames = HashSet::new();
            pos += 1;
            let mut closed = false;
            while pos < lines.len() {
                let (ml, ref mt) = lines[pos];
                pos += 1;
                if mt[0] == "end" {
                    ilines.push("end".to_string());
                    closed = true;
                    break;
                }
                if mt[0] == "fn" {
                    let hdr = parse_fn_header(ml, mt)?;
                    mnames.insert(hdr.name_spec);
                }
                ilines.push(format!("  {}", mt.join(" ")));
            }
            if !closed {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    line_no,
                    format!("unclosed interface `{iname}` (missing `end`)"),
                ));
            }
            interfaces.insert(iname, mnames);
            interface_blocks.push(ilines);
        } else if toks[0] == "impl" {
            if toks.len() != 4 || toks[2] != "for" {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    line_no,
                    "syntax: `impl <Interface> for <ConcreteType>` ... `end`",
                ));
            }
            let iface_name = toks[1].to_string();
            let concrete_ty = canonicalize_type_str(toks[3]);
            impl_pairs.insert((iface_name.clone(), concrete_ty.clone()));
            pos += 1;
            let mut methods = Vec::new();
            let mut closed = false;
            while pos < lines.len() {
                let (ml, ref mt) = lines[pos];
                if mt[0] == "end" {
                    pos += 1;
                    closed = true;
                    break;
                }
                if mt[0] != "fn" {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::InterfaceViolation,
                        ml,
                        format!(
                            "expected `fn` method or `end` inside `impl`, found `{}`",
                            mt[0]
                        ),
                    ));
                }
                let raw_m = parse_raw_fn_def(&lines, &mut pos)?;
                methods.push(FnItem {
                    name: raw_m.name,
                    type_params: Vec::new(),
                    header: raw_m.header,
                    body: raw_m.body,
                    line: raw_m.line,
                });
            }
            if !closed {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    line_no,
                    format!("unclosed `impl {iface_name} for {concrete_ty}` (missing `end`)"),
                ));
            }
            impl_blocks.push(ImplBlock {
                interface_name: iface_name,
                concrete_ty,
                methods,
            });
        } else if toks[0] == "fn" {
            raw_fns.push(parse_raw_fn_def(&lines, &mut pos)?);
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{}`", toks[0]),
            ));
        }
    }

    // Resolve generic type parameters on functions now that all `interface`s are known.
    let mut concrete_fns: Vec<FnItem> = Vec::new();
    let mut generic_fns: BTreeMap<String, FnItem> = BTreeMap::new();
    let mut concrete_fn_names: HashSet<String> = HashSet::new();

    for raw in raw_fns {
        let type_params = match raw.raw_tp_spec {
            Some(ref tp_raw) => parse_type_params(raw.line, tp_raw, &interfaces)?,
            None => Vec::new(),
        };
        let item = FnItem {
            name: raw.name,
            type_params,
            header: raw.header,
            body: raw.body,
            line: raw.line,
        };
        if item.type_params.is_empty() {
            if concrete_fn_names.contains(&item.name) || generic_fns.contains_key(&item.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::DuplicateSymbol,
                    item.line,
                    format!("duplicate function `{}`", item.name),
                ));
            }
            concrete_fn_names.insert(item.name.clone());
            concrete_fns.push(item);
        } else {
            if concrete_fn_names.contains(&item.name) || generic_fns.contains_key(&item.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::DuplicateSymbol,
                    item.line,
                    format!("duplicate function `{}`", item.name),
                ));
            }
            generic_fns.insert(item.name.clone(), item);
        }
    }

    let mut ctx = MonoContext {
        concrete_schemas: &concrete_schemas,
        generic_schemas: &generic_schemas,
        generic_fns: &generic_fns,
        concrete_fn_names: &concrete_fn_names,
        interfaces: &interfaces,
        impl_pairs: &impl_pairs,
        known_named_types: &known_named_types,
        instantiated_schemas: BTreeMap::new(),
        instantiated_schema_order: Vec::new(),
        queued_fn_keys: HashSet::new(),
        fn_worklist: VecDeque::new(),
        total_instantiations: 0,
    };

    let empty_subst: HashMap<String, TypeArg> = HashMap::new();
    let mut emitted_impls: Vec<String> = Vec::new();
    for imp in &impl_blocks {
        let mut s = format!("impl {} for {}\n", imp.interface_name, imp.concrete_ty);
        for m in &imp.methods {
            let rendered = ctx.instantiate_fn(m, &m.name, &empty_subst)?;
            for line in rendered.lines() {
                s.push_str("  ");
                s.push_str(line);
                s.push('\n');
            }
        }
        s.push_str("end\n");
        emitted_impls.push(s);
    }

    let mut emitted_fns: Vec<String> = Vec::new();
    for cf in &concrete_fns {
        let rendered = ctx.instantiate_fn(cf, &cf.name, &empty_subst)?;
        emitted_fns.push(rendered);
    }

    // Drain the worklist for transitive generic calls (`fn a<T>` calling `fn b<T>`).
    let mut mono_fns: Vec<String> = Vec::new();
    while let Some((base_name, type_args, call_line)) = ctx.fn_worklist.pop_front() {
        let template = &ctx.generic_fns[&base_name];
        let mangled = mangle_type_args(&base_name, &type_args);
        if concrete_fn_names.contains(&mangled) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::DuplicateSymbol,
                call_line,
                format!(
                    "monomorphized function `{mangled}` collides with an existing concrete function"
                ),
            ));
        }
        let mut subst = HashMap::with_capacity(template.type_params.len());
        for (tp, ty) in template.type_params.iter().zip(type_args.iter()) {
            subst.insert(tp.name.clone(), ty.clone());
        }
        let rendered = ctx.instantiate_fn(template, &mangled, &subst)?;
        mono_fns.push(rendered);
    }

    let mut out = String::new();
    out.push_str("!N2\n");
    for c in cells {
        out.push_str(&c);
        out.push('\n');
    }
    for name in &concrete_schema_order {
        emit_schema(&mut out, name, &concrete_schemas[name]);
    }
    for name in &ctx.instantiated_schema_order {
        emit_schema(&mut out, name, &ctx.instantiated_schemas[name]);
    }
    for e in enums {
        for line in e {
            out.push_str(&line);
            out.push('\n');
        }
        out.push('\n');
    }
    for st in structs {
        for line in st {
            out.push_str(&line);
            out.push('\n');
        }
        out.push('\n');
    }
    for ib in interface_blocks {
        for line in ib {
            out.push_str(&line);
            out.push('\n');
        }
        out.push('\n');
    }
    for imp in emitted_impls {
        out.push_str(&imp);
        out.push('\n');
    }
    for f in mono_fns {
        out.push_str(&f);
        out.push('\n');
    }
    for f in emitted_fns {
        out.push_str(&f);
        out.push('\n');
    }
    Ok(out)
}

fn emit_schema(out: &mut String, name: &str, fields: &[(String, String)]) {
    out.push_str(&format!("schema {name}\n"));
    for (fname, fty) in fields {
        out.push_str(&format!("  {fname}:{fty}\n"));
    }
    out.push_str("end\n\n");
}

fn parse_type_params(
    line_no: usize,
    raw: &str,
    interfaces: &BTreeMap<String, HashSet<String>>,
) -> Result<Vec<TypeParam>, FrontendError> {
    let parts = split_top_level_commas(raw);
    if parts.is_empty() || parts.iter().any(|p| p.is_empty()) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("empty generic type parameter list `<{raw}>`"),
        ));
    }
    let mut out = Vec::with_capacity(parts.len());
    let mut seen = HashSet::new();
    for part in parts {
        let (pname, bounds) = match part.split_once(':') {
            Some((name_s, cons_s)) => {
                let name = name_s.trim();
                let mut bs = Vec::new();
                for c_part in cons_s.split('+') {
                    let c_trimmed = c_part.trim();
                    if let Some(c) = TypeConstraint::parse(c_trimmed) {
                        bs.push(ParamBound::Scalar(c));
                    } else if interfaces.contains_key(c_trimmed) {
                        bs.push(ParamBound::Interface(c_trimmed.to_string()));
                    } else {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line_no,
                            format!(
                                "unknown generic constraint `{c_trimmed}` on `{name}` (supported: Ord, Eq, Num, Int, Float, or a declared interface)"
                            ),
                        ));
                    }
                }
                (name, bs)
            }
            None => (part.trim(), vec![ParamBound::Scalar(TypeConstraint::Any)]),
        };
        if !is_valid_ident(pname)
            || ScalarType::parse(pname).is_some()
            || matches!(pname, "void" | "arena" | "str")
        {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("invalid generic type parameter name `{pname}`"),
            ));
        }
        if !seen.insert(pname.to_string()) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::DuplicateSymbol,
                line_no,
                format!("duplicate generic type parameter `{pname}`"),
            ));
        }
        out.push(TypeParam {
            name: pname.to_string(),
            bounds,
        });
    }
    Ok(out)
}

fn parse_schema_def(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<SchemaItem, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "expected `schema <Name>[<K, V>]`",
        ));
    }
    let empty_ifaces = BTreeMap::new();
    let (name, type_params) = match split_generic_angle(toks[1]) {
        Some((base, tp_raw)) => (
            base.to_string(),
            parse_type_params(line_no, tp_raw, &empty_ifaces)?,
        ),
        None => (toks[1].to_string(), Vec::new()),
    };
    if !is_valid_ident(&name) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("invalid schema identifier `{name}`"),
        ));
    }

    let mut fields = Vec::new();
    if toks.len() > 2 && toks.last() == Some(&"end") {
        for &ft in &toks[2..toks.len() - 1] {
            let (fnm, fty) = ft.split_once(':').ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    format!("schema `{name}` field `{ft}` must have form `<field>:<type>`"),
                )
            })?;
            fields.push((fnm.to_string(), fty.to_string()));
        }
        *pos += 1;
        if fields.is_empty() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("schema `{name}` must declare at least one field"),
            ));
        }
        return Ok(SchemaItem {
            name,
            type_params,
            fields,
            line: line_no,
        });
    }

    if toks.len() != 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "invalid `schema` declaration header",
        ));
    }

    *pos += 1;
    while *pos < lines.len() {
        let (fl, ref ft) = lines[*pos];
        if ft[0] == "end" {
            *pos += 1;
            if fields.is_empty() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    format!("schema `{name}` must declare at least one field"),
                ));
            }
            return Ok(SchemaItem {
                name,
                type_params,
                fields,
                line: line_no,
            });
        }
        if ft.len() != 1 {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                fl,
                format!("schema `{name}` field must have form `<field>:<type>`"),
            ));
        }
        let (fnm, fty) = ft[0].split_once(':').ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::ParseError,
                fl,
                format!(
                    "schema `{name}` field `{}` must have form `<field>:<type>`",
                    ft[0]
                ),
            )
        })?;
        fields.push((fnm.to_string(), fty.to_string()));
        *pos += 1;
    }

    Err(FrontendError::at_line(
        FrontendErrorKind::ParseError,
        line_no,
        format!("unclosed schema `{name}` (missing `end`)"),
    ))
}

fn parse_raw_fn_def(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<RawFnParsed, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    let header = parse_fn_header(line_no, toks)?;
    let (name, raw_tp_spec) = match split_generic_angle(&header.name_spec) {
        Some((base, tp_raw)) => (base.to_string(), Some(tp_raw.to_string())),
        None => (header.name_spec.clone(), None),
    };
    if !is_valid_ident(&name) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("invalid function identifier `{name}`"),
        ));
    }

    *pos += 1;
    let mut depth = 0usize;
    let mut body = Vec::new();
    while *pos < lines.len() {
        let (bl, ref bt) = lines[*pos];
        if bt[0] == "end" {
            if depth == 0 {
                *pos += 1;
                return Ok(RawFnParsed {
                    name,
                    raw_tp_spec,
                    header,
                    body,
                    line: line_no,
                });
            }
            depth -= 1;
        } else if matches!(
            bt[0],
            "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
        ) || is_closure_opener(bt)
        {
            depth += 1;
        }
        body.push((bl, bt.iter().map(|s| (*s).to_string()).collect()));
        *pos += 1;
    }

    Err(FrontendError::at_line(
        FrontendErrorKind::ParseError,
        line_no,
        format!("unclosed function `{name}` (missing `end`)"),
    ))
}

struct MonoContext<'a> {
    concrete_schemas: &'a BTreeMap<String, Vec<(String, String)>>,
    generic_schemas: &'a BTreeMap<String, SchemaItem>,
    generic_fns: &'a BTreeMap<String, FnItem>,
    concrete_fn_names: &'a HashSet<String>,
    interfaces: &'a BTreeMap<String, HashSet<String>>,
    impl_pairs: &'a HashSet<(String, String)>,
    known_named_types: &'a HashSet<String>,
    instantiated_schemas: BTreeMap<String, Vec<(String, String)>>,
    instantiated_schema_order: Vec<String>,
    queued_fn_keys: HashSet<String>,
    fn_worklist: VecDeque<(String, Vec<TypeArg>, usize)>,
    total_instantiations: usize,
}

impl<'a> MonoContext<'a> {
    fn resolve_scalar_arg(
        &self,
        raw: &str,
        subst: &HashMap<String, TypeArg>,
        line_no: usize,
    ) -> Result<ScalarType, FrontendError> {
        let trimmed = raw.trim();
        if let Some(arg) = subst.get(trimmed) {
            return arg.as_scalar().ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::ConstraintViolation,
                    line_no,
                    format!(
                        "type argument `{}` is not a scalar type (required in this scalar context)",
                        arg.type_name()
                    ),
                )
            });
        }
        ScalarType::parse(trimmed).ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::UnknownTypeParam,
                line_no,
                format!(
                    "type argument `{trimmed}` is not a valid scalar type or bound type parameter"
                ),
            )
        })
    }

    fn resolve_type_arg(
        &mut self,
        raw: &str,
        subst: &HashMap<String, TypeArg>,
        line_no: usize,
    ) -> Result<TypeArg, FrontendError> {
        let trimmed = raw.trim();
        if let Some(arg) = subst.get(trimmed) {
            return Ok(arg.clone());
        }
        if let Some(s) = ScalarType::parse(trimmed) {
            return Ok(TypeArg::Scalar(s));
        }
        if split_array_type(trimmed).is_some() {
            let sub = self.substitute_type(trimmed, subst, line_no)?;
            return Ok(TypeArg::Named(canonicalize_type_str(&sub)));
        }
        if self.known_named_types.contains(trimmed) {
            return Ok(TypeArg::Named(trimmed.to_string()));
        }
        Err(FrontendError::at_line(
            FrontendErrorKind::UnknownTypeParam,
            line_no,
            format!("type argument `{trimmed}` is not a valid scalar, struct, enum, or bound type parameter"),
        ))
    }

    fn verify_constraints(
        &self,
        item_kind: &str,
        item_name: &str,
        params: &[TypeParam],
        args: &[TypeArg],
        line_no: usize,
    ) -> Result<(), FrontendError> {
        if params.len() != args.len() {
            return Err(FrontendError::at_line(
                FrontendErrorKind::GenericArityMismatch,
                line_no,
                format!(
                    "generic {item_kind} `{item_name}` expects {} type argument(s), got {}",
                    params.len(),
                    args.len()
                ),
            ));
        }
        for (tp, concrete) in params.iter().zip(args.iter()) {
            for bound in &tp.bounds {
                match bound {
                    ParamBound::Scalar(c) => match concrete {
                        TypeArg::Scalar(s) => {
                            if !c.satisfies(*s) {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::ConstraintViolation,
                                    line_no,
                                    format!(
                                        "type `{}` does not satisfy constraint `{}` for parameter `{}` of {item_kind} `{item_name}`",
                                        s.name(),
                                        c.name(),
                                        tp.name
                                    ),
                                ));
                            }
                        }
                        TypeArg::Named(n) => {
                            if *c != TypeConstraint::Any {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::ConstraintViolation,
                                    line_no,
                                    format!(
                                        "type `{n}` does not satisfy scalar constraint `{}` for parameter `{}` of {item_kind} `{item_name}`",
                                        c.name(),
                                        tp.name
                                    ),
                                ));
                            }
                        }
                    },
                    ParamBound::Interface(iface) => {
                        let cname = canonicalize_type_str(&concrete.type_name());
                        if !self.impl_pairs.contains(&(iface.clone(), cname.clone())) {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ConstraintViolation,
                                line_no,
                                format!(
                                    "type `{cname}` does not implement interface `{iface}` required by parameter `{}` of {item_kind} `{item_name}`",
                                    tp.name
                                ),
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn instantiate_schema_ref(
        &mut self,
        schema_ref: &str,
        subst: &HashMap<String, TypeArg>,
        line_no: usize,
    ) -> Result<String, FrontendError> {
        if let Some((base, args_raw)) = split_generic_angle(schema_ref) {
            let Some(template) = self.generic_schemas.get(base) else {
                if self.concrete_schemas.contains_key(base) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::GenericArityMismatch,
                        line_no,
                        format!("non-generic schema `{base}` does not accept type arguments"),
                    ));
                }
                return Err(FrontendError::at_line(
                    FrontendErrorKind::UnknownSymbol,
                    line_no,
                    format!("undefined generic schema `{base}`"),
                ));
            };
            let arg_strs = split_top_level_commas(args_raw);
            let mut scalar_args = Vec::with_capacity(arg_strs.len());
            let mut typed_args = Vec::with_capacity(arg_strs.len());
            for a in arg_strs {
                let s = self.resolve_scalar_arg(a, subst, line_no)?;
                scalar_args.push(s);
                typed_args.push(TypeArg::Scalar(s));
            }
            self.verify_constraints("schema", base, &template.type_params, &typed_args, line_no)?;

            let mangled = mangle_generic_name(base, &scalar_args);
            if !self.instantiated_schemas.contains_key(&mangled) {
                let mut schema_subst = HashMap::with_capacity(template.type_params.len());
                for (tp, &ty) in template.type_params.iter().zip(scalar_args.iter()) {
                    schema_subst.insert(tp.name.as_str(), ty);
                }
                let mut concrete_fields = Vec::with_capacity(template.fields.len());
                for (fname, fty) in &template.fields {
                    let resolved = if let Some(&ty) = schema_subst.get(fty.as_str()) {
                        ty.name().to_string()
                    } else {
                        fty.clone()
                    };
                    concrete_fields.push((fname.clone(), resolved));
                }
                self.instantiated_schema_order.push(mangled.clone());
                self.instantiated_schemas
                    .insert(mangled.clone(), concrete_fields);
            }
            Ok(mangled)
        } else {
            if self.generic_schemas.contains_key(schema_ref) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::GenericArityMismatch,
                    line_no,
                    format!("generic schema `{schema_ref}` requires explicit type arguments"),
                ));
            }
            Ok(schema_ref.to_string())
        }
    }

    fn substitute_type(
        &mut self,
        ty: &str,
        subst: &HashMap<String, TypeArg>,
        line_no: usize,
    ) -> Result<String, FrontendError> {
        let t = ty.trim();
        if let Some(concrete) = subst.get(t) {
            return Ok(concrete.type_name());
        }
        if let Some((elem, len)) = split_array_type(t) {
            let new_elem = self.substitute_type(elem, subst, line_no)?;
            return Ok(format!("[{new_elem}; {}]", len.trim()));
        }
        if let Some((params, ret)) = parse_fn_ptr_type(t) {
            let mut new_params = Vec::with_capacity(params.len());
            for p in &params {
                new_params.push(self.substitute_type(p, subst, line_no)?);
            }
            let new_ret = self.substitute_type(&ret, subst, line_no)?;
            return Ok(format!("fn({}) -> {new_ret}", new_params.join(", ")));
        }
        if let Some(inner) = t.strip_prefix("ro<").and_then(|s| s.strip_suffix('>')) {
            let elem = self.resolve_scalar_arg(inner, subst, line_no)?;
            return Ok(format!("ro<{}>", elem.name()));
        }
        if let Some(inner) = t.strip_prefix("mut<").and_then(|s| s.strip_suffix('>')) {
            let elem = self.resolve_scalar_arg(inner, subst, line_no)?;
            return Ok(format!("mut<{}>", elem.name()));
        }
        if let Some(inner) = t.strip_prefix("own<").and_then(|s| s.strip_suffix('>')) {
            let elem = self.resolve_scalar_arg(inner, subst, line_no)?;
            return Ok(format!("own<{}>", elem.name()));
        }
        if let Some(inner) = t.strip_prefix("soa_ro<").and_then(|s| s.strip_suffix('>')) {
            let s = self.instantiate_schema_ref(inner.trim(), subst, line_no)?;
            return Ok(format!("soa_ro<{s}>"));
        }
        if let Some(inner) = t.strip_prefix("soa_mut<").and_then(|s| s.strip_suffix('>')) {
            let s = self.instantiate_schema_ref(inner.trim(), subst, line_no)?;
            return Ok(format!("soa_mut<{s}>"));
        }
        if let Some(inner) = t.strip_prefix("res<").and_then(|s| s.strip_suffix('>')) {
            let parts = split_top_level_commas(inner);
            if parts.len() != 2 {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line_no,
                    format!("invalid `res` type `{t}`"),
                ));
            }
            let ok_ty = self.resolve_scalar_arg(parts[0], subst, line_no)?;
            let err_ty = self.resolve_scalar_arg(parts[1], subst, line_no)?;
            return Ok(format!("res<{}, {}>", ok_ty.name(), err_ty.name()));
        }
        Ok(t.to_string())
    }

    fn resolve_callee(
        &mut self,
        tok: &str,
        first_arg: Option<&str>,
        subst: &HashMap<String, TypeArg>,
        tp_bounds: &HashMap<String, Vec<ParamBound>>,
        reg_tp_map: &HashMap<String, String>,
        line_no: usize,
    ) -> Result<String, FrontendError> {
        // Handle `<TP>::<method>` (e.g. `S::score`) inside generic functions.
        if let Some((qual, method)) = tok.split_once("::") {
            if let Some(concrete) = subst.get(qual) {
                if let Some(bounds) = tp_bounds.get(qual) {
                    for b in bounds {
                        if let ParamBound::Interface(iface) = b {
                            if self
                                .interfaces
                                .get(iface)
                                .is_some_and(|ms| ms.contains(method))
                            {
                                return Ok(format!("{iface}::{method}"));
                            }
                        }
                    }
                }
                return Ok(format!("{}::{method}", concrete.type_name()));
            }
            return Ok(tok.to_string());
        }

        if let Some((base, args_raw)) = split_generic_angle(tok) {
            let Some(template) = self.generic_fns.get(base) else {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::GenericArityMismatch,
                    line_no,
                    format!("function `{base}` is not generic and does not accept type arguments"),
                ));
            };
            let arg_strs = split_top_level_commas(args_raw);
            let mut concrete_args = Vec::with_capacity(arg_strs.len());
            for a in arg_strs {
                concrete_args.push(self.resolve_type_arg(a, subst, line_no)?);
            }
            self.verify_constraints(
                "function",
                base,
                &template.type_params,
                &concrete_args,
                line_no,
            )?;

            let mangled = mangle_type_args(base, &concrete_args);
            if self.queued_fn_keys.insert(mangled.clone()) {
                self.total_instantiations += 1;
                if self.total_instantiations > MAX_MONOMORPH_INSTANTIATIONS {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ConstraintViolation,
                        line_no,
                        format!(
                            "monomorphization instantiation limit ({MAX_MONOMORPH_INSTANTIATIONS}) exceeded"
                        ),
                    ));
                }
                self.fn_worklist
                    .push_back((base.to_string(), concrete_args, line_no));
            }
            Ok(mangled)
        } else {
            if self.generic_fns.contains_key(tok) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::GenericArityMismatch,
                    line_no,
                    format!(
                        "generic function `{tok}` must be called with explicit type arguments (e.g. `call {tok}<f32> ...`)"
                    ),
                ));
            }
            // Support unqualified interface method call `call score %0 %1` when `%0` has a
            // type-parameter type `S:Scorer` and `score` is a method of `Scorer`.
            if !self.concrete_fn_names.contains(tok) {
                if let Some(recv) = first_arg {
                    if let Some(tp_name) = reg_tp_map.get(recv) {
                        if let Some(bounds) = tp_bounds.get(tp_name) {
                            for b in bounds {
                                if let ParamBound::Interface(iface) = b {
                                    if self
                                        .interfaces
                                        .get(iface)
                                        .is_some_and(|ms| ms.contains(tok))
                                    {
                                        return Ok(format!("{iface}::{tok}"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(tok.to_string())
        }
    }

    fn instantiate_fn(
        &mut self,
        f: &FnItem,
        emitted_name: &str,
        subst: &HashMap<String, TypeArg>,
    ) -> Result<String, FrontendError> {
        let tp_bounds: HashMap<String, Vec<ParamBound>> = f
            .type_params
            .iter()
            .map(|tp| (tp.name.clone(), tp.bounds.clone()))
            .collect();
        let mut reg_tp_map: HashMap<String, String> = HashMap::new();
        let mut float_generic_regs: HashSet<String> = HashSet::new();
        let ret_is_float_generic = subst
            .get(f.header.ret_type.trim())
            .and_then(TypeArg::as_scalar)
            .is_some_and(ScalarType::is_float);

        let mut float_generic_mut_slices: HashSet<String> = HashSet::new();
        let mut params_out = Vec::with_capacity(f.header.params.len());
        for (reg, raw_ty) in &f.header.params {
            let trimmed = raw_ty.trim();
            if tp_bounds.contains_key(trimmed) {
                reg_tp_map.insert(reg.clone(), trimmed.to_string());
            }
            if subst
                .get(trimmed)
                .and_then(TypeArg::as_scalar)
                .is_some_and(ScalarType::is_float)
            {
                float_generic_regs.insert(reg.clone());
            } else if let Some(inner) = trimmed
                .strip_prefix("mut<")
                .and_then(|s| s.strip_suffix('>'))
            {
                if subst
                    .get(inner.trim())
                    .and_then(TypeArg::as_scalar)
                    .is_some_and(ScalarType::is_float)
                {
                    float_generic_mut_slices.insert(reg.clone());
                }
            }
            let sub_ty = self.substitute_type(raw_ty, subst, f.line)?;
            params_out.push(format!("{reg}:{sub_ty}"));
        }
        let ret_out = self.substitute_type(&f.header.ret_type, subst, f.line)?;

        let p_str = params_out.join(" ");
        let p_sp = if p_str.is_empty() { "" } else { " " };
        let mut out = String::new();
        out.push_str(&format!("fn {emitted_name}{p_sp}{p_str} -> {ret_out}\n"));

        for (bl, bt) in &f.body {
            let line_str = self.rewrite_stmt(
                *bl,
                bt,
                subst,
                &tp_bounds,
                &mut reg_tp_map,
                &mut float_generic_regs,
                &mut float_generic_mut_slices,
                ret_is_float_generic,
            )?;
            out.push_str("  ");
            out.push_str(&line_str);
            out.push('\n');
        }
        out.push_str("end\n");
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_stmt(
        &mut self,
        line_no: usize,
        toks: &[String],
        subst: &HashMap<String, TypeArg>,
        tp_bounds: &HashMap<String, Vec<ParamBound>>,
        reg_tp_map: &mut HashMap<String, String>,
        float_generic_regs: &mut HashSet<String>,
        float_generic_mut_slices: &mut HashSet<String>,
        ret_is_float_generic: bool,
    ) -> Result<String, FrontendError> {
        if toks.is_empty() {
            return Ok(String::new());
        }
        let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
        if is_closure_opener(&refs) {
            let mut out = toks.to_vec();
            for t in out.iter_mut().skip(3) {
                if t.starts_with('(') && t.ends_with(')') {
                    let inner = &t[1..t.len() - 1];
                    let mut parts = Vec::new();
                    for p in tokenize_frontend_line(inner) {
                        let has_comma = p.ends_with(',');
                        let clean = p.trim_end_matches(',');
                        let sub = match clean.split_once(':') {
                            Some((r, ty)) => {
                                format!("{r}:{}", self.substitute_type(ty, subst, line_no)?)
                            }
                            None => clean.to_string(),
                        };
                        parts.push(if has_comma { format!("{sub},") } else { sub });
                    }
                    *t = format!("({})", parts.join(" "));
                } else if t != "->" {
                    *t = self.substitute_type(t, subst, line_no)?;
                }
            }
            return Ok(out.join(" "));
        }

        let mut out = toks.to_vec();

        // Standalone `call callee<...> args...`
        if out[0] == "call" && out.len() >= 2 {
            let first_arg = out.get(2).map(String::as_str);
            out[1] =
                self.resolve_callee(&out[1], first_arg, subst, tp_bounds, reg_tp_map, line_no)?;
            return Ok(out.join(" "));
        }

        // `ret <val>` with generic float return adaptation
        if out[0] == "ret" && out.len() == 2 && ret_is_float_generic {
            out[1] = adapt_int_lit_to_float(&out[1]);
            return Ok(out.join(" "));
        }

        // `while_lt <a> <b>` with generic float operand adaptation
        if out[0] == "while_lt"
            && out.len() == 3
            && (float_generic_regs.contains(&out[1]) || float_generic_regs.contains(&out[2]))
        {
            out[1] = adapt_int_lit_to_float(&out[1]);
            out[2] = adapt_int_lit_to_float(&out[2]);
            return Ok(out.join(" "));
        }

        // `st %mut_slice <idx> <val>` with generic float value adaptation
        if out[0] == "st" && out.len() == 4 && float_generic_mut_slices.contains(&out[1]) {
            out[3] = adapt_int_lit_to_float(&out[3]);
            return Ok(out.join(" "));
        }

        // `split_mut %src %mid -> %left %right` propagates float-generic mut slice tracking
        if out[0] == "split_mut" && out.len() == 6 && float_generic_mut_slices.contains(&out[1]) {
            float_generic_mut_slices.insert(out[4].clone());
            float_generic_mut_slices.insert(out[5].clone());
            return Ok(out.join(" "));
        }

        // `var %r:T = <init>`
        if out[0] == "var" && out.len() >= 4 && out[2] == "=" {
            if let Some((r_str, raw_ty_str)) = out[1].split_once(':') {
                let r = r_str.to_string();
                let raw_ty = raw_ty_str.to_string();
                if tp_bounds.contains_key(raw_ty.trim()) {
                    reg_tp_map.insert(r.clone(), raw_ty.trim().to_string());
                }
                let is_fg = subst
                    .get(raw_ty.trim())
                    .and_then(TypeArg::as_scalar)
                    .is_some_and(ScalarType::is_float);
                if is_fg {
                    float_generic_regs.insert(r.clone());
                    if out.len() == 4 {
                        out[3] = adapt_int_lit_to_float(&out[3]);
                    }
                }
                let sub_ty = self.substitute_type(&raw_ty, subst, line_no)?;
                out[1] = format!("{r}:{sub_ty}");
            }
            if out[3] == "fn_ref" && out.len() == 5 {
                out[4] =
                    self.resolve_callee(&out[4], None, subst, tp_bounds, reg_tp_map, line_no)?;
            } else if out[3] == "call" && out.len() >= 5 {
                let first_arg = out.get(5).map(String::as_str);
                out[4] =
                    self.resolve_callee(&out[4], first_arg, subst, tp_bounds, reg_tp_map, line_no)?;
            } else if (out[3] == "arr_make" && out.len() >= 5)
                || (out[3] == "zero_val" && out.len() == 5)
            {
                out[4] = self.substitute_type(&out[4], subst, line_no)?;
            } else if out[3] == "make_dyn" && out.len() == 7 {
                out[5] = self.substitute_type(&out[5], subst, line_no)?;
            }
            return Ok(out.join(" "));
        }

        // `set %r = <val>`
        if out[0] == "set" && out.len() >= 4 && out[2] == "=" {
            if out.len() == 4 && float_generic_regs.contains(&out[1]) {
                out[3] = adapt_int_lit_to_float(&out[3]);
            } else if out[3] == "fn_ref" && out.len() == 5 {
                out[4] =
                    self.resolve_callee(&out[4], None, subst, tp_bounds, reg_tp_map, line_no)?;
            } else if out[3] == "call" && out.len() >= 5 {
                let first_arg = out.get(5).map(String::as_str);
                out[4] =
                    self.resolve_callee(&out[4], first_arg, subst, tp_bounds, reg_tp_map, line_no)?;
            } else if out[3] == "arr_make" && out.len() >= 5 {
                out[4] = self.substitute_type(&out[4], subst, line_no)?;
            } else if out[3] == "make_dyn" && out.len() == 7 {
                out[5] = self.substitute_type(&out[5], subst, line_no)?;
            }
            return Ok(out.join(" "));
        }

        // `col_ro`, `col_mut`, `arena_alloc`, `own_alloc`, `own_ro`, `own_mut`, `own_move`, `try_ret`
        if matches!(
            out[0].as_str(),
            "col_ro"
                | "col_mut"
                | "arena_alloc"
                | "own_alloc"
                | "own_ro"
                | "own_mut"
                | "own_move"
                | "try_ret"
        ) && out.len() >= 3
        {
            if let Some((r, raw_ty)) = out[1].split_once(':') {
                let trimmed = raw_ty.trim();
                if out[0] == "try_ret"
                    && subst
                        .get(trimmed)
                        .and_then(TypeArg::as_scalar)
                        .is_some_and(ScalarType::is_float)
                {
                    float_generic_regs.insert(r.to_string());
                } else if matches!(out[0].as_str(), "col_mut" | "arena_alloc" | "own_mut") {
                    if let Some(inner) = trimmed
                        .strip_prefix("mut<")
                        .and_then(|s| s.strip_suffix('>'))
                    {
                        if subst
                            .get(inner.trim())
                            .and_then(TypeArg::as_scalar)
                            .is_some_and(ScalarType::is_float)
                        {
                            float_generic_mut_slices.insert(r.to_string());
                        }
                    }
                }
                let sub_ty = self.substitute_type(raw_ty, subst, line_no)?;
                out[1] = format!("{r}:{sub_ty}");
            }
            return Ok(out.join(" "));
        }

        // SSA binding `%r:ty = <rhs...>`
        if out[0].starts_with('%') && out.len() >= 3 && out[1] == "=" {
            let (reg_name, raw_ty_owned) = match out[0].split_once(':') {
                Some((r, t)) => (r.to_string(), t.to_string()),
                None => return Ok(out.join(" ")),
            };
            if tp_bounds.contains_key(raw_ty_owned.trim()) {
                reg_tp_map.insert(reg_name.clone(), raw_ty_owned.trim().to_string());
            }
            let is_fg = subst
                .get(raw_ty_owned.trim())
                .and_then(TypeArg::as_scalar)
                .is_some_and(ScalarType::is_float);
            if is_fg {
                float_generic_regs.insert(reg_name.clone());
            }
            let sub_ty = self.substitute_type(&raw_ty_owned, subst, line_no)?;
            out[0] = format!("{reg_name}:{sub_ty}");

            let op = out[2].as_str();
            if op == "call" && out.len() >= 4 {
                let first_arg = out.get(4).map(String::as_str);
                out[3] =
                    self.resolve_callee(&out[3], first_arg, subst, tp_bounds, reg_tp_map, line_no)?;
            } else if op == "fn_ref" && out.len() == 4 {
                out[3] =
                    self.resolve_callee(&out[3], None, subst, tp_bounds, reg_tp_map, line_no)?;
            } else if op == "arr_make" && out.len() >= 4 {
                let orig_elem_is_fg = split_array_type(&out[3])
                    .and_then(|(e, _)| subst.get(e.trim()))
                    .and_then(TypeArg::as_scalar)
                    .is_some_and(ScalarType::is_float);
                out[3] = self.substitute_type(&out[3], subst, line_no)?;
                if orig_elem_is_fg {
                    for elem_tok in out.iter_mut().skip(4) {
                        *elem_tok = adapt_int_lit_to_float(elem_tok);
                    }
                }
            } else if op == "zero_val" && out.len() == 4 {
                out[3] = self.substitute_type(&out[3], subst, line_no)?;
            } else if op == "make_dyn" && out.len() == 6 {
                out[4] = self.substitute_type(&out[4], subst, line_no)?;
            } else if op == "cast" && out.len() >= 5 {
                let target = self.resolve_scalar_arg(&out[3], subst, line_no)?;
                out[3] = target.name().to_string();
            } else if ((matches!(
                op,
                "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
            ) && out.len() >= 4)
                || (op == "const" && out.len() == 4))
                && is_fg
            {
                out[3] = adapt_int_lit_to_float(&out[3]);
            } else if matches!(
                op,
                "add" | "sub" | "mul" | "div" | "rem" | "min" | "max" | "atan2"
            ) && out.len() == 5
                && is_fg
            {
                out[3] = adapt_int_lit_to_float(&out[3]);
                out[4] = adapt_int_lit_to_float(&out[4]);
            } else if op == "sel" && out.len() == 6 && is_fg {
                out[4] = adapt_int_lit_to_float(&out[4]);
                out[5] = adapt_int_lit_to_float(&out[5]);
            } else if matches!(op, "fma" | "clamp") && out.len() == 6 && is_fg {
                out[3] = adapt_int_lit_to_float(&out[3]);
                out[4] = adapt_int_lit_to_float(&out[4]);
                out[5] = adapt_int_lit_to_float(&out[5]);
            } else if matches!(op, "eq" | "ne" | "lt" | "le" | "gt" | "ge") && out.len() == 5 {
                if float_generic_regs.contains(&out[3]) || float_generic_regs.contains(&out[4]) {
                    out[3] = adapt_int_lit_to_float(&out[3]);
                    out[4] = adapt_int_lit_to_float(&out[4]);
                }
            } else if (op == "ok" || op == "err") && out.len() == 4 {
                if let Some(inner) = raw_ty_owned
                    .trim()
                    .strip_prefix("res<")
                    .and_then(|s| s.strip_suffix('>'))
                {
                    let parts = split_top_level_commas(inner);
                    if parts.len() == 2 {
                        let check_part = if op == "ok" { parts[0] } else { parts[1] };
                        if subst
                            .get(check_part)
                            .and_then(TypeArg::as_scalar)
                            .is_some_and(ScalarType::is_float)
                        {
                            out[3] = adapt_int_lit_to_float(&out[3]);
                        }
                    }
                }
            }
            return Ok(out.join(" "));
        }

        Ok(out.join(" "))
    }
}

/// Converts a plain decimal integer literal (e.g. `0`, `1`, `-1`) to a float literal (`0.0`,
/// `1.0`, `-1.0`) when instantiating a generic `T`-typed numeric slot with `f32`/`f64`.
fn adapt_int_lit_to_float(tok: &str) -> String {
    if !tok.starts_with('%')
        && !tok.contains('.')
        && !tok.contains('e')
        && !tok.contains('E')
        && !tok.starts_with("0x")
        && !tok.starts_with("0X")
        && tok.parse::<i128>().is_ok()
    {
        format!("{tok}.0")
    } else {
        tok.to_string()
    }
}
