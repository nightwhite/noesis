//! Interfaces (`interface` / `impl`), Explicit-Capture Closures, Dynamic Dispatch (`dyn<I>`),
//! and Defunctionalized First-Class Function Pointers (`fn(Args...) -> Ret`) for `!N2`.
//!
//! Zero heap allocation, zero `unsafe`, zero implicit capture guessing:
//! 1. **Interfaces & `impl`s**: Validates that every `impl <I> for <T>` implements every required
//!    method of `<I>` with exact parameter and return signatures (substituting `Self -> T`),
//!    rejecting missing methods, extra methods, or signature mismatches at compile time, and
//!    lowers methods to canonical `__impl__<I>__<T>__<method>` functions.
//! 2. **Explicit-Capture Closures**: `%c = closure(k:%scale, b:%bias) (%x:f32) -> f32 ... end`
//!    rejects any implicit capture of outer registers, snapshots captured values at creation time,
//!    lifts bodies to zero-overhead top-level `__closure_<id>` functions, and lowers
//!    `call_closure %c %x` to direct calls.
//! 3. **Dynamic Dispatch (`dyn<I>`)**: Generates a concrete tagged value struct `__dyn__<I>`
//!    holding `__tag:u8` + typed implementor slots (`__v0:T0`, `__v1:T1`, ...), lowers `make_dyn`
//!    to `struct_make` + `zero_val`, and lowers `call_dyn %d method %args...` to exhaustive
//!    tag-dispatch helpers (flattened to zero-allocation scalar registers by `structs.rs`).
//! 4. **First-Class Function Pointers**: Validates `fn_ref <fn>` against the exact declared
//!    `fn(Args...) -> Ret` signature, lowers function pointer values to deterministic `u32` tags,
//!    and lowers `call_fn %f %args...` to exhaustive direct-dispatch helpers.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::sys::ast::{is_valid_ident, ScalarType};
use crate::sys::frontend::{
    canonicalize_type_str, is_closure_opener, is_valid_reg_token, lex_frontend_lines,
    mangle_type_ident, parse_fn_header, parse_fn_ptr_type, split_array_type,
    split_top_level_commas, tokenize_frontend_line, validate_literal_for_scalar, FrontendError,
    FrontendErrorKind, ParsedFnHeader,
};

#[derive(Debug, Clone)]
struct InterfaceMethod {
    name: String,
    params: Vec<(String, String)>,
    ret_type: String,
    line: usize,
}

#[derive(Debug, Clone)]
struct InterfaceDef {
    name: String,
    methods: Vec<InterfaceMethod>,
    line: usize,
}

impl InterfaceDef {
    fn method(&self, name: &str) -> Option<&InterfaceMethod> {
        self.methods.iter().find(|m| m.name == name)
    }
}

#[derive(Debug, Clone)]
struct RawFn {
    header: ParsedFnHeader,
    line: usize,
    body: Vec<(usize, Vec<String>)>,
}

#[derive(Debug, Clone)]
struct StructItem {
    name: String,
    fields: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
struct EnumVariantMeta {
    fields: Vec<String>,
}

#[derive(Debug, Clone)]
struct ClosureInfo {
    lifted_fn: String,
    /// Snapshot registers in the enclosing function to pass before the explicit call arguments.
    cap_arg_regs: Vec<String>,
    param_types: Vec<String>,
    ret_type: String,
}

#[derive(Debug, Clone, Default)]
struct ScopeEnv {
    reg_types: HashMap<String, String>,
    closures: HashMap<String, ClosureInfo>,
}

/// Lowers all `interface`/`impl` declarations, static interface method calls, explicit-capture
/// closures, `dyn<Interface>` dynamic dispatch, and first-class `fn(...) -> ...` function
/// pointers into struct/enum-extended `!N2` ready for `structs::lower_structs_and_arrays`.
pub fn lower_closures_and_interfaces(src: &str) -> Result<String, FrontendError> {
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
    let mut enums: Vec<Vec<String>> = Vec::new();
    let mut enum_variants: HashMap<String, HashMap<String, EnumVariantMeta>> = HashMap::new();
    let mut structs: Vec<StructItem> = Vec::new();
    let mut interfaces: BTreeMap<String, InterfaceDef> = BTreeMap::new();
    let mut raw_impls: Vec<(usize, String, String, Vec<RawFn>)> = Vec::new();
    let mut funcs: Vec<RawFn> = Vec::new();

    // 1. Parse all top-level items.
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
            let (elines, ename, vmap) = parse_enum_passthrough(&lines, &mut pos)?;
            enum_variants.insert(ename, vmap);
            enums.push(elines);
        } else if head == "struct" {
            let s = parse_struct_raw(&lines, &mut pos)?;
            structs.push(s);
        } else if head == "interface" {
            let def = parse_interface_def(&lines, &mut pos)?;
            if interfaces.contains_key(&def.name) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::DuplicateSymbol,
                    def.line,
                    format!("duplicate interface `{}`", def.name),
                ));
            }
            interfaces.insert(def.name.clone(), def);
        } else if head == "impl" {
            let impl_item = parse_impl_block(&lines, &mut pos)?;
            raw_impls.push(impl_item);
        } else if head == "fn" {
            let f = parse_raw_fn(&lines, &mut pos)?;
            funcs.push(f);
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{head}`"),
            ));
        }
    }

    // 2. Validate every `impl <Interface> for <ConcreteType>` and lower methods into functions.
    let mut impl_registry: BTreeMap<(String, String), BTreeMap<String, String>> = BTreeMap::new();
    let mut interface_impls: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut impl_fns: Vec<RawFn> = Vec::new();

    for (impl_line, iface_name, raw_concrete_ty, methods) in raw_impls {
        let concrete_ty = canonicalize_type_str(&raw_concrete_ty);
        let iface = interfaces.get(&iface_name).ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                impl_line,
                format!("`impl` references undefined interface `{iface_name}`"),
            )
        })?;
        let key = (iface_name.clone(), concrete_ty.clone());
        if impl_registry.contains_key(&key) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::DuplicateSymbol,
                impl_line,
                format!("duplicate `impl {iface_name} for {concrete_ty}`"),
            ));
        }

        let mut provided: HashMap<String, RawFn> = HashMap::new();
        for m in methods {
            let mname = m.header.name_spec.clone();
            if iface.method(&mname).is_none() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    m.line,
                    format!(
                        "method `{mname}` in `impl {iface_name} for {concrete_ty}` is not declared in interface `{iface_name}`"
                    ),
                ));
            }
            if provided.contains_key(&mname) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::DuplicateSymbol,
                    m.line,
                    format!("duplicate method `{mname}` in `impl {iface_name} for {concrete_ty}`"),
                ));
            }
            provided.insert(mname, m);
        }

        let mut method_fn_map: BTreeMap<String, String> = BTreeMap::new();
        for req in &iface.methods {
            let Some(mut impl_fn) = provided.remove(&req.name) else {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    impl_line,
                    format!(
                        "`impl {iface_name} for {concrete_ty}` is missing required method `{}`",
                        req.name
                    ),
                ));
            };

            if impl_fn.header.params.len() != req.params.len() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    impl_fn.line,
                    format!(
                        "method `{}` in `impl {iface_name} for {concrete_ty}` expects {} parameter(s), got {}",
                        req.name,
                        req.params.len(),
                        impl_fn.header.params.len()
                    ),
                ));
            }

            for (pi, ((_, req_ty), (_, got_ty))) in req
                .params
                .iter()
                .zip(impl_fn.header.params.iter())
                .enumerate()
            {
                let expected = canonicalize_type_str(&substitute_self(req_ty, &concrete_ty));
                let actual = canonicalize_type_str(got_ty);
                if actual != expected {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::InterfaceViolation,
                        impl_fn.line,
                        format!(
                            "parameter #{pi} of `{}` in `impl {iface_name} for {concrete_ty}` expects `{expected}`, got `{actual}`",
                            req.name
                        ),
                    ));
                }
            }

            let expected_ret = canonicalize_type_str(&substitute_self(&req.ret_type, &concrete_ty));
            let actual_ret = canonicalize_type_str(&impl_fn.header.ret_type);
            if actual_ret != expected_ret {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    impl_fn.line,
                    format!(
                        "return type of `{}` in `impl {iface_name} for {concrete_ty}` expects `{expected_ret}`, got `{actual_ret}`",
                        req.name
                    ),
                ));
            }

            let lowered_name = impl_method_fn_name(&iface_name, &concrete_ty, &req.name);
            impl_fn.header.name_spec = lowered_name.clone();
            impl_fn.header.ret_type = actual_ret;
            for (_, pty) in &mut impl_fn.header.params {
                *pty = canonicalize_type_str(pty);
            }
            method_fn_map.insert(req.name.clone(), lowered_name);
            impl_fns.push(impl_fn);
        }

        impl_registry.insert(key, method_fn_map);
        interface_impls
            .entry(iface_name)
            .or_default()
            .push(concrete_ty);
    }

    // Canonicalize types on user functions and merge impl methods ahead of user functions.
    for f in &mut funcs {
        f.header.ret_type = canonicalize_type_str(&f.header.ret_type);
        for (_, pty) in &mut f.header.params {
            *pty = canonicalize_type_str(pty);
        }
    }
    for s in &mut structs {
        for (_, fty) in &mut s.fields {
            *fty = canonicalize_type_str(fty);
        }
    }

    let mut all_fns = impl_fns;
    all_fns.extend(funcs);

    // 3. Phase A: Lift explicit-capture closures and lower static interface method calls.
    let mut closure_counter = 0usize;
    let mut cap_counter = 0usize;
    let mut lifted_closures: Vec<RawFn> = Vec::new();
    for f in &mut all_fns {
        let mut scope = ScopeEnv::default();
        for (reg, ty) in &f.header.params {
            scope.reg_types.insert(reg.clone(), ty.clone());
        }
        let mut new_body = Vec::new();
        let mut idx = 0usize;
        lower_phase_a_stmts(
            &f.body,
            &mut idx,
            &mut scope,
            &interfaces,
            &impl_registry,
            &enum_variants,
            &mut closure_counter,
            &mut cap_counter,
            &mut lifted_closures,
            &mut new_body,
            false,
        )?;
        f.body = new_body;
    }
    // Prepend lifted closures before functions that call them.
    let mut phase_a_fns = lifted_closures;
    phase_a_fns.extend(all_fns);

    // 4. Phase B: Lower `dyn<Interface>`, `make_dyn`, and `call_dyn`.
    let mut dyn_ifaces: BTreeSet<String> = BTreeSet::new();
    for s in &structs {
        for (_, fty) in &s.fields {
            collect_dyn_interfaces_in_type(fty, &mut dyn_ifaces);
        }
    }
    for f in &phase_a_fns {
        for (_, pty) in &f.header.params {
            collect_dyn_interfaces_in_type(pty, &mut dyn_ifaces);
        }
        collect_dyn_interfaces_in_type(&f.header.ret_type, &mut dyn_ifaces);
        for (_, bt) in &f.body {
            for t in bt {
                if let Some((_, ty)) = t.split_once(':') {
                    collect_dyn_interfaces_in_type(ty, &mut dyn_ifaces);
                } else {
                    collect_dyn_interfaces_in_type(t, &mut dyn_ifaces);
                }
            }
            if bt.len() >= 3 && bt[0] == "make_dyn" {
                dyn_ifaces.insert(bt[1].clone());
            } else if bt.len() >= 5 && bt[1] == "=" && bt[2] == "make_dyn" {
                dyn_ifaces.insert(bt[3].clone());
            } else if bt.len() >= 6
                && matches!(bt[0].as_str(), "var" | "set")
                && bt[2] == "="
                && bt[3] == "make_dyn"
            {
                dyn_ifaces.insert(bt[4].clone());
            }
        }
    }

    // Validate every referenced `dyn<I>` interface and generate synthetic `struct __dyn__<I>`.
    let mut dyn_structs: Vec<StructItem> = Vec::new();
    for iface_name in &dyn_ifaces {
        let iface = interfaces.get(iface_name).ok_or_else(|| {
            FrontendError::new(
                FrontendErrorKind::InterfaceViolation,
                format!("`dyn<{iface_name}>` references undefined interface `{iface_name}`"),
            )
        })?;
        let Some(impl_types) = interface_impls.get(iface_name).filter(|v| !v.is_empty()) else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                iface.line,
                format!(
                    "cannot construct `dyn<{iface_name}>`: interface `{iface_name}` has no concrete `impl`s"
                ),
            ));
        };
        // Check object safety: first parameter must be `Self`, and `Self` may not appear elsewhere.
        for m in &iface.methods {
            if m.params.is_empty() || m.params[0].1.trim() != "Self" {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    m.line,
                    format!(
                        "interface `{iface_name}` method `{}` is not object-safe for `dyn<{iface_name}>`: first parameter must have type `Self`",
                        m.name
                    ),
                ));
            }
            if m.params[1..].iter().any(|(_, ty)| type_mentions_self(ty))
                || type_mentions_self(&m.ret_type)
            {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    m.line,
                    format!(
                        "interface `{iface_name}` method `{}` is not object-safe for `dyn<{iface_name}>`: `Self` may only appear on the receiver parameter",
                        m.name
                    ),
                ));
            }
        }

        let mut fields = vec![("__tag".to_string(), "u8".to_string())];
        for (i, concrete_ty) in impl_types.iter().enumerate() {
            fields.push((format!("__v{i}"), concrete_ty.clone()));
        }
        dyn_structs.push(StructItem {
            name: dyn_struct_name(iface_name),
            fields,
        });
    }

    let mut needed_dyn_dispatchers: BTreeSet<(String, String)> = BTreeSet::new();
    let mut dz_counter = 0usize;
    for f in &mut phase_a_fns {
        let mut reg_types: HashMap<String, String> = HashMap::new();
        for (reg, ty) in &f.header.params {
            reg_types.insert(reg.clone(), ty.clone());
        }
        let mut new_body = Vec::new();
        let mut idx = 0usize;
        lower_phase_b_stmts(
            &f.body,
            &mut idx,
            &mut reg_types,
            &interfaces,
            &interface_impls,
            &enum_variants,
            &mut needed_dyn_dispatchers,
            &mut dz_counter,
            &mut new_body,
            false,
        )?;
        f.body = new_body;
        for (_, pty) in &mut f.header.params {
            *pty = rewrite_dyn_types(pty);
        }
        f.header.ret_type = rewrite_dyn_types(&f.header.ret_type);
    }
    for s in &mut structs {
        for (_, fty) in &mut s.fields {
            *fty = rewrite_dyn_types(fty);
        }
    }
    structs.extend(dyn_structs);

    // Emit dynamic dispatch helpers `fn __dyn_dispatch__<I>__<method>`.
    let mut dyn_dispatch_fns: Vec<RawFn> = Vec::new();
    for (iface_name, method_name) in &needed_dyn_dispatchers {
        let iface = &interfaces[iface_name];
        let method = iface.method(method_name).unwrap();
        let impl_types = &interface_impls[iface_name];
        let dispatcher = build_dyn_dispatcher_fn(iface_name, method, impl_types, &impl_registry);
        dyn_dispatch_fns.push(dispatcher);
    }
    let mut phase_b_fns = phase_a_fns;
    phase_b_fns.extend(dyn_dispatch_fns);

    // 5. Phase C: Lower first-class function pointers (`fn(Args...) -> Ret`, `fn_ref`, `call_fn`).
    let mut fn_sigs: HashMap<String, (Vec<String>, String)> = HashMap::new();
    for f in &phase_b_fns {
        let p_tys: Vec<String> = f
            .header
            .params
            .iter()
            .map(|(_, t)| canonicalize_type_str(t))
            .collect();
        let r_ty = canonicalize_type_str(&f.header.ret_type);
        fn_sigs.insert(f.header.name_spec.clone(), (p_tys, r_ty));
    }

    // Pass C1: Discover & validate every `fn_ref <callee>` and assign deterministic `u32` tags.
    let mut sig_targets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut sig_ids: BTreeMap<String, usize> = BTreeMap::new();

    for f in &phase_b_fns {
        let mut reg_types: HashMap<String, String> = HashMap::new();
        for (reg, ty) in &f.header.params {
            reg_types.insert(reg.clone(), canonicalize_type_str(ty));
        }
        collect_fn_refs_in_stmts(
            &f.body,
            &mut reg_types,
            &fn_sigs,
            &enum_variants,
            &mut sig_targets,
            &mut sig_ids,
        )?;
    }

    // Pass C2: Rewrite `fn_ref`, `call_fn`, and `fn(...) -> ...` types into `u32`.
    let mut needed_fn_dispatchers: BTreeSet<String> = BTreeSet::new();
    for f in &mut phase_b_fns {
        let mut reg_types: HashMap<String, String> = HashMap::new();
        for (reg, ty) in &f.header.params {
            reg_types.insert(reg.clone(), canonicalize_type_str(ty));
        }
        let mut new_body = Vec::new();
        let mut idx = 0usize;
        lower_phase_c_stmts(
            &f.body,
            &mut idx,
            &mut reg_types,
            &enum_variants,
            &sig_targets,
            &sig_ids,
            &mut needed_fn_dispatchers,
            &mut new_body,
            false,
        )?;
        f.body = new_body;
        for (_, pty) in &mut f.header.params {
            *pty = rewrite_fn_ptr_types_to_u32(pty);
        }
        f.header.ret_type = rewrite_fn_ptr_types_to_u32(&f.header.ret_type);
    }
    for s in &mut structs {
        for (_, fty) in &mut s.fields {
            *fty = rewrite_fn_ptr_types_to_u32(fty);
        }
    }

    let mut fn_dispatch_fns: Vec<RawFn> = Vec::new();
    for sig_key in &needed_fn_dispatchers {
        let sig_id = sig_ids[sig_key];
        let targets = &sig_targets[sig_key];
        let (param_tys, ret_ty) = parse_fn_ptr_type(sig_key).ok_or_else(|| {
            FrontendError::new(
                FrontendErrorKind::FnPtrMismatch,
                format!("internal error parsing function pointer signature `{sig_key}`"),
            )
        })?;
        let lowered_params: Vec<String> = param_tys
            .iter()
            .map(|p| rewrite_fn_ptr_types_to_u32(p))
            .collect();
        let lowered_ret = rewrite_fn_ptr_types_to_u32(&ret_ty);
        fn_dispatch_fns.push(build_fn_dispatcher_fn(
            sig_id,
            &lowered_params,
            &lowered_ret,
            targets,
        ));
    }

    // 6. Emit final source for `structs::lower_structs_and_arrays`.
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
    for e in enums {
        for l in e {
            out.push_str(&l);
            out.push('\n');
        }
        out.push('\n');
    }
    for s in structs {
        out.push_str(&format!("struct {}\n", s.name));
        for (fname, fty) in s.fields {
            out.push_str(&format!("  {fname}:{fty}\n"));
        }
        out.push_str("end\n\n");
    }
    for f in phase_b_fns.into_iter().chain(fn_dispatch_fns) {
        emit_raw_fn(&mut out, &f);
        out.push('\n');
    }

    Ok(out)
}

pub(crate) fn impl_method_fn_name(iface: &str, concrete_ty: &str, method: &str) -> String {
    format!(
        "__impl__{iface}__{}__{method}",
        mangle_type_ident(concrete_ty)
    )
}

fn dyn_struct_name(iface: &str) -> String {
    format!("__dyn__{iface}")
}

fn dyn_dispatch_fn_name(iface: &str, method: &str) -> String {
    format!("__dyn_dispatch__{iface}__{method}")
}

fn fn_dispatch_fn_name(sig_id: usize) -> String {
    format!("__fn_dispatch_{sig_id}")
}

fn substitute_self(ty: &str, concrete: &str) -> String {
    let t = ty.trim();
    if t == "Self" {
        return concrete.to_string();
    }
    if let Some((elem, n)) = split_array_type(t) {
        return format!("[{}; {n}]", substitute_self(elem, concrete));
    }
    if let Some((params, ret)) = parse_fn_ptr_type(t) {
        let new_params: Vec<String> = params
            .iter()
            .map(|p| substitute_self(p, concrete))
            .collect();
        return format!(
            "fn({}) -> {}",
            new_params.join(", "),
            substitute_self(&ret, concrete)
        );
    }
    t.to_string()
}

fn type_mentions_self(ty: &str) -> bool {
    let t = ty.trim();
    if t == "Self" {
        return true;
    }
    if let Some((elem, _)) = split_array_type(t) {
        return type_mentions_self(elem);
    }
    if let Some((params, ret)) = parse_fn_ptr_type(t) {
        return params.iter().any(|p| type_mentions_self(p)) || type_mentions_self(&ret);
    }
    false
}

fn extract_dyn_interface(ty: &str) -> Option<&str> {
    let t = ty.trim();
    let inner = t.strip_prefix("dyn<")?.strip_suffix('>')?.trim();
    if is_valid_ident(inner) {
        Some(inner)
    } else {
        None
    }
}

fn collect_dyn_interfaces_in_type(ty: &str, out: &mut BTreeSet<String>) {
    let t = ty.trim();
    if let Some(iface) = extract_dyn_interface(t) {
        out.insert(iface.to_string());
        return;
    }
    if let Some((elem, _)) = split_array_type(t) {
        collect_dyn_interfaces_in_type(elem, out);
        return;
    }
    if let Some((params, ret)) = parse_fn_ptr_type(t) {
        for p in params {
            collect_dyn_interfaces_in_type(&p, out);
        }
        collect_dyn_interfaces_in_type(&ret, out);
    }
}

fn rewrite_dyn_types(ty: &str) -> String {
    let t = ty.trim();
    if let Some(iface) = extract_dyn_interface(t) {
        return dyn_struct_name(iface);
    }
    if let Some((elem, n)) = split_array_type(t) {
        return format!("[{}; {n}]", rewrite_dyn_types(elem));
    }
    if let Some((params, ret)) = parse_fn_ptr_type(t) {
        let new_params: Vec<String> = params.iter().map(|p| rewrite_dyn_types(p)).collect();
        return format!(
            "fn({}) -> {}",
            new_params.join(", "),
            rewrite_dyn_types(&ret)
        );
    }
    t.to_string()
}

fn rewrite_fn_ptr_types_to_u32(ty: &str) -> String {
    let t = ty.trim();
    if parse_fn_ptr_type(t).is_some() {
        return "u32".to_string();
    }
    if let Some((elem, n)) = split_array_type(t) {
        return format!("[{}; {n}]", rewrite_fn_ptr_types_to_u32(elem));
    }
    t.to_string()
}

fn is_capability_or_non_copy_type(ty: &str) -> bool {
    let t = ty.trim();
    t == "str"
        || t == "arena"
        || t.starts_with("ro<")
        || t.starts_with("mut<")
        || t.starts_with("soa_ro<")
        || t.starts_with("soa_mut<")
        || t.starts_with("own<")
}

// ---------------------------------------------------------------------------
// Parsing Helpers
// ---------------------------------------------------------------------------

type ParsedEnumPassthrough = (Vec<String>, String, HashMap<String, EnumVariantMeta>);

fn parse_enum_passthrough(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<ParsedEnumPassthrough, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::EnumDefinitionError,
            line_no,
            "expected `enum <Name>`",
        ));
    }
    let name = toks[1].to_string();
    let mut elines = Vec::new();
    let mut raw_variants: Vec<String> = Vec::new();

    if toks.len() >= 4 && toks[2] == "{" && toks.last() == Some(&"}") {
        elines.push(toks.join(" "));
        for &v in &toks[3..toks.len() - 1] {
            let c = v.trim_end_matches(',').trim();
            if !c.is_empty() {
                raw_variants.push(c.to_string());
            }
        }
        *pos += 1;
    } else {
        let brace_mode = toks.len() == 3 && toks[2] == "{";
        let term = if brace_mode { "}" } else { "end" };
        elines.push(toks.join(" "));
        *pos += 1;
        let mut closed = false;
        while *pos < lines.len() {
            let (_, ref vt) = lines[*pos];
            *pos += 1;
            if vt[0] == term {
                elines.push(term.to_string());
                closed = true;
                break;
            }
            elines.push(format!("  {}", vt.join(" ")));
            for &item in vt {
                let c = item.trim_end_matches(',').trim();
                if !c.is_empty() {
                    raw_variants.push(c.to_string());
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

    let mut vmap = HashMap::new();
    for spec in raw_variants {
        if let Some(open) = spec.find('(') {
            if spec.ends_with(')') {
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
                vmap.insert(vn, EnumVariantMeta { fields });
                continue;
            }
        }
        vmap.insert(spec, EnumVariantMeta { fields: Vec::new() });
    }

    Ok((elines, name, vmap))
}

fn parse_struct_raw(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<StructItem, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::StructDefinitionError,
            line_no,
            "expected `struct <Name>`",
        ));
    }
    let name = toks[1].to_string();
    let mut fields = Vec::new();
    if toks.len() > 2 && toks.last() == Some(&"end") {
        for &ft in &toks[2..toks.len() - 1] {
            let (fnm, fty) = ft.split_once(':').ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    line_no,
                    format!("struct `{name}` field `{ft}` must have form `<field>:<type>`"),
                )
            })?;
            fields.push((fnm.to_string(), fty.to_string()));
        }
        *pos += 1;
        return Ok(StructItem { name, fields });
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
            return Ok(StructItem { name, fields });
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
        fields.push((fnm.to_string(), fty.to_string()));
    }
    Err(FrontendError::at_line(
        FrontendErrorKind::StructDefinitionError,
        line_no,
        format!("unclosed struct `{name}` (missing `end`)"),
    ))
}

fn parse_interface_def(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<InterfaceDef, FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() != 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            "syntax: `interface <Name>` followed by method `fn` headers and `end`",
        ));
    }
    let name = toks[1].to_string();
    if !is_valid_ident(&name) || ScalarType::parse(&name).is_some() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("invalid interface identifier `{name}`"),
        ));
    }
    *pos += 1;

    let mut methods = Vec::new();
    let mut seen = HashSet::new();
    while *pos < lines.len() {
        let (ml, ref mt) = lines[*pos];
        *pos += 1;
        if mt[0] == "end" {
            if methods.is_empty() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    line_no,
                    format!("interface `{name}` must declare at least one method"),
                ));
            }
            return Ok(InterfaceDef {
                name,
                methods,
                line: line_no,
            });
        }
        let hdr = parse_fn_header(ml, mt)?;
        if !is_valid_ident(&hdr.name_spec) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                ml,
                format!(
                    "invalid method name `{}` in interface `{name}`",
                    hdr.name_spec
                ),
            ));
        }
        if !seen.insert(hdr.name_spec.clone()) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::DuplicateSymbol,
                ml,
                format!("duplicate method `{}` in interface `{name}`", hdr.name_spec),
            ));
        }
        methods.push(InterfaceMethod {
            name: hdr.name_spec,
            params: hdr
                .params
                .into_iter()
                .map(|(r, t)| (r, canonicalize_type_str(&t)))
                .collect(),
            ret_type: canonicalize_type_str(&hdr.ret_type),
            line: ml,
        });
    }

    Err(FrontendError::at_line(
        FrontendErrorKind::InterfaceViolation,
        line_no,
        format!("unclosed interface `{name}` (missing `end`)"),
    ))
}

fn parse_impl_block(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
) -> Result<(usize, String, String, Vec<RawFn>), FrontendError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() != 4 || toks[2] != "for" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            "syntax: `impl <Interface> for <ConcreteType>` ... `end`",
        ));
    }
    let iface_name = toks[1].to_string();
    let concrete_ty = toks[3].to_string();
    *pos += 1;

    let mut methods = Vec::new();
    while *pos < lines.len() {
        let (ml, ref mt) = lines[*pos];
        if mt[0] == "end" {
            *pos += 1;
            return Ok((line_no, iface_name, concrete_ty, methods));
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
        methods.push(parse_raw_fn(lines, pos)?);
    }

    Err(FrontendError::at_line(
        FrontendErrorKind::InterfaceViolation,
        line_no,
        format!("unclosed `impl {iface_name} for {concrete_ty}` (missing `end`)"),
    ))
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
        ) || is_closure_opener(bt)
        {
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

fn emit_raw_fn(out: &mut String, f: &RawFn) {
    let p_str = f
        .header
        .params
        .iter()
        .map(|(r, t)| format!("{r}:{t}"))
        .collect::<Vec<_>>()
        .join(" ");
    let p_sp = if p_str.is_empty() { "" } else { " " };
    out.push_str(&format!(
        "fn {}{p_sp}{p_str} -> {}\n",
        f.header.name_spec, f.header.ret_type
    ));
    for (_, bt) in &f.body {
        out.push_str("  ");
        out.push_str(&bt.join(" "));
        out.push('\n');
    }
    out.push_str("end\n");
}

// ---------------------------------------------------------------------------
// Phase A: Closures & Static Interface Method Calls
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn lower_phase_a_stmts(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    scope: &mut ScopeEnv,
    interfaces: &BTreeMap<String, InterfaceDef>,
    impl_registry: &BTreeMap<(String, String), BTreeMap<String, String>>,
    enum_variants: &HashMap<String, HashMap<String, EnumVariantMeta>>,
    closure_counter: &mut usize,
    cap_counter: &mut usize,
    lifted_closures: &mut Vec<RawFn>,
    out: &mut Vec<(usize, Vec<String>)>,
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

        let toks_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
        if is_closure_opener(&toks_refs) {
            lower_closure_def(
                stmts,
                idx,
                scope,
                interfaces,
                impl_registry,
                enum_variants,
                closure_counter,
                cap_counter,
                lifted_closures,
                out,
            )?;
            continue;
        }

        match head {
            "if_cond" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut then_scope = scope.clone();
                lower_phase_a_stmts(
                    stmts,
                    idx,
                    &mut then_scope,
                    interfaces,
                    impl_registry,
                    enum_variants,
                    closure_counter,
                    cap_counter,
                    lifted_closures,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "else_br" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                    let mut else_scope = scope.clone();
                    lower_phase_a_stmts(
                        stmts,
                        idx,
                        &mut else_scope,
                        interfaces,
                        impl_registry,
                        enum_variants,
                        closure_counter,
                        cap_counter,
                        lifted_closures,
                        out,
                        true,
                    )?;
                }
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "for_range" | "par_for" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut body_scope = scope.clone();
                if toks.len() >= 2 {
                    body_scope
                        .reg_types
                        .insert(toks[1].clone(), "usize".to_string());
                }
                lower_phase_a_stmts(
                    stmts,
                    idx,
                    &mut body_scope,
                    interfaces,
                    impl_registry,
                    enum_variants,
                    closure_counter,
                    cap_counter,
                    lifted_closures,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "while_lt" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut body_scope = scope.clone();
                lower_phase_a_stmts(
                    stmts,
                    idx,
                    &mut body_scope,
                    interfaces,
                    impl_registry,
                    enum_variants,
                    closure_counter,
                    cap_counter,
                    lifted_closures,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "match" => {
                let enum_name = toks.get(2).cloned().unwrap_or_default();
                out.push((line_no, toks.clone()));
                *idx += 1;
                while *idx < stmts.len() {
                    let (cl, ref ct) = stmts[*idx];
                    if ct[0] == "end" {
                        out.push((cl, ct.clone()));
                        *idx += 1;
                        break;
                    }
                    if ct[0] == "case" {
                        out.push((cl, ct.clone()));
                        let mut arm_scope = scope.clone();
                        bind_case_types(ct, &enum_name, enum_variants, &mut arm_scope.reg_types);
                        *idx += 1;
                        lower_phase_a_stmts(
                            stmts,
                            idx,
                            &mut arm_scope,
                            interfaces,
                            impl_registry,
                            enum_variants,
                            closure_counter,
                            cap_counter,
                            lifted_closures,
                            out,
                            true,
                        )?;
                    } else {
                        out.push((cl, ct.clone()));
                        *idx += 1;
                    }
                }
            }
            "call_closure" => {
                let rewritten = rewrite_call_closure_rhs(line_no, toks, None, scope)?;
                out.push((line_no, rewritten));
                *idx += 1;
            }
            "call_method" => {
                let rewritten = rewrite_call_method_rhs(line_no, toks, scope, impl_registry)?;
                out.push((line_no, rewritten));
                *idx += 1;
            }
            "call" => {
                let rewritten =
                    rewrite_qualified_call_rhs(line_no, toks, scope, interfaces, impl_registry)?;
                out.push((line_no, rewritten));
                *idx += 1;
            }
            "var" if toks.len() >= 4 && toks[2] == "=" => {
                let mut new_toks = toks.clone();
                let mut lhs_ty = String::new();
                if let Some((r, ty)) = toks[1].split_once(':') {
                    let can_ty = canonicalize_type_str(ty);
                    lhs_ty = can_ty.clone();
                    new_toks[1] = format!("{r}:{can_ty}");
                    scope.reg_types.insert(r.to_string(), can_ty);
                }
                let rhs = &toks[3..];
                let new_rhs = match rhs[0].as_str() {
                    "call_closure" => rewrite_call_closure_rhs(line_no, rhs, Some(&lhs_ty), scope)?,
                    "call_method" => rewrite_call_method_rhs(line_no, rhs, scope, impl_registry)?,
                    "call" => {
                        rewrite_qualified_call_rhs(line_no, rhs, scope, interfaces, impl_registry)?
                    }
                    _ => rhs.to_vec(),
                };
                let mut final_toks =
                    vec![new_toks[0].clone(), new_toks[1].clone(), "=".to_string()];
                final_toks.extend(new_rhs);
                out.push((line_no, final_toks));
                *idx += 1;
            }
            "set" if toks.len() >= 4 && toks[2] == "=" => {
                let lhs_ty = scope.reg_types.get(&toks[1]).cloned();
                let rhs = &toks[3..];
                let new_rhs = match rhs[0].as_str() {
                    "call_closure" => {
                        rewrite_call_closure_rhs(line_no, rhs, lhs_ty.as_deref(), scope)?
                    }
                    "call_method" => rewrite_call_method_rhs(line_no, rhs, scope, impl_registry)?,
                    "call" => {
                        rewrite_qualified_call_rhs(line_no, rhs, scope, interfaces, impl_registry)?
                    }
                    _ => rhs.to_vec(),
                };
                let mut final_toks = vec![toks[0].clone(), toks[1].clone(), "=".to_string()];
                final_toks.extend(new_rhs);
                out.push((line_no, final_toks));
                *idx += 1;
            }
            lhs if lhs.starts_with('%') && toks.len() >= 3 && toks[1] == "=" => {
                let mut new_lhs = lhs.to_string();
                let mut lhs_ty = String::new();
                if let Some((r, ty)) = lhs.split_once(':') {
                    let can_ty = canonicalize_type_str(ty);
                    lhs_ty = can_ty.clone();
                    new_lhs = format!("{r}:{can_ty}");
                    scope.reg_types.insert(r.to_string(), can_ty);
                }
                if matches!(
                    toks[2].as_str(),
                    "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
                ) && toks.len() == 6
                {
                    scope.reg_types.insert(toks[5].clone(), "usize".to_string());
                }
                let rhs = &toks[2..];
                let new_rhs = match rhs[0].as_str() {
                    "call_closure" => rewrite_call_closure_rhs(line_no, rhs, Some(&lhs_ty), scope)?,
                    "call_method" => rewrite_call_method_rhs(line_no, rhs, scope, impl_registry)?,
                    "call" => {
                        rewrite_qualified_call_rhs(line_no, rhs, scope, interfaces, impl_registry)?
                    }
                    _ => rhs.to_vec(),
                };
                let mut final_toks = vec![new_lhs, "=".to_string()];
                final_toks.extend(new_rhs);
                out.push((line_no, final_toks));
                *idx += 1;
            }
            _ => {
                record_misc_reg_types(toks, &mut scope.reg_types);
                out.push((line_no, toks.clone()));
                *idx += 1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_closure_def(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    scope: &mut ScopeEnv,
    interfaces: &BTreeMap<String, InterfaceDef>,
    impl_registry: &BTreeMap<(String, String), BTreeMap<String, String>>,
    enum_variants: &HashMap<String, HashMap<String, EnumVariantMeta>>,
    closure_counter: &mut usize,
    cap_counter: &mut usize,
    lifted_closures: &mut Vec<RawFn>,
    out: &mut Vec<(usize, Vec<String>)>,
) -> Result<(), FrontendError> {
    let (hdr_line, ref hdr_toks) = stmts[*idx];
    let c_reg = hdr_toks[0]
        .split_once(':')
        .map_or(hdr_toks[0].as_str(), |(r, _)| r);
    if !is_valid_reg_token(c_reg) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ClosureError,
            hdr_line,
            format!("invalid closure binding register `{}`", hdr_toks[0]),
        ));
    }

    // Parse `closure(<caps>) (<params>) -> <ret>` (also allows space before `(<caps>)`).
    let (caps_raw, rest_after_caps) = if let Some(inner) = hdr_toks[2]
        .strip_prefix("closure(")
        .and_then(|s| s.strip_suffix(')'))
    {
        (inner, &hdr_toks[3..])
    } else if hdr_toks[2] == "closure"
        && hdr_toks.len() >= 4
        && hdr_toks[3].starts_with('(')
        && hdr_toks[3].ends_with(')')
    {
        (&hdr_toks[3][1..hdr_toks[3].len() - 1], &hdr_toks[4..])
    } else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ClosureError,
            hdr_line,
            "syntax: `%c = closure(k:%outer, ...) (%x:T, ...) -> Ret` ... `end`",
        ));
    };

    let arrow_pos = rest_after_caps
        .iter()
        .position(|t| t == "->")
        .ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::ClosureError,
                hdr_line,
                "closure header missing `-> <ret_type>`",
            )
        })?;
    if arrow_pos + 2 != rest_after_caps.len() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ClosureError,
            hdr_line,
            "closure header expects exactly one return type token after `->`",
        ));
    }
    let ret_type = canonicalize_type_str(&rest_after_caps[arrow_pos + 1]);

    // Parse explicit captures.
    let mut cap_params: Vec<(String, String)> = Vec::new();
    let mut cap_arg_regs: Vec<String> = Vec::new();
    let mut seen_inner: HashSet<String> = HashSet::new();

    if !caps_raw.trim().is_empty() {
        for part in split_top_level_commas(caps_raw) {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let (inner_reg, outer_reg) = if let Some((lhs, rhs)) = p.split_once(':') {
                let lhs_t = lhs.trim();
                let rhs_t = rhs.trim();
                let inner = if lhs_t.starts_with('%') {
                    lhs_t.to_string()
                } else {
                    format!("%{lhs_t}")
                };
                if !is_valid_reg_token(&inner) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ClosureError,
                        hdr_line,
                        format!("invalid closure capture binding `{lhs_t}`"),
                    ));
                }
                if !is_valid_reg_token(rhs_t) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ClosureError,
                        hdr_line,
                        format!("closure capture source `{rhs_t}` must be a register `%<id>`"),
                    ));
                }
                (inner, rhs_t.to_string())
            } else {
                if !is_valid_reg_token(p) {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ClosureError,
                        hdr_line,
                        format!("invalid closure capture `{p}` (expected `name:%reg` or `%reg`)"),
                    ));
                }
                (p.to_string(), p.to_string())
            };

            if !seen_inner.insert(inner_reg.clone()) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ClosureError,
                    hdr_line,
                    format!("duplicate capture binding `{inner_reg}` in closure"),
                ));
            }
            let outer_ty = scope.reg_types.get(&outer_reg).cloned().ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::ClosureError,
                    hdr_line,
                    format!("closure captures undefined outer register `{outer_reg}`"),
                )
            })?;

            // Snapshot value types at closure creation time so later `set` mutations on an outer
            // `var` do not retroactively mutate the captured value.
            let passed_reg = if is_capability_or_non_copy_type(&outer_ty) {
                outer_reg.clone()
            } else {
                let snap = format!("%__cap_{}", *cap_counter);
                *cap_counter += 1;
                out.push((
                    hdr_line,
                    vec![
                        format!("{snap}:{outer_ty}"),
                        "=".to_string(),
                        "const".to_string(),
                        outer_reg.clone(),
                    ],
                ));
                snap
            };

            cap_params.push((inner_reg, outer_ty));
            cap_arg_regs.push(passed_reg);
        }
    }

    // Parse explicit closure parameters.
    let mut closure_params: Vec<(String, String)> = Vec::new();
    for chunk in &rest_after_caps[..arrow_pos] {
        let inner = chunk
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(chunk.as_str());
        for tok in tokenize_frontend_line(inner) {
            let clean = tok.trim_end_matches(',').trim();
            if clean.is_empty() {
                continue;
            }
            let (preg, pty) = clean.split_once(':').ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::ClosureError,
                    hdr_line,
                    format!("closure parameter `{clean}` must have form `%<id>:<type>`"),
                )
            })?;
            if !is_valid_reg_token(preg) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ClosureError,
                    hdr_line,
                    format!("invalid closure parameter register `{preg}`"),
                ));
            }
            if !seen_inner.insert(preg.to_string()) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ClosureError,
                    hdr_line,
                    format!(
                        "closure parameter `{preg}` collides with a capture or earlier parameter"
                    ),
                ));
            }
            closure_params.push((preg.to_string(), canonicalize_type_str(pty)));
        }
    }

    // Collect closure body up to matching `end`.
    *idx += 1;
    let mut depth = 0usize;
    let mut raw_body: Vec<(usize, Vec<String>)> = Vec::new();
    let mut closed = false;
    while *idx < stmts.len() {
        let (bl, ref bt) = stmts[*idx];
        *idx += 1;
        if bt[0] == "end" {
            if depth == 0 {
                closed = true;
                break;
            }
            depth -= 1;
        } else {
            let brefs: Vec<&str> = bt.iter().map(String::as_str).collect();
            if matches!(
                bt[0].as_str(),
                "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
            ) || is_closure_opener(&brefs)
            {
                depth += 1;
            }
        }
        raw_body.push((bl, bt.clone()));
    }
    if !closed {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ClosureError,
            hdr_line,
            format!("unclosed `closure` block for `{c_reg}` (missing `end`)"),
        ));
    }

    // Enforce ZERO implicit captures before lifting.
    verify_no_implicit_captures(&raw_body, &cap_params, &closure_params)?;

    let lifted_name = format!("__closure_{}", *closure_counter);
    *closure_counter += 1;

    let mut lifted_params = cap_params.clone();
    lifted_params.extend(closure_params.clone());

    let mut inner_scope = ScopeEnv::default();
    for (r, t) in &lifted_params {
        inner_scope.reg_types.insert(r.clone(), t.clone());
    }
    let mut lowered_body = Vec::new();
    let mut bidx = 0usize;
    lower_phase_a_stmts(
        &raw_body,
        &mut bidx,
        &mut inner_scope,
        interfaces,
        impl_registry,
        enum_variants,
        closure_counter,
        cap_counter,
        lifted_closures,
        &mut lowered_body,
        false,
    )?;

    lifted_closures.push(RawFn {
        header: ParsedFnHeader {
            name_spec: lifted_name.clone(),
            params: lifted_params,
            ret_type: ret_type.clone(),
        },
        line: hdr_line,
        body: lowered_body,
    });

    scope.closures.insert(
        c_reg.to_string(),
        ClosureInfo {
            lifted_fn: lifted_name,
            cap_arg_regs,
            param_types: closure_params.into_iter().map(|(_, t)| t).collect(),
            ret_type,
        },
    );
    Ok(())
}

fn verify_no_implicit_captures(
    body: &[(usize, Vec<String>)],
    cap_params: &[(String, String)],
    closure_params: &[(String, String)],
) -> Result<(), FrontendError> {
    let mut defined: HashSet<String> = HashSet::new();
    for (r, _) in cap_params.iter().chain(closure_params.iter()) {
        defined.insert(r.clone());
    }
    verify_block_captures(body, &mut 0, &defined, false)
}

fn verify_block_captures(
    body: &[(usize, Vec<String>)],
    idx: &mut usize,
    parent_defined: &HashSet<String>,
    stop_on_block_end: bool,
) -> Result<(), FrontendError> {
    let mut defined = parent_defined.clone();
    while *idx < body.len() {
        let (line_no, ref toks) = body[*idx];
        if toks.is_empty() {
            *idx += 1;
            continue;
        }
        let head = toks[0].as_str();
        if stop_on_block_end && matches!(head, "end" | "else_br" | "case") {
            return Ok(());
        }

        let refs: Vec<&str> = toks.iter().map(String::as_str).collect();
        if is_closure_opener(&refs) {
            // Check outer capture sources in the nested closure header against `defined`.
            let caps_tok = if toks[2].starts_with("closure(") {
                toks[2].as_str()
            } else {
                toks.get(3).map(String::as_str).unwrap_or("")
            };
            if let Some(open) = caps_tok.find('(') {
                if let Some(close) = caps_tok.rfind(')') {
                    for part in split_top_level_commas(&caps_tok[open + 1..close]) {
                        let p = part.trim();
                        if p.is_empty() {
                            continue;
                        }
                        let src_reg = p.split_once(':').map_or(p, |(_, r)| r.trim());
                        if src_reg.starts_with('%') && !defined.contains(src_reg) {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ClosureError,
                                line_no,
                                format!(
                                    "implicit capture of outer register `{src_reg}` inside closure is forbidden; list it explicitly in `closure(...)`"
                                ),
                            ));
                        }
                    }
                }
            }
            // Bind nested closure register and skip its body (it will be verified when lifted).
            let c_reg = toks[0].split_once(':').map_or(toks[0].as_str(), |(r, _)| r);
            defined.insert(c_reg.to_string());
            *idx += 1;
            let mut depth = 0usize;
            while *idx < body.len() {
                let (_, ref bt) = body[*idx];
                *idx += 1;
                let brefs: Vec<&str> = bt.iter().map(String::as_str).collect();
                if bt[0] == "end" {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                } else if matches!(
                    bt[0].as_str(),
                    "for_range" | "par_for" | "while_lt" | "if_cond" | "match"
                ) || is_closure_opener(&brefs)
                {
                    depth += 1;
                }
            }
            continue;
        }

        match head {
            "if_cond" => {
                check_reg_used(line_no, toks.get(1).map(String::as_str), &defined)?;
                *idx += 1;
                verify_block_captures(body, idx, &defined, true)?;
                if *idx < body.len() && body[*idx].1[0] == "else_br" {
                    *idx += 1;
                    verify_block_captures(body, idx, &defined, true)?;
                }
                if *idx < body.len() && body[*idx].1[0] == "end" {
                    *idx += 1;
                }
            }
            "for_range" | "par_for" => {
                check_reg_used(line_no, toks.get(2).map(String::as_str), &defined)?;
                check_reg_used(line_no, toks.get(3).map(String::as_str), &defined)?;
                let mut inner = defined.clone();
                if let Some(i_reg) = toks.get(1) {
                    inner.insert(i_reg.clone());
                }
                *idx += 1;
                verify_block_captures(body, idx, &inner, true)?;
                if *idx < body.len() && body[*idx].1[0] == "end" {
                    *idx += 1;
                }
            }
            "while_lt" => {
                check_reg_used(line_no, toks.get(1).map(String::as_str), &defined)?;
                check_reg_used(line_no, toks.get(2).map(String::as_str), &defined)?;
                *idx += 1;
                verify_block_captures(body, idx, &defined, true)?;
                if *idx < body.len() && body[*idx].1[0] == "end" {
                    *idx += 1;
                }
            }
            "match" => {
                check_reg_used(line_no, toks.get(1).map(String::as_str), &defined)?;
                *idx += 1;
                while *idx < body.len() {
                    let (_, ref ct) = body[*idx];
                    if ct[0] == "end" {
                        *idx += 1;
                        break;
                    }
                    if ct[0] == "case" {
                        let mut inner = defined.clone();
                        for r in extract_case_binder_regs(ct) {
                            inner.insert(r);
                        }
                        *idx += 1;
                        verify_block_captures(body, idx, &inner, true)?;
                    } else {
                        *idx += 1;
                    }
                }
            }
            "var" if toks.len() >= 4 && toks[2] == "=" => {
                for t in &toks[3..] {
                    check_tokens_for_regs(line_no, t, &defined)?;
                }
                if let Some((r, _)) = toks[1].split_once(':') {
                    defined.insert(r.to_string());
                }
                *idx += 1;
            }
            "set" if toks.len() >= 4 && toks[2] == "=" => {
                check_reg_used(line_no, Some(&toks[1]), &defined)?;
                for t in &toks[3..] {
                    check_tokens_for_regs(line_no, t, &defined)?;
                }
                *idx += 1;
            }
            lhs if lhs.starts_with('%') && toks.len() >= 3 && toks[1] == "=" => {
                // `reduce_*` introduces its index register at `toks[5]`
                let is_reduce = matches!(
                    toks[2].as_str(),
                    "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
                ) && toks.len() == 6;
                if is_reduce {
                    check_reg_used(line_no, Some(&toks[3]), &defined)?;
                    check_reg_used(line_no, Some(&toks[4]), &defined)?;
                    defined.insert(toks[5].clone());
                } else {
                    for t in &toks[2..] {
                        check_tokens_for_regs(line_no, t, &defined)?;
                    }
                }
                let reg = lhs.split_once(':').map_or(lhs, |(r, _)| r);
                defined.insert(reg.to_string());
                *idx += 1;
            }
            "col_ro" | "col_mut" | "arena_alloc" | "own_alloc" | "own_ro" | "own_mut"
            | "own_move" | "try_ret" => {
                for t in toks.iter().skip(2) {
                    check_tokens_for_regs(line_no, t, &defined)?;
                }
                if let Some(binding) = toks.get(1) {
                    let r = binding.split_once(':').map_or(binding.as_str(), |(r, _)| r);
                    defined.insert(r.to_string());
                }
                *idx += 1;
            }
            "split_mut" if toks.len() == 6 => {
                check_reg_used(line_no, Some(&toks[1]), &defined)?;
                check_reg_used(line_no, Some(&toks[2]), &defined)?;
                defined.insert(toks[4].clone());
                defined.insert(toks[5].clone());
                *idx += 1;
            }
            _ => {
                for t in toks.iter().skip(1) {
                    check_tokens_for_regs(line_no, t, &defined)?;
                }
                *idx += 1;
            }
        }
    }
    Ok(())
}

fn check_reg_used(
    line_no: usize,
    tok: Option<&str>,
    defined: &HashSet<String>,
) -> Result<(), FrontendError> {
    if let Some(t) = tok {
        if t.starts_with('%') && !defined.contains(t) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ClosureError,
                line_no,
                format!(
                    "implicit capture of outer register `{t}` inside closure is forbidden; list it explicitly in `closure(...)`"
                ),
            ));
        }
    }
    Ok(())
}

fn check_tokens_for_regs(
    line_no: usize,
    tok: &str,
    defined: &HashSet<String>,
) -> Result<(), FrontendError> {
    if tok.starts_with('%') {
        let reg = tok.split_once(':').map_or(tok, |(r, _)| r);
        return check_reg_used(line_no, Some(reg), defined);
    }
    // Also inspect `Enum::Variant(%a, %b)` parenthesized arguments.
    if let Some(open) = tok.find('(') {
        if tok.ends_with(')') && !tok.starts_with("fn(") {
            for part in split_top_level_commas(&tok[open + 1..tok.len() - 1]) {
                let p = part.trim();
                if p.starts_with('%') {
                    check_reg_used(line_no, Some(p), defined)?;
                }
            }
        }
    }
    Ok(())
}

fn rewrite_call_closure_rhs(
    line_no: usize,
    rhs: &[String],
    expected_ret: Option<&str>,
    scope: &ScopeEnv,
) -> Result<Vec<String>, FrontendError> {
    if rhs.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ClosureError,
            line_no,
            "syntax: `call_closure %c [args...]`",
        ));
    }
    let c_reg = &rhs[1];
    let info = scope.closures.get(c_reg).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ClosureError,
            line_no,
            format!("`{c_reg}` is not a defined closure in `call_closure`"),
        )
    })?;
    let args = &rhs[2..];
    if args.len() != info.param_types.len() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ClosureError,
            line_no,
            format!(
                "closure `{c_reg}` expects {} argument(s), got {}",
                info.param_types.len(),
                args.len()
            ),
        ));
    }
    if let Some(exp_ret) = expected_ret {
        if !exp_ret.is_empty() && canonicalize_type_str(exp_ret) != info.ret_type {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ClosureError,
                line_no,
                format!(
                    "closure `{c_reg}` returns `{}`, got destination type `{exp_ret}`",
                    info.ret_type
                ),
            ));
        }
    }
    for (i, (arg, exp_ty)) in args.iter().zip(info.param_types.iter()).enumerate() {
        validate_arg_against_type(
            line_no,
            &format!("call_closure {c_reg} arg #{i}"),
            arg,
            exp_ty,
            &scope.reg_types,
            FrontendErrorKind::ClosureError,
        )?;
    }

    let mut out = vec!["call".to_string(), info.lifted_fn.clone()];
    out.extend(info.cap_arg_regs.iter().cloned());
    out.extend(args.iter().cloned());
    Ok(out)
}

fn rewrite_call_method_rhs(
    line_no: usize,
    rhs: &[String],
    scope: &ScopeEnv,
    impl_registry: &BTreeMap<(String, String), BTreeMap<String, String>>,
) -> Result<Vec<String>, FrontendError> {
    if rhs.len() < 3 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            "syntax: `call_method %recv <method> [args...]`",
        ));
    }
    let recv = &rhs[1];
    let method = &rhs[2];
    let recv_ty = scope.reg_types.get(recv).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("receiver `{recv}` in `call_method` is not a defined register"),
        )
    })?;
    let fn_name = resolve_unique_impl_method(line_no, recv_ty, method, impl_registry)?;
    let mut out = vec!["call".to_string(), fn_name, recv.clone()];
    out.extend_from_slice(&rhs[3..]);
    Ok(out)
}

fn rewrite_qualified_call_rhs(
    line_no: usize,
    rhs: &[String],
    scope: &ScopeEnv,
    interfaces: &BTreeMap<String, InterfaceDef>,
    impl_registry: &BTreeMap<(String, String), BTreeMap<String, String>>,
) -> Result<Vec<String>, FrontendError> {
    if rhs.len() < 2 {
        return Ok(rhs.to_vec());
    }
    let callee = &rhs[1];
    let Some((qual, method)) = callee.split_once("::") else {
        return Ok(rhs.to_vec());
    };
    if rhs.len() < 3 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("interface method call `{callee}` requires a receiver argument"),
        ));
    }
    let recv = &rhs[2];
    let fn_name = if interfaces.contains_key(qual) {
        let recv_ty = scope.reg_types.get(recv).ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                line_no,
                format!("receiver `{recv}` in `call {callee}` is not a defined register"),
            )
        })?;
        let key = (qual.to_string(), canonicalize_type_str(recv_ty));
        let methods = impl_registry.get(&key).ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                line_no,
                format!("type `{recv_ty}` does not implement interface `{qual}`"),
            )
        })?;
        methods
            .get(method)
            .ok_or_else(|| {
                FrontendError::at_line(
                    FrontendErrorKind::InterfaceViolation,
                    line_no,
                    format!("interface `{qual}` has no method `{method}`"),
                )
            })?
            .clone()
    } else {
        resolve_unique_impl_method(line_no, &canonicalize_type_str(qual), method, impl_registry)?
    };
    let mut out = vec!["call".to_string(), fn_name];
    out.extend_from_slice(&rhs[2..]);
    Ok(out)
}

fn resolve_unique_impl_method(
    line_no: usize,
    concrete_ty: &str,
    method: &str,
    impl_registry: &BTreeMap<(String, String), BTreeMap<String, String>>,
) -> Result<String, FrontendError> {
    let mut matches: Vec<(&str, &str)> = Vec::new();
    for ((iface, cty), mmap) in impl_registry {
        if cty == concrete_ty {
            if let Some(fn_name) = mmap.get(method) {
                matches.push((iface.as_str(), fn_name.as_str()));
            }
        }
    }
    match matches.len() {
        0 => Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("no `impl` for type `{concrete_ty}` provides method `{method}`"),
        )),
        1 => Ok(matches[0].1.to_string()),
        _ => {
            let ifaces: Vec<&str> = matches.iter().map(|(i, _)| *i).collect();
            Err(FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                line_no,
                format!(
                    "ambiguous method `{method}` on `{concrete_ty}` (implemented by {}); qualify as `<Interface>::{method}`",
                    ifaces.join(", ")
                ),
            ))
        }
    }
}

// ---------------------------------------------------------------------------
// Phase B: `dyn<Interface>`, `make_dyn`, `call_dyn`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn lower_phase_b_stmts(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    reg_types: &mut HashMap<String, String>,
    interfaces: &BTreeMap<String, InterfaceDef>,
    interface_impls: &BTreeMap<String, Vec<String>>,
    enum_variants: &HashMap<String, HashMap<String, EnumVariantMeta>>,
    needed_dyn_dispatchers: &mut BTreeSet<(String, String)>,
    dz_counter: &mut usize,
    out: &mut Vec<(usize, Vec<String>)>,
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
            "if_cond" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut then_regs = reg_types.clone();
                lower_phase_b_stmts(
                    stmts,
                    idx,
                    &mut then_regs,
                    interfaces,
                    interface_impls,
                    enum_variants,
                    needed_dyn_dispatchers,
                    dz_counter,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "else_br" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                    let mut else_regs = reg_types.clone();
                    lower_phase_b_stmts(
                        stmts,
                        idx,
                        &mut else_regs,
                        interfaces,
                        interface_impls,
                        enum_variants,
                        needed_dyn_dispatchers,
                        dz_counter,
                        out,
                        true,
                    )?;
                }
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "for_range" | "par_for" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut inner = reg_types.clone();
                if toks.len() >= 2 {
                    inner.insert(toks[1].clone(), "usize".to_string());
                }
                lower_phase_b_stmts(
                    stmts,
                    idx,
                    &mut inner,
                    interfaces,
                    interface_impls,
                    enum_variants,
                    needed_dyn_dispatchers,
                    dz_counter,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "while_lt" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut inner = reg_types.clone();
                lower_phase_b_stmts(
                    stmts,
                    idx,
                    &mut inner,
                    interfaces,
                    interface_impls,
                    enum_variants,
                    needed_dyn_dispatchers,
                    dz_counter,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "match" => {
                let enum_name = toks.get(2).cloned().unwrap_or_default();
                out.push((line_no, toks.clone()));
                *idx += 1;
                while *idx < stmts.len() {
                    let (cl, ref ct) = stmts[*idx];
                    if ct[0] == "end" {
                        out.push((cl, ct.clone()));
                        *idx += 1;
                        break;
                    }
                    if ct[0] == "case" {
                        out.push((cl, ct.clone()));
                        let mut inner = reg_types.clone();
                        bind_case_types(ct, &enum_name, enum_variants, &mut inner);
                        *idx += 1;
                        lower_phase_b_stmts(
                            stmts,
                            idx,
                            &mut inner,
                            interfaces,
                            interface_impls,
                            enum_variants,
                            needed_dyn_dispatchers,
                            dz_counter,
                            out,
                            true,
                        )?;
                    } else {
                        out.push((cl, ct.clone()));
                        *idx += 1;
                    }
                }
            }
            "call_dyn" => {
                let rewritten = rewrite_call_dyn_rhs(
                    line_no,
                    toks,
                    None,
                    reg_types,
                    interfaces,
                    needed_dyn_dispatchers,
                )?;
                out.push((line_no, rewritten));
                *idx += 1;
            }
            "var" if toks.len() >= 4 && toks[2] == "=" => {
                let (r, raw_ty) = toks[1].split_once(':').ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("`var` binding `{}` must declare `%<id>:<type>`", toks[1]),
                    )
                })?;
                let orig_ty = canonicalize_type_str(raw_ty);
                let lowered_ty = rewrite_dyn_types(&orig_ty);
                let rhs = &toks[3..];
                let (prefix_stmts, new_rhs) = match rhs[0].as_str() {
                    "make_dyn" => lower_make_dyn_rhs(
                        line_no,
                        rhs,
                        &orig_ty,
                        reg_types,
                        interfaces,
                        interface_impls,
                        dz_counter,
                    )?,
                    "call_dyn" => (
                        Vec::new(),
                        rewrite_call_dyn_rhs(
                            line_no,
                            rhs,
                            Some(&orig_ty),
                            reg_types,
                            interfaces,
                            needed_dyn_dispatchers,
                        )?,
                    ),
                    _ => (Vec::new(), rewrite_dyn_types_in_rhs(rhs)),
                };
                out.extend(prefix_stmts);
                let mut line_toks = vec![
                    "var".to_string(),
                    format!("{r}:{lowered_ty}"),
                    "=".to_string(),
                ];
                line_toks.extend(new_rhs);
                out.push((line_no, line_toks));
                reg_types.insert(r.to_string(), orig_ty);
                *idx += 1;
            }
            "set" if toks.len() >= 4 && toks[2] == "=" => {
                let dst_reg = &toks[1];
                let dst_ty = reg_types.get(dst_reg).cloned();
                let rhs = &toks[3..];
                let (prefix_stmts, new_rhs) = match rhs[0].as_str() {
                    "make_dyn" => {
                        let exp = dst_ty.as_deref().ok_or_else(|| {
                            FrontendError::at_line(
                                FrontendErrorKind::InterfaceViolation,
                                line_no,
                                format!("`set` target `{dst_reg}` is not a defined `dyn<Interface>` variable"),
                            )
                        })?;
                        lower_make_dyn_rhs(
                            line_no,
                            rhs,
                            exp,
                            reg_types,
                            interfaces,
                            interface_impls,
                            dz_counter,
                        )?
                    }
                    "call_dyn" => (
                        Vec::new(),
                        rewrite_call_dyn_rhs(
                            line_no,
                            rhs,
                            dst_ty.as_deref(),
                            reg_types,
                            interfaces,
                            needed_dyn_dispatchers,
                        )?,
                    ),
                    _ => (Vec::new(), rewrite_dyn_types_in_rhs(rhs)),
                };
                out.extend(prefix_stmts);
                let mut line_toks = vec!["set".to_string(), dst_reg.clone(), "=".to_string()];
                line_toks.extend(new_rhs);
                out.push((line_no, line_toks));
                *idx += 1;
            }
            lhs if lhs.starts_with('%') && toks.len() >= 3 && toks[1] == "=" => {
                let (r, raw_ty) = lhs.split_once(':').ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("SSA binding `{lhs}` must declare `%<id>:<type>`"),
                    )
                })?;
                let orig_ty = canonicalize_type_str(raw_ty);
                let lowered_ty = rewrite_dyn_types(&orig_ty);
                let rhs = &toks[2..];
                let (prefix_stmts, new_rhs) = match rhs[0].as_str() {
                    "make_dyn" => lower_make_dyn_rhs(
                        line_no,
                        rhs,
                        &orig_ty,
                        reg_types,
                        interfaces,
                        interface_impls,
                        dz_counter,
                    )?,
                    "call_dyn" => (
                        Vec::new(),
                        rewrite_call_dyn_rhs(
                            line_no,
                            rhs,
                            Some(&orig_ty),
                            reg_types,
                            interfaces,
                            needed_dyn_dispatchers,
                        )?,
                    ),
                    _ => (Vec::new(), rewrite_dyn_types_in_rhs(rhs)),
                };
                out.extend(prefix_stmts);
                let mut line_toks = vec![format!("{r}:{lowered_ty}"), "=".to_string()];
                line_toks.extend(new_rhs);
                out.push((line_no, line_toks));
                if matches!(
                    toks[2].as_str(),
                    "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
                ) && toks.len() == 6
                {
                    reg_types.insert(toks[5].clone(), "usize".to_string());
                }
                reg_types.insert(r.to_string(), orig_ty);
                *idx += 1;
            }
            _ => {
                record_misc_reg_types(toks, reg_types);
                out.push((line_no, toks.clone()));
                *idx += 1;
            }
        }
    }
    Ok(())
}

fn rewrite_dyn_types_in_rhs(rhs: &[String]) -> Vec<String> {
    let mut out = rhs.to_vec();
    if matches!(
        out.first().map(String::as_str),
        Some("arr_make" | "zero_val")
    ) && out.len() >= 2
    {
        out[1] = rewrite_dyn_types(&out[1]);
    }
    out
}

type MakeDynLowered = (Vec<(usize, Vec<String>)>, Vec<String>);

#[allow(clippy::too_many_arguments)]
fn lower_make_dyn_rhs(
    line_no: usize,
    rhs: &[String],
    expected_dst_ty: &str,
    reg_types: &HashMap<String, String>,
    interfaces: &BTreeMap<String, InterfaceDef>,
    interface_impls: &BTreeMap<String, Vec<String>>,
    dz_counter: &mut usize,
) -> Result<MakeDynLowered, FrontendError> {
    if rhs.len() != 4 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            "syntax: `make_dyn <Interface> <ConcreteType> <val>`",
        ));
    }
    let iface_name = &rhs[1];
    let concrete_ty = canonicalize_type_str(&rhs[2]);
    let val_tok = &rhs[3];

    let expected_iface = extract_dyn_interface(expected_dst_ty).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("`make_dyn {iface_name} ...` must bind to `dyn<{iface_name}>`, got `{expected_dst_ty}`"),
        )
    })?;
    if expected_iface != iface_name {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("`make_dyn {iface_name}` cannot bind to `dyn<{expected_iface}>`"),
        ));
    }
    if !interfaces.contains_key(iface_name) {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("unknown interface `{iface_name}` in `make_dyn`"),
        ));
    }
    let impl_types = interface_impls.get(iface_name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("interface `{iface_name}` has no `impl`s"),
        )
    })?;
    let tag_idx = impl_types
        .iter()
        .position(|t| t == &concrete_ty)
        .ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                line_no,
                format!("type `{concrete_ty}` does not implement interface `{iface_name}`"),
            )
        })?;

    validate_arg_against_type(
        line_no,
        &format!("make_dyn {iface_name} {concrete_ty}"),
        val_tok,
        &concrete_ty,
        reg_types,
        FrontendErrorKind::InterfaceViolation,
    )?;

    let mut prefix = Vec::new();
    let mut make_toks = vec![
        "struct_make".to_string(),
        dyn_struct_name(iface_name),
        tag_idx.to_string(),
    ];
    for (k, k_ty) in impl_types.iter().enumerate() {
        if k == tag_idx {
            make_toks.push(val_tok.clone());
        } else {
            let zreg = format!("%__dz_{}", *dz_counter);
            *dz_counter += 1;
            let k_lowered = rewrite_dyn_types(k_ty);
            prefix.push((
                line_no,
                vec![
                    format!("{zreg}:{k_lowered}"),
                    "=".to_string(),
                    "zero_val".to_string(),
                    k_lowered,
                ],
            ));
            make_toks.push(zreg);
        }
    }
    Ok((prefix, make_toks))
}

fn rewrite_call_dyn_rhs(
    line_no: usize,
    rhs: &[String],
    expected_ret: Option<&str>,
    reg_types: &HashMap<String, String>,
    interfaces: &BTreeMap<String, InterfaceDef>,
    needed_dyn_dispatchers: &mut BTreeSet<(String, String)>,
) -> Result<Vec<String>, FrontendError> {
    if rhs.len() < 3 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            "syntax: `call_dyn %d <method> [args...]`",
        ));
    }
    let dyn_reg = &rhs[1];
    let method_name = &rhs[2];
    let args = &rhs[3..];

    let dyn_ty = reg_types.get(dyn_reg).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("`call_dyn` receiver `{dyn_reg}` is not a defined register"),
        )
    })?;
    let iface_name = extract_dyn_interface(dyn_ty).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!(
                "`call_dyn` receiver `{dyn_reg}` has type `{dyn_ty}`, expected `dyn<Interface>`"
            ),
        )
    })?;
    let iface = interfaces.get(iface_name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("unknown interface `{iface_name}` in `call_dyn`"),
        )
    })?;
    let method = iface.method(method_name).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!("interface `{iface_name}` has no method `{method_name}`"),
        )
    })?;
    let expected_args = &method.params[1..];
    if args.len() != expected_args.len() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::InterfaceViolation,
            line_no,
            format!(
                "`call_dyn {iface_name}::{method_name}` expects {} argument(s), got {}",
                expected_args.len(),
                args.len()
            ),
        ));
    }
    for (i, (arg, (_, exp_ty))) in args.iter().zip(expected_args.iter()).enumerate() {
        validate_arg_against_type(
            line_no,
            &format!("call_dyn {iface_name}::{method_name} arg #{i}"),
            arg,
            exp_ty,
            reg_types,
            FrontendErrorKind::InterfaceViolation,
        )?;
    }
    if let Some(exp_ret) = expected_ret {
        if canonicalize_type_str(exp_ret) != method.ret_type {
            return Err(FrontendError::at_line(
                FrontendErrorKind::InterfaceViolation,
                line_no,
                format!(
                    "`call_dyn {iface_name}::{method_name}` returns `{}`, got destination type `{exp_ret}`",
                    method.ret_type
                ),
            ));
        }
    }

    needed_dyn_dispatchers.insert((iface_name.to_string(), method_name.clone()));
    let mut out = vec![
        "call".to_string(),
        dyn_dispatch_fn_name(iface_name, method_name),
        dyn_reg.clone(),
    ];
    out.extend(args.iter().cloned());
    Ok(out)
}

fn build_dyn_dispatcher_fn(
    iface_name: &str,
    method: &InterfaceMethod,
    impl_types: &[String],
    impl_registry: &BTreeMap<(String, String), BTreeMap<String, String>>,
) -> RawFn {
    let dyn_ty = dyn_struct_name(iface_name);
    let mut params = vec![("%__dyn_self".to_string(), dyn_ty)];
    let mut arg_regs = Vec::new();
    for (i, (_, pty)) in method.params.iter().skip(1).enumerate() {
        let r = format!("%__dyn_a{i}");
        params.push((r.clone(), rewrite_dyn_types(pty)));
        arg_regs.push(r);
    }
    let ret_ty = rewrite_dyn_types(&method.ret_type);
    let mut body: Vec<(usize, Vec<String>)> = Vec::new();

    if impl_types.len() == 1 {
        let cty = &impl_types[0];
        let fn_name = &impl_registry[&(iface_name.to_string(), cty.clone())][&method.name];
        emit_dyn_arm(&mut body, 0, cty, fn_name, &arg_regs, &ret_ty);
    } else {
        body.push((
            method.line,
            vec![
                "%__dyn_tag:u8".to_string(),
                "=".to_string(),
                "field_get".to_string(),
                "%__dyn_self".to_string(),
                "__tag".to_string(),
            ],
        ));
        emit_dyn_chain(
            &mut body,
            0,
            iface_name,
            &method.name,
            impl_types,
            impl_registry,
            &arg_regs,
            &ret_ty,
            method.line,
        );
    }

    RawFn {
        header: ParsedFnHeader {
            name_spec: dyn_dispatch_fn_name(iface_name, &method.name),
            params,
            ret_type: ret_ty,
        },
        line: method.line,
        body,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_dyn_chain(
    body: &mut Vec<(usize, Vec<String>)>,
    idx: usize,
    iface_name: &str,
    method_name: &str,
    impl_types: &[String],
    impl_registry: &BTreeMap<(String, String), BTreeMap<String, String>>,
    arg_regs: &[String],
    ret_ty: &str,
    line: usize,
) {
    let cty = &impl_types[idx];
    let fn_name = &impl_registry[&(iface_name.to_string(), cty.clone())][method_name];
    if idx + 1 == impl_types.len() {
        emit_dyn_arm(body, idx, cty, fn_name, arg_regs, ret_ty);
        return;
    }
    let cond = format!("%__dyn_c{idx}");
    body.push((
        line,
        vec![
            format!("{cond}:bool"),
            "=".to_string(),
            "eq".to_string(),
            "%__dyn_tag".to_string(),
            idx.to_string(),
        ],
    ));
    body.push((line, vec!["if_cond".to_string(), cond]));
    emit_dyn_arm(body, idx, cty, fn_name, arg_regs, ret_ty);
    body.push((line, vec!["else_br".to_string()]));
    emit_dyn_chain(
        body,
        idx + 1,
        iface_name,
        method_name,
        impl_types,
        impl_registry,
        arg_regs,
        ret_ty,
        line,
    );
    body.push((line, vec!["end".to_string()]));
}

fn emit_dyn_arm(
    body: &mut Vec<(usize, Vec<String>)>,
    idx: usize,
    concrete_ty: &str,
    fn_name: &str,
    arg_regs: &[String],
    ret_ty: &str,
) {
    let vreg = format!("%__dyn_v{idx}");
    let lowered_cty = rewrite_dyn_types(concrete_ty);
    body.push((
        0,
        vec![
            format!("{vreg}:{lowered_cty}"),
            "=".to_string(),
            "field_get".to_string(),
            "%__dyn_self".to_string(),
            format!("__v{idx}"),
        ],
    ));
    if ret_ty == "void" {
        let mut call_toks = vec!["call".to_string(), fn_name.to_string(), vreg];
        call_toks.extend(arg_regs.iter().cloned());
        body.push((0, call_toks));
        body.push((0, vec!["ret".to_string()]));
    } else {
        let rreg = format!("%__dyn_r{idx}");
        let mut call_toks = vec![
            format!("{rreg}:{ret_ty}"),
            "=".to_string(),
            "call".to_string(),
            fn_name.to_string(),
            vreg,
        ];
        call_toks.extend(arg_regs.iter().cloned());
        body.push((0, call_toks));
        body.push((0, vec!["ret".to_string(), rreg]));
    }
}

// ---------------------------------------------------------------------------
// Phase C: Function Pointers (`fn(Args...) -> Ret`, `fn_ref`, `call_fn`)
// ---------------------------------------------------------------------------

fn collect_fn_refs_in_stmts(
    stmts: &[(usize, Vec<String>)],
    reg_types: &mut HashMap<String, String>,
    fn_sigs: &HashMap<String, (Vec<String>, String)>,
    enum_variants: &HashMap<String, HashMap<String, EnumVariantMeta>>,
    sig_targets: &mut BTreeMap<String, Vec<String>>,
    sig_ids: &mut BTreeMap<String, usize>,
) -> Result<(), FrontendError> {
    let mut cur_enum = String::new();
    for (line_no, toks) in stmts {
        if toks.is_empty() {
            continue;
        }
        let head = toks[0].as_str();
        if head == "match" && toks.len() >= 3 {
            cur_enum = toks[2].clone();
            continue;
        }
        if head == "case" {
            bind_case_types(toks, &cur_enum, enum_variants, reg_types);
            continue;
        }
        if matches!(head, "for_range" | "par_for") && toks.len() >= 2 {
            reg_types.insert(toks[1].clone(), "usize".to_string());
            continue;
        }
        if head == "var" && toks.len() >= 4 && toks[2] == "=" {
            if let Some((r, ty)) = toks[1].split_once(':') {
                let cty = canonicalize_type_str(ty);
                if toks[3] == "fn_ref" {
                    register_fn_ref(*line_no, &toks[3..], &cty, fn_sigs, sig_targets, sig_ids)?;
                }
                reg_types.insert(r.to_string(), cty);
            }
            continue;
        }
        if head == "set" && toks.len() >= 4 && toks[2] == "=" {
            if toks[3] == "fn_ref" {
                let dst_ty = reg_types.get(&toks[1]).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::FnPtrMismatch,
                        *line_no,
                        format!(
                            "`set` target `{}` is not a defined function pointer variable",
                            toks[1]
                        ),
                    )
                })?;
                register_fn_ref(*line_no, &toks[3..], dst_ty, fn_sigs, sig_targets, sig_ids)?;
            }
            continue;
        }
        if head.starts_with('%') && toks.len() >= 3 && toks[1] == "=" {
            if let Some((r, ty)) = head.split_once(':') {
                let cty = canonicalize_type_str(ty);
                if toks[2] == "fn_ref" {
                    register_fn_ref(*line_no, &toks[2..], &cty, fn_sigs, sig_targets, sig_ids)?;
                }
                if matches!(
                    toks[2].as_str(),
                    "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
                ) && toks.len() == 6
                {
                    reg_types.insert(toks[5].clone(), "usize".to_string());
                }
                reg_types.insert(r.to_string(), cty);
            }
            continue;
        }
        record_misc_reg_types(toks, reg_types);
    }
    Ok(())
}

fn register_fn_ref(
    line_no: usize,
    rhs: &[String],
    expected_fn_ty: &str,
    fn_sigs: &HashMap<String, (Vec<String>, String)>,
    sig_targets: &mut BTreeMap<String, Vec<String>>,
    sig_ids: &mut BTreeMap<String, usize>,
) -> Result<u32, FrontendError> {
    if rhs.len() != 2 || rhs[0] != "fn_ref" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            "syntax: `fn_ref <fn_name>`",
        ));
    }
    let callee = &rhs[1];
    let (exp_params, exp_ret) = parse_fn_ptr_type(expected_fn_ty).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            format!(
                "`fn_ref {callee}` must bind to a `fn(...) -> ...` type, got `{expected_fn_ty}`"
            ),
        )
    })?;
    let (got_params, got_ret) = fn_sigs.get(callee).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::UnknownSymbol,
            line_no,
            format!("`fn_ref` references undefined function `{callee}`"),
        )
    })?;
    if got_params != &exp_params || got_ret != &exp_ret {
        return Err(FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            format!(
                "`fn_ref {callee}` signature mismatch: expected `fn({}) -> {exp_ret}`, but `{callee}` has signature `fn({}) -> {got_ret}`",
                exp_params.join(", "),
                got_params.join(", ")
            ),
        ));
    }

    let sig_key = canonicalize_type_str(expected_fn_ty);
    let next_id = sig_ids.len();
    sig_ids.entry(sig_key.clone()).or_insert(next_id);
    let targets = sig_targets.entry(sig_key).or_default();
    if let Some(pos) = targets.iter().position(|t| t == callee) {
        Ok(pos as u32)
    } else {
        let tag = targets.len() as u32;
        targets.push(callee.clone());
        Ok(tag)
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_phase_c_stmts(
    stmts: &[(usize, Vec<String>)],
    idx: &mut usize,
    reg_types: &mut HashMap<String, String>,
    enum_variants: &HashMap<String, HashMap<String, EnumVariantMeta>>,
    sig_targets: &BTreeMap<String, Vec<String>>,
    sig_ids: &BTreeMap<String, usize>,
    needed_fn_dispatchers: &mut BTreeSet<String>,
    out: &mut Vec<(usize, Vec<String>)>,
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
            "if_cond" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut t_regs = reg_types.clone();
                lower_phase_c_stmts(
                    stmts,
                    idx,
                    &mut t_regs,
                    enum_variants,
                    sig_targets,
                    sig_ids,
                    needed_fn_dispatchers,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "else_br" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                    let mut e_regs = reg_types.clone();
                    lower_phase_c_stmts(
                        stmts,
                        idx,
                        &mut e_regs,
                        enum_variants,
                        sig_targets,
                        sig_ids,
                        needed_fn_dispatchers,
                        out,
                        true,
                    )?;
                }
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "for_range" | "par_for" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut inner = reg_types.clone();
                if toks.len() >= 2 {
                    inner.insert(toks[1].clone(), "usize".to_string());
                }
                lower_phase_c_stmts(
                    stmts,
                    idx,
                    &mut inner,
                    enum_variants,
                    sig_targets,
                    sig_ids,
                    needed_fn_dispatchers,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "while_lt" => {
                out.push((line_no, toks.clone()));
                *idx += 1;
                let mut inner = reg_types.clone();
                lower_phase_c_stmts(
                    stmts,
                    idx,
                    &mut inner,
                    enum_variants,
                    sig_targets,
                    sig_ids,
                    needed_fn_dispatchers,
                    out,
                    true,
                )?;
                if *idx < stmts.len() && stmts[*idx].1[0] == "end" {
                    out.push(stmts[*idx].clone());
                    *idx += 1;
                }
            }
            "match" => {
                let enum_name = toks.get(2).cloned().unwrap_or_default();
                out.push((line_no, toks.clone()));
                *idx += 1;
                while *idx < stmts.len() {
                    let (cl, ref ct) = stmts[*idx];
                    if ct[0] == "end" {
                        out.push((cl, ct.clone()));
                        *idx += 1;
                        break;
                    }
                    if ct[0] == "case" {
                        out.push((cl, ct.clone()));
                        let mut inner = reg_types.clone();
                        bind_case_types(ct, &enum_name, enum_variants, &mut inner);
                        *idx += 1;
                        lower_phase_c_stmts(
                            stmts,
                            idx,
                            &mut inner,
                            enum_variants,
                            sig_targets,
                            sig_ids,
                            needed_fn_dispatchers,
                            out,
                            true,
                        )?;
                    } else {
                        out.push((cl, ct.clone()));
                        *idx += 1;
                    }
                }
            }
            "call_fn" => {
                let rewritten = rewrite_call_fn_rhs(
                    line_no,
                    toks,
                    None,
                    reg_types,
                    sig_targets,
                    sig_ids,
                    needed_fn_dispatchers,
                )?;
                out.push((line_no, rewritten));
                *idx += 1;
            }
            "var" if toks.len() >= 4 && toks[2] == "=" => {
                let (r, raw_ty) = toks[1].split_once(':').ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("`var` binding `{}` must declare `%<id>:<type>`", toks[1]),
                    )
                })?;
                let orig_ty = canonicalize_type_str(raw_ty);
                let lowered_ty = rewrite_fn_ptr_types_to_u32(&orig_ty);
                let rhs = &toks[3..];
                let new_rhs = match rhs[0].as_str() {
                    "fn_ref" => {
                        let tag = lookup_fn_ref_tag(&orig_ty, &rhs[1], sig_targets);
                        vec![tag.to_string()]
                    }
                    "call_fn" => rewrite_call_fn_rhs(
                        line_no,
                        rhs,
                        Some(&orig_ty),
                        reg_types,
                        sig_targets,
                        sig_ids,
                        needed_fn_dispatchers,
                    )?,
                    _ => rewrite_fn_ptr_types_in_rhs(rhs),
                };
                let mut line_toks = vec![
                    "var".to_string(),
                    format!("{r}:{lowered_ty}"),
                    "=".to_string(),
                ];
                line_toks.extend(new_rhs);
                out.push((line_no, line_toks));
                reg_types.insert(r.to_string(), orig_ty);
                *idx += 1;
            }
            "set" if toks.len() >= 4 && toks[2] == "=" => {
                let dst_reg = &toks[1];
                let dst_ty = reg_types.get(dst_reg).cloned();
                let rhs = &toks[3..];
                let new_rhs = match rhs[0].as_str() {
                    "fn_ref" => {
                        let exp = dst_ty.as_deref().unwrap_or("");
                        let tag = lookup_fn_ref_tag(exp, &rhs[1], sig_targets);
                        vec![tag.to_string()]
                    }
                    "call_fn" => rewrite_call_fn_rhs(
                        line_no,
                        rhs,
                        dst_ty.as_deref(),
                        reg_types,
                        sig_targets,
                        sig_ids,
                        needed_fn_dispatchers,
                    )?,
                    _ => rewrite_fn_ptr_types_in_rhs(rhs),
                };
                let mut line_toks = vec!["set".to_string(), dst_reg.clone(), "=".to_string()];
                line_toks.extend(new_rhs);
                out.push((line_no, line_toks));
                *idx += 1;
            }
            lhs if lhs.starts_with('%') && toks.len() >= 3 && toks[1] == "=" => {
                let (r, raw_ty) = lhs.split_once(':').ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line_no,
                        format!("SSA binding `{lhs}` must declare `%<id>:<type>`"),
                    )
                })?;
                let orig_ty = canonicalize_type_str(raw_ty);
                let lowered_ty = rewrite_fn_ptr_types_to_u32(&orig_ty);
                let rhs = &toks[2..];
                let new_rhs = match rhs[0].as_str() {
                    "fn_ref" => {
                        let tag = lookup_fn_ref_tag(&orig_ty, &rhs[1], sig_targets);
                        vec!["const".to_string(), tag.to_string()]
                    }
                    "call_fn" => rewrite_call_fn_rhs(
                        line_no,
                        rhs,
                        Some(&orig_ty),
                        reg_types,
                        sig_targets,
                        sig_ids,
                        needed_fn_dispatchers,
                    )?,
                    _ => rewrite_fn_ptr_types_in_rhs(rhs),
                };
                let mut line_toks = vec![format!("{r}:{lowered_ty}"), "=".to_string()];
                line_toks.extend(new_rhs);
                out.push((line_no, line_toks));
                if matches!(
                    toks[2].as_str(),
                    "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
                ) && toks.len() == 6
                {
                    reg_types.insert(toks[5].clone(), "usize".to_string());
                }
                reg_types.insert(r.to_string(), orig_ty);
                *idx += 1;
            }
            _ => {
                record_misc_reg_types(toks, reg_types);
                out.push((line_no, toks.clone()));
                *idx += 1;
            }
        }
    }
    Ok(())
}

fn rewrite_fn_ptr_types_in_rhs(rhs: &[String]) -> Vec<String> {
    let mut out = rhs.to_vec();
    if matches!(
        out.first().map(String::as_str),
        Some("arr_make" | "zero_val")
    ) && out.len() >= 2
    {
        out[1] = rewrite_fn_ptr_types_to_u32(&out[1]);
    }
    out
}

fn lookup_fn_ref_tag(
    sig_key: &str,
    callee: &str,
    sig_targets: &BTreeMap<String, Vec<String>>,
) -> u32 {
    sig_targets
        .get(sig_key)
        .and_then(|v| v.iter().position(|t| t == callee))
        .unwrap_or(0) as u32
}

#[allow(clippy::too_many_arguments)]
fn rewrite_call_fn_rhs(
    line_no: usize,
    rhs: &[String],
    expected_ret: Option<&str>,
    reg_types: &HashMap<String, String>,
    sig_targets: &BTreeMap<String, Vec<String>>,
    sig_ids: &BTreeMap<String, usize>,
    needed_fn_dispatchers: &mut BTreeSet<String>,
) -> Result<Vec<String>, FrontendError> {
    if rhs.len() < 2 {
        return Err(FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            "syntax: `call_fn %f [args...]`",
        ));
    }
    let f_reg = &rhs[1];
    let args = &rhs[2..];
    let f_ty = reg_types.get(f_reg).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            format!("`call_fn` target `{f_reg}` is not a defined register"),
        )
    })?;
    let (param_tys, ret_ty) = parse_fn_ptr_type(f_ty).ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            format!("`call_fn` target `{f_reg}` has non-function type `{f_ty}`"),
        )
    })?;
    if args.len() != param_tys.len() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            format!(
                "`call_fn {f_reg}` expects {} argument(s), got {}",
                param_tys.len(),
                args.len()
            ),
        ));
    }
    for (i, (arg, exp_ty)) in args.iter().zip(param_tys.iter()).enumerate() {
        validate_arg_against_type(
            line_no,
            &format!("call_fn {f_reg} arg #{i}"),
            arg,
            exp_ty,
            reg_types,
            FrontendErrorKind::FnPtrMismatch,
        )?;
    }
    if let Some(exp_ret) = expected_ret {
        if canonicalize_type_str(exp_ret) != ret_ty {
            return Err(FrontendError::at_line(
                FrontendErrorKind::FnPtrMismatch,
                line_no,
                format!("`call_fn {f_reg}` returns `{ret_ty}`, got destination type `{exp_ret}`"),
            ));
        }
    }

    let sig_key = canonicalize_type_str(f_ty);
    let Some(targets) = sig_targets.get(&sig_key).filter(|v| !v.is_empty()) else {
        return Err(FrontendError::at_line(
            FrontendErrorKind::FnPtrMismatch,
            line_no,
            format!("no `fn_ref` targets exist in module for function pointer type `{sig_key}`"),
        ));
    };
    let _ = targets;
    let sig_id = sig_ids[&sig_key];
    needed_fn_dispatchers.insert(sig_key);

    let mut out = vec![
        "call".to_string(),
        fn_dispatch_fn_name(sig_id),
        f_reg.clone(),
    ];
    out.extend(args.iter().cloned());
    Ok(out)
}

fn build_fn_dispatcher_fn(
    sig_id: usize,
    param_tys: &[String],
    ret_ty: &str,
    targets: &[String],
) -> RawFn {
    let mut params = vec![("%__fn_tag".to_string(), "u32".to_string())];
    let mut arg_regs = Vec::new();
    for (i, pty) in param_tys.iter().enumerate() {
        let r = format!("%__fn_a{i}");
        params.push((r.clone(), pty.clone()));
        arg_regs.push(r);
    }
    let mut body: Vec<(usize, Vec<String>)> = Vec::new();
    emit_fn_dispatch_chain(&mut body, 0, targets, &arg_regs, ret_ty);

    RawFn {
        header: ParsedFnHeader {
            name_spec: fn_dispatch_fn_name(sig_id),
            params,
            ret_type: ret_ty.to_string(),
        },
        line: 0,
        body,
    }
}

fn emit_fn_dispatch_chain(
    body: &mut Vec<(usize, Vec<String>)>,
    idx: usize,
    targets: &[String],
    arg_regs: &[String],
    ret_ty: &str,
) {
    let callee = &targets[idx];
    let emit_call = |body: &mut Vec<(usize, Vec<String>)>| {
        if ret_ty == "void" {
            let mut toks = vec!["call".to_string(), callee.clone()];
            toks.extend(arg_regs.iter().cloned());
            body.push((0, toks));
            body.push((0, vec!["ret".to_string()]));
        } else {
            let rreg = format!("%__fn_r{idx}");
            let mut toks = vec![
                format!("{rreg}:{ret_ty}"),
                "=".to_string(),
                "call".to_string(),
                callee.clone(),
            ];
            toks.extend(arg_regs.iter().cloned());
            body.push((0, toks));
            body.push((0, vec!["ret".to_string(), rreg]));
        }
    };

    if idx + 1 == targets.len() {
        emit_call(body);
        return;
    }

    let cond = format!("%__fn_c{idx}");
    body.push((
        0,
        vec![
            format!("{cond}:bool"),
            "=".to_string(),
            "eq".to_string(),
            "%__fn_tag".to_string(),
            idx.to_string(),
        ],
    ));
    body.push((0, vec!["if_cond".to_string(), cond]));
    emit_call(body);
    body.push((0, vec!["else_br".to_string()]));
    emit_fn_dispatch_chain(body, idx + 1, targets, arg_regs, ret_ty);
    body.push((0, vec!["end".to_string()]));
}

// ---------------------------------------------------------------------------
// Shared Scope & Validation Utilities
// ---------------------------------------------------------------------------

fn record_misc_reg_types(toks: &[String], reg_types: &mut HashMap<String, String>) {
    let head = toks[0].as_str();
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
    ) && toks.len() >= 2
    {
        if let Some((r, ty)) = toks[1].split_once(':') {
            reg_types.insert(r.to_string(), canonicalize_type_str(ty));
        }
    } else if head == "split_mut" && toks.len() == 6 {
        if let Some(ty) = reg_types.get(&toks[1]).cloned() {
            reg_types.insert(toks[4].clone(), ty.clone());
            reg_types.insert(toks[5].clone(), ty);
        }
    }
}

fn extract_case_binder_regs(toks: &[String]) -> Vec<String> {
    if toks.len() < 2 || toks[0] != "case" {
        return Vec::new();
    }
    let pat = &toks[1];
    let inner_opt = if let Some(open) = pat.find('(') {
        pat.ends_with(')').then(|| &pat[open + 1..pat.len() - 1])
    } else if toks.len() == 3 && toks[2].starts_with('(') && toks[2].ends_with(')') {
        Some(&toks[2][1..toks[2].len() - 1])
    } else {
        None
    };
    let Some(inner) = inner_opt else {
        return Vec::new();
    };
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let chunks: Vec<&str> = if trimmed.contains(',') {
        split_top_level_commas(trimmed)
    } else {
        tokenize_frontend_line(trimmed)
    };
    chunks
        .into_iter()
        .filter_map(|c| {
            let r = c
                .trim()
                .split_once(':')
                .map_or(c.trim(), |(lhs, _)| lhs.trim());
            is_valid_reg_token(r).then(|| r.to_string())
        })
        .collect()
}

fn bind_case_types(
    toks: &[String],
    enum_name: &str,
    enum_variants: &HashMap<String, HashMap<String, EnumVariantMeta>>,
    reg_types: &mut HashMap<String, String>,
) {
    if toks.len() < 2 || toks[0] != "case" {
        return;
    }
    let pat = &toks[1];
    let vname = pat.split_once('(').map_or(pat.as_str(), |(v, _)| v);
    let binders = extract_case_binder_regs(toks);
    if let Some(vmeta) = enum_variants.get(enum_name).and_then(|m| m.get(vname)) {
        for (breg, fty) in binders.into_iter().zip(vmeta.fields.iter()) {
            reg_types.insert(breg, fty.clone());
        }
    }
}

fn validate_arg_against_type(
    line_no: usize,
    ctx_desc: &str,
    arg: &str,
    expected_ty: &str,
    reg_types: &HashMap<String, String>,
    err_kind: FrontendErrorKind,
) -> Result<(), FrontendError> {
    let exp = canonicalize_type_str(expected_ty);
    if arg.starts_with('%') {
        let got = reg_types.get(arg).ok_or_else(|| {
            FrontendError::at_line(
                err_kind.clone(),
                line_no,
                format!("{ctx_desc}: undefined register `{arg}`"),
            )
        })?;
        let got_can = canonicalize_type_str(got);
        // Allow `mut<T>` to coerce to `ro<T>` and `soa_mut<S>` to `soa_ro<S>` matching `!N2` rules.
        let compatible = got_can == exp
            || (exp.starts_with("ro<")
                && got_can
                    .strip_prefix("mut<")
                    .is_some_and(|inner| exp == format!("ro<{inner}")))
            || (exp.starts_with("soa_ro<")
                && got_can
                    .strip_prefix("soa_mut<")
                    .is_some_and(|inner| exp == format!("soa_ro<{inner}")));
        if !compatible {
            return Err(FrontendError::at_line(
                err_kind,
                line_no,
                format!("{ctx_desc}: expected `{exp}`, got `{arg}` of type `{got_can}`"),
            ));
        }
        return Ok(());
    }
    if let Some(scalar) = ScalarType::parse(&exp) {
        validate_literal_for_scalar(arg, scalar).map_err(|msg| {
            FrontendError::at_line(err_kind, line_no, format!("{ctx_desc}: {msg}"))
        })?;
        return Ok(());
    }
    Err(FrontendError::at_line(
        err_kind,
        line_no,
        format!("{ctx_desc}: expected register of type `{exp}`, got literal `{arg}`"),
    ))
}
