//! `!N3` / `!N2` Native Full-Stack Route Compiler & Dispatcher (`noesis::web::routes`).
//!
//! Parses declarative route directives (`//@route GET /api/add/:a/:b`,
//! `//@content-type text/plain; charset=utf-8`) from `.noe` source files, formally
//! verifies every route with Noesis's Octagon bounds/alias prover, compiles them to
//! W^X native x86_64 machine code via [`JitModule`] (with portable [`NirInterp`]
//! fallback on non-x86_64 hosts), and optionally emits standalone Zero-LLVM ELF64 `.so`
//! libraries during production builds.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::jit::{JitArg, JitModule, JitValue};
use crate::net_std::http::{HttpMethod, HttpRequestView, HttpResponse, HttpStatus};
use crate::nir::{lower_n2_module, NirModule};
use crate::sys::ast::{ScalarType, SysType};
use crate::sys::frontend::n3::{is_n3_source, lower_n3_to_n2};
use crate::sys::{parse_sys_noe, verify_sys_module};
use crate::ub_oracle::{OracleArg, OracleScalar, OracleValue, UbOracle};

/// Error returned when compiling or executing `!N3` web routes.
#[derive(Debug, Clone)]
pub enum RouteError {
    Io(String),
    Parse(String),
    Compile(String),
}

impl fmt::Display for RouteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "route I/O error: {m}"),
            Self::Parse(m) => write!(f, "route directive error: {m}"),
            Self::Compile(m) => write!(f, "route compile error: {m}"),
        }
    }
}

impl std::error::Error for RouteError {}

/// Calling convention inferred automatically from a compiled `!N3`/`!N2` route function.
#[derive(Debug, Clone)]
pub enum RouteAbi {
    /// `fn(req: ro<u8>, out: mut<u8>) -> usize|i64|u64`
    BufferReqOut,
    /// `fn(out: mut<u8>) -> usize|i64|u64`
    BufferOutOnly,
    /// `fn(p0: scalar, p1: scalar, ...) -> scalar`
    ScalarParams {
        params: Vec<(String, ScalarType)>,
        ret: ScalarType,
    },
}

#[derive(Debug, Clone)]
enum PathSegment {
    Literal(String),
    Param(String),
}

enum CompiledBackend {
    Jit(Arc<JitModule>),
    Interp(Arc<NirModule>),
}

impl CompiledBackend {
    fn label(&self) -> &'static str {
        match self {
            Self::Jit(_) => "jit-x86_64",
            Self::Interp(_) => "nir-interp",
        }
    }
}

/// One compiled, formally verified `!N3`/`!N2` HTTP route handler.
pub struct CompiledRoute {
    pub method: HttpMethod,
    pub pattern: String,
    pub fn_name: String,
    pub content_type: String,
    pub source_file: PathBuf,
    pub abi: RouteAbi,
    segments: Vec<PathSegment>,
    backend: CompiledBackend,
}

/// Compiled route table for a Noesis Web project.
pub struct RouteTable {
    routes: Vec<CompiledRoute>,
    pub compile_us: u64,
    pub native_so_files: Vec<PathBuf>,
}

impl RouteTable {
    /// Compiles all `*.noe` files under `routes_dir` (empty table if directory does not exist).
    pub fn compile_dir(
        routes_dir: &Path,
        emit_native_so_dir: Option<&Path>,
    ) -> Result<Self, RouteError> {
        let t0 = Instant::now();
        let mut routes = Vec::new();
        #[allow(unused_mut)]
        let mut native_so_files = Vec::new();

        if !routes_dir.is_dir() {
            return Ok(Self {
                routes,
                compile_us: 0,
                native_so_files,
            });
        }

        let mut files: Vec<PathBuf> = fs::read_dir(routes_dir)
            .map_err(|e| RouteError::Io(format!("read_dir `{}`: {e}", routes_dir.display())))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("noe"))
            .collect();
        files.sort();

        for file in files {
            let src = fs::read_to_string(&file)
                .map_err(|e| RouteError::Io(format!("read `{}`: {e}", file.display())))?;
            let decls = parse_route_directives(&src, &file)?;
            if decls.is_empty() {
                continue;
            }

            let n2_src = if is_n3_source(&src) {
                lower_n3_to_n2(&src)
                    .map_err(|e| RouteError::Compile(format!("{}: {e}", file.display())))?
            } else {
                src
            };

            let sys_mod = parse_sys_noe(&n2_src)
                .map_err(|e| RouteError::Compile(format!("{}: {e}", file.display())))?;
            verify_sys_module(&sys_mod)
                .map_err(|e| RouteError::Compile(format!("{}: {e}", file.display())))?;
            let nir_mod = lower_n2_module(&sys_mod)
                .map_err(|e| RouteError::Compile(format!("{}: {e}", file.display())))?;

            let backend_kind = match JitModule::compile(&nir_mod) {
                Ok(jit) => Some(Arc::new(jit)),
                Err(_) => None,
            };
            let nir_arc = Arc::new(nir_mod);

            if let Some(so_dir) = emit_native_so_dir {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let stem = file
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("routes");
                    let so_path = so_dir.join(format!("{stem}.so"));
                    if crate::selfhost::native::compile_n2_zero_llvm_so(&n2_src, &so_path).is_ok() {
                        native_so_files.push(so_path);
                    }
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    let _ = so_dir;
                }
            }

            for decl in decls {
                let func = sys_mod
                    .functions
                    .iter()
                    .find(|f| f.name == decl.fn_name)
                    .ok_or_else(|| {
                        RouteError::Parse(format!(
                            "route `{}` references unknown function `{}` in `{}`",
                            decl.pattern,
                            decl.fn_name,
                            file.display()
                        ))
                    })?;

                let abi = infer_route_abi(func, &decl.param_names, &file)?;
                let content_type = decl.content_type.unwrap_or_else(|| match &abi {
                    RouteAbi::ScalarParams { .. } => "application/json".to_string(),
                    RouteAbi::BufferReqOut | RouteAbi::BufferOutOnly => {
                        if decl.pattern.starts_with("/api/") {
                            "application/json".to_string()
                        } else {
                            "text/html; charset=utf-8".to_string()
                        }
                    }
                });

                let backend = match &backend_kind {
                    Some(j) => CompiledBackend::Jit(Arc::clone(j)),
                    None => CompiledBackend::Interp(Arc::clone(&nir_arc)),
                };

                routes.push(CompiledRoute {
                    method: decl.method,
                    segments: parse_pattern(&decl.pattern),
                    pattern: decl.pattern,
                    fn_name: decl.fn_name,
                    content_type,
                    source_file: file.clone(),
                    abi,
                    backend,
                });
            }
        }

        Ok(Self {
            routes,
            compile_us: t0.elapsed().as_micros() as u64,
            native_so_files,
        })
    }

    pub fn len(&self) -> usize {
        self.routes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.routes.is_empty()
    }

    pub fn routes(&self) -> &[CompiledRoute] {
        &self.routes
    }

    /// Attempts to dispatch `req` to a compiled `!N3`/`!N2` route.
    /// Returns `None` if no route path matches (so static/SPA fallback can handle it).
    pub fn dispatch(&self, req: &HttpRequestView<'_>) -> Option<HttpResponse> {
        let mut path_matched = false;
        for route in &self.routes {
            if let Some(path_params) = match_pattern(&route.segments, req.path()) {
                path_matched = true;
                if route.method == req.method()
                    || (req.method() == HttpMethod::Head && route.method == HttpMethod::Get)
                {
                    return Some(execute_route(route, req, &path_params));
                }
            }
        }
        if path_matched {
            Some(HttpResponse::error(
                HttpStatus::METHOD_NOT_ALLOWED,
                "method not allowed",
            ))
        } else {
            None
        }
    }
}

struct RouteDecl {
    method: HttpMethod,
    pattern: String,
    content_type: Option<String>,
    fn_name: String,
    param_names: Vec<String>,
}

fn parse_route_directives(src: &str, file: &Path) -> Result<Vec<RouteDecl>, RouteError> {
    let mut out = Vec::new();
    let mut pending_route: Option<(HttpMethod, String)> = None;
    let mut pending_ct: Option<String> = None;

    for raw_line in src.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("//@route ") {
            let mut parts = rest.split_whitespace();
            let method_str = parts.next().ok_or_else(|| {
                RouteError::Parse(format!("{}: missing method in `//@route`", file.display()))
            })?;
            let pattern = parts.next().ok_or_else(|| {
                RouteError::Parse(format!("{}: missing path in `//@route`", file.display()))
            })?;
            let method = HttpMethod::parse(method_str.as_bytes()).ok_or_else(|| {
                RouteError::Parse(format!(
                    "{}: unsupported HTTP method `{method_str}`",
                    file.display()
                ))
            })?;
            pending_route = Some((method, pattern.to_string()));
            continue;
        }
        if let Some(rest) = line.strip_prefix("//@content-type ") {
            pending_ct = Some(rest.trim().to_string());
            continue;
        }
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if let Some((method, pattern)) = pending_route.take() {
            let ct = pending_ct.take();
            let (fn_name, param_names) = parse_fn_header_names(line).ok_or_else(|| {
                RouteError::Parse(format!(
                    "{}: expected `fn <name>(...)` immediately after `//@route {method} {pattern}`",
                    file.display()
                ))
            })?;
            out.push(RouteDecl {
                method,
                pattern,
                content_type: ct,
                fn_name,
                param_names,
            });
        }
    }

    Ok(out)
}

fn parse_fn_header_names(line: &str) -> Option<(String, Vec<String>)> {
    let rest = line
        .strip_prefix("pub fn ")
        .or_else(|| line.strip_prefix("fn "))?;
    let paren = rest.find('(')?;
    let fn_name = rest[..paren].trim().to_string();
    let close = rest[paren + 1..].find(')')? + paren + 1;
    let params_str = &rest[paren + 1..close];
    let mut names = Vec::new();
    for item in params_str.split(',') {
        let t = item.trim();
        if t.is_empty() {
            continue;
        }
        if let Some((name, _ty)) = t.split_once(':') {
            names.push(name.trim().trim_start_matches('%').to_string());
        } else {
            names.push(t.trim_start_matches('%').to_string());
        }
    }
    Some((fn_name, names))
}

fn infer_route_abi(
    func: &crate::sys::ast::Function,
    param_names: &[String],
    file: &Path,
) -> Result<RouteAbi, RouteError> {
    // Buffer ABI 1: `(ro<u8>, mut<u8>) -> usize|i64|u64`
    if func.params.len() == 2
        && func.params[0].ty == SysType::RoSlice(ScalarType::U8)
        && func.params[1].ty == SysType::MutSlice(ScalarType::U8)
        && matches!(
            func.ret_type,
            SysType::Scalar(ScalarType::Usize | ScalarType::I64 | ScalarType::U64)
        )
    {
        return Ok(RouteAbi::BufferReqOut);
    }

    // Buffer ABI 2: `(mut<u8>) -> usize|i64|u64`
    if func.params.len() == 1
        && func.params[0].ty == SysType::MutSlice(ScalarType::U8)
        && matches!(
            func.ret_type,
            SysType::Scalar(ScalarType::Usize | ScalarType::I64 | ScalarType::U64)
        )
    {
        return Ok(RouteAbi::BufferOutOnly);
    }

    // Scalar ABI: all params & return are scalar types
    let ret = match func.ret_type {
        SysType::Scalar(s) => s,
        _ => {
            return Err(RouteError::Compile(format!(
                "{}: route `{}` has unsupported return type `{:?}`",
                file.display(),
                func.name,
                func.ret_type
            )));
        }
    };
    let mut params = Vec::with_capacity(func.params.len());
    for (idx, p) in func.params.iter().enumerate() {
        match p.ty {
            SysType::Scalar(s) => {
                let pname = param_names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("p{idx}"));
                params.push((pname, s));
            }
            _ => {
                return Err(RouteError::Compile(format!(
                    "{}: route `{}` parameter #{} has unsupported type `{:?}`",
                    file.display(),
                    func.name,
                    idx,
                    p.ty
                )));
            }
        }
    }

    Ok(RouteAbi::ScalarParams { params, ret })
}

fn parse_pattern(pattern: &str) -> Vec<PathSegment> {
    pattern
        .split('/')
        .filter(|s| !s.is_empty())
        .map(|seg| {
            if let Some(name) = seg.strip_prefix(':') {
                PathSegment::Param(name.to_string())
            } else {
                PathSegment::Literal(seg.to_string())
            }
        })
        .collect()
}

fn match_pattern(segments: &[PathSegment], path: &str) -> Option<HashMap<String, String>> {
    let req_segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    if req_segs.len() != segments.len() {
        return None;
    }
    let mut params = HashMap::new();
    for (pat, actual) in segments.iter().zip(req_segs.iter()) {
        match pat {
            PathSegment::Literal(lit) => {
                if lit != actual {
                    return None;
                }
            }
            PathSegment::Param(name) => {
                params.insert(name.clone(), (*actual).to_string());
            }
        }
    }
    Some(params)
}

fn execute_route(
    route: &CompiledRoute,
    req: &HttpRequestView<'_>,
    path_params: &HashMap<String, String>,
) -> HttpResponse {
    let backend_label = route.backend.label();
    match &route.abi {
        RouteAbi::BufferReqOut => {
            let req_bytes: &[u8] = if !req.body().is_empty() {
                req.body()
            } else {
                req.query().unwrap_or("").as_bytes()
            };
            let mut out_buf = vec![0u8; 64 * 1024];
            let written = match &route.backend {
                CompiledBackend::Jit(jit) => {
                    let args = [JitArg::ro_slice(req_bytes), JitArg::mut_slice(&mut out_buf)];
                    match jit.call_dynamic(&route.fn_name, &args) {
                        Ok(val) => val.as_i64().unwrap_or(0).max(0) as usize,
                        Err(e) => {
                            return HttpResponse::error(
                                HttpStatus::INTERNAL_SERVER_ERROR,
                                &format!("JIT route error: {e}"),
                            );
                        }
                    }
                }
                CompiledBackend::Interp(nir) => {
                    let oracle = UbOracle::new();
                    let args = [
                        OracleArg::RoSlice {
                            elem: ScalarType::U8,
                            bytes: req_bytes.to_vec(),
                            required_align: 1,
                            base_addr: None,
                        },
                        OracleArg::MutSlice {
                            elem: ScalarType::U8,
                            bytes: out_buf.clone(),
                            required_align: 1,
                            base_addr: None,
                        },
                    ];
                    match oracle.eval_function(nir, &route.fn_name, &args) {
                        Ok(res) => {
                            if let Some(updated) = res.mut_outputs.get(&1) {
                                out_buf = updated.clone();
                            }
                            oracle_val_to_usize(&res.value)
                        }
                        Err(e) => {
                            return HttpResponse::error(
                                HttpStatus::INTERNAL_SERVER_ERROR,
                                &format!("NIR route error: {e}"),
                            );
                        }
                    }
                }
            };
            let n = written.min(out_buf.len());
            out_buf.truncate(n);
            HttpResponse::new(HttpStatus::OK)
                .with_header("Content-Type", route.content_type.clone())
                .with_header("X-Noesis-Backend", backend_label)
                .with_body(out_buf)
        }
        RouteAbi::BufferOutOnly => {
            let mut out_buf = vec![0u8; 64 * 1024];
            let written = match &route.backend {
                CompiledBackend::Jit(jit) => {
                    let args = [JitArg::mut_slice(&mut out_buf)];
                    match jit.call_dynamic(&route.fn_name, &args) {
                        Ok(val) => val.as_i64().unwrap_or(0).max(0) as usize,
                        Err(e) => {
                            return HttpResponse::error(
                                HttpStatus::INTERNAL_SERVER_ERROR,
                                &format!("JIT route error: {e}"),
                            );
                        }
                    }
                }
                CompiledBackend::Interp(nir) => {
                    let oracle = UbOracle::new();
                    let args = [OracleArg::MutSlice {
                        elem: ScalarType::U8,
                        bytes: out_buf.clone(),
                        required_align: 1,
                        base_addr: None,
                    }];
                    match oracle.eval_function(nir, &route.fn_name, &args) {
                        Ok(res) => {
                            if let Some(updated) = res.mut_outputs.get(&0) {
                                out_buf = updated.clone();
                            }
                            oracle_val_to_usize(&res.value)
                        }
                        Err(e) => {
                            return HttpResponse::error(
                                HttpStatus::INTERNAL_SERVER_ERROR,
                                &format!("NIR route error: {e}"),
                            );
                        }
                    }
                }
            };
            let n = written.min(out_buf.len());
            out_buf.truncate(n);
            HttpResponse::new(HttpStatus::OK)
                .with_header("Content-Type", route.content_type.clone())
                .with_header("X-Noesis-Backend", backend_label)
                .with_body(out_buf)
        }
        RouteAbi::ScalarParams { params, ret: _ } => {
            let mut query_map: HashMap<String, String> = HashMap::new();
            for qp in req.query_params() {
                query_map.insert(qp.key.to_string(), qp.value.to_string());
            }

            let mut raw_vals: Vec<String> = Vec::with_capacity(params.len());
            for (name, _) in params {
                if let Some(v) = path_params.get(name).or_else(|| query_map.get(name)) {
                    raw_vals.push(v.clone());
                } else {
                    return HttpResponse::bad_request(&format!(
                        "missing required parameter `{name}`"
                    ));
                }
            }

            let result_json = match &route.backend {
                CompiledBackend::Jit(jit) => {
                    let mut args = Vec::with_capacity(params.len());
                    for ((name, ty), raw) in params.iter().zip(raw_vals.iter()) {
                        match parse_jit_scalar(*ty, raw) {
                            Ok(a) => args.push(a),
                            Err(msg) => {
                                return HttpResponse::bad_request(&format!(
                                    "invalid parameter `{name}`: {msg}"
                                ));
                            }
                        }
                    }
                    match jit.call_dynamic(&route.fn_name, &args) {
                        Ok(v) => format_jit_value_json(&v),
                        Err(e) => {
                            return HttpResponse::error(
                                HttpStatus::INTERNAL_SERVER_ERROR,
                                &format!("JIT route error: {e}"),
                            );
                        }
                    }
                }
                CompiledBackend::Interp(nir) => {
                    let mut args = Vec::with_capacity(params.len());
                    for ((name, ty), raw) in params.iter().zip(raw_vals.iter()) {
                        match parse_oracle_scalar(*ty, raw) {
                            Ok(a) => args.push(OracleArg::Scalar(a)),
                            Err(msg) => {
                                return HttpResponse::bad_request(&format!(
                                    "invalid parameter `{name}`: {msg}"
                                ));
                            }
                        }
                    }
                    let oracle = UbOracle::new();
                    match oracle.eval_function(nir, &route.fn_name, &args) {
                        Ok(res) => format_oracle_value_json(&res.value),
                        Err(e) => {
                            return HttpResponse::error(
                                HttpStatus::INTERNAL_SERVER_ERROR,
                                &format!("NIR route error: {e}"),
                            );
                        }
                    }
                }
            };

            let body = format!(
                "{{\"result\":{result_json},\"route\":\"{}\",\"backend\":\"{backend_label}\"}}",
                route.pattern
            );
            HttpResponse::json_raw(HttpStatus::OK, body)
                .with_header("X-Noesis-Backend", backend_label)
        }
    }
}

fn parse_jit_scalar(ty: ScalarType, raw: &str) -> Result<JitArg, String> {
    match ty {
        ScalarType::I64 => raw
            .parse::<i64>()
            .map(JitArg::I64)
            .map_err(|e| e.to_string()),
        ScalarType::I32 => raw
            .parse::<i32>()
            .map(JitArg::I32)
            .map_err(|e| e.to_string()),
        ScalarType::U64 => raw
            .parse::<u64>()
            .map(JitArg::U64)
            .map_err(|e| e.to_string()),
        ScalarType::U32 => raw
            .parse::<u32>()
            .map(JitArg::U32)
            .map_err(|e| e.to_string()),
        ScalarType::Usize => raw
            .parse::<usize>()
            .map(JitArg::Usize)
            .map_err(|e| e.to_string()),
        ScalarType::F64 => raw
            .parse::<f64>()
            .map(JitArg::F64)
            .map_err(|e| e.to_string()),
        ScalarType::F32 => raw
            .parse::<f32>()
            .map(JitArg::F32)
            .map_err(|e| e.to_string()),
        ScalarType::Bool => raw
            .parse::<bool>()
            .map(JitArg::Bool)
            .map_err(|e| e.to_string()),
        other => Err(format!("unsupported scalar param type `{other:?}`")),
    }
}

fn parse_oracle_scalar(ty: ScalarType, raw: &str) -> Result<OracleScalar, String> {
    match ty {
        ScalarType::I64 => raw
            .parse::<i64>()
            .map(OracleScalar::I64)
            .map_err(|e| e.to_string()),
        ScalarType::I32 => raw
            .parse::<i32>()
            .map(OracleScalar::I32)
            .map_err(|e| e.to_string()),
        ScalarType::U64 => raw
            .parse::<u64>()
            .map(OracleScalar::U64)
            .map_err(|e| e.to_string()),
        ScalarType::U32 => raw
            .parse::<u32>()
            .map(OracleScalar::U32)
            .map_err(|e| e.to_string()),
        ScalarType::Usize => raw
            .parse::<u64>()
            .map(OracleScalar::Usize)
            .map_err(|e| e.to_string()),
        ScalarType::F64 => raw
            .parse::<f64>()
            .map(OracleScalar::F64)
            .map_err(|e| e.to_string()),
        ScalarType::F32 => raw
            .parse::<f32>()
            .map(OracleScalar::F32)
            .map_err(|e| e.to_string()),
        ScalarType::Bool => raw
            .parse::<bool>()
            .map(OracleScalar::Bool)
            .map_err(|e| e.to_string()),
        other => Err(format!("unsupported scalar param type `{other:?}`")),
    }
}

fn format_jit_value_json(v: &JitValue) -> String {
    match *v {
        JitValue::I8(n) => n.to_string(),
        JitValue::I16(n) => n.to_string(),
        JitValue::I32(n) => n.to_string(),
        JitValue::I64(n) => n.to_string(),
        JitValue::I128(n) => n.to_string(),
        JitValue::U8(n) => n.to_string(),
        JitValue::U16(n) => n.to_string(),
        JitValue::U32(n) => n.to_string(),
        JitValue::U64(n) => n.to_string(),
        JitValue::U128(n) => n.to_string(),
        JitValue::Usize(n) => n.to_string(),
        JitValue::F32(f) => format!("{f}"),
        JitValue::F64(f) => format!("{f}"),
        JitValue::Bool(b) => b.to_string(),
        _ => "null".to_string(),
    }
}

fn format_oracle_value_json(v: &OracleValue) -> String {
    match v {
        OracleValue::Scalar(s) => match *s {
            OracleScalar::I8(n) => n.to_string(),
            OracleScalar::I16(n) => n.to_string(),
            OracleScalar::I32(n) => n.to_string(),
            OracleScalar::I64(n) => n.to_string(),
            OracleScalar::I128(n) => n.to_string(),
            OracleScalar::U8(n) => n.to_string(),
            OracleScalar::U16(n) => n.to_string(),
            OracleScalar::U32(n) => n.to_string(),
            OracleScalar::U64(n) => n.to_string(),
            OracleScalar::U128(n) => n.to_string(),
            OracleScalar::Usize(n) => n.to_string(),
            OracleScalar::F32(f) => format!("{f}"),
            OracleScalar::F64(f) => format!("{f}"),
            OracleScalar::Bool(b) => b.to_string(),
            _ => "null".to_string(),
        },
        _ => "null".to_string(),
    }
}

fn oracle_val_to_usize(v: &OracleValue) -> usize {
    v.as_u64().unwrap_or(0) as usize
}
