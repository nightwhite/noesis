//! Native Clang/LLVM Compiler Driver & `dlopen` Loader for Verified Parallel `!N2` Kernels.
//!
//! Compiles statically data-race-free [`ParallelModule`] ASTs (verified by [`verify_parallel_module`])
//! into native multi-core machine code (`clang-18 -O3 -march=native -shared`) that executes
//! `par_for`, `par_reduce`, and `par_join` on the in-process Chase-Lev [`WorkStealingPool`] via
//! [`NoesisParallelVTable`], and lowers `atomic<u32>` / `atomic<u64>` directly to native hardware
//! atomic instructions with explicit memory orderings.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::parallel::pool::{
    noesis_parallel_vtable, NoesisParallelVTable, NOESIS_PARALLEL_ABI_VERSION,
};
use crate::parallel::verify::{
    collect_operand_reg, collect_referenced_regs, parse_parallel_module, verify_parallel_module,
    ParBinOp, ParFunction, ParOperand, ParReduceOp, ParRhs, ParScalar, ParStmt, ParType,
    ParUnaryOp, ParallelModule, ParallelProofCertificate,
};

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(not(unix))]
unsafe fn dlopen(_filename: *const c_char, _flags: c_int) -> *mut c_void {
    std::ptr::null_mut()
}

#[cfg(not(unix))]
unsafe fn dlsym(_handle: *mut c_void, _symbol: *const c_char) -> *mut c_void {
    std::ptr::null_mut()
}

#[cfg(not(unix))]
unsafe fn dlclose(_handle: *mut c_void) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn dlerror() -> *const c_char {
    std::ptr::null()
}

const RTLD_NOW: c_int = 2;

/// Artifacts produced when compiling a verified parallel `!N2` module to native code.
#[derive(Debug, Clone)]
pub struct ParallelBuildArtifacts {
    pub c_source: String,
    pub compiler: String,
    pub certificate: ParallelProofCertificate,
}

/// Verifies `module` and emits its freestanding C11/Clang translation unit wired to
/// [`NoesisParallelVTable`].
pub fn emit_parallel_c_source(
    module: &ParallelModule,
    symbol_prefix: &str,
) -> Result<(String, ParallelProofCertificate), String> {
    let certificate = verify_parallel_module(module).map_err(|e| e.to_string())?;
    let c_source = generate_c_unit(module, symbol_prefix);
    Ok((c_source, certificate))
}

/// Parses, verifies (rejecting any `E3007` data race), and compiles a `!N2` parallel/atomic source
/// string into a native shared library (`.so`) using `clang-18 -O3 -march=native -shared`.
pub fn compile_parallel_shared_lib(
    src: &str,
    symbol_prefix: &str,
    out_so_path: &Path,
) -> Result<ParallelBuildArtifacts, String> {
    let module = parse_parallel_module(src).map_err(|e| e.to_string())?;
    compile_parallel_module_shared_lib(&module, symbol_prefix, out_so_path)
}

/// Verifies and compiles a parsed [`ParallelModule`] into a native shared library (`.so`).
pub fn compile_parallel_module_shared_lib(
    module: &ParallelModule,
    symbol_prefix: &str,
    out_so_path: &Path,
) -> Result<ParallelBuildArtifacts, String> {
    let (c_source, certificate) = emit_parallel_c_source(module, symbol_prefix)?;

    let tmp_c = out_so_path.with_extension("noesis_par.c");
    fs::write(&tmp_c, &c_source)
        .map_err(|e| format!("failed to write temporary parallel C source: {e}"))?;

    let compiler = detect_native_compiler()?;
    let mut cmd = Command::new(&compiler);
    cmd.args([
        "-std=gnu11",
        "-O3",
        "-march=native",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fPIC",
        "-shared",
    ]);
    let output = cmd
        .arg(&tmp_c)
        .arg("-lm")
        .arg("-o")
        .arg(out_so_path)
        .output()
        .map_err(|e| format!("failed to invoke `{compiler}`: {e}"))?;

    let _ = fs::remove_file(&tmp_c);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "native compiler `{compiler}` failed:\n{stderr}\n--- generated C ---\n{c_source}"
        ));
    }

    Ok(ParallelBuildArtifacts {
        c_source,
        compiler,
        certificate,
    })
}

fn detect_native_compiler() -> Result<String, String> {
    for candidate in ["clang-18", "clang", "gcc", "cc"] {
        if let Ok(out) = Command::new(candidate).arg("--version").output() {
            if out.status.success() {
                return Ok(candidate.to_string());
            }
        }
    }
    Err(
        "no native C/LLVM compiler found on PATH (expected `clang-18`, `clang`, or `gcc`)"
            .to_string(),
    )
}

/// RAII handle for a `dlopen`-loaded native Noesis parallel shared library with its
/// [`NoesisParallelVTable`] automatically bound to the in-process Chase-Lev runtime.
pub struct LoadedParallelLib {
    handle: *mut c_void,
}

impl LoadedParallelLib {
    /// Loads the compiled `.so` at `so_path` and binds the in-process Chase-Lev runtime vtable.
    pub fn load(so_path: &Path) -> Result<Self, String> {
        let path_str = so_path
            .to_str()
            .ok_or_else(|| "non-UTF-8 shared library path".to_string())?;
        let c_path = CString::new(path_str).map_err(|e| format!("invalid path CString: {e}"))?;

        // SAFETY: `c_path` is a valid NUL-terminated path string.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let err = last_dlerror();
            return Err(format!("dlopen failed for `{path_str}`: {err}"));
        }

        let lib = Self { handle };
        let bind_sym = CString::new("noesis_rt_bind_vtable").unwrap();
        // SAFETY: `handle` is valid and `bind_sym` is NUL-terminated.
        let bind_ptr = unsafe { dlsym(lib.handle, bind_sym.as_ptr()) };
        if bind_ptr.is_null() {
            return Err(format!(
                "missing `noesis_rt_bind_vtable` symbol in `{path_str}`"
            ));
        }
        // SAFETY: `noesis_rt_bind_vtable` has signature `extern "C" fn(*const NoesisParallelVTable)`.
        let bind_fn: unsafe extern "C" fn(*const NoesisParallelVTable) =
            unsafe { std::mem::transmute(bind_ptr) };
        // SAFETY: `noesis_parallel_vtable()` returns a `'static` valid vtable reference.
        unsafe { bind_fn(noesis_parallel_vtable() as *const NoesisParallelVTable) };

        Ok(lib)
    }

    /// Looks up a C-ABI function symbol in the loaded library and transmutes it to `F`.
    ///
    /// # Safety
    /// Caller must ensure `F` is an `extern "C" fn(...)` matching the exact C signature of `symbol`.
    pub unsafe fn get_symbol<F: Copy>(&self, symbol: &str) -> Result<F, String> {
        if std::mem::size_of::<F>() != std::mem::size_of::<*mut c_void>() {
            return Err(format!(
                "symbol `{symbol}` target type size mismatch (expected function pointer)"
            ));
        }
        let c_sym =
            CString::new(symbol).map_err(|e| format!("invalid symbol name `{symbol}`: {e}"))?;
        // SAFETY: `self.handle` is valid and `c_sym` is NUL-terminated.
        let ptr = unsafe { dlsym(self.handle, c_sym.as_ptr()) };
        if ptr.is_null() {
            let err = last_dlerror();
            return Err(format!("dlsym failed for `{symbol}`: {err}"));
        }
        // SAFETY: Size matches pointer width; caller asserts exact function signature.
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for LoadedParallelLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `dlopen` and is closed once on drop.
            unsafe { dlclose(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns either NULL or a NUL-terminated error string.
    let ptr = unsafe { dlerror() };
    if ptr.is_null() {
        "unknown dl error".to_string()
    } else {
        // SAFETY: Non-null pointer returned by `dlerror` is a valid C string.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

// ============================================================================
// C11 Code Generator with Outlined Chase-Lev Worker Functions
// ============================================================================

struct CodegenCtx<'a> {
    prefix: &'a str,
    func_sigs: HashMap<String, &'a ParFunction>,
    outlined: Vec<String>,
    next_id: usize,
}

impl<'a> CodegenCtx<'a> {
    fn fresh_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

fn c_reg(name: &str) -> String {
    format!("r_{name}")
}

fn c_fn_name(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}_{name}")
    }
}

fn generate_c_unit(module: &ParallelModule, symbol_prefix: &str) -> String {
    let mut ctx = CodegenCtx {
        prefix: symbol_prefix,
        func_sigs: module
            .functions
            .iter()
            .map(|f| (f.name.clone(), f))
            .collect(),
        outlined: Vec::new(),
        next_id: 0,
    };

    let mut fn_defs = Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        fn_defs.push(emit_function(func, &mut ctx));
    }

    let mut out = String::with_capacity(4096);
    emit_preamble(&mut out);

    // Forward declarations for all module functions so outlined closures can call any function.
    for func in &module.functions {
        let _ = writeln!(out, "{};", emit_signature(func, symbol_prefix));
    }
    out.push('\n');

    // Outlined parallel capture structs & static worker functions.
    for helper in &ctx.outlined {
        out.push_str(helper);
        out.push('\n');
    }

    // Exported module functions.
    for def in &fn_defs {
        out.push_str(def);
        out.push('\n');
    }

    out
}

fn emit_preamble(out: &mut String) {
    let _ = write!(
        out,
        r#"// Auto-generated by Noesis Parallel Native Backend (M6/PR-1)
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <math.h>
#include <float.h>
#include <limits.h>

typedef void (*noesis_par_for_chunk_fn)(size_t start, size_t end, void *ctx);
typedef double (*noesis_par_reduce_f64_chunk_fn)(size_t start, size_t end, void *ctx);
typedef float (*noesis_par_reduce_f32_chunk_fn)(size_t start, size_t end, void *ctx);
typedef int64_t (*noesis_par_reduce_i64_chunk_fn)(size_t start, size_t end, void *ctx);
typedef uint64_t (*noesis_par_reduce_u64_chunk_fn)(size_t start, size_t end, void *ctx);
typedef void (*noesis_par_join_branch_fn)(void *ctx);

typedef struct NoesisParallelVTable {{
    uint32_t abi_version;
    void (*par_for)(size_t start, size_t end, size_t grain, noesis_par_for_chunk_fn fn, void *ctx);
    double (*par_reduce_f64)(size_t start, size_t end, size_t grain, uint32_t op, double init, noesis_par_reduce_f64_chunk_fn fn, void *ctx);
    float (*par_reduce_f32)(size_t start, size_t end, size_t grain, uint32_t op, float init, noesis_par_reduce_f32_chunk_fn fn, void *ctx);
    int64_t (*par_reduce_i64)(size_t start, size_t end, size_t grain, uint32_t op, int64_t init, noesis_par_reduce_i64_chunk_fn fn, void *ctx);
    uint64_t (*par_reduce_u64)(size_t start, size_t end, size_t grain, uint32_t op, uint64_t init, noesis_par_reduce_u64_chunk_fn fn, void *ctx);
    void (*par_join)(noesis_par_join_branch_fn fn_a, void *ctx_a, noesis_par_join_branch_fn fn_b, void *ctx_b);
    uint32_t (*atomic_load_u32)(const uint32_t *ptr, uint32_t order);
    void (*atomic_store_u32)(const uint32_t *ptr, uint32_t val, uint32_t order);
    uint32_t (*atomic_fetch_add_u32)(const uint32_t *ptr, uint32_t val, uint32_t order);
    uint32_t (*atomic_fetch_sub_u32)(const uint32_t *ptr, uint32_t val, uint32_t order);
    uint32_t (*atomic_fetch_and_u32)(const uint32_t *ptr, uint32_t val, uint32_t order);
    uint32_t (*atomic_fetch_or_u32)(const uint32_t *ptr, uint32_t val, uint32_t order);
    uint32_t (*atomic_fetch_xor_u32)(const uint32_t *ptr, uint32_t val, uint32_t order);
    bool (*atomic_cas_u32)(const uint32_t *ptr, uint32_t expected, uint32_t desired, uint32_t order);
    uint64_t (*atomic_load_u64)(const uint64_t *ptr, uint32_t order);
    void (*atomic_store_u64)(const uint64_t *ptr, uint64_t val, uint32_t order);
    uint64_t (*atomic_fetch_add_u64)(const uint64_t *ptr, uint64_t val, uint32_t order);
    uint64_t (*atomic_fetch_sub_u64)(const uint64_t *ptr, uint64_t val, uint32_t order);
    uint64_t (*atomic_fetch_and_u64)(const uint64_t *ptr, uint64_t val, uint32_t order);
    uint64_t (*atomic_fetch_or_u64)(const uint64_t *ptr, uint64_t val, uint32_t order);
    uint64_t (*atomic_fetch_xor_u64)(const uint64_t *ptr, uint64_t val, uint32_t order);
    bool (*atomic_cas_u64)(const uint64_t *ptr, uint64_t expected, uint64_t desired, uint32_t order);
}} NoesisParallelVTable;

static const NoesisParallelVTable *g_noesis_rt = NULL;

void noesis_rt_bind_vtable(const NoesisParallelVTable *vt) {{
    if (vt != NULL && vt->abi_version == {abi_ver}u) {{
        g_noesis_rt = vt;
    }}
}}

static inline void noesis_call_par_for(size_t start, size_t end, size_t grain, noesis_par_for_chunk_fn fn, void *ctx) {{
    if (start >= end) return;
    if (g_noesis_rt != NULL && g_noesis_rt->par_for != NULL) {{
        g_noesis_rt->par_for(start, end, grain, fn, ctx);
    }} else {{
        fn(start, end, ctx);
    }}
}}

static inline double noesis_comb_f64(uint32_t op, double a, double b) {{
    switch (op) {{
        case 0: return a + b;
        case 1: return a * b;
        case 2: return a < b ? a : b;
        case 3: return a > b ? a : b;
        default: return a + b;
    }}
}}

static inline float noesis_comb_f32(uint32_t op, float a, float b) {{
    switch (op) {{
        case 0: return a + b;
        case 1: return a * b;
        case 2: return a < b ? a : b;
        case 3: return a > b ? a : b;
        default: return a + b;
    }}
}}

static inline int64_t noesis_comb_i64(uint32_t op, int64_t a, int64_t b) {{
    switch (op) {{
        case 0: return (int64_t)((uint64_t)a + (uint64_t)b);
        case 1: return (int64_t)((uint64_t)a * (uint64_t)b);
        case 2: return a < b ? a : b;
        case 3: return a > b ? a : b;
        case 4: return a & b;
        case 5: return a | b;
        case 6: return a ^ b;
        default: return a + b;
    }}
}}

static inline uint64_t noesis_comb_u64(uint32_t op, uint64_t a, uint64_t b) {{
    switch (op) {{
        case 0: return a + b;
        case 1: return a * b;
        case 2: return a < b ? a : b;
        case 3: return a > b ? a : b;
        case 4: return a & b;
        case 5: return a | b;
        case 6: return a ^ b;
        default: return a + b;
    }}
}}

static inline double noesis_call_par_reduce_f64(size_t start, size_t end, size_t grain, uint32_t op, double init, noesis_par_reduce_f64_chunk_fn fn, void *ctx) {{
    if (start >= end) return init;
    if (g_noesis_rt != NULL && g_noesis_rt->par_reduce_f64 != NULL) {{
        return g_noesis_rt->par_reduce_f64(start, end, grain, op, init, fn, ctx);
    }}
    return noesis_comb_f64(op, init, fn(start, end, ctx));
}}

static inline float noesis_call_par_reduce_f32(size_t start, size_t end, size_t grain, uint32_t op, float init, noesis_par_reduce_f32_chunk_fn fn, void *ctx) {{
    if (start >= end) return init;
    if (g_noesis_rt != NULL && g_noesis_rt->par_reduce_f32 != NULL) {{
        return g_noesis_rt->par_reduce_f32(start, end, grain, op, init, fn, ctx);
    }}
    return noesis_comb_f32(op, init, fn(start, end, ctx));
}}

static inline int64_t noesis_call_par_reduce_i64(size_t start, size_t end, size_t grain, uint32_t op, int64_t init, noesis_par_reduce_i64_chunk_fn fn, void *ctx) {{
    if (start >= end) return init;
    if (g_noesis_rt != NULL && g_noesis_rt->par_reduce_i64 != NULL) {{
        return g_noesis_rt->par_reduce_i64(start, end, grain, op, init, fn, ctx);
    }}
    return noesis_comb_i64(op, init, fn(start, end, ctx));
}}

static inline uint64_t noesis_call_par_reduce_u64(size_t start, size_t end, size_t grain, uint32_t op, uint64_t init, noesis_par_reduce_u64_chunk_fn fn, void *ctx) {{
    if (start >= end) return init;
    if (g_noesis_rt != NULL && g_noesis_rt->par_reduce_u64 != NULL) {{
        return g_noesis_rt->par_reduce_u64(start, end, grain, op, init, fn, ctx);
    }}
    return noesis_comb_u64(op, init, fn(start, end, ctx));
}}

static inline void noesis_call_par_join(noesis_par_join_branch_fn fn_a, void *ctx_a, noesis_par_join_branch_fn fn_b, void *ctx_b) {{
    if (g_noesis_rt != NULL && g_noesis_rt->par_join != NULL) {{
        g_noesis_rt->par_join(fn_a, ctx_a, fn_b, ctx_b);
    }} else {{
        fn_a(ctx_a);
        fn_b(ctx_b);
    }}
}}

"#,
        abi_ver = NOESIS_PARALLEL_ABI_VERSION
    );
}

fn emit_signature(func: &ParFunction, prefix: &str) -> String {
    let ret = match func.ret_ty {
        ParType::Void => "void",
        ParType::Scalar(s) => s.c_type(),
        _ => "void",
    };
    let mut params = Vec::new();
    for p in &func.params {
        let r = c_reg(&p.name);
        match p.ty {
            ParType::Scalar(s) => params.push(format!("{} {r}", s.c_type())),
            ParType::RoSlice(s) => {
                params.push(format!("const {} *restrict {r}_ptr", s.c_type()));
                params.push(format!("size_t {r}_len"));
            }
            ParType::MutSlice(s) => {
                params.push(format!("{} *restrict {r}_ptr", s.c_type()));
                params.push(format!("size_t {r}_len"));
            }
            ParType::AtomicU32 => params.push(format!("uint32_t *{r}")),
            ParType::AtomicU64 => params.push(format!("uint64_t *{r}")),
            ParType::Void => {}
        }
    }
    let param_str = if params.is_empty() {
        "void".to_string()
    } else {
        params.join(", ")
    };
    format!("{ret} {}({param_str})", c_fn_name(prefix, &func.name))
}

fn emit_function(func: &ParFunction, ctx: &mut CodegenCtx<'_>) -> String {
    let mut types = HashMap::new();
    for p in &func.params {
        types.insert(p.name.clone(), p.ty);
    }
    let by_ptr = HashSet::new();
    let mut out = String::new();
    let _ = writeln!(out, "{} {{", emit_signature(func, ctx.prefix));
    emit_stmts(
        &func.body,
        func.ret_ty,
        &mut types,
        &by_ptr,
        ctx,
        &mut out,
        2,
    );
    out.push_str("}\n");
    out
}

fn emit_operand(op: &ParOperand, expected: Option<ParScalar>, by_ptr: &HashSet<String>) -> String {
    match op {
        ParOperand::Reg(r) => {
            if by_ptr.contains(r) {
                format!("(*{})", c_reg(r))
            } else {
                c_reg(r)
            }
        }
        ParOperand::IntLit(v) => match expected {
            Some(ParScalar::F32) => format!("((float){v}.0f)"),
            Some(ParScalar::F64) => format!("((double){v}.0)"),
            Some(ParScalar::U64) => format!("((uint64_t){v}ULL)"),
            Some(ParScalar::Usize) => format!("((size_t){v}ULL)"),
            Some(ParScalar::I64) => format!("((int64_t){v}LL)"),
            Some(s) => format!("(({}){v})", s.c_type()),
            None => format!("{v}"),
        },
        ParOperand::FloatLit(v) => {
            let s = format_c_float(*v);
            match expected {
                Some(ParScalar::F32) => format!("((float){s})"),
                _ => s,
            }
        }
        ParOperand::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
    }
}

fn format_c_float(v: f64) -> String {
    if v.is_nan() {
        "NAN".to_string()
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            "INFINITY".to_string()
        } else {
            "(-INFINITY)".to_string()
        }
    } else {
        let s = format!("{v:?}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    }
}

fn emit_stmts(
    stmts: &[ParStmt],
    ret_ty: ParType,
    types: &mut HashMap<String, ParType>,
    by_ptr: &HashSet<String>,
    ctx: &mut CodegenCtx<'_>,
    out: &mut String,
    indent: usize,
) {
    let pad = " ".repeat(indent);
    for stmt in stmts {
        match stmt {
            ParStmt::Let { dst, ty, rhs, .. } => {
                let cr = c_reg(dst);
                let ct = ty.c_type();
                match rhs {
                    ParRhs::Copy(op) => {
                        let v = emit_operand(op, Some(*ty), by_ptr);
                        let _ = writeln!(out, "{pad}{ct} {cr} = ({ct})({v});");
                    }
                    ParRhs::Len(s) => {
                        let _ = writeln!(out, "{pad}size_t {cr} = {}_len;", c_reg(s));
                    }
                    ParRhs::Load { slice, index } => {
                        let idx = emit_operand(index, Some(ParScalar::Usize), by_ptr);
                        let _ = writeln!(out, "{pad}{ct} {cr} = {}_ptr[{idx}];", c_reg(slice));
                    }
                    ParRhs::BinAlu { op, a, b } => {
                        let ea = emit_operand(a, Some(*ty), by_ptr);
                        let eb = emit_operand(b, Some(*ty), by_ptr);
                        let expr = match op {
                            ParBinOp::Add => format!("(({ct})({ea}) + ({ct})({eb}))"),
                            ParBinOp::Sub => format!("(({ct})({ea}) - ({ct})({eb}))"),
                            ParBinOp::Mul => format!("(({ct})({ea}) * ({ct})({eb}))"),
                            ParBinOp::Div => format!("(({ct})({ea}) / ({ct})({eb}))"),
                            ParBinOp::Rem => format!("(({ct})({ea}) % ({ct})({eb}))"),
                            ParBinOp::And => format!("(({ct})({ea}) & ({ct})({eb}))"),
                            ParBinOp::Or => format!("(({ct})({ea}) | ({ct})({eb}))"),
                            ParBinOp::Xor => format!("(({ct})({ea}) ^ ({ct})({eb}))"),
                            ParBinOp::Shl => format!("(({ct})({ea}) << ({eb}))"),
                            ParBinOp::Shr => format!("(({ct})({ea}) >> ({eb}))"),
                            ParBinOp::Min => {
                                format!(
                                    "((({ct})({ea}) < ({ct})({eb})) ? ({ct})({ea}) : ({ct})({eb}))"
                                )
                            }
                            ParBinOp::Max => {
                                format!(
                                    "((({ct})({ea}) > ({ct})({eb})) ? ({ct})({ea}) : ({ct})({eb}))"
                                )
                            }
                        };
                        let _ = writeln!(out, "{pad}{ct} {cr} = ({ct}){expr};");
                    }
                    ParRhs::UnaryAlu { op, a } => {
                        let ea = emit_operand(a, Some(*ty), by_ptr);
                        let expr = match op {
                            ParUnaryOp::Neg => format!("(-({ct})({ea}))"),
                            ParUnaryOp::Not => {
                                if *ty == ParScalar::Bool {
                                    format!("(!({ea}))")
                                } else {
                                    format!("(~({ct})({ea}))")
                                }
                            }
                            ParUnaryOp::Abs => match ty {
                                ParScalar::F32 => format!("fabsf((float)({ea}))"),
                                ParScalar::F64 => format!("fabs((double)({ea}))"),
                                s if s.is_signed_int() => {
                                    format!("((({ct})({ea}) < 0) ? -({ct})({ea}) : ({ct})({ea}))")
                                }
                                _ => format!("({ct})({ea})"),
                            },
                            ParUnaryOp::Sqrt => match ty {
                                ParScalar::F32 => format!("sqrtf((float)({ea}))"),
                                _ => format!("sqrt((double)({ea}))"),
                            },
                        };
                        let _ = writeln!(out, "{pad}{ct} {cr} = ({ct}){expr};");
                    }
                    ParRhs::Cast { ty: target, a } => {
                        let ea = emit_operand(a, None, by_ptr);
                        let _ = writeln!(out, "{pad}{ct} {cr} = ({})({ea});", target.c_type());
                    }
                    ParRhs::Fma { a, b, c } => {
                        let ea = emit_operand(a, Some(*ty), by_ptr);
                        let eb = emit_operand(b, Some(*ty), by_ptr);
                        let ec = emit_operand(c, Some(*ty), by_ptr);
                        let f = if *ty == ParScalar::F32 { "fmaf" } else { "fma" };
                        let _ = writeln!(out, "{pad}{ct} {cr} = {f}({ea}, {eb}, {ec});");
                    }
                    ParRhs::Select {
                        cond,
                        then_val,
                        else_val,
                    } => {
                        let ec = emit_operand(cond, Some(ParScalar::Bool), by_ptr);
                        let et = emit_operand(then_val, Some(*ty), by_ptr);
                        let ef = emit_operand(else_val, Some(*ty), by_ptr);
                        let _ = writeln!(
                            out,
                            "{pad}{ct} {cr} = ({ec}) ? ({ct})({et}) : ({ct})({ef});"
                        );
                    }
                    ParRhs::Cmp { op, a, b } => {
                        let inferred = infer_operand_scalar(a, types)
                            .or_else(|| infer_operand_scalar(b, types));
                        let ea = emit_operand(a, inferred, by_ptr);
                        let eb = emit_operand(b, inferred, by_ptr);
                        let _ =
                            writeln!(out, "{pad}bool {cr} = (({ea}) {} ({eb}));", op.c_symbol());
                    }
                    ParRhs::Call { callee, args } => {
                        let call_expr = emit_call_expr(callee, args, by_ptr, ctx);
                        let _ = writeln!(out, "{pad}{ct} {cr} = {call_expr};");
                    }
                    ParRhs::AtomicLoad { atom, order } => {
                        let _ = writeln!(
                            out,
                            "{pad}{ct} {cr} = __atomic_load_n({}, {});",
                            c_reg(atom),
                            order.c_load_order()
                        );
                    }
                    ParRhs::AtomicRmw {
                        op,
                        atom,
                        val,
                        order,
                    } => {
                        let ev = emit_operand(val, Some(*ty), by_ptr);
                        let _ = writeln!(
                            out,
                            "{pad}{ct} {cr} = {}({}, ({ct})({ev}), {});",
                            op.c_builtin(),
                            c_reg(atom),
                            order.c_rmw_order()
                        );
                    }
                    ParRhs::AtomicCas {
                        atom,
                        expected,
                        desired,
                        order,
                    } => {
                        let atom_scalar = types
                            .get(atom)
                            .and_then(|t| t.atomic_scalar())
                            .unwrap_or(ParScalar::U64);
                        let act = atom_scalar.c_type();
                        let e_exp = emit_operand(expected, Some(atom_scalar), by_ptr);
                        let e_des = emit_operand(desired, Some(atom_scalar), by_ptr);
                        let exp_tmp = format!("__cas_exp_{}", ctx.fresh_id());
                        let _ = writeln!(out, "{pad}{act} {exp_tmp} = ({act})({e_exp});");
                        if *ty == ParScalar::Bool {
                            let _ = writeln!(
                                out,
                                "{pad}bool {cr} = __atomic_compare_exchange_n({}, &{exp_tmp}, ({act})({e_des}), false, {}, {});",
                                c_reg(atom),
                                order.c_rmw_order(),
                                order.c_cas_failure_order()
                            );
                        } else {
                            let _ = writeln!(
                                out,
                                "{pad}(void)__atomic_compare_exchange_n({}, &{exp_tmp}, ({act})({e_des}), false, {}, {});",
                                c_reg(atom),
                                order.c_rmw_order(),
                                order.c_cas_failure_order()
                            );
                            let _ = writeln!(out, "{pad}{ct} {cr} = ({ct}){exp_tmp};");
                        }
                    }
                    ParRhs::ParReduce {
                        op,
                        init,
                        start,
                        end,
                        idx_var,
                        body,
                        yield_val,
                    } => {
                        emit_par_reduce(
                            dst, *ty, *op, init, start, end, idx_var, body, yield_val, types,
                            by_ptr, ctx, out, indent,
                        );
                    }
                }
                types.insert(dst.clone(), ParType::Scalar(*ty));
            }
            ParStmt::Var { name, ty, init, .. } => {
                let ev = emit_operand(init, Some(*ty), by_ptr);
                let _ = writeln!(
                    out,
                    "{pad}{} {} = ({})({ev});",
                    ty.c_type(),
                    c_reg(name),
                    ty.c_type()
                );
                types.insert(name.clone(), ParType::Scalar(*ty));
            }
            ParStmt::Set { name, val, .. } => {
                let sty = match types.get(name).copied() {
                    Some(ParType::Scalar(s)) => Some(s),
                    _ => None,
                };
                let ev = emit_operand(val, sty, by_ptr);
                if by_ptr.contains(name) {
                    let _ = writeln!(out, "{pad}(*{}) = {ev};", c_reg(name));
                } else {
                    let _ = writeln!(out, "{pad}{} = {ev};", c_reg(name));
                }
            }
            ParStmt::Store {
                slice, index, val, ..
            } => {
                let elem_ty = match types.get(slice).copied() {
                    Some(ParType::MutSlice(s)) => Some(s),
                    _ => None,
                };
                let idx = emit_operand(index, Some(ParScalar::Usize), by_ptr);
                let ev = emit_operand(val, elem_ty, by_ptr);
                let _ = writeln!(out, "{pad}{}_ptr[{idx}] = {ev};", c_reg(slice));
            }
            ParStmt::AtomicStore {
                atom, val, order, ..
            } => {
                let atom_scalar = types.get(atom).and_then(|t| t.atomic_scalar());
                let ev = emit_operand(val, atom_scalar, by_ptr);
                let _ = writeln!(
                    out,
                    "{pad}__atomic_store_n({}, {ev}, {});",
                    c_reg(atom),
                    order.c_store_order()
                );
            }
            ParStmt::AtomicRmwVoid {
                op,
                atom,
                val,
                order,
                ..
            } => {
                let atom_scalar = types.get(atom).and_then(|t| t.atomic_scalar());
                let ev = emit_operand(val, atom_scalar, by_ptr);
                let _ = writeln!(
                    out,
                    "{pad}(void){}({}, {ev}, {});",
                    op.c_builtin(),
                    c_reg(atom),
                    order.c_rmw_order()
                );
            }
            ParStmt::Guard { op, a, b, .. } => {
                let inferred =
                    infer_operand_scalar(a, types).or_else(|| infer_operand_scalar(b, types));
                let ea = emit_operand(a, inferred, by_ptr);
                let eb = emit_operand(b, inferred, by_ptr);
                let ret_stmt = match ret_ty {
                    ParType::Void => "return;".to_string(),
                    ParType::Scalar(s) => format!("return ({})0;", s.c_type()),
                    _ => "return;".to_string(),
                };
                let _ = writeln!(
                    out,
                    "{pad}if (!(({ea}) {} ({eb}))) {{ {ret_stmt} }}",
                    op.c_symbol()
                );
            }
            ParStmt::SplitMut {
                src,
                mid,
                left,
                right,
                ..
            } => {
                let elem_ct = match types.get(src).copied() {
                    Some(ParType::MutSlice(s)) => {
                        types.insert(left.clone(), ParType::MutSlice(s));
                        types.insert(right.clone(), ParType::MutSlice(s));
                        s.c_type()
                    }
                    _ => "uint8_t",
                };
                let em = emit_operand(mid, Some(ParScalar::Usize), by_ptr);
                let cs = c_reg(src);
                let cl = c_reg(left);
                let cr = c_reg(right);
                let _ = writeln!(out, "{pad}size_t __mid_{cl} = (size_t)({em});");
                let _ = writeln!(out, "{pad}{elem_ct} *restrict {cl}_ptr = {cs}_ptr;");
                let _ = writeln!(out, "{pad}size_t {cl}_len = __mid_{cl};");
                let _ = writeln!(
                    out,
                    "{pad}{elem_ct} *restrict {cr}_ptr = {cs}_ptr + __mid_{cl};"
                );
                let _ = writeln!(out, "{pad}size_t {cr}_len = {cs}_len - __mid_{cl};");
            }
            ParStmt::CallVoid { callee, args, .. } => {
                let call_expr = emit_call_expr(callee, args, by_ptr, ctx);
                let _ = writeln!(out, "{pad}{call_expr};");
            }
            ParStmt::ForRange {
                idx_var,
                start,
                end,
                body,
                ..
            } => {
                let es = emit_operand(start, Some(ParScalar::Usize), by_ptr);
                let ee = emit_operand(end, Some(ParScalar::Usize), by_ptr);
                let ci = c_reg(idx_var);
                let _ = writeln!(
                    out,
                    "{pad}for (size_t {ci} = (size_t)({es}); {ci} < (size_t)({ee}); ++{ci}) {{"
                );
                let mut inner_types = types.clone();
                inner_types.insert(idx_var.clone(), ParType::Scalar(ParScalar::Usize));
                emit_stmts(body, ret_ty, &mut inner_types, by_ptr, ctx, out, indent + 2);
                let _ = writeln!(out, "{pad}}}");
            }
            ParStmt::ParFor {
                idx_var,
                start,
                end,
                body,
                ..
            } => {
                emit_par_for(idx_var, start, end, body, types, by_ptr, ctx, out, indent);
            }
            ParStmt::WhileLt { a, b, body, .. } => {
                let inferred =
                    infer_operand_scalar(a, types).or_else(|| infer_operand_scalar(b, types));
                let ea = emit_operand(a, inferred, by_ptr);
                let eb = emit_operand(b, inferred, by_ptr);
                let _ = writeln!(out, "{pad}while (({ea}) < ({eb})) {{");
                let mut inner_types = types.clone();
                emit_stmts(body, ret_ty, &mut inner_types, by_ptr, ctx, out, indent + 2);
                let _ = writeln!(out, "{pad}}}");
            }
            ParStmt::IfCond {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let ec = emit_operand(cond, Some(ParScalar::Bool), by_ptr);
                let _ = writeln!(out, "{pad}if ({ec}) {{");
                let mut t_types = types.clone();
                emit_stmts(
                    then_body,
                    ret_ty,
                    &mut t_types,
                    by_ptr,
                    ctx,
                    out,
                    indent + 2,
                );
                if else_body.is_empty() {
                    let _ = writeln!(out, "{pad}}}");
                } else {
                    let _ = writeln!(out, "{pad}}} else {{");
                    let mut e_types = types.clone();
                    emit_stmts(
                        else_body,
                        ret_ty,
                        &mut e_types,
                        by_ptr,
                        ctx,
                        out,
                        indent + 2,
                    );
                    let _ = writeln!(out, "{pad}}}");
                }
            }
            ParStmt::ParJoin {
                left_body,
                right_body,
                ..
            } => {
                emit_par_join(left_body, right_body, types, by_ptr, ctx, out, indent);
            }
            ParStmt::Ret { val, .. } => match val {
                None => {
                    let _ = writeln!(out, "{pad}return;");
                }
                Some(op) => {
                    let rt = match ret_ty {
                        ParType::Scalar(s) => Some(s),
                        _ => None,
                    };
                    let ev = emit_operand(op, rt, by_ptr);
                    let _ = writeln!(out, "{pad}return {ev};");
                }
            },
        }
    }
}

fn infer_operand_scalar(op: &ParOperand, types: &HashMap<String, ParType>) -> Option<ParScalar> {
    match op {
        ParOperand::Reg(r) => match types.get(r).copied() {
            Some(ParType::Scalar(s)) => Some(s),
            _ => None,
        },
        ParOperand::BoolLit(_) => Some(ParScalar::Bool),
        _ => None,
    }
}

fn emit_call_expr(
    callee: &str,
    args: &[ParOperand],
    by_ptr: &HashSet<String>,
    ctx: &CodegenCtx<'_>,
) -> String {
    let mut c_args = Vec::new();
    if let Some(sig) = ctx.func_sigs.get(callee) {
        for (arg, param) in args.iter().zip(sig.params.iter()) {
            match param.ty {
                ParType::RoSlice(_) | ParType::MutSlice(_) => {
                    if let ParOperand::Reg(r) = arg {
                        c_args.push(format!("{}_ptr", c_reg(r)));
                        c_args.push(format!("{}_len", c_reg(r)));
                    }
                }
                ParType::AtomicU32 | ParType::AtomicU64 => {
                    if let ParOperand::Reg(r) = arg {
                        c_args.push(c_reg(r));
                    }
                }
                ParType::Scalar(s) => {
                    c_args.push(emit_operand(arg, Some(s), by_ptr));
                }
                ParType::Void => {}
            }
        }
    }
    format!("{}({})", c_fn_name(ctx.prefix, callee), c_args.join(", "))
}

/// Emits a capture struct definition, an initializer expression at the call site, and local
/// unpacking declarations inside the outlined worker function.
fn build_capture_struct(
    struct_name: &str,
    captured: &BTreeSet<String>,
    mutated_vars: &BTreeSet<String>,
    outer_types: &HashMap<String, ParType>,
    outer_by_ptr: &HashSet<String>,
) -> (String, String, String, HashSet<String>) {
    let mut struct_def = format!("struct {struct_name} {{\n");
    let mut init_fields = Vec::new();
    let mut unpack = String::new();
    let mut inner_by_ptr = HashSet::new();

    if captured.is_empty() {
        struct_def.push_str("  int __dummy;\n");
        init_fields.push("0".to_string());
    } else {
        for reg in captured {
            let Some(ty) = outer_types.get(reg).copied() else {
                continue;
            };
            let cr = c_reg(reg);
            match ty {
                ParType::RoSlice(s) => {
                    let ct = s.c_type();
                    let _ = writeln!(struct_def, "  const {ct} *{cr}_ptr;");
                    let _ = writeln!(struct_def, "  size_t {cr}_len;");
                    init_fields.push(format!("{cr}_ptr"));
                    init_fields.push(format!("{cr}_len"));
                    let _ = writeln!(
                        unpack,
                        "  const {ct} *restrict {cr}_ptr = __ctx->{cr}_ptr;\n  size_t {cr}_len = __ctx->{cr}_len;\n  (void){cr}_len;"
                    );
                }
                ParType::MutSlice(s) => {
                    let ct = s.c_type();
                    let _ = writeln!(struct_def, "  {ct} *{cr}_ptr;");
                    let _ = writeln!(struct_def, "  size_t {cr}_len;");
                    init_fields.push(format!("{cr}_ptr"));
                    init_fields.push(format!("{cr}_len"));
                    let _ = writeln!(
                        unpack,
                        "  {ct} *restrict {cr}_ptr = __ctx->{cr}_ptr;\n  size_t {cr}_len = __ctx->{cr}_len;\n  (void){cr}_len;"
                    );
                }
                ParType::AtomicU32 => {
                    let _ = writeln!(struct_def, "  uint32_t *{cr};");
                    init_fields.push(cr.clone());
                    let _ = writeln!(unpack, "  uint32_t *{cr} = __ctx->{cr};");
                }
                ParType::AtomicU64 => {
                    let _ = writeln!(struct_def, "  uint64_t *{cr};");
                    init_fields.push(cr.clone());
                    let _ = writeln!(unpack, "  uint64_t *{cr} = __ctx->{cr};");
                }
                ParType::Scalar(s) => {
                    let ct = s.c_type();
                    if mutated_vars.contains(reg) {
                        let _ = writeln!(struct_def, "  {ct} *{cr};");
                        if outer_by_ptr.contains(reg) {
                            init_fields.push(cr.clone());
                        } else {
                            init_fields.push(format!("&{cr}"));
                        }
                        let _ = writeln!(unpack, "  {ct} *{cr} = __ctx->{cr};");
                        inner_by_ptr.insert(reg.clone());
                    } else {
                        let _ = writeln!(struct_def, "  {ct} {cr};");
                        if outer_by_ptr.contains(reg) {
                            init_fields.push(format!("(*{cr})"));
                        } else {
                            init_fields.push(cr.clone());
                        }
                        let _ = writeln!(unpack, "  const {ct} {cr} = __ctx->{cr};");
                    }
                }
                ParType::Void => {}
            }
        }
    }

    if init_fields.is_empty() {
        struct_def.push_str("  int __dummy;\n");
        init_fields.push("0".to_string());
    }
    struct_def.push_str("};\n");
    let init_expr = format!("{{ {} }}", init_fields.join(", "));
    (struct_def, init_expr, unpack, inner_by_ptr)
}

#[allow(clippy::too_many_arguments)]
fn emit_par_for(
    idx_var: &str,
    start: &ParOperand,
    end: &ParOperand,
    body: &[ParStmt],
    types: &HashMap<String, ParType>,
    by_ptr: &HashSet<String>,
    ctx: &mut CodegenCtx<'_>,
    out: &mut String,
    indent: usize,
) {
    let id = ctx.fresh_id();
    let struct_name = format!("__noesis_pf_ctx_{id}");
    let fn_name = format!("__noesis_pf_body_{id}");

    let (mut captured, _) = collect_referenced_regs(body);
    captured.remove(idx_var);
    let empty_mutated = BTreeSet::new();
    let (struct_def, init_expr, unpack, inner_by_ptr) =
        build_capture_struct(&struct_name, &captured, &empty_mutated, types, by_ptr);

    let mut worker_fn = String::new();
    worker_fn.push_str(&struct_def);
    let _ = writeln!(
        worker_fn,
        "static void {fn_name}(size_t __start, size_t __end, void *__raw_ctx) {{"
    );
    let _ = writeln!(
        worker_fn,
        "  const struct {struct_name} *__ctx = (const struct {struct_name} *)__raw_ctx;"
    );
    let _ = writeln!(worker_fn, "  (void)__ctx;");
    worker_fn.push_str(&unpack);

    let ci = c_reg(idx_var);
    let _ = writeln!(
        worker_fn,
        "  for (size_t {ci} = __start; {ci} < __end; ++{ci}) {{"
    );
    let mut inner_types = types.clone();
    inner_types.insert(idx_var.to_string(), ParType::Scalar(ParScalar::Usize));
    emit_stmts(
        body,
        ParType::Void,
        &mut inner_types,
        &inner_by_ptr,
        ctx,
        &mut worker_fn,
        4,
    );
    worker_fn.push_str("  }\n}\n");
    ctx.outlined.push(worker_fn);

    let pad = " ".repeat(indent);
    let es = emit_operand(start, Some(ParScalar::Usize), by_ptr);
    let ee = emit_operand(end, Some(ParScalar::Usize), by_ptr);
    let _ = writeln!(out, "{pad}{{");
    let _ = writeln!(out, "{pad}  struct {struct_name} __ctx = {init_expr};");
    let _ = writeln!(
        out,
        "{pad}  noesis_call_par_for((size_t)({es}), (size_t)({ee}), 0, {fn_name}, &__ctx);"
    );
    let _ = writeln!(out, "{pad}}}");
}

#[allow(clippy::too_many_arguments)]
fn emit_par_reduce(
    dst: &str,
    dst_ty: ParScalar,
    op: ParReduceOp,
    init: &ParOperand,
    start: &ParOperand,
    end: &ParOperand,
    idx_var: &str,
    body: &[ParStmt],
    yield_val: &ParOperand,
    types: &HashMap<String, ParType>,
    by_ptr: &HashSet<String>,
    ctx: &mut CodegenCtx<'_>,
    out: &mut String,
    indent: usize,
) {
    let id = ctx.fresh_id();
    let struct_name = format!("__noesis_pr_ctx_{id}");
    let fn_name = format!("__noesis_pr_body_{id}");

    let (mut captured, _) = collect_referenced_regs(body);
    let mut local_defs = BTreeSet::new();
    local_defs.insert(idx_var.to_string());
    for s in body {
        if let ParStmt::Let { dst: d, .. } = s {
            local_defs.insert(d.clone());
        } else if let ParStmt::Var { name, .. } = s {
            local_defs.insert(name.clone());
        }
    }
    collect_operand_reg(yield_val, &local_defs, &mut captured);
    captured.remove(idx_var);

    let empty_mutated = BTreeSet::new();
    let (struct_def, init_expr, unpack, inner_by_ptr) =
        build_capture_struct(&struct_name, &captured, &empty_mutated, types, by_ptr);

    let (abi_ct, call_helper, comb_helper, identity_lit) = reduce_abi_spec(dst_ty, op);
    let op_tag = op.abi_tag() as u32;

    let mut worker_fn = String::new();
    worker_fn.push_str(&struct_def);
    let _ = writeln!(
        worker_fn,
        "static {abi_ct} {fn_name}(size_t __start, size_t __end, void *__raw_ctx) {{"
    );
    let _ = writeln!(
        worker_fn,
        "  const struct {struct_name} *__ctx = (const struct {struct_name} *)__raw_ctx;"
    );
    let _ = writeln!(worker_fn, "  (void)__ctx;");
    worker_fn.push_str(&unpack);
    let _ = writeln!(worker_fn, "  {abi_ct} __local_acc = {identity_lit};");

    let ci = c_reg(idx_var);
    let _ = writeln!(
        worker_fn,
        "  for (size_t {ci} = __start; {ci} < __end; ++{ci}) {{"
    );
    let mut inner_types = types.clone();
    inner_types.insert(idx_var.to_string(), ParType::Scalar(ParScalar::Usize));
    emit_stmts(
        body,
        ParType::Void,
        &mut inner_types,
        &inner_by_ptr,
        ctx,
        &mut worker_fn,
        4,
    );
    let ey = emit_operand(yield_val, Some(dst_ty), &inner_by_ptr);
    let _ = writeln!(
        worker_fn,
        "    __local_acc = {comb_helper}({op_tag}u, __local_acc, ({abi_ct})({ey}));"
    );
    worker_fn.push_str("  }\n  return __local_acc;\n}\n");
    ctx.outlined.push(worker_fn);

    let pad = " ".repeat(indent);
    let ct = dst_ty.c_type();
    let cr = c_reg(dst);
    let es = emit_operand(start, Some(ParScalar::Usize), by_ptr);
    let ee = emit_operand(end, Some(ParScalar::Usize), by_ptr);
    let ei = emit_operand(init, Some(dst_ty), by_ptr);
    let _ = writeln!(out, "{pad}{ct} {cr};");
    let _ = writeln!(out, "{pad}{{");
    let _ = writeln!(out, "{pad}  struct {struct_name} __ctx = {init_expr};");
    let _ = writeln!(
        out,
        "{pad}  {cr} = ({ct}){call_helper}((size_t)({es}), (size_t)({ee}), 0, {op_tag}u, ({abi_ct})({ei}), {fn_name}, &__ctx);"
    );
    let _ = writeln!(out, "{pad}}}");
}

fn reduce_abi_spec(
    dst_ty: ParScalar,
    op: ParReduceOp,
) -> (&'static str, &'static str, &'static str, &'static str) {
    match dst_ty {
        ParScalar::F64 => {
            let id = match op {
                ParReduceOp::Add => "0.0",
                ParReduceOp::Mul => "1.0",
                ParReduceOp::Min => "INFINITY",
                ParReduceOp::Max => "(-INFINITY)",
                _ => "0.0",
            };
            (
                "double",
                "noesis_call_par_reduce_f64",
                "noesis_comb_f64",
                id,
            )
        }
        ParScalar::F32 => {
            let id = match op {
                ParReduceOp::Add => "0.0f",
                ParReduceOp::Mul => "1.0f",
                ParReduceOp::Min => "((float)INFINITY)",
                ParReduceOp::Max => "((float)(-INFINITY))",
                _ => "0.0f",
            };
            ("float", "noesis_call_par_reduce_f32", "noesis_comb_f32", id)
        }
        s if s.is_signed_int() => {
            let id = match op {
                ParReduceOp::Add | ParReduceOp::Or | ParReduceOp::Xor => "INT64_C(0)",
                ParReduceOp::Mul => "INT64_C(1)",
                ParReduceOp::Min => "INT64_MAX",
                ParReduceOp::Max => "INT64_MIN",
                ParReduceOp::And => "(~INT64_C(0))",
            };
            (
                "int64_t",
                "noesis_call_par_reduce_i64",
                "noesis_comb_i64",
                id,
            )
        }
        _ => {
            let id = match op {
                ParReduceOp::Add | ParReduceOp::Or | ParReduceOp::Xor | ParReduceOp::Max => {
                    "UINT64_C(0)"
                }
                ParReduceOp::Mul => "UINT64_C(1)",
                ParReduceOp::Min | ParReduceOp::And => "UINT64_MAX",
            };
            (
                "uint64_t",
                "noesis_call_par_reduce_u64",
                "noesis_comb_u64",
                id,
            )
        }
    }
}

fn emit_par_join(
    left_body: &[ParStmt],
    right_body: &[ParStmt],
    types: &HashMap<String, ParType>,
    by_ptr: &HashSet<String>,
    ctx: &mut CodegenCtx<'_>,
    out: &mut String,
    indent: usize,
) {
    let id = ctx.fresh_id();
    let struct_a = format!("__noesis_pj_ctx_a_{id}");
    let fn_a = format!("__noesis_pj_arm_a_{id}");
    let struct_b = format!("__noesis_pj_ctx_b_{id}");
    let fn_b = format!("__noesis_pj_arm_b_{id}");

    let (cap_a, mut_a) = collect_referenced_regs(left_body);
    let (sdef_a, init_a, unpack_a, bp_a) =
        build_capture_struct(&struct_a, &cap_a, &mut_a, types, by_ptr);
    let mut arm_a_code = String::new();
    arm_a_code.push_str(&sdef_a);
    let _ = writeln!(arm_a_code, "static void {fn_a}(void *__raw_ctx) {{");
    let _ = writeln!(
        arm_a_code,
        "  const struct {struct_a} *__ctx = (const struct {struct_a} *)__raw_ctx;"
    );
    let _ = writeln!(arm_a_code, "  (void)__ctx;");
    arm_a_code.push_str(&unpack_a);
    let mut types_a = types.clone();
    emit_stmts(
        left_body,
        ParType::Void,
        &mut types_a,
        &bp_a,
        ctx,
        &mut arm_a_code,
        2,
    );
    arm_a_code.push_str("}\n");
    ctx.outlined.push(arm_a_code);

    let (cap_b, mut_b) = collect_referenced_regs(right_body);
    let (sdef_b, init_b, unpack_b, bp_b) =
        build_capture_struct(&struct_b, &cap_b, &mut_b, types, by_ptr);
    let mut arm_b_code = String::new();
    arm_b_code.push_str(&sdef_b);
    let _ = writeln!(arm_b_code, "static void {fn_b}(void *__raw_ctx) {{");
    let _ = writeln!(
        arm_b_code,
        "  const struct {struct_b} *__ctx = (const struct {struct_b} *)__raw_ctx;"
    );
    let _ = writeln!(arm_b_code, "  (void)__ctx;");
    arm_b_code.push_str(&unpack_b);
    let mut types_b = types.clone();
    emit_stmts(
        right_body,
        ParType::Void,
        &mut types_b,
        &bp_b,
        ctx,
        &mut arm_b_code,
        2,
    );
    arm_b_code.push_str("}\n");
    ctx.outlined.push(arm_b_code);

    let pad = " ".repeat(indent);
    let _ = writeln!(out, "{pad}{{");
    let _ = writeln!(out, "{pad}  struct {struct_a} __ctx_a = {init_a};");
    let _ = writeln!(out, "{pad}  struct {struct_b} __ctx_b = {init_b};");
    let _ = writeln!(
        out,
        "{pad}  noesis_call_par_join({fn_a}, &__ctx_a, {fn_b}, &__ctx_b);"
    );
    let _ = writeln!(out, "{pad}}}");
}
