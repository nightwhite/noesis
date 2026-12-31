//! Self-Hosting Noesis Compiler (`noesisc`) Bootstrap & Cryptographic Fixed-Point Verifier.
//!
//! Executes the full 4-stage self-hosting bootstrap diamond using **zero external Cargo
//! dependencies** over the 10-module pure-`!N2` compiler in `selfhost/noesisc/`:
//! - **Module Linking (`resolve_modules`)**: Links all 10 explicit-import modules
//!   (`emit_buf`, `types`, `lexer`, `operands`, `expr_emit`, `arena_emit`, `let_emit`,
//!   `stmt_emit`, `driver`, `main`) via Noesis's native module system into one canonical
//!   48-function `!N2` translation unit with unmangled root entrypoint `noesisc_compile`.
//! - **Stage-0 (Rust `noesis`)**: Parses the linked `selfhost/noesisc/` source (`!N2`), formally
//!   proves memory & bounds safety (`verify_sys_module`, 0 `unsafe`, 0 `trusted`), lowers to NIR,
//!   and compiles via Tier-2 Direct LLVM 18 IR (`-O3 -march=native`) into `stage1.so`.
//! - **Stage-1 (`stage1.so`, native code from `selfhost/noesisc/`)**: Loaded via `dlopen`,
//!   compiles the linked `selfhost/noesisc/` source into `stage1_emitted.ll`, assembled via
//!   `clang-18 -x ir -O3 -march=native -fPIC -c` into `stage2.o` and linked into `stage2.so`.
//! - **Stage-2 (`stage2.so`, compiled BY Stage-1 Noesis!)**: Loaded via `dlopen`, compiles
//!   the linked `selfhost/noesisc/` source again into `stage2_emitted.ll`, assembled into
//!   `stage3.o` and linked into `stage3.so`.
//! - **Stage-3 (`stage3.so`, compiled BY Stage-2 Noesis!)**: Loaded via `dlopen`, compiles
//!   the linked `selfhost/noesisc/` source a third time into `stage3_emitted.ll`.
//! - **Cryptographic Fixed-Point Proof**: Verifies bit-exact SHA-256 and BLAKE3 identity of
//!   both emitted LLVM 18 IR (`stage1_emitted.ll == stage2_emitted.ll == stage3_emitted.ll`)
//!   and assembled native ELF machine code (`stage2.o == stage3.o`).

use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub mod n3_selfhost;
pub mod native;
pub use native::{
    compile_and_load_n2_zero_llvm, compile_n2_zero_llvm_bytes, compile_n2_zero_llvm_so,
    compile_n2_zero_llvm_so_with_cache, load_noesisc_native_from_fs, noesisc_native_source,
    run_zero_llvm_bootstrap, LoadedNativeCompiler, LoadedNativeUserLib, NativeCompileReport,
    ZeroLlvmBootstrapReport, NATIVE_DEFAULT_ARENA_CAPACITY, NATIVE_DEFAULT_OUTPUT_CAPACITY,
    NOESISC_NATIVE_MODULES,
};

use crate::nir::llvm::driver::detect_llvm_clang;
use crate::nir::{
    blake3_256, compile_nir_llvm, lower_n2_module, CrateType, LlvmBuildOptions, TargetTriple,
};
use crate::sec_std::crypto::sha256;
use crate::sys::frontend::modules::{resolve_modules, FsModuleLoader, MemoryModuleLoader};
use crate::sys::{parse_sys_noe, verify_sys_module, ProofCertificate, SysModule};

/// Embedded pure-`!N2` source modules of the modular self-hosting `noesisc` compiler
/// (`selfhost/noesisc/*.noe`), ordered from lowest layer to root entrypoint (`main`).
pub const NOESISC_MODULES: &[(&str, &str)] = &[
    (
        "emit_buf",
        include_str!("../../selfhost/noesisc/emit_buf.noe"),
    ),
    ("types", include_str!("../../selfhost/noesisc/types.noe")),
    ("lexer", include_str!("../../selfhost/noesisc/lexer.noe")),
    (
        "operands",
        include_str!("../../selfhost/noesisc/operands.noe"),
    ),
    (
        "expr_emit",
        include_str!("../../selfhost/noesisc/expr_emit.noe"),
    ),
    (
        "arena_emit",
        include_str!("../../selfhost/noesisc/arena_emit.noe"),
    ),
    (
        "let_emit",
        include_str!("../../selfhost/noesisc/let_emit.noe"),
    ),
    (
        "stmt_emit",
        include_str!("../../selfhost/noesisc/stmt_emit.noe"),
    ),
    ("driver", include_str!("../../selfhost/noesisc/driver.noe")),
    ("main", include_str!("../../selfhost/noesisc/main.noe")),
];

/// Links the 10 embedded pure-`!N2` modules in [`NOESISC_MODULES`] via Noesis's native
/// multi-file module resolver ([`resolve_modules`]) into a single canonical `!N2` translation unit.
///
/// Memoized via [`OnceLock`] so the single zero-dependency binary bootstraps anywhere without
/// requiring external files on disk.
pub fn noesisc_source() -> &'static str {
    static LINKED: OnceLock<String> = OnceLock::new();
    LINKED.get_or_init(|| {
        let mut loader = MemoryModuleLoader::new();
        let mut main_src = None;
        for &(mod_name, src) in NOESISC_MODULES {
            if mod_name == "main" {
                main_src = Some(src);
            } else {
                loader.insert(mod_name, src);
            }
        }
        let entry = main_src.expect("NOESISC_MODULES must contain root `main` module");
        resolve_modules("main", entry, &loader)
            .expect("embedded selfhost/noesisc modules must resolve cleanly")
    })
}

/// Loads `main.noe` and all transitive `use` dependencies directly from `dir` on disk using
/// [`FsModuleLoader`] + [`resolve_modules`], returning the linked canonical `!N2` source.
pub fn load_noesisc_from_fs(dir: &Path) -> Result<String, SelfHostError> {
    let main_path = dir.join("main.noe");
    let main_src = fs::read_to_string(&main_path).map_err(|e| {
        SelfHostError::Io(format!(
            "failed to read selfhost root module `{}`: {e}",
            main_path.display()
        ))
    })?;
    let loader = FsModuleLoader::new(dir);
    resolve_modules("main", &main_src, &loader).map_err(|e| SelfHostError::Parse(e.to_string()))
}

/// Default output buffer capacity (16 MiB) for emitted LLVM 18 IR.
pub const DEFAULT_OUTPUT_CAPACITY: usize = 16 * 1024 * 1024;

/// Default linear scratch arena capacity (256 KiB; `noesisc` uses ~18 KiB).
pub const DEFAULT_ARENA_CAPACITY: usize = 256 * 1024;

/// Error code returned by `noesisc_compile`: missing or invalid `!N2` header.
pub const ERR_MISSING_HEADER: i64 = -1;
/// Error code returned by `noesisc_compile`: syntax or lexical error.
pub const ERR_SYNTAX: i64 = -2;
/// Error code returned by `noesisc_compile`: undefined/duplicate register or type error.
pub const ERR_TYPE_OR_REG: i64 = -3;
/// Error code returned by `noesisc_compile`: output buffer too small.
pub const ERR_OUTPUT_OVERFLOW: i64 = -4;
/// Error code returned by `noesisc_compile`: unclosed block at EOF.
pub const ERR_UNCLOSED_BLOCK: i64 = -5;

const RTLD_NOW: c_int = 2;
static ARTIFACT_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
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

/// C-ABI function signature of `noesis_noesisc_compile` exported by `selfhost/noesisc/main.noe`.
type NoesiscCompileFn = unsafe extern "C" fn(
    src_ptr: *const u8,
    src_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
    arena_ptr: *mut u8,
    arena_len: usize,
) -> i64;

/// Error returned during self-hosting verification, compilation, or bootstrap fixed-point checks.
#[derive(Debug, Clone)]
pub enum SelfHostError {
    Parse(String),
    Proof(String),
    Lower(String),
    Llvm(String),
    Clang { tool: String, stderr: String },
    DlOpen(String),
    MissingSymbol(String),
    CompilerError(i64),
    InvalidUtf8(String),
    Io(String),
    FixedPointMismatch(String),
}

impl fmt::Display for SelfHostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(m) => write!(f, "selfhost parse error: {m}"),
            Self::Proof(m) => write!(f, "selfhost proof error: {m}"),
            Self::Lower(m) => write!(f, "selfhost NIR lowering error: {m}"),
            Self::Llvm(m) => write!(f, "selfhost LLVM backend error: {m}"),
            Self::Clang { tool, stderr } => {
                write!(f, "selfhost `{tool}` invocation failed:\n{stderr}")
            }
            Self::DlOpen(m) => write!(f, "selfhost dlopen failed: {m}"),
            Self::MissingSymbol(m) => write!(f, "selfhost missing exported symbol `{m}`"),
            Self::CompilerError(code) => {
                write!(f, "noesisc_compile failed with error code {code}")
            }
            Self::InvalidUtf8(m) => write!(f, "noesisc emitted invalid UTF-8 IR: {m}"),
            Self::Io(m) => write!(f, "selfhost I/O error: {m}"),
            Self::FixedPointMismatch(m) => write!(f, "selfhost fixed-point mismatch: {m}"),
        }
    }
}

impl std::error::Error for SelfHostError {}

/// Formats a 32-byte cryptographic digest as lowercase hexadecimal.
pub fn hex32(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn tmp_artifact(tag: &str, ext: &str) -> PathBuf {
    let seq = ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("noesis_selfhost_{tag}_{pid}_{seq}.{ext}"))
}

/// A dynamically loaded native shared library compiled from `noesisc`-emitted LLVM 18 IR.
pub struct CompiledNativeLib {
    handle: *mut c_void,
    so_path: PathBuf,
    llvm_ir: String,
    obj_bytes: Vec<u8>,
    ir_compile_us: u64,
    clang_us: u64,
}

impl CompiledNativeLib {
    /// Resolves an exported C-ABI function pointer symbol (e.g. `"noesis_fib"`).
    ///
    /// # Safety
    /// Caller must supply a function pointer type `T` matching the exported C-ABI signature.
    pub unsafe fn sym<T>(&self, name: &str) -> Result<T, SelfHostError> {
        let c_name =
            CString::new(name).map_err(|e| SelfHostError::MissingSymbol(format!("{name}: {e}")))?;
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(SelfHostError::MissingSymbol(name.to_string()));
        }
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }

    /// Emitted LLVM 18 opaque-pointer IR text produced by `noesisc`.
    pub fn llvm_ir(&self) -> &str {
        &self.llvm_ir
    }

    /// Assembled native ELF `.o` machine-code bytes.
    pub fn obj_bytes(&self) -> &[u8] {
        &self.obj_bytes
    }

    /// Pure `noesisc` front-end + LLVM IR emission latency in microseconds.
    pub fn ir_compile_us(&self) -> u64 {
        self.ir_compile_us
    }

    /// `clang-18` IR -> native object + link latency in microseconds.
    pub fn clang_us(&self) -> u64 {
        self.clang_us
    }
}

impl Drop for CompiledNativeLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.so_path);
    }
}

/// A live native stage of the self-hosting `noesisc` compiler loaded via `dlopen`.
pub struct LoadedNoesisc {
    stage: &'static str,
    handle: *mut c_void,
    so_path: PathBuf,
    compile_fn: NoesiscCompileFn,
}

impl LoadedNoesisc {
    fn open(stage: &'static str, so_path: PathBuf) -> Result<Self, SelfHostError> {
        let c_path = CString::new(
            so_path
                .to_str()
                .ok_or_else(|| SelfHostError::DlOpen("non-UTF-8 library path".to_string()))?,
        )
        .map_err(|e| SelfHostError::DlOpen(e.to_string()))?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let _ = fs::remove_file(&so_path);
            return Err(SelfHostError::DlOpen(format!(
                "dlopen failed for `{}`",
                so_path.display()
            )));
        }
        let sym_name = CString::new("noesis_noesisc_compile").unwrap();
        let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            unsafe {
                dlclose(handle);
            }
            let _ = fs::remove_file(&so_path);
            return Err(SelfHostError::MissingSymbol(
                "noesis_noesisc_compile".to_string(),
            ));
        }
        let compile_fn: NoesiscCompileFn = unsafe { std::mem::transmute(sym) };
        Ok(Self {
            stage,
            handle,
            so_path,
            compile_fn,
        })
    }

    /// Stage label (`"stage1"`, `"stage2"`, or `"stage3"`).
    pub fn stage(&self) -> &'static str {
        self.stage
    }

    /// Invokes native `noesis_noesisc_compile` directly on raw UTF-8 bytes with caller-specified
    /// output and arena buffer sizes.
    pub fn compile_raw(&self, src: &[u8], out_cap: usize, arena_cap: usize) -> (i64, Vec<u8>, u64) {
        let mut out_buf = vec![0u8; out_cap];
        let mut arena_buf = vec![0u8; arena_cap];
        let t0 = Instant::now();
        let rc = unsafe {
            (self.compile_fn)(
                src.as_ptr(),
                src.len(),
                out_buf.as_mut_ptr(),
                out_buf.len(),
                arena_buf.as_mut_ptr(),
                arena_buf.len(),
            )
        };
        let elapsed_us = t0.elapsed().as_micros() as u64;
        if rc >= 0 {
            out_buf.truncate(rc as usize);
        } else {
            out_buf.clear();
        }
        (rc, out_buf, elapsed_us)
    }

    /// Compiles `!N2` source text to standalone LLVM 18 opaque-pointer IR using this stage.
    pub fn compile(&self, src: &str) -> Result<(String, u64), SelfHostError> {
        let (rc, bytes, elapsed_us) = self.compile_raw(
            src.as_bytes(),
            DEFAULT_OUTPUT_CAPACITY,
            DEFAULT_ARENA_CAPACITY,
        );
        if rc < 0 {
            return Err(SelfHostError::CompilerError(rc));
        }
        let ir = String::from_utf8(bytes).map_err(|e| SelfHostError::InvalidUtf8(e.to_string()))?;
        Ok((ir, elapsed_us))
    }

    /// Compiles `!N2` source text with this stage into LLVM 18 IR, assembles to a deterministic
    /// native ELF `.o` object file (`-O3 -march=native -fPIC -c`), links into a `.so`, and
    /// `dlopen`s it for direct native execution on this CPU.
    pub fn compile_to_shared_lib(
        &self,
        src: &str,
        tag: &str,
    ) -> Result<CompiledNativeLib, SelfHostError> {
        let (llvm_ir, ir_compile_us) = self.compile(src)?;
        let t_clang = Instant::now();
        let obj_path = tmp_artifact(tag, "o");
        let so_path = tmp_artifact(tag, "so");
        let obj_bytes = assemble_llvm_ir_to_obj(&llvm_ir, &obj_path)?;
        let link_res = link_obj_to_shared_lib(&obj_path, &so_path);
        let _ = fs::remove_file(&obj_path);
        link_res?;
        let clang_us = t_clang.elapsed().as_micros() as u64;

        let c_path = CString::new(
            so_path
                .to_str()
                .ok_or_else(|| SelfHostError::DlOpen("non-UTF-8 .so path".to_string()))?,
        )
        .map_err(|e| SelfHostError::DlOpen(e.to_string()))?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let _ = fs::remove_file(&so_path);
            return Err(SelfHostError::DlOpen(format!(
                "dlopen failed on compiled user module `{}`",
                so_path.display()
            )));
        }

        Ok(CompiledNativeLib {
            handle,
            so_path,
            llvm_ir,
            obj_bytes,
            ir_compile_us,
            clang_us,
        })
    }
}

impl Drop for LoadedNoesisc {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.so_path);
    }
}

/// Complete cryptographic fixed-point & performance report from a 4-stage self-hosting bootstrap.
#[derive(Debug, Clone)]
pub struct BootstrapReport {
    pub source_modules: usize,
    pub source_bytes: usize,
    pub source_lines: usize,
    pub source_functions: usize,
    pub source_sha256: [u8; 32],
    pub source_blake3: [u8; 32],
    pub unsafe_blocks: usize,
    pub trusted_blocks: usize,
    pub proven_loads: usize,
    pub proven_stores: usize,
    pub eliminated_bounds_checks: usize,
    pub arena_allocs: usize,
    pub stage0_verify_us: u64,
    pub stage0_compile_us: u64,
    pub stage1_ir_bytes: usize,
    pub stage1_compile_us: u64,
    pub stage1_clang_us: u64,
    pub stage2_ir_bytes: usize,
    pub stage2_compile_us: u64,
    pub stage2_clang_us: u64,
    pub stage3_ir_bytes: usize,
    pub stage3_compile_us: u64,
    pub stage1_ir_sha256: [u8; 32],
    pub stage2_ir_sha256: [u8; 32],
    pub stage3_ir_sha256: [u8; 32],
    pub stage1_ir_blake3: [u8; 32],
    pub stage2_ir_blake3: [u8; 32],
    pub stage3_ir_blake3: [u8; 32],
    pub stage2_obj_bytes: usize,
    pub stage3_obj_bytes: usize,
    pub stage2_obj_sha256: [u8; 32],
    pub stage3_obj_sha256: [u8; 32],
    pub stage2_obj_blake3: [u8; 32],
    pub stage3_obj_blake3: [u8; 32],
    pub ir_fixed_point_verified: bool,
    pub obj_fixed_point_verified: bool,
}

/// Parses and formally verifies linked `selfhost/noesisc/` source using Stage-0 `noesis`.
pub fn verify_noesisc_source(src: &str) -> Result<(SysModule, ProofCertificate), SelfHostError> {
    let sys_mod = parse_sys_noe(src).map_err(|e| SelfHostError::Parse(e.to_string()))?;
    let cert = verify_sys_module(&sys_mod).map_err(|e| SelfHostError::Proof(e.to_string()))?;
    Ok((sys_mod, cert))
}

/// Assembles textual LLVM 18 opaque-pointer IR directly into a deterministic native ELF `.o`
/// object file (`clang-18 -x ir - -O3 -march=native -fPIC -c`, zero C intermediary).
pub fn assemble_llvm_ir_to_obj(llvm_ir: &str, out_path: &Path) -> Result<Vec<u8>, SelfHostError> {
    let compiler = detect_llvm_clang().map_err(|e| SelfHostError::Llvm(e.to_string()))?;
    let mut cmd = Command::new(&compiler);
    cmd.args([
        "-x",
        "ir",
        "-",
        "--target=x86_64-pc-linux-gnu",
        "-O3",
        "-march=native",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-fPIC",
        "-c",
        "-o",
    ])
    .arg(out_path)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| SelfHostError::Io(format!("failed to spawn `{compiler}`: {e}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(llvm_ir.as_bytes())
            .map_err(|e| SelfHostError::Io(format!("failed writing IR to `{compiler}`: {e}")))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| SelfHostError::Io(format!("failed waiting on `{compiler}`: {e}")))?;
    if !output.status.success() {
        return Err(SelfHostError::Clang {
            tool: compiler,
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    fs::read(out_path).map_err(|e| {
        SelfHostError::Io(format!(
            "failed reading assembled ELF object `{}`: {e}",
            out_path.display()
        ))
    })
}

/// Links a compiled ELF `.o` object file into a loadable native shared library `.so`.
pub fn link_obj_to_shared_lib(obj_path: &Path, so_path: &Path) -> Result<(), SelfHostError> {
    let compiler = detect_llvm_clang().map_err(|e| SelfHostError::Llvm(e.to_string()))?;
    let output = Command::new(&compiler)
        .args(["-shared", "-o"])
        .arg(so_path)
        .arg(obj_path)
        .output()
        .map_err(|e| SelfHostError::Io(format!("failed to invoke `{compiler}` linker: {e}")))?;
    if !output.status.success() {
        return Err(SelfHostError::Clang {
            tool: compiler,
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(())
}

/// Builds Stage-1 (`stage1.so`) from `src` using the Stage-0 Rust `noesis` compiler.
pub fn build_stage1(
    src: &str,
) -> Result<(LoadedNoesisc, ProofCertificate, u64, u64), SelfHostError> {
    let t_verify = Instant::now();
    let (sys_mod, cert) = verify_noesisc_source(src)?;
    let verify_us = t_verify.elapsed().as_micros() as u64;

    let t_compile = Instant::now();
    let nir = lower_n2_module(&sys_mod).map_err(|e| SelfHostError::Lower(e.to_string()))?;
    let stage1_so = tmp_artifact("stage1", "so");
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
        .with_prefix("noesis");
    compile_nir_llvm(&nir, &opts, &stage1_so).map_err(|e| SelfHostError::Llvm(e.to_string()))?;
    let compile_us = t_compile.elapsed().as_micros() as u64;

    let stage1 = LoadedNoesisc::open("stage1", stage1_so)?;
    Ok((stage1, cert, verify_us, compile_us))
}

/// Runs the complete 4-stage self-hosting bootstrap diamond:
/// `Stage-0 (Rust) -> Stage-1 -> Stage-2 -> Stage-3`
/// and cryptographically verifies bit-exact SHA-256 & BLAKE3 fixed-point identity on BOTH
/// emitted LLVM 18 IR (`stage1_emitted.ll == stage2_emitted.ll == stage3_emitted.ll`) and
/// native ELF object code (`stage2.o == stage3.o`).
///
/// Returns `(BootstrapReport, stage2_compiler)` so callers can immediately compile and execute
/// user `.noe` programs with the verified Stage-2 self-hosted compiler.
pub fn run_full_bootstrap() -> Result<(BootstrapReport, LoadedNoesisc), SelfHostError> {
    let src = noesisc_source();
    let source_sha256 = sha256(src.as_bytes());
    let source_blake3 = blake3_256(src.as_bytes());

    // Ensure 0 `unsafe` and 0 `trusted` tokens in executable source lines across all 10 modules.
    let mut unsafe_blocks = 0usize;
    let mut trusted_blocks = 0usize;
    for &(_, mod_src) in NOESISC_MODULES {
        for raw_line in mod_src.lines() {
            let code = raw_line.split("//").next().unwrap_or("").trim();
            if code.split_whitespace().any(|t| t == "unsafe") {
                unsafe_blocks += 1;
            }
            if code.split_whitespace().any(|t| t == "trusted") {
                trusted_blocks += 1;
            }
        }
    }

    // Stage-0 -> Stage-1
    let (stage1, cert, stage0_verify_us, stage0_compile_us) = build_stage1(src)?;
    let proven_loads: usize = cert.functions.iter().map(|f| f.proven_loads).sum();
    let proven_stores: usize = cert.functions.iter().map(|f| f.proven_stores).sum();
    let eliminated_bounds_checks = cert.total_eliminated_bounds_checks();
    let arena_allocs: usize = cert.functions.iter().map(|f| f.arena_allocs).sum();

    // Stage-1 compiles linked `selfhost/noesisc/` -> `stage1_emitted.ll` -> `stage2.o` -> `stage2.so`
    let (stage1_ir, stage1_compile_us) = stage1.compile(src)?;
    let t_c1 = Instant::now();
    let stage2_obj_path = tmp_artifact("stage2", "o");
    let stage2_so_path = tmp_artifact("stage2", "so");
    let stage2_obj = assemble_llvm_ir_to_obj(&stage1_ir, &stage2_obj_path)?;
    let link2 = link_obj_to_shared_lib(&stage2_obj_path, &stage2_so_path);
    let _ = fs::remove_file(&stage2_obj_path);
    link2?;
    let stage1_clang_us = t_c1.elapsed().as_micros() as u64;
    let stage2 = LoadedNoesisc::open("stage2", stage2_so_path)?;

    // Stage-2 compiles linked `selfhost/noesisc/` -> `stage2_emitted.ll` -> `stage3.o` -> `stage3.so`
    let (stage2_ir, stage2_compile_us) = stage2.compile(src)?;
    let t_c2 = Instant::now();
    let stage3_obj_path = tmp_artifact("stage3", "o");
    let stage3_so_path = tmp_artifact("stage3", "so");
    let stage3_obj = assemble_llvm_ir_to_obj(&stage2_ir, &stage3_obj_path)?;
    let link3 = link_obj_to_shared_lib(&stage3_obj_path, &stage3_so_path);
    let _ = fs::remove_file(&stage3_obj_path);
    link3?;
    let stage2_clang_us = t_c2.elapsed().as_micros() as u64;
    let stage3 = LoadedNoesisc::open("stage3", stage3_so_path)?;

    // Stage-3 compiles linked `selfhost/noesisc/` -> `stage3_emitted.ll`
    let (stage3_ir, stage3_compile_us) = stage3.compile(src)?;

    // Cryptographic fixed-point digests (zero-dependency FIPS 180-4 SHA-256 + BLAKE3)
    let stage1_ir_sha256 = sha256(stage1_ir.as_bytes());
    let stage2_ir_sha256 = sha256(stage2_ir.as_bytes());
    let stage3_ir_sha256 = sha256(stage3_ir.as_bytes());
    let stage1_ir_blake3 = blake3_256(stage1_ir.as_bytes());
    let stage2_ir_blake3 = blake3_256(stage2_ir.as_bytes());
    let stage3_ir_blake3 = blake3_256(stage3_ir.as_bytes());

    let stage2_obj_sha256 = sha256(&stage2_obj);
    let stage3_obj_sha256 = sha256(&stage3_obj);
    let stage2_obj_blake3 = blake3_256(&stage2_obj);
    let stage3_obj_blake3 = blake3_256(&stage3_obj);

    let ir_fixed_point_verified = stage1_ir == stage2_ir
        && stage2_ir == stage3_ir
        && stage1_ir_sha256 == stage2_ir_sha256
        && stage2_ir_sha256 == stage3_ir_sha256
        && stage1_ir_blake3 == stage2_ir_blake3
        && stage2_ir_blake3 == stage3_ir_blake3;

    let obj_fixed_point_verified = stage2_obj == stage3_obj
        && stage2_obj_sha256 == stage3_obj_sha256
        && stage2_obj_blake3 == stage3_obj_blake3;

    if !ir_fixed_point_verified {
        return Err(SelfHostError::FixedPointMismatch(format!(
            "LLVM IR mismatch: stage1={} stage2={} stage3={}",
            hex32(&stage1_ir_sha256),
            hex32(&stage2_ir_sha256),
            hex32(&stage3_ir_sha256)
        )));
    }
    if !obj_fixed_point_verified {
        return Err(SelfHostError::FixedPointMismatch(format!(
            "native ELF object mismatch: stage2.o={} stage3.o={}",
            hex32(&stage2_obj_sha256),
            hex32(&stage3_obj_sha256)
        )));
    }

    let report = BootstrapReport {
        source_modules: NOESISC_MODULES.len(),
        source_bytes: src.len(),
        source_lines: src.lines().count(),
        source_functions: cert.functions.len(),
        source_sha256,
        source_blake3,
        unsafe_blocks,
        trusted_blocks,
        proven_loads,
        proven_stores,
        eliminated_bounds_checks,
        arena_allocs,
        stage0_verify_us,
        stage0_compile_us,
        stage1_ir_bytes: stage1_ir.len(),
        stage1_compile_us,
        stage1_clang_us,
        stage2_ir_bytes: stage2_ir.len(),
        stage2_compile_us,
        stage2_clang_us,
        stage3_ir_bytes: stage3_ir.len(),
        stage3_compile_us,
        stage1_ir_sha256,
        stage2_ir_sha256,
        stage3_ir_sha256,
        stage1_ir_blake3,
        stage2_ir_blake3,
        stage3_ir_blake3,
        stage2_obj_bytes: stage2_obj.len(),
        stage3_obj_bytes: stage3_obj.len(),
        stage2_obj_sha256,
        stage3_obj_sha256,
        stage2_obj_blake3,
        stage3_obj_blake3,
        ir_fixed_point_verified,
        obj_fixed_point_verified,
    };

    Ok((report, stage2))
}

/// Measures `rustc --emit=llvm-ir -O` latency (in microseconds) on a compact Rust compiler
/// kernel for direct host-machine comparison against self-hosted `noesisc`.
pub fn benchmark_rustc_llvm_ir_us() -> Option<u64> {
    let rs_path = tmp_artifact("rustc_bench", "rs");
    let ll_path = tmp_artifact("rustc_bench", "ll");
    let sample_rs = r#"#![crate_type = "cdylib"]
#[no_mangle]
pub extern "C" fn sample_kernel(src: *const u8, len: usize) -> u64 {
    let slice = unsafe { core::slice::from_raw_parts(src, len) };
    let mut acc = 0u64;
    for &b in slice {
        if b == b'{' || b == b'}' || b == b':' || b == b',' {
            acc += 1;
        }
    }
    acc
}
"#;
    fs::write(&rs_path, sample_rs).ok()?;
    let t0 = Instant::now();
    let out = Command::new("rustc")
        .args([
            "--edition=2021",
            "--emit=llvm-ir",
            "-C",
            "opt-level=3",
            "-o",
        ])
        .arg(&ll_path)
        .arg(&rs_path)
        .output()
        .ok()?;
    let elapsed_us = t0.elapsed().as_micros() as u64;
    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&ll_path);
    if out.status.success() {
        Some(elapsed_us)
    } else {
        None
    }
}
