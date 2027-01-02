//! Pure-`!N2` Zero-LLVM Native x86_64 + AVX-512 ELF64 `.so` Self-Hosting Compiler.
//!
//! Embeds and bootstraps the 8-module pure-`!N2` native compiler (`selfhost/native_x64/`)
//! with **ZERO calls to `clang`, `llvm`, `gcc`, or `ld`**:
//! - **Stage-0 (Pure-Rust W^X JIT)**: Formally proves memory & bounds safety via
//!   [`verify_noesisc_source`], lowers to NIR via [`lower_n2_module`], and JIT-compiles
//!   into W^X memory via [`JitModule::compile`].
//! - **Stage-1 (Running inside Stage-0 JIT)**: Invokes `noesisc_native_compile` on its
//!   own 8-module linked `!N2` source to emit `stage2.so` directly as ELF64 machine code.
//! - **Stage-2 (`dlopen(stage2.so)`)**: Native ELF64 `.so` emitted by Stage-1 compiles the
//!   8-module source again into `stage3.so`.
//! - **Stage-3 (`dlopen(stage3.so)`)**: Native ELF64 `.so` emitted by Stage-2 compiles the
//!   8-module source a third time into `stage4.so`.
//! - **Cryptographic Fixed-Point Proof**: Verifies 100% bit-exact FIPS 180-4 SHA-256 and
//!   BLAKE3 identity across `stage2.so == stage3.so == stage4.so`.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::incremental::normalize_source_for_early_cutoff;
use crate::jit::JitModule;
use crate::lockpkg::{cache_disabled_by_env, default_cache_dir};
use crate::native_multi::{NativeOutputKind, NativeTarget};
use crate::nir::{blake3_256, lower_n2_module};
use crate::sec_std::crypto::sha256;
use crate::selfhost::{hex32, verify_noesisc_source, SelfHostError};
use crate::sys::frontend::modules::{resolve_modules, FsModuleLoader, MemoryModuleLoader};

/// Embedded pure-`!N2` source modules of the 8-module zero-LLVM native x86_64 compiler
/// (`selfhost/native_x64/*.noe`), ordered from lowest layer to root entrypoint (`main`).
pub const NOESISC_NATIVE_MODULES: &[(&str, &str)] = &[
    ("buf", include_str!("../../selfhost/native_x64/buf.noe")),
    (
        "x64_enc",
        include_str!("../../selfhost/native_x64/x64_enc.noe"),
    ),
    ("elf64", include_str!("../../selfhost/native_x64/elf64.noe")),
    ("lexer", include_str!("../../selfhost/native_x64/lexer.noe")),
    (
        "opt_regalloc",
        include_str!("../../selfhost/native_x64/opt_regalloc.noe"),
    ),
    (
        "simd_emit",
        include_str!("../../selfhost/native_x64/simd_emit.noe"),
    ),
    (
        "codegen",
        include_str!("../../selfhost/native_x64/codegen.noe"),
    ),
    ("main", include_str!("../../selfhost/native_x64/main.noe")),
];

/// Default output buffer capacity (2 MiB) for directly emitted ELF64 `.so` bytes.
pub const NATIVE_DEFAULT_OUTPUT_CAPACITY: usize = 2 * 1024 * 1024;

/// Default linear scratch arena capacity (4 MiB) for the zero-LLVM native compiler.
pub const NATIVE_DEFAULT_ARENA_CAPACITY: usize = 4 * 1024 * 1024;

const RTLD_NOW: c_int = 2;
static NATIVE_ARTIFACT_SEQ: AtomicU64 = AtomicU64::new(0);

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

/// C-ABI function signature of `noesis_noesisc_native_compile` exported by
/// `selfhost/native_x64/main.noe`.
type NativeCompileFn = unsafe extern "C" fn(
    src_ptr: *const u8,
    src_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
    arena_ptr: *mut u8,
    arena_len: usize,
) -> i64;

/// Additional entry with a fourth N2 slice, after the same three original arguments.
type NativeCompileWithPrefixFn = unsafe extern "C" fn(
    src_ptr: *const u8,
    src_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
    arena_ptr: *mut u8,
    arena_len: usize,
    prefix_ptr: *const u8,
    prefix_len: usize,
) -> i64;

fn tmp_native_artifact(tag: &str, ext: &str) -> PathBuf {
    let seq = NATIVE_ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("noesis_native_selfhost_{tag}_{pid}_{seq}.{ext}"))
}

/// Links the 8 embedded pure-`!N2` modules in [`NOESISC_NATIVE_MODULES`] via Noesis's
/// native multi-file module resolver ([`resolve_modules`]) into a single canonical `!N2`
/// translation unit with unmangled root entrypoint `noesisc_native_compile`.
///
/// Memoized via [`OnceLock`] so the standalone binary bootstraps anywhere with zero
/// external files on disk.
pub fn noesisc_native_source() -> &'static str {
    static LINKED: OnceLock<String> = OnceLock::new();
    LINKED.get_or_init(|| {
        let mut loader = MemoryModuleLoader::new();
        let mut main_src = None;
        for &(mod_name, src) in NOESISC_NATIVE_MODULES {
            if mod_name == "main" {
                main_src = Some(src);
            } else {
                loader.insert(mod_name, src);
            }
        }
        let entry = main_src.expect("NOESISC_NATIVE_MODULES must contain root `main` module");
        resolve_modules("main", entry, &loader)
            .expect("embedded selfhost/native_x64 modules must resolve cleanly")
    })
}

/// Loads `main.noe` and all transitive `use` dependencies directly from `dir` on disk using
/// [`FsModuleLoader`] + [`resolve_modules`], returning the linked canonical `!N2` source.
pub fn load_noesisc_native_from_fs(dir: &Path) -> Result<String, SelfHostError> {
    let main_path = dir.join("main.noe");
    let main_src = fs::read_to_string(&main_path).map_err(|e| {
        SelfHostError::Io(format!(
            "failed to read native selfhost root module `{}`: {e}",
            main_path.display()
        ))
    })?;
    let loader = FsModuleLoader::new(dir);
    resolve_modules("main", &main_src, &loader).map_err(|e| SelfHostError::Parse(e.to_string()))
}

/// A dynamically loaded native ELF64 `.so` library produced directly by the zero-LLVM
/// pure-`!N2` native compiler (zero `clang`, zero `llvm`, zero `ld`).
pub struct LoadedNativeUserLib {
    handle: *mut c_void,
    so_path: PathBuf,
    elf_so_bytes: Vec<u8>,
    compile_us: u64,
}

impl LoadedNativeUserLib {
    /// Resolves an exported C-ABI function pointer symbol (e.g. `"noesis_q8_batch_rerank"`).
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

    /// Raw emitted ELF64 `.so` bytes produced by the zero-LLVM native compiler.
    pub fn elf_so_bytes(&self) -> &[u8] {
        &self.elf_so_bytes
    }

    /// End-to-end pure-`!N2` native compilation time in microseconds.
    pub fn compile_us(&self) -> u64 {
        self.compile_us
    }

    /// Temporary filesystem path of the loaded `.so` (cleaned up on [`Drop`]).
    pub fn so_path(&self) -> &Path {
        &self.so_path
    }
}

impl Drop for LoadedNativeUserLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.so_path);
    }
}

/// A live native stage (`stage2.so` / `stage3.so`) of the zero-LLVM pure-`!N2` x86_64
/// compiler loaded directly via `dlopen`.
pub struct LoadedNativeCompiler {
    stage: &'static str,
    handle: *mut c_void,
    so_path: PathBuf,
    compile_fn: NativeCompileFn,
    compile_with_prefix_fn: Option<NativeCompileWithPrefixFn>,
    remove_on_drop: bool,
}

// SAFETY: `LoadedNativeCompiler` holds an immutable `dlopen` handle and a pure reentrant
// C-ABI entrypoint (`noesis_noesisc_native_compile`) that operates exclusively on
// caller-supplied source, output, and linear arena buffers with zero global mutable state.
unsafe impl Send for LoadedNativeCompiler {}
unsafe impl Sync for LoadedNativeCompiler {}

impl LoadedNativeCompiler {
    /// Loads an existing ELF64 `.so` at `so_path` via `dlopen`.
    /// When `remove_on_drop` is `false`, the `.so` file is preserved on disk (used for the
    /// persistent Stage-2 native compiler cache).
    fn open_path(
        stage: &'static str,
        so_path: PathBuf,
        remove_on_drop: bool,
    ) -> Result<Self, SelfHostError> {
        let c_path = CString::new(
            so_path
                .to_str()
                .ok_or_else(|| SelfHostError::DlOpen("non-UTF-8 library path".to_string()))?,
        )
        .map_err(|e| {
            if remove_on_drop {
                let _ = fs::remove_file(&so_path);
            }
            SelfHostError::DlOpen(e.to_string())
        })?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            if remove_on_drop {
                let _ = fs::remove_file(&so_path);
            }
            return Err(SelfHostError::DlOpen(format!(
                "dlopen failed for `{stage}` (`{}`)",
                so_path.display()
            )));
        }
        let sym_name = CString::new("noesis_noesisc_native_compile").unwrap();
        let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            unsafe {
                dlclose(handle);
            }
            if remove_on_drop {
                let _ = fs::remove_file(&so_path);
            }
            return Err(SelfHostError::MissingSymbol(
                "noesis_noesisc_native_compile".to_string(),
            ));
        }
        let compile_fn: NativeCompileFn = unsafe { std::mem::transmute(sym) };
        // An older, explicitly loaded compiler still supports its original entrypoint.
        let prefix_sym = unsafe {
            dlsym(
                handle,
                c"noesis_noesisc_native_compile_with_prefix".as_ptr(),
            )
        };
        let compile_with_prefix_fn = if prefix_sym.is_null() {
            None
        } else {
            Some(unsafe {
                std::mem::transmute::<*mut c_void, NativeCompileWithPrefixFn>(prefix_sym)
            })
        };
        Ok(Self {
            stage,
            handle,
            so_path,
            compile_fn,
            compile_with_prefix_fn,
            remove_on_drop,
        })
    }

    /// Writes `elf_so_bytes` to a unique temporary `.so` path and loads the native compiler
    /// entrypoint `noesis_noesisc_native_compile` via `dlopen`.
    pub fn open_bytes(stage: &'static str, elf_so_bytes: &[u8]) -> Result<Self, SelfHostError> {
        if elf_so_bytes.len() < 4 || &elf_so_bytes[..4] != b"\x7fELF" {
            return Err(SelfHostError::DlOpen(format!(
                "invalid ELF64 header for `{stage}` ({} bytes)",
                elf_so_bytes.len()
            )));
        }
        let so_path = tmp_native_artifact(stage, "so");
        fs::write(&so_path, elf_so_bytes).map_err(|e| {
            SelfHostError::Io(format!(
                "failed writing `{stage}` ELF64 .so to `{}`: {e}",
                so_path.display()
            ))
        })?;
        Self::open_path(stage, so_path, true)
    }

    /// Stage label (`"stage2"` or `"stage3"`).
    pub fn stage(&self) -> &'static str {
        self.stage
    }

    /// Invokes native `noesis_noesisc_native_compile` directly on raw UTF-8 bytes with
    /// caller-specified output and linear scratch arena capacities.
    pub fn compile_raw(&self, src: &[u8], out_cap: usize, arena_cap: usize) -> (i64, Vec<u8>, u64) {
        Self::run_compile(out_cap, arena_cap, |out, arena| unsafe {
            (self.compile_fn)(
                src.as_ptr(),
                src.len(),
                out.as_mut_ptr(),
                out.len(),
                arena.as_mut_ptr(),
                arena.len(),
            )
        })
    }

    fn run_compile(
        out_cap: usize,
        arena_cap: usize,
        compile: impl FnOnce(&mut [u8], &mut [u8]) -> i64,
    ) -> (i64, Vec<u8>, u64) {
        let mut out_buf = vec![0u8; out_cap];
        let mut arena_buf = vec![0u8; arena_cap];
        let t0 = Instant::now();
        let rc = compile(&mut out_buf, &mut arena_buf);
        let elapsed_us = t0.elapsed().as_micros() as u64;
        if rc < 0 {
            out_buf.clear();
        } else if rc as u64 > out_cap as u64 {
            // Never accept a claimed ELF size beyond the supplied storage.
            return (-4, Vec::new(), elapsed_us);
        } else {
            out_buf.truncate(rc as usize);
        }
        (rc, out_buf, elapsed_us)
    }

    /// Compiles `!N2` source text directly to a loadable x86_64 ELF64 `.so` byte vector
    /// via `noesis_noesisc_native_compile`, returning `(elf_so_bytes, elapsed_us)`.
    pub fn compile_to_elf_so(&self, src: &str) -> Result<(Vec<u8>, u64), SelfHostError> {
        self.compile_to_elf_so_with_prefix(src, "noesis")
    }

    /// Like [`Self::compile_to_elf_so`], but exports `prefix_name` (or bare `name`
    /// for an empty prefix). An old compiler lacking the extra entry can only emit
    /// the default; it never silently emits a default artifact for another prefix.
    pub fn compile_to_elf_so_with_prefix(
        &self,
        src: &str,
        prefix: &str,
    ) -> Result<(Vec<u8>, u64), SelfHostError> {
        let (rc, bytes, elapsed_us) = if prefix == "noesis" {
            self.compile_raw(
                src.as_bytes(),
                NATIVE_DEFAULT_OUTPUT_CAPACITY,
                NATIVE_DEFAULT_ARENA_CAPACITY,
            )
        } else {
            let compile = self.compile_with_prefix_fn.ok_or_else(|| {
                SelfHostError::MissingSymbol("noesis_noesisc_native_compile_with_prefix".to_owned())
            })?;
            Self::run_compile(
                NATIVE_DEFAULT_OUTPUT_CAPACITY,
                NATIVE_DEFAULT_ARENA_CAPACITY,
                |out, arena| unsafe {
                    compile(
                        src.as_ptr(),
                        src.len(),
                        out.as_mut_ptr(),
                        out.len(),
                        arena.as_mut_ptr(),
                        arena.len(),
                        prefix.as_ptr(),
                        prefix.len(),
                    )
                },
            )
        };
        if rc < 0 {
            return Err(SelfHostError::CompilerError(rc));
        }
        if bytes.len() < 4 || &bytes[..4] != b"\x7fELF" {
            return Err(SelfHostError::DlOpen(format!(
                "zero-LLVM native compiler produced non-ELF output ({} bytes)",
                bytes.len()
            )));
        }
        Ok((bytes, elapsed_us))
    }

    /// Compiles `!N2` source text directly into an ELF64 `.so`, writes it to a unique
    /// temporary path, and loads it via `dlopen` (cleaning up automatically on [`Drop`]).
    pub fn compile_and_load(&self, src: &str) -> Result<LoadedNativeUserLib, SelfHostError> {
        let (elf_so_bytes, compile_us) = self.compile_to_elf_so(src)?;
        let so_path = tmp_native_artifact("user", "so");
        fs::write(&so_path, &elf_so_bytes).map_err(|e| {
            SelfHostError::Io(format!(
                "failed writing compiled user ELF64 .so to `{}`: {e}",
                so_path.display()
            ))
        })?;
        let c_path = CString::new(
            so_path
                .to_str()
                .ok_or_else(|| SelfHostError::DlOpen("non-UTF-8 .so path".to_string()))?,
        )
        .map_err(|e| {
            let _ = fs::remove_file(&so_path);
            SelfHostError::DlOpen(e.to_string())
        })?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let _ = fs::remove_file(&so_path);
            return Err(SelfHostError::DlOpen(format!(
                "dlopen failed on zero-LLVM compiled user module `{}`",
                so_path.display()
            )));
        }
        Ok(LoadedNativeUserLib {
            handle,
            so_path,
            elf_so_bytes,
            compile_us,
        })
    }
}

impl Drop for LoadedNativeCompiler {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        if self.remove_on_drop {
            let _ = fs::remove_file(&self.so_path);
        }
    }
}

/// Complete cryptographic fixed-point & performance report from a 4-stage zero-LLVM
/// native self-hosting bootstrap (`Stage-0 JIT -> Stage-1 -> Stage-2.so -> Stage-3.so -> Stage-4.so`).
#[derive(Debug, Clone)]
pub struct ZeroLlvmBootstrapReport {
    pub source_modules: usize,
    pub source_bytes: usize,
    pub source_lines: usize,
    pub source_functions: usize,
    pub source_sha256: [u8; 32],
    pub source_blake3: [u8; 32],
    pub unsafe_blocks: usize,
    pub trusted_blocks: usize,
    pub eliminated_bounds_checks: usize,
    pub stage0_verify_us: u64,
    pub stage0_jit_us: u64,
    pub stage1_compile_us: u64,
    pub stage2_compile_us: u64,
    pub stage3_compile_us: u64,
    pub stage2_so_bytes: usize,
    pub stage3_so_bytes: usize,
    pub stage4_so_bytes: usize,
    pub stage2_so_sha256: [u8; 32],
    pub stage3_so_sha256: [u8; 32],
    pub stage4_so_sha256: [u8; 32],
    pub stage2_so_blake3: [u8; 32],
    pub stage3_so_blake3: [u8; 32],
    pub stage4_so_blake3: [u8; 32],
    pub fixed_point_verified: bool,
}

struct Stage2BootstrapOutput {
    stage2: LoadedNativeCompiler,
    stage2_so: Vec<u8>,
    source_functions: usize,
    eliminated_bounds_checks: usize,
    stage0_verify_us: u64,
    stage0_jit_us: u64,
    stage1_compile_us: u64,
}

/// Bootstraps Stage-2 (`stage2.so`) using Stage-0 pure-Rust W^X JIT -> Stage-1 with
/// zero calls to `clang`, `llvm`, `gcc`, or `ld`.
fn bootstrap_stage2_via_jit(src: &str) -> Result<Stage2BootstrapOutput, SelfHostError> {
    let t_verify = Instant::now();
    let (sys_mod, cert) = verify_noesisc_source(src)?;
    let stage0_verify_us = t_verify.elapsed().as_micros() as u64;

    let t_jit = Instant::now();
    let nir = lower_n2_module(&sys_mod).map_err(|e| SelfHostError::Lower(e.to_string()))?;
    let jit = JitModule::compile(&nir)
        .map_err(|e| SelfHostError::Lower(format!("Stage-0 JIT compilation failed: {e}")))?;
    let stage0_jit_us = t_jit.elapsed().as_micros() as u64;

    let mut out_buf = vec![0u8; NATIVE_DEFAULT_OUTPUT_CAPACITY];
    let mut arena_buf = vec![0u8; NATIVE_DEFAULT_ARENA_CAPACITY];
    let t_s1 = Instant::now();
    let rc = jit
        .call_compiler_entry(
            "noesisc_native_compile",
            src.as_bytes(),
            &mut out_buf,
            &mut arena_buf,
        )
        .map_err(|e| SelfHostError::Lower(format!("Stage-1 JIT execution failed: {e}")))?;
    let stage1_compile_us = t_s1.elapsed().as_micros() as u64;
    if rc < 0 {
        return Err(SelfHostError::CompilerError(rc));
    }
    out_buf.truncate(rc as usize);

    let stage2 = LoadedNativeCompiler::open_bytes("stage2", &out_buf)?;
    let source_functions = cert.functions.len();
    let eliminated_bounds_checks = cert.total_eliminated_bounds_checks();
    Ok(Stage2BootstrapOutput {
        stage2,
        stage2_so: out_buf,
        source_functions,
        eliminated_bounds_checks,
        stage0_verify_us,
        stage0_jit_us,
        stage1_compile_us,
    })
}

/// Runs the complete 4-stage zero-LLVM native self-hosting bootstrap:
/// `Stage-0 (Pure-Rust W^X JIT) -> Stage-1 -> Stage-2.so -> Stage-3.so -> Stage-4.so`
/// with **ZERO calls to `clang`, `llvm`, `gcc`, or `ld` anywhere**.
///
/// Cryptographically verifies 100% bit-exact SHA-256 and BLAKE3 fixed-point identity across
/// `stage2.so == stage3.so == stage4.so` and returns `(report, stage2_compiler)`.
pub fn run_zero_llvm_bootstrap(
) -> Result<(ZeroLlvmBootstrapReport, LoadedNativeCompiler), SelfHostError> {
    let src = noesisc_native_source();
    let source_sha256 = sha256(src.as_bytes());
    let source_blake3 = blake3_256(src.as_bytes());

    let mut unsafe_blocks = 0usize;
    let mut trusted_blocks = 0usize;
    for &(_, mod_src) in NOESISC_NATIVE_MODULES {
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

    // Stage-0 (verify + W^X JIT) -> Stage-1 compiles self -> `stage2.so`
    let Stage2BootstrapOutput {
        stage2,
        stage2_so,
        source_functions,
        eliminated_bounds_checks,
        stage0_verify_us,
        stage0_jit_us,
        stage1_compile_us,
    } = bootstrap_stage2_via_jit(src)?;

    // Stage-2 (`dlopen(stage2.so)`) compiles self -> `stage3.so`
    let (stage3_so, stage2_compile_us) = stage2.compile_to_elf_so(src)?;

    // Stage-3 (`dlopen(stage3.so)`) compiles self -> `stage4.so`
    let stage3 = LoadedNativeCompiler::open_bytes("stage3", &stage3_so)?;
    let (stage4_so, stage3_compile_us) = stage3.compile_to_elf_so(src)?;

    let stage2_so_sha256 = sha256(&stage2_so);
    let stage3_so_sha256 = sha256(&stage3_so);
    let stage4_so_sha256 = sha256(&stage4_so);
    let stage2_so_blake3 = blake3_256(&stage2_so);
    let stage3_so_blake3 = blake3_256(&stage3_so);
    let stage4_so_blake3 = blake3_256(&stage4_so);

    let fixed_point_verified = stage2_so == stage3_so
        && stage3_so == stage4_so
        && stage2_so_sha256 == stage3_so_sha256
        && stage3_so_sha256 == stage4_so_sha256
        && stage2_so_blake3 == stage3_so_blake3
        && stage3_so_blake3 == stage4_so_blake3;

    if !fixed_point_verified {
        return Err(SelfHostError::FixedPointMismatch(format!(
            "zero-LLVM native ELF64 .so mismatch: stage2={} stage3={} stage4={}",
            hex32(&stage2_so_sha256),
            hex32(&stage3_so_sha256),
            hex32(&stage4_so_sha256)
        )));
    }

    let report = ZeroLlvmBootstrapReport {
        source_modules: NOESISC_NATIVE_MODULES.len(),
        source_bytes: src.len(),
        source_lines: src.lines().count(),
        source_functions,
        source_sha256,
        source_blake3,
        unsafe_blocks,
        trusted_blocks,
        eliminated_bounds_checks,
        stage0_verify_us,
        stage0_jit_us,
        stage1_compile_us,
        stage2_compile_us,
        stage3_compile_us,
        stage2_so_bytes: stage2_so.len(),
        stage3_so_bytes: stage3_so.len(),
        stage4_so_bytes: stage4_so.len(),
        stage2_so_sha256,
        stage3_so_sha256,
        stage4_so_sha256,
        stage2_so_blake3,
        stage3_so_blake3,
        stage4_so_blake3,
        fixed_point_verified,
    };

    Ok((report, stage2))
}

/// Telemetry and output summary returned by [`compile_n2_zero_llvm_so_with_cache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeCompileReport {
    /// Byte length of the emitted ELF64 `.so`.
    pub so_bytes: usize,
    /// Compilation (or cache materialization) latency in microseconds.
    pub compile_us: u64,
    /// `true` when the Stage-2 pure-`!N2` native compiler was loaded from persistent disk cache
    /// (or reused from the process-wide static cache), skipping Stage-0 verify + JIT bootstrap.
    pub stage2_cache_hit: bool,
    /// `true` when the verified output `.so` was served directly from the content-addressed
    /// native artifact cache (BLAKE3 early-cutoff on comment/whitespace edits).
    pub artifact_cache_hit: bool,
}

fn host_avx512f_detected() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

pub(crate) fn stage2_cache_key() -> String {
    let mut total = 128usize;
    for &(name, src) in NOESISC_NATIVE_MODULES {
        total += name.len() + src.len() + 2;
    }
    let mut buf = Vec::with_capacity(total);
    buf.extend_from_slice(b"noesis-native-stage2-v3\0");
    buf.extend_from_slice(env!("CARGO_PKG_VERSION").as_bytes());
    buf.push(0);
    buf.extend_from_slice(std::env::consts::ARCH.as_bytes());
    buf.push(0);
    buf.extend_from_slice(std::env::consts::OS.as_bytes());
    buf.push(0);
    buf.extend_from_slice(if host_avx512f_detected() {
        b"avx512f=1\0"
    } else {
        b"avx512f=0\0"
    });
    for &(name, src) in NOESISC_NATIVE_MODULES {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(src.as_bytes());
        buf.push(0);
    }
    hex32(&blake3_256(&buf))
}

pub(crate) fn native_artifact_cache_key(
    compiler_key: &str,
    target: NativeTarget,
    kind: NativeOutputKind,
    embed_name: &str,
    effective_prefix: &str,
    canonical_src: &str,
) -> String {
    let kind_label = match kind {
        NativeOutputKind::SharedLib => "cdylib",
        NativeOutputKind::Executable => "bin",
    };
    let mut buf = Vec::with_capacity(192 + embed_name.len() + canonical_src.len());
    // Old entries all contain the default spelling. Keep them usable for default
    // builds (and all unaffected targets), never for an explicitly different prefix.
    // Stage-2's source-derived compiler_key independently invalidates changed compilers.
    if effective_prefix == "noesis" {
        buf.extend_from_slice(b"noesis-native-artifact-v2\0");
    } else {
        buf.extend_from_slice(b"noesis-native-artifact-prefixed-v1\0");
        buf.extend_from_slice(&(effective_prefix.len() as u64).to_le_bytes());
        buf.extend_from_slice(effective_prefix.as_bytes());
    }
    buf.extend_from_slice(env!("CARGO_PKG_VERSION").as_bytes());
    buf.push(0);
    buf.extend_from_slice(std::env::consts::ARCH.as_bytes());
    buf.push(0);
    buf.extend_from_slice(std::env::consts::OS.as_bytes());
    buf.push(0);
    buf.extend_from_slice(target.name().as_bytes());
    buf.push(0);
    buf.extend_from_slice(kind_label.as_bytes());
    buf.push(0);
    buf.extend_from_slice(embed_name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(compiler_key.as_bytes());
    buf.push(0);
    buf.extend_from_slice(canonical_src.as_bytes());
    hex32(&blake3_256(&buf))
}

fn read_cached_elf_verified(dir: &Path, stem: &str) -> Option<(PathBuf, Vec<u8>)> {
    let so_path = dir.join(format!("{stem}.so"));
    let b3_path = dir.join(format!("{stem}.b3"));
    let expected_b3 = fs::read_to_string(&b3_path).ok()?;
    let so_bytes = fs::read(&so_path).ok()?;
    if so_bytes.len() < 4 || &so_bytes[..4] != b"\x7fELF" {
        return None;
    }
    let actual_b3 = hex32(&blake3_256(&so_bytes));
    if actual_b3 != expected_b3.trim() {
        return None;
    }
    Some((so_path, so_bytes))
}

fn write_cached_elf_atomic(dir: &Path, stem: &str, elf_bytes: &[u8]) -> Option<PathBuf> {
    fs::create_dir_all(dir).ok()?;
    let so_path = dir.join(format!("{stem}.so"));
    let b3_path = dir.join(format!("{stem}.b3"));
    let digest = hex32(&blake3_256(elf_bytes));

    // Skip writing if an already-valid, digest-matching `.so`/`.b3` pair exists on disk
    // (avoids redundant churn or clobbering under concurrent builds).
    if let Ok(existing_b3) = fs::read_to_string(&b3_path) {
        if existing_b3.trim() == digest {
            if let Ok(existing_so) = fs::read(&so_path) {
                if existing_so.len() >= 4
                    && &existing_so[..4] == b"\x7fELF"
                    && hex32(&blake3_256(&existing_so)) == digest
                {
                    return Some(so_path);
                }
            }
        }
    }

    let seq = NATIVE_ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_so = dir.join(format!("{stem}.so.tmp.{pid}.{seq}"));
    let tmp_b3 = dir.join(format!("{stem}.b3.tmp.{pid}.{seq}"));

    // Stage both temp files before renaming either so partial writes never leave mismatched pairs.
    if fs::write(&tmp_so, elf_bytes).is_err() {
        let _ = fs::remove_file(&tmp_so);
        return None;
    }
    if fs::write(&tmp_b3, digest.as_bytes()).is_err() {
        let _ = fs::remove_file(&tmp_so);
        let _ = fs::remove_file(&tmp_b3);
        return None;
    }
    if fs::rename(&tmp_so, &so_path).is_err() {
        let _ = fs::remove_file(&tmp_so);
        let _ = fs::remove_file(&tmp_b3);
        return None;
    }
    if fs::rename(&tmp_b3, &b3_path).is_err() {
        let _ = fs::remove_file(&tmp_b3);
        return None;
    }
    Some(so_path)
}

fn load_or_bootstrap_stage2(
    cache_root: Option<&Path>,
) -> Result<(LoadedNativeCompiler, bool), SelfHostError> {
    let key = stage2_cache_key();
    let stem = format!("stage2_{key}");

    if let Some(root) = cache_root {
        let stage2_dir = root.join("native_stage2");
        if let Some((so_path, _)) = read_cached_elf_verified(&stage2_dir, &stem) {
            if let Ok(compiler) = LoadedNativeCompiler::open_path("stage2", so_path, false) {
                return Ok((compiler, true));
            }
        }
        let compiler_src = noesisc_native_source();
        let out = bootstrap_stage2_via_jit(compiler_src)?;
        let _ = write_cached_elf_atomic(&stage2_dir, &stem, &out.stage2_so);
        Ok((out.stage2, false))
    } else {
        let compiler_src = noesisc_native_source();
        let out = bootstrap_stage2_via_jit(compiler_src)?;
        Ok((out.stage2, false))
    }
}

fn shared_stage2_compiler_default() -> Result<(&'static LoadedNativeCompiler, bool), SelfHostError>
{
    static STAGE2: OnceLock<Result<LoadedNativeCompiler, SelfHostError>> = OnceLock::new();
    let mut initialized_here = false;
    let mut first_init_disk_hit = false;
    let res = STAGE2.get_or_init(|| {
        initialized_here = true;
        let root = default_cache_dir();
        match load_or_bootstrap_stage2(Some(&root)) {
            Ok((compiler, hit)) => {
                first_init_disk_hit = hit;
                Ok(compiler)
            }
            Err(e) => Err(e),
        }
    });
    match res {
        Ok(compiler) => {
            let hit = if initialized_here {
                first_init_disk_hit
            } else {
                true
            };
            Ok((compiler, hit))
        }
        Err(e) => Err(e.clone()),
    }
}

fn write_output_so(out_path: &Path, so_bytes: &[u8]) -> Result<(), SelfHostError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                SelfHostError::Io(format!(
                    "failed to create output directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
    }
    fs::write(out_path, so_bytes).map_err(|e| {
        SelfHostError::Io(format!(
            "failed to write zero-LLVM ELF64 .so to `{}`: {e}",
            out_path.display()
        ))
    })
}

/// Formally verifies `!N2` source `src` via [`verify_noesisc_source`], compiles it directly
/// into a native x86_64 ELF64 `.so` using the pure-`!N2` Stage-2 compiler (**ZERO `clang`,
/// ZERO `llvm`, ZERO `gcc`, ZERO `ld`**), writes the emitted `.so` to `out_path`, and returns
/// a [`NativeCompileReport`].
///
/// When `use_cache` is `true`, both the bootstrapped Stage-2 native compiler (`stage2.so`)
/// and verified compiled `.so` artifacts are persisted under `cache_dir` (defaulting to
/// [`default_cache_dir`]) with BLAKE3-256 integrity verification and early-cutoff normalization.
pub fn compile_n2_zero_llvm_so_with_cache(
    src: &str,
    out_path: &Path,
    cache_dir: Option<&Path>,
    use_cache: bool,
) -> Result<NativeCompileReport, SelfHostError> {
    compile_n2_zero_llvm_so_with_cache_and_prefix(src, out_path, cache_dir, use_cache, "noesis")
}

pub(crate) fn compile_n2_zero_llvm_so_with_cache_and_prefix(
    src: &str,
    out_path: &Path,
    cache_dir: Option<&Path>,
    use_cache: bool,
    prefix: &str,
) -> Result<NativeCompileReport, SelfHostError> {
    if use_cache {
        let resolved_root = cache_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(default_cache_dir);
        let stage2_key = stage2_cache_key();
        let canon_src = normalize_source_for_early_cutoff(src);
        let art_key = native_artifact_cache_key(
            &stage2_key,
            NativeTarget::LinuxX64,
            NativeOutputKind::SharedLib,
            "",
            prefix,
            &canon_src,
        );
        let art_dir = resolved_root.join("native_artifacts");

        let t0 = Instant::now();
        if let Some((_, cached_so)) = read_cached_elf_verified(&art_dir, &art_key) {
            write_output_so(out_path, &cached_so)?;
            return Ok(NativeCompileReport {
                so_bytes: cached_so.len(),
                compile_us: t0.elapsed().as_micros() as u64,
                stage2_cache_hit: true,
                artifact_cache_hit: true,
            });
        }

        verify_noesisc_source(src)?;

        let use_process_static =
            cache_dir.is_none() && std::env::var_os("NOESIS_CACHE_DIR").is_none();
        let (so_bytes, compile_us, stage2_cache_hit) = if use_process_static {
            let (compiler, hit) = shared_stage2_compiler_default()?;
            let (bytes, us) = compiler.compile_to_elf_so_with_prefix(src, prefix)?;
            (bytes, us, hit)
        } else {
            let (compiler, hit) = load_or_bootstrap_stage2(Some(&resolved_root))?;
            let (bytes, us) = compiler.compile_to_elf_so_with_prefix(src, prefix)?;
            (bytes, us, hit)
        };

        let _ = write_cached_elf_atomic(&art_dir, &art_key, &so_bytes);
        write_output_so(out_path, &so_bytes)?;
        return Ok(NativeCompileReport {
            so_bytes: so_bytes.len(),
            compile_us,
            stage2_cache_hit,
            artifact_cache_hit: false,
        });
    }

    verify_noesisc_source(src)?;
    let (compiler, _) = load_or_bootstrap_stage2(None)?;
    let (so_bytes, compile_us) = compiler.compile_to_elf_so_with_prefix(src, prefix)?;
    write_output_so(out_path, &so_bytes)?;
    Ok(NativeCompileReport {
        so_bytes: so_bytes.len(),
        compile_us,
        stage2_cache_hit: false,
        artifact_cache_hit: false,
    })
}

/// Formally verifies `!N2` source `src` via [`verify_noesisc_source`], compiles it directly
/// into a native x86_64 ELF64 `.so` using a persistently cached Stage-2 pure-`!N2` compiler
/// (**ZERO `clang`, ZERO `llvm`, ZERO `gcc`, ZERO `ld`**), writes the emitted `.so` to
/// `out_path`, and returns `(so_bytes, compile_us)`.
pub fn compile_n2_zero_llvm_so(src: &str, out_path: &Path) -> Result<(usize, u64), SelfHostError> {
    let report = compile_n2_zero_llvm_so_with_cache(src, out_path, None, !cache_disabled_by_env())?;
    Ok((report.so_bytes, report.compile_us))
}

/// Formally verifies `!N2` source `src` and compiles it directly into an x86_64 ELF64 `.so`
/// byte vector via the zero-LLVM pure-`!N2` native compiler.
pub fn compile_n2_zero_llvm_bytes(src: &str) -> Result<(Vec<u8>, u64), SelfHostError> {
    verify_noesisc_source(src)?;
    let (compiler, _) = shared_stage2_compiler_default()?;
    compiler.compile_to_elf_so(src)
}

/// Formally verifies `!N2` source `src`, compiles it directly into an x86_64 ELF64 `.so` via
/// the zero-LLVM pure-`!N2` native compiler, and loads it via `dlopen`.
pub fn compile_and_load_n2_zero_llvm(src: &str) -> Result<LoadedNativeUserLib, SelfHostError> {
    verify_noesisc_source(src)?;
    let (compiler, _) = shared_stage2_compiler_default()?;
    compiler.compile_and_load(src)
}
