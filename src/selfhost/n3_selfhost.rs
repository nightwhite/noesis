//! Pure-`!N3` Self-Hosted `!N3 -> !N2` Compiler Bootstrap & Fixed-Point Verifier (#92).
//!
//! Bootstraps `selfhost/n3_lower/main.noe` (written 100% in `!N3`, 0 `unsafe`, 0 `trusted`)
//! through a cryptographic fixed-point diamond with ZERO LLVM invocations:
//! - **Stage 0 (Rust `!N3` -> `!N2` -> Zero-LLVM `stage1.so`)**: Lowers `selfhost/n3_lower/main.noe`
//!   using the Rust `!N3` frontend, proves bounds safety via Octagon, and compiles directly to
//!   native x86_64 ELF64 `.so` via the zero-LLVM native compiler.
//! - **Stage 1 (`stage1.so`, native code compiled FROM `selfhost/n3_lower/main.noe`)**: Loaded via
//!   `dlopen`, lowers `selfhost/n3_lower/main.noe` ITSELF from `!N3` -> `stage1.n2`, proves
//!   bounds safety via Octagon, and compiles via Zero-LLVM to `stage2.so`.
//! - **Stage 2 (`stage2.so`, compiled BY Stage 1!)**: Loaded via `dlopen`, lowers
//!   `selfhost/n3_lower/main.noe` ITSELF from `!N3` -> `stage2.n2`, proves bounds safety via
//!   Octagon, and compiles via Zero-LLVM to `stage3.so`.
//! - **Cryptographic Fixed-Point Proof**:
//!   - `SHA-256(stage1.n2) == SHA-256(stage2.n2)` (bit-exact `!N2` IR fixed point)
//!   - `SHA-256(stage2.so) == SHA-256(stage3.so)` (bit-exact native ELF64 `.so` fixed point)

use std::sync::OnceLock;
use std::time::Instant;

use crate::sec_std::crypto::sha256;
use crate::selfhost::native::{compile_and_load_n2_zero_llvm, LoadedNativeUserLib};
use crate::selfhost::{hex32, SelfHostError};
use crate::sys::frontend::n3::lower_n3_to_n2;
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Embedded pure-`!N3` source of the self-hosted `!N3 -> !N2` compiler.
pub const N3_SELFHOST_SOURCE: &str = include_str!("../../selfhost/n3_lower/main.noe");

/// Default output buffer capacity (2 MiB) for emitted `!N2` source.
pub const N3_SELFHOST_OUTPUT_CAPACITY: usize = 2 * 1024 * 1024;

/// Default linear scratch arena capacity (4 MiB) for the pure-`!N3` compiler.
pub const N3_SELFHOST_ARENA_CAPACITY: usize = 4 * 1024 * 1024;

type N3LowerCompileFn = unsafe extern "C" fn(
    src_ptr: *const u8,
    src_len: usize,
    out_ptr: *mut u8,
    out_len: usize,
    arena_ptr: *mut u8,
    arena_len: usize,
) -> i64;

/// A live native Stage-1/Stage-2 pure-`!N3` compiler loaded via `dlopen`.
pub struct LoadedN3SelfHostCompiler {
    lib: LoadedNativeUserLib,
    compile_fn: N3LowerCompileFn,
}

// SAFETY: `LoadedN3SelfHostCompiler` holds an immutable `dlopen` handle and a pure reentrant
// C-ABI entrypoint operating solely on caller-provided source, output, and arena buffers.
unsafe impl Send for LoadedN3SelfHostCompiler {}
unsafe impl Sync for LoadedN3SelfHostCompiler {}

impl LoadedN3SelfHostCompiler {
    /// Compiles `!N2` IR of `selfhost/n3_lower/main.noe` via Zero-LLVM and loads the
    /// exported `noesis_n3_lower_compile` symbol.
    pub fn from_n2_source(n2_src: &str) -> Result<Self, SelfHostError> {
        let lib = compile_and_load_n2_zero_llvm(n2_src)?;
        let compile_fn: N3LowerCompileFn = unsafe { lib.sym("noesis_n3_lower_compile")? };
        Ok(Self { lib, compile_fn })
    }

    /// Lowers a `!N3` source string directly into canonical `!N2` using native compiled
    /// `selfhost/n3_lower/main.noe` code, returning `(n2_source, elapsed_us)`.
    pub fn compile_n3_to_n2_timed(&self, src: &str) -> Result<(String, u64), SelfHostError> {
        let mut out_buf = vec![0u8; N3_SELFHOST_OUTPUT_CAPACITY];
        let mut arena_buf = vec![0u8; N3_SELFHOST_ARENA_CAPACITY];
        let src_bytes = src.as_bytes();
        let t0 = Instant::now();
        let rc = unsafe {
            (self.compile_fn)(
                src_bytes.as_ptr(),
                src_bytes.len(),
                out_buf.as_mut_ptr(),
                out_buf.len(),
                arena_buf.as_mut_ptr(),
                arena_buf.len(),
            )
        };
        let elapsed_us = t0.elapsed().as_micros() as u64;
        if rc < 0 {
            return Err(SelfHostError::CompilerError(rc));
        }
        out_buf.truncate(rc as usize);
        let n2 = String::from_utf8(out_buf)
            .map_err(|e| SelfHostError::InvalidUtf8(format!("invalid UTF-8 !N2 output: {e}")))?;
        Ok((n2, elapsed_us))
    }

    /// Lowers a `!N3` source string into canonical `!N2`.
    pub fn compile_n3_to_n2(&self, src: &str) -> Result<String, SelfHostError> {
        Ok(self.compile_n3_to_n2_timed(src)?.0)
    }

    /// Raw ELF64 `.so` bytes of this loaded compiler stage.
    pub fn elf_so_bytes(&self) -> &[u8] {
        self.lib.elf_so_bytes()
    }

    /// Zero-LLVM native compile latency (microseconds) that produced this stage.
    pub fn native_compile_us(&self) -> u64 {
        self.lib.compile_us()
    }
}

/// Cryptographic fixed-point report from bootstrapping `selfhost/n3_lower/main.noe`.
#[derive(Debug, Clone)]
pub struct N3SelfHostBootstrapReport {
    pub stage0_n2_bytes: usize,
    pub stage1_n2_bytes: usize,
    pub stage2_n2_bytes: usize,
    pub stage1_so_bytes: usize,
    pub stage2_so_bytes: usize,
    pub stage3_so_bytes: usize,
    pub stage1_lower_us: u64,
    pub stage2_lower_us: u64,
    pub stage1_eliminated_bounds_checks: usize,
    pub stage1_n2_sha256: String,
    pub stage2_n2_sha256: String,
    pub stage2_so_sha256: String,
    pub stage3_so_sha256: String,
    pub fixed_point_verified: bool,
}

/// Executes the full pure-`!N3` self-hosting fixed-point bootstrap diamond:
/// Stage 0 (Rust `!N3` -> `stage1.so`) -> Stage 1 (`stage1.n2` -> `stage2.so`) -> Stage 2 (`stage2.n2` -> `stage3.so`).
pub fn run_n3_selfhost_bootstrap() -> Result<N3SelfHostBootstrapReport, SelfHostError> {
    // Stage 0: Rust `!N3` lowers `selfhost/n3_lower/main.noe` -> `stage0.n2` -> Zero-LLVM `stage1.so`
    let stage0_n2 = lower_n3_to_n2(N3_SELFHOST_SOURCE)
        .map_err(|e| SelfHostError::Parse(format!("Stage 0 !N3 lowering failed: {e}")))?;
    let stage1_compiler = LoadedN3SelfHostCompiler::from_n2_source(&stage0_n2)?;

    // Stage 1: `stage1.so` lowers `selfhost/n3_lower/main.noe` ITSELF -> `stage1.n2` -> Octagon verify -> `stage2.so`
    let (stage1_n2, stage1_lower_us) =
        stage1_compiler.compile_n3_to_n2_timed(N3_SELFHOST_SOURCE)?;
    let stage1_mod = parse_sys_noe(&stage1_n2)
        .map_err(|e| SelfHostError::Parse(format!("Stage 1 emitted !N2 parse failed: {e}")))?;
    let stage1_cert = verify_sys_module(&stage1_mod).map_err(|e| {
        SelfHostError::Proof(format!("Stage 1 emitted !N2 Octagon proof failed: {e}"))
    })?;
    let stage1_eliminated_bounds_checks = stage1_cert.total_eliminated_bounds_checks();
    let stage2_compiler = LoadedN3SelfHostCompiler::from_n2_source(&stage1_n2)?;

    // Stage 2: `stage2.so` lowers `selfhost/n3_lower/main.noe` ITSELF -> `stage2.n2` -> Octagon verify -> `stage3.so`
    let (stage2_n2, stage2_lower_us) =
        stage2_compiler.compile_n3_to_n2_timed(N3_SELFHOST_SOURCE)?;
    let stage2_mod = parse_sys_noe(&stage2_n2)
        .map_err(|e| SelfHostError::Parse(format!("Stage 2 emitted !N2 parse failed: {e}")))?;
    verify_sys_module(&stage2_mod).map_err(|e| {
        SelfHostError::Proof(format!("Stage 2 emitted !N2 Octagon proof failed: {e}"))
    })?;
    let stage3_compiler = LoadedN3SelfHostCompiler::from_n2_source(&stage2_n2)?;

    let stage1_n2_sha256 = hex32(&sha256(stage1_n2.as_bytes()));
    let stage2_n2_sha256 = hex32(&sha256(stage2_n2.as_bytes()));
    let stage2_so_sha256 = hex32(&sha256(stage2_compiler.elf_so_bytes()));
    let stage3_so_sha256 = hex32(&sha256(stage3_compiler.elf_so_bytes()));

    let fixed_point_verified =
        stage1_n2_sha256 == stage2_n2_sha256 && stage2_so_sha256 == stage3_so_sha256;
    if !fixed_point_verified {
        return Err(SelfHostError::FixedPointMismatch(format!(
            "N2 sha256 ({stage1_n2_sha256} vs {stage2_n2_sha256}) or .so sha256 ({stage2_so_sha256} vs {stage3_so_sha256})"
        )));
    }

    Ok(N3SelfHostBootstrapReport {
        stage0_n2_bytes: stage0_n2.len(),
        stage1_n2_bytes: stage1_n2.len(),
        stage2_n2_bytes: stage2_n2.len(),
        stage1_so_bytes: stage1_compiler.elf_so_bytes().len(),
        stage2_so_bytes: stage2_compiler.elf_so_bytes().len(),
        stage3_so_bytes: stage3_compiler.elf_so_bytes().len(),
        stage1_lower_us,
        stage2_lower_us,
        stage1_eliminated_bounds_checks,
        stage1_n2_sha256,
        stage2_n2_sha256,
        stage2_so_sha256,
        stage3_so_sha256,
        fixed_point_verified,
    })
}

/// Returns a process-wide lazily bootstrapped Stage-2 pure-`!N3` compiler (compiled BY Stage 1).
pub fn shared_stage2_n3_compiler() -> Result<&'static LoadedN3SelfHostCompiler, SelfHostError> {
    static STAGE2: OnceLock<Result<LoadedN3SelfHostCompiler, SelfHostError>> = OnceLock::new();
    let res = STAGE2.get_or_init(|| {
        let stage0_n2 = lower_n3_to_n2(N3_SELFHOST_SOURCE)
            .map_err(|e| SelfHostError::Parse(format!("Stage 0 !N3 lowering failed: {e}")))?;
        let stage1 = LoadedN3SelfHostCompiler::from_n2_source(&stage0_n2)?;
        let stage1_n2 = stage1.compile_n3_to_n2(N3_SELFHOST_SOURCE)?;
        LoadedN3SelfHostCompiler::from_n2_source(&stage1_n2)
    });
    match res {
        Ok(c) => Ok(c),
        Err(e) => Err(e.clone()),
    }
}

/// Bootstraps and returns a fresh Stage-2 pure-`!N3` compiler instance.
pub fn load_stage2_n3_compiler() -> Result<LoadedN3SelfHostCompiler, SelfHostError> {
    let stage0_n2 = lower_n3_to_n2(N3_SELFHOST_SOURCE)
        .map_err(|e| SelfHostError::Parse(format!("Stage 0 !N3 lowering failed: {e}")))?;
    let stage1 = LoadedN3SelfHostCompiler::from_n2_source(&stage0_n2)?;
    let stage1_n2 = stage1.compile_n3_to_n2(N3_SELFHOST_SOURCE)?;
    LoadedN3SelfHostCompiler::from_n2_source(&stage1_n2)
}
