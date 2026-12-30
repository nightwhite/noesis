//! Tier-1 Multi-Arch Cross-Compilation, ThinLTO/Full LTO, Profile-Guided Optimization (PGO),
//! and Embedded Bare-Metal `no_std` Verification Matrix (`noesis::release_matrix`).
//!
//! Provides a 100% pure-Rust (`#![forbid(unsafe_code)]`, zero external Cargo dependencies)
//! industrial release pipeline directly on top of Noesis's verified `!N2`/`!N1 -> NIR -> LLVM IR`
//! backend and host `clang` (`crate::nir::detect_llvm_clang()`):
//! - **All 8 Tier-1 Targets** ([`Tier1Target`]):
//!   1. `x86_64-pc-linux-gnu` (ELF64 x86-64)
//!   2. `x86_64-unknown-linux-musl` (ELF64 static musl x86-64)
//!   3. `aarch64-unknown-linux-gnu` (ELF64 ARM64 NEON)
//!   4. `aarch64-apple-darwin` (Mach-O 64-bit Apple Silicon ARM64)
//!   5. `x86_64-pc-windows-msvc` (PE/COFF amd64 Windows MSVC)
//!   6. `wasm32-unknown-unknown` + `-msimd128` (WebAssembly 32-bit SIMD128)
//!   7. `riscv64-unknown-none-elf` (Bare-metal `no_std` ELF64 RISC-V)
//!   8. `thumbv7em-none-eabihf` (Bare-metal `no_std` ELF32 ARM Cortex-M4F/M7 hard-float)
//! - **Pure-Rust Binary Header & `no_std` Inspector** ([`inspect`]):
//!   Parses real ELF64, ELF32, Mach-O 64, COFF, WASM, and LLVM Bitcode headers, sections,
//!   symbol tables, `.eh_frame` unwind checks, and freestanding libc/allocator hygiene.
//! - **Real ThinLTO & Full LTO Pipeline** ([`lto`]):
//!   Emits LLVM bitcode (`.bc`), verifies LLVM bitstream ThinLTO/Full LTO summary indexes,
//!   and links multi-module builds with cross-module inlining.
//! - **Real Profile-Guided Optimization** ([`pgo`]):
//!   Collects deterministic execution/branch profiles from `NirInterp` and `!N2` CFG execution,
//!   injects real LLVM `!prof !"branch_weights"` & `!{!"function_entry_count", ...}` metadata,
//!   and supports Clang `-fprofile-generate` / `-fprofile-use` flags.
//! - **Automated Verification Matrix Runner** ([`matrix`]):
//!   Runs any Noesis module across all 8 targets + LTO + PGO, checking binary magic/machine IDs,
//!   code size, compile latency, BLAKE3-256 bit-exact reproducibility, and `no_std` cleanliness,
//!   with structured JSON and Markdown reporting.

#![forbid(unsafe_code)]

use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::nir::LlvmError;

pub mod inspect;
pub mod lto;
pub mod matrix;
pub mod pgo;
pub mod target;

pub use inspect::{
    inspect_bitcode, inspect_object, BinaryFormat, BitcodeInspection, ObjectInspection, TargetArch,
    COFF_MACHINE_AMD64, ELF_MACHINE_AARCH64, ELF_MACHINE_ARM, ELF_MACHINE_RISCV,
    ELF_MACHINE_X86_64, MACHO_CPU_TYPE_ARM64, MACHO_MAGIC_64_LE,
};
pub use lto::{
    build_lto_pipeline, compile_bitcode_unit, BitcodeUnitReport, LtoBuildResult, LtoLinkKind,
    LtoMode, LtoModuleInput,
};
pub use matrix::{
    run_tier1_matrix, run_tier1_matrix_nir, LtoMatrixEntry, MatrixConfig, MatrixReport,
    PgoMatrixEntry, TargetMatrixEntry,
};
pub use pgo::{
    collect_n2_profile, collect_reflex_profile, compile_with_pgo, inject_branch_weights_llvm_ir,
    BranchCounter, ExecutionProfile, FunctionProfile, PgoArg, PgoBuildResult, PgoCompileConfig,
    PgoInjectionReport, PgoMode,
};
pub use target::{
    compile_module_for_target, compile_source_for_target, compile_target_artifact,
    emit_retargeted_llvm_ir, lower_verified_source_to_nir, retarget_llvm_ir_text, CompiledArtifact,
    CrossCompileOptions, ReleaseArtifactKind, RetargetedIr, Tier1Target,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Error type returned by the Tier-1 cross-compilation, LTO, PGO, and matrix pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatrixError {
    /// Failed to parse or formally verify input `.noe` source.
    Frontend(String),
    /// Error propagated from the Direct NIR -> LLVM IR backend.
    Llvm(String),
    /// Host Clang toolchain failed to compile or link an artifact.
    CompilationFailed {
        tool: String,
        target: String,
        stderr: String,
    },
    /// Emitted binary failed header, magic, architecture, or `no_std` verification.
    InvalidArtifact(String),
    /// Profile collection or LLVM IR metadata injection error.
    Profile(String),
    /// Unsupported target / option combination.
    Unsupported(String),
    /// Filesystem or subprocess I/O error.
    Io(String),
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frontend(m) => write!(f, "release_matrix frontend error: {m}"),
            Self::Llvm(m) => write!(f, "release_matrix llvm error: {m}"),
            Self::CompilationFailed {
                tool,
                target,
                stderr,
            } => write!(
                f,
                "release_matrix `{tool}` failed for target `{target}`:\n{stderr}"
            ),
            Self::InvalidArtifact(m) => write!(f, "release_matrix invalid artifact: {m}"),
            Self::Profile(m) => write!(f, "release_matrix profile error: {m}"),
            Self::Unsupported(m) => write!(f, "release_matrix unsupported configuration: {m}"),
            Self::Io(m) => write!(f, "release_matrix I/O error: {m}"),
        }
    }
}

impl std::error::Error for MatrixError {}

impl From<LlvmError> for MatrixError {
    fn from(err: LlvmError) -> Self {
        Self::Llvm(err.to_string())
    }
}

/// Allocates a collision-free temporary file path under `std::env::temp_dir()`.
pub(crate) fn unique_temp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut path = std::env::temp_dir();
    if ext.is_empty() {
        path.push(format!("noesis_rm_{tag}_{pid}_{seq}"));
    } else {
        path.push(format!("noesis_rm_{tag}_{pid}_{seq}.{ext}"));
    }
    path
}

/// RAII cleanup guard for temporary compilation files.
pub(crate) struct TempPathGuard {
    path: PathBuf,
}

impl TempPathGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
