//! All 8 Tier-1 Cross-Compilation Targets & Target-Accurate LLVM 18 IR Retargeting.
//!
//! Every target compiles natively on Linux directly via `crate::nir::detect_llvm_clang()`
//! (`clang --target=... -x ir -O3 -c`) with **zero external sysroots** and **zero Cargo deps**:
//! 1. [`Tier1Target::X86_64LinuxGnu`] (`x86_64-pc-linux-gnu`) -> ELF64 x86-64
//! 2. [`Tier1Target::X86_64LinuxMusl`] (`x86_64-unknown-linux-musl`) -> ELF64 static musl x86-64
//! 3. [`Tier1Target::Aarch64LinuxGnu`] (`aarch64-unknown-linux-gnu`) -> ELF64 ARM64 NEON
//! 4. [`Tier1Target::Aarch64AppleDarwin`] (`aarch64-apple-darwin`) -> Mach-O 64-bit ARM64
//! 5. [`Tier1Target::X86_64WindowsMsvc`] (`x86_64-pc-windows-msvc`) -> PE/COFF amd64
//! 6. [`Tier1Target::Wasm32Simd128`] (`wasm32-unknown-unknown` + `-msimd128`) -> WebAssembly SIMD128
//! 7. [`Tier1Target::Riscv64NoStd`] (`riscv64-unknown-none-elf`, `no_std`) -> ELF64 RISC-V
//! 8. [`Tier1Target::Thumbv7emNoStd`] (`thumbv7em-none-eabihf`, `no_std`) -> ELF32 ARM EABI5

use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::is_sys_dialect;
use crate::nir::{
    blake3_256, detect_llvm_clang, digest_to_hex, emit_llvm_ir_detailed, lower_n1_module,
    lower_n2_module, CrateType, LlvmBuildOptions, NirModule, TargetSpec, TargetTriple,
};
use crate::parser::parse_noe;
use crate::release_matrix::inspect::{
    BinaryFormat, TargetArch, COFF_MACHINE_AMD64, ELF_MACHINE_AARCH64, ELF_MACHINE_ARM,
    ELF_MACHINE_RISCV, ELF_MACHINE_X86_64, MACHO_CPU_TYPE_ARM64,
};
use crate::release_matrix::lto::LtoMode;
use crate::release_matrix::pgo::PgoCompileConfig;
use crate::release_matrix::MatrixError;
use crate::sys::ast::is_valid_ident;
use crate::sys::frontend::{
    compile_frontend_with_loader, is_n3_source, FsModuleLoader, MemoryModuleLoader, ModuleLoader,
};
use crate::sys::{parse_sys_noe, verify_sys_module};

/// All 8 Tier-1 industrial cross-compilation targets supported by `noesis::release_matrix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tier1Target {
    /// Linux x86-64 GNU (`x86_64-pc-linux-gnu`) -> ELF 64-bit x86-64.
    X86_64LinuxGnu,
    /// Linux x86-64 static musl (`x86_64-unknown-linux-musl`) -> ELF 64-bit x86-64.
    X86_64LinuxMusl,
    /// Linux ARM64 NEON (`aarch64-unknown-linux-gnu`) -> ELF 64-bit AArch64.
    Aarch64LinuxGnu,
    /// Apple Silicon macOS (`aarch64-apple-darwin`) -> Mach-O 64-bit ARM64.
    Aarch64AppleDarwin,
    /// Windows x64 MSVC (`x86_64-pc-windows-msvc`) -> PE/COFF amd64.
    X86_64WindowsMsvc,
    /// WebAssembly 32-bit with 128-bit SIMD (`wasm32-unknown-unknown` + `-msimd128`).
    Wasm32Simd128,
    /// Bare-metal `no_std` RISC-V 64-bit (`riscv64-unknown-none-elf`).
    Riscv64NoStd,
    /// Bare-metal `no_std` ARM Cortex-M4F/M7 hard-float (`thumbv7em-none-eabihf`).
    Thumbv7emNoStd,
}

impl Tier1Target {
    /// Canonical list of all 8 Tier-1 targets.
    pub const ALL: [Self; 8] = [
        Self::X86_64LinuxGnu,
        Self::X86_64LinuxMusl,
        Self::Aarch64LinuxGnu,
        Self::Aarch64AppleDarwin,
        Self::X86_64WindowsMsvc,
        Self::Wasm32Simd128,
        Self::Riscv64NoStd,
        Self::Thumbv7emNoStd,
    ];

    /// Detects the host platform's native Tier-1 target.
    pub const fn host() -> Self {
        if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
            Self::Aarch64AppleDarwin
        } else if cfg!(target_arch = "aarch64") {
            Self::Aarch64LinuxGnu
        } else if cfg!(target_os = "windows") {
            Self::X86_64WindowsMsvc
        } else {
            Self::X86_64LinuxGnu
        }
    }

    /// Exact Clang `--target=<triple>` and canonical LLVM target triple string.
    pub const fn triple(self) -> &'static str {
        match self {
            Self::X86_64LinuxGnu => "x86_64-pc-linux-gnu",
            Self::X86_64LinuxMusl => "x86_64-unknown-linux-musl",
            Self::Aarch64LinuxGnu => "aarch64-unknown-linux-gnu",
            Self::Aarch64AppleDarwin => "aarch64-apple-darwin",
            Self::X86_64WindowsMsvc => "x86_64-pc-windows-msvc",
            Self::Wasm32Simd128 => "wasm32-unknown-unknown",
            Self::Riscv64NoStd => "riscv64-unknown-none-elf",
            Self::Thumbv7emNoStd => "thumbv7em-none-eabihf",
        }
    }

    /// Short CLI/report slug for this target.
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::X86_64LinuxGnu => "x86_64-linux-gnu",
            Self::X86_64LinuxMusl => "x86_64-linux-musl",
            Self::Aarch64LinuxGnu => "aarch64-linux-gnu",
            Self::Aarch64AppleDarwin => "aarch64-apple-darwin",
            Self::X86_64WindowsMsvc => "x86_64-windows-msvc",
            Self::Wasm32Simd128 => "wasm32-simd128",
            Self::Riscv64NoStd => "riscv64-no_std",
            Self::Thumbv7emNoStd => "thumbv7em-no_std",
        }
    }

    /// Human-readable target summary.
    pub const fn description(self) -> &'static str {
        match self {
            Self::X86_64LinuxGnu => "ELF 64-bit x86-64 (Linux GNU)",
            Self::X86_64LinuxMusl => "ELF 64-bit x86-64 (Linux static musl)",
            Self::Aarch64LinuxGnu => "ELF 64-bit ARM64 NEON (Linux GNU)",
            Self::Aarch64AppleDarwin => "Mach-O 64-bit ARM64 (Apple Silicon)",
            Self::X86_64WindowsMsvc => "PE/COFF amd64 (Windows MSVC)",
            Self::Wasm32Simd128 => "WebAssembly 32-bit SIMD128",
            Self::Riscv64NoStd => "ELF 64-bit RISC-V bare-metal no_std",
            Self::Thumbv7emNoStd => "ELF 32-bit ARM Cortex-M4F/M7 bare-metal no_std",
        }
    }

    /// Exact LLVM 18 `target datalayout` string matching `clang-18` for this target.
    pub const fn datalayout(self) -> &'static str {
        match self {
            Self::X86_64LinuxGnu | Self::X86_64LinuxMusl => {
                "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
            }
            Self::Aarch64LinuxGnu => "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
            Self::Aarch64AppleDarwin => "e-m:o-i64:64-i128:128-n32:64-S128",
            Self::X86_64WindowsMsvc => {
                "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
            }
            Self::Wasm32Simd128 => "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-n32:64-S128-ni:1:10:20",
            Self::Riscv64NoStd => "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128",
            Self::Thumbv7emNoStd => "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64",
        }
    }

    /// Pointer and `usize` bit width (`32` for `wasm32` & `thumbv7em`, `64` for all others).
    pub const fn pointer_width_bits(self) -> u32 {
        match self {
            Self::Wasm32Simd128 | Self::Thumbv7emNoStd => 32,
            Self::X86_64LinuxGnu
            | Self::X86_64LinuxMusl
            | Self::Aarch64LinuxGnu
            | Self::Aarch64AppleDarwin
            | Self::X86_64WindowsMsvc
            | Self::Riscv64NoStd => 64,
        }
    }

    /// Pointer and `usize` byte width (`4` or `8`).
    pub const fn pointer_width_bytes(self) -> u32 {
        self.pointer_width_bits() / 8
    }

    /// LLVM integer type string representing `usize` / `size_t` on this target.
    pub const fn usize_llvm_ty(self) -> &'static str {
        if self.pointer_width_bits() == 32 {
            "i32"
        } else {
            "i64"
        }
    }

    /// Returns `true` for bare-metal embedded `no_std` targets (`riscv64`, `thumbv7em`).
    pub const fn is_no_std(self) -> bool {
        matches!(self, Self::Riscv64NoStd | Self::Thumbv7emNoStd)
    }

    /// Returns `true` for freestanding targets (bare-metal `no_std` + `wasm32`).
    pub const fn is_freestanding(self) -> bool {
        matches!(
            self,
            Self::Riscv64NoStd | Self::Thumbv7emNoStd | Self::Wasm32Simd128
        )
    }

    /// Conventional object file extension (`"obj"` for Windows MSVC COFF, `"o"` for all others).
    pub const fn object_extension(self) -> &'static str {
        match self {
            Self::X86_64WindowsMsvc => "obj",
            _ => "o",
        }
    }

    /// Expected binary container format for object files emitted for this target.
    pub const fn expected_binary_format(self) -> BinaryFormat {
        match self {
            Self::X86_64LinuxGnu
            | Self::X86_64LinuxMusl
            | Self::Aarch64LinuxGnu
            | Self::Riscv64NoStd => BinaryFormat::Elf64,
            Self::Thumbv7emNoStd => BinaryFormat::Elf32,
            Self::Aarch64AppleDarwin => BinaryFormat::MachO64,
            Self::X86_64WindowsMsvc => BinaryFormat::Coff,
            Self::Wasm32Simd128 => BinaryFormat::Wasm,
        }
    }

    /// Expected CPU / ISA architecture detected in object headers for this target.
    pub const fn expected_arch(self) -> TargetArch {
        match self {
            Self::X86_64LinuxGnu | Self::X86_64LinuxMusl | Self::X86_64WindowsMsvc => {
                TargetArch::X86_64
            }
            Self::Aarch64LinuxGnu | Self::Aarch64AppleDarwin => TargetArch::Aarch64,
            Self::Wasm32Simd128 => TargetArch::Wasm32,
            Self::Riscv64NoStd => TargetArch::Riscv64,
            Self::Thumbv7emNoStd => TargetArch::ArmThumb,
        }
    }

    /// Expected numeric machine/architecture ID in binary headers.
    pub const fn expected_machine_id(self) -> u32 {
        match self {
            Self::X86_64LinuxGnu | Self::X86_64LinuxMusl => ELF_MACHINE_X86_64,
            Self::Aarch64LinuxGnu => ELF_MACHINE_AARCH64,
            Self::Aarch64AppleDarwin => MACHO_CPU_TYPE_ARM64,
            Self::X86_64WindowsMsvc => COFF_MACHINE_AMD64,
            Self::Wasm32Simd128 => 1,
            Self::Riscv64NoStd => ELF_MACHINE_RISCV,
            Self::Thumbv7emNoStd => ELF_MACHINE_ARM,
        }
    }

    /// Selects the underlying `src/nir/llvm` [`TargetTriple`] whose pointer width & ABI
    /// lowering matches this Tier-1 target (32-bit `i32` for `wasm32`/`thumbv7em`, 64-bit `i64`
    /// for all 64-bit targets).
    pub const fn base_nir_triple(self) -> TargetTriple {
        match self {
            Self::X86_64LinuxGnu | Self::X86_64LinuxMusl | Self::X86_64WindowsMsvc => {
                TargetTriple::X86_64Linux
            }
            Self::Aarch64LinuxGnu | Self::Aarch64AppleDarwin => TargetTriple::Aarch64Linux,
            Self::Wasm32Simd128 | Self::Thumbv7emNoStd => TargetTriple::Wasm32Simd128,
            Self::Riscv64NoStd => TargetTriple::NoStdX86_64,
        }
    }

    /// Target-accurate LLVM IR attribute group body for `attributes #0 = { ... }`.
    pub const fn fn_attr_group_body(self) -> &'static str {
        match self {
            Self::Wasm32Simd128 => {
                "nounwind \"no-trapping-math\"=\"true\" \"target-features\"=\"+simd128\""
            }
            _ => "nounwind \"no-trapping-math\"=\"true\"",
        }
    }

    /// Parses a user-facing target name, alias, or full LLVM target triple.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "x86_64"
            | "x86_64-linux"
            | "x86_64-linux-gnu"
            | "x86_64-pc-linux-gnu"
            | "x86_64-unknown-linux-gnu" => Some(Self::X86_64LinuxGnu),
            "musl" | "x86_64-musl" | "x86_64-linux-musl" | "x86_64-unknown-linux-musl" => {
                Some(Self::X86_64LinuxMusl)
            }
            "aarch64"
            | "arm64"
            | "aarch64-linux"
            | "aarch64-linux-gnu"
            | "aarch64-unknown-linux-gnu" => Some(Self::Aarch64LinuxGnu),
            "darwin"
            | "macos"
            | "apple-silicon"
            | "arm64-apple-darwin"
            | "aarch64-apple-darwin" => Some(Self::Aarch64AppleDarwin),
            "windows"
            | "win64"
            | "msvc"
            | "x86_64-windows"
            | "x86_64-windows-msvc"
            | "x86_64-pc-windows-msvc" => Some(Self::X86_64WindowsMsvc),
            "wasm" | "wasm32" | "wasm32-simd128" | "wasm32-unknown-unknown" => {
                Some(Self::Wasm32Simd128)
            }
            "riscv64"
            | "riscv64-no_std"
            | "riscv64-none"
            | "riscv64-unknown-none-elf"
            | "riscv64imac-unknown-none"
            | "riscv64imac-unknown-none-elf" => Some(Self::Riscv64NoStd),
            "thumbv7em"
            | "cortex-m4"
            | "cortex-m7"
            | "thumbv7em-no_std"
            | "thumbv7em-none-eabihf" => Some(Self::Thumbv7emNoStd),
            _ => None,
        }
    }
}

impl fmt::Display for Tier1Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.triple())
    }
}

/// Artifact output kind for Tier-1 cross-compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReleaseArtifactKind {
    /// Relocatable target object file (`.o` / `.obj`).
    Object,
    /// Target assembly source (`.s`).
    Assembly,
    /// LLVM Bitcode module (`.bc`).
    Bitcode,
    /// Retargeted textual LLVM 18 IR (`.ll`).
    LlvmIr,
    /// Native shared library (`.so`, host target only).
    SharedLib,
    /// Native standalone executable (host target only).
    Executable,
}

impl ReleaseArtifactKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Object => "obj",
            Self::Assembly => "asm",
            Self::Bitcode => "bc",
            Self::LlvmIr => "llvm-ir",
            Self::SharedLib => "cdylib",
            Self::Executable => "bin",
        }
    }

    pub const fn extension_for(self, target: Tier1Target) -> &'static str {
        match self {
            Self::Object => target.object_extension(),
            Self::Assembly => "s",
            Self::Bitcode => "bc",
            Self::LlvmIr => "ll",
            Self::SharedLib => "so",
            Self::Executable => "",
        }
    }
}

/// Configuration for cross-compiling a Noesis module to a specific [`Tier1Target`].
#[derive(Debug, Clone)]
pub struct CrossCompileOptions {
    pub target: Tier1Target,
    pub kind: ReleaseArtifactKind,
    /// LLVM optimization level (`0..=3`, default `3`).
    pub opt_level: u8,
    /// C-ABI exported symbol prefix (default `"noesis"`).
    pub symbol_prefix: String,
    /// Run mid-end NIR optimizer prior to LLVM IR emission (default `true`).
    pub run_nir_opt: bool,
    /// LTO compilation mode (`Off`, `Thin`, `Full`).
    pub lto: LtoMode,
    /// PGO compilation settings (`Off`, `Generate`, `Use`).
    pub pgo: PgoCompileConfig,
    /// Enforce bit-exact deterministic output (e.g., zero COFF `TimeDateStamp`).
    pub reproducible: bool,
}

impl CrossCompileOptions {
    pub fn for_target(target: Tier1Target, kind: ReleaseArtifactKind) -> Self {
        Self {
            target,
            kind,
            opt_level: 3,
            symbol_prefix: "noesis".to_string(),
            run_nir_opt: true,
            lto: LtoMode::Off,
            pgo: PgoCompileConfig::off(),
            reproducible: true,
        }
    }

    pub fn with_opt_level(mut self, opt_level: u8) -> Self {
        self.opt_level = opt_level.min(3);
        self
    }

    pub fn with_symbol_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.symbol_prefix = prefix.into();
        self
    }

    pub fn with_nir_opt(mut self, run: bool) -> Self {
        self.run_nir_opt = run;
        self
    }

    pub fn with_lto(mut self, lto: LtoMode) -> Self {
        self.lto = lto;
        self
    }

    pub fn with_pgo(mut self, pgo: PgoCompileConfig) -> Self {
        self.pgo = pgo;
        self
    }

    pub fn with_reproducible(mut self, reproducible: bool) -> Self {
        self.reproducible = reproducible;
        self
    }
}

/// Retargeted LLVM 18 IR text and emission metadata for a [`Tier1Target`].
#[derive(Debug, Clone)]
pub struct RetargetedIr {
    pub llvm_ir: String,
    pub target: Tier1Target,
    pub uses_libm: bool,
    pub uses_libc_alloc: bool,
    pub functions_emitted: usize,
    pub narrow_simd_loops_emitted: usize,
}

/// Compiled target artifact with raw bytes, cryptographic BLAKE3-256 digest, and timing.
#[derive(Debug, Clone)]
pub struct CompiledArtifact {
    pub target: Tier1Target,
    pub kind: ReleaseArtifactKind,
    pub llvm_ir: String,
    pub bytes: Vec<u8>,
    pub blake3_hex: String,
    pub compile_ms: f64,
    pub compiler: String,
    pub output_path: PathBuf,
}

/// Reads a matrix entry, resolving N3 imports relative to the entry's directory.
pub fn lower_matrix_file_to_nir(path: &Path) -> Result<NirModule, MatrixError> {
    let src = fs::read_to_string(path)
        .map_err(|e| MatrixError::Io(format!("failed to read `{}`: {e}", path.display())))?;
    let root = path.parent().unwrap_or_else(|| Path::new("."));
    let entry = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| is_valid_ident(stem))
        .unwrap_or("main");
    lower_matrix_input(entry, &src, &FsModuleLoader::new(root))
}

/// Lowers source to NIR without filesystem imports. N2 and N3 pass their respective verifiers.
pub fn lower_verified_source_to_nir(src: &str) -> Result<NirModule, MatrixError> {
    lower_matrix_input("main", src, &MemoryModuleLoader::new())
}

fn lower_matrix_input(
    entry: &str,
    src: &str,
    loader: &dyn ModuleLoader,
) -> Result<NirModule, MatrixError> {
    if is_n3_source(src) {
        let (sys_mod, _) = compile_frontend_with_loader(entry, src, loader)
            .map_err(|e| MatrixError::Frontend(e.to_string()))?;
        lower_n2_module(&sys_mod).map_err(MatrixError::Frontend)
    } else if is_sys_dialect(src) {
        let sys_mod = parse_sys_noe(src).map_err(|e| MatrixError::Frontend(e.to_string()))?;
        verify_sys_module(&sys_mod).map_err(|e| MatrixError::Frontend(e.to_string()))?;
        lower_n2_module(&sys_mod).map_err(MatrixError::Frontend)
    } else {
        let n1_mod = parse_noe(src).map_err(|e| MatrixError::Frontend(e.to_string()))?;
        lower_n1_module(&n1_mod).map_err(MatrixError::Frontend)
    }
}

/// Emits verified, target-accurate LLVM 18 IR for any of the 8 [`Tier1Target`] platforms,
/// including exact 32-bit (`i32`) vs 64-bit (`i64`) pointer/`usize` lowering, target triple,
/// LLVM 18 datalayout, and target-appropriate function attributes.
pub fn emit_retargeted_llvm_ir(
    module: &NirModule,
    target: Tier1Target,
    symbol_prefix: &str,
    run_nir_opt: bool,
    emit_main_entrypoint: bool,
) -> Result<RetargetedIr, MatrixError> {
    let base_triple = target.base_nir_triple();
    // Always use deterministic, host-independent `TargetSpec` settings so cross-target IR
    // never leaks host-specific `-march=native` or `prefer-vector-width=512` onto other ISAs.
    let spec = TargetSpec {
        triple: base_triple,
        opt_level: 3,
        march_native: false,
        prefer_vector_width: None,
        freestanding: target.is_freestanding(),
    };
    let crate_type = if emit_main_entrypoint {
        CrateType::Bin
    } else {
        CrateType::Obj
    };
    let opts = LlvmBuildOptions {
        target: spec,
        crate_type,
        symbol_prefix: symbol_prefix.to_string(),
        run_nir_opt,
        emit_main_entrypoint,
        ..LlvmBuildOptions::default()
    };

    let emitted = emit_llvm_ir_detailed(module, &opts)?;
    let retargeted = retarget_llvm_ir_text(&emitted.llvm_ir, target);

    Ok(RetargetedIr {
        llvm_ir: retargeted,
        target,
        uses_libm: emitted.uses_libm,
        uses_libc_alloc: emitted.uses_libc_alloc,
        functions_emitted: emitted.functions_emitted,
        narrow_simd_loops_emitted: emitted.narrow_simd_loops_emitted,
    })
}

/// Rewrites `target datalayout`, `target triple`, and `attributes #0` in emitted LLVM 18 IR
/// to match `target` exactly (stripping foreign features like `+simd128` on `thumbv7em` or
/// `prefer-vector-width=512` on non-AVX-512 targets).
pub fn retarget_llvm_ir_text(llvm_ir: &str, target: Tier1Target) -> String {
    let mut out = String::with_capacity(llvm_ir.len() + 128);
    let mut saw_datalayout = false;
    let mut saw_triple = false;

    for line in llvm_ir.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("target datalayout = ") {
            out.push_str("target datalayout = \"");
            out.push_str(target.datalayout());
            out.push_str("\"\n");
            saw_datalayout = true;
        } else if trimmed.starts_with("target triple = ") {
            out.push_str("target triple = \"");
            out.push_str(target.triple());
            out.push_str("\"\n");
            saw_triple = true;
        } else if trimmed.starts_with("attributes #0 = {") {
            out.push_str("attributes #0 = { ");
            out.push_str(target.fn_attr_group_body());
            out.push_str(" }\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }

    if !saw_datalayout || !saw_triple {
        let mut prefix = String::new();
        if !saw_datalayout {
            prefix.push_str(&format!(
                "target datalayout = \"{}\"\n",
                target.datalayout()
            ));
        }
        if !saw_triple {
            prefix.push_str(&format!("target triple = \"{}\"\n", target.triple()));
        }
        prefix.push('\n');
        prefix.push_str(&out);
        return prefix;
    }

    out
}

/// Builds the deterministic Clang command-line flag list (excluding `-x ir -` and `-o <out>`)
/// for compiling LLVM IR to `target` with the given options.
pub fn build_clang_args(options: &CrossCompileOptions, uses_libm: bool) -> Vec<String> {
    let opt = options.opt_level.min(3);
    let mut args = vec![
        format!("--target={}", options.target.triple()),
        format!("-O{opt}"),
        "-Wno-override-module".to_string(),
        "-fno-exceptions".to_string(),
        "-fno-unwind-tables".to_string(),
        "-fno-asynchronous-unwind-tables".to_string(),
    ];

    match options.target {
        Tier1Target::X86_64LinuxGnu | Tier1Target::X86_64LinuxMusl => {
            if matches!(
                options.kind,
                ReleaseArtifactKind::Object
                    | ReleaseArtifactKind::Bitcode
                    | ReleaseArtifactKind::SharedLib
            ) {
                args.push("-fPIC".to_string());
            }
        }
        Tier1Target::Aarch64LinuxGnu => {
            if matches!(
                options.kind,
                ReleaseArtifactKind::Object
                    | ReleaseArtifactKind::Bitcode
                    | ReleaseArtifactKind::SharedLib
            ) {
                args.push("-fPIC".to_string());
            }
        }
        Tier1Target::Aarch64AppleDarwin => {}
        Tier1Target::X86_64WindowsMsvc => {
            if options.reproducible {
                // Sets COFF TimeDateStamp = 0 so repeated builds are 100% bit-identical.
                args.push("-mno-incremental-linker-compatible".to_string());
            }
        }
        Tier1Target::Wasm32Simd128 => {
            args.push("-msimd128".to_string());
            args.push("-ffreestanding".to_string());
        }
        Tier1Target::Riscv64NoStd => {
            args.push("-ffreestanding".to_string());
        }
        Tier1Target::Thumbv7emNoStd => {
            args.push("-ffreestanding".to_string());
            args.push("-mfloat-abi=hard".to_string());
        }
    }

    // LTO flags
    if let Some(lto_flag) = options.lto.clang_flag() {
        args.push(lto_flag.to_string());
    }

    // Clang PGO flags (`-fprofile-generate` / `-fprofile-use=<profdata>`)
    args.extend(options.pgo.clang_args());

    // Artifact emission mode flags
    match options.kind {
        ReleaseArtifactKind::Object => {
            args.push("-c".to_string());
        }
        ReleaseArtifactKind::Assembly => {
            args.push("-S".to_string());
        }
        ReleaseArtifactKind::Bitcode => {
            if options.lto == LtoMode::Off {
                args.push("-emit-llvm".to_string());
            }
            args.push("-c".to_string());
        }
        ReleaseArtifactKind::SharedLib => {
            args.push("-shared".to_string());
            if uses_libm && !options.target.is_no_std() {
                args.push("-lm".to_string());
            }
        }
        ReleaseArtifactKind::Executable => {
            if uses_libm && !options.target.is_no_std() {
                args.push("-lm".to_string());
            }
        }
        ReleaseArtifactKind::LlvmIr => {}
    }

    args
}

/// Compiles already-retargeted LLVM 18 IR text via `crate::nir::detect_llvm_clang()` to `out_path`.
pub fn compile_target_artifact(
    llvm_ir: &str,
    options: &CrossCompileOptions,
    uses_libm: bool,
    out_path: &Path,
) -> Result<CompiledArtifact, MatrixError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                MatrixError::Io(format!(
                    "failed to create output directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
    }

    let t0 = Instant::now();
    if options.kind == ReleaseArtifactKind::LlvmIr {
        fs::write(out_path, llvm_ir).map_err(|e| {
            MatrixError::Io(format!(
                "failed to write LLVM IR `{}`: {e}",
                out_path.display()
            ))
        })?;
        let bytes = llvm_ir.as_bytes().to_vec();
        let blake3_hex = digest_to_hex(&blake3_256(&bytes));
        return Ok(CompiledArtifact {
            target: options.target,
            kind: options.kind,
            llvm_ir: llvm_ir.to_string(),
            bytes,
            blake3_hex,
            compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
            compiler: "builtin".to_string(),
            output_path: out_path.to_path_buf(),
        });
    }

    let compiler = detect_llvm_clang()?;
    let args = build_clang_args(options, uses_libm);

    let mut cmd = Command::new(&compiler);
    cmd.arg("-x")
        .arg("ir")
        .arg("-")
        .args(&args)
        .arg("-o")
        .arg(out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| MatrixError::Io(format!("failed to spawn `{compiler}`: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(llvm_ir.as_bytes()).map_err(|e| {
            MatrixError::Io(format!(
                "failed to write LLVM IR to `{compiler}` stdin: {e}"
            ))
        })?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| MatrixError::Io(format!("failed waiting on `{compiler}`: {e}")))?;

    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if !output.status.success() {
        return Err(MatrixError::CompilationFailed {
            tool: compiler,
            target: options.target.triple().to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    let bytes = fs::read(out_path).map_err(|e| {
        MatrixError::Io(format!(
            "failed to read compiled artifact `{}`: {e}",
            out_path.display()
        ))
    })?;
    let blake3_hex = digest_to_hex(&blake3_256(&bytes));

    Ok(CompiledArtifact {
        target: options.target,
        kind: options.kind,
        llvm_ir: llvm_ir.to_string(),
        bytes,
        blake3_hex,
        compile_ms,
        compiler,
        output_path: out_path.to_path_buf(),
    })
}

/// Lowers `module` to retargeted LLVM 18 IR (applying any PGO IR branch weights if configured)
/// and compiles it for `options.target` into `out_path`.
pub fn compile_module_for_target(
    module: &NirModule,
    options: &CrossCompileOptions,
    out_path: &Path,
) -> Result<CompiledArtifact, MatrixError> {
    let emit_main = options.kind == ReleaseArtifactKind::Executable;
    let retargeted = emit_retargeted_llvm_ir(
        module,
        options.target,
        &options.symbol_prefix,
        options.run_nir_opt,
        emit_main,
    )?;

    let final_ir = if let Some(ref prof) = options.pgo.ir_profile {
        crate::release_matrix::pgo::inject_branch_weights_llvm_ir(
            &retargeted.llvm_ir,
            prof,
            &options.symbol_prefix,
        )
        .llvm_ir
    } else {
        retargeted.llvm_ir
    };

    compile_target_artifact(&final_ir, options, retargeted.uses_libm, out_path)
}

/// End-to-end helper: parses, formally verifies, lowers `.noe` source to NIR, retargets LLVM IR,
/// and compiles to `out_path`.
pub fn compile_source_for_target(
    src: &str,
    options: &CrossCompileOptions,
    out_path: &Path,
) -> Result<CompiledArtifact, MatrixError> {
    let nir = lower_verified_source_to_nir(src)?;
    compile_module_for_target(&nir, options, out_path)
}
