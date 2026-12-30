//! Multi-Target LLVM 18 Specification & Compilation Flag Matrix.
//!
//! Encapsulates exact LLVM 18 target triples, Clang-matched `target datalayout`
//! strings (zero `-Woverride-module` warnings), artifact [`CrateType`] modes,
//! and backend tuning flags across:
//! - `x86_64-pc-linux-gnu` (native AVX-512 / `-march=native`)
//! - `aarch64-unknown-linux-gnu` (ARM64 NEON / FMA)
//! - `wasm32-unknown-unknown` (WebAssembly 32-bit + SIMD128)
//! - `x86_64-unknown-none-elf` (freestanding bare-metal `no_std`, zero unwind tables)

use std::fmt;

/// Supported native & cross-compilation LLVM 18 target triples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetTriple {
    /// Host / Linux x86-64 ELF (`x86_64-pc-linux-gnu`).
    X86_64Linux,
    /// Linux ARM64 / AArch64 (`aarch64-unknown-linux-gnu`).
    Aarch64Linux,
    /// WebAssembly 32-bit with 128-bit SIMD (`wasm32-unknown-unknown` + `+simd128`).
    Wasm32Simd128,
    /// Bare-metal freestanding x86-64 ELF (`x86_64-unknown-none-elf`, `no_std`).
    NoStdX86_64,
}

impl TargetTriple {
    /// Exact LLVM `target triple = "..."` string matching Ubuntu Clang 18.
    pub const fn triple_str(self) -> &'static str {
        match self {
            Self::X86_64Linux => "x86_64-pc-linux-gnu",
            Self::Aarch64Linux => "aarch64-unknown-linux-gnu",
            Self::Wasm32Simd128 => "wasm32-unknown-unknown",
            Self::NoStdX86_64 => "x86_64-unknown-none-elf",
        }
    }

    /// Exact LLVM 18 `target datalayout = "..."` string matching `clang-18` with
    /// zero `-Woverride-module` warnings.
    pub const fn datalayout_str(self) -> &'static str {
        match self {
            Self::X86_64Linux | Self::NoStdX86_64 => {
                "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
            }
            Self::Aarch64Linux => "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
            Self::Wasm32Simd128 => "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-n32:64-S128-ni:1:10:20",
        }
    }

    /// Pointer and `usize`/`size_t` width in bits (`64` on x86_64/aarch64, `32` on wasm32).
    pub const fn pointer_width_bits(self) -> u32 {
        match self {
            Self::Wasm32Simd128 => 32,
            Self::X86_64Linux | Self::Aarch64Linux | Self::NoStdX86_64 => 64,
        }
    }

    /// Pointer and `usize`/`size_t` width in bytes (`8` on 64-bit, `4` on wasm32).
    pub const fn pointer_width_bytes(self) -> u32 {
        self.pointer_width_bits() / 8
    }

    /// LLVM integer type string representing `usize` / `size_t` on this target.
    pub const fn usize_llvm_ty(self) -> &'static str {
        match self {
            Self::Wasm32Simd128 => "i32",
            Self::X86_64Linux | Self::Aarch64Linux | Self::NoStdX86_64 => "i64",
        }
    }

    /// Returns `true` for freestanding bare-metal `no_std` targets.
    pub const fn is_no_std(self) -> bool {
        matches!(self, Self::NoStdX86_64)
    }

    /// Returns `true` for WebAssembly targets.
    pub const fn is_wasm32(self) -> bool {
        matches!(self, Self::Wasm32Simd128)
    }

    /// Returns `true` for AArch64 targets.
    pub const fn is_aarch64(self) -> bool {
        matches!(self, Self::Aarch64Linux)
    }

    /// Returns `true` for x86-64 targets (hosted or freestanding).
    pub const fn is_x86_64(self) -> bool {
        matches!(self, Self::X86_64Linux | Self::NoStdX86_64)
    }

    /// Parses a user-facing target name or triple string.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "x86_64" | "x86_64-linux" | "x86_64-pc-linux-gnu" | "x86_64-unknown-linux-gnu" => {
                Some(Self::X86_64Linux)
            }
            "aarch64"
            | "arm64"
            | "aarch64-linux"
            | "aarch64-linux-gnu"
            | "aarch64-unknown-linux-gnu" => Some(Self::Aarch64Linux),
            "wasm32" | "wasm" | "wasm32-simd128" | "wasm32-unknown-unknown" => {
                Some(Self::Wasm32Simd128)
            }
            "no_std" | "nostd" | "freestanding" | "x86_64-none" | "x86_64-unknown-none-elf" => {
                Some(Self::NoStdX86_64)
            }
            _ => None,
        }
    }
}

impl fmt::Display for TargetTriple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.triple_str())
    }
}

/// Output artifact kind produced by the Direct LLVM IR backend & linker driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CrateType {
    /// Standalone native executable linked with `@main`.
    Bin,
    /// Native C-ABI shared library (`.so`).
    Cdylib,
    /// Static archive (`.a`) packed via `ar rcs`.
    Staticlib,
    /// Relocatable object file (`.o`).
    Obj,
    /// Target assembly source (`.s`).
    Asm,
    /// Raw textual LLVM 18 opaque-pointer IR (`.ll`).
    LlvmIr,
}

impl CrateType {
    /// Canonical lowercase CLI name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bin => "bin",
            Self::Cdylib => "cdylib",
            Self::Staticlib => "staticlib",
            Self::Obj => "obj",
            Self::Asm => "asm",
            Self::LlvmIr => "llvm-ir",
        }
    }

    /// Conventional file extension (without leading dot; empty for native executables).
    pub const fn default_extension(self) -> &'static str {
        match self {
            Self::Bin => "",
            Self::Cdylib => "so",
            Self::Staticlib => "a",
            Self::Obj => "o",
            Self::Asm => "s",
            Self::LlvmIr => "ll",
        }
    }

    /// Parses a user-facing crate/artifact type string.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bin" | "exe" | "executable" => Some(Self::Bin),
            "cdylib" | "so" | "dylib" | "shared" => Some(Self::Cdylib),
            "staticlib" | "a" | "static" => Some(Self::Staticlib),
            "obj" | "o" | "object" => Some(Self::Obj),
            "asm" | "s" | "assembly" => Some(Self::Asm),
            "llvm-ir" | "llvm" | "ir" | "ll" => Some(Self::LlvmIr),
            _ => None,
        }
    }
}

impl fmt::Display for CrateType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Complete codegen & target-tuning specification for the Direct LLVM IR backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpec {
    pub triple: TargetTriple,
    /// LLVM optimization level (`0`..=`3`, default `3`).
    pub opt_level: u8,
    /// Pass `-march=native` when targeting the host x86-64 CPU (enables AVX-512/FMA3/BMI2).
    pub march_native: bool,
    /// Optional LLVM `"prefer-vector-width"` function attribute (e.g. `Some(512)` on AVX-512 hosts).
    pub prefer_vector_width: Option<u16>,
    /// Enable freestanding bare-metal compilation (`-ffreestanding -fno-unwind-tables`).
    pub freestanding: bool,
}

impl Default for TargetSpec {
    fn default() -> Self {
        Self::host()
    }
}

impl TargetSpec {
    /// Native host target specification (`x86_64-pc-linux-gnu` with `-O3 -march=native` & 512-bit SIMD).
    pub fn host() -> Self {
        if cfg!(target_arch = "aarch64") {
            Self::aarch64_linux()
        } else {
            Self::x86_64_linux()
        }
    }

    /// Creates the default specification for any [`TargetTriple`].
    pub fn for_triple(triple: TargetTriple) -> Self {
        match triple {
            TargetTriple::X86_64Linux => Self::x86_64_linux(),
            TargetTriple::Aarch64Linux => Self::aarch64_linux(),
            TargetTriple::Wasm32Simd128 => Self::wasm32_simd128(),
            TargetTriple::NoStdX86_64 => Self::no_std_x86_64(),
        }
    }

    /// Linux x86-64 target tuned for host AVX-512 / FMA3 native performance.
    pub fn x86_64_linux() -> Self {
        let on_x86_host = cfg!(target_arch = "x86_64");
        Self {
            triple: TargetTriple::X86_64Linux,
            opt_level: 3,
            march_native: on_x86_host,
            prefer_vector_width: if on_x86_host { Some(512) } else { None },
            freestanding: false,
        }
    }

    /// Linux AArch64 target (ARMv8 NEON + hardware FMA).
    pub fn aarch64_linux() -> Self {
        Self {
            triple: TargetTriple::Aarch64Linux,
            opt_level: 3,
            march_native: false,
            prefer_vector_width: None,
            freestanding: false,
        }
    }

    /// WebAssembly 32-bit target with 128-bit SIMD (`+simd128`).
    pub fn wasm32_simd128() -> Self {
        Self {
            triple: TargetTriple::Wasm32Simd128,
            opt_level: 3,
            march_native: false,
            prefer_vector_width: None,
            freestanding: true,
        }
    }

    /// Bare-metal freestanding x86-64 ELF (`no_std`, zero unwind tables).
    pub fn no_std_x86_64() -> Self {
        Self {
            triple: TargetTriple::NoStdX86_64,
            opt_level: 3,
            march_native: false,
            prefer_vector_width: None,
            freestanding: true,
        }
    }

    /// Returns `true` when the target is guaranteed to lower `@llvm.fma.*` to a
    /// hardware FMA instruction without emitting a libm `fmaf`/`fma` call.
    pub fn has_hardware_fma(&self) -> bool {
        match self.triple {
            TargetTriple::Aarch64Linux => true,
            TargetTriple::X86_64Linux => self.march_native && cfg!(target_arch = "x86_64"),
            TargetTriple::Wasm32Simd128 | TargetTriple::NoStdX86_64 => false,
        }
    }

    /// Returns `true` when narrow-lane strip-mining should target 512-bit vectors (64×u8 / 32×u16).
    pub fn prefers_512_bit(&self) -> bool {
        self.prefer_vector_width == Some(512)
    }

    /// Formats the LLVM IR function attribute group body (`attributes #0 = { ... }`).
    pub fn fn_attr_group_body(&self) -> String {
        let mut attrs: Vec<String> = vec![
            "nounwind".to_string(),
            "\"no-trapping-math\"=\"true\"".to_string(),
        ];
        if let Some(width) = self.prefer_vector_width {
            attrs.push(format!("\"prefer-vector-width\"=\"{width}\""));
        }
        if self.triple == TargetTriple::Wasm32Simd128 {
            attrs.push("\"target-features\"=\"+simd128\"".to_string());
        }
        attrs.join(" ")
    }

    /// Builds the `clang-18` command-line arguments (excluding `-x ir <in>` and `-o <out>`).
    pub fn clang_args(&self, crate_type: CrateType, needs_libm: bool) -> Vec<String> {
        let opt = self.opt_level.min(3);
        let mut args = vec![
            format!("--target={}", self.triple.triple_str()),
            format!("-O{opt}"),
            "-fno-unwind-tables".to_string(),
            "-fno-asynchronous-unwind-tables".to_string(),
        ];

        match self.triple {
            TargetTriple::X86_64Linux => {
                if self.march_native {
                    args.push("-march=native".to_string());
                }
                if let Some(w) = self.prefer_vector_width {
                    args.push(format!("-mprefer-vector-width={w}"));
                }
            }
            TargetTriple::Aarch64Linux => {}
            TargetTriple::Wasm32Simd128 => {
                args.push("-msimd128".to_string());
            }
            TargetTriple::NoStdX86_64 => {
                args.push("-ffreestanding".to_string());
            }
        }

        if self.freestanding && self.triple != TargetTriple::NoStdX86_64 {
            args.push("-ffreestanding".to_string());
        }

        match crate_type {
            CrateType::Bin => {
                if needs_libm && !self.triple.is_no_std() {
                    args.push("-lm".to_string());
                }
            }
            CrateType::Cdylib => {
                args.push("-fPIC".to_string());
                args.push("-shared".to_string());
                if needs_libm && !self.triple.is_no_std() {
                    args.push("-lm".to_string());
                }
            }
            CrateType::Staticlib | CrateType::Obj => {
                if self.triple == TargetTriple::X86_64Linux
                    || self.triple == TargetTriple::Aarch64Linux
                {
                    args.push("-fPIC".to_string());
                }
                args.push("-c".to_string());
            }
            CrateType::Asm => {
                args.push("-S".to_string());
            }
            CrateType::LlvmIr => {}
        }

        args
    }
}
