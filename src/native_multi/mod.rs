//! Zero-LLVM Multi-Arch Native Backends (`noesis::native_multi`).
//!
//! Compiles formally verified `!N3` / `!N2` modules directly into standalone native OS
//! binaries with **zero LLVM, zero Clang, zero GCC, and zero external linkers**:
//! - `LinuxX64`     -> Linux x86_64 AVX-512 ELF64 `.so` (self-hosted pure-`!N2` compiler)
//! - `LinuxAarch64` -> Linux ARM64 NEON ELF64 `.so`
//! - `MacOsArm64`   -> macOS Apple Silicon ARM64 NEON Mach-O `.dylib`
//! - `MacOsX64`     -> macOS Intel x86_64 Mach-O `.dylib`
//! - `WindowsX64`   -> Windows x86_64 PE32+ `.dll` / `.exe` (with Win64 -> SysV thunks)
//! - `WindowsArm64` -> Windows ARM64 NEON PE32+ `.dll` / `.exe`

pub mod aarch64;
pub mod elf64_emit;
pub mod macho_emit;
pub mod pe_emit;

use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::jit::lower::compile_nir_to_raw_x86_64;
use crate::native_multi::aarch64::{compile_n2_aarch64, CompiledSymbol};
use crate::native_multi::elf64_emit::{
    emit_elf64_executable, emit_elf64_shared_lib, EM_AARCH64, EM_X86_64,
};
use crate::native_multi::macho_emit::{emit_macho64_dylib, CPU_TYPE_ARM64, CPU_TYPE_X86_64};
use crate::native_multi::pe_emit::{
    emit_pe32plus, IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_ARM64,
};
use crate::nir::lower_n2_module;
use crate::sys::frontend::n3::{is_n3_source, lower_n3_to_n2};
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Supported Zero-LLVM direct native targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeTarget {
    LinuxX64,
    LinuxAarch64,
    MacOsArm64,
    MacOsX64,
    WindowsX64,
    WindowsArm64,
}

impl NativeTarget {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "x86_64" | "x64" | "x86_64-linux" | "linux-x64" | "x86_64-unknown-linux-gnu" => {
                Some(Self::LinuxX64)
            }
            "aarch64" | "arm64" | "aarch64-linux" | "linux-arm64" | "aarch64-unknown-linux-gnu" => {
                Some(Self::LinuxAarch64)
            }
            "aarch64-macos" | "macos-arm64" | "darwin-arm64" | "aarch64-apple-darwin" => {
                Some(Self::MacOsArm64)
            }
            "x86_64-macos" | "macos-x64" | "darwin-x64" | "x86_64-apple-darwin" => {
                Some(Self::MacOsX64)
            }
            "x86_64-windows" | "windows-x64" | "win64" | "x86_64-pc-windows-msvc" => {
                Some(Self::WindowsX64)
            }
            "aarch64-windows" | "windows-arm64" | "win-arm64" | "aarch64-pc-windows-msvc" => {
                Some(Self::WindowsArm64)
            }
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::LinuxX64 => "x86_64-unknown-linux-gnu",
            Self::LinuxAarch64 => "aarch64-unknown-linux-gnu",
            Self::MacOsArm64 => "aarch64-apple-darwin",
            Self::MacOsX64 => "x86_64-apple-darwin",
            Self::WindowsX64 => "x86_64-pc-windows-msvc",
            Self::WindowsArm64 => "aarch64-pc-windows-msvc",
        }
    }

    pub const fn format_label(self, kind: NativeOutputKind) -> &'static str {
        match (self, kind) {
            (Self::LinuxX64 | Self::LinuxAarch64, NativeOutputKind::SharedLib) => "ELF64 .so",
            (Self::LinuxX64 | Self::LinuxAarch64, NativeOutputKind::Executable) => {
                "ELF64 executable"
            }
            (Self::MacOsArm64 | Self::MacOsX64, _) => "Mach-O 64 .dylib",
            (Self::WindowsX64 | Self::WindowsArm64, NativeOutputKind::SharedLib) => "PE32+ .dll",
            (Self::WindowsX64 | Self::WindowsArm64, NativeOutputKind::Executable) => "PE32+ .exe",
        }
    }

    pub const fn default_extension(self, kind: NativeOutputKind) -> &'static str {
        match (self, kind) {
            (Self::LinuxX64 | Self::LinuxAarch64, NativeOutputKind::SharedLib) => "so",
            (Self::LinuxX64 | Self::LinuxAarch64, NativeOutputKind::Executable) => "",
            (Self::MacOsArm64 | Self::MacOsX64, _) => "dylib",
            (Self::WindowsX64 | Self::WindowsArm64, NativeOutputKind::SharedLib) => "dll",
            (Self::WindowsX64 | Self::WindowsArm64, NativeOutputKind::Executable) => "exe",
        }
    }
}

/// Output artifact kind for Zero-LLVM native emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeOutputKind {
    SharedLib,
    Executable,
}

/// Telemetry & layout summary produced by [`compile_zero_llvm_target`].
#[derive(Debug, Clone)]
pub struct NativeBuildReport {
    pub target: NativeTarget,
    pub kind: NativeOutputKind,
    pub total_bytes: usize,
    pub text_file_offset: usize,
    pub text_size: usize,
    pub neon_insts: usize,
    pub compile_us: u64,
    pub exported_symbols: Vec<(String, usize)>,
}

impl NativeBuildReport {
    pub fn symbol_offset(&self, raw_fn_name: &str) -> Option<usize> {
        let suffixed = format!("noesis_{raw_fn_name}");
        let macho = format!("_noesis_{raw_fn_name}");
        self.exported_symbols
            .iter()
            .find(|(n, _)| n == raw_fn_name || n == &suffixed || n == &macho)
            .map(|(_, off)| *off)
    }
}

/// Compiles `!N3` or `!N2` source directly into a native OS binary (`ELF64`, `Mach-O 64`,
/// or `PE32+`) on ANY host without LLVM, Clang, or external linkers, writing to `out_path`.
pub fn compile_zero_llvm_target(
    src: &str,
    target: NativeTarget,
    kind: NativeOutputKind,
    out_path: &Path,
) -> Result<NativeBuildReport, String> {
    let t0 = Instant::now();
    let n2_src = if is_n3_source(src) {
        lower_n3_to_n2(src).map_err(|e| e.to_string())?
    } else {
        src.to_string()
    };

    // Linux x86_64 uses the 4-stage self-hosted pure-`!N2` AVX-512 compiler on x86_64 Linux,
    // and falls back cleanly to portable raw x86_64 + ELF64 emitter on other hosts!
    if target == NativeTarget::LinuxX64 && kind == NativeOutputKind::SharedLib {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let (so_bytes, compile_us) =
                crate::selfhost::native::compile_n2_zero_llvm_so(&n2_src, out_path)
                    .map_err(|e| e.to_string())?;
            return Ok(NativeBuildReport {
                target,
                kind,
                total_bytes: so_bytes,
                text_file_offset: 0,
                text_size: 0,
                neon_insts: 0,
                compile_us,
                exported_symbols: Vec::new(),
            });
        }
    }

    let file_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("noesis_module");

    let (emitted, neon_insts) = match target {
        NativeTarget::LinuxAarch64 => {
            let compiled = compile_n2_aarch64(&n2_src)?;
            let bin = match kind {
                NativeOutputKind::Executable => emit_elf64_executable(
                    EM_AARCH64,
                    &compiled.code,
                    &compiled.rodata,
                    &compiled.symbols,
                )?,
                NativeOutputKind::SharedLib => emit_elf64_shared_lib(
                    EM_AARCH64,
                    &compiled.code,
                    &compiled.rodata,
                    &compiled.symbols,
                    "noesis",
                ),
            };
            (bin, compiled.neon_insts)
        }
        NativeTarget::MacOsArm64 => {
            let compiled = compile_n2_aarch64(&n2_src)?;
            let install_name = format!("@rpath/{file_name}");
            let bin = emit_macho64_dylib(
                CPU_TYPE_ARM64,
                &install_name,
                &compiled.code,
                &compiled.rodata,
                &compiled.symbols,
                "noesis",
            );
            (bin, compiled.neon_insts)
        }
        NativeTarget::WindowsArm64 => {
            let compiled = compile_n2_aarch64(&n2_src)?;
            let bin = emit_pe32plus(
                IMAGE_FILE_MACHINE_ARM64,
                kind == NativeOutputKind::SharedLib,
                file_name,
                &compiled.code,
                &compiled.rodata,
                &compiled.symbols,
                "noesis",
            );
            (bin, compiled.neon_insts)
        }
        NativeTarget::LinuxX64 | NativeTarget::MacOsX64 | NativeTarget::WindowsX64 => {
            let sys_mod = parse_sys_noe(&n2_src).map_err(|e| e.to_string())?;
            verify_sys_module(&sys_mod).map_err(|e| e.to_string())?;
            let nir_mod = lower_n2_module(&sys_mod)?;
            let raw_x64 = compile_nir_to_raw_x86_64(&nir_mod)?;
            let syms: Vec<CompiledSymbol> = raw_x64
                .functions
                .into_iter()
                .map(|(name, offset, size)| CompiledSymbol { name, offset, size })
                .collect();
            let bin = match target {
                NativeTarget::LinuxX64 => match kind {
                    NativeOutputKind::Executable => {
                        emit_elf64_executable(EM_X86_64, &raw_x64.code, &raw_x64.rodata, &syms)?
                    }
                    NativeOutputKind::SharedLib => emit_elf64_shared_lib(
                        EM_X86_64,
                        &raw_x64.code,
                        &raw_x64.rodata,
                        &syms,
                        "noesis",
                    ),
                },
                NativeTarget::MacOsX64 => {
                    let install_name = format!("@rpath/{file_name}");
                    emit_macho64_dylib(
                        CPU_TYPE_X86_64,
                        &install_name,
                        &raw_x64.code,
                        &raw_x64.rodata,
                        &syms,
                        "noesis",
                    )
                }
                NativeTarget::WindowsX64 => emit_pe32plus(
                    IMAGE_FILE_MACHINE_AMD64,
                    kind == NativeOutputKind::SharedLib,
                    file_name,
                    &raw_x64.code,
                    &raw_x64.rodata,
                    &syms,
                    "noesis",
                ),
                _ => unreachable!(),
            };
            (bin, 0)
        }
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create `{}`: {e}", parent.display()))?;
        }
    }
    fs::write(out_path, &emitted.bytes)
        .map_err(|e| format!("write `{}`: {e}", out_path.display()))?;
    #[cfg(unix)]
    if kind == NativeOutputKind::Executable
        && matches!(target, NativeTarget::LinuxX64 | NativeTarget::LinuxAarch64)
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(out_path, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("chmod +x `{}`: {e}", out_path.display()))?;
    }

    Ok(NativeBuildReport {
        target,
        kind,
        total_bytes: emitted.bytes.len(),
        text_file_offset: emitted.text_file_offset,
        text_size: emitted.text_size,
        neon_insts,
        compile_us: t0.elapsed().as_micros() as u64,
        exported_symbols: emitted.exported_symbols,
    })
}
