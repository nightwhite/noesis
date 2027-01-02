//! Zero-LLVM Multi-Arch Native Backends (`noesis::native_multi`).
//!
//! Compiles formally verified `!N3` / `!N2` modules directly into standalone native OS
//! binaries with **zero LLVM, zero Clang, zero GCC, and zero external linkers**:
//! - `LinuxX64`     -> Linux x86_64 ELF64 executable or `.so` (self-hosted pure-`!N2` compiler for the Linux x64 shared library)
//! - `LinuxAarch64` -> Linux ARM64 NEON ELF64 executable or `.so`
//! - `MacOsArm64`   -> macOS Apple Silicon ARM64 NEON Mach-O `.dylib`
//! - `MacOsX64`     -> macOS Intel x86_64 Mach-O `.dylib`
//! - `WindowsX64`   -> Windows x86_64 PE32+ `.dll` (with Win64 -> SysV thunks)
//! - `WindowsArm64` -> Windows ARM64 NEON PE32+ `.dll`

pub mod aarch64;
pub mod elf64_emit;
pub mod macho_emit;
pub mod pe_emit;

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::incremental::normalize_source_for_early_cutoff;
use crate::jit::lower::compile_nir_to_raw_x86_64;
use crate::lockpkg::{cache_disabled_by_env, default_cache_dir};
use crate::native_multi::aarch64::{compile_n2_aarch64, CompiledSymbol};
use crate::native_multi::elf64_emit::{
    emit_elf64_executable, emit_elf64_executable_with_status, emit_elf64_shared_lib, X64ExitStatus,
    EM_AARCH64, EM_X86_64,
};
use crate::native_multi::macho_emit::{emit_macho64_dylib, CPU_TYPE_ARM64, CPU_TYPE_X86_64};
use crate::native_multi::pe_emit::{
    emit_pe32plus, IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_ARM64,
};
use crate::nir::{blake3_256, lower_n2_module};
use crate::selfhost::hex32;
use crate::selfhost::native::native_artifact_cache_key;
use crate::sys::frontend::n3::{is_n3_source, lower_n3_to_n2};
use crate::sys::{parse_sys_noe, verify_sys_module, ScalarType, SysModule, SysType};

static MULTI_CACHE_SEQ: AtomicU64 = AtomicU64::new(0);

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

    /// Check the requested artifact kind before consulting the cache or writing any output.
    pub fn validate_output(self, kind: NativeOutputKind) -> Result<(), String> {
        match (self, kind) {
            (_, NativeOutputKind::SharedLib)
            | (Self::LinuxX64 | Self::LinuxAarch64, NativeOutputKind::Executable) => Ok(()),
            (_, NativeOutputKind::Executable) => Err(format!(
                "native target `{}` does not support crate type `bin` (cdylib only)",
                self.name()
            )),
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

/// Telemetry & layout summary produced by [`compile_zero_llvm_target`] and
/// [`compile_zero_llvm_target_with_cache`].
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
    /// `true` when the Stage-2 pure-`!N2` native compiler was loaded from persistent disk cache
    /// (or process-wide static cache), skipping Stage-0 JIT bootstrap.
    pub stage2_cache_hit: bool,
    /// `true` when the verified native binary was served directly from the content-addressed
    /// disk artifact cache (BLAKE3 early-cutoff on comment/whitespace edits).
    pub artifact_cache_hit: bool,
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

struct CachedMultiMeta {
    text_file_offset: usize,
    text_size: usize,
    neon_insts: usize,
    exported_symbols: Vec<(String, usize)>,
}

fn has_valid_target_magic(target: NativeTarget, bytes: &[u8]) -> bool {
    match target {
        NativeTarget::LinuxX64 | NativeTarget::LinuxAarch64 => {
            bytes.len() >= 4 && &bytes[..4] == b"\x7fELF"
        }
        NativeTarget::MacOsArm64 | NativeTarget::MacOsX64 => {
            bytes.len() >= 4 && bytes[..4] == [0xcf, 0xfa, 0xed, 0xfe]
        }
        NativeTarget::WindowsX64 | NativeTarget::WindowsArm64 => {
            bytes.len() >= 2 && &bytes[..2] == b"MZ"
        }
    }
}

fn multi_entry_digest(bin_bytes: &[u8], meta_bytes: &[u8]) -> String {
    let mut buf = Vec::with_capacity(bin_bytes.len() + 1 + meta_bytes.len());
    buf.extend_from_slice(bin_bytes);
    buf.push(0);
    buf.extend_from_slice(meta_bytes);
    hex32(&blake3_256(&buf))
}

fn serialize_multi_meta(meta: &CachedMultiMeta) -> String {
    let mut out = format!(
        "text_file_offset={}\ntext_size={}\nneon_insts={}\n",
        meta.text_file_offset, meta.text_size, meta.neon_insts
    );
    for (name, off) in &meta.exported_symbols {
        // Prefixes can contain LF/CR; don't let a symbol become another metadata line.
        if name.contains(['\n', '\r']) {
            let hex = crate::incremental::registry::encode_hex(name.as_bytes());
            out.push_str(&format!("sym_hex={off}:{hex}\n"));
        } else {
            out.push_str(&format!("sym={off}:{name}\n"));
        }
    }
    out
}

fn parse_multi_meta(text: &str) -> Option<CachedMultiMeta> {
    let mut text_file_offset = None;
    let mut text_size = None;
    let mut neon_insts = None;
    let mut exported_symbols = Vec::new();
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("text_file_offset=") {
            text_file_offset = v.parse().ok();
        } else if let Some(v) = line.strip_prefix("text_size=") {
            text_size = v.parse().ok();
        } else if let Some(v) = line.strip_prefix("neon_insts=") {
            neon_insts = v.parse().ok();
        } else if let Some(v) = line.strip_prefix("sym=") {
            let (off_str, name) = v.split_once(':')?;
            let off: usize = off_str.parse().ok()?;
            exported_symbols.push((name.to_string(), off));
        } else if let Some(v) = line.strip_prefix("sym_hex=") {
            let (off, hex) = v.split_once(':')?;
            let name =
                String::from_utf8(crate::incremental::registry::decode_hex(hex).ok()?).ok()?;
            exported_symbols.push((name, off.parse().ok()?));
        } else if !line.is_empty() {
            return None;
        }
    }
    Some(CachedMultiMeta {
        text_file_offset: text_file_offset?,
        text_size: text_size?,
        neon_insts: neon_insts?,
        exported_symbols,
    })
}

fn read_cached_multi_verified(
    dir: &Path,
    stem: &str,
    target: NativeTarget,
) -> Option<(Vec<u8>, CachedMultiMeta)> {
    let bin_path = dir.join(format!("{stem}.bin"));
    let meta_path = dir.join(format!("{stem}.meta"));
    let b3_path = dir.join(format!("{stem}.b3"));
    let expected_b3 = fs::read_to_string(&b3_path).ok()?;
    let bin_bytes = fs::read(&bin_path).ok()?;
    if !has_valid_target_magic(target, &bin_bytes) {
        return None;
    }
    let meta_bytes = fs::read(&meta_path).ok()?;
    if multi_entry_digest(&bin_bytes, &meta_bytes) != expected_b3.trim() {
        return None;
    }
    let meta_str = std::str::from_utf8(&meta_bytes).ok()?;
    let meta = parse_multi_meta(meta_str)?;
    Some((bin_bytes, meta))
}

fn write_cached_multi_atomic(
    dir: &Path,
    stem: &str,
    target: NativeTarget,
    bin_bytes: &[u8],
    meta: &CachedMultiMeta,
) {
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    let meta_text = serialize_multi_meta(meta);
    let meta_bytes = meta_text.as_bytes();
    let digest = multi_entry_digest(bin_bytes, meta_bytes);

    let bin_path = dir.join(format!("{stem}.bin"));
    let meta_path = dir.join(format!("{stem}.meta"));
    let b3_path = dir.join(format!("{stem}.b3"));

    // Skip writing if an already-valid, digest-matching entry is present on disk.
    if let Ok(existing_b3) = fs::read_to_string(&b3_path) {
        if existing_b3.trim() == digest {
            if let (Ok(existing_bin), Ok(existing_meta)) =
                (fs::read(&bin_path), fs::read(&meta_path))
            {
                if has_valid_target_magic(target, &existing_bin)
                    && multi_entry_digest(&existing_bin, &existing_meta) == digest
                {
                    return;
                }
            }
        }
    }

    let seq = MULTI_CACHE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_bin = dir.join(format!("{stem}.bin.tmp.{pid}.{seq}"));
    let tmp_meta = dir.join(format!("{stem}.meta.tmp.{pid}.{seq}"));
    let tmp_b3 = dir.join(format!("{stem}.b3.tmp.{pid}.{seq}"));

    if fs::write(&tmp_bin, bin_bytes).is_err()
        || fs::write(&tmp_meta, meta_bytes).is_err()
        || fs::write(&tmp_b3, digest.as_bytes()).is_err()
    {
        let _ = fs::remove_file(&tmp_bin);
        let _ = fs::remove_file(&tmp_meta);
        let _ = fs::remove_file(&tmp_b3);
        return;
    }
    if fs::rename(&tmp_bin, &bin_path).is_err() {
        let _ = fs::remove_file(&tmp_bin);
        let _ = fs::remove_file(&tmp_meta);
        let _ = fs::remove_file(&tmp_b3);
        return;
    }
    if fs::rename(&tmp_meta, &meta_path).is_err() {
        let _ = fs::remove_file(&tmp_meta);
        let _ = fs::remove_file(&tmp_b3);
        return;
    }
    if fs::rename(&tmp_b3, &b3_path).is_err() {
        let _ = fs::remove_file(&tmp_b3);
    }
}

fn write_output_bytes(
    out_path: &Path,
    bytes: &[u8],
    target: NativeTarget,
    kind: NativeOutputKind,
) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create `{}`: {e}", parent.display()))?;
        }
    }
    fs::write(out_path, bytes).map_err(|e| format!("write `{}`: {e}", out_path.display()))?;
    #[cfg(unix)]
    if kind == NativeOutputKind::Executable
        && matches!(target, NativeTarget::LinuxX64 | NativeTarget::LinuxAarch64)
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(out_path, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("chmod +x `{}`: {e}", out_path.display()))?;
    }
    #[cfg(not(unix))]
    let _ = (target, kind);
    Ok(())
}

/// Classify the process entry of a verified Linux x86-64 executable, not an ordinary export.
fn linux_x64_entry_status(module: &SysModule) -> Result<X64ExitStatus, String> {
    let main = module
        .functions
        .iter()
        .find(|f| f.name == "main")
        .ok_or_else(|| {
            "cannot emit standalone Linux x86-64 executable: no `main` function defined in module"
                .to_string()
        })?;
    if !main.params.is_empty() {
        return Err(format!(
            "`fn main` must take 0 parameters for a standalone Linux x86-64 executable (found {})",
            main.params.len()
        ));
    }
    match &main.ret_type {
        SysType::Void => Ok(X64ExitStatus::Zero),
        SysType::Scalar(s) if s.is_integer() || *s == ScalarType::Bool => Ok(X64ExitStatus::FromMain),
        other => Err(format!(
            "`fn main` return type `{}` cannot be converted to an executable exit code; expected void, an integer, or bool",
            other.display_name()
        )),
    }
}

// Use the same checked ELF symbol table for both portable Linux targets.
fn emit_portable_linux_cdylib(
    machine: u16,
    code: &[u8],
    rodata: &[u8],
    symbols: &[CompiledSymbol],
    prefix: &str,
) -> Result<elf64_emit::EmittedBinary, String> {
    check_elf_dynstr_size(prefix.len(), symbols.iter().map(|s| s.name.len()))?;
    Ok(emit_elf64_shared_lib(
        machine, code, rodata, symbols, prefix,
    ))
}

// ELF64 st_name is a 32-bit byte offset, even on 64-bit hosts.
fn check_elf_dynstr_size(
    prefix_len: usize,
    mut name_lens: impl Iterator<Item = usize>,
) -> Result<(), String> {
    let overhead = u32::try_from(prefix_len)
        .ok()
        .and_then(|n| n.checked_add(if n == 0 { 1 } else { 2 })); // NUL and optional '_'
    name_lens
        .try_fold(1u32, |size, len| {
            size.checked_add(overhead?)?
                .checked_add(u32::try_from(len).ok()?)
        })
        .map(|_| ())
        .ok_or_else(|| "ELF dynamic string table exceeds 32-bit offsets".to_string())
}

/// Compiles `!N3` or `!N2` source directly into a native OS binary (`ELF64`, `Mach-O 64`,
/// or `PE32+`) on ANY host without LLVM, Clang, or external linkers, writing to `out_path`.
///
/// Uses the default persistent cache directory unless `NOESIS_NO_CACHE` is set.
pub fn compile_zero_llvm_target(
    src: &str,
    target: NativeTarget,
    kind: NativeOutputKind,
    out_path: &Path,
) -> Result<NativeBuildReport, String> {
    compile_zero_llvm_target_with_cache(src, target, kind, out_path, None, !cache_disabled_by_env())
}

/// Compiles `!N3` or `!N2` source directly into a native OS binary (`ELF64`, `Mach-O 64`,
/// or `PE32+`) on ANY host without LLVM, Clang, or external linkers, writing to `out_path`,
/// with explicit persistent cache control (`cache_dir`, `use_cache`).
pub fn compile_zero_llvm_target_with_cache(
    src: &str,
    target: NativeTarget,
    kind: NativeOutputKind,
    out_path: &Path,
    cache_dir: Option<&Path>,
    use_cache: bool,
) -> Result<NativeBuildReport, String> {
    compile_zero_llvm_target_with_cache_and_prefix(
        src, target, kind, out_path, cache_dir, use_cache, "noesis",
    )
}

/// Emits a Linux x86-64 ELF shared library with the requested export names:
/// `<prefix>_<function>`, or bare function names for an empty prefix. Cache control
/// is the same as in [`compile_zero_llvm_target_with_cache`].
pub fn compile_linux_x64_cdylib_with_prefix(
    src: &str,
    out_path: &Path,
    cache_dir: Option<&Path>,
    use_cache: bool,
    prefix: &str,
) -> Result<NativeBuildReport, String> {
    compile_zero_llvm_target_with_cache_and_prefix(
        src,
        NativeTarget::LinuxX64,
        NativeOutputKind::SharedLib,
        out_path,
        cache_dir,
        use_cache,
        prefix,
    )
}

/// Emits a Linux AArch64 ELF shared library with the same export naming and cache
/// controls as [`compile_linux_x64_cdylib_with_prefix`]. For exact names and
/// offsets, including custom prefixes or ambiguous source names, use
/// [`NativeBuildReport::exported_symbols`].
pub fn compile_linux_aarch64_cdylib_with_prefix(
    src: &str,
    out_path: &Path,
    cache_dir: Option<&Path>,
    use_cache: bool,
    prefix: &str,
) -> Result<NativeBuildReport, String> {
    compile_zero_llvm_target_with_cache_and_prefix(
        src,
        NativeTarget::LinuxAarch64,
        NativeOutputKind::SharedLib,
        out_path,
        cache_dir,
        use_cache,
        prefix,
    )
}

// The portable recipes are independent of the self-hosted Stage-2 compiler key.
fn portable_native_artifact_cache_key(
    target: NativeTarget,
    kind: NativeOutputKind,
    embed_name: &str,
    prefix: &str,
    canon_src: &str,
) -> String {
    let compiler_key = match (target, kind) {
        // Artifacts from the old untyped x64 entry must not be reused.
        (NativeTarget::LinuxX64, NativeOutputKind::Executable) => "native-multi-elf64-x64-bin-v2",
        // Portable Linux x86-64 shared ELF explicitly declares a non-executable stack in v3.
        (NativeTarget::LinuxX64, NativeOutputKind::SharedLib) => "native-multi-elf64-x64-shared-v3",
        // Default AArch64 bytes still use v2; non-default prefixes have distinct keys.
        (NativeTarget::LinuxAarch64, NativeOutputKind::SharedLib) => "native-multi-elf64-shared-v2",
        _ => "native-multi-v1",
    };
    native_artifact_cache_key(compiler_key, target, kind, embed_name, prefix, canon_src)
}

fn compile_zero_llvm_target_with_cache_and_prefix(
    src: &str,
    target: NativeTarget,
    kind: NativeOutputKind,
    out_path: &Path,
    cache_dir: Option<&Path>,
    use_cache: bool,
    prefix: &str,
) -> Result<NativeBuildReport, String> {
    target.validate_output(kind)?;
    if prefix.as_bytes().contains(&0) {
        return Err("ELF symbol prefixes cannot contain NUL".to_string());
    }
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
            let report = crate::selfhost::native::compile_n2_zero_llvm_so_with_cache_and_prefix(
                &n2_src, out_path, cache_dir, use_cache, prefix,
            )
            .map_err(|e| e.to_string())?;
            return Ok(NativeBuildReport {
                target,
                kind,
                total_bytes: report.so_bytes,
                text_file_offset: 0,
                text_size: 0,
                neon_insts: 0,
                compile_us: report.compile_us,
                exported_symbols: Vec::new(),
                stage2_cache_hit: report.stage2_cache_hit,
                artifact_cache_hit: report.artifact_cache_hit,
            });
        }
    }

    let file_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("noesis_module");

    // Mach-O (`@rpath/<file_name>`) and PE32+ (export table DLL name) embed `file_name` in headers.
    let embed_name = match target {
        NativeTarget::LinuxX64 | NativeTarget::LinuxAarch64 => "",
        NativeTarget::MacOsArm64
        | NativeTarget::MacOsX64
        | NativeTarget::WindowsX64
        | NativeTarget::WindowsArm64 => file_name,
    };

    let cache_lookup = if use_cache {
        let resolved_root = cache_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(default_cache_dir);
        let art_dir = resolved_root.join("native_artifacts");
        let canon_src = normalize_source_for_early_cutoff(&n2_src);
        let art_key =
            portable_native_artifact_cache_key(target, kind, embed_name, prefix, &canon_src);
        if let Some((cached_bytes, meta)) = read_cached_multi_verified(&art_dir, &art_key, target) {
            write_output_bytes(out_path, &cached_bytes, target, kind)?;
            return Ok(NativeBuildReport {
                target,
                kind,
                total_bytes: cached_bytes.len(),
                text_file_offset: meta.text_file_offset,
                text_size: meta.text_size,
                neon_insts: meta.neon_insts,
                compile_us: t0.elapsed().as_micros() as u64,
                exported_symbols: meta.exported_symbols,
                stage2_cache_hit: false,
                artifact_cache_hit: true,
            });
        }
        Some((art_dir, art_key))
    } else {
        None
    };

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
                NativeOutputKind::SharedLib => emit_portable_linux_cdylib(
                    EM_AARCH64,
                    &compiled.code,
                    &compiled.rodata,
                    &compiled.symbols,
                    prefix,
                )?,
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
            let exit_status =
                if target == NativeTarget::LinuxX64 && kind == NativeOutputKind::Executable {
                    linux_x64_entry_status(&sys_mod)?
                } else {
                    X64ExitStatus::FromMain
                };
            let nir_mod = lower_n2_module(&sys_mod)?;
            let raw_x64 = compile_nir_to_raw_x86_64(&nir_mod)?;
            let syms: Vec<CompiledSymbol> = raw_x64
                .functions
                .into_iter()
                .map(|(name, offset, size)| CompiledSymbol { name, offset, size })
                .collect();
            let bin = match target {
                NativeTarget::LinuxX64 => match kind {
                    NativeOutputKind::Executable => emit_elf64_executable_with_status(
                        EM_X86_64,
                        &raw_x64.code,
                        &raw_x64.rodata,
                        &syms,
                        exit_status,
                    )?,
                    NativeOutputKind::SharedLib => emit_portable_linux_cdylib(
                        EM_X86_64,
                        &raw_x64.code,
                        &raw_x64.rodata,
                        &syms,
                        prefix,
                    )?,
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

    if let Some((art_dir, art_key)) = cache_lookup {
        let meta = CachedMultiMeta {
            text_file_offset: emitted.text_file_offset,
            text_size: emitted.text_size,
            neon_insts,
            exported_symbols: emitted.exported_symbols.clone(),
        };
        write_cached_multi_atomic(&art_dir, &art_key, target, &emitted.bytes, &meta);
    }
    write_output_bytes(out_path, &emitted.bytes, target, kind)?;

    Ok(NativeBuildReport {
        target,
        kind,
        total_bytes: emitted.bytes.len(),
        text_file_offset: emitted.text_file_offset,
        text_size: emitted.text_size,
        neon_insts,
        compile_us: t0.elapsed().as_micros() as u64,
        exported_symbols: emitted.exported_symbols,
        stage2_cache_hit: false,
        artifact_cache_hit: false,
    })
}

#[cfg(test)]
mod prefix_tests {
    use super::*;

    #[test]
    fn portable_x64_elf_dynamic_symbols_match_the_requested_prefix() {
        use crate::release_matrix::inspect::inspect_object;
        let symbols = ["answer", "other"].map(|name| CompiledSymbol {
            name: name.to_owned(),
            offset: 0,
            size: 1,
        });
        // Literal SysV hash buckets from libelf's elf_hash(name) % 3. The default
        // names collide; the other two cases exercise distinct buckets.
        for (prefix, names, buckets) in [
            ("noesis", ["noesis_answer", "noesis_other"], [2, 2]),
            ("acme", ["acme_answer", "acme_other"], [2, 0]),
            ("", ["answer", "other"], [2, 0]),
        ] {
            let bytes = emit_portable_linux_cdylib(EM_X86_64, &[0xc3], &[], &symbols, prefix)
                .unwrap()
                .bytes;
            // Inspect the actual ELF, not the emitter's exported_symbols report.
            assert_eq!(inspect_object(&bytes).unwrap().defined_symbols, names);

            // Follow PT_DYNAMIC, DT_HASH, DT_SYMTAB and DT_STRTAB as a loader
            // would. This portable image has p_vaddr == p_offset in its load.
            let u16_at =
                |i: usize| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()) as usize;
            let u32_at =
                |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
            let u64_at =
                |i: usize| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap()) as usize;
            let ph = (0..u16_at(56))
                .map(|i| u64_at(32) + i * u16_at(54))
                .find(|&ph| u32_at(ph) == 2)
                .unwrap();
            let dyn_off = u64_at(ph + 8);
            let tag = |id| {
                (dyn_off..dyn_off + u64_at(ph + 32))
                    .step_by(16)
                    .find(|&i| u64_at(i) == id)
                    .map(|i| u64_at(i + 8))
                    .unwrap()
            };
            let (hash, strings, syms, syment) = (tag(4), tag(5), tag(6), tag(11));
            assert_eq!(u32_at(hash), 3);
            assert_eq!(u32_at(hash + 4), 3);
            for (name, bucket) in names.into_iter().zip(buckets) {
                let mut idx = u32_at(hash + 8 + 4 * bucket);
                let found = (0..3).any(|_| {
                    if idx == 0 {
                        return false;
                    }
                    assert!(idx < 3);
                    let start = strings + u32_at(syms + idx * syment);
                    let symbol = bytes[start..].split(|&b| b == 0).next().unwrap();
                    idx = u32_at(hash + 8 + 4 * (3 + idx));
                    symbol == name.as_bytes()
                });
                assert!(found, "{name} missing from SysV bucket {bucket}");
            }
        }
    }

    #[test]
    fn portable_elf_prefix_accounts_for_every_name_before_allocating_dynstr() {
        // Two one-byte names each add prefix + underscore + name + NUL.
        let prefix = (u32::MAX as usize - 7) / 2;
        assert!(check_elf_dynstr_size(prefix, [1, 1].into_iter()).is_ok());
        assert!(check_elf_dynstr_size(prefix + 1, [1, 1].into_iter()).is_err());
    }

    #[test]
    fn portable_elf_caches_export_names_containing_line_breaks_verbatim() {
        let symbols = vec![("before\r\nafter_answer".to_owned(), 17)];
        let meta = CachedMultiMeta {
            text_file_offset: 4096,
            text_size: 29,
            neon_insts: 0,
            exported_symbols: symbols.clone(),
        };
        let warm = parse_multi_meta(&serialize_multi_meta(&meta))
            .expect("cache metadata must round-trip every representable prefix");
        assert_eq!(warm.exported_symbols, symbols);
    }
}

#[cfg(test)]
mod cache_recipe_tests {
    use super::*;
    use std::path::PathBuf;
    use NativeOutputKind::{Executable, SharedLib};
    use NativeTarget::*;

    const SOURCE: &str = "!N2\nfn answer -> i64\n  %0:i64 = const 42\n  ret %0\nend\n";
    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct CacheDir(PathBuf);

    impl CacheDir {
        fn new() -> Self {
            loop {
                let seq = NEXT.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!(
                    "noesis-portable-recipe-{}-{seq}",
                    std::process::id()
                ));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("create cache fixture: {e}"),
                }
            }
        }
    }

    impl Drop for CacheDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn assert_shared_cache_upgrade(prefix: &str) {
        let cache = CacheDir::new();
        let canon_src = normalize_source_for_early_cutoff(SOURCE);
        let old_key = native_artifact_cache_key(
            "native-multi-elf64-shared-v2",
            LinuxX64,
            SharedLib,
            "",
            prefix,
            &canon_src,
        );
        // Isolate recipe invalidation from ELF layout: seed a digest-valid portable
        // artifact under the old recipe. The emitter's own tests check the new header.
        let code = [0xb8, 42, 0, 0, 0, 0xc3];
        let symbols = [CompiledSymbol {
            name: "answer".to_owned(),
            offset: 0,
            size: code.len(),
        }];
        let artifact = emit_portable_linux_cdylib(EM_X86_64, &code, &[], &symbols, prefix).unwrap();
        let meta = CachedMultiMeta {
            text_file_offset: artifact.text_file_offset,
            text_size: artifact.text_size,
            neon_insts: 0,
            exported_symbols: artifact.exported_symbols,
        };
        write_cached_multi_atomic(&cache.0, &old_key, LinuxX64, &artifact.bytes, &meta);
        let (old_bytes, _) = read_cached_multi_verified(&cache.0, &old_key, LinuxX64)
            .expect("the old recipe must have a usable, verified cache entry");

        let current_key =
            portable_native_artifact_cache_key(LinuxX64, SharedLib, "", prefix, &canon_src);
        assert!(
            read_cached_multi_verified(&cache.0, &current_key, LinuxX64).is_none(),
            "portable Linux x64 shared build with prefix {prefix:?} reused the retired recipe"
        );
        assert_ne!(current_key, old_key);

        write_cached_multi_atomic(&cache.0, &current_key, LinuxX64, &artifact.bytes, &meta);
        let (warm_bytes, warm_meta) =
            read_cached_multi_verified(&cache.0, &current_key, LinuxX64).unwrap();
        assert_eq!(warm_bytes, artifact.bytes);
        assert_eq!(warm_meta.exported_symbols, meta.exported_symbols);
        assert_eq!(
            read_cached_multi_verified(&cache.0, &old_key, LinuxX64)
                .unwrap()
                .0,
            old_bytes,
            "upgrade should not modify or delete the old entry",
        );
    }

    #[test]
    fn portable_x64_shared_default_prefix_ignores_the_old_cache() {
        assert_shared_cache_upgrade("noesis");
    }

    #[test]
    fn portable_x64_shared_custom_prefix_ignores_the_old_cache() {
        assert_shared_cache_upgrade("acme");
    }

    #[test]
    fn portable_x64_shared_bare_prefix_ignores_the_old_cache() {
        assert_shared_cache_upgrade("");
    }

    #[test]
    fn aarch64_prefix_round_trips_in_the_build_report_on_cache_hit() {
        let cache = CacheDir::new();
        let out = cache.0.join("answer.so");
        for expect_hit in [false, true] {
            let report = compile_linux_aarch64_cdylib_with_prefix(
                SOURCE,
                &out,
                Some(&cache.0),
                true,
                "line\r\nbreak",
            )
            .unwrap();
            assert_eq!(report.artifact_cache_hit, expect_hit);
            assert_eq!(
                report.exported_symbols,
                [("line\r\nbreak_answer".to_owned(), 0)]
            );
            let elf =
                crate::release_matrix::inspect::inspect_object(&fs::read(&out).unwrap()).unwrap();
            assert_eq!(elf.defined_symbols, ["line\r\nbreak_answer"]);
        }
    }

    #[test]
    fn aarch64_rejects_nul_prefix_without_publishing_an_artifact() {
        let cache = CacheDir::new();
        let out = cache.0.join("answer.so");
        fs::write(&out, b"previous").unwrap();
        let err = compile_linux_aarch64_cdylib_with_prefix(
            SOURCE,
            &out,
            Some(&cache.0),
            true,
            "bad\0prefix",
        )
        .expect_err("ELF names cannot contain NUL");
        assert!(err.contains("NUL"), "{err}");
        assert_eq!(fs::read(&out).unwrap(), b"previous");
        assert!(!cache.0.join("native_artifacts").exists());
    }

    #[test]
    fn unchanged_portable_artifact_recipes_retain_their_cache_keys() {
        let canon_src = normalize_source_for_early_cutoff(SOURCE);
        for (target, kind, embed_name, compiler_key) in [
            (LinuxAarch64, SharedLib, "", "native-multi-elf64-shared-v2"),
            (LinuxX64, Executable, "", "native-multi-elf64-x64-bin-v2"),
            (LinuxAarch64, Executable, "", "native-multi-v1"),
            (MacOsArm64, SharedLib, "answer.dylib", "native-multi-v1"),
            (MacOsX64, SharedLib, "answer.dylib", "native-multi-v1"),
            (WindowsArm64, SharedLib, "answer.dll", "native-multi-v1"),
            (WindowsX64, SharedLib, "answer.dll", "native-multi-v1"),
        ] {
            assert_eq!(
                portable_native_artifact_cache_key(target, kind, embed_name, "noesis", &canon_src),
                native_artifact_cache_key(
                    compiler_key,
                    target,
                    kind,
                    embed_name,
                    "noesis",
                    &canon_src,
                ),
                "{target:?}/{kind:?} lost a compatible recipe",
            );
        }
    }
}
