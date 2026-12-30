//! Real ThinLTO & Full LTO Multi-Module Bitcode Compilation & Linking Pipeline.
//!
//! Emits genuine LLVM Bitcode (`.bc` with `BC\xc0\xde` magic) using `detect_llvm_clang()`:
//! - [`LtoMode::Off`]: plain `-emit-llvm -c` bitcode / standard per-TU compilation
//! - [`LtoMode::Thin`]: `-flto=thin` bitcode with verified `GLOBALVAL_SUMMARY_BLOCK_ID` (20)
//! - [`LtoMode::Full`]: `-flto=full` bitcode with verified `FULL_LTO_GLOBALVAL_SUMMARY_BLOCK_ID` (24)
//!
//! Links multiple Noesis bitcode modules together into a native shared library (`.so`),
//! relocatable object (`.o`), or executable via `clang -flto=<thin|full>`, enabling real
//! cross-module optimization and inlining across independent Noesis compilation units.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use crate::nir::{blake3_256, detect_llvm_clang, digest_to_hex, NirModule};
use crate::release_matrix::inspect::{
    inspect_bitcode, inspect_object, BitcodeInspection, ObjectInspection,
};
use crate::release_matrix::target::{
    compile_target_artifact, emit_retargeted_llvm_ir, lower_verified_source_to_nir,
    retarget_llvm_ir_text, CrossCompileOptions, ReleaseArtifactKind, Tier1Target,
};
use crate::release_matrix::{unique_temp_path, MatrixError, TempPathGuard};

/// Link-Time Optimization mode for multi-module release builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LtoMode {
    /// No LTO (standard single-TU codegen or plain `-emit-llvm` bitcode).
    Off,
    /// LLVM ThinLTO (`-flto=thin`): parallel per-module summary index & cross-TU import/inlining.
    Thin,
    /// LLVM Full LTO (`-flto=full`): whole-program bitcode merge & interprocedural optimization.
    Full,
}

impl LtoMode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Thin => "thin",
            Self::Full => "full",
        }
    }

    pub const fn clang_flag(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Thin => Some("-flto=thin"),
            Self::Full => Some("-flto=full"),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Some(Self::Off),
            "thin" | "thinlto" | "thin-lto" => Some(Self::Thin),
            "full" | "fat" | "full-lto" | "true" | "1" => Some(Self::Full),
            _ => None,
        }
    }
}

impl fmt::Display for LtoMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Final linked artifact kind produced by [`build_lto_pipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LtoLinkKind {
    /// Native shared library (`.so`, `-shared`).
    SharedLib,
    /// Merged relocatable object (`.o`, `-r -nostdlib`).
    RelocatableObj,
    /// Standalone native executable.
    Executable,
}

impl LtoLinkKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::SharedLib => "cdylib",
            Self::RelocatableObj => "obj",
            Self::Executable => "bin",
        }
    }
}

/// Single compilation unit fed into the LTO bitcode & link pipeline.
#[derive(Debug, Clone)]
pub struct LtoModuleInput {
    pub name: String,
    pub llvm_ir: String,
    pub uses_libm: bool,
}

impl LtoModuleInput {
    /// Lowers a verified [`NirModule`] into retargeted LLVM 18 IR ready for LTO bitcode emission.
    pub fn from_nir(
        name: impl Into<String>,
        module: &NirModule,
        target: Tier1Target,
        symbol_prefix: &str,
        run_nir_opt: bool,
    ) -> Result<Self, MatrixError> {
        let retargeted =
            emit_retargeted_llvm_ir(module, target, symbol_prefix, run_nir_opt, false)?;
        Ok(Self {
            name: name.into(),
            llvm_ir: retargeted.llvm_ir,
            uses_libm: retargeted.uses_libm,
        })
    }

    /// Parses, formally verifies, and lowers `.noe` source into an [`LtoModuleInput`].
    pub fn from_source(
        name: impl Into<String>,
        src: &str,
        target: Tier1Target,
        symbol_prefix: &str,
    ) -> Result<Self, MatrixError> {
        let nir = lower_verified_source_to_nir(src)?;
        Self::from_nir(name, &nir, target, symbol_prefix, true)
    }

    /// Wraps raw LLVM 18 IR text (automatically retargeted to `target`) as an [`LtoModuleInput`].
    pub fn from_raw_ir(
        name: impl Into<String>,
        llvm_ir: &str,
        target: Tier1Target,
        uses_libm: bool,
    ) -> Self {
        Self {
            name: name.into(),
            llvm_ir: retarget_llvm_ir_text(llvm_ir, target),
            uses_libm,
        }
    }
}

/// Inspection & hash report for one emitted LLVM bitcode (`.bc`) unit.
#[derive(Debug, Clone)]
pub struct BitcodeUnitReport {
    pub name: String,
    pub bytes: Vec<u8>,
    pub blake3_hex: String,
    pub compile_ms: f64,
    pub inspection: BitcodeInspection,
}

/// Complete output report from [`build_lto_pipeline`].
#[derive(Debug, Clone)]
pub struct LtoBuildResult {
    pub mode: LtoMode,
    pub target: Tier1Target,
    pub link_kind: LtoLinkKind,
    pub bitcode_units: Vec<BitcodeUnitReport>,
    pub linked_path: PathBuf,
    pub linked_bytes: usize,
    pub linked_blake3_hex: String,
    pub linked_inspection: ObjectInspection,
    pub compiler: String,
    pub total_compile_ms: f64,
    pub link_ms: f64,
}

/// Compiles a single [`LtoModuleInput`] into an LLVM bitcode (`.bc`) object and verifies
/// its bitcode magic (`BC\xc0\xde` / `0x0B17C0DE`) and LLVM bitstream summary block.
pub fn compile_bitcode_unit(
    unit: &LtoModuleInput,
    mode: LtoMode,
    target: Tier1Target,
    opt_level: u8,
    out_bc_path: &Path,
) -> Result<BitcodeUnitReport, MatrixError> {
    let opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Bitcode)
        .with_opt_level(opt_level)
        .with_lto(mode);

    let artifact = compile_target_artifact(&unit.llvm_ir, &opts, unit.uses_libm, out_bc_path)?;
    let inspection = inspect_bitcode(&artifact.bytes)?;

    if !inspection.has_module_block {
        return Err(MatrixError::InvalidArtifact(format!(
            "bitcode unit `{}` missing LLVM MODULE_BLOCK (ID 8)",
            unit.name
        )));
    }
    if mode == LtoMode::Thin && !inspection.has_thinlto_summary {
        return Err(MatrixError::InvalidArtifact(format!(
            "ThinLTO bitcode unit `{}` missing GLOBALVAL_SUMMARY_BLOCK (ID 20); found subblocks {:?}",
            unit.name, inspection.module_subblock_ids
        )));
    }
    if mode == LtoMode::Full && !inspection.has_full_lto_summary {
        return Err(MatrixError::InvalidArtifact(format!(
            "Full LTO bitcode unit `{}` missing FULL_LTO_GLOBALVAL_SUMMARY_BLOCK (ID 24); found subblocks {:?}",
            unit.name, inspection.module_subblock_ids
        )));
    }

    Ok(BitcodeUnitReport {
        name: unit.name.clone(),
        bytes: artifact.bytes,
        blake3_hex: artifact.blake3_hex,
        compile_ms: artifact.compile_ms,
        inspection,
    })
}

/// Runs a full multi-module ThinLTO / Full LTO (or non-LTO) build:
/// 1. Compiles every [`LtoModuleInput`] to verified LLVM Bitcode (`.bc`) — or native `.o` for `LtoMode::Off`.
/// 2. Links all modules into `out_path` (`.so`, merged `.o`, or executable) using `detect_llvm_clang()`.
/// 3. Inspects the final linked native binary with [`inspect_object`] and hashes it with BLAKE3-256.
pub fn build_lto_pipeline(
    modules: &[LtoModuleInput],
    mode: LtoMode,
    target: Tier1Target,
    link_kind: LtoLinkKind,
    opt_level: u8,
    out_path: &Path,
) -> Result<LtoBuildResult, MatrixError> {
    if modules.is_empty() {
        return Err(MatrixError::Unsupported(
            "build_lto_pipeline requires at least one module".to_string(),
        ));
    }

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

    let compiler = detect_llvm_clang()?;
    let opt = opt_level.min(3);

    let mut guards: Vec<TempPathGuard> = Vec::with_capacity(modules.len());
    let mut bitcode_units: Vec<BitcodeUnitReport> = Vec::with_capacity(modules.len());
    let mut link_inputs: Vec<PathBuf> = Vec::with_capacity(modules.len());
    let mut total_compile_ms = 0.0f64;
    let any_libm = modules.iter().any(|m| m.uses_libm);

    for (idx, unit) in modules.iter().enumerate() {
        match mode {
            LtoMode::Thin | LtoMode::Full => {
                let bc_path = unique_temp_path(&format!("lto_{}_{idx}", mode.name()), "bc");
                let guard = TempPathGuard::new(bc_path.clone());
                let report = compile_bitcode_unit(unit, mode, target, opt, &bc_path)?;
                total_compile_ms += report.compile_ms;
                bitcode_units.push(report);
                link_inputs.push(bc_path);
                guards.push(guard);
            }
            LtoMode::Off => {
                // Also verify plain `-emit-llvm` bitcode separately, and compile native `.o` for link.
                let bc_path = unique_temp_path(&format!("lto_off_bc_{idx}"), "bc");
                let bc_guard = TempPathGuard::new(bc_path.clone());
                let bc_report = compile_bitcode_unit(unit, LtoMode::Off, target, opt, &bc_path)?;
                total_compile_ms += bc_report.compile_ms;
                bitcode_units.push(bc_report);
                drop(bc_guard);

                let obj_path =
                    unique_temp_path(&format!("lto_off_obj_{idx}"), target.object_extension());
                let obj_guard = TempPathGuard::new(obj_path.clone());
                let opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Object)
                    .with_opt_level(opt)
                    .with_lto(LtoMode::Off);
                let _art =
                    compile_target_artifact(&unit.llvm_ir, &opts, unit.uses_libm, &obj_path)?;
                link_inputs.push(obj_path);
                guards.push(obj_guard);
            }
        }
    }

    let t_link = Instant::now();
    let mut cmd = Command::new(&compiler);
    cmd.arg(format!("--target={}", target.triple()))
        .arg(format!("-O{opt}"));

    if let Some(lto_flag) = mode.clang_flag() {
        cmd.arg(lto_flag);
    }

    match link_kind {
        LtoLinkKind::SharedLib => {
            cmd.arg("-shared");
            // Allow LTO to resolve & inline inter-module symbols inside the shared library
            // without forcing every internal call through the PLT.
            if mode != LtoMode::Off
                && matches!(
                    target,
                    Tier1Target::X86_64LinuxGnu | Tier1Target::Aarch64LinuxGnu
                )
            {
                cmd.arg("-Wl,-Bsymbolic");
            }
        }
        LtoLinkKind::RelocatableObj => {
            cmd.arg("-r").arg("-nostdlib");
        }
        LtoLinkKind::Executable => {}
    }

    for input in &link_inputs {
        cmd.arg(input);
    }

    if any_libm && link_kind != LtoLinkKind::RelocatableObj && !target.is_no_std() {
        cmd.arg("-lm");
    }

    cmd.arg("-o").arg(out_path);

    let out = cmd
        .output()
        .map_err(|e| MatrixError::Io(format!("failed to invoke `{compiler}` for LTO link: {e}")))?;

    let link_ms = t_link.elapsed().as_secs_f64() * 1000.0;

    // Ensure temp files are cleaned up after linking completes.
    drop(guards);

    if !out.status.success() {
        return Err(MatrixError::CompilationFailed {
            tool: compiler,
            target: target.triple().to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        });
    }

    let linked_raw = fs::read(out_path).map_err(|e| {
        MatrixError::Io(format!(
            "failed to read LTO linked output `{}`: {e}",
            out_path.display()
        ))
    })?;
    let linked_blake3_hex = digest_to_hex(&blake3_256(&linked_raw));
    let linked_inspection = inspect_object(&linked_raw)?;

    Ok(LtoBuildResult {
        mode,
        target,
        link_kind,
        bitcode_units,
        linked_path: out_path.to_path_buf(),
        linked_bytes: linked_raw.len(),
        linked_blake3_hex,
        linked_inspection,
        compiler,
        total_compile_ms,
        link_ms,
    })
}
