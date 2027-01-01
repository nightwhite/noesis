//! Multi-Target Native LLVM 18 Compiler & Linker Driver.
//!
//! Invokes the host `clang-18 -x ir` backend directly on emitted LLVM 18 IR (`.ll`)
//! with **ZERO C intermediary** to produce:
//! - Standalone native executables (`CrateType::Bin`)
//! - Native shared libraries (`.so`, `CrateType::Cdylib`)
//! - Static archives (`.a`, `CrateType::Staticlib` via `ar rcs`)
//! - Relocatable objects (`.o`, `CrateType::Obj`) — including `wasm32-simd128` & `no_std`
//! - Target assembly (`.s`, `CrateType::Asm`) — including `aarch64-unknown-linux-gnu`
//! - Raw textual LLVM 18 IR (`.ll`, `CrateType::LlvmIr`)

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::nir::ir::NirModule;
use crate::nir::llvm::emit::{emit_llvm_ir_detailed, LlvmBuildOptions, LlvmError};
use crate::nir::llvm::target::{CrateType, TargetSpec};
use crate::nir::opt::OptReport;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Result metadata returned by [`compile_nir_llvm`].
#[derive(Debug, Clone)]
pub struct LlvmBuildOutput {
    /// Emitted LLVM 18 opaque-pointer IR text (`.ll`).
    pub llvm_ir: String,
    /// Path to the generated output artifact on disk.
    pub output_path: PathBuf,
    /// Byte size of the generated output artifact.
    pub output_bytes: usize,
    /// Target specification used during code generation.
    pub target: TargetSpec,
    /// Artifact kind built (`Bin`, `Cdylib`, `Staticlib`, `Obj`, `Asm`, `LlvmIr`).
    pub crate_type: CrateType,
    /// Host LLVM driver executable invoked (e.g. `"clang-18"`), or `"builtin"` for `LlvmIr`.
    pub compiler: String,
    /// Mid-end NIR optimization report when `run_nir_opt` was enabled.
    pub opt_report: Option<OptReport>,
    /// Number of `Reduce` loops lowered via narrow-lane SIMD strip-mining.
    pub narrow_simd_loops_emitted: usize,
}

/// Detects an LLVM opaque-pointer-capable `clang` driver on `PATH` (preferring `clang-18`).
pub fn detect_llvm_clang() -> Result<String, LlvmError> {
    for candidate in ["clang-18", "clang-19", "clang-17", "clang-16", "clang"] {
        if let Ok(out) = Command::new(candidate).arg("--version").output() {
            if out.status.success() {
                return Ok(candidate.to_string());
            }
        }
    }
    Err(LlvmError::ToolchainNotFound(
        "no LLVM Clang driver (`clang-18` or `clang`) found on PATH".to_string(),
    ))
}

/// Detects a static archive tool (`llvm-ar-18`, `llvm-ar`, or `ar`) on `PATH`.
pub fn detect_archiver() -> Result<String, LlvmError> {
    for candidate in ["llvm-ar-18", "llvm-ar", "ar"] {
        if let Ok(out) = Command::new(candidate).arg("--version").output() {
            if out.status.success() {
                return Ok(candidate.to_string());
            }
        }
    }
    Err(LlvmError::ToolchainNotFound(
        "no static archiver (`llvm-ar` or `ar`) found on PATH".to_string(),
    ))
}

/// Compiles a [`NirModule`] directly through LLVM 18 IR (`clang-18 -x ir`, zero C intermediary)
/// into the requested native or cross-target artifact at `out_path`.
pub fn compile_nir_llvm(
    module: &NirModule,
    options: &LlvmBuildOptions,
    out_path: &Path,
) -> Result<LlvmBuildOutput, LlvmError> {
    let emitted = emit_llvm_ir_detailed(module, options)?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                LlvmError::Io(format!(
                    "failed to create output directory `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
    }

    if options.crate_type == CrateType::LlvmIr {
        fs::write(out_path, &emitted.llvm_ir).map_err(|e| {
            LlvmError::Io(format!(
                "failed to write LLVM IR file `{}`: {e}",
                out_path.display()
            ))
        })?;
        return Ok(LlvmBuildOutput {
            output_bytes: emitted.llvm_ir.len(),
            llvm_ir: emitted.llvm_ir,
            output_path: out_path.to_path_buf(),
            target: options.target.clone(),
            crate_type: options.crate_type,
            compiler: "builtin".to_string(),
            opt_report: emitted.opt_report,
            narrow_simd_loops_emitted: emitted.narrow_simd_loops_emitted,
        });
    }

    let compiler = detect_llvm_clang()?;

    if options.crate_type == CrateType::Staticlib {
        let archiver = detect_archiver()?;
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let obj_path = out_path.with_extension(format!("noesis_{}_{seq}.o", std::process::id()));

        let clang_res = invoke_clang_ir(
            &compiler,
            &emitted.llvm_ir,
            &options.target,
            CrateType::Obj,
            emitted.uses_libm,
            &[],
            &obj_path,
        );
        if let Err(err) = clang_res {
            let _ = fs::remove_file(&obj_path);
            return Err(err);
        }

        // Remove any stale archive so `ar rcs` produces a clean single-member archive.
        let _ = fs::remove_file(out_path);
        let ar_out = Command::new(&archiver)
            .arg("rcs")
            .arg(out_path)
            .arg(&obj_path)
            .output()
            .map_err(|e| LlvmError::Io(format!("failed to invoke `{archiver}`: {e}")))?;

        let _ = fs::remove_file(&obj_path);

        if !ar_out.status.success() {
            return Err(LlvmError::CompilationFailed {
                tool: archiver,
                stderr: String::from_utf8_lossy(&ar_out.stderr).into_owned(),
            });
        }
    } else {
        let rt_obj = if options.crate_type == CrateType::Bin && !module.extern_fns.is_empty() {
            Some(crate::rt_c::compile_cached_rt_object(
                &compiler,
                &options.target,
            )?)
        } else {
            None
        };
        let extra_objects: Vec<&Path> = rt_obj.as_deref().into_iter().collect();
        invoke_clang_ir(
            &compiler,
            &emitted.llvm_ir,
            &options.target,
            options.crate_type,
            emitted.uses_libm,
            &extra_objects,
            out_path,
        )?;
    }

    let output_bytes = fs::metadata(out_path)
        .map_err(|e| {
            LlvmError::Io(format!(
                "failed to stat compiled artifact `{}`: {e}",
                out_path.display()
            ))
        })?
        .len() as usize;

    Ok(LlvmBuildOutput {
        llvm_ir: emitted.llvm_ir,
        output_path: out_path.to_path_buf(),
        output_bytes,
        target: options.target.clone(),
        crate_type: options.crate_type,
        compiler,
        opt_report: emitted.opt_report,
        narrow_simd_loops_emitted: emitted.narrow_simd_loops_emitted,
    })
}

fn invoke_clang_ir(
    compiler: &str,
    llvm_ir: &str,
    target: &TargetSpec,
    crate_type: CrateType,
    needs_libm: bool,
    extra_objects: &[&Path],
    out_path: &Path,
) -> Result<(), LlvmError> {
    let args = target.clang_args(crate_type, needs_libm);
    let mut cmd = Command::new(compiler);
    cmd.arg("-x").arg("ir").arg("-");
    if !extra_objects.is_empty() {
        // Reset input language after `-x ir -` so `.o` object files are linked cleanly.
        cmd.arg("-x").arg("none");
        for obj in extra_objects {
            cmd.arg(obj);
        }
    }
    cmd.args(&args)
        .arg("-o")
        .arg(out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| LlvmError::Io(format!("failed to spawn `{compiler}`: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(llvm_ir.as_bytes()).map_err(|e| {
            LlvmError::Io(format!(
                "failed to write LLVM IR to `{compiler}` stdin: {e}"
            ))
        })?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| LlvmError::Io(format!("failed waiting on `{compiler}`: {e}")))?;

    if !output.status.success() {
        return Err(LlvmError::CompilationFailed {
            tool: compiler.to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    Ok(())
}
