//! Embedded Standalone C11 Runtime (`libnoesis_rt`) for Native Noesis Executables.
//!
//! Zero external Cargo dependencies: [`LIBNOESIS_RT_C`] embeds `libnoesis_rt.c`
//! directly into the `noesis` binary via `include_str!` and compiles it on demand
//! via the host `clang` driver into a content-addressed `.o` object file cached
//! in `std::env::temp_dir()` (keyed by BLAKE3-256 of `libnoesis_rt.c` + target triple).

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::nir::hash::{blake3_256, digest_to_hex};
use crate::nir::llvm::emit::LlvmError;
use crate::nir::llvm::target::TargetSpec;

/// Embedded strict C11 source of `libnoesis_rt.c`.
pub const LIBNOESIS_RT_C: &str = include_str!("libnoesis_rt.c");

static RT_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Computes the deterministic BLAKE3-256 cache key hex for `libnoesis_rt.c` + target triple.
pub fn rt_object_cache_key(target: &TargetSpec) -> String {
    let mut input = Vec::with_capacity(LIBNOESIS_RT_C.len() + 64);
    input.extend_from_slice(b"noesis-rt-c-v1\0");
    input.extend_from_slice(target.triple.triple_str().as_bytes());
    input.push(0);
    input.extend_from_slice(LIBNOESIS_RT_C.as_bytes());
    digest_to_hex(&blake3_256(&input))
}

/// Returns the cached object path for `libnoesis_rt` targeting `target`, compiling it
/// on demand via `compiler` (`clang-18`/`clang`) if not yet present in the cache.
pub fn compile_cached_rt_object(compiler: &str, target: &TargetSpec) -> Result<PathBuf, LlvmError> {
    let key = rt_object_cache_key(target);
    let short_key = &key[..24];
    let cache_dir = std::env::temp_dir().join("noesis_rt_cache");
    fs::create_dir_all(&cache_dir).map_err(|e| {
        LlvmError::Io(format!(
            "failed to create runtime cache dir `{}`: {e}",
            cache_dir.display()
        ))
    })?;

    let obj_path = cache_dir.join(format!(
        "libnoesis_rt_{}_{short_key}.o",
        target.triple.triple_str().replace('-', "_")
    ));

    if let Ok(meta) = fs::metadata(&obj_path) {
        if meta.is_file() && meta.len() > 0 {
            return Ok(obj_path);
        }
    }

    let seq = RT_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_obj = cache_dir.join(format!(
        "libnoesis_rt_{short_key}.tmp.{}.{seq}.o",
        std::process::id()
    ));

    let mut cmd = Command::new(compiler);
    cmd.arg("-x")
        .arg("c")
        .arg("-")
        .arg("-std=c11")
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-c")
        .arg(format!("--target={}", target.triple.triple_str()))
        .arg("-o")
        .arg(&tmp_obj)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        LlvmError::Io(format!(
            "failed to spawn `{compiler}` to build libnoesis_rt: {e}"
        ))
    })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(LIBNOESIS_RT_C.as_bytes()).map_err(|e| {
            LlvmError::Io(format!(
                "failed to feed libnoesis_rt.c to `{compiler}` stdin: {e}"
            ))
        })?;
    }

    let output = child.wait_with_output().map_err(|e| {
        let _ = fs::remove_file(&tmp_obj);
        LlvmError::Io(format!(
            "failed waiting on `{compiler}` while building libnoesis_rt: {e}"
        ))
    })?;

    if !output.status.success() {
        let _ = fs::remove_file(&tmp_obj);
        return Err(LlvmError::CompilationFailed {
            tool: compiler.to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    if let Err(rename_err) = fs::rename(&tmp_obj, &obj_path) {
        if let Ok(meta) = fs::metadata(&obj_path) {
            if meta.is_file() && meta.len() > 0 {
                let _ = fs::remove_file(&tmp_obj);
                return Ok(obj_path);
            }
        }
        let _ = fs::remove_file(&tmp_obj);
        return Err(LlvmError::Io(format!(
            "failed to move compiled libnoesis_rt object into cache `{}`: {rename_err}",
            obj_path.display()
        )));
    }

    Ok(obj_path)
}
