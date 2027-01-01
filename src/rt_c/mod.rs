//! Embedded Standalone C11 Runtime (`libnoesis_rt`) for Native Noesis Executables.
//!
//! Zero external Cargo dependencies: [`LIBNOESIS_RT_C`] embeds `libnoesis_rt.c`
//! directly into the `noesis` binary via `include_str!` and compiles it on demand
//! via the host `clang` driver into a content-addressed `.o` object file cached
//! in `std::env::temp_dir()` (keyed by the source and resolved C compilation recipe).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::nir::hash::{blake3_256, digest_to_hex};
use crate::nir::llvm::emit::LlvmError;
use crate::nir::llvm::provenance::{field, Tool, ToolDigests};
use crate::nir::llvm::target::TargetSpec;
use crate::nir::Blake3Hasher;

/// Embedded strict C11 source of `libnoesis_rt.c`.
pub const LIBNOESIS_RT_C: &str = include_str!("libnoesis_rt.c");

static RT_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Historical source/triple digest. Not sufficient to identify a compiled object.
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
    let mut digests = ToolDigests::default();
    let tool = Tool::resolve(compiler, &mut digests)?;
    let (path, _) = runtime_object(&tool, target, &mut digests)?;
    Ok(path)
}

pub(crate) fn runtime_object(
    tool: &Tool,
    target: &TargetSpec,
    digests: &mut ToolDigests,
) -> Result<(PathBuf, String), LlvmError> {
    const OUTPUT: &str = "noesis-runtime-output.o";
    let mut args: Vec<_> = ["-x", "c", "-", "-std=c11", "-O2", "-Wall", "-Wextra", "-c"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    args.extend([
        format!("--target={}", target.triple.triple_str()),
        "-o".into(),
        OUTPUT.into(),
    ]);
    let mut jobs = tool.jobs(&args, digests)?;
    if jobs.len() != 1
        || jobs[0].args.first().map(String::as_str) != Some("-cc1")
        || jobs[0].output_arg()? != OUTPUT
    {
        return Err(LlvmError::Unsupported(
            "cannot establish embedded C compilation recipe".into(),
        ));
    }
    let job = jobs.remove(0);
    let mut h = Blake3Hasher::new();
    field(&mut h, b"noesis-runtime-object-v2");
    field(&mut h, LIBNOESIS_RT_C.as_bytes());
    tool.identify(&mut h);
    for arg in &args {
        field(&mut h, arg.as_bytes());
    }
    let out_idx = job.output_index()?;
    job.identify(&mut h, &[(out_idx, 1)]);
    // Includes (including transitive -include paths), macro expansions and the
    // effective SDK all contribute actual translation-unit bytes, not just filenames.
    field(
        &mut h,
        &job.preprocessed_digest(LIBNOESIS_RT_C.as_bytes(), out_idx)?,
    );
    let key = digest_to_hex(&h.finalize());
    let cache_dir = std::env::temp_dir().join("noesis_rt_cache");
    fs::create_dir_all(&cache_dir).map_err(|e| {
        LlvmError::Io(format!(
            "failed to create runtime cache dir `{}`: {e}",
            cache_dir.display()
        ))
    })?;

    let obj_path = cache_dir.join(format!(
        "libnoesis_rt_{}_{key}.o",
        target.triple.triple_str().replace('-', "_")
    ));

    if let Ok(meta) = fs::metadata(&obj_path) {
        if meta.is_file() && meta.len() > 0 {
            return Ok((obj_path, key));
        }
    }

    let seq = RT_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_obj = cache_dir.join(format!(
        "libnoesis_rt_{key}.tmp.{}.{seq}.o",
        std::process::id()
    ));

    if let Err(err) = job.run(&[(out_idx, &tmp_obj)], Some(LIBNOESIS_RT_C.as_bytes())) {
        let _ = fs::remove_file(&tmp_obj);
        return Err(err);
    }

    if let Err(rename_err) = fs::rename(&tmp_obj, &obj_path) {
        if let Ok(meta) = fs::metadata(&obj_path) {
            if meta.is_file() && meta.len() > 0 {
                let _ = fs::remove_file(&tmp_obj);
                return Ok((obj_path, key));
            }
        }
        let _ = fs::remove_file(&tmp_obj);
        return Err(LlvmError::Io(format!(
            "failed to move compiled libnoesis_rt object into cache `{}`: {rename_err}",
            obj_path.display()
        )));
    }

    Ok((obj_path, key))
}
