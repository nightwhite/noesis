//! The prepared executable is both the cache witness and the build recipe. No second
//! driver/tool discovery between lookup and compilation. Other artifact kinds use v1.
use super::{
    driver::{detect_llvm_clang, LlvmBuildOutput},
    emit::{emit_llvm_ir_detailed, LlvmBuildOptions, LlvmEmitOutput, LlvmError},
    provenance::{field, Job, Tool},
    target::CrateType,
};
use crate::nir::{blake3_256, digest_to_hex, Blake3Hasher, NirModule};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const OUT: &str = "noesis-executable-output";
static SEQ: AtomicU64 = AtomicU64::new(0);
pub(crate) struct Executable {
    emitted: LlvmEmitOutput,
    driver: Tool,
    codegen: Job,
    linker: Job,
    runtime: Option<(PathBuf, String)>,
    digest: [u8; 32],
}
impl Executable {
    pub fn prepare(module: &NirModule, opts: &LlvmBuildOptions) -> Result<Self, LlvmError> {
        debug_assert_eq!(opts.crate_type, CrateType::Bin);
        let emitted = emit_llvm_ir_detailed(module, opts)?;
        let driver = Tool::resolve(&detect_llvm_clang()?)?;
        let runtime = if module.extern_fns.is_empty() {
            None
        } else {
            Some(crate::rt_c::runtime_object(&driver, &opts.target)?)
        };
        let mut args: Vec<String> = vec!["-x".into(), "ir".into(), "-".into()];
        let rt_path = runtime
            .as_ref()
            .map(|(p, _)| {
                p.to_str().ok_or_else(|| {
                    LlvmError::Unsupported("non UTF-8 runtime object path in clang trace".into())
                })
            })
            .transpose()?;
        if let Some(p) = rt_path {
            args.extend(["-x".into(), "none".into(), p.into()]);
        }
        args.extend(opts.target.clang_args(CrateType::Bin, emitted.uses_libm));
        args.extend(["-o".into(), OUT.into()]);
        let jobs = driver.jobs(&args)?;
        let [codegen, linker]: [Job; 2] = jobs.try_into().map_err(|_| {
            LlvmError::Unsupported(
                "unrecognized executable driver recipe (expected codegen and linker)".into(),
            )
        })?;
        let obj = codegen.output_arg()?;
        if codegen.args.first().map(String::as_str) != Some("-cc1")
            || !codegen.args.iter().any(|a| a == "-emit-obj")
            || linker.output_arg()? != OUT
            || !linker.args.iter().any(|a| a == obj)
            || rt_path.is_some_and(|p| !linker.args.iter().any(|a| a == p))
        {
            return Err(LlvmError::Unsupported(
                "cannot identify codegen/linker input and output roles".into(),
            ));
        }
        let mut h = Blake3Hasher::new();
        field(&mut h, b"noesis-llvm-executable-recipe-v2");
        field(&mut h, b"bin");
        field(&mut h, &blake3_256(emitted.llvm_ir.as_bytes()));
        driver.identify(&mut h);
        let mut slots = vec![(obj, 1), (OUT, 2)];
        if let Some((path, id)) = &runtime {
            slots.push((rt_path.unwrap(), 3));
            field(&mut h, b"runtime");
            field(&mut h, id.as_bytes());
            let bytes = fs::read(path)
                .map_err(|e| LlvmError::Io(format!("read embedded runtime object: {e}")))?;
            field(&mut h, &blake3_256(&bytes));
        } else {
            field(&mut h, b"no-runtime");
        }
        // clang's expanded cc1 contains effective -target-cpu / -target-feature; the
        // linker command contains ordered startup objects, search paths and flags.
        codegen.identify(&mut h, &slots);
        linker.identify(&mut h, &slots);
        Ok(Self {
            emitted,
            driver,
            codegen,
            linker,
            runtime,
            digest: h.finalize(),
        })
    }
    pub fn cache_key(&self, v1: &str) -> String {
        let mut h = Blake3Hasher::new();
        field(&mut h, b"noesis-linked-artifact-v2");
        field(&mut h, v1.as_bytes());
        field(&mut h, &self.digest);
        digest_to_hex(&h.finalize())
    }
    pub fn build(self, opts: &LlvmBuildOptions, out: &Path) -> Result<LlvmBuildOutput, LlvmError> {
        if let Some(dir) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(dir).map_err(|e| LlvmError::Io(e.to_string()))?;
        }
        let tmp = Scratch::new()?;
        let object = tmp.0.join("module.o");
        let mut substitutions = vec![(self.codegen.output_arg()?, object.as_path()), (OUT, out)];
        if let Some((p, _)) = &self.runtime {
            substitutions.push((p.to_str().expect("checked runtime path"), p.as_path()));
        }
        self.codegen
            .run(&substitutions, Some(self.emitted.llvm_ir.as_bytes()))?;
        self.linker.run(&substitutions, None)?;
        let output_bytes = fs::metadata(out)
            .map_err(|e| LlvmError::Io(e.to_string()))?
            .len() as usize;
        Ok(LlvmBuildOutput {
            llvm_ir: self.emitted.llvm_ir,
            output_path: out.into(),
            output_bytes,
            target: opts.target.clone(),
            crate_type: CrateType::Bin,
            compiler: self.driver.path.display().to_string(),
            opt_report: self.emitted.opt_report,
            narrow_simd_loops_emitted: self.emitted.narrow_simd_loops_emitted,
        })
    }
}
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Result<Self, LlvmError> {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        loop {
            let path = std::env::temp_dir().join(format!(
                "noesis-link-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(LlvmError::Io(e.to_string())),
            }
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
