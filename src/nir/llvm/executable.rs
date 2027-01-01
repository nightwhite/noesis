//! The prepared executable is both the cache witness and the build recipe. No second
//! driver/tool discovery between lookup and compilation. Other artifact kinds use v1.
use super::{
    driver::{detect_llvm_clang, LlvmBuildOutput},
    emit::{emit_llvm_ir_detailed, LlvmBuildOptions, LlvmEmitOutput, LlvmError},
    provenance::{field, Job, Scratch, Tool},
    target::CrateType,
};
use crate::nir::{blake3_256, digest_to_hex, Blake3Hasher, NirModule};
use std::{fs, path::Path};

const OUT: &str = "noesis-executable-output";

pub(crate) struct Executable {
    emitted: LlvmEmitOutput,
    compiler_name: String,
    codegen: Job,
    linker: Job,
    link_object: usize,
    digest: [u8; 32],
}
impl Executable {
    pub fn prepare(module: &NirModule, opts: &LlvmBuildOptions) -> Result<Self, LlvmError> {
        debug_assert_eq!(opts.crate_type, CrateType::Bin);
        let emitted = emit_llvm_ir_detailed(module, opts)?;
        // The logical name comes only from detect_llvm_clang's fixed candidate list.
        // Do not expose driver installation paths (or newlines in them) to metadata/MCP.
        let compiler_name = detect_llvm_clang()?;
        let driver = Tool::resolve(&compiler_name)?;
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
        let [codegen, mut linker]: [Job; 2] = jobs.try_into().map_err(|_| {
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
        if let Some((path, id)) = &runtime {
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
        codegen.identify(&mut h, &[(codegen.output_index()?, 1)]);
        let platform_dirs = codegen
            .tool
            .platform_library_dirs(opts.target.triple.triple_str())?;
        let (link_object, slots) = linker.bind_link_inputs(&mut h, obj, rt_path, &platform_dirs)?;
        linker.identify(&mut h, &slots);
        Ok(Self {
            emitted,
            compiler_name,
            codegen,
            linker,
            link_object,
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
        self.codegen.run(
            &[(self.codegen.output_index()?, object.as_path())],
            Some(self.emitted.llvm_ir.as_bytes()),
        )?;
        self.linker.run(
            &[
                (self.link_object, object.as_path()),
                (self.linker.output_index()?, out),
            ],
            None,
        )?;
        let output_bytes = fs::metadata(out)
            .map_err(|e| LlvmError::Io(e.to_string()))?
            .len() as usize;
        Ok(LlvmBuildOutput {
            llvm_ir: self.emitted.llvm_ir,
            output_path: out.into(),
            output_bytes,
            target: opts.target.clone(),
            crate_type: CrateType::Bin,
            compiler: self.compiler_name,
            opt_report: self.emitted.opt_report,
            narrow_simd_loops_emitted: self.emitted.narrow_simd_loops_emitted,
        })
    }
}
