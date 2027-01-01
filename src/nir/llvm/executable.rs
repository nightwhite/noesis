//! The prepared executable is both the cache witness and the build recipe. No second
//! driver/tool discovery between lookup and compilation. Other artifact kinds use v1.
use super::{
    driver::{detect_llvm_clang, LlvmBuildOutput},
    emit::{emit_llvm_ir_detailed, LlvmBuildOptions, LlvmEmitOutput, LlvmError},
    provenance::{field, Job, Scratch, Tool, ToolDigests},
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
        let mut digests = ToolDigests::default();
        let driver = Tool::resolve(&compiler_name, &mut digests)?;
        let runtime = if module.extern_fns.is_empty() {
            None
        } else {
            Some(crate::rt_c::runtime_object(
                &driver,
                &opts.target,
                &mut digests,
            )?)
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
        let jobs = driver.jobs(&args, &mut digests)?;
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
            #[cfg(test)]
            super::provenance::instrumentation::runtime_read(bytes.len() as u64);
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

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod m13_digest_tests {
    use super::*;
    use crate::nir::llvm::{provenance::instrumentation, target::TargetTriple};
    use crate::nir::lower_n2_module;
    use crate::sys::{parse_sys_noe, verify_sys_module};

    #[test]
    fn m13_digest_actual_prepare_counts_tool_reads_without_removing_probes() {
        let plain = "!N2\nfn main -> i64\n  %0:i64 = const 17\n  ret %0\nend\n";
        let runtime = "!N2\nextern fn noesis_rt_live_allocs -> i64\nfn main -> i64\n  %0:i64 = call noesis_rt_live_allocs\n  %1:i64 = const 17\n  %2:i64 = add %0 %1\n  ret %2\nend\n";
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
        let mut read_counts = Vec::new();
        for (name, code, has_runtime) in [("plain", plain, false), ("runtime", runtime, true)] {
            let ast = parse_sys_noe(code).unwrap();
            verify_sys_module(&ast).unwrap();
            let nir = lower_n2_module(&ast).unwrap();
            // Prepare once to prime the runtime-object cache when relevant.
            Executable::prepare(&nir, &opts).unwrap();
            instrumentation::take();
            let prepared = Executable::prepare(&nir, &opts).unwrap();
            let counts = instrumentation::take();
            eprintln!("m13 {name} prepare counts: {counts:?}");
            assert!(counts.version_probes >= 1);
            assert_eq!(counts.trace_probes, 1 + u64::from(has_runtime));
            assert_eq!(counts.platform_probes, 1);
            assert_eq!(counts.job_launches, u64::from(has_runtime));
            assert_eq!(counts.tool_opens, 3 + u64::from(has_runtime));
            assert_eq!(counts.preprocess_reads, u64::from(has_runtime));
            assert_eq!(counts.runtime_reads, u64::from(has_runtime));
            assert!(counts.link_reads > 0 && counts.link_bytes > 0);
            read_counts.push((name, counts.tool_reads, counts.unique_tool_files as u64));
            assert!(counts.tool_bytes > 0);
            let scratch = Scratch::new().unwrap();
            let output = scratch.0.join("out");
            prepared.build(&opts, &output).unwrap();
            assert_eq!(
                std::process::Command::new(&output).status().unwrap().code(),
                Some(17)
            );
        }
        assert!(
            read_counts.iter().all(|(_, reads, unique)| reads == unique),
            "every preparation must hash each distinct file once: {read_counts:?}"
        );
    }
}
