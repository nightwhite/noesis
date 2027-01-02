//! Scratch helper built against the exact checked-out library. Not a shipped CLI.
use noesis::nir::llvm::emit_llvm_ir_detailed;
use noesis::nir::{digest_to_hex, lower_n2_module};
use noesis::sys::{parse_sys_noe, verify_sys_module};
use noesis::{blake3_256, CrateType, LlvmBuildOptions, TargetSpec, TargetTriple};

fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    assert_eq!(args.len(), 3, "expected input/output or hash/file");
    if args[1] == "hash" {
        println!(
            "{}",
            digest_to_hex(&blake3_256(&std::fs::read(&args[2]).unwrap()))
        );
        return;
    }
    let code = std::fs::read_to_string(&args[1]).unwrap();
    let ast = parse_sys_noe(&code).unwrap();
    verify_sys_module(&ast).unwrap();
    let nir = lower_n2_module(&ast).unwrap();
    assert!(nir.extern_fns.is_empty());
    let opts = LlvmBuildOptions {
        target: TargetSpec {
            triple: TargetTriple::X86_64Linux,
            opt_level: 3,
            march_native: false,
            prefer_vector_width: None,
            freestanding: false,
        },
        crate_type: CrateType::Bin,
        emit_main_entrypoint: true,
        ..Default::default()
    };
    let out = emit_llvm_ir_detailed(&nir, &opts).unwrap();
    assert!(!out.uses_libm);
    std::fs::write(&args[2], out.llvm_ir).unwrap();
}
