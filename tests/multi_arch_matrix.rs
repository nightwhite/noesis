use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::core_lib::core_modules;
use noesis::release_matrix::{
    build_lto_pipeline, collect_n2_profile, collect_reflex_profile, compile_bitcode_unit,
    compile_module_for_target, compile_source_for_target, compile_target_artifact,
    compile_with_pgo, emit_retargeted_llvm_ir, inject_branch_weights_llvm_ir, inspect_bitcode,
    inspect_object, lower_verified_source_to_nir, run_tier1_matrix, BinaryFormat, BranchCounter,
    CrossCompileOptions, ExecutionProfile, LtoLinkKind, LtoMode, LtoModuleInput, MatrixConfig,
    PgoArg, PgoCompileConfig, PgoMode, ReleaseArtifactKind, TargetArch, Tier1Target,
    COFF_MACHINE_AMD64, ELF_MACHINE_AARCH64, ELF_MACHINE_ARM, ELF_MACHINE_RISCV,
    ELF_MACHINE_X86_64, MACHO_CPU_TYPE_ARM64, MACHO_MAGIC_64_LE,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
static TEST_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut p = std::env::temp_dir();
    if ext.is_empty() {
        p.push(format!("noesis_m8_test_{tag}_{pid}_{seq}"));
    } else {
        p.push(format!("noesis_m8_test_{tag}_{pid}_{seq}.{ext}"));
    }
    p
}

struct LoadedSharedLib {
    handle: *mut c_void,
    path: PathBuf,
}

impl LoadedSharedLib {
    fn open(path: PathBuf) -> Self {
        let c_path = CString::new(path.to_str().expect("non-UTF8 temp path")).unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        assert!(
            !handle.is_null(),
            "dlopen failed on compiled shared library `{}`",
            path.display()
        );
        Self { handle, path }
    }

    unsafe fn sym<T>(&self, name: &str) -> T {
        let c_name = CString::new(name).unwrap();
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        assert!(
            !ptr.is_null(),
            "symbol `{name}` missing from `{}`",
            self.path.display()
        );
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

impl Drop for LoadedSharedLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

fn read_systems_kernels() -> String {
    fs::read_to_string("examples/sys/systems_kernels.noe")
        .expect("failed to read examples/sys/systems_kernels.noe")
}

// ============================================================================
// 1. Target Table, Parser, and 32-bit vs 64-bit LLVM IR Retargeting
// ============================================================================

#[test]
fn tier1_target_metadata_and_parser_roundtrip() {
    assert_eq!(Tier1Target::ALL.len(), 8);

    for &t in &Tier1Target::ALL {
        assert_eq!(
            Tier1Target::parse(t.triple()),
            Some(t),
            "parse failed for triple {}",
            t.triple()
        );
        assert_eq!(
            Tier1Target::parse(t.short_name()),
            Some(t),
            "parse failed for short_name {}",
            t.short_name()
        );
        assert!(!t.datalayout().is_empty());
        assert!(!t.description().is_empty());
    }

    assert_eq!(Tier1Target::Wasm32Simd128.pointer_width_bits(), 32);
    assert_eq!(Tier1Target::Wasm32Simd128.usize_llvm_ty(), "i32");
    assert_eq!(Tier1Target::Thumbv7emNoStd.pointer_width_bits(), 32);
    assert_eq!(Tier1Target::Thumbv7emNoStd.usize_llvm_ty(), "i32");
    assert_eq!(Tier1Target::Riscv64NoStd.pointer_width_bits(), 64);
    assert_eq!(Tier1Target::Riscv64NoStd.usize_llvm_ty(), "i64");
    assert_eq!(Tier1Target::X86_64WindowsMsvc.object_extension(), "obj");
    assert!(Tier1Target::Riscv64NoStd.is_no_std());
    assert!(Tier1Target::Thumbv7emNoStd.is_no_std());
    assert!(!Tier1Target::X86_64LinuxGnu.is_no_std());

    // Friendly aliases
    assert_eq!(
        Tier1Target::parse("musl"),
        Some(Tier1Target::X86_64LinuxMusl)
    );
    assert_eq!(
        Tier1Target::parse("apple-silicon"),
        Some(Tier1Target::Aarch64AppleDarwin)
    );
    assert_eq!(
        Tier1Target::parse("msvc"),
        Some(Tier1Target::X86_64WindowsMsvc)
    );
    assert_eq!(
        Tier1Target::parse("riscv64imac-unknown-none"),
        Some(Tier1Target::Riscv64NoStd)
    );
    assert_eq!(
        Tier1Target::parse("cortex-m4"),
        Some(Tier1Target::Thumbv7emNoStd)
    );
    assert_eq!(Tier1Target::parse("unknown-bogus-triple"), None);
}

#[test]
fn retargeted_llvm_ir_32bit_vs_64bit_and_clean_attributes() {
    let src = read_systems_kernels();
    let nir = lower_verified_source_to_nir(&src).expect("failed to lower systems_kernels.noe");

    for &target in &Tier1Target::ALL {
        let emitted = emit_retargeted_llvm_ir(&nir, target, "noesis", true, false)
            .expect("emit_retargeted_llvm_ir failed");
        let ir = &emitted.llvm_ir;

        assert!(
            ir.contains(&format!("target triple = \"{}\"", target.triple())),
            "missing target triple for {target}"
        );
        assert!(
            ir.contains(&format!("target datalayout = \"{}\"", target.datalayout())),
            "missing target datalayout for {target}"
        );
        assert!(
            !ir.contains("prefer-vector-width"),
            "host-specific prefer-vector-width leaked into cross target {target}"
        );

        if target == Tier1Target::Wasm32Simd128 {
            assert!(
                ir.contains("\"target-features\"=\"+simd128\""),
                "wasm32 missing +simd128 feature"
            );
        } else {
            assert!(
                !ir.contains("+simd128"),
                "wasm32 +simd128 feature leaked onto non-wasm target {target}"
            );
        }

        // Verify 32-bit `i32` vs 64-bit `i64` pointer/usize lowering on `json_delim_scan(ro<u8>)`.
        let expected_sig_param = if target.pointer_width_bits() == 32 {
            "i32 %p0_len"
        } else {
            "i64 %p0_len"
        };
        assert!(
            ir.contains(expected_sig_param),
            "expected `{expected_sig_param}` in LLVM IR for {target}"
        );
    }
}

// ============================================================================
// 2. All 8 Tier-1 Targets: Binary Header Magic & CPU Machine Verification
// ============================================================================

#[test]
fn systems_kernels_all_8_tier1_targets_exact_magic_and_machine_codes() {
    let src = read_systems_kernels();
    let nir = lower_verified_source_to_nir(&src).expect("lower failed");

    for &target in &Tier1Target::ALL {
        let out = tmp_path(target.short_name(), target.object_extension());
        let opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Object);
        let art = compile_module_for_target(&nir, &opts, &out)
            .unwrap_or_else(|e| panic!("compile failed for {target}: {e}"));
        let _ = fs::remove_file(&out);

        assert!(art.bytes.len() > 64, "tiny object for {target}");
        let insp = inspect_object(&art.bytes)
            .unwrap_or_else(|e| panic!("inspect_object failed for {target}: {e}"));

        // Verify exact raw magic bytes AND parsed binary inspection fields per target.
        match target {
            Tier1Target::X86_64LinuxGnu | Tier1Target::X86_64LinuxMusl => {
                assert_eq!(&art.bytes[0..5], b"\x7fELF\x02");
                assert_eq!(insp.format, BinaryFormat::Elf64);
                assert_eq!(insp.arch, TargetArch::X86_64);
                assert_eq!(insp.machine_id, ELF_MACHINE_X86_64);
                assert!(insp.is_64_bit);
            }
            Tier1Target::Aarch64LinuxGnu => {
                assert_eq!(&art.bytes[0..5], b"\x7fELF\x02");
                assert_eq!(insp.format, BinaryFormat::Elf64);
                assert_eq!(insp.arch, TargetArch::Aarch64);
                assert_eq!(insp.machine_id, ELF_MACHINE_AARCH64);
                assert!(insp.is_64_bit);
            }
            Tier1Target::Aarch64AppleDarwin => {
                let magic = u32::from_le_bytes(art.bytes[0..4].try_into().unwrap());
                assert_eq!(magic, MACHO_MAGIC_64_LE);
                assert_eq!(insp.format, BinaryFormat::MachO64);
                assert_eq!(insp.arch, TargetArch::Aarch64);
                assert_eq!(insp.machine_id, MACHO_CPU_TYPE_ARM64);
                assert!(insp.is_64_bit);
            }
            Tier1Target::X86_64WindowsMsvc => {
                let machine = u16::from_le_bytes(art.bytes[0..2].try_into().unwrap());
                assert_eq!(u32::from(machine), COFF_MACHINE_AMD64);
                assert_eq!(insp.format, BinaryFormat::Coff);
                assert_eq!(insp.arch, TargetArch::X86_64);
                assert_eq!(insp.machine_id, COFF_MACHINE_AMD64);
            }
            Tier1Target::Wasm32Simd128 => {
                assert_eq!(&art.bytes[0..8], b"\0asm\x01\0\0\0");
                assert_eq!(insp.format, BinaryFormat::Wasm);
                assert_eq!(insp.arch, TargetArch::Wasm32);
                assert_eq!(insp.machine_id, 1);
                assert!(!insp.is_64_bit);
            }
            Tier1Target::Riscv64NoStd => {
                assert_eq!(&art.bytes[0..5], b"\x7fELF\x02");
                assert_eq!(insp.format, BinaryFormat::Elf64);
                assert_eq!(insp.arch, TargetArch::Riscv64);
                assert_eq!(insp.machine_id, ELF_MACHINE_RISCV);
                assert!(insp.is_64_bit);
                assert!(insp.is_no_std_clean);
            }
            Tier1Target::Thumbv7emNoStd => {
                assert_eq!(&art.bytes[0..5], b"\x7fELF\x01");
                assert_eq!(insp.format, BinaryFormat::Elf32);
                assert_eq!(insp.arch, TargetArch::ArmThumb);
                assert_eq!(insp.machine_id, ELF_MACHINE_ARM);
                assert!(!insp.is_64_bit);
                assert!(insp.is_no_std_clean);
            }
        }

        assert!(
            insp.text_size_bytes > 0,
            "expected non-zero code section size for {target}"
        );
        assert!(
            !insp.has_eh_frame,
            "unexpected .eh_frame unwind table on {target}"
        );
        assert!(
            insp.defined_symbols
                .iter()
                .any(|s| s.ends_with("noesis_soa_tick_filter")),
            "missing noesis_soa_tick_filter in defined symbols for {target}: {:?}",
            insp.defined_symbols
        );
        assert!(
            insp.defined_symbols
                .iter()
                .any(|s| s.ends_with("noesis_json_delim_scan")),
            "missing noesis_json_delim_scan in defined symbols for {target}: {:?}",
            insp.defined_symbols
        );
    }
}

#[test]
fn stdlib_core_utf8_compiles_all_8_tier1_targets() {
    let src = fs::read_to_string("stdlib/core/utf8.noe").expect("read utf8.noe");
    let cfg = MatrixConfig::all_tier1()
        .with_module_name("core::utf8")
        .with_reproducibility(false)
        .with_lto_modes(Vec::new());
    let report = run_tier1_matrix(&src, &cfg).expect("utf8 matrix failed");
    assert_eq!(report.passed_target_count(), 8, "{}", report.to_markdown());
    assert!(report.all_passed());
    assert!(report.all_no_std_clean());
}

#[test]
fn stdlib_core_q8_tensor_compiles_all_8_tier1_targets() {
    let src = fs::read_to_string("stdlib/core/q8_tensor.noe").expect("read q8_tensor.noe");
    let cfg = MatrixConfig::all_tier1()
        .with_module_name("core::q8_tensor")
        .with_reproducibility(false)
        .with_lto_modes(Vec::new());
    let report = run_tier1_matrix(&src, &cfg).expect("q8_tensor matrix failed");
    assert_eq!(report.passed_target_count(), 8, "{}", report.to_markdown());
    assert!(report.all_passed());
    assert!(report.all_no_std_clean());
}

#[test]
fn stdlib_core_blake3_compiles_all_8_tier1_targets() {
    let src = fs::read_to_string("stdlib/core/blake3.noe").expect("read blake3.noe");
    let cfg = MatrixConfig::all_tier1()
        .with_module_name("core::blake3")
        .with_reproducibility(false)
        .with_lto_modes(Vec::new());
    let report = run_tier1_matrix(&src, &cfg).expect("blake3 matrix failed");
    assert_eq!(report.passed_target_count(), 8, "{}", report.to_markdown());
    assert!(report.all_passed());
    assert!(report.all_no_std_clean());
}

#[test]
fn stdlib_core_arena_vec_and_sort_compile_all_8_tier1_targets() {
    for path in ["stdlib/core/arena_vec.noe", "stdlib/core/sort.noe"] {
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let cfg = MatrixConfig::all_tier1()
            .with_module_name(path)
            .with_reproducibility(false)
            .with_lto_modes(Vec::new());
        let report = run_tier1_matrix(&src, &cfg).unwrap_or_else(|e| panic!("{path} matrix: {e}"));
        assert_eq!(
            report.passed_target_count(),
            8,
            "{path} failed:\n{}",
            report.to_markdown()
        );
        assert!(report.all_no_std_clean());
    }
}

#[test]
fn stdlib_core_all_9_modules_bare_metal_no_std_riscv64_and_thumbv7em() {
    let modules = core_modules();
    assert_eq!(modules.len(), 9, "expected all 9 stdlib/core modules");

    for core_mod in modules {
        let cfg = MatrixConfig::all_tier1()
            .with_module_name(core_mod.module_path)
            .with_targets(vec![Tier1Target::Riscv64NoStd, Tier1Target::Thumbv7emNoStd])
            .with_reproducibility(false)
            .with_lto_modes(Vec::new());
        let report = run_tier1_matrix(core_mod.source, &cfg)
            .unwrap_or_else(|e| panic!("{} bare-metal matrix failed: {e}", core_mod.module_path));

        assert!(
            report.all_passed(),
            "{} failed bare-metal no_std matrix:\n{}",
            core_mod.module_path,
            report.to_markdown()
        );
        assert!(report.all_no_std_clean());

        let rv = report.target_entry(Tier1Target::Riscv64NoStd).unwrap();
        assert_eq!(rv.format, BinaryFormat::Elf64);
        assert_eq!(rv.machine_id, ELF_MACHINE_RISCV);
        assert!(!rv.has_eh_frame);
        assert!(rv.forbidden_no_std_symbols.is_empty());

        let arm = report.target_entry(Tier1Target::Thumbv7emNoStd).unwrap();
        assert_eq!(arm.format, BinaryFormat::Elf32);
        assert_eq!(arm.machine_id, ELF_MACHINE_ARM);
        assert!(!arm.has_eh_frame);
        assert!(arm.forbidden_no_std_symbols.is_empty());
    }
}

// ============================================================================
// 3. Real Per-Architecture Assembly Instruction Verification
// ============================================================================

#[test]
fn asm_verification_x86_64_sse_avx_instructions() {
    let src = read_systems_kernels();
    for target in [Tier1Target::X86_64LinuxGnu, Tier1Target::X86_64LinuxMusl] {
        let out = tmp_path(target.short_name(), "s");
        let opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Assembly);
        let art = compile_source_for_target(&src, &opts, &out).expect("x86_64 asm failed");
        let _ = fs::remove_file(&out);
        let asm = String::from_utf8(art.bytes).expect("asm UTF-8");

        assert!(asm.contains("noesis_soa_tick_filter:"));
        assert!(
            asm.contains("%xmm") || asm.contains("%ymm") || asm.contains("%zmm"),
            "expected SSE/AVX vector registers in x86_64 asm"
        );
        assert!(
            asm.contains("mulps")
                || asm.contains("mulss")
                || asm.contains("vmul")
                || asm.contains("vfmadd"),
            "expected SSE/AVX float multiply instructions in x86_64 asm"
        );
        assert!(
            asm.contains("pcmpeqb") || asm.contains("vpcmpeqb"),
            "expected SIMD byte-compare instruction in json_delim_scan x86_64 asm"
        );
    }
}

#[test]
fn asm_verification_aarch64_linux_and_apple_darwin_neon_fma() {
    let src = read_systems_kernels();
    for target in [
        Tier1Target::Aarch64LinuxGnu,
        Tier1Target::Aarch64AppleDarwin,
    ] {
        let out = tmp_path(target.short_name(), "s");
        let opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Assembly);
        let art = compile_source_for_target(&src, &opts, &out).expect("aarch64 asm failed");
        let _ = fs::remove_file(&out);
        let asm = String::from_utf8(art.bytes).expect("asm UTF-8");

        if target == Tier1Target::Aarch64AppleDarwin {
            assert!(
                asm.contains("_noesis_soa_tick_filter:"),
                "expected Mach-O leading underscore symbol on Apple Silicon"
            );
        } else {
            assert!(asm.contains("noesis_soa_tick_filter:"));
        }

        // Authentic ARM64 NEON SIMD & FMA instructions
        assert!(
            asm.contains("fmla") || asm.contains("fmadd") || asm.contains("fmul"),
            "expected AArch64 FMA/NEON float instructions for {target}"
        );
        assert!(
            asm.contains(".4s") || asm.contains(".16b") || asm.contains("cmeq"),
            "expected AArch64 NEON vector lanes (.4s/.16b/cmeq) for {target}"
        );
    }
}

#[test]
fn asm_verification_riscv64_bare_metal_rv64_instructions() {
    let src = read_systems_kernels();
    let out = tmp_path("riscv64_asm", "s");
    let opts =
        CrossCompileOptions::for_target(Tier1Target::Riscv64NoStd, ReleaseArtifactKind::Assembly);
    let art = compile_source_for_target(&src, &opts, &out).expect("riscv64 asm failed");
    let _ = fs::remove_file(&out);
    let asm = String::from_utf8(art.bytes).expect("asm UTF-8");

    assert!(asm.contains("noesis_json_delim_scan:"));
    assert!(
        asm.contains("rv64"),
        "expected RV64 architecture attribute in riscv64 asm"
    );
    assert!(
        asm.contains("addi")
            && (asm.contains("sd\t") || asm.contains("ld\t") || asm.contains("lbu\t")),
        "expected authentic RV64 integer/load/store instructions"
    );
    assert!(asm.contains("\tret"), "expected RV64 ret instruction");
    assert!(
        !asm.contains(".cfi_startproc"),
        "bare-metal riscv64 should not emit unwind CFI directives"
    );
}

#[test]
fn asm_verification_thumbv7em_cortex_m4f_thumb2_instructions() {
    let src = read_systems_kernels();
    let out = tmp_path("thumbv7em_asm", "s");
    let opts =
        CrossCompileOptions::for_target(Tier1Target::Thumbv7emNoStd, ReleaseArtifactKind::Assembly);
    let art = compile_source_for_target(&src, &opts, &out).expect("thumbv7em asm failed");
    let _ = fs::remove_file(&out);
    let asm = String::from_utf8(art.bytes).expect("asm UTF-8");

    assert!(asm.contains("noesis_soa_tick_filter:"));
    assert!(
        asm.contains(".thumb_func") || asm.contains(".syntax unified"),
        "expected Thumb-2 unified syntax directives"
    );
    assert!(
        asm.contains("vfma.f32")
            || asm.contains("vmul.f32")
            || asm.contains("vadd.f32")
            || asm.contains("vldr"),
        "expected Cortex-M4F hard-float VFPv4 instructions in thumbv7em asm"
    );
    assert!(
        asm.contains("bx\tlr")
            || asm.contains("pop")
            || asm.contains("it\t")
            || asm.contains("ldrb"),
        "expected Thumb-2 control/memory instructions"
    );
}

#[test]
fn asm_verification_wasm32_simd128_v128_instructions() {
    let src = read_systems_kernels();
    let out = tmp_path("wasm32_asm", "s");
    let opts =
        CrossCompileOptions::for_target(Tier1Target::Wasm32Simd128, ReleaseArtifactKind::Assembly);
    let art = compile_source_for_target(&src, &opts, &out).expect("wasm32 asm failed");
    let _ = fs::remove_file(&out);
    let asm = String::from_utf8(art.bytes).expect("asm UTF-8");

    assert!(asm.contains("noesis_json_delim_scan:"));
    assert!(
        asm.contains("v128.load") || asm.contains("v128.const"),
        "expected WebAssembly SIMD128 `v128.*` instructions in wasm32 asm"
    );
    assert!(
        asm.contains("i8x16.") || asm.contains("f32x4."),
        "expected WebAssembly SIMD128 lane instructions (`i8x16.*` / `f32x4.*`)"
    );
}

// ============================================================================
// 4. Bare-Metal `no_std` Hygiene & Adversarial Inspector Self-Test
// ============================================================================

#[test]
fn bare_metal_no_std_systems_kernels_zero_eh_frame_zero_libc() {
    let src = read_systems_kernels();
    for target in [Tier1Target::Riscv64NoStd, Tier1Target::Thumbv7emNoStd] {
        let out = tmp_path(&format!("nostd_{}", target.short_name()), "o");
        let opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Object);
        let art = compile_source_for_target(&src, &opts, &out).expect("no_std compile failed");
        let _ = fs::remove_file(&out);

        let insp = inspect_object(&art.bytes).expect("inspect_object failed");
        assert!(!insp.has_eh_frame, "{target} emitted unexpected .eh_frame");
        assert!(
            insp.forbidden_no_std_symbols.is_empty(),
            "{target} referenced forbidden libc symbols: {:?}",
            insp.forbidden_no_std_symbols
        );
        assert!(insp.is_no_std_clean, "{target} failed no_std cleanliness");
        for forbidden in [
            "malloc",
            "calloc",
            "free",
            "printf",
            "abort",
            "_Unwind_Resume",
        ] {
            assert!(
                !insp.undefined_symbols.iter().any(|s| s == forbidden),
                "{target} unexpectedly imports `{forbidden}`"
            );
        }
    }
}

#[test]
fn inspector_detects_eh_frame_and_forbidden_libc_symbols() {
    // Adversarial IR that deliberately calls `malloc` and `printf` and has `uwtable` -> `.eh_frame`.
    let dirty_ir = r#"
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "riscv64-unknown-none-elf"

declare ptr @malloc(i64)
declare i32 @printf(ptr, ...)

define ptr @dirty_fn(i64 %n) uwtable {
entry:
  %p = call ptr @malloc(i64 %n)
  %r = call i32 (ptr, ...) @printf(ptr %p)
  ret ptr %p
}
"#;
    let out = tmp_path("dirty_nostd", "o");
    let opts =
        CrossCompileOptions::for_target(Tier1Target::Riscv64NoStd, ReleaseArtifactKind::Object);
    let art = compile_target_artifact(dirty_ir, &opts, false, &out).expect("dirty compile failed");
    let _ = fs::remove_file(&out);

    let insp = inspect_object(&art.bytes).expect("inspect dirty object failed");
    assert!(
        insp.has_eh_frame,
        "inspector failed to detect .eh_frame on uwtable function; sections={:?}",
        insp.section_names
    );
    assert!(
        insp.forbidden_no_std_symbols.iter().any(|s| s == "malloc"),
        "inspector missed `malloc` in {:?}",
        insp.undefined_symbols
    );
    assert!(
        insp.forbidden_no_std_symbols.iter().any(|s| s == "printf"),
        "inspector missed `printf` in {:?}",
        insp.undefined_symbols
    );
    assert!(!insp.is_no_std_clean);
}

// ============================================================================
// 5. Real ThinLTO & Full LTO Bitcode Summary Verification & Multi-Module Link
// ============================================================================

#[test]
fn bitcode_emission_and_bitstream_thinlto_vs_full_lto_summaries() {
    let src = read_systems_kernels();
    let host = Tier1Target::host();
    let unit = LtoModuleInput::from_source("systems_kernels", &src, host, "noesis")
        .expect("LtoModuleInput failed");

    for mode in [LtoMode::Off, LtoMode::Thin, LtoMode::Full] {
        let bc_path = tmp_path(&format!("bc_{}", mode.name()), "bc");
        let rep = compile_bitcode_unit(&unit, mode, host, 3, &bc_path)
            .unwrap_or_else(|e| panic!("bitcode compile failed for {mode}: {e}"));
        let _ = fs::remove_file(&bc_path);

        assert_eq!(&rep.bytes[0..4], b"BC\xc0\xde");
        let bc_insp = inspect_bitcode(&rep.bytes).expect("inspect_bitcode failed");
        assert!(bc_insp.has_module_block);
        assert!(bc_insp.has_strtab_block);

        match mode {
            LtoMode::Off => {
                assert!(!bc_insp.has_thinlto_summary);
                assert!(!bc_insp.has_full_lto_summary);
            }
            LtoMode::Thin => {
                assert!(
                    bc_insp.has_thinlto_summary,
                    "ThinLTO bitcode missing GLOBALVAL_SUMMARY_BLOCK (20)"
                );
            }
            LtoMode::Full => {
                assert!(
                    bc_insp.has_full_lto_summary,
                    "Full LTO bitcode missing FULL_LTO_GLOBALVAL_SUMMARY_BLOCK (24)"
                );
            }
        }
    }
}

#[test]
fn thinlto_multi_module_link_and_native_bit_exact_parity() {
    let host = Tier1Target::host();
    let sys_src = read_systems_kernels();
    let utf8_src = fs::read_to_string("stdlib/core/utf8.noe").expect("read utf8.noe");

    let mod_sys = LtoModuleInput::from_source("systems_kernels", &sys_src, host, "noesis").unwrap();
    let mod_utf8 = LtoModuleInput::from_source("utf8", &utf8_src, host, "noesis").unwrap();

    let so_path = tmp_path("thinlto_multi", "so");
    let res = build_lto_pipeline(
        &[mod_sys, mod_utf8],
        LtoMode::Thin,
        host,
        LtoLinkKind::SharedLib,
        3,
        &so_path,
    )
    .expect("ThinLTO multi-module link failed");

    assert_eq!(res.bitcode_units.len(), 2);
    assert!(res
        .bitcode_units
        .iter()
        .all(|u| u.inspection.has_thinlto_summary));
    assert_eq!(res.linked_inspection.format, BinaryFormat::Elf64);

    let lib = LoadedSharedLib::open(so_path);
    unsafe {
        let fn_tick: unsafe extern "C" fn(
            *const f32,
            usize,
            *const f32,
            usize,
            *const u32,
            usize,
            f32,
        ) -> f32 = lib.sym("noesis_soa_tick_filter");
        let prices = [10.0_f32, 20.0, 5.0, 30.0];
        let qtys = [2.0_f32, 3.0, 1.0, 4.0];
        let flags = [1_u32, 0, 1, 3];
        let sum = fn_tick(
            prices.as_ptr(),
            prices.len(),
            qtys.as_ptr(),
            qtys.len(),
            flags.as_ptr(),
            flags.len(),
            -8.0_f32,
        );
        assert!((sum - 124.0).abs() < 1e-4, "ThinLTO soa_tick_filter={sum}");

        let fn_ascii: unsafe extern "C" fn(*const u8, usize) -> bool =
            lib.sym("noesis_utf8_is_ascii");
        let ascii = b"Noesis ThinLTO Multi-Module OK!";
        let utf8 = "Noesis Νόησις".as_bytes();
        assert!(fn_ascii(ascii.as_ptr(), ascii.len()));
        assert!(!fn_ascii(utf8.as_ptr(), utf8.len()));
    }
}

#[test]
fn full_lto_multi_module_shared_lib_and_relocatable_obj() {
    let host = Tier1Target::host();
    let sys_src = read_systems_kernels();
    let q8_src = fs::read_to_string("stdlib/core/q8_tensor.noe").expect("read q8_tensor.noe");

    let mod_sys = LtoModuleInput::from_source("systems_kernels", &sys_src, host, "sys").unwrap();
    let mod_q8 = LtoModuleInput::from_source("q8_tensor", &q8_src, host, "q8").unwrap();

    // 1. Full LTO -> Shared library (.so) + live FFI execution parity
    let so_path = tmp_path("fulllto_multi", "so");
    let res_so = build_lto_pipeline(
        &[mod_sys.clone(), mod_q8.clone()],
        LtoMode::Full,
        host,
        LtoLinkKind::SharedLib,
        3,
        &so_path,
    )
    .expect("Full LTO .so build failed");

    assert!(res_so
        .bitcode_units
        .iter()
        .all(|u| u.inspection.has_full_lto_summary));

    let lib = LoadedSharedLib::open(so_path);
    unsafe {
        let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 = lib.sym("sys_json_delim_scan");
        let payload = br#"{"k1":[1,2,3],"k2":{"a":4}}"#;
        assert_eq!(fn_scan(payload.as_ptr(), payload.len()), 10);

        let fn_dot: unsafe extern "C" fn(*const f32, usize, *const u8, usize, f32, f32) -> f32 =
            lib.sym("q8_q8_dot_f32");
        let q = [1.0_f32, 2.0, 3.0, 4.0];
        let w = [10u8, 20, 30, 40];
        let got = fn_dot(q.as_ptr(), q.len(), w.as_ptr(), w.len(), 0.5_f32, 0.0_f32);
        // (1*10 + 2*20 + 3*30 + 4*40) * 0.5 = 300 * 0.5 = 150.0
        assert!((got - 150.0).abs() < 1e-4, "Full LTO q8_dot_f32={got}");
    }

    // 2. Full LTO -> Merged relocatable object (.o)
    let obj_path = tmp_path("fulllto_merged", "o");
    let res_obj = build_lto_pipeline(
        &[mod_sys, mod_q8],
        LtoMode::Full,
        host,
        LtoLinkKind::RelocatableObj,
        3,
        &obj_path,
    )
    .expect("Full LTO relocatable .o build failed");
    let _ = fs::remove_file(&obj_path);

    assert_eq!(res_obj.linked_inspection.format, BinaryFormat::Elf64);
    assert!(res_obj.linked_inspection.text_size_bytes > 0);
    assert!(res_obj
        .linked_inspection
        .defined_symbols
        .iter()
        .any(|s| s == "sys_json_delim_scan"));
    assert!(res_obj
        .linked_inspection
        .defined_symbols
        .iter()
        .any(|s| s == "q8_q8_dot_f32"));
}

#[test]
fn lto_cross_module_call_and_inlining_thin_and_full() {
    let host = Tier1Target::host();
    // Module A exports helper `noesis_mix_step`; Module B calls it across translation units.
    let ir_a = r#"
define i64 @noesis_mix_step(i64 %x) #0 {
entry:
  %m = mul i64 %x, 7
  %r = add i64 %m, 3
  ret i64 %r
}
attributes #0 = { nounwind "no-trapping-math"="true" }
"#;
    let ir_b = r#"
declare i64 @noesis_mix_step(i64) nounwind

define i64 @noesis_cross_tu_sum(i64 %n) #0 {
entry:
  %z = icmp sle i64 %n, 0
  br i1 %z, label %done, label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %ni, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %nacc, %loop ]
  %s = call i64 @noesis_mix_step(i64 %i)
  %nacc = add i64 %acc, %s
  %ni = add i64 %i, 1
  %cont = icmp slt i64 %ni, %n
  br i1 %cont, label %loop, label %done
done:
  %res = phi i64 [ 0, %entry ], [ %nacc, %loop ]
  ret i64 %res
}
attributes #0 = { nounwind "no-trapping-math"="true" }
"#;

    let unit_a = LtoModuleInput::from_raw_ir("unit_a", ir_a, host, false);
    let unit_b = LtoModuleInput::from_raw_ir("unit_b", ir_b, host, false);

    for mode in [LtoMode::Thin, LtoMode::Full] {
        let so_path = tmp_path(&format!("cross_inline_{}", mode.name()), "so");
        let res = build_lto_pipeline(
            &[unit_a.clone(), unit_b.clone()],
            mode,
            host,
            LtoLinkKind::SharedLib,
            3,
            &so_path,
        )
        .unwrap_or_else(|e| panic!("cross-TU LTO {mode} failed: {e}"));
        assert_eq!(res.bitcode_units.len(), 2);

        let lib = LoadedSharedLib::open(so_path);
        unsafe {
            let fn_sum: unsafe extern "C" fn(i64) -> i64 = lib.sym("noesis_cross_tu_sum");
            for n in [0i64, 1, 10, 100, 10_000, 1_000_000_000] {
                let expected = 7_i64 * (n * (n - 1) / 2) + 3 * n;
                let t0 = std::time::Instant::now();
                let got = fn_sum(n);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(got, expected, "cross-TU LTO {mode} mismatch at n={n}");
                if n == 1_000_000_000 {
                    // Only possible in < 50ms when ThinLTO/Full LTO cross-module inlines
                    // `noesis_mix_step` from unit_a into unit_b and collapses the loop to O(1)!
                    assert!(
                        elapsed_ms < 50.0,
                        "expected cross-TU LTO {mode} inlining + closed-form fold (<50ms), took {elapsed_ms:.2}ms"
                    );
                }
            }
        }

        // Also verify merged relocatable `.o` resolves `noesis_mix_step` with zero undefined symbols.
        let obj_path = tmp_path(&format!("cross_inline_obj_{}", mode.name()), "o");
        let obj_res = build_lto_pipeline(
            &[unit_a.clone(), unit_b.clone()],
            mode,
            host,
            LtoLinkKind::RelocatableObj,
            3,
            &obj_path,
        )
        .unwrap_or_else(|e| panic!("cross-TU LTO {mode} relocatable obj failed: {e}"));
        let _ = fs::remove_file(&obj_path);
        assert!(
            obj_res.linked_inspection.undefined_symbols.is_empty(),
            "expected zero unresolved cross-TU symbols for {mode}, got {:?}",
            obj_res.linked_inspection.undefined_symbols
        );
    }
}

// ============================================================================
// 6. Real Profile-Guided Optimization (PGO): NirInterp + !N2 + !prof Metadata
// ============================================================================

#[test]
fn pgo_reflex_n1_nir_interp_collection_and_branch_weights_injection() {
    // `!N1` reflex capsule with a lazy conditional branch (`? (> r0 0) (* r0 3) (+ r0 1)`).
    let n1_src = "!N1 1\n@ ? > r0 0 * r0 3 + r0 1\n";
    let nir = lower_verified_source_to_nir(n1_src).expect("lower !N1 failed");

    // 95 hot-true inputs + 5 cold-false inputs
    let mut training: Vec<Vec<f64>> = Vec::with_capacity(100);
    for i in 1..=95 {
        training.push(vec![i as f64]);
    }
    for i in 1..=5 {
        training.push(vec![-(i as f64)]);
    }

    let profile = collect_reflex_profile(&nir, &training).expect("collect_reflex_profile failed");
    let fp = profile
        .functions
        .values()
        .next()
        .expect("missing reflex function profile");
    assert_eq!(fp.invocations, 100);
    assert_eq!(fp.total_branch_true, 95);
    assert_eq!(fp.total_branch_false, 5);
    assert!(!profile.profile_hash_hex().is_empty());

    let host = Tier1Target::host();
    let obj_path = tmp_path("pgo_reflex_n1", host.object_extension());
    let res = compile_with_pgo(
        &nir,
        host,
        ReleaseArtifactKind::Object,
        "noesis",
        &PgoCompileConfig::use_ir_profile(profile),
        &obj_path,
    )
    .expect("PGO compile for !N1 failed");
    let _ = fs::remove_file(&obj_path);

    let inj = res.injection.expect("expected PgoInjectionReport");
    assert_eq!(inj.annotated_functions, 1);
    assert!(inj.annotated_branches >= 1);
    assert!(inj.llvm_ir.contains("!\"function_entry_count\", i64 100"));
    assert!(inj.llvm_ir.contains("!\"branch_weights\", i32 95, i32 5"));
    assert!(inj.llvm_ir.contains(", !prof !"));

    let insp = inspect_object(&res.artifact.bytes).expect("inspect PGO !N1 obj failed");
    assert_eq!(insp.format, host.expected_binary_format());
    assert!(insp.text_size_bytes > 0);
}

#[test]
fn pgo_n2_branch_profiling_metadata_injection_and_native_bit_exact_parity() {
    // `!N2` kernel with a strongly skewed hot branch (`x < threshold`) and cold `else_br`.
    let n2_u64_src = r#"!N2

fn pgo_skewed_dispatch %0:ro<u64> %1:u64 -> u64
  %2:usize = len %0
  var %3:u64 = 0
  for_range %4 0 %2
    %5:u64 = ld %0 %4
    %6:bool = lt %5 %1
    if_cond %6
      %7:u64 = mul %5 3
      %8:u64 = add %7 1
      %9:u64 = add %3 %8
      set %3 = %9
    else_br
      %10:u64 = mul %5 11
      %11:u64 = add %10 7
      %12:u64 = xor %3 %11
      set %3 = %12
    end
  end
  ret %3
end
"#;
    let nir = lower_verified_source_to_nir(n2_u64_src).expect("lower n2_u64_src failed");

    // Skewed training workload: 98 elements < threshold (1000), 2 elements >= threshold.
    let mut train_vec: Vec<u64> = (0..98).map(|i| i * 5).collect();
    train_vec.push(1500);
    train_vec.push(2000);

    let (opt_nir, profile) = collect_n2_profile(
        &nir,
        "pgo_skewed_dispatch",
        &[vec![PgoArg::SliceU64(train_vec), PgoArg::U64(1000)]],
        true,
        500_000,
    )
    .expect("collect_n2_profile failed");

    let fp = profile
        .functions
        .get("pgo_skewed_dispatch")
        .expect("missing function profile");
    assert_eq!(fp.invocations, 1);
    assert!(
        fp.branch_counts
            .values()
            .any(|c| c.taken_true == 98 && c.taken_false == 2),
        "expected skewed 98/2 branch counter in {:?}",
        fp.branch_counts
    );

    let host = Tier1Target::host();
    let so_base = tmp_path("pgo_n2_base", "so");
    let so_pgo = tmp_path("pgo_n2_opt", "so");

    let base_res = compile_with_pgo(
        &opt_nir,
        host,
        ReleaseArtifactKind::SharedLib,
        "noesis",
        &PgoCompileConfig::off(),
        &so_base,
    )
    .expect("baseline compile failed");
    assert!(base_res.injection.is_none());

    let pgo_res = compile_with_pgo(
        &opt_nir,
        host,
        ReleaseArtifactKind::SharedLib,
        "noesis",
        &PgoCompileConfig::use_ir_profile(profile),
        &so_pgo,
    )
    .expect("PGO compile failed");

    let inj = pgo_res.injection.expect("expected PGO injection report");
    assert_eq!(inj.annotated_functions, 1);
    assert!(
        inj.annotated_branches >= 2,
        "expected both loop & inner if_cond branches annotated, got {}",
        inj.annotated_branches
    );
    assert!(inj.llvm_ir.contains("!\"branch_weights\", i32 98, i32 2"));
    assert!(inj.llvm_ir.contains("!\"function_entry_count\", i64 1"));

    // Load BOTH native .so binaries and assert 100% BIT-EXACT numerical parity!
    let lib_base = LoadedSharedLib::open(so_base);
    let lib_pgo = LoadedSharedLib::open(so_pgo);
    unsafe {
        let f_base: unsafe extern "C" fn(*const u64, usize, u64) -> u64 =
            lib_base.sym("noesis_pgo_skewed_dispatch");
        let f_pgo: unsafe extern "C" fn(*const u64, usize, u64) -> u64 =
            lib_pgo.sym("noesis_pgo_skewed_dispatch");

        for case in 0..40u64 {
            let data: Vec<u64> = (0..128).map(|i| (i * 37 + case * 101) % 2048).collect();
            let threshold = 250 + case * 40;
            let r_base = f_base(data.as_ptr(), data.len(), threshold);
            let r_pgo = f_pgo(data.as_ptr(), data.len(), threshold);
            // Independent Rust reference calculation
            let mut expected = 0u64;
            for &x in &data {
                if x < threshold {
                    expected = expected.wrapping_add(x.wrapping_mul(3).wrapping_add(1));
                } else {
                    expected ^= x.wrapping_mul(11).wrapping_add(7);
                }
            }
            assert_eq!(r_base, expected);
            assert_eq!(
                r_pgo, r_base,
                "PGO vs baseline parity mismatch at case={case}"
            );
        }
    }
}

#[test]
fn pgo_clang_generate_and_use_flags_and_weight_scaling() {
    // 1. Verify BranchCounter scaling avoids i32 overflow on huge u64 counts.
    let huge = BranchCounter::new(8_000_000_000, 80_000_000);
    let (wt, wf) = huge.as_llvm_u32_weights();
    assert!(wt <= 1_000_000_000 && wt > wf && wf > 0);
    let ratio = (wt as f64) / (wf as f64);
    assert!((ratio - 100.0).abs() < 1.0, "ratio drift: {ratio}");

    // 2. Verify Clang PGO CLI flag construction.
    let gen_cfg = PgoCompileConfig::generate(Some(PathBuf::from("/tmp/noesis_prof")));
    assert_eq!(
        gen_cfg.clang_args(),
        vec!["-fprofile-generate=/tmp/noesis_prof".to_string()]
    );
    let use_cfg = PgoCompileConfig::use_profdata(PathBuf::from("/tmp/default.profdata"));
    assert!(use_cfg
        .clang_args()
        .contains(&"-fprofile-use=/tmp/default.profdata".to_string()));

    // 3. Verify `PgoMode::Generate` compiles real LLVM IR cleanly with `-fprofile-generate`.
    let src = read_systems_kernels();
    let nir = lower_verified_source_to_nir(&src).unwrap();
    let host = Tier1Target::host();
    let out = tmp_path("pgo_gen", host.object_extension());
    let res = compile_with_pgo(
        &nir,
        host,
        ReleaseArtifactKind::Object,
        "noesis",
        &PgoCompileConfig::generate(None),
        &out,
    )
    .expect("PgoMode::Generate compile failed");
    let _ = fs::remove_file(&out);

    let insp = inspect_object(&res.artifact.bytes).expect("inspect PgoMode::Generate obj");
    assert_eq!(insp.format, host.expected_binary_format());
    assert!(insp.text_size_bytes > 0);

    // 4. Verify `inject_branch_weights_llvm_ir` preserves existing `!0`/`!1` metadata IDs without collisions.
    let emitted = emit_retargeted_llvm_ir(&nir, host, "noesis", true, false).unwrap();
    let mut prof = ExecutionProfile::new(nir.structural_hash_hex(), true);
    prof.record_branch_counts("lower_bound_one", 0, 500, 10);
    let inj = inject_branch_weights_llvm_ir(&emitted.llvm_ir, &prof, "noesis");
    assert_eq!(inj.annotated_functions, 1);
    assert!(inj.metadata_nodes_added >= 1);
    // Original `!0 = !{!"llvm.loop.vectorize.enable", i1 true}` remains intact.
    assert!(inj.llvm_ir.contains("\"llvm.loop.vectorize.enable\""));
}

// ============================================================================
// 7. Bit-Exact Deterministic Reproducibility & Full Matrix Report (JSON / MD)
// ============================================================================

#[test]
fn deterministic_bit_exact_reproducibility_across_all_8_targets() {
    let src = read_systems_kernels();
    let nir = lower_verified_source_to_nir(&src).expect("lower failed");

    for &target in &Tier1Target::ALL {
        let opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Object)
            .with_reproducible(true);
        let p1 = tmp_path(
            &format!("repro1_{}", target.short_name()),
            target.object_extension(),
        );
        let p2 = tmp_path(
            &format!("repro2_{}", target.short_name()),
            target.object_extension(),
        );

        let a1 = compile_module_for_target(&nir, &opts, &p1).expect("build 1 failed");
        let a2 = compile_module_for_target(&nir, &opts, &p2).expect("build 2 failed");
        let _ = fs::remove_file(&p1);
        let _ = fs::remove_file(&p2);

        assert_eq!(
            a1.blake3_hex, a2.blake3_hex,
            "non-deterministic BLAKE3 hash for {target}"
        );
        assert_eq!(
            a1.bytes, a2.bytes,
            "byte-level build drift detected for {target}"
        );
    }
}

#[test]
fn full_tier1_matrix_runner_json_and_markdown_report() {
    let src = read_systems_kernels();
    let nir = lower_verified_source_to_nir(&src).expect("lower failed");

    // Collect a real `!N2` execution profile on `lower_bound_one` to exercise the full
    // 8-target + ThinLTO + Full LTO + PGO verification matrix in a single call!
    let sorted: Vec<u64> = (0..64).map(|i| i * 10).collect();
    let (opt_nir, profile) = collect_n2_profile(
        &nir,
        "lower_bound_one",
        &[
            vec![PgoArg::SliceU64(sorted.clone()), PgoArg::U64(250)],
            vec![PgoArg::SliceU64(sorted), PgoArg::U64(510)],
        ],
        true,
        200_000,
    )
    .expect("collect_n2_profile on systems_kernels failed");

    let cfg = MatrixConfig::all_tier1()
        .with_module_name("examples/sys/systems_kernels.noe")
        .with_asm(true)
        .with_reproducibility(true)
        .with_lto_modes(vec![LtoMode::Thin, LtoMode::Full])
        .with_pgo_profile(profile);

    let report = noesis::release_matrix::run_tier1_matrix_nir(&opt_nir, &cfg)
        .expect("run_tier1_matrix_nir failed");

    assert!(
        report.all_passed(),
        "matrix failed:\n{}",
        report.to_markdown()
    );
    assert_eq!(report.passed_target_count(), 8);
    assert!(report.all_reproducible());
    assert!(report.all_no_std_clean());
    assert_eq!(report.lto_results.len(), 2);
    assert!(report.lto_results[0].has_thinlto_summary);
    assert!(report.lto_results[1].has_full_lto_summary);
    let pgo = report
        .pgo_result
        .as_ref()
        .expect("missing PGO matrix entry");
    assert!(pgo.passed);
    assert!(pgo.annotated_functions >= 1);
    assert!(pgo.annotated_branches >= 1);
    assert!(report.targets.iter().all(|t| t.asm_bytes.unwrap_or(0) > 0));

    // Validate structured JSON output
    let json = report.to_json();
    assert!(json.starts_with('{') && json.trim_end().ends_with('}'));
    assert!(json.contains("\"all_passed\": true"));
    assert!(json.contains("\"passed_targets\": 8"));
    assert!(json.contains("\"all_reproducible\": true"));
    assert!(json.contains("\"all_no_std_clean\": true"));
    for t in &Tier1Target::ALL {
        assert!(
            json.contains(t.triple()),
            "JSON report missing triple {}",
            t.triple()
        );
    }
    assert!(json.contains("\"has_thinlto_summary\": true"));
    assert!(json.contains("\"has_full_lto_summary\": true"));
    assert!(json.contains("\"pgo_result\": {"));

    // Validate Markdown table output
    let md = report.to_markdown();
    assert!(md.contains("# Noesis Tier-1 Multi-Arch Verification Matrix"));
    assert!(md.contains("8/8 targets passed"));
    assert!(md.contains("## LTO Verification"));
    assert!(md.contains("## PGO Verification"));
    assert!(md.contains("CLEAN"));
    for t in &Tier1Target::ALL {
        assert!(md.contains(t.triple()), "Markdown missing {}", t.triple());
    }
}

#[test]
fn lto_and_pgo_mode_parsers_handle_canonical_and_alias_strings() {
    assert_eq!(LtoMode::parse("off"), Some(LtoMode::Off));
    assert_eq!(LtoMode::parse("thin"), Some(LtoMode::Thin));
    assert_eq!(LtoMode::parse("ThinLTO"), Some(LtoMode::Thin));
    assert_eq!(LtoMode::parse("full"), Some(LtoMode::Full));
    assert_eq!(LtoMode::parse("fat"), Some(LtoMode::Full));
    assert_eq!(LtoMode::parse("bogus"), None);

    assert_eq!(PgoMode::parse("off"), Some(PgoMode::Off));
    assert_eq!(PgoMode::parse("generate"), Some(PgoMode::Generate));
    assert_eq!(PgoMode::parse("use"), Some(PgoMode::Use));
    assert_eq!(PgoMode::parse("bogus"), None);
}
