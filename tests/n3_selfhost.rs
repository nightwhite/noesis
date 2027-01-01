//! TDD Integration Suite for Pure-`!N3` Self-Hosted `!N3 -> !N2` Compiler & Fixed-Point Bootstrap (#92).
//!
//! Proves:
//! 1. `selfhost/n3_lower/main.noe` is written in pure `!N3` (0 `unsafe`, 0 `trusted`).
//! 2. Stage 0 (Rust `!N3` -> `!N2` -> Zero-LLVM `stage1.so`) bootstraps Stage 1 (`stage1.so` lowers
//!    `selfhost/n3_lower/main.noe` ITSELF -> `stage1.n2` -> Zero-LLVM `stage2.so`) -> Stage 2
//!    (`stage2.so` lowers `selfhost/n3_lower/main.noe` ITSELF -> `stage2.n2` -> Zero-LLVM `stage3.so`).
//! 3. Cryptographic bit-exact fixed point:
//!    - `SHA-256(stage1.n2) == SHA-256(stage2.n2)`
//!    - `SHA-256(stage2.so) == SHA-256(stage3.so)`
//! 4. Real user `!N3` kernels lowered BY `stage2.so` pass Octagon formal verification, compile via
//!    Zero-LLVM to native `.so`, and execute bit-exact via `dlopen`.

use noesis::selfhost::compile_and_load_n2_zero_llvm;
use noesis::selfhost::n3_selfhost::{
    load_stage2_n3_compiler, run_n3_selfhost_bootstrap, N3_SELFHOST_SOURCE,
};
use noesis::selfhost::native::compile_n2_zero_llvm_so_with_cache;
use noesis::sys::frontend::n3::is_n3_source;
use noesis::sys::{parse_sys_noe, verify_sys_module};

#[test]
fn n3_selfhost_fixed_point_bootstrap_bit_exact() {
    assert!(
        is_n3_source(N3_SELFHOST_SOURCE),
        "selfhost/n3_lower/main.noe must be pure !N3 source"
    );

    let report = run_n3_selfhost_bootstrap().expect("pure-!N3 self-host bootstrap must succeed");

    assert_eq!(
        report.stage1_n2_sha256, report.stage2_n2_sha256,
        "emitted !N2 IR must reach bit-exact SHA-256 fixed point (stage1 == stage2)"
    );
    assert_eq!(
        report.stage2_so_sha256, report.stage3_so_sha256,
        "emitted Zero-LLVM ELF64 .so must reach bit-exact SHA-256 fixed point (stage2 == stage3)"
    );
    assert!(
        report.stage1_n2_bytes > 2000,
        "self-compiled !N2 should be non-trivial ({} bytes)",
        report.stage1_n2_bytes
    );
    assert!(
        report.stage2_so_bytes > 4096,
        "self-compiled native ELF64 .so should be non-trivial ({} bytes)",
        report.stage2_so_bytes
    );
    assert!(
        report.stage1_eliminated_bounds_checks > 0,
        "Octagon verifier must prove bounds safety on self-emitted !N2"
    );
    println!(
        "[#92 SELFHOST PROOF] N3 source: {} B -> N2: {} B (stage1={} us, stage2={} us) -> ELF64 .so: {} B | N2 SHA-256: {} | .so SHA-256: {} | Octagon eliminated bounds checks: {}",
        N3_SELFHOST_SOURCE.len(),
        report.stage1_n2_bytes,
        report.stage1_lower_us,
        report.stage2_lower_us,
        report.stage2_so_bytes,
        report.stage1_n2_sha256,
        report.stage2_so_sha256,
        report.stage1_eliminated_bounds_checks,
    );
}

#[test]
fn n3_selfhost_stage2_compiles_and_executes_real_user_kernels() {
    let compiler = load_stage2_n3_compiler().expect("load stage2 pure-!N3 compiler");

    let user_n3 = r#"!N3
pub fn f32_dot(a: ro<f32>, b: ro<f32>) -> f32 {
    let n = min(#a, #b)
    ret sum(i in 0..n => a[i] * b[i])
}

pub fn sum_to(n: usize) -> usize {
    var acc: usize = 0
    for i in 0..n {
        acc += i
    }
    ret acc
}

pub fn uppercase_bytes(src: ro<u8>, dst: mut<u8>) -> usize {
    let n = min(#src, #dst)
    var i: usize = 0
    while i < n {
        let b = src[i]
        if b >= 'a' && b <= 'z' {
            dst[i] = b - 32
        } else {
            dst[i] = b
        }
        i += 1
    }
    ret n
}

pub fn weighted_score(a: i64, b: i64, flag: bool) -> i64 {
    var acc: i64 = a * 3 + b * 2
    if flag {
        acc += 10
    } else {
        acc -= 5
    }
    ret acc
}
"#;

    let n2 = compiler
        .compile_n3_to_n2(user_n3)
        .expect("stage2 pure-!N3 compiler must lower real user kernels");
    let sys_mod = parse_sys_noe(&n2).expect("self-hosted !N2 output must parse cleanly");
    let cert = verify_sys_module(&sys_mod).expect("self-hosted !N2 must pass Octagon proof");
    assert!(cert.total_eliminated_bounds_checks() >= 3);

    let lib = compile_and_load_n2_zero_llvm(&n2).expect("Zero-LLVM compile self-hosted !N2 to .so");

    // 1. f32_dot
    let f_dot: unsafe extern "C" fn(*const f32, usize, *const f32, usize) -> f32 =
        unsafe { lib.sym("noesis_f32_dot").expect("noesis_f32_dot") };
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [5.0f32, 6.0, 7.0, 8.0];
    let dot = unsafe { f_dot(a.as_ptr(), a.len(), b.as_ptr(), b.len()) };
    assert!((dot - 70.0).abs() < 1e-5, "expected 70.0, got {dot}");

    // Same Stage-2 ELF and exact integer-valued oracle on the native CPU and, in
    // CI, a Haswell guest. Compile on the host, not inside the emulator.
    #[cfg(target_arch = "x86_64")]
    let capable = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq");
    #[cfg(not(target_arch = "x86_64"))]
    let capable = false;
    // The focused CI cold/warm runs use a dedicated on-disk artifact cache.
    // Check its actual cache report and execute its materialized ELF, not just
    // a fresh library produced by the same compiler.
    let probe_path = match std::env::var("NOESIS_TEST_N3_ARTIFACT_CACHE") {
        Ok(mode) => {
            let warm = match mode.as_str() {
                "cold" => false,
                "warm" => true,
                _ => panic!("unknown N3 artifact cache expectation: {mode}"),
            };
            let root = std::env::var_os("NOESIS_CACHE_DIR").expect("isolated N3 cache root");
            let cache = std::path::PathBuf::from(root).join("n3-user-kernel");
            let out = cache.join("dot.so");
            let report = compile_n2_zero_llvm_so_with_cache(&n2, &out, Some(&cache), true)
                .expect("compile persisted Stage-2 kernel ELF");
            assert_eq!(report.stage2_cache_hit, warm);
            assert_eq!(report.artifact_cache_hit, warm);
            let persisted = std::fs::read(&out).expect("read materialized Stage-2 kernel ELF");
            assert_eq!(
                persisted.as_slice(),
                lib.elf_so_bytes(),
                "cached and freshly emitted user kernels must have identical ELF bytes"
            );
            println!(
                "N3 user-kernel cache expected={mode}: stage2_hit={} artifact_hit={}",
                report.stage2_cache_hit, report.artifact_cache_hit
            );
            out
        }
        Err(std::env::VarError::NotPresent) => lib.so_path().to_path_buf(),
        Err(e) => panic!("invalid N3 artifact cache expectation: {e}"),
    };
    let status = std::process::Command::new("/usr/bin/python3")
        .arg("tests/fixtures/native_cpu/dot.py")
        .arg(probe_path)
        .arg(if capable { "vector" } else { "scalar" })
        .status()
        .expect("execute native and guest dot-product probes");
    assert!(status.success(), "dot-product probe failed: {status}");

    // 2. sum_to
    let f_sum: unsafe extern "C" fn(usize) -> usize =
        unsafe { lib.sym("noesis_sum_to").expect("noesis_sum_to") };
    assert_eq!(unsafe { f_sum(101) }, 5050);

    // 3. uppercase_bytes
    let f_upper: unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> usize = unsafe {
        lib.sym("noesis_uppercase_bytes")
            .expect("noesis_uppercase_bytes")
    };
    let inp = b"Noesis !N3 self-host 100%!";
    let mut out = vec![0u8; inp.len()];
    let written = unsafe { f_upper(inp.as_ptr(), inp.len(), out.as_mut_ptr(), out.len()) };
    assert_eq!(written, inp.len());
    assert_eq!(&out, b"NOESIS !N3 SELF-HOST 100%!");

    // 4. weighted_score
    let f_score: unsafe extern "C" fn(i64, i64, bool) -> i64 = unsafe {
        lib.sym("noesis_weighted_score")
            .expect("noesis_weighted_score")
    };
    assert_eq!(unsafe { f_score(10, 4, true) }, 48);
    assert_eq!(unsafe { f_score(10, 4, false) }, 33);
}
