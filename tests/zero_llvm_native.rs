//! Integration tests for the 8-module pure-`!N2` zero-LLVM native x86_64 compiler
//! (`selfhost/native_x64/`), 4-stage JIT cryptographic fixed-point bootstrap,
//! real systems kernel execution parity, and `noesis build --backend native` CLI.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use noesis::selfhost::native::{
    load_noesisc_native_from_fs, noesisc_native_source, run_zero_llvm_bootstrap,
    LoadedNativeCompiler, ZeroLlvmBootstrapReport, NOESISC_NATIVE_MODULES,
};
use noesis::selfhost::verify_noesisc_source;

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[cfg(not(unix))]
unsafe fn dlopen(_filename: *const c_char, _flags: c_int) -> *mut c_void {
    std::ptr::null_mut()
}

#[cfg(not(unix))]
unsafe fn dlsym(_handle: *mut c_void, _symbol: *const c_char) -> *mut c_void {
    std::ptr::null_mut()
}

#[cfg(not(unix))]
unsafe fn dlclose(_handle: *mut c_void) -> c_int {
    -1
}

const RTLD_NOW: c_int = 2;

struct SharedZeroLlvmBootstrap {
    report: ZeroLlvmBootstrapReport,
    stage2: LoadedNativeCompiler,
}

fn shared_zero_llvm_bootstrap() -> &'static SharedZeroLlvmBootstrap {
    static BOOT: OnceLock<SharedZeroLlvmBootstrap> = OnceLock::new();
    BOOT.get_or_init(|| {
        let (report, stage2) = run_zero_llvm_bootstrap().expect(
            "zero-LLVM Stage-0 JIT -> Stage-1 -> Stage-2 -> Stage-3 -> Stage-4 bootstrap failed",
        );
        SharedZeroLlvmBootstrap { report, stage2 }
    })
}

// ============================================================================
// 1. 8-Module Source Audit, 0 unsafe / 0 trusted, & FsModuleLoader Parity
// ============================================================================

#[test]
fn native_x64_eight_modules_exist_zero_unsafe_and_fs_parity() {
    let native_dir = Path::new("selfhost/native_x64");
    assert_eq!(
        NOESISC_NATIVE_MODULES.len(),
        8,
        "expected exactly 8 modular files in NOESISC_NATIVE_MODULES"
    );

    let expected_names = [
        "buf",
        "x64_enc",
        "elf64",
        "lexer",
        "opt_regalloc",
        "simd_emit",
        "codegen",
        "main",
    ];
    for (idx, &expected) in expected_names.iter().enumerate() {
        assert_eq!(
            NOESISC_NATIVE_MODULES[idx].0, expected,
            "unexpected module order at index {idx}"
        );
    }

    for &(mod_name, embedded_src) in NOESISC_NATIVE_MODULES {
        let file_path = native_dir.join(format!("{mod_name}.noe"));
        assert!(
            file_path.is_file(),
            "missing native selfhost module `{}`",
            file_path.display()
        );
        let disk_src = fs::read_to_string(&file_path)
            .unwrap_or_else(|e| panic!("failed to read `{}`: {e}", file_path.display()));
        assert_eq!(
            disk_src,
            embedded_src,
            "embedded NOESISC_NATIVE_MODULES `{mod_name}` diverged from `{}`",
            file_path.display()
        );

        for raw_line in disk_src.lines() {
            let code = raw_line.split("//").next().unwrap_or("").trim();
            assert!(
                !code.split_whitespace().any(|t| t == "unsafe"),
                "forbidden `unsafe` token found in `{}`: {code}",
                file_path.display()
            );
            assert!(
                !code.split_whitespace().any(|t| t == "trusted"),
                "forbidden `trusted` token found in `{}`: {code}",
                file_path.display()
            );
        }
    }

    let linked_fs = load_noesisc_native_from_fs(native_dir)
        .expect("live FsModuleLoader resolution of selfhost/native_x64 failed");
    assert_eq!(
        linked_fs,
        noesisc_native_source(),
        "load_noesisc_native_from_fs(\"selfhost/native_x64\") must match noesisc_native_source() byte-for-byte"
    );

    let (sys_mod, cert) = verify_noesisc_source(noesisc_native_source())
        .expect("Stage-0 formal verification of selfhost/native_x64 failed");
    assert!(
        sys_mod
            .functions
            .iter()
            .any(|f| f.name == "noesisc_native_compile"),
        "missing unmangled root entrypoint `noesisc_native_compile`"
    );
    assert!(
        cert.total_eliminated_bounds_checks() > 0,
        "expected statically eliminated bounds checks in selfhost/native_x64"
    );
}

// ============================================================================
// 2. Full 4-Stage Zero-LLVM Bootstrap Cryptographic Fixed-Point Proof
// ============================================================================

#[test]
fn full_four_stage_zero_llvm_bootstrap_bit_exact_fixed_point() {
    let boot = shared_zero_llvm_bootstrap();
    let r = &boot.report;

    assert_eq!(r.source_modules, 8);
    assert_eq!(r.unsafe_blocks, 0);
    assert_eq!(r.trusted_blocks, 0);
    assert!(r.source_bytes > 50_000);
    assert!(r.source_lines > 1_000);
    assert!(r.source_functions > 50);
    assert!(r.eliminated_bounds_checks > 100);
    assert!(r.fixed_point_verified);

    // 100% bit-exact ELF64 `.so` identity across Stage-2 == Stage-3 == Stage-4
    assert!(r.stage2_so_bytes > 32_768);
    assert_eq!(r.stage2_so_bytes, r.stage3_so_bytes);
    assert_eq!(r.stage3_so_bytes, r.stage4_so_bytes);
    assert_eq!(r.stage2_so_sha256, r.stage3_so_sha256);
    assert_eq!(r.stage3_so_sha256, r.stage4_so_sha256);
    assert_eq!(r.stage2_so_blake3, r.stage3_so_blake3);
    assert_eq!(r.stage3_so_blake3, r.stage4_so_blake3);
}

// ============================================================================
// 3. Stage-2 Zero-LLVM Execution Parity on `examples/sys/systems_kernels.noe`
// ============================================================================

#[test]
fn stage2_zero_llvm_compiles_and_matches_systems_kernels_parity() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe")
        .expect("failed to read examples/sys/systems_kernels.noe");
    let lib = shared_zero_llvm_bootstrap()
        .stage2
        .compile_and_load(&src)
        .expect("Stage-2 zero-LLVM failed to compile examples/sys/systems_kernels.noe");
    assert_eq!(&lib.elf_so_bytes()[..4], b"\x7fELF");
    let probe = Command::new("/usr/bin/python3")
        .arg("tests/fixtures/native_cpu/trace_rows.py")
        .arg(lib.so_path())
        .status()
        .expect("run Q8 CPU probe-count regression");
    assert!(
        probe.success(),
        "Q8 CPU probe-count regression failed: {probe}"
    );

    unsafe {
        // 3a. `q8_batch_rerank`
        let fn_rerank: unsafe extern "C" fn(
            *const f32,
            usize,
            *const u8,
            usize,
            *mut f32,
            usize,
            usize,
            usize,
            f32,
            f32,
        ) = lib
            .sym("noesis_q8_batch_rerank")
            .expect("missing noesis_q8_batch_rerank");

        let rows = 128usize;
        let cols = 133usize; // non-multiple-of-64 to test both AVX-512 body and scalar tail
        let query: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.037).sin()).collect();
        let q8_bank: Vec<u8> = (0..rows * cols)
            .map(|i| ((i.wrapping_mul(73) ^ (i >> 4)) & 0xFF) as u8)
            .collect();
        let scale = 0.015625_f32;
        let bias = -128.0_f32;
        let mut got_scores = vec![0.0_f32; rows];
        fn_rerank(
            query.as_ptr(),
            query.len(),
            q8_bank.as_ptr(),
            q8_bank.len(),
            got_scores.as_mut_ptr(),
            got_scores.len(),
            rows,
            cols,
            scale,
            bias,
        );
        for (r, &got) in got_scores.iter().enumerate() {
            let mut expected = 0.0_f32;
            for c in 0..cols {
                let w = (f32::from(q8_bank[r * cols + c]) + bias) * scale;
                expected += w * query[c];
            }
            assert!(
                (got - expected).abs() < 1e-3,
                "q8_batch_rerank row {r} mismatch: got={got} expected={expected}"
            );
        }

        // 3b. `soa_tick_filter`
        let fn_tick: unsafe extern "C" fn(
            *const f32,
            usize,
            *const f32,
            usize,
            *const u32,
            usize,
            f32,
        ) -> f32 = lib
            .sym("noesis_soa_tick_filter")
            .expect("missing noesis_soa_tick_filter");

        let n_ticks = 4117usize; // includes AVX-512 body + scalar remainder
        let mut prices = Vec::with_capacity(n_ticks);
        let mut qtys = Vec::with_capacity(n_ticks);
        let mut flags = Vec::with_capacity(n_ticks);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..n_ticks {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            prices.push(10.0 + ((rng >> 40) as f32) * 0.001);
            qtys.push(1.0 + (((rng >> 24) & 0xFFFF) as f32) * 0.01);
            flags.push(((rng >> 16) as u32) & 3);
        }
        let neg_fee = -5.0_f32;
        let got_tick = fn_tick(
            prices.as_ptr(),
            prices.len(),
            qtys.as_ptr(),
            qtys.len(),
            flags.as_ptr(),
            flags.len(),
            neg_fee,
        );
        let mut expected_tick = 0.0_f32;
        for i in 0..n_ticks {
            if (flags[i] & 1) != 0 {
                expected_tick += (prices[i] * qtys[i] + neg_fee).max(0.0);
            }
        }
        let rel_err = (got_tick - expected_tick).abs() / expected_tick.abs().max(1.0);
        assert!(
            rel_err < 1e-4,
            "soa_tick_filter mismatch: got={got_tick} expected={expected_tick} (rel={rel_err})"
        );

        // 3c. `json_delim_scan`
        let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 = lib
            .sym("noesis_json_delim_scan")
            .expect("missing noesis_json_delim_scan");

        let chunk = br#"{"event":"trade","symbol":"NOE-USD","price":142.85,"qty":500,"ok":true}"#;
        let mut json_buf = Vec::with_capacity(4129);
        while json_buf.len() < 4129 {
            let take = chunk.len().min(4129 - json_buf.len());
            json_buf.extend_from_slice(&chunk[..take]);
        }
        let got_delims = fn_scan(json_buf.as_ptr(), json_buf.len());
        let expected_delims = json_buf
            .iter()
            .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
            .count() as u64;
        assert_eq!(got_delims, expected_delims, "json_delim_scan mismatch");

        // 3d. `branchless_lower_bound_batch`
        let fn_bsearch: unsafe extern "C" fn(*const u64, usize, *const u64, usize) -> u64 = lib
            .sym("noesis_branchless_lower_bound_batch")
            .expect("missing noesis_branchless_lower_bound_batch");

        let mut sorted_keys = Vec::with_capacity(1024);
        let mut acc_k = 100u64;
        for _ in 0..1024 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            acc_k += (rng >> 58) + 1;
            sorted_keys.push(acc_k);
        }
        let max_k = *sorted_keys.last().unwrap() + 100;
        let mut queries = Vec::with_capacity(515); // non-multiple of 4 tests quad + scalar tail
        for _ in 0..515 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            queries.push(rng % max_k);
        }
        let got_lb = fn_bsearch(
            sorted_keys.as_ptr(),
            sorted_keys.len(),
            queries.as_ptr(),
            queries.len(),
        );
        let expected_lb: u64 = queries
            .iter()
            .map(|&q| sorted_keys.partition_point(|&x| x < q) as u64)
            .sum();
        assert_eq!(got_lb, expected_lb, "branchless_lower_bound_batch mismatch");
    }
}

// ============================================================================
// 4. Stage-2 Zero-LLVM Compiles `json_parser`, `quicksort`, & `swisstable`
// ============================================================================

#[test]
fn stage2_zero_llvm_compiles_flagship_systems_benchmarks_to_loadable_so() {
    let stage2 = &shared_zero_llvm_bootstrap().stage2;

    // 4a. `examples/sys/json_parser.noe`
    let json_src = fs::read_to_string("examples/sys/json_parser.noe")
        .expect("failed to read examples/sys/json_parser.noe");
    let json_lib = stage2
        .compile_and_load(&json_src)
        .expect("Stage-2 zero-LLVM failed on examples/sys/json_parser.noe");
    assert_eq!(&json_lib.elf_so_bytes()[..4], b"\x7fELF");
    unsafe {
        let fn_count: unsafe extern "C" fn(*const u8, usize) -> u64 = json_lib
            .sym("noesis_json_structural_count")
            .expect("missing noesis_json_structural_count");
        let sample = br#"{"a":[1,2,"{:}"],"b":{"k":"v"}}"#;
        // Out-of-string structural tokens: { : [ , , ] , : { : } } = 12
        assert_eq!(fn_count(sample.as_ptr(), sample.len()), 12);
    }

    // 4b. `examples/sys/quicksort.noe`
    let qs_src = fs::read_to_string("examples/sys/quicksort.noe")
        .expect("failed to read examples/sys/quicksort.noe");
    let qs_lib = stage2
        .compile_and_load(&qs_src)
        .expect("Stage-2 zero-LLVM failed on examples/sys/quicksort.noe");
    assert_eq!(&qs_lib.elf_so_bytes()[..4], b"\x7fELF");
    unsafe {
        let _fn_sort: unsafe extern "C" fn(*mut u64, usize, *mut u8, usize) = qs_lib
            .sym("noesis_sort_u64")
            .expect("missing noesis_sort_u64");
        let fn_ins_sort: unsafe extern "C" fn(*mut u64, usize, usize, usize) -> usize = qs_lib
            .sym("noesis_insertion_sort_range")
            .expect("missing noesis_insertion_sort_range");
        let fn_rev: unsafe extern "C" fn(*mut u64, usize, usize, usize) -> usize = qs_lib
            .sym("noesis_try_reverse_descending")
            .expect("missing noesis_try_reverse_descending");
        let fn_med3: unsafe extern "C" fn(*const u64, usize, usize, usize, usize) -> usize = qs_lib
            .sym("noesis_median3_idx")
            .expect("missing noesis_median3_idx");

        let mut small: Vec<u64> = (0..64u64)
            .map(|i| i.wrapping_mul(0x517C_C1B7_2722_0A95) ^ (i << 11))
            .collect();
        let mut small_exp = small.clone();
        small_exp.sort_unstable();
        fn_ins_sort(small.as_mut_ptr(), small.len(), 0, small.len());
        assert_eq!(
            small, small_exp,
            "quicksort insertion_sort_range parity mismatch"
        );

        let mut desc: Vec<u64> = (0..32u64).rev().collect();
        assert_eq!(fn_rev(desc.as_mut_ptr(), desc.len(), 0, desc.len()), 1);
        assert_eq!(desc, (0..32u64).collect::<Vec<_>>());

        let probe = [30u64, 10, 20];
        assert_eq!(fn_med3(probe.as_ptr(), probe.len(), 0, 1, 2), 2);
    }

    // 4c. `examples/sys/swisstable.noe`
    let st_src = fs::read_to_string("examples/sys/swisstable.noe")
        .expect("failed to read examples/sys/swisstable.noe");
    let st_lib = stage2
        .compile_and_load(&st_src)
        .expect("Stage-2 zero-LLVM failed on examples/sys/swisstable.noe");
    assert_eq!(&st_lib.elf_so_bytes()[..4], b"\x7fELF");
    unsafe {
        let fn_ins: unsafe extern "C" fn(
            *mut u8,
            usize,
            *mut u64,
            usize,
            *mut u64,
            usize,
            *const u64,
            usize,
            *const u64,
            usize,
        ) -> u64 = st_lib
            .sym("noesis_swisstable_insert_batch")
            .expect("missing noesis_swisstable_insert_batch");
        let fn_get: unsafe extern "C" fn(
            *const u8,
            usize,
            *const u64,
            usize,
            *const u64,
            usize,
            *const u64,
            usize,
            *mut u64,
            usize,
        ) -> u64 = st_lib
            .sym("noesis_swisstable_lookup_batch")
            .expect("missing noesis_swisstable_lookup_batch");

        let cap = 256usize;
        let mut ctrl = vec![0u8; cap];
        let mut keys = vec![0u64; cap];
        let mut vals = vec![0u64; cap];
        let in_keys: Vec<u64> = (1..=64u64).map(|k| k * 1009).collect();
        let in_vals: Vec<u64> = (1..=64u64).map(|k| k * 7777).collect();
        let inserted = fn_ins(
            ctrl.as_mut_ptr(),
            ctrl.len(),
            keys.as_mut_ptr(),
            keys.len(),
            vals.as_mut_ptr(),
            vals.len(),
            in_keys.as_ptr(),
            in_keys.len(),
            in_vals.as_ptr(),
            in_vals.len(),
        );
        assert_eq!(inserted, 64);

        let mut out_vals = vec![0u64; in_keys.len()];
        let found = fn_get(
            ctrl.as_ptr(),
            ctrl.len(),
            keys.as_ptr(),
            keys.len(),
            vals.as_ptr(),
            vals.len(),
            in_keys.as_ptr(),
            in_keys.len(),
            out_vals.as_mut_ptr(),
            out_vals.len(),
        );
        assert_eq!(found, 64);
        assert_eq!(out_vals, in_vals);
    }
}

// ============================================================================
// 5. CLI `noesis build ... --backend native` with EMPTY PATH (Zero clang/LLVM!)
// ============================================================================

#[test]
fn cli_build_backend_native_succeeds_with_empty_path_and_loads_via_dlopen() {
    let bin = env!("CARGO_BIN_EXE_noesis");
    let pid = std::process::id();
    let out_so = std::env::temp_dir().join(format!("noesis_cli_zero_llvm_{pid}.so"));
    let _ = fs::remove_file(&out_so);

    let output = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            "examples/sys/systems_kernels.noe",
            "-o",
            out_so.to_str().unwrap(),
            "--backend",
            "native",
        ])
        .output()
        .expect("failed to execute `noesis build --backend native`");

    assert!(
        output.status.success(),
        "`noesis build --backend native` failed with empty PATH!\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("zero-llvm") && stdout.contains("0 clang/llvm"),
        "unexpected CLI summary: {stdout}"
    );

    let bytes = fs::read(&out_so).expect("missing CLI output .so");
    assert!(bytes.len() > 1024);
    assert_eq!(
        &bytes[..4],
        b"\x7fELF",
        "CLI output is not a valid ELF64 .so"
    );

    let c_path = CString::new(out_so.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(
            !handle.is_null(),
            "dlopen failed on CLI-generated `{}`",
            out_so.display()
        );
        let sym_name = CString::new("noesis_json_delim_scan").unwrap();
        let sym = dlsym(handle, sym_name.as_ptr());
        assert!(!sym.is_null(), "missing `noesis_json_delim_scan` symbol");
        let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 = std::mem::transmute(sym);
        let probe = br#"{"zero_llvm":true,"clang":0,"ok":1}"#;
        assert_eq!(fn_scan(probe.as_ptr(), probe.len()), 7);
        dlclose(handle);
    }

    let _ = fs::remove_file(&out_so);
}

#[test]
fn cli_build_persistent_cache_accelerates_native_and_llvm_with_empty_path_on_warm_hit() {
    let bin = env!("CARGO_BIN_EXE_noesis");
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!("noesis_cli_cache_test_{pid}"));
    let cache_dir = work_dir.join("cache");
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).unwrap();

    let src_path = work_dir.join("kernel.noe");
    let out_native = work_dir.join("kernel_native.so");
    let out_llvm = work_dir.join("kernel_llvm.so");
    let src_v1 = r#"!N2
fn add_const %0:u64 -> u64
  %1:u64 = add %0 41
  ret %1
end
"#;
    fs::write(&src_path, src_v1).unwrap();

    // 1. Native backend cold run populates persistent stage2.so + native artifact cache.
    let n1 = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            src_path.to_str().unwrap(),
            "-o",
            out_native.to_str().unwrap(),
            "--backend",
            "native",
            "--cache-dir",
            cache_dir.to_str().unwrap(),
        ])
        .output()
        .expect("native cold build failed");
    assert!(
        n1.status.success(),
        "native cold build failed: {}",
        String::from_utf8_lossy(&n1.stderr)
    );
    let n1_out = String::from_utf8_lossy(&n1.stdout);
    assert!(
        n1_out.contains("cache=cold-populated"),
        "expected cold-populated, got: {n1_out}"
    );

    // 2. Real semantic edit misses artifact cache but HITS persistent stage2.so cache!
    let src_v2 = r#"!N2
fn add_const %0:u64 -> u64
  %1:u64 = add %0 42
  ret %1
end
"#;
    fs::write(&src_path, src_v2).unwrap();
    let n2 = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            src_path.to_str().unwrap(),
            "-o",
            out_native.to_str().unwrap(),
            "--backend",
            "native",
            "--cache-dir",
            cache_dir.to_str().unwrap(),
        ])
        .output()
        .expect("native stage2-hit build failed");
    assert!(
        n2.status.success(),
        "native stage2-hit build failed: {}",
        String::from_utf8_lossy(&n2.stderr)
    );
    let n2_out = String::from_utf8_lossy(&n2.stdout);
    assert!(
        n2_out.contains("cache=stage2-hit"),
        "expected stage2-hit, got: {n2_out}"
    );

    // 3. Comment-only edit HITS native artifact cache via early-cutoff!
    let src_v2_comment = format!("// comment-only edit\n\n{src_v2}\n// footer\n");
    fs::write(&src_path, &src_v2_comment).unwrap();
    let n3 = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            src_path.to_str().unwrap(),
            "-o",
            out_native.to_str().unwrap(),
            "--backend",
            "native",
            "--cache-dir",
            cache_dir.to_str().unwrap(),
        ])
        .output()
        .expect("native artifact-hit build failed");
    assert!(
        n3.status.success(),
        "native artifact-hit build failed: {}",
        String::from_utf8_lossy(&n3.stderr)
    );
    let n3_out = String::from_utf8_lossy(&n3.stdout);
    assert!(
        n3_out.contains("cache=artifact-hit"),
        "expected artifact-hit, got: {n3_out}"
    );

    // Verify native .so executes correctly with updated constant (10 + 42 == 52).
    let c_path = CString::new(out_native.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed on cached native .so");
        let sym_name = CString::new("noesis_add_const").unwrap();
        let sym = dlsym(handle, sym_name.as_ptr());
        assert!(!sym.is_null(), "missing `noesis_add_const` symbol");
        let f: unsafe extern "C" fn(u64) -> u64 = std::mem::transmute(sym);
        assert_eq!(f(10), 52);
        dlclose(handle);
    }

    // 4 & 5. LLVM backend cold/warm disk cache (skip cleanly if clang is absent on host).
    if noesis::nir::detect_llvm_clang().is_ok() {
        let l1 = Command::new(bin)
            .args([
                "build",
                src_path.to_str().unwrap(),
                "-o",
                out_llvm.to_str().unwrap(),
                "--backend",
                "llvm",
                "--cache-dir",
                cache_dir.to_str().unwrap(),
            ])
            .output()
            .expect("llvm cold build failed");
        assert!(
            l1.status.success(),
            "llvm cold build failed: {}",
            String::from_utf8_lossy(&l1.stderr)
        );
        let l1_out = String::from_utf8_lossy(&l1.stdout);
        assert!(
            l1_out.contains("cache=miss"),
            "expected llvm cache=miss, got: {l1_out}"
        );

        // LLVM comment-only edit hits disk cache even with EMPTY PATH (0 clang invocations!).
        fs::write(&src_path, format!("// another comment edit\n{src_v2}")).unwrap();
        let _ = fs::remove_file(&out_llvm);
        let l2 = Command::new(bin)
            .env("PATH", "")
            .args([
                "build",
                src_path.to_str().unwrap(),
                "-o",
                out_llvm.to_str().unwrap(),
                "--backend",
                "llvm",
                "--cache-dir",
                cache_dir.to_str().unwrap(),
            ])
            .output()
            .expect("llvm warm build failed");
        assert!(
            l2.status.success(),
            "llvm warm cache hit should not require clang on PATH! stderr: {}",
            String::from_utf8_lossy(&l2.stderr)
        );
        let l2_out = String::from_utf8_lossy(&l2.stdout);
        assert!(
            l2_out.contains("cache=hit"),
            "expected llvm cache=hit, got: {l2_out}"
        );
        assert!(out_llvm.is_file(), "cached llvm .so was not materialized");
    }

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_build_native_cache_isolates_targets_and_output_kinds() {
    use noesis::native_multi::pe_emit::parse_pe_exports;
    use noesis::release_matrix::inspect::{inspect_object, BinaryFormat, TargetArch};

    let bin = env!("CARGO_BIN_EXE_noesis");
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!("noesis_cli_multi_cache_test_{pid}"));
    let cache_dir = work_dir.join("cache");
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).unwrap();

    let src_path = work_dir.join("kernel.noe");
    let src = r#"!N2
fn main -> i64
  ret 7
end
"#;
    fs::write(&src_path, src).unwrap();

    let out_x64 = work_dir.join("k_x64.so");
    let out_arm64 = work_dir.join("k_arm64.so");
    let out_win_dll = work_dir.join("k_win.dll");
    let out_arm_exe = work_dir.join("k_arm64");

    // Compile same source for 4 distinct (target, kind) pairs into the SAME --cache-dir.
    for (target, kind, out_file) in [
        ("x86_64", "cdylib", &out_x64),
        ("aarch64", "cdylib", &out_arm64),
        ("x86_64-windows", "cdylib", &out_win_dll),
        ("aarch64", "bin", &out_arm_exe),
    ] {
        let cold = Command::new(bin)
            .env("PATH", "")
            .args([
                "build",
                src_path.to_str().unwrap(),
                "--backend",
                "native",
                "--target",
                target,
                "--crate-type",
                kind,
                "--cache-dir",
                cache_dir.to_str().unwrap(),
                "-o",
                out_file.to_str().unwrap(),
            ])
            .output()
            .expect("cold multi-target build");
        assert!(
            cold.status.success(),
            "cold build failed for {target}/{}: {}",
            out_file.display(),
            String::from_utf8_lossy(&cold.stderr)
        );
        let cold_out = String::from_utf8_lossy(&cold.stdout);
        assert!(
            cold_out.contains("cache=cold-populated"),
            "expected cold-populated for {target}/{}, got: {cold_out}",
            out_file.display()
        );
    }

    // Verify zero cache collisions across targets and SharedLib vs Executable.
    let x64_insp = inspect_object(&fs::read(&out_x64).unwrap()).unwrap();
    assert_eq!(x64_insp.format, BinaryFormat::Elf64);
    assert_eq!(x64_insp.arch, TargetArch::X86_64);

    let arm64_insp = inspect_object(&fs::read(&out_arm64).unwrap()).unwrap();
    assert_eq!(arm64_insp.format, BinaryFormat::Elf64);
    assert_eq!(arm64_insp.arch, TargetArch::Aarch64);

    let dll_info = parse_pe_exports(&fs::read(&out_win_dll).unwrap()).unwrap();
    assert!(dll_info.is_dll);
    let exe = fs::read(&out_arm_exe).unwrap();
    assert_eq!(inspect_object(&exe).unwrap().arch, TargetArch::Aarch64);
    assert_eq!(u16::from_le_bytes([exe[16], exe[17]]), 2); // ET_EXEC

    // Warm rebuild for aarch64 hits artifact cache; --no-cache reports cache=off.
    let warm_arm = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--backend",
            "native",
            "--target",
            "aarch64",
            "--cache-dir",
            cache_dir.to_str().unwrap(),
            "-o",
            out_arm64.to_str().unwrap(),
        ])
        .output()
        .expect("warm aarch64 build");
    assert!(warm_arm.status.success());
    let warm_arm_out = String::from_utf8_lossy(&warm_arm.stdout);
    assert!(
        warm_arm_out.contains("cache=artifact-hit"),
        "expected artifact-hit for warm aarch64, got: {warm_arm_out}"
    );

    let no_cache = Command::new(bin)
        .env("PATH", "")
        .args([
            "build",
            src_path.to_str().unwrap(),
            "--backend",
            "native",
            "--target",
            "aarch64",
            "--no-cache",
            "-o",
            out_arm64.to_str().unwrap(),
        ])
        .output()
        .expect("no-cache aarch64 build");
    assert!(no_cache.status.success());
    let no_cache_out = String::from_utf8_lossy(&no_cache.stdout);
    assert!(
        no_cache_out.contains("cache=off"),
        "expected cache=off with --no-cache, got: {no_cache_out}"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn cli_build_llvm_query_db_supports_n3_submodules() {
    if noesis::nir::detect_llvm_clang().is_err() {
        return;
    }
    let bin = env!("CARGO_BIN_EXE_noesis");
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!("noesis_cli_n3_submod_test_{pid}"));
    let cache_dir = work_dir.join("cache");
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).unwrap();

    // Transitive !N3 submodule imported by a !N2 root module.
    fs::write(
        work_dir.join("math_n3.noe"),
        r#"!N3
pub fn triple(x: u64) -> u64 {
    ret x * 3
}
"#,
    )
    .unwrap();
    let root_path = work_dir.join("root_n2.noe");
    fs::write(
        &root_path,
        r#"!N2
use math_n3 triple

fn call_triple %0:u64 -> u64
  %1:u64 = call triple %0
  ret %1
end
"#,
    )
    .unwrap();

    let out_so = work_dir.join("root_n2.so");
    let build = Command::new(bin)
        .args([
            "build",
            root_path.to_str().unwrap(),
            "-o",
            out_so.to_str().unwrap(),
            "--backend",
            "llvm",
            "--cache-dir",
            cache_dir.to_str().unwrap(),
        ])
        .output()
        .expect("llvm build with !N3 submodule");
    assert!(
        build.status.success(),
        "llvm build with !N3 submodule failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(out_so.is_file());

    let _ = fs::remove_dir_all(&work_dir);
}
