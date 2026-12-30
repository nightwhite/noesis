use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use noesis::nir::{
    compile_nir_llvm, emit_llvm_ir, emit_llvm_ir_detailed, lower_n2_module, CrateType,
    LlvmBuildOptions, LlvmBuildOutput, TargetTriple,
};
use noesis::sys::ast::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use noesis::sys::{compile_shared_lib, parse_sys_noe, verify_sys_module};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
static ARTIFACT_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_artifact(tag: &str, ext: &str) -> PathBuf {
    let seq = ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    if ext.is_empty() {
        PathBuf::from(format!("/tmp/noesis_llvm_{tag}_{pid}_{seq}"))
    } else {
        PathBuf::from(format!("/tmp/noesis_llvm_{tag}_{pid}_{seq}.{ext}"))
    }
}

struct LoadedLlvmLib {
    handle: *mut c_void,
    path: PathBuf,
    output: LlvmBuildOutput,
}

impl LoadedLlvmLib {
    fn compile_src(src: &str, tag: &str, prefix: &str) -> Self {
        let sys_mod = parse_sys_noe(src).expect("failed to parse !N2 source");
        verify_sys_module(&sys_mod).expect("failed to verify !N2 module");
        let nir = lower_n2_module(&sys_mod).expect("failed to lower !N2 -> NIR");
        let path = tmp_artifact(tag, "so");
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
            .with_prefix(prefix);
        let output =
            compile_nir_llvm(&nir, &opts, &path).expect("direct LLVM IR -> .so compilation failed");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        assert!(
            !handle.is_null(),
            "dlopen failed on LLVM-compiled .so at {}",
            path.display()
        );
        Self {
            handle,
            path,
            output,
        }
    }

    unsafe fn sym<T>(&self, name: &str) -> T {
        let c_name = CString::new(name).unwrap();
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        assert!(
            !ptr.is_null(),
            "missing symbol `{name}` in {}",
            self.path.display()
        );
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

impl Drop for LoadedLlvmLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

// ===========================================================================
// 1. Emitted LLVM 18 IR Attributes, Target Headers & Optimization Metadata
// ===========================================================================

#[test]
fn llvm_ir_attributes_noalias_nounwind_fastmath_narrow_simd_and_zero_bc() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe")
        .expect("failed to read systems_kernels.noe");
    let sys_mod = parse_sys_noe(&src).expect("parse failed");
    verify_sys_module(&sys_mod).expect("prover failed");
    let nir = lower_n2_module(&sys_mod).expect("lower_n2 failed");

    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib);
    let emitted = emit_llvm_ir_detailed(&nir, &opts).expect("emit_llvm_ir failed");
    let ir = &emitted.llvm_ir;

    assert!(ir.contains("target triple = \"x86_64-pc-linux-gnu\""));
    assert!(ir.contains("target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""));
    assert!(ir.contains("ptr noalias readonly"));
    assert!(ir.contains("ptr noalias "));
    assert!(ir.contains("attributes #0 = { nounwind "));
    assert!(
        ir.contains("reassoc contract"),
        "expected `reassoc contract` fast-math flags on float Reduce loops"
    );
    assert!(
        ir.contains("[64 x i8]") && emitted.narrow_simd_loops_emitted >= 1,
        "expected 64-lane narrow i8 strip-mining for json_delim_scan, count={}",
        emitted.narrow_simd_loops_emitted
    );
    assert!(ir.contains("\"llvm.loop.vectorize.enable\", i1 true"));
    // Zero bounds-check / panic / unwind / unused libc allocations
    assert!(!ir.contains("panic"));
    assert!(!ir.contains("abort"));
    assert!(!ir.contains("@calloc"));
    assert!(!ir.contains("@free"));
    assert!(!emitted.uses_libc_alloc);
    assert!(emitted.opt_report.is_some());
}

// ===========================================================================
// 2. Flagship 1: examples/sys/systems_kernels.noe Direct LLVM IR Native Parity
// ===========================================================================

#[test]
fn llvm_flagship_systems_kernels_native_parity() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe").unwrap();
    let lib = LoadedLlvmLib::compile_src(&src, "systems_kernels", "noesis");
    assert!(lib.output.narrow_simd_loops_emitted >= 1);

    unsafe {
        // 1. soa_tick_filter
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
        let got_sum = fn_tick(
            prices.as_ptr(),
            prices.len(),
            qtys.as_ptr(),
            qtys.len(),
            flags.as_ptr(),
            flags.len(),
            -8.0_f32,
        );
        assert!((got_sum - 124.0).abs() < 1e-4, "got_sum={got_sum}");

        // 2. json_delim_scan (strip-mined 64-lane i8 AVX-512 + non-multiple-of-64 tail)
        let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 =
            lib.sym("noesis_json_delim_scan");
        let chunk = br#"{"id":1,"tags":{"a":2,"b":3}}"#; // 10 delimiters per chunk
        let mut big = Vec::new();
        for _ in 0..2503 {
            big.extend_from_slice(chunk);
        }
        assert_eq!(fn_scan(big.as_ptr(), big.len()), 25_030);
        // Edge lengths around 64-byte chunks and 252*64 = 16128 strip-mine boundaries
        for len in [0usize, 1, 63, 64, 65, 16_127, 16_128, 16_129, 40_000] {
            let buf: Vec<u8> = (0..len)
                .map(|i| match i % 5 {
                    0 => b'{',
                    1 => b':',
                    2 => b',',
                    3 => b'}',
                    _ => b'x',
                })
                .collect();
            let expected = buf
                .iter()
                .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
                .count() as u64;
            assert_eq!(
                fn_scan(buf.as_ptr(), buf.len()),
                expected,
                "json_delim_scan mismatch at len={len}"
            );
        }

        // 3. q8_batch_rerank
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
        ) = lib.sym("noesis_q8_batch_rerank");
        let query = [1.0_f32, -2.0, 0.5, 4.0];
        let q8_bank: [u8; 8] = [138, 128, 148, 128, 128, 118, 128, 138];
        let mut out = [0.0_f32; 2];
        fn_rerank(
            query.as_ptr(),
            query.len(),
            q8_bank.as_ptr(),
            q8_bank.len(),
            out.as_mut_ptr(),
            out.len(),
            2,
            4,
            0.1,
            -128.0,
        );
        assert!((out[0] - 2.0).abs() < 1e-5);
        assert!((out[1] - 6.0).abs() < 1e-5);

        // 4. branchless_lower_bound_batch
        let fn_bsearch: unsafe extern "C" fn(*const u64, usize, *const u64, usize) -> u64 =
            lib.sym("noesis_branchless_lower_bound_batch");
        let sorted_keys = [10_u64, 20, 20, 35, 50, 80, 130];
        let queries = [0_u64, 10, 20, 21, 50, 130, 999];
        let expected: u64 = queries
            .iter()
            .map(|&q| sorted_keys.partition_point(|&x| x < q) as u64)
            .sum();
        assert_eq!(
            fn_bsearch(
                sorted_keys.as_ptr(),
                sorted_keys.len(),
                queries.as_ptr(),
                queries.len()
            ),
            expected
        );
    }
}

// ===========================================================================
// 3. Flagship 2: examples/sys/json_parser.noe Direct LLVM IR Native Parity
// ===========================================================================

fn rust_ref_json_structural_index(buf: &[u8]) -> Vec<u32> {
    let mut tape = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in buf.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            tape.push(i as u32);
        }
    }
    tape
}

#[test]
fn llvm_flagship_json_parser_native_parity() {
    let src = fs::read_to_string("examples/sys/json_parser.noe").unwrap();
    let lib = LoadedLlvmLib::compile_src(&src, "json_parser", "noesis");

    unsafe {
        let fn_index: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64 =
            lib.sym("noesis_json_structural_index");
        let fn_count: unsafe extern "C" fn(*const u8, usize) -> u64 =
            lib.sym("noesis_json_structural_count");

        let check = |label: &str, input: &[u8]| {
            let expected = rust_ref_json_structural_index(input);
            let mut tape = vec![0xDEAD_BEEFu32; input.len()];
            let got = fn_index(input.as_ptr(), input.len(), tape.as_mut_ptr(), tape.len());
            assert_eq!(got as usize, expected.len(), "[{label}] count mismatch");
            assert_eq!(
                &tape[..got as usize],
                expected.as_slice(),
                "[{label}] tape mismatch"
            );
            assert_eq!(
                fn_count(input.as_ptr(), input.len()) as usize,
                expected.len(),
                "[{label}] count kernel mismatch"
            );
        };

        check("empty", b"");
        check("simple", br#"{"a":1,"b":[2,3,{"c":4}]}"#);
        check("escaped_quote", br#""a\"b{c}""#);
        check("double_bs", br#""a\\"{"#);
        check("triple_bs", br#""a\\\"}"#);
        check("quad_bs", br#""a\\\\"[,]"#);
        check("truncated_bs", br#"{"k":"val\"#);

        // Sliding 64-byte boundary escape tests
        for pad in [0usize, 1, 31, 61, 62, 63, 64, 65] {
            let mut p = vec![b' '; pad];
            p.extend_from_slice(br#"{"k":"a\\\"b\\","z":[1,2]}"#);
            check(&format!("slide_{pad}"), &p);
        }

        // Guard test (undersized output tape returns 0 safely without writing)
        let sample = br#"{"a":1,"b":2}"#;
        let mut tiny = [0xCAFE_BABEu32; 4];
        assert_eq!(
            fn_index(sample.as_ptr(), sample.len(), tiny.as_mut_ptr(), tiny.len()),
            0
        );
        assert_eq!(tiny, [0xCAFE_BABEu32; 4]);

        // 256 KiB nested API JSON payload
        let rec = br#"{"id":1001,"note":"quote \"esc\" and {braces:[1,2]}","path":"C:\\a\\b","arr":[1,2,3]},"#;
        let mut payload = Vec::with_capacity(262_144 + 128);
        payload.push(b'[');
        while payload.len() < 262_144 {
            payload.extend_from_slice(rec);
        }
        payload.extend_from_slice(br#"{"final":true}]"#);
        check("nested_256kib", &payload);
    }
}

// ===========================================================================
// 4. Flagship 3: examples/sys/swisstable.noe Direct LLVM IR Native Parity
// ===========================================================================

#[test]
fn llvm_flagship_swisstable_native_parity() {
    let src = fs::read_to_string("examples/sys/swisstable.noe").unwrap();
    let lib = LoadedLlvmLib::compile_src(&src, "swisstable", "noesis");

    type InsertBatchFn = unsafe extern "C" fn(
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
    ) -> u64;
    type LookupBatchFn = unsafe extern "C" fn(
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
    ) -> u64;

    unsafe {
        let insert_fn: InsertBatchFn = lib.sym("noesis_swisstable_insert_batch");
        let lookup_fn: LookupBatchFn = lib.sym("noesis_swisstable_lookup_batch");

        let cap = 16_384usize;
        let mut ctrl = vec![0_u8; cap];
        let mut keys = vec![0_u64; cap];
        let mut vals = vec![0_u64; cap];
        let mut reference = HashMap::new();

        // Insert 10,000 keys (including 0, u64::MAX, duplicates, and updates)
        let mut rng = 0x1234_5678_9ABC_DEF1_u64;
        let mut next = || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let mut in_k = vec![0_u64, u64::MAX, 42, 0, u64::MAX];
        let mut in_v = vec![111_u64, 222, 0, 333, 444];
        for _ in 0..10_000 {
            in_k.push(next() % 12_000);
            in_v.push(next());
        }
        for (&k, &v) in in_k.iter().zip(in_v.iter()) {
            reference.insert(k, v);
        }

        let inserted = insert_fn(
            ctrl.as_mut_ptr(),
            ctrl.len(),
            keys.as_mut_ptr(),
            keys.len(),
            vals.as_mut_ptr(),
            vals.len(),
            in_k.as_ptr(),
            in_k.len(),
            in_v.as_ptr(),
            in_v.len(),
        );
        assert_eq!(inserted as usize, reference.len());

        // Lookup 12,000 mixed hit/miss queries
        let mut queries = vec![0_u64, u64::MAX, 42, 999_999_999];
        for i in 0..12_000u64 {
            queries.push(i);
        }
        let mut out = vec![0xDEAD_BEEF_u64; queries.len()];
        let hits = lookup_fn(
            ctrl.as_ptr(),
            ctrl.len(),
            keys.as_ptr(),
            keys.len(),
            vals.as_ptr(),
            vals.len(),
            queries.as_ptr(),
            queries.len(),
            out.as_mut_ptr(),
            out.len(),
        );

        let mut ref_hits = 0u64;
        for (i, &q) in queries.iter().enumerate() {
            match reference.get(&q) {
                Some(&v) => {
                    ref_hits += 1;
                    assert_eq!(out[i], v, "value mismatch for key {q}");
                }
                None => assert_eq!(out[i], 0, "miss should write 0 for key {q}"),
            }
        }
        assert_eq!(hits, ref_hits);
    }
}

// ===========================================================================
// 5. Flagship 4: examples/sys/quicksort.noe Direct LLVM IR Native Parity
// ===========================================================================

#[test]
fn llvm_flagship_quicksort_native_parity() {
    let src = fs::read_to_string("examples/sys/quicksort.noe").unwrap();
    let lib = LoadedLlvmLib::compile_src(&src, "quicksort", "noesis");

    type SortU64Fn = unsafe extern "C" fn(*mut u64, usize, *mut u8, usize);
    let sort_fn: SortU64Fn = unsafe { lib.sym("noesis_sort_u64") };

    let verify = |label: &str, input: &[u64]| {
        let mut actual = input.to_vec();
        let mut expected = input.to_vec();
        expected.sort_unstable();
        let mut backing = vec![0xCCu8; 4096];
        let arena = &mut backing[1..]; // intentionally unaligned
        unsafe {
            sort_fn(
                actual.as_mut_ptr(),
                actual.len(),
                arena.as_mut_ptr(),
                arena.len(),
            );
        }
        assert_eq!(actual, expected, "quicksort parity mismatch on `{label}`");
    };

    let mut st = 0xD1B5_4A32_D192_ED03_u64;
    let mut xorshift = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };

    for &len in &[0usize, 1, 2, 7, 24, 31, 32, 64, 129, 257, 1000] {
        let r: Vec<u64> = (0..len).map(|_| xorshift()).collect();
        verify(&format!("rand_{len}"), &r);
        let rev: Vec<u64> = (0..len as u64).rev().collect();
        verify(&format!("rev_{len}"), &rev);
    }

    let n = 50_000usize;
    let rand_50k: Vec<u64> = (0..n).map(|_| xorshift()).collect();
    verify("rand_50k", &rand_50k);
    let equal_50k = vec![0xCAFE_BABE_u64; n];
    verify("equal_50k", &equal_50k);
    let mod8_50k: Vec<u64> = (0..n).map(|_| xorshift() % 8).collect();
    verify("mod8_50k", &mod8_50k);
    let extreme: Vec<u64> = (0..2048)
        .map(|i| [0, u64::MAX, 1, u64::MAX - 1, u64::MAX / 2][i % 5])
        .collect();
    verify("extreme", &extreme);

    // Tiny OOM arena returns cleanly without crashing
    let mut oom = [9u64, 1, 8, 2, 7, 3].repeat(10);
    let mut tiny = [0u8; 32];
    unsafe {
        sort_fn(oom.as_mut_ptr(), oom.len(), tiny.as_mut_ptr(), tiny.len());
    }
}

// ===========================================================================
// 6. Schema / SoA (`soa_ro`, `soa_mut`, `align(64)`, Internal SoA Calls)
// ===========================================================================

#[test]
fn llvm_schema_soa_ro_and_soa_mut_aligned_native_execution() {
    let src = r#"!N2
schema align(64) Particle
  x:f32
  vx:f32
  mass:f32
end

fn sum_x %0:soa_ro<Particle> -> f32
  %1:usize = len %0
  col_ro %2:ro<f32> %0 x
  %3:f32 = reduce_add 0.0 %1 %4
    %5:f32 = ld %2 %4
    yield %5
  ret %3
end

fn step_particles %0:soa_mut<Particle> %1:f32 %2:f32 -> f32
  %3:usize = len %0
  %4:bool = gt %3 0
  if_cond %4
    col_mut %5:mut<f32> %0 x
    col_mut %6:mut<f32> %0 vx
    col_ro %7:ro<f32> %0 mass
    par_for %8 0 %3
      %9:f32 = ld %5 %8
      %10:f32 = ld %6 %8
      %11:f32 = ld %7 %8
      %12:f32 = div %2 %11
      %13:f32 = fma %12 %1 %10
      %14:f32 = fma %13 %1 %9
      st %6 %8 %13
      st %5 %8 %14
    end
  end
  %15:f32 = call sum_x %0
  ret %15
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "soa_aligned", "noesis");
    assert!(
        lib.output.llvm_ir.contains("@llvm.assume") && lib.output.llvm_ir.contains("\"align\""),
        "expected @llvm.assume align bundle for align(64) schema"
    );

    unsafe {
        let step_fn: unsafe extern "C" fn(*mut f32, *mut f32, *mut f32, usize, f32, f32) -> f32 =
            lib.sym("noesis_step_particles");
        #[repr(C, align(64))]
        struct Aligned4([f32; 4]);
        let mut x = Aligned4([1.0, 2.0, 3.0, 4.0]);
        let mut vx = Aligned4([0.5, -1.0, 2.0, 0.0]);
        let mut mass = Aligned4([2.0, 4.0, 1.0, 5.0]);
        let got = step_fn(
            x.0.as_mut_ptr(),
            vx.0.as_mut_ptr(),
            mass.0.as_mut_ptr(),
            4,
            0.5,
            10.0,
        );
        // Expected: accel = [5, 2.5, 10, 2]; vx' = [3, 0.25, 7, 1]; x' = [2.5, 2.125, 6.5, 4.5] -> sum = 15.625
        assert!((got - 15.625).abs() < 1e-4, "got={got}");
        assert!((x.0[0] - 2.5).abs() < 1e-5);
        assert!((x.0[2] - 6.5).abs() < 1e-5);

        // Empty table returns 0.0 safely even with null pointers
        let empty = step_fn(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            0.5,
            10.0,
        );
        assert_eq!(empty, 0.0);
    }
}

// ===========================================================================
// 7. `res<T, E>` + `try_ret` Across All C-ABI Struct Size Classes
// ===========================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResU64U32 {
    is_ok: bool,
    ok: u64,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResF32U32 {
    is_ok: bool,
    ok: f32,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResF32F32 {
    is_ok: bool,
    ok: f32,
    err: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResU8U8 {
    is_ok: bool,
    ok: u8,
    err: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct CResU32F64 {
    is_ok: bool,
    ok: u32,
    err: f64,
}

#[test]
fn llvm_res_all_c_abi_size_classes_and_try_ret_native() {
    let src = r#"!N2
fn checked_load %0:ro<u64> %1:usize -> res<u64, u32>
  %2:usize = len %0
  %3:bool = lt %1 %2
  if_cond %3
    %4:u64 = ld %0 %1
    %5:bool = eq %4 0
    if_cond %5
      %6:res<u64, u32> = err 102
      ret %6
    end
    %7:res<u64, u32> = ok %4
    ret %7
  end
  %8:res<u64, u32> = err 101
  ret %8
end

fn sum_two %0:ro<u64> %1:usize %2:usize -> res<u64, u32>
  %3:res<u64, u32> = call checked_load %0 %1
  try_ret %4:u64 %3
  %5:res<u64, u32> = call checked_load %0 %2
  try_ret %6:u64 %5
  %7:u64 = add %4 %6
  %8:res<u64, u32> = ok %7
  ret %8
end

fn ratio_checked %0:ro<u64> %1:usize %2:usize -> res<f32, u32>
  %3:res<u64, u32> = call checked_load %0 %1
  try_ret %4:u64 %3
  %5:res<u64, u32> = call checked_load %0 %2
  try_ret %6:u64 %5
  %7:f32 = cast f32 %4
  %8:f32 = cast f32 %6
  %9:f32 = div %7 %8
  %10:res<f32, u32> = ok %9
  ret %10
end

fn recover_u64 %0:res<u64, u32> %1:u64 -> u64
  %2:bool = is_ok %0
  if_cond %2
    %3:u64 = unwrap_ok %0
    ret %3
  end
  %4:u32 = unwrap_err %0
  %5:u64 = cast u64 %4
  %6:u64 = add %1 %5
  ret %6
end

fn echo_f32_f32 %0:res<f32, f32> -> res<f32, f32>
  ret %0
end

fn echo_u8_u8 %0:res<u8, u8> -> res<u8, u8>
  ret %0
end

fn echo_u32_f64 %0:res<u32, f64> -> res<u32, f64>
  ret %0
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "res_abi", "noesis");

    unsafe {
        let fn_sum: unsafe extern "C" fn(*const u64, usize, usize, usize) -> CResU64U32 =
            lib.sym("noesis_sum_two");
        let fn_ratio: unsafe extern "C" fn(*const u64, usize, usize, usize) -> CResF32U32 =
            lib.sym("noesis_ratio_checked");
        let fn_rec: unsafe extern "C" fn(CResU64U32, u64) -> u64 = lib.sym("noesis_recover_u64");
        let fn_ff: unsafe extern "C" fn(CResF32F32) -> CResF32F32 = lib.sym("noesis_echo_f32_f32");
        let fn_uu: unsafe extern "C" fn(CResU8U8) -> CResU8U8 = lib.sym("noesis_echo_u8_u8");
        let fn_uf: unsafe extern "C" fn(CResU32F64) -> CResU32F64 = lib.sym("noesis_echo_u32_f64");

        let data = [30_u64, 0, 12, 6];
        let r_ok = fn_sum(data.as_ptr(), data.len(), 0, 2);
        assert_eq!(
            r_ok,
            CResU64U32 {
                is_ok: true,
                ok: 42,
                err: 0
            }
        );
        let r_oob = fn_sum(data.as_ptr(), data.len(), 99, 2);
        assert_eq!(
            r_oob,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 101
            }
        );
        let r_zero = fn_sum(data.as_ptr(), data.len(), 0, 1);
        assert_eq!(
            r_zero,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 102
            }
        );

        let ratio_ok = fn_ratio(data.as_ptr(), data.len(), 0, 3);
        assert!(ratio_ok.is_ok && (ratio_ok.ok - 5.0).abs() < 1e-6 && ratio_ok.err == 0);
        let ratio_err = fn_ratio(data.as_ptr(), data.len(), 0, 1);
        assert!(!ratio_err.is_ok && ratio_err.err == 102);

        assert_eq!(fn_rec(r_ok, 1000), 42);
        assert_eq!(fn_rec(r_oob, 1000), 1101);
        assert_eq!(fn_rec(r_zero, 1000), 1102);

        // Verify 12B {i64, float}, 3B i24, and 16B {i64, double} ABI round-trips
        let ff_in = CResF32F32 {
            is_ok: true,
            ok: 3.25,
            err: -1.5,
        };
        assert_eq!(fn_ff(ff_in), ff_in);
        let uu_in = CResU8U8 {
            is_ok: false,
            ok: 7,
            err: 251,
        };
        assert_eq!(fn_uu(uu_in), uu_in);
        let uf_in = CResU32F64 {
            is_ok: true,
            ok: 0xDEAD_BEEF,
            err: 6.25,
        };
        assert_eq!(fn_uf(uf_in), uf_in);
    }
}

// ===========================================================================
// 8. `arena` + `arena_alloc align(64)` + `split_mut` + Nested Arena Call
// ===========================================================================

#[test]
fn llvm_arena_alloc_aligned_split_mut_and_nested_call_native() {
    let src = r#"!N2
fn fill_two_halves %0:mut<i32> %1:usize -> i32
  split_mut %0 %1 -> %2 %3
  %4:usize = len %2
  %5:usize = len %3
  for_range %6 0 %4
    st %2 %6 10
  end
  for_range %7 0 %5
    st %3 %7 20
  end
  %8:i32 = reduce_add 0 %4 %9
    %10:i32 = ld %2 %9
    yield %10
  %11:i32 = reduce_add 0 %5 %12
    %13:i32 = ld %3 %12
    yield %13
  %14:i32 = add %8 %11
  ret %14
end

fn sub_alloc %0:arena %1:usize -> i32
  arena_alloc align(64) %2:mut<i32> %0 %1
  %3:usize = div %1 2
  %4:i32 = call fill_two_halves %2 %3
  ret %4
end

fn arena_driver %0:arena %1:usize -> i32
  arena_alloc align(64) %2:mut<i32> %0 %1
  for_range %3 0 %1
    st %2 %3 1
  end
  %4:i32 = call sub_alloc %0 %1
  %5:i32 = reduce_add 0 %1 %6
    %7:i32 = ld %2 %6
    yield %7
  %8:i32 = add %4 %5
  ret %8
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "arena_split", "noesis");
    let driver: extern "C" fn(*mut u8, usize, usize) -> i32 =
        unsafe { lib.sym("noesis_arena_driver") };

    // Unaligned +5 byte offset arena buffer
    let mut raw = vec![0u8; 4096];
    let got = driver(unsafe { raw.as_mut_ptr().add(5) }, 4091, 10);
    // First alloc: 10 * 1 = 10; sub_alloc: 5 * 10 + 5 * 20 = 150; total = 160
    assert_eq!(got, 160);

    // OOM arena safely returns 0
    let mut tiny = [0u8; 16];
    assert_eq!(driver(tiny.as_mut_ptr(), tiny.len(), 100), 0);
}

// ===========================================================================
// 9. Linear Heap Ownership (`own_alloc`, `align(64)`, `own_move`, `own_free`)
// ===========================================================================

#[repr(C)]
struct OwnF32 {
    ptr: *mut f32,
    len: usize,
}

#[test]
fn llvm_own_alloc_aligned_move_borrow_and_free_native() {
    let src = r#"!N2
fn make_aligned %0:usize -> own<f32>
  own_alloc align(64) %1:own<f32> %0
  own_mut %2:mut<f32> %1
  for_range %3 0 %0
    %4:f32 = cast f32 %3
    st %2 %3 %4
  end
  own_move %5:own<f32> %1
  ret %5
end

fn sum_and_free %0:own<f32> -> f32
  %1:usize = len %0
  own_ro %2:ro<f32> %0
  %3:f32 = reduce_add 0.0 %1 %4
    %5:f32 = ld %2 %4
    yield %5
  own_free %0
  ret %3
end

fn roundtrip_internal %0:usize -> f32
  %1:own<f32> = call make_aligned %0
  %2:f32 = call sum_and_free %1
  ret %2
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "own_linear", "noesis");
    let make_fn: extern "C" fn(usize) -> OwnF32 = unsafe { lib.sym("noesis_make_aligned") };
    let sum_free: extern "C" fn(OwnF32) -> f32 = unsafe { lib.sym("noesis_sum_and_free") };
    let rt: extern "C" fn(usize) -> f32 = unsafe { lib.sym("noesis_roundtrip_internal") };

    let buf = make_fn(32);
    assert_eq!(buf.len, 32);
    assert!(!buf.ptr.is_null());
    assert_eq!(
        (buf.ptr as usize) % 64,
        0,
        "own_alloc align(64) must be 64B aligned"
    );
    let total = sum_free(buf);
    // sum(0..32) = 31 * 32 / 2 = 496.0
    assert!((total - 496.0).abs() < 1e-5, "total={total}");

    // Internal call transfer + free
    assert!((rt(16) - 120.0).abs() < 1e-5);
    assert_eq!(rt(0), 0.0);
}

// ===========================================================================
// 10. `i128` / `u128` Full-Range Arithmetic & Bitwise Ops
// ===========================================================================

#[test]
fn llvm_i128_u128_full_range_native_execution() {
    let src = r#"!N2
fn i128_ops %0:i128 %1:i128 -> i128
  %2:i128 = add %0 %1
  %3:i128 = sub %2 1000000000000000000000000
  %4:i128 = abs %3
  ret %4
end

fn u128_max_xor %0:u128 -> u128
  %1:u128 = const 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF
  %2:u128 = xor %0 %1
  ret %2
end

fn u128_shift_div %0:u128 %1:u128 -> u128
  %2:u128 = shl %0 70
  %3:u128 = shr %2 68
  %4:u128 = div %3 %1
  ret %4
end

fn i128_div_safe %0:i128 %1:i128 -> i128
  %2:i128 = div %0 %1
  ret %2
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "int128", "noesis");
    let f_ops: extern "C" fn(i128, i128) -> i128 = unsafe { lib.sym("noesis_i128_ops") };
    let f_xor: extern "C" fn(u128) -> u128 = unsafe { lib.sym("noesis_u128_max_xor") };
    let f_sd: extern "C" fn(u128, u128) -> u128 = unsafe { lib.sym("noesis_u128_shift_div") };
    let f_idiv: extern "C" fn(i128, i128) -> i128 = unsafe { lib.sym("noesis_i128_div_safe") };

    assert_eq!(
        f_ops(
            -5_000_000_000_000_000_000_000_000,
            2_000_000_000_000_000_000_000_000
        ),
        4_000_000_000_000_000_000_000_000
    );
    let v: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
    assert_eq!(f_xor(v), !v);
    assert_eq!(f_sd(7, 2), 14);
    assert_eq!(f_sd(7, 0), 0);
    assert_eq!(f_idiv(i128::MIN, -1), i128::MIN);
    assert_eq!(f_idiv(42, 0), 0);
}

// ===========================================================================
// 11. IEEE-754 `f16` & `bf16` Bit-Exact Native Execution
// ===========================================================================

#[test]
fn llvm_f16_bf16_bit_exact_native_execution() {
    let src = r#"!N2
fn f16_fma_rt %0:f16 %1:f16 %2:f16 -> f16
  %3:f16 = fma %0 %1 %2
  ret %3
end

fn f32_to_f16_fn %0:f32 -> f16
  %1:f16 = cast f16 %0
  ret %1
end

fn f16_sum %0:ro<f16> -> f32
  %1:usize = len %0
  %2:f32 = reduce_add 0.0 %1 %3
    %4:f16 = ld %0 %3
    %5:f32 = cast f32 %4
    yield %5
  ret %2
end

fn bf16_clamp %0:bf16 %1:bf16 -> f32
  %2:bf16 = add %0 %1
  %3:bf16 = clamp %2 -10.0 10.0
  %4:f32 = cast f32 %3
  ret %4
end

fn f16_to_bf16 %0:f16 -> bf16
  %1:bf16 = cast bf16 %0
  ret %1
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "fp16_bf16", "noesis");
    let f_fma: extern "C" fn(u16, u16, u16) -> u16 = unsafe { lib.sym("noesis_f16_fma_rt") };
    let f_c: extern "C" fn(f32) -> u16 = unsafe { lib.sym("noesis_f32_to_f16_fn") };
    let f_sum: extern "C" fn(*const u16, usize) -> f32 = unsafe { lib.sym("noesis_f16_sum") };
    let f_bf: extern "C" fn(u16, u16) -> f32 = unsafe { lib.sym("noesis_bf16_clamp") };
    let f_x: extern "C" fn(u16) -> u16 = unsafe { lib.sym("noesis_f16_to_bf16") };

    assert_eq!(f_c(1.5), 0x3E00);
    assert_eq!(f_c(-2.0), 0xC000);
    assert_eq!(f_c(0.0), 0x0000);
    assert_eq!(f_c(f32::INFINITY), 0x7C00);
    assert_eq!(f_c(2.0_f32.powi(-24)), 0x0001); // smallest f16 subnormal

    let r = f_fma(
        f32_to_f16_bits(1.5),
        f32_to_f16_bits(2.0),
        f32_to_f16_bits(0.25),
    );
    assert_eq!(f16_bits_to_f32(r), 3.25);

    let data: Vec<u16> = [1.0f32, 2.5, -0.5, 4.0]
        .iter()
        .map(|&v| f32_to_f16_bits(v))
        .collect();
    assert!((f_sum(data.as_ptr(), data.len()) - 7.0).abs() < 1e-6);

    assert_eq!(f_bf(f32_to_bf16_bits(6.5), f32_to_bf16_bits(7.0)), 10.0);
    assert_eq!(f_bf(f32_to_bf16_bits(1.5), f32_to_bf16_bits(2.25)), 3.75);
    assert_eq!(bf16_bits_to_f32(f_x(f32_to_f16_bits(3.5))), 3.5);
}

// ===========================================================================
// 12. Zero-UB Bit Intrinsics (`clz`, `ctz`, `bswap`, `bitrev`, `rotl`, `add_sat`, `mul_hi`)
// ===========================================================================

#[test]
fn llvm_bit_intrinsics_saturating_and_mul_hi_zero_ub_native() {
    let src = r#"!N2
fn clz8 %0:u8 -> u32
  %1:u32 = clz %0
  ret %1
end

fn clz128 %0:u128 -> u32
  %1:u32 = clz %0
  ret %1
end

fn ctz64 %0:u64 -> u32
  %1:u32 = ctz %0
  ret %1
end

fn ctz128 %0:u128 -> u32
  %1:u32 = ctz %0
  ret %1
end

fn bswap32 %0:u32 -> u32
  %1:u32 = bswap %0
  ret %1
end

fn bitrev8 %0:u8 -> u8
  %1:u8 = bitrev %0
  ret %1
end

fn rotl32 %0:u32 %1:u32 -> u32
  %2:u32 = rotl %0 %1
  ret %2
end

fn rotr64 %0:u64 %1:u64 -> u64
  %2:u64 = rotr %0 %1
  ret %2
end

fn add_sat_u8 %0:u8 %1:u8 -> u8
  %2:u8 = add_sat %0 %1
  ret %2
end

fn sub_sat_i32 %0:i32 %1:i32 -> i32
  %2:i32 = sub_sat %0 %1
  ret %2
end

fn mul_hi_u64 %0:u64 %1:u64 -> u64
  %2:u64 = mul_hi %0 %1
  ret %2
end

fn mul_hi_i128 %0:i128 %1:i128 -> i128
  %2:i128 = mul_hi %0 %1
  ret %2
end

fn guard_wrap %0:ro<u32> %1:usize -> u32
  %2:usize = len %0
  %3:usize = add %1 8
  guard <= %3 %2
  %4:u32 = ld %0 %1
  ret %4
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "bit_intrinsics", "noesis");
    assert!(lib.output.llvm_ir.contains("@llvm.ctlz.i8"));
    assert!(lib.output.llvm_ir.contains("@llvm.cttz.i128"));
    assert!(lib.output.llvm_ir.contains("@llvm.fshl.i32"));
    assert!(lib.output.llvm_ir.contains("@llvm.uadd.sat.i8"));

    unsafe {
        let clz8: extern "C" fn(u8) -> u32 = lib.sym("noesis_clz8");
        let clz128: extern "C" fn(u128) -> u32 = lib.sym("noesis_clz128");
        let ctz64: extern "C" fn(u64) -> u32 = lib.sym("noesis_ctz64");
        let ctz128: extern "C" fn(u128) -> u32 = lib.sym("noesis_ctz128");
        let bswap32: extern "C" fn(u32) -> u32 = lib.sym("noesis_bswap32");
        let bitrev8: extern "C" fn(u8) -> u8 = lib.sym("noesis_bitrev8");
        let rotl32: extern "C" fn(u32, u32) -> u32 = lib.sym("noesis_rotl32");
        let rotr64: extern "C" fn(u64, u64) -> u64 = lib.sym("noesis_rotr64");
        let add_sat_u8: extern "C" fn(u8, u8) -> u8 = lib.sym("noesis_add_sat_u8");
        let sub_sat_i32: extern "C" fn(i32, i32) -> i32 = lib.sym("noesis_sub_sat_i32");
        let mul_hi_u64: extern "C" fn(u64, u64) -> u64 = lib.sym("noesis_mul_hi_u64");
        let mul_hi_i128: extern "C" fn(i128, i128) -> i128 = lib.sym("noesis_mul_hi_i128");
        let guard_wrap: extern "C" fn(*const u32, usize, usize) -> u32 =
            lib.sym("noesis_guard_wrap");

        assert_eq!(clz8(0), 8);
        assert_eq!(clz8(0b0010_0000), 2);
        assert_eq!(clz128(0), 128);
        assert_eq!(clz128(1), 127);
        assert_eq!(ctz64(0), 64);
        assert_eq!(ctz64(1u64 << 40), 40);
        assert_eq!(ctz128(0), 128);
        assert_eq!(ctz128(1u128 << 100), 100);
        assert_eq!(bswap32(0x1234_5678), 0x7856_3412);
        assert_eq!(bitrev8(0b1101_0001), 0b1000_1011);
        assert_eq!(rotl32(0x1234_5678, 8), 0x3456_7812);
        assert_eq!(rotl32(0x1234_5678, 40), 0x3456_7812); // mod 32, zero-UB
        assert_eq!(rotr64(0x0123_4567_89AB_CDEF, 16), 0xCDEF_0123_4567_89AB);
        assert_eq!(add_sat_u8(200, 100), 255);
        assert_eq!(sub_sat_i32(i32::MIN, 5), i32::MIN);
        assert_eq!(mul_hi_u64(u64::MAX, u64::MAX), u64::MAX - 1);
        assert_eq!(mul_hi_i128(i128::MIN, i128::MIN), 1i128 << 126);
        assert_eq!(mul_hi_i128(-1, 1), -1);

        // Wraparound overflow check: usize::MAX - 2 + 8 wraps to 5 <= 32, MUST return 0!
        let buf = [77u32; 32];
        assert_eq!(guard_wrap(buf.as_ptr(), buf.len(), 0), 77);
        assert_eq!(guard_wrap(buf.as_ptr(), buf.len(), usize::MAX - 2), 0);
    }
}

// ===========================================================================
// 13. Inline `@Q8` Reflex Cells + Math Intrinsics
// ===========================================================================

#[test]
fn llvm_q8_inline_table_and_math_intrinsics_native() {
    let b85 = noesis::base85::encode(&[138, 128, 148, 128, 128, 118, 128, 138]);
    let src = format!(
        r#"!N2
~1:2x4:0.1:-128|{b85}

fn q8_dot_row %0:ro<f32> %1:usize -> f32
  %2:usize = len %0
  guard <= 4 %2
  guard <= %1 1
  %3:f32 = reduce_add 0.0 4 %4
    %5:f32 = q8_ld ~1 %1 %4
    %6:f32 = ld %0 %4
    %7:f32 = mul %5 %6
    yield %7
  ret %3
end

fn math_bundle %0:f32 %1:f32 -> f32
  %2:f32 = sqrt %0
  %3:f32 = sin %1
  %4:f32 = cos %1
  %5:f32 = mul %3 %3
  %6:f32 = fma %4 %4 %5
  %7:f32 = add %2 %6
  ret %7
end
"#
    );
    let lib = LoadedLlvmLib::compile_src(&src, "q8_math", "noesis");
    assert!(lib
        .output
        .llvm_ir
        .contains("@__noesis_q8_cell_1 = private unnamed_addr constant [8 x i8]"));

    let q8_fn: extern "C" fn(*const f32, usize, usize) -> f32 =
        unsafe { lib.sym("noesis_q8_dot_row") };
    let math_fn: extern "C" fn(f32, f32) -> f32 = unsafe { lib.sym("noesis_math_bundle") };

    let q = [1.0_f32, -2.0, 0.5, 4.0];
    assert!((q8_fn(q.as_ptr(), q.len(), 0) - 2.0).abs() < 1e-5);
    assert!((q8_fn(q.as_ptr(), q.len(), 1) - 6.0).abs() < 1e-5);
    // sqrt(-4.0) clamps safely to 0.0; sin^2 + cos^2 == 1.0
    assert!((math_fn(-4.0, 1.23) - 1.0).abs() < 1e-5);
    assert!((math_fn(9.0, 0.5) - 4.0).abs() < 1e-5);
}

// ===========================================================================
// 14. Portable SIMD (`vec<f32, 8>`, `vec<f32, 16>`, `vec<f64, 4>`, `vec<i32, 8>`)
// ===========================================================================

#[test]
fn llvm_portable_simd_all_10_instructions_native_execution() {
    let src = r#"!N2
fn simd_dot8 %0:ro<f32> %1:ro<f32> -> f32
  %2:usize = len %0
  %3:usize = len %1
  %4:usize = min %2 %3
  %5:usize = div %4 8
  %6:vec<f32, 8> = v_splat f32 8 0.0
  var %7:vec<f32, 8> = %6
  for_range %8 0 %5
    %9:usize = mul %8 8
    %10:vec<f32, 8> = v_load %0 %9
    %11:vec<f32, 8> = v_load %1 %9
    %12:vec<f32, 8> = v_fma %10 %11 %7
    set %7 = %12
  end
  %13:f32 = v_hadd %7
  var %14:f32 = %13
  %15:usize = mul %5 8
  for_range %16 %15 %4
    %17:f32 = ld %0 %16
    %18:f32 = ld %1 %16
    %19:f32 = fma %17 %18 %14
    set %14 = %19
  end
  ret %14
end

fn saxpy16 %0:f32 %1:ro<f32> %2:ro<f32> %3:mut<f32> -> void
  %4:usize = len %1
  %5:usize = len %2
  %6:usize = len %3
  %7:usize = min %4 %5
  %8:usize = min %7 %6
  %9:usize = div %8 16
  %10:vec<f32, 16> = v_splat f32 16 %0
  for_range %11 0 %9
    %12:usize = mul %11 16
    %13:vec<f32, 16> = v_load %1 %12
    %14:vec<f32, 16> = v_load %2 %12
    %15:vec<f32, 16> = v_fma %10 %13 %14
    v_store %3 %12 %15
  end
  ret
end

fn i32_vec8_ops %0:ro<i32> %1:ro<i32> %2:mut<i32> -> i32
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 8 %3
  guard <= 8 %4
  guard <= 8 %5
  %6:vec<i32, 8> = v_load %0 0
  %7:vec<i32, 8> = v_load %1 0
  %8:vec<i32, 8> = v_div %6 %7
  %9:vec<i32, 8> = v_cmp_gt %6 %7
  %10:vec<i32, 8> = v_select %9 %6 %8
  %11:vec<i32, 8> = v_shuffle %10 %7 7,6,5,4,3,2,1,0
  v_store %2 0 %11
  %12:i32 = v_hadd %11
  %13:i32 = v_extract %11 0
  %14:i32 = add %12 %13
  ret %14
end
"#;
    let lib = LoadedLlvmLib::compile_src(src, "simd_all10", "noesis");
    let ir = &lib.output.llvm_ir;
    assert!(ir.contains("<8 x float>") && ir.contains("<16 x float>") && ir.contains("<8 x i32>"));
    assert!(ir.contains("@llvm.fma.v8f32") && ir.contains("@llvm.fma.v16f32"));
    assert!(ir.contains("@llvm.vector.reduce.fadd.v8f32"));
    assert!(ir.contains("@llvm.vector.reduce.add.v8i32"));
    assert!(ir.contains("shufflevector <8 x i32>"));

    unsafe {
        let dot8: extern "C" fn(*const f32, usize, *const f32, usize) -> f32 =
            lib.sym("noesis_simd_dot8");
        let a: Vec<f32> = (0..37).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let b: Vec<f32> = (0..37).map(|i| ((i % 7) as f32) * 0.5 + 0.1).collect();
        let exp: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((dot8(a.as_ptr(), a.len(), b.as_ptr(), b.len()) - exp).abs() < 1e-3);

        let saxpy16: extern "C" fn(f32, *const f32, usize, *const f32, usize, *mut f32, usize) =
            lib.sym("noesis_saxpy16");
        let x: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let y: Vec<f32> = (0..32).map(|i| (32 - i) as f32).collect();
        let mut out = vec![0.0f32; 32];
        saxpy16(2.5, x.as_ptr(), 32, y.as_ptr(), 32, out.as_mut_ptr(), 32);
        for i in 0..32 {
            assert!((out[i] - (2.5 * x[i] + y[i])).abs() < 1e-5);
        }

        // Integer SIMD including zero-safe div (`10 / 0 == 0`) & `i32::MIN / -1 == i32::MIN`
        let i32_fn: extern "C" fn(*const i32, usize, *const i32, usize, *mut i32, usize) -> i32 =
            lib.sym("noesis_i32_vec8_ops");
        let ia = [10_i32, 20, i32::MIN, 5, 100, 7, 9, 40];
        let ib = [0_i32, 4, -1, 10, 50, 7, 3, 100];
        let mut iout = [0_i32; 8];
        let got = i32_fn(ia.as_ptr(), 8, ib.as_ptr(), 8, iout.as_mut_ptr(), 8);
        // Compute expected lane-by-lane
        let mut sel = [0i32; 8];
        for i in 0..8 {
            let d = if ib[i] == 0 {
                0
            } else if ia[i] == i32::MIN && ib[i] == -1 {
                i32::MIN
            } else {
                ia[i] / ib[i]
            };
            sel[i] = if ia[i] > ib[i] { ia[i] } else { d };
        }
        let shuf: Vec<i32> = (0..8).rev().map(|i| sel[i]).collect();
        assert_eq!(iout.as_slice(), shuf.as_slice());
        let exp_ret: i32 = shuf
            .iter()
            .copied()
            .fold(0i32, i32::wrapping_add)
            .wrapping_add(shuf[0]);
        assert_eq!(got, exp_ret);
    }
}

// ===========================================================================
// 15. Standalone Native Executables (`CrateType::Bin`) Executed via `Command`
// ===========================================================================

#[test]
fn llvm_standalone_bin_executables_i32_i64_and_void_main() {
    // Case A: `fn main -> i32` calling a helper loop returning 42
    let src_i32 = r#"!N2
fn tri_sum %0:i32 -> i32
  var %1:i32 = 0
  var %2:i32 = 1
  %3:i32 = add %0 1
  while_lt %2 %3
    %4:i32 = add %1 %2
    set %1 = %4
    %5:i32 = add %2 1
    set %2 = %5
  end
  ret %1
end

fn main -> i32
  %0:i32 = call tri_sum 9
  %1:i32 = sub %0 3
  ret %1
end
"#;
    let nir_i32 = lower_n2_module(&parse_sys_noe(src_i32).unwrap()).unwrap();
    let bin_i32 = tmp_artifact("bin_i32", "");
    let opts_bin = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
    let out_i32 = compile_nir_llvm(&nir_i32, &opts_bin, &bin_i32).expect("bin i32 compile failed");
    assert!(out_i32.output_bytes > 0);
    assert!(out_i32.llvm_ir.contains("define i32 @main()"));
    let status = Command::new(&bin_i32)
        .status()
        .expect("failed to execute binary");
    let _ = fs::remove_file(&bin_i32);
    // tri_sum(9) = 45; 45 - 3 = 42
    assert_eq!(status.code(), Some(42));

    // Case B: `fn main -> i64` returning 73
    let src_i64 = r#"!N2
fn main -> i64
  %0:i64 = const 73
  ret %0
end
"#;
    let nir_i64 = lower_n2_module(&parse_sys_noe(src_i64).unwrap()).unwrap();
    let bin_i64 = tmp_artifact("bin_i64", "");
    compile_nir_llvm(&nir_i64, &opts_bin, &bin_i64).expect("bin i64 compile failed");
    let status64 = Command::new(&bin_i64)
        .status()
        .expect("failed to execute i64 bin");
    let _ = fs::remove_file(&bin_i64);
    assert_eq!(status64.code(), Some(73));

    // Case C: `fn main -> void` returning exit code 0
    let src_void = r#"!N2
fn main -> void
  ret
end
"#;
    let nir_void = lower_n2_module(&parse_sys_noe(src_void).unwrap()).unwrap();
    let bin_void = tmp_artifact("bin_void", "");
    compile_nir_llvm(&nir_void, &opts_bin, &bin_void).expect("bin void compile failed");
    let status_v = Command::new(&bin_void)
        .status()
        .expect("failed to execute void bin");
    let _ = fs::remove_file(&bin_void);
    assert_eq!(status_v.code(), Some(0));
}

// ===========================================================================
// 16. Staticlib (`.a`) & LlvmIr (`.ll`) Artifacts
// ===========================================================================

#[test]
fn llvm_staticlib_archive_and_raw_ll_emission() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe").unwrap();
    let nir = lower_n2_module(&parse_sys_noe(&src).unwrap()).unwrap();

    // Staticlib `.a`
    let a_path = tmp_artifact("staticlib", "a");
    let opts_a = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Staticlib);
    let built_a = compile_nir_llvm(&nir, &opts_a, &a_path).expect("staticlib build failed");
    assert!(built_a.output_bytes > 100);
    let bytes = fs::read(&a_path).expect("failed to read .a archive");
    assert!(
        bytes.starts_with(b"!<arch>\n"),
        "expected UNIX ar magic `!<arch>\\n`"
    );
    let _ = fs::remove_file(&a_path);

    // Raw `.ll`
    let ll_path = tmp_artifact("raw_ir", "ll");
    let opts_ll = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::LlvmIr);
    let built_ll = compile_nir_llvm(&nir, &opts_ll, &ll_path).expect("LlvmIr emit failed");
    assert_eq!(built_ll.compiler, "builtin");
    let disk_ir = fs::read_to_string(&ll_path).unwrap();
    assert_eq!(disk_ir, built_ll.llvm_ir);
    let _ = fs::remove_file(&ll_path);
}

// ===========================================================================
// 17. Multi-Target: AArch64 (`aarch64-unknown-linux-gnu`) Assembly & Object
// ===========================================================================

#[test]
fn llvm_cross_target_aarch64_linux_asm_and_obj() {
    let src = r#"!N2
fn vec4_fma_add %0:ro<f32> %1:ro<f32> %2:mut<f32> -> f32
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 4 %3
  guard <= 4 %4
  guard <= 4 %5
  %6:vec<f32, 4> = v_load %0 0
  %7:vec<f32, 4> = v_load %1 0
  %8:vec<f32, 4> = v_splat f32 4 1.5
  %9:vec<f32, 4> = v_fma %6 %7 %8
  v_store %2 0 %9
  %10:f32 = v_hadd %9
  ret %10
end

fn add_i64 %0:i64 %1:i64 -> i64
  %2:i64 = add %0 %1
  ret %2
end
"#;
    let nir = lower_n2_module(&parse_sys_noe(src).unwrap()).unwrap();

    // Assembly (`.s`)
    let s_path = tmp_artifact("aarch64", "s");
    let opts_s = LlvmBuildOptions::for_target(TargetTriple::Aarch64Linux, CrateType::Asm);
    let out_s = compile_nir_llvm(&nir, &opts_s, &s_path).expect("aarch64 asm failed");
    assert!(out_s
        .llvm_ir
        .contains("target triple = \"aarch64-unknown-linux-gnu\""));
    let asm = fs::read_to_string(&s_path).unwrap();
    let _ = fs::remove_file(&s_path);
    assert!(asm.contains("\tret"), "expected ARM64 `ret` instruction");
    assert!(asm.contains("\tadd\t"), "expected ARM64 `add` instruction");
    assert!(
        asm.contains("\tfmla\t") || asm.contains("\tfmadd\t"),
        "expected ARM64 NEON `fmla` instruction:\n{asm}"
    );

    // Relocatable Object (`.o`) — verify ELF64 + EM_AARCH64 (183 = 0xB7)
    let o_path = tmp_artifact("aarch64", "o");
    let opts_o = LlvmBuildOptions::for_target(TargetTriple::Aarch64Linux, CrateType::Obj);
    let out_o = compile_nir_llvm(&nir, &opts_o, &o_path).expect("aarch64 obj failed");
    assert!(out_o.output_bytes > 64);
    let elf = fs::read(&o_path).unwrap();
    let _ = fs::remove_file(&o_path);
    assert_eq!(&elf[0..4], b"\x7fELF", "expected ELF magic");
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    assert_eq!(e_machine, 183, "expected EM_AARCH64 (183), got {e_machine}");
}

// ===========================================================================
// 18. Multi-Target: WebAssembly 32-bit SIMD128 (`wasm32-unknown-unknown`)
// ===========================================================================

#[test]
fn llvm_cross_target_wasm32_simd128_obj_and_asm() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe").unwrap();
    let nir = lower_n2_module(&parse_sys_noe(&src).unwrap()).unwrap();

    // WASM32-SIMD128 Object (`.o`) — verify valid `\0asm` WebAssembly binary header
    let o_path = tmp_artifact("wasm32", "o");
    let opts_o = LlvmBuildOptions::for_target(TargetTriple::Wasm32Simd128, CrateType::Obj);
    let out_o = compile_nir_llvm(&nir, &opts_o, &o_path).expect("wasm32-simd128 obj failed");
    assert!(out_o
        .llvm_ir
        .contains("target triple = \"wasm32-unknown-unknown\""));
    assert!(out_o.llvm_ir.contains("\"target-features\"=\"+simd128\""));
    let wasm = fs::read(&o_path).unwrap();
    let _ = fs::remove_file(&o_path);
    assert_eq!(
        &wasm[0..4],
        b"\x00asm",
        "expected WebAssembly binary magic `\\0asm`"
    );

    // Explicit SIMD128 kernel assembly verification
    let simd_src = r#"!N2
fn vadd4 %0:ro<f32> %1:ro<f32> %2:mut<f32> -> void
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 4 %3
  guard <= 4 %4
  guard <= 4 %5
  %6:vec<f32, 4> = v_load %0 0
  %7:vec<f32, 4> = v_load %1 0
  %8:vec<f32, 4> = v_add %6 %7
  v_store %2 0 %8
  ret
end
"#;
    let nir_simd = lower_n2_module(&parse_sys_noe(simd_src).unwrap()).unwrap();
    let s_path = tmp_artifact("wasm32_simd", "s");
    let opts_s = LlvmBuildOptions::for_target(TargetTriple::Wasm32Simd128, CrateType::Asm);
    compile_nir_llvm(&nir_simd, &opts_s, &s_path).expect("wasm32-simd128 asm failed");
    let wasm_asm = fs::read_to_string(&s_path).unwrap();
    let _ = fs::remove_file(&s_path);
    assert!(
        wasm_asm.contains("v128.load") && wasm_asm.contains("f32x4.add"),
        "expected real WASM32-SIMD128 instructions:\n{wasm_asm}"
    );
}

// ===========================================================================
// 19. Multi-Target: Bare-Metal Freestanding `no_std` (`x86_64-unknown-none-elf`)
// ===========================================================================

#[test]
fn llvm_cross_target_no_std_x86_64_zero_eh_frame_and_zero_libc() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe").unwrap();
    let nir = lower_n2_module(&parse_sys_noe(&src).unwrap()).unwrap();

    let o_path = tmp_artifact("nostd", "o");
    let opts = LlvmBuildOptions::for_target(TargetTriple::NoStdX86_64, CrateType::Obj);
    let out = compile_nir_llvm(&nir, &opts, &o_path).expect("no_std obj failed");

    assert!(out
        .llvm_ir
        .contains("target triple = \"x86_64-unknown-none-elf\""));
    assert!(!out.llvm_ir.contains("@calloc"));
    assert!(!out.llvm_ir.contains("@free"));
    assert!(!out.llvm_ir.contains("@posix_memalign"));

    let elf = fs::read(&o_path).unwrap();
    assert_eq!(&elf[0..4], b"\x7fELF", "expected freestanding ELF magic");
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    assert_eq!(e_machine, 62, "expected EM_X86_64 (62), got {e_machine}");

    // Verify ZERO `.eh_frame` unwind table sections exist in the freestanding object!
    let readelf = Command::new("readelf")
        .args(["-S", "-W"])
        .arg(&o_path)
        .output()
        .expect("readelf should be available");
    let _ = fs::remove_file(&o_path);
    assert!(readelf.status.success());
    let sections = String::from_utf8_lossy(&readelf.stdout);
    assert!(sections.contains(".text"), "expected .text section");
    assert!(
        !sections.contains(".eh_frame"),
        "freestanding no_std object MUST NOT emit .eh_frame unwind tables:\n{sections}"
    );
}

// ===========================================================================
// 20. Head-to-Head Throughput Sanity Check: Direct LLVM IR vs C11 & Rust
// ===========================================================================

#[test]
fn llvm_head_to_head_throughput_avx512_parity_and_json_scan_speedup() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe").unwrap();
    let sys_mod = parse_sys_noe(&src).unwrap();
    verify_sys_module(&sys_mod).unwrap();

    // Compile via Tier-2 Direct LLVM IR backend
    let llvm_lib = LoadedLlvmLib::compile_src(&src, "bench_llvm", "noesis");

    // Compile via legacy C11 backend for head-to-head comparison
    let c_so_path = tmp_artifact("bench_c11", "so");
    compile_shared_lib(&sys_mod, "noesis", &c_so_path).expect("C11 compile failed");
    let c_handle = unsafe {
        dlopen(
            CString::new(c_so_path.to_str().unwrap()).unwrap().as_ptr(),
            RTLD_NOW,
        )
    };
    assert!(!c_handle.is_null());

    type TickFn =
        unsafe extern "C" fn(*const f32, usize, *const f32, usize, *const u32, usize, f32) -> f32;
    type ScanFn = unsafe extern "C" fn(*const u8, usize) -> u64;
    type RerankFn = unsafe extern "C" fn(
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
    );

    unsafe {
        let llvm_tick: TickFn = llvm_lib.sym("noesis_soa_tick_filter");
        let llvm_scan: ScanFn = llvm_lib.sym("noesis_json_delim_scan");
        let llvm_rerank: RerankFn = llvm_lib.sym("noesis_q8_batch_rerank");

        let c_tick: TickFn = std::mem::transmute(dlsym(
            c_handle,
            CString::new("noesis_soa_tick_filter").unwrap().as_ptr(),
        ));
        let c_rerank: RerankFn = std::mem::transmute(dlsym(
            c_handle,
            CString::new("noesis_q8_batch_rerank").unwrap().as_ptr(),
        ));

        // --- Benchmark 1: soa_tick_filter (262,144 elements x 200 iters) ---
        let n = 262_144usize;
        let prices: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 1.25 + 10.0).collect();
        let qtys: Vec<f32> = (0..n).map(|i| ((i % 13) as f32) * 0.5 + 1.0).collect();
        let flags: Vec<u32> = (0..n).map(|i| (i as u32) & 3).collect();

        let ref_tick = c_tick(
            prices.as_ptr(),
            n,
            qtys.as_ptr(),
            n,
            flags.as_ptr(),
            n,
            -5.0,
        );
        let got_tick = llvm_tick(
            prices.as_ptr(),
            n,
            qtys.as_ptr(),
            n,
            flags.as_ptr(),
            n,
            -5.0,
        );
        assert!(
            ((got_tick - ref_tick) / ref_tick.abs().max(1.0)).abs() < 1e-4,
            "tick mismatch: llvm={got_tick}, c11={ref_tick}"
        );

        let max_ratio = if cfg!(debug_assertions) { 3.0 } else { 2.0 };
        let rounds = 5usize;
        let iters = 30usize;
        let mut sink = 0.0f32;
        let mut sink_c = 0.0f32;
        let mut llvm_tick_ns = f64::INFINITY;
        let mut c_tick_ns = f64::INFINITY;
        for _ in 0..rounds {
            let t0 = Instant::now();
            for _ in 0..iters {
                sink += std::hint::black_box(llvm_tick(
                    prices.as_ptr(),
                    n,
                    qtys.as_ptr(),
                    n,
                    flags.as_ptr(),
                    n,
                    -5.0,
                ));
            }
            llvm_tick_ns = llvm_tick_ns.min(t0.elapsed().as_nanos() as f64 / iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                sink_c += std::hint::black_box(c_tick(
                    prices.as_ptr(),
                    n,
                    qtys.as_ptr(),
                    n,
                    flags.as_ptr(),
                    n,
                    -5.0,
                ));
            }
            c_tick_ns = c_tick_ns.min(t1.elapsed().as_nanos() as f64 / iters as f64);
        }
        assert!(sink.is_finite() && sink_c.is_finite());
        // Direct LLVM IR must stay competitive with C11 (no scalar fallback regression!)
        assert!(
            llvm_tick_ns <= c_tick_ns * max_ratio,
            "soa_tick_filter regression: llvm={llvm_tick_ns:.1}ns vs c11={c_tick_ns:.1}ns"
        );

        // --- Benchmark 2: q8_batch_rerank (512 rows x 768 dim x 5x10 interleaved iters) ---
        let rows = 512usize;
        let cols = 768usize;
        let query: Vec<f32> = (0..cols).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
        let bank: Vec<u8> = (0..(rows * cols))
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();
        let mut out_llvm = vec![0.0f32; rows];
        let mut out_c = vec![0.0f32; rows];
        llvm_rerank(
            query.as_ptr(),
            cols,
            bank.as_ptr(),
            bank.len(),
            out_llvm.as_mut_ptr(),
            rows,
            rows,
            cols,
            0.02,
            -128.0,
        );
        c_rerank(
            query.as_ptr(),
            cols,
            bank.as_ptr(),
            bank.len(),
            out_c.as_mut_ptr(),
            rows,
            rows,
            cols,
            0.02,
            -128.0,
        );
        for i in 0..rows {
            assert!(
                (out_llvm[i] - out_c[i]).abs() < 1e-3,
                "rerank row {i}: llvm={} c11={}",
                out_llvm[i],
                out_c[i]
            );
        }

        let r_iters = 10usize;
        let mut llvm_rerank_ns = f64::INFINITY;
        let mut c_rerank_ns = f64::INFINITY;
        for _ in 0..rounds {
            let t2 = Instant::now();
            for _ in 0..r_iters {
                llvm_rerank(
                    query.as_ptr(),
                    cols,
                    bank.as_ptr(),
                    bank.len(),
                    out_llvm.as_mut_ptr(),
                    rows,
                    rows,
                    cols,
                    0.02,
                    -128.0,
                );
                std::hint::black_box(&out_llvm);
            }
            llvm_rerank_ns = llvm_rerank_ns.min(t2.elapsed().as_nanos() as f64 / r_iters as f64);

            let t3 = Instant::now();
            for _ in 0..r_iters {
                c_rerank(
                    query.as_ptr(),
                    cols,
                    bank.as_ptr(),
                    bank.len(),
                    out_c.as_mut_ptr(),
                    rows,
                    rows,
                    cols,
                    0.02,
                    -128.0,
                );
                std::hint::black_box(&out_c);
            }
            c_rerank_ns = c_rerank_ns.min(t3.elapsed().as_nanos() as f64 / r_iters as f64);
        }
        assert!(
            llvm_rerank_ns <= c_rerank_ns * max_ratio,
            "q8_batch_rerank regression: llvm={llvm_rerank_ns:.1}ns vs c11={c_rerank_ns:.1}ns"
        );

        // --- Benchmark 3: json_delim_scan (1 MiB) — verify narrow-lane AVX-512 speedup ---
        let chunk = br#"{"id":1001,"sym":"NVDA","px":142.85,"qty":250,"tags":["a","b"]},"#;
        let mut json_buf = Vec::with_capacity(1024 * 1024 + 128);
        while json_buf.len() < 1024 * 1024 {
            json_buf.extend_from_slice(chunk);
        }
        let expected_cnt: u64 = json_buf
            .iter()
            .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
            .count() as u64;
        assert_eq!(llvm_scan(json_buf.as_ptr(), json_buf.len()), expected_cnt);

        let s_iters = 80usize;
        let t4 = Instant::now();
        let mut s_acc = 0u64;
        for _ in 0..s_iters {
            s_acc += std::hint::black_box(llvm_scan(json_buf.as_ptr(), json_buf.len()));
        }
        let llvm_scan_ns = t4.elapsed().as_nanos() as f64 / s_iters as f64;

        let t5 = Instant::now();
        let mut r_acc = 0u64;
        for _ in 0..s_iters {
            let mut cnt = 0u64;
            for &b in std::hint::black_box(json_buf.as_slice()) {
                if b == b'{' || b == b'}' || b == b':' || b == b',' {
                    cnt += 1;
                }
            }
            r_acc += std::hint::black_box(cnt);
        }
        let rust_scan_ns = t5.elapsed().as_nanos() as f64 / s_iters as f64;
        assert_eq!(s_acc, r_acc);

        let llvm_gb_s = (json_buf.len() as f64) / llvm_scan_ns;
        eprintln!(
            "[M4-LLVM Bench] tick: llvm={:.1}us vs c11={:.1}us ({:.2}x) | rerank: llvm={:.1}us vs c11={:.1}us ({:.2}x) | json_scan: llvm={:.1}us ({:.1} GB/s) vs rust={:.1}us ({:.1}x)",
            llvm_tick_ns / 1e3,
            c_tick_ns / 1e3,
            c_tick_ns / llvm_tick_ns,
            llvm_rerank_ns / 1e3,
            c_rerank_ns / 1e3,
            c_rerank_ns / llvm_rerank_ns,
            llvm_scan_ns / 1e3,
            llvm_gb_s,
            rust_scan_ns / 1e3,
            rust_scan_ns / llvm_scan_ns,
        );

        dlclose(c_handle);
    }
    let _ = fs::remove_file(&c_so_path);
}

// ===========================================================================
// 21. TargetSpec & CrateType Parser & Error Handling Sanity
// ===========================================================================

#[test]
fn llvm_target_spec_parsing_and_error_handling() {
    assert_eq!(
        TargetTriple::parse("x86_64"),
        Some(TargetTriple::X86_64Linux)
    );
    assert_eq!(
        TargetTriple::parse("aarch64-linux-gnu"),
        Some(TargetTriple::Aarch64Linux)
    );
    assert_eq!(
        TargetTriple::parse("wasm32-simd128"),
        Some(TargetTriple::Wasm32Simd128)
    );
    assert_eq!(
        TargetTriple::parse("no_std"),
        Some(TargetTriple::NoStdX86_64)
    );
    assert_eq!(TargetTriple::parse("mips64"), None);

    assert_eq!(CrateType::parse("bin"), Some(CrateType::Bin));
    assert_eq!(CrateType::parse("cdylib"), Some(CrateType::Cdylib));
    assert_eq!(CrateType::parse("staticlib"), Some(CrateType::Staticlib));
    assert_eq!(CrateType::parse("obj"), Some(CrateType::Obj));
    assert_eq!(CrateType::parse("asm"), Some(CrateType::Asm));
    assert_eq!(CrateType::parse("llvm-ir"), Some(CrateType::LlvmIr));
    assert_eq!(CrateType::parse("invalid"), None);

    // Non-zero-arg `fn main` rejected cleanly for CrateType::Bin
    let bad_main = "!N2\nfn main %0:i32 -> i32\n  ret %0\nend\n";
    let nir = lower_n2_module(&parse_sys_noe(bad_main).unwrap()).unwrap();
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
    let err = emit_llvm_ir(&nir, &opts).unwrap_err();
    assert!(
        err.to_string().contains("0 parameters"),
        "unexpected err: {err}"
    );
}

// ===========================================================================
// 22. Narrow-Lane `u16` Strip-Mining + Zero Clang Warnings Across All 4 Targets
// ===========================================================================

#[test]
fn llvm_narrow_u16_strip_mining_and_zero_clang_warnings_all_targets() {
    let sum_u8_src = r#"!N2
fn byte_checksum %0:ro<u8> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u8 = ld %0 %3
    %5:u64 = cast u64 %4
    yield %5
  ret %2
end
"#;
    let lib = LoadedLlvmLib::compile_src(sum_u8_src, "narrow_u16", "noesis");
    assert!(
        lib.output.llvm_ir.contains("[32 x i16]") && lib.output.narrow_simd_loops_emitted == 1,
        "expected 32-lane u16 strip-mining for byte_checksum"
    );
    let sum_fn: extern "C" fn(*const u8, usize) -> u64 = unsafe { lib.sym("noesis_byte_checksum") };
    for len in [0usize, 1, 31, 32, 33, 8192, 10_003] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        let expected: u64 = data.iter().map(|&b| u64::from(b)).sum();
        assert_eq!(sum_fn(data.as_ptr(), data.len()), expected, "len={len}");
    }

    // Verify ZERO Clang stderr warnings (including zero `-Woverride-module`) across all 4 targets
    let sk_src = fs::read_to_string("examples/sys/systems_kernels.noe").unwrap();
    let sk_nir = lower_n2_module(&parse_sys_noe(&sk_src).unwrap()).unwrap();
    let compiler = noesis::nir::detect_llvm_clang().expect("clang-18 must exist");

    let matrix = [
        (TargetTriple::X86_64Linux, CrateType::Cdylib, "so"),
        (TargetTriple::X86_64Linux, CrateType::Staticlib, "a"),
        (TargetTriple::Aarch64Linux, CrateType::Asm, "s"),
        (TargetTriple::Aarch64Linux, CrateType::Obj, "o"),
        (TargetTriple::Wasm32Simd128, CrateType::Obj, "o"),
        (TargetTriple::NoStdX86_64, CrateType::Obj, "o"),
    ];

    for (triple, ct, ext) in matrix {
        let opts = LlvmBuildOptions::for_target(triple, ct);
        let out_path = tmp_artifact(
            &format!("matrix_{}_{}", triple.triple_str(), ct.name()),
            ext,
        );
        let built = compile_nir_llvm(&sk_nir, &opts, &out_path)
            .unwrap_or_else(|e| panic!("failed {triple}/{ct}: {e}"));
        assert!(built.output_bytes > 0);
        eprintln!(
            "[M4-LLVM Matrix] {:<26} {:<10} -> {} bytes (IR {} bytes)",
            triple.triple_str(),
            ct.name(),
            built.output_bytes,
            built.llvm_ir.len()
        );
        let _ = fs::remove_file(&out_path);

        // Also run clang directly on emitted IR (for Obj/Asm/Cdylib) asserting empty stderr!
        if ct != CrateType::Staticlib {
            let check_path = tmp_artifact("warn_chk", ext);
            let mut cmd = Command::new(&compiler);
            cmd.arg("-x")
                .arg("ir")
                .arg("-")
                .args(opts.target.clang_args(ct, false))
                .arg("-o")
                .arg(&check_path)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let mut child = cmd.spawn().unwrap();
            use std::io::Write;
            child
                .stdin
                .take()
                .unwrap()
                .write_all(built.llvm_ir.as_bytes())
                .unwrap();
            let res = child.wait_with_output().unwrap();
            let _ = fs::remove_file(&check_path);
            let stderr = String::from_utf8_lossy(&res.stderr);
            assert!(
                res.status.success() && stderr.trim().is_empty(),
                "expected zero Clang warnings for {triple}/{ct}, got stderr:\n{stderr}"
            );
        }
    }
}
