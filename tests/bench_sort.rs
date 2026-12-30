use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;

use noesis::sys::{compile_shared_lib, parse_sys_noe, render_sys_lens_report, verify_sys_module};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

type SortU64Fn = unsafe extern "C" fn(*mut u64, usize, *mut u8, usize);

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn gen_random(len: usize, seed: u64) -> Vec<u64> {
    let mut state = seed;
    (0..len).map(|_| xorshift64(&mut state)).collect()
}

fn verify_sort_parity(sort_fn: SortU64Fn, label: &str, input: &[u64]) {
    let mut actual = input.to_vec();
    let mut expected = input.to_vec();
    expected.sort_unstable();

    // Pass an intentionally unaligned 4 KiB arena slice to exercise 64-byte alignment padding too.
    let mut backing = vec![0xCCu8; 4096];
    let arena = &mut backing[1..];

    unsafe {
        sort_fn(
            actual.as_mut_ptr(),
            actual.len(),
            arena.as_mut_ptr(),
            arena.len(),
        );
    }

    assert_eq!(
        actual,
        expected,
        "quicksort parity mismatch on pattern `{label}` (len={})",
        input.len()
    );
}

#[test]
fn quicksort_noe_verifies_zero_bounds_checks_and_matches_rust_sort_unstable() {
    let src = fs::read_to_string("examples/sys/quicksort.noe")
        .expect("failed to read examples/sys/quicksort.noe");
    let module = parse_sys_noe(&src).expect("examples/sys/quicksort.noe must parse");
    let cert =
        verify_sys_module(&module).expect("examples/sys/quicksort.noe must pass 0-BC prover");

    assert!(
        cert.total_eliminated_bounds_checks() >= 50,
        "expected comprehensive proven 0-BC memory ops, got {}",
        cert.total_eliminated_bounds_checks()
    );
    let sort_fn_cert = cert
        .functions
        .iter()
        .find(|f| f.name == "sort_u64")
        .expect("missing `sort_u64` function");
    assert_eq!(sort_fn_cert.arena_allocs, 3);

    let report = render_sys_lens_report(&module).expect("lens report must render");
    assert!(report.contains("sort_u64"));

    let so_path = PathBuf::from(format!(
        "/tmp/libnoesis_bench_sort_test_{}.so",
        std::process::id()
    ));
    let artifacts = compile_shared_lib(&module, "noesis", &so_path)
        .expect("examples/sys/quicksort.noe must compile to native .so");
    assert!(
        artifacts
            .rust_ffi
            .contains("pub fn sort_u64(r0: &mut [u64], r1: &mut [u8])"),
        "unexpected rust_ffi:\n{}",
        artifacts.rust_ffi
    );

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_sort_u64").unwrap();
        let raw_sym = dlsym(handle, sym.as_ptr());
        assert!(!raw_sym.is_null(), "dlsym(noesis_sort_u64) failed");
        let sort_fn: SortU64Fn = std::mem::transmute(raw_sym);

        // 1. Edge-case & block-boundary lengths (random, sorted, reverse, equal)
        for &len in &[
            0usize, 1, 2, 3, 7, 16, 24, 25, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000,
        ] {
            let rand_v = gen_random(len, 0x9E37_79B9_7F4A_7C15 ^ (len as u64 + 1));
            verify_sort_parity(sort_fn, &format!("random_{len}"), &rand_v);

            let sorted_v: Vec<u64> = (0..len as u64).collect();
            verify_sort_parity(sort_fn, &format!("sorted_{len}"), &sorted_v);

            let rev_v: Vec<u64> = (0..len as u64).rev().collect();
            verify_sort_parity(sort_fn, &format!("reverse_{len}"), &rev_v);

            let eq_v = vec![42u64; len];
            verify_sort_parity(sort_fn, &format!("equal_{len}"), &eq_v);
        }

        // 2. Large-scale 100,000-element adversarial & realistic patterns
        let n = 100_000usize;

        let random_100k = gen_random(n, 0xD1B5_4A32_D192_ED03);
        verify_sort_parity(sort_fn, "random_100k", &random_100k);

        let sorted_100k: Vec<u64> = (0..n as u64).collect();
        verify_sort_parity(sort_fn, "already_sorted_100k", &sorted_100k);

        let reverse_100k: Vec<u64> = (0..n as u64).rev().collect();
        verify_sort_parity(sort_fn, "reverse_sorted_100k", &reverse_100k);

        let all_equal_100k = vec![0xCAFE_BABE_DEAD_BEEFu64; n];
        verify_sort_parity(sort_fn, "all_equal_100k", &all_equal_100k);

        let all_zero_100k = vec![0u64; n];
        verify_sort_parity(sort_fn, "all_zero_100k", &all_zero_100k);

        let all_max_100k = vec![u64::MAX; n];
        verify_sort_parity(sort_fn, "all_max_100k", &all_max_100k);

        let mut st = 0x1234_5678_9ABC_DEF1u64;
        let few_mod8: Vec<u64> = (0..n).map(|_| xorshift64(&mut st) % 8).collect();
        verify_sort_parity(sort_fn, "few_unique_mod8_100k", &few_mod8);

        let few_mod2: Vec<u64> = (0..n).map(|_| xorshift64(&mut st) & 1).collect();
        verify_sort_parity(sort_fn, "binary_keys_100k", &few_mod2);

        let half = n / 2;
        let organ_pipe: Vec<u64> = (0..n)
            .map(|i| {
                if i < half {
                    i as u64
                } else {
                    (n - 1 - i) as u64
                }
            })
            .collect();
        verify_sort_parity(sort_fn, "organ_pipe_100k", &organ_pipe);

        let sawtooth: Vec<u64> = (0..n).map(|i| (i % 1024) as u64).collect();
        verify_sort_parity(sort_fn, "sawtooth_100k", &sawtooth);

        let mut nearly_sorted: Vec<u64> = (0..n as u64).collect();
        for _ in 0..200 {
            let a = (xorshift64(&mut st) as usize) % n;
            let b = (xorshift64(&mut st) as usize) % n;
            nearly_sorted.swap(a, b);
        }
        verify_sort_parity(sort_fn, "nearly_sorted_100k", &nearly_sorted);

        // 3. Extreme boundary values (0 and u64::MAX mixed)
        let extreme: Vec<u64> = (0..4096)
            .map(|i| match i % 5 {
                0 => 0,
                1 => u64::MAX,
                2 => 1,
                3 => u64::MAX - 1,
                _ => u64::MAX / 2,
            })
            .collect();
        verify_sort_parity(sort_fn, "extreme_u64_bounds", &extreme);

        // 4. Tiny/OOM arena returns cleanly without crashing
        let mut oom_data = [9u64, 1, 8, 2, 7, 3, 6, 4, 5].repeat(10);
        let mut tiny_arena = [0u8; 32];
        sort_fn(
            oom_data.as_mut_ptr(),
            oom_data.len(),
            tiny_arena.as_mut_ptr(),
            tiny_arena.len(),
        );

        dlclose(handle);
    }

    let _ = fs::remove_file(&so_path);
}
