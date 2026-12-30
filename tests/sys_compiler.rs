use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;

use noesis::sys::{compile_shared_lib, parse_sys_noe, verify_sys_module};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

#[test]
fn prover_rejects_unproven_out_of_bounds_memory_access() {
    let bad_src = "\
!N2
fn bad_load %0:ro<f32> %1:usize -> f32
  %2:f32 = ld %0 %1
  ret %2
end
";
    let m = parse_sys_noe(bad_src).expect("syntax is valid");
    let err = verify_sys_module(&m).expect_err("must reject unproven bounds at compile time");
    assert!(
        err.to_string().contains("UNPROVEN BOUNDS"),
        "unexpected error: {err}"
    );
}

#[test]
fn prover_rejects_non_monotonic_while_upper_bound_violation() {
    // `%2` starts at `len(%0)`, but increases inside `while_lt` (`%2 = %2 + 1`),
    // breaking the non-increasing inductive invariant! Prover MUST reject `ld %0 %5`.
    let bad_loop = "\
!N2
fn bad_bsearch %0:ro<u64> -> u64
  %1:usize = len %0
  var %2:usize = 0
  var %3:usize = %1
  while_lt %2 %3
    %4:usize = sub %3 %2
    %5:usize = shr %4 1
    %6:usize = add %2 %5
    %7:u64 = ld %0 %6
    %8:usize = add %3 1
    set %3 = %8
    set %2 = %3
  end
  ret 0
end
";
    let m = parse_sys_noe(bad_loop).expect("syntax is valid");
    let err = verify_sys_module(&m).expect_err("must reject broken loop invariant");
    assert!(
        err.to_string().contains("UNPROVEN BOUNDS"),
        "unexpected error: {err}"
    );
}

#[test]
fn prover_rejects_linear_mutable_slice_aliasing() {
    let alias_src = "\
!N2
fn callee %0:mut<f32> %1:ro<f32> -> f32
  %2:usize = len %1
  guard <= 1 %2
  %3:f32 = ld %1 0
  ret %3
end

fn caller %0:mut<f32> -> f32
  %1:f32 = call callee %0 %0
  ret %1
end
";
    let m = parse_sys_noe(alias_src).expect("syntax is valid");
    let err = verify_sys_module(&m).expect_err("must reject mut+ro slice aliasing");
    assert!(
        err.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {err}"
    );
}

#[test]
fn native_aot_systems_kernels_compile_and_match_rust_reference() {
    let src = fs::read_to_string("examples/sys/systems_kernels.noe")
        .expect("systems_kernels.noe must exist");
    let module = parse_sys_noe(&src).expect("systems_kernels.noe must parse");
    let cert = verify_sys_module(&module).expect("all systems kernels must pass formal proof");

    // 3 (soa_tick_filter) + 1 (json_delim_scan) + 3 (q8_batch_rerank)
    // + 2 (lower_bound_one) + 8 (lower_bound_quad) + 5 (branchless_lower_bound_batch) = 22!
    assert_eq!(cert.total_eliminated_bounds_checks(), 22);

    let so_path = PathBuf::from("/tmp/libnoesis_sys_test.so");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("native AOT compile must succeed");
    assert!(artifacts.rust_ffi.contains("pub fn soa_tick_filter"));
    assert!(artifacts
        .rust_ffi
        .contains("pub fn branchless_lower_bound_batch"));
    assert!(artifacts.c_header.contains("noesis_q8_batch_rerank"));

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen must succeed on compiled .so");

        // 1. Test `noesis_soa_tick_filter`
        let sym1 = CString::new("noesis_soa_tick_filter").unwrap();
        let fn_tick: unsafe extern "C" fn(
            *const f32,
            usize,
            *const f32,
            usize,
            *const u32,
            usize,
            f32,
        ) -> f32 = std::mem::transmute(dlsym(handle, sym1.as_ptr()));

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

        // 2. Test `noesis_json_delim_scan` (across >64KB buffer with non-multiple-of-64 tail!)
        let sym2 = CString::new("noesis_json_delim_scan").unwrap();
        let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym2.as_ptr()));
        let chunk = br#"{"id":1,"tags":{"a":2,"b":3}}"#; // 10 delimiters per chunk
        let mut big = Vec::new();
        for _ in 0..2503 {
            big.extend_from_slice(chunk);
        }
        let count = fn_scan(big.as_ptr(), big.len());
        assert_eq!(count, 25030);

        // 3. Test `noesis_q8_batch_rerank` (2D affine bounds proof!)
        let sym3 = CString::new("noesis_q8_batch_rerank").unwrap();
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
        ) = std::mem::transmute(dlsym(handle, sym3.as_ptr()));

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

        // 4. Test `noesis_branchless_lower_bound_batch` against Rust `partition_point`
        let sym4 = CString::new("noesis_branchless_lower_bound_batch").unwrap();
        let fn_bsearch: unsafe extern "C" fn(*const u64, usize, *const u64, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym4.as_ptr()));
        let sorted_keys = [10_u64, 20, 20, 35, 50, 80, 130];
        let queries = [0_u64, 10, 20, 21, 50, 130, 999];
        let expected_sum: u64 = queries
            .iter()
            .map(|&q| sorted_keys.partition_point(|&x| x < q) as u64)
            .sum();
        let actual_sum = fn_bsearch(
            sorted_keys.as_ptr(),
            sorted_keys.len(),
            queries.as_ptr(),
            queries.len(),
        );
        assert_eq!(actual_sum, expected_sum);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}
