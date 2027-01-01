use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;

use noesis::sys::{
    compile_shared_lib, parse_sys_noe, render_sys_lens_report, verify_sys_module, Function,
    Operand, Param, ReduceKind, Rhs, ScalarType, Stmt, SysModule, SysType,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

fn tmp_so_path(tag: &str) -> PathBuf {
    PathBuf::from(format!(
        "/tmp/libnoesis_mem_prover_{tag}_{}.so",
        std::process::id()
    ))
}

#[test]
fn native_arena_alloc_scratch_fill_sum_subarena_and_oom() {
    let src = "\
!N2
fn sub_scratch %0:arena %1:usize -> u64
  arena_alloc %2:mut<u64> %0 %1
  for_range %3 0 %1
    %4:u64 = cast u64 %3
    %5:u64 = mul %4 3
    st %2 %3 %5
  end
  %6:u64 = reduce_add 0 %1 %7
    %8:u64 = ld %2 %7
    yield %8
  ret %6
end

fn arena_fill_and_sum %0:arena %1:usize -> u64
  arena_alloc %2:mut<u64> %0 %1
  for_range %3 0 %1
    %4:u64 = cast u64 %3
    %5:u64 = add %4 1
    st %2 %3 %5
  end
  %6:u64 = call sub_scratch %0 %1
  %7:u64 = reduce_add 0 %1 %8
    %9:u64 = ld %2 %8
    yield %9
  %10:u64 = add %7 %6
  ret %10
end
";

    let module = parse_sys_noe(src).expect("arena module must parse");
    let cert = verify_sys_module(&module).expect("arena module must pass prover");
    assert_eq!(cert.total_eliminated_bounds_checks(), 4);
    assert_eq!(cert.functions[0].arena_allocs, 1);
    assert_eq!(cert.functions[1].arena_allocs, 1);

    let report = render_sys_lens_report(&module).expect("lens report must render");
    assert!(report.contains("arenas=1"));

    let so_path = tmp_so_path("arena");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("arena .so must compile");
    assert!(
        artifacts
            .rust_ffi
            .contains("pub fn arena_fill_and_sum(r0: &mut [u8], r1: usize) -> u64"),
        "unexpected rust_ffi:\n{}",
        artifacts.rust_ffi
    );
    assert!(
        artifacts.c_header.contains(
            "uint64_t noesis_arena_fill_and_sum(uint8_t * r0_ptr, size_t r0_len, size_t r1)"
        ),
        "unexpected c_header:\n{}",
        artifacts.c_header
    );

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_arena_fill_and_sum").unwrap();
        let func: unsafe extern "C" fn(*mut u8, usize, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));

        // Intentionally pass an unaligned slice (`&mut buf[1..]`) to verify 64-byte pointer alignment!
        let mut backing = vec![0xAAu8; 4096];
        let unaligned = &mut backing[1..];
        let n = 16usize;
        // First buffer: sum_{i=0..16} (i + 1) = 136
        // Sub-arena buffer: sum_{i=0..16} (3 * i) = 3 * 120 = 360
        let got = func(unaligned.as_mut_ptr(), unaligned.len(), n);
        assert_eq!(got, 136 + 360);

        // Zero-length allocation succeeds cleanly and sums to 0
        let zero = func(unaligned.as_mut_ptr(), unaligned.len(), 0);
        assert_eq!(zero, 0);

        // OOM returns safe default 0 without crashing
        let mut tiny = [0u8; 32];
        let oom = func(tiny.as_mut_ptr(), tiny.len(), 16);
        assert_eq!(oom, 0);

        // Multiplication overflow returns safe default 0 without crashing
        let ovf = func(unaligned.as_mut_ptr(), unaligned.len(), usize::MAX / 2);
        assert_eq!(ovf, 0);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_split_mut_disjoint_in_place_mutation() {
    let src = "\
!N2
fn split_transform %0:mut<u64> %1:usize -> u64
  split_mut %0 %1 -> %2 %3
  %4:usize = len %2
  %5:usize = len %3
  for_range %6 0 %4
    %7:u64 = ld %2 %6
    %8:u64 = add %7 10
    st %2 %6 %8
  end
  for_range %9 0 %5
    %10:u64 = ld %3 %9
    %11:u64 = mul %10 3
    st %3 %9 %11
  end
  %12:u64 = reduce_add 0 %4 %13
    %14:u64 = ld %2 %13
    yield %14
  %15:u64 = reduce_add 0 %5 %16
    %17:u64 = ld %3 %16
    yield %17
  %18:u64 = add %12 %15
  ret %18
end

fn scoped_split_then_read %0:mut<u64> -> u64
  %1:usize = len %0
  guard <= 2 %1
  for_range %2 1 %1
    split_mut %0 %2 -> %3 %4
    %5:u64 = ld %4 0
    %6:u64 = add %5 1
    st %4 0 %6
  end
  %7:u64 = ld %0 1
  ret %7
end
";

    let module = parse_sys_noe(src).expect("split_mut module must parse");
    let cert = verify_sys_module(&module).expect("split_mut module must pass prover");
    assert_eq!(cert.functions[0].slice_splits, 1);
    assert_eq!(cert.functions[1].slice_splits, 1);
    assert_eq!(cert.total_eliminated_bounds_checks(), 9);

    let report = render_sys_lens_report(&module).expect("lens report must render");
    assert!(report.contains("splits=1"));

    let so_path = tmp_so_path("split_mut");
    compile_shared_lib(&module, "noesis", &so_path).expect("split_mut .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym1 = CString::new("noesis_split_transform").unwrap();
        let fn_split: unsafe extern "C" fn(*mut u64, usize, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym1.as_ptr()));

        let mut data = [1_u64, 2, 3, 4, 5, 6];
        let sum = fn_split(data.as_mut_ptr(), data.len(), 2);
        assert_eq!(data, [11, 12, 9, 12, 15, 18]);
        assert_eq!(sum, data.iter().sum::<u64>());

        // Clamping when `mid > len`: all elements go to left half
        let mut clamp_data = [5_u64, 6, 7];
        let sum_clamp = fn_split(clamp_data.as_mut_ptr(), clamp_data.len(), 999);
        assert_eq!(clamp_data, [15, 16, 17]);
        assert_eq!(sum_clamp, 48);

        // `mid == 0`: all elements go to right half
        let mut zero_mid = [2_u64, 4];
        let sum_zero = fn_split(zero_mid.as_mut_ptr(), zero_mid.len(), 0);
        assert_eq!(zero_mid, [6, 12]);
        assert_eq!(sum_zero, 18);

        // Scoped `split_mut` inside loop restores `%0` after loop exit
        let sym2 = CString::new("noesis_scoped_split_then_read").unwrap();
        let fn_scoped: unsafe extern "C" fn(*mut u64, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym2.as_ptr()));
        let mut arr = [10_u64, 20, 30, 40];
        let v1 = fn_scoped(arr.as_mut_ptr(), arr.len());
        assert_eq!(arr, [10, 21, 31, 41]);
        assert_eq!(v1, 21);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_guard_pow2_bitmask_hash_probe_with_break_and_continue() {
    // Open-addressing hash table lookup:
    // 0 = empty slot (stop early with `break_loop`),
    // 0xFFFF_FFFF_FFFF_FFFF = tombstone (skip with `continue_loop`).
    // Tests BOTH `var %slot` inductive strict-bound loop AND `for_range` offset probing!
    let src = "\
!N2
fn hash_probe_var %0:ro<u64> %1:u64 %2:usize -> usize
  %3:usize = len %0
  guard_pow2 %3
  %4:usize = sub %3 1
  %5:usize = and %2 %4
  var %6:usize = %5
  var %7:usize = %3
  for_range %8 0 %3
    %9:u64 = ld %0 %6
    %10:bool = eq %9 0xFFFFFFFFFFFFFFFF
    if_cond %10
      %11:usize = add %6 1
      %12:usize = and %11 %4
      set %6 = %12
      continue_loop
    end
    %13:bool = eq %9 %1
    if_cond %13
      set %7 = %6
      break_loop
    end
    %14:bool = eq %9 0
    if_cond %14
      break_loop
    end
    %15:usize = add %6 1
    %16:usize = and %15 %4
    set %6 = %16
  end
  ret %7
end

fn hash_probe_step %0:ro<u64> %1:u64 %2:usize -> usize
  %3:usize = len %0
  guard_pow2 %3
  %4:usize = sub %3 1
  var %5:usize = %3
  for_range %6 0 %3
    %7:usize = add %2 %6
    %8:usize = and %4 %7
    %9:u64 = ld %0 %8
    %10:bool = eq %9 0xFFFFFFFFFFFFFFFF
    if_cond %10
      continue_loop
    end
    %11:bool = eq %9 %1
    if_cond %11
      set %5 = %8
      break_loop
    end
    %12:bool = eq %9 0
    if_cond %12
      break_loop
    end
  end
  ret %5
end
";

    let module = parse_sys_noe(src).expect("hash probe module must parse");
    let cert = verify_sys_module(&module).expect("hash probe module must pass prover");
    assert_eq!(cert.total_eliminated_bounds_checks(), 2);

    let so_path = tmp_so_path("pow2_probe");
    compile_shared_lib(&module, "noesis", &so_path).expect("hash probe .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym1 = CString::new("noesis_hash_probe_var").unwrap();
        let fn_var: unsafe extern "C" fn(*const u64, usize, u64, usize) -> usize =
            std::mem::transmute(dlsym(handle, sym1.as_ptr()));
        let sym2 = CString::new("noesis_hash_probe_step").unwrap();
        let fn_step: unsafe extern "C" fn(*const u64, usize, u64, usize) -> usize =
            std::mem::transmute(dlsym(handle, sym2.as_ptr()));

        let tomb = u64::MAX;
        let mut table = [0_u64; 16];
        table[14] = 100;
        table[15] = tomb;
        table[0] = tomb;
        table[1] = 200; // wraps from 14 -> 15 (tomb) -> 0 (tomb) -> 1 (hit!)
        table[2] = 0; // empty stops probe

        for probe in [fn_var, fn_step] {
            // Direct hit
            assert_eq!(probe(table.as_ptr(), table.len(), 100, 14), 14);
            // Wrap-around past two tombstones
            assert_eq!(probe(table.as_ptr(), table.len(), 200, 14 + 32), 1);
            // Miss stops at empty slot and returns sentinel `cap`
            assert_eq!(probe(table.as_ptr(), table.len(), 999, 14), 16);
            // Non-pow2 table triggers `guard_pow2` and returns safe default 0
            let bad_table = [1_u64; 12];
            assert_eq!(probe(bad_table.as_ptr(), bad_table.len(), 1, 0), 0);
            // Empty table triggers `guard_pow2` (`x >= 1`) and returns safe default 0
            assert_eq!(probe(std::ptr::null(), 0, 1, 0), 0);
        }

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_backward_stepping_insertion_sort_zero_bounds_checks() {
    let src = "\
!N2
fn insertion_sort %0:mut<u64> -> void
  %1:usize = len %0
  for_range %2 1 %1
    %3:u64 = ld %0 %2
    var %4:usize = %2
    while_lt 0 %4
      %5:usize = sub %4 1
      %6:u64 = ld %0 %5
      %7:bool = le %6 %3
      if_cond %7
        break_loop
      end
      st %0 %4 %6
      set %4 = %5
    end
    st %0 %4 %3
  end
  ret
end
";

    let module = parse_sys_noe(src).expect("insertion_sort must parse");
    let cert = verify_sys_module(&module).expect("insertion_sort must pass prover with 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 4);

    let so_path = tmp_so_path("insertion_sort");
    compile_shared_lib(&module, "noesis", &so_path).expect("insertion_sort .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_insertion_sort").unwrap();
        let sort_fn: unsafe extern "C" fn(*mut u64, usize) =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));

        let mut empty: Vec<u64> = vec![];
        sort_fn(empty.as_mut_ptr(), empty.len());
        assert_eq!(empty, Vec::<u64>::new());

        let mut single = vec![42_u64];
        sort_fn(single.as_mut_ptr(), single.len());
        assert_eq!(single, vec![42]);

        let mut rev: Vec<u64> = (0..64).rev().collect();
        let mut expected = rev.clone();
        expected.sort();
        sort_fn(rev.as_mut_ptr(), rev.len());
        assert_eq!(rev, expected);

        // Pseudo-random with duplicates
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut rng_data = Vec::with_capacity(256);
        for _ in 0..256 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            rng_data.push(state % 37);
        }
        let mut expected_rng = rng_data.clone();
        expected_rng.sort();
        sort_fn(rng_data.as_mut_ptr(), rng_data.len());
        assert_eq!(rng_data, expected_rng);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_lookahead_offset_guard_and_sub_limit_scanner() {
    // Counts occurrences of 4-byte ASCII token "true" (116, 114, 117, 101)
    // using BOTH `if_cond (%end <= %n)` lookahead in `while_lt` AND `for_range 0 (%n - 3)`!
    let src = "\
!N2
fn count_true_lookahead %0:ro<u8> -> u64
  %1:usize = len %0
  var %2:usize = 0
  var %3:u64 = 0
  while_lt %2 %1
    %4:usize = add %2 4
    %5:bool = le %4 %1
    if_cond %5
      %6:u8 = ld %0 %2
      %7:usize = add %2 1
      %8:u8 = ld %0 %7
      %9:usize = add %2 2
      %10:u8 = ld %0 %9
      %11:usize = add %2 3
      %12:u8 = ld %0 %11
      %13:bool = eq %6 116
      %14:bool = eq %8 114
      %15:bool = eq %10 117
      %16:bool = eq %12 101
      %17:bool = and %13 %14
      %18:bool = and %15 %16
      %19:bool = and %17 %18
      if_cond %19
        %20:u64 = add %3 1
        set %3 = %20
        set %2 = %4
        continue_loop
      end
    end
    %21:usize = add %2 1
    set %2 = %21
  end
  ret %3
end

fn count_true_sub_limit %0:ro<u8> -> u64
  %1:usize = len %0
  guard <= 4 %1
  %2:usize = sub %1 3
  var %3:u64 = 0
  for_range %4 0 %2
    %5:u8 = ld %0 %4
    %6:usize = add %4 1
    %7:u8 = ld %0 %6
    %8:usize = add %4 2
    %9:u8 = ld %0 %8
    %10:usize = add %4 3
    %11:u8 = ld %0 %10
    %12:bool = eq %5 116
    %13:bool = eq %7 114
    %14:bool = eq %9 117
    %15:bool = eq %11 101
    %16:bool = and %12 %13
    %17:bool = and %14 %15
    %18:bool = and %16 %17
    %19:u64 = sel %18 1 0
    %20:u64 = add %3 %19
    set %3 = %20
  end
  ret %3
end
";

    let module = parse_sys_noe(src).expect("lookahead scanner must parse");
    let cert = verify_sys_module(&module).expect("lookahead scanner must pass prover");
    assert_eq!(cert.total_eliminated_bounds_checks(), 8);

    let so_path = tmp_so_path("lookahead");
    compile_shared_lib(&module, "noesis", &so_path).expect("lookahead .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym1 = CString::new("noesis_count_true_lookahead").unwrap();
        let fn_la: unsafe extern "C" fn(*const u8, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym1.as_ptr()));
        let sym2 = CString::new("noesis_count_true_sub_limit").unwrap();
        let fn_sub: unsafe extern "C" fn(*const u8, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym2.as_ptr()));

        let json = br#"{"a":true,"b":false,"c":[true,true,123,true]}"#;
        assert_eq!(fn_la(json.as_ptr(), json.len()), 4);
        assert_eq!(fn_sub(json.as_ptr(), json.len()), 4);

        let short = b"tru";
        assert_eq!(fn_la(short.as_ptr(), short.len()), 0);
        assert_eq!(fn_sub(short.as_ptr(), short.len()), 0);

        let exact = b"true";
        assert_eq!(fn_la(exact.as_ptr(), exact.len()), 1);
        assert_eq!(fn_sub(exact.as_ptr(), exact.len()), 1);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_quicksort_lomuto_and_hoare_partition_zero_bounds_checks() {
    let src = "\
!N2
fn lomuto_partition %0:mut<u64> %1:usize %2:usize -> usize
  %3:usize = len %0
  guard <= %2 %3
  %4:bool = lt %1 %2
  if_cond %4
    %5:usize = sub %2 1
    %6:u64 = ld %0 %5
    var %7:usize = %1
    for_range %8 %1 %5
      %9:u64 = ld %0 %8
      %10:bool = le %9 %6
      if_cond %10
        %11:u64 = ld %0 %7
        st %0 %7 %9
        st %0 %8 %11
        %12:usize = add %7 1
        set %7 = %12
      end
    end
    %13:u64 = ld %0 %7
    st %0 %7 %6
    st %0 %5 %13
    ret %7
  end
  ret %1
end

fn hoare_partition %0:mut<u64> %1:usize %2:usize -> usize
  %3:usize = len %0
  guard <= %2 %3
  %4:bool = lt %1 %2
  if_cond %4
    %5:u64 = ld %0 %1
    var %6:usize = %1
    var %7:usize = %2
    while_lt %6 %7
      while_lt %6 %7
        %8:u64 = ld %0 %6
        %9:bool = lt %8 %5
        if_cond %9
          %10:usize = add %6 1
          set %6 = %10
        else_br
          break_loop
        end
      end
      while_lt %6 %7
        %11:usize = sub %7 1
        %12:u64 = ld %0 %11
        %13:bool = gt %12 %5
        if_cond %13
          set %7 = %11
        else_br
          break_loop
        end
      end
      %14:bool = lt %6 %7
      if_cond %14
        %15:usize = sub %7 1
        %16:u64 = ld %0 %6
        %17:u64 = ld %0 %15
        st %0 %6 %17
        st %0 %15 %16
        %18:usize = add %6 1
        set %6 = %18
        set %7 = %15
      end
    end
    ret %6
  end
  ret %1
end
";

    let module = parse_sys_noe(src).expect("partition module must parse");
    let cert = verify_sys_module(&module).expect("both partitions must pass prover 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 15);

    let so_path = tmp_so_path("partition");
    compile_shared_lib(&module, "noesis", &so_path).expect("partition .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym1 = CString::new("noesis_lomuto_partition").unwrap();
        let fn_lomuto: unsafe extern "C" fn(*mut u64, usize, usize, usize) -> usize =
            std::mem::transmute(dlsym(handle, sym1.as_ptr()));
        let sym2 = CString::new("noesis_hoare_partition").unwrap();
        let fn_hoare: unsafe extern "C" fn(*mut u64, usize, usize, usize) -> usize =
            std::mem::transmute(dlsym(handle, sym2.as_ptr()));

        let orig = [9_u64, 3, 7, 1, 8, 2, 6, 4, 5];
        let mut a = orig;
        let p = fn_lomuto(a.as_mut_ptr(), a.len(), 0, a.len());
        assert_eq!(a[p], 5);
        assert!(a[..p].iter().all(|&x| x <= 5));
        assert!(a[p + 1..].iter().all(|&x| x > 5));
        let mut sorted_a = a;
        sorted_a.sort();
        let mut sorted_orig = orig;
        sorted_orig.sort();
        assert_eq!(sorted_a, sorted_orig);

        let mut b = [5_u64, 9, 3, 7, 1, 8, 2, 6, 4];
        let pivot = b[0];
        let split = fn_hoare(b.as_mut_ptr(), b.len(), 0, b.len());
        assert!(b[..split].iter().all(|&x| x <= pivot));
        assert!(b[split..].iter().all(|&x| x >= pivot));
        let mut sorted_b = b;
        sorted_b.sort();
        assert_eq!(sorted_b, sorted_orig);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn prover_rejects_use_after_split_mut_consumption() {
    // 1. Store to `%0` after `split_mut %0`
    let bad_st = "\
!N2
fn bad_split_st %0:mut<u64> -> void
  %1:usize = len %0
  guard <= 2 %1
  split_mut %0 1 -> %2 %3
  st %0 0 99
  ret
end
";
    let m1 = parse_sys_noe(bad_st).expect("syntax is valid");
    let e1 = verify_sys_module(&m1).expect_err("must reject st after split_mut");
    assert!(
        e1.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e1}"
    );

    // 2. Load from `%0` after `split_mut %0`
    let bad_ld = "\
!N2
fn bad_split_ld %0:mut<u64> -> u64
  %1:usize = len %0
  guard <= 2 %1
  split_mut %0 1 -> %2 %3
  %4:u64 = ld %0 0
  ret %4
end
";
    let m2 = parse_sys_noe(bad_ld).expect("syntax is valid");
    let e2 = verify_sys_module(&m2).expect_err("must reject ld after split_mut");
    assert!(
        e2.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e2}"
    );

    // 3. Double `split_mut` on `%0`
    let bad_double = "\
!N2
fn bad_double_split %0:mut<u64> -> void
  split_mut %0 1 -> %1 %2
  split_mut %0 2 -> %3 %4
  ret
end
";
    let m3 = parse_sys_noe(bad_double).expect("syntax is valid");
    let e3 = verify_sys_module(&m3).expect_err("must reject second split_mut");
    assert!(
        e3.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e3}"
    );

    // 4. Passing consumed `%0` to `call`
    let bad_call = "\
!N2
fn helper %0:ro<u64> -> u64
  ret 0
end
fn bad_split_call %0:mut<u64> -> u64
  split_mut %0 1 -> %1 %2
  %3:u64 = call helper %0
  ret %3
end
";
    let m4 = parse_sys_noe(bad_call).expect("syntax is valid");
    let e4 = verify_sys_module(&m4).expect_err("must reject call on consumed slice");
    assert!(
        e4.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e4}"
    );

    // 5. Using block-scoped split child outside `if_cond`
    let bad_escape = "\
!N2
fn bad_split_escape %0:mut<u64> %1:bool -> void
  if_cond %1
    split_mut %0 1 -> %2 %3
  end
  %4:usize = len %2
  guard <= 1 %4
  st %2 0 7
  ret
end
";
    let m5 = parse_sys_noe(bad_escape).expect("syntax is valid");
    assert!(
        verify_sys_module(&m5).is_err(),
        "must reject escaped split_mut child slice outside scope"
    );
}

#[test]
fn prover_rejects_bitmask_probe_without_guard_pow2() {
    // Without ANY guard
    let bad_no_guard = "\
!N2
fn bad_mask_no_guard %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end
";
    let m1 = parse_sys_noe(bad_no_guard).expect("syntax is valid");
    let e1 = verify_sys_module(&m1).expect_err("must reject bitmask without guard_pow2");
    assert!(
        e1.to_string().contains("UNPROVEN BOUNDS"),
        "unexpected error: {e1}"
    );

    // Even with `guard <= 1 %cap`, bitmask theorem requires `guard_pow2 %cap`!
    let bad_only_ge1 = "\
!N2
fn bad_mask_not_pow2 %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  guard <= 1 %2
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end
";
    let m2 = parse_sys_noe(bad_only_ge1).expect("syntax is valid");
    let e2 = verify_sys_module(&m2).expect_err("must reject bitmask without guard_pow2");
    assert!(
        e2.to_string().contains("UNPROVEN BOUNDS"),
        "unexpected error: {e2}"
    );
}

#[test]
fn prover_rejects_break_and_continue_outside_loops_and_in_reduce() {
    let bad_break = "\
!N2
fn bad_break %0:usize -> usize
  break_loop
  ret %0
end
";
    let m1 = parse_sys_noe(bad_break).expect("syntax is valid");
    let e1 = verify_sys_module(&m1).expect_err("must reject break_loop outside loop");
    assert!(
        e1.to_string().contains("break_loop"),
        "unexpected error: {e1}"
    );

    let bad_continue = "\
!N2
fn bad_continue %0:bool -> void
  if_cond %0
    continue_loop
  end
  ret
end
";
    let m2 = parse_sys_noe(bad_continue).expect("syntax is valid");
    let e2 = verify_sys_module(&m2).expect_err("must reject continue_loop outside loop");
    assert!(
        e2.to_string().contains("continue_loop"),
        "unexpected error: {e2}"
    );

    // Parser rejects `break_loop` inside `reduce_*`
    let bad_reduce = "\
!N2
fn bad_reduce %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    break_loop
    yield 1
  ret %2
end
";
    assert!(
        parse_sys_noe(bad_reduce).is_err(),
        "parser must reject break_loop inside reduce_*"
    );

    // Prover ALSO directly rejects `break_loop` inside `reduce_*` even when nested in `for_range`!
    let ast_bad_reduce = SysModule {
        schemas: vec![],
        cells: vec![],
        extern_fns: vec![],
        functions: vec![Function {
            name: "direct_reduce_break".to_string(),
            params: vec![Param {
                reg: 0,
                ty: SysType::Scalar(ScalarType::Usize),
            }],
            ret_type: SysType::Void,
            body: vec![
                Stmt::ForRange {
                    idx_reg: 1,
                    start: Operand::IntLit(0),
                    end: Operand::Reg(0),
                    parallel: false,
                    body: vec![Stmt::Let {
                        reg: 2,
                        ty: SysType::Scalar(ScalarType::U64),
                        rhs: Rhs::Reduce {
                            kind: ReduceKind::Add,
                            acc_type: ScalarType::U64,
                            init: Operand::IntLit(0),
                            count: Operand::Reg(0),
                            idx_reg: 3,
                            body: vec![Stmt::Break],
                            yield_op: Operand::IntLit(1),
                        },
                    }],
                },
                Stmt::Return(None),
            ],
        }],
    };
    let e3 = verify_sys_module(&ast_bad_reduce)
        .expect_err("prover must reject break_loop inside reduce_* even inside outer loop");
    assert!(
        e3.to_string().contains("reduce_*"),
        "unexpected error: {e3}"
    );
}

#[test]
fn prover_rejects_unsafe_backward_sub_lookahead_off_by_one_and_arena_aliasing() {
    // 1. Backward `sub %j 1` WITHOUT `0 < %j` (could underflow to usize::MAX!)
    let bad_sub = "\
!N2
fn bad_sub %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  guard <= %1 %2
  %3:usize = sub %1 1
  %4:u64 = ld %0 %3
  ret %4
end
";
    let m1 = parse_sys_noe(bad_sub).expect("syntax is valid");
    let e1 = verify_sys_module(&m1).expect_err("must reject unchecked backward subtraction");
    assert!(
        e1.to_string().contains("UNPROVEN BOUNDS"),
        "unexpected error: {e1}"
    );

    // 2. Lookahead off-by-one: `guard <= (%i + 4) %len` allows `%i + 3`, NOT `%i + 4`!
    let bad_lookahead = "\
!N2
fn bad_lookahead %0:ro<u8> %1:usize -> u8
  %2:usize = len %0
  %3:usize = add %1 4
  guard <= %3 %2
  %4:u8 = ld %0 %3
  ret %4
end
";
    let m2 = parse_sys_noe(bad_lookahead).expect("syntax is valid");
    let e2 = verify_sys_module(&m2).expect_err("must reject lookahead off-by-one");
    assert!(
        e2.to_string().contains("UNPROVEN BOUNDS"),
        "unexpected error: {e2}"
    );

    // 3. Passing the same `arena` twice to `call`
    let bad_arena_alias = "\
!N2
fn takes_two %0:arena %1:arena -> u64
  ret 0
end
fn caller %0:arena -> u64
  %1:u64 = call takes_two %0 %0
  ret %1
end
";
    let m3 = parse_sys_noe(bad_arena_alias).expect("syntax is valid");
    let e3 = verify_sys_module(&m3).expect_err("must reject aliased arena args");
    assert!(
        e3.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e3}"
    );
}

#[test]
fn native_lookahead_blocks_usize_max_wraparound() {
    let src = "\
!N2
fn lookahead_guard %0:ro<u8> %1:usize -> u8
  %2:usize = len %0
  %3:usize = add %1 4
  guard <= %3 %2
  %4:u8 = ld %0 %1
  ret %4
end

fn lookahead_if %0:ro<u8> %1:usize -> u8
  %2:usize = len %0
  %3:usize = add %1 4
  %4:bool = le %3 %2
  if_cond %4
    %5:u8 = ld %0 %1
    ret %5
  end
  ret 0
end
";
    let module = parse_sys_noe(src).expect("wraparound test must parse");
    verify_sys_module(&module).expect("wraparound test must pass prover");

    let so_path = tmp_so_path("wraparound");
    compile_shared_lib(&module, "noesis", &so_path).expect("wraparound .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym1 = CString::new("noesis_lookahead_guard").unwrap();
        let fn_guard: unsafe extern "C" fn(*const u8, usize, usize) -> u8 =
            std::mem::transmute(dlsym(handle, sym1.as_ptr()));
        let sym2 = CString::new("noesis_lookahead_if").unwrap();
        let fn_if: unsafe extern "C" fn(*const u8, usize, usize) -> u8 =
            std::mem::transmute(dlsym(handle, sym2.as_ptr()));

        let buf = b"abcdefgh";
        for f in [fn_guard, fn_if] {
            assert_eq!(f(buf.as_ptr(), buf.len(), 2), b'c');
            assert_eq!(f(buf.as_ptr(), buf.len(), 4), b'e');
            assert_eq!(f(buf.as_ptr(), buf.len(), 5), 0);
            // Adversarial wraparound indices must safely return 0, never segfault!
            assert_eq!(f(buf.as_ptr(), buf.len(), usize::MAX), 0);
            assert_eq!(f(buf.as_ptr(), buf.len(), usize::MAX - 3), 0);
        }

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_full_iterative_quicksort_with_arena_stack_zero_bounds_checks() {
    // End-to-end Wave 2 readiness check: full in-place iterative Quicksort using an
    // `arena_alloc` explicit (lo, hi) work stack + Lomuto partition, 0 `unsafe`, 0 runtime BCs!
    let src = "\
!N2
fn partition_lomuto %0:mut<u64> %1:usize %2:usize -> usize
  %3:usize = len %0
  guard <= %2 %3
  %4:bool = lt %1 %2
  if_cond %4
    %5:usize = sub %2 1
    %6:u64 = ld %0 %5
    var %7:usize = %1
    for_range %8 %1 %5
      %9:u64 = ld %0 %8
      %10:bool = le %9 %6
      if_cond %10
        %11:u64 = ld %0 %7
        st %0 %7 %9
        st %0 %8 %11
        %12:usize = add %7 1
        set %7 = %12
      end
    end
    %13:u64 = ld %0 %7
    st %0 %7 %6
    st %0 %5 %13
    ret %7
  end
  ret %1
end

fn quicksort_arena %0:mut<u64> %1:arena -> void
  %2:usize = len %0
  %3:bool = le %2 1
  if_cond %3
    ret
  end
  arena_alloc %4:mut<usize> %1 256
  arena_alloc %5:mut<usize> %1 256
  var %6:usize = 1
  st %4 0 0
  st %5 0 %2
  while_lt 0 %6
    %7:usize = sub %6 1
    set %6 = %7
    %8:usize = ld %4 %6
    %9:usize = ld %5 %6
    %10:usize = min %9 %2
    %11:bool = lt %8 %10
    if_cond %11
      %12:usize = call partition_lomuto %0 %8 %10
      %13:bool = lt %8 %12
      if_cond %13
        %14:bool = lt %6 256
        if_cond %14
          st %4 %6 %8
          st %5 %6 %12
          %15:usize = add %6 1
          set %6 = %15
        end
      end
      %16:usize = add %12 1
      %17:bool = lt %16 %10
      if_cond %17
        %18:bool = lt %6 256
        if_cond %18
          st %4 %6 %16
          st %5 %6 %10
          %19:usize = add %6 1
          set %6 = %19
        end
      end
    end
  end
  ret
end
";
    let module = parse_sys_noe(src).expect("quicksort_arena must parse");
    let cert = verify_sys_module(&module).expect("quicksort_arena must pass prover 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 16);

    let so_path = tmp_so_path("quicksort_arena");
    compile_shared_lib(&module, "noesis", &so_path).expect("quicksort_arena .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_quicksort_arena").unwrap();
        let qsort: unsafe extern "C" fn(*mut u64, usize, *mut u8, usize) =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));

        let mut arena = vec![0u8; 8192];
        let mut state = 0xD1B5_4A32_D192_ED03_u64;
        let mut data = Vec::with_capacity(512);
        for _ in 0..512 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            data.push(state % 113);
        }
        let mut expected = data.clone();
        expected.sort();

        qsort(
            data.as_mut_ptr(),
            data.len(),
            arena.as_mut_ptr(),
            arena.len(),
        );
        assert_eq!(data, expected);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}
