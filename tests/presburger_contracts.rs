use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use noesis::sys::prover::octagon::{OctTerm, OctVar, OctagonDomain};
use noesis::sys::{
    check_source_report, compile_shared_lib, emit_llm_prompt_card, emit_n2_gbnf, parse_sys_noe,
    verify_sys_module, Function, Param, ScalarType, Stmt, SysModule, SysType,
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
        "/tmp/libnoesis_presburger_{tag}_{}.so",
        std::process::id()
    ))
}

// ===========================================================================
// 1. Direct Octagon / Presburger Domain Unit & Randomized Equivalence Tests
// ===========================================================================

#[test]
fn octagon_domain_core_ops_closure_equivalence_and_integer_tightening() {
    // 1. Sum bounds, range tightening, linear assignment (both self and cross-var), join, widen
    let mut oct = OctagonDomain::new();
    let x = OctVar::Reg(0);
    let y = OctVar::Reg(1);
    let z = OctVar::Reg(2);

    oct.assert_const_range(x, -4, 10);
    oct.assert_sum_le(x, y, 7);
    oct.assert_le(z, x, 2); // z <= x + 2
    assert!(!oct.is_unsat());
    assert!(oct.prove_le(z, x, 2));
    assert!(!oct.prove_le(z, x, 1));
    assert!(oct.prove_le_const(z, 12));

    // Self-translation `x := x + 3`: range shifts to [-1, 13] and `x + y <= 10`
    oct.assign_linear(x, x, 3);
    assert!(oct.prove_ge_const(x, -1));
    assert!(oct.prove_le_const(x, 13));

    // Cross-variable assignment `y := z - 1`
    oct.assign_linear(y, z, -1);
    assert!(oct.prove_le(y, z, -1));
    assert!(oct.prove_le(z, y, 1));

    // Integer tightening: 2x <= 5 && -2x <= -5 => UNSAT over Z (even though x = 2.5 in R)
    let mut odd = OctagonDomain::new();
    odd.assert_sum_le(x, x, 5);
    odd.assert_sum_ge(x, x, 5);
    assert!(odd.is_unsat(), "2x == 5 must be UNSAT over Z");

    // 2. General affine inequality `3*i + 2*j + 1 < len`
    let mut aff = OctagonDomain::new_non_negative();
    let i = OctVar::Reg(10);
    let j = OctVar::Reg(11);
    let len = OctVar::SliceLen(0);
    aff.assert_const_range(i, 0, 3);
    aff.assert_const_range(j, 0, 4);
    aff.assert_lower_bound(len, 19); // max = 3*3 + 2*4 + 1 = 18 < 19
    assert!(aff.prove_affine_lt(&[(3, i), (2, j)], 1, OctTerm::Var(len)));
    assert!(!aff.prove_affine_lt(&[(3, i), (2, j)], 2, OctTerm::Var(len)));

    // 3. Deterministic randomized equivalence test: incremental closure vs full Floyd-Warshall close()
    let mut rng: u64 = 0x5EED_CAFE_1234_ABCD;
    let mut next_u64 = || -> u64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng
    };
    let vars = [
        OctVar::Reg(0),
        OctVar::Reg(1),
        OctVar::Reg(2),
        OctVar::Reg(3),
    ];

    for _trial in 0..150 {
        let mut inc = OctagonDomain::new();
        for _step in 0..8 {
            let v1 = vars[(next_u64() as usize) % vars.len()];
            let v2 = vars[(next_u64() as usize) % vars.len()];
            let c = ((next_u64() % 21) as i128) - 10;
            match next_u64() % 5 {
                0 => inc.assert_le(v1, v2, c),
                1 => inc.assert_sum_le(v1, v2, c),
                2 => inc.assert_sum_ge(v1, v2, c),
                3 => inc.assert_const_range(v1, c, c + ((next_u64() % 8) as i128)),
                _ => inc.assert_eq(v1, v2, c),
            }
            let mut full = inc.clone();
            full.close();
            assert_eq!(
                inc.is_unsat(),
                full.is_unsat(),
                "incremental vs full closure unsat mismatch"
            );
            if !inc.is_unsat() {
                for &a in &vars {
                    for &b in &vars {
                        for off in [-3, -1, 0, 2] {
                            assert_eq!(
                                inc.prove_le(a, b, off),
                                full.prove_le(a, b, off),
                                "incremental vs full closure entailment mismatch for {a} - {b} <= {off}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn octagon_counterexample_witness_satisfies_constraints_and_violates_goal() {
    // 1. Direct OctagonDomain witness verification
    let mut oct = OctagonDomain::new_non_negative();
    let a = OctVar::Reg(1);
    let b = OctVar::Reg(2);
    let len = OctVar::SliceLen(0);
    oct.assert_le(a, b, 0); // a <= b
    oct.assert_le(b, len, 0); // b <= len(buf)
    oct.assert_lower_bound(a, 2); // a >= 2

    // Cannot prove a < len(buf) because a == b == len == 2 is a valid counterexample!
    assert!(!oct.prove_lt(a, len));
    let w = oct
        .counterexample_lt(a, len)
        .expect("must extract concrete counterexample witness");
    let va = w.assignments[&a];
    let vb = w.assignments[&b];
    let vlen = w.assignments[&len];
    assert!(
        va >= 2 && va <= vb && vb <= vlen,
        "witness must satisfy all constraints: {w}"
    );
    assert!(va >= vlen, "witness must violate `a < len(buf)`: {w}");

    // 2. End-to-end prover diagnostic embeds counterexample witness on UNPROVEN BOUNDS
    let bad = "\
!N2
fn oob_chain %0:ro<f32> %1:usize %2:usize -> f32
  %3:usize = len %0
  guard <= %1 %2
  guard <= %2 %3
  %4:f32 = ld %0 %1
  ret %4
end
";
    let module = parse_sys_noe(bad).expect("parses");
    let err = verify_sys_module(&module).expect_err("must reject unproven bounds");
    let msg = err.to_string();
    assert!(msg.contains("UNPROVEN BOUNDS"), "got: {msg}");
    assert!(
        msg.contains("counterexample violating"),
        "UNPROVEN BOUNDS diagnostic must contain concrete counterexample witness, got: {msg}"
    );
}

// ===========================================================================
// 2. Octagon Integration in Prover + Native Clang Execution Tests
// ===========================================================================

#[test]
fn native_octagon_transitive_offset_chain_zero_bounds_checks() {
    // Proves: `a <= b`, `b + 4 <= c`, `c <= len(buf)`  ==>  `a + 3 < len(buf)` (0-BC!)
    let src = "\
!N2
fn transitive_window_sum %0:ro<u64> %1:usize %2:usize %3:usize -> u64
  %4:usize = len %0
  guard <= %1 %2
  %5:usize = add %2 4
  guard <= %5 %3
  guard <= %3 %4
  %6:usize = add %1 1
  %7:usize = add %1 2
  %8:usize = add %1 3
  %9:u64 = ld %0 %1
  %10:u64 = ld %0 %6
  %11:u64 = ld %0 %7
  %12:u64 = ld %0 %8
  %13:u64 = add %9 %10
  %14:u64 = add %11 %12
  %15:u64 = add %13 %14
  ret %15
end
";
    let module = parse_sys_noe(src).expect("transitive chain must parse");
    let cert = verify_sys_module(&module).expect("Octagon must prove transitive offset chain");
    assert_eq!(cert.total_eliminated_bounds_checks(), 4);

    let so_path = tmp_so_path("oct_chain");
    compile_shared_lib(&module, "noesis", &so_path).expect("native .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let sym = CString::new("noesis_transitive_window_sum").unwrap();
        let func: unsafe extern "C" fn(*const u64, usize, usize, usize, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));

        let data = [10_u64, 20, 30, 40, 50, 60, 70];
        // a=1 <= b=2, b+4=6 <= c=7 <= len=7 => data[1..=4] = 20+30+40+50 = 140
        assert_eq!(func(data.as_ptr(), data.len(), 1, 2, 7), 140);
        // Guard failure returns safe 0
        assert_eq!(func(data.as_ptr(), data.len(), 1, 4, 7), 0);
        // Wraparound attempt on `b + 4` blocked safely
        assert_eq!(func(data.as_ptr(), data.len(), 0, usize::MAX - 1, 7), 0);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);

    // Adversarial: `a + 4` is off-by-one and MUST be rejected with a counterexample!
    let bad_off_by_one = "\
!N2
fn bad_chain %0:ro<u64> %1:usize %2:usize %3:usize -> u64
  %4:usize = len %0
  guard <= %1 %2
  %5:usize = add %2 4
  guard <= %5 %3
  guard <= %3 %4
  %6:usize = add %1 4
  %7:u64 = ld %0 %6
  ret %7
end
";
    let bad_mod = parse_sys_noe(bad_off_by_one).expect("parses");
    let err = verify_sys_module(&bad_mod).expect_err("a + 4 must be rejected");
    assert!(err.to_string().contains("UNPROVEN BOUNDS"));
    assert!(err.to_string().contains("counterexample"));
}

#[test]
fn native_octagon_sliding_window_stencil_zero_bounds_checks() {
    // Tests BOTH `for_range` and `while_lt` (via Octagon widening fixpoint) sliding windows:
    // `1 <= i` and `i + 1 < n <= len`  ==>  `i - 1 < len`, `i < len`, `i + 1 < len` (0-BC!)
    let src = "\
!N2
fn stencil_for %0:ro<f32> %1:mut<f32> -> void
  %2:usize = len %0
  %3:usize = len %1
  %4:usize = min %2 %3
  guard <= 2 %4
  %5:usize = sub %4 1
  for_range %6 1 %5
    %7:usize = sub %6 1
    %8:usize = add %6 1
    %9:f32 = ld %0 %7
    %10:f32 = ld %0 %6
    %11:f32 = ld %0 %8
    %12:f32 = add %9 %10
    %13:f32 = add %12 %11
    st %1 %6 %13
  end
  ret
end

fn stencil_while %0:ro<f32> %1:mut<f32> -> void
  %2:usize = len %0
  %3:usize = len %1
  %4:usize = min %2 %3
  guard <= 2 %4
  %5:usize = sub %4 1
  var %6:usize = 1
  while_lt %6 %5
    %7:usize = sub %6 1
    %8:usize = add %6 1
    %9:f32 = ld %0 %7
    %10:f32 = ld %0 %6
    %11:f32 = ld %0 %8
    %12:f32 = add %9 %10
    %13:f32 = add %12 %11
    st %1 %6 %13
    set %6 = %8
  end
  ret
end
";
    let module = parse_sys_noe(src).expect("sliding window module must parse");
    let cert = verify_sys_module(&module).expect("Octagon must prove both sliding windows 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 8);

    let so_path = tmp_so_path("sliding_window");
    compile_shared_lib(&module, "noesis", &so_path).expect("sliding window .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let f_for: unsafe extern "C" fn(*const f32, usize, *mut f32, usize) = std::mem::transmute(
            dlsym(handle, CString::new("noesis_stencil_for").unwrap().as_ptr()),
        );
        let f_while: unsafe extern "C" fn(*const f32, usize, *mut f32, usize) =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_stencil_while").unwrap().as_ptr(),
            ));

        let inp = [1.0_f32, 2.0, 4.0, 8.0, 16.0, 32.0];
        let mut out_for = [0.0_f32; 6];
        let mut out_while = [0.0_f32; 6];
        f_for(inp.as_ptr(), inp.len(), out_for.as_mut_ptr(), out_for.len());
        f_while(
            inp.as_ptr(),
            inp.len(),
            out_while.as_mut_ptr(),
            out_while.len(),
        );

        let expected = [0.0_f32, 7.0, 14.0, 28.0, 56.0, 0.0];
        assert_eq!(out_for, expected);
        assert_eq!(out_while, expected);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_octagon_2d_affine_matrix_and_nested_tiling_zero_bounds_checks() {
    // Tests:
    // 1. Dynamic 2D matrix indexing `i * cols + j < len` + 2D neighbor `(i + 1) * cols + (j + 1) < len`
    // 2. Constant-stride 2D indexing `i * 4 + j < len` (with `i < 3`, `j < 4`, `12 <= len`, NO `mul_checked`)
    // 3. Nested 2D tiled indexing `(ti * 2 + lr) * cols + (tj * 2 + lc) < len`
    let src = "\
!N2
fn matrix_2d_diag_sum %0:ro<i64> %1:usize %2:usize -> i64
  %3:usize = len %0
  %4:usize = mul_checked %1 %2
  guard <= %4 %3
  guard <= 2 %1
  guard <= 2 %2
  %5:usize = sub %1 1
  %6:usize = sub %2 1
  var %7:i64 = 0
  for_range %8 0 %5
    %9:usize = add %8 1
    for_range %10 0 %6
      %11:usize = add %10 1
      %12:usize = mul %8 %2
      %13:usize = add %12 %10
      %14:usize = mul %9 %2
      %15:usize = add %14 %11
      %16:i64 = ld %0 %13
      %17:i64 = ld %0 %15
      %18:i64 = add %16 %17
      %19:i64 = add %7 %18
      set %7 = %19
    end
  end
  ret %7
end

fn const_stride_3x4 %0:ro<i64> -> i64
  %1:usize = len %0
  guard <= 12 %1
  var %2:i64 = 0
  for_range %3 0 3
    for_range %4 0 4
      %5:usize = mul %3 4
      %6:usize = add %5 %4
      %7:i64 = ld %0 %6
      %8:i64 = add %2 %7
      set %2 = %8
    end
  end
  ret %2
end

fn tiled_2d_sum %0:ro<i64> %1:usize %2:usize -> i64
  %3:usize = len %0
  %4:usize = mul_checked %1 2
  %5:usize = mul_checked %2 2
  %6:usize = mul_checked %4 %5
  guard <= %6 %3
  var %7:i64 = 0
  for_range %8 0 %1
    for_range %9 0 2
      %10:usize = mul %8 2
      %11:usize = add %10 %9
      for_range %12 0 %2
        for_range %13 0 2
          %14:usize = mul %12 2
          %15:usize = add %14 %13
          %16:usize = mul %11 %5
          %17:usize = add %16 %15
          %18:i64 = ld %0 %17
          %19:i64 = add %7 %18
          set %7 = %19
        end
      end
    end
  end
  ret %7
end
";
    let module = parse_sys_noe(src).expect("2D affine module must parse");
    let cert =
        verify_sys_module(&module).expect("Octagon must prove all 2D affine & tiled accesses");
    assert_eq!(cert.total_eliminated_bounds_checks(), 4);

    let so_path = tmp_so_path("affine_2d");
    compile_shared_lib(&module, "noesis", &so_path).expect("2D affine .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let f_diag: unsafe extern "C" fn(*const i64, usize, usize, usize) -> i64 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_matrix_2d_diag_sum").unwrap().as_ptr(),
            ));
        let f_3x4: unsafe extern "C" fn(*const i64, usize) -> i64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_const_stride_3x4").unwrap().as_ptr(),
        ));
        let f_tiled: unsafe extern "C" fn(*const i64, usize, usize, usize) -> i64 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_tiled_2d_sum").unwrap().as_ptr(),
            ));

        // 4x4 matrix [1..=16]
        let mat: Vec<i64> = (1..=16).collect();
        let mut exp_diag = 0i64;
        for r in 0..3 {
            for c in 0..3 {
                exp_diag += mat[r * 4 + c] + mat[(r + 1) * 4 + (c + 1)];
            }
        }
        assert_eq!(f_diag(mat.as_ptr(), mat.len(), 4, 4), exp_diag);
        assert_eq!(f_3x4(mat.as_ptr(), mat.len()), (1..=12).sum::<i64>());
        // 2x2 tiles of 2x2 => covers all 4x4 = 16 elements
        assert_eq!(
            f_tiled(mat.as_ptr(), mat.len(), 2, 2),
            (1..=16).sum::<i64>()
        );

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn octagon_unsatisfiable_branch_detection_and_branch_join() {
    let src = "\
!N2
fn dead_branch_and_join %0:ro<u64> %1:usize %2:bool -> u64
  %3:usize = len %0
  guard <= 4 %3
  %4:usize = min %1 2
  %5:bool = ge %4 5
  // Unsatisfiable branch (`%4 <= 2` AND `%4 >= 5` is UNSAT!)
  if_cond %5
    %6:u64 = ld %0 %1
    ret %6
  end
  // Branch join preserves relational offset invariant `x + 2 <= len(%0)`:
  // `then` sets x = len - 2, `else` sets x = len - 3; join proves `x + 1 < len(%0)`!
  var %7:usize = 0
  if_cond %2
    %8:usize = sub %3 2
    set %7 = %8
  else_br
    %9:usize = sub %3 3
    set %7 = %9
  end
  %10:usize = add %7 1
  %11:u64 = ld %0 %10
  ret %11
end
";
    let module = parse_sys_noe(src).expect("dead branch + join must parse");
    let cert = verify_sys_module(&module).expect("Octagon must prove dead branch & joined offset");
    assert_eq!(cert.total_eliminated_bounds_checks(), 2);

    let so_path = tmp_so_path("unsat_join");
    compile_shared_lib(&module, "noesis", &so_path).expect(".so must compile");
    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let func: unsafe extern "C" fn(*const u64, usize, usize, bool) -> u64 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_dead_branch_and_join")
                    .unwrap()
                    .as_ptr(),
            ));
        let arr = [100_u64, 200, 300, 400, 500];
        // len = 5: true branch -> (5 - 2) + 1 = 4 -> 500; false branch -> (5 - 3) + 1 = 3 -> 400
        assert_eq!(func(arr.as_ptr(), arr.len(), 999, true), 500);
        assert_eq!(func(arr.as_ptr(), arr.len(), 999, false), 400);
        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

// ===========================================================================
// 3. Cross-Function `requires` / `ensures` Contract Tests
// ===========================================================================

#[test]
fn native_cross_function_requires_ensures_zero_bc_modular_helpers() {
    let src = "\
!N2
fn clamp_idx %0:ro<f32> %1:usize -> usize
  requires <= 1 len(%0)
  ensures < ret len(%0)
  %2:usize = len %0
  %3:usize = sub %2 1
  %4:usize = min %1 %3
  ret %4
end

fn read_at %0:ro<f32> %1:usize -> f32
  requires < %1 len(%0)
  %2:f32 = ld %0 %1
  ret %2
end

fn write_scaled %0:mut<f32> %1:usize %2:f32 -> void
  requires < %1 len(%0)
  %3:f32 = ld %0 %1
  %4:f32 = mul %3 %2
  st %0 %1 %4
  ret
end

fn pow2_lookup %0:ro<u64> %1:usize -> u64
  requires pow2 len(%0)
  %2:usize = len %0
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end

fn modular_pipeline %0:ro<f32> %1:mut<f32> %2:usize %3:f32 -> f32
  %4:usize = len %0
  %5:usize = len %1
  guard <= 1 %4
  guard <= %4 %5
  %6:usize = call clamp_idx %0 %2
  // `ensures < ret len(%0)` injects `%6 < len(%0) <= len(%1)` into caller Octagon!
  call write_scaled %1 %6 %3
  %7:f32 = call read_at %0 %6
  %8:f32 = ld %1 %6
  %9:f32 = add %7 %8
  ret %9
end

fn pow2_caller %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  guard_pow2 %2
  %3:u64 = call pow2_lookup %0 %1
  ret %3
end
";
    let module = parse_sys_noe(src).expect("contract module must parse");
    let cert = verify_sys_module(&module).expect("all contracts must verify cleanly with 0-BC");
    assert_eq!(cert.functions.len(), 6);
    // Zero entry guards inside helpers (`clamp_idx`, `read_at`, `write_scaled`, `pow2_lookup`)!
    assert_eq!(cert.functions[0].entry_guards, 0);
    assert_eq!(cert.functions[1].entry_guards, 0);
    assert_eq!(cert.functions[2].entry_guards, 0);
    assert_eq!(cert.functions[3].entry_guards, 0);
    // Total proven ld/st across helpers + caller = 1 + 2 + 1 + 1 = 5
    assert_eq!(cert.total_eliminated_bounds_checks(), 5);

    let so_path = tmp_so_path("contracts_modular");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("contract .so must compile");
    assert!(artifacts
        .c_source
        .contains("const float * __restrict r0_ptr, size_t r0_len"));
    assert!(artifacts
        .c_source
        .contains("float * __restrict r0_ptr, size_t r0_len"));

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let f_pipe: unsafe extern "C" fn(*const f32, usize, *mut f32, usize, usize, f32) -> f32 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_modular_pipeline").unwrap().as_ptr(),
            ));
        let f_pow2: unsafe extern "C" fn(*const u64, usize, usize) -> u64 = std::mem::transmute(
            dlsym(handle, CString::new("noesis_pow2_caller").unwrap().as_ptr()),
        );

        let src_arr = [10.0_f32, 20.0, 30.0, 40.0];
        let mut dst_arr = [1.0_f32, 2.0, 3.0, 4.0];
        // idx = 99 clamps to 3 -> dst[3] becomes 4.0 * 5.0 = 20.0 -> returns 40.0 + 20.0 = 60.0
        let got = f_pipe(
            src_arr.as_ptr(),
            src_arr.len(),
            dst_arr.as_mut_ptr(),
            dst_arr.len(),
            99,
            5.0,
        );
        assert!((got - 60.0).abs() < 1e-5, "expected 60.0, got {got}");
        assert!((dst_arr[3] - 20.0).abs() < 1e-5);

        let table = [11_u64, 22, 33, 44];
        assert_eq!(f_pow2(table.as_ptr(), table.len(), 7), 44); // 7 & 3 = 3
        let non_pow2 = [11_u64, 22, 33];
        assert_eq!(f_pow2(non_pow2.as_ptr(), non_pow2.len(), 1), 0); // guard_pow2 fails safely

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn prover_rejects_caller_violating_requires_contract_e3005() {
    // 1. Missing `<` precondition
    let bad_lt = "\
!N2
fn helper %0:ro<f32> %1:usize -> f32
  requires < %1 len(%0)
  %2:f32 = ld %0 %1
  ret %2
end

fn bad_caller %0:ro<f32> %1:usize -> f32
  %2:f32 = call helper %0 %1
  ret %2
end
";
    let report = check_source_report("bad_req_lt.noe", bad_lt);
    assert!(!report.ok);
    assert_eq!(report.diagnostics[0].code, "E3005");
    assert!(report.diagnostics[0]
        .message
        .contains("CONTRACT VIOLATION (requires)"));
    assert!(report.diagnostics[0].message.contains("counterexample"));

    // 2. Missing `==` precondition
    let bad_eq = "\
!N2
fn pair_sum %0:ro<f32> %1:ro<f32> -> f32
  requires == len(%0) len(%1)
  %2:usize = len %0
  %3:f32 = reduce_add 0.0 %2 %4
    %5:f32 = ld %0 %4
    %6:f32 = ld %1 %4
    %7:f32 = add %5 %6
    yield %7
  ret %3
end

fn bad_eq_caller %0:ro<f32> %1:ro<f32> -> f32
  %2:f32 = call pair_sum %0 %1
  ret %2
end
";
    let report2 = check_source_report("bad_req_eq.noe", bad_eq);
    assert!(!report2.ok);
    assert_eq!(report2.diagnostics[0].code, "E3005");

    // 3. Missing `pow2` precondition
    let bad_pow2 = "\
!N2
fn hash_at %0:ro<u64> %1:usize -> u64
  requires pow2 len(%0)
  %2:usize = len %0
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end

fn bad_pow2_caller %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  guard <= 1 %2
  %3:u64 = call hash_at %0 %1
  ret %3
end
";
    let report3 = check_source_report("bad_req_pow2.noe", bad_pow2);
    assert!(!report3.ok);
    assert_eq!(report3.diagnostics[0].code, "E3005");
}

#[test]
fn prover_rejects_callee_violating_ensures_contract_e3005() {
    // 1. Callee returns unprovable value for `ensures < ret len(%0)`
    let bad_ret = "\
!N2
fn bad_clamp %0:ro<f32> %1:usize -> usize
  requires <= 1 len(%0)
  ensures < ret len(%0)
  %2:usize = len %0
  %3:usize = min %1 %2
  ret %3
end
";
    let r1 = check_source_report("bad_ensures_ret.noe", bad_ret);
    assert!(!r1.ok);
    assert_eq!(r1.diagnostics[0].code, "E3005");
    assert!(r1.diagnostics[0]
        .message
        .contains("CONTRACT VIOLATION (ensures)"));
    assert!(r1.diagnostics[0].message.contains("counterexample"));

    // 2. Callee violates `ensures >= ret 1` in one branch
    let bad_branch_ensures = "\
!N2
fn bad_min_one %0:bool -> usize
  ensures >= ret 1
  if_cond %0
    ret 1
  end
  ret 0
end
";
    let r2 = check_source_report("bad_ensures_ge.noe", bad_branch_ensures);
    assert!(!r2.ok);
    assert_eq!(r2.diagnostics[0].code, "E3005");

    // 3. Sneaky implicit early-exit `guard <=` returns `0` which violates `ensures < ret len(%0)`
    //    when `len(%0) == 0`!
    let bad_guard_ensures = "\
!N2
fn sneaky_guard %0:ro<f32> -> usize
  ensures < ret len(%0)
  %1:usize = len %0
  guard <= 1 %1
  ret 0
end
";
    let r3 = check_source_report("bad_ensures_guard.noe", bad_guard_ensures);
    assert!(!r3.ok);
    assert_eq!(r3.diagnostics[0].code, "E3005");
    assert!(r3.diagnostics[0].message.contains("early-exit"));
}

#[test]
fn prover_and_parser_reject_malformed_contracts() {
    // 1. `requires` inside function body after executable statement -> parser rejects
    let misplaced = "\
!N2
fn bad_pos %0:ro<f32> %1:usize -> f32
  %2:usize = len %0
  requires < %1 len(%0)
  %3:f32 = ld %0 %1
  ret %3
end
";
    assert!(parse_sys_noe(misplaced).is_err());

    // 2. Direct AST with `Stmt::Requires` after an executable statement -> prover also rejects
    let ast_misplaced = SysModule {
        schemas: vec![],
        cells: vec![],
        extern_fns: vec![],
        functions: vec![Function {
            name: "direct_misplaced".to_string(),
            params: vec![Param {
                reg: 0,
                ty: SysType::Scalar(ScalarType::Usize),
            }],
            ret_type: SysType::Void,
            body: vec![
                Stmt::GuardLe {
                    lhs: noesis::sys::Operand::IntLit(0),
                    rhs: noesis::sys::Operand::Reg(0),
                },
                Stmt::Requires(noesis::sys::ast::ContractClause::Pow2(
                    noesis::sys::ast::ContractExpr::Param(0),
                )),
                Stmt::Return(None),
            ],
        }],
    };
    assert!(verify_sys_module(&ast_misplaced).is_err());

    // 3. `ret` used in `requires` -> parser rejects
    let ret_in_req = "\
!N2
fn bad_ret_req %0:usize -> usize
  requires < ret %0
  ret %0
end
";
    assert!(parse_sys_noe(ret_in_req).is_err());

    // 4. `ensures` referencing `ret` on `f32` return type -> prover rejects
    let bad_ret_ty = "\
!N2
fn bad_f32_ensures %0:usize -> f32
  ensures <= ret %0
  ret 0.0
end
";
    let m = parse_sys_noe(bad_ret_ty).expect("parses");
    assert!(verify_sys_module(&m).is_err());
}

// ===========================================================================
// 4. Linear Move-Only `own<T>` Ownership: Native Execution & Soundness Tests
// ===========================================================================

#[test]
fn native_own_full_lifecycle_alloc_mut_ro_move_free_and_zero_len() {
    // Full `own<T>` lifecycle in one function:
    // own_alloc -> verify zero-init via own_ro -> own_mut populate -> own_ro sum + helper call -> own_move -> own_free
    let src = "\
!N2
fn sum_ro_slice %0:ro<u64> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u64 = ld %0 %3
    yield %4
  ret %2
end

fn own_full_lifecycle %0:usize -> u64
  own_alloc %1:own<u64> %0
  // Verify calloc zero-initialization via first read-only borrow
  own_ro %2:ro<u64> %1
  %3:u64 = call sum_ro_slice %2
  // Mutable borrow populates buf[i] = i * 3 + 1
  own_mut %4:mut<u64> %1
  for_range %5 0 %0
    %6:u64 = cast u64 %5
    %7:u64 = mul %6 3
    %8:u64 = add %7 1
    st %4 %5 %8
  end
  // Sequential read-only borrow sums populated buffer
  own_ro %9:ro<u64> %1
  %10:u64 = reduce_add 0 %0 %11
    %12:u64 = ld %9 %11
    yield %12
  // Linear ownership transfer via own_move then deterministic own_free
  own_move %13:own<u64> %1
  %14:usize = len %13
  own_free %13
  %15:u64 = cast u64 %14
  %16:u64 = add %3 %10
  %17:u64 = add %16 %15
  ret %17
end
";
    let module = parse_sys_noe(src).expect("own lifecycle must parse");
    let cert = verify_sys_module(&module).expect("own lifecycle must verify with 0-BC and 0 leaks");
    assert_eq!(cert.total_eliminated_bounds_checks(), 3);

    let so_path = tmp_so_path("own_lifecycle");
    let artifacts = compile_shared_lib(&module, "noesis", &so_path)
        .expect("own lifecycle .so must compile cleanly under Clang -O3");
    assert!(artifacts.c_source.contains("calloc("));
    assert!(artifacts.c_source.contains("free("));

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let func: unsafe extern "C" fn(usize) -> u64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_own_full_lifecycle").unwrap().as_ptr(),
        ));

        // count == 0: zero-size allocation safely skips calloc deref and frees NULL cleanly!
        assert_eq!(func(0), 0);
        // count == 1: 0 + (0*3 + 1) + 1 = 2
        assert_eq!(func(1), 2);
        // count == 16: sum_{i=0..16} (3i + 1) + 16 = (3 * 120 + 16) + 16 = 392
        assert_eq!(func(16), 392);
        // Stress loop to verify zero crashes/corruption across repeated alloc/free cycles
        for n in [32_usize, 64, 256, 1024] {
            let expected: u64 = (0..n as u64).map(|i| i * 3 + 1).sum::<u64>() + (n as u64);
            assert_eq!(func(n), expected);
        }

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_own_cross_function_return_transfer_split_mut_and_rust_ffi() {
    // Tests:
    // - Returning `own<u64>` from a factory with `ensures == len(ret) %0`
    // - Passing `own<u64>` by linear move to a consumer that uses `own_mut` + `split_mut` + `own_free`
    // - Compiling generated Safe Rust FFI wrapper with `rustc`!
    let src = "\
!N2
fn make_seq %0:usize -> own<u64>
  ensures == len(ret) %0
  own_alloc %1:own<u64> %0
  own_mut %2:mut<u64> %1
  for_range %3 0 %0
    %4:u64 = cast u64 %3
    %5:u64 = add %4 10
    st %2 %3 %5
  end
  ret %1
end

fn consume_split_and_sum %0:own<u64> %1:usize -> u64
  own_mut %2:mut<u64> %0
  split_mut %2 %1 -> %3 %4
  %5:usize = len %3
  %6:usize = len %4
  for_range %7 0 %5
    %8:u64 = ld %3 %7
    %9:u64 = mul %8 2
    st %3 %7 %9
  end
  %10:u64 = reduce_add 0 %5 %11
    %12:u64 = ld %3 %11
    yield %12
  %13:u64 = reduce_add 0 %6 %14
    %15:u64 = ld %4 %14
    yield %15
  own_free %0
  %16:u64 = add %10 %13
  ret %16
end

fn pipeline_own %0:usize %1:usize -> u64
  guard <= 1 %0
  %2:own<u64> = call make_seq %0
  // Because `make_seq` ensures `len(ret) == %0` and `1 <= %0`, index 0 is proven < len(%2)!
  own_ro %3:ro<u64> %2
  %4:u64 = ld %3 0
  %5:u64 = call consume_split_and_sum %2 %1
  %6:u64 = add %4 %5
  ret %6
end
";
    let module = parse_sys_noe(src).expect("cross-fn own module must parse");
    let cert = verify_sys_module(&module).expect("cross-fn own module must verify");
    assert_eq!(cert.total_eliminated_bounds_checks(), 6);

    let so_path = tmp_so_path("own_cross_fn");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("cross-fn own .so must compile");
    assert!(artifacts.c_header.contains("noesis_own_u64"));
    assert!(artifacts.rust_ffi.contains("pub struct noesis_own_u64"));

    // Verify generated Rust FFI wrapper compiles cleanly with `rustc`!
    let ffi_rs = PathBuf::from(format!("/tmp/noesis_own_ffi_{}.rs", std::process::id()));
    let ffi_rlib = PathBuf::from(format!(
        "/tmp/libnoesis_own_ffi_{}.rlib",
        std::process::id()
    ));
    fs::write(&ffi_rs, &artifacts.rust_ffi).expect("write ffi rs");
    let rustc_out = Command::new("rustc")
        .args(["--edition=2021", "--crate-type=lib", "-o"])
        .arg(&ffi_rlib)
        .arg(&ffi_rs)
        .output()
        .expect("invoke rustc");
    let _ = fs::remove_file(&ffi_rs);
    let _ = fs::remove_file(&ffi_rlib);
    assert!(
        rustc_out.status.success(),
        "generated Rust FFI failed to compile:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let func: unsafe extern "C" fn(usize, usize) -> u64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_pipeline_own").unwrap().as_ptr(),
        ));
        // n = 5 -> [10, 11, 12, 13, 14]; first elem = 10; split at mid=2 -> [20, 22] + [12, 13, 14] = 81; total = 91
        assert_eq!(func(5, 2), 91);
        assert_eq!(func(0, 0), 0); // guard <= 1 %0 safely returns 0
        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn prover_rejects_own_memory_leaks_e3006() {
    // 1. Leak at explicit `ret`
    let leak_ret = "\
!N2
fn leak_ret %0:usize -> u64
  own_alloc %1:own<u64> %0
  ret 0
end
";
    let r1 = check_source_report("leak_ret.noe", leak_ret);
    assert!(!r1.ok);
    assert_eq!(r1.diagnostics[0].code, "E3006");
    assert!(r1.diagnostics[0].message.contains("memory leak"));

    // 2. Leak of `own<T>` parameter in void function without `ret`
    let leak_param = "\
!N2
fn leak_param %0:own<u64> -> void
end
";
    let r2 = check_source_report("leak_param.noe", leak_param);
    assert!(!r2.ok);
    assert_eq!(r2.diagnostics[0].code, "E3006");
    assert!(r2.diagnostics[0].message.contains("memory leak"));

    // 3. Leak inside `if_cond` branch
    let leak_if = "\
!N2
fn leak_if %0:bool -> void
  if_cond %0
    own_alloc %1:own<u64> 4
  end
  ret
end
";
    let r3 = check_source_report("leak_if.noe", leak_if);
    assert!(!r3.ok);
    assert_eq!(r3.diagnostics[0].code, "E3006");

    // 4. Leak inside `for_range` loop
    let leak_loop = "\
!N2
fn leak_loop %0:usize -> void
  for_range %1 0 %0
    own_alloc %2:own<u64> 4
  end
  ret
end
";
    let r4 = check_source_report("leak_loop.noe", leak_loop);
    assert!(!r4.ok);
    assert_eq!(r4.diagnostics[0].code, "E3006");

    // 5. Leak on implicit early-exit `guard <=` while `own<T>` is live
    let leak_guard = "\
!N2
fn leak_guard %0:usize -> u64
  own_alloc %1:own<u64> %0
  guard <= 1 %0
  own_free %1
  ret 1
end
";
    let r5 = check_source_report("leak_guard.noe", leak_guard);
    assert!(!r5.ok);
    assert_eq!(r5.diagnostics[0].code, "E3006");
    assert!(r5.diagnostics[0].message.contains("early-exit"));
}

#[test]
fn prover_rejects_own_double_free_and_use_after_free_e3006() {
    // 1. Double-free
    let double_free = "\
!N2
fn dbl_free %0:usize -> void
  own_alloc %1:own<u64> %0
  own_free %1
  own_free %1
  ret
end
";
    let r1 = check_source_report("double_free.noe", double_free);
    assert!(!r1.ok);
    assert_eq!(r1.diagnostics[0].code, "E3006");
    assert!(r1.diagnostics[0].message.contains("double-free"));

    // 2. Borrow (`own_ro`) after `own_free`
    let uaf_borrow = "\
!N2
fn uaf_ro %0:usize -> void
  own_alloc %1:own<u64> %0
  own_free %1
  own_ro %2:ro<u64> %1
  ret
end
";
    let r2 = check_source_report("uaf_ro.noe", uaf_borrow);
    assert!(!r2.ok);
    assert_eq!(r2.diagnostics[0].code, "E3006");
    assert!(r2.diagnostics[0].message.contains("use-after-free"));

    // 3. `len` after `own_free`
    let uaf_len = "\
!N2
fn uaf_len %0:usize -> usize
  own_alloc %1:own<u64> %0
  own_free %1
  %2:usize = len %1
  ret %2
end
";
    let r3 = check_source_report("uaf_len.noe", uaf_len);
    assert!(!r3.ok);
    assert_eq!(r3.diagnostics[0].code, "E3006");
    assert!(r3.diagnostics[0].message.contains("use-after-free"));
}

#[test]
fn prover_rejects_own_use_after_move_e3006() {
    // 1. `own_free` on moved-from owner
    let free_after_move = "\
!N2
fn free_moved %0:usize -> void
  own_alloc %1:own<u64> %0
  own_move %2:own<u64> %1
  own_free %1
  own_free %2
  ret
end
";
    let r1 = check_source_report("free_moved.noe", free_after_move);
    assert!(!r1.ok);
    assert_eq!(r1.diagnostics[0].code, "E3006");
    assert!(r1.diagnostics[0].message.contains("use-after-move"));

    // 2. `own_ro` on moved-from owner
    let borrow_after_move = "\
!N2
fn borrow_moved %0:usize -> void
  own_alloc %1:own<u64> %0
  own_move %2:own<u64> %1
  own_ro %3:ro<u64> %1
  own_free %2
  ret
end
";
    let r2 = check_source_report("borrow_moved.noe", borrow_after_move);
    assert!(!r2.ok);
    assert_eq!(r2.diagnostics[0].code, "E3006");
    assert!(r2.diagnostics[0].message.contains("use-after-move"));

    // 3. Moving same `own<T>` twice into a `call`
    let double_call_move = "\
!N2
fn takes_two_own %0:own<u64> %1:own<u64> -> void
  own_free %0
  own_free %1
  ret
end

fn caller %0:usize -> void
  own_alloc %1:own<u64> %0
  call takes_two_own %1 %1
  ret
end
";
    let r3 = check_source_report("double_move_call.noe", double_call_move);
    assert!(!r3.ok);
    assert_eq!(r3.diagnostics[0].code, "E3006");
    assert!(r3.diagnostics[0].message.contains("use-after-move"));
}

#[test]
fn prover_rejects_own_branch_divergent_and_loop_consumption_e3006() {
    // 1. Branch-divergent free: freed in `if_cond` but not `else_br`
    let branch_div = "\
!N2
fn divergent_free %0:bool -> void
  own_alloc %1:own<u64> 4
  if_cond %0
    own_free %1
  end
  ret
end
";
    let r1 = check_source_report("branch_div.noe", branch_div);
    assert!(!r1.ok);
    assert_eq!(r1.diagnostics[0].code, "E3006");
    assert!(r1.diagnostics[0].message.contains("branch-divergent"));

    // 2. Consuming outer `own<T>` inside a loop (would double-free on iteration 2 or leak on 0 trips!)
    let loop_consume = "\
!N2
fn loop_free %0:usize -> void
  own_alloc %1:own<u64> 4
  for_range %2 0 %0
    own_free %1
  end
  ret
end
";
    let r2 = check_source_report("loop_free.noe", loop_consume);
    assert!(!r2.ok);
    assert_eq!(r2.diagnostics[0].code, "E3006");
    assert!(r2.diagnostics[0].message.contains("loop consumption"));

    // 3. Valid control: freeing in early-returning `if_cond`, and freeing on fallthrough path
    let valid_early_ret = "\
!N2
fn early_ret_cleanup %0:bool -> u64
  own_alloc %1:own<u64> 4
  if_cond %0
    own_free %1
    ret 1
  end
  own_free %1
  ret 2
end
";
    let m_ok = parse_sys_noe(valid_early_ret).expect("parses");
    verify_sys_module(&m_ok).expect("early-return cleanup in both paths must verify");
}

#[test]
fn prover_rejects_own_aliasing_and_dangling_borrows() {
    // 1. Multiple active `own_mut` borrows
    let two_mut = "\
!N2
fn bad_two_mut -> void
  own_alloc %0:own<u64> 4
  own_mut %1:mut<u64> %0
  own_mut %2:mut<u64> %0
  st %1 0 1
  st %2 0 2
  own_free %0
  ret
end
";
    let r1 = check_source_report("two_mut.noe", two_mut);
    assert!(!r1.ok);
    assert_eq!(r1.diagnostics[0].code, "E3002");

    // 2. Active `own_ro` overlapping with `own_mut`
    let ro_and_mut = "\
!N2
fn bad_ro_mut -> u64
  own_alloc %0:own<u64> 4
  own_ro %1:ro<u64> %0
  own_mut %2:mut<u64> %0
  %3:u64 = ld %1 0
  st %2 0 %3
  own_free %0
  ret %3
end
";
    let r2 = check_source_report("ro_and_mut.noe", ro_and_mut);
    assert!(!r2.ok);
    assert_eq!(r2.diagnostics[0].code, "E3002");

    // 3. Dangling borrow used after `own_free`
    let dangling_free = "\
!N2
fn bad_dangling_free -> u64
  own_alloc %0:own<u64> 4
  own_ro %1:ro<u64> %0
  own_free %0
  %2:u64 = ld %1 0
  ret %2
end
";
    let r3 = check_source_report("dangling_free.noe", dangling_free);
    assert!(!r3.ok);
    assert_eq!(r3.diagnostics[0].code, "E3006");
    assert!(r3.diagnostics[0].message.contains("dangling borrow"));

    // 4. Dangling borrow used after `own_move`
    let dangling_move = "\
!N2
fn bad_dangling_move -> u64
  own_alloc %0:own<u64> 4
  own_ro %1:ro<u64> %0
  own_move %2:own<u64> %0
  %3:u64 = ld %1 0
  own_free %2
  ret %3
end
";
    let r4 = check_source_report("dangling_move.noe", dangling_move);
    assert!(!r4.ok);
    assert_eq!(r4.diagnostics[0].code, "E3006");
    assert!(r4.diagnostics[0].message.contains("dangling borrow"));

    // 5. Dangling `split_mut` child used after `own_free`
    let dangling_split = "\
!N2
fn bad_dangling_split -> u64
  own_alloc %0:own<u64> 4
  own_mut %1:mut<u64> %0
  split_mut %1 2 -> %2 %3
  own_free %0
  %4:u64 = ld %2 0
  ret %4
end
";
    let r5 = check_source_report("dangling_split.noe", dangling_split);
    assert!(!r5.ok);
    assert_eq!(r5.diagnostics[0].code, "E3006");
    assert!(r5.diagnostics[0].message.contains("dangling borrow"));

    // 6. Two simultaneous `own_ro` borrows ARE allowed!
    let valid_two_ro = "\
!N2
fn ok_two_ro -> u64
  own_alloc %0:own<u64> 4
  own_ro %1:ro<u64> %0
  own_ro %2:ro<u64> %0
  %3:u64 = ld %1 0
  %4:u64 = ld %2 1
  own_free %0
  %5:u64 = add %3 %4
  ret %5
end
";
    let m_ok = parse_sys_noe(valid_two_ro).expect("parses");
    verify_sys_module(&m_ok).expect("multiple simultaneous own_ro borrows must be allowed");
}

// ===========================================================================
// 5. GBNF, Prompt Card & Structured Diagnostic Coverage Tests
// ===========================================================================

#[test]
fn gbnf_prompt_card_and_diag_cover_new_own_and_contract_primitives() {
    let gbnf = emit_n2_gbnf();
    for tok in [
        "\"own<\"",
        "\"own_alloc \"",
        "\"own_ro \"",
        "\"own_mut \"",
        "\"own_move \"",
        "\"own_free \"",
        "\"requires \"",
        "\"ensures \"",
        "\"len(\"",
        "\"len(ret)\"",
    ] {
        assert!(gbnf.contains(tok), "GBNF missing token {tok}");
    }

    let card = emit_llm_prompt_card();
    assert!(
        card.len() < 3_000,
        "prompt card must stay compact (<3,000 chars), got {}",
        card.len()
    );
    let words = card.split_whitespace().count();
    assert!(
        words < 420,
        "prompt card must stay < 420 words, got {words}"
    );
    for kw in [
        "own<T>",
        "own_alloc",
        "own_ro",
        "own_mut",
        "own_move",
        "own_free",
        "requires",
        "ensures",
        "len(%r)",
    ] {
        assert!(card.contains(kw), "prompt card missing `{kw}`");
    }

    // Verify JSON output for E3005 and E3006 is valid single-line JSON with fix_template
    let bad_own = "!N2\nfn f -> void\n  own_alloc %0:own<u64> 4\n  ret\nend\n";
    let rep = check_source_report("leak.noe", bad_own);
    let json = rep.to_json();
    assert!(!json.contains('\n'));
    assert!(json.contains("\"code\":\"E3006\""));
    assert!(json.contains("\"fix_template\":\"own_free %owner\\nret\""));
}

#[test]
fn prover_rejects_nested_branch_dangling_borrow_and_loop_backedge_aliasing() {
    // 1. Freeing `own<T>` inside both branches of `if_cond`/`else_br` while an outer borrow is used after `end`
    let branch_dangling = "\
!N2
fn bad_branch_dangling %0:bool -> u64
  own_alloc %1:own<u64> 4
  own_ro %2:ro<u64> %1
  if_cond %0
    own_free %1
  else_br
    own_free %1
  end
  %3:u64 = ld %2 0
  ret %3
end
";
    let r1 = check_source_report("branch_dangling.noe", branch_dangling);
    assert!(!r1.ok);
    assert_eq!(r1.diagnostics[0].code, "E3006");

    // 2. Outer `own_mut` used inside a loop + conflicting `own_ro` inside the same loop (back-edge alias!)
    let loop_alias = "\
!N2
fn bad_loop_alias %0:usize -> u64
  guard <= 4 %0
  own_alloc %1:own<u64> %0
  own_mut %2:mut<u64> %1
  var %3:u64 = 0
  for_range %4 0 %0
    st %2 %4 7
    own_ro %5:ro<u64> %1
    %6:u64 = ld %5 %4
    %7:u64 = add %3 %6
    set %3 = %7
  end
  own_free %1
  ret %3
end
";
    let r2 = check_source_report("loop_alias.noe", loop_alias);
    assert!(!r2.ok);
    assert_eq!(r2.diagnostics[0].code, "E3002");

    // 3. Valid loop-local `own_alloc` + `own_free` per iteration compiles & verifies cleanly!
    let valid_loop_local = "\
!N2
fn ok_loop_local_own %0:usize -> u64
  var %1:u64 = 0
  for_range %2 0 %0
    own_alloc %3:own<u64> 4
    own_mut %4:mut<u64> %3
    st %4 0 5
    own_ro %5:ro<u64> %3
    %6:u64 = ld %5 0
    %7:u64 = add %1 %6
    set %1 = %7
    own_free %3
  end
  ret %1
end
";
    let m_ok = parse_sys_noe(valid_loop_local).expect("parses");
    let cert = verify_sys_module(&m_ok).expect("loop-local own alloc/free must verify");
    assert_eq!(cert.total_eliminated_bounds_checks(), 2);
}

#[test]
fn existing_sys_examples_preserve_all_275_eliminated_bounds_checks() {
    let examples = [
        ("examples/sys/systems_kernels.noe", 22usize),
        ("examples/sys/json_parser.noe", 6usize),
        ("examples/sys/quicksort.noe", 146usize),
        ("examples/sys/swisstable.noe", 101usize),
    ];
    let mut total = 0usize;
    for (path, expected_bc) in examples {
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
        let module = parse_sys_noe(&src).unwrap_or_else(|e| panic!("{path} failed to parse: {e}"));
        let cert =
            verify_sys_module(&module).unwrap_or_else(|e| panic!("{path} failed to verify: {e}"));
        let bc = cert.total_eliminated_bounds_checks();
        assert_eq!(bc, expected_bc, "bounds-check count mismatch for {path}");
        total += bc;
    }
    assert_eq!(
        total, 275,
        "must preserve all 275 existing eliminated bounds checks"
    );
}
