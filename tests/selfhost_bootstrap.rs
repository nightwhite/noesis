use std::path::Path;
use std::sync::OnceLock;

use noesis::nir::blake3_256;
use noesis::sec_std::crypto::sha256;
use noesis::selfhost::{
    load_noesisc_from_fs, noesisc_source, run_full_bootstrap, verify_noesisc_source,
    BootstrapReport, LoadedNoesisc, DEFAULT_ARENA_CAPACITY, ERR_MISSING_HEADER,
    ERR_OUTPUT_OVERFLOW, ERR_SYNTAX, ERR_TYPE_OR_REG, ERR_UNCLOSED_BLOCK, NOESISC_MODULES,
};

struct SharedBootstrap {
    report: BootstrapReport,
    stage2: LoadedNoesisc,
}

// Safety: `LoadedNoesisc` only holds an immutable `dlopen` handle + pure C-ABI function pointer
// (`noesis_noesisc_compile` uses caller-supplied output/arena buffers with zero global mutable state).
unsafe impl Send for SharedBootstrap {}
unsafe impl Sync for SharedBootstrap {}

fn shared_bootstrap() -> &'static SharedBootstrap {
    static BOOT: OnceLock<SharedBootstrap> = OnceLock::new();
    BOOT.get_or_init(|| {
        let (report, stage2) = run_full_bootstrap()
            .expect("Stage-0 -> Stage-1 -> Stage-2 -> Stage-3 bootstrap failed");
        SharedBootstrap { report, stage2 }
    })
}

// ============================================================================
// 1. Modular Source Audit & Stage-0 Formal Safety Proof (0 unsafe, 0 trusted)
// ============================================================================

#[test]
fn modular_selfhost_source_files_and_fs_loader_parity() {
    let selfhost_dir = Path::new("selfhost/noesisc");
    assert!(
        !Path::new("selfhost/noesisc.noe").exists(),
        "monolithic selfhost/noesisc.noe must be removed in favor of modular selfhost/noesisc/"
    );
    assert_eq!(
        NOESISC_MODULES.len(),
        10,
        "expected exactly 10 modular files in NOESISC_MODULES"
    );

    for &(mod_name, embedded_src) in NOESISC_MODULES {
        let file_path = selfhost_dir.join(format!("{mod_name}.noe"));
        assert!(
            file_path.is_file(),
            "missing modular selfhost file `{}`",
            file_path.display()
        );
        let disk_src = std::fs::read_to_string(&file_path)
            .unwrap_or_else(|e| panic!("failed to read `{}`: {e}", file_path.display()));
        assert_eq!(
            disk_src,
            embedded_src,
            "embedded NOESISC_MODULES entry `{mod_name}` diverged from `{}`",
            file_path.display()
        );

        let line_count = disk_src.lines().count();
        assert!(
            line_count <= 1_200,
            "modular selfhost file `{}` exceeds 1,200-line budget: {line_count} lines",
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

    let linked_fs =
        load_noesisc_from_fs(selfhost_dir).expect("live FsModuleLoader resolution failed");
    assert_eq!(
        linked_fs,
        noesisc_source(),
        "live load_noesisc_from_fs(\"selfhost/noesisc\") must match embedded noesisc_source() byte-for-byte"
    );
}

#[test]
fn stage0_formal_verification_zero_unsafe_and_proven_bounds() {
    let linked = noesisc_source();
    let (sys_mod, cert) =
        verify_noesisc_source(linked).expect("Stage-0 formal verification failed");
    assert_eq!(
        sys_mod.functions.len(),
        48,
        "expected exact 48 functions after resolve_modules with zero duplication, got {}",
        sys_mod.functions.len()
    );
    assert!(
        sys_mod
            .functions
            .iter()
            .any(|f| f.name == "noesisc_compile"),
        "missing exported unmangled `noesisc_compile` entrypoint"
    );

    // Zero `unsafe` and zero `trusted` in linked executable code
    for raw_line in linked.lines() {
        let code = raw_line.split("//").next().unwrap_or("").trim();
        assert!(
            !code.split_whitespace().any(|t| t == "unsafe"),
            "forbidden `unsafe` token found in linked selfhost/noesisc/: {code}"
        );
        assert!(
            !code.split_whitespace().any(|t| t == "trusted"),
            "forbidden `trusted` token found in linked selfhost/noesisc/: {code}"
        );
    }

    let eliminated = cert.total_eliminated_bounds_checks();
    let arena_allocs: usize = cert.functions.iter().map(|f| f.arena_allocs).sum();
    assert!(
        eliminated >= 500,
        "expected >= 500 statically eliminated bounds checks, got {eliminated}"
    );
    assert!(
        arena_allocs >= 6,
        "expected >= 6 linear arena_alloc tables in noesisc_compile, got {arena_allocs}"
    );
}

// ============================================================================
// 2. Full Stage-0 -> Stage-1 -> Stage-2 -> Stage-3 Cryptographic Fixed Point
// ============================================================================

#[test]
fn full_four_stage_bootstrap_cryptographic_fixed_point() {
    let boot = shared_bootstrap();
    let r = &boot.report;

    assert_eq!(r.source_modules, 10);
    assert_eq!(r.source_functions, 48);
    assert_eq!(r.unsafe_blocks, 0);
    assert_eq!(r.trusted_blocks, 0);
    assert!(r.eliminated_bounds_checks >= 500);
    assert!(r.ir_fixed_point_verified);
    assert!(r.obj_fixed_point_verified);

    // Bit-exact LLVM 18 IR fixed point across Stage-1, Stage-2, and Stage-3
    assert_eq!(r.stage1_ir_bytes, r.stage2_ir_bytes);
    assert_eq!(r.stage2_ir_bytes, r.stage3_ir_bytes);
    assert!(r.stage1_ir_bytes > 50_000);
    assert_eq!(r.stage1_ir_sha256, r.stage2_ir_sha256);
    assert_eq!(r.stage2_ir_sha256, r.stage3_ir_sha256);
    assert_eq!(r.stage1_ir_blake3, r.stage2_ir_blake3);
    assert_eq!(r.stage2_ir_blake3, r.stage3_ir_blake3);

    // Bit-exact native x86-64 ELF machine-code fixed point across Stage-2.o == Stage-3.o
    assert_eq!(r.stage2_obj_bytes, r.stage3_obj_bytes);
    assert!(r.stage2_obj_bytes > 10_000);
    assert_eq!(r.stage2_obj_sha256, r.stage3_obj_sha256);
    assert_eq!(r.stage2_obj_blake3, r.stage3_obj_blake3);

    // Sanity-check emitted LLVM 18 IR attributes from Stage-2
    let (ir, _) = boot.stage2.compile(noesisc_source()).unwrap();
    assert!(ir.contains("target triple = \"x86_64-pc-linux-gnu\""));
    assert!(ir.contains("define i64 @noesis_noesisc_compile("));
    assert!(ir.contains("ptr noalias readonly"));
    assert!(ir.contains("ptr noalias "));
    assert!(ir.contains("nounwind"));
}

// ============================================================================
// 3. Stage-2 Compiles & Executes Real User `.noe` Programs End-to-End
// ============================================================================

#[test]
fn stage2_compiles_and_executes_fibonacci_and_recursion() {
    let src = r#"!N2
fn fib_rec %0:u64 -> u64
  %1:bool = le %0 1
  if_cond %1
    ret %0
  end
  %2:u64 = sub %0 1
  %3:u64 = sub %0 2
  %4:u64 = call fib_rec %2
  %5:u64 = call fib_rec %3
  %6:u64 = add %4 %5
  ret %6
end

fn fib_iter %0:u64 -> u64
  var %1:u64 = 0
  var %2:u64 = 1
  var %3:u64 = 0
  while_lt %3 %0
    %4:u64 = add %1 %2
    set %1 = %2
    set %2 = %4
    %5:u64 = add %3 1
    set %3 = %5
  end
  ret %1
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_fib")
        .expect("Stage-2 failed to compile fib");

    unsafe {
        let fib_rec: unsafe extern "C" fn(u64) -> u64 = lib.sym("noesis_fib_rec").unwrap();
        let fib_iter: unsafe extern "C" fn(u64) -> u64 = lib.sym("noesis_fib_iter").unwrap();

        let (mut a, mut b) = (0u64, 1u64);
        for n in 0..=22u64 {
            assert_eq!(fib_rec(n), a, "fib_rec({n}) mismatch");
            assert_eq!(fib_iter(n), a, "fib_iter({n}) mismatch");
            let next = a + b;
            a = b;
            b = next;
        }
        assert_eq!(fib_iter(50), 12_586_269_025);
    }
}

#[test]
fn stage2_compiles_and_executes_slice_sum_max_and_signed_ops() {
    let src = r#"!N2
fn signed_stats %0:ro<i64> %1:mut<i64> -> i64
  %2:usize = len %0
  %3:usize = len %1
  guard <= 4 %3
  guard <= 1 %2
  %4:i64 = ld %0 0
  var %5:i64 = 0
  var %6:i64 = %4
  var %7:i64 = %4
  var %8:i64 = 0
  for_range %9 0 %2
    %10:i64 = ld %0 %9
    %11:i64 = add %5 %10
    set %5 = %11
    %12:i64 = max %6 %10
    set %6 = %12
    %13:i64 = min %7 %10
    set %7 = %13
    %14:i64 = abs %10
    %15:i64 = add %8 %14
    set %8 = %15
  end
  st %1 0 %5
  st %1 1 %6
  st %1 2 %7
  st %1 3 %8
  %16:i64 = div %5 3
  %17:i64 = rem %5 3
  %18:i64 = mul %16 3
  %19:i64 = add %18 %17
  ret %19
end

fn safe_div_zero %0:i64 %1:i64 -> i64
  %2:i64 = div %0 %1
  ret %2
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_signed_stats")
        .expect("Stage-2 failed to compile signed_stats");

    let data: [i64; 8] = [-42, 17, -100, 99, 0, -5, 13, 8];
    let mut stats = [0i64; 4];
    unsafe {
        let f: unsafe extern "C" fn(*const i64, usize, *mut i64, usize) -> i64 =
            lib.sym("noesis_signed_stats").unwrap();
        let div0: unsafe extern "C" fn(i64, i64) -> i64 = lib.sym("noesis_safe_div_zero").unwrap();
        let got = f(data.as_ptr(), data.len(), stats.as_mut_ptr(), stats.len());
        let sum: i64 = data.iter().sum();
        let mx: i64 = *data.iter().max().unwrap();
        let mn: i64 = *data.iter().min().unwrap();
        let abs_sum: i64 = data.iter().map(|x| x.abs()).sum();
        assert_eq!(got, sum);
        assert_eq!(stats, [sum, mx, mn, abs_sum]);
        assert_eq!(div0(-77, 0), 0);
        assert_eq!(div0(-77, 7), -11);
    }
}

#[test]
fn stage2_compiles_and_executes_json_delim_scan() {
    let src = r#"!N2
fn json_delim_scan %0:ro<u8> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u8 = ld %0 %3
    %5:bool = eq %4 123
    %6:bool = eq %4 125
    %7:bool = or %5 %6
    %8:bool = eq %4 58
    %9:bool = eq %4 44
    %10:bool = or %8 %9
    %11:bool = or %7 %10
    %12:u64 = sel %11 1 0
    yield %12
  ret %2
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_json_delim_scan")
        .expect("Stage-2 failed to compile json_delim_scan");

    unsafe {
        let f: unsafe extern "C" fn(*const u8, usize) -> u64 =
            lib.sym("noesis_json_delim_scan").unwrap();
        for len in [0usize, 1, 7, 63, 64, 65, 4096, 16_385] {
            let buf: Vec<u8> = (0..len)
                .map(|i| match i % 6 {
                    0 => b'{',
                    1 => b':',
                    2 => b',',
                    3 => b'}',
                    4 => b'"',
                    _ => b'a',
                })
                .collect();
            let expected = buf
                .iter()
                .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
                .count() as u64;
            assert_eq!(f(buf.as_ptr(), buf.len()), expected, "len={len}");
        }
    }
}

#[test]
fn stage2_compiles_and_executes_while_lt_binary_search() {
    let src = r#"!N2
fn lower_bound_one %0:ro<u64> %1:u64 -> u64
  %2:usize = len %0
  guard <= 1 %2
  var %3:usize = 0
  var %4:usize = %2
  while_lt 1 %4
    %5:usize = shr %4 1
    %6:usize = add %3 %5
    %7:u64 = ld %0 %6
    %8:bool = lt %7 %1
    %9:usize = sel %8 %6 %3
    %10:usize = sub %4 %5
    set %3 = %9
    set %4 = %10
  end
  %11:u64 = ld %0 %3
  %12:bool = lt %11 %1
  %13:u64 = sel %12 1 0
  %14:u64 = cast u64 %3
  %15:u64 = add %14 %13
  ret %15
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_bsearch")
        .expect("Stage-2 failed to compile binary search");

    let sorted: Vec<u64> = (0..257).map(|i| i * 3 + 5).collect();
    unsafe {
        let f: unsafe extern "C" fn(*const u64, usize, u64) -> u64 =
            lib.sym("noesis_lower_bound_one").unwrap();
        for q in [0u64, 5, 6, 8, 100, 386, 773, 774, 9999] {
            let expected = sorted.partition_point(|&x| x < q) as u64;
            assert_eq!(f(sorted.as_ptr(), sorted.len(), q), expected, "q={q}");
        }
    }
}

#[test]
fn stage2_compiles_and_executes_inplace_insertion_sort() {
    let src = r#"!N2
fn insertion_sort %0:mut<i64> -> void
  %1:usize = len %0
  guard <= 2 %1
  for_range %2 1 %1
    %3:i64 = ld %0 %2
    var %4:usize = %2
    while_lt 0 %4
      %5:usize = sub %4 1
      %6:i64 = ld %0 %5
      %7:bool = gt %6 %3
      if_cond %7
        st %0 %4 %6
        set %4 = %5
      else_br
        break_loop
      end
    end
    st %0 %4 %3
  end
  ret
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_sort")
        .expect("Stage-2 failed to compile insertion_sort");

    let mut arr = [
        42i64, -7, 19, 0, -100, 88, 3, 3, -7, 1024, -999, 15, 7, 1, 2,
    ];
    let mut expected = arr;
    expected.sort();
    unsafe {
        let f: unsafe extern "C" fn(*mut i64, usize) = lib.sym("noesis_insertion_sort").unwrap();
        f(arr.as_mut_ptr(), arr.len());
    }
    assert_eq!(arr, expected);
}

#[test]
fn stage2_compiles_and_executes_for_range_if_else_break_continue_and_bitwise() {
    let src = r#"!N2
fn control_bitwise_mix %0:ro<u64> %1:u64 -> u64
  %2:usize = len %0
  var %3:u64 = 0
  for_range %4 0 %2
    %5:u64 = ld %0 %4
    %6:bool = eq %5 %1
    if_cond %6
      break_loop
    end
    %7:u64 = rem %5 3
    %8:bool = eq %7 0
    if_cond %8
      continue_loop
    else_br
      %9:u64 = popcnt %5
      %10:u64 = shl %5 2
      %11:u64 = shr %5 1
      %12:u64 = xor %10 %11
      %13:u64 = not %9
      %14:u64 = and %13 63
      %15:u64 = add %12 %14
      %16:u64 = xor %3 %15
      set %3 = %16
    end
  end
  ret %3
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_ctrl_bit")
        .expect("Stage-2 failed to compile control_bitwise_mix");

    let data: [u64; 10] = [1, 3, 5, 6, 7, 11, 999, 13, 17, 19];
    let sentinel = 999u64;
    let mut expected = 0u64;
    for &x in &data {
        if x == sentinel {
            break;
        }
        if x % 3 == 0 {
            continue;
        }
        let pc = x.count_ones() as u64;
        let mix = ((x << 2) ^ (x >> 1)).wrapping_add((!pc) & 63);
        expected ^= mix;
    }
    unsafe {
        let f: unsafe extern "C" fn(*const u64, usize, u64) -> u64 =
            lib.sym("noesis_control_bitwise_mix").unwrap();
        assert_eq!(f(data.as_ptr(), data.len(), sentinel), expected);
    }
}

#[test]
fn stage2_compiles_and_executes_float_fma_polynomial_sel_and_cast() {
    let src = r#"!N2
fn horner_fma_f32 %0:ro<f32> %1:mut<f32> %2:f32 %3:f32 %4:f32 -> f64
  %5:usize = len %0
  %6:usize = len %1
  %7:usize = min %5 %6
  var %8:f64 = 0.0
  for_range %9 0 %7
    %10:f32 = ld %0 %9
    %11:f32 = fma %2 %10 %3
    %12:f32 = fma %11 %10 %4
    %13:f32 = fma %12 0.1 0.25
    %14:f32 = clamp %13 -10.0 10.0
    %15:bool = lt %14 0.0
    %16:f32 = abs %14
    %17:f32 = sel %15 %16 %14
    st %1 %9 %17
    %18:f64 = cast f64 %17
    %19:f64 = add %8 %18
    set %8 = %19
  end
  ret %8
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_float_fma")
        .expect("Stage-2 failed to compile horner_fma_f32");

    let xs = [-5.0f32, -1.5, 0.0, 2.25, 4.0, 12.0];
    let mut ys = [0.0f32; 6];
    let (a, b, c) = (1.5f32, -2.0f32, 0.75f32);
    let mut expected_sum = 0.0f64;
    let mut expected_ys = [0.0f32; 6];
    for (i, &x) in xs.iter().enumerate() {
        let p = a.mul_add(x, b).mul_add(x, c);
        let scaled = p.mul_add(0.1f32, 0.25f32).clamp(-10.0, 10.0).abs();
        expected_ys[i] = scaled;
        expected_sum += f64::from(scaled);
    }

    unsafe {
        let f: unsafe extern "C" fn(*const f32, usize, *mut f32, usize, f32, f32, f32) -> f64 =
            lib.sym("noesis_horner_fma_f32").unwrap();
        let got_sum = f(xs.as_ptr(), xs.len(), ys.as_mut_ptr(), ys.len(), a, b, c);
        assert!((got_sum - expected_sum).abs() < 1e-5, "got_sum={got_sum}");
        for i in 0..xs.len() {
            assert!(
                (ys[i] - expected_ys[i]).abs() < 1e-5,
                "ys[{i}]={} expected={}",
                ys[i],
                expected_ys[i]
            );
        }
    }
}

#[test]
fn stage2_compiles_and_executes_arena_alloc_mul_checked_and_guard_pow2() {
    let src = r#"!N2
fn fill_squares %0:mut<u64> -> void
  %1:usize = len %0
  for_range %2 0 %1
    %3:u64 = cast u64 %2
    %4:u64 = mul %3 %3
    st %0 %2 %4
  end
  ret
end

fn arena_grid_sum %0:usize %1:usize %2:arena -> u64
  guard_pow2 %1
  %3:usize = mul_checked %0 %1
  arena_alloc align(32) %4:mut<u64> %2 %3
  call fill_squares %4
  %5:u64 = reduce_add 0 %3 %6
    %7:u64 = ld %4 %6
    yield %7
  ret %5
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_arena_grid")
        .expect("Stage-2 failed to compile arena_grid_sum");

    let mut arena = vec![0u8; 4096];
    unsafe {
        let f: unsafe extern "C" fn(usize, usize, *mut u8, usize) -> u64 =
            lib.sym("noesis_arena_grid_sum").unwrap();
        // 3 * 8 = 24 elements -> sum_{k=0..23} k^2 = 23*24*47/6 = 4324
        assert_eq!(f(3, 8, arena.as_mut_ptr(), arena.len()), 4324);
        // Non-pow2 col count triggers guard_pow2 safe zero return
        assert_eq!(f(3, 6, arena.as_mut_ptr(), arena.len()), 0);
        // Arena too small triggers safe OOM zero return
        assert_eq!(f(3, 8, arena.as_mut_ptr(), 32), 0);
    }
}

#[test]
fn stage2_compiles_and_executes_subword_abi_and_bool_slices() {
    let src = r#"!N2
fn subword_mix %0:i8 %1:u16 %2:ro<bool> %3:mut<bool> -> i16
  %4:usize = len %2
  %5:usize = len %3
  %6:usize = min %4 %5
  var %7:i16 = 0
  for_range %8 0 %6
    %9:bool = ld %2 %8
    %10:bool = not %9
    st %3 %8 %10
    if_cond %9
      %11:i16 = add %7 1
      set %7 = %11
    end
  end
  %12:i16 = cast i16 %0
  %13:i16 = cast i16 %1
  %14:i16 = add %12 %13
  %15:i16 = add %14 %7
  ret %15
end
"#;
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(src, "user_subword_abi")
        .expect("Stage-2 failed to compile subword_mix");

    let inp = [true, false, true, true, false];
    let mut out = [false; 5];
    unsafe {
        let f: unsafe extern "C" fn(i8, u16, *const bool, usize, *mut bool, usize) -> i16 =
            lib.sym("noesis_subword_mix").unwrap();
        let got = f(
            -10i8,
            100u16,
            inp.as_ptr(),
            inp.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(got, -10 + 100 + 3);
        assert_eq!(out, [false, true, false, false, true]);
    }
}

// ============================================================================
// 4. Stage-2 Negative Error-Code Validation (-1, -2, -3, -4, -5)
// ============================================================================

#[test]
fn stage2_rejects_missing_n2_header() {
    let s2 = &shared_bootstrap().stage2;
    for bad in [
        "",
        "   \n// comment only\n",
        "!N1\nfn f -> void\nret\nend\n",
        "fn f -> void\nret\nend\n",
    ] {
        let (rc, _, _) = s2.compile_raw(bad.as_bytes(), 4096, DEFAULT_ARENA_CAPACITY);
        assert_eq!(rc, ERR_MISSING_HEADER, "expected -1 for `{bad}`");
    }
}

#[test]
fn stage2_rejects_syntax_and_unknown_opcodes() {
    let s2 = &shared_bootstrap().stage2;
    let cases = [
        // No functions
        "!N2\n// nothing\n",
        // Unknown opcode
        "!N2\nfn f %0:u64 -> u64\n  %1:u64 = bogus_op %0 1\n  ret %1\nend\n",
        // Unknown callee
        "!N2\nfn f %0:u64 -> u64\n  %1:u64 = call missing_fn %0\n  ret %1\nend\n",
        // `break_loop` outside any loop
        "!N2\nfn f -> void\n  break_loop\n  ret\nend\n",
        // `else_br` outside `if_cond`
        "!N2\nfn f -> void\n  else_br\n  ret\nend\n",
    ];
    for bad in cases {
        let (rc, _, _) = s2.compile_raw(bad.as_bytes(), 8192, DEFAULT_ARENA_CAPACITY);
        assert_eq!(rc, ERR_SYNTAX, "expected -2 for:\n{bad}");
    }
}

#[test]
fn stage2_rejects_undefined_duplicate_or_type_error_registers() {
    let s2 = &shared_bootstrap().stage2;
    let cases = [
        // Undefined register
        "!N2\nfn f %0:u64 -> u64\n  %1:u64 = add %0 %99\n  ret %1\nend\n",
        // Duplicate SSA register
        "!N2\nfn f %0:u64 -> u64\n  %1:u64 = add %0 1\n  %1:u64 = add %0 2\n  ret %1\nend\n",
        // `set` on immutable SSA register
        "!N2\nfn f %0:u64 -> u64\n  %1:u64 = add %0 1\n  set %1 = 2\n  ret %1\nend\n",
        // `st` on read-only slice
        "!N2\nfn f %0:ro<u8> -> void\n  st %0 0 1\n  ret\nend\n",
        // Type mismatch (`u64` used as `u32`)
        "!N2\nfn f %0:u64 -> u32\n  %1:u32 = add %0 1\n  ret %1\nend\n",
    ];
    for bad in cases {
        let (rc, _, _) = s2.compile_raw(bad.as_bytes(), 8192, DEFAULT_ARENA_CAPACITY);
        assert_eq!(rc, ERR_TYPE_OR_REG, "expected -3 for:\n{bad}");
    }
}

#[test]
fn stage2_rejects_output_buffer_overflow() {
    let s2 = &shared_bootstrap().stage2;
    let tiny_prog = "!N2\nfn id %0:u64 -> u64\n  ret %0\nend\n";
    let (rc, _, _) = s2.compile_raw(tiny_prog.as_bytes(), 64, DEFAULT_ARENA_CAPACITY);
    assert_eq!(
        rc, ERR_OUTPUT_OVERFLOW,
        "expected -4 on 64-byte output buffer"
    );
}

#[test]
fn stage2_rejects_unclosed_blocks() {
    let s2 = &shared_bootstrap().stage2;
    let cases = [
        "!N2\nfn f %0:u64 -> u64\n  ret %0\n",
        "!N2\nfn f %0:bool -> u64\n  if_cond %0\n    ret 1\nend\n",
        "!N2\nfn f %0:usize -> u64\n  for_range %1 0 %0\n    ret 1\nend\n",
        "!N2\nfn f %0:ro<u8> -> u64\n  %1:usize = len %0\n  %2:u64 = reduce_add 0 %1 %3\n    %4:u8 = ld %0 %3\n  ret %2\nend\n",
    ];
    for bad in cases {
        let (rc, _, _) = s2.compile_raw(bad.as_bytes(), 8192, DEFAULT_ARENA_CAPACITY);
        assert_eq!(rc, ERR_UNCLOSED_BLOCK, "expected -5 for:\n{bad}");
    }
}

// ============================================================================
// 5. Self-Compilation Performance & Determinism Across Repeated Invocations
// ============================================================================

#[test]
fn stage2_self_compilation_speed_budget() {
    let s2 = &shared_bootstrap().stage2;
    let src = noesisc_source();
    let mut best_us = u64::MAX;
    for _ in 0..5 {
        let (ir, us) = s2.compile(src).expect("Stage-2 self-compile failed");
        assert_eq!(ir.len(), shared_bootstrap().report.stage2_ir_bytes);
        best_us = best_us.min(us);
    }
    // Pure native Stage-2 self-compilation of the entire 10-module compiler must be < 50 ms
    assert!(
        best_us < 50_000,
        "Stage-2 self-compile too slow: {best_us} us (expected < 50,000 us)"
    );
}

#[test]
fn stage2_deterministic_across_repeated_invocations() {
    let boot = shared_bootstrap();
    let src = noesisc_source();
    let expected_sha = boot.report.stage2_ir_sha256;
    let expected_b3 = boot.report.stage2_ir_blake3;
    for run in 0..5 {
        let (ir, _) = boot
            .stage2
            .compile(src)
            .expect("repeated Stage-2 compile failed");
        assert_eq!(
            sha256(ir.as_bytes()),
            expected_sha,
            "SHA-256 drift on run {run}"
        );
        assert_eq!(
            blake3_256(ir.as_bytes()),
            expected_b3,
            "BLAKE3 drift on run {run}"
        );
    }
}

// ============================================================================
// 6. Stage-2 Compiles Flagship Repository `.noe` Benchmarks Verbatim!
// ============================================================================

#[test]
fn stage2_compiles_flagship_systems_kernels_noe_verbatim() {
    let src = std::fs::read_to_string("examples/sys/systems_kernels.noe")
        .expect("failed to read examples/sys/systems_kernels.noe");
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(&src, "flagship_systems_kernels")
        .expect("Stage-2 failed to compile examples/sys/systems_kernels.noe verbatim");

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
        ) -> f32 = lib.sym("noesis_soa_tick_filter").unwrap();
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

        // 2. json_delim_scan
        let fn_scan: unsafe extern "C" fn(*const u8, usize) -> u64 =
            lib.sym("noesis_json_delim_scan").unwrap();
        let chunk = br#"{"id":1,"tags":{"a":2,"b":3}}"#;
        assert_eq!(fn_scan(chunk.as_ptr(), chunk.len()), 10);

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
        ) = lib.sym("noesis_q8_batch_rerank").unwrap();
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
            lib.sym("noesis_branchless_lower_bound_batch").unwrap();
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
                queries.len(),
            ),
            expected
        );
    }
}

#[test]
fn stage2_compiles_flagship_json_parser_noe_verbatim() {
    let src = std::fs::read_to_string("examples/sys/json_parser.noe")
        .expect("failed to read examples/sys/json_parser.noe");
    let lib = shared_bootstrap()
        .stage2
        .compile_to_shared_lib(&src, "flagship_json_parser")
        .expect("Stage-2 failed to compile examples/sys/json_parser.noe verbatim");

    // Payload spanning > 64 bytes with escaped quotes and nested structural tokens inside strings
    let payload = br#"{"msg":"escaped \"{:}\" and \\\"[,]\\\"","nums":[1,2,3],"meta":{"ok":true,"arr":[4,5,6]}}"#;
    let mut expected_offsets = Vec::new();
    let mut in_str = false;
    let mut esc = false;
    for (idx, &b) in payload.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            expected_offsets.push(idx as u32);
        }
    }

    let mut tape = vec![0u32; payload.len()];
    unsafe {
        let fn_idx: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64 =
            lib.sym("noesis_json_structural_index").unwrap();
        let fn_cnt: unsafe extern "C" fn(*const u8, usize) -> u64 =
            lib.sym("noesis_json_structural_count").unwrap();
        let n_idx = fn_idx(
            payload.as_ptr(),
            payload.len(),
            tape.as_mut_ptr(),
            tape.len(),
        );
        let n_cnt = fn_cnt(payload.as_ptr(), payload.len());
        assert_eq!(n_idx as usize, expected_offsets.len());
        assert_eq!(n_cnt as usize, expected_offsets.len());
        assert_eq!(&tape[..n_idx as usize], expected_offsets.as_slice());
    }
}
