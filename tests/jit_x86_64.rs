use std::fmt::Write as _;
use std::time::Instant;

use noesis::jit::{JitArg, JitError, JitModule};
use noesis::nir::lower_n2_module;
use noesis::nir::opt::{optimize_nir_module, OptConfig};
use noesis::sec_std::crypto::sha256;
use noesis::selfhost::{noesisc_source, DEFAULT_ARENA_CAPACITY, DEFAULT_OUTPUT_CAPACITY};
use noesis::sys::{parse_sys_noe, verify_sys_module};

const EXPECTED_NOESISC_IR_SHA256: &str =
    "2bec98163d3b4e43de88f45ee8ede6e272866fcbb08b92d083c46d782fa29c4b";

fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn compile_n2_jit(src: &str) -> JitModule {
    let sys_mod = parse_sys_noe(src).expect("parse_sys_noe failed");
    verify_sys_module(&sys_mod).expect("verify_sys_module failed");
    let nir = lower_n2_module(&sys_mod).expect("lower_n2_module failed");
    JitModule::compile(&nir).expect("JitModule::compile failed")
}

// ============================================================================
// 1. Zero-LLVM Stage-0 Bootstrap Host Parity on 10-Module `noesisc_source()`
// ============================================================================

#[test]
fn jit_stage0_compiles_and_executes_noesisc_selfhost_bit_exact() {
    let src = noesisc_source();

    let t_front = Instant::now();
    let sys_mod = parse_sys_noe(src).expect("parse_sys_noe(noesisc_source) failed");
    verify_sys_module(&sys_mod).expect("verify_sys_module(noesisc_source) failed");
    let nir = lower_n2_module(&sys_mod).expect("lower_n2_module(noesisc_source) failed");
    let frontend_ms = t_front.elapsed().as_secs_f64() * 1000.0;

    let jit = JitModule::compile(&nir).expect("JitModule::compile(noesisc) failed");
    assert_eq!(jit.function_names().len(), 48);

    // Inspect largest function and highest stack-arg pressure in noesisc (e.g., emit_call_instr).
    let mut max_fn_code = 0usize;
    let mut max_fn_name = "";
    let mut max_stk_args = 0usize;
    let mut max_stk_name = "";
    for name in jit.function_names() {
        let meta = jit.function_meta(name).unwrap();
        if meta.code_size > max_fn_code {
            max_fn_code = meta.code_size;
            max_fn_name = name;
        }
        if meta.abi.stack_arg_bytes > max_stk_args {
            max_stk_args = meta.abi.stack_arg_bytes;
            max_stk_name = name;
        }
    }
    assert!(
        max_stk_args >= 64,
        "expected noesisc to exercise heavy stack args (>= 64B), got {max_stk_args}B in {max_stk_name}"
    );

    // 1. Execute `noesisc_compile` on a small test `!N2` program via `call_i64`.
    let mini = r#"!N2
fn add_one %0:i64 -> i64
  %1:i64 = add %0 1
  ret %1
end
"#;
    let mut out_mini = vec![0u8; 64 * 1024];
    let mut arena_mini = vec![0u8; DEFAULT_ARENA_CAPACITY];
    let n_mini = jit
        .call_i64(
            "noesisc_compile",
            &[
                JitArg::ro_slice(mini.as_bytes()),
                JitArg::mut_slice(&mut out_mini),
                JitArg::arena(&mut arena_mini),
            ],
        )
        .expect("call_i64(noesisc_compile, mini) failed");
    assert!(
        n_mini > 0,
        "expected positive IR length for mini, got {n_mini}"
    );
    let mini_ir = std::str::from_utf8(&out_mini[..n_mini as usize]).expect("mini IR valid UTF-8");
    assert!(mini_ir.contains("define i64 @noesis_add_one("));

    // 2. Execute `noesisc_compile` on `noesisc_source()` (5,555 lines) via `call_i64`.
    let mut out = vec![0u8; DEFAULT_OUTPUT_CAPACITY];
    let mut arena = vec![0u8; DEFAULT_ARENA_CAPACITY];
    let t_exec = Instant::now();
    let n = jit
        .call_i64(
            "noesisc_compile",
            &[
                JitArg::ro_slice(src.as_bytes()),
                JitArg::mut_slice(&mut out),
                JitArg::arena(&mut arena),
            ],
        )
        .expect("call_i64(noesisc_compile, noesisc_source) failed");
    let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
    assert!(n > 0, "noesisc_compile returned error code {n}");
    let ir_bytes = &out[..n as usize];
    let hash = sha256_hex(ir_bytes);

    eprintln!(
        "[JIT Stage-0] frontend={frontend_ms:.2}ms jit_compile={}us ({:.2}ms) code={}B \
         max_fn={max_fn_name}({max_fn_code}B) max_stk={max_stk_name}({max_stk_args}B) \
         exec={exec_ms:.2}ms ir={}B sha256={hash}",
        jit.compile_time_us(),
        jit.compile_time_us() as f64 / 1000.0,
        jit.code_bytes(),
        ir_bytes.len()
    );

    assert_eq!(
        hash, EXPECTED_NOESISC_IR_SHA256,
        "JIT Stage-0 emitted LLVM IR SHA-256 mismatch!"
    );

    // 3. Execute via safe direct C-ABI helper `call_compiler_entry`.
    let mut out_direct = vec![0u8; DEFAULT_OUTPUT_CAPACITY];
    let mut arena_direct = vec![0u8; DEFAULT_ARENA_CAPACITY];
    let n_direct = jit
        .call_compiler_entry(
            "noesisc_compile",
            src.as_bytes(),
            &mut out_direct,
            &mut arena_direct,
        )
        .expect("call_compiler_entry failed");
    assert_eq!(n_direct, n);
    assert_eq!(&out_direct[..n_direct as usize], ir_bytes);

    // 4. Execute via raw `fn_ptr` C-ABI pointer.
    let raw_ptr = jit
        .fn_ptr("noesisc_compile")
        .expect("fn_ptr(noesisc_compile) must exist");
    let mut out_raw = vec![0u8; DEFAULT_OUTPUT_CAPACITY];
    let mut arena_raw = vec![0u8; DEFAULT_ARENA_CAPACITY];
    let n_raw = unsafe {
        let f: unsafe extern "C" fn(*const u8, usize, *mut u8, usize, *mut u8, usize) -> i64 =
            std::mem::transmute(raw_ptr);
        f(
            src.as_ptr(),
            src.len(),
            out_raw.as_mut_ptr(),
            out_raw.len(),
            arena_raw.as_mut_ptr(),
            arena_raw.len(),
        )
    };
    assert_eq!(n_raw, n);
    assert_eq!(&out_raw[..n_raw as usize], ir_bytes);

    // 5. Verify NIR-optimized `noesisc_source()` also compiles & executes bit-exact via JIT!
    let (opt_nir, _report) = optimize_nir_module(&nir, &OptConfig::default())
        .expect("optimize_nir_module(noesisc) failed");
    let opt_jit = JitModule::compile(&opt_nir).expect("JitModule::compile(opt_nir) failed");
    let mut out_opt = vec![0u8; DEFAULT_OUTPUT_CAPACITY];
    let mut arena_opt = vec![0u8; DEFAULT_ARENA_CAPACITY];
    let n_opt = opt_jit
        .call_compiler_entry(
            "noesisc_compile",
            src.as_bytes(),
            &mut out_opt,
            &mut arena_opt,
        )
        .expect("opt_jit.call_compiler_entry failed");
    assert_eq!(n_opt, n);
    assert_eq!(
        sha256_hex(&out_opt[..n_opt as usize]),
        EXPECTED_NOESISC_IR_SHA256
    );
}

// ============================================================================
// 2. Heavy Stack Args (> 24 SysV Args => `[rsp+disp32]` / `[rbp+disp32]`)
//    & Split Arena Across `R9` + `[rsp+0]`
// ============================================================================

#[test]
fn jit_stage0_many_stack_args_disp32_and_split_slice_arena() {
    // `callee_many` has:
    //   5 u64 args -> RDI, RSI, RDX, RCX, R8 (5 GP regs)
    //   1 arena    -> ptr in R9, len on [rsp + 0] (split across reg + stack!)
    //   10 ro<u8>  -> 20 more GP words on stack ([rsp + 8 .. rsp + 160], > 128B => disp32!)
    //   1 u64 tail -> [rsp + 168]
    // Total: 27 SysV integer arguments (21 stack qwords = 168B stack args)!
    let src = r#"!N2
fn callee_many %0:u64 %1:u64 %2:u64 %3:u64 %4:u64 %5:arena %6:ro<u8> %7:ro<u8> %8:ro<u8> %9:ro<u8> %10:ro<u8> %11:ro<u8> %12:ro<u8> %13:ro<u8> %14:ro<u8> %15:ro<u8> %16:u64 -> u64
  arena_alloc align(64) %17:mut<u64> %5 4
  %18:usize = len %6
  %19:usize = len %7
  %20:usize = len %8
  %21:usize = len %9
  %22:usize = len %10
  %23:usize = len %11
  %24:usize = len %12
  %25:usize = len %13
  %26:usize = len %14
  %27:usize = len %15
  guard <= 1 %18
  guard <= 1 %19
  guard <= 1 %20
  guard <= 1 %21
  guard <= 1 %22
  guard <= 1 %23
  guard <= 1 %24
  guard <= 1 %25
  guard <= 1 %26
  guard <= 1 %27
  %28:u8 = ld %6 0
  %29:u8 = ld %7 0
  %30:u8 = ld %8 0
  %31:u8 = ld %9 0
  %32:u8 = ld %10 0
  %33:u8 = ld %11 0
  %34:u8 = ld %12 0
  %35:u8 = ld %13 0
  %36:u8 = ld %14 0
  %37:u8 = ld %15 0
  %38:u64 = add %0 %1
  %39:u64 = add %38 %2
  %40:u64 = add %39 %3
  %41:u64 = add %40 %4
  %42:u64 = add %41 %16
  %43:u64 = cast u64 %28
  %44:u64 = cast u64 %29
  %45:u64 = cast u64 %30
  %46:u64 = cast u64 %31
  %47:u64 = cast u64 %32
  %48:u64 = cast u64 %33
  %49:u64 = cast u64 %34
  %50:u64 = cast u64 %35
  %51:u64 = cast u64 %36
  %52:u64 = cast u64 %37
  %53:u64 = add %42 %43
  %54:u64 = add %53 %44
  %55:u64 = add %54 %45
  %56:u64 = add %55 %46
  %57:u64 = add %56 %47
  %58:u64 = add %57 %48
  %59:u64 = add %58 %49
  %60:u64 = add %59 %50
  %61:u64 = add %60 %51
  %62:u64 = add %61 %52
  st %17 0 %62
  %63:u64 = ld %17 0
  %64:u64 = cast u64 %27
  %65:u64 = add %63 %64
  ret %65
end

fn caller_driver %0:ro<u8> %1:arena -> u64
  arena_alloc align(64) %2:mut<u8> %1 128
  %3:usize = len %0
  guard <= 1 %3
  %4:u64 = call callee_many 10 20 30 40 50 %1 %0 %0 %0 %0 %0 %0 %0 %0 %0 %0 777
  ret %4
end
"#;

    let jit = compile_n2_jit(src);
    let meta = jit.function_meta("callee_many").unwrap();
    assert_eq!(meta.abi.stack_arg_bytes, 22 * 8);

    let mut arena = vec![0u8; 4096];
    let buf: Vec<u8> = vec![7, 1, 2, 3, 4];
    // Expected: 10+20+30+40+50 + 777 + 10*7 + len(buf)=5 = 150 + 777 + 70 + 5 = 1002
    let got_internal = jit
        .call_u64(
            "caller_driver",
            &[JitArg::ro_slice(&buf), JitArg::arena(&mut arena)],
        )
        .expect("caller_driver failed");
    assert_eq!(got_internal, 1002);

    // Also test calling `callee_many` directly through the dynamic trampoline!
    let s: Vec<Vec<u8>> = (1u8..=10).map(|i| vec![i, 99, 100]).collect();
    let mut arena2 = vec![0u8; 4096];
    let got_dyn = jit
        .call_u64(
            "callee_many",
            &[
                JitArg::U64(1),
                JitArg::U64(2),
                JitArg::U64(3),
                JitArg::U64(4),
                JitArg::U64(5),
                JitArg::arena(&mut arena2),
                JitArg::ro_slice(&s[0]),
                JitArg::ro_slice(&s[1]),
                JitArg::ro_slice(&s[2]),
                JitArg::ro_slice(&s[3]),
                JitArg::ro_slice(&s[4]),
                JitArg::ro_slice(&s[5]),
                JitArg::ro_slice(&s[6]),
                JitArg::ro_slice(&s[7]),
                JitArg::ro_slice(&s[8]),
                JitArg::ro_slice(&s[9]),
                JitArg::U64(1000),
            ],
        )
        .expect("direct call_u64(callee_many) failed");
    // Expected: (1+2+3+4+5) + 1000 + (1+..+10=55) + len(s[9])=3 = 1073
    assert_eq!(got_dyn, 1073);
}

// ============================================================================
// 3. Large Stack Frames (`disp32`) & Long Branches (> 40 KB code distance!)
// ============================================================================

#[test]
fn jit_stage0_large_stack_frame_and_long_branches_over_32kb() {
    // Build a valid `!N2` function whose `if_cond` body emits > 40 KB of x86_64 code
    // and allocates > 16 KB of stack frame (`> 2000` SSA values).
    let mut src = String::from("!N2\nfn long_branch %0:u64 %1:bool -> u64\n  var %2:u64 = %0\n");
    src.push_str("  if_cond %1\n");
    let steps = 1500usize;
    for r in (3usize..).take(steps) {
        let _ = writeln!(&mut src, "    %{r}:u64 = add %2 1");
        let _ = writeln!(&mut src, "    set %2 = %{r}");
    }
    src.push_str("  end\n  ret %2\nend\n");

    let jit = compile_n2_jit(&src);
    let meta = jit.function_meta("long_branch").unwrap();
    assert!(
        meta.code_size > 36_000,
        "expected > 36 KB single-function code to exercise >32KB jcc rel32, got {}B",
        meta.code_size
    );

    // Branch NOT taken (skips over > 36 KB of machine code via long jcc rel32!)
    assert_eq!(
        jit.call_u64("long_branch", &[JitArg::U64(42), JitArg::Bool(false)])
            .unwrap(),
        42
    );
    // Branch taken (executes all 1,500 sequential SSA values across > 12 KB stack frame!)
    assert_eq!(
        jit.call_u64("long_branch", &[JitArg::U64(42), JitArg::Bool(true)])
            .unwrap(),
        42 + steps as u64
    );
}

// ============================================================================
// 4. Signed/Unsigned Casts, Div/Rem Zero-Guard, Subword Loads/Stores & i128 FMA
// ============================================================================

#[test]
fn jit_stage0_signed_unsigned_casts_div_rem_subword_and_float_casts() {
    let src = r#"!N2
fn subword_roundtrip %0:mut<u8> %1:mut<u16> %2:mut<u32> %3:mut<i8> %4:mut<i16> %5:mut<i32> -> i64
  %6:usize = len %0
  %7:usize = len %1
  %8:usize = len %2
  %9:usize = len %3
  %10:usize = len %4
  %11:usize = len %5
  guard <= 2 %6
  guard <= 2 %7
  guard <= 2 %8
  guard <= 2 %9
  guard <= 2 %10
  guard <= 2 %11

  st %0 0 250
  st %1 0 65000
  st %2 0 4000000000
  st %3 0 -100
  st %4 0 -30000
  st %5 0 -2000000000

  %12:u8 = ld %0 0
  %13:u16 = ld %1 0
  %14:u32 = ld %2 0
  %15:i8 = ld %3 0
  %16:i16 = ld %4 0
  %17:i32 = ld %5 0

  %18:i64 = cast i64 %12
  %19:i64 = cast i64 %13
  %20:i64 = cast i64 %14
  %21:i64 = cast i64 %15
  %22:i64 = cast i64 %16
  %23:i64 = cast i64 %17

  %24:i64 = add %18 %19
  %25:i64 = add %24 %20
  %26:i64 = add %25 %21
  %27:i64 = add %26 %22
  %28:i64 = add %27 %23
  ret %28
end

fn div_rem_edge %0:i64 %1:i64 -> i64
  %2:i64 = div %0 %1
  %3:i64 = rem %0 %1
  %4:i64 = add %2 %3
  ret %4
end

fn float_cast_fma %0:u64 %1:f64 %2:f64 -> u64
  %3:f64 = cast f64 %0
  %4:f64 = fma %3 %1 %2
  %5:u64 = cast u64 %4
  ret %5
end

fn i128_mul_add %0:i128 %1:i128 %2:i128 -> i128
  %3:i128 = mul %0 %1
  %4:i128 = add %3 %2
  ret %4
end
"#;

    let jit = compile_n2_jit(src);

    let mut b_u8 = [0u8; 2];
    let mut b_u16 = [0u16; 2];
    let mut b_u32 = [0u32; 2];
    let mut b_i8 = [0i8; 2];
    let mut b_i16 = [0i16; 2];
    let mut b_i32 = [0i32; 2];
    let got = jit
        .call_i64(
            "subword_roundtrip",
            &[
                JitArg::mut_slice(&mut b_u8),
                JitArg::mut_slice(&mut b_u16),
                JitArg::mut_slice(&mut b_u32),
                JitArg::mut_slice(&mut b_i8),
                JitArg::mut_slice(&mut b_i16),
                JitArg::mut_slice(&mut b_i32),
            ],
        )
        .unwrap();
    let expected: i64 = 250 + 65_000 + 4_000_000_000 - 100 - 30_000 - 2_000_000_000;
    assert_eq!(got, expected);
    assert_eq!(b_u8[0], 250);
    assert_eq!(b_u16[0], 65_000);
    assert_eq!(b_u32[0], 4_000_000_000);
    assert_eq!(b_i8[0], -100);
    assert_eq!(b_i16[0], -30_000);
    assert_eq!(b_i32[0], -2_000_000_000);

    // Zero-guarded div/rem and i64::MIN / -1 overflow guard
    assert_eq!(
        jit.call_i64("div_rem_edge", &[JitArg::I64(-123), JitArg::I64(0)])
            .unwrap(),
        0
    );
    assert_eq!(
        jit.call_i64("div_rem_edge", &[JitArg::I64(i64::MIN), JitArg::I64(-1)])
            .unwrap(),
        i64::MIN
    );

    // Large unsigned u64 (>= 2^63) -> f64 -> fma -> u64 roundtrip
    let big_u64 = (1u64 << 63) + 1024;
    let got_f = jit
        .call_u64(
            "float_cast_fma",
            &[JitArg::U64(big_u64), JitArg::F64(1.0), JitArg::F64(0.0)],
        )
        .unwrap();
    assert_eq!(got_f, (big_u64 as f64) as u64);

    // 128-bit integer mul + add
    let a: i128 = 1_000_000_000_000_000_000;
    let b: i128 = -3_000_000_000_000_000_000;
    let c: i128 = 42;
    let v = jit
        .call_dynamic(
            "i128_mul_add",
            &[JitArg::I128(a), JitArg::I128(b), JitArg::I128(c)],
        )
        .unwrap();
    assert_eq!(v, noesis::jit::JitValue::I128(a * b + c));
}

// ============================================================================
// 5. Nested `break_loop` / `continue_loop` & Multi-Table `arena_alloc`
// ============================================================================

#[test]
fn jit_stage0_nested_break_continue_and_multi_arena_alloc() {
    let src = r#"!N2
fn nested_loops_and_arena %0:arena %1:usize -> u64
  arena_alloc align(64) %2:mut<u8> %0 64
  arena_alloc align(16) %3:mut<u16> %0 32
  arena_alloc align(32) %4:mut<u32> %0 16
  arena_alloc align(64) %5:mut<u64> %0 16
  var %6:u64 = 0
  for_range %7 0 %1
    %8:usize = rem %7 2
    %9:bool = eq %8 1
    if_cond %9
      continue_loop
    end
    var %10:usize = 0
    while_lt %10 10
      %11:usize = add %10 1
      set %10 = %11
      %12:bool = eq %10 3
      if_cond %12
        continue_loop
      end
      %13:bool = eq %10 7
      if_cond %13
        break_loop
      end
      %14:u64 = cast u64 %10
      %15:u64 = add %6 %14
      set %6 = %15
    end
    %16:bool = eq %7 6
    if_cond %16
      break_loop
    end
  end
  st %2 0 11
  st %3 0 22
  st %4 0 33
  st %5 0 %6
  %17:u8 = ld %2 0
  %18:u16 = ld %3 0
  %19:u32 = ld %4 0
  %20:u64 = ld %5 0
  %21:u64 = cast u64 %17
  %22:u64 = cast u64 %18
  %23:u64 = cast u64 %19
  %24:u64 = add %20 %21
  %25:u64 = add %24 %22
  %26:u64 = add %25 %23
  ret %26
end
"#;

    let jit = compile_n2_jit(src);
    let mut arena = vec![0u8; 4096];
    // Even outer i in 0..20 stopping at i==6 => i in {0, 2, 4, 6} (4 iterations).
    // Inner loop adds 1+2+4+5+6 = 18 per outer iteration => 4 * 18 = 72.
    // Plus 11 + 22 + 33 = 66 => 138.
    let got = jit
        .call_u64(
            "nested_loops_and_arena",
            &[JitArg::arena(&mut arena), JitArg::Usize(20)],
        )
        .unwrap();
    assert_eq!(got, 138);

    // Too-small arena must trigger safe OOM guard returning 0 (no crash/UB!)
    let mut tiny_arena = vec![0u8; 32];
    let got_oom = jit
        .call_u64(
            "nested_loops_and_arena",
            &[JitArg::arena(&mut tiny_arena), JitArg::Usize(20)],
        )
        .unwrap();
    assert_eq!(got_oom, 0);
}

// ============================================================================
// 6. `fn_ptr` & `call_compiler_entry` Safety / ABI Validation
// ============================================================================

#[test]
fn jit_stage0_fn_ptr_and_compiler_entry_abi_validation() {
    let src = r#"!N2
fn wrong_sig %0:u64 -> u64
  ret %0
end
"#;
    let jit = compile_n2_jit(src);
    assert!(jit.fn_ptr("wrong_sig").is_some());
    assert!(jit.fn_ptr("does_not_exist").is_none());

    let mut out = [0u8; 64];
    let mut arena = [0u8; 64];
    assert!(matches!(
        jit.call_compiler_entry("wrong_sig", b"hi", &mut out, &mut arena),
        Err(JitError::AbiMismatch(_))
    ));
    assert!(matches!(
        jit.call_compiler_entry("missing", b"hi", &mut out, &mut arena),
        Err(JitError::FunctionNotFound(_))
    ));
}
