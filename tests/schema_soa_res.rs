use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use noesis::sys::{
    check_source_report, compile_shared_lib, emit_native_sources, parse_sys_noe,
    render_sys_lens_report, verify_sys_module,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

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

fn tmp_so_path(tag: &str) -> PathBuf {
    PathBuf::from(format!(
        "/tmp/libnoesis_schema_soa_res_{tag}_{}.so",
        std::process::id()
    ))
}

#[test]
fn native_soa_ro_tick_filter_zero_bounds_checks() {
    let src = "\
!N2
schema Tick
  ts:u64
  price:f32
  qty:f32
  flags:u32
end

fn tick_notional_filter %0:soa_ro<Tick> %1:u64 %2:f32 -> f32
  %3:usize = len %0
  col_ro %4:ro<u64> %0 ts
  col_ro %5:ro<f32> %0 price
  col_ro %6:ro<f32> %0 qty
  col_ro %7:ro<u32> %0 flags
  %8:f32 = reduce_add 0.0 %3 %9
    %10:u64 = ld %4 %9
    %11:f32 = ld %5 %9
    %12:f32 = ld %6 %9
    %13:u32 = ld %7 %9
    %14:u32 = and %13 1
    %15:bool = ne %14 0
    %16:bool = ge %10 %1
    %17:bool = and %15 %16
    %18:f32 = fma %11 %12 %2
    %19:f32 = sel %17 %18 0.0
    yield %19
  ret %8
end
";

    let module = parse_sys_noe(src).expect("soa_ro Tick module must parse");
    assert_eq!(module.schemas.len(), 1);
    assert_eq!(module.schemas[0].name, "Tick");
    assert_eq!(module.schemas[0].fields.len(), 4);

    let cert = verify_sys_module(&module).expect("soa_ro Tick module must pass prover with 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 4);
    assert_eq!(cert.functions[0].soa_projections, 4);

    let report = render_sys_lens_report(&module).expect("lens report must render");
    assert!(report.contains("SoA Schemas Declared        : 1"));
    assert!(report.contains("soa_cols=4"));

    let so_path = tmp_so_path("soa_ro_tick");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("soa_ro Tick .so must compile");

    // Verify exact C ABI signature with one `__restrict` pointer per column + single shared length
    assert!(
        artifacts.c_source.contains(
            "float noesis_tick_notional_filter(const uint64_t * __restrict r0_ts_ptr, const float * __restrict r0_price_ptr, const float * __restrict r0_qty_ptr, const uint32_t * __restrict r0_flags_ptr, size_t r0_len, uint64_t r1, float r2)"
        ),
        "unexpected C prototype:\n{}",
        artifacts.c_source
    );
    assert!(
        artifacts.rust_ffi.contains(
            "pub fn tick_notional_filter(r0_ts: &[u64], r0_price: &[f32], r0_qty: &[f32], r0_flags: &[u32], r1: u64, r2: f32) -> f32"
        ),
        "unexpected Rust FFI:\n{}",
        artifacts.rust_ffi
    );
    assert!(artifacts
        .rust_ffi
        .contains("assert_eq!(r0_price.len(), r0_len"));

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_tick_notional_filter").unwrap();
        let func: unsafe extern "C" fn(
            *const u64,
            *const f32,
            *const f32,
            *const u32,
            usize,
            u64,
            f32,
        ) -> f32 = std::mem::transmute(dlsym(handle, sym.as_ptr()));

        let ts = [100_u64, 250, 300, 450, 500];
        let prices = [10.0_f32, 20.0, 15.0, 30.0, 40.0];
        let qtys = [2.0_f32, 3.0, 4.0, 1.0, 5.0];
        let flags = [1_u32, 0, 3, 1, 2]; // active (bit 0 set): idx 0, 2, 3; ts >= 200: idx 2, 3
        let min_ts = 200_u64;
        let bias = -2.5_f32;

        // idx 2: 15*4 - 2.5 = 57.5; idx 3: 30*1 - 2.5 = 27.5 => total 85.0
        let got = func(
            ts.as_ptr(),
            prices.as_ptr(),
            qtys.as_ptr(),
            flags.as_ptr(),
            ts.len(),
            min_ts,
            bias,
        );
        assert!((got - 85.0).abs() < 1e-4, "expected 85.0, got {got}");

        // Empty table safely returns 0.0
        let empty = func(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            0,
            1.0,
        );
        assert_eq!(empty, 0.0);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_soa_mut_particle_disjoint_columns_and_scoped_reborrow() {
    let src = "\
!N2
schema Particle
  x:f32
  vx:f32
  mass:f32
end

fn sum_positions %0:soa_ro<Particle> -> f32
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
    // Simultaneously project TWO disjoint mutable columns (`x`, `vx`) and one read-only (`mass`)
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
  // Lexical scope above released column borrows on `%0`, so passing `%0` as `soa_ro` is valid!
  %15:f32 = call sum_positions %0
  ret %15
end
";

    let module = parse_sys_noe(src).expect("soa_mut Particle module must parse");
    let cert = verify_sys_module(&module).expect("soa_mut Particle module must pass prover 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 6);
    assert_eq!(cert.functions[0].soa_projections, 1);
    assert_eq!(cert.functions[1].soa_projections, 3);

    let so_path = tmp_so_path("soa_mut_particle");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("soa_mut Particle .so must compile");
    assert!(artifacts.c_source.contains(
        "float noesis_step_particles(float * __restrict r0_x_ptr, float * __restrict r0_vx_ptr, float * __restrict r0_mass_ptr, size_t r0_len, float r1, float r2)"
    ));

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_step_particles").unwrap();
        let func: unsafe extern "C" fn(*mut f32, *mut f32, *mut f32, usize, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));

        let mut x = [1.0_f32, 2.0, 3.0, 4.0];
        let mut vx = [0.5_f32, -1.0, 2.0, 0.0];
        let mut mass = [2.0_f32, 4.0, 1.0, 5.0];
        let dt = 0.5_f32;
        let force = 10.0_f32;

        let mut exp_x = x;
        let mut exp_vx = vx;
        for i in 0..x.len() {
            let accel = force / mass[i];
            exp_vx[i] += accel * dt;
            exp_x[i] += exp_vx[i] * dt;
        }
        let exp_sum: f32 = exp_x.iter().sum();

        let got_sum = func(
            x.as_mut_ptr(),
            vx.as_mut_ptr(),
            mass.as_mut_ptr(),
            x.len(),
            dt,
            force,
        );

        for i in 0..x.len() {
            assert!((x[i] - exp_x[i]).abs() < 1e-5, "x[{i}] mismatch");
            assert!((vx[i] - exp_vx[i]).abs() < 1e-5, "vx[{i}] mismatch");
        }
        assert!((got_sum - exp_sum).abs() < 1e-4, "sum mismatch");

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_res_pipeline_ok_err_try_ret_is_ok_and_unwrap() {
    let src = "\
!N2
fn checked_load_nonzero %0:ro<u64> %1:usize -> res<u64, u32>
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

fn sum_two_checked %0:ro<u64> %1:usize %2:usize -> res<u64, u32>
  %3:res<u64, u32> = call checked_load_nonzero %0 %1
  try_ret %4:u64 %3
  %5:res<u64, u32> = call checked_load_nonzero %0 %2
  try_ret %6:u64 %5
  %7:u64 = add %4 %6
  %8:res<u64, u32> = ok %7
  ret %8
end

fn ratio_checked %0:ro<u64> %1:usize %2:usize -> res<f32, u32>
  %3:res<u64, u32> = call checked_load_nonzero %0 %1
  try_ret %4:u64 %3
  %5:res<u64, u32> = call checked_load_nonzero %0 %2
  try_ret %6:u64 %5
  %7:f32 = cast f32 %4
  %8:f32 = cast f32 %6
  %9:f32 = div %7 %8
  %10:res<f32, u32> = ok %9
  ret %10
end

fn recover_or_encode_err %0:res<u64, u32> %1:u64 -> u64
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
";

    let module = parse_sys_noe(src).expect("res pipeline module must parse");
    let cert = verify_sys_module(&module).expect("res pipeline module must pass prover");
    assert_eq!(cert.functions.len(), 4);
    assert_eq!(cert.total_eliminated_bounds_checks(), 1);

    let so_path = tmp_so_path("res_pipeline");
    let artifacts =
        compile_shared_lib(&module, "noesis", &so_path).expect("res pipeline .so must compile");

    assert!(artifacts
        .c_header
        .contains("typedef struct { bool is_ok; uint64_t ok; uint32_t err; } noesis_res_u64_u32;"));
    assert!(artifacts
        .c_header
        .contains("typedef struct { bool is_ok; float ok; uint32_t err; } noesis_res_f32_u32;"));
    assert!(artifacts
        .rust_ffi
        .contains("pub fn sum_two_checked(r0: &[u64], r1: usize, r2: usize) -> Result<u64, u32>"));
    assert!(artifacts
        .rust_ffi
        .contains("pub fn ratio_checked(r0: &[u64], r1: usize, r2: usize) -> Result<f32, u32>"));
    assert!(artifacts
        .rust_ffi
        .contains("pub fn recover_or_encode_err(r0: Result<u64, u32>, r1: u64) -> u64"));

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym_sum = CString::new("noesis_sum_two_checked").unwrap();
        let fn_sum: unsafe extern "C" fn(*const u64, usize, usize, usize) -> CResU64U32 =
            std::mem::transmute(dlsym(handle, sym_sum.as_ptr()));

        let sym_ratio = CString::new("noesis_ratio_checked").unwrap();
        let fn_ratio: unsafe extern "C" fn(*const u64, usize, usize, usize) -> CResF32U32 =
            std::mem::transmute(dlsym(handle, sym_ratio.as_ptr()));

        let sym_rec = CString::new("noesis_recover_or_encode_err").unwrap();
        let fn_rec: unsafe extern "C" fn(CResU64U32, u64) -> u64 =
            std::mem::transmute(dlsym(handle, sym_rec.as_ptr()));

        let data = [30_u64, 0, 12, 6];

        // 1. Both ok
        let r_ok = fn_sum(data.as_ptr(), data.len(), 0, 2);
        assert_eq!(
            r_ok,
            CResU64U32 {
                is_ok: true,
                ok: 42,
                err: 0
            }
        );

        // 2. First arg OOB -> err 101 propagated by `try_ret`
        let r_oob = fn_sum(data.as_ptr(), data.len(), 99, 2);
        assert_eq!(
            r_oob,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 101
            }
        );

        // 3. Second arg zero -> err 102 propagated by `try_ret`
        let r_zero = fn_sum(data.as_ptr(), data.len(), 0, 1);
        assert_eq!(
            r_zero,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 102
            }
        );

        // 4. Cross-Ok-type `try_ret` (`res<u64, u32>` inside `-> res<f32, u32>`)
        let ratio_ok = fn_ratio(data.as_ptr(), data.len(), 0, 3);
        assert!(ratio_ok.is_ok);
        assert!((ratio_ok.ok - 5.0).abs() < 1e-6);
        assert_eq!(ratio_ok.err, 0);

        let ratio_err = fn_ratio(data.as_ptr(), data.len(), 0, 1);
        assert!(!ratio_err.is_ok);
        assert_eq!(ratio_err.err, 102);

        // 5. `is_ok`, `unwrap_ok`, `unwrap_err`
        assert_eq!(fn_rec(r_ok, 1000), 42);
        assert_eq!(fn_rec(r_oob, 1000), 1101);
        assert_eq!(fn_rec(r_zero, 1000), 1102);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn generated_safe_rust_ffi_for_soa_and_res_compiles_with_rustc() {
    let src = "\
!N2
schema Order
  id:u64
  px:f32
end

fn process_orders %0:soa_ro<Order> %1:soa_mut<Order> %2:res<u64, u32> -> res<f32, i32>
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = min %3 %4
  col_ro %6:ro<f32> %0 px
  col_mut %7:mut<f32> %1 px
  for_range %8 0 %5
    %9:f32 = ld %6 %8
    st %7 %8 %9
  end
  %10:bool = is_ok %2
  if_cond %10
    %11:res<f32, i32> = ok 1.0
    ret %11
  end
  %12:res<f32, i32> = err -7
  ret %12
end
";
    let module = parse_sys_noe(src).expect("combined module must parse");
    let artifacts = emit_native_sources(&module, "noesis").expect("emit_native_sources must pass");

    let rs_path = PathBuf::from(format!(
        "/tmp/noesis_gen_ffi_check_{}.rs",
        std::process::id()
    ));
    let rlib_path = rs_path.with_extension("rlib");
    fs::write(&rs_path, &artifacts.rust_ffi).expect("write temp rust_ffi");

    let out = Command::new("rustc")
        .args([
            "--crate-type=lib",
            "--edition=2024",
            "-D",
            "warnings",
            "--crate-name=noesis_ffi_smoke",
        ])
        .arg(&rs_path)
        .arg("-o")
        .arg(&rlib_path)
        .output()
        .expect("rustc must run");

    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&rlib_path);

    assert!(
        out.status.success(),
        "generated Safe Rust FFI failed to compile with `-D warnings`:\n{}\n--- source ---\n{}",
        String::from_utf8_lossy(&out.stderr),
        artifacts.rust_ffi
    );
}

#[test]
fn prover_rejects_soa_same_column_aliasing() {
    // 1. `col_mut` + `col_mut` on the same field
    let bad_mut_mut = "\
!N2
schema Particle
  x:f32
  vx:f32
end

fn bad_mut_mut %0:soa_mut<Particle> -> void
  col_mut %1:mut<f32> %0 x
  col_mut %2:mut<f32> %0 x
  ret
end
";
    let m1 = parse_sys_noe(bad_mut_mut).expect("syntax is valid");
    let e1 = verify_sys_module(&m1).expect_err("must reject col_mut + col_mut on same field");
    assert!(
        e1.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e1}"
    );
    let r1 = check_source_report("bad_mut_mut.noe", bad_mut_mut);
    assert_eq!(r1.diagnostics[0].code, "E3002");

    // 2. `col_mut` + `col_ro` on the same field
    let bad_mut_ro = "\
!N2
schema Particle
  x:f32
  vx:f32
end

fn bad_mut_ro %0:soa_mut<Particle> -> void
  col_mut %1:mut<f32> %0 x
  col_ro %2:ro<f32> %0 x
  ret
end
";
    let m2 = parse_sys_noe(bad_mut_ro).expect("syntax is valid");
    let e2 = verify_sys_module(&m2).expect_err("must reject col_mut + col_ro on same field");
    assert!(
        e2.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e2}"
    );

    // 3. `col_ro` + `col_mut` on the same field
    let bad_ro_mut = "\
!N2
schema Particle
  x:f32
  vx:f32
end

fn bad_ro_mut %0:soa_mut<Particle> -> void
  col_ro %1:ro<f32> %0 x
  col_mut %2:mut<f32> %0 x
  ret
end
";
    let m3 = parse_sys_noe(bad_ro_mut).expect("syntax is valid");
    let e3 = verify_sys_module(&m3).expect_err("must reject col_ro + col_mut on same field");
    assert!(
        e3.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e3}"
    );

    // 4. Outer `col_mut` + inner loop `col_ro` on the same field
    let bad_nested = "\
!N2
schema Particle
  x:f32
end

fn bad_nested %0:soa_mut<Particle> -> void
  %1:usize = len %0
  col_mut %2:mut<f32> %0 x
  for_range %3 0 %1
    col_ro %4:ro<f32> %0 x
  end
  ret
end
";
    let m4 = parse_sys_noe(bad_nested).expect("syntax is valid");
    let e4 = verify_sys_module(&m4).expect_err("must reject inner col_ro aliasing outer col_mut");
    assert!(
        e4.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e4}"
    );

    // 5. Passing `soa_mut` table to `call` while a column is actively projected
    let bad_call_alias = "\
!N2
schema Particle
  x:f32
end

fn helper %0:soa_ro<Particle> -> f32
  ret 0.0
end

fn bad_call %0:soa_mut<Particle> -> f32
  col_mut %1:mut<f32> %0 x
  %2:f32 = call helper %0
  ret %2
end
";
    let m5 = parse_sys_noe(bad_call_alias).expect("syntax is valid");
    let e5 = verify_sys_module(&m5).expect_err("must reject passing table while col_mut is active");
    assert!(
        e5.to_string().contains("LINEAR ALIAS VIOLATION"),
        "unexpected error: {e5}"
    );
}

#[test]
fn prover_rejects_col_mut_on_soa_ro_and_invalid_schema_projections() {
    // 1. `col_mut` on `soa_ro`
    let bad_ro = "\
!N2
schema Tick
  price:f32
end

fn bad_col_mut %0:soa_ro<Tick> -> void
  col_mut %1:mut<f32> %0 price
  ret
end
";
    let m1 = parse_sys_noe(bad_ro).expect("syntax is valid");
    let e1 = verify_sys_module(&m1).expect_err("must reject col_mut on soa_ro");
    assert!(
        e1.to_string().contains("read-only"),
        "unexpected error: {e1}"
    );
    let r1 = check_source_report("bad_col_mut.noe", bad_ro);
    assert_eq!(r1.diagnostics[0].code, "E3004");

    // 2. Column type mismatch
    let bad_field_ty = "\
!N2
schema Tick
  price:f32
end

fn bad_ty %0:soa_ro<Tick> -> void
  col_ro %1:ro<u64> %0 price
  ret
end
";
    let m2 = parse_sys_noe(bad_field_ty).expect("syntax is valid");
    let e2 = verify_sys_module(&m2).expect_err("must reject mismatched field projection type");
    assert!(
        e2.to_string().contains("has type `f32`"),
        "unexpected error: {e2}"
    );

    // 3. Unknown field name
    let bad_field = "\
!N2
schema Tick
  price:f32
end

fn bad_field %0:soa_ro<Tick> -> void
  col_ro %1:ro<f32> %0 volume
  ret
end
";
    let m3 = parse_sys_noe(bad_field).expect("syntax is valid");
    let e3 = verify_sys_module(&m3).expect_err("must reject unknown field");
    assert!(
        e3.to_string().contains("has no field `volume`"),
        "unexpected error: {e3}"
    );

    // 4. Undefined schema in param
    let bad_schema = "\
!N2
fn bad_schema %0:soa_ro<Missing> -> void
  ret
end
";
    let m4 = parse_sys_noe(bad_schema).expect("syntax is valid");
    let e4 = verify_sys_module(&m4).expect_err("must reject undefined schema");
    assert!(
        e4.to_string().contains("undefined schema `Missing`"),
        "unexpected error: {e4}"
    );
}

#[test]
fn prover_rejects_invalid_try_ret_and_res_type_mismatches() {
    // 1. `try_ret` with mismatched error type `E`
    let bad_err_ty = "\
!N2
fn bad_try_err %0:res<u64, i32> -> res<u64, u32>
  try_ret %1:u64 %0
  %2:res<u64, u32> = ok %1
  ret %2
end
";
    let m1 = parse_sys_noe(bad_err_ty).expect("syntax is valid");
    let e1 = verify_sys_module(&m1).expect_err("must reject try_ret with mismatched error type E");
    assert!(
        e1.to_string().contains("error type mismatch"),
        "unexpected error: {e1}"
    );

    // 2. `try_ret` inside non-`res` scalar function
    let bad_non_res_fn = "\
!N2
fn bad_try_scalar %0:res<u64, u32> -> u64
  try_ret %1:u64 %0
  ret %1
end
";
    let m2 = parse_sys_noe(bad_non_res_fn).expect("syntax is valid");
    let e2 = verify_sys_module(&m2).expect_err("must reject try_ret inside non-res function");
    assert!(
        e2.to_string().contains("returning `res<_, E>`"),
        "unexpected error: {e2}"
    );

    // 3. `try_ret` inside `void` function
    let bad_void_fn = "\
!N2
fn bad_try_void %0:res<u64, u32> -> void
  try_ret %1:u64 %0
  ret
end
";
    let m3 = parse_sys_noe(bad_void_fn).expect("syntax is valid");
    assert!(
        verify_sys_module(&m3).is_err(),
        "must reject try_ret inside void function"
    );

    // 4. `try_ret` target ok type mismatch
    let bad_ok_ty = "\
!N2
fn bad_try_ok %0:res<u64, u32> -> res<f32, u32>
  try_ret %1:f32 %0
  %2:res<f32, u32> = ok %1
  ret %2
end
";
    let m4 = parse_sys_noe(bad_ok_ty).expect("syntax is valid");
    let e4 = verify_sys_module(&m4).expect_err("must reject try_ret with mismatched ok type");
    assert!(
        e4.to_string().contains("yields ok type `u64`"),
        "unexpected error: {e4}"
    );

    // 5. `unwrap_ok` on non-`res` register
    let bad_unwrap = "\
!N2
fn bad_unwrap %0:u64 -> u64
  %1:u64 = unwrap_ok %0
  ret %1
end
";
    let m5 = parse_sys_noe(bad_unwrap).expect("syntax is valid");
    assert!(
        verify_sys_module(&m5).is_err(),
        "must reject unwrap_ok on non-res register"
    );

    // 6. `try_ret` forbidden inside `reduce_*`
    let bad_reduce_try = "\
!N2
fn bad_reduce %0:res<u64, u32> -> res<u64, u32>
  %1:u64 = reduce_add 0 4 %2
    try_ret %3:u64 %0
    yield %3
  %4:res<u64, u32> = ok %1
  ret %4
end
";
    assert!(
        parse_sys_noe(bad_reduce_try).is_err(),
        "parser must reject try_ret inside reduce_*"
    );
}

#[test]
fn native_soa_mut_with_split_mut_and_res_guard_var_sel() {
    // Tests:
    // 1. `col_mut` + `split_mut` combined with simultaneous `col_mut` on another column
    // 2. `guard <=` inside `-> res<u64,u32>` (also tests no-space `res<u64,u32>` syntax!)
    // 3. `var`/`set`/`sel` over `res<u64, u32>` values
    let src = "\
!N2
schema Pair
  a:u64
  b:u64
end

fn split_col_and_accum %0:soa_mut<Pair> %1:usize -> res<u64,u32>
  %2:usize = len %0
  guard <= 1 %2
  col_mut %3:mut<u64> %0 a
  col_mut %4:mut<u64> %0 b
  split_mut %3 %1 -> %5 %6
  %7:usize = len %5
  %8:usize = len %6
  for_range %9 0 %7
    %10:u64 = ld %5 %9
    %11:u64 = add %10 100
    st %5 %9 %11
  end
  for_range %12 0 %8
    %13:u64 = ld %6 %12
    %14:u64 = add %13 200
    st %6 %12 %14
  end
  for_range %15 0 %2
    %16:u64 = ld %4 %15
    %17:u64 = mul %16 2
    st %4 %15 %17
  end
  %18:u64 = ld %4 0
  %19:res<u64, u32> = ok %18
  %20:res<u64, u32> = err 77
  %21:bool = gt %18 0
  %22:res<u64, u32> = sel %21 %19 %20
  var %23:res<u64, u32> = %20
  set %23 = %22
  ret %23
end
";
    let module = parse_sys_noe(src).expect("combined module must parse");
    let cert = verify_sys_module(&module).expect("combined module must pass prover 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 7);
    assert_eq!(cert.functions[0].soa_projections, 2);
    assert_eq!(cert.functions[0].slice_splits, 1);

    let so_path = tmp_so_path("soa_split_res");
    compile_shared_lib(&module, "noesis", &so_path).expect("combined .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_split_col_and_accum").unwrap();
        let func: unsafe extern "C" fn(*mut u64, *mut u64, usize, usize) -> CResU64U32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));

        let mut a = [1_u64, 2, 3, 4];
        let mut b = [5_u64, 6, 7, 8];
        let r = func(a.as_mut_ptr(), b.as_mut_ptr(), a.len(), 2);
        assert_eq!(a, [101, 102, 203, 204]);
        assert_eq!(b, [10, 12, 14, 16]);
        assert_eq!(
            r,
            CResU64U32 {
                is_ok: true,
                ok: 10,
                err: 0
            }
        );

        // `b[0] == 0` picks `err 77` via `sel` + `var`/`set`
        let mut a2 = [1_u64];
        let mut b2 = [0_u64];
        let r_err = func(a2.as_mut_ptr(), b2.as_mut_ptr(), a2.len(), 1);
        assert_eq!(
            r_err,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 77
            }
        );

        // Empty table trips `guard <= 1 %2` and safely returns `err(0)`
        let r_guard = func(std::ptr::null_mut(), std::ptr::null_mut(), 0, 0);
        assert_eq!(
            r_guard,
            CResU64U32 {
                is_ok: false,
                ok: 0,
                err: 0
            }
        );

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);

    // Also reject malformed schema declarations at parse time
    let empty_schema = "!N2\nschema Empty\nend\nfn f -> void\n  ret\nend\n";
    assert!(parse_sys_noe(empty_schema).is_err());

    let dup_field = "!N2\nschema Dup\n  x:f32\n  x:u64\nend\nfn f -> void\n  ret\nend\n";
    assert!(parse_sys_noe(dup_field).is_err());

    let dup_schema =
        "!N2\nschema S\n  x:f32\nend\nschema S\n  y:f32\nend\nfn f -> void\n  ret\nend\n";
    assert!(parse_sys_noe(dup_schema).is_err());
}
