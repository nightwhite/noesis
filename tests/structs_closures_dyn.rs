use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::sys::{
    compile_frontend_to_sys, compile_frontend_to_sys_with_cfg, compile_frontend_with_cfg,
    compile_shared_lib, lower_frontend_source, lower_frontend_source_with_cfg, CfgEnv,
    FrontendErrorKind, MemoryModuleLoader,
};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

fn unique_tmp_so(tag: &str) -> PathBuf {
    let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(format!(
        "/tmp/libnoesis_m4_pr7_{tag}_{}_{id}.so",
        std::process::id()
    ))
}

// ============================================================================
// 1. Compile-Time `cfg(...)` Conditional Compilation Tests
// ============================================================================

#[test]
fn native_cfg_os_arch_feature_and_negation_branching() {
    let src = r#"
!N2
cfg os=linux
  const OS_CODE:i32 = 100
cfg_else
  const OS_CODE:i32 = 200
end

cfg arch=x86_64
  fn arch_tag -> i32
    ret 64
  end
cfg_else
  fn arch_tag -> i32
    ret 32
  end
end

cfg feature=avx512
  const SIMD_BONUS:i32 = 512
cfg_else
  const SIMD_BONUS:i32 = 128
end

fn compute_cfg_score %x:i32 -> i32
  %a:i32 = call arch_tag
  var %acc:i32 = %x
  %t1:i32 = add %acc OS_CODE
  %t2:i32 = add %t1 %a
  %t3:i32 = add %t2 SIMD_BONUS
  set %acc = %t3
  cfg not feature=legacy_mode
    %t4:i32 = add %acc 7
    set %acc = %t4
  cfg_else
    %t5:i32 = sub %acc 999
    set %acc = %t5
  end
  cfg all(os=linux, feature=avx512)
    %t6:i32 = add %acc 1000
    set %acc = %t6
  end
  cfg any(arch=aarch64, feature=extra_bump)
    %t7:i32 = add %acc 50
    set %acc = %t7
  end
  ret %acc
end
"#;

    // Host default sanity check.
    let host = CfgEnv::host();
    assert_eq!(host.os, std::env::consts::OS);
    assert_eq!(host.arch, std::env::consts::ARCH);
    assert!(host.features.is_empty());

    // Profile 1: linux + x86_64 + avx512 -> OS(100) + ARCH(64) + SIMD(512) + not legacy(7) + all(1000) = 1683
    let cfg_linux_avx = CfgEnv::new("linux", "x86_64").with_feature("avx512");
    let (mod1, _) = compile_frontend_to_sys_with_cfg(src, &cfg_linux_avx)
        .expect("linux+x86_64+avx512 cfg must compile");
    let so1 = unique_tmp_so("cfg_linux_avx");
    compile_shared_lib(&mod1, "noesis", &so1).expect("compile so1");

    // Profile 2: macos + aarch64 + legacy_mode -> OS(200) + ARCH(32) + SIMD(128) + legacy(-999) + any(50) = -589
    let cfg_macos_arm = CfgEnv::new("macos", "aarch64").with_feature("legacy_mode");
    let (mod2, _) = compile_frontend_to_sys_with_cfg(src, &cfg_macos_arm)
        .expect("macos+aarch64+legacy_mode cfg must compile");
    let so2 = unique_tmp_so("cfg_macos_arm");
    compile_shared_lib(&mod2, "noesis", &so2).expect("compile so2");

    unsafe {
        let p1 = CString::new(so1.to_str().unwrap()).unwrap();
        let h1 = dlopen(p1.as_ptr(), RTLD_NOW);
        assert!(!h1.is_null(), "dlopen so1 failed");
        let s1 = CString::new("noesis_compute_cfg_score").unwrap();
        let f1: unsafe extern "C" fn(i32) -> i32 = std::mem::transmute(dlsym(h1, s1.as_ptr()));
        assert_eq!(f1(10), 1693);
        dlclose(h1);

        let p2 = CString::new(so2.to_str().unwrap()).unwrap();
        let h2 = dlopen(p2.as_ptr(), RTLD_NOW);
        assert!(!h2.is_null(), "dlopen so2 failed");
        let s2 = CString::new("noesis_compute_cfg_score").unwrap();
        let f2: unsafe extern "C" fn(i32) -> i32 = std::mem::transmute(dlsym(h2, s2.as_ptr()));
        assert_eq!(f2(10), -579);
        dlclose(h2);
    }
    let _ = fs::remove_file(&so1);
    let _ = fs::remove_file(&so2);

    // Also verify inactive `cfg` blocks strip `use` imports so missing excluded modules are never loaded.
    let loader = MemoryModuleLoader::new();
    let cfg_use_src = r#"
!N2
cfg os=nonexistent_os
  use nonexistent_platform_mod secret_fn
end
fn ok_fn %0:i32 -> i32
  ret %0
end
"#;
    let lowered = lower_frontend_source_with_cfg(cfg_use_src, &loader, &cfg_linux_avx)
        .expect("inactive cfg `use` must be stripped before module loading");
    assert!(lowered.contains("fn ok_fn"));
}

#[test]
fn cfg_rejects_invalid_predicates_stray_else_and_unclosed_blocks() {
    let cases = [
        (
            "unknown key",
            "!N2\ncfg bogus=1\nfn f -> i32\n  ret 1\nend\nend\n",
        ),
        (
            "empty predicate",
            "!N2\ncfg\nfn f -> i32\n  ret 1\nend\nend\n",
        ),
        ("stray cfg_else", "!N2\ncfg_else\nfn f -> i32\n  ret 1\nend\n"),
        (
            "duplicate cfg_else",
            "!N2\ncfg os=linux\nfn a -> i32\n  ret 1\nend\ncfg_else\nfn b -> i32\n  ret 2\nend\ncfg_else\nfn c -> i32\n  ret 3\nend\nend\n",
        ),
        (
            "unclosed cfg",
            "!N2\ncfg os=linux\nfn a -> i32\n  ret 1\nend\n",
        ),
    ];

    for (label, src) in cases {
        let err =
            lower_frontend_source(src).expect_err(&format!("expected CfgError for case `{label}`"));
        assert_eq!(
            err.kind,
            FrontendErrorKind::CfgError,
            "wrong error kind for `{label}`: {err}"
        );
    }
}

// ============================================================================
// 2. Static `.rodata` Constants, Tables & Byte Strings Tests
// ============================================================================

#[test]
fn native_rodata_scalar_const_const_table_and_const_bytes_lookup() {
    let src = r#"
!N2
const PI:f64 = 3.141592653589793
pub const SCALE:f32 = 2.5
const_table LUT:f32 = [1.0, 2.0, 4.0, 8.0]
const_bytes MSG = "hello\nworld"
const_table BIG:i32 = [
  10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
  20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
  30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
  40, 41, 42, 43, 44, 45, 46, 47, 48, 49
]

fn circle_area %r:f64 -> f64
  %rr:f64 = mul %r %r
  %a:f64 = mul PI %rr
  ret %a
end

fn lut_static_and_dynamic %idx:usize -> f32
  %c2:f32 = const_ld LUT 2
  %dyn:f32 = const_ld LUT %idx
  %sum:f32 = add %c2 %dyn
  %scaled:f32 = mul %sum SCALE
  ret %scaled
end

fn msg_checksum -> u64
  %n:usize = const_len MSG
  var %acc:u64 = 0
  for_range %i 0 %n
    %b:u8 = const_ld MSG %i
    %bu:u64 = cast u64 %b
    %next:u64 = add %acc %bu
    set %acc = %next
  end
  ret %acc
end

fn big_lookup %idx:usize -> i32
  %v:i32 = const_ld BIG %idx
  ret %v
end
"#;

    let (sys_mod, _) =
        compile_frontend_to_sys(src).expect("rodata const/table/bytes module must compile");
    let so_path = unique_tmp_so("rodata_consts");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let s_area = CString::new("noesis_circle_area").unwrap();
        let f_area: unsafe extern "C" fn(f64) -> f64 =
            std::mem::transmute(dlsym(handle, s_area.as_ptr()));
        assert!((f_area(2.0) - 4.0 * std::f64::consts::PI).abs() < 1e-6);

        let s_lut = CString::new("noesis_lut_static_and_dynamic").unwrap();
        let f_lut: unsafe extern "C" fn(usize) -> f32 =
            std::mem::transmute(dlsym(handle, s_lut.as_ptr()));
        // (LUT[2]=4.0 + LUT[0]=1.0) * 2.5 = 12.5
        assert!((f_lut(0) - 12.5).abs() < 1e-5);
        // (LUT[2]=4.0 + LUT[3]=8.0) * 2.5 = 30.0
        assert!((f_lut(3) - 30.0).abs() < 1e-5);

        let s_msg = CString::new("noesis_msg_checksum").unwrap();
        let f_msg: unsafe extern "C" fn() -> u64 =
            std::mem::transmute(dlsym(handle, s_msg.as_ptr()));
        let expected_sum: u64 = b"hello\nworld".iter().map(|&b| u64::from(b)).sum();
        assert_eq!(f_msg(), expected_sum);

        let s_big = CString::new("noesis_big_lookup").unwrap();
        let f_big: unsafe extern "C" fn(usize) -> i32 =
            std::mem::transmute(dlsym(handle, s_big.as_ptr()));
        for i in 0..40usize {
            assert_eq!(f_big(i), 10 + i as i32);
        }

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn rodata_const_rejects_oob_type_mismatch_and_invalid_literals() {
    let cases = [
        (
            "const_ld literal OOB",
            "!N2\nconst_table LUT:f32 = [1.0, 2.0, 4.0, 8.0]\nfn f -> f32\n  %v:f32 = const_ld LUT 4\n  ret %v\nend\n",
        ),
        (
            "const_ld negative OOB",
            "!N2\nconst_table LUT:f32 = [1.0, 2.0]\nfn f -> f32\n  %v:f32 = const_ld LUT -1\n  ret %v\nend\n",
        ),
        (
            "const_ld tracked constant register OOB",
            "!N2\nconst_bytes MSG = \"hi\"\nfn f -> u8\n  %k:usize = const 2\n  %b:u8 = const_ld MSG %k\n  ret %b\nend\n",
        ),
        (
            "const_ld destination type mismatch",
            "!N2\nconst_table LUT:f32 = [1.0, 2.0]\nfn f -> i32\n  %v:i32 = const_ld LUT 0\n  ret %v\nend\n",
        ),
        (
            "const_len non-usize destination",
            "!N2\nconst_bytes MSG = \"abc\"\nfn f -> i32\n  %n:i32 = const_len MSG\n  ret %n\nend\n",
        ),
        (
            "bare table used as scalar",
            "!N2\nconst_table LUT:f32 = [1.0, 2.0]\nfn f -> f32\n  %x:f32 = const LUT\n  ret %x\nend\n",
        ),
        (
            "invalid scalar const literal",
            "!N2\nconst BAD:i32 = 3.14\nfn f -> i32\n  ret BAD\nend\n",
        ),
    ];

    for (label, src) in cases {
        let err =
            lower_frontend_source(src).expect_err(&format!("expected ConstError for `{label}`"));
        assert_eq!(
            err.kind,
            FrontendErrorKind::ConstError,
            "wrong error kind for `{label}`: {err}"
        );
    }
}

// ============================================================================
// 3. Nested Value Structs & Fixed Arrays `[T; N]` Tests
// ============================================================================

#[test]
fn native_nested_value_structs_field_get_set_and_by_value_pass_return() {
    let src = r#"
!N2
pub struct Vec2
  x:f32
  y:f32
end

pub struct Rect
  min:Vec2
  max:Vec2
end

fn make_vec2 %x:f32 %y:f32 -> Vec2
  %v:Vec2 = struct_make Vec2 %x %y
  ret %v
end

fn clamp_origin %v:Vec2 -> Vec2
  %x:f32 = field_get %v x
  %neg:bool = lt %x 0.0
  if_cond %neg
    %z:Vec2 = struct_make Vec2 0.0 0.0
    ret %z
  end
  ret %v
end

fn translate_rect %r:Rect %dx:f32 %dy:f32 -> Rect
  %x0:f32 = field_get %r min.x
  %y0:f32 = field_get %r min.y
  %x1:f32 = field_get %r max.x
  %y1:f32 = field_get %r max.y
  %nx0:f32 = add %x0 %dx
  %ny0:f32 = add %y0 %dy
  %nx1:f32 = add %x1 %dx
  %ny1:f32 = add %y1 %dy
  %r1:Rect = field_set %r min.x %nx0
  %r2:Rect = field_set %r1 min.y %ny0
  %r3:Rect = field_set %r2 max.x %nx1
  %r4:Rect = field_set %r3 max.y %ny1
  ret %r4
end

fn rect_area %r:Rect -> f32
  %x0:f32 = field_get %r min.x
  %y0:f32 = field_get %r min.y
  %x1:f32 = field_get %r max.x
  %y1:f32 = field_get %r max.y
  %w:f32 = sub %x1 %x0
  %h:f32 = sub %y1 %y0
  %area:f32 = mul %w %h
  ret %area
end

fn run_rect_pipeline %x0:f32 %y0:f32 %x1:f32 %y1:f32 %dx:f32 -> f32
  %p0:Vec2 = call make_vec2 %x0 %y0
  %p0_clamped:Vec2 = call clamp_origin %p0
  %p1:Vec2 = call make_vec2 %x1 %y1
  var %r:Rect = struct_make Rect %p0_clamped %p1
  %moved:Rect = call translate_rect %r %dx 2.0
  set %r = %moved
  %mx:f32 = field_get %r max.x
  %area:f32 = call rect_area %r
  %res:f32 = add %area %mx
  ret %res
end
"#;

    let (sys_mod, _) =
        compile_frontend_to_sys(src).expect("nested struct pass/return module must compile");
    let so_path = unique_tmp_so("nested_structs");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_run_rect_pipeline").unwrap();
        let func: unsafe extern "C" fn(f32, f32, f32, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        // Case 1: p0 = (1, 2) -> unclamped; p1 = (5, 8); translate by (+3, +2) -> min=(4,4), max=(8,10);
        // area = 4*6 = 24, max.x = 8 -> 32.0
        assert!((func(1.0, 2.0, 5.0, 8.0, 3.0) - 32.0).abs() < 1e-5);
        // Case 2: p0 = (-5, 9) -> clamped to (0, 0); p1 = (4, 5); translate by (+2, +2) -> min=(2,2), max=(6,7);
        // area = 4*5 = 20, max.x = 6 -> 26.0
        assert!((func(-5.0, 9.0, 4.0, 5.0, 2.0) - 26.0).abs() < 1e-5);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_fixed_arrays_mat2_nested_arrays_static_and_dynamic_indexing() {
    let src = r#"
!N2
const MAT_LEN:usize = 4

struct Mat2
  cells:[f32; MAT_LEN]
end

struct Vec2
  x:f32
  y:f32
end

fn mat2_mul %a:Mat2 %b:Mat2 -> Mat2
  %ac:[f32; 4] = field_get %a cells
  %bc:[f32; 4] = field_get %b cells
  %a00:f32 = arr_get %ac 0
  %a01:f32 = arr_get %ac 1
  %a10:f32 = arr_get %ac 2
  %a11:f32 = arr_get %ac 3
  %b00:f32 = arr_get %bc 0
  %b01:f32 = arr_get %bc 1
  %b10:f32 = arr_get %bc 2
  %b11:f32 = arr_get %bc 3

  %p0:f32 = mul %a00 %b00
  %p1:f32 = mul %a01 %b10
  %c00:f32 = add %p0 %p1

  %q0:f32 = mul %a00 %b01
  %q1:f32 = mul %a01 %b11
  %c01:f32 = add %q0 %q1

  %r0:f32 = mul %a10 %b00
  %r1:f32 = mul %a11 %b10
  %c10:f32 = add %r0 %r1

  %s0:f32 = mul %a10 %b01
  %s1:f32 = mul %a11 %b11
  %c11:f32 = add %s0 %s1

  %out_arr:[f32; 4] = arr_make [f32; 4] %c00 %c01 %c10 %c11
  %res:Mat2 = struct_make Mat2 %out_arr
  ret %res
end

fn mat2_mul_and_pick %idx:usize -> f32
  %aa:[f32; 4] = arr_make [f32; 4] 1.0 2.0 3.0 4.0
  %bb:[f32; 4] = arr_make [f32; 4] 5.0 6.0 7.0 8.0
  %ma:Mat2 = struct_make Mat2 %aa
  %mb:Mat2 = struct_make Mat2 %bb
  %mc:Mat2 = call mat2_mul %ma %mb
  %cc:[f32; 4] = field_get %mc cells
  %v:f32 = arr_get %cc %idx
  ret %v
end

fn arr_dynamic_update_and_sum %pos:usize %new_val:f32 -> f32
  var %arr:[f32; 4] = arr_make [f32; 4] 1.0 2.0 3.0 4.0
  set %arr = arr_set %arr %pos %new_val
  %sum:f32 = reduce_add 0.0 4 %i
    %e:f32 = arr_get %arr %i
    yield %e
  ret %sum
end

fn array_of_structs_sum %idx:usize -> f32
  %v0:Vec2 = struct_make Vec2 1.0 10.0
  %v1:Vec2 = struct_make Vec2 2.0 20.0
  %v2:Vec2 = struct_make Vec2 3.0 30.0
  %pts:[Vec2; 3] = arr_make [Vec2; 3] %v0 %v1 %v2
  %picked:Vec2 = arr_get %pts %idx
  %px:f32 = field_get %picked x
  %py:f32 = field_get %picked y
  %r:f32 = add %px %py
  ret %r
end
"#;

    let (sys_mod, _) =
        compile_frontend_to_sys(src).expect("fixed array + Mat2 module must compile");
    let so_path = unique_tmp_so("fixed_arrays");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let s_mul = CString::new("noesis_mat2_mul_and_pick").unwrap();
        let f_mul: unsafe extern "C" fn(usize) -> f32 =
            std::mem::transmute(dlsym(handle, s_mul.as_ptr()));
        // [[1,2],[3,4]] * [[5,6],[7,8]] = [[19, 22], [43, 50]]
        assert!((f_mul(0) - 19.0).abs() < 1e-5);
        assert!((f_mul(1) - 22.0).abs() < 1e-5);
        assert!((f_mul(2) - 43.0).abs() < 1e-5);
        assert!((f_mul(3) - 50.0).abs() < 1e-5);

        let s_upd = CString::new("noesis_arr_dynamic_update_and_sum").unwrap();
        let f_upd: unsafe extern "C" fn(usize, f32) -> f32 =
            std::mem::transmute(dlsym(handle, s_upd.as_ptr()));
        // [1, 2, 100, 4] -> 107.0
        assert!((f_upd(2, 100.0) - 107.0).abs() < 1e-5);

        let s_aos = CString::new("noesis_array_of_structs_sum").unwrap();
        let f_aos: unsafe extern "C" fn(usize) -> f32 =
            std::mem::transmute(dlsym(handle, s_aos.as_ptr()));
        assert!((f_aos(0) - 11.0).abs() < 1e-5);
        assert!((f_aos(1) - 22.0).abs() < 1e-5);
        assert!((f_aos(2) - 33.0).abs() < 1e-5);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_struct_containing_enum_and_enum_with_struct_payload() {
    let src = r#"
!N2
struct Vec2
  x:f32
  y:f32
end

enum OpKind
  Add(f32)
  Scale(f32, f32)
  Zero
end

struct Node
  id:u32
  op:OpKind
end

enum Shape
  Circle(f32)
  Box(Vec2)
  Empty
end

fn make_node %id:u32 %mode:u32 %v:f32 -> Node
  var %k:OpKind = enum_make OpKind::Zero
  %is1:bool = eq %mode 1
  if_cond %is1
    set %k = enum_make OpKind::Add %v
  else_br
    %is2:bool = eq %mode 2
    if_cond %is2
      set %k = enum_make OpKind::Scale %v 3.0
    end
  end
  %n:Node = struct_make Node %id %k
  ret %n
end

fn eval_node %mode:u32 %v:f32 %x:f32 -> f32
  %n:Node = call make_node 42 %mode %v
  %k:OpKind = field_get %n op
  var %out:f32 = 0.0
  match %k OpKind
    case Add(%d)
      %r:f32 = add %x %d
      set %out = %r
    case Scale(%a, %b)
      %p:f32 = mul %x %a
      %q:f32 = add %p %b
      set %out = %q
    case Zero
      set %out = 0.0
  end
  ret %out
end

fn eval_shape %is_box:bool %w:f32 %h:f32 -> f32
  %dim:Vec2 = struct_make Vec2 %w %h
  var %sh:Shape = enum_make Shape::Empty
  if_cond %is_box
    set %sh = enum_make Shape::Box %dim
  else_br
    set %sh = enum_make Shape::Circle %w
  end
  var %area:f32 = 0.0
  match %sh Shape
    case Circle(%rad)
      %rr:f32 = mul %rad %rad
      %c:f32 = mul %rr 3.0
      set %area = %c
    case Box(%b)
      %bx:f32 = field_get %b x
      %by:f32 = field_get %b y
      %ba:f32 = mul %bx %by
      set %area = %ba
    case Empty
      set %area = 0.0
  end
  ret %area
end
"#;

    let (sys_mod, _) = compile_frontend_to_sys(src)
        .expect("struct-containing-enum & enum-with-struct-payload must compile");
    let so_path = unique_tmp_so("struct_enum_combo");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let s1 = CString::new("noesis_eval_node").unwrap();
        let f1: unsafe extern "C" fn(u32, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, s1.as_ptr()));
        assert!((f1(0, 5.0, 10.0) - 0.0).abs() < 1e-5);
        assert!((f1(1, 5.0, 10.0) - 15.0).abs() < 1e-5);
        assert!((f1(2, 5.0, 10.0) - 53.0).abs() < 1e-5);

        let s2 = CString::new("noesis_eval_shape").unwrap();
        let f2: unsafe extern "C" fn(bool, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, s2.as_ptr()));
        assert!((f2(true, 4.0, 7.0) - 28.0).abs() < 1e-5);
        assert!((f2(false, 4.0, 7.0) - 48.0).abs() < 1e-5);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn structs_and_arrays_reject_oob_cycles_unknown_fields_and_type_mismatches() {
    let oob_cases = [
        (
            "arr_get literal OOB",
            "!N2\nfn f -> f32\n  %a:[f32; 4] = arr_make [f32; 4] 1.0 2.0 3.0 4.0\n  %v:f32 = arr_get %a 4\n  ret %v\nend\n",
        ),
        (
            "arr_get negative OOB",
            "!N2\nfn f -> f32\n  %a:[f32; 4] = arr_make [f32; 4] 1.0 2.0 3.0 4.0\n  %v:f32 = arr_get %a -1\n  ret %v\nend\n",
        ),
        (
            "arr_get constant-register OOB",
            "!N2\nfn f -> f32\n  %a:[f32; 4] = arr_make [f32; 4] 1.0 2.0 3.0 4.0\n  %k:usize = const 5\n  %v:f32 = arr_get %a %k\n  ret %v\nend\n",
        ),
        (
            "arr_set literal OOB",
            "!N2\nfn f -> f32\n  %a:[f32; 2] = arr_make [f32; 2] 1.0 2.0\n  %b:[f32; 2] = arr_set %a 2 9.0\n  %v:f32 = arr_get %b 0\n  ret %v\nend\n",
        ),
        (
            "arr_get non-usize dynamic index",
            "!N2\nfn f %i:i32 -> f32\n  %a:[f32; 2] = arr_make [f32; 2] 1.0 2.0\n  %v:f32 = arr_get %a %i\n  ret %v\nend\n",
        ),
        (
            "zero-length array",
            "!N2\nstruct Z\n  a:[f32; 0]\nend\nfn f -> i32\n  ret 0\nend\n",
        ),
        (
            "arr_make arity mismatch",
            "!N2\nfn f -> f32\n  %a:[f32; 4] = arr_make [f32; 4] 1.0 2.0\n  %v:f32 = arr_get %a 0\n  ret %v\nend\n",
        ),
    ];
    for (label, src) in oob_cases {
        let err = lower_frontend_source(src)
            .expect_err(&format!("expected ArrayBoundsError for `{label}`"));
        assert_eq!(
            err.kind,
            FrontendErrorKind::ArrayBoundsError,
            "wrong error kind for `{label}`: {err}"
        );
    }

    // Recursive/cyclic value struct definition must be rejected.
    let cyclic = r#"
!N2
struct A
  b:B
end
struct B
  a:A
end
fn f -> i32
  ret 0
end
"#;
    let cyc_err = lower_frontend_source(cyclic).expect_err("must reject cyclic value struct");
    assert_eq!(cyc_err.kind, FrontendErrorKind::StructDefinitionError);

    // Unknown field and field type mismatch must be rejected.
    let bad_field = r#"
!N2
struct Vec2
  x:f32
  y:f32
end
fn f -> f32
  %v:Vec2 = struct_make Vec2 1.0 2.0
  %z:f32 = field_get %v z
  ret %z
end
"#;
    let f_err = lower_frontend_source(bad_field).expect_err("must reject unknown field");
    assert_eq!(f_err.kind, FrontendErrorKind::StructFieldError);

    let bad_field_ty = r#"
!N2
struct Vec2
  x:f32
  y:f32
end
fn f -> i32
  %v:Vec2 = struct_make Vec2 1.0 2.0
  %x:i32 = field_get %v x
  ret %x
end
"#;
    let ft_err = lower_frontend_source(bad_field_ty).expect_err("must reject field type mismatch");
    assert_eq!(ft_err.kind, FrontendErrorKind::StructFieldError);
}

// ============================================================================
// 4. Interfaces, `impl`, & Static `<S:Interface>` Monomorphization Tests
// ============================================================================

#[test]
fn native_interface_impl_and_static_generic_monomorphization() {
    let src = r#"
!N2
pub interface Scorer
  fn score %self:Self %x:f32 -> f32
end

pub struct LinearScale
  k:f32
  b:f32
end

pub struct QuadScorer
  a:f32
  c:f32
end

impl Scorer for LinearScale
  fn score %self:LinearScale %x:f32 -> f32
    %k:f32 = field_get %self k
    %b:f32 = field_get %self b
    %kx:f32 = mul %k %x
    %r:f32 = add %kx %b
    ret %r
  end
end

impl Scorer for QuadScorer
  fn score %self:QuadScorer %x:f32 -> f32
    %a:f32 = field_get %self a
    %c:f32 = field_get %self c
    %xx:f32 = mul %x %x
    %axx:f32 = mul %a %xx
    %r:f32 = add %axx %c
    ret %r
  end
end

fn eval_twice<S:Scorer> %0:S %1:f32 -> f32
  %2:f32 = call S::score %0 %1
  %3:f32 = call Scorer::score %0 %2
  ret %3
end

fn run_static_linear %k:f32 %b:f32 %x:f32 -> f32
  %s:LinearScale = struct_make LinearScale %k %b
  %y:f32 = call eval_twice<LinearScale> %s %x
  ret %y
end

fn run_static_quad %a:f32 %c:f32 %x:f32 -> f32
  %q:QuadScorer = struct_make QuadScorer %a %c
  %y:f32 = call eval_twice<QuadScorer> %q %x
  ret %y
end
"#;

    let lowered = lower_frontend_source(src).expect("static interface generic must lower");
    assert!(
        lowered.contains("fn eval_twice__LinearScale"),
        "expected monomorphized LinearScale specialization"
    );
    assert!(
        lowered.contains("fn eval_twice__QuadScorer"),
        "expected monomorphized QuadScorer specialization"
    );
    assert!(
        !lowered.contains("__dyn__"),
        "static trait bounds must incur zero dyn overhead"
    );

    let (sys_mod, _) = compile_frontend_to_sys(src).expect("static interface generic must verify");
    let so_path = unique_tmp_so("static_interface");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let s1 = CString::new("noesis_run_static_linear").unwrap();
        let f1: unsafe extern "C" fn(f32, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, s1.as_ptr()));
        // score(x) = 2x + 1 -> score(3) = 7 -> score(7) = 15
        assert!((f1(2.0, 1.0, 3.0) - 15.0).abs() < 1e-5);

        let s2 = CString::new("noesis_run_static_quad").unwrap();
        let f2: unsafe extern "C" fn(f32, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, s2.as_ptr()));
        // score(x) = 1*x^2 + 2 -> score(2) = 6 -> score(6) = 38
        assert!((f2(1.0, 2.0, 2.0) - 38.0).abs() < 1e-5);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn interface_rejects_missing_method_extra_method_signature_mismatch_and_unsatisfied_bound() {
    let iface_err_cases = [
        (
            "missing required method",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
  fn offset %self:Self -> f32
end
struct S
  k:f32
end
impl Scorer for S
  fn score %self:S %x:f32 -> f32
    ret %x
  end
end
fn main -> i32
  ret 0
end
"#,
        ),
        (
            "extra undeclared method in impl",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct S
  k:f32
end
impl Scorer for S
  fn score %self:S %x:f32 -> f32
    ret %x
  end
  fn extra %self:S -> f32
    ret 0.0
  end
end
fn main -> i32
  ret 0
end
"#,
        ),
        (
            "wrong parameter type in impl",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct S
  k:f32
end
impl Scorer for S
  fn score %self:S %x:i32 -> f32
    ret 0.0
  end
end
fn main -> i32
  ret 0
end
"#,
        ),
        (
            "wrong return type in impl",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct S
  k:f32
end
impl Scorer for S
  fn score %self:S %x:f32 -> f64
    ret 0.0
  end
end
fn main -> i32
  ret 0
end
"#,
        ),
    ];

    for (label, src) in iface_err_cases {
        let err = lower_frontend_source(src)
            .expect_err(&format!("expected InterfaceViolation for `{label}`"));
        assert_eq!(
            err.kind,
            FrontendErrorKind::InterfaceViolation,
            "wrong error kind for `{label}`: {err}"
        );
    }

    // Calling generic `<S:Scorer>` with a struct that does NOT implement `Scorer` -> ConstraintViolation.
    let unsatisfied = r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct Plain
  v:f32
end
fn eval_once<S:Scorer> %0:S %1:f32 -> f32
  %2:f32 = call S::score %0 %1
  ret %2
end
fn main %x:f32 -> f32
  %p:Plain = struct_make Plain 1.0
  %y:f32 = call eval_once<Plain> %p %x
  ret %y
end
"#;
    let err = lower_frontend_source(unsatisfied).expect_err("must reject unsatisfied trait bound");
    assert_eq!(err.kind, FrontendErrorKind::ConstraintViolation);
}

// ============================================================================
// 5. First-Class Function Pointers (`fn_ref` / `call_fn`) Tests
// ============================================================================

#[test]
fn native_first_class_fn_pointers_ref_sel_var_higher_order_and_struct_field() {
    let src = r#"
!N2
struct OpBox
  op:fn(f32, f32) -> f32
  scale:f32
end

fn add_pair %a:f32 %b:f32 -> f32
  %r:f32 = add %a %b
  ret %r
end

fn mul_pair %a:f32 %b:f32 -> f32
  %r:f32 = mul %a %b
  ret %r
end

fn sub_pair %a:f32 %b:f32 -> f32
  %r:f32 = sub %a %b
  ret %r
end

fn max_val<T:Ord> %0:T %1:T -> T
  %2:bool = gt %0 %1
  %3:T = sel %2 %0 %1
  ret %3
end

fn apply_op %f:fn(f32, f32) -> f32 %a:f32 %b:f32 -> f32
  %y:f32 = call_fn %f %a %b
  ret %y
end

fn pick_op %mode:u32 -> fn(f32, f32) -> f32
  var %f:fn(f32, f32) -> f32 = fn_ref add_pair
  %is1:bool = eq %mode 1
  if_cond %is1
    set %f = fn_ref mul_pair
  else_br
    %is2:bool = eq %mode 2
    if_cond %is2
      set %f = fn_ref sub_pair
    else_br
      %is3:bool = eq %mode 3
      if_cond %is3
        set %f = fn_ref max_val<f32>
      end
    end
  end
  ret %f
end

fn dispatch_fn_ptr %mode:u32 %a:f32 %b:f32 -> f32
  %f:fn(f32, f32) -> f32 = call pick_op %mode
  %box:OpBox = struct_make OpBox %f 2.0
  %op:fn(f32, f32) -> f32 = field_get %box op
  %sc:f32 = field_get %box scale
  %raw:f32 = call apply_op %op %a %b
  %out:f32 = mul %raw %sc
  ret %out
end
"#;

    let (sys_mod, _) = compile_frontend_to_sys(src).expect("fn pointer module must compile");
    let so_path = unique_tmp_so("fn_ptrs");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_dispatch_fn_ptr").unwrap();
        let func: unsafe extern "C" fn(u32, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        assert!((func(0, 3.0, 5.0) - 16.0).abs() < 1e-5); // 2 * (3 + 5)
        assert!((func(1, 3.0, 5.0) - 30.0).abs() < 1e-5); // 2 * (3 * 5)
        assert!((func(2, 3.0, 5.0) - -4.0).abs() < 1e-5); // 2 * (3 - 5)
        assert!((func(3, 3.0, 5.0) - 10.0).abs() < 1e-5); // 2 * max(3, 5)

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn fn_pointers_reject_signature_arity_return_and_call_mismatches() {
    let mismatch_cases = [
        (
            "fn_ref wrong param type",
            "!N2\nfn add_i32 %a:i32 %b:i32 -> i32\n  %r:i32 = add %a %b\n  ret %r\nend\nfn f %x:f32 -> f32\n  %p:fn(f32, f32) -> f32 = fn_ref add_i32\n  %y:f32 = call_fn %p %x %x\n  ret %y\nend\n",
        ),
        (
            "fn_ref wrong arity",
            "!N2\nfn id %a:f32 -> f32\n  ret %a\nend\nfn f %x:f32 -> f32\n  %p:fn(f32, f32) -> f32 = fn_ref id\n  %y:f32 = call_fn %p %x %x\n  ret %y\nend\n",
        ),
        (
            "fn_ref wrong return type",
            "!N2\nfn add_f %a:f32 %b:f32 -> f32\n  %r:f32 = add %a %b\n  ret %r\nend\nfn f %x:f32 -> i32\n  %p:fn(f32, f32) -> i32 = fn_ref add_f\n  %y:i32 = call_fn %p %x %x\n  ret %y\nend\n",
        ),
        (
            "call_fn wrong arg count",
            "!N2\nfn add_f %a:f32 %b:f32 -> f32\n  %r:f32 = add %a %b\n  ret %r\nend\nfn f %x:f32 -> f32\n  %p:fn(f32, f32) -> f32 = fn_ref add_f\n  %y:f32 = call_fn %p %x\n  ret %y\nend\n",
        ),
        (
            "call_fn wrong destination type",
            "!N2\nfn add_f %a:f32 %b:f32 -> f32\n  %r:f32 = add %a %b\n  ret %r\nend\nfn f %x:f32 -> i32\n  %p:fn(f32, f32) -> f32 = fn_ref add_f\n  %y:i32 = call_fn %p %x %x\n  ret %y\nend\n",
        ),
        (
            "call_fn on non-fn scalar",
            "!N2\nfn f %x:f32 -> f32\n  %y:f32 = call_fn %x 1.0\n  ret %y\nend\n",
        ),
    ];

    for (label, src) in mismatch_cases {
        let err =
            lower_frontend_source(src).expect_err(&format!("expected FnPtrMismatch for `{label}`"));
        assert_eq!(
            err.kind,
            FrontendErrorKind::FnPtrMismatch,
            "wrong error kind for `{label}`: {err}"
        );
    }

    let undef_err = lower_frontend_source(
        "!N2\nfn f %x:f32 -> f32\n  %p:fn(f32) -> f32 = fn_ref nope\n  %y:f32 = call_fn %p %x\n  ret %y\nend\n",
    )
    .expect_err("must reject fn_ref to undefined function");
    assert_eq!(undef_err.kind, FrontendErrorKind::UnknownSymbol);
}

// ============================================================================
// 6. Explicit-Capture Closures Tests
// ============================================================================

#[test]
fn native_explicit_capture_closures_value_snapshot_structs_and_loops() {
    let src = r#"
!N2
struct Vec2
  x:f32
  y:f32
end

fn affine_closure_snapshot %scale_in:f32 %bias:f32 %x:f32 -> f32
  var %scale:f32 = %scale_in
  %c = closure(k:%scale, b:%bias) (%v:f32) -> f32
    %kv:f32 = mul %k %v
    %r:f32 = add %kv %b
    ret %r
  end
  // Mutating `%scale` AFTER closure creation must NOT change the captured snapshot!
  set %scale = 999.0
  %y:f32 = call_closure %c %x
  ret %y
end

fn closure_with_struct_and_slice %buf:ro<f32> %ox:f32 %oy:f32 -> f32
  %offset:Vec2 = struct_make Vec2 %ox %oy
  %shift = closure(off:%offset) (%v:f32) -> Vec2
    %dx:f32 = field_get %off x
    %dy:f32 = field_get %off y
    %nx:f32 = add %v %dx
    %ny:f32 = mul %v %dy
    %pt:Vec2 = struct_make Vec2 %nx %ny
    ret %pt
  end
  %n:usize = len %buf
  var %acc:f32 = 0.0
  for_range %i 0 %n
    %elem:f32 = ld %buf %i
    %pt:Vec2 = call_closure %shift %elem
    %px:f32 = field_get %pt x
    %py:f32 = field_get %pt y
    %s:f32 = add %px %py
    %next:f32 = add %acc %s
    set %acc = %next
  end
  ret %acc
end
"#;

    let (sys_mod, cert) =
        compile_frontend_to_sys(src).expect("explicit-capture closure module must compile");
    assert_eq!(cert.total_eliminated_bounds_checks(), 1);
    let so_path = unique_tmp_so("closures");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let s1 = CString::new("noesis_affine_closure_snapshot").unwrap();
        let f1: unsafe extern "C" fn(f32, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, s1.as_ptr()));
        // 3.0 * 4.0 + 1.5 = 13.5 (NOT 999.0 * 4.0 + 1.5)
        assert!((f1(3.0, 1.5, 4.0) - 13.5).abs() < 1e-5);

        let s2 = CString::new("noesis_closure_with_struct_and_slice").unwrap();
        let f2: unsafe extern "C" fn(*const f32, usize, f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, s2.as_ptr()));
        let data = [1.0_f32, 2.0, 3.0];
        // For each v in [1,2,3]: (v + 10) + (v * 2) = 3*v + 10 -> 13 + 16 + 19 = 48.0
        assert!((f2(data.as_ptr(), data.len(), 10.0, 2.0) - 48.0).abs() < 1e-5);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn closures_reject_implicit_captures_undefined_captures_and_call_mismatches() {
    let cases = [
        (
            "implicit capture forbidden",
            r#"
!N2
fn f %scale:f32 %secret:f32 %x:f32 -> f32
  %c = closure(k:%scale) (%v:f32) -> f32
    %t:f32 = mul %k %v
    %r:f32 = add %t %secret
    ret %r
  end
  %y:f32 = call_closure %c %x
  ret %y
end
"#,
        ),
        (
            "undefined captured register",
            r#"
!N2
fn f %x:f32 -> f32
  %c = closure(k:%ghost) (%v:f32) -> f32
    %r:f32 = mul %k %v
    ret %r
  end
  %y:f32 = call_closure %c %x
  ret %y
end
"#,
        ),
        (
            "call_closure wrong arity",
            r#"
!N2
fn f %scale:f32 %x:f32 -> f32
  %c = closure(k:%scale) (%v:f32) -> f32
    %r:f32 = mul %k %v
    ret %r
  end
  %y:f32 = call_closure %c %x %x
  ret %y
end
"#,
        ),
        (
            "call_closure wrong return type",
            r#"
!N2
fn f %scale:f32 %x:f32 -> i32
  %c = closure(k:%scale) (%v:f32) -> f32
    %r:f32 = mul %k %v
    ret %r
  end
  %y:i32 = call_closure %c %x
  ret %y
end
"#,
        ),
        (
            "call_closure on non-closure",
            "!N2\nfn f %x:f32 -> f32\n  %y:f32 = call_closure %x 1.0\n  ret %y\nend\n",
        ),
    ];

    for (label, src) in cases {
        let err =
            lower_frontend_source(src).expect_err(&format!("expected ClosureError for `{label}`"));
        assert_eq!(
            err.kind,
            FrontendErrorKind::ClosureError,
            "wrong error kind for `{label}`: {err}"
        );
    }
}

// ============================================================================
// 7. Dynamic Dispatch (`dyn<Interface>`, `make_dyn`, `call_dyn`) Tests
// ============================================================================

#[test]
fn native_dyn_interface_runtime_dispatch_across_three_concrete_types() {
    let src = r#"
!N2
pub interface Scorer
  fn score %self:Self %x:f32 -> f32
  fn bias_term %self:Self -> f32
end

struct LinearScale
  k:f32
  b:f32
end

struct QuadScorer
  a:f32
  b:f32
  c:f32
end

struct LutScorer
  weights:[f32; 4]
end

impl Scorer for LinearScale
  fn score %self:LinearScale %x:f32 -> f32
    %k:f32 = field_get %self k
    %b:f32 = field_get %self b
    %kx:f32 = mul %k %x
    %r:f32 = add %kx %b
    ret %r
  end
  fn bias_term %self:LinearScale -> f32
    %b:f32 = field_get %self b
    ret %b
  end
end

impl Scorer for QuadScorer
  fn score %self:QuadScorer %x:f32 -> f32
    %a:f32 = field_get %self a
    %b:f32 = field_get %self b
    %c:f32 = field_get %self c
    %xx:f32 = mul %x %x
    %t1:f32 = mul %a %xx
    %t2:f32 = mul %b %x
    %t3:f32 = add %t1 %t2
    %r:f32 = add %t3 %c
    ret %r
  end
  fn bias_term %self:QuadScorer -> f32
    %c:f32 = field_get %self c
    ret %c
  end
end

impl Scorer for LutScorer
  fn score %self:LutScorer %x:f32 -> f32
    %ws:[f32; 4] = field_get %self weights
    %w1:f32 = arr_get %ws 1
    %w3:f32 = arr_get %ws 3
    %p:f32 = mul %w1 %x
    %r:f32 = add %p %w3
    ret %r
  end
  fn bias_term %self:LutScorer -> f32
    %ws:[f32; 4] = field_get %self weights
    %w3:f32 = arr_get %ws 3
    ret %w3
  end
end

fn make_scorer_dyn %kind:u32 -> dyn<Scorer>
  %lin:LinearScale = struct_make LinearScale 2.0 5.0
  %quad:QuadScorer = struct_make QuadScorer 1.0 -1.0 4.0
  %w:[f32; 4] = arr_make [f32; 4] 0.5 3.0 0.0 7.0
  %lut:LutScorer = struct_make LutScorer %w

  var %d:dyn<Scorer> = make_dyn Scorer LinearScale %lin
  %is1:bool = eq %kind 1
  if_cond %is1
    set %d = make_dyn Scorer QuadScorer %quad
  else_br
    %is2:bool = eq %kind 2
    if_cond %is2
      set %d = make_dyn Scorer LutScorer %lut
    end
  end
  ret %d
end

fn eval_dyn_helper %d:dyn<Scorer> %x:f32 -> f32
  %s:f32 = call_dyn %d score %x
  %b:f32 = call_dyn %d bias_term
  %r:f32 = add %s %b
  ret %r
end

fn run_dyn_dispatch %kind:u32 %x:f32 -> f32
  %d:dyn<Scorer> = call make_scorer_dyn %kind
  %y:f32 = call eval_dyn_helper %d %x
  ret %y
end
"#;

    let (sys_mod, _) =
        compile_frontend_to_sys(src).expect("dyn<Scorer> across 3 concrete types must compile");
    let so_path = unique_tmp_so("dyn_dispatch");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_run_dyn_dispatch").unwrap();
        let func: unsafe extern "C" fn(u32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        // kind 0 (LinearScale 2x + 5, bias 5): at x=3 -> (11) + 5 = 16.0
        assert!((func(0, 3.0) - 16.0).abs() < 1e-5);
        // kind 1 (QuadScorer x^2 - x + 4, bias 4): at x=3 -> (9 - 3 + 4) + 4 = 14.0
        assert!((func(1, 3.0) - 14.0).abs() < 1e-5);
        // kind 2 (LutScorer 3x + 7, bias 7): at x=3 -> (16) + 7 = 23.0
        assert!((func(2, 3.0) - 23.0).abs() < 1e-5);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn dyn_interface_rejects_unimplemented_type_unknown_method_wrong_args_and_non_object_safe() {
    let cases = [
        (
            "make_dyn with non-implementor",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct Lin
  k:f32
end
struct Other
  k:f32
end
impl Scorer for Lin
  fn score %self:Lin %x:f32 -> f32
    ret %x
  end
end
fn f %x:f32 -> f32
  %o:Other = struct_make Other 1.0
  %d:dyn<Scorer> = make_dyn Scorer Other %o
  %y:f32 = call_dyn %d score %x
  ret %y
end
"#,
        ),
        (
            "make_dyn value type mismatch",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct Lin
  k:f32
end
struct Quad
  a:f32
end
impl Scorer for Lin
  fn score %self:Lin %x:f32 -> f32
    ret %x
  end
end
impl Scorer for Quad
  fn score %self:Quad %x:f32 -> f32
    ret %x
  end
end
fn f %x:f32 -> f32
  %q:Quad = struct_make Quad 1.0
  %d:dyn<Scorer> = make_dyn Scorer Lin %q
  %y:f32 = call_dyn %d score %x
  ret %y
end
"#,
        ),
        (
            "call_dyn unknown method",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct Lin
  k:f32
end
impl Scorer for Lin
  fn score %self:Lin %x:f32 -> f32
    ret %x
  end
end
fn f %x:f32 -> f32
  %s:Lin = struct_make Lin 1.0
  %d:dyn<Scorer> = make_dyn Scorer Lin %s
  %y:f32 = call_dyn %d missing_method %x
  ret %y
end
"#,
        ),
        (
            "call_dyn wrong arg count",
            r#"
!N2
interface Scorer
  fn score %self:Self %x:f32 -> f32
end
struct Lin
  k:f32
end
impl Scorer for Lin
  fn score %self:Lin %x:f32 -> f32
    ret %x
  end
end
fn f %x:f32 -> f32
  %s:Lin = struct_make Lin 1.0
  %d:dyn<Scorer> = make_dyn Scorer Lin %s
  %y:f32 = call_dyn %d score %x %x
  ret %y
end
"#,
        ),
        (
            "non-object-safe interface returning Self used in dyn",
            r#"
!N2
interface Cloneable
  fn dup %self:Self -> Self
end
struct S
  v:f32
end
impl Cloneable for S
  fn dup %self:S -> S
    ret %self
  end
end
fn f -> f32
  %s:S = struct_make S 1.0
  %d:dyn<Cloneable> = make_dyn Cloneable S %s
  ret 0.0
end
"#,
        ),
    ];

    for (label, src) in cases {
        let err = lower_frontend_source(src)
            .expect_err(&format!("expected InterfaceViolation for `{label}`"));
        assert_eq!(
            err.kind,
            FrontendErrorKind::InterfaceViolation,
            "wrong error kind for `{label}`: {err}"
        );
    }
}

// ============================================================================
// 8. Cross-Feature Composition & End-to-End Multi-File Module Tests
// ============================================================================

#[test]
fn native_nested_closure_capturing_dyn_and_fn_ptr_combo() {
    let src = r#"
!N2
const_table BONUS:f32 = [1.0, 10.0, 100.0]

interface Scorer
  fn score %self:Self %x:f32 -> f32
end

struct Offset
  b:f32
end

struct Gain
  g:f32
end

impl Scorer for Offset
  fn score %self:Offset %x:f32 -> f32
    %b:f32 = field_get %self b
    %r:f32 = add %x %b
    ret %r
  end
end

impl Scorer for Gain
  fn score %self:Gain %x:f32 -> f32
    %g:f32 = field_get %self g
    %r:f32 = mul %x %g
    ret %r
  end
end

fn combine_add %a:f32 %b:f32 -> f32
  %r:f32 = add %a %b
  ret %r
end

fn combine_mul %a:f32 %b:f32 -> f32
  %r:f32 = mul %a %b
  ret %r
end

fn run_combo %use_gain:bool %use_mul:bool %bonus_idx:usize %x:f32 -> f32
  %o:Offset = struct_make Offset 5.0
  %g:Gain = struct_make Gain 4.0
  %d0:dyn<Scorer> = make_dyn Scorer Offset %o
  %d1:dyn<Scorer> = make_dyn Scorer Gain %g
  %d:dyn<Scorer> = sel %use_gain %d1 %d0

  %f0:fn(f32, f32) -> f32 = fn_ref combine_add
  %f1:fn(f32, f32) -> f32 = fn_ref combine_mul
  %cb:fn(f32, f32) -> f32 = sel %use_mul %f1 %f0

  %c = closure(sc:%d, op:%cb, bi:%bonus_idx) (%v:f32) -> f32
    %s:f32 = call_dyn %sc score %v
    %b:f32 = const_ld BONUS %bi
    %out:f32 = call_fn %op %s %b
    ret %out
  end

  %res:f32 = call_closure %c %x
  ret %res
end
"#;

    let (sys_mod, _) =
        compile_frontend_to_sys(src).expect("closure + dyn + fn_ptr + rodata combo must compile");
    let so_path = unique_tmp_so("combo_closure_dyn_fn");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_run_combo").unwrap();
        let func: unsafe extern "C" fn(bool, bool, usize, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        // Offset(3+5=8) + BONUS[1](10) = 18
        assert!((func(false, false, 1, 3.0) - 18.0).abs() < 1e-5);
        // Gain(3*4=12) * BONUS[2](100) = 1200
        assert!((func(true, true, 2, 3.0) - 1200.0).abs() < 1e-4);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_end_to_end_multifile_modules_structs_interfaces_closures_dyn_rodata_and_cfg() {
    let loader = MemoryModuleLoader::new()
        .with_module(
            "config",
            r#"
!N2
const PRIVATE_SECRET:f32 = 999.0
cfg feature=boost
  pub const GAIN:f32 = 2.0
cfg_else
  pub const GAIN:f32 = 1.0
end
pub const_table WEIGHTS:f32 = [1.0, 2.0, 3.0, 4.0]
pub const_bytes TAG = "N2"
"#,
        )
        .with_module(
            "geom",
            r#"
!N2
use config GAIN

struct PrivateBox
  v:f32
end

pub struct Vec2
  x:f32
  y:f32
end

pub struct Rect
  min:Vec2
  max:Vec2
end

pub interface Evaluator
  fn eval %self:Self %x:f32 -> f32
end

pub struct AffineEval
  k:f32
  b:f32
end

pub struct RectEval
  bounds:Rect
end

impl Evaluator for AffineEval
  fn eval %self:AffineEval %x:f32 -> f32
    %k:f32 = field_get %self k
    %b:f32 = field_get %self b
    %kx:f32 = mul %k %x
    %sum:f32 = add %kx %b
    %r:f32 = mul %sum GAIN
    ret %r
  end
end

impl Evaluator for RectEval
  fn eval %self:RectEval %x:f32 -> f32
    %x0:f32 = field_get %self bounds.min.x
    %x1:f32 = field_get %self bounds.max.x
    %w:f32 = sub %x1 %x0
    %p:f32 = mul %w %x
    %r:f32 = mul %p GAIN
    ret %r
  end
end
"#,
        )
        .with_module(
            "ops",
            r#"
!N2
use geom Evaluator

pub fn apply_twice<E:Evaluator> %0:E %1:f32 -> f32
  %a:f32 = call E::eval %0 %1
  %b:f32 = call E::eval %0 %a
  ret %b
end

pub fn post_add %a:f32 %b:f32 -> f32
  %r:f32 = add %a %b
  ret %r
end

pub fn post_sub %a:f32 %b:f32 -> f32
  %r:f32 = sub %a %b
  ret %r
end
"#,
        );

    let main_src = r#"
!N2
use config WEIGHTS as W
use config TAG
use geom Vec2
use geom Rect
use geom Evaluator
use geom AffineEval
use geom RectEval
use ops apply_twice
use ops post_add
use ops post_sub

fn full_e2e_pipeline %use_rect:bool %use_sub:bool %w_idx:usize %x:f32 -> f32
  %aff:AffineEval = struct_make AffineEval 2.0 1.0
  %p0:Vec2 = struct_make Vec2 1.0 0.0
  %p1:Vec2 = struct_make Vec2 4.0 2.0
  %rect:Rect = struct_make Rect %p0 %p1
  %re:RectEval = struct_make RectEval %rect

  // 1. Static interface-bounded generic monomorphization
  %static_val:f32 = call apply_twice<AffineEval> %aff %x

  // 2. Dynamic `dyn<Evaluator>` dispatch
  var %d:dyn<Evaluator> = make_dyn Evaluator AffineEval %aff
  if_cond %use_rect
    set %d = make_dyn Evaluator RectEval %re
  end

  // 3. First-class function pointer selection
  %fa:fn(f32, f32) -> f32 = fn_ref post_add
  %fs:fn(f32, f32) -> f32 = fn_ref post_sub
  %post:fn(f32, f32) -> f32 = sel %use_sub %fs %fa

  // 4. Explicit-capture closure combining dyn, fn_ptr, and .rodata table/bytes
  %tag_len:usize = const_len TAG
  %tl_f:f32 = cast f32 %tag_len
  %pipe = closure(ev:%d, cb:%post, base:%static_val, bonus:%tl_f) (%idx:usize, %in_x:f32) -> f32
    %dv:f32 = call_dyn %ev eval %in_x
    %w:f32 = const_ld W %idx
    %dw:f32 = mul %dv %w
    %comb:f32 = call_fn %cb %base %dw
    %out:f32 = add %comb %bonus
    ret %out
  end

  %res:f32 = call_closure %pipe %w_idx %x
  ret %res
end
"#;

    // 1. Verify private const / struct enforcement across modules.
    let priv_const_err = lower_frontend_source_with_cfg(
        "!N2\nuse config PRIVATE_SECRET\nfn f -> f32\n  ret PRIVATE_SECRET\nend\n",
        &loader,
        &CfgEnv::host(),
    )
    .expect_err("must reject private const import");
    assert_eq!(priv_const_err.kind, FrontendErrorKind::PrivateSymbol);

    let priv_struct_err = lower_frontend_source_with_cfg(
        "!N2\nuse geom PrivateBox\nfn f -> i32\n  ret 0\nend\n",
        &loader,
        &CfgEnv::host(),
    )
    .expect_err("must reject private struct import");
    assert_eq!(priv_struct_err.kind, FrontendErrorKind::PrivateSymbol);

    // 2. Compile & run natively without `boost` (GAIN = 1.0)
    let cfg_base = CfgEnv::host();
    let (mod_base, _) = compile_frontend_with_cfg(main_src, &loader, &cfg_base)
        .expect("e2e multi-file base must compile and verify");
    let so_base = unique_tmp_so("e2e_base");
    compile_shared_lib(&mod_base, "noesis", &so_base).expect("compile e2e base .so");

    // 3. Compile & run natively WITH `boost` (GAIN = 2.0)
    let cfg_boost = CfgEnv::host().with_feature("boost");
    let (mod_boost, _) = compile_frontend_with_cfg(main_src, &loader, &cfg_boost)
        .expect("e2e multi-file boost must compile and verify");
    let so_boost = unique_tmp_so("e2e_boost");
    compile_shared_lib(&mod_boost, "noesis", &so_boost).expect("compile e2e boost .so");

    unsafe {
        // GAIN = 1.0, x = 2.0:
        // aff.eval(2) = 5 -> aff.eval(5) = 11 -> static_val = 11
        // rect.eval(2) = (4-1)*2*1 = 6; W[2] = 3 -> dw = 18; post_add(11, 18) + tag_len(2) = 31.0
        // use_rect=false, use_sub=true, w_idx=1(W=2): aff.eval(2)=5, dw=10 -> post_sub(11, 10) + 2 = 3.0
        let pb = CString::new(so_base.to_str().unwrap()).unwrap();
        let hb = dlopen(pb.as_ptr(), RTLD_NOW);
        assert!(!hb.is_null(), "dlopen base failed");
        let sym = CString::new("noesis_full_e2e_pipeline").unwrap();
        let fb: unsafe extern "C" fn(bool, bool, usize, f32) -> f32 =
            std::mem::transmute(dlsym(hb, sym.as_ptr()));
        assert!((fb(true, false, 2, 2.0) - 31.0).abs() < 1e-4);
        assert!((fb(false, true, 1, 2.0) - 3.0).abs() < 1e-4);
        dlclose(hb);

        // GAIN = 2.0, x = 2.0:
        // aff.eval(2) = (4+1)*2 = 10 -> aff.eval(10) = (20+1)*2 = 42 -> static_val = 42
        // rect.eval(2) = (4-1)*2*2 = 12; W[2] = 3 -> dw = 36; post_add(42, 36) + 2 = 80.0
        let po = CString::new(so_boost.to_str().unwrap()).unwrap();
        let ho = dlopen(po.as_ptr(), RTLD_NOW);
        assert!(!ho.is_null(), "dlopen boost failed");
        let fo: unsafe extern "C" fn(bool, bool, usize, f32) -> f32 =
            std::mem::transmute(dlsym(ho, sym.as_ptr()));
        assert!((fo(true, false, 2, 2.0) - 80.0).abs() < 1e-4);
        dlclose(ho);
    }

    let _ = fs::remove_file(&so_base);
    let _ = fs::remove_file(&so_boost);
}

#[test]
fn native_dyn_fn_ptr_returning_structs_and_early_loop_return() {
    let src = r#"
!N2
cfg(os=linux)
  const STEP_BIAS:f32 = 1.0
cfg_else
  const STEP_BIAS:f32 = 2.0
end

struct Vec2
  x:f32
  y:f32
end

interface Mapper
  fn map_pt %self:Self %p:Vec2 -> Vec2
end

struct Shift
  dx:f32
  dy:f32
end

struct Mirror
  flip_x:f32
end

impl Mapper for Shift
  fn map_pt %self:Shift %p:Vec2 -> Vec2
    %px:f32 = field_get %p x
    %py:f32 = field_get %p y
    %dx:f32 = field_get %self dx
    %dy:f32 = field_get %self dy
    %nx:f32 = add %px %dx
    %ny:f32 = add %py %dy
    %out:Vec2 = struct_make Vec2 %nx %ny
    ret %out
  end
end

impl Mapper for Mirror
  fn map_pt %self:Mirror %p:Vec2 -> Vec2
    %px:f32 = field_get %p x
    %py:f32 = field_get %p y
    %fx:f32 = field_get %self flip_x
    %nx:f32 = mul %px %fx
    %out:Vec2 = struct_make Vec2 %nx %py
    ret %out
  end
end

fn swap_vec %p:Vec2 -> Vec2
  %x:f32 = field_get %p x
  %y:f32 = field_get %p y
  %out:Vec2 = struct_make Vec2 %y %x
  ret %out
end

fn bump_vec %p:Vec2 -> Vec2
  %x:f32 = field_get %p x
  %y:f32 = field_get %p y
  %nx:f32 = add %x STEP_BIAS
  %ny:f32 = add %y STEP_BIAS
  %out:Vec2 = struct_make Vec2 %nx %ny
  ret %out
end

fn find_first_over %pts:[Vec2; 3] %thresh:f32 -> Vec2
  for_range %i 0 3
    %cur:Vec2 = arr_get %pts %i
    %cx:f32 = field_get %cur x
    %gt_t:bool = gt %cx %thresh
    if_cond %gt_t
      ret %cur
    end
  end
  %fallback:Vec2 = struct_make Vec2 -1.0 -1.0
  ret %fallback
end

fn run_struct_dispatch %use_mirror:bool %do_swap:bool %thresh:f32 -> f32
  %p0:Vec2 = struct_make Vec2 1.0 10.0
  %p1:Vec2 = struct_make Vec2 5.0 20.0
  %p2:Vec2 = struct_make Vec2 9.0 30.0
  %pts:[Vec2; 3] = arr_make [Vec2; 3] %p0 %p1 %p2
  %found:Vec2 = call find_first_over %pts %thresh

  %sh:Shift = struct_make Shift 2.0 3.0
  %mi:Mirror = struct_make Mirror -1.0
  var %m:dyn<Mapper> = make_dyn Mapper Shift %sh
  if_cond %use_mirror
    set %m = make_dyn Mapper Mirror %mi
  end
  %mapped:Vec2 = call_dyn %m map_pt %found

  %f0:fn(Vec2) -> Vec2 = fn_ref bump_vec
  %f1:fn(Vec2) -> Vec2 = fn_ref swap_vec
  %fp:fn(Vec2) -> Vec2 = sel %do_swap %f1 %f0
  %final:Vec2 = call_fn %fp %mapped

  %fx:f32 = field_get %final x
  %fy:f32 = field_get %final y
  %t:f32 = mul %fx 100.0
  %r:f32 = add %t %fy
  ret %r
end
"#;

    let cfg = CfgEnv::new("linux", "x86_64");
    let (sys_mod, _) = compile_frontend_to_sys_with_cfg(src, &cfg)
        .expect("dyn & fn_ptr returning structs + early loop return must compile");
    let so_path = unique_tmp_so("struct_dispatch_loop");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    unsafe {
        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_run_struct_dispatch").unwrap();
        let func: unsafe extern "C" fn(bool, bool, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        // thresh=3.0 -> found=(5,20); Shift -> (7,23); bump(+1,+1) -> (8,24) -> 824.0
        assert!((func(false, false, 3.0) - 824.0).abs() < 1e-4);
        // thresh=6.0 -> found=(9,30); Mirror -> (-9,30); swap -> (30,-9) -> 2991.0
        assert!((func(true, true, 6.0) - 2991.0).abs() < 1e-4);
        // thresh=99.0 -> fallback=(-1,-1); Shift -> (1,2); swap -> (2,1) -> 201.0
        assert!((func(false, true, 99.0) - 201.0).abs() < 1e-4);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}
