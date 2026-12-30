use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::sys::{
    compile_frontend_file, compile_frontend_to_sys, compile_frontend_with_loader,
    compile_shared_lib, lower_frontend_source, lower_frontend_source_with_loader,
    FrontendErrorKind, MemoryModuleLoader, UTF8_ERR_BAD_CONT, UTF8_ERR_INVALID_LEAD,
    UTF8_ERR_OUT_OF_RANGE, UTF8_ERR_OVERLONG, UTF8_ERR_SURROGATE, UTF8_ERR_TRUNCATED,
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
        "/tmp/libnoesis_m4_fe_{tag}_{}_{id}.so",
        std::process::id()
    ))
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(format!(
        "/tmp/noesis_m4_fe_dir_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResUsizeU32 {
    is_ok: bool,
    ok: usize,
    err: u32,
}

// ============================================================================
// 1. Multi-File Module Tests
// ============================================================================

#[test]
fn native_multifile_memory_loader_pub_imports_aliases_and_private_helpers() {
    let loader = MemoryModuleLoader::new().with_module(
        "math",
        "\
!N2
fn private_offset %0:f32 -> f32
  %1:f32 = add %0 1.5
  ret %1
end

pub fn scaled_offset %0:f32 %1:f32 -> f32
  %2:f32 = mul %0 %1
  %3:f32 = call private_offset %2
  ret %3
end

pub fn sum_i64 %0:i64 %1:i64 -> i64
  %2:i64 = add %0 %1
  ret %2
end
",
    );

    let main_src = "\
!N2
use math scaled_offset as transform
use math sum_i64

fn run_pipeline %0:f32 %1:f32 -> f32
  %2:f32 = call transform %0 %1
  ret %2
end

fn run_sum %0:i64 %1:i64 -> i64
  %2:i64 = call sum_i64 %0 %1
  ret %2
end
";

    let (sys_mod, cert) = compile_frontend_with_loader("main", main_src, &loader)
        .expect("multi-file memory loader module must compile and verify");
    assert_eq!(cert.functions.len(), 5);

    let so_path = unique_tmp_so("multifile_mem");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym1 = CString::new("noesis_run_pipeline").unwrap();
        let fn_pipe: unsafe extern "C" fn(f32, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym1.as_ptr()));
        assert!((fn_pipe(4.0, 3.0) - 13.5).abs() < 1e-5);

        let sym2 = CString::new("noesis_run_sum").unwrap();
        let fn_sum: unsafe extern "C" fn(i64, i64) -> i64 =
            std::mem::transmute(dlsym(handle, sym2.as_ptr()));
        assert_eq!(fn_sum(100, -58), 42);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_multifile_fs_loader_nested_paths_and_compile_frontend_file() {
    let dir = unique_tmp_dir("fs_loader");
    fs::create_dir_all(dir.join("core").join("types")).unwrap();

    fs::write(
        dir.join("core").join("math.noe"),
        "\
!N2
pub fn double_u64 %0:u64 -> u64
  %1:u64 = mul %0 2
  ret %1
end
",
    )
    .unwrap();

    fs::write(
        dir.join("core").join("types").join("mod.noe"),
        "\
!N2
pub schema Metric
  weight:u64
  score:u64
end
",
    )
    .unwrap();

    let main_path = dir.join("main.noe");
    fs::write(
        &main_path,
        "\
!N2
use core::math double_u64 as dbl
use core::types Metric

fn weighted_double_sum %0:soa_ro<Metric> -> u64
  %1:usize = len %0
  col_ro %2:ro<u64> %0 weight
  col_ro %3:ro<u64> %0 score
  %4:u64 = reduce_add 0 %1 %5
    %6:u64 = ld %2 %5
    %7:u64 = ld %3 %5
    %8:u64 = mul %6 %7
    %9:u64 = call dbl %8
    yield %9
  ret %4
end
",
    )
    .unwrap();

    let (sys_mod, cert) = compile_frontend_file(&main_path)
        .expect("compile_frontend_file with nested FsModuleLoader must succeed");
    assert_eq!(cert.total_eliminated_bounds_checks(), 2);

    let so_path = unique_tmp_so("fs_loader");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("native .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_weighted_double_sum").unwrap();
        let func: unsafe extern "C" fn(*const u64, *const u64, usize) -> u64 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        let w = [2_u64, 3, 5];
        let s = [10_u64, 4, 1];
        // 2 * (2*10 + 3*4 + 5*1) = 2 * 37 = 74
        assert_eq!(func(w.as_ptr(), s.as_ptr(), w.len()), 74);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn native_multifile_diamond_import_deduplication() {
    // Diamond: main -> left, right; left -> base; right -> base.
    let loader = MemoryModuleLoader::new()
        .with_module(
            "base",
            "\
!N2
pub fn inc %0:i32 -> i32
  %1:i32 = add %0 1
  ret %1
end
",
        )
        .with_module(
            "left",
            "\
!N2
use base inc
pub fn add_two %0:i32 -> i32
  %1:i32 = call inc %0
  %2:i32 = call inc %1
  ret %2
end
",
        )
        .with_module(
            "right",
            "\
!N2
use base inc
pub fn add_three %0:i32 -> i32
  %1:i32 = call inc %0
  %2:i32 = call inc %1
  %3:i32 = call inc %2
  ret %3
end
",
        );

    let main_src = "\
!N2
use left add_two
use right add_three

fn add_five %0:i32 -> i32
  %1:i32 = call add_two %0
  %2:i32 = call add_three %1
  ret %2
end
";

    let lowered = lower_frontend_source_with_loader("main", main_src, &loader)
        .expect("diamond import must deduplicate cleanly");
    assert_eq!(
        lowered.matches("fn base__inc ").count(),
        1,
        "diamond dependency `base__inc` must be emitted exactly once:\n{lowered}"
    );

    let (sys_mod, _) = compile_frontend_with_loader("main", main_src, &loader).unwrap();
    let so_path = unique_tmp_so("diamond");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("diamond .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let sym = CString::new("noesis_add_five").unwrap();
        let func: unsafe extern "C" fn(i32) -> i32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        assert_eq!(func(37), 42);
        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn modules_reject_wildcard_imports_private_symbols_and_implicit_visibility() {
    let loader = MemoryModuleLoader::new().with_module(
        "secret",
        "\
!N2
schema HiddenSchema
  x:u64
end

enum HiddenEnum
  a
  b
end

fn hidden_fn %0:i32 -> i32
  ret %0
end

pub fn public_fn %0:i32 -> i32
  ret %0
end
",
    );

    // 1. Wildcard `use secret *`
    let e_glob1 = lower_frontend_source_with_loader(
        "main",
        "!N2\nuse secret *\nfn f -> i32\n  ret 0\nend\n",
        &loader,
    )
    .expect_err("must reject `use secret *`");
    assert_eq!(e_glob1.kind, FrontendErrorKind::WildcardImportForbidden);

    // 2. Wildcard `use secret::*`
    let e_glob2 = lower_frontend_source_with_loader(
        "main",
        "!N2\nuse secret::*\nfn f -> i32\n  ret 0\nend\n",
        &loader,
    )
    .expect_err("must reject `use secret::*`");
    assert_eq!(e_glob2.kind, FrontendErrorKind::WildcardImportForbidden);

    // 3. Private fn import
    let e_priv_fn = lower_frontend_source_with_loader(
        "main",
        "!N2\nuse secret hidden_fn\nfn f %0:i32 -> i32\n  %1:i32 = call hidden_fn %0\n  ret %1\nend\n",
        &loader,
    )
    .expect_err("must reject private fn import");
    assert_eq!(e_priv_fn.kind, FrontendErrorKind::PrivateSymbol);

    // 4. Private schema import
    let e_priv_schema = lower_frontend_source_with_loader(
        "main",
        "!N2\nuse secret HiddenSchema\nfn f -> i32\n  ret 0\nend\n",
        &loader,
    )
    .expect_err("must reject private schema import");
    assert_eq!(e_priv_schema.kind, FrontendErrorKind::PrivateSymbol);

    // 5. Private enum import
    let e_priv_enum = lower_frontend_source_with_loader(
        "main",
        "!N2\nuse secret HiddenEnum\nfn f -> i32\n  ret 0\nend\n",
        &loader,
    )
    .expect_err("must reject private enum import");
    assert_eq!(e_priv_enum.kind, FrontendErrorKind::PrivateSymbol);

    // 6. Calling unimported `public_fn` without explicit `use` -> rejected!
    let e_unimported = lower_frontend_source_with_loader(
        "main",
        "!N2\nfn f %0:i32 -> i32\n  %1:i32 = call public_fn %0\n  ret %1\nend\n",
        &loader,
    )
    .expect_err("must reject unimported symbol call");
    assert_eq!(e_unimported.kind, FrontendErrorKind::UnknownSymbol);
}

#[test]
fn modules_detect_direct_and_transitive_import_cycles() {
    // Direct cycle: a -> b -> a
    let loader2 = MemoryModuleLoader::new()
        .with_module(
            "a",
            "!N2\nuse b fb\npub fn fa %0:i32 -> i32\n  %1:i32 = call fb %0\n  ret %1\nend\n",
        )
        .with_module(
            "b",
            "!N2\nuse a fa\npub fn fb %0:i32 -> i32\n  %1:i32 = call fa %0\n  ret %1\nend\n",
        );

    let err2 = lower_frontend_source_with_loader(
        "main",
        "!N2\nuse a fa\nfn main %0:i32 -> i32\n  %1:i32 = call fa %0\n  ret %1\nend\n",
        &loader2,
    )
    .expect_err("must detect a -> b -> a cycle");
    assert_eq!(err2.kind, FrontendErrorKind::ImportCycle);
    assert!(
        err2.message.contains("a -> b -> a"),
        "expected cycle trace in message, got: {}",
        err2.message
    );

    // Transitive 3-node cycle: a -> b -> c -> a
    let loader3 = MemoryModuleLoader::new()
        .with_module(
            "a",
            "!N2\nuse b fb\npub fn fa -> i32\n  %0:i32 = call fb\n  ret %0\nend\n",
        )
        .with_module(
            "b",
            "!N2\nuse c fc\npub fn fb -> i32\n  %0:i32 = call fc\n  ret %0\nend\n",
        )
        .with_module(
            "c",
            "!N2\nuse a fa\npub fn fc -> i32\n  %0:i32 = call fa\n  ret %0\nend\n",
        );

    let err3 = lower_frontend_source_with_loader(
        "main",
        "!N2\nuse a fa\nfn entry -> i32\n  %0:i32 = call fa\n  ret %0\nend\n",
        &loader3,
    )
    .expect_err("must detect 3-node cycle");
    assert_eq!(err3.kind, FrontendErrorKind::ImportCycle);
    assert!(
        err3.message.contains("a -> b -> c -> a"),
        "unexpected cycle message: {}",
        err3.message
    );
}

// ============================================================================
// 2. Compile-Time Monomorphized Generics Tests
// ============================================================================

#[test]
fn native_generic_functions_max_val_slice_sum_and_swap_idx_zero_overhead() {
    let src = "\
!N2
fn max_val<T:Ord> (%0:T %1:T) -> T
  %2:bool = gt %0 %1
  %3:T = sel %2 %0 %1
  ret %3
end

fn slice_sum<T:Num> (%0:ro<T>) -> T
  %1:usize = len %0
  %2:T = reduce_add 0 %1 %3
    %4:T = ld %0 %3
    yield %4
  ret %2
end

fn swap_idx<T> (%0:mut<T> %1:usize %2:usize) -> void
  %3:usize = len %0
  %4:bool = lt %1 %3
  if_cond %4
    %5:bool = lt %2 %3
    if_cond %5
      %7:T = ld %0 %1
      %8:T = ld %0 %2
      st %0 %1 %8
      st %0 %2 %7
    end
  end
  ret
end

fn max3_f32 %0:f32 %1:f32 %2:f32 -> f32
  %3:f32 = call max_val<f32> %0 %1
  %4:f32 = call max_val<f32> %3 %2
  ret %4
end

fn max_i64 %0:i64 %1:i64 -> i64
  %2:i64 = call max_val<i64> %0 %1
  ret %2
end

fn sum_f32 %0:ro<f32> -> f32
  %1:f32 = call slice_sum<f32> %0
  ret %1
end

fn sum_i64 %0:ro<i64> -> i64
  %1:i64 = call slice_sum<i64> %0
  ret %1
end

fn swap_ends_i32 %0:mut<i32> -> void
  %1:usize = len %0
  guard <= 2 %1
  %2:usize = sub %1 1
  call swap_idx<i32> %0 0 %2
  ret
end
";

    let lowered = lower_frontend_source(src).expect("generic functions must lower");
    // Verify deduplication: `max_val<f32>` was called twice, instantiated ONCE!
    assert_eq!(
        lowered.matches("fn max_val__f32 ").count(),
        1,
        "max_val__f32 must be deduplicated:\n{lowered}"
    );
    assert_eq!(lowered.matches("fn max_val__i64 ").count(), 1);
    assert_eq!(lowered.matches("fn slice_sum__f32 ").count(), 1);
    assert_eq!(lowered.matches("fn slice_sum__i64 ").count(), 1);
    assert_eq!(lowered.matches("fn swap_idx__i32 ").count(), 1);
    assert!(!lowered.contains("<T"));

    let (sys_mod, cert) = compile_frontend_to_sys(src).expect("monomorphized module must verify");
    // 1 load in slice_sum__f32 + 1 load in slice_sum__i64 + 2 loads + 2 stores in swap_idx__i32__vcall = 6
    assert_eq!(cert.total_eliminated_bounds_checks(), 6);

    let so_path = unique_tmp_so("generics_fns");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("generics .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let fn_max3: unsafe extern "C" fn(f32, f32, f32) -> f32 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_max3_f32").unwrap().as_ptr(),
        ));
        assert!((fn_max3(-3.5, 19.25, 7.0) - 19.25).abs() < 1e-6);

        let fn_maxi: unsafe extern "C" fn(i64, i64) -> i64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_max_i64").unwrap().as_ptr(),
        ));
        assert_eq!(fn_maxi(-100, -42), -42);

        let fn_sumf: unsafe extern "C" fn(*const f32, usize) -> f32 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_sum_f32").unwrap().as_ptr(),
        ));
        let fs_data = [1.5_f32, 2.5, 3.0, 4.0];
        assert!((fn_sumf(fs_data.as_ptr(), fs_data.len()) - 11.0).abs() < 1e-5);

        let fn_sumi: unsafe extern "C" fn(*const i64, usize) -> i64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_sum_i64").unwrap().as_ptr(),
        ));
        let is_data = [10_i64, -3, 25, 10];
        assert_eq!(fn_sumi(is_data.as_ptr(), is_data.len()), 42);

        let fn_swap: unsafe extern "C" fn(*mut i32, usize) = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_swap_ends_i32").unwrap().as_ptr(),
        ));
        let mut arr = [10_i32, 20, 30, 40];
        fn_swap(arr.as_mut_ptr(), arr.len());
        assert_eq!(arr, [40, 20, 30, 10]);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_generic_soa_schema_pair_and_generic_soa_kernel() {
    let src = "\
!N2
schema Pair<K, V> first:K second:V end

fn sum_second<K:Eq, V:Num> (%0:soa_ro<Pair<K, V>>) -> V
  %1:usize = len %0
  col_ro %2:ro<V> %0 second
  %3:V = reduce_add 0 %1 %4
    %5:V = ld %2 %4
    yield %5
  ret %3
end

fn scale_pairs (%0:soa_mut<Pair<u64, f32>> %1:f32) -> f32
  %2:usize = len %0
  %3:bool = gt %2 0
  if_cond %3
    col_mut %4:mut<f32> %0 second
    par_for %5 0 %2
      %6:f32 = ld %4 %5
      %7:f32 = mul %6 %1
      st %4 %5 %7
    end
  end
  %8:f32 = call sum_second<u64, f32> %0
  ret %8
end
";

    let lowered = lower_frontend_source(src).expect("generic schema Pair must lower");
    assert_eq!(
        lowered.matches("schema Pair__u64__f32").count(),
        1,
        "Pair__u64__f32 must be canonically mangled and emitted once:\n{lowered}"
    );
    assert!(lowered.contains("soa_mut<Pair__u64__f32>"));
    assert!(lowered.contains("soa_ro<Pair__u64__f32>"));

    let (sys_mod, cert) =
        compile_frontend_to_sys(src).expect("generic SoA module must pass formal verifier");
    assert_eq!(cert.total_eliminated_bounds_checks(), 3);

    let so_path = unique_tmp_so("generic_soa");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("generic SoA .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let sym = CString::new("noesis_scale_pairs").unwrap();
        let func: unsafe extern "C" fn(*mut u64, *mut f32, usize, f32) -> f32 =
            std::mem::transmute(dlsym(handle, sym.as_ptr()));
        let mut keys = [1_u64, 2, 3, 4];
        let mut vals = [1.0_f32, 2.0, 3.0, 4.0];
        let total = func(keys.as_mut_ptr(), vals.as_mut_ptr(), keys.len(), 2.5);
        assert!((total - 25.0).abs() < 1e-4);
        assert_eq!(vals, [2.5, 5.0, 7.5, 10.0]);
        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_transitive_generic_calls_and_eq_constraint_on_bool() {
    let src = "\
!N2
fn max_val<T:Ord> %0:T %1:T -> T
  %2:bool = gt %0 %1
  %3:T = sel %2 %0 %1
  ret %3
end

fn clamp_lo_twice<T:Ord> %0:T %1:T %2:T -> T
  %3:T = call max_val<T> %0 %1
  %4:T = call max_val<T> %3 %2
  ret %4
end

fn count_eq<T:Eq> %0:ro<T> %1:T -> u64
  %2:usize = len %0
  %3:u64 = reduce_add 0 %2 %4
    %5:T = ld %0 %4
    %6:bool = eq %5 %1
    %7:u64 = sel %6 1 0
    yield %7
  ret %3
end

fn run_clamp %0:i32 %1:i32 %2:i32 -> i32
  %3:i32 = call clamp_lo_twice<i32> %0 %1 %2
  ret %3
end

fn count_trues %0:ro<bool> -> u64
  %1:u64 = call count_eq<bool> %0 true
  ret %1
end
";

    let (sys_mod, _) =
        compile_frontend_to_sys(src).expect("transitive generics + Eq<bool> must verify");
    let so_path = unique_tmp_so("transitive_generics");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect(".so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let fn_clamp: unsafe extern "C" fn(i32, i32, i32) -> i32 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_run_clamp").unwrap().as_ptr(),
        ));
        assert_eq!(fn_clamp(5, 20, 12), 20);

        let fn_bools: unsafe extern "C" fn(*const bool, usize) -> u64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_count_trues").unwrap().as_ptr(),
        ));
        let flags = [true, false, true, true, false];
        assert_eq!(fn_bools(flags.as_ptr(), flags.len()), 3);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn generics_reject_constraint_violations_and_arity_mismatches() {
    // 1. `max_val<bool>` violates `Ord`
    let bad_ord = "\
!N2
fn max_val<T:Ord> (%0:T %1:T) -> T
  %2:bool = gt %0 %1
  %3:T = sel %2 %0 %1
  ret %3
end
fn caller %0:bool %1:bool -> bool
  %2:bool = call max_val<bool> %0 %1
  ret %2
end
";
    let e1 = lower_frontend_source(bad_ord).expect_err("Ord must reject bool");
    assert_eq!(e1.kind, FrontendErrorKind::ConstraintViolation);

    // 2. `Float` rejects `i32`
    let bad_float = "\
!N2
fn sq<T:Float> %0:T -> T
  %1:T = mul %0 %0
  ret %1
end
fn caller %0:i32 -> i32
  %1:i32 = call sq<i32> %0
  ret %1
end
";
    let e2 = lower_frontend_source(bad_float).expect_err("Float must reject i32");
    assert_eq!(e2.kind, FrontendErrorKind::ConstraintViolation);

    // 3. `Int` rejects `f32`
    let bad_int = "\
!N2
fn mask1<T:Int> %0:T -> T
  %1:T = and %0 1
  ret %1
end
fn caller %0:f32 -> f32
  %1:f32 = call mask1<f32> %0
  ret %1
end
";
    let e3 = lower_frontend_source(bad_int).expect_err("Int must reject f32");
    assert_eq!(e3.kind, FrontendErrorKind::ConstraintViolation);

    // 4. `Num` rejects `bool`
    let bad_num = "\
!N2
fn dbl<T:Num> %0:T -> T
  %1:T = add %0 %0
  ret %1
end
fn caller %0:bool -> bool
  %1:bool = call dbl<bool> %0
  ret %1
end
";
    let e4 = lower_frontend_source(bad_num).expect_err("Num must reject bool");
    assert_eq!(e4.kind, FrontendErrorKind::ConstraintViolation);

    // 5. Missing type arguments on generic call
    let bad_missing = "\
!N2
fn id<T> %0:T -> T
  ret %0
end
fn caller %0:i32 -> i32
  %1:i32 = call id %0
  ret %1
end
";
    let e5 = lower_frontend_source(bad_missing).expect_err("missing type args must fail");
    assert_eq!(e5.kind, FrontendErrorKind::GenericArityMismatch);

    // 6. Wrong arity on generic call & generic schema
    let bad_arity = "\
!N2
fn id<T> %0:T -> T
  ret %0
end
fn caller %0:i32 -> i32
  %1:i32 = call id<i32, i64> %0
  ret %1
end
";
    let e6 = lower_frontend_source(bad_arity).expect_err("extra type arg must fail");
    assert_eq!(e6.kind, FrontendErrorKind::GenericArityMismatch);

    let bad_schema_arity = "\
!N2
schema Pair<K, V> first:K second:V end
fn f %0:soa_ro<Pair<u64>> -> usize
  %1:usize = len %0
  ret %1
end
";
    let e7 = lower_frontend_source(bad_schema_arity).expect_err("schema arity mismatch must fail");
    assert_eq!(e7.kind, FrontendErrorKind::GenericArityMismatch);
}

// ============================================================================
// 3. Tagged Algebraic `enum` & Exhaustive `match` Tests
// ============================================================================

#[test]
fn native_enum_token_dynamic_var_match_and_bounds_proven_span_indexing() {
    let src = "\
!N2
enum Token
  num(f64)
  span(usize, usize)
  eof
end

fn eval_token %t:Token %buf:ro<u8> -> f64
  %n:usize = len %buf
  match %t Token
    case num(%v)
      ret %v
    case span(%s, %e)
      %ok_e:bool = le %e %n
      if_cond %ok_e
        %ok_s:bool = le %s %e
        if_cond %ok_s
          var %acc:u64 = 0
          for_range %i %s %e
            %b:u8 = ld %buf %i
            %bu:u64 = cast u64 %b
            %next:u64 = add %acc %bu
            set %acc = %next
          end
          %res:f64 = cast f64 %acc
          ret %res
        end
      end
      ret -2.0
    case eof
      ret -1.0
  end
end

fn dispatch_token %kind:u32 %val:f64 %a:usize %b:usize %buf:ro<u8> -> f64
  var %t:Token = enum_make Token::eof
  %is_num:bool = eq %kind 0
  if_cond %is_num
    set %t = enum_make Token::num %val
  else_br
    %is_span:bool = eq %kind 1
    if_cond %is_span
      set %t = enum_make Token::span %a %b
    end
  end
  %out:f64 = call eval_token %t %buf
  ret %out
end

fn sel_token_demo %pick:bool %x:f64 -> f64
  %t1:Token = enum_make Token::num %x
  %t2:Token = enum_make Token::eof
  %chosen:Token = sel %pick %t1 %t2
  match %chosen Token
    case num(%v)
      %d:f64 = mul %v 2.0
      ret %d
    case span(%s, %e)
      ret 0.0
    case eof
      ret -9.0
  end
end
";

    let (sys_mod, cert) =
        compile_frontend_to_sys(src).expect("enum/match module must lower and verify 0-BC");
    assert_eq!(cert.total_eliminated_bounds_checks(), 1);

    let so_path = unique_tmp_so("enum_token");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("enum .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let fn_dispatch: unsafe extern "C" fn(u32, f64, usize, usize, *const u8, usize) -> f64 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_dispatch_token").unwrap().as_ptr(),
            ));
        let buf = [10_u8, 20, 30, 40, 50];

        // Variant 0: Token::num(3.25) -> 3.25
        assert!((fn_dispatch(0, 3.25, 0, 0, buf.as_ptr(), buf.len()) - 3.25).abs() < 1e-9);
        // Variant 1: Token::span(1, 4) -> buf[1]+buf[2]+buf[3] = 20+30+40 = 90.0
        assert!((fn_dispatch(1, 0.0, 1, 4, buf.as_ptr(), buf.len()) - 90.0).abs() < 1e-9);
        // Variant 1 out of range guard -> -2.0
        assert!((fn_dispatch(1, 0.0, 2, 99, buf.as_ptr(), buf.len()) - (-2.0)).abs() < 1e-9);
        // Variant 2: Token::eof -> -1.0
        assert!((fn_dispatch(2, 0.0, 0, 0, buf.as_ptr(), buf.len()) - (-1.0)).abs() < 1e-9);

        let fn_sel: unsafe extern "C" fn(bool, f64) -> f64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_sel_token_demo").unwrap().as_ptr(),
        ));
        assert!((fn_sel(true, 21.0) - 42.0).abs() < 1e-9);
        assert!((fn_sel(false, 21.0) - (-9.0)).abs() < 1e-9);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn enum_rejects_non_exhaustive_match_and_duplicate_arms() {
    let missing_eof = "\
!N2
enum Token
  num(f64)
  span(usize, usize)
  eof
end
fn f %0:f64 -> f64
  %t:Token = enum_make Token::num %0
  match %t Token
    case num(%v)
      ret %v
    case span(%s, %e)
      ret 0.0
  end
end
";
    let e_non_ex = lower_frontend_source(missing_eof).expect_err("must reject missing variant");
    assert_eq!(e_non_ex.kind, FrontendErrorKind::NonExhaustiveMatch);
    assert!(
        e_non_ex.message.contains("eof"),
        "expected missing variant name `eof`: {}",
        e_non_ex.message
    );

    let dup_arm = "\
!N2
enum Token
  num(f64)
  eof
end
fn f %0:f64 -> f64
  %t:Token = enum_make Token::num %0
  match %t Token
    case num(%v)
      ret %v
    case num(%w)
      ret %w
    case eof
      ret 0.0
  end
end
";
    let e_dup = lower_frontend_source(dup_arm).expect_err("must reject duplicate arm");
    assert_eq!(e_dup.kind, FrontendErrorKind::DuplicateMatchArm);
}

#[test]
fn enum_rejects_unknown_variants_and_payload_arity_or_type_mismatches() {
    // 1. Unknown variant in `match`
    let bad_match_var = "\
!N2
enum Token
  num(f64)
  eof
end
fn f -> f64
  %t:Token = enum_make Token::eof
  match %t Token
    case num(%v)
      ret %v
    case eof
      ret 0.0
    case ghost
      ret 1.0
  end
end
";
    assert_eq!(
        lower_frontend_source(bad_match_var).unwrap_err().kind,
        FrontendErrorKind::UnknownEnumVariant
    );

    // 2. Unknown variant in `enum_make`
    let bad_make_var = "\
!N2
enum Token
  num(f64)
  eof
end
fn f -> f64
  %t:Token = enum_make Token::nope
  ret 0.0
end
";
    assert_eq!(
        lower_frontend_source(bad_make_var).unwrap_err().kind,
        FrontendErrorKind::UnknownEnumVariant
    );

    // 3. Payload arity mismatch in `enum_make`
    let bad_make_arity = "\
!N2
enum Token
  span(usize, usize)
  eof
end
fn f %0:usize -> usize
  %t:Token = enum_make Token::span %0
  ret 0
end
";
    assert_eq!(
        lower_frontend_source(bad_make_arity).unwrap_err().kind,
        FrontendErrorKind::EnumPayloadMismatch
    );

    // 4. Payload arity mismatch in `case`
    let bad_case_arity = "\
!N2
enum Token
  span(usize, usize)
  eof
end
fn f %0:usize %1:usize -> usize
  %t:Token = enum_make Token::span %0 %1
  match %t Token
    case span(%only_one)
      ret %only_one
    case eof
      ret 0
  end
end
";
    assert_eq!(
        lower_frontend_source(bad_case_arity).unwrap_err().kind,
        FrontendErrorKind::EnumPayloadMismatch
    );

    // 5. Payload TYPE mismatch in `enum_make` (`i32` passed where `f64` required)
    let bad_make_ty = "\
!N2
enum Token
  num(f64)
  eof
end
fn f %0:i32 -> f64
  %t:Token = enum_make Token::num %0
  ret 0.0
end
";
    assert_eq!(
        lower_frontend_source(bad_make_ty).unwrap_err().kind,
        FrontendErrorKind::EnumPayloadMismatch
    );

    // 6. Explicit binder type annotation mismatch
    let bad_binder_ty = "\
!N2
enum Token
  num(f64)
  eof
end
fn f %0:f64 -> f64
  %t:Token = enum_make Token::num %0
  match %t Token
    case num(%v:i32)
      ret 0.0
    case eof
      ret 0.0
  end
end
";
    assert_eq!(
        lower_frontend_source(bad_binder_ty).unwrap_err().kind,
        FrontendErrorKind::EnumPayloadMismatch
    );
}

#[test]
fn enum_brace_syntax_and_variant_named_str_coexist_with_str_capability() {
    let src = "\
!N2
enum Token { num(f64) str(usize, usize) eof }

fn span_len_from_str %s:str -> usize
  %n:usize = str_len %s
  %t:Token = enum_make Token::str 0 %n
  match %t Token
    case num(%v)
      ret 0
    case str(%lo, %hi)
      %d:usize = sub %hi %lo
      ret %d
    case eof
      ret 0
  end
end
";

    let (sys_mod, _) =
        compile_frontend_to_sys(src).expect("brace enum with `str` variant + `str` type must work");
    let so_path = unique_tmp_so("enum_brace_str");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect(".so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let func: unsafe extern "C" fn(*const u8, usize) -> usize = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_span_len_from_str").unwrap().as_ptr(),
        ));
        let txt = "Νόησις";
        assert_eq!(func(txt.as_ptr(), txt.len()), txt.len());
        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

// ============================================================================
// 4. Validated UTF-8 `str` Capability Tests
// ============================================================================

#[test]
fn native_utf8_str_validate_valid_ascii_greek_cjk_emoji_and_str_primitives() {
    let src = "\
!N2
fn validate_bytes %bytes:ro<u8> -> res<usize, u32>
  %r:res<usize, u32> = str_validate %bytes
  ret %r
end

fn get_len %s:str -> usize
  %n:usize = str_len %s
  ret %n
end

fn get_is_ascii %s:str -> bool
  %a:bool = str_is_ascii %s
  ret %a
end

fn get_byte_checked %s:str %idx:usize -> u8
  %n:usize = str_len %s
  %ok:bool = lt %idx %n
  if_cond %ok
    %b:u8 = str_byte %s %idx
    ret %b
  end
  ret 0
end
";

    let (sys_mod, cert) =
        compile_frontend_to_sys(src).expect("UTF-8 str module must verify with 0 bounds checks");
    // 7 proven loads in __noesis_utf8_validate + 1 in __noesis_str_is_ascii + 1 in get_byte_checked = 9!
    assert_eq!(cert.total_eliminated_bounds_checks(), 9);

    let so_path = unique_tmp_so("utf8_valid");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("UTF-8 .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let fn_val: unsafe extern "C" fn(*const u8, usize) -> CResUsizeU32 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_validate_bytes").unwrap().as_ptr(),
            ));
        let fn_len: unsafe extern "C" fn(*const u8, usize) -> usize = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_get_len").unwrap().as_ptr(),
        ));
        let fn_ascii: unsafe extern "C" fn(*const u8, usize) -> bool = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_get_is_ascii").unwrap().as_ptr(),
        ));
        let fn_byte: unsafe extern "C" fn(*const u8, usize, usize) -> u8 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_get_byte_checked").unwrap().as_ptr(),
            ));

        let valid_cases: &[(&str, bool)] = &[
            ("", true),
            ("Noesis !N2 2026", true),
            ("\x00\x7F", true),
            ("Νόησις", false),              // 2-byte Greek
            ("日本語", false),              // 3-byte CJK
            ("🚀", false),                  // 4-byte emoji U+1F680
            ("Hi Νόησις 🚀!", false),       // mixed 1+2+4-byte
            ("\u{0080}\u{07FF}", false),    // 2-byte min/max
            ("\u{0800}\u{D7FF}", false),    // 3-byte min & pre-surrogate
            ("\u{E000}\u{FFFF}", false),    // 3-byte post-surrogate & max
            ("\u{10000}\u{10FFFF}", false), // 4-byte min & max Unicode scalar
        ];

        for &(s, expect_ascii) in valid_cases {
            let bytes = s.as_bytes();
            let ptr = if bytes.is_empty() {
                std::ptr::null()
            } else {
                bytes.as_ptr()
            };
            let res = fn_val(ptr, bytes.len());
            assert_eq!(
                res,
                CResUsizeU32 {
                    is_ok: true,
                    ok: bytes.len(),
                    err: 0,
                },
                "valid UTF-8 `{s:?}` failed validation"
            );
            assert_eq!(fn_len(ptr, bytes.len()), bytes.len());
            assert_eq!(
                fn_ascii(ptr, bytes.len()),
                expect_ascii,
                "str_is_ascii mismatch on `{s:?}`"
            );
            for (i, &b) in bytes.iter().enumerate() {
                assert_eq!(fn_byte(ptr, bytes.len(), i), b);
            }
            assert_eq!(fn_byte(ptr, bytes.len(), bytes.len()), 0);
        }

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_utf8_str_validate_rejects_overlong_surrogate_out_of_range_and_truncated() {
    let src = "\
!N2
fn validate_utf8 %0:ro<u8> -> res<usize, u32>
  %1:res<usize, u32> = str_validate %0
  ret %1
end
";
    let (sys_mod, _) = compile_frontend_to_sys(src).expect("validator must verify");
    let so_path = unique_tmp_so("utf8_invalid");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("validator .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let fn_val: unsafe extern "C" fn(*const u8, usize) -> CResUsizeU32 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_validate_utf8").unwrap().as_ptr(),
            ));

        let invalid_cases: &[(&[u8], u32, &str)] = &[
            // Stray continuation bytes
            (&[0x80], UTF8_ERR_INVALID_LEAD, "stray 0x80"),
            (&[0xBF], UTF8_ERR_INVALID_LEAD, "stray 0xBF"),
            // Overlong 2-byte
            (
                &[0xC0, 0xAF],
                UTF8_ERR_OVERLONG,
                "overlong 2-byte 0xC0 0xAF",
            ),
            (
                &[0xC1, 0xBF],
                UTF8_ERR_OVERLONG,
                "overlong 2-byte 0xC1 0xBF",
            ),
            // Overlong 3-byte
            (
                &[0xE0, 0x80, 0xAF],
                UTF8_ERR_OVERLONG,
                "overlong 3-byte 0xE0 0x80",
            ),
            (
                &[0xE0, 0x9F, 0xBF],
                UTF8_ERR_OVERLONG,
                "overlong 3-byte 0xE0 0x9F",
            ),
            // Overlong 4-byte
            (
                &[0xF0, 0x80, 0x80, 0xAF],
                UTF8_ERR_OVERLONG,
                "overlong 4-byte 0xF0 0x80",
            ),
            (
                &[0xF0, 0x8F, 0xBF, 0xBF],
                UTF8_ERR_OVERLONG,
                "overlong 4-byte 0xF0 0x8F",
            ),
            // UTF-16 surrogates U+D800..U+DFFF
            (&[0xED, 0xA0, 0x80], UTF8_ERR_SURROGATE, "surrogate U+D800"),
            (&[0xED, 0xAD, 0xBF], UTF8_ERR_SURROGATE, "surrogate U+DB7F"),
            (&[0xED, 0xBF, 0xBF], UTF8_ERR_SURROGATE, "surrogate U+DFFF"),
            // Above U+10FFFF
            (&[0xF4, 0x90, 0x80, 0x80], UTF8_ERR_OUT_OF_RANGE, "U+110000"),
            (
                &[0xF5, 0x80, 0x80, 0x80],
                UTF8_ERR_OUT_OF_RANGE,
                "lead 0xF5",
            ),
            (&[0xFE], UTF8_ERR_OUT_OF_RANGE, "lead 0xFE"),
            (&[0xFF], UTF8_ERR_OUT_OF_RANGE, "lead 0xFF"),
            // Truncated sequences
            (&[0xCE], UTF8_ERR_TRUNCATED, "truncated 2-byte"),
            (&[0xE2, 0x82], UTF8_ERR_TRUNCATED, "truncated 3-byte"),
            (&[0xF0, 0x9F, 0x9A], UTF8_ERR_TRUNCATED, "truncated 4-byte"),
            (
                b"hello\xCE",
                UTF8_ERR_TRUNCATED,
                "trailing truncated 2-byte",
            ),
            // Bad continuation bytes
            (&[0xC2, 0x20], UTF8_ERR_BAD_CONT, "bad 2-byte cont"),
            (&[0xE2, 0x28, 0xA1], UTF8_ERR_BAD_CONT, "bad 3-byte cont1"),
            (&[0xE2, 0x82, 0x28], UTF8_ERR_BAD_CONT, "bad 3-byte cont2"),
            (
                &[0xF0, 0x9F, 0x20, 0x80],
                UTF8_ERR_BAD_CONT,
                "bad 4-byte cont2",
            ),
            (
                &[0xF0, 0x9F, 0x9A, 0xFF],
                UTF8_ERR_BAD_CONT,
                "bad 4-byte cont3",
            ),
        ];

        for &(bytes, expected_err, desc) in invalid_cases {
            assert!(
                std::str::from_utf8(bytes).is_err(),
                "test corpus bug: {desc} should be invalid UTF-8"
            );
            let res = fn_val(bytes.as_ptr(), bytes.len());
            assert!(
                !res.is_ok && res.err == expected_err,
                "case `{desc}`: expected err {expected_err}, got {res:?}"
            );
        }

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn native_utf8_validator_matches_rust_std_from_utf8_across_boundary_corpus() {
    let src = "\
!N2
fn validate_utf8 %0:ro<u8> -> res<usize, u32>
  %1:res<usize, u32> = str_validate %0
  ret %1
end
";
    let (sys_mod, _) = compile_frontend_to_sys(src).unwrap();
    let so_path = unique_tmp_so("utf8_parity");
    compile_shared_lib(&sys_mod, "noesis", &so_path).unwrap();

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());
        let fn_val: unsafe extern "C" fn(*const u8, usize) -> CResUsizeU32 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_validate_utf8").unwrap().as_ptr(),
            ));

        let leads: &[u8] = &[
            0x00, 0x7F, 0x80, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1, 0xED, 0xEE, 0xEF, 0xF0,
            0xF1, 0xF4, 0xF5, 0xFF,
        ];
        let conts: &[u8] = &[0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0];

        // All 1-byte sequences (0x00..=0xFF)
        for b0 in 0u8..=255 {
            let buf = [b0];
            let got = fn_val(buf.as_ptr(), 1);
            assert_eq!(
                got.is_ok,
                std::str::from_utf8(&buf).is_ok(),
                "1-byte {b0:#x}"
            );
        }
        // Boundary 2-byte sequences
        for &b0 in leads {
            for &b1 in conts {
                let buf = [b0, b1];
                let got = fn_val(buf.as_ptr(), 2);
                assert_eq!(
                    got.is_ok,
                    std::str::from_utf8(&buf).is_ok(),
                    "2-byte [{b0:#x}, {b1:#x}]"
                );
            }
        }
        // Boundary 3-byte sequences
        for &b0 in leads {
            for &b1 in conts {
                for &b2 in &[0x7F_u8, 0x80, 0xBF, 0xC0] {
                    let buf = [b0, b1, b2];
                    let got = fn_val(buf.as_ptr(), 3);
                    assert_eq!(
                        got.is_ok,
                        std::str::from_utf8(&buf).is_ok(),
                        "3-byte [{b0:#x}, {b1:#x}, {b2:#x}]"
                    );
                }
            }
        }
        // Boundary 4-byte sequences
        for &b0 in &[0xEF_u8, 0xF0, 0xF1, 0xF4, 0xF5] {
            for &b1 in conts {
                for &b2 in &[0x7F_u8, 0x80, 0xBF] {
                    for &b3 in &[0x80_u8, 0xBF, 0xC0] {
                        let buf = [b0, b1, b2, b3];
                        let got = fn_val(buf.as_ptr(), 4);
                        assert_eq!(
                            got.is_ok,
                            std::str::from_utf8(&buf).is_ok(),
                            "4-byte [{b0:#x}, {b1:#x}, {b2:#x}, {b3:#x}]"
                        );
                    }
                }
            }
        }

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}

#[test]
fn utf8_str_rejects_unvalidated_slices_wrong_types_and_unproven_bounds() {
    // 1. Passing unvalidated `ro<u8>` to `str_len` -> Utf8TypeError
    let bad_unvalidated = "\
!N2
fn f %0:ro<u8> -> usize
  %1:usize = str_len %0
  ret %1
end
";
    assert_eq!(
        lower_frontend_source(bad_unvalidated).unwrap_err().kind,
        FrontendErrorKind::Utf8TypeError
    );

    // 2. Passing `ro<f32>` to `str_validate` -> Utf8TypeError
    let bad_f32 = "\
!N2
fn f %0:ro<f32> -> res<usize, u32>
  %1:res<usize, u32> = str_validate %0
  ret %1
end
";
    assert_eq!(
        lower_frontend_source(bad_f32).unwrap_err().kind,
        FrontendErrorKind::Utf8TypeError
    );

    // 3. Returning `str` -> Utf8TypeError
    let bad_ret = "\
!N2
fn f %0:str -> str
  ret %0
end
";
    assert_eq!(
        lower_frontend_source(bad_ret).unwrap_err().kind,
        FrontendErrorKind::Utf8TypeError
    );

    // 4. Unproven `str_byte` index -> rejected by formal prover (`ProofError`)!
    let bad_oob = "\
!N2
fn f %0:str %1:usize -> u8
  %2:u8 = str_byte %0 %1
  ret %2
end
";
    let err = compile_frontend_to_sys(bad_oob).expect_err("unproven str_byte must fail prover");
    assert_eq!(err.kind, FrontendErrorKind::ProofError);
    assert!(
        err.message.contains("UNPROVEN BOUNDS"),
        "expected UNPROVEN BOUNDS, got: {}",
        err.message
    );

    // 5. Passing unvalidated `ro<u8>` to a callee expecting `str` -> rejected!
    let bad_call_str = "\
!N2
fn expects_str %0:str -> bool
  %1:bool = str_is_ascii %0
  ret %1
end
fn caller %0:ro<u8> -> bool
  %1:bool = call expects_str %0
  ret %1
end
";
    assert_eq!(
        lower_frontend_source(bad_call_str).unwrap_err().kind,
        FrontendErrorKind::Utf8TypeError
    );

    // 6. Refinement subtyping (`str <: ro<u8>`): passing `str` to generic `ro<u8>` succeeds!
    let ok_subtype = "\
!N2
fn byte_sum<T:Num> (%0:ro<T>) -> T
  %1:usize = len %0
  %2:T = reduce_add 0 %1 %3
    %4:T = ld %0 %3
    yield %4
  ret %2
end
fn sum_str_bytes %s:str -> u8
  %1:u8 = call byte_sum<u8> %s
  ret %1
end
";
    compile_frontend_to_sys(ok_subtype).expect("str <: ro<u8> refinement subtyping must verify");
}

// ============================================================================
// 5. Full End-to-End Integration (All 4 Features Combined on Disk -> Native .so)
// ============================================================================

#[test]
fn native_end_to_end_multifile_generics_soa_enum_and_utf8_str() {
    let dir = unique_tmp_dir("e2e_all");

    fs::write(
        dir.join("math.noe"),
        "\
!N2
pub fn max_val<T:Ord> (%0:T %1:T) -> T
  %2:bool = gt %0 %1
  %3:T = sel %2 %0 %1
  ret %3
end
",
    )
    .unwrap();

    fs::write(
        dir.join("types.noe"),
        "\
!N2
pub schema Entry<K, V>
  key:K
  val:V
end

pub enum Query
  boost(f64)
  range(usize, usize)
  empty
end
",
    )
    .unwrap();

    fs::write(
        dir.join("text.noe"),
        "\
!N2
pub fn check_tag %0:ro<u8> -> res<usize, u32>
  %1:res<usize, u32> = str_validate %0
  ret %1
end

pub fn ascii_bonus %0:str -> f64
  %1:bool = str_is_ascii %0
  %2:f64 = sel %1 10.0 100.0
  ret %2
end
",
    )
    .unwrap();

    let main_path = dir.join("main.noe");
    fs::write(
        &main_path,
        "\
!N2
use math max_val as best
use types Entry
use types Query
use text check_tag
use text ascii_bonus

fn run_engine %tbl:soa_ro<Entry<u64, f64>> %label:str %mode:u32 %boost:f64 -> f64
  %n:usize = len %tbl
  col_ro %vals:ro<f64> %tbl val
  var %q:Query = enum_make Query::empty
  %m0:bool = eq %mode 0
  if_cond %m0
    set %q = enum_make Query::boost %boost
  else_br
    %m1:bool = eq %mode 1
    if_cond %m1
      set %q = enum_make Query::range 0 %n
    end
  end
  %bonus:f64 = call ascii_bonus %label
  match %q Query
    case boost(%b)
      %top:f64 = call best<f64> %b %bonus
      ret %top
    case range(%lo, %hi)
      %ok:bool = le %hi %n
      if_cond %ok
        var %sum:f64 = 0.0
        for_range %i %lo %hi
          %v:f64 = ld %vals %i
          %ns:f64 = add %sum %v
          set %sum = %ns
        end
        %tot:f64 = add %sum %bonus
        ret %tot
      end
      ret 0.0
    case empty
      ret %bonus
  end
end

fn validate_label %raw:ro<u8> -> res<usize, u32>
  %r:res<usize, u32> = call check_tag %raw
  ret %r
end
",
    )
    .unwrap();

    let (sys_mod, cert) =
        compile_frontend_file(&main_path).expect("full 4-feature multi-file project must verify");
    // 7 loads in __noesis_utf8_validate + 1 in __noesis_str_is_ascii + 1 in run_engine = 9
    assert_eq!(cert.total_eliminated_bounds_checks(), 9);

    let so_path = unique_tmp_so("e2e_all");
    compile_shared_lib(&sys_mod, "noesis", &so_path).expect("full project .so must compile");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null());

        let fn_engine: unsafe extern "C" fn(
            *const u64,
            *const f64,
            usize,
            *const u8,
            usize,
            u32,
            f64,
        ) -> f64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_run_engine").unwrap().as_ptr(),
        ));
        let fn_val: unsafe extern "C" fn(*const u8, usize) -> CResUsizeU32 =
            std::mem::transmute(dlsym(
                handle,
                CString::new("noesis_validate_label").unwrap().as_ptr(),
            ));

        let keys = [1_u64, 2, 3];
        let vals = [1.5_f64, 2.5, 6.0]; // sum = 10.0
        let ascii_lbl = "fast"; // bonus = 10.0
        let greek_lbl = "Νόησις"; // bonus = 100.0

        // mode 0 (boost): max(25.0, 10.0) = 25.0; max(25.0, 100.0) = 100.0
        assert!(
            (fn_engine(
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len(),
                ascii_lbl.as_ptr(),
                ascii_lbl.len(),
                0,
                25.0
            ) - 25.0)
                .abs()
                < 1e-9
        );
        assert!(
            (fn_engine(
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len(),
                greek_lbl.as_ptr(),
                greek_lbl.len(),
                0,
                25.0
            ) - 100.0)
                .abs()
                < 1e-9
        );

        // mode 1 (range): sum(vals) + bonus = 10.0 + 100.0 = 110.0
        assert!(
            (fn_engine(
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len(),
                greek_lbl.as_ptr(),
                greek_lbl.len(),
                1,
                0.0
            ) - 110.0)
                .abs()
                < 1e-9
        );

        // mode 2 (empty): bonus = 10.0
        assert!(
            (fn_engine(
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len(),
                ascii_lbl.as_ptr(),
                ascii_lbl.len(),
                2,
                0.0
            ) - 10.0)
                .abs()
                < 1e-9
        );

        // validate_label on emoji vs surrogate
        let emoji = "🚀";
        assert_eq!(
            fn_val(emoji.as_ptr(), emoji.len()),
            CResUsizeU32 {
                is_ok: true,
                ok: 4,
                err: 0,
            }
        );
        let bad = [0xED_u8, 0xA0, 0x80];
        let bad_res = fn_val(bad.as_ptr(), bad.len());
        assert!(!bad_res.is_ok && bad_res.err == UTF8_ERR_SURROGATE);

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
    let _ = fs::remove_dir_all(&dir);
}
