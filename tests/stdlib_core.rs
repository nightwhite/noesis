use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::core_lib::{
    compile_core_module_llvm, compile_core_module_no_std_obj, core_modules, get_core_module,
    verify_all_core_modules, CoreModuleLoader,
};
use noesis::nir::{blake3_256, compile_nir_llvm, digest_to_hex, lower_n2_module};
use noesis::sys::{
    compile_frontend_with_loader, FrontendErrorKind, MemoryModuleLoader, UTF8_ERR_BAD_CONT,
    UTF8_ERR_INVALID_LEAD, UTF8_ERR_OUT_OF_RANGE, UTF8_ERR_OVERLONG, UTF8_ERR_SURROGATE,
    UTF8_ERR_TRUNCATED,
};
use noesis::{CrateType, LlvmBuildOptions, TargetSpec, TargetTriple};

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
    PathBuf::from(format!("/tmp/noesis_core_{tag}_{pid}_{seq}.{ext}"))
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResUsizeU32 {
    is_ok: bool,
    ok: usize,
    err: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CResU64U32 {
    is_ok: bool,
    ok: u64,
    err: u32,
}

struct LoadedCoreLib {
    handle: *mut c_void,
    path: PathBuf,
}

impl LoadedCoreLib {
    fn load_module(name: &str) -> Self {
        let path = tmp_artifact(name, "so");
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
            .with_prefix("noesis");
        compile_core_module_llvm(name, &opts, &path)
            .unwrap_or_else(|e| panic!("failed to compile core::{name} to .so: {e}"));
        Self::open(path)
    }

    fn open(path: PathBuf) -> Self {
        let c_path = CString::new(path.to_str().unwrap()).unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        assert!(
            !handle.is_null(),
            "dlopen failed on compiled library at {}",
            path.display()
        );
        Self { handle, path }
    }

    unsafe fn sym<T>(&self, name: &str) -> T {
        let c_name = CString::new(name).unwrap();
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        assert!(
            !ptr.is_null(),
            "missing exported symbol `{name}` in {}",
            self.path.display()
        );
        unsafe { std::mem::transmute_copy(&ptr) }
    }
}

impl Drop for LoadedCoreLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

/// Deterministic xorshift64* PRNG for reproducible differential stress tests.
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

// ===========================================================================
// 1. Registry, Formal Verification & Bare-Metal `no_std` Object Compilation
// ===========================================================================

#[test]
fn core_registry_and_metadata_complete() {
    let mods = core_modules();
    assert_eq!(mods.len(), 9, "expected exactly 9 noesis::core modules");

    let expected = [
        "arena_vec",
        "swisstable",
        "btree",
        "sort",
        "json_tape",
        "lz4",
        "blake3",
        "utf8",
        "q8_tensor",
    ];
    for name in expected {
        let by_short = get_core_module(name).expect("module lookup by short name failed");
        let canonical = format!("core::{name}");
        let by_full = get_core_module(&canonical).expect("module lookup by canonical path failed");
        assert_eq!(by_short, by_full);
        assert_eq!(by_short.module_path, canonical);
        assert!(!by_short.exports.is_empty());
        assert!(by_short.source.trim_start().starts_with("!N2"));
        assert!(
            !by_short.source.contains("!N2 trusted"),
            "{canonical} must never use `trusted`"
        );
    }
    assert!(get_core_module("nonexistent_module").is_none());
}

#[test]
fn core_verify_all_nine_modules_zero_unsafe_and_positive_eliminated_bc() {
    let report = verify_all_core_modules().expect("all 9 core modules must formally verify");
    assert_eq!(report.modules.len(), 9);
    assert!(
        report.total_functions >= 35,
        "expected rich core stdlib surface, got {} functions",
        report.total_functions
    );
    assert!(
        report.total_eliminated_bounds_checks >= 150,
        "expected substantial statically eliminated bounds checks, got {}",
        report.total_eliminated_bounds_checks
    );
    for m in &report.modules {
        assert!(
            m.eliminated_bounds_checks > 0,
            "{} must have positive statically eliminated bounds checks",
            m.module_path
        );
        assert_eq!(m.blake3_hex.len(), 64);
        println!(
            "  verified {:<18} | fns={:<2} | eliminated_bc={:<3} | blake3={}...",
            m.module_path,
            m.function_count,
            m.eliminated_bounds_checks,
            &m.blake3_hex[..16]
        );
    }
    println!(
        "TOTAL noesis::core: {} modules, {} functions, {} statically eliminated bounds checks",
        report.modules.len(),
        report.total_functions,
        report.total_eliminated_bounds_checks
    );
}

#[test]
fn core_compile_all_nine_modules_to_bare_metal_no_std_elf_objects() {
    for info in core_modules() {
        let o_path = tmp_artifact(&format!("nostd_{}", info.name), "o");
        let out = compile_core_module_no_std_obj(info.name, &o_path)
            .unwrap_or_else(|e| panic!("no_std obj compile failed for {}: {e}", info.module_path));

        assert_eq!(out.target, TargetSpec::no_std_x86_64());
        assert_eq!(out.crate_type, CrateType::Obj);
        assert!(out
            .llvm_ir
            .contains("target triple = \"x86_64-unknown-none-elf\""));
        assert!(!out.llvm_ir.contains("@calloc"));
        assert!(!out.llvm_ir.contains("@free"));
        assert!(!out.llvm_ir.contains("@posix_memalign"));

        let elf = fs::read(&o_path).expect("failed to read compiled ELF object");
        assert!(elf.len() >= 64);
        assert_eq!(&elf[0..4], b"\x7fELF", "{}: invalid ELF magic", info.name);
        let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
        assert_eq!(
            e_machine, 62,
            "{}: expected EM_X86_64 (62), got {e_machine}",
            info.name
        );

        let sections_out = Command::new("readelf")
            .args(["-S", "-W"])
            .arg(&o_path)
            .output()
            .expect("readelf -S should succeed");
        assert!(sections_out.status.success());
        let sections = String::from_utf8_lossy(&sections_out.stdout);
        assert!(
            sections.contains(".text"),
            "{}: missing .text section",
            info.name
        );
        assert!(
            !sections.contains(".eh_frame"),
            "{}: bare-metal no_std object must not emit .eh_frame:\n{sections}",
            info.name
        );

        let syms_out = Command::new("readelf")
            .args(["-s", "-W"])
            .arg(&o_path)
            .output()
            .expect("readelf -s should succeed");
        let _ = fs::remove_file(&o_path);
        assert!(syms_out.status.success());
        let syms = String::from_utf8_lossy(&syms_out.stdout);
        for forbidden in [
            "calloc",
            "malloc",
            "free",
            "posix_memalign",
            "printf",
            "abort",
        ] {
            assert!(
                !syms.contains(forbidden),
                "{}: no_std ELF unexpectedly references `{forbidden}`:\n{syms}",
                info.name
            );
        }
    }
}

#[test]
fn core_llvm_host_shared_lib_and_nir_opt_pipeline_all_modules() {
    for info in core_modules() {
        let path = tmp_artifact(&format!("host_{}", info.name), "so");
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
            .with_prefix("noesis");
        let out = compile_core_module_llvm(info.name, &opts, &path)
            .unwrap_or_else(|e| panic!("host .so build failed for {}: {e}", info.module_path));
        assert!(out.output_bytes > 0);
        assert!(out.opt_report.is_some());

        let lib = LoadedCoreLib::open(path);
        for &exp in info.exports {
            let sym_name = format!("noesis_{exp}");
            let ptr: *const c_void = unsafe { lib.sym(&sym_name) };
            assert!(!ptr.is_null());
        }
    }
}

#[test]
fn core_module_loader_multifile_use_core_imports_and_native_exec() {
    let user_src = r#"!N2
use core::utf8 utf8_count_codepoints
use core::blake3 blake3_hash_short
use core::q8_tensor q8_dot_f32

fn validate_and_hash %0:ro<u8> %1:mut<u8> -> res<usize, u32>
  %2:res<usize, u32> = call utf8_count_codepoints %0
  try_ret %3:usize %2
  %4:res<usize, u32> = call blake3_hash_short %0 %1
  try_ret %5:usize %4
  %6:res<usize, u32> = ok %3
  ret %6
end

fn weighted_dot %0:ro<f32> %1:ro<u8> %2:f32 %3:f32 -> f32
  %4:f32 = call q8_dot_f32 %0 %1 %2 %3
  ret %4
end
"#;

    let loader = CoreModuleLoader::new();
    let (sys_mod, cert) = compile_frontend_with_loader("app", user_src, &loader)
        .expect("multi-file program importing core::* modules must compile & verify");
    assert!(cert.total_eliminated_bounds_checks() > 0);

    // Also verify `CoreModuleLoader::register_into(&mut MemoryModuleLoader)` works identically.
    let mut mem = MemoryModuleLoader::new();
    CoreModuleLoader::register_into(&mut mem);
    let (sys_mod_mem, _) = compile_frontend_with_loader("app", user_src, &mem)
        .expect("MemoryModuleLoader with registered core::* must compile & verify");
    assert_eq!(sys_mod.functions.len(), sys_mod_mem.functions.len());

    // Compile and execute the multi-file app natively via LLVM!
    let nir = lower_n2_module(&sys_mod).expect("lower_n2 failed");
    let so_path = tmp_artifact("multifile_core", "so");
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
        .with_prefix("app");
    compile_nir_llvm(&nir, &opts, &so_path).expect("LLVM compile of multifile core app failed");
    let lib = LoadedCoreLib::open(so_path);

    unsafe {
        let fn_vh: unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> CResUsizeU32 =
            lib.sym("app_validate_and_hash");
        let msg = "Νόησις 🦀".as_bytes();
        let mut digest = [0u8; 32];
        let res = fn_vh(msg.as_ptr(), msg.len(), digest.as_mut_ptr(), digest.len());
        assert_eq!(
            res,
            CResUsizeU32 {
                is_ok: true,
                ok: "Νόησις 🦀".chars().count(),
                err: 0,
            }
        );
        assert_eq!(digest, blake3_256(msg));

        // Invalid UTF-8 propagates exact RFC 3629 error via `try_ret` before hashing
        let bad = [0xEDu8, 0xA0, 0x80]; // surrogate
        let mut digest2 = [0u8; 32];
        let bad_res = fn_vh(bad.as_ptr(), bad.len(), digest2.as_mut_ptr(), digest2.len());
        assert!(!bad_res.is_ok);
        assert_eq!(bad_res.err, UTF8_ERR_SURROGATE);
    }

    // Verify private internal helpers inside `core::sort` cannot be imported!
    let bad_private_import = r#"!N2
use core::sort median3_idx
fn f %0:ro<u64> -> usize
  %1:usize = call median3_idx %0 0 0 0
  ret %1
end
"#;
    let err = compile_frontend_with_loader("app", bad_private_import, &loader)
        .expect_err("importing private helper from core::sort must fail");
    assert_eq!(err.kind, FrontendErrorKind::PrivateSymbol);
}

// ===========================================================================
// 2. `core::arena_vec` Differential Conformance Tests
// ===========================================================================

#[test]
fn core_arena_vec_push_pop_get_set_sum_parity() {
    let lib = LoadedCoreLib::load_module("arena_vec");
    unsafe {
        let fn_init: unsafe extern "C" fn(*mut usize, usize) -> CResUsizeU32 =
            lib.sym("noesis_arena_vec_init");
        let fn_len: unsafe extern "C" fn(*const usize, usize) -> CResUsizeU32 =
            lib.sym("noesis_arena_vec_len");
        let fn_push: unsafe extern "C" fn(*mut u64, usize, *mut usize, usize, u64) -> CResUsizeU32 =
            lib.sym("noesis_arena_vec_push");
        let fn_pop: unsafe extern "C" fn(*const u64, usize, *mut usize, usize) -> CResU64U32 =
            lib.sym("noesis_arena_vec_pop");
        let fn_get: unsafe extern "C" fn(
            *const u64,
            usize,
            *const usize,
            usize,
            usize,
        ) -> CResU64U32 = lib.sym("noesis_arena_vec_get");
        let fn_set: unsafe extern "C" fn(
            *mut u64,
            usize,
            *const usize,
            usize,
            usize,
            u64,
        ) -> CResUsizeU32 = lib.sym("noesis_arena_vec_set");
        let fn_sum: unsafe extern "C" fn(*const u64, usize, *const usize, usize) -> CResU64U32 =
            lib.sym("noesis_arena_vec_sum");

        let mut buf = [0u64; 64];
        let mut meta = [999usize; 1];
        let mut reference: Vec<u64> = Vec::new();

        assert_eq!(
            fn_init(meta.as_mut_ptr(), meta.len()),
            CResUsizeU32 {
                is_ok: true,
                ok: 0,
                err: 0
            }
        );
        assert_eq!(fn_len(meta.as_ptr(), meta.len()).ok, 0);

        for i in 0..40u64 {
            let val = i * 17 + 3;
            let r = fn_push(
                buf.as_mut_ptr(),
                buf.len(),
                meta.as_mut_ptr(),
                meta.len(),
                val,
            );
            reference.push(val);
            assert!(r.is_ok);
            assert_eq!(r.ok, reference.len());
        }

        // Mutate every third slot via `set` and compare via `get`
        for idx in (0..reference.len()).step_by(3) {
            let new_val = (idx as u64 + 1) * 1000;
            let r = fn_set(
                buf.as_mut_ptr(),
                buf.len(),
                meta.as_ptr(),
                meta.len(),
                idx,
                new_val,
            );
            assert!(r.is_ok && r.ok == idx);
            reference[idx] = new_val;
        }

        for (idx, &expected) in reference.iter().enumerate() {
            let r = fn_get(buf.as_ptr(), buf.len(), meta.as_ptr(), meta.len(), idx);
            assert_eq!(
                r,
                CResU64U32 {
                    is_ok: true,
                    ok: expected,
                    err: 0
                }
            );
        }

        let expected_sum: u64 = reference.iter().copied().sum();
        let got_sum = fn_sum(buf.as_ptr(), buf.len(), meta.as_ptr(), meta.len());
        assert!(got_sum.is_ok && got_sum.ok == expected_sum);

        // Pop 15 items and compare LIFO parity
        for _ in 0..15 {
            let got = fn_pop(buf.as_ptr(), buf.len(), meta.as_mut_ptr(), meta.len());
            let exp = reference.pop().unwrap();
            assert_eq!(
                got,
                CResU64U32 {
                    is_ok: true,
                    ok: exp,
                    err: 0
                }
            );
        }
        assert_eq!(fn_len(meta.as_ptr(), meta.len()).ok, reference.len());
    }
}

#[test]
fn core_arena_vec_reverse_and_binary_search_parity() {
    let lib = LoadedCoreLib::load_module("arena_vec");
    unsafe {
        let fn_rev: unsafe extern "C" fn(*mut u64, usize, *const usize, usize) -> CResUsizeU32 =
            lib.sym("noesis_arena_vec_reverse");
        let fn_bs: unsafe extern "C" fn(
            *const u64,
            usize,
            *const usize,
            usize,
            u64,
        ) -> CResUsizeU32 = lib.sym("noesis_arena_vec_binary_search");

        for len in [0usize, 1, 2, 7, 8, 31, 64] {
            let mut buf: Vec<u64> = (0..len as u64).map(|x| x * 5 + 10).collect();
            let mut expected = buf.clone();
            expected.reverse();
            let meta = [len];
            let r = fn_rev(buf.as_mut_ptr(), buf.len(), meta.as_ptr(), meta.len());
            assert!(r.is_ok && r.ok == len);
            assert_eq!(buf, expected, "reverse mismatch at len={len}");
        }

        // Binary search on sorted array with duplicates & boundaries
        let sorted = [5u64, 10, 10, 20, 35, 50, 80, 100];
        let meta = [sorted.len()];
        for &target in &[0u64, 5, 6, 10, 15, 20, 35, 50, 80, 99, 100, 101] {
            let r = fn_bs(
                sorted.as_ptr(),
                sorted.len(),
                meta.as_ptr(),
                meta.len(),
                target,
            );
            match sorted.iter().position(|&x| x == target) {
                Some(idx) => assert_eq!(
                    r,
                    CResUsizeU32 {
                        is_ok: true,
                        ok: idx,
                        err: 0
                    },
                    "binary_search hit mismatch for target={target}"
                ),
                None => assert!(
                    !r.is_ok && r.err == 5,
                    "binary_search miss mismatch for target={target}: {r:?}"
                ),
            }
        }
    }
}

#[test]
fn core_arena_vec_oom_bounds_empty_error_codes_and_arena_builder() {
    let lib = LoadedCoreLib::load_module("arena_vec");
    unsafe {
        let fn_push: unsafe extern "C" fn(*mut u64, usize, *mut usize, usize, u64) -> CResUsizeU32 =
            lib.sym("noesis_arena_vec_push");
        let fn_pop: unsafe extern "C" fn(*const u64, usize, *mut usize, usize) -> CResU64U32 =
            lib.sym("noesis_arena_vec_pop");
        let fn_get: unsafe extern "C" fn(
            *const u64,
            usize,
            *const usize,
            usize,
            usize,
        ) -> CResU64U32 = lib.sym("noesis_arena_vec_get");
        let fn_set: unsafe extern "C" fn(
            *mut u64,
            usize,
            *const usize,
            usize,
            usize,
            u64,
        ) -> CResUsizeU32 = lib.sym("noesis_arena_vec_set");
        let fn_build: unsafe extern "C" fn(
            *mut u8,
            usize,
            *const u64,
            usize,
            *mut u64,
            usize,
        ) -> CResUsizeU32 = lib.sym("noesis_arena_vec_build_reversed");

        let mut buf = [0u64; 2];
        let mut meta = [0usize; 1];

        // Empty pop -> err 3
        let e_empty = fn_pop(buf.as_ptr(), buf.len(), meta.as_mut_ptr(), meta.len());
        assert!(!e_empty.is_ok && e_empty.err == 3);

        // Fill capacity = 2, then 3rd push -> err 1 (OOM/CAPACITY)
        assert!(fn_push(buf.as_mut_ptr(), 2, meta.as_mut_ptr(), 1, 11).is_ok);
        assert!(fn_push(buf.as_mut_ptr(), 2, meta.as_mut_ptr(), 1, 22).is_ok);
        let e_full = fn_push(buf.as_mut_ptr(), 2, meta.as_mut_ptr(), 1, 33);
        assert!(!e_full.is_ok && e_full.err == 1);

        // Out-of-bounds get/set -> err 2
        let e_oob_get = fn_get(buf.as_ptr(), 2, meta.as_ptr(), 1, 2);
        assert!(!e_oob_get.is_ok && e_oob_get.err == 2);
        let e_oob_set = fn_set(buf.as_mut_ptr(), 2, meta.as_ptr(), 1, 99, 777);
        assert!(!e_oob_set.is_ok && e_oob_set.err == 2);

        // Corrupted metadata (`meta[0] > cap`) -> err 4
        let bad_meta = [10usize];
        let e_meta = fn_get(buf.as_ptr(), 2, bad_meta.as_ptr(), 1, 0);
        assert!(!e_meta.is_ok && e_meta.err == 4);

        // Real `arena`-backed build_reversed
        let input = [10u64, 20, 30, 40, 50];
        let mut out = [0u64; 5];
        let mut arena_mem = vec![0u8; 1024];
        let res = fn_build(
            arena_mem.as_mut_ptr(),
            arena_mem.len(),
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert!(res.is_ok && res.ok == 5);
        assert_eq!(out, [50, 40, 30, 20, 10]);

        // Tiny OOM arena returns cleanly with `is_ok == false`
        let mut tiny_arena = [0u8; 8];
        let res_oom = fn_build(
            tiny_arena.as_mut_ptr(),
            tiny_arena.len(),
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert!(!res_oom.is_ok);
    }
}

// ===========================================================================
// 3. `core::swisstable` Differential Conformance Tests
// ===========================================================================

#[test]
fn core_swisstable_single_insert_lookup_contains_and_full_error() {
    let lib = LoadedCoreLib::load_module("swisstable");
    unsafe {
        let fn_ins: unsafe extern "C" fn(
            *mut u8,
            usize,
            *mut u64,
            usize,
            *mut u64,
            usize,
            u64,
            u64,
        ) -> CResU64U32 = lib.sym("noesis_swisstable_insert");
        let fn_get: unsafe extern "C" fn(
            *const u8,
            usize,
            *const u64,
            usize,
            *const u64,
            usize,
            u64,
        ) -> CResU64U32 = lib.sym("noesis_swisstable_lookup");
        let fn_has: unsafe extern "C" fn(*const u8, usize, *const u64, usize, u64) -> bool =
            lib.sym("noesis_swisstable_contains");

        let cap = 16usize;
        let mut ctrl = vec![0u8; cap];
        let mut keys = vec![0u64; cap];
        let mut vals = vec![0u64; cap];
        let mut map = HashMap::new();

        // Fill all 16 slots including edge keys 0 and u64::MAX
        let test_keys = [
            0u64,
            u64::MAX,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
        ];
        for (i, &k) in test_keys.iter().enumerate() {
            let v = (i as u64) * 100 + 7;
            let r = fn_ins(
                ctrl.as_mut_ptr(),
                cap,
                keys.as_mut_ptr(),
                cap,
                vals.as_mut_ptr(),
                cap,
                k,
                v,
            );
            assert_eq!(
                r,
                CResU64U32 {
                    is_ok: true,
                    ok: 1,
                    err: 0
                }
            );
            map.insert(k, v);
        }

        // Update existing key `0` even when table is 100% full -> `ok 0`
        let r_upd = fn_ins(
            ctrl.as_mut_ptr(),
            cap,
            keys.as_mut_ptr(),
            cap,
            vals.as_mut_ptr(),
            cap,
            0,
            42_4242,
        );
        assert_eq!(
            r_upd,
            CResU64U32 {
                is_ok: true,
                ok: 0,
                err: 0
            }
        );
        map.insert(0, 42_4242);

        // Inserting a brand-new key into full table -> `err 1`
        let r_full = fn_ins(
            ctrl.as_mut_ptr(),
            cap,
            keys.as_mut_ptr(),
            cap,
            vals.as_mut_ptr(),
            cap,
            999_999,
            1,
        );
        assert!(!r_full.is_ok && r_full.err == 1);

        // Lookup parity on all hits & misses
        for (&k, &exp) in &map {
            assert!(fn_has(ctrl.as_ptr(), cap, keys.as_ptr(), cap, k));
            let r = fn_get(
                ctrl.as_ptr(),
                cap,
                keys.as_ptr(),
                cap,
                vals.as_ptr(),
                cap,
                k,
            );
            assert_eq!(
                r,
                CResU64U32 {
                    is_ok: true,
                    ok: exp,
                    err: 0
                }
            );
        }
        for miss in [15u64, 100, 999_999, 0xDEAD_BEEF] {
            assert!(!fn_has(ctrl.as_ptr(), cap, keys.as_ptr(), cap, miss));
            let r = fn_get(
                ctrl.as_ptr(),
                cap,
                keys.as_ptr(),
                cap,
                vals.as_ptr(),
                cap,
                miss,
            );
            assert!(!r.is_ok && r.err == 1);
        }
    }
}

#[test]
fn core_swisstable_batch_and_collision_stress_parity_vs_hashmap() {
    let lib = LoadedCoreLib::load_module("swisstable");
    unsafe {
        let fn_ins_batch: unsafe extern "C" fn(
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
        ) -> u64 = lib.sym("noesis_swisstable_insert_batch");
        let fn_lkp_batch: unsafe extern "C" fn(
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
        ) -> u64 = lib.sym("noesis_swisstable_lookup_batch");

        let cap = 4096usize;
        let mut ctrl = vec![0u8; cap];
        let mut keys = vec![0u64; cap];
        let mut vals = vec![0u64; cap];
        let mut map = HashMap::new();

        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut in_keys = Vec::with_capacity(3000);
        let mut in_vals = Vec::with_capacity(3000);
        for i in 0..2500usize {
            let k = if i % 7 == 0 && !in_keys.is_empty() {
                in_keys[i / 2] // deliberate duplicate update
            } else {
                xorshift64(&mut seed)
            };
            let v = xorshift64(&mut seed) | 1;
            in_keys.push(k);
            in_vals.push(v);
            map.insert(k, v);
        }
        // Add keys with deliberate low-bit wraparound near end of table
        for extra in 0..256u64 {
            let k = extra.wrapping_mul(cap as u64);
            let v = extra + 77;
            in_keys.push(k);
            in_vals.push(v);
            map.insert(k, v);
        }

        let inserted = fn_ins_batch(
            ctrl.as_mut_ptr(),
            cap,
            keys.as_mut_ptr(),
            cap,
            vals.as_mut_ptr(),
            cap,
            in_keys.as_ptr(),
            in_keys.len(),
            in_vals.as_ptr(),
            in_vals.len(),
        );
        assert_eq!(inserted as usize, map.len());

        // Mix hits and misses in batch query
        let mut queries: Vec<u64> = map.keys().copied().collect();
        for m in 0..500u64 {
            queries.push(0xCAFE_0000_0000_0000 + m);
        }
        let mut out = vec![0u64; queries.len()];
        let hits = fn_lkp_batch(
            ctrl.as_ptr(),
            cap,
            keys.as_ptr(),
            cap,
            vals.as_ptr(),
            cap,
            queries.as_ptr(),
            queries.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        let mut expected_hits = 0u64;
        for (i, &q) in queries.iter().enumerate() {
            match map.get(&q) {
                Some(&exp) => {
                    assert_eq!(out[i], exp, "value mismatch for key {q}");
                    expected_hits += 1;
                }
                None => assert_eq!(out[i], 0, "expected 0 on miss for key {q}"),
            }
        }
        assert_eq!(hits, expected_hits);
    }
}

// ===========================================================================
// 4. `core::btree` Differential Conformance Tests
// ===========================================================================

#[test]
fn core_btree_node_search_insert_lookup_split_parity_vs_btreemap() {
    let lib = LoadedCoreLib::load_module("btree");
    unsafe {
        let fn_ins: unsafe extern "C" fn(
            *mut u64,
            usize,
            *mut u64,
            usize,
            *mut usize,
            usize,
            u64,
            u64,
        ) -> CResUsizeU32 = lib.sym("noesis_btree_node_insert");
        let fn_lkp: unsafe extern "C" fn(
            *const u64,
            usize,
            *const u64,
            usize,
            usize,
            u64,
        ) -> CResU64U32 = lib.sym("noesis_btree_node_lookup");
        let fn_split: unsafe extern "C" fn(
            *mut u64,
            usize,
            *mut u64,
            usize,
            *mut usize,
            usize,
            *mut u64,
            usize,
            *mut u64,
            usize,
            *mut usize,
            usize,
        ) -> CResU64U32 = lib.sym("noesis_btree_node_split");

        let mut l_keys = [0u64; 16];
        let mut l_vals = [0u64; 16];
        let mut l_len = [0usize; 1];
        let mut btree = BTreeMap::new();

        let scrambled = [
            50u64, 10, 90, 30, 70, 20, 80, 40, 60, 100, 5, 95, 15, 85, 25, 75,
        ];
        for (i, &k) in scrambled.iter().enumerate() {
            let v = k * 10 + i as u64;
            let r = fn_ins(
                l_keys.as_mut_ptr(),
                16,
                l_vals.as_mut_ptr(),
                16,
                l_len.as_mut_ptr(),
                1,
                k,
                v,
            );
            assert!(r.is_ok);
            btree.insert(k, v);
        }
        assert_eq!(l_len[0], 16);

        // Overwrite an existing key when full succeeds in-place
        let r_upd = fn_ins(
            l_keys.as_mut_ptr(),
            16,
            l_vals.as_mut_ptr(),
            16,
            l_len.as_mut_ptr(),
            1,
            50,
            50_5050,
        );
        assert!(r_upd.is_ok);
        btree.insert(50, 50_5050);

        // Inserting a 17th unique key triggers `err 1` (split required)
        let r_full = fn_ins(
            l_keys.as_mut_ptr(),
            16,
            l_vals.as_mut_ptr(),
            16,
            l_len.as_mut_ptr(),
            1,
            999,
            1,
        );
        assert!(!r_full.is_ok && r_full.err == 1);

        // Split the full 16-key node into left (8) + right (8)
        let mut r_keys = [0u64; 16];
        let mut r_vals = [0u64; 16];
        let mut r_len = [0usize; 1];
        let sep = fn_split(
            l_keys.as_mut_ptr(),
            16,
            l_vals.as_mut_ptr(),
            16,
            l_len.as_mut_ptr(),
            1,
            r_keys.as_mut_ptr(),
            16,
            r_vals.as_mut_ptr(),
            16,
            r_len.as_mut_ptr(),
            1,
        );
        assert!(sep.is_ok);
        assert_eq!(l_len[0], 8);
        assert_eq!(r_len[0], 8);
        assert_eq!(sep.ok, r_keys[0]);

        let expected_pairs: Vec<(u64, u64)> = btree.iter().map(|(&k, &v)| (k, v)).collect();
        for (i, &(k, v)) in expected_pairs[..8].iter().enumerate() {
            assert_eq!(l_keys[i], k);
            assert_eq!(l_vals[i], v);
            let got = fn_lkp(l_keys.as_ptr(), 16, l_vals.as_ptr(), 16, l_len[0], k);
            assert!(got.is_ok && got.ok == v);
        }
        for (i, &(k, v)) in expected_pairs[8..].iter().enumerate() {
            assert_eq!(r_keys[i], k);
            assert_eq!(r_vals[i], v);
            let got = fn_lkp(r_keys.as_ptr(), 16, r_vals.as_ptr(), 16, r_len[0], k);
            assert!(got.is_ok && got.ok == v);
        }
        let miss = fn_lkp(l_keys.as_ptr(), 16, l_vals.as_ptr(), 16, l_len[0], 999);
        assert!(!miss.is_ok && miss.err == 1);
    }
}

#[test]
fn core_btree_range_count_sum_and_2level_block_search_parity() {
    let lib = LoadedCoreLib::load_module("btree");
    unsafe {
        let fn_rcnt: unsafe extern "C" fn(*const u64, usize, usize, u64, u64) -> usize =
            lib.sym("noesis_btree_range_count");
        let fn_rsum: unsafe extern "C" fn(
            *const u64,
            usize,
            *const u64,
            usize,
            usize,
            u64,
            u64,
        ) -> u64 = lib.sym("noesis_btree_range_sum");
        let fn_2lvl: unsafe extern "C" fn(
            *const u64,
            usize,
            *const u64,
            usize,
            usize,
            usize,
            u64,
        ) -> usize = lib.sym("noesis_btree_block_search_2level");
        let fn_batch: unsafe extern "C" fn(*const u64, usize, *const u64, usize) -> u64 =
            lib.sym("noesis_btree_batch_lower_bound");

        let num_blocks = 16usize;
        let block_size = 16usize;
        let total = num_blocks * block_size;
        let keys: Vec<u64> = (0..total as u64).map(|i| i * 3 + 10).collect();
        let vals: Vec<u64> = (0..total as u64).map(|i| i * i + 1).collect();
        let separators: Vec<u64> = (0..num_blocks)
            .map(|b| keys[(b + 1) * block_size - 1])
            .collect();
        let btree: BTreeMap<u64, u64> = keys.iter().copied().zip(vals.iter().copied()).collect();

        // Range queries vs BTreeMap::range(lo..=hi)
        for &(lo, hi) in &[
            (0u64, 5u64),
            (10, 10),
            (10, 100),
            (55, 400),
            (500, 100), // inverted empty range
            (0, 10_000),
        ] {
            let (exp_cnt, exp_sum) = if lo > hi {
                (0usize, 0u64)
            } else {
                let mut c = 0usize;
                let mut s = 0u64;
                for (_, &v) in btree.range(lo..=hi) {
                    c += 1;
                    s += v;
                }
                (c, s)
            };
            assert_eq!(
                fn_rcnt(keys.as_ptr(), keys.len(), total, lo, hi),
                exp_cnt,
                "range_count mismatch for [{lo}, {hi}]"
            );
            assert_eq!(
                fn_rsum(
                    keys.as_ptr(),
                    keys.len(),
                    vals.as_ptr(),
                    vals.len(),
                    total,
                    lo,
                    hi
                ),
                exp_sum,
                "range_sum mismatch for [{lo}, {hi}]"
            );
        }

        // 2-level cache-blocked B-Tree search parity vs `slice::partition_point`
        let queries: Vec<u64> = (0..900u64).step_by(7).collect();
        for &q in &queries {
            let expected = keys.partition_point(|&k| k < q);
            let got = fn_2lvl(
                separators.as_ptr(),
                separators.len(),
                keys.as_ptr(),
                keys.len(),
                num_blocks,
                block_size,
                q,
            );
            assert_eq!(got, expected, "2-level block search mismatch for q={q}");
        }

        // 4-way lockstep batch lower-bound parity
        let expected_sum: u64 = queries
            .iter()
            .map(|&q| keys.partition_point(|&k| k < q) as u64)
            .sum();
        assert_eq!(
            fn_batch(keys.as_ptr(), keys.len(), queries.as_ptr(), queries.len()),
            expected_sum
        );
    }
}

// ===========================================================================
// 5. `core::sort` Differential Conformance Tests
// ===========================================================================

#[test]
fn core_sort_random_sorted_reverse_few_unique_parity_vs_rust() {
    let lib = LoadedCoreLib::load_module("sort");
    unsafe {
        let fn_sort: unsafe extern "C" fn(*mut u64, usize, *mut u8, usize) =
            lib.sym("noesis_sort_u64");
        let fn_is_sorted: unsafe extern "C" fn(*const u64, usize) -> bool =
            lib.sym("noesis_is_sorted");

        let mut arena = vec![0u8; 8192];
        let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;

        // Every small size 0..=20 (exercises all sorting network widths 2..=16 and cutoff)
        for n in 0..=20usize {
            let mut got: Vec<u64> = (0..n).map(|_| xorshift64(&mut seed)).collect();
            let mut exp = got.clone();
            exp.sort_unstable();
            fn_sort(got.as_mut_ptr(), got.len(), arena.as_mut_ptr(), arena.len());
            assert_eq!(got, exp, "small sort mismatch at n={n}");
            assert!(fn_is_sorted(got.as_ptr(), got.len()));
        }

        // Large distributions: random, sorted, reverse, all-equal, few-unique, organ-pipe, extremes
        let n = 4096usize;
        let cases: Vec<(&str, Vec<u64>)> = vec![
            ("random", (0..n).map(|_| xorshift64(&mut seed)).collect()),
            ("sorted", (0..n as u64).collect()),
            ("reverse", (0..n as u64).rev().collect()),
            ("all_equal", vec![42u64; n]),
            (
                "few_unique",
                (0..n).map(|_| xorshift64(&mut seed) % 7).collect(),
            ),
            (
                "organ_pipe",
                (0..n as u64)
                    .map(|i| {
                        if i < (n as u64) / 2 {
                            i
                        } else {
                            (n as u64) - i
                        }
                    })
                    .collect(),
            ),
            (
                "u64_extremes",
                (0..n)
                    .map(|i| match i % 4 {
                        0 => 0,
                        1 => u64::MAX,
                        2 => u64::MAX - 1,
                        _ => 1,
                    })
                    .collect(),
            ),
        ];

        for (label, mut got) in cases {
            let mut exp = got.clone();
            exp.sort_unstable();
            fn_sort(got.as_mut_ptr(), got.len(), arena.as_mut_ptr(), arena.len());
            assert_eq!(got, exp, "sort_u64 mismatch on distribution `{label}`");
            assert!(
                fn_is_sorted(got.as_ptr(), got.len()),
                "is_sorted returned false after sorting `{label}`"
            );
        }
    }
}

#[test]
fn core_sort_is_sorted_verifier_edge_cases() {
    let lib = LoadedCoreLib::load_module("sort");
    unsafe {
        let fn_is_sorted: unsafe extern "C" fn(*const u64, usize) -> bool =
            lib.sym("noesis_is_sorted");
        assert!(fn_is_sorted([].as_ptr(), 0));
        assert!(fn_is_sorted([7u64].as_ptr(), 1));
        assert!(fn_is_sorted([1u64, 1, 2, 5, 5, 9].as_ptr(), 6));
        assert!(!fn_is_sorted([2u64, 1, 3, 4].as_ptr(), 4));
        assert!(!fn_is_sorted([1u64, 2, 4, 3].as_ptr(), 4));
        assert!(!fn_is_sorted([1u64, 5, 4, 6].as_ptr(), 4));
    }
}

// ===========================================================================
// 6. `core::json_tape` Differential Conformance Tests
// ===========================================================================

fn rust_ref_json_structural(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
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
            out.push(i as u32);
        }
    }
    out
}

#[test]
fn core_json_tape_structural_index_and_count_parity() {
    let lib = LoadedCoreLib::load_module("json_tape");
    unsafe {
        let fn_idx: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64 =
            lib.sym("noesis_json_structural_index");
        let fn_cnt: unsafe extern "C" fn(*const u8, usize) -> u64 =
            lib.sym("noesis_json_structural_count");
        let fn_chk: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> CResU64U32 =
            lib.sym("noesis_json_tape_scan_checked");

        // Build payloads specifically exercising 64-byte chunk boundaries and backslash carries!
        let mut boundary_esc = String::from(r#"{"pad":""#);
        while boundary_esc.len() < 63 {
            boundary_esc.push('a');
        }
        boundary_esc.push('\\'); // byte 63 = backslash carrying into byte 64!
        boundary_esc.push('"'); // escaped quote at byte 64 (still in string!)
        boundary_esc.push_str(r#"{[:,]}","even":"\\","odd":"\\\"{}"}"#);

        let mut big_json = String::from("[");
        for i in 0..80 {
            if i > 0 {
                big_json.push(',');
            }
            big_json.push_str(&format!(
                r#"{{"id":{i},"msg":"quote \" and slash \\ and braces {{[]:,}}","arr":[1,2,{i}]}}"#
            ));
        }
        big_json.push(']');

        let corpus: Vec<&[u8]> = vec![
            b"",
            b"{}",
            b"[]",
            br#"{"a":1,"b":[true,false,null,"x:y,{z}"]}"#,
            br#"{"esc":"a\\","esc2":"a\\\"b","nested":{"k":[1,2,3]}}"#,
            boundary_esc.as_bytes(),
            big_json.as_bytes(),
        ];

        for payload in corpus {
            let expected = rust_ref_json_structural(payload);
            let mut tape = vec![0u32; payload.len().max(1)];
            let n_idx = fn_idx(
                payload.as_ptr(),
                payload.len(),
                tape.as_mut_ptr(),
                tape.len(),
            );
            let n_cnt = fn_cnt(payload.as_ptr(), payload.len());
            assert_eq!(n_idx as usize, expected.len());
            assert_eq!(n_cnt as usize, expected.len());
            assert_eq!(&tape[..n_idx as usize], expected.as_slice());

            let mut tape2 = vec![0u32; expected.len().max(1)];
            let chk = fn_chk(
                payload.as_ptr(),
                payload.len(),
                tape2.as_mut_ptr(),
                tape2.len(),
            );
            assert!(chk.is_ok);
            assert_eq!(chk.ok as usize, expected.len());
            assert_eq!(&tape2[..chk.ok as usize], expected.as_slice());
        }
    }
}

#[test]
fn core_json_tape_checked_scanner_validation_errors() {
    let lib = LoadedCoreLib::load_module("json_tape");
    unsafe {
        let fn_chk: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> CResU64U32 =
            lib.sym("noesis_json_tape_scan_checked");

        let mut tape = [0u32; 16];
        // Unterminated string -> err 1
        let unterm = br#"{"a":"unterminated"#;
        let r1 = fn_chk(unterm.as_ptr(), unterm.len(), tape.as_mut_ptr(), tape.len());
        assert!(!r1.is_ok && r1.err == 1);

        // Tape buffer too small -> err 2
        let valid = br#"{"a":1,"b":2}"#;
        let mut tiny_tape = [0u32; 2];
        let r2 = fn_chk(
            valid.as_ptr(),
            valid.len(),
            tiny_tape.as_mut_ptr(),
            tiny_tape.len(),
        );
        assert!(!r2.is_ok && r2.err == 2);

        // Unbalanced delimiters -> err 3
        for bad in [&b"{\"a\":[1,2}"[..], &b"}"[..], &b"{\"a\":1"[..]] {
            let r3 = fn_chk(bad.as_ptr(), bad.len(), tape.as_mut_ptr(), tape.len());
            assert!(
                !r3.is_ok && r3.err == 3,
                "expected err 3 for {bad:?}, got {r3:?}"
            );
        }

        // Unescaped control char (< 0x20) inside string -> err 4
        let ctrl_str = b"{\"a\":\"line1\nline2\"}";
        let r4 = fn_chk(
            ctrl_str.as_ptr(),
            ctrl_str.len(),
            tape.as_mut_ptr(),
            tape.len(),
        );
        assert!(!r4.is_ok && r4.err == 4);
    }
}

// ===========================================================================
// 7. `core::lz4` Lossless Roundtrip & Error Conformance Tests
// ===========================================================================

#[test]
fn core_lz4_roundtrip_empty_tiny_repetitive_structured_and_random() {
    let lib = LoadedCoreLib::load_module("lz4");
    unsafe {
        let fn_max: unsafe extern "C" fn(usize) -> usize =
            lib.sym("noesis_lz4_max_compressed_size");
        let fn_comp: unsafe extern "C" fn(
            *const u8,
            usize,
            *mut u8,
            usize,
            *mut u8,
            usize,
        ) -> CResUsizeU32 = lib.sym("noesis_lz4_compress_block");
        let fn_decomp: unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> CResUsizeU32 =
            lib.sym("noesis_lz4_decompress_block");

        let mut arena = vec![0xAAu8; 8192]; // intentionally non-zero arena backing!
        let mut seed = 0x55AA_1234_9876_FEDC_u64;
        let random_4k: Vec<u8> = (0..4096)
            .map(|_| (xorshift64(&mut seed) & 0xFF) as u8)
            .collect();
        let repetitive_rle = vec![b'A'; 4096];
        let pattern_long: Vec<u8> = b"noesis-zero-unsafe-lz4-block-"
            .iter()
            .copied()
            .cycle()
            .take(5000)
            .collect();
        let structured_json: Vec<u8> = br#"{"service":"noesis","status":"ok","tokens":[1,2,3,4,5],"meta":{"region":"us-east-1"}}"#
            .iter()
            .copied()
            .cycle()
            .take(3500)
            .collect();

        let cases: Vec<(&str, &[u8], bool)> = vec![
            ("empty", &[], false),
            ("1b", b"x", false),
            ("3b", b"xyz", false),
            ("4b_unique", b"abcd", false),
            ("8b_rle", b"aaaaaaaa", true),
            ("4k_rle", &repetitive_rle, true),
            ("5k_pattern", &pattern_long, true),
            ("3.5k_json", &structured_json, true),
            ("4k_random", &random_4k, false),
        ];

        for (label, input, expect_shrink) in cases {
            let max_sz = fn_max(input.len());
            let mut compressed = vec![0u8; max_sz.max(1)];
            let c_res = fn_comp(
                input.as_ptr(),
                input.len(),
                compressed.as_mut_ptr(),
                compressed.len(),
                arena.as_mut_ptr(),
                arena.len(),
            );
            assert!(
                c_res.is_ok,
                "lz4_compress_block failed on `{label}`: {c_res:?}"
            );
            let c_len = c_res.ok;
            if expect_shrink {
                assert!(
                    c_len <= input.len() / 2,
                    "expected >=2x compression on `{label}`, got {c_len} / {}",
                    input.len()
                );
            }
            if label == "4k_rle" {
                assert!(
                    c_len < 80,
                    "expected >50x compression on 4k_rle, got {c_len} / {}",
                    input.len()
                );
            }

            let mut restored = vec![0x55u8; input.len().max(1)];
            let d_res = fn_decomp(
                compressed.as_ptr(),
                c_len,
                restored.as_mut_ptr(),
                input.len(),
            );
            assert!(
                d_res.is_ok && d_res.ok == input.len(),
                "lz4_decompress_block failed on `{label}`: {d_res:?}"
            );
            assert_eq!(
                &restored[..d_res.ok],
                input,
                "LZ4 roundtrip byte mismatch on `{label}`"
            );
        }
    }
}

#[test]
fn core_lz4_decompressor_error_handling_corrupt_and_truncated() {
    let lib = LoadedCoreLib::load_module("lz4");
    unsafe {
        let fn_comp: unsafe extern "C" fn(
            *const u8,
            usize,
            *mut u8,
            usize,
            *mut u8,
            usize,
        ) -> CResUsizeU32 = lib.sym("noesis_lz4_compress_block");
        let fn_decomp: unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> CResUsizeU32 =
            lib.sym("noesis_lz4_decompress_block");

        // Destination buffer too small during compress -> err 1
        let mut arena = vec![0u8; 8192];
        let mut tiny = [0u8; 2];
        let r_comp_small = fn_comp(
            b"hello world!".as_ptr(),
            12,
            tiny.as_mut_ptr(),
            tiny.len(),
            arena.as_mut_ptr(),
            arena.len(),
        );
        assert!(!r_comp_small.is_ok && r_comp_small.err == 1);

        // Destination buffer too small during decompress -> err 1
        let valid_lit = [0x50u8, b'h', b'e', b'l', b'l', b'o'];
        let r_dec_small = fn_decomp(valid_lit.as_ptr(), valid_lit.len(), tiny.as_mut_ptr(), 3);
        assert!(!r_dec_small.is_ok && r_dec_small.err == 1);

        // Truncated literals -> err 2
        let trunc_lit = [0x50u8, b'h', b'e'];
        let mut out = [0u8; 32];
        let r_t1 = fn_decomp(
            trunc_lit.as_ptr(),
            trunc_lit.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert!(!r_t1.is_ok && r_t1.err == 2);

        // Truncated 1-byte offset -> err 2
        let trunc_off = [0x10u8, b'a', 0x01];
        let r_t2 = fn_decomp(
            trunc_off.as_ptr(),
            trunc_off.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert!(!r_t2.is_ok && r_t2.err == 2);

        // Zero offset -> err 3
        let zero_off = [0x10u8, b'a', 0x00, 0x00];
        let r_o1 = fn_decomp(
            zero_off.as_ptr(),
            zero_off.len(),
            out.as_mut_ptr(),
            out.len(),
        );
        assert!(!r_o1.is_ok && r_o1.err == 3);

        // Offset > out_pos -> err 3
        let bad_off = [0x10u8, b'a', 0x05, 0x00];
        let r_o2 = fn_decomp(bad_off.as_ptr(), bad_off.len(), out.as_mut_ptr(), out.len());
        assert!(!r_o2.is_ok && r_o2.err == 3);
    }
}

// ===========================================================================
// 8. `core::blake3` Official Vector & Reference Parity Tests
// ===========================================================================

#[test]
fn core_blake3_official_vectors_and_parity_vs_noesis_blake3_256() {
    let lib = LoadedCoreLib::load_module("blake3");
    unsafe {
        let fn_hash: unsafe extern "C" fn(*const u8, usize, *mut u8, usize) -> CResUsizeU32 =
            lib.sym("noesis_blake3_hash_short");

        // Official BLAKE3 test vectors for "" and "abc"
        let official_empty = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262";
        let official_abc = "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85";

        let mut out = [0u8; 32];
        let r0 = fn_hash([].as_ptr(), 0, out.as_mut_ptr(), out.len());
        assert!(r0.is_ok && r0.ok == 32);
        assert_eq!(digest_to_hex(&out), official_empty);
        assert_eq!(out, blake3_256(b""));

        let r_abc = fn_hash(b"abc".as_ptr(), 3, out.as_mut_ptr(), out.len());
        assert!(r_abc.is_ok && r_abc.ok == 32);
        assert_eq!(digest_to_hex(&out), official_abc);
        assert_eq!(out, blake3_256(b"abc"));

        // Official BLAKE3 incremental pattern `input[i] = (i % 251) as u8` across all chunk boundaries
        for len in [
            1usize, 2, 3, 4, 7, 63, 64, 65, 127, 128, 129, 256, 512, 768, 960, 1023, 1024,
        ] {
            let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut got = [0u8; 32];
            let r = fn_hash(input.as_ptr(), input.len(), got.as_mut_ptr(), got.len());
            assert!(
                r.is_ok && r.ok == 32,
                "blake3_hash_short failed at len={len}"
            );
            let expected = blake3_256(&input);
            assert_eq!(
                got,
                expected,
                "BLAKE3-256 byte mismatch at len={len}: got={}, expected={}",
                digest_to_hex(&got),
                digest_to_hex(&expected)
            );
        }

        // Undersized output buffer -> err 1
        let mut short_out = [0u8; 16];
        let e1 = fn_hash(b"abc".as_ptr(), 3, short_out.as_mut_ptr(), short_out.len());
        assert!(!e1.is_ok && e1.err == 1);

        // Input > 1024B -> err 2
        let over = vec![0u8; 1025];
        let e2 = fn_hash(over.as_ptr(), over.len(), out.as_mut_ptr(), out.len());
        assert!(!e2.is_ok && e2.err == 2);
    }
}

#[test]
fn core_blake3_compress_function_parity_and_bounds() {
    let lib = LoadedCoreLib::load_module("blake3");
    unsafe {
        let fn_comp: unsafe extern "C" fn(
            *const u32,
            usize,
            *const u32,
            usize,
            u64,
            u32,
            u32,
            *mut u32,
            usize,
        ) -> CResUsizeU32 = lib.sym("noesis_blake3_compress");

        let iv: [u32; 8] = [
            0x6A09_E667,
            0xBB67_AE85,
            0x3C6E_F372,
            0xA54F_F53A,
            0x510E_527F,
            0x9B05_688C,
            0x1F83_D9AB,
            0x5BE0_CD19,
        ];
        let block = [0u32; 16];
        let mut state = [0u32; 16];
        // CHUNK_START (1) | CHUNK_END (2) | ROOT (8) = 11 -> compresses empty input
        let r = fn_comp(
            iv.as_ptr(),
            iv.len(),
            block.as_ptr(),
            block.len(),
            0,
            0,
            11,
            state.as_mut_ptr(),
            state.len(),
        );
        assert!(r.is_ok && r.ok == 16);

        let mut digest = [0u8; 32];
        for i in 0..8 {
            digest[i * 4..(i + 1) * 4].copy_from_slice(&state[i].to_le_bytes());
        }
        assert_eq!(digest, blake3_256(b""));

        // Undersized state buffer -> err 1
        let mut small = [0u32; 8];
        let err = fn_comp(
            iv.as_ptr(),
            iv.len(),
            block.as_ptr(),
            block.len(),
            0,
            0,
            11,
            small.as_mut_ptr(),
            small.len(),
        );
        assert!(!err.is_ok && err.err == 1);
    }
}

// ===========================================================================
// 9. `core::utf8` RFC 3629 Differential Conformance Tests
// ===========================================================================

#[test]
fn core_utf8_validate_boundary_corpus_parity_vs_std_str() {
    let lib = LoadedCoreLib::load_module("utf8");
    unsafe {
        let fn_val: unsafe extern "C" fn(*const u8, usize) -> CResUsizeU32 =
            lib.sym("noesis_utf8_validate");

        let valid_cases: Vec<&[u8]> = vec![
            b"",
            b"a",
            b"Hello, World! 0123456789 ~!@#$%^&*()",
            "Νόησις — Post-Human Systems Language".as_bytes(),
            "中文测试日本語한국어".as_bytes(),
            "🦀🚀✨🔥🧬".as_bytes(),
            // Boundary code points: U+007F, U+0080, U+07FF, U+0800, U+D7FF, U+E000, U+FFFF, U+10000, U+10FFFF
            &[0x7F],
            &[0xC2, 0x80],
            &[0xDF, 0xBF],
            &[0xE0, 0xA0, 0x80],
            &[0xED, 0x9F, 0xBF],
            &[0xEE, 0x80, 0x80],
            &[0xEF, 0xBF, 0xBF],
            &[0xF0, 0x90, 0x80, 0x80],
            &[0xF4, 0x8F, 0xBF, 0xBF],
            // Long ASCII prefix followed by multi-byte UTF-8 (tests SWAR fast-path handoff!)
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa🦀".as_bytes(),
        ];

        for bytes in valid_cases {
            assert!(std::str::from_utf8(bytes).is_ok());
            let r = fn_val(bytes.as_ptr(), bytes.len());
            assert_eq!(
                r,
                CResUsizeU32 {
                    is_ok: true,
                    ok: bytes.len(),
                    err: 0,
                },
                "expected valid UTF-8 for {bytes:?}"
            );
        }

        let invalid_cases: Vec<(&[u8], u32)> = vec![
            (&[0x80], UTF8_ERR_INVALID_LEAD),
            (&[0xBF], UTF8_ERR_INVALID_LEAD),
            (&[0xC0, 0x80], UTF8_ERR_OVERLONG),
            (&[0xC1, 0xBF], UTF8_ERR_OVERLONG),
            (&[0xE0, 0x80, 0x80], UTF8_ERR_OVERLONG),
            (&[0xE0, 0x9F, 0xBF], UTF8_ERR_OVERLONG),
            (&[0xF0, 0x80, 0x80, 0x80], UTF8_ERR_OVERLONG),
            (&[0xF0, 0x8F, 0xBF, 0xBF], UTF8_ERR_OVERLONG),
            (&[0xC2], UTF8_ERR_TRUNCATED),
            (&[0xE2, 0x82], UTF8_ERR_TRUNCATED),
            (&[0xF0, 0x9F, 0x98], UTF8_ERR_TRUNCATED),
            (&[0xC2, 0x41], UTF8_ERR_BAD_CONT),
            (&[0xE2, 0x28, 0xA1], UTF8_ERR_BAD_CONT),
            (&[0xE2, 0x82, 0xC0], UTF8_ERR_BAD_CONT),
            (&[0xF0, 0x9F, 0x98, 0x20], UTF8_ERR_BAD_CONT),
            (&[0xED, 0xA0, 0x80], UTF8_ERR_SURROGATE), // U+D800
            (&[0xED, 0xBF, 0xBF], UTF8_ERR_SURROGATE), // U+DFFF
            (&[0xF4, 0x90, 0x80, 0x80], UTF8_ERR_OUT_OF_RANGE), // U+110000
            (&[0xF5, 0x80, 0x80, 0x80], UTF8_ERR_OUT_OF_RANGE),
            (&[0xFE], UTF8_ERR_OUT_OF_RANGE),
            (&[0xFF], UTF8_ERR_OUT_OF_RANGE),
            // Error after a 16-byte ASCII prefix (exercises SWAR fast-path skip + error)
            (b"0123456789abcdef\xED\xA0\x80", UTF8_ERR_SURROGATE),
        ];

        for (bytes, expected_err) in invalid_cases {
            assert!(
                std::str::from_utf8(bytes).is_err(),
                "Rust std::str::from_utf8 unexpectedly accepted {bytes:?}"
            );
            let r = fn_val(bytes.as_ptr(), bytes.len());
            assert!(
                !r.is_ok && r.err == expected_err,
                "expected err {expected_err} for {bytes:?}, got {r:?}"
            );
        }
    }
}

#[test]
fn core_utf8_codepoint_count_and_ascii_prefix_parity() {
    let lib = LoadedCoreLib::load_module("utf8");
    unsafe {
        let fn_cp: unsafe extern "C" fn(*const u8, usize) -> CResUsizeU32 =
            lib.sym("noesis_utf8_count_codepoints");
        let fn_ascii: unsafe extern "C" fn(*const u8, usize) -> bool =
            lib.sym("noesis_utf8_is_ascii");
        let fn_pref: unsafe extern "C" fn(*const u8, usize) -> usize =
            lib.sym("noesis_utf8_ascii_prefix_len");

        // Large mixed UTF-8 buffer (> 16,384 bytes -> triggers 64-lane SIMD strip-mining flush!)
        let big_utf8 = "ASCII-prefix_12345_Νόησις_中文_🦀!".repeat(600);
        let samples = [
            "",
            "pure ascii 0123456789abcdef",
            "café",
            "Νόησις",
            "中文测试",
            "🦀🚀✨",
            "0123456789abcdef0123456789abcdefé",
            big_utf8.as_str(),
        ];

        for s in samples {
            let b = s.as_bytes();
            let got_cp = fn_cp(b.as_ptr(), b.len());
            assert_eq!(
                got_cp,
                CResUsizeU32 {
                    is_ok: true,
                    ok: s.chars().count(),
                    err: 0,
                }
            );
            assert_eq!(fn_ascii(b.as_ptr(), b.len()), b.is_ascii());
            let exp_pref = b.iter().take_while(|x| x.is_ascii()).count();
            assert_eq!(fn_pref(b.as_ptr(), b.len()), exp_pref);
        }

        // Invalid UTF-8 rejected by codepoint counter
        let bad = [0xF4u8, 0x90, 0x80, 0x80];
        let r_bad = fn_cp(bad.as_ptr(), bad.len());
        assert!(!r_bad.is_ok && r_bad.err == UTF8_ERR_OUT_OF_RANGE);
    }
}

// ===========================================================================
// 10. `core::q8_tensor` Differential Conformance Tests
// ===========================================================================

#[test]
fn core_q8_tensor_dot_and_batch_rerank_parity() {
    let lib = LoadedCoreLib::load_module("q8_tensor");
    unsafe {
        let fn_dot: unsafe extern "C" fn(*const f32, usize, *const u8, usize, f32, f32) -> f32 =
            lib.sym("noesis_q8_dot_f32");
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

        let rows = 64usize;
        let cols = 128usize;
        let scale = 0.015_625_f32;
        let bias = -128.0_f32;

        let query: Vec<f32> = (0..cols)
            .map(|c| ((c as f32 * 0.37).sin()) * 2.0 - 0.5)
            .collect();
        let bank: Vec<u8> = (0..rows * cols)
            .map(|i| ((i * 31 + 17) % 256) as u8)
            .collect();

        // 1D dot product parity on first row
        let ref_dot: f32 = (0..cols)
            .map(|c| ((bank[c] as f32 + bias) * scale) * query[c])
            .sum();
        let got_dot = fn_dot(query.as_ptr(), cols, bank.as_ptr(), cols, scale, bias);
        assert!(
            (got_dot - ref_dot).abs() < 1e-4,
            "q8_dot_f32 mismatch: got={got_dot}, ref={ref_dot}"
        );

        // 2D batch rerank parity across all 64 rows
        let mut got_scores = vec![0.0_f32; rows];
        fn_rerank(
            query.as_ptr(),
            query.len(),
            bank.as_ptr(),
            bank.len(),
            got_scores.as_mut_ptr(),
            got_scores.len(),
            rows,
            cols,
            scale,
            bias,
        );
        for r in 0..rows {
            let exp: f32 = (0..cols)
                .map(|c| ((bank[r * cols + c] as f32 + bias) * scale) * query[c])
                .sum();
            assert!(
                (got_scores[r] - exp).abs() < 1e-3,
                "q8_batch_rerank row {r} mismatch: got={}, exp={exp}",
                got_scores[r]
            );
        }
    }
}

#[test]
fn core_q8_tensor_dequantize_relu_argmax_and_matvec_parity() {
    let lib = LoadedCoreLib::load_module("q8_tensor");
    unsafe {
        let fn_deq: unsafe extern "C" fn(
            *const u8,
            usize,
            *mut f32,
            usize,
            f32,
            f32,
        ) -> CResUsizeU32 = lib.sym("noesis_q8_dequantize");
        let fn_deq_relu: unsafe extern "C" fn(
            *const u8,
            usize,
            *mut f32,
            usize,
            f32,
            f32,
        ) -> CResUsizeU32 = lib.sym("noesis_q8_dequantize_relu");
        let fn_relu: unsafe extern "C" fn(*mut f32, usize) = lib.sym("noesis_tensor_relu_inplace");
        let fn_argmax: unsafe extern "C" fn(*const f32, usize) -> CResUsizeU32 =
            lib.sym("noesis_tensor_argmax_f32");
        let fn_rerank_argmax: unsafe extern "C" fn(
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
        ) -> CResUsizeU32 = lib.sym("noesis_q8_batch_rerank_argmax");
        let fn_matvec: unsafe extern "C" fn(
            *const u8,
            usize,
            *const f32,
            usize,
            *mut f32,
            usize,
            usize,
            usize,
            f32,
            f32,
        ) -> CResUsizeU32 = lib.sym("noesis_q8_matvec_relu");

        let q8 = [0u8, 64, 127, 128, 129, 200, 255];
        let scale = 0.05_f32;
        let bias = -128.0_f32;
        let mut out_deq = [0.0_f32; 7];
        let mut out_relu = [0.0_f32; 7];

        assert_eq!(
            fn_deq(q8.as_ptr(), 7, out_deq.as_mut_ptr(), 7, scale, bias).ok,
            7
        );
        assert_eq!(
            fn_deq_relu(q8.as_ptr(), 7, out_relu.as_mut_ptr(), 7, scale, bias).ok,
            7
        );
        for i in 0..7 {
            let exp = (q8[i] as f32 + bias) * scale;
            assert!((out_deq[i] - exp).abs() < 1e-6);
            assert!((out_relu[i] - exp.max(0.0)).abs() < 1e-6);
        }

        // In-place ReLU matches `q8_dequantize_relu`
        fn_relu(out_deq.as_mut_ptr(), 7);
        for i in 0..7 {
            assert!((out_deq[i] - out_relu[i]).abs() < 1e-6);
        }

        // Argmax parity (negative numbers, ties -> first index, empty -> err 1)
        let negs = [-10.0_f32, -2.5, -2.5, -99.0];
        let r_arg = fn_argmax(negs.as_ptr(), negs.len());
        assert_eq!(
            r_arg,
            CResUsizeU32 {
                is_ok: true,
                ok: 1,
                err: 0
            }
        );
        let r_empty = fn_argmax([].as_ptr(), 0);
        assert!(!r_empty.is_ok && r_empty.err == 1);

        // Fused rerank + argmax and matvec + ReLU
        let query = [1.0_f32, 2.0, -1.0, 0.5];
        let bank: [u8; 12] = [
            128, 128, 128, 128, // row 0: score = 0.0
            140, 160, 100, 150, // row 1: positive max
            100, 90, 200, 80, // row 2: negative
        ];
        let mut scores = [0.0_f32; 3];
        let top = fn_rerank_argmax(
            query.as_ptr(),
            4,
            bank.as_ptr(),
            12,
            scores.as_mut_ptr(),
            3,
            3,
            4,
            0.1,
            -128.0,
        );
        assert!(top.is_ok && top.ok == 1);
        assert!(scores[1] > scores[0] && scores[0] > scores[2]);

        let mut mv_out = [0.0_f32; 3];
        let mv_res = fn_matvec(
            bank.as_ptr(),
            12,
            query.as_ptr(),
            4,
            mv_out.as_mut_ptr(),
            3,
            3,
            4,
            0.1,
            -128.0,
        );
        assert!(mv_res.is_ok && mv_res.ok == 3);
        for r in 0..3 {
            assert!((mv_out[r] - scores[r].max(0.0)).abs() < 1e-5);
        }
    }
}

#[test]
fn core_module_loader_all_nine_modules_importable_and_overlay_precedence() {
    let user_src = r#"!N2
use core::arena_vec arena_vec_init
use core::swisstable swisstable_contains
use core::btree btree_node_search
use core::sort is_sorted
use core::json_tape json_structural_count
use core::lz4 lz4_max_compressed_size
use core::blake3 blake3_hash_short
use core::utf8 utf8_is_ascii
use core::q8_tensor q8_dot_f32
use user::helper double_usize

fn pipeline_smoke %0:ro<u8> %1:ro<u64> %2:usize -> usize
  %3:bool = call utf8_is_ascii %0
  %4:u64 = call json_structural_count %0
  %5:bool = call is_sorted %1
  %6:usize = call btree_node_search %1 0 42
  %7:usize = call lz4_max_compressed_size %2
  %8:usize = call double_usize %7
  %9:usize = cast usize %4
  %10:usize = add %8 %9
  %11:usize = add %10 %6
  %12:usize = sel %3 %11 0
  %13:usize = sel %5 %12 1
  ret %13
end

fn hash_wrap %0:ro<u8> %1:mut<u8> -> res<usize, u32>
  %2:res<usize, u32> = call blake3_hash_short %0 %1
  ret %2
end

fn vec_init_wrap %0:mut<usize> -> res<usize, u32>
  %1:res<usize, u32> = call arena_vec_init %0
  ret %1
end

fn table_has_wrap %0:ro<u8> %1:ro<u64> %2:u64 -> bool
  %3:bool = call swisstable_contains %0 %1 %2
  ret %3
end

fn dot_wrap %0:ro<f32> %1:ro<u8> %2:f32 %3:f32 -> f32
  %4:f32 = call q8_dot_f32 %0 %1 %2 %3
  ret %4
end
"#;

    let loader = CoreModuleLoader::new().with_module(
        "user::helper",
        "!N2\npub fn double_usize %0:usize -> usize\n  %1:usize = add %0 %0\n  ret %1\nend\n",
    );
    let (sys_mod, cert) = compile_frontend_with_loader("all_core_app", user_src, &loader)
        .expect("all 9 core::* modules + user overlay must compile & verify together");
    assert!(cert.total_eliminated_bounds_checks() > 50);

    // `to_memory_loader()` must also preserve both core::* and overlay modules
    let mem_loader = loader.to_memory_loader();
    let (sys_mod_mem, _) = compile_frontend_with_loader("all_core_app", user_src, &mem_loader)
        .expect("to_memory_loader() must resolve all 9 core::* + overlay modules");
    assert_eq!(sys_mod.functions.len(), sys_mod_mem.functions.len());
}
