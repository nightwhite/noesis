//! Direct Stage-2 coverage: no CLI, final-artifact cache, or portable emitter.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use noesis::selfhost::native::{run_zero_llvm_bootstrap, LoadedNativeCompiler};
use noesis::selfhost::SelfHostError;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::os::unix::ffi::OsStrExt;

const SOURCE: &str = "!N2\nfn answer -> i64\n  %0:i64 = const 42\n  ret %0\nend\nfn other -> i64\n  %0:i64 = const 17\n  ret %0\nend\nfn value -> i64\n  %0:i64 = const 11\n  ret %0\nend\n";

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

#[test]
fn stage2_exports_only_requested_names_and_retains_default_entry() {
    let (report, compiler) = run_zero_llvm_bootstrap().unwrap();
    assert!(report.fixed_point_verified);
    let default = compiler.compile_to_elf_so(SOURCE).unwrap().0;
    // Three symbols give three SysV buckets: unlike two, changing the prefix
    // can change the bucket. The long stem also moves .text off its default page.
    let long = "ab".repeat(2048);
    let prefixes = ["noesis", "acme", long.as_str(), ""];
    for (i, &prefix) in prefixes.iter().enumerate() {
        let bytes = compiler
            .compile_to_elf_so_with_prefix(SOURCE, prefix)
            .unwrap()
            .0;
        if prefix == "noesis" {
            assert_eq!(default, bytes, "old and explicit default must agree");
        }
        let path = std::env::temp_dir().join(format!(
            "noesis_stage2_prefix_{}_{i}.so",
            std::process::id()
        ));
        fs::write(&path, bytes).unwrap();
        let c_path = CString::new(path.as_os_str().as_bytes()).unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), 2) }; // RTLD_NOW
        fs::remove_file(path).unwrap();
        assert!(!handle.is_null(), "load library for {prefix:?}");
        for (name, expected) in [("answer", 42), ("other", 17), ("value", 11)] {
            for &candidate in &prefixes {
                let name = if candidate.is_empty() {
                    name.to_owned()
                } else {
                    format!("{candidate}_{name}")
                };
                let c_name = CString::new(name.as_str()).unwrap();
                let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
                if candidate == prefix {
                    assert!(!ptr.is_null(), "missing requested {name}");
                    // All fixture functions have the known C ABI () -> i64.
                    let call: unsafe extern "C" fn() -> i64 = unsafe { std::mem::transmute(ptr) };
                    assert_eq!(unsafe { call() }, expected);
                } else {
                    assert!(ptr.is_null(), "unexpected alias {name} for {prefix:?}");
                }
            }
        }
        unsafe { dlclose(handle) };
    }
    assert!(compiler
        .compile_to_elf_so_with_prefix(SOURCE, "bad\0prefix")
        .is_err());
    let too_large = "a".repeat(noesis::selfhost::native::NATIVE_DEFAULT_OUTPUT_CAPACITY);
    assert!(compiler
        .compile_to_elf_so_with_prefix(SOURCE, &too_large)
        .is_err());
    // Model a pre-extension compiler: only the original six-word entry exists.
    // Its distinctive return code proves the loader invoked it via its own ABI.
    let old_source =
        "!N2\nfn noesisc_native_compile %0:ro<u8> %1:mut<u8> %2:arena -> i64\n  ret -3\nend\n";
    let old_bytes = compiler.compile_to_elf_so(old_source).unwrap().0;
    let old = LoadedNativeCompiler::open_bytes("old_prefix_abi", &old_bytes).unwrap();
    assert!(matches!(
        old.compile_to_elf_so(SOURCE),
        Err(SelfHostError::CompilerError(-3))
    ));
    assert!(matches!(
        old.compile_to_elf_so_with_prefix(SOURCE, "acme"),
        Err(SelfHostError::MissingSymbol(_))
    ));
}
