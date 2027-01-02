//! Public CLI contract: inspect emitted bytes, not the extension or success banner.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const SOURCE: &str = "!N3\nfn main() -> i64 {\n    ret 7\n}\n";
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        loop {
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("m13-native-{}-{seq}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => {
                    fs::write(dir.join("tiny.noe"), SOURCE).unwrap();
                    return Self(dir);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create fixture: {e}"),
            }
        }
    }

    fn final_cache_entries(&self) -> std::collections::BTreeMap<std::ffi::OsString, Vec<u8>> {
        fs::read_dir(self.0.join("cache/native_artifacts"))
            .unwrap()
            .map(|entry| {
                let e = entry.unwrap();
                (e.file_name(), fs::read(e.path()).unwrap())
            })
            .collect()
    }

    fn build(&self, backend: &str, args: &[&str], out: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_noesis"))
            .current_dir(&self.0)
            .env("PATH", "")
            .env_remove("NOESIS_NO_CACHE")
            .args([
                "build",
                "tiny.noe",
                "--backend",
                backend,
                "--cache-dir",
                "cache",
                "-o",
                out,
            ])
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rejected(result: &Output, target: &str, request: &str) {
    let stderr = String::from_utf8_lossy(&result.stderr);
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        !result.status.success(),
        "{target}/{request} unexpectedly succeeded: {stdout}"
    );
    assert!(
        stderr.contains(target) && stderr.contains(request),
        "{stderr}"
    );
    assert!(!stdout.contains("compiled"), "{stdout}");
}

#[test]
fn apple_bin_never_emits_dylib() {
    let f = Fixture::new();
    let r = f.build(
        "native",
        &["--target", "aarch64-macos", "--crate-type", "bin"],
        "app",
    );
    rejected(&r, "aarch64-apple-darwin", "bin");
    assert!(!f.0.join("app").exists());
}

const TARGETS: [(&str, &str); 6] = [
    ("x86_64", "x86_64-unknown-linux-gnu"),
    ("aarch64", "aarch64-unknown-linux-gnu"),
    ("aarch64-macos", "aarch64-apple-darwin"),
    ("x86_64-macos", "x86_64-apple-darwin"),
    ("x86_64-windows", "x86_64-pc-windows-msvc"),
    ("aarch64-windows", "aarch64-pc-windows-msvc"),
];

#[test]
fn unsupported_crate_types_leave_no_artifact_or_cache() {
    let f = Fixture::new();
    for (alias, triple) in TARGETS {
        for kind in ["bin", "staticlib", "obj", "asm", "llvm-ir"] {
            if kind == "bin" && triple.contains("-linux-") {
                continue;
            }
            rejected(
                &f.build("native", &["--target", alias, "--crate-type", kind], "out"),
                triple,
                kind,
            );
            assert!(!f.0.join("out").exists());
            assert!(!f.0.join("cache").exists());
        }
    }
}

#[test]
fn unsupported_auxiliary_outputs_are_not_ignored() {
    let f = Fixture::new();
    for (alias, triple) in TARGETS {
        for flag in ["--emit-ll", "--emit-c", "--emit-h", "--emit-rs"] {
            rejected(
                &f.build("native", &["--target", alias, flag, "aux"], "out"),
                triple,
                flag,
            );
            assert!(!f.0.join("out").exists() && !f.0.join("aux").exists());
            assert!(!f.0.join("cache").exists());
        }
    }
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn inspect(path: &Path, alias: &str, kind: &str) {
    let b = fs::read(path).unwrap();
    match alias {
        "x86_64" | "aarch64" => {
            assert_eq!(&b[..6], b"\x7fELF\x02\x01");
            assert_eq!(u16_at(&b, 16), if kind == "bin" { 2 } else { 3 });
            assert_eq!(u16_at(&b, 18), if alias == "x86_64" { 62 } else { 183 });
        }
        "aarch64-macos" | "x86_64-macos" => {
            assert_eq!(u32_at(&b, 0), 0xfeed_facf);
            assert_eq!(
                u32_at(&b, 4),
                if alias == "aarch64-macos" {
                    0x0100_000c
                } else {
                    0x0100_0007
                }
            );
            assert_eq!(u32_at(&b, 12), 6);
        }
        "x86_64-windows" | "aarch64-windows" => {
            assert_eq!(&b[..2], b"MZ");
            let pe = u32_at(&b, 0x3c) as usize;
            assert_eq!(&b[pe..pe + 4], b"PE\0\0");
            assert_eq!(
                u16_at(&b, pe + 4),
                if alias == "x86_64-windows" {
                    0x8664
                } else {
                    0xaa64
                }
            );
            assert_eq!(u16_at(&b, pe + 24), 0x20b);
            assert_ne!(u16_at(&b, pe + 22) & 0x2000, 0);
        }
        _ => unreachable!(),
    }
}

#[test]
fn allowed_artifacts_match_cpu_and_kind_cold_and_warm() {
    let f = Fixture::new();
    for (alias, triple) in TARGETS {
        for kind in ["cdylib", "bin"] {
            if kind == "bin" && !triple.contains("-linux-") {
                continue;
            }
            let out = f.0.join("odd.exe"); // explicit flags must win
            for cache in ["cold-populated", "artifact-hit"] {
                let r = f.build(
                    "native",
                    &["--target", triple, "--crate-type", kind],
                    "odd.exe",
                );
                assert!(
                    r.status.success(),
                    "{alias}/{kind}: {}",
                    String::from_utf8_lossy(&r.stderr)
                );
                assert!(
                    String::from_utf8_lossy(&r.stdout).contains(&format!("cache={cache}")),
                    "{}",
                    String::from_utf8_lossy(&r.stdout)
                );
                inspect(&out, alias, kind);
                if cfg!(target_os = "linux") && kind == "bin" && alias == std::env::consts::ARCH {
                    assert_eq!(Command::new(&out).status().unwrap().code(), Some(7));
                }
                fs::remove_file(&out).unwrap();
            }
        }
    }
}

#[test]
fn linux_x64_cdylib_effective_prefix_scopes_only_the_final_cache() {
    let f = Fixture::new();
    let build = |prefix: Option<&str>, expected_cache: &str| {
        let mut flags = vec!["--target=x86_64", "--crate-type=cdylib"];
        if let Some(prefix) = prefix {
            flags.extend(["--prefix", prefix]);
        }
        let result = f.build("native", &flags, "lib.so");
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let stdout = String::from_utf8(result.stdout).unwrap();
        assert!(
            stdout.contains(&format!("cache={expected_cache},")),
            "{prefix:?}: {stdout}"
        );
        fs::read(f.0.join("lib.so")).unwrap()
    };
    // Only matching hosts use Stage-2; a new portable x64 artifact is a cold compile.
    let miss = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "stage2-hit"
    } else {
        "cold-populated"
    };
    let default = build(None, "cold-populated");
    assert_eq!(build(Some("noesis"), "artifact-hit"), default);
    let custom = build(Some("acme"), miss);
    let bare = build(Some(""), miss);
    assert_ne!(custom, default);
    assert_ne!(bare, default);
    assert_ne!(bare, custom);
    assert_eq!(build(Some("acme"), "artifact-hit"), custom);
    assert_eq!(build(Some(""), "artifact-hit"), bare);
    assert_eq!(build(None, "artifact-hit"), default);

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use noesis::native_multi::compile_linux_x64_cdylib_with_prefix;
        use noesis::selfhost::native::NATIVE_DEFAULT_OUTPUT_CAPACITY;
        // Through the Rust API (not argv): this name alone fills Stage-2's ELF output buffer.
        let prefix = "p".repeat(NATIVE_DEFAULT_OUTPUT_CAPACITY);
        let out = f.0.join("lib.so");
        let before = f.final_cache_entries();
        fs::write(&out, b"previous output").unwrap();
        compile_linux_x64_cdylib_with_prefix(SOURCE, &out, Some(&f.0.join("cache")), true, &prefix)
            .expect_err("oversized name must not publish a partial or default artifact");
        assert_eq!(fs::read(&out).unwrap(), b"previous output");
        assert_eq!(f.final_cache_entries(), before);
    }
}

#[test]
fn linux_x64_cdylib_rejects_nul_without_publishing_an_artifact() {
    use noesis::native_multi::compile_linux_x64_cdylib_with_prefix;

    let f = Fixture::new();
    let out = f.0.join("lib.so");
    let cache = f.0.join("cache");
    fs::write(&out, b"previous output").unwrap();
    let error =
        compile_linux_x64_cdylib_with_prefix(SOURCE, &out, Some(&cache), true, "a\0b").unwrap_err();
    assert!(error.contains("NUL"), "{error}");
    assert_eq!(fs::read(out).unwrap(), b"previous output");
    assert!(!cache.exists());
}

#[test]
fn other_native_outputs_do_not_key_on_ignored_prefix() {
    let f = Fixture::new();
    for (target, kind) in [
        ("x86_64", "bin"),
        ("aarch64", "bin"),
        ("x86_64-macos", "cdylib"),
        ("aarch64-macos", "cdylib"),
        ("x86_64-windows", "cdylib"),
        ("aarch64-windows", "cdylib"),
    ] {
        for (prefix, cache) in [("noesis", "cold-populated"), ("acme", "artifact-hit")] {
            let r = f.build(
                "native",
                &["--target", target, "--crate-type", kind, "--prefix", prefix],
                "out",
            );
            assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
            let stdout = String::from_utf8(r.stdout).unwrap();
            assert!(stdout.contains(&format!("cache={cache},")), "{stdout}");
        }
    }
}

#[test]
fn infer_only_unspecified_fields() {
    let f = Fixture::new();
    for (name, flags, alias, kind) in [
        ("default", &[][..], "x86_64", "cdylib"),
        ("apple.dylib", &[][..], "aarch64-macos", "cdylib"),
        ("win.dll", &[][..], "x86_64-windows", "cdylib"),
        (
            "win.exe",
            &["--crate-type=shared"][..],
            "x86_64-windows",
            "cdylib",
        ),
        ("linux.exe", &["--target=x64"][..], "x86_64", "bin"),
    ] {
        let r = f.build("native", flags, name);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        inspect(&f.0.join(name), alias, kind);
    }
    rejected(
        &f.build("native", &[], "implicit.exe"),
        "x86_64-pc-windows-msvc",
        "bin",
    );
    assert!(!f.0.join("implicit.exe").exists());
}

#[test]
fn llvm_target_list_is_independent() {
    let f = Fixture::new();
    rejected(
        &f.build("llvm", &["--target=aarch64-apple-darwin"], "out"),
        "aarch64-apple-darwin",
        "invalid --target",
    );
    assert!(!f.0.join("out").exists());
}

#[test]
fn warm_cli_and_direct_api_rejection_preserve_output_and_cache() {
    use noesis::native_multi::{
        compile_zero_llvm_target_with_cache, NativeOutputKind, NativeTarget,
    };

    let f = Fixture::new();
    let app = f.0.join("app");
    let cache_dir = f.0.join("cache");
    // Seed a legitimate cache and reuse the exact same source/output name.
    let r = f.build(
        "native",
        &["--target=aarch64-macos", "--crate-type=cdylib"],
        "app",
    );
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let before = f.final_cache_entries();
    assert!(!before.is_empty());
    fs::write(&app, b"keep me").unwrap();
    for target in [
        NativeTarget::MacOsArm64,
        NativeTarget::MacOsX64,
        NativeTarget::WindowsArm64,
        NativeTarget::WindowsX64,
    ] {
        let err = compile_zero_llvm_target_with_cache(
            SOURCE,
            target,
            NativeOutputKind::Executable,
            &app,
            Some(&cache_dir),
            true,
        )
        .unwrap_err();
        assert!(err.contains(target.name()) && err.contains("bin"), "{err}");
        assert_eq!(fs::read(&app).unwrap(), b"keep me");
        assert_eq!(f.final_cache_entries(), before);
        rejected(
            &f.build(
                "native",
                &["--target", target.name(), "--crate-type=bin"],
                "app",
            ),
            target.name(),
            "bin",
        );
        assert_eq!(fs::read(&app).unwrap(), b"keep me");
        assert_eq!(f.final_cache_entries(), before);
    }
}

mod linux_x64_entry {
    use super::{fs, inspect, Command, Fixture, Output};
    use noesis::native_multi::{
        compile_zero_llvm_target_with_cache, NativeBuildReport, NativeOutputKind, NativeTarget,
    };

    const FLAGS: &[&str] = &["--target=x86_64", "--crate-type=bin"];
    const FLOAT: &str = "!N2\nfn main -> f64\n  %0:f64 = const 1.5\n  ret %0\nend\n";
    const PARAM: &str = "!N2\nfn main %0:i64 -> i64\n  %1:i64 = const 7\n  ret %1\nend\n";
    const MISSING: &str = "!N2\nfn other -> void\n  ret\nend\n";
    const VOID: &str = "!N2\nfn seven -> i64\n  %0:i64 = const 7\n  ret %0\nend\nfn main -> void\n  %0:i64 = call seven\n  ret\nend\n";
    const SENTINEL: &[u8] = b"original output";

    fn bin_api(f: &Fixture, src: &str) -> Result<NativeBuildReport, String> {
        compile_zero_llvm_target_with_cache(
            src,
            NativeTarget::LinuxX64,
            NativeOutputKind::Executable,
            &f.0.join("app"),
            Some(&f.0.join("cache")),
            true,
        )
    }

    fn require_success(result: Output) -> String {
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap()
    }

    fn check_invalid_entries(build: impl Fn(&Fixture, &str) -> Result<(), String>) {
        for (src, reason) in [(FLOAT, "f64"), (PARAM, "param"), (MISSING, "main")] {
            let f = Fixture::new();
            let app = f.0.join("app");
            fs::write(&app, SENTINEL).unwrap();
            let err = build(&f, src).expect_err(src);
            assert!(err.contains("main") && err.contains(reason), "{src}: {err}");
            assert_eq!(fs::read(app).unwrap(), SENTINEL, "{src}");
            assert!(
                !f.0.join("cache").exists(),
                "invalid entry populated the cache: {src}"
            );
        }
    }

    #[test]
    fn linux_x64_bin_rejects_invalid_entry_cli() {
        check_invalid_entries(|f, src| {
            fs::write(f.0.join("tiny.noe"), src).unwrap();
            let r = f.build("native", FLAGS, "app");
            if r.status.success() {
                Ok(())
            } else {
                Err(String::from_utf8(r.stderr).unwrap())
            }
        });
    }

    #[test]
    fn linux_x64_bin_rejects_invalid_entry_api() {
        check_invalid_entries(|f, src| bin_api(f, src).map(|_| ()));
    }

    fn check_exit(f: &Fixture, expected: i32) {
        let app = f.0.join("app");
        inspect(&app, "x86_64", "bin");
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert_eq!(Command::new(&app).status().unwrap().code(), Some(expected));
        }
        fs::remove_file(app).unwrap();
    }

    #[test]
    fn linux_x64_bin_entry_exit_status_cold_and_warm() {
        let f = Fixture::new();
        for (src, expected) in [
            (
                "!N2\nfn main -> i64\n  %0:i64 = const 42\n  ret %0\nend\n",
                42,
            ),
            (
                "!N2\nfn main -> bool\n  %0:bool = const true\n  ret %0\nend\n",
                1,
            ),
            (
                "!N2\nfn main -> bool\n  %0:bool = const false\n  ret %0\nend\n",
                0,
            ),
            (
                "!N2\nfn main -> i8\n  %0:i8 = const -1\n  ret %0\nend\n",
                255,
            ),
            (VOID, 0),
        ] {
            fs::write(f.0.join("tiny.noe"), src).unwrap();
            let stdout = require_success(f.build("native", FLAGS, "app"));
            assert!(stdout.contains("cache=cold-populated"), "{stdout}");
            check_exit(&f, expected);
            assert!(bin_api(&f, src).unwrap().artifact_cache_hit, "{src}");
            check_exit(&f, expected);
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn with_legacy_entry(src: &str, recorded_key: &str) -> Fixture {
        // Freeze only the field layout/recipe from 5ffe856; do not couple production APIs
        // to a retired cache format. Check the reconstruction against a real 1.2.0 entry,
        // then exercise the same old recipe even after the crate's version changes.
        let canonical = noesis::incremental::normalize_source_for_early_cutoff(src);
        let legacy_key = |version: &str| {
            let fields = [
                "noesis-native-artifact-v2",
                version,
                "x86_64",
                "linux",
                "x86_64-unknown-linux-gnu",
                "bin",
                "",
                "native-multi-v1",
                &canonical,
            ];
            noesis::selfhost::hex32(&noesis::nir::blake3_256(fields.join("\0").as_bytes()))
        };
        assert_eq!(legacy_key("1.2.0"), recorded_key);
        let key = legacy_key(env!("CARGO_PKG_VERSION"));

        // Seed the recorded old key with a real ELF + matching metadata and digest
        // whose behavior (exit 7) is observably different from a valid void entry.
        // This avoids shipping an executable fixture or mocking digest verification.
        let donor = Fixture::new();
        require_success(donor.build("native", FLAGS, "app"));
        check_exit(&donor, 7);
        let f = Fixture::new();
        let cache = f.0.join("cache/native_artifacts");
        fs::create_dir_all(&cache).unwrap();
        for entry in fs::read_dir(donor.0.join("cache/native_artifacts")).unwrap() {
            let path = entry.unwrap().path();
            fs::copy(
                &path,
                cache.join(&key).with_extension(path.extension().unwrap()),
            )
            .unwrap();
        }
        assert_eq!(fs::read_dir(cache).unwrap().count(), 3);
        f
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux_x64_bin_rejects_pre_entry_abi_cached_invalid_signature() {
        // Recorded with 5ffe856, Linux/x86_64, exact PARAM source.
        let f = with_legacy_entry(
            PARAM,
            "6d09dcd15eee03249dfadce6163732004f07fc98921c7a683a843f3b52007c29",
        );
        fs::write(f.0.join("app"), SENTINEL).unwrap();
        let err = bin_api(&f, PARAM).expect_err("old cache bypassed invalid entry checking");
        assert!(err.contains("main") && err.contains("param"), "{err}");
        assert_eq!(fs::read(f.0.join("app")).unwrap(), SENTINEL);
        assert_eq!(
            fs::read_dir(f.0.join("cache/native_artifacts"))
                .unwrap()
                .count(),
            3
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux_x64_bin_rebuilds_pre_entry_abi_cached_void() {
        // Recorded with 5ffe856, Linux/x86_64, exact VOID source.
        let f = with_legacy_entry(
            VOID,
            "50dc80c72b63c24bd4c62b36b5985d4232b304bd15f658301ea4ec61c41a17c4",
        );
        fs::write(f.0.join("tiny.noe"), VOID).unwrap();
        let stdout = require_success(f.build("native", FLAGS, "app"));
        assert!(stdout.contains("cache=cold-populated"), "{stdout}");
        check_exit(&f, 0);
        assert!(bin_api(&f, VOID).unwrap().artifact_cache_hit);
        check_exit(&f, 0);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn linux_x64_shared_main_is_an_ordinary_function() {
        use std::ffi::{c_char, c_int, c_void, CString};
        use std::os::unix::ffi::OsStrExt;
        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
        }

        let f = Fixture::new();
        fs::write(
            f.0.join("tiny.noe"),
            "!N2\nfn main %0:i64 -> i64\n  ret %0\nend\n",
        )
        .unwrap();
        require_success(f.build(
            "native",
            &["--target=x86_64", "--crate-type=cdylib"],
            "lib.so",
        ));
        let path = CString::new(f.0.join("lib.so").as_os_str().as_bytes()).unwrap();
        // SAFETY: load our own ELF and call the symbol with the fixture's exact C ABI.
        unsafe {
            let handle = dlopen(path.as_ptr(), 2); // RTLD_NOW
            assert!(!handle.is_null(), "dlopen failed");
            let symbol = dlsym(handle, c"noesis_main".as_ptr());
            assert!(!symbol.is_null(), "missing noesis_main");
            let main: unsafe extern "C" fn(i64) -> i64 = std::mem::transmute(symbol);
            assert_eq!(main(42), 42);
            assert_eq!(dlclose(handle), 0);
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "native_entry_trace/mod.rs"]
mod native_entry_trace;

const ELF_EXPORT_FIXTURE: &str = "!N2\nfn answer -> i64\n  %0:i64 = const 42\n  ret %0\nend\n\
                      fn other_value -> i64\n  %0:i64 = const 73\n  ret %0\nend\n";

// Read SHT_DYNSYM and its linked SHT_STRTAB from the emitted ELF. Static symbols,
// strings elsewhere in the file, and the compiler's own metadata don't count.
fn elf64_dynamic_exports(b: &[u8]) -> Vec<&str> {
    let u64_at =
        |i: usize| usize::try_from(u64::from_le_bytes(b[i..i + 8].try_into().unwrap())).unwrap();
    let shoff = u64_at(40);
    let shsize = usize::from(u16_at(b, 58));
    let shnum = usize::from(u16_at(b, 60));
    let header = |i: usize| {
        assert!(i < shnum);
        shoff + i * shsize
    };
    let sym = (0..shnum)
        .map(header)
        .find(|&sh| u32_at(b, sh + 4) == 11)
        .expect("SHT_DYNSYM");
    let strtab = header(u32_at(b, sym + 40) as usize);
    assert_eq!(
        u32_at(b, strtab + 4),
        3,
        "SHT_DYNSYM must link a string table"
    );
    let section = |sh| &b[u64_at(sh + 24)..][..u64_at(sh + 32)];
    let names = section(strtab);
    let entsize = u64_at(sym + 56);
    assert_eq!(entsize, 24, "unexpected ELF64_Sym size");
    let mut exports = Vec::new();
    for entry in section(sym).chunks_exact(entsize) {
        if u16_at(entry, 6) == 0 || entry[4] >> 4 == 0 || matches!(entry[5] & 3, 1 | 2) {
            continue; // undefined, local, internal or hidden
        }
        let name = &names[u32_at(entry, 0) as usize..];
        let name = std::ffi::CStr::from_bytes_until_nul(name)
            .unwrap()
            .to_str()
            .unwrap();
        assert_eq!(entry[4] & 15, 2, "{name}: expected STT_FUNC");
        exports.push(name);
    }
    exports.sort_unstable();
    exports
}

#[test]
fn linux_arm64_cdylib_prefix_selects_exact_exports_and_cache_entry() {
    let cached = Fixture::new();
    let uncached = Fixture::new();
    for f in [&cached, &uncached] {
        fs::write(f.0.join("tiny.noe"), ELF_EXPORT_FIXTURE).unwrap();
    }
    let build = |f: &Fixture, prefix: Option<&str>, cache: &str, names: [&str; 2]| {
        let mut args = vec!["--target=aarch64", "--crate-type=cdylib"];
        if let Some(p) = prefix {
            args.extend(["--prefix", p]);
        }
        if cache == "off" {
            args.push("--no-cache");
        }
        let r = f.build("native", &args, "lib.so");
        assert!(
            r.status.success(),
            "{prefix:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        let out = f.0.join("lib.so");
        inspect(&out, "aarch64", "cdylib");
        let bytes = fs::read(&out).unwrap();
        fs::remove_file(out).unwrap(); // Require every later invocation to produce its own output.
        assert_eq!(
            elf64_dynamic_exports(&bytes),
            names,
            "prefix={prefix:?}, expected cache={cache}"
        );
        let stdout = String::from_utf8(r.stdout).unwrap();
        assert!(
            stdout.contains(&format!("cache={cache},")),
            "{prefix:?}: {stdout}"
        );
        bytes
    };

    let mut built = Vec::new();
    for (prefix, first, names) in [
        (
            None,
            "cold-populated",
            ["noesis_answer", "noesis_other_value"],
        ),
        (
            Some("noesis"),
            "artifact-hit",
            ["noesis_answer", "noesis_other_value"],
        ),
        (
            Some("acme"),
            "cold-populated",
            ["acme_answer", "acme_other_value"],
        ),
        (Some(""), "cold-populated", ["answer", "other_value"]),
    ] {
        let bytes = build(&cached, prefix, first, names);
        assert!(
            build(&uncached, prefix, "off", names) == bytes,
            "cache-off mismatch: {prefix:?}"
        );
        built.push((prefix, names, bytes));
    }
    assert!(!uncached.0.join("cache").exists());
    assert!(
        built[0].2 == built[1].2,
        "omitted and explicit default prefix differ"
    );
    let entries = cached.final_cache_entries();
    let artifacts: Vec<_> = entries
        .iter()
        .filter(|(path, _)| Path::new(path).extension().is_some_and(|ext| ext == "bin"))
        .map(|(_, bytes)| bytes)
        .collect();
    assert_eq!(
        artifacts.len(),
        3,
        "one final artifact per effective prefix"
    );
    for (prefix, _, bytes) in &built {
        assert!(
            artifacts.contains(&bytes),
            "missing cache entry: {prefix:?}"
        );
    }

    // Revisit all ABIs in the same cache after all misses, not just the last output.
    for (prefix, names, bytes) in built {
        assert!(
            build(&cached, prefix, "artifact-hit", names) == bytes,
            "warm mismatch: {prefix:?}"
        );
    }
}

#[test]
fn portable_x64_cdylib_declares_nonexec_stack_and_loads() {
    use noesis::{
        jit::lower::compile_nir_to_raw_x86_64,
        native_multi::{
            aarch64::CompiledSymbol,
            elf64_emit::{emit_elf64_shared_lib, EM_X86_64},
        },
        nir::lower_n2_module,
        sys::{parse_sys_noe, verify_sys_module},
    };

    // Use the Rust codegen and writer directly: the Linux x64 CLI uses Stage-2.
    let sys = parse_sys_noe(ELF_EXPORT_FIXTURE).unwrap();
    verify_sys_module(&sys).unwrap();
    let raw = compile_nir_to_raw_x86_64(&lower_n2_module(&sys).unwrap()).unwrap();
    let symbols: Vec<_> = raw
        .functions
        .into_iter()
        .map(|(name, offset, size)| CompiledSymbol { name, offset, size })
        .collect();
    for prefix in ["noesis", "acme", ""] {
        let b = emit_elf64_shared_lib(EM_X86_64, &raw.code, &raw.rodata, &symbols, prefix).bytes;
        let u16_at = |i: usize| u16::from_le_bytes(b[i..i + 2].try_into().unwrap()) as usize;
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap()) as usize;
        let (phoff, entsize, phnum) = (u64_at(32), u16_at(54), u16_at(56));
        const PT_GNU_STACK: u32 = 0x6474_e551;
        let mut stacks = (0..phnum)
            .map(|i| phoff + i * entsize)
            .filter(|&i| u32_at(i) == PT_GNU_STACK);
        // Never dlopen an artifact without exactly one explicit RW, zero-size stack marker.
        let stack = stacks
            .next()
            .expect("portable x64 cdylib missing PT_GNU_STACK");
        assert!(stacks.next().is_none(), "duplicate PT_GNU_STACK");
        assert_eq!(
            u32_at(stack + 4),
            6,
            "PT_GNU_STACK must be RW, not executable"
        );
        assert_eq!(
            &b[stack + 8..stack + 48],
            &[0; 40],
            "stack marker must map no bytes"
        );
        let hash_off = u64_at(u64_at(40) + u16_at(58) + 24); // first non-null section: .hash
        assert_eq!(
            hash_off, 0x100,
            "the program headers fit without moving .hash"
        );
        assert!(phoff + phnum * entsize <= hash_off);

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let fixture = Fixture::new();
            let lib = fixture.0.join("portable.so");
            fs::write(&lib, b).unwrap();
            native_prefix::check_exports(&lib, prefix);
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "native_prefix/mod.rs"]
mod native_prefix;
