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
    use std::collections::BTreeMap;

    let f = Fixture::new();
    let app = f.0.join("app");
    let cache_dir = f.0.join("cache");
    let entries = || -> BTreeMap<_, _> {
        fs::read_dir(cache_dir.join("native_artifacts"))
            .unwrap()
            .map(|entry| {
                let e = entry.unwrap();
                (e.file_name(), fs::read(e.path()).unwrap())
            })
            .collect()
    };
    // Seed a legitimate cache and reuse the exact same source/output name.
    let r = f.build(
        "native",
        &["--target=aarch64-macos", "--crate-type=cdylib"],
        "app",
    );
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let before = entries();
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
        assert_eq!(entries(), before);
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
        assert_eq!(entries(), before);
    }
}
