//! The Linux x86-64 native cdylib must expose exactly the requested FFI names
//! regardless of artifact cache state. Only call symbols of our known fixture.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::native_entry_trace::only_cli_exec;

use std::{
    env,
    ffi::{c_char, c_int, c_void, CString},
    fs,
    io::Write,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    process::Command,
};

const SOURCE: &str = "!N2\nfn answer -> i64\n  %0:i64 = const 42\n  ret %0\nend\n\
                      fn other_value -> i64\n  %0:i64 = const 73\n  ret %0\nend\n";
const CLI: &str = env!("CARGO_BIN_EXE_noesis");
// Literal spellings from frozen SPEC §7.1, independent of the compiler's name builder.
const EXPORTS: &[(&str, [&str; 2])] = &[
    ("noesis", ["noesis_answer", "noesis_other_value"]),
    ("acme", ["acme_answer", "acme_other_value"]),
    (
        "long_custom_prefix",
        [
            "long_custom_prefix_answer",
            "long_custom_prefix_other_value",
        ],
    ),
    ("", ["answer", "other_value"]),
];

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

fn check_exports(path: &Path, expected: &str) {
    let path = CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: we load our own compiler output with RTLD_NOW and keep its handle
    // live until all calls finish. Both fixture functions are () -> i64.
    unsafe {
        let handle = dlopen(path.as_ptr(), 2);
        assert!(!handle.is_null(), "dlopen {path:?} (prefix {expected:?})");
        for &(prefix, names) in EXPORTS {
            for (name, value) in names.into_iter().zip([42, 73]) {
                let symbol = CString::new(name).unwrap();
                let ptr = dlsym(handle, symbol.as_ptr());
                if prefix == expected {
                    assert!(!ptr.is_null(), "missing {name} for prefix {expected:?}");
                    let call: unsafe extern "C" fn() -> i64 = std::mem::transmute(ptr);
                    assert_eq!(call(), value, "{name}");
                } else {
                    assert!(
                        ptr.is_null(),
                        "unexpected alias {name} for prefix {expected:?}"
                    );
                }
            }
        }
        for name in [c"_answer", c"_other_value"] {
            assert!(
                dlsym(handle, name.as_ptr()).is_null(),
                "unexpected alias {name:?}"
            );
        }
        assert_eq!(dlclose(handle), 0);
    }
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        for i in 0.. {
            let path = env::temp_dir().join(format!("noesis-prefix-{}-{i}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => {
                    fs::write(path.join("lib.noe"), SOURCE).unwrap();
                    fs::create_dir(path.join("home")).unwrap();
                    return Self(path);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create fixture: {e}"),
            }
        }
        unreachable!()
    }

    fn build(&self, prefix: Option<&str>, expected_cache: &str) {
        let cache_off = expected_cache == "off";
        let trace = cache_off
            && (env::var("NOESIS_TEST_NATIVE_PREFIX_TRACE").as_deref() == Ok("1")
                || env::var("GITHUB_JOB").as_deref() == Ok("guest-loader"));
        let mut cmd = if trace {
            // Keep normal PATH. Follow all descendants, including failed exec attempts.
            let mut c = Command::new("strace");
            c.args(["-f", "-qq", "-s", "4096", "-e", "trace=execve,execveat"])
                .args(["-e", "signal=none", "-o", "trace.log", CLI]);
            c
        } else {
            Command::new(CLI)
        };

        cmd.current_dir(&self.0)
            .env("HOME", self.0.join("home"))
            .env("XDG_CACHE_HOME", self.0.join("home/.cache"))
            .env_remove("NOESIS_NO_CACHE")
            .env_remove("NOESIS_CACHE_DIR")
            .args([
                "build",
                "lib.noe",
                "--backend",
                "native",
                "--target",
                "x86_64",
            ])
            .args([
                "--crate-type",
                "cdylib",
                "--cache-dir",
                "cache",
                "-o",
                "out.so",
            ]);
        if let Some(p) = prefix {
            cmd.args(["--prefix", p]);
        }
        if cache_off {
            cmd.arg("--no-cache");
        }
        let r = cmd
            .output()
            .expect("running the native CLI or required strace");
        assert!(r.status.success(), "{prefix:?}: {r:?}");
        let exec_trace = trace.then(|| {
            let trace = fs::read_to_string(self.0.join("trace.log")).unwrap();
            assert!(
                only_cli_exec(&trace, CLI),
                "unexpected exec trace:\n{trace}"
            );
            trace
        });

        // Load outside the traced producer. Remove the output after each use: a
        // missing write must not accidentally pass by reloading the previous .so.
        let out = self.0.join("out.so");
        check_exports(&out, prefix.unwrap_or("noesis"));
        fs::remove_file(out).unwrap();
        let stdout = String::from_utf8(r.stdout).unwrap();
        assert!(
            stdout.contains(&format!("cache={expected_cache},")),
            "{prefix:?}: {stdout}"
        );
        if let Some(trace) = exec_trace {
            // Bypass libtest's success capture, and report only after loader
            // checks succeeded. An absent trace is not evidence.
            writeln!(
                std::io::stderr().lock(),
                "TRACED native prefix (FFI calls returned 42, 73): {trace}"
            )
            .unwrap();
        } else if cache_off {
            writeln!(
                std::io::stderr().lock(),
                "SKIP native prefix strace (set NOESIS_TEST_NATIVE_PREFIX_TRACE=1 to run)"
            )
            .unwrap();
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn prefix_selects_final_artifacts_but_reuses_the_stage2_compiler() {
    let f = Fixture::new();
    for (prefix, cache) in [
        (None, "cold-populated"),
        (Some("noesis"), "artifact-hit"),
        (Some("acme"), "stage2-hit"),
        (Some("long_custom_prefix"), "stage2-hit"),
        (Some(""), "stage2-hit"),
        (None, "artifact-hit"),
        (Some("long_custom_prefix"), "artifact-hit"),
        (Some("acme"), "artifact-hit"),
        (Some(""), "artifact-hit"),
    ] {
        f.build(prefix, cache);
    }

    // Confirm the status messages against the independently populated on-disk
    // cache: one compiler and four libraries, not a compiler per requested ABI.
    for (dir, expected) in [("native_stage2", 1), ("native_artifacts", EXPORTS.len())] {
        let count = fs::read_dir(f.0.join("cache").join(dir))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "so"))
            .count();
        assert_eq!(count, expected, "{dir}");
    }
}

#[test]
fn uncached_custom_prefix_can_be_loaded_and_called() {
    let f = Fixture::new();
    f.build(Some("acme"), "off");
    assert!(!f.0.join("cache").exists(), "disabled cache was populated");
}
