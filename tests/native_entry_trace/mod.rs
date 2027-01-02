#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

// strace -f can prefix each record with its PID. Every other record (including
// failed and unfinished execs) is a failure, not just successful tool launches.
pub(super) fn only_cli_exec(trace: &str, cli: &str) -> bool {
    let mut lines = trace.lines();
    let Some(line) = lines.next() else {
        return false;
    };
    let line = line.trim_start();
    let syscall = match line.split_once(char::is_whitespace) {
        Some((pid, rest)) if pid.bytes().all(|b| b.is_ascii_digit()) => rest.trim_start(),
        _ => line,
    };
    let Some((call, result)) = syscall.rsplit_once(')') else {
        return false;
    };
    lines.next().is_none()
        && call.starts_with(&format!("execve(\"{cli}\", ["))
        && call.contains("], ")
        && result.trim() == "= 0"
}

#[test]
fn trace_accepts_only_the_initial_successful_cli_exec() {
    let cli = "/work area/noesis";
    let call = r#"execve("/work area/noesis", ["noesis", "build"], 0x123 /* 40 vars */) = 0"#;
    let initial = format!("1234  {call}\n");
    assert!(only_cli_exec(call, cli));
    assert!(only_cli_exec(&initial, cli));
    assert!(!only_cli_exec("", cli));
    assert!(!only_cli_exec(call, "/work area/not-noesis"));
    assert!(!only_cli_exec(&call.replace("= 0", "= -1 ENOENT"), cli));
    for extra in [
        call,
        r#"1235  execve("/usr/bin/ld", ["ld"], NULL) = -1 ENOENT"#,
        r#"1235  execveat(3, "", ["ld"], NULL, AT_EMPTY_PATH) = 0"#,
        r#"1235  execve("/usr/bin/ld", ["ld"],  <unfinished ...>"#,
    ] {
        assert!(!only_cli_exec(&format!("{initial}{extra}\n"), cli));
    }
}

#[test]
fn cold_void_entry_build_traced_on_guest_loader_or_local_opt_in() {
    use std::{env, fs, io::Write, path::Path, process::Command};

    if env::var("GITHUB_JOB").as_deref() != Ok("guest-loader")
        && env::var("NOESIS_TEST_NATIVE_ENTRY_TRACE").as_deref() != Ok("1")
    {
        // Bypass libtest's success capture: a skipped trace is not evidence.
        writeln!(
            std::io::stderr().lock(),
            "SKIP native entry strace (set NOESIS_TEST_NATIVE_ENTRY_TRACE=1 to run)"
        )
        .unwrap();
        return;
    }

    let f = super::Fixture::new();
    let source = "!N2\nfn seven -> i64\n  %0:i64 = const 7\n  ret %0\nend\n\
                  fn main -> void\n  %0:i64 = call seven\n  ret\nend\n";
    fs::write(f.0.join("tiny.noe"), source).unwrap();
    let home = f.0.join("home");
    fs::create_dir(&home).unwrap();
    let cli = env!("CARGO_BIN_EXE_noesis");
    assert!(Path::new(cli).is_absolute());
    // Keep the ambient PATH: even an unsuccessful compiler/linker lookup counts.
    let build = Command::new("strace")
        .current_dir(&f.0)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .args(["-f", "-qq", "-s", "4096", "-e", "trace=execve,execveat"])
        .args(["-e", "signal=none", "-o", "trace.log"])
        .args([cli, "build", "tiny.noe", "--backend", "native"])
        .args(["--target", "x86_64", "--crate-type", "bin"])
        .args(["--no-cache", "--cache-dir", "cache", "-o", "app"])
        .output()
        .expect("strace is required for the native entry trace gate");
    assert!(
        build.status.success() && build.stderr.is_empty(),
        "strace/build: {build:?}"
    );
    let trace = fs::read_to_string(f.0.join("trace.log")).unwrap();
    assert!(
        only_cli_exec(&trace, cli),
        "expected only initial CLI execve, got:\n{trace}"
    );
    assert_eq!(
        Command::new(f.0.join("app")).status().unwrap().code(),
        Some(0)
    );
    writeln!(
        std::io::stderr().lock(),
        "TRACED native entry build (product exit 0): {trace}"
    )
    .unwrap();
}
