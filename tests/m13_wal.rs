//! Regression coverage for the single-writer POSIX C runtime, not the Rust-host KV.
#![cfg(target_os = "linux")]
use std::{fs, path::Path, process::Command};

fn checked(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?}: {status}");
}
fn suite(name: &str) {
    let dir = std::env::temp_dir().join(format!("noesis_m13_wal_{}_{name}", std::process::id()));
    fs::create_dir(&dir).expect("fresh fixture directory");
    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/m13_wal");
    let flags = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"];
    let shim = dir.join("io_fault.so");
    let obj = dir.join("rt.o");
    let exe = dir.join("wal_abi");
    checked(
        Command::new(&cc)
            .args(flags)
            .args(["-fPIC", "-shared"])
            .arg(fixtures.join("io_fault.c"))
            .arg("-o")
            .arg(&shim),
    );
    checked(
        Command::new(&cc)
            .args(flags)
            .args([
                "-Dmalloc=m13_test_malloc",
                "-c",
                "src/rt_c/libnoesis_rt.c",
                "-o",
            ])
            .arg(&obj),
    );
    checked(
        Command::new(&cc)
            .args(flags)
            .arg(&obj)
            .arg(fixtures.join("abi.c"))
            .arg("-o")
            .arg(&exe),
    );
    checked(Command::new(exe).arg(name).arg(&dir).arg(shim));
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn wal_abi_commit_results() {
    suite("commit-results");
}
#[test]
fn wal_recovery_prefix() {
    suite("recovery");
}
#[test]
fn wal_allocation_before_commit_and_during_replay() {
    suite("allocation");
}

#[test]
fn wal_read_allocation_results_are_ambiguous() {
    suite("read-allocation");
}
