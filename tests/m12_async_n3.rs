//! TDD Integration & End-to-End CLI Suite for M12-3 (#103):
//! Zero-`Pin` `async fn` / `await` / LIFO `defer` & `block_on(...)` wired directly
//! into the main `!N3` frontend and `noesis check` / `noesis run --jit` / `noesis build` CLI.

use std::process::Command;

use noesis::async_rt::{
    has_async_or_defer_syntax, FRAME_SLOT_CANCELLED, FRAME_SLOT_DEFER_RAN, POLL_STATUS_CANCELLED,
    POLL_STATUS_PENDING, POLL_STATUS_READY,
};
use noesis::jit::{JitArg, JitModule};
use noesis::nir::lower_n2_module;
use noesis::sys::frontend::n3::{lower_n3_to_n2, lower_n3_to_n2_with_map};
use noesis::sys::{parse_sys_noe, verify_sys_module};

fn make_temp_dir(tag: &str) -> std::path::PathBuf {
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("noesis_m12_async_{tag}_{pid}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn cli_check_async_main_with_three_awaits_and_lifo_defers() {
    let bin = env!("CARGO_BIN_EXE_noesis");
    let dir = make_temp_dir("check");
    let app_path = dir.join("async_check.noe");

    std::fs::write(
        &app_path,
        r#"!N3
fn double_plus(v: i64, inc: i64) -> i64 {
    ret v * 2 + inc
}

async fn main() -> i64 {
    var cleanup: i64 = 0
    defer {
        cleanup = cleanup * 10 + 1
    }
    let a = await double_plus(5, 1)
    defer {
        cleanup = cleanup * 10 + 2
    }
    let b = await double_plus(a, 3)
    defer {
        cleanup = cleanup * 10 + 3
    }
    let c = await (b + 4)
    ret a + b + c
}
"#,
    )
    .expect("write async_check.noe");

    let chk = Command::new(bin)
        .args(["check"])
        .arg(&app_path)
        .output()
        .expect("run noesis check");
    assert!(
        chk.status.success(),
        "noesis check failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&chk.stdout),
        String::from_utf8_lossy(&chk.stderr)
    );
    assert!(
        String::from_utf8_lossy(&chk.stdout).contains("!N3 -> !N2"),
        "expected !N3 -> !N2 check output, got: {}",
        String::from_utf8_lossy(&chk.stdout)
    );

    let chk_json = Command::new(bin)
        .args(["check"])
        .arg(&app_path)
        .args(["--diag", "json"])
        .output()
        .expect("run noesis check --diag json");
    assert!(
        chk_json.status.success(),
        "noesis check --diag json failed: {}",
        String::from_utf8_lossy(&chk_json.stderr)
    );
    let json = String::from_utf8_lossy(&chk_json.stdout);
    assert!(
        json.contains("\"ok\":true") && json.contains("\"!N3\""),
        "unexpected JSON check output: {json}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_run_jit_async_main_prints_exact_result() {
    let bin = env!("CARGO_BIN_EXE_noesis");
    let dir = make_temp_dir("run_jit");
    let app_path = dir.join("async_run.noe");

    // double_plus(5, 1) = 11
    // double_plus(11, 3) = 25
    // await (25 + 4) = 29
    // total = 11 + 25 + 29 = 65
    std::fs::write(
        &app_path,
        r#"!N3
fn double_plus(v: i64, inc: i64) -> i64 {
    ret v * 2 + inc
}

async fn main() -> i64 {
    var log: i64 = 0
    defer {
        log = log * 10 + 1
    }
    let a = await double_plus(5, 1)
    defer {
        log = log * 10 + 2
    }
    let b = await double_plus(a, 3)
    let c = await (b + 4)
    ret a + b + c
}
"#,
    )
    .expect("write async_run.noe");

    let run = Command::new(bin)
        .args(["run"])
        .arg(&app_path)
        .args(["--jit"])
        .output()
        .expect("run noesis run --jit");
    assert!(
        run.status.success(),
        "noesis run --jit failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        stdout.contains("65"),
        "expected computed async result 65 in stdout, got:\n{stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_build_llvm_bin_and_execute_async_app_as_os_process() {
    let bin = env!("CARGO_BIN_EXE_noesis");
    let dir = make_temp_dir("llvm_bin");
    let app_path = dir.join("async_app.noe");
    let exe_path = dir.join("async_app");

    // Trace exact expected exit code (fits in 0..=255 for POSIX process status):
    // defer_trace(1):
    //   acc starts at 1
    //   inside `if acc > 0`, defer #1 (`acc = acc * 10 + 1`), defer #2 (`acc = acc * 10 + 2`)
    //   leaving `if` block runs defer #2 then defer #1 (LIFO):
    //   1 -> 1*10+2 = 12 -> 12*10+1 = 121
    // async fn main():
    //   a = await defer_trace(1) => 121
    //   loop i = 0, 1, 2:
    //     await (10 + i) => 10, 11, 12 => loop_sum = 33
    //   if a > 100:
    //     b = await 7 => 7
    //   ret (a + loop_sum + b) = 121 + 33 + 7 = 161
    std::fs::write(
        &app_path,
        r#"!N3
fn defer_trace(seed: i64) -> i64 {
    var acc: i64 = seed
    if acc > 0 {
        defer {
            acc = acc * 10 + 1
        }
        defer {
            acc = acc * 10 + 2
        }
    }
    ret acc
}

async fn main() -> i64 {
    var closed: i64 = 0
    defer {
        closed += 1
    }
    let a = await defer_trace(1)
    var loop_sum: i64 = 0
    var i: i64 = 0
    while i < 3 {
        let chunk = await (10 + i)
        loop_sum += chunk
        i += 1
    }
    var bonus: i64 = 0
    if a > 100 {
        let b = await 7
        bonus = b
    }
    ret a + loop_sum + bonus
}
"#,
    )
    .expect("write async_app.noe");

    let build = Command::new(bin)
        .args(["build"])
        .arg(&app_path)
        .args(["--backend", "llvm", "--crate-type", "bin", "-o"])
        .arg(&exe_path)
        .output()
        .expect("run noesis build --backend llvm --crate-type bin");
    assert!(
        build.status.success(),
        "noesis build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    assert!(
        exe_path.is_file(),
        "expected compiled executable at {}",
        exe_path.display()
    );

    let status = Command::new(&exe_path)
        .status()
        .expect("execute compiled async_app binary directly as OS process");
    assert_eq!(
        status.code(),
        Some(161),
        "expected OS process exit code 161 (121 LIFO defer + 33 async loop + 7 branch await), got {:?}",
        status.code()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sync_fn_multiple_lifo_defers_early_ret_and_block_exit_preserve_return_value() {
    let src = r#"!N3
fn sync_defer_paths(log: mut<i64>, x: i64) -> i64 {
    guard 4 <= #log
    var idx: usize = 0
    var result: i64 = x * 3
    defer {
        result = 9999
        if idx < #log {
            log[idx] = 1
            idx += 1
        }
    }
    defer {
        result = 8888
        if idx < #log {
            log[idx] = 2
            idx += 1
        }
    }
    if x < 0 {
        ret result - 5
    }
    defer {
        result = 7777
        if idx < #log {
            log[idx] = 3
            idx += 1
        }
    }
    result += 4
    ret result
}

fn sync_void_defer(log: mut<i64>) {
    guard 2 <= #log
    var pos: usize = 0
    defer {
        if pos < #log {
            log[pos] = 10
            pos += 1
        }
    }
    defer {
        if pos < #log {
            log[pos] = 20
            pos += 1
        }
    }
}

fn sync_loop_defer_break(limit: i64) -> i64 {
    var trace: i64 = 0
    var i: i64 = 0
    while i < limit {
        defer {
            trace = trace * 10 + (i + 1)
        }
        if i == 2 {
            break
        }
        i += 1
    }
    ret trace
}
"#;

    let out = lower_n3_to_n2_with_map(src).expect("lower sync !N3 with defers");
    assert!(out.n2_source.starts_with("!N2\n"));
    assert_eq!(out.n2_source.lines().count(), out.line_map.len());
    assert!(
        !out.n2_source.contains("unsafe") && !out.n2_source.contains("trusted"),
        "lowered !N2 must have 0 unsafe and 0 trusted"
    );

    let sys_mod = parse_sys_noe(&out.n2_source).expect("parse lowered !N2");
    verify_sys_module(&sys_mod).expect("Octagon verify sync defer module");
    let nir = lower_n2_module(&sys_mod).expect("lower !N2 to NIR");
    let jit = JitModule::compile(&nir).expect("JIT compile sync defer module");

    // Path 1: normal return (all 3 defers run in LIFO order: 3, 2, 1; return value 10*3+4 = 34 preserved!)
    let mut log_normal = [0i64; 4];
    let ret_normal = jit
        .call_i64(
            "sync_defer_paths",
            &[JitArg::mut_slice(&mut log_normal), JitArg::I64(10)],
        )
        .expect("call sync_defer_paths normal");
    assert_eq!(
        ret_normal, 34,
        "defer mutations must not clobber already-evaluated return value"
    );
    assert_eq!(log_normal, [3, 2, 1, 0]);

    // Path 2: early return (only defers 1 & 2 were registered; LIFO order: 2, 1; return value (-2)*3-5 = -11!)
    let mut log_early = [0i64; 4];
    let ret_early = jit
        .call_i64(
            "sync_defer_paths",
            &[JitArg::mut_slice(&mut log_early), JitArg::I64(-2)],
        )
        .expect("call sync_defer_paths early");
    assert_eq!(ret_early, -11);
    assert_eq!(log_early, [2, 1, 0, 0]);

    // Path 3: void fn implicit exit runs defers in LIFO order: [20, 10]
    let mut log_void = [0i64; 2];
    jit.call_dynamic("sync_void_defer", &[JitArg::mut_slice(&mut log_void)])
        .expect("call sync_void_defer");
    assert_eq!(log_void, [20, 10]);

    // Path 4: loop-scoped defer executes at end of iteration (after `i += 1`) and on `break` (before `i += 1`):
    //   iter i=0 -> i becomes 1 -> defer appends 1+1=2
    //   iter i=1 -> i becomes 2 -> defer appends 2+1=3 (trace=23)
    //   iter i=2 -> break triggers defer with i=2 -> appends 2+1=3 (trace=233)
    let loop_trace = jit
        .call_i64("sync_loop_defer_break", &[JitArg::I64(10)])
        .expect("call sync_loop_defer_break");
    assert_eq!(loop_trace, 233);
}

#[test]
fn mixed_sync_fn_async_fn_and_block_on_verified_and_jit_executed() {
    let src = r#"!N3
fn step1(a: i64) -> i64 {
    var v: i64 = a * 2
    if v > 0 {
        defer {
            v += 5
        }
    }
    ret v
}

fn step2(x: i64, y: i64) -> i64 {
    ret x + y * 3
}

async fn child_async(n: i64) -> i64 {
    var sum: i64 = 0
    for i in 0..n {
        let v = await (i + 1)
        sum += v
    }
    ret sum
}

async fn worker(a: i64, b: i64) -> i64 {
    var cleanup_log: i64 = 0
    defer {
        cleanup_log = cleanup_log * 10 + 1
    }
    let s1 = await step1(a)
    defer {
        cleanup_log = cleanup_log * 10 + 2
    }
    let s2 = await step2(s1, b)
    let c = await child_async(4)
    ret s1 + s2 + c
}

fn sync_entry(a: i64, b: i64) -> i64 {
    let r = block_on(worker(a, b))
    ret r + 100
}
"#;

    let out = lower_n3_to_n2_with_map(src).expect("lower mixed sync + async + block_on !N3");
    assert!(out.n2_source.starts_with("!N2\n"));
    assert_eq!(out.n2_source.lines().count(), out.line_map.len());
    assert!(
        !out.n2_source.contains("unsafe") && !out.n2_source.contains("trusted"),
        "lowered !N2 must have 0 unsafe and 0 trusted"
    );
    assert!(
        out.n2_source.contains("fn poll_worker"),
        "expected poll_worker state machine in lowered !N2"
    );
    assert!(
        out.n2_source.contains("fn poll_child_async"),
        "expected poll_child_async state machine in lowered !N2"
    );

    let sys_mod = parse_sys_noe(&out.n2_source).expect("parse lowered !N2");
    let cert = verify_sys_module(&sys_mod).expect("Octagon formal verification");
    assert!(
        cert.total_eliminated_bounds_checks() > 0,
        "Octagon prover must eliminate frame/status slice bounds checks"
    );
    let nir = lower_n2_module(&sys_mod).expect("lower !N2 to NIR");
    let jit = JitModule::compile(&nir).expect("JIT compile mixed module");

    // a = 4, b = 3:
    //   step1(4) = 4*2 + 5 = 13
    //   step2(13, 3) = 13 + 9 = 22
    //   child_async(4) = 1 + 2 + 3 + 4 = 10
    //   worker(4, 3) = 13 + 22 + 10 = 45
    //   sync_entry(4, 3) = 45 + 100 = 145
    let got = jit
        .call_i64("sync_entry", &[JitArg::I64(4), JitArg::I64(3)])
        .expect("call sync_entry via JIT");
    assert_eq!(got, 145);

    // Also verify zero-Pin poll_worker directly: first poll suspends (Pending), and mid-await cancellation triggers defer #0 only!
    let mut frame = [0i64; 32];
    frame[5] = 4; // param `a`
    frame[6] = 3; // param `b`
    let mut status = [0i64; 2];

    let _ = jit
        .call_i64(
            "poll_worker",
            &[
                JitArg::mut_slice(&mut frame),
                JitArg::I64(0),
                JitArg::mut_slice(&mut status),
            ],
        )
        .expect("first poll_worker");
    assert_eq!(status[0], POLL_STATUS_PENDING);
    assert_eq!(
        status[1], 13,
        "await step1(4) must yield 13 in out_status[1]"
    );

    // Cancel after first suspension: only defer #0 was registered!
    frame[FRAME_SLOT_CANCELLED] = 1;
    let _ = jit
        .call_i64(
            "poll_worker",
            &[
                JitArg::mut_slice(&mut frame),
                JitArg::I64(0),
                JitArg::mut_slice(&mut status),
            ],
        )
        .expect("cancelled poll_worker");
    assert_eq!(status[0], POLL_STATUS_CANCELLED);
    assert_eq!(frame[FRAME_SLOT_DEFER_RAN], 1);

    // Drive a fresh frame to Ready and verify both defers ran!
    let mut frame2 = [0i64; 32];
    frame2[5] = 4;
    frame2[6] = 3;
    let mut resume_val = 0i64;
    let mut final_val = 0i64;
    for _ in 0..16 {
        let r = jit
            .call_i64(
                "poll_worker",
                &[
                    JitArg::mut_slice(&mut frame2),
                    JitArg::I64(resume_val),
                    JitArg::mut_slice(&mut status),
                ],
            )
            .expect("poll_worker step");
        if status[0] == POLL_STATUS_PENDING {
            resume_val = status[1];
        } else {
            assert_eq!(status[0], POLL_STATUS_READY);
            final_val = r;
            break;
        }
    }
    assert_eq!(final_val, 45);
    assert_eq!(frame2[FRAME_SLOT_DEFER_RAN], 2);
}

#[test]
fn async_and_defer_detection_and_error_diagnostics() {
    // Comments, string literals, and longer identifiers must NOT trigger async/defer bridge.
    let plain = r#"!N3
// async fn fake() { defer { } await 1 block_on(x()) }
fn deferred_work(buf: ro<u8>) -> i64 {
    if buf.at(0, "defer async await block_on(") {
        ret 1
    }
    ret 0
}
"#;
    assert!(!has_async_or_defer_syntax(plain));

    // Real syntax triggers detection.
    assert!(has_async_or_defer_syntax(
        "!N3\nasync fn f() -> i64 { ret 1 }\n"
    ));
    assert!(has_async_or_defer_syntax("!N3\nfn f() { defer { } }\n"));
    assert!(has_async_or_defer_syntax(
        "!N3\nfn f() -> i64 { ret block_on(g()) }\n"
    ));

    // `ret` inside sync `defer` must error cleanly.
    let bad_sync_defer = r#"!N3
fn bad() -> i64 {
    defer {
        ret 1
    }
    ret 0
}
"#;
    let err = lower_n3_to_n2(bad_sync_defer).expect_err("ret inside defer must fail");
    assert!(
        err.message.contains("defer"),
        "expected defer error, got: {err}"
    );

    // `block_on` on a non-async function must error cleanly.
    let bad_block_on = r#"!N3
fn sync_only(x: i64) -> i64 {
    ret x + 1
}
fn caller() -> i64 {
    ret block_on(sync_only(5))
}
"#;
    let err = lower_n3_to_n2(bad_block_on).expect_err("block_on on sync fn must fail");
    assert!(
        err.message.contains("block_on") || err.message.contains("async"),
        "expected block_on error, got: {err}"
    );

    // `await` inside `defer` in async fn must error cleanly.
    let bad_async_defer = r#"!N3
async fn main() -> i64 {
    defer {
        await 1
    }
    ret 0
}
"#;
    let err = lower_n3_to_n2(bad_async_defer).expect_err("await inside async defer must fail");
    assert!(
        err.message.contains("defer"),
        "expected defer error, got: {err}"
    );

    // `await` inside a synchronous `fn` must error cleanly.
    let bad_sync_await = r#"!N3
fn sync_bad() -> i64 {
    let x = await 1
    ret x
}
"#;
    let err = lower_n3_to_n2(bad_sync_await).expect_err("await inside sync fn must fail");
    assert!(
        err.message.contains("await") && err.message.contains("async"),
        "expected sync await error, got: {err}"
    );
}

#[test]
fn edge_cases_direct_sync_calls_in_async_defer_continue_else_if_and_multiple_block_on() {
    let src = r#"!N3
fn combine(a: i64, b: i64) -> i64 {
    ret a * 10 + b
}

fn sync_else_if_and_continue(n: i64) -> u64 {
    var acc: u64 = 0
    var i: i64 = 0
    while i < n {
        i += 1
        defer acc += u64(1)
        if i == 2 {
            continue
        } else if i == 4 {
            defer {
                acc += u64(10)
            }
            ret acc + u64(100)
        } else {
            acc += u64(2)
        }
    }
    ret acc
}

pub async fn calc(seed: i64, flag: i64) -> i64 {
    var log: i64 = 0
    let base = combine(seed, 5)
    defer {
        log = combine(log, 9)
    }
    if flag != 0 {
        let v = await (base + 1)
        ret v + 2
    } else {
        let v = await combine(base, 3)
        ret v
    }
}

fn sum_two_block_on(a: i64, b: i64) -> i64 {
    ret block_on(calc(a, 1)) + block_on(calc(b, 0))
}
"#;

    let out = lower_n3_to_n2_with_map(src).expect("lower edge-case !N3 module");
    assert_eq!(out.n2_source.lines().count(), out.line_map.len());
    let sys_mod = parse_sys_noe(&out.n2_source).expect("parse lowered !N2");
    verify_sys_module(&sys_mod).expect("Octagon verify edge-case module");
    let nir = lower_n2_module(&sys_mod).expect("lower edge-case NIR");
    let jit = JitModule::compile(&nir).expect("JIT compile edge-case module");

    // sync_else_if_and_continue(10):
    //   i=1: else -> acc=2, end-of-iter defer -> acc=3
    //   i=2: continue -> defer -> acc=4
    //   i=3: else -> acc=6, end-of-iter defer -> acc=7
    //   i=4: else if -> ret (acc + 100 = 107) snapshotted BEFORE defers (+10, +1)! => returns 107
    let got_sync = jit
        .call_dynamic("sync_else_if_and_continue", &[JitArg::I64(10)])
        .expect("call sync_else_if_and_continue");
    assert_eq!(got_sync, noesis::jit::JitValue::U64(107));

    // calc(2, 1): base = 25, await(26) -> 26 + 2 = 28
    // calc(3, 0): base = 35, await(combine(35, 3)=353) -> 353
    // sum = 28 + 353 = 381
    let got_async = jit
        .call_i64("sum_two_block_on", &[JitArg::I64(2), JitArg::I64(3)])
        .expect("call sum_two_block_on");
    assert_eq!(got_async, 381);
}
