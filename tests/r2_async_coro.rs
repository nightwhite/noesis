//! TDD Integration Suite for R2-1:
//! - NIR v2 Zero-`Pin` `!N3` Coroutine Lowerer (`async fn` / `await` / `defer`)
//! - Cross-Platform OS Async I/O Reactor (`epoll` + `io_uring` probe / `kqueue` / `IOCP`)
//! - Work-Stealing `spawn_blocking` Thread Pool & `libnoesis_rt` C-ABI exports

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use noesis::async_rt::{
    lower_async_n3, noesis_rt_backend_kind, noesis_rt_free, noesis_rt_new,
    noesis_rt_spawn_blocking_sum, AsyncRuntime, AwaitResolution, CompiledCoro, CoroExecutor,
    CoroPollStatus, ReactorBackend, WorkStealingPool,
};
use noesis::jit::JitModule;
use noesis::nir::lower_n2_module;
use noesis::sys::{parse_sys_noe, verify_sys_module};

#[test]
fn zero_pin_multi_await_lower_verify_jit_and_defer_normal_completion() {
    let src = r#"!N3
async fn pipeline(seed: i64, scale: i64) -> i64 {
    var cleanup_log: i64 = 0
    let local_tmp = seed + 1
    let base = local_tmp * scale
    defer {
        cleanup_log = cleanup_log * 10 + 1
    }
    let a = await fetch_a()
    defer {
        cleanup_log = cleanup_log * 10 + 2
    }
    let b = await fetch_b()
    let c = await fetch_c()
    ret base + a + b * 2 + c * 3
}
"#;

    let lowered = lower_async_n3(src).expect("lower !N3 async fn");
    assert_eq!(lowered.fn_name, "pipeline");
    assert_eq!(lowered.poll_fn_name, "poll_pipeline");
    assert!(
        !lowered.layout.requires_pin,
        "Zero-Pin coroutine frame must never require Pin"
    );
    assert!(
        lowered
            .layout
            .live_across_await
            .contains(&"base".to_string()),
        "base is live across await, got: {:?}",
        lowered.layout.live_across_await
    );
    assert!(
        lowered.layout.live_across_await.contains(&"a".to_string()),
        "a is live across await"
    );
    assert!(
        lowered.layout.live_across_await.contains(&"b".to_string()),
        "b is live across await"
    );
    assert!(
        !lowered
            .layout
            .live_across_await
            .contains(&"local_tmp".to_string()),
        "local_tmp is only used before the first await and must not be live across await"
    );
    assert!(
        !lowered.n2_source.contains("unsafe") && !lowered.n2_source.contains("trusted"),
        "lowered !N2 must have 0 unsafe and 0 trusted"
    );

    // Explicitly prove parse_sys_noe + Octagon verify_sys_module + lower_n2_module + JitModule::compile
    let sys_mod = parse_sys_noe(&lowered.n2_source).expect("parse lowered !N2");
    let cert = verify_sys_module(&sys_mod).expect("Octagon formal bounds proof");
    assert!(
        cert.total_eliminated_bounds_checks() > 0,
        "Octagon prover must eliminate frame/status slice bounds checks"
    );
    let nir = lower_n2_module(&sys_mod).expect("lower !N2 to NIR");
    let _jit = JitModule::compile(&nir).expect("JIT compile lowered coroutine");

    // Drive JIT-compiled coroutine across 3 suspension points
    let compiled = CompiledCoro::from_n3(src).expect("compile JIT coroutine");
    let res = CoroExecutor::run_jit_coro(&compiled, &[4, 10], |await_id, step| {
        match (step, await_id) {
            (0, 1) => AwaitResolution::Resume(7),
            (1, 2) => AwaitResolution::Resume(11),
            (2, 3) => AwaitResolution::Resume(13),
            other => panic!("unexpected await: {other:?}"),
        }
    })
    .expect("drive JIT coroutine");

    // seed=4, scale=10 => local_tmp=5, base=50; a=7, b=11, c=13 => 50 + 7 + 22 + 39 = 118
    assert_eq!(res.status, CoroPollStatus::Ready(118));
    assert_eq!(res.awaits_encountered, vec![1, 2, 3]);
    assert_eq!(res.defer_ran_count, 2);
    // LIFO defer order: defer #1 (*10+2) runs before defer #0 (*10+1) => 21
    assert_eq!(
        res.frame_var(&compiled.lowered.layout, "cleanup_log"),
        Some(21)
    );
}

#[test]
fn zero_pin_coro_mid_await_cancellation_triggers_active_defers_only() {
    let src = r#"!N3
async fn guarded_work(x: i64) -> i64 {
    var cleanup_log: i64 = 0
    defer {
        cleanup_log = cleanup_log * 10 + 1
    }
    let a = await step_one()
    defer {
        cleanup_log = cleanup_log * 10 + 2
    }
    let b = await step_two()
    defer {
        cleanup_log = cleanup_log * 10 + 3
    }
    let c = await step_three()
    ret x + a + b + c
}
"#;

    let compiled = CompiledCoro::from_n3(src).expect("compile guarded_work");

    // Cancel after await #1: only defer #0 was active!
    let cancel_early = CoroExecutor::run_jit_coro(&compiled, &[100], |_await_id, step| {
        if step == 0 {
            AwaitResolution::Cancel
        } else {
            AwaitResolution::Resume(1)
        }
    })
    .expect("cancel after await #1");
    assert_eq!(cancel_early.status, CoroPollStatus::Cancelled);
    assert_eq!(cancel_early.awaits_encountered, vec![1]);
    assert_eq!(cancel_early.defer_ran_count, 1);
    assert_eq!(
        cancel_early.frame_var(&compiled.lowered.layout, "cleanup_log"),
        Some(1)
    );

    // Cancel after await #2: defer #1 and defer #0 run in LIFO order (21), NOT defer #2!
    let cancel_mid = CoroExecutor::run_jit_coro(&compiled, &[100], |_await_id, step| match step {
        0 => AwaitResolution::Resume(10),
        1 => AwaitResolution::Cancel,
        _ => unreachable!(),
    })
    .expect("cancel after await #2");
    assert_eq!(cancel_mid.status, CoroPollStatus::Cancelled);
    assert_eq!(cancel_mid.awaits_encountered, vec![1, 2]);
    assert_eq!(cancel_mid.defer_ran_count, 2);
    assert_eq!(
        cancel_mid.frame_var(&compiled.lowered.layout, "cleanup_log"),
        Some(21)
    );

    // Re-polling an already cancelled frame remains Cancelled and does NOT re-run defers.
    let mut frame = cancel_mid.frame.clone();
    let repoll = CoroExecutor::poll_once(&compiled, &mut frame, 999).expect("repoll cancelled");
    assert_eq!(repoll, CoroPollStatus::Cancelled);
    assert_eq!(
        compiled.lowered.layout.read_var(&frame, "cleanup_log"),
        Some(21)
    );
}

#[test]
fn zero_pin_coro_awaits_in_branches_loops_and_early_return_defer() {
    let src = r#"!N3
async fn looped_branch(limit: i64, fast_exit: i64) -> i64 {
    var total: i64 = 0
    var cleanup: i64 = 0
    defer {
        cleanup = cleanup * 10 + 1
    }
    if fast_exit != 0 {
        defer {
            cleanup = cleanup * 10 + 9
        }
        let v = await 77
        ret v + 5
    }
    var i: i64 = 0
    while i < limit {
        let chunk = await (100 + i)
        total += chunk
        i += 1
    }
    ret total
}
"#;

    let compiled = CompiledCoro::from_n3(src).expect("compile looped_branch");

    // Path 1: early return inside branch with branch-scoped defer
    let fast = CoroExecutor::run_jit_coro(&compiled, &[3, 1], |await_id, _step| {
        assert_eq!(await_id, 77);
        AwaitResolution::Resume(37)
    })
    .expect("run fast_exit path");
    assert_eq!(fast.status, CoroPollStatus::Ready(42));
    assert_eq!(fast.awaits_encountered, vec![77]);
    assert_eq!(fast.defer_ran_count, 2);
    assert_eq!(
        fast.frame_var(&compiled.lowered.layout, "cleanup"),
        Some(91)
    );

    // Path 2: while loop suspending 3 times with dynamic await IDs 100, 101, 102
    let looped = CoroExecutor::run_jit_coro(&compiled, &[3, 0], |await_id, _step| {
        AwaitResolution::Resume(await_id - 90)
    })
    .expect("run loop path");
    // 10 + 11 + 12 = 33
    assert_eq!(looped.status, CoroPollStatus::Ready(33));
    assert_eq!(looped.awaits_encountered, vec![100, 101, 102]);
    assert_eq!(looped.defer_ran_count, 1);
    assert_eq!(
        looped.frame_var(&compiled.lowered.layout, "cleanup"),
        Some(1)
    );
}

#[test]
fn linux_epoll_reactor_live_loopback_tcp_readiness_and_timer_wakeup() {
    let rt = AsyncRuntime::new().expect("create AsyncRuntime");
    #[cfg(target_os = "linux")]
    assert!(
        matches!(
            rt.backend(),
            ReactorBackend::Epoll | ReactorBackend::IoUringReady
        ),
        "Linux runtime must report Epoll or IoUringReady, got {:?}",
        rt.backend()
    );
    let probe = rt.io_uring_probe();
    #[cfg(target_os = "linux")]
    assert_eq!(
        rt.backend() == ReactorBackend::IoUringReady,
        probe.supported,
        "backend must match io_uring kernel probe"
    );

    // Live loopback TCP socket readiness via OS reactor
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
    let addr = listener.local_addr().expect("listener addr");

    let mut client = TcpStream::connect(addr).expect("connect loopback client");
    let (mut server, _) = listener.accept().expect("accept loopback server");
    server
        .set_nonblocking(true)
        .expect("set server nonblocking");

    let sock_token = rt
        .register_readable(&server)
        .expect("register server socket readable");

    // Before client sends anything, reactor must not report readiness for sock_token
    let early = rt
        .poll_once(Duration::from_millis(5))
        .expect("early poll_once");
    assert!(
        !early.iter().any(|ev| ev.token == sock_token && ev.readable),
        "socket should not be readable before data arrives"
    );

    // Schedule a 20ms timer AND send TCP payload from another thread after 15ms
    let timer_token = rt.schedule_timer(Duration::from_millis(20));
    let writer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        client
            .write_all(b"ping-noesis-r2")
            .expect("write loopback payload");
        client.flush().expect("flush loopback payload");
    });

    let mut saw_tcp = false;
    let mut saw_timer = false;
    let deadline = Instant::now() + Duration::from_secs(2);
    while (!saw_tcp || !saw_timer) && Instant::now() < deadline {
        let events = rt
            .poll_once(Duration::from_millis(50))
            .expect("reactor poll_once");
        for ev in events {
            if ev.token == sock_token && ev.readable {
                saw_tcp = true;
            }
            if ev.token == timer_token && ev.is_timer {
                saw_timer = true;
            }
        }
    }
    writer.join().expect("join writer thread");

    assert!(saw_tcp, "OS reactor must detect TCP readable event");
    assert!(saw_timer, "OS reactor must fire scheduled timer wakeup");

    let mut buf = [0u8; 32];
    let n = server.read(&mut buf).expect("read loopback bytes");
    assert_eq!(&buf[..n], b"ping-noesis-r2");

    rt.deregister_tcp(&server)
        .expect("deregister loopback socket");

    // Direct sleep test via reactor
    let elapsed = rt
        .sleep(Duration::from_millis(15))
        .expect("reactor sleep 15ms");
    assert!(
        elapsed >= Duration::from_millis(10),
        "sleep elapsed too short: {elapsed:?}"
    );
}

#[test]
fn work_stealing_pool_64_parallel_blocking_jobs_zero_starvation() {
    let pool = WorkStealingPool::new(4);
    let active_peak = Arc::new(AtomicUsize::new(0));
    let in_flight = Arc::new(AtomicUsize::new(0));

    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(64);
    for i in 0..64i64 {
        let peak = Arc::clone(&active_peak);
        let cur = Arc::clone(&in_flight);
        handles.push(pool.spawn_blocking(move || {
            let now = cur.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            // Vary workload so workers steal across deques without starving
            if i % 8 == 0 {
                thread::sleep(Duration::from_millis(6));
            } else {
                let mut acc = 0i64;
                for k in 0..500 {
                    acc = acc.wrapping_add(k ^ i);
                }
                std::hint::black_box(acc);
            }
            cur.fetch_sub(1, Ordering::SeqCst);
            i * i + 7
        }));
    }

    let mut results = Vec::with_capacity(64);
    for h in handles {
        results.push(h.join().expect("blocking task must not panic"));
    }
    let elapsed = t0.elapsed();

    for (i, got) in results.iter().enumerate() {
        let idx = i as i64;
        assert_eq!(*got, idx * idx + 7, "mismatch for job {i}");
    }
    assert!(
        elapsed < Duration::from_secs(2),
        "64 blocking jobs took too long ({elapsed:?}), possible starvation"
    );
    assert!(
        active_peak.load(Ordering::SeqCst) >= 2,
        "expected parallel execution across >= 2 workers, peak={}",
        active_peak.load(Ordering::SeqCst)
    );
    let stats = pool.stats();
    assert_eq!(stats.workers, 4);
    assert_eq!(stats.submitted, 64);
    assert_eq!(stats.completed, 64);
}

#[test]
fn coro_driven_by_async_runtime_and_libnoesis_rt_c_abi() {
    let rt = AsyncRuntime::with_workers(4).expect("create AsyncRuntime");
    let src = r#"!N3
async fn async_sum(seed: i64) -> i64 {
    var closed: i64 = 0
    defer {
        closed += 1
    }
    let delayed = await 1
    let offloaded = await 2
    ret seed + delayed + offloaded
}
"#;
    let compiled = CompiledCoro::from_n3(src).expect("compile async_sum");
    let res = rt
        .block_on_coro(&compiled, &[10], |await_id, _step| match await_id {
            1 => {
                rt.sleep(Duration::from_millis(5)).expect("sleep");
                AwaitResolution::Resume(20)
            }
            2 => {
                let v = rt
                    .spawn_blocking(|| (1..=10i64).sum::<i64>())
                    .join()
                    .expect("spawn_blocking join");
                AwaitResolution::Resume(v)
            }
            other => panic!("unexpected await_id {other}"),
        })
        .expect("block_on_coro");

    assert_eq!(res.status, CoroPollStatus::Ready(10 + 20 + 55));
    assert_eq!(res.defer_ran_count, 1);
    assert_eq!(res.frame_var(&compiled.lowered.layout, "closed"), Some(1));

    // Verify libnoesis_rt C-ABI exports
    let handle = noesis_rt_new(4);
    assert!(!handle.is_null());
    let backend_code = unsafe { noesis_rt_backend_kind(handle) };
    assert!(
        (1..=4).contains(&backend_code),
        "unexpected backend kind {backend_code}"
    );
    let data = [10i64, 20, 30, 40, -5];
    let sum = unsafe { noesis_rt_spawn_blocking_sum(handle, data.as_ptr(), data.len()) };
    assert_eq!(sum, 95);
    let empty_sum = unsafe { noesis_rt_spawn_blocking_sum(handle, std::ptr::null(), 0) };
    assert_eq!(empty_sum, 0);
    unsafe { noesis_rt_free(handle) };

    // Null-safety checks
    assert_eq!(unsafe { noesis_rt_backend_kind(std::ptr::null()) }, 0);
    assert_eq!(
        unsafe { noesis_rt_spawn_blocking_sum(std::ptr::null(), data.as_ptr(), data.len()) },
        0
    );
    unsafe { noesis_rt_free(std::ptr::null_mut()) };
}

#[test]
fn zero_pin_coro_for_loop_standalone_await_repoll_and_defer_validation() {
    let src = r#"!N3
async fn for_and_void_await(n: i64) -> i64 {
    var acc: i64 = 0
    var cleaned: i64 = 0
    defer {
        cleaned += 1
    }
    await notify_start()
    for i in 0..n {
        let v = await (200 + i)
        if v < 0 {
            break
        }
        acc += v
    }
    ret acc
}
"#;
    let compiled = CompiledCoro::from_n3(src).expect("compile for_and_void_await");
    let res = CoroExecutor::run_jit_coro(&compiled, &[4], |await_id, step| {
        if step == 0 {
            assert_eq!(await_id, 1);
            AwaitResolution::Resume(0)
        } else if await_id == 202 {
            // Trigger `break` inside async `for` loop
            AwaitResolution::Resume(-1)
        } else {
            AwaitResolution::Resume(await_id - 190)
        }
    })
    .expect("run for_and_void_await");

    // 200 -> 10, 201 -> 11, 202 -> -1 (break) => acc = 21
    assert_eq!(res.status, CoroPollStatus::Ready(21));
    assert_eq!(res.awaits_encountered, vec![1, 200, 201, 202]);
    assert_eq!(res.defer_ran_count, 1);
    assert_eq!(res.frame_var(&compiled.lowered.layout, "cleaned"), Some(1));

    // Re-polling a completed coroutine returns cached Ready(21) without re-running defer!
    let mut frame = res.frame.clone();
    let repoll = CoroExecutor::poll_once(&compiled, &mut frame, 123).expect("repoll ready");
    assert_eq!(repoll, CoroPollStatus::Ready(21));
    assert_eq!(compiled.lowered.layout.read_var(&frame, "cleaned"), Some(1));

    // `await` inside `defer` must be rejected cleanly by the lowerer
    let invalid = r#"!N3
async fn bad_defer() -> i64 {
    defer {
        await nope()
    }
    ret 0
}
"#;
    let err = lower_async_n3(invalid).expect_err("await inside defer must error");
    assert!(
        err.message.contains("defer"),
        "expected defer error message, got: {err}"
    );
}

#[test]
fn reactor_wait_readable_and_pool_panic_isolation() {
    let rt = AsyncRuntime::with_workers(2).expect("create AsyncRuntime");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind listener");
    let addr = listener.local_addr().expect("local_addr");
    let mut client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    server.set_nonblocking(true).expect("nonblocking");

    let writer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(10));
        client.write_all(b"hi").expect("write");
    });
    let became_readable = rt
        .wait_readable(&server, Duration::from_millis(500))
        .expect("wait_readable");
    writer.join().expect("join");
    assert!(
        became_readable,
        "wait_readable must return true once bytes arrive"
    );

    // Panicking job in WorkStealingPool must not poison workers; subsequent jobs still succeed
    let panicking = rt.spawn_blocking(|| -> i64 {
        panic!("intentional test panic");
    });
    assert!(panicking.join().is_err());

    let healthy = rt.spawn_blocking(|| 42i64);
    assert_eq!(healthy.join().expect("healthy job after panic"), 42);
}
