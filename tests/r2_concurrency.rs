//! TDD Integration & Conformance Suite for R2-2:
//! Structured Concurrency, Streaming Backpressure, Cancellation Safety, and
//! pure-`!N3` `stdlib/async_conc.noe`.
//!
//! Verifies:
//! 1. `CancelToken` hierarchical parent->child propagation (and child->parent isolation),
//!    callback listeners, and `CancelGuard` RAII auto-cancel unless disarmed.
//! 2. Bounded `mpsc::channel(cap)` backpressure (`try_send`, `send`, `send_timeout`,
//!    `send_cancelable`, `recv`, `recv_timeout`, `recv_cancelable`) and `oneshot::channel()`.
//! 3. `task::scope` structured concurrency joining ALL spawned children with zero leaks
//!    and immediate sibling cancellation on error or panic, plus `timeout(dur, token, op)`.
//! 4. `InFlightTracker::spawn_detached` + `shutdown_drain(timeout)` graceful drain and
//!    `DrainTimeout { remaining }`.
//! 5. 100% cancellation-safe `select2` / `select2_cancelable` / `select2_timeout` across
//!    bounded `mpsc` and `oneshot` channels with zero dropped messages.
//! 6. `Stream<T>` backpressured pipeline (`from_mpsc`, `map`, `filter`, `take`,
//!    `buffered(8)`, `collect_bounded`) processing 10,000 items under a slow consumer
//!    with peak in-flight buffer strictly `<= 8`.
//! 7. `stdlib/async_conc.noe` pure-`!N3` (0 `unsafe`, 0 `trusted`) lowering, Octagon
//!    formal bounds verification, W^X JIT compilation, and bit-exact execution.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use noesis::concurrency::cancel::{CancelGuard, CancelToken};
use noesis::concurrency::channels::{
    mpsc, oneshot, CancelRecvError, CancelSendError, RecvError, RecvTimeoutError, SendTimeoutError,
    TryRecvError, TrySendError,
};
use noesis::concurrency::scope::{
    select2, select2_cancelable, select2_timeout, task, timeout, DrainTimeout, InFlightTracker,
    ScopeError, Select2, Select2Cancel, Select2Timeout, TimeoutError,
};
use noesis::concurrency::stream::{BackpressureMetrics, BoundExceeded, Stream};
use noesis::jit::JitModule;
use noesis::nir::lower_n2_module;
use noesis::sys::frontend::n3::{is_n3_source, lower_n3_to_n2};
use noesis::sys::{parse_sys_noe, verify_sys_module};

// ============================================================================
// 1. CancelToken & CancelGuard
// ============================================================================

#[test]
fn cancel_token_parent_child_propagation_and_isolation() {
    let root = CancelToken::new();
    let child_a = root.child_token();
    let child_b = root.child_token();
    let grandchild_a = child_a.child_token();

    assert!(!root.is_cancelled());
    assert!(!child_a.is_cancelled());
    assert!(!child_b.is_cancelled());
    assert!(!grandchild_a.is_cancelled());

    // Cancelling child_a MUST propagate to grandchild_a, but MUST NOT cancel root or child_b.
    assert!(child_a.cancel_with_reason("child_a failed"));
    assert!(!child_a.cancel()); // idempotent
    assert!(child_a.is_cancelled());
    assert!(grandchild_a.is_cancelled());
    assert_eq!(child_a.reason().as_deref(), Some("child_a failed"));
    assert_eq!(grandchild_a.reason().as_deref(), Some("child_a failed"));
    assert!(!root.is_cancelled());
    assert!(!child_b.is_cancelled());

    // Cancelling root MUST propagate to child_b.
    assert!(root.cancel_with_reason("shutdown"));
    assert!(root.is_cancelled());
    assert!(child_b.is_cancelled());
    assert_eq!(child_b.reason().as_deref(), Some("shutdown"));

    // Child created from an already-cancelled parent starts cancelled immediately.
    let late_child = root.child_token();
    assert!(late_child.is_cancelled());
    assert_eq!(late_child.reason().as_deref(), Some("shutdown"));
}

#[test]
fn cancel_guard_raii_auto_cancels_on_drop_and_unwind_unless_disarmed() {
    // 1. Armed guard cancels on normal drop.
    let tok1 = CancelToken::new();
    {
        let _guard = tok1.drop_guard();
        assert!(!tok1.is_cancelled());
    }
    assert!(tok1.is_cancelled());

    // 2. Disarmed guard does NOT cancel on drop.
    let tok2 = CancelToken::new();
    {
        let guard = CancelGuard::new(tok2.clone());
        let returned = guard.disarm();
        assert!(!returned.is_cancelled());
    }
    assert!(!tok2.is_cancelled());

    // 3. Armed guard cancels automatically during stack unwinding on panic.
    let tok3 = CancelToken::new();
    let tok3_clone = tok3.clone();
    let res = std::panic::catch_unwind(move || {
        let _guard = tok3_clone.drop_guard();
        panic!("simulated failure");
    });
    assert!(res.is_err());
    assert!(tok3.is_cancelled());

    // 4. Listeners fire once on cancel, can be unregistered, and fire immediately if already cancelled.
    let tok4 = CancelToken::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let removed_calls = Arc::new(AtomicUsize::new(0));

    let c1 = Arc::clone(&calls);
    let _id1 = tok4.on_cancel(move || {
        c1.fetch_add(1, Ordering::SeqCst);
    });
    let c2 = Arc::clone(&removed_calls);
    let id2 = tok4.on_cancel(move || {
        c2.fetch_add(1, Ordering::SeqCst);
    });
    assert!(tok4.unregister(id2));
    assert!(!tok4.unregister(id2));

    tok4.cancel();
    tok4.cancel();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(removed_calls.load(Ordering::SeqCst), 0);

    // Registering on an already-cancelled token invokes immediately.
    let immediate = Arc::new(AtomicBool::new(false));
    let imm = Arc::clone(&immediate);
    tok4.on_cancel(move || imm.store(true, Ordering::SeqCst));
    assert!(immediate.load(Ordering::SeqCst));
}

// ============================================================================
// 2. Bounded MPSC & Oneshot Channels
// ============================================================================

#[test]
fn mpsc_bounded_backpressure_blocks_and_wakes_on_recv() {
    let (tx, rx) = mpsc::channel::<usize>(4);
    assert_eq!(tx.capacity(), 4);

    for i in 0..4 {
        tx.try_send(i).expect("within capacity 4");
    }
    assert_eq!(tx.len(), 4);
    assert!(tx.is_full());
    assert_eq!(tx.try_send(4), Err(TrySendError::Full(4)));

    // Spawn producer that blocks on the 5th item until consumer receives.
    let tx2 = tx.clone();
    let sent_fifth = Arc::new(AtomicBool::new(false));
    let sent_fifth_bg = Arc::clone(&sent_fifth);
    let started = Arc::new(Barrier::new(2));
    let started_bg = Arc::clone(&started);

    let producer = thread::spawn(move || {
        started_bg.wait();
        tx2.send(4)
            .expect("5th item should succeed once space frees");
        sent_fifth_bg.store(true, Ordering::SeqCst);
    });

    started.wait();
    thread::sleep(Duration::from_millis(35));
    assert!(
        !sent_fifth.load(Ordering::SeqCst),
        "5th send MUST remain blocked under backpressure while cap=4 queue is full"
    );

    // Receiving 1 item relieves backpressure and unblocks the 5th send.
    assert_eq!(rx.recv(), Ok(0));
    producer.join().expect("producer joined");
    assert!(sent_fifth.load(Ordering::SeqCst));

    // Remaining 4 items arrive in strict FIFO order.
    let rest: Vec<usize> = (0..4).map(|_| rx.recv().unwrap()).collect();
    assert_eq!(rest, vec![1, 2, 3, 4]);
}

#[test]
fn mpsc_send_cancelable_and_recv_cancelable_wake_immediately() {
    // 1. Blocked send_cancelable wakes immediately when CancelToken fires.
    let (tx, rx) = mpsc::channel::<u64>(4);
    for i in 0..4 {
        tx.try_send(i).unwrap();
    }
    let tok = CancelToken::new();
    let tok_sender = tok.clone();
    let started = Arc::new(Barrier::new(2));
    let started_bg = Arc::clone(&started);

    let sender = thread::spawn(move || {
        started_bg.wait();
        let t0 = Instant::now();
        let res = tx.send_cancelable(999, &tok_sender);
        (res, t0.elapsed())
    });

    started.wait();
    thread::sleep(Duration::from_millis(25));
    let cancel_at = Instant::now();
    tok.cancel();

    let (res, _total_elapsed) = sender.join().unwrap();
    let wake_latency = cancel_at.elapsed();
    assert_eq!(res, Err(CancelSendError::Cancelled(999)));
    assert!(
        wake_latency < Duration::from_millis(250),
        "send_cancelable should wake immediately on cancel, took {wake_latency:?}"
    );

    // Drain the 4 items to confirm channel remained intact.
    for expected in 0..4 {
        assert_eq!(rx.try_recv(), Ok(expected));
    }

    // 2. Blocked recv_cancelable wakes immediately when CancelToken fires.
    let (tx2, rx2) = mpsc::channel::<u64>(4);
    let rtok = CancelToken::new();
    let rtok_bg = rtok.clone();
    let rstarted = Arc::new(Barrier::new(2));
    let rstarted_bg = Arc::clone(&rstarted);

    let receiver = thread::spawn(move || {
        rstarted_bg.wait();
        rx2.recv_cancelable(&rtok_bg)
    });

    rstarted.wait();
    thread::sleep(Duration::from_millis(25));
    let cancel_at2 = Instant::now();
    rtok.cancel();

    let rres = receiver.join().unwrap();
    assert_eq!(rres, Err(CancelRecvError::Cancelled));
    assert!(cancel_at2.elapsed() < Duration::from_millis(250));
    drop(tx2);
}

#[test]
fn mpsc_timeouts_and_disconnect_draining() {
    let (tx, rx) = mpsc::channel::<i32>(2);
    assert_eq!(
        rx.recv_timeout(Duration::from_millis(20)),
        Err(RecvTimeoutError::Timeout)
    );

    tx.send(10).unwrap();
    tx.send(20).unwrap();
    assert_eq!(
        tx.send_timeout(30, Duration::from_millis(20)),
        Err(SendTimeoutError::Timeout(30))
    );

    // Drop all senders: buffered items MUST still drain before Disconnected.
    drop(tx);
    assert_eq!(rx.recv(), Ok(10));
    assert_eq!(rx.recv(), Ok(20));
    assert_eq!(rx.recv(), Err(RecvError::Disconnected));
    assert_eq!(rx.try_recv(), Err(TryRecvError::Disconnected));
}

#[test]
fn oneshot_send_recv_cancel_timeout_and_drop() {
    // Normal send & recv.
    let (tx, rx) = oneshot::channel::<String>();
    let h = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        tx.send("hello".to_string()).unwrap();
    });
    assert_eq!(rx.recv().unwrap(), "hello");
    h.join().unwrap();

    // Sender dropped without sending -> Disconnected.
    let (tx2, rx2) = oneshot::channel::<u32>();
    drop(tx2);
    assert_eq!(rx2.recv(), Err(RecvError::Disconnected));

    // recv_cancelable wakes immediately on cancel.
    let (_tx3, rx3) = oneshot::channel::<u32>();
    let tok = CancelToken::new();
    let tok_bg = tok.clone();
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        tok_bg.cancel();
    });
    assert_eq!(rx3.recv_cancelable(&tok), Err(CancelRecvError::Cancelled));

    // recv_timeout returns Timeout without consuming future message.
    let (tx4, rx4) = oneshot::channel::<u32>();
    assert_eq!(
        rx4.recv_timeout(Duration::from_millis(20)),
        Err(RecvTimeoutError::Timeout)
    );
    tx4.send(77).unwrap();
    assert_eq!(rx4.try_recv(), Ok(77));
}

// ============================================================================
// 3. Structured Concurrency: task::scope & timeout
// ============================================================================

#[test]
fn task_scope_joins_all_children_with_zero_leaked_tasks() {
    let completed = AtomicUsize::new(0);
    let sum = AtomicUsize::new(0);

    let result = task::scope(|s| {
        for i in 1..=16usize {
            let completed_ref = &completed;
            let sum_ref = &sum;
            s.spawn(move |_tok| -> Result<(), &'static str> {
                thread::sleep(Duration::from_millis((i % 5) as u64 * 4));
                sum_ref.fetch_add(i, Ordering::SeqCst);
                completed_ref.fetch_add(1, Ordering::SeqCst);
                Ok(())
            });
        }
        "all_spawned"
    });

    assert_eq!(result.expect("scope should succeed"), "all_spawned");
    // Guaranteed: EVERY spawned child completed before `task::scope` returned.
    assert_eq!(completed.load(Ordering::SeqCst), 16);
    assert_eq!(sum.load(Ordering::SeqCst), 136);
}

#[test]
fn task_scope_error_immediately_cancels_siblings_and_joins_all() {
    let siblings_cancelled = AtomicUsize::new(0);
    let all_exited = AtomicUsize::new(0);
    let ready = Barrier::new(5);

    let res = task::scope(|s| {
        for _ in 0..4 {
            let cancelled_ref = &siblings_cancelled;
            let exited_ref = &all_exited;
            let ready_ref = &ready;
            s.spawn(move |tok| -> Result<(), &'static str> {
                ready_ref.wait();
                // Wait for sibling cancellation (would hang 10s if not cancelled!).
                if tok.wait_timeout(Duration::from_secs(5)) {
                    cancelled_ref.fetch_add(1, Ordering::SeqCst);
                }
                exited_ref.fetch_add(1, Ordering::SeqCst);
                Ok(())
            });
        }

        // 5th task triggers an error immediately after all siblings are live.
        let exited_ref = &all_exited;
        let ready_ref = &ready;
        s.spawn(move |_tok| -> Result<(), &'static str> {
            ready_ref.wait();
            thread::sleep(Duration::from_millis(10));
            exited_ref.fetch_add(1, Ordering::SeqCst);
            Err("worker_5_boom")
        });
    });

    match res {
        Err(ScopeError::TaskFailed { errors }) => {
            assert!(errors.iter().any(|e| e.contains("worker_5_boom")));
        }
        other => panic!("expected ScopeError::TaskFailed, got {other:?}"),
    }
    assert_eq!(
        siblings_cancelled.load(Ordering::SeqCst),
        4,
        "all 4 siblings MUST observe immediate CancelToken cancellation"
    );
    assert_eq!(
        all_exited.load(Ordering::SeqCst),
        5,
        "all 5 tasks MUST be joined before task::scope returns"
    );
}

#[test]
fn task_scope_panic_cancels_siblings_and_joins_all() {
    let sibling_saw_cancel = AtomicBool::new(false);
    let sibling_exited = AtomicBool::new(false);

    let res = task::scope(|s| {
        let saw_ref = &sibling_saw_cancel;
        let exited_ref = &sibling_exited;
        s.spawn(move |tok| -> Result<(), &'static str> {
            if tok.wait_timeout(Duration::from_secs(5)) {
                saw_ref.store(true, Ordering::SeqCst);
            }
            exited_ref.store(true, Ordering::SeqCst);
            Ok(())
        });

        s.spawn(move |_tok| -> Result<(), &'static str> {
            thread::sleep(Duration::from_millis(15));
            panic!("boom_panic");
        });
    });

    match res {
        Err(ScopeError::TaskPanicked { messages }) => {
            assert!(messages.iter().any(|m| m.contains("boom_panic")));
        }
        other => panic!("expected ScopeError::TaskPanicked, got {other:?}"),
    }
    assert!(sibling_saw_cancel.load(Ordering::SeqCst));
    assert!(sibling_exited.load(Ordering::SeqCst));
}

#[test]
fn timeout_helper_success_elapsed_and_cancelled() {
    let root = CancelToken::new();

    // 1. Fast operation succeeds.
    let ok = timeout(Duration::from_secs(1), &root, |_tok| 42usize);
    assert_eq!(ok, Ok(42));

    // 2. Slow cooperative operation times out and its child token is cancelled.
    let op_cancelled = Arc::new(AtomicBool::new(false));
    let op_cancelled_bg = Arc::clone(&op_cancelled);
    let elapsed_res = timeout(Duration::from_millis(30), &root, move |tok| {
        if tok.wait_timeout(Duration::from_secs(2)) {
            op_cancelled_bg.store(true, Ordering::SeqCst);
        }
        99usize
    });
    assert!(matches!(elapsed_res, Err(TimeoutError::Elapsed(_))));
    // Give the cooperative worker a moment to observe the cancel signal.
    thread::sleep(Duration::from_millis(25));
    assert!(op_cancelled.load(Ordering::SeqCst));
    assert!(!root.is_cancelled(), "timeout must NOT cancel parent token");

    // 3. Parent token cancellation aborts timeout immediately.
    let cancel_tok = CancelToken::new();
    let cancel_tok_bg = cancel_tok.clone();
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        cancel_tok_bg.cancel();
    });
    let t0 = Instant::now();
    let cancel_res = timeout(Duration::from_secs(5), &cancel_tok, |tok| {
        tok.wait();
        7usize
    });
    assert_eq!(cancel_res, Err(TimeoutError::Cancelled));
    assert!(t0.elapsed() < Duration::from_millis(500));
}

// ============================================================================
// 4. InFlightTracker & shutdown_drain
// ============================================================================

#[test]
fn inflight_tracker_spawn_detached_and_graceful_drain() {
    let tracker = InFlightTracker::new();
    let completed = Arc::new(AtomicUsize::new(0));

    for i in 0..8 {
        let comp = Arc::clone(&completed);
        tracker
            .spawn_detached(move |tok| {
                // Either finish naturally or finish promptly on shutdown cancellation.
                let _ = tok.wait_timeout(Duration::from_millis(20 + i * 5));
                comp.fetch_add(1, Ordering::SeqCst);
            })
            .expect("spawn_detached should succeed before drain");
    }

    assert!(tracker.in_flight() > 0);
    let report = tracker
        .shutdown_drain(Duration::from_secs(2))
        .expect("all detached tasks should drain cleanly");
    assert_eq!(tracker.in_flight(), 0);
    assert_eq!(completed.load(Ordering::SeqCst), 8);
    assert_eq!(report.total_completed, 8);

    // Rejects new detached spawns once draining.
    assert!(tracker.spawn_detached(|_| {}).is_err());
}

#[test]
fn inflight_tracker_shutdown_drain_timeout_reports_remaining() {
    let tracker = InFlightTracker::new();
    let release = Arc::new((Mutex::new(false), Condvar::new()));

    for _ in 0..2 {
        let rel = Arc::clone(&release);
        tracker
            .spawn_detached(move |_tok| {
                let (mu, cv) = &*rel;
                let mut released = mu.lock().unwrap();
                while !*released {
                    released = cv.wait(released).unwrap();
                }
            })
            .unwrap();
    }

    assert_eq!(tracker.in_flight(), 2);
    let err = tracker
        .shutdown_drain(Duration::from_millis(40))
        .expect_err("stuck tasks must trigger DrainTimeout");
    assert_eq!(err, DrainTimeout { remaining: 2 });

    // Now release the tasks and verify drain completes cleanly.
    {
        let (mu, cv) = &*release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    tracker
        .shutdown_drain(Duration::from_secs(2))
        .expect("drain should succeed after tasks release");
    assert_eq!(tracker.in_flight(), 0);
}

// ============================================================================
// 5. Cancellation-Safe select2
// ============================================================================

#[test]
fn select2_bounded_mpsc_is_cancellation_safe_never_drops_items() {
    let (tx_a, rx_a) = mpsc::channel::<usize>(4);
    let (tx_b, rx_b) = mpsc::channel::<usize>(4);

    // Pre-load BOTH channels so both are simultaneously ready.
    tx_a.send(1000).unwrap();
    tx_b.send(2000).unwrap();

    let mut seen_a = BTreeSet::new();
    let mut seen_b = BTreeSet::new();

    match select2(&rx_a, &rx_b) {
        Select2::First(Ok(v)) => {
            seen_a.insert(v);
            // The non-selected channel MUST still contain 2000!
            assert_eq!(rx_b.try_recv(), Ok(2000));
            seen_b.insert(2000);
        }
        Select2::Second(Ok(v)) => {
            seen_b.insert(v);
            // The non-selected channel MUST still contain 1000!
            assert_eq!(rx_a.try_recv(), Ok(1000));
            seen_a.insert(1000);
        }
        other => panic!("unexpected select2 result: {other:?}"),
    }
    assert_eq!(seen_a.len(), 1);
    assert_eq!(seen_b.len(), 1);

    // High-concurrency race: 200 items on A + 200 items on B through cap=4 channels.
    let prod_a = thread::spawn(move || {
        for i in 0..200 {
            tx_a.send(i).unwrap();
        }
    });
    let prod_b = thread::spawn(move || {
        for i in 0..200 {
            tx_b.send(i).unwrap();
        }
    });

    let mut got_a = BTreeSet::new();
    let mut got_b = BTreeSet::new();
    let mut a_closed = false;
    let mut b_closed = false;

    while !(a_closed && b_closed) {
        if a_closed {
            match rx_b.recv() {
                Ok(v) => {
                    assert!(got_b.insert(v), "duplicate on B: {v}");
                }
                Err(RecvError::Disconnected) => b_closed = true,
            }
        } else if b_closed {
            match rx_a.recv() {
                Ok(v) => {
                    assert!(got_a.insert(v), "duplicate on A: {v}");
                }
                Err(RecvError::Disconnected) => a_closed = true,
            }
        } else {
            match select2(&rx_a, &rx_b) {
                Select2::First(Ok(v)) => {
                    assert!(got_a.insert(v), "duplicate on A: {v}");
                }
                Select2::First(Err(RecvError::Disconnected)) => a_closed = true,
                Select2::Second(Ok(v)) => {
                    assert!(got_b.insert(v), "duplicate on B: {v}");
                }
                Select2::Second(Err(RecvError::Disconnected)) => b_closed = true,
            }
        }
    }

    prod_a.join().unwrap();
    prod_b.join().unwrap();
    assert_eq!(got_a.len(), 200);
    assert_eq!(got_b.len(), 200);
}

#[test]
fn select2_oneshot_pair_and_cancelable_never_loses_messages() {
    // 1. Two ready oneshots: selecting one MUST preserve the other.
    let (tx1, rx1) = oneshot::channel::<&'static str>();
    let (tx2, rx2) = oneshot::channel::<&'static str>();
    tx1.send("left").unwrap();
    tx2.send("right").unwrap();

    match select2(&rx1, &rx2) {
        Select2::First(Ok("left")) => assert_eq!(rx2.recv(), Ok("right")),
        Select2::Second(Ok("right")) => assert_eq!(rx1.recv(), Ok("left")),
        other => panic!("unexpected oneshot select2: {other:?}"),
    }

    // 2. Mixed mpsc + oneshot with select2_timeout.
    let (_tx_m, rx_m) = mpsc::channel::<u32>(2);
    let (tx_o, rx_o) = oneshot::channel::<u32>();
    assert_eq!(
        select2_timeout(&rx_m, &rx_o, Duration::from_millis(20)),
        Select2Timeout::Timeout
    );
    tx_o.send(55).unwrap();
    assert_eq!(
        select2_timeout(&rx_m, &rx_o, Duration::from_millis(200)),
        Select2Timeout::Second(Ok(55))
    );

    // 3. select2_cancelable returns Cancelled without losing subsequent sends.
    let (tx_c1, rx_c1) = mpsc::channel::<u32>(2);
    let (tx_c2, rx_c2) = oneshot::channel::<u32>();
    let tok = CancelToken::new();
    let tok_bg = tok.clone();
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        tok_bg.cancel();
    });
    assert_eq!(
        select2_cancelable(&rx_c1, &rx_c2, &tok),
        Select2Cancel::Cancelled
    );
    tx_c1.send(11).unwrap();
    tx_c2.send(22).unwrap();
    assert_eq!(rx_c1.recv(), Ok(11));
    assert_eq!(rx_c2.recv(), Ok(22));
}

// ============================================================================
// 6. Stream<T> Backpressure & Bounded Collection
// ============================================================================

#[test]
fn stream_10000_items_buffered_8_slow_consumer_never_exceeds_peak_8() {
    const TOTAL: usize = 10_000;
    const MAX_IN_FLIGHT: usize = 8;

    let live_in_flight = Arc::new(AtomicUsize::new(0));
    let observed_peak = Arc::new(AtomicUsize::new(0));
    let metrics = Arc::new(BackpressureMetrics::new());

    let live_prod = Arc::clone(&live_in_flight);
    let peak_prod = Arc::clone(&observed_peak);

    let mut stream = Stream::from_iter(0..TOTAL)
        .map(move |item| {
            let now = live_prod.fetch_add(1, Ordering::SeqCst) + 1;
            peak_prod.fetch_max(now, Ordering::SeqCst);
            item * 2
        })
        .buffered_with_metrics(MAX_IN_FLIGHT, Arc::clone(&metrics));

    let mut count = 0usize;
    while let Some(val) = stream.next() {
        assert_eq!(val, count * 2, "items must preserve exact FIFO order");
        // Simulate a slow consumer periodically so the fast producer constantly
        // hits the backpressure ceiling throughout the 10,000-item stream.
        if count % 250 == 0 {
            thread::sleep(Duration::from_micros(250));
        }
        live_in_flight.fetch_sub(1, Ordering::SeqCst);
        count += 1;
    }

    assert_eq!(count, TOTAL);
    assert_eq!(live_in_flight.load(Ordering::SeqCst), 0);

    let ext_peak = observed_peak.load(Ordering::SeqCst);
    let internal_peak = metrics.peak_in_flight();
    assert!(
        (1..=MAX_IN_FLIGHT).contains(&ext_peak),
        "external peak in-flight MUST NEVER exceed {MAX_IN_FLIGHT}, observed {ext_peak}"
    );
    assert!(
        (1..=MAX_IN_FLIGHT).contains(&internal_peak),
        "internal buffer peak MUST NEVER exceed {MAX_IN_FLIGHT}, observed {internal_peak}"
    );
}

#[test]
fn stream_from_mpsc_combinators_take_and_collect_bounded() {
    // 1. Push -> mpsc -> Stream::from_mpsc -> filter -> map -> take -> collect_bounded
    let (tx, rx) = mpsc::channel::<usize>(4);
    let producer = thread::spawn(move || {
        for i in 0..100 {
            if tx.send(i).is_err() {
                break;
            }
        }
    });

    let items = Stream::from_mpsc(rx)
        .filter(|x| x % 2 == 0)
        .map(|x| x + 1)
        .buffered(4)
        .take(10)
        .collect_bounded(10)
        .expect("10 items fits within limit 10");
    assert_eq!(items, vec![1, 3, 5, 7, 9, 11, 13, 15, 17, 19]);
    producer.join().unwrap();

    // 2. collect_bounded stops and returns Err(BoundExceeded) when stream exceeds limit.
    let err = Stream::from_iter(0..50usize)
        .buffered(4)
        .collect_bounded(7)
        .expect_err("50 items must exceed bound 7");
    assert_eq!(
        err,
        BoundExceeded {
            limit: 7,
            collected: vec![0, 1, 2, 3, 4, 5, 6],
        }
    );
}

#[test]
fn stream_push_channel_cancelable_and_scoped_borrowed_channel() {
    // 1. Stream::push_channel + with_cancel terminates cleanly on cancel.
    let (tx, stream) = Stream::push_channel(4);
    let tok = CancelToken::new();
    let tok_prod = tok.clone();
    let prod = thread::spawn(move || {
        for i in 0..1000usize {
            if tx.send_cancelable(i, &tok_prod).is_err() {
                break;
            }
        }
    });

    let mut s = stream.with_cancel(tok.clone());
    assert_eq!(s.next(), Some(0));
    assert_eq!(s.next(), Some(1));
    tok.cancel();
    assert_eq!(s.next(), None);
    prod.join().unwrap();

    // 2. Borrowed (non-'static) &str messages sent through cancelable mpsc inside task::scope!
    let msg = String::from("zero-copy-borrowed");
    let (stx, srx) = mpsc::channel::<&str>(2);
    let received = task::scope(|scope| {
        let msg_ref = msg.as_str();
        let stx_ref = &stx;
        scope.spawn(move |t| -> Result<(), &'static str> {
            stx_ref
                .send_cancelable(msg_ref, &t)
                .map_err(|_| "send_failed")
        });
        srx.recv_cancelable(scope.token()).expect("recv borrowed")
    })
    .expect("scoped borrowed channel succeeded");
    assert_eq!(received, "zero-copy-borrowed");
}

// ============================================================================
// 7. Pure-!N3 stdlib/async_conc.noe Verification & JIT Execution
// ============================================================================

#[test]
fn stdlib_async_conc_n3_verifies_octagon_zero_unsafe_and_jit_executes_bit_exact() {
    let n3_path = concat!(env!("CARGO_MANIFEST_DIR"), "/stdlib/async_conc.noe");
    let src = std::fs::read_to_string(n3_path).expect("stdlib/async_conc.noe must exist");

    assert!(is_n3_source(&src), "stdlib/async_conc.noe must be pure !N3");
    // Strip comments before checking for forbidden `unsafe` / `trusted` tokens.
    let code_only: String = src
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code_only.contains("unsafe"),
        "stdlib/async_conc.noe must contain 0 `unsafe`"
    );
    assert!(
        !code_only.contains("trusted"),
        "stdlib/async_conc.noe must contain 0 `trusted`"
    );

    // Lower !N3 -> !N2, parse, and formally verify via Octagon bounds prover.
    let n2 = lower_n3_to_n2(&src).expect("lower stdlib/async_conc.noe to !N2");
    let sys_mod = parse_sys_noe(&n2).expect("parse lowered !N2");
    let cert = verify_sys_module(&sys_mod).expect("Octagon formal proof on async_conc.noe");
    assert!(
        cert.total_eliminated_bounds_checks() >= 10,
        "expected Octagon to formally prove >= 10 bounds checks, got {}",
        cert.total_eliminated_bounds_checks()
    );

    // Lower to NIR and compile via W^X JIT.
    let nir = lower_n2_module(&sys_mod).expect("lower NIR");
    let jit = JitModule::compile(&nir).expect("compile W^X JIT");

    // --- Test A: Ring-buffer backpressure queue ---
    let rb_init: unsafe extern "C" fn(*mut usize, usize, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("rb_init").expect("rb_init")) };
    let rb_push: unsafe extern "C" fn(*mut usize, usize, *mut u64, usize, u64) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("rb_push").expect("rb_push")) };
    let rb_pop: unsafe extern "C" fn(*mut usize, usize, *mut u64, usize, *mut u64, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("rb_pop").expect("rb_pop")) };
    let rb_close: unsafe extern "C" fn(*mut usize, usize, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("rb_close").expect("rb_close")) };
    let rb_len: unsafe extern "C" fn(*const usize, usize) -> usize =
        unsafe { std::mem::transmute(jit.fn_ptr("rb_len").expect("rb_len")) };
    let rb_peak: unsafe extern "C" fn(*const usize, usize) -> usize =
        unsafe { std::mem::transmute(jit.fn_ptr("rb_peak").expect("rb_peak")) };

    let mut meta = [0usize; 6];
    let mut ring = [0u64; 4];
    let mut out_val = [0u64; 1];

    unsafe {
        assert_eq!(rb_init(meta.as_mut_ptr(), meta.len(), 4), 0);
        // Push 4 items (cap=4).
        for v in 10..14u64 {
            assert_eq!(
                rb_push(
                    meta.as_mut_ptr(),
                    meta.len(),
                    ring.as_mut_ptr(),
                    ring.len(),
                    v
                ),
                1
            );
        }
        // 5th push MUST return 0 (backpressure full!).
        assert_eq!(
            rb_push(
                meta.as_mut_ptr(),
                meta.len(),
                ring.as_mut_ptr(),
                ring.len(),
                99
            ),
            0
        );
        assert_eq!(rb_len(meta.as_ptr(), meta.len()), 4);
        assert_eq!(rb_peak(meta.as_ptr(), meta.len()), 4);

        // Pop 2 items -> 10, 11, then push 2 more (wrap-around!) -> 14, 15.
        for expected in [10u64, 11] {
            assert_eq!(
                rb_pop(
                    meta.as_mut_ptr(),
                    meta.len(),
                    ring.as_mut_ptr(),
                    ring.len(),
                    out_val.as_mut_ptr(),
                    out_val.len()
                ),
                1
            );
            assert_eq!(out_val[0], expected);
        }
        for v in [14u64, 15] {
            assert_eq!(
                rb_push(
                    meta.as_mut_ptr(),
                    meta.len(),
                    ring.as_mut_ptr(),
                    ring.len(),
                    v
                ),
                1
            );
        }
        // Close channel (code=1): push must fail (-1), but buffered items 12, 13, 14, 15 drain!
        assert_eq!(rb_close(meta.as_mut_ptr(), meta.len(), 1), 0);
        assert_eq!(
            rb_push(
                meta.as_mut_ptr(),
                meta.len(),
                ring.as_mut_ptr(),
                ring.len(),
                77
            ),
            -1
        );
        for expected in [12u64, 13, 14, 15] {
            assert_eq!(
                rb_pop(
                    meta.as_mut_ptr(),
                    meta.len(),
                    ring.as_mut_ptr(),
                    ring.len(),
                    out_val.as_mut_ptr(),
                    out_val.len()
                ),
                1
            );
            assert_eq!(out_val[0], expected);
        }
        // Empty & closed -> -1.
        assert_eq!(
            rb_pop(
                meta.as_mut_ptr(),
                meta.len(),
                ring.as_mut_ptr(),
                ring.len(),
                out_val.as_mut_ptr(),
                out_val.len()
            ),
            -1
        );

        // Batch drain with wrap-around via rb_stream_drain_batch.
        let rb_drain: unsafe extern "C" fn(
            *mut usize,
            usize,
            *mut u64,
            usize,
            *mut u64,
            usize,
        ) -> usize = std::mem::transmute(
            jit.fn_ptr("rb_stream_drain_batch")
                .expect("rb_stream_drain_batch"),
        );
        assert_eq!(rb_init(meta.as_mut_ptr(), meta.len(), 4), 0);
        for v in [100u64, 200, 300, 400] {
            assert_eq!(
                rb_push(
                    meta.as_mut_ptr(),
                    meta.len(),
                    ring.as_mut_ptr(),
                    ring.len(),
                    v
                ),
                1
            );
        }
        let mut batch = [0u64; 3];
        let drained = rb_drain(
            meta.as_mut_ptr(),
            meta.len(),
            ring.as_mut_ptr(),
            ring.len(),
            batch.as_mut_ptr(),
            batch.len(),
        );
        assert_eq!(drained, 3);
        assert_eq!(batch, [100, 200, 300]);
        assert_eq!(rb_len(meta.as_ptr(), meta.len()), 1);
    }

    // --- Test B: Hierarchical CancelToken state transitions ---
    let cancel_init: unsafe extern "C" fn(*mut u64, usize) -> usize =
        unsafe { std::mem::transmute(jit.fn_ptr("cancel_init").expect("cancel_init")) };
    let cancel_trigger: unsafe extern "C" fn(*mut u64, usize, *const usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(jit.fn_ptr("cancel_trigger").expect("cancel_trigger")) };
    let cancel_is_cancelled: unsafe extern "C" fn(*const u64, usize, usize) -> u64 = unsafe {
        std::mem::transmute(
            jit.fn_ptr("cancel_is_cancelled")
                .expect("cancel_is_cancelled"),
        )
    };
    let cancel_guard_drop: unsafe extern "C" fn(
        *mut u64,
        usize,
        *const usize,
        usize,
        usize,
        u64,
    ) -> usize =
        unsafe { std::mem::transmute(jit.fn_ptr("cancel_guard_drop").expect("cancel_guard_drop")) };

    // Tree: 0 (root) -> 1, 2; 1 -> 3; 3 -> 4
    let parents = [0usize, 0, 0, 1, 3];
    let mut states = [99u64; 5];

    unsafe {
        assert_eq!(cancel_init(states.as_mut_ptr(), states.len()), 5);
        // Cancelling node 1 cancels 1, 3, 4 (3 nodes) but NOT root 0 or sibling 2!
        let newly = cancel_trigger(
            states.as_mut_ptr(),
            states.len(),
            parents.as_ptr(),
            parents.len(),
            1,
        );
        assert_eq!(newly, 3);
        assert_eq!(cancel_is_cancelled(states.as_ptr(), states.len(), 0), 0);
        assert_eq!(cancel_is_cancelled(states.as_ptr(), states.len(), 1), 1);
        assert_eq!(cancel_is_cancelled(states.as_ptr(), states.len(), 2), 0);
        assert_eq!(cancel_is_cancelled(states.as_ptr(), states.len(), 3), 1);
        assert_eq!(cancel_is_cancelled(states.as_ptr(), states.len(), 4), 1);

        // Disarmed guard drop on node 2 does NOT cancel node 2.
        assert_eq!(
            cancel_guard_drop(
                states.as_mut_ptr(),
                states.len(),
                parents.as_ptr(),
                parents.len(),
                2,
                1
            ),
            0
        );
        assert_eq!(cancel_is_cancelled(states.as_ptr(), states.len(), 2), 0);

        // Armed guard drop on root 0 cancels root 0 (node 2 was already disarmed, 1/3/4 cancelled).
        let root_cancelled = cancel_guard_drop(
            states.as_mut_ptr(),
            states.len(),
            parents.as_ptr(),
            parents.len(),
            0,
            0,
        );
        assert_eq!(root_cancelled, 1);
        assert_eq!(cancel_is_cancelled(states.as_ptr(), states.len(), 0), 1);
    }

    // --- Test C: In-flight counter & graceful drain ---
    let inflight_init: unsafe extern "C" fn(*mut usize, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("inflight_init").expect("inflight_init")) };
    let inflight_spawn: unsafe extern "C" fn(*mut usize, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("inflight_spawn").expect("inflight_spawn")) };
    let inflight_complete: unsafe extern "C" fn(*mut usize, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("inflight_complete").expect("inflight_complete")) };
    let inflight_begin_drain: unsafe extern "C" fn(*mut usize, usize) -> usize = unsafe {
        std::mem::transmute(
            jit.fn_ptr("inflight_begin_drain")
                .expect("inflight_begin_drain"),
        )
    };

    let mut ctr = [0usize; 4];
    unsafe {
        assert_eq!(inflight_init(ctr.as_mut_ptr(), ctr.len()), 0);
        assert_eq!(inflight_spawn(ctr.as_mut_ptr(), ctr.len()), 1);
        assert_eq!(inflight_spawn(ctr.as_mut_ptr(), ctr.len()), 2);
        assert_eq!(inflight_begin_drain(ctr.as_mut_ptr(), ctr.len()), 2);
        // Spawning while draining is rejected (-1).
        assert_eq!(inflight_spawn(ctr.as_mut_ptr(), ctr.len()), -1);
        assert_eq!(inflight_complete(ctr.as_mut_ptr(), ctr.len()), 1);
        assert_eq!(inflight_complete(ctr.as_mut_ptr(), ctr.len()), 0);
        // Underflow protection returns -1.
        assert_eq!(inflight_complete(ctr.as_mut_ptr(), ctr.len()), -1);
        assert_eq!(ctr[2], 2); // total_spawned
        assert_eq!(ctr[3], 2); // total_completed
    }
}
