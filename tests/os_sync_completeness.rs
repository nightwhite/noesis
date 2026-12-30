//! Integration tests for Noesis M6/PR-7 (`noesis::sync_os`):
//! - Futex-backed `NoesisMutex`, writer-fair `NoesisRwLock`, reusable `NoesisBarrier`,
//!   `NoesisOnce`, and thread-safe `OnceCell<T>`
//! - Lock-free Vyukov MPMC `BoundedChannel<T>` & `UnboundedChannel<T>`
//! - Dynamic `TlsKey<T>` & scoped `ThreadArenaRegistry`
//! - `ProcessCommand` real child execution, pipes, env, cwd, exit codes & signals
//! - `EnvView` & cross-platform POSIX + Windows `NoesisPath` normalization
//! - Async-signal-safe `SignalFlag` / `SignalGuard`, `MonotonicTimer`, `WallClock`, `TimerWheel`
//! - Windows `IOCP` ABI layouts, zero-copy `IocpQueue`, and `MsvcX64Abi` / `MsvcAarch64Abi`

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::mem::{align_of, offset_of, size_of};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use noesis::io_pal::{OwnedBuf, Sqe};
use noesis::sync_os::{
    active_signal_guard_count, bounded_channel, raise_signal, unbounded_channel,
    using_native_futex, win32_error_to_posix_errno, win32_errors, AbiArgDesc, BoundedChannel,
    CompletionPacket, EnvView, IocpError, IocpOverlappedSlot, IocpQueue, MonotonicInstant,
    MonotonicTimer, MsvcAarch64Abi, MsvcAbiClass, MsvcArch, MsvcX64Abi, NoesisBarrier, NoesisMutex,
    NoesisOnce, NoesisPath, NoesisRwLock, OnceCell, Overlapped, OverlappedEntry, PathComponent,
    PathFlavor, PathPrefix, ProcessCommand, RecvError, RecvTimeoutError, SendError,
    SendTimeoutError, SignalFlag, SignalGuard, SignalKind, StdioMode, ThreadArenaRegistry,
    TimerWheel, TlsKey, TryRecvError, TrySendError, UnboundedChannel, WallClock, WallTimestamp,
};
use noesis::sys::ast::ScalarType;

// =============================================================================
// 1. Synchronization Primitives (`sync.rs`)
// =============================================================================

#[test]
fn mutex_8_thread_contention_80k_increments_and_try_lock() {
    #[cfg(target_os = "linux")]
    assert!(
        using_native_futex(),
        "Linux host should use native SYS_futex parking"
    );

    let mutex = Arc::new(NoesisMutex::new(0usize));
    {
        let mut g = mutex.lock();
        assert!(mutex.is_locked());
        assert!(mutex.try_lock().is_none());
        assert!(mutex.try_lock_for(Duration::from_millis(2)).is_none());
        *g = 0;
    }
    assert!(!mutex.is_locked());

    let mut handles = Vec::new();
    for _ in 0..8 {
        let m = Arc::clone(&mutex);
        handles.push(thread::spawn(move || {
            for _ in 0..10_000 {
                let mut guard = m.lock();
                *guard += 1;
            }
        }));
    }
    for h in handles {
        h.join().expect("mutex worker panicked");
    }

    let final_val = Arc::try_unwrap(mutex)
        .expect("all workers exited")
        .into_inner();
    assert_eq!(final_val, 80_000);
}

#[test]
fn rwlock_concurrent_readers_and_exclusive_writers_exclusion() {
    #[derive(Debug)]
    struct Pair {
        a: usize,
        b: usize,
    }

    let lock = Arc::new(NoesisRwLock::new(Pair { a: 0, b: 7 }));
    let active_readers = Arc::new(AtomicUsize::new(0));
    let max_concurrent_readers = Arc::new(AtomicUsize::new(0));
    let active_writers = Arc::new(AtomicUsize::new(0));
    let start_barrier = Arc::new(NoesisBarrier::new(6));

    // Phase 1: prove multiple readers hold the lock simultaneously.
    let mut reader_handles = Vec::new();
    for _ in 0..6 {
        let l = Arc::clone(&lock);
        let ar = Arc::clone(&active_readers);
        let mr = Arc::clone(&max_concurrent_readers);
        let sb = Arc::clone(&start_barrier);
        reader_handles.push(thread::spawn(move || {
            let guard = l.read();
            let now = ar.fetch_add(1, Ordering::SeqCst) + 1;
            mr.fetch_max(now, Ordering::SeqCst);
            sb.wait();
            assert_eq!(guard.b, guard.a * 3 + 7);
            ar.fetch_sub(1, Ordering::SeqCst);
            drop(guard);
        }));
    }
    for h in reader_handles {
        h.join().expect("concurrent reader panicked");
    }
    assert!(
        max_concurrent_readers.load(Ordering::SeqCst) >= 2,
        "readers must execute concurrently"
    );

    // Phase 2: mixed contention with 4 readers + 4 writers verifying strict mutual exclusion.
    let mut handles = Vec::new();
    for _ in 0..4 {
        let l = Arc::clone(&lock);
        let ar = Arc::clone(&active_readers);
        let aw = Arc::clone(&active_writers);
        handles.push(thread::spawn(move || {
            for _ in 0..2_000 {
                let g = l.read();
                ar.fetch_add(1, Ordering::SeqCst);
                assert_eq!(
                    aw.load(Ordering::SeqCst),
                    0,
                    "reader overlapped active writer"
                );
                assert_eq!(g.b, g.a * 3 + 7, "reader observed torn write");
                ar.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }
    for _ in 0..4 {
        let l = Arc::clone(&lock);
        let ar = Arc::clone(&active_readers);
        let aw = Arc::clone(&active_writers);
        handles.push(thread::spawn(move || {
            for _ in 0..1_000 {
                let mut g = l.write();
                let prev_w = aw.fetch_add(1, Ordering::SeqCst);
                assert_eq!(prev_w, 0, "two writers overlapped");
                assert_eq!(
                    ar.load(Ordering::SeqCst),
                    0,
                    "writer overlapped active reader"
                );
                g.a += 1;
                g.b = g.a * 3 + 7;
                aw.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }
    for h in handles {
        h.join().expect("rwlock stress worker panicked");
    }

    let final_pair = Arc::try_unwrap(lock).expect("all exited").into_inner();
    assert_eq!(final_pair.a, 4_000);
    assert_eq!(final_pair.b, 4_000 * 3 + 7);
}

#[test]
fn rwlock_writer_fairness_blocks_reader_barging() {
    let lock = Arc::new(NoesisRwLock::new(10u32));
    let r1 = lock.read();
    assert_eq!(lock.reader_count(), 1);
    assert!(lock.try_write().is_none());

    let writer_started = Arc::new(AtomicBool::new(false));
    let writer_acquired = Arc::new(AtomicBool::new(false));

    let l_w = Arc::clone(&lock);
    let ws = Arc::clone(&writer_started);
    let wa = Arc::clone(&writer_acquired);
    let writer_handle = thread::spawn(move || {
        ws.store(true, Ordering::Release);
        let mut g = l_w.write();
        wa.store(true, Ordering::Release);
        *g = 99;
    });

    while !writer_started.load(Ordering::Acquire) {
        thread::yield_now();
    }
    // Wait until writer has marked WRITER_WAITING so try_read() refuses to barge ahead.
    let deadline = MonotonicInstant::now()
        .checked_add(Duration::from_secs(2))
        .unwrap();
    while lock.try_read().is_some() {
        assert!(
            MonotonicInstant::now() < deadline,
            "writer should set WRITER_WAITING bit promptly"
        );
        thread::yield_now();
    }
    assert!(
        !writer_acquired.load(Ordering::Acquire),
        "writer must still wait while r1 is held"
    );

    drop(r1);
    writer_handle.join().expect("writer thread panicked");
    assert!(writer_acquired.load(Ordering::Acquire));
    assert_eq!(*lock.read(), 99);
}

#[test]
fn barrier_multi_phase_8_thread_generation_sync() {
    const THREADS: usize = 8;
    const PHASES: usize = 25;

    let barrier = Arc::new(NoesisBarrier::new(THREADS));
    let phase_slots: Arc<Vec<AtomicUsize>> =
        Arc::new((0..THREADS).map(|_| AtomicUsize::new(0)).collect());
    let leader_counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..PHASES).map(|_| AtomicUsize::new(0)).collect());

    let mut handles = Vec::new();
    for tid in 0..THREADS {
        let b = Arc::clone(&barrier);
        let slots = Arc::clone(&phase_slots);
        let leaders = Arc::clone(&leader_counts);
        handles.push(thread::spawn(move || {
            for phase in 0..PHASES {
                slots[tid].store(phase + 1, Ordering::Release);
                let res = b.wait();
                assert_eq!(res.generation(), (phase * 2) as u32);
                if res.is_leader() {
                    leaders[phase].fetch_add(1, Ordering::Relaxed);
                }
                // After barrier release, every thread's write for `phase` must be visible.
                for slot in slots.iter() {
                    assert!(
                        slot.load(Ordering::Acquire) > phase,
                        "phase {phase} write not visible after barrier"
                    );
                }
                // Second barrier before next phase mutates slots.
                let res2 = b.wait();
                assert_eq!(res2.generation(), (phase * 2 + 1) as u32);
            }
        }));
    }

    for h in handles {
        h.join().expect("barrier thread panicked");
    }
    assert_eq!(barrier.generation(), (PHASES * 2) as u32);
    for (p, count) in leader_counts.iter().enumerate() {
        assert_eq!(
            count.load(Ordering::SeqCst),
            1,
            "phase {p} must elect exactly one leader"
        );
    }
}

#[test]
fn once_and_once_cell_8_thread_stampede_single_init() {
    const THREADS: usize = 8;

    let start = Arc::new(NoesisBarrier::new(THREADS));
    let once = Arc::new(NoesisOnce::new());
    let once_runs = Arc::new(AtomicUsize::new(0));
    let cell = Arc::new(OnceCell::<String>::new());
    let cell_runs = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();
    for tid in 0..THREADS {
        let s = Arc::clone(&start);
        let o = Arc::clone(&once);
        let or = Arc::clone(&once_runs);
        let c = Arc::clone(&cell);
        let cr = Arc::clone(&cell_runs);
        handles.push(thread::spawn(move || {
            s.wait();
            o.call_once(|| {
                thread::sleep(Duration::from_millis(2));
                or.fetch_add(1, Ordering::SeqCst);
            });
            assert!(o.is_completed());

            let val_ref = c.get_or_init(|| {
                thread::sleep(Duration::from_millis(2));
                cr.fetch_add(1, Ordering::SeqCst);
                format!("initialized-once-by-{tid}")
            });
            (val_ref as *const String as usize, val_ref.clone())
        }));
    }

    let results: Vec<(usize, String)> = handles
        .into_iter()
        .map(|h| h.join().expect("once stampede thread panicked"))
        .collect();

    assert_eq!(once_runs.load(Ordering::SeqCst), 1);
    assert_eq!(cell_runs.load(Ordering::SeqCst), 1);
    let (first_ptr, first_val) = &results[0];
    for (ptr, val) in &results {
        assert_eq!(ptr, first_ptr, "all threads must observe identical &T");
        assert_eq!(val, first_val);
    }

    // Fallible initialization retries cleanly after an error and drops inner on take/drop.
    let mut fallible = OnceCell::<Vec<u8>>::new();
    assert!(fallible
        .get_or_try_init(|| -> Result<Vec<u8>, &'static str> { Err("transient") })
        .is_err());
    assert!(!fallible.is_initialized());
    assert!(fallible.set(vec![1, 2, 3]).is_ok());
    assert_eq!(fallible.set(vec![9]), Err(vec![9]));
    assert_eq!(fallible.take(), Some(vec![1, 2, 3]));
    assert!(fallible.get().is_none());
}

// =============================================================================
// 2. Lock-Free MPMC Channels (`channel.rs`)
// =============================================================================

#[test]
fn bounded_channel_vyukov_4p_4c_40k_messages_stress() {
    const PRODUCERS: usize = 4;
    const CONSUMERS: usize = 4;
    const PER_PRODUCER: usize = 10_000;
    const TOTAL: usize = PRODUCERS * PER_PRODUCER;

    let chan = Arc::new(BoundedChannel::<u64>::new(64));

    let mut prod_handles = Vec::new();
    for p in 0..PRODUCERS {
        let ch = Arc::clone(&chan);
        prod_handles.push(thread::spawn(move || {
            let base = (p * PER_PRODUCER) as u64;
            for i in 0..PER_PRODUCER as u64 {
                ch.send(base + i).expect("channel open during send");
            }
        }));
    }

    let mut cons_handles = Vec::new();
    for _ in 0..CONSUMERS {
        let ch = Arc::clone(&chan);
        cons_handles.push(thread::spawn(move || {
            let mut local = Vec::new();
            while let Ok(v) = ch.recv() {
                local.push(v);
            }
            local
        }));
    }

    for h in prod_handles {
        h.join().expect("producer panicked");
    }
    chan.close();

    let mut seen = vec![false; TOTAL];
    let mut count = 0usize;
    let mut sum = 0u128;
    for h in cons_handles {
        let local = h.join().expect("consumer panicked");
        for v in local {
            let idx = v as usize;
            assert!(idx < TOTAL, "out-of-range message {idx}");
            assert!(!seen[idx], "duplicate message detected: {idx}");
            seen[idx] = true;
            count += 1;
            sum += v as u128;
        }
    }

    assert_eq!(count, TOTAL, "all 40k messages must be delivered");
    let expected_sum = ((TOTAL as u128) * ((TOTAL - 1) as u128)) / 2;
    assert_eq!(sum, expected_sum);
    assert_eq!(chan.try_recv(), Err(TryRecvError::Disconnected));
}

#[test]
fn bounded_channel_backpressure_full_empty_timeout_and_disconnect() {
    // Non-power-of-two exact capacity = 3.
    let ch = BoundedChannel::<u32>::new(3);
    assert_eq!(ch.capacity(), 3);
    assert_eq!(ch.try_recv(), Err(TryRecvError::Empty));
    assert_eq!(
        ch.recv_timeout(Duration::from_millis(5)),
        Err(RecvTimeoutError::Timeout)
    );

    assert_eq!(ch.try_send(10), Ok(()));
    assert_eq!(ch.try_send(20), Ok(()));
    assert_eq!(ch.try_send(30), Ok(()));
    assert!(ch.is_full());
    assert_eq!(ch.try_send(40), Err(TrySendError::Full(40)));
    assert_eq!(
        ch.send_timeout(40, Duration::from_millis(5)),
        Err(SendTimeoutError::Timeout(40))
    );

    // Close with buffered items: sends fail immediately, receivers drain all 3 items first.
    ch.close();
    assert_eq!(ch.try_send(50), Err(TrySendError::Disconnected(50)));
    assert_eq!(ch.send(50), Err(SendError(50)));
    assert_eq!(ch.recv(), Ok(10));
    assert_eq!(ch.recv(), Ok(20));
    assert_eq!(ch.recv(), Ok(30));
    assert_eq!(ch.recv(), Err(RecvError));

    // Split handles auto-close when last sender drops, and Drop cleans up unreceived values.
    let drops = Arc::new(AtomicUsize::new(0));
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    {
        let (tx, rx) = bounded_channel::<DropCounter>(4);
        let tx2 = tx.clone();
        tx.try_send(DropCounter(Arc::clone(&drops))).unwrap();
        tx2.try_send(DropCounter(Arc::clone(&drops))).unwrap();
        drop(tx);
        assert!(!rx.is_closed());
        drop(tx2);
        assert!(rx.is_closed());
        // Drop `rx` without draining -> both buffered DropCounters must be dropped cleanly.
    }
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn unbounded_channel_multi_producer_ordering_timeout_and_close() {
    let (tx, rx) = unbounded_channel::<(usize, usize)>();
    assert_eq!(
        rx.recv_timeout(Duration::from_millis(5)),
        Err(RecvTimeoutError::Timeout)
    );

    let mut prod_handles = Vec::new();
    for pid in 0..4 {
        let s = tx.clone();
        prod_handles.push(thread::spawn(move || {
            for seq in 0..2_000 {
                s.send((pid, seq)).expect("receiver still alive");
            }
        }));
    }
    drop(tx);

    let mut last_seq = [None::<usize>; 4];
    let mut total = 0usize;
    while let Ok((pid, seq)) = rx.recv() {
        if let Some(prev) = last_seq[pid] {
            assert_eq!(
                seq,
                prev + 1,
                "per-producer FIFO order violated for producer {pid}"
            );
        } else {
            assert_eq!(seq, 0);
        }
        last_seq[pid] = Some(seq);
        total += 1;
    }

    for h in prod_handles {
        h.join().expect("unbounded producer panicked");
    }
    assert_eq!(total, 8_000);
    assert_eq!(last_seq, [Some(1_999); 4]);
    assert_eq!(rx.try_recv(), Err(TryRecvError::Disconnected));

    // Explicit UnboundedChannel close drains buffered items before reporting Disconnected.
    let direct = UnboundedChannel::new();
    direct.send("alpha").unwrap();
    direct.send("beta").unwrap();
    direct.close();
    assert_eq!(direct.send("gamma"), Err(SendError("gamma")));
    assert_eq!(direct.recv(), Ok("alpha"));
    assert_eq!(direct.recv(), Ok("beta"));
    assert_eq!(direct.recv(), Err(RecvError));
}

// =============================================================================
// 3. Thread-Local Storage & Scoped Per-Thread Arenas (`tls.rs`)
// =============================================================================

#[test]
fn tls_key_per_thread_isolation_and_drop_on_thread_exit() {
    struct ThreadState {
        tid: usize,
        // Intentionally `!Send` to prove TlsKey<T> supports non-Send thread-local values.
        local_rc: Rc<RefCell<Vec<usize>>>,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for ThreadState {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    let key = Arc::new(TlsKey::<ThreadState>::new());
    let key_b = Arc::new(TlsKey::<usize>::new());
    assert_ne!(key.key_id(), key_b.key_id());

    let drop_count = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for tid in 0..8 {
        let k = Arc::clone(&key);
        let kb = Arc::clone(&key_b);
        let dc = Arc::clone(&drop_count);
        handles.push(thread::spawn(move || {
            assert!(!k.is_set());
            // Nested TLS access inside `init` must never trigger RefCell borrow conflicts.
            let seen_tid = k.get_or_init(
                || {
                    kb.set(tid * 100);
                    ThreadState {
                        tid,
                        local_rc: Rc::new(RefCell::new(vec![tid])),
                        drops: Arc::clone(&dc),
                    }
                },
                |st| {
                    st.local_rc.borrow_mut().push(tid + 10);
                    st.tid
                },
            );
            assert_eq!(seen_tid, tid);
            assert_eq!(kb.get_cloned(), Some(tid * 100));
            let vec_len = k.with(|st| st.local_rc.borrow().len());
            assert_eq!(vec_len, Some(2));
        }));
    }

    for h in handles {
        h.join().expect("tls worker panicked");
    }

    assert_eq!(
        drop_count.load(Ordering::SeqCst),
        8,
        "every spawned thread's TLS value must drop cleanly on thread exit"
    );
    assert!(
        !key.is_set(),
        "main thread must remain isolated from spawned threads"
    );
}

#[test]
fn tls_scoped_per_thread_arena_registry() {
    assert_eq!(ThreadArenaRegistry::depth(), 0);
    {
        let _outer = ThreadArenaRegistry::enter_scope(1024);
        assert_eq!(ThreadArenaRegistry::depth(), 1);
        let cp = ThreadArenaRegistry::with_current(|arena| {
            let s = arena.alloc_str("noesis-arena").expect("str fits");
            assert_eq!(s, "noesis-arena");
            let cp = arena.checkpoint();
            let aligned = arena.alloc_zeroed(64, 64).expect("64B aligned alloc fits");
            assert_eq!((aligned.as_ptr() as usize) % 64, 0);
            assert!(aligned.iter().all(|&b| b == 0));
            cp
        })
        .unwrap();

        {
            let _inner = ThreadArenaRegistry::enter_scope(128);
            assert_eq!(ThreadArenaRegistry::depth(), 2);
            ThreadArenaRegistry::with_current(|inner_arena| {
                assert!(inner_arena.alloc_zeroed(256, 8).is_none());
                assert!(inner_arena.alloc_bytes(b"inner", 8).is_some());
            });
        }

        assert_eq!(ThreadArenaRegistry::depth(), 1);
        ThreadArenaRegistry::with_current(|arena| {
            arena.rewind(cp);
            assert_eq!(arena.used(), "noesis-arena".len());
        });
    }
    assert_eq!(ThreadArenaRegistry::depth(), 0);
}

// =============================================================================
// 4. Child Process Execution (`process.rs`)
// =============================================================================

#[test]
fn process_command_echo_and_stdout_stderr_capture() {
    let mut echo = ProcessCommand::new("/bin/echo");
    echo.arg("hello").arg("noesis-os");
    let out = echo.output().expect("/bin/echo must succeed");
    assert!(out.status.success());
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(out.stdout_str().unwrap().trim(), "hello noesis-os");
    assert!(out.stderr.is_empty());

    let mut both = ProcessCommand::new("/bin/sh");
    both.args(["-c", "printf 'out-stream'; printf 'err-stream' >&2"]);
    let out2 = both.output().expect("/bin/sh must succeed");
    assert!(out2.status.success());
    assert_eq!(out2.stdout_str().unwrap(), "out-stream");
    assert_eq!(out2.stderr_str().unwrap(), "err-stream");
}

#[test]
fn process_command_cat_stdin_pipe_including_large_payload() {
    let cat = ProcessCommand::new("/bin/cat");
    let small = cat
        .output_with_stdin(b"pipe-roundtrip-ok\n")
        .expect("/bin/cat small stdin");
    assert!(small.status.success());
    assert_eq!(small.stdout, b"pipe-roundtrip-ok\n");

    // 256 KiB exceeds default 64 KiB Linux pipe capacity -> validates deadlock-free streaming.
    let large_payload: Vec<u8> = (0..(256 * 1024)).map(|i| (i % 251) as u8).collect();
    let large = cat
        .output_with_stdin(&large_payload)
        .expect("/bin/cat 256 KiB stdin");
    assert!(large.status.success());
    assert_eq!(large.stdout.len(), large_payload.len());
    assert_eq!(large.stdout, large_payload);
}

#[test]
fn process_command_exit_code_42_and_signal_termination() {
    let mut cmd = ProcessCommand::new("/bin/sh");
    cmd.args(["-c", "exit 42"]);
    let status = cmd.status().expect("/bin/sh exit 42");
    assert!(!status.success());
    assert_eq!(status.code(), Some(42));
    assert_eq!(status.signal(), None);

    // Spawn a long sleeper and kill it to verify signal capture on Unix.
    let mut sleeper = ProcessCommand::new("/bin/sh");
    sleeper
        .args(["-c", "sleep 30"])
        .stdin(StdioMode::Null)
        .stdout(StdioMode::Null)
        .stderr(StdioMode::Null);
    let mut child = sleeper.spawn().expect("spawn sleeper");
    assert!(child.id() > 0);
    child.kill().expect("kill sleeper");
    let killed = child.wait().expect("wait killed child");
    assert!(!killed.success());
    #[cfg(unix)]
    assert_eq!(killed.signal(), Some(9));
}

#[test]
fn process_command_env_propagation_cwd_and_nonexistent_binary() {
    let mut env_cmd = ProcessCommand::new("/bin/sh");
    env_cmd
        .args([
            "-c",
            "printf '%s|%s|%s' \"$NOESIS_TEST_VAR\" \"$NOESIS_REMOVED\" \"$(pwd -P)\"",
        ])
        .env("NOESIS_TEST_VAR", "m6-pr7-ok")
        .env("NOESIS_REMOVED", "should-not-appear")
        .env_remove("NOESIS_REMOVED")
        .current_dir("/tmp");
    let out = env_cmd.output().expect("env/cwd test command");
    assert!(out.status.success());
    let text = out.stdout_str().unwrap();
    assert!(
        text.starts_with("m6-pr7-ok||"),
        "expected env propagation & removal, got {text:?}"
    );
    assert!(text.ends_with("/tmp"), "expected cwd /tmp, got {text:?}");

    let missing = ProcessCommand::new("/nonexistent/noesis_missing_binary_xyz").output();
    let err = missing.expect_err("nonexistent binary must return error");
    assert_eq!(err.kind(), ErrorKind::NotFound);
}

// =============================================================================
// 5. Environment & Cross-Platform Path Normalization (`env_path.rs`)
// =============================================================================

#[test]
fn env_view_snapshot_args_and_variable_expansion() {
    let os_env = EnvView::from_os();
    assert!(
        !os_env.args().is_empty(),
        "test process must expose argv[0]"
    );
    assert!(os_env.program_name().is_some());
    assert!(EnvView::current_dir().is_ok());
    assert!(!EnvView::temp_dir().is_empty());

    let mut map = BTreeMap::new();
    map.insert("HOME".to_string(), "/home/noesis".to_string());
    map.insert("STAGE".to_string(), "prod".to_string());
    let view = EnvView::from_map(map, vec!["noesis".to_string(), "build".to_string()]);
    assert_eq!(view.home_dir().as_deref(), Some("/home/noesis"));
    assert_eq!(view.program_name(), Some("noesis"));
    assert_eq!(
        view.expand_vars("$HOME/out/${STAGE}/$$cost"),
        "/home/noesis/out/prod/$cost"
    );

    let updated = view.with_var("STAGE", "dev").without_var("HOME");
    assert_eq!(updated.get("STAGE"), Some("dev"));
    assert!(!updated.contains("HOME"));
}

#[test]
fn noesis_path_posix_normalization_join_parent_and_extensions() {
    assert_eq!(NoesisPath::posix("/a/b/../../c").normalize().as_str(), "/c");
    assert_eq!(NoesisPath::posix("/a/b/../..").normalize().as_str(), "/");
    assert_eq!(NoesisPath::posix("/../../x").normalize().as_str(), "/x");
    assert_eq!(
        NoesisPath::posix("///a//./b///../c/.").normalize().as_str(),
        "/a/c"
    );
    assert_eq!(NoesisPath::posix("a/b/../../..").normalize().as_str(), "..");
    assert_eq!(NoesisPath::posix("./a/./b/..").normalize().as_str(), "a");
    assert_eq!(NoesisPath::posix("a/..").normalize().as_str(), ".");
    assert_eq!(NoesisPath::posix("").normalize().as_str(), ".");

    let base = NoesisPath::posix("/usr/local");
    assert!(base.is_absolute());
    assert_eq!(base.join("bin/noesis").as_str(), "/usr/local/bin/noesis");
    assert_eq!(base.join("/etc/hosts").as_str(), "/etc/hosts");

    let file = NoesisPath::posix("/opt/noesis/archive.tar.gz");
    assert_eq!(file.file_name(), Some("archive.tar.gz"));
    assert_eq!(file.extension(), Some("gz"));
    assert_eq!(file.file_stem(), Some("archive.tar"));
    assert_eq!(
        file.with_extension("zst").as_str(),
        "/opt/noesis/archive.tar.zst"
    );
    assert_eq!(
        file.parent().as_ref().map(NoesisPath::as_str),
        Some("/opt/noesis")
    );
    assert_eq!(NoesisPath::posix("/").parent(), None);

    // Dotfile edge cases matching Rust std::path::Path.
    let dotfile = NoesisPath::posix("/home/user/.bashrc");
    assert_eq!(dotfile.file_name(), Some(".bashrc"));
    assert_eq!(dotfile.extension(), None);
    assert_eq!(dotfile.file_stem(), Some(".bashrc"));

    let dotconfig = NoesisPath::posix("/home/user/.config.toml");
    assert_eq!(dotconfig.extension(), Some("toml"));
    assert_eq!(dotconfig.file_stem(), Some(".config"));

    // Relative path computation.
    let target = NoesisPath::posix("/a/b/c/d.noe");
    let from = NoesisPath::posix("/a/b/x/y");
    assert_eq!(
        target.relative_to(&from).as_ref().map(NoesisPath::as_str),
        Some("../../c/d.noe")
    );
    assert_eq!(
        from.relative_to(&from).as_ref().map(NoesisPath::as_str),
        Some(".")
    );
}

#[test]
fn noesis_path_windows_drive_unc_verbatim_and_flavor_conversion() {
    // Drive letter normalization & clamping at root.
    let p1 = NoesisPath::windows(r"C:\foo\..\bar\.");
    assert!(p1.is_absolute());
    assert_eq!(
        p1.prefix(),
        PathPrefix::Drive {
            letter: 'C',
            rooted: true
        }
    );
    assert_eq!(p1.normalize().as_str(), r"C:\bar");
    assert_eq!(
        NoesisPath::windows("c:/foo/bar/../baz/.")
            .normalize()
            .as_str(),
        r"C:\foo\baz"
    );
    assert_eq!(
        NoesisPath::windows(r"C:\..\..\bar").normalize().as_str(),
        r"C:\bar"
    );
    assert_eq!(
        NoesisPath::windows(r"C:\foo\..").normalize().as_str(),
        r"C:\"
    );
    assert_eq!(NoesisPath::windows(r"C:\").parent(), None);

    // Drive-relative (`C:foo`) & root-relative (`\foo`) are NOT fully absolute on Windows.
    let drv_rel = NoesisPath::windows(r"C:foo\..\bar");
    assert!(!drv_rel.is_absolute());
    assert!(!drv_rel.has_root());
    assert_eq!(drv_rel.normalize().as_str(), r"C:bar");
    assert_eq!(
        NoesisPath::windows("C:file.rs").file_name(),
        Some("file.rs")
    );

    let root_rel = NoesisPath::windows(r"\foo\bar");
    assert!(root_rel.has_root());
    assert!(!root_rel.is_absolute());
    assert_eq!(
        NoesisPath::windows(r"C:\base").join(r"\override").as_str(),
        r"C:\override"
    );
    assert_eq!(
        NoesisPath::windows(r"C:\base").join(r"D:\other").as_str(),
        r"D:\other"
    );

    // UNC network share normalization (`\\server\share`).
    let unc = NoesisPath::windows(r"\\server\share\a\..\b");
    assert!(unc.is_absolute());
    assert_eq!(
        unc.prefix(),
        PathPrefix::Unc {
            server: "server".to_string(),
            share: "share".to_string(),
        }
    );
    assert_eq!(unc.normalize().as_str(), r"\\server\share\b");
    assert_eq!(
        NoesisPath::windows(r"\\server\share\..\..\b")
            .normalize()
            .as_str(),
        r"\\server\share\b"
    );
    assert_eq!(
        NoesisPath::windows("//server/share/x/../y")
            .normalize()
            .as_str(),
        r"\\server\share\y"
    );
    assert_eq!(NoesisPath::windows(r"\\server\share").parent(), None);

    // Verbatim drive & verbatim UNC paths.
    assert_eq!(
        NoesisPath::windows(r"\\?\C:\dir\sub\..\file.txt")
            .normalize()
            .as_str(),
        r"\\?\C:\dir\file.txt"
    );
    assert_eq!(
        NoesisPath::windows(r"\\?\UNC\srv\shr\a\..\b")
            .normalize()
            .as_str(),
        r"\\?\UNC\srv\shr\b"
    );

    // Windows relative_to (case-insensitive drive/component matching; different drives => None).
    let win_a = NoesisPath::windows(r"c:\Work\Noesis\src\lib.rs");
    let win_b = NoesisPath::windows(r"C:\work\noesis\tests");
    assert_eq!(
        win_a.relative_to(&win_b).as_ref().map(NoesisPath::as_str),
        Some(r"..\src\lib.rs")
    );
    assert!(win_a
        .relative_to(&NoesisPath::windows(r"D:\work\noesis\tests"))
        .is_none());

    // Components & separator flavor conversion.
    let comps = NoesisPath::windows(r"C:\a\b").components();
    assert_eq!(
        comps,
        vec![
            PathComponent::Prefix(PathPrefix::Drive {
                letter: 'C',
                rooted: true,
            }),
            PathComponent::RootDir,
            PathComponent::Normal("a".to_string()),
            PathComponent::Normal("b".to_string()),
        ]
    );
    assert_eq!(
        NoesisPath::windows(r"src\sync_os\mod.rs")
            .to_flavor(PathFlavor::Posix)
            .as_str(),
        "src/sync_os/mod.rs"
    );
    assert_eq!(
        NoesisPath::posix("src/sync_os/mod.rs")
            .to_flavor(PathFlavor::Windows)
            .as_str(),
        r"src\sync_os\mod.rs"
    );
}

// =============================================================================
// 6. POSIX Signals & High-Resolution Timers (`signal_timer.rs`)
// =============================================================================

#[test]
fn signal_flag_catches_real_sigusr1_and_restores_handler_raii() {
    assert_eq!(active_signal_guard_count(SignalKind::SigUsr1), 0);

    {
        let flag = SignalFlag::register(SignalKind::SigUsr1)
            .expect("SIGUSR1 registration must succeed on POSIX");
        assert_eq!(flag.kind(), SignalKind::SigUsr1);
        assert_eq!(active_signal_guard_count(SignalKind::SigUsr1), 1);
        assert!(!flag.is_triggered());
        assert_eq!(flag.count(), 0);

        // Nested guard increments refcount without clobbering the saved original handler.
        {
            let nested = SignalGuard::install(SignalKind::SigUsr1).expect("nested guard");
            assert_eq!(nested.kind(), SignalKind::SigUsr1);
            assert_eq!(active_signal_guard_count(SignalKind::SigUsr1), 2);

            raise_signal(SignalKind::SigUsr1).expect("raise(SIGUSR1) #1");
            assert!(flag.is_triggered());
            assert_eq!(flag.count(), 1);
            assert!(flag.take());
            assert!(!flag.is_triggered());
        }
        assert_eq!(active_signal_guard_count(SignalKind::SigUsr1), 1);

        // Handler remains installed until outer SignalFlag drops.
        raise_signal(SignalKind::SigUsr1).expect("raise(SIGUSR1) #2");
        assert!(flag.is_triggered());
        assert_eq!(flag.count(), 2);
        flag.reset();
        assert!(!flag.is_triggered());
        assert_eq!(flag.count(), 0);
    }

    assert_eq!(
        active_signal_guard_count(SignalKind::SigUsr1),
        0,
        "RAII Drop must restore the original OS signal handler"
    );
}

#[test]
fn monotonic_timer_and_wall_clock_rfc3339() {
    let mut timer = MonotonicTimer::start();
    let t0 = MonotonicInstant::now();
    thread::sleep(Duration::from_millis(5));
    let t1 = MonotonicInstant::now();
    assert!(t1 > t0);
    assert!(t1.duration_since(t0) >= Duration::from_millis(3));
    assert!(timer.elapsed_nanos() >= 3_000_000);

    let lap = timer.lap();
    assert!(lap >= Duration::from_millis(3));
    timer.reset();
    assert!(timer.elapsed() < Duration::from_secs(1));

    let wall = WallClock::now();
    // Sanity check: year >= 2024 (Unix secs > 1_704_067_200).
    assert!(wall.as_secs() > 1_704_067_200);
    assert!(wall.subsec_nanos() < 1_000_000_000);

    // Exact proleptic Gregorian RFC 3339 formatting checks (epoch, leap day, 2026).
    assert_eq!(
        WallTimestamp::from_unix_secs_nanos(0, 0).format_rfc3339(),
        "1970-01-01T00:00:00.000000000Z"
    );
    assert_eq!(
        WallTimestamp::from_unix_secs_nanos(1_709_210_096, 789_000_000).format_rfc3339(),
        "2024-02-29T12:34:56.789000000Z"
    );
    assert_eq!(
        WallTimestamp::from_unix_secs_nanos(1_798_639_200, 123).format_rfc3339(),
        "2026-12-30T14:00:00.000000123Z"
    );
}

#[test]
fn timer_wheel_deterministic_deadline_ordering_wraparound_and_cancel() {
    // 1 ms tick, 16 slots -> full wheel revolution = 16 ms.
    let base = 1_000_000_000u64;
    let ms = 1_000_000u64;
    let mut wheel = TimerWheel::<&'static str>::new(base, ms, 16);

    // Schedule out-of-order across sub-tick, same-tick, and multi-round wraparound deadlines.
    let _t_far = wheel.schedule_at(base + 50 * ms, "far-50ms");
    let _t_sub2 = wheel.schedule_at(base + 1_600_000, "subtick-1.6ms");
    let _t_sub1 = wheel.schedule_at(base + 1_200_000, "subtick-1.2ms");
    let t_cancel = wheel.schedule_at(base + 5 * ms, "cancelled-5ms");
    let _t_wrap = wheel.schedule_at(base + 20 * ms, "wrap-20ms");
    let _t_zero = wheel.schedule_after(Duration::from_micros(500), "early-0.5ms");

    assert_eq!(wheel.len(), 6);
    assert!(wheel.cancel(t_cancel));
    assert!(!wheel.cancel(t_cancel));
    assert_eq!(wheel.len(), 5);
    assert_eq!(wheel.next_deadline_ns(), Some(base + 500_000));

    // Sub-tick advance to +1.3ms: fires 0.5ms and 1.2ms, NOT 1.6ms!
    let f1 = wheel.advance_to(base + 1_300_000);
    let names1: Vec<&str> = f1.iter().map(|t| t.payload).collect();
    assert_eq!(names1, vec!["early-0.5ms", "subtick-1.2ms"]);

    // Advance within same tick bucket to +1.8ms: fires 1.6ms.
    let f2 = wheel.advance_to(base + 1_800_000);
    assert_eq!(f2.len(), 1);
    assert_eq!(f2[0].payload, "subtick-1.6ms");

    // Advance to +25ms (crosses 16-slot wraparound): fires wrap-20ms, skips cancelled-5ms.
    let f3 = wheel.advance_to(base + 25 * ms);
    assert_eq!(f3.len(), 1);
    assert_eq!(f3[0].payload, "wrap-20ms");

    // Giant jump (> 10 wheel revolutions) fires far-50ms cleanly.
    let f4 = wheel.advance_by(Duration::from_secs(1));
    assert_eq!(f4.len(), 1);
    assert_eq!(f4[0].payload, "far-50ms");
    assert!(wheel.is_empty());

    // Live monotonic clock integration check.
    let now = MonotonicInstant::now().as_nanos();
    let mut live_wheel = TimerWheel::with_ms_resolution(now);
    live_wheel.schedule_after(Duration::from_millis(4), 101u32);
    thread::sleep(Duration::from_millis(8));
    let fired = live_wheel.advance_to(MonotonicInstant::now().as_nanos());
    assert_eq!(fired.len(), 1);
    assert_eq!(fired[0].payload, 101u32);
}

// =============================================================================
// 7. Windows IOCP & MSVC x64 / ARM64 ABI (`windows_iocp.rs`)
// =============================================================================

#[test]
fn windows_iocp_overlapped_and_completion_packet_abi_layouts() {
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(size_of::<Overlapped>(), 32);
        assert_eq!(align_of::<Overlapped>(), 8);
        assert_eq!(offset_of!(Overlapped, internal), 0);
        assert_eq!(offset_of!(Overlapped, internal_high), 8);
        assert_eq!(offset_of!(Overlapped, offset), 16);
        assert_eq!(offset_of!(Overlapped, offset_high), 20);
        assert_eq!(offset_of!(Overlapped, h_event), 24);

        assert_eq!(size_of::<OverlappedEntry>(), 32);
        assert_eq!(align_of::<OverlappedEntry>(), 8);
        assert_eq!(offset_of!(OverlappedEntry, completion_key), 0);
        assert_eq!(offset_of!(OverlappedEntry, overlapped), 8);
        assert_eq!(offset_of!(OverlappedEntry, internal), 16);
        assert_eq!(offset_of!(OverlappedEntry, bytes_transferred), 24);
    }

    // CONTAINING_RECORD invariant: `overlapped` must be at byte offset 0.
    assert_eq!(offset_of!(IocpOverlappedSlot, overlapped), 0);

    // 64-bit file offset > 4 GiB round-trip.
    let mut ov = Overlapped::with_file_offset(0x0000_0005_DEAD_BEEF);
    assert_eq!(ov.offset, 0xDEAD_BEEF);
    assert_eq!(ov.offset_high, 0x0000_0005);
    assert_eq!(ov.file_offset(), 0x0000_0005_DEAD_BEEF);
    ov.set_file_offset(0x1234_5678_9ABC_DEF0);
    assert_eq!(ov.file_offset(), 0x1234_5678_9ABC_DEF0);

    // Win32 status translation parity.
    assert_eq!(win32_error_to_posix_errno(win32_errors::ERROR_SUCCESS), 0);
    assert_eq!(
        win32_error_to_posix_errno(win32_errors::ERROR_HANDLE_EOF),
        0
    );
    assert_eq!(
        win32_error_to_posix_errno(win32_errors::ERROR_OPERATION_ABORTED),
        125
    );
    assert_eq!(win32_error_to_posix_errno(win32_errors::WSAEWOULDBLOCK), 11);

    let ok_pkt = CompletionPacket::ok(7, 42, 512);
    assert_eq!(ok_pkt.to_cqe_res(), 512);
    let err_pkt = CompletionPacket::err(7, 42, win32_errors::ERROR_BROKEN_PIPE);
    assert_eq!(err_pkt.to_cqe_res(), -32);
}

#[test]
fn windows_iocp_queue_zero_copy_owned_buf_lifecycle_and_cancel() {
    let mut queue = IocpQueue::new(4);
    assert_eq!(queue.capacity(), 4);

    // 1. Nop completes immediately into ready queue.
    let nop_ticket = queue.submit_sqe(Sqe::nop(1)).expect("submit nop");
    assert!(nop_ticket.immediately_ready);
    assert_eq!(queue.ready_count(), 1);

    // 2. Zero-copy Read: move OwnedBuf in, simulate kernel DMA write, verify identical ptr/token.
    let read_buf = OwnedBuf::new(256);
    let read_addr = read_buf.raw_addr();
    let read_token_id = read_buf.token_id();
    let read_ticket = queue
        .submit_read(100, 0x1000, read_buf, Some(4096))
        .expect("submit read");
    assert!(!read_ticket.immediately_ready);
    assert_eq!(
        queue
            .pending_overlapped(read_ticket.token)
            .unwrap()
            .file_offset(),
        4096
    );

    // Simulate OS DMA writing payload into the pinned OwnedBuf.
    let payload = b"windows-iocp-zero-copy-payload";
    {
        let inflight = queue
            .in_flight_buf_mut(read_ticket.token)
            .expect("read buffer in flight");
        inflight.as_full_mut_slice()[..payload.len()].copy_from_slice(payload);
    }

    // Protocol guard: bogus transfer length > capacity returns error WITHOUT losing the buffer!
    let bogus = CompletionPacket::ok(0x1000, read_ticket.token, 999);
    assert_eq!(
        queue.complete_packet(bogus).unwrap_err(),
        IocpError::InvalidTransferLength {
            transferred: 999,
            capacity: 256,
        }
    );
    assert_eq!(queue.pending_count(), 1);

    // Valid completion returns exact zero-copy OwnedBuf with len updated.
    let good_pkt = CompletionPacket::ok(0x1000, read_ticket.token, payload.len() as u32);
    let mut read_cqe = queue.complete_packet(good_pkt).expect("complete read");
    assert_eq!(read_cqe.user_data, 100);
    assert_eq!(read_cqe.res, payload.len() as i32);
    let returned_buf = read_cqe.take_buf().expect("OwnedBuf returned on CQE");
    assert_eq!(returned_buf.raw_addr(), read_addr);
    assert_eq!(returned_buf.token_id(), read_token_id);
    assert_eq!(returned_buf.as_slice(), payload);

    // 3. Zero-copy Write + cancellation returning OwnedBuf cleanly without leak.
    let write_buf = OwnedBuf::from_bytes(b"cancel-me");
    let write_addr = write_buf.raw_addr();
    let write_ticket = queue
        .submit_write(200, 0x2000, write_buf, None)
        .expect("submit write");
    let mut cancel_cqe = queue
        .cancel_token(write_ticket.token)
        .expect("cancel returns CQE");
    assert_eq!(cancel_cqe.user_data, 200);
    assert_eq!(cancel_cqe.res, -125); // -ECANCELED
    let reclaimed = cancel_cqe.take_buf().expect("cancelled buffer reclaimed");
    assert_eq!(reclaimed.raw_addr(), write_addr);
    assert_eq!(reclaimed.as_slice(), b"cancel-me");

    // 4. QueueFull backpressure enforcement.
    let mut small_q = IocpQueue::new(2);
    let t1 = small_q
        .submit_write(1, 1, OwnedBuf::from_bytes(b"a"), None)
        .unwrap();
    let t2 = small_q
        .submit_write(2, 1, OwnedBuf::from_bytes(b"b"), None)
        .unwrap();
    let overflow = small_q.submit_write(3, 1, OwnedBuf::from_bytes(b"c"), None);
    assert_eq!(overflow.unwrap_err(), IocpError::QueueFull { capacity: 2 });
    assert_eq!(
        small_q
            .complete_batch(&[
                CompletionPacket::ok(1, t1.token, 1),
                CompletionPacket::ok(1, t2.token, 1),
            ])
            .unwrap(),
        2
    );
    let mut drained = Vec::new();
    assert_eq!(small_q.drain_ready(&mut drained), 2);
    assert_eq!(small_q.in_flight(), 0);
}

#[test]
fn msvc_x64_abi_calling_convention_shadow_space_and_struct_returns() {
    assert_eq!(MsvcArch::X64.llvm_triple(), "x86_64-pc-windows-msvc");
    assert_eq!(MsvcX64Abi::SHADOW_SPACE_BYTES, 32);
    assert_eq!(MsvcX64Abi::STACK_ALIGNMENT, 16);
    assert_eq!(MsvcX64Abi::INT_ARG_REGS, ["RCX", "RDX", "R8", "R9"]);
    assert_eq!(MsvcX64Abi::FP_ARG_REGS, ["XMM0", "XMM1", "XMM2", "XMM3"]);
    assert_eq!(MsvcX64Abi::NON_VOLATILE_XMMS.len(), 10);
    assert_eq!(MsvcX64Abi::NON_VOLATILE_XMMS[0], "XMM6");
    assert_eq!(MsvcX64Abi::NON_VOLATILE_XMMS[9], "XMM15");
    assert!(MsvcX64Abi::NON_VOLATILE_GPRS.contains(&"RDI"));
    assert!(MsvcX64Abi::NON_VOLATILE_GPRS.contains(&"RSI"));

    // Exhaustive Microsoft x64 power-of-two struct return rule across sizes 0..=24.
    for size in 0u32..=24 {
        let cls = MsvcX64Abi::classify_struct_return(size, 8.min(size.max(1)));
        match size {
            0 => assert_eq!(cls, MsvcAbiClass::Void),
            1 | 2 | 4 | 8 => assert_eq!(
                cls,
                MsvcAbiClass::DirectGpr {
                    reg: "RAX",
                    bits: size * 8,
                },
                "power-of-two {size}B struct must return in RAX on Win64"
            ),
            _ => assert!(
                matches!(
                    cls,
                    MsvcAbiClass::HiddenSret {
                        ptr_reg: "RCX",
                        shifts_params: true,
                        size: s,
                        ..
                    } if s == size
                ),
                "non-pow2 or >8B ({size}B) struct must use hidden RCX sret on Win64, got {cls:?}"
            ),
        }
    }

    // Positional register pairing: (i32, f64, i64, f32, i32) -> (RCX, XMM1, R8, XMM3, [RSP+32]).
    let plan = MsvcX64Abi::plan_call(
        &[
            AbiArgDesc::Scalar(ScalarType::I32),
            AbiArgDesc::Scalar(ScalarType::F64),
            AbiArgDesc::Scalar(ScalarType::I64),
            AbiArgDesc::Scalar(ScalarType::F32),
            AbiArgDesc::Scalar(ScalarType::I32),
        ],
        Some(AbiArgDesc::Scalar(ScalarType::F64)),
    );
    assert_eq!(plan.shadow_space_bytes, 32);
    assert_eq!(plan.total_caller_frame_bytes % 16, 0);
    assert_eq!(plan.total_caller_frame_bytes, 48); // 32B shadow + 8B arg5 rounded to 16B
    assert_eq!(
        plan.ret,
        MsvcAbiClass::DirectFpr {
            reg: "XMM0",
            bits: 64
        }
    );
    assert_eq!(
        plan.params,
        vec![
            MsvcAbiClass::DirectGpr {
                reg: "RCX",
                bits: 32
            },
            MsvcAbiClass::DirectFpr {
                reg: "XMM1",
                bits: 64
            },
            MsvcAbiClass::DirectGpr {
                reg: "R8",
                bits: 64
            },
            MsvcAbiClass::DirectFpr {
                reg: "XMM3",
                bits: 32
            },
            MsvcAbiClass::StackSlot {
                offset: 32,
                size: 4,
                align: 4
            },
        ]
    );

    // Returning a 12-byte struct allocates hidden `sret` in RCX and shifts params by +1!
    let sret_plan = MsvcX64Abi::plan_call(
        &[
            AbiArgDesc::Scalar(ScalarType::I64),
            AbiArgDesc::Scalar(ScalarType::F64),
            AbiArgDesc::Struct { size: 6, align: 2 },
            AbiArgDesc::Pointer,
        ],
        Some(AbiArgDesc::Struct { size: 12, align: 4 }),
    );
    assert_eq!(
        sret_plan.ret,
        MsvcAbiClass::HiddenSret {
            ptr_reg: "RCX",
            shifts_params: true,
            size: 12,
            align: 4,
        }
    );
    assert_eq!(
        sret_plan.params,
        vec![
            MsvcAbiClass::DirectGpr {
                reg: "RDX",
                bits: 64
            },
            MsvcAbiClass::DirectFpr {
                reg: "XMM2",
                bits: 64
            },
            MsvcAbiClass::IndirectByRef {
                ptr_reg: Some("R9"),
                stack_offset: None,
                size: 6,
                align: 2,
            },
            MsvcAbiClass::StackSlot {
                offset: 32,
                size: 8,
                align: 8
            },
        ]
    );
}

#[test]
fn msvc_aarch64_abi_calling_convention_hfa_x8_sret_and_x18_teb() {
    assert_eq!(MsvcArch::Aarch64.llvm_triple(), "aarch64-pc-windows-msvc");
    assert_eq!(MsvcAarch64Abi::SHADOW_SPACE_BYTES, 0);
    assert_eq!(MsvcAarch64Abi::TEB_RESERVED_REG, "X18");
    assert_eq!(MsvcAarch64Abi::SRET_REG, "X8");

    // 3B/5B/6B/7B POD structs return directly in X0 on ARM64; 9..=16B in (X0, X1); >16B in X8.
    assert_eq!(
        MsvcAarch64Abi::classify_struct_return(3, 1),
        MsvcAbiClass::DirectGpr {
            reg: "X0",
            bits: 24
        }
    );
    assert_eq!(
        MsvcAarch64Abi::classify_struct_return(12, 4),
        MsvcAbiClass::DirectGprPair {
            lo_reg: "X0",
            hi_reg: "X1",
            size: 12
        }
    );
    assert_eq!(
        MsvcAarch64Abi::classify_struct_return(24, 8),
        MsvcAbiClass::HiddenSret {
            ptr_reg: "X8",
            shifts_params: false,
            size: 24,
            align: 8,
        }
    );

    // Independent GP/FP register pools + HFA + i128 even-GPR alignment + unshifted X0 under X8 sret.
    let plan = MsvcAarch64Abi::plan_call(
        &[
            AbiArgDesc::Scalar(ScalarType::I64),
            AbiArgDesc::HfaStruct {
                elem: ScalarType::F32,
                count: 4,
            },
            AbiArgDesc::Scalar(ScalarType::U128),
            AbiArgDesc::Scalar(ScalarType::F64),
        ],
        Some(AbiArgDesc::Struct { size: 24, align: 8 }),
    );
    assert_eq!(plan.shadow_space_bytes, 0);
    assert_eq!(plan.reserved_platform_regs, &["X18"]);
    assert_eq!(
        plan.ret,
        MsvcAbiClass::HiddenSret {
            ptr_reg: "X8",
            shifts_params: false,
            size: 24,
            align: 8,
        }
    );
    assert_eq!(
        plan.params,
        vec![
            MsvcAbiClass::DirectGpr {
                reg: "X0",
                bits: 64
            },
            MsvcAbiClass::Hfa {
                first_reg: "V0",
                count: 4,
                elem_bits: 32,
            },
            // X1 skipped to align 16B scalar onto even pair (X2, X3).
            MsvcAbiClass::DirectGprPair {
                lo_reg: "X2",
                hi_reg: "X3",
                size: 16,
            },
            MsvcAbiClass::DirectFpr {
                reg: "V4",
                bits: 64
            },
        ]
    );
}

#[test]
fn msvc_abi_noesis_res_and_own_classification_parity() {
    // 1. res<u8, u8>: { i8, i8, i8 }, size=3, align=1 -> Win64 HiddenSret(RCX), ARM64 DirectGpr(X0, 24).
    let r_u8_x64 = MsvcX64Abi::classify_res(ScalarType::U8, ScalarType::U8);
    let r_u8_arm = MsvcAarch64Abi::classify_res(ScalarType::U8, ScalarType::U8);
    assert_eq!(r_u8_x64.size, 3);
    assert_eq!(r_u8_x64.llvm_mem_ty, "{ i8, i8, i8 }");
    assert!(matches!(
        r_u8_x64.ret_class,
        MsvcAbiClass::HiddenSret {
            ptr_reg: "RCX",
            shifts_params: true,
            size: 3,
            ..
        }
    ));
    assert_eq!(
        r_u8_arm.ret_class,
        MsvcAbiClass::DirectGpr {
            reg: "X0",
            bits: 24
        }
    );

    // 2. res<u8, u16>: { i8, i8, i16 }, size=4 -> Win64 DirectGpr(RAX, 32), ARM64 DirectGpr(X0, 32).
    let r_u8_u16 = MsvcX64Abi::classify_res(ScalarType::U8, ScalarType::U16);
    assert_eq!(r_u8_u16.size, 4);
    assert_eq!(r_u8_u16.ok_offset, 1);
    assert_eq!(r_u8_u16.err_offset, 2);
    assert_eq!(
        r_u8_u16.ret_class,
        MsvcAbiClass::DirectGpr {
            reg: "RAX",
            bits: 32
        }
    );

    // 3. res<u16, u16>: { i8, i16, i16 }, size=6 -> Win64 HiddenSret(RCX), ARM64 DirectGpr(X0, 48).
    let r_u16_x64 = MsvcX64Abi::classify_res(ScalarType::U16, ScalarType::U16);
    let r_u16_arm = MsvcAarch64Abi::classify_res(ScalarType::U16, ScalarType::U16);
    assert_eq!(r_u16_x64.size, 6);
    assert!(matches!(
        r_u16_x64.ret_class,
        MsvcAbiClass::HiddenSret {
            ptr_reg: "RCX",
            size: 6,
            ..
        }
    ));
    assert_eq!(
        r_u16_arm.ret_class,
        MsvcAbiClass::DirectGpr {
            reg: "X0",
            bits: 48
        }
    );

    // 4. res<u16, u32>: { i8, i16, i32 }, size=8 -> Win64 DirectGpr(RAX, 64).
    let r_u16_u32 = MsvcX64Abi::classify_res(ScalarType::U16, ScalarType::U32);
    assert_eq!(r_u16_u32.size, 8);
    assert_eq!(
        r_u16_u32.ret_class,
        MsvcAbiClass::DirectGpr {
            reg: "RAX",
            bits: 64
        }
    );

    // 5. res<i32, i32>: { i8, i32, i32 }, size=12 -> Win64 HiddenSret(RCX), ARM64 DirectGprPair(X0, X1).
    let r_i32_x64 = MsvcX64Abi::classify_res(ScalarType::I32, ScalarType::I32);
    let r_i32_arm = MsvcAarch64Abi::classify_res(ScalarType::I32, ScalarType::I32);
    assert_eq!(r_i32_x64.size, 12);
    assert!(matches!(
        r_i32_x64.ret_class,
        MsvcAbiClass::HiddenSret {
            ptr_reg: "RCX",
            size: 12,
            ..
        }
    ));
    assert_eq!(
        r_i32_arm.ret_class,
        MsvcAbiClass::DirectGprPair {
            lo_reg: "X0",
            hi_reg: "X1",
            size: 12,
        }
    );

    // 6. res<i64, i64>: { i8, i64, i64 }, size=24 -> both use HiddenSret (RCX vs X8).
    let r_i64_x64 = MsvcX64Abi::classify_res(ScalarType::I64, ScalarType::I64);
    let r_i64_arm = MsvcAarch64Abi::classify_res(ScalarType::I64, ScalarType::I64);
    assert_eq!(r_i64_x64.size, 24);
    assert!(matches!(
        r_i64_x64.ret_class,
        MsvcAbiClass::HiddenSret {
            ptr_reg: "RCX",
            shifts_params: true,
            size: 24,
            ..
        }
    ));
    assert!(matches!(
        r_i64_arm.ret_class,
        MsvcAbiClass::HiddenSret {
            ptr_reg: "X8",
            shifts_params: false,
            size: 24,
            ..
        }
    ));

    // 7. own<T> ({ ptr, usize }, 16B): Win64 HiddenSret(RCX) / IndirectByRef, ARM64 (X0, X1).
    assert_eq!(
        MsvcX64Abi::classify_own_return(),
        MsvcAbiClass::HiddenSret {
            ptr_reg: "RCX",
            shifts_params: true,
            size: 16,
            align: 8,
        }
    );
    assert_eq!(
        MsvcX64Abi::classify_own_param(0),
        MsvcAbiClass::IndirectByRef {
            ptr_reg: Some("RCX"),
            stack_offset: None,
            size: 16,
            align: 8,
        }
    );
    assert_eq!(
        MsvcAarch64Abi::classify_own_return(),
        MsvcAbiClass::DirectGprPair {
            lo_reg: "X0",
            hi_reg: "X1",
            size: 16,
        }
    );
}
