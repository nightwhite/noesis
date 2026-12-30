//! Integration tests for Noesis M6/PR-2:
//! OS Platform Layer (`os`), Zero-Copy `OwnedBuf` + `!N2` Async Ownership Verifier (`owned_buf`),
//! Unified Completion Ring (`io_uring` / `epoll` fallback / `kqueue`), and Bounded Zero-`Pin`
//! `ArenaExecutor` Coroutine Scheduler (`coroutine`).

use std::cell::RefCell;
use std::collections::HashSet;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::rc::Rc;
use std::thread;
use std::time::Duration;

use noesis::io_pal::kqueue::{
    kqueue_flags, translate_kevent_to_cqe_result, translate_op_to_kevent, KeventPlan, KqueueEvent,
    KqueueFilter,
};
use noesis::io_pal::{
    anon_mmap, clock_monotonic_ns, env_get, open_file, page_size, pipe_nonblock, pread_fd,
    pwrite_fd, read_fd, tcp_accept_nonblock, tcp_connect_loopback, tcp_listen_loopback,
    verify_async_io_ownership, write_fd, ArenaError, ArenaExecutor, AsyncOwnershipViolation,
    BackendKind, CompletionRing, CoroCtx, CoroPoll, CoroTask, IoOp, OpenMode, OwnedBuf, OwnedFd,
    CACHELINE_ALIGN,
};

fn tmp_file_path(tag: &str) -> PathBuf {
    PathBuf::from(format!(
        "/tmp/noesis_async_io_pal_{tag}_{}_{}.tmp",
        std::process::id(),
        clock_monotonic_ns()
    ))
}

// =============================================================================
// 1. OS PAL Tests
// =============================================================================

#[test]
fn os_pal_clock_monotonic_ns_is_monotonic_and_advances() {
    let mut prev = clock_monotonic_ns();
    assert!(prev > 0, "CLOCK_MONOTONIC must return a positive timestamp");
    for _ in 0..1000 {
        let now = clock_monotonic_ns();
        assert!(now >= prev, "monotonic clock regressed: {now} < {prev}");
        prev = now;
    }
    let before = clock_monotonic_ns();
    thread::sleep(Duration::from_millis(5));
    let after = clock_monotonic_ns();
    assert!(
        after.saturating_sub(before) >= 3_000_000,
        "monotonic clock should advance across sleep (delta={}ns)",
        after.saturating_sub(before)
    );
}

#[test]
fn os_pal_mmap_region_read_write_zero_init_and_drop() {
    let page = page_size();
    assert!(page >= 4096 && page.is_power_of_two());

    // Zero length rejected cleanly.
    let err = anon_mmap(0).expect_err("anon_mmap(0) must return InvalidInput");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let len = page + 137;
    let mut region = anon_mmap(len).expect("anon_mmap must succeed");
    assert_eq!(region.len(), len);
    assert_eq!(region.mapped_len(), page * 2);
    assert_eq!((region.as_ptr() as usize) % page, 0);
    assert!(
        region.as_slice().iter().all(|&b| b == 0),
        "anonymous mmap pages must start zero-initialized"
    );

    let slice = region.as_mut_slice();
    for (i, byte) in slice.iter_mut().enumerate() {
        *byte = ((i * 31 + 7) & 0xFF) as u8;
    }
    for (i, &byte) in region.as_slice().iter().enumerate() {
        assert_eq!(byte, ((i * 31 + 7) & 0xFF) as u8);
    }
    drop(region);
}

#[test]
fn os_pal_pipe_nonblock_roundtrip_and_wouldblock() {
    let (rfd, wfd) = pipe_nonblock().expect("pipe_nonblock must succeed");
    let mut scratch = [0u8; 64];

    // Reading an empty non-blocking pipe returns WouldBlock.
    let err = read_fd(rfd.as_raw_fd(), &mut scratch).expect_err("empty pipe read must EAGAIN");
    assert_eq!(err.kind(), ErrorKind::WouldBlock);

    let payload = b"noesis-zero-dep-pal-pipe";
    let written = write_fd(wfd.as_raw_fd(), payload).expect("pipe write must succeed");
    assert_eq!(written, payload.len());

    let n = read_fd(rfd.as_raw_fd(), &mut scratch).expect("pipe read must succeed");
    assert_eq!(&scratch[..n], payload);

    // Dropping write end closes it via RAII OwnedFd -> reader sees EOF (0).
    drop(wfd);
    let eof = read_fd(rfd.as_raw_fd(), &mut scratch).expect("EOF read must return 0");
    assert_eq!(eof, 0);
}

#[test]
fn os_pal_loopback_tcp_socket_lifecycle() {
    let (listener, port) = tcp_listen_loopback(0).expect("tcp_listen_loopback(0) must bind");
    assert!(port > 0, "ephemeral bound port must be non-zero");

    // Non-blocking accept returns None when no clients are queued.
    assert!(
        tcp_accept_nonblock(listener.as_raw_fd())
            .expect("accept on idle listener must not error")
            .is_none(),
        "idle non-blocking listener must return None"
    );

    let client = tcp_connect_loopback(port).expect("tcp_connect_loopback must connect");

    // Accept the pending client connection (spin briefly if kernel hasn't promoted yet).
    let mut server_conn = None;
    for _ in 0..50 {
        if let Some(fd) = tcp_accept_nonblock(listener.as_raw_fd()).expect("accept must succeed") {
            server_conn = Some(fd);
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    let server = server_conn.expect("listener must accept loopback client");

    let msg = b"ping-loopback-pal";
    assert_eq!(write_fd(client.as_raw_fd(), msg).unwrap(), msg.len());

    let mut buf = [0u8; 64];
    let mut got = 0;
    for _ in 0..100 {
        match read_fd(server.as_raw_fd(), &mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => {
                got += n;
                if got == msg.len() {
                    break;
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(1)),
            Err(e) => panic!("unexpected server read error: {e}"),
        }
    }
    assert_eq!(&buf[..got], msg);
}

#[test]
fn os_pal_env_get_matches_host_and_handles_missing_and_nul() {
    let expected_path = std::env::var("PATH").ok();
    assert_eq!(env_get("PATH"), expected_path);
    assert!(
        env_get("NOESIS_GUARANTEED_MISSING_ENV_KEY_987654").is_none(),
        "missing env key must return None"
    );
    assert!(
        env_get("BAD\0KEY").is_none(),
        "env key containing interior NUL must safely return None"
    );
}

#[test]
fn os_pal_file_open_pread_pwrite_roundtrip() {
    let path = tmp_file_path("os_file");
    let fd = open_file(&path, OpenMode::ReadWriteCreateTrunc).expect("open_file must create file");
    let header = b"NOESIS_PAL_HDR";
    let body = b"POSITIONED_BODY_42";

    assert_eq!(pwrite_fd(fd.as_raw_fd(), header, 0).unwrap(), header.len());
    assert_eq!(pwrite_fd(fd.as_raw_fd(), body, 64).unwrap(), body.len());

    let mut out_body = vec![0u8; body.len()];
    let mut out_hdr = vec![0u8; header.len()];
    assert_eq!(
        pread_fd(fd.as_raw_fd(), &mut out_body, 64).unwrap(),
        body.len()
    );
    assert_eq!(
        pread_fd(fd.as_raw_fd(), &mut out_hdr, 0).unwrap(),
        header.len()
    );

    assert_eq!(&out_hdr, header);
    assert_eq!(&out_body, body);
    drop(fd);
    let _ = fs::remove_file(&path);
}

// =============================================================================
// 2. OwnedBuf Zero-Copy Handoff Tests
// =============================================================================

#[test]
fn owned_buf_alignment_token_monotonicity_and_zero_copy_pipe_handoff() {
    let b1 = OwnedBuf::new(256);
    let b2 = OwnedBuf::page_aligned(512);
    assert_eq!(b1.alignment(), CACHELINE_ALIGN);
    assert_eq!(b1.raw_addr() % CACHELINE_ALIGN, 0);
    assert_eq!(b2.alignment(), page_size());
    assert_eq!(b2.raw_addr() % page_size(), 0);
    assert!(
        b2.token_id() > b1.token_id(),
        "token IDs must strictly increase"
    );

    let (rfd, wfd) = pipe_nonblock().unwrap();
    let mut ring = CompletionRing::new(16).expect("CompletionRing::new must succeed");

    let payload = b"zero-copy-pointer-identity-verified!";
    let tx = OwnedBuf::from_bytes(payload);
    let tx_addr = tx.raw_addr();
    let tx_tok = tx.token_id();

    let rx = OwnedBuf::new(128);
    let rx_addr = rx.raw_addr();
    let rx_tok = rx.token_id();

    // Ownership moves INTO the ring (tx & rx cannot be referenced here until CQE returns!).
    ring.submit_write(101, wfd.as_raw_fd(), tx, None).unwrap();
    ring.submit_read(102, rfd.as_raw_fd(), rx, None).unwrap();
    ring.submit_and_wait(2).unwrap();

    let mut cqes = Vec::new();
    while cqes.len() < 2 {
        ring.submit_and_wait(1).unwrap();
        ring.drain_cqes(&mut cqes);
    }

    let mut saw_write = false;
    let mut saw_read = false;
    for mut cqe in cqes {
        match cqe.user_data {
            101 => {
                assert_eq!(cqe.result_usize().unwrap(), payload.len());
                let returned = cqe.take_buf().expect("write CQE must return OwnedBuf");
                assert_eq!(
                    returned.raw_addr(),
                    tx_addr,
                    "write buffer pointer must be identical (zero copy)"
                );
                assert_eq!(returned.token_id(), tx_tok);
                assert_eq!(returned.as_slice(), payload);
                saw_write = true;
            }
            102 => {
                assert_eq!(cqe.result_usize().unwrap(), payload.len());
                let returned = cqe.take_buf().expect("read CQE must return OwnedBuf");
                assert_eq!(
                    returned.raw_addr(),
                    rx_addr,
                    "read buffer pointer must be identical (zero copy)"
                );
                assert_eq!(returned.token_id(), rx_tok);
                assert_eq!(returned.as_slice(), payload);
                saw_read = true;
            }
            other => panic!("unexpected user_data {other}"),
        }
    }
    assert!(saw_write && saw_read);
}

// =============================================================================
// 3. CompletionRing Backend Tests
// =============================================================================

#[test]
fn ring_nop_batching_and_backend_kind_reporting() {
    let mut ring = CompletionRing::new(64).expect("CompletionRing::new must succeed");
    let backend = ring.backend_kind();
    #[cfg(target_os = "linux")]
    assert!(
        matches!(backend, BackendKind::IoUring | BackendKind::EpollFallback),
        "Linux backend must be IoUring or EpollFallback, got {backend:?}"
    );
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    assert_eq!(backend, BackendKind::Kqueue);

    let batch = 32u64;
    for i in 1..=batch {
        ring.submit_nop(1000 + i).unwrap();
    }
    assert_eq!(ring.in_flight(), batch as usize);

    let mut seen = HashSet::new();
    let mut cqes = Vec::new();
    while seen.len() < batch as usize {
        ring.submit_and_wait(1).unwrap();
        cqes.clear();
        ring.drain_cqes(&mut cqes);
        for cqe in cqes.drain(..) {
            assert_eq!(cqe.res, 0);
            assert!(cqe.buf.is_none());
            assert!(seen.insert(cqe.user_data));
        }
    }
    assert_eq!(ring.in_flight(), 0);
    for i in 1..=batch {
        assert!(seen.contains(&(1000 + i)));
    }
}

#[test]
fn ring_timeout_ms_accuracy() {
    let mut ring = CompletionRing::new(16).unwrap();
    let t0 = clock_monotonic_ns();
    ring.submit_timeout_ms(77, 25).unwrap();
    let cqe = ring.wait_one().unwrap();
    let elapsed_ms = clock_monotonic_ns().saturating_sub(t0) / 1_000_000;

    assert_eq!(cqe.user_data, 77);
    assert_eq!(cqe.res, 0, "normal timeout expiration must report res == 0");
    assert!(
        elapsed_ms >= 20,
        "25ms timeout fired too early ({elapsed_ms}ms)"
    );
    assert!(
        elapsed_ms < 2_000,
        "25ms timeout took unexpectedly long ({elapsed_ms}ms)"
    );
}

#[test]
fn ring_async_file_write_and_read_positioned_zero_copy() {
    let path = tmp_file_path("ring_file");
    let fd = open_file(&path, OpenMode::ReadWriteCreateTrunc).unwrap();
    let mut ring = CompletionRing::new(16).unwrap();

    let chunk_a = b"ALPHA_ZERO_COPY_BLOCK";
    let chunk_b = b"BETA_OFFSET_128_BLOCK";

    let buf_a = OwnedBuf::from_bytes(chunk_a);
    let addr_a = buf_a.raw_addr();
    let buf_b = OwnedBuf::from_bytes(chunk_b);
    let addr_b = buf_b.raw_addr();

    ring.submit_write(1, fd.as_raw_fd(), buf_a, Some(0))
        .unwrap();
    ring.submit_write(2, fd.as_raw_fd(), buf_b, Some(128))
        .unwrap();

    let mut writes = Vec::new();
    while writes.len() < 2 {
        ring.submit_and_wait(1).unwrap();
        ring.drain_cqes(&mut writes);
    }
    for cqe in writes {
        let returned = cqe.buf.unwrap();
        if cqe.user_data == 1 {
            assert_eq!(cqe.res as usize, chunk_a.len());
            assert_eq!(returned.raw_addr(), addr_a);
        } else {
            assert_eq!(cqe.res as usize, chunk_b.len());
            assert_eq!(returned.raw_addr(), addr_b);
        }
    }

    let read_b = OwnedBuf::new(chunk_b.len());
    let read_b_addr = read_b.raw_addr();
    let read_a = OwnedBuf::new(chunk_a.len());
    let read_a_addr = read_a.raw_addr();

    ring.submit_read(3, fd.as_raw_fd(), read_b, Some(128))
        .unwrap();
    ring.submit_read(4, fd.as_raw_fd(), read_a, Some(0))
        .unwrap();

    let mut reads = Vec::new();
    while reads.len() < 2 {
        ring.submit_and_wait(1).unwrap();
        ring.drain_cqes(&mut reads);
    }
    for cqe in reads {
        let returned = cqe.buf.unwrap();
        if cqe.user_data == 3 {
            assert_eq!(returned.raw_addr(), read_b_addr);
            assert_eq!(returned.as_slice(), chunk_b);
        } else {
            assert_eq!(returned.raw_addr(), read_a_addr);
            assert_eq!(returned.as_slice(), chunk_a);
        }
    }

    drop(fd);
    let _ = fs::remove_file(&path);
}

#[test]
fn ring_async_poll_readable_and_accept_loopback() {
    let mut ring = CompletionRing::new(32).unwrap();

    // 1. PollReadable on a pipe fires once a byte is written.
    let (rfd, wfd) = pipe_nonblock().unwrap();
    ring.submit_poll_readable(501, rfd.as_raw_fd()).unwrap();
    let mut early = Vec::new();
    assert_eq!(ring.poll_cqes(&mut early).unwrap(), 0);

    assert_eq!(write_fd(wfd.as_raw_fd(), b"X").unwrap(), 1);
    let poll_cqe = ring.wait_one().unwrap();
    assert_eq!(poll_cqe.user_data, 501);
    assert!(
        poll_cqe.is_ok(),
        "PollReadable must complete with positive mask"
    );

    // 2. Async Accept completes when a loopback client connects.
    let (listener, port) = tcp_listen_loopback(0).unwrap();
    ring.submit_accept(502, listener.as_raw_fd()).unwrap();
    ring.submit_and_wait(0).unwrap();

    let client = tcp_connect_loopback(port).unwrap();
    let mut accept_cqe = ring.wait_one().unwrap();
    assert_eq!(accept_cqe.user_data, 502);
    assert!(accept_cqe.is_ok());
    let accepted = accept_cqe
        .take_accepted_fd()
        .expect("Accept CQE must provide RAII OwnedFd");

    let tx = OwnedBuf::from_bytes(b"accepted-ok");
    let rx = OwnedBuf::new(64);
    let rx_addr = rx.raw_addr();
    ring.submit_write(503, client.as_raw_fd(), tx, None)
        .unwrap();
    ring.submit_read(504, accepted.as_raw_fd(), rx, None)
        .unwrap();

    let mut done = Vec::new();
    while done.len() < 2 {
        ring.submit_and_wait(1).unwrap();
        ring.drain_cqes(&mut done);
    }
    let rx_cqe = done.into_iter().find(|c| c.user_data == 504).unwrap();
    let rx_buf = rx_cqe.buf.unwrap();
    assert_eq!(rx_buf.raw_addr(), rx_addr);
    assert_eq!(rx_buf.as_slice(), b"accepted-ok");
}

#[cfg(target_os = "linux")]
#[test]
fn ring_linux_io_uring_and_epoll_fallback_parity() {
    use noesis::io_pal::linux_uring::is_io_uring_unavailable_err;

    // Verify seccomp / kernel fallback errno classification.
    assert!(is_io_uring_unavailable_err(
        &std::io::Error::from_raw_os_error(38)
    )); // ENOSYS
    assert!(is_io_uring_unavailable_err(
        &std::io::Error::from_raw_os_error(1)
    )); // EPERM
    assert!(is_io_uring_unavailable_err(
        &std::io::Error::from_raw_os_error(13)
    )); // EACCES
    assert!(!is_io_uring_unavailable_err(
        &std::io::Error::from_raw_os_error(22)
    )); // EINVAL

    // Verify native io_uring probe matches CompletionRing::new selection honestly.
    let auto_ring = CompletionRing::new(16).unwrap();
    match CompletionRing::new_io_uring(16) {
        Ok(uring) => {
            assert_eq!(uring.backend_kind(), BackendKind::IoUring);
            assert_eq!(auto_ring.backend_kind(), BackendKind::IoUring);
        }
        Err(e) => {
            assert!(is_io_uring_unavailable_err(&e));
            assert_eq!(auto_ring.backend_kind(), BackendKind::EpollFallback);
        }
    }

    // Exercise every operation through explicit EpollFallback to guarantee full parity.
    let mut ep = CompletionRing::new_epoll_fallback(32).unwrap();
    assert_eq!(ep.backend_kind(), BackendKind::EpollFallback);

    // Nop batch
    ep.submit_nop(1).unwrap();
    ep.submit_nop(2).unwrap();
    let mut cqes = Vec::new();
    ep.submit_and_wait(2).unwrap();
    assert_eq!(ep.drain_cqes(&mut cqes), 2);

    // Zero-copy pipe read submitted BEFORE write (forces epoll EPOLLIN wait!)
    let (rfd, wfd) = pipe_nonblock().unwrap();
    let rx = OwnedBuf::new(64);
    let rx_addr = rx.raw_addr();
    ep.submit_read(10, rfd.as_raw_fd(), rx, None).unwrap();
    cqes.clear();
    assert_eq!(ep.poll_cqes(&mut cqes).unwrap(), 0);

    let tx = OwnedBuf::from_bytes(b"epoll-fallback-zero-copy");
    let tx_addr = tx.raw_addr();
    ep.submit_write(11, wfd.as_raw_fd(), tx, None).unwrap();

    while cqes.len() < 2 {
        ep.submit_and_wait(1).unwrap();
        ep.drain_cqes(&mut cqes);
    }
    let w_cqe = cqes.iter().find(|c| c.user_data == 11).unwrap();
    let r_cqe = cqes.iter().find(|c| c.user_data == 10).unwrap();
    assert_eq!(w_cqe.buf.as_ref().unwrap().raw_addr(), tx_addr);
    assert_eq!(r_cqe.buf.as_ref().unwrap().raw_addr(), rx_addr);
    assert_eq!(
        r_cqe.buf.as_ref().unwrap().as_slice(),
        b"epoll-fallback-zero-copy"
    );

    // Timeout accuracy on EpollFallback
    let t0 = clock_monotonic_ns();
    ep.submit_timeout_ms(12, 20).unwrap();
    let t_cqe = ep.wait_one().unwrap();
    assert_eq!(t_cqe.user_data, 12);
    assert_eq!(t_cqe.res, 0);
    assert!(clock_monotonic_ns().saturating_sub(t0) >= 15_000_000);
}

#[test]
fn kqueue_portable_event_translation_and_contract() {
    // Nop -> ImmediateZero
    assert_eq!(
        translate_op_to_kevent(&IoOp::Nop, 1),
        KeventPlan::ImmediateZero
    );

    // Read -> EVFILT_READ + EV_ONESHOT
    let read_op = IoOp::Read {
        fd: 7,
        buf: OwnedBuf::new(16),
        offset: None,
    };
    let KeventPlan::Register(read_ev) = translate_op_to_kevent(&read_op, 42) else {
        panic!("Read must register kevent");
    };
    assert_eq!(read_ev.ident, 7);
    assert_eq!(read_ev.filter, KqueueFilter::Read as i16);
    assert_eq!(read_ev.udata, 42);
    assert_ne!(read_ev.flags & kqueue_flags::EV_ONESHOT, 0);

    // Write -> EVFILT_WRITE
    let write_op = IoOp::Write {
        fd: 9,
        buf: OwnedBuf::from_bytes(b"hi"),
        offset: None,
    };
    let KeventPlan::Register(write_ev) = translate_op_to_kevent(&write_op, 43) else {
        panic!("Write must register kevent");
    };
    assert_eq!(write_ev.ident, 9);
    assert_eq!(write_ev.filter, KqueueFilter::Write as i16);

    // Accept & PollReadable -> EVFILT_READ
    let KeventPlan::Register(acc_ev) =
        translate_op_to_kevent(&IoOp::Accept { listener_fd: 11 }, 44)
    else {
        panic!("Accept must register kevent");
    };
    assert_eq!(acc_ev.ident, 11);
    assert_eq!(acc_ev.filter, KqueueFilter::Read as i16);

    let KeventPlan::Register(poll_ev) = translate_op_to_kevent(&IoOp::PollReadable { fd: 12 }, 45)
    else {
        panic!("PollReadable must register kevent");
    };
    assert_eq!(poll_ev.ident, 12);
    assert_eq!(poll_ev.filter, KqueueFilter::Read as i16);

    // TimeoutMs(0) -> ImmediateZero; TimeoutMs(50) -> EVFILT_TIMER with data == 50
    assert_eq!(
        translate_op_to_kevent(&IoOp::TimeoutMs { duration_ms: 0 }, 46),
        KeventPlan::ImmediateZero
    );
    let KeventPlan::Register(t_ev) =
        translate_op_to_kevent(&IoOp::TimeoutMs { duration_ms: 50 }, 47)
    else {
        panic!("TimeoutMs(50) must register timer kevent");
    };
    assert_eq!(t_ev.filter, KqueueFilter::Timer as i16);
    assert_eq!(t_ev.data, 50);

    // Result decoding: timer, EOF, and EV_ERROR
    assert_eq!(translate_kevent_to_cqe_result(&t_ev), Ok(0));
    let eof_ev = KqueueEvent {
        ident: 7,
        filter: KqueueFilter::Read as i16,
        flags: kqueue_flags::EV_EOF,
        fflags: 0,
        data: 0,
        udata: 42,
    };
    assert_eq!(translate_kevent_to_cqe_result(&eof_ev), Ok(0x0011));
    let err_ev = KqueueEvent {
        ident: 7,
        filter: KqueueFilter::Read as i16,
        flags: kqueue_flags::EV_ERROR,
        fflags: 0,
        data: 9, // EBADF
        udata: 42,
    };
    assert_eq!(translate_kevent_to_cqe_result(&err_ev), Err(9));
}

// =============================================================================
// 4. Bounded Zero-Pin Arena Coroutine Scheduler Tests
// =============================================================================

struct CounterCoro {
    steps_left: i64,
    acc: i64,
    multiplier: i64,
}

impl CoroTask for CounterCoro {
    fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
        if self.steps_left == 0 {
            return CoroPoll::Ready(self.acc);
        }
        self.acc += self.multiplier;
        self.steps_left -= 1;
        cx.yield_now()
    }
}

#[test]
fn arena_executor_zero_heap_allocs_per_task_and_in_arena_placement() {
    let mut exec = ArenaExecutor::with_ring_entries(4096, 32, 32).unwrap();
    let (arena_start, arena_end) = exec.arena_address_range();

    let mut ids = Vec::new();
    for i in 1..=16i64 {
        let id = exec
            .spawn(CounterCoro {
                steps_left: 3,
                acc: 0,
                multiplier: i,
            })
            .expect("spawn inside 4096-byte arena must succeed");
        let addr = exec
            .task_frame_addr(id)
            .expect("spawned task must have in-arena address");
        assert!(
            addr >= arena_start && addr < arena_end,
            "task frame {addr:#x} must live strictly inside pre-allocated arena [{arena_start:#x}, {arena_end:#x})"
        );
        ids.push((id, i * 3));
    }

    let stats = exec.run_until_complete().unwrap();
    assert_eq!(stats.heap_allocs_per_task, 0);
    assert_eq!(stats.tasks_spawned, 16);
    assert_eq!(stats.tasks_completed, 16);
    assert!(stats.peak_arena_bytes > 0 && stats.peak_arena_bytes <= 4096);
    assert_eq!(stats.total_yields, 48);

    for (id, expected) in ids {
        assert_eq!(exec.task_result(id), Some(expected));
    }
}

struct TraceYieldCoro {
    id_tag: u32,
    remaining: u32,
    trace: Rc<RefCell<Vec<u32>>>,
}

impl CoroTask for TraceYieldCoro {
    fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
        self.trace.borrow_mut().push(self.id_tag);
        self.remaining -= 1;
        if self.remaining == 0 {
            CoroPoll::Ready(self.id_tag as i64)
        } else {
            cx.yield_now()
        }
    }
}

#[test]
fn arena_executor_cooperative_yield_now_round_robin_fairness() {
    let trace = Rc::new(RefCell::new(Vec::new()));
    let mut exec = ArenaExecutor::with_ring_entries(4096, 8, 16).unwrap();

    for tag in 0..4u32 {
        exec.spawn(TraceYieldCoro {
            id_tag: tag,
            remaining: 5,
            trace: Rc::clone(&trace),
        })
        .unwrap();
    }

    let stats = exec.run_until_complete().unwrap();
    assert_eq!(stats.heap_allocs_per_task, 0);
    assert_eq!(stats.total_yields, 16); // 4 tasks * 4 yields each (5th poll returns Ready)

    let expected: Vec<u32> = (0..5).flat_map(|_| [0, 1, 2, 3]).collect();
    assert_eq!(
        *trace.borrow(),
        expected,
        "yield_now must schedule in strict FIFO round-robin"
    );
}

#[repr(align(8))]
struct Fixed64ByteCoro {
    _pad: [u64; 8],
}

impl CoroTask for Fixed64ByteCoro {
    fn poll(&mut self, _cx: &mut CoroCtx<'_>) -> CoroPoll {
        CoroPoll::Ready(1)
    }
}

#[test]
fn arena_executor_capacity_exhaustion_returns_arena_full_no_panic() {
    // 192-byte arena fits exactly 3 x 64-byte coroutine frames; the 4th must return ArenaFull.
    let mut exec = ArenaExecutor::with_ring_entries(192, 16, 16).unwrap();
    for _ in 0..3 {
        exec.spawn(Fixed64ByteCoro { _pad: [0; 8] })
            .expect("first 3 frames must fit inside 192 bytes");
    }
    let err = exec
        .spawn(Fixed64ByteCoro { _pad: [0; 8] })
        .expect_err("4th 64-byte frame must fail cleanly with ArenaFull");
    assert!(
        matches!(
            err,
            ArenaError::ArenaFull {
                requested_bytes: 64,
                remaining_bytes: 0,
                capacity_bytes: 192
            }
        ),
        "unexpected error: {err:?}"
    );
    // Existing tasks still run cleanly despite prior rejected spawn.
    let stats = exec.run_until_complete().unwrap();
    assert_eq!(stats.tasks_completed, 3);
    assert_eq!(stats.peak_arena_bytes, 192);

    // Also test TaskTableFull when max_tasks limit is reached.
    let mut small_slots = ArenaExecutor::with_ring_entries(4096, 2, 16).unwrap();
    small_slots.spawn(Fixed64ByteCoro { _pad: [0; 8] }).unwrap();
    small_slots.spawn(Fixed64ByteCoro { _pad: [0; 8] }).unwrap();
    let slot_err = small_slots
        .spawn(Fixed64ByteCoro { _pad: [0; 8] })
        .expect_err("3rd task with max_tasks=2 must fail with TaskTableFull");
    assert_eq!(slot_err, ArenaError::TaskTableFull { max_tasks: 2 });
}

// --- Multi-client concurrent loopback TCP echo server + clients ---

enum EchoConnState {
    StartRead(Option<OwnedBuf>),
    WaitRead {
        token: u64,
        expected_addr: usize,
    },
    WaitWrite {
        token: u64,
        expected_addr: usize,
        echoed: usize,
    },
    Done,
}

struct EchoConnCoro {
    fd: OwnedFd,
    expected_len: usize,
    accum: Vec<u8>,
    state: EchoConnState,
}

impl CoroTask for EchoConnCoro {
    fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
        loop {
            match std::mem::replace(&mut self.state, EchoConnState::Done) {
                EchoConnState::StartRead(buf_opt) => {
                    let mut buf = buf_opt.unwrap_or_else(|| OwnedBuf::new(256));
                    buf.clear();
                    let addr = buf.raw_addr();
                    let tok = cx
                        .submit_read(self.fd.as_raw_fd(), buf, None)
                        .expect("server submit_read");
                    self.state = EchoConnState::WaitRead {
                        token: tok,
                        expected_addr: addr,
                    };
                    return CoroPoll::PendingIo(tok);
                }
                EchoConnState::WaitRead {
                    token,
                    expected_addr,
                } => {
                    let mut cqe = cx.take_completion(token).expect("read CQE present");
                    let n = cqe.result_usize().expect("server read ok");
                    let mut buf = cqe.take_buf().expect("server read returns OwnedBuf");
                    assert_eq!(
                        buf.raw_addr(),
                        expected_addr,
                        "server read buffer must preserve exact pointer"
                    );
                    assert!(n > 0, "unexpected early EOF from client");
                    self.accum.extend_from_slice(buf.as_slice());
                    if self.accum.len() < self.expected_len {
                        self.state = EchoConnState::StartRead(Some(buf));
                        continue;
                    }
                    buf.write_bytes(&self.accum).unwrap();
                    let write_addr = buf.raw_addr();
                    let tok = cx
                        .submit_write(self.fd.as_raw_fd(), buf, None)
                        .expect("server submit_write");
                    self.state = EchoConnState::WaitWrite {
                        token: tok,
                        expected_addr: write_addr,
                        echoed: self.accum.len(),
                    };
                    return CoroPoll::PendingIo(tok);
                }
                EchoConnState::WaitWrite {
                    token,
                    expected_addr,
                    echoed,
                } => {
                    let mut cqe = cx.take_completion(token).expect("write CQE present");
                    let written = cqe.result_usize().expect("server write ok");
                    let mut buf = cqe.take_buf().expect("server write returns OwnedBuf");
                    assert_eq!(
                        buf.raw_addr(),
                        expected_addr,
                        "server write buffer must preserve exact pointer"
                    );
                    if written < echoed {
                        let remaining = buf.as_slice()[written..].to_vec();
                        buf.write_bytes(&remaining).unwrap();
                        let next_addr = buf.raw_addr();
                        let tok = cx
                            .submit_write(self.fd.as_raw_fd(), buf, None)
                            .expect("server submit_write remainder");
                        self.state = EchoConnState::WaitWrite {
                            token: tok,
                            expected_addr: next_addr,
                            echoed: remaining.len(),
                        };
                        return CoroPoll::PendingIo(tok);
                    }
                    return CoroPoll::Ready(self.accum.len() as i64);
                }
                EchoConnState::Done => unreachable!(),
            }
        }
    }
}

struct EchoServerCoro {
    listener: OwnedFd,
    remaining_clients: usize,
    payload_len: usize,
    pending_accept: Option<u64>,
}

impl CoroTask for EchoServerCoro {
    fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
        if let Some(tok) = self.pending_accept.take() {
            let mut cqe = cx.take_completion(tok).expect("accept CQE present");
            assert!(cqe.is_ok(), "accept failed: {}", cqe.res);
            let conn_fd = cqe
                .take_accepted_fd()
                .expect("accept CQE must carry OwnedFd");
            // Dynamically spawn per-connection handler directly into the SAME bounded arena!
            cx.spawn(EchoConnCoro {
                fd: conn_fd,
                expected_len: self.payload_len,
                accum: Vec::with_capacity(self.payload_len),
                state: EchoConnState::StartRead(None),
            })
            .expect("handler coroutine must fit in bounded arena");
            self.remaining_clients -= 1;
        }
        if self.remaining_clients == 0 {
            return CoroPoll::Ready(1);
        }
        let tok = cx
            .submit_accept(self.listener.as_raw_fd())
            .expect("submit_accept");
        self.pending_accept = Some(tok);
        CoroPoll::PendingIo(tok)
    }
}

enum EchoClientState {
    Init,
    WaitWrite {
        token: u64,
        expected_addr: usize,
        sent_so_far: usize,
    },
    WaitRead {
        token: u64,
        expected_addr: usize,
    },
    Done,
}

struct EchoClientCoro {
    fd: OwnedFd,
    payload: Vec<u8>,
    received: Vec<u8>,
    state: EchoClientState,
}

impl CoroTask for EchoClientCoro {
    fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
        match std::mem::replace(&mut self.state, EchoClientState::Done) {
            EchoClientState::Init => {
                let buf = OwnedBuf::from_bytes(&self.payload);
                let addr = buf.raw_addr();
                let tok = cx
                    .submit_write(self.fd.as_raw_fd(), buf, None)
                    .expect("client submit_write");
                self.state = EchoClientState::WaitWrite {
                    token: tok,
                    expected_addr: addr,
                    sent_so_far: 0,
                };
                CoroPoll::PendingIo(tok)
            }
            EchoClientState::WaitWrite {
                token,
                expected_addr,
                sent_so_far,
            } => {
                let mut cqe = cx.take_completion(token).expect("client write CQE");
                let n = cqe.result_usize().expect("client write ok");
                let mut buf = cqe.take_buf().expect("client write returns OwnedBuf");
                assert_eq!(buf.raw_addr(), expected_addr);
                let total_sent = sent_so_far + n;
                if total_sent < self.payload.len() {
                    buf.write_bytes(&self.payload[total_sent..]).unwrap();
                    let next_addr = buf.raw_addr();
                    let tok = cx
                        .submit_write(self.fd.as_raw_fd(), buf, None)
                        .expect("client submit_write remainder");
                    self.state = EchoClientState::WaitWrite {
                        token: tok,
                        expected_addr: next_addr,
                        sent_so_far: total_sent,
                    };
                    return CoroPoll::PendingIo(tok);
                }
                // Reuse the exact same OwnedBuf allocation for reading back the echo!
                buf.clear();
                let read_addr = buf.raw_addr();
                let tok = cx
                    .submit_read(self.fd.as_raw_fd(), buf, None)
                    .expect("client submit_read");
                self.state = EchoClientState::WaitRead {
                    token: tok,
                    expected_addr: read_addr,
                };
                CoroPoll::PendingIo(tok)
            }
            EchoClientState::WaitRead {
                token,
                expected_addr,
            } => {
                let mut cqe = cx.take_completion(token).expect("client read CQE");
                let n = cqe.result_usize().expect("client read ok");
                let mut buf = cqe.take_buf().expect("client read returns OwnedBuf");
                assert_eq!(buf.raw_addr(), expected_addr);
                assert!(n > 0, "unexpected EOF while awaiting echo");
                self.received.extend_from_slice(buf.as_slice());
                if self.received.len() < self.payload.len() {
                    buf.clear();
                    let next_addr = buf.raw_addr();
                    let tok = cx
                        .submit_read(self.fd.as_raw_fd(), buf, None)
                        .expect("client submit_read remainder");
                    self.state = EchoClientState::WaitRead {
                        token: tok,
                        expected_addr: next_addr,
                    };
                    return CoroPoll::PendingIo(tok);
                }
                assert_eq!(
                    self.received, self.payload,
                    "echoed bytes must exactly match client payload"
                );
                CoroPoll::Ready(self.received.len() as i64)
            }
            EchoClientState::Done => unreachable!(),
        }
    }
}

fn run_8_client_echo_scenario(ring: CompletionRing) {
    const NUM_CLIENTS: usize = 8;
    const PAYLOAD_LEN: usize = 40;

    let (listener, port) = tcp_listen_loopback(0).unwrap();
    let mut exec = ArenaExecutor::new(32 * 1024, 32, ring);
    let (arena_start, arena_end) = exec.arena_address_range();

    let server_id = exec
        .spawn(EchoServerCoro {
            listener,
            remaining_clients: NUM_CLIENTS,
            payload_len: PAYLOAD_LEN,
            pending_accept: None,
        })
        .unwrap();

    let mut client_ids = Vec::with_capacity(NUM_CLIENTS);
    for cid in 0..NUM_CLIENTS {
        let conn = tcp_connect_loopback(port).unwrap();
        let payload = format!("NOESIS-ARENA-ECHO-CLIENT-{cid:02}-PAYLOAD-XYZ!").into_bytes();
        assert_eq!(payload.len(), PAYLOAD_LEN);
        let id = exec
            .spawn(EchoClientCoro {
                fd: conn,
                payload,
                received: Vec::with_capacity(PAYLOAD_LEN),
                state: EchoClientState::Init,
            })
            .unwrap();
        let addr = exec.task_frame_addr(id).unwrap();
        assert!(addr >= arena_start && addr < arena_end);
        client_ids.push(id);
    }

    let stats = exec.run_until_complete().unwrap();
    assert_eq!(stats.heap_allocs_per_task, 0);
    // 1 server + 8 clients + 8 dynamically spawned server handler coroutines = 17 tasks!
    assert_eq!(stats.tasks_spawned, 1 + 2 * NUM_CLIENTS);
    assert_eq!(stats.tasks_completed, 1 + 2 * NUM_CLIENTS);
    assert!(stats.peak_arena_bytes > 0 && stats.peak_arena_bytes <= 32 * 1024);
    assert!(stats.total_io_submissions >= (NUM_CLIENTS * 5) as u64);
    assert_eq!(stats.total_io_completions, stats.total_io_submissions);

    assert_eq!(exec.task_result(server_id), Some(1));
    for id in client_ids {
        assert_eq!(exec.task_result(id), Some(PAYLOAD_LEN as i64));
    }
}

#[test]
fn arena_executor_concurrent_loopback_tcp_echo_server_and_8_clients() {
    let ring = CompletionRing::new(128).unwrap();
    run_8_client_echo_scenario(ring);
}

#[cfg(target_os = "linux")]
#[test]
fn arena_executor_epoll_fallback_echo_server_and_8_clients() {
    let ring = CompletionRing::new_epoll_fallback(128).unwrap();
    assert_eq!(ring.backend_kind(), BackendKind::EpollFallback);
    run_8_client_echo_scenario(ring);
}

// =============================================================================
// 5. Static `!N2` Async Buffer Ownership Verifier Tests
// =============================================================================

#[test]
fn n2_async_ownership_verifier_accepts_valid_submit_await_read_free() {
    let valid_src = "\
!N2
fn async_read_first_byte %0:i32 %1:usize -> u8
  own_alloc align(64) %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  %4:own<u8> = io_await %3
  own_ro %5:ro<u8> %4
  %6:u8 = ld %5 0
  own_free %4
  ret %6
end

fn async_echo_pipeline %0:i32 %1:i32 %2:own<u8> -> void
  %3:io_tok = io_submit_read %0 %2
  io_await %3
  %4:io_tok = io_submit_write %1 %2
  %5:own<u8> = io_await %4
  own_free %5
  ret
end
";
    let cert = verify_async_io_ownership(valid_src)
        .expect("valid submit -> io_await -> read -> own_free must pass verifier");
    assert_eq!(cert.functions_verified, 2);
    assert_eq!(cert.submissions_verified, 3);
    assert_eq!(cert.awaits_verified, 3);
    assert_eq!(cert.frees_verified, 2);
}

#[test]
fn n2_async_ownership_verifier_rejects_use_after_submit_and_stale_borrow() {
    // 1. Direct `ld` from `own<u8>` while in-flight
    let bad_ld = "\
!N2
fn bad_read_inflight %0:i32 %1:usize -> u8
  own_alloc %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  %4:u8 = ld %2 0
  %5:own<u8> = io_await %3
  own_free %5
  ret %4
end
";
    let err = verify_async_io_ownership(bad_ld).expect_err("must reject ld while in-flight");
    assert_eq!(err.kind, AsyncOwnershipViolation::UseAfterSubmit);

    // 2. Taking `own_ro` borrow while in-flight
    let bad_borrow = "\
!N2
fn bad_borrow_inflight %0:i32 %1:usize -> u8
  own_alloc %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  own_ro %4:ro<u8> %2
  %5:u8 = ld %4 0
  %6:own<u8> = io_await %3
  own_free %6
  ret %5
end
";
    let err =
        verify_async_io_ownership(bad_borrow).expect_err("must reject borrow while in-flight");
    assert_eq!(err.kind, AsyncOwnershipViolation::UseAfterSubmit);

    // 3. Using an earlier `own_mut` borrow AFTER submitting the owner buffer
    let bad_stale_borrow = "\
!N2
fn bad_stale_mut_borrow %0:i32 %1:usize -> void
  own_alloc %2:own<u8> %1
  own_mut %3:mut<u8> %2
  %4:io_tok = io_submit_write %0 %2
  st %3 0 99
  %5:own<u8> = io_await %4
  own_free %5
  ret
end
";
    let err = verify_async_io_ownership(bad_stale_borrow)
        .expect_err("must reject writing through stale borrow while owner is in-flight");
    assert_eq!(err.kind, AsyncOwnershipViolation::UseAfterSubmit);

    // 4. Calling `own_free` while buffer is still in-flight in kernel ring
    let bad_free = "\
!N2
fn bad_free_inflight %0:i32 %1:usize -> void
  own_alloc %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  own_free %2
  ret
end
";
    let err =
        verify_async_io_ownership(bad_free).expect_err("must reject own_free while in-flight");
    assert_eq!(err.kind, AsyncOwnershipViolation::UseAfterSubmit);
}

#[test]
fn n2_async_ownership_verifier_rejects_double_submit_double_await_unawaited_and_leak() {
    // 1. Double submit of the same buffer before awaiting
    let double_sub = "\
!N2
fn bad_double_submit %0:i32 %1:usize -> void
  own_alloc %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  %4:io_tok = io_submit_write %0 %2
  ret
end
";
    let err = verify_async_io_ownership(double_sub).expect_err("must reject double submit");
    assert_eq!(err.kind, AsyncOwnershipViolation::DoubleSubmit);

    // 2. Double await of the same completion token
    let double_await = "\
!N2
fn bad_double_await %0:i32 %1:usize -> void
  own_alloc %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  %4:own<u8> = io_await %3
  %5:own<u8> = io_await %3
  own_free %4
  ret
end
";
    let err = verify_async_io_ownership(double_await).expect_err("must reject double await");
    assert_eq!(err.kind, AsyncOwnershipViolation::DoubleAwait);

    // 3. Returning while buffer is still in-flight (dangling kernel DMA!)
    let unawaited = "\
!N2
fn bad_unawaited %0:i32 %1:usize -> void
  own_alloc %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  ret
end
";
    let err = verify_async_io_ownership(unawaited)
        .expect_err("must reject returning with unawaited in-flight buffer");
    assert_eq!(err.kind, AsyncOwnershipViolation::UnawaitedInFlight);

    // 4. Forgetting `own_free` after `io_await` (buffer leak)
    let leaked = "\
!N2
fn bad_leak %0:i32 %1:usize -> void
  own_alloc %2:own<u8> %1
  %3:io_tok = io_submit_read %0 %2
  %4:own<u8> = io_await %3
  ret
end
";
    let err = verify_async_io_ownership(leaked).expect_err("must reject leaked own<u8>");
    assert_eq!(err.kind, AsyncOwnershipViolation::LeakedBuffer);

    // 5. Branch-divergent submit across if_cond / else_br
    let branch_div = "\
!N2
fn bad_branch %0:i32 %1:bool %2:usize -> void
  own_alloc %3:own<u8> %2
  if_cond %1
    %4:io_tok = io_submit_read %0 %3
  else_br
    own_free %3
  end
  ret
end
";
    let err = verify_async_io_ownership(branch_div)
        .expect_err("must reject branch-divergent async ownership");
    assert_eq!(err.kind, AsyncOwnershipViolation::BranchDivergence);
}

#[test]
fn arena_executor_async_pipe_and_timeout_multi_coroutine_pipeline() {
    // Exercises mixed I/O types (TimeoutMs + Pipe Write + Pipe Read + Nop) across concurrent
    // arena coroutines with verified zero-copy OwnedBuf pointer preservation.
    enum PipeWriterState {
        Delay,
        WaitDelay(u64),
        WaitWrite { tok: u64, addr: usize },
        Done,
    }
    struct DelayedPipeWriter {
        wfd: OwnedFd,
        payload: &'static [u8],
        state: PipeWriterState,
    }
    impl CoroTask for DelayedPipeWriter {
        fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
            match std::mem::replace(&mut self.state, PipeWriterState::Done) {
                PipeWriterState::Delay => {
                    let tok = cx.submit_timeout_ms(15).unwrap();
                    self.state = PipeWriterState::WaitDelay(tok);
                    CoroPoll::PendingIo(tok)
                }
                PipeWriterState::WaitDelay(tok) => {
                    let cqe = cx.take_completion(tok).unwrap();
                    assert_eq!(cqe.res, 0);
                    let buf = OwnedBuf::from_bytes(self.payload);
                    let addr = buf.raw_addr();
                    let wtok = cx.submit_write(self.wfd.as_raw_fd(), buf, None).unwrap();
                    self.state = PipeWriterState::WaitWrite { tok: wtok, addr };
                    CoroPoll::PendingIo(wtok)
                }
                PipeWriterState::WaitWrite { tok, addr } => {
                    let mut cqe = cx.take_completion(tok).unwrap();
                    let n = cqe.result_usize().unwrap();
                    let buf = cqe.take_buf().unwrap();
                    assert_eq!(buf.raw_addr(), addr);
                    CoroPoll::Ready(n as i64)
                }
                PipeWriterState::Done => unreachable!(),
            }
        }
    }

    enum PipeReaderState {
        Init,
        WaitRead { tok: u64, addr: usize },
        Done,
    }
    struct PipeReader {
        rfd: OwnedFd,
        expected: &'static [u8],
        state: PipeReaderState,
    }
    impl CoroTask for PipeReader {
        fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
            match std::mem::replace(&mut self.state, PipeReaderState::Done) {
                PipeReaderState::Init => {
                    let buf = OwnedBuf::new(128);
                    let addr = buf.raw_addr();
                    let tok = cx.submit_read(self.rfd.as_raw_fd(), buf, None).unwrap();
                    self.state = PipeReaderState::WaitRead { tok, addr };
                    CoroPoll::PendingIo(tok)
                }
                PipeReaderState::WaitRead { tok, addr } => {
                    let mut cqe = cx.take_completion(tok).unwrap();
                    let n = cqe.result_usize().unwrap();
                    let buf = cqe.take_buf().unwrap();
                    assert_eq!(buf.raw_addr(), addr);
                    assert_eq!(buf.as_slice(), self.expected);
                    CoroPoll::Ready(n as i64)
                }
                PipeReaderState::Done => unreachable!(),
            }
        }
    }

    let (rfd, wfd) = pipe_nonblock().unwrap();
    let msg = b"delayed-arena-pipe-zero-copy-msg";
    let mut exec = ArenaExecutor::with_ring_entries(8192, 8, 32).unwrap();
    let reader_id = exec
        .spawn(PipeReader {
            rfd,
            expected: msg,
            state: PipeReaderState::Init,
        })
        .unwrap();
    let writer_id = exec
        .spawn(DelayedPipeWriter {
            wfd,
            payload: msg,
            state: PipeWriterState::Delay,
        })
        .unwrap();

    let stats = exec.run_until_complete().unwrap();
    assert_eq!(stats.heap_allocs_per_task, 0);
    assert_eq!(exec.task_result(reader_id), Some(msg.len() as i64));
    assert_eq!(exec.task_result(writer_id), Some(msg.len() as i64));
    assert_eq!(stats.total_io_submissions, 3);
    assert_eq!(stats.total_io_completions, 3);
}

#[test]
fn ring_auto_flushes_submissions_exceeding_sq_entries() {
    // Request a tiny 4-entry SQ ring and submit 8 Nops in a single burst before waiting.
    let mut ring = CompletionRing::new(4).unwrap();
    for i in 1..=8u64 {
        ring.submit_nop(i).unwrap();
    }
    let mut seen = HashSet::new();
    let mut cqes = Vec::new();
    while seen.len() < 8 {
        ring.submit_and_wait(1).unwrap();
        cqes.clear();
        ring.drain_cqes(&mut cqes);
        for cqe in cqes.drain(..) {
            assert_eq!(cqe.res, 0);
            assert!(seen.insert(cqe.user_data));
        }
    }
    assert_eq!(ring.in_flight(), 0);
}

#[test]
fn arena_executor_drops_frames_on_completion_and_early_drop() {
    use std::cell::Cell;

    struct DropTrackCoro {
        drops: Rc<Cell<usize>>,
        finish_immediately: bool,
    }
    impl Drop for DropTrackCoro {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }
    impl CoroTask for DropTrackCoro {
        fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
            if self.finish_immediately {
                CoroPoll::Ready(7)
            } else {
                cx.yield_now()
            }
        }
    }

    let drops = Rc::new(Cell::new(0));
    {
        let mut exec = ArenaExecutor::with_ring_entries(4096, 8, 16).unwrap();
        exec.spawn(DropTrackCoro {
            drops: Rc::clone(&drops),
            finish_immediately: true,
        })
        .unwrap();
        let stats = exec.run_until_complete().unwrap();
        assert_eq!(stats.tasks_completed, 1);
        // Frame must have been dropped immediately upon Ready, before exec itself drops!
        assert_eq!(drops.get(), 1);

        // Spawn two more pending tasks and drop the executor WITHOUT polling them.
        exec.spawn(DropTrackCoro {
            drops: Rc::clone(&drops),
            finish_immediately: false,
        })
        .unwrap();
        exec.spawn(DropTrackCoro {
            drops: Rc::clone(&drops),
            finish_immediately: false,
        })
        .unwrap();
        assert_eq!(drops.get(), 1);
    }
    // Dropping the executor must drop both remaining in-arena frames cleanly (no leaks).
    assert_eq!(drops.get(), 3);
}
