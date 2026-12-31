//! Unified zero-copy completion-ring abstraction (`CompletionRing`, `Sqe`, `Cqe`, `IoOp`).
//!
//! Runtime backend selection:
//! - **Linux**: Attempts native `io_uring` (`SYS_io_uring_setup` / `SYS_io_uring_enter` +
//!   SQ/CQ `mmap`) and transparently falls back to a real `epoll` completion-ring reactor
//!   when container seccomp or older kernels return `ENOSYS`, `EPERM`, or `EACCES`.
//! - **macOS / BSD**: Uses native `kqueue` / `kevent`.
//!
//! All backends enforce move-only [`OwnedBuf`] handoff on submission and return the
//! exact same allocation inside [`Cqe::buf`] on completion.

use std::collections::VecDeque;
use std::io;

use crate::io_pal::os::{errno_to_io_error, OwnedFd};
use crate::io_pal::owned_buf::OwnedBuf;

#[cfg(target_os = "linux")]
use crate::io_pal::linux_uring::{is_io_uring_unavailable_err, EpollDriver, IoUringDriver};

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
))]
use crate::io_pal::kqueue::KqueueDriver;

/// Active OS completion-ring driver backing a [`CompletionRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Native Linux `io_uring` (`SYS_io_uring_setup` + `SYS_io_uring_enter`).
    IoUring,
    /// Linux `epoll` completion-ring fallback (used when seccomp/kernel blocks `io_uring`).
    EpollFallback,
    /// Native macOS / BSD `kqueue` / `kevent` driver.
    Kqueue,
}

/// Asynchronous I/O operation submitted to a [`CompletionRing`].
///
/// Buffer-bearing operations (`Read`, `Write`) take [`OwnedBuf`] **by value** so the
/// caller relinquishes all references while kernel I/O is in flight.
#[derive(Debug)]
pub enum IoOp {
    /// No-op completion ring roundtrip for batching/wakeup tests.
    Nop,
    /// Asynchronous read into `buf` (up to `buf.capacity()` bytes).
    /// `offset == None` uses the descriptor's current stream/file position.
    Read {
        fd: i32,
        buf: OwnedBuf,
        offset: Option<u64>,
    },
    /// Asynchronous write of `buf.as_slice()` (`0..buf.len()` bytes).
    /// `offset == None` uses the descriptor's current stream/file position.
    Write {
        fd: i32,
        buf: OwnedBuf,
        offset: Option<u64>,
    },
    /// Asynchronous non-blocking accept on a listening TCP socket descriptor.
    Accept { listener_fd: i32 },
    /// Relative monotonic timeout firing after `duration_ms` milliseconds.
    TimeoutMs { duration_ms: u64 },
    /// One-shot readiness poll waiting until `fd` becomes readable (`POLLIN`).
    PollReadable { fd: i32 },
}

/// Submission Queue Entry pairing a caller correlation token (`user_data`) with an [`IoOp`].
#[derive(Debug)]
pub struct Sqe {
    pub user_data: u64,
    pub op: IoOp,
}

impl Sqe {
    /// Builds a `Nop` submission entry.
    pub fn nop(user_data: u64) -> Self {
        Self {
            user_data,
            op: IoOp::Nop,
        }
    }

    /// Builds a zero-copy `Read` submission entry, moving `buf` into the SQE.
    pub fn read(user_data: u64, fd: i32, buf: OwnedBuf, offset: Option<u64>) -> Self {
        Self {
            user_data,
            op: IoOp::Read { fd, buf, offset },
        }
    }

    /// Builds a zero-copy `Write` submission entry, moving `buf` into the SQE.
    pub fn write(user_data: u64, fd: i32, buf: OwnedBuf, offset: Option<u64>) -> Self {
        Self {
            user_data,
            op: IoOp::Write { fd, buf, offset },
        }
    }

    /// Builds an `Accept` submission entry for a listening socket descriptor.
    pub fn accept(user_data: u64, listener_fd: i32) -> Self {
        Self {
            user_data,
            op: IoOp::Accept { listener_fd },
        }
    }

    /// Builds a relative `TimeoutMs` submission entry.
    pub fn timeout_ms(user_data: u64, duration_ms: u64) -> Self {
        Self {
            user_data,
            op: IoOp::TimeoutMs { duration_ms },
        }
    }

    /// Builds a one-shot `PollReadable` submission entry.
    pub fn poll_readable(user_data: u64, fd: i32) -> Self {
        Self {
            user_data,
            op: IoOp::PollReadable { fd },
        }
    }
}

/// Completion Queue Entry returned when a submitted [`Sqe`] finishes.
#[derive(Debug)]
pub struct Cqe {
    /// Caller correlation token originally supplied in [`Sqe::user_data`].
    pub user_data: u64,
    /// Non-negative result (`bytes_transferred`, accepted raw fd, poll mask, or `0`) or `-errno`.
    pub res: i32,
    /// Ownership of the exact zero-copy [`OwnedBuf`] originally submitted (`Read` / `Write`).
    pub buf: Option<OwnedBuf>,
    /// RAII ownership of an accepted socket descriptor (`Accept` completions with `res >= 0`).
    pub accepted_fd: Option<OwnedFd>,
}

impl Cqe {
    /// Returns `true` if the operation succeeded (`res >= 0`).
    pub fn is_ok(&self) -> bool {
        self.res >= 0
    }

    /// Converts `res` into `Ok(res as usize)` or `Err(io::Error)` from `-res`.
    pub fn result_usize(&self) -> io::Result<usize> {
        if self.res >= 0 {
            Ok(self.res as usize)
        } else {
            Err(errno_to_io_error(-self.res))
        }
    }

    /// Moves the returned zero-copy [`OwnedBuf`] out of this completion entry.
    pub fn take_buf(&mut self) -> Option<OwnedBuf> {
        self.buf.take()
    }

    /// Moves the accepted RAII [`OwnedFd`] out of this completion entry.
    pub fn take_accepted_fd(&mut self) -> Option<OwnedFd> {
        self.accepted_fd.take()
    }
}

enum RingDriver {
    #[cfg(target_os = "linux")]
    IoUring(IoUringDriver),
    #[cfg(target_os = "linux")]
    Epoll(EpollDriver),
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    Kqueue(KqueueDriver),
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    )))]
    #[allow(dead_code)]
    Unsupported,
}

/// Unified zero-copy completion-ring driver over `io_uring`, `epoll` fallback, or `kqueue`.
pub struct CompletionRing {
    driver: RingDriver,
    buffered_cqes: VecDeque<Cqe>,
}

impl CompletionRing {
    /// Creates a new completion ring with at least `entries` submission slots,
    /// automatically choosing the best native OS backend available on the host.
    pub fn new(entries: u32) -> io::Result<Self> {
        let entries = entries.max(2);
        #[cfg(target_os = "linux")]
        {
            match IoUringDriver::new(entries) {
                Ok(drv) => Ok(Self {
                    driver: RingDriver::IoUring(drv),
                    buffered_cqes: VecDeque::new(),
                }),
                Err(err) if is_io_uring_unavailable_err(&err) => {
                    let drv = EpollDriver::new(entries)?;
                    Ok(Self {
                        driver: RingDriver::Epoll(drv),
                        buffered_cqes: VecDeque::new(),
                    })
                }
                Err(err) => Err(err),
            }
        }
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        {
            let drv = KqueueDriver::new(entries)?;
            Ok(Self {
                driver: RingDriver::Kqueue(drv),
                buffered_cqes: VecDeque::new(),
            })
        }
        #[cfg(not(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd"
        )))]
        {
            let _ = entries;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "CompletionRing requires Linux io_uring/epoll or macOS/BSD kqueue; use noesis::sync_os::windows_iocp on Windows",
            ))
        }
    }

    /// Explicitly constructs a Linux `epoll` fallback completion ring (for testing
    /// parity between `IoUring` and `EpollFallback` on hosts where `io_uring` is enabled).
    #[cfg(target_os = "linux")]
    pub fn new_epoll_fallback(entries: u32) -> io::Result<Self> {
        let drv = EpollDriver::new(entries.max(2))?;
        Ok(Self {
            driver: RingDriver::Epoll(drv),
            buffered_cqes: VecDeque::new(),
        })
    }

    /// Explicitly attempts to construct a native Linux `io_uring` ring without fallback.
    #[cfg(target_os = "linux")]
    pub fn new_io_uring(entries: u32) -> io::Result<Self> {
        let drv = IoUringDriver::new(entries.max(2))?;
        Ok(Self {
            driver: RingDriver::IoUring(drv),
            buffered_cqes: VecDeque::new(),
        })
    }

    /// Reports the active OS completion-ring backend honestly.
    pub fn backend_kind(&self) -> BackendKind {
        match &self.driver {
            #[cfg(target_os = "linux")]
            RingDriver::IoUring(_) => BackendKind::IoUring,
            #[cfg(target_os = "linux")]
            RingDriver::Epoll(_) => BackendKind::EpollFallback,
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            ))]
            RingDriver::Kqueue(_) => BackendKind::Kqueue,
            #[cfg(not(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            )))]
            RingDriver::Unsupported => BackendKind::EpollFallback,
        }
    }

    /// Configured queue capacity (number of concurrent submission slots).
    pub fn capacity(&self) -> u32 {
        match &self.driver {
            #[cfg(target_os = "linux")]
            RingDriver::IoUring(d) => d.capacity(),
            #[cfg(target_os = "linux")]
            RingDriver::Epoll(d) => d.capacity(),
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            ))]
            RingDriver::Kqueue(d) => d.capacity(),
            #[cfg(not(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            )))]
            RingDriver::Unsupported => 0,
        }
    }

    /// Number of operations currently in flight inside the driver (plus any buffered CQEs).
    pub fn in_flight(&self) -> usize {
        let drv: usize = match &self.driver {
            #[cfg(target_os = "linux")]
            RingDriver::IoUring(d) => d.in_flight(),
            #[cfg(target_os = "linux")]
            RingDriver::Epoll(d) => d.in_flight(),
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            ))]
            RingDriver::Kqueue(d) => d.in_flight(),
            #[cfg(not(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            )))]
            RingDriver::Unsupported => 0,
        };
        drv + self.buffered_cqes.len()
    }

    /// Queues a submission entry onto the ring (moving any `OwnedBuf` into kernel custody).
    pub fn submit(&mut self, sqe: Sqe) -> io::Result<()> {
        match &mut self.driver {
            #[cfg(target_os = "linux")]
            RingDriver::IoUring(d) => d.submit(sqe),
            #[cfg(target_os = "linux")]
            RingDriver::Epoll(d) => d.submit(sqe),
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            ))]
            RingDriver::Kqueue(d) => d.submit(sqe),
            #[cfg(not(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            )))]
            RingDriver::Unsupported => {
                let _ = sqe;
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "CompletionRing is not supported on this OS",
                ))
            }
        }
    }

    /// Queues a `Nop` operation.
    pub fn submit_nop(&mut self, user_data: u64) -> io::Result<()> {
        self.submit(Sqe::nop(user_data))
    }

    /// Moves `buf` into the ring for an asynchronous read on `fd`.
    pub fn submit_read(
        &mut self,
        user_data: u64,
        fd: i32,
        buf: OwnedBuf,
        offset: Option<u64>,
    ) -> io::Result<()> {
        self.submit(Sqe::read(user_data, fd, buf, offset))
    }

    /// Moves `buf` into the ring for an asynchronous write on `fd`.
    pub fn submit_write(
        &mut self,
        user_data: u64,
        fd: i32,
        buf: OwnedBuf,
        offset: Option<u64>,
    ) -> io::Result<()> {
        self.submit(Sqe::write(user_data, fd, buf, offset))
    }

    /// Queues an asynchronous `Accept` on `listener_fd`.
    pub fn submit_accept(&mut self, user_data: u64, listener_fd: i32) -> io::Result<()> {
        self.submit(Sqe::accept(user_data, listener_fd))
    }

    /// Queues a relative monotonic timeout of `duration_ms` milliseconds.
    pub fn submit_timeout_ms(&mut self, user_data: u64, duration_ms: u64) -> io::Result<()> {
        self.submit(Sqe::timeout_ms(user_data, duration_ms))
    }

    /// Queues a one-shot readability poll (`POLLIN`) on `fd`.
    pub fn submit_poll_readable(&mut self, user_data: u64, fd: i32) -> io::Result<()> {
        self.submit(Sqe::poll_readable(user_data, fd))
    }

    /// Flushes all queued SQEs to the OS and waits until at least `min_complete` CQEs are ready.
    ///
    /// Passing `min_complete == 0` submits queued SQEs and polls non-blockingly.
    pub fn submit_and_wait(&mut self, min_complete: usize) -> io::Result<usize> {
        let already = self.buffered_cqes.len();
        let need_from_driver = min_complete.saturating_sub(already);
        let ready: usize = match &mut self.driver {
            #[cfg(target_os = "linux")]
            RingDriver::IoUring(d) => d.submit_and_wait(need_from_driver)?,
            #[cfg(target_os = "linux")]
            RingDriver::Epoll(d) => d.submit_and_wait(need_from_driver)?,
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            ))]
            RingDriver::Kqueue(d) => d.submit_and_wait(need_from_driver)?,
            #[cfg(not(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            )))]
            RingDriver::Unsupported => {
                let _ = need_from_driver;
                0
            }
        };
        Ok(already + ready)
    }

    /// Drains all currently ready CQEs into `out`, returning the number of entries appended.
    pub fn drain_cqes(&mut self, out: &mut Vec<Cqe>) -> usize {
        let mut count = 0;
        while let Some(cqe) = self.buffered_cqes.pop_front() {
            out.push(cqe);
            count += 1;
        }
        let from_drv: usize = match &mut self.driver {
            #[cfg(target_os = "linux")]
            RingDriver::IoUring(d) => d.drain_cqes(out),
            #[cfg(target_os = "linux")]
            RingDriver::Epoll(d) => d.drain_cqes(out),
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            ))]
            RingDriver::Kqueue(d) => d.drain_cqes(out),
            #[cfg(not(any(
                target_os = "linux",
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "netbsd"
            )))]
            RingDriver::Unsupported => {
                let _ = out;
                0
            }
        };
        count + from_drv
    }

    /// Submits queued SQEs non-blockingly and drains all ready CQEs into `out`.
    pub fn poll_cqes(&mut self, out: &mut Vec<Cqe>) -> io::Result<usize> {
        self.submit_and_wait(0)?;
        Ok(self.drain_cqes(out))
    }

    /// Submits queued SQEs, waits for at least one completion, and pops a single [`Cqe`].
    pub fn wait_one(&mut self) -> io::Result<Cqe> {
        if let Some(cqe) = self.buffered_cqes.pop_front() {
            return Ok(cqe);
        }
        self.submit_and_wait(1)?;
        let mut batch = Vec::new();
        self.drain_cqes(&mut batch);
        let mut iter = batch.into_iter();
        let first = iter.next().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "submit_and_wait(1) returned without any completion entry",
            )
        })?;
        self.buffered_cqes.extend(iter);
        Ok(first)
    }
}
