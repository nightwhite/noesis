//! OS Platform Abstraction Layer (PAL), Zero-Copy Completion-Ring Async I/O,
//! and Bounded Arena Coroutines.
//!
//! Provides a zero-external-dependency runtime stack for deterministic systems I/O:
//! - [`os`]: Minimal POSIX/Linux/BSD PAL (`OwnedFd`, `MmapRegion`, `clock_monotonic_ns`,
//!   `env_get`, non-blocking pipes, loopback TCP sockets, file I/O).
//! - [`owned_buf`]: Move-only aligned [`OwnedBuf`] modeling linear `own<u8>` handoff to
//!   kernel rings + static `!N2` async ownership verifier ([`verify_async_io_ownership`]).
//! - [`ring`]: Unified [`CompletionRing`] abstraction (`Sqe`, `Cqe`, `IoOp`, [`BackendKind`]).
//! - [`linux_uring`]: Native Linux `io_uring` raw syscall driver with seamless `epoll` fallback.
//! - [`kqueue`]: macOS/BSD `kqueue`/`kevent` driver and portable event translation contract.
//! - [`coroutine`]: Zero-`Pin`-hell bounded [`ArenaExecutor`] avoiding `Box<dyn Future>` heap boxing.

pub mod coroutine;
pub mod kqueue;
#[cfg(target_os = "linux")]
pub mod linux_uring;
pub mod os;
pub mod owned_buf;
pub mod ring;

pub use coroutine::{ArenaError, ArenaExecutor, ArenaStats, CoroCtx, CoroPoll, CoroTask, TaskId};
pub use os::{
    anon_mmap, clock_monotonic_ns, env_get, open_file, page_size, pipe_nonblock, pread_fd,
    pwrite_fd, read_fd, tcp_accept_nonblock, tcp_connect_loopback, tcp_listen_loopback, write_fd,
    MmapRegion, OpenMode, OwnedFd,
};
pub use owned_buf::{
    verify_async_io_ownership, AsyncOwnershipCert, AsyncOwnershipError, AsyncOwnershipViolation,
    OwnedBuf, CACHELINE_ALIGN,
};
pub use ring::{BackendKind, CompletionRing, Cqe, IoOp, Sqe};
