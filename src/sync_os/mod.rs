//! Cross-Platform OS Completeness: Synchronization Primitives, Lock-Free MPMC Channels,
//! Dynamic Thread-Local Storage, Process/Env/Path/Signal/Timer Utilities, and Windows
//! `IOCP` + MSVC x64/ARM64 ABI Support (`M6/PR-7`).
//!
//! Built with **zero external Cargo dependencies**:
//! - [`sync`]: Futex-backed [`NoesisMutex<T>`], writer-fair [`NoesisRwLock<T>`], reusable
//!   generation-counted [`NoesisBarrier`], [`NoesisOnce`], and thread-safe [`OnceCell<T>`].
//! - [`channel`]: Lock-free Vyukov sequence-numbered [`BoundedChannel<T>`] and MPMC
//!   [`UnboundedChannel<T>`] with try/blocking/timeout APIs and clean disconnect draining.
//! - [`tls`]: Dynamic [`TlsKey<T>`] with guaranteed per-thread drop on thread exit, plus
//!   [`ThreadArena`] / [`ThreadArenaRegistry`] scoped bump arenas.
//! - [`process`]: [`ProcessCommand`] builder with deadlock-free stdin piping, stdout/stderr
//!   capture, custom env & working directory, and exit code / POSIX signal reporting.
//! - [`env_path`]: [`EnvView`] process environment/args inspector and full POSIX + Windows
//!   [`NoesisPath`] parser/normalizer (`C:\`, UNC `\\server\share`, verbatim/device prefixes,
//!   `.`/`..` resolution, `join`, `relative_to`, extensions, and flavor conversion).
//! - [`signal_timer`]: Async-signal-safe POSIX [`SignalFlag`] / [`SignalGuard`] with RAII
//!   handler restoration, plus [`MonotonicInstant`], [`MonotonicTimer`], [`WallClock`],
//!   [`WallTimestamp`], and hashed [`TimerWheel`].
//! - [`windows_iocp`]: Exact Win32 `OVERLAPPED`/`OVERLAPPED_ENTRY` layouts, portable
//!   [`IocpQueue`] zero-copy [`OwnedBuf`](crate::io_pal::OwnedBuf) state machine, native
//!   `#[cfg(windows)]` IOCP driver, and [`MsvcX64Abi`] / [`MsvcAarch64Abi`] calling-convention
//!   & struct return classifiers.

pub mod channel;
pub mod env_path;
pub mod process;
pub mod signal_timer;
pub mod sync;
pub mod tls;
pub mod windows_iocp;

pub use channel::{
    bounded_channel, unbounded_channel, BoundedChannel, BoundedReceiver, BoundedSender, RecvError,
    RecvTimeoutError, SendError, SendTimeoutError, TryRecvError, TrySendError, UnboundedChannel,
    UnboundedReceiver, UnboundedSender,
};
pub use env_path::{EnvView, NoesisPath, PathComponent, PathFlavor, PathPrefix};
pub use process::{ExitStatusInfo, ProcessChild, ProcessCommand, ProcessOutput, StdioMode};
pub use signal_timer::{
    active_signal_guard_count, raise_signal, FiredTimer, Instant, MonotonicInstant, MonotonicTimer,
    SignalFlag, SignalGuard, SignalKind, TimerId, TimerWheel, WallClock, WallTimestamp,
};
pub use sync::{
    using_native_futex, BarrierWaitResult, MutexGuard, NoesisBarrier, NoesisMutex, NoesisOnce,
    NoesisRwLock, OnceCell, RwLockReadGuard, RwLockWriteGuard,
};
pub use tls::{ArenaScopeGuard, ThreadArena, ThreadArenaRegistry, TlsKey};
pub use windows_iocp::{
    win32_error_to_posix_errno, win32_errors, AbiArgDesc, CompletionPacket, IocpError, IocpOp,
    IocpOverlappedSlot, IocpQueue, IocpSubmissionTicket, MsvcAarch64Abi, MsvcAbiClass, MsvcArch,
    MsvcCallPlan, MsvcResAbiInfo, MsvcX64Abi, Overlapped, OverlappedEntry,
};
