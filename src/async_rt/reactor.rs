//! Cross-Platform OS Async I/O Reactor, Work-Stealing `spawn_blocking` Thread Pool,
//! and C-ABI `libnoesis_rt` Runtime Exports.
//!
//! Zero external Cargo dependencies:
//! - Linux (`#[cfg(target_os = "linux")]`): native `epoll_create1` / `epoll_ctl` / `epoll_wait`
//!   syscall FFI + `io_uring` kernel support probe (`SYS_io_uring_setup`).
//! - macOS (`#[cfg(target_os = "macos")]`): native `kqueue` / `kevent` FFI.
//! - Windows (`#[cfg(target_os = "windows")]`) & fallback: portable IOCP / non-blocking poll
//!   reactor implementation.
//! - [`WorkStealingPool`]: multi-worker per-thread deque work-stealing pool for `spawn_blocking`
//!   so blocking jobs never starve the async reactor.
//! - `libnoesis_rt` C-ABI hooks: [`noesis_rt_new`], [`noesis_rt_backend_kind`],
//!   [`noesis_rt_spawn_blocking_sum`], [`noesis_rt_free`].

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::fmt;
use std::io;
use std::net::TcpStream;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::async_rt::coro::{
    AwaitResolution, CompiledCoro, CoroExecutor, CoroLowerError, CoroRunResult,
};

/// Active OS async reactor backend identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ReactorBackend {
    /// Linux `epoll` active (`io_uring` unavailable or restricted by seccomp).
    Epoll = 1,
    /// Linux `epoll` active AND kernel `io_uring` syscall probe succeeded.
    IoUringReady = 2,
    /// macOS / BSD `kqueue` / `kevent` native reactor.
    Kqueue = 3,
    /// Windows IOCP / portable poll reactor.
    Iocp = 4,
}

/// Result of probing Linux `io_uring` kernel capability (`SYS_io_uring_setup`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoUringProbe {
    pub supported: bool,
    pub features: u32,
    pub errno: Option<i32>,
}

/// Event surfaced by [`AsyncRuntime::poll_once`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReactorEvent {
    pub token: u64,
    pub readable: bool,
    pub writable: bool,
    pub closed: bool,
    pub is_timer: bool,
}

// =============================================================================
// Linux Native `epoll` + `io_uring` Capability Probe
// =============================================================================

#[cfg(target_os = "linux")]
mod os_backend {
    use std::ffi::{c_int, c_long, c_uint};
    use std::io;
    use std::mem::size_of;
    use std::net::TcpStream;
    use std::os::fd::{AsRawFd, RawFd};
    use std::ptr;
    use std::time::Duration;

    use super::{IoUringProbe, ReactorBackend, ReactorEvent};

    // Linux x86_64 & aarch64 syscall number for io_uring_setup.
    const SYS_IO_URING_SETUP: c_long = 425;

    const EPOLL_CLOEXEC: c_int = 0x80000;
    const EPOLL_CTL_ADD: c_int = 1;
    const EPOLL_CTL_DEL: c_int = 2;
    const EPOLL_CTL_MOD: c_int = 3;

    const EPOLLIN: u32 = 0x001;
    const EPOLLOUT: u32 = 0x004;
    const EPOLLERR: u32 = 0x008;
    const EPOLLHUP: u32 = 0x010;
    const EPOLLRDHUP: u32 = 0x2000;

    const EINTR: i32 = 4;
    const EEXIST: i32 = 17;

    #[cfg(target_arch = "x86_64")]
    #[repr(C, packed)]
    #[derive(Clone, Copy, Default)]
    struct EpollEvent {
        events: u32,
        data: u64,
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct EpollEvent {
        events: u32,
        data: u64,
    }

    #[cfg(target_arch = "x86_64")]
    const _: () = {
        assert!(size_of::<EpollEvent>() == 12);
    };

    #[cfg(not(target_arch = "x86_64"))]
    const _: () = {
        assert!(size_of::<EpollEvent>() == 16);
    };

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoRingOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringProbeParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoRingOffsets,
        cq_off: IoRingOffsets,
    }

    const _: () = {
        assert!(size_of::<IoUringProbeParams>() == 120);
    };

    unsafe extern "C" {
        fn epoll_create1(flags: c_int) -> c_int;
        fn epoll_ctl(epfd: c_int, op: c_int, fd: c_int, event: *mut EpollEvent) -> c_int;
        fn epoll_wait(
            epfd: c_int,
            events: *mut EpollEvent,
            maxevents: c_int,
            timeout: c_int,
        ) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn syscall(num: c_long, ...) -> c_long;
    }

    pub fn probe_io_uring() -> IoUringProbe {
        let mut params = IoUringProbeParams::default();
        // SAFETY: `params` is a valid zero-initialized 120-byte `io_uring_params` struct.
        let ret = unsafe {
            syscall(
                SYS_IO_URING_SETUP,
                2 as c_uint,
                &mut params as *mut IoUringProbeParams,
            )
        };
        if ret >= 0 {
            // SAFETY: `ret` is a freshly opened kernel io_uring fd owned exclusively by this probe.
            unsafe {
                close(ret as c_int);
            }
            IoUringProbe {
                supported: true,
                features: params.features,
                errno: None,
            }
        } else {
            let err = io::Error::last_os_error();
            IoUringProbe {
                supported: false,
                features: 0,
                errno: err.raw_os_error(),
            }
        }
    }

    pub struct OsReactor {
        epfd: RawFd,
        probe: IoUringProbe,
        backend: ReactorBackend,
    }

    impl OsReactor {
        pub fn new() -> io::Result<Self> {
            // SAFETY: `epoll_create1(EPOLL_CLOEXEC)` has no pointer arguments.
            let epfd = unsafe { epoll_create1(EPOLL_CLOEXEC) };
            if epfd < 0 {
                return Err(io::Error::last_os_error());
            }
            let probe = probe_io_uring();
            let backend = if probe.supported {
                ReactorBackend::IoUringReady
            } else {
                ReactorBackend::Epoll
            };
            Ok(Self {
                epfd,
                probe,
                backend,
            })
        }

        pub fn backend(&self) -> ReactorBackend {
            self.backend
        }

        pub fn io_uring_probe(&self) -> IoUringProbe {
            self.probe
        }

        pub fn register_tcp_readable(&mut self, stream: &TcpStream, token: u64) -> io::Result<()> {
            let fd = stream.as_raw_fd();
            let mut ev = EpollEvent {
                events: EPOLLIN | EPOLLRDHUP | EPOLLERR | EPOLLHUP,
                data: token,
            };
            // SAFETY: `self.epfd` is open, `fd` is owned by `stream`, and `ev` is valid.
            let rc = unsafe { epoll_ctl(self.epfd, EPOLL_CTL_ADD, fd, &mut ev) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EEXIST) {
                    // SAFETY: Re-registering an existing fd with `EPOLL_CTL_MOD` is safe.
                    let rc2 = unsafe { epoll_ctl(self.epfd, EPOLL_CTL_MOD, fd, &mut ev) };
                    if rc2 < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    return Ok(());
                }
                return Err(err);
            }
            Ok(())
        }

        pub fn deregister_tcp(&mut self, stream: &TcpStream) -> io::Result<()> {
            let fd = stream.as_raw_fd();
            // SAFETY: `self.epfd` is open; Linux ignores the event pointer for `EPOLL_CTL_DEL`.
            let rc = unsafe { epoll_ctl(self.epfd, EPOLL_CTL_DEL, fd, ptr::null_mut()) };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn poll_io(&mut self, timeout: Duration) -> io::Result<Vec<ReactorEvent>> {
            let timeout_ms: c_int = timeout.as_millis().min(i32::MAX as u128) as c_int;
            let mut buf = [EpollEvent::default(); 64];
            loop {
                // SAFETY: `buf` has capacity 64 and `self.epfd` is a valid epoll fd.
                let n = unsafe {
                    epoll_wait(self.epfd, buf.as_mut_ptr(), buf.len() as c_int, timeout_ms)
                };
                if n < 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return Err(err);
                }
                let count = n as usize;
                let mut out = Vec::with_capacity(count);
                for ev in &buf[..count] {
                    // Copy fields from potentially packed struct cleanly.
                    let flags = ev.events;
                    let token = ev.data;
                    out.push(ReactorEvent {
                        token,
                        readable: (flags & (EPOLLIN | EPOLLRDHUP | EPOLLHUP)) != 0,
                        writable: (flags & EPOLLOUT) != 0,
                        closed: (flags & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) != 0,
                        is_timer: false,
                    });
                }
                return Ok(out);
            }
        }
    }

    impl Drop for OsReactor {
        fn drop(&mut self) {
            if self.epfd >= 0 {
                // SAFETY: `self.epfd` is uniquely owned by `OsReactor`.
                unsafe {
                    close(self.epfd);
                }
            }
        }
    }
}

// =============================================================================
// macOS Native `kqueue` / `kevent` Reactor
// =============================================================================

#[cfg(target_os = "macos")]
mod os_backend {
    use std::ffi::c_int;
    use std::io;
    use std::net::TcpStream;
    use std::os::fd::{AsRawFd, RawFd};
    use std::ptr;
    use std::time::Duration;

    use crate::io_pal::kqueue::KqueueEvent;

    use super::{IoUringProbe, ReactorBackend, ReactorEvent};

    const EVFILT_READ: i16 = -1;
    const EVFILT_WRITE: i16 = -2;
    const EV_ADD: u16 = 0x0001;
    const EV_DELETE: u16 = 0x0002;
    const EV_ENABLE: u16 = 0x0004;
    const EV_ERROR: u16 = 0x4000;
    const EV_EOF: u16 = 0x8000;
    const EINTR: i32 = 4;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    unsafe extern "C" {
        fn kqueue() -> c_int;
        fn kevent(
            kq: c_int,
            changelist: *const KqueueEvent,
            nchanges: c_int,
            eventlist: *mut KqueueEvent,
            nevents: c_int,
            timeout: *const Timespec,
        ) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    pub struct OsReactor {
        kq: RawFd,
    }

    impl OsReactor {
        pub fn new() -> io::Result<Self> {
            // SAFETY: `kqueue()` takes no arguments.
            let kq = unsafe { kqueue() };
            if kq < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { kq })
        }

        pub fn backend(&self) -> ReactorBackend {
            ReactorBackend::Kqueue
        }

        pub fn io_uring_probe(&self) -> IoUringProbe {
            IoUringProbe {
                supported: false,
                features: 0,
                errno: None,
            }
        }

        pub fn register_tcp_readable(&mut self, stream: &TcpStream, token: u64) -> io::Result<()> {
            let change = KqueueEvent {
                ident: stream.as_raw_fd() as usize,
                filter: EVFILT_READ,
                flags: EV_ADD | EV_ENABLE,
                fflags: 0,
                data: 0,
                udata: token as usize,
            };
            // SAFETY: `self.kq` is open and `change` points to 1 valid `KqueueEvent`.
            let rc = unsafe { kevent(self.kq, &change, 1, ptr::null_mut(), 0, ptr::null()) };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn deregister_tcp(&mut self, stream: &TcpStream) -> io::Result<()> {
            let change = KqueueEvent {
                ident: stream.as_raw_fd() as usize,
                filter: EVFILT_READ,
                flags: EV_DELETE,
                fflags: 0,
                data: 0,
                udata: 0,
            };
            // SAFETY: `self.kq` is open and `change` points to 1 valid `KqueueEvent`.
            let rc = unsafe { kevent(self.kq, &change, 1, ptr::null_mut(), 0, ptr::null()) };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn poll_io(&mut self, timeout: Duration) -> io::Result<Vec<ReactorEvent>> {
            let ts = Timespec {
                tv_sec: timeout.as_secs() as i64,
                tv_nsec: timeout.subsec_nanos() as i64,
            };
            let mut buf = [KqueueEvent::default(); 64];
            loop {
                // SAFETY: `buf` has capacity 64 and `self.kq` is valid.
                let n = unsafe {
                    kevent(
                        self.kq,
                        ptr::null(),
                        0,
                        buf.as_mut_ptr(),
                        buf.len() as c_int,
                        &ts,
                    )
                };
                if n < 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return Err(err);
                }
                let count = n as usize;
                let mut out = Vec::with_capacity(count);
                for ev in &buf[..count] {
                    out.push(ReactorEvent {
                        token: ev.udata as u64,
                        readable: ev.filter == EVFILT_READ,
                        writable: ev.filter == EVFILT_WRITE,
                        closed: (ev.flags & (EV_EOF | EV_ERROR)) != 0,
                        is_timer: false,
                    });
                }
                return Ok(out);
            }
        }
    }

    impl Drop for OsReactor {
        fn drop(&mut self) {
            if self.kq >= 0 {
                // SAFETY: `self.kq` is uniquely owned by `OsReactor`.
                unsafe {
                    close(self.kq);
                }
            }
        }
    }
}

// =============================================================================
// Windows IOCP / Portable Poll Reactor Shim
// =============================================================================

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod os_backend {
    use std::collections::HashMap;
    use std::io;
    use std::net::TcpStream;
    #[cfg(windows)]
    use std::os::windows::io::AsRawSocket;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{IoUringProbe, ReactorBackend, ReactorEvent};

    struct RegisteredSocket {
        token: u64,
        handle: TcpStream,
    }

    pub struct OsReactor {
        sockets: HashMap<u64, RegisteredSocket>,
        #[cfg(not(windows))]
        next_key: u64,
    }

    impl OsReactor {
        pub fn new() -> io::Result<Self> {
            Ok(Self {
                sockets: HashMap::new(),
                #[cfg(not(windows))]
                next_key: 1,
            })
        }

        pub fn backend(&self) -> ReactorBackend {
            ReactorBackend::Iocp
        }

        pub fn io_uring_probe(&self) -> IoUringProbe {
            IoUringProbe {
                supported: false,
                features: 0,
                errno: None,
            }
        }

        fn socket_key(&mut self, stream: &TcpStream) -> u64 {
            #[cfg(windows)]
            {
                stream.as_raw_socket()
            }
            #[cfg(not(windows))]
            {
                let _ = stream;
                let k = self.next_key;
                self.next_key += 1;
                k
            }
        }

        pub fn register_tcp_readable(&mut self, stream: &TcpStream, token: u64) -> io::Result<()> {
            let cloned = stream.try_clone()?;
            cloned.set_nonblocking(true)?;
            let key = self.socket_key(stream);
            self.sockets.insert(
                key,
                RegisteredSocket {
                    token,
                    handle: cloned,
                },
            );
            Ok(())
        }

        pub fn deregister_tcp(&mut self, stream: &TcpStream) -> io::Result<()> {
            #[cfg(windows)]
            {
                let key = stream.as_raw_socket();
                self.sockets.remove(&key);
            }
            #[cfg(not(windows))]
            {
                let _ = stream;
                self.sockets.clear();
            }
            Ok(())
        }

        pub fn poll_io(&mut self, timeout: Duration) -> io::Result<Vec<ReactorEvent>> {
            let deadline = Instant::now() + timeout;
            let mut peek_buf = [0u8; 1];
            loop {
                let mut ready = Vec::new();
                for entry in self.sockets.values() {
                    match entry.handle.peek(&mut peek_buf) {
                        Ok(0) => ready.push(ReactorEvent {
                            token: entry.token,
                            readable: true,
                            writable: false,
                            closed: true,
                            is_timer: false,
                        }),
                        Ok(_) => ready.push(ReactorEvent {
                            token: entry.token,
                            readable: true,
                            writable: false,
                            closed: false,
                            is_timer: false,
                        }),
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                        Err(_) => ready.push(ReactorEvent {
                            token: entry.token,
                            readable: true,
                            writable: false,
                            closed: true,
                            is_timer: false,
                        }),
                    }
                }
                if !ready.is_empty() || Instant::now() >= deadline {
                    return Ok(ready);
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                thread::sleep(rem.min(Duration::from_millis(1)));
            }
        }
    }
}

// =============================================================================
// Work-Stealing `spawn_blocking` Thread Pool
// =============================================================================

type BlockingJob = Box<dyn FnOnce(&AtomicU64) + Send + 'static>;

/// Error returned if a `spawn_blocking` task panics before producing a result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockingJoinError {
    pub message: String,
}

impl fmt::Display for BlockingJoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "blocking task failed: {}", self.message)
    }
}

impl std::error::Error for BlockingJoinError {}

struct TaskSlot<R> {
    state: Mutex<Option<Result<R, BlockingJoinError>>>,
    cv: Condvar,
}

/// Handle to a job submitted to [`WorkStealingPool::spawn_blocking`].
pub struct BlockingTask<R> {
    slot: Arc<TaskSlot<R>>,
}

impl<R> BlockingTask<R> {
    /// Blocks the caller until this job finishes and its completion has been counted.
    pub fn join(self) -> Result<R, BlockingJoinError> {
        let mut guard = self.slot.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            guard = self.slot.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.take().expect("task state populated before notify")
    }

    /// Non-blocking poll for task completion. A returned outcome is already counted.
    pub fn try_join(&self) -> Option<Result<R, BlockingJoinError>> {
        let mut guard = self.slot.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.take()
    }
}

/// Telemetry counters for [`WorkStealingPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub workers: usize,
    pub submitted: u64,
    /// Terminal jobs, including caught panics and jobs whose handles were discarded.
    pub completed: u64,
    pub steals: u64,
}

#[cfg(test)]
struct AfterJobTestHook {
    reached: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
}

struct PoolShared {
    #[cfg(test)]
    after_job: Mutex<Option<AfterJobTestHook>>,
    deques: Vec<Mutex<VecDeque<BlockingJob>>>,
    pending_jobs: AtomicUsize,
    wake_lock: Mutex<u64>,
    wake_cv: Condvar,
    shutdown: AtomicBool,
    next_worker: AtomicUsize,
    submitted: AtomicU64,
    completed: AtomicU64,
    steals: AtomicU64,
}

impl PoolShared {
    fn try_pop_local(&self, worker_id: usize) -> Option<BlockingJob> {
        let mut dq = self.deques[worker_id]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // LIFO pop on local worker for cache locality.
        dq.pop_back()
    }

    fn try_steal(&self, thief_id: usize) -> Option<BlockingJob> {
        let n = self.deques.len();
        for offset in 1..n {
            let victim = (thief_id + offset) % n;
            let mut dq = self.deques[victim]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // FIFO steal from opposite end of victim deque.
            if let Some(job) = dq.pop_front() {
                self.steals.fetch_add(1, Ordering::Relaxed);
                return Some(job);
            }
        }
        None
    }
}

/// Multi-worker work-stealing thread pool dedicated to `spawn_blocking` tasks so
/// blocking operations never starve the OS async I/O reactor.
pub struct WorkStealingPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl WorkStealingPool {
    /// Creates a new work-stealing thread pool with `num_workers` OS threads (clamped to `>= 1`).
    pub fn new(num_workers: usize) -> Self {
        let count = num_workers.max(1);
        let mut deques = Vec::with_capacity(count);
        for _ in 0..count {
            deques.push(Mutex::new(VecDeque::new()));
        }
        let shared = Arc::new(PoolShared {
            #[cfg(test)]
            after_job: Mutex::new(None),
            deques,
            pending_jobs: AtomicUsize::new(0),
            wake_lock: Mutex::new(0),
            wake_cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            next_worker: AtomicUsize::new(0),
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            steals: AtomicU64::new(0),
        });

        let mut workers = Vec::with_capacity(count);
        for worker_id in 0..count {
            let s = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("noesis-rt-worker-{worker_id}"))
                .spawn(move || worker_loop(worker_id, &s))
                .expect("spawn work-stealing worker thread");
            workers.push(handle);
        }

        Self { shared, workers }
    }

    /// Creates a pool sized to available hardware parallelism (clamped to `2..=16`).
    pub fn with_default_workers() -> Self {
        let default_n = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 16);
        Self::new(default_n)
    }

    /// Submits a blocking closure to the work-stealing pool and returns its join handle.
    pub fn spawn_blocking<F, R>(&self, f: F) -> BlockingTask<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let slot = Arc::new(TaskSlot {
            state: Mutex::new(None),
            cv: Condvar::new(),
        });
        let slot_for_job = Arc::clone(&slot);
        let job: BlockingJob = Box::new(move |completed| {
            let outcome = match panic::catch_unwind(AssertUnwindSafe(f)) {
                Ok(val) => Ok(val),
                Err(_) => Err(BlockingJoinError {
                    message: "blocking closure panicked".to_string(),
                }),
            };
            let mut guard = slot_for_job.state.lock().unwrap_or_else(|e| e.into_inner());
            // Count the terminal outcome before releasing the slot to join/try_join.
            // The slot mutex publishes both the result and this increment to its observer;
            // no separate ordering guarantee across telemetry fields is needed.
            completed.fetch_add(1, Ordering::Relaxed);
            *guard = Some(outcome);
            slot_for_job.cv.notify_all();
        });

        let target =
            self.shared.next_worker.fetch_add(1, Ordering::Relaxed) % self.shared.deques.len();
        {
            let mut dq = self.shared.deques[target]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            dq.push_back(job);
        }
        self.shared.submitted.fetch_add(1, Ordering::Relaxed);
        self.shared.pending_jobs.fetch_add(1, Ordering::SeqCst);

        // Lock wake_lock strictly after releasing deque lock -> zero deadlock, zero lost wakeups.
        let mut epoch = self
            .shared
            .wake_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *epoch = epoch.wrapping_add(1);
        self.shared.wake_cv.notify_one();

        BlockingTask { slot }
    }

    /// Returns telemetry counters for this pool; fields are not one atomic snapshot.
    pub fn stats(&self) -> PoolStats {
        PoolStats {
            workers: self.shared.deques.len(),
            submitted: self.shared.submitted.load(Ordering::Relaxed),
            completed: self.shared.completed.load(Ordering::Relaxed),
            steals: self.shared.steals.load(Ordering::Relaxed),
        }
    }
}

impl Drop for WorkStealingPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let mut epoch = self
                .shared
                .wake_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *epoch = epoch.wrapping_add(1);
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(worker_id: usize, shared: &PoolShared) {
    loop {
        if let Some(job) = shared
            .try_pop_local(worker_id)
            .or_else(|| shared.try_steal(worker_id))
        {
            shared.pending_jobs.fetch_sub(1, Ordering::SeqCst);
            job(&shared.completed);
            #[cfg(test)]
            {
                // Pause after the job has returned, before the worker's next action.
                // Tests can observe its published outcome at this exact boundary.
                let hook = shared
                    .after_job
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                if let Some(hook) = hook {
                    let _ = hook.reached.send(());
                    let _ = hook.release.recv();
                }
            }
            continue;
        }

        let guard = shared.wake_lock.lock().unwrap_or_else(|e| e.into_inner());
        if shared.pending_jobs.load(Ordering::SeqCst) > 0 {
            continue;
        }
        if shared.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let _guard = shared
            .wake_cv
            .wait(guard)
            .unwrap_or_else(|e| e.into_inner());
    }
}

// =============================================================================
// Unified Cross-Platform `AsyncRuntime`
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TimerEntry {
    deadline: Instant,
    token: u64,
}

/// Cross-platform Noesis async runtime combining the native OS readiness reactor
/// (`epoll` / `io_uring` probe / `kqueue` / `IOCP`), monotonic timer wheel,
/// work-stealing `spawn_blocking` thread pool, and Zero-`Pin` JIT coroutine executor.
pub struct AsyncRuntime {
    reactor: Mutex<os_backend::OsReactor>,
    timers: Mutex<BinaryHeap<Reverse<TimerEntry>>>,
    blocking_pool: WorkStealingPool,
    next_token: AtomicU64,
}

impl AsyncRuntime {
    /// Creates an [`AsyncRuntime`] with default work-stealing worker count.
    pub fn new() -> io::Result<Self> {
        let reactor = os_backend::OsReactor::new()?;
        Ok(Self {
            reactor: Mutex::new(reactor),
            timers: Mutex::new(BinaryHeap::new()),
            blocking_pool: WorkStealingPool::with_default_workers(),
            next_token: AtomicU64::new(1),
        })
    }

    /// Creates an [`AsyncRuntime`] with an explicit number of `spawn_blocking` workers.
    pub fn with_workers(workers: usize) -> io::Result<Self> {
        let reactor = os_backend::OsReactor::new()?;
        Ok(Self {
            reactor: Mutex::new(reactor),
            timers: Mutex::new(BinaryHeap::new()),
            blocking_pool: WorkStealingPool::new(workers),
            next_token: AtomicU64::new(1),
        })
    }

    /// Reports the active OS reactor backend.
    pub fn backend(&self) -> ReactorBackend {
        self.reactor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backend()
    }

    /// Returns the Linux `io_uring` capability probe result (always unsupported on non-Linux).
    pub fn io_uring_probe(&self) -> IoUringProbe {
        self.reactor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .io_uring_probe()
    }

    /// Registers a `TcpStream` for readable readiness notifications and returns its event token.
    pub fn register_readable(&self, stream: &TcpStream) -> io::Result<u64> {
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        self.reactor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .register_tcp_readable(stream, token)?;
        Ok(token)
    }

    /// Deregisters a previously registered `TcpStream` from the OS reactor.
    pub fn deregister_tcp(&self, stream: &TcpStream) -> io::Result<()> {
        self.reactor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deregister_tcp(stream)
    }

    /// Waits until `stream` becomes readable via the native OS reactor or `timeout` elapses.
    pub fn wait_readable(&self, stream: &TcpStream, timeout: Duration) -> io::Result<bool> {
        let token = self.register_readable(stream)?;
        let deadline = Instant::now() + timeout;
        let mut ready = false;
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            let events = self.poll_once(rem)?;
            if events.iter().any(|ev| ev.token == token && ev.readable) {
                ready = true;
                break;
            }
        }
        let _ = self.deregister_tcp(stream);
        Ok(ready)
    }

    /// Schedules a monotonic timer wakeup after `delay` and returns its event token.
    pub fn schedule_timer(&self, delay: Duration) -> u64 {
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        let deadline = Instant::now() + delay;
        self.timers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Reverse(TimerEntry { deadline, token }));
        token
    }

    /// Sleeps for `delay` by driving the OS reactor until the scheduled timer fires.
    pub fn sleep(&self, delay: Duration) -> io::Result<Duration> {
        let start = Instant::now();
        let token = self.schedule_timer(delay);
        loop {
            let events = self.poll_once(delay.saturating_add(Duration::from_millis(5)))?;
            if events.iter().any(|ev| ev.token == token && ev.is_timer) {
                return Ok(start.elapsed());
            }
        }
    }

    /// Polls both expired timers and OS I/O readiness up to `max_timeout`.
    pub fn poll_once(&self, max_timeout: Duration) -> io::Result<Vec<ReactorEvent>> {
        let mut events = self.drain_due_timers();
        if !events.is_empty() {
            // Drain any immediately ready I/O without blocking since timers already fired.
            let mut io_events = self
                .reactor
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .poll_io(Duration::ZERO)?;
            events.append(&mut io_events);
            return Ok(events);
        }

        let wait_timeout = {
            let timers = self.timers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(Reverse(next)) = timers.peek() {
                let until_next = next.deadline.saturating_duration_since(Instant::now());
                max_timeout.min(until_next)
            } else {
                max_timeout
            }
        };

        let mut io_events = self
            .reactor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .poll_io(wait_timeout)?;
        events.append(&mut io_events);
        events.extend(self.drain_due_timers());
        Ok(events)
    }

    /// Offloads a blocking closure to the multi-worker work-stealing thread pool.
    pub fn spawn_blocking<F, R>(&self, f: F) -> BlockingTask<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.blocking_pool.spawn_blocking(f)
    }

    /// Returns telemetry counters for the runtime's work-stealing blocking pool.
    pub fn pool_stats(&self) -> PoolStats {
        self.blocking_pool.stats()
    }

    /// Drives a JIT-compiled Zero-`Pin` coroutine using this runtime.
    pub fn block_on_coro<F>(
        &self,
        compiled: &CompiledCoro,
        args: &[i64],
        resolver: F,
    ) -> Result<CoroRunResult, CoroLowerError>
    where
        F: FnMut(i64, usize) -> AwaitResolution,
    {
        CoroExecutor::run_jit_coro(compiled, args, resolver)
    }

    fn drain_due_timers(&self) -> Vec<ReactorEvent> {
        let now = Instant::now();
        let mut timers = self.timers.lock().unwrap_or_else(|e| e.into_inner());
        let mut fired = Vec::new();
        while let Some(&Reverse(entry)) = timers.peek() {
            if entry.deadline <= now {
                timers.pop();
                fired.push(ReactorEvent {
                    token: entry.token,
                    readable: false,
                    writable: false,
                    closed: false,
                    is_timer: true,
                });
            } else {
                break;
            }
        }
        fired
    }
}

// =============================================================================
// C-ABI `libnoesis_rt` Runtime Exports
// =============================================================================

/// Opaque C-ABI handle for an [`AsyncRuntime`] managed by `libnoesis_rt`.
pub struct NoesisRtHandle {
    runtime: AsyncRuntime,
}

/// Allocates a new `libnoesis_rt` async runtime handle with `workers` blocking threads
/// (`0` selects default hardware parallelism). Returns null on OS reactor init failure.
#[no_mangle]
pub extern "C" fn noesis_rt_new(workers: u32) -> *mut NoesisRtHandle {
    let rt = if workers == 0 {
        AsyncRuntime::new()
    } else {
        AsyncRuntime::with_workers(workers as usize)
    };
    match rt {
        Ok(runtime) => Box::into_raw(Box::new(NoesisRtHandle { runtime })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Returns the active [`ReactorBackend`] numeric code (`1`=Epoll, `2`=IoUringReady,
/// `3`=Kqueue, `4`=Iocp), or `0` if `rt` is null.
///
/// # Safety
/// `rt` must be either null or a live handle returned by [`noesis_rt_new`].
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_backend_kind(rt: *const NoesisRtHandle) -> u32 {
    if rt.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `rt` is a valid live `NoesisRtHandle` pointer.
    let handle = unsafe { &*rt };
    handle.runtime.backend() as u32
}

/// Offloads a wrapping `i64` slice summation onto `rt`'s work-stealing `spawn_blocking` pool
/// and returns the result (`0` if `rt` is null or `len == 0` or `ptr` is null).
///
/// # Safety
/// `rt` must be null or a live handle returned by [`noesis_rt_new`], and if `len > 0`,
/// `ptr` must point to `len` readable `i64` elements for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_spawn_blocking_sum(
    rt: *const NoesisRtHandle,
    ptr: *const i64,
    len: usize,
) -> i64 {
    if rt.is_null() || len == 0 || ptr.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `rt` is live and `ptr..ptr+len` is readable for this call.
    let handle = unsafe { &*rt };
    let owned = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    handle
        .runtime
        .spawn_blocking(move || owned.into_iter().fold(0i64, i64::wrapping_add))
        .join()
        .unwrap_or(0)
}

/// Releases a `libnoesis_rt` handle created by [`noesis_rt_new`]. Safe no-op on null.
///
/// # Safety
/// `rt` must be null or a handle returned by [`noesis_rt_new`] that has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_free(rt: *mut NoesisRtHandle) {
    if !rt.is_null() {
        // SAFETY: Caller transfers exclusive ownership of the Box allocation back to Rust.
        unsafe {
            drop(Box::from_raw(rt));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{self, Receiver, Sender};

    // A watchdog for broken rendezvous, not part of the ordering assertion.
    const WATCHDOG: Duration = Duration::from_secs(10);

    struct AfterJobGate {
        reached: Receiver<()>,
        release: Sender<()>,
    }

    impl AfterJobGate {
        fn pause(pool: &WorkStealingPool) -> Self {
            let (reached, wait_reached) = mpsc::channel();
            let (release, wait_release) = mpsc::channel();
            *pool.shared.after_job.lock().unwrap() = Some(AfterJobTestHook {
                reached,
                release: wait_release,
            });
            // Declared after the pool in every test: unwinding drops the sender
            // first, so the paused worker can always exit before pool Drop joins.
            Self {
                reached: wait_reached,
                release,
            }
        }

        fn wait(&self) {
            self.reached
                .recv_timeout(WATCHDOG)
                .expect("worker must reach the post-job rendezvous");
        }

        fn release(self) {
            self.release.send(()).expect("release paused worker");
        }
    }

    fn join_with_watchdog<R: Send + 'static>(
        task: BlockingTask<R>,
    ) -> Result<R, BlockingJoinError> {
        let (tx, rx) = mpsc::channel();
        let joiner = thread::spawn(move || {
            let _ = tx.send(task.join());
        });
        let outcome = rx
            .recv_timeout(WATCHDOG)
            .expect("join must see the published result while worker is paused");
        joiner.join().expect("join observer must not panic");
        outcome
    }

    fn assert_single_completion(stats: PoolStats) {
        assert_eq!(stats.workers, 1);
        assert_eq!(stats.submitted, 1);
        assert_eq!(stats.completed, 1);
    }

    #[test]
    fn completion_visible_after_join() {
        let pool = WorkStealingPool::new(1);
        let gate = AfterJobGate::pause(&pool);
        let task = pool.spawn_blocking(|| 42);
        gate.wait();
        let outcome = join_with_watchdog(task);
        let stats = pool.stats();
        gate.release();

        assert_eq!(outcome, Ok(42));
        assert_single_completion(stats);
    }

    #[test]
    fn completion_visible_after_try_join() {
        let pool = WorkStealingPool::new(1);
        let gate = AfterJobGate::pause(&pool);
        let (finish, wait_finish) = mpsc::channel();
        let task = pool.spawn_blocking(move || {
            wait_finish
                .recv_timeout(WATCHDOG)
                .expect("test must release the closure");
            42
        });

        let before = task.try_join();
        finish.send(()).expect("allow job to finish");
        gate.wait();
        let outcome = task.try_join();
        let after = task.try_join();
        let stats = pool.stats();
        gate.release();

        assert_eq!(before, None);
        assert_eq!(outcome, Some(Ok(42)));
        assert_eq!(after, None);
        assert_single_completion(stats);
    }

    #[test]
    fn completion_visible_after_panicking_join() {
        let pool = WorkStealingPool::new(1);
        let gate = AfterJobGate::pause(&pool);
        let task = pool.spawn_blocking(|| -> i64 { panic!("intentional test panic") });
        gate.wait();
        let outcome = join_with_watchdog(task);
        let stats = pool.stats();
        gate.release();

        assert_eq!(
            outcome,
            Err(BlockingJoinError {
                message: "blocking closure panicked".to_string(),
            })
        );
        assert_single_completion(stats);
    }

    #[test]
    fn completion_without_join() {
        let pool = WorkStealingPool::new(1);
        let gate = AfterJobGate::pause(&pool);
        drop(pool.spawn_blocking(|| 42));
        gate.wait();
        let stats = pool.stats();
        gate.release();

        assert_single_completion(stats);
    }
}
