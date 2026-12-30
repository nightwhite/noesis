//! Zero-dependency OS synchronization primitives:
//! - [`NoesisMutex<T>`] & [`MutexGuard`]: Futex-backed mutual exclusion (Linux `SYS_futex`,
//!   condvar-table fallback elsewhere) with zero poisoning overhead.
//! - [`NoesisRwLock<T>`], [`RwLockReadGuard`], [`RwLockWriteGuard`]: Writer-fair multi-reader /
//!   exclusive-writer lock preventing writer starvation.
//! - [`NoesisBarrier`] & [`BarrierWaitResult`]: Reusable generation-counted thread barrier.
//! - [`NoesisOnce`] & [`OnceCell<T>`]: Thread-safe one-time initialization with futex parking.

use std::cell::UnsafeCell;
use std::fmt;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

// =============================================================================
// Portable Futex Backend (native SYS_futex on Linux, sharded Condvar fallback)
// =============================================================================

pub(crate) mod futex {
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    /// Returns `true` when this host uses native Linux `SYS_futex` syscalls.
    pub const fn is_native_futex() -> bool {
        cfg!(all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "x86",
                target_arch = "riscv64"
            )
        ))
    }

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "riscv64"
        )
    ))]
    mod imp {
        use std::ffi::{c_int, c_long};
        use std::io;
        use std::ptr;
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::time::{Duration, Instant};

        #[cfg(target_arch = "x86_64")]
        const SYS_FUTEX: c_long = 202;
        #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
        const SYS_FUTEX: c_long = 98;
        #[cfg(target_arch = "x86")]
        const SYS_FUTEX: c_long = 240;

        const FUTEX_WAIT_PRIVATE: c_int = 128;
        const FUTEX_WAKE_PRIVATE: c_int = 129;

        const EINTR: i32 = 4;
        const ETIMEDOUT: i32 = 110;

        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }

        unsafe extern "C" {
            fn syscall(num: c_long, ...) -> c_long;
        }

        /// Sleeps until `atom` changes from `expected`, a wake arrives, or `timeout` expires.
        ///
        /// Returns `false` only if `timeout` expired; returns `true` on wake, mismatch, or signal.
        pub fn wait(atom: &AtomicU32, expected: u32, timeout: Option<Duration>) -> bool {
            let deadline = timeout.map(|d| Instant::now() + d);
            loop {
                if atom.load(Ordering::Relaxed) != expected {
                    return true;
                }
                let ts_storage;
                let ts_ptr: *const Timespec = match deadline {
                    None => ptr::null(),
                    Some(end) => {
                        let now = Instant::now();
                        if now >= end {
                            return false;
                        }
                        let rem = end.duration_since(now);
                        ts_storage = Timespec {
                            tv_sec: rem.as_secs().min(i64::MAX as u64) as i64,
                            tv_nsec: rem.subsec_nanos() as i64,
                        };
                        &ts_storage as *const Timespec
                    }
                };
                let ret = unsafe {
                    syscall(
                        SYS_FUTEX,
                        atom as *const AtomicU32,
                        FUTEX_WAIT_PRIVATE,
                        expected,
                        ts_ptr,
                        ptr::null::<u32>(),
                        0u32,
                    )
                };
                if ret == 0 {
                    return true;
                }
                let errno = io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if errno == EINTR {
                    continue;
                }
                if errno == ETIMEDOUT {
                    return false;
                }
                // EAGAIN / EWOULDBLOCK means *atom != expected.
                return true;
            }
        }

        /// Wakes at most one waiter parked on `atom`.
        pub fn wake_one(atom: &AtomicU32) {
            unsafe {
                let _ = syscall(
                    SYS_FUTEX,
                    atom as *const AtomicU32,
                    FUTEX_WAKE_PRIVATE,
                    1u32,
                );
            }
        }

        /// Wakes all waiters parked on `atom`.
        pub fn wake_all(atom: &AtomicU32) {
            unsafe {
                let _ = syscall(
                    SYS_FUTEX,
                    atom as *const AtomicU32,
                    FUTEX_WAKE_PRIVATE,
                    i32::MAX as u32,
                );
            }
        }
    }

    #[cfg(not(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "x86",
            target_arch = "riscv64"
        )
    )))]
    mod imp {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::{Condvar, Mutex, OnceLock};
        use std::time::{Duration, Instant};

        const SHARD_COUNT: usize = 64;

        struct ParkingShard {
            lock: Mutex<()>,
            cvar: Condvar,
        }

        fn shard_for(atom: &AtomicU32) -> &'static ParkingShard {
            static TABLE: OnceLock<Vec<ParkingShard>> = OnceLock::new();
            let shards = TABLE.get_or_init(|| {
                (0..SHARD_COUNT)
                    .map(|_| ParkingShard {
                        lock: Mutex::new(()),
                        cvar: Condvar::new(),
                    })
                    .collect()
            });
            let addr = atom as *const AtomicU32 as usize;
            let idx = (addr.wrapping_mul(0x9e37_79b9) >> 4) & (SHARD_COUNT - 1);
            &shards[idx]
        }

        pub fn wait(atom: &AtomicU32, expected: u32, timeout: Option<Duration>) -> bool {
            let shard = shard_for(atom);
            let mut guard = shard.lock.lock().unwrap_or_else(|e| e.into_inner());
            if atom.load(Ordering::Acquire) != expected {
                return true;
            }
            match timeout {
                None => {
                    let _guard = shard.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                    true
                }
                Some(dur) => {
                    let deadline = Instant::now() + dur;
                    loop {
                        if atom.load(Ordering::Acquire) != expected {
                            return true;
                        }
                        let now = Instant::now();
                        if now >= deadline {
                            return false;
                        }
                        let (g, res) = shard
                            .cvar
                            .wait_timeout(guard, deadline.duration_since(now))
                            .unwrap_or_else(|e| e.into_inner());
                        guard = g;
                        if atom.load(Ordering::Acquire) != expected {
                            return true;
                        }
                        if res.timed_out() {
                            return false;
                        }
                    }
                }
            }
        }

        pub fn wake_one(atom: &AtomicU32) {
            let shard = shard_for(atom);
            let _guard = shard.lock.lock().unwrap_or_else(|e| e.into_inner());
            // Wake all on the shard because multiple addresses may hash to the same shard.
            shard.cvar.notify_all();
        }

        pub fn wake_all(atom: &AtomicU32) {
            let shard = shard_for(atom);
            let _guard = shard.lock.lock().unwrap_or_else(|e| e.into_inner());
            shard.cvar.notify_all();
        }
    }

    pub fn wait(atom: &AtomicU32, expected: u32, timeout: Option<Duration>) -> bool {
        imp::wait(atom, expected, timeout)
    }

    pub fn wake_one(atom: &AtomicU32) {
        imp::wake_one(atom);
    }

    pub fn wake_all(atom: &AtomicU32) {
        imp::wake_all(atom);
    }
}

/// Returns `true` when synchronization primitives use native Linux `SYS_futex` parking.
pub const fn using_native_futex() -> bool {
    futex::is_native_futex()
}

// =============================================================================
// 1. NoesisMutex<T>
// =============================================================================

const MUTEX_UNLOCKED: u32 = 0;
const MUTEX_LOCKED: u32 = 1;
const MUTEX_CONTENDED: u32 = 2;

/// Zero-poisoning mutual exclusion lock backed by Linux `SYS_futex` (or sharded condvar fallback).
///
/// Uses a 3-state atomic protocol (`0 = unlocked`, `1 = locked`, `2 = contended`) so uncontended
/// lock/unlock cycles execute in a single atomic instruction with zero syscalls.
pub struct NoesisMutex<T: ?Sized> {
    state: AtomicU32,
    data: UnsafeCell<T>,
}

// SAFETY: `NoesisMutex<T>` provides exclusive mutable access to `T` across threads.
unsafe impl<T: ?Sized + Send> Send for NoesisMutex<T> {}
unsafe impl<T: ?Sized + Send> Sync for NoesisMutex<T> {}

impl<T> NoesisMutex<T> {
    /// Creates a new unlocked mutex wrapping `value`.
    pub const fn new(value: T) -> Self {
        Self {
            state: AtomicU32::new(MUTEX_UNLOCKED),
            data: UnsafeCell::new(value),
        }
    }

    /// Consumes the mutex and returns the underlying value without locking.
    pub fn into_inner(self) -> T {
        self.data.into_inner()
    }
}

impl<T: ?Sized> NoesisMutex<T> {
    /// Attempts to acquire the lock without blocking.
    #[inline]
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        if self
            .state
            .compare_exchange(
                MUTEX_UNLOCKED,
                MUTEX_LOCKED,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            Some(MutexGuard {
                mutex: self,
                _not_send: PhantomData,
            })
        } else {
            None
        }
    }

    /// Acquires the lock, blocking the current thread until it is available.
    #[inline]
    pub fn lock(&self) -> MutexGuard<'_, T> {
        if self
            .state
            .compare_exchange(
                MUTEX_UNLOCKED,
                MUTEX_LOCKED,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            self.lock_contended();
        }
        MutexGuard {
            mutex: self,
            _not_send: PhantomData,
        }
    }

    /// Attempts to acquire the lock, waiting up to `timeout`.
    pub fn try_lock_for(&self, timeout: Duration) -> Option<MutexGuard<'_, T>> {
        if let Some(guard) = self.try_lock() {
            return Some(guard);
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if self.state.swap(MUTEX_CONTENDED, Ordering::Acquire) == MUTEX_UNLOCKED {
                return Some(MutexGuard {
                    mutex: self,
                    _not_send: PhantomData,
                });
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return None;
            }
            let _ = futex::wait(&self.state, MUTEX_CONTENDED, Some(deadline - now));
        }
    }

    /// Returns a mutable reference to the underlying data when holding exclusive `&mut self`.
    pub fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }

    /// Returns `true` if the mutex is currently held by any thread.
    pub fn is_locked(&self) -> bool {
        self.state.load(Ordering::Relaxed) != MUTEX_UNLOCKED
    }

    #[cold]
    fn lock_contended(&self) {
        let mut spins = 0u32;
        while spins < 64 {
            let s = self.state.load(Ordering::Relaxed);
            if s == MUTEX_UNLOCKED {
                if self
                    .state
                    .compare_exchange_weak(
                        MUTEX_UNLOCKED,
                        MUTEX_LOCKED,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    return;
                }
            } else if s == MUTEX_CONTENDED {
                break;
            }
            std::hint::spin_loop();
            spins += 1;
        }

        while self.state.swap(MUTEX_CONTENDED, Ordering::Acquire) != MUTEX_UNLOCKED {
            let _ = futex::wait(&self.state, MUTEX_CONTENDED, None);
        }
    }

    #[inline]
    fn unlock(&self) {
        if self.state.swap(MUTEX_UNLOCKED, Ordering::Release) == MUTEX_CONTENDED {
            futex::wake_one(&self.state);
        }
    }
}

impl<T: Default> Default for NoesisMutex<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for NoesisMutex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_lock() {
            Some(guard) => f
                .debug_struct("NoesisMutex")
                .field("data", &&*guard)
                .finish(),
            None => f
                .debug_struct("NoesisMutex")
                .field("data", &"<locked>")
                .finish(),
        }
    }
}

/// RAII guard providing scoped access to a [`NoesisMutex`].
pub struct MutexGuard<'a, T: ?Sized> {
    mutex: &'a NoesisMutex<T>,
    _not_send: PhantomData<*const ()>,
}

// SAFETY: Sharing `&MutexGuard<T>` across threads only exposes `&T`, requiring `T: Sync`.
unsafe impl<T: ?Sized + Sync> Sync for MutexGuard<'_, T> {}

impl<T: ?Sized> Deref for MutexGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        unsafe { &*self.mutex.data.get() }
    }
}

impl<T: ?Sized> DerefMut for MutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.mutex.data.get() }
    }
}

impl<T: ?Sized> Drop for MutexGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.mutex.unlock();
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for MutexGuard<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

// =============================================================================
// 2. NoesisRwLock<T> (Writer-Fair Multi-Reader / Exclusive-Writer Lock)
// =============================================================================

const RW_WRITER_WAITING_BIT: u32 = 1;
const RW_WRITE_LOCKED: u32 = u32::MAX;
const RW_READER_UNIT: u32 = 2;
const RW_MAX_STATE: u32 = u32::MAX - 3;

/// Writer-fair read-write lock backed by futex parking.
///
/// Encoding of `state`:
/// - `0`: unlocked, no writers waiting
/// - `1`: unlocked, one or more writers queued (blocks new readers from barging)
/// - `2 * n`: `n` active readers, no writers waiting
/// - `2 * n + 1`: `n` active readers, one or more writers waiting
/// - `u32::MAX`: exclusive writer holds the lock
pub struct NoesisRwLock<T: ?Sized> {
    state: AtomicU32,
    writer_wake_counter: AtomicU32,
    waiting_writers: AtomicU32,
    data: UnsafeCell<T>,
}

// SAFETY: Concurrent readers require `T: Sync`; exclusive writers require `T: Send`.
unsafe impl<T: ?Sized + Send> Send for NoesisRwLock<T> {}
unsafe impl<T: ?Sized + Send + Sync> Sync for NoesisRwLock<T> {}

impl<T> NoesisRwLock<T> {
    /// Creates a new unlocked writer-fair read-write lock wrapping `value`.
    pub const fn new(value: T) -> Self {
        Self {
            state: AtomicU32::new(0),
            writer_wake_counter: AtomicU32::new(0),
            waiting_writers: AtomicU32::new(0),
            data: UnsafeCell::new(value),
        }
    }

    /// Consumes the lock and returns the inner value.
    pub fn into_inner(self) -> T {
        self.data.into_inner()
    }
}

impl<T: ?Sized> NoesisRwLock<T> {
    /// Attempts to acquire shared read access without blocking.
    ///
    /// Respects writer fairness: fails if a writer holds the lock or is queued.
    #[inline]
    pub fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
        let mut s = self.state.load(Ordering::Relaxed);
        while (s & RW_WRITER_WAITING_BIT) == 0 {
            assert!(s <= RW_MAX_STATE, "NoesisRwLock reader count overflow");
            match self.state.compare_exchange_weak(
                s,
                s + RW_READER_UNIT,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(RwLockReadGuard {
                        lock: self,
                        _not_send: PhantomData,
                    });
                }
                Err(actual) => s = actual,
            }
        }
        None
    }

    /// Acquires shared read access, blocking while a writer holds the lock or is waiting.
    pub fn read(&self) -> RwLockReadGuard<'_, T> {
        let mut s = self.state.load(Ordering::Relaxed);
        loop {
            if (s & RW_WRITER_WAITING_BIT) == 0 {
                assert!(s <= RW_MAX_STATE, "NoesisRwLock reader count overflow");
                match self.state.compare_exchange_weak(
                    s,
                    s + RW_READER_UNIT,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        return RwLockReadGuard {
                            lock: self,
                            _not_send: PhantomData,
                        };
                    }
                    Err(actual) => s = actual,
                }
            } else {
                let _ = futex::wait(&self.state, s, None);
                s = self.state.load(Ordering::Relaxed);
            }
        }
    }

    /// Attempts to acquire exclusive write access without blocking.
    #[inline]
    pub fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
        if self
            .state
            .compare_exchange(0, RW_WRITE_LOCKED, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(RwLockWriteGuard {
                lock: self,
                _not_send: PhantomData,
            })
        } else {
            None
        }
    }

    /// Acquires exclusive write access, blocking new readers to prevent writer starvation.
    pub fn write(&self) -> RwLockWriteGuard<'_, T> {
        if self
            .state
            .compare_exchange(0, RW_WRITE_LOCKED, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return RwLockWriteGuard {
                lock: self,
                _not_send: PhantomData,
            };
        }
        self.write_contended();
        RwLockWriteGuard {
            lock: self,
            _not_send: PhantomData,
        }
    }

    /// Returns a mutable reference to the protected data when holding `&mut self`.
    pub fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }

    /// Current number of active shared readers (0 when unlocked or write-locked).
    pub fn reader_count(&self) -> u32 {
        let s = self.state.load(Ordering::Relaxed);
        if s == RW_WRITE_LOCKED {
            0
        } else {
            s >> 1
        }
    }

    /// Returns `true` if a writer currently holds exclusive access.
    pub fn is_write_locked(&self) -> bool {
        self.state.load(Ordering::Relaxed) == RW_WRITE_LOCKED
    }

    #[cold]
    fn write_contended(&self) {
        self.waiting_writers.fetch_add(1, Ordering::AcqRel);
        let mut s = self.state.load(Ordering::Relaxed);
        loop {
            // Unlocked (0) or unlocked-with-queued-writers (1): acquire write lock.
            if s <= RW_WRITER_WAITING_BIT {
                match self.state.compare_exchange(
                    s,
                    RW_WRITE_LOCKED,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        self.waiting_writers.fetch_sub(1, Ordering::Release);
                        return;
                    }
                    Err(actual) => {
                        s = actual;
                        continue;
                    }
                }
            }

            // Active readers without WRITER_WAITING bit: set bit to block incoming readers.
            if (s & RW_WRITER_WAITING_BIT) == 0 {
                if let Err(actual) = self.state.compare_exchange(
                    s,
                    s | RW_WRITER_WAITING_BIT,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    s = actual;
                    continue;
                }
            }

            // Observe wake counter before re-checking state so no wakeup can be missed.
            let wake_seq = self.writer_wake_counter.load(Ordering::Acquire);
            s = self.state.load(Ordering::Relaxed);
            if s >= RW_READER_UNIT && (s & RW_WRITER_WAITING_BIT) != 0 {
                let _ = futex::wait(&self.writer_wake_counter, wake_seq, None);
                s = self.state.load(Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn read_unlock(&self) {
        let prev = self.state.fetch_sub(RW_READER_UNIT, Ordering::Release);
        // If we were the last reader (`prev == 2 + 1 == 3`) and a writer is waiting:
        if prev == (RW_READER_UNIT | RW_WRITER_WAITING_BIT) {
            self.writer_wake_counter.fetch_add(1, Ordering::Release);
            futex::wake_one(&self.writer_wake_counter);
        }
    }

    #[inline]
    fn write_unlock(&self) {
        // Because we hold RW_WRITE_LOCKED, no other writer can complete acquisition and
        // decrement `waiting_writers` until after we release `state`.
        if self.waiting_writers.load(Ordering::Acquire) > 0 {
            self.state.store(RW_WRITER_WAITING_BIT, Ordering::Release);
            self.writer_wake_counter.fetch_add(1, Ordering::Release);
            futex::wake_one(&self.writer_wake_counter);
        } else {
            self.state.store(0, Ordering::Release);
            self.writer_wake_counter.fetch_add(1, Ordering::Release);
            futex::wake_one(&self.writer_wake_counter);
            futex::wake_all(&self.state);
        }
    }
}

impl<T: Default> Default for NoesisRwLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for NoesisRwLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.try_read() {
            Some(guard) => f
                .debug_struct("NoesisRwLock")
                .field("data", &&*guard)
                .finish(),
            None => f
                .debug_struct("NoesisRwLock")
                .field("data", &"<write-locked>")
                .finish(),
        }
    }
}

/// RAII shared read guard for [`NoesisRwLock`].
pub struct RwLockReadGuard<'a, T: ?Sized> {
    lock: &'a NoesisRwLock<T>,
    _not_send: PhantomData<*const ()>,
}

unsafe impl<T: ?Sized + Sync> Sync for RwLockReadGuard<'_, T> {}

impl<T: ?Sized> Deref for RwLockReadGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        unsafe { &*self.lock.data.get() }
    }
}

impl<T: ?Sized> Drop for RwLockReadGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.read_unlock();
    }
}

/// RAII exclusive write guard for [`NoesisRwLock`].
pub struct RwLockWriteGuard<'a, T: ?Sized> {
    lock: &'a NoesisRwLock<T>,
    _not_send: PhantomData<*const ()>,
}

unsafe impl<T: ?Sized + Sync> Sync for RwLockWriteGuard<'_, T> {}

impl<T: ?Sized> Deref for RwLockWriteGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        unsafe { &*self.lock.data.get() }
    }
}

impl<T: ?Sized> DerefMut for RwLockWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T: ?Sized> Drop for RwLockWriteGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.write_unlock();
    }
}

// =============================================================================
// 3. NoesisBarrier (Reusable Generation-Counted Barrier)
// =============================================================================

/// Result returned by [`NoesisBarrier::wait`]. Exactly one thread per phase is elected leader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarrierWaitResult {
    is_leader: bool,
    generation: u32,
}

impl BarrierWaitResult {
    /// Returns `true` for the single thread that completed the barrier phase.
    pub fn is_leader(&self) -> bool {
        self.is_leader
    }

    /// The generation counter of the barrier phase that just completed.
    pub fn generation(&self) -> u32 {
        self.generation
    }
}

/// Reusable generation-counted thread barrier backed by [`NoesisMutex`] + futex broadcast.
pub struct NoesisBarrier {
    total: usize,
    arrived: NoesisMutex<usize>,
    generation: AtomicU32,
}

impl NoesisBarrier {
    /// Creates a barrier synchronizing `n` threads (values `< 1` are normalized to `1`).
    pub const fn new(n: usize) -> Self {
        let total = if n == 0 { 1 } else { n };
        Self {
            total,
            arrived: NoesisMutex::new(0),
            generation: AtomicU32::new(0),
        }
    }

    /// Configured number of participating threads per phase.
    pub fn participant_count(&self) -> usize {
        self.total
    }

    /// Current generation number (incremented after each completed phase).
    pub fn generation(&self) -> u32 {
        self.generation.load(Ordering::Acquire)
    }

    /// Blocks the current thread until all participating threads have reached this barrier.
    pub fn wait(&self) -> BarrierWaitResult {
        let mut arrived = self.arrived.lock();
        let gen = self.generation.load(Ordering::Relaxed);
        *arrived += 1;
        if *arrived < self.total {
            drop(arrived);
            while self.generation.load(Ordering::Acquire) == gen {
                let _ = futex::wait(&self.generation, gen, None);
            }
            BarrierWaitResult {
                is_leader: false,
                generation: gen,
            }
        } else {
            *arrived = 0;
            self.generation
                .store(gen.wrapping_add(1), Ordering::Release);
            drop(arrived);
            futex::wake_all(&self.generation);
            BarrierWaitResult {
                is_leader: true,
                generation: gen,
            }
        }
    }
}

impl fmt::Debug for NoesisBarrier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NoesisBarrier")
            .field("total", &self.total)
            .field("generation", &self.generation())
            .finish()
    }
}

// =============================================================================
// 4. NoesisOnce & Thread-Safe OnceCell<T>
// =============================================================================

const ONCE_INCOMPLETE: u32 = 0;
const ONCE_RUNNING: u32 = 1;
const ONCE_COMPLETE: u32 = 2;

struct OnceAbortGuard<'a> {
    state: &'a AtomicU32,
    completed: bool,
}

impl Drop for OnceAbortGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.state.store(ONCE_INCOMPLETE, Ordering::Release);
            futex::wake_all(self.state);
        }
    }
}

/// Low-level primitive executing a one-time initialization closure exactly once across threads.
pub struct NoesisOnce {
    state: AtomicU32,
}

impl NoesisOnce {
    /// Creates a new uninitialized [`NoesisOnce`].
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(ONCE_INCOMPLETE),
        }
    }

    /// Returns `true` if initialization has completed successfully.
    #[inline]
    pub fn is_completed(&self) -> bool {
        self.state.load(Ordering::Acquire) == ONCE_COMPLETE
    }

    /// Executes `f` if and only if no previous call has completed.
    ///
    /// Concurrent callers block until the running initialization finishes. If `f` panics,
    /// waiting threads are woken so another caller may retry initialization.
    #[inline]
    pub fn call_once<F: FnOnce()>(&self, f: F) {
        if self.state.load(Ordering::Acquire) == ONCE_COMPLETE {
            return;
        }
        self.call_once_slow(f);
    }

    #[cold]
    fn call_once_slow<F: FnOnce()>(&self, f: F) {
        let mut func = Some(f);
        loop {
            match self.state.compare_exchange(
                ONCE_INCOMPLETE,
                ONCE_RUNNING,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let mut guard = OnceAbortGuard {
                        state: &self.state,
                        completed: false,
                    };
                    if let Some(init) = func.take() {
                        init();
                    }
                    guard.completed = true;
                    self.state.store(ONCE_COMPLETE, Ordering::Release);
                    futex::wake_all(&self.state);
                    return;
                }
                Err(ONCE_COMPLETE) => return,
                Err(_) => {
                    let _ = futex::wait(&self.state, ONCE_RUNNING, None);
                }
            }
        }
    }
}

impl Default for NoesisOnce {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for NoesisOnce {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NoesisOnce")
            .field("completed", &self.is_completed())
            .finish()
    }
}

/// Thread-safe write-once synchronization cell (parity with `std::sync::OnceLock<T>`).
pub struct OnceCell<T> {
    state: AtomicU32,
    value: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: `OnceCell<T>` writes once under mutual exclusion and then exposes shared `&T`.
unsafe impl<T: Send> Send for OnceCell<T> {}
unsafe impl<T: Send + Sync> Sync for OnceCell<T> {}

impl<T> OnceCell<T> {
    /// Creates an empty [`OnceCell`].
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(ONCE_INCOMPLETE),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    /// Returns `true` if the cell holds an initialized value.
    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.state.load(Ordering::Acquire) == ONCE_COMPLETE
    }

    /// Returns a reference to the initialized value, or `None` if empty.
    #[inline]
    pub fn get(&self) -> Option<&T> {
        if self.is_initialized() {
            // SAFETY: `ONCE_COMPLETE` is published with `Release` after writing `value`.
            Some(unsafe { (*self.value.get()).assume_init_ref() })
        } else {
            None
        }
    }

    /// Returns a mutable reference to the initialized value when holding `&mut self`.
    pub fn get_mut(&mut self) -> Option<&mut T> {
        if *self.state.get_mut() == ONCE_COMPLETE {
            Some(unsafe { self.value.get_mut().assume_init_mut() })
        } else {
            None
        }
    }

    /// Initializes the cell with `value` if empty; returns `Err(value)` if already initialized.
    pub fn set(&self, value: T) -> Result<(), T> {
        let mut slot = Some(value);
        let _ = self.get_or_init(|| slot.take().expect("OnceCell::set slot populated"));
        match slot {
            None => Ok(()),
            Some(rejected) => Err(rejected),
        }
    }

    /// Gets the initialized value, or initializes it exactly once using `f` under contention.
    #[inline]
    pub fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        match self.get_or_try_init::<std::convert::Infallible, _>(|| Ok(f())) {
            Ok(v) => v,
            Err(never) => match never {},
        }
    }

    /// Gets the initialized value, or attempts fallible initialization with `f`.
    ///
    /// If `f` returns `Err(e)` or panics, the cell remains uninitialized and waiters are woken.
    pub fn get_or_try_init<E, F: FnOnce() -> Result<T, E>>(&self, f: F) -> Result<&T, E> {
        if let Some(v) = self.get() {
            return Ok(v);
        }
        self.init_slow(f)
    }

    /// Takes the value out of the cell, leaving it uninitialized.
    pub fn take(&mut self) -> Option<T> {
        if *self.state.get_mut() == ONCE_COMPLETE {
            *self.state.get_mut() = ONCE_INCOMPLETE;
            Some(unsafe { self.value.get_mut().assume_init_read() })
        } else {
            None
        }
    }

    /// Consumes the cell and returns the inner value if initialized.
    pub fn into_inner(mut self) -> Option<T> {
        self.take()
    }

    #[cold]
    fn init_slow<E, F: FnOnce() -> Result<T, E>>(&self, f: F) -> Result<&T, E> {
        let mut func = Some(f);
        loop {
            match self.state.compare_exchange(
                ONCE_INCOMPLETE,
                ONCE_RUNNING,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let mut guard = OnceAbortGuard {
                        state: &self.state,
                        completed: false,
                    };
                    let init = func.take().expect("OnceCell initializer called once");
                    let val = init()?;
                    unsafe {
                        (*self.value.get()).write(val);
                    }
                    guard.completed = true;
                    self.state.store(ONCE_COMPLETE, Ordering::Release);
                    futex::wake_all(&self.state);
                    return Ok(unsafe { (*self.value.get()).assume_init_ref() });
                }
                Err(ONCE_COMPLETE) => {
                    return Ok(unsafe { (*self.value.get()).assume_init_ref() });
                }
                Err(_) => {
                    let _ = futex::wait(&self.state, ONCE_RUNNING, None);
                }
            }
        }
    }
}

impl<T> Drop for OnceCell<T> {
    fn drop(&mut self) {
        if *self.state.get_mut() == ONCE_COMPLETE {
            unsafe {
                self.value.get_mut().assume_init_drop();
            }
        }
    }
}

impl<T> Default for OnceCell<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: fmt::Debug> fmt::Debug for OnceCell<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.get() {
            Some(v) => f.debug_tuple("OnceCell").field(v).finish(),
            None => f.write_str("OnceCell(<uninit>)"),
        }
    }
}
