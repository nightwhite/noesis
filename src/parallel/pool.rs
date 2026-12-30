//! Chase-Lev Work-Stealing Thread Pool + High-Level `par_for` / `par_reduce` / `par_join`
//! + C-ABI Runtime Shims for Natively Compiled Noesis `!N2` Parallel Kernels.
//!
//! # Architecture
//! - Each worker thread owns a lock-free Chase-Lev [`Worker`] deque (`src/parallel/deque.rs`)
//!   and holds cloned [`Stealer`] handles to all peer workers.
//! - Recursive [`WorkStealingPool::par_join`] pushes its right-hand thunk onto the current
//!   worker's local deque as a stack-allocated job, executes the left-hand thunk immediately
//!   (work-first scheduling), then pops its own right-hand thunk in LIFO order or helps steal
//!   other tasks while waiting — guaranteeing **zero deadlocks** under arbitrary recursion depth.
//! - External callers inject root tasks into a shared injection queue and sleep on a stack
//!   latch while the pool executes across all workers.
//! - All panics inside parallel tasks are caught and faithfully propagated back to the caller
//!   after ensuring every stolen stack job has completed (zero dangling references).
//! - Exposes `extern "C"` shims (`noesis_rt_par_for`, `noesis_rt_par_reduce_f64`,
//!   `noesis_rt_par_reduce_i64`, `noesis_rt_par_join`, plus `f32`/`u64` reductions) and a
//!   [`NoesisParallelVTable`] for `dlopen`-loaded native `.so` kernels.

use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use crate::parallel::atomic::{
    noesis_atomic_cas_u32, noesis_atomic_cas_u64, noesis_atomic_fetch_add_u32,
    noesis_atomic_fetch_add_u64, noesis_atomic_fetch_and_u32, noesis_atomic_fetch_and_u64,
    noesis_atomic_fetch_or_u32, noesis_atomic_fetch_or_u64, noesis_atomic_fetch_sub_u32,
    noesis_atomic_fetch_sub_u64, noesis_atomic_fetch_xor_u32, noesis_atomic_fetch_xor_u64,
    noesis_atomic_load_u32, noesis_atomic_load_u64, noesis_atomic_store_u32,
    noesis_atomic_store_u64,
};
use crate::parallel::deque::{StealResult, Stealer, Worker};

/// Unique monotonic pool ID generator so nested calls distinguish pools cleanly.
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Global default work-stealing pool used by C-ABI shims when no scoped pool override is active.
static GLOBAL_POOL: OnceLock<WorkStealingPool> = OnceLock::new();

/// Type-erased executable job handle stored inside Chase-Lev deques and the global queue.
#[derive(Clone, Copy)]
struct JobRef {
    data: *const (),
    exec: unsafe fn(*const ()),
}

// SAFETY: Every `JobRef` points to a synchronized `StackJob` or `RootJob` whose payload is `Send`
// and whose stack frame outlives execution via explicit completion latches.
unsafe impl Send for JobRef {}
// SAFETY: A `JobRef` is executed by at most one thread (guaranteed by Chase-Lev ownership).
unsafe impl Sync for JobRef {}

impl JobRef {
    #[inline]
    unsafe fn execute(self) {
        // SAFETY: Caller has exclusive ownership of this `JobRef` from pop/steal/inject.
        unsafe { (self.exec)(self.data) };
    }
}

/// Fast per-worker xorshift64 PRNG for randomized victim selection (minimizing `top` contention).
struct XorShift64(Cell<u64>);

impl XorShift64 {
    fn new(seed: usize) -> Self {
        let s = ((seed as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self(Cell::new(if s == 0 { 0xCAFE_BABE_DEAD_BEEF } else { s }))
    }

    #[inline]
    fn next_usize(&self) -> usize {
        let mut x = self.0.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0.set(x);
        x as usize
    }
}

struct ParkState {
    injected: VecDeque<JobRef>,
    wake_epoch: u64,
    shutdown: bool,
}

struct PoolShared {
    pool_id: u64,
    num_workers: usize,
    stealers: Vec<Stealer<JobRef>>,
    park_mu: Mutex<ParkState>,
    park_cv: Condvar,
    sleepers: AtomicUsize,
    has_injected: AtomicBool,
}

impl PoolShared {
    fn new(pool_id: u64, num_workers: usize, stealers: Vec<Stealer<JobRef>>) -> Self {
        Self {
            pool_id,
            num_workers,
            stealers,
            park_mu: Mutex::new(ParkState {
                injected: VecDeque::new(),
                wake_epoch: 0,
                shutdown: false,
            }),
            park_cv: Condvar::new(),
            sleepers: AtomicUsize::new(0),
            has_injected: AtomicBool::new(false),
        }
    }

    /// Wakes one sleeping worker if any worker is currently parked or entering sleep.
    ///
    /// Must be called after pushing a job onto a local deque (`push` already executed a
    /// `Release` fence; the `SeqCst` fence here pairs with the sleeper's `SeqCst` increment of
    /// `sleepers` prior to its final scan).
    #[inline]
    fn notify_if_sleeping(&self) {
        fence(Ordering::SeqCst);
        if self.sleepers.load(Ordering::Relaxed) > 0 {
            let mut st = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            st.wake_epoch = st.wake_epoch.wrapping_add(1);
            self.park_cv.notify_one();
        }
    }

    /// Injects an external root job into the shared queue and wakes a worker.
    fn inject(&self, job: JobRef) {
        let mut st = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.injected.push_back(job);
        st.wake_epoch = st.wake_epoch.wrapping_add(1);
        self.has_injected.store(true, Ordering::Release);
        self.park_cv.notify_one();
    }

    /// Pops one job from the shared injection queue if non-empty.
    #[inline]
    fn pop_injected(&self) -> Option<JobRef> {
        if !self.has_injected.load(Ordering::Acquire) {
            return None;
        }
        let mut st = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        let job = st.injected.pop_front();
        if st.injected.is_empty() {
            self.has_injected.store(false, Ordering::Release);
        }
        job
    }

    /// Attempts to steal a job from a randomized peer worker.
    ///
    /// Returns `(Some(job), false)` on success, or `(None, saw_retry)` if none stolen.
    #[inline]
    fn steal_from_peers(&self, self_id: usize, rng: &XorShift64) -> (Option<JobRef>, bool) {
        let n = self.stealers.len();
        if n <= 1 {
            return (None, false);
        }
        let start = rng.next_usize() % n;
        let mut saw_retry = false;
        for offset in 0..n {
            let victim = (start + offset) % n;
            if victim == self_id {
                continue;
            }
            match self.stealers[victim].steal() {
                StealResult::Success(job) => return (Some(job), false),
                StealResult::Retry => saw_retry = true,
                StealResult::Empty => {}
            }
        }
        (None, saw_retry)
    }

    fn shutdown(&self) {
        let mut st = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        st.shutdown = true;
        st.wake_epoch = st.wake_epoch.wrapping_add(1);
        self.park_cv.notify_all();
    }
}

/// Per-thread worker execution context stored in `CURRENT_WORKER` TLS while a worker thread runs.
struct WorkerContext {
    pool_id: u64,
    worker_id: usize,
    deque: Worker<JobRef>,
    shared: Arc<PoolShared>,
    rng: XorShift64,
}

impl WorkerContext {
    /// Finds one runnable job from local deque, global injection queue, or peer stealers.
    #[inline]
    fn find_work(&self) -> (Option<JobRef>, bool) {
        if let Some(job) = self.deque.pop() {
            return (Some(job), false);
        }
        if let Some(job) = self.shared.pop_injected() {
            return (Some(job), false);
        }
        self.shared.steal_from_peers(self.worker_id, &self.rng)
    }

    /// Main loop for a worker thread until pool shutdown.
    fn run_loop(&self) {
        const SPIN_ROUNDS: u32 = 32;
        const YIELD_ROUNDS: u32 = 8;

        let mut idle_rounds = 0u32;
        loop {
            let (maybe_job, saw_retry) = self.find_work();
            if let Some(job) = maybe_job {
                idle_rounds = 0;
                // SAFETY: `find_work` yielded exclusive ownership of `job`.
                unsafe { job.execute() };
                continue;
            }

            if saw_retry {
                std::hint::spin_loop();
                continue;
            }

            if idle_rounds < SPIN_ROUNDS {
                idle_rounds += 1;
                std::hint::spin_loop();
                continue;
            }

            if idle_rounds < SPIN_ROUNDS + YIELD_ROUNDS {
                idle_rounds += 1;
                thread::yield_now();
                continue;
            }

            // Prepare to park using the epoch + SeqCst sleeper protocol (zero missed wakeups).
            let observed_epoch = {
                let mut st = self
                    .shared
                    .park_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if st.shutdown && st.injected.is_empty() {
                    return;
                }
                if let Some(job) = st.injected.pop_front() {
                    if st.injected.is_empty() {
                        self.shared.has_injected.store(false, Ordering::Release);
                    }
                    drop(st);
                    idle_rounds = 0;
                    // SAFETY: Exclusive ownership of popped injected job.
                    unsafe { job.execute() };
                    continue;
                }
                st.wake_epoch
            };

            self.shared.sleepers.fetch_add(1, Ordering::SeqCst);

            // Final scan AFTER publishing `sleepers += 1` (pairs with `notify_if_sleeping`).
            let (final_job, final_retry) = self.find_work();
            if let Some(job) = final_job {
                self.shared.sleepers.fetch_sub(1, Ordering::Relaxed);
                idle_rounds = 0;
                // SAFETY: Exclusive ownership of `job`.
                unsafe { job.execute() };
                continue;
            }
            if final_retry {
                self.shared.sleepers.fetch_sub(1, Ordering::Relaxed);
                idle_rounds = 0;
                continue;
            }

            let mut st = self
                .shared
                .park_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if st.shutdown && st.injected.is_empty() {
                self.shared.sleepers.fetch_sub(1, Ordering::Relaxed);
                return;
            }
            if st.injected.is_empty() && st.wake_epoch == observed_epoch {
                st = self
                    .shared
                    .park_cv
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
            let should_exit = st.shutdown && st.injected.is_empty();
            drop(st);

            self.shared.sleepers.fetch_sub(1, Ordering::Relaxed);
            idle_rounds = 0;

            if should_exit {
                // One last sweep of peer deques before exiting on shutdown.
                let (last_job, _) = self.find_work();
                if let Some(job) = last_job {
                    // SAFETY: Exclusive ownership of `job`.
                    unsafe { job.execute() };
                } else {
                    return;
                }
            }
        }
    }
}

thread_local! {
    /// Non-null while the current thread is executing inside a `WorkStealingPool` worker loop.
    static CURRENT_WORKER: Cell<*const WorkerContext> = const { Cell::new(ptr::null()) };

    /// Optional thread-local override pool for `with_active_pool` (used by C-ABI shims & tests).
    static ACTIVE_POOL_OVERRIDE: Cell<*const WorkStealingPool> = const { Cell::new(ptr::null()) };
}

/// Stack-allocated job pushed onto the current worker's local Chase-Lev deque during `par_join`.
struct StackJob<F, R> {
    func: UnsafeCell<Option<F>>,
    result: UnsafeCell<MaybeUninit<Result<R, Box<dyn Any + Send>>>>,
    done: AtomicBool,
}

impl<F, R> StackJob<F, R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    fn new(f: F) -> Self {
        Self {
            func: UnsafeCell::new(Some(f)),
            result: UnsafeCell::new(MaybeUninit::uninit()),
            done: AtomicBool::new(false),
        }
    }

    fn as_job_ref(&self) -> JobRef {
        JobRef {
            data: (self as *const Self).cast::<()>(),
            exec: Self::execute_erased,
        }
    }

    unsafe fn execute_erased(ptr: *const ()) {
        // SAFETY: `ptr` points to a live `StackJob<F, R>` whose owner will not unwind or return
        // until `self.done` becomes `true`.
        let job = unsafe { &*ptr.cast::<Self>() };
        // SAFETY: Only the winning worker executes `func`.
        let f = unsafe { (*job.func.get()).take() }
            .expect("StackJob closure must be consumed at most once");
        let outcome = catch_unwind(AssertUnwindSafe(f));
        // SAFETY: No other thread reads `result` until `done` is stored with `Release`.
        unsafe { (*job.result.get()).write(outcome) };
        job.done.store(true, Ordering::Release);
    }

    /// Consumes the result after `done` has been observed `true` with `Acquire` ordering.
    unsafe fn take_result(&self) -> Result<R, Box<dyn Any + Send>> {
        // SAFETY: Thief finished writing `result` prior to `done.store(true, Release)`.
        unsafe { (*self.result.get()).assume_init_read() }
    }

    /// Takes the unexecuted closure back when the owner popped its own `StackJob` from the deque.
    unsafe fn take_func(&self) -> F {
        // SAFETY: Nobody stole this job, so the owner has exclusive access.
        unsafe { (*self.func.get()).take() }
            .expect("unexecuted StackJob closure must still be present")
    }
}

/// Stack-allocated root job submitted by an external (non-worker) thread into the pool.
struct RootJob<F, R> {
    func: UnsafeCell<Option<F>>,
    result: UnsafeCell<MaybeUninit<Result<R, Box<dyn Any + Send>>>>,
    done_mu: Mutex<bool>,
    done_cv: Condvar,
}

impl<F, R> RootJob<F, R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    fn new(f: F) -> Self {
        Self {
            func: UnsafeCell::new(Some(f)),
            result: UnsafeCell::new(MaybeUninit::uninit()),
            done_mu: Mutex::new(false),
            done_cv: Condvar::new(),
        }
    }

    fn as_job_ref(&self) -> JobRef {
        JobRef {
            data: (self as *const Self).cast::<()>(),
            exec: Self::execute_erased,
        }
    }

    unsafe fn execute_erased(ptr: *const ()) {
        // SAFETY: External caller remains blocked in `wait()` until `done_mu` is released after
        // setting `*done = true` and calling `done_cv.notify_one()`.
        let job = unsafe { &*ptr.cast::<Self>() };
        // SAFETY: Exclusive execution by the worker that popped this `RootJob`.
        let f = unsafe { (*job.func.get()).take() }
            .expect("RootJob closure must be consumed at most once");
        let outcome = catch_unwind(AssertUnwindSafe(f));
        // SAFETY: External caller does not read `result` until `*done == true`.
        unsafe { (*job.result.get()).write(outcome) };
        let mut done = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        // Notify while holding `done_mu` so the caller cannot drop `RootJob` before `notify_one`
        // returns.
        job.done_cv.notify_one();
        drop(done);
    }

    fn wait_and_take(&self) -> Result<R, Box<dyn Any + Send>> {
        let mut done = self.done_mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.done_cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        drop(done);
        // SAFETY: Worker has written `result` and dropped `done_mu`.
        unsafe { (*self.result.get()).assume_init_read() }
    }
}

/// Zero-dependency multi-core work-stealing thread pool backed by Chase-Lev lock-free deques.
pub struct WorkStealingPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl Default for WorkStealingPool {
    fn default() -> Self {
        Self::with_default_threads()
    }
}

impl WorkStealingPool {
    /// Creates a new work-stealing thread pool with `num_workers` OS threads (clamped to `>= 1`).
    pub fn new(num_workers: usize) -> Self {
        let n = num_workers.max(1);
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);

        let mut workers = Vec::with_capacity(n);
        let mut stealers = Vec::with_capacity(n);
        for _ in 0..n {
            let (w, s) = Worker::new();
            workers.push(w);
            stealers.push(s);
        }

        let shared = Arc::new(PoolShared::new(pool_id, n, stealers));
        let mut handles = Vec::with_capacity(n);

        for (worker_id, deque) in workers.into_iter().enumerate() {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("noesis-ws-{pool_id}-{worker_id}"))
                .spawn(move || {
                    let ctx = WorkerContext {
                        pool_id,
                        worker_id,
                        deque,
                        shared: shared_clone,
                        rng: XorShift64::new(worker_id),
                    };
                    struct TlsReset(*const WorkerContext);
                    impl Drop for TlsReset {
                        fn drop(&mut self) {
                            CURRENT_WORKER.with(|c| c.set(self.0));
                        }
                    }
                    let prev = CURRENT_WORKER.with(|c| {
                        let old = c.get();
                        c.set(&ctx as *const WorkerContext);
                        old
                    });
                    let _reset = TlsReset(prev);
                    ctx.run_loop();
                })
                .expect("failed to spawn Noesis work-stealing worker thread");
            handles.push(handle);
        }

        Self { shared, handles }
    }

    /// Creates a work-stealing pool sized to `std::thread::available_parallelism()`.
    pub fn with_default_threads() -> Self {
        let n = thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(1);
        Self::new(n)
    }

    /// Returns the lazily initialized global default [`WorkStealingPool`].
    pub fn global() -> &'static WorkStealingPool {
        GLOBAL_POOL.get_or_init(WorkStealingPool::with_default_threads)
    }

    /// Number of worker threads in this pool.
    #[inline]
    pub fn num_workers(&self) -> usize {
        self.shared.num_workers
    }

    /// Runs `f` inside this pool's worker threads (directly if already on one of this pool's
    /// workers, otherwise by injecting a root task and waiting on its latch).
    pub fn install<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        if self.current_worker().is_some() {
            return f();
        }
        let root = RootJob::new(f);
        self.shared.inject(root.as_job_ref());
        match root.wait_and_take() {
            Ok(val) => val,
            Err(payload) => resume_unwind(payload),
        }
    }

    #[inline]
    fn current_worker(&self) -> Option<&WorkerContext> {
        let ptr = CURRENT_WORKER.with(Cell::get);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `CURRENT_WORKER` points to a live `WorkerContext` on the worker's stack for the
        // duration of `run_loop`.
        let ctx = unsafe { &*ptr };
        if ctx.pool_id == self.shared.pool_id {
            Some(ctx)
        } else {
            None
        }
    }

    /// Recursive fork-join primitive: potentially executes `f_a` and `f_b` in parallel across
    /// the pool's Chase-Lev work-stealing workers, returning `(f_a(), f_b())`.
    ///
    /// Safe under arbitrary nesting depth (e.g., divide-and-conquer mergesort/Fibonacci/trees)
    /// because waiting workers actively help steal pending tasks instead of blocking.
    pub fn par_join<A, B, RA, RB>(&self, f_a: A, f_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        if self.shared.num_workers == 1 {
            let a = f_a();
            let b = f_b();
            return (a, b);
        }

        if let Some(worker) = self.current_worker() {
            self.par_join_in_worker(worker, f_a, f_b)
        } else {
            self.install(|| self.par_join(f_a, f_b))
        }
    }

    fn par_join_in_worker<A, B, RA, RB>(&self, worker: &WorkerContext, f_a: A, f_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        par_join_on_worker_ctx(worker, f_a, f_b)
    }

    /// Computes effective grain size when caller passes `grain == 0` (adaptive work-stealing).
    #[inline]
    fn effective_grain(&self, len: usize, grain: usize) -> usize {
        if grain > 0 {
            return grain;
        }
        if self.shared.num_workers <= 1 {
            return len.max(1);
        }
        let target_chunks = self.shared.num_workers * 8;
        len.div_ceil(target_chunks).max(1)
    }

    /// Executes `f(chunk_start, chunk_end)` across disjoint sub-ranges partitioning `[0, len)` in
    /// parallel via recursive work-stealing splits.
    ///
    /// Pass `grain == 0` for adaptive chunking (`~8 * num_workers` chunks).
    pub fn par_for<F>(&self, len: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.par_for_range(0, len, grain, f);
    }

    /// Executes `f(chunk_start, chunk_end)` across disjoint sub-ranges partitioning `[start, end)`.
    pub fn par_for_range<F>(&self, start: usize, end: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if start >= end {
            return;
        }
        let len = end - start;
        let g = self.effective_grain(len, grain);
        if self.shared.num_workers == 1 || len <= g {
            f(start, end);
            return;
        }
        self.install(|| self.par_for_rec(start, end, g, &f));
    }

    fn par_for_rec<F>(&self, start: usize, end: usize, grain: usize, f: &F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let len = end - start;
        if len <= grain {
            f(start, end);
            return;
        }
        let mid = start + (len / 2);
        self.par_join(
            || self.par_for_rec(start, mid, grain, f),
            || self.par_for_rec(mid, end, grain, f),
        );
    }

    /// Parallel divide-and-conquer associative reduction over `[0, len)`.
    ///
    /// - If `len == 0`, returns `identity`.
    /// - Otherwise, recursively partitions `[0, len)` down to chunks of at most `grain` elements,
    ///   calls `map_chunk(chunk_start, chunk_end)` on each leaf chunk, combines partial results
    ///   with `reduce(left, right)`, and finally combines `reduce(identity, total)`.
    pub fn par_reduce<T, MAP, RED>(
        &self,
        len: usize,
        grain: usize,
        identity: T,
        map_chunk: MAP,
        reduce: RED,
    ) -> T
    where
        T: Send,
        MAP: Fn(usize, usize) -> T + Sync,
        RED: Fn(T, T) -> T + Sync,
    {
        self.par_reduce_range(0, len, grain, identity, map_chunk, reduce)
    }

    /// Parallel associative reduction over an arbitrary range `[start, end)`.
    pub fn par_reduce_range<T, MAP, RED>(
        &self,
        start: usize,
        end: usize,
        grain: usize,
        identity: T,
        map_chunk: MAP,
        reduce: RED,
    ) -> T
    where
        T: Send,
        MAP: Fn(usize, usize) -> T + Sync,
        RED: Fn(T, T) -> T + Sync,
    {
        if start >= end {
            return identity;
        }
        let len = end - start;
        let g = self.effective_grain(len, grain);
        if self.shared.num_workers == 1 || len <= g {
            let chunk_val = map_chunk(start, end);
            return reduce(identity, chunk_val);
        }
        let total = self.install(|| self.par_reduce_rec(start, end, g, &map_chunk, &reduce));
        reduce(identity, total)
    }

    fn par_reduce_rec<T, MAP, RED>(
        &self,
        start: usize,
        end: usize,
        grain: usize,
        map_chunk: &MAP,
        reduce: &RED,
    ) -> T
    where
        T: Send,
        MAP: Fn(usize, usize) -> T + Sync,
        RED: Fn(T, T) -> T + Sync,
    {
        let len = end - start;
        if len <= grain {
            return map_chunk(start, end);
        }
        let mid = start + (len / 2);
        let (left, right) = self.par_join(
            || self.par_reduce_rec(start, mid, grain, map_chunk, reduce),
            || self.par_reduce_rec(mid, end, grain, map_chunk, reduce),
        );
        reduce(left, right)
    }
}

impl Drop for WorkStealingPool {
    fn drop(&mut self) {
        self.shared.shutdown();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Runs `f` with `pool` bound as the active C-ABI parallel runtime pool on the current thread
/// (used for benchmarking 1-thread vs N-thread native `.so` kernels or isolating pools).
pub fn with_active_pool<R>(pool: &WorkStealingPool, f: impl FnOnce() -> R) -> R {
    struct OverrideGuard(*const WorkStealingPool);
    impl Drop for OverrideGuard {
        fn drop(&mut self) {
            ACTIVE_POOL_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let prev = ACTIVE_POOL_OVERRIDE.with(|c| {
        let old = c.get();
        c.set(pool as *const WorkStealingPool);
        old
    });
    let _guard = OverrideGuard(prev);
    f()
}

/// Selects the active [`WorkStealingPool`] for a C-ABI shim call.
#[inline]
fn active_pool_ptr() -> *const WorkStealingPool {
    let ov = ACTIVE_POOL_OVERRIDE.with(Cell::get);
    if !ov.is_null() {
        ov
    } else {
        WorkStealingPool::global() as *const WorkStealingPool
    }
}

/// Executes a fork-join pair on the current worker's pool if already inside a worker thread,
/// otherwise on `active_pool_ptr()`.
#[inline]
fn dispatch_par_join_raw<A, B, RA, RB>(f_a: A, f_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    let w_ptr = CURRENT_WORKER.with(Cell::get);
    if !w_ptr.is_null() {
        // SAFETY: `CURRENT_WORKER` points to the live `WorkerContext` on the current worker stack.
        let worker = unsafe { &*w_ptr };
        if worker.shared.num_workers <= 1 {
            return (f_a(), f_b());
        }
        return par_join_on_worker_ctx(worker, f_a, f_b);
    }
    // SAFETY: `active_pool_ptr()` points either to the global `'static` pool or a live pool
    // currently pinned by `with_active_pool` on this thread's call stack.
    let pool = unsafe { &*active_pool_ptr() };
    pool.par_join(f_a, f_b)
}

fn par_join_on_worker_ctx<A, B, RA, RB>(worker: &WorkerContext, f_a: A, f_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    let stack_job = StackJob::new(f_b);
    let job_ref = stack_job.as_job_ref();
    let my_data_ptr = job_ref.data;

    worker.deque.push(job_ref);
    worker.shared.notify_if_sleeping();

    // Execute left branch directly (work-first), catching unwinds so we always reclaim or await
    // `stack_job` before returning/unwinding our stack frame.
    let res_a = catch_unwind(AssertUnwindSafe(f_a));

    while !stack_job.done.load(Ordering::Acquire) {
        if let Some(popped) = worker.deque.pop() {
            if popped.data == my_data_ptr {
                // Nobody stole `stack_job`; we own `f_b` exclusively and `stack_job.result` was
                // never written.
                // SAFETY: We popped our own unexecuted job.
                let fb = unsafe { stack_job.take_func() };
                return match res_a {
                    Ok(a) => match catch_unwind(AssertUnwindSafe(fb)) {
                        Ok(b) => (a, b),
                        Err(pb) => resume_unwind(pb),
                    },
                    Err(pa) => {
                        drop(fb);
                        resume_unwind(pa);
                    }
                };
            } else {
                // SAFETY: Exclusive ownership of popped job.
                unsafe { popped.execute() };
                continue;
            }
        }
        if let Some(injected) = worker.shared.pop_injected() {
            // SAFETY: Exclusive ownership of injected job.
            unsafe { injected.execute() };
            continue;
        }
        let (stolen, _) = worker
            .shared
            .steal_from_peers(worker.worker_id, &worker.rng);
        if let Some(job) = stolen {
            // SAFETY: Exclusive ownership of stolen job.
            unsafe { job.execute() };
        } else {
            std::hint::spin_loop();
        }
    }

    // A peer worker stole and completed `stack_job` (`done == true` observed with `Acquire`).
    // SAFETY: Thief wrote `result` prior to releasing `done = true`.
    let res_b = unsafe { stack_job.take_result() };

    match (res_a, res_b) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(pa), _) => resume_unwind(pa),
        (Ok(_), Err(pb)) => resume_unwind(pb),
    }
}

fn dispatch_par_for_raw<F>(start: usize, end: usize, grain: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if start >= end {
        return;
    }
    let w_ptr = CURRENT_WORKER.with(Cell::get);
    if !w_ptr.is_null() {
        // SAFETY: Current thread is a live worker thread.
        let worker = unsafe { &*w_ptr };
        let len = end - start;
        let g = if grain > 0 {
            grain
        } else if worker.shared.num_workers <= 1 {
            len.max(1)
        } else {
            len.div_ceil(worker.shared.num_workers * 8).max(1)
        };
        par_for_on_worker_ctx(worker, start, end, g, &f);
        return;
    }
    // SAFETY: `active_pool_ptr()` is valid for the duration of this call.
    let pool = unsafe { &*active_pool_ptr() };
    pool.par_for_range(start, end, grain, f);
}

fn par_for_on_worker_ctx<F>(worker: &WorkerContext, start: usize, end: usize, grain: usize, f: &F)
where
    F: Fn(usize, usize) + Sync,
{
    let len = end - start;
    if len <= grain || worker.shared.num_workers <= 1 {
        f(start, end);
        return;
    }
    let mid = start + (len / 2);
    par_join_on_worker_ctx(
        worker,
        || {
            // Note: closure may execute on a DIFFERENT worker thread after steal; fetch TLS!
            let cur = CURRENT_WORKER.with(Cell::get);
            // SAFETY: Always running on a worker thread.
            let w = unsafe { &*cur };
            par_for_on_worker_ctx(w, start, mid, grain, f);
        },
        || {
            let cur = CURRENT_WORKER.with(Cell::get);
            // SAFETY: Always running on a worker thread.
            let w = unsafe { &*cur };
            par_for_on_worker_ctx(w, mid, end, grain, f);
        },
    );
}

fn dispatch_par_reduce_raw<T, MAP, RED>(
    start: usize,
    end: usize,
    grain: usize,
    identity: T,
    map_chunk: MAP,
    reduce: RED,
) -> T
where
    T: Send,
    MAP: Fn(usize, usize) -> T + Sync,
    RED: Fn(T, T) -> T + Sync,
{
    if start >= end {
        return identity;
    }
    let w_ptr = CURRENT_WORKER.with(Cell::get);
    if !w_ptr.is_null() {
        // SAFETY: Current thread is a live worker thread.
        let worker = unsafe { &*w_ptr };
        let len = end - start;
        let g = if grain > 0 {
            grain
        } else if worker.shared.num_workers <= 1 {
            len.max(1)
        } else {
            len.div_ceil(worker.shared.num_workers * 8).max(1)
        };
        let total = par_reduce_on_worker_ctx(worker, start, end, g, &map_chunk, &reduce);
        return reduce(identity, total);
    }
    // SAFETY: `active_pool_ptr()` is valid for the duration of this call.
    let pool = unsafe { &*active_pool_ptr() };
    pool.par_reduce_range(start, end, grain, identity, map_chunk, reduce)
}

fn par_reduce_on_worker_ctx<T, MAP, RED>(
    worker: &WorkerContext,
    start: usize,
    end: usize,
    grain: usize,
    map_chunk: &MAP,
    reduce: &RED,
) -> T
where
    T: Send,
    MAP: Fn(usize, usize) -> T + Sync,
    RED: Fn(T, T) -> T + Sync,
{
    let len = end - start;
    if len <= grain || worker.shared.num_workers <= 1 {
        return map_chunk(start, end);
    }
    let mid = start + (len / 2);
    let (l, r) = par_join_on_worker_ctx(
        worker,
        || {
            let cur = CURRENT_WORKER.with(Cell::get);
            // SAFETY: Always running on a worker thread.
            let w = unsafe { &*cur };
            par_reduce_on_worker_ctx(w, start, mid, grain, map_chunk, reduce)
        },
        || {
            let cur = CURRENT_WORKER.with(Cell::get);
            // SAFETY: Always running on a worker thread.
            let w = unsafe { &*cur };
            par_reduce_on_worker_ctx(w, mid, end, grain, map_chunk, reduce)
        },
    );
    reduce(l, r)
}

// ============================================================================
// C-ABI Parallel Runtime Shims & VTable for Native `.so` Kernels
// ============================================================================

/// Associative reduction operator tag shared across the C-ABI boundary.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOpTag {
    Add = 0,
    Mul = 1,
    Min = 2,
    Max = 3,
    BitAnd = 4,
    BitOr = 5,
    BitXor = 6,
}

impl ReduceOpTag {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Add,
            1 => Self::Mul,
            2 => Self::Min,
            3 => Self::Max,
            4 => Self::BitAnd,
            5 => Self::BitOr,
            6 => Self::BitXor,
            _ => Self::Add,
        }
    }
}

/// Chunk callback invoked by `noesis_rt_par_for` for sub-range `[start, end)`.
pub type ParForChunkFn = unsafe extern "C" fn(start: usize, end: usize, ctx: *mut c_void);
/// Chunk callback invoked by `noesis_rt_par_reduce_f64` for sub-range `[start, end)`.
pub type ParReduceF64ChunkFn =
    unsafe extern "C" fn(start: usize, end: usize, ctx: *mut c_void) -> f64;
/// Chunk callback invoked by `noesis_rt_par_reduce_f32` for sub-range `[start, end)`.
pub type ParReduceF32ChunkFn =
    unsafe extern "C" fn(start: usize, end: usize, ctx: *mut c_void) -> f32;
/// Chunk callback invoked by `noesis_rt_par_reduce_i64` for sub-range `[start, end)`.
pub type ParReduceI64ChunkFn =
    unsafe extern "C" fn(start: usize, end: usize, ctx: *mut c_void) -> i64;
/// Chunk callback invoked by `noesis_rt_par_reduce_u64` for sub-range `[start, end)`.
pub type ParReduceU64ChunkFn =
    unsafe extern "C" fn(start: usize, end: usize, ctx: *mut c_void) -> u64;
/// Branch callback invoked by `noesis_rt_par_join`.
pub type ParJoinBranchFn = unsafe extern "C" fn(ctx: *mut c_void);

#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);

impl SendPtr {
    #[inline]
    fn as_ptr(self) -> *mut c_void {
        self.0
    }
}

// SAFETY: Compiled Noesis kernels have been statically verified data-race-free by `verify.rs`,
// so captured context pointers contain only `ro<T>`, immutable scalars, `atomic<T>`, or disjoint
// `mut<T>` slices.
unsafe impl Send for SendPtr {}
// SAFETY: Same compile-time data-race-freedom guarantee.
unsafe impl Sync for SendPtr {}

/// C-ABI `par_for`: executes `func(chunk_start, chunk_end, ctx)` in parallel over `[start, end)`.
///
/// # Safety
/// `func` and `ctx` must be safe for concurrent invocation on disjoint sub-ranges of `[start, end)`.
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_par_for(
    start: usize,
    end: usize,
    grain: usize,
    func: ParForChunkFn,
    ctx: *mut c_void,
) {
    let ctx_ptr = SendPtr(ctx);
    dispatch_par_for_raw(start, end, grain, move |s, e| {
        // SAFETY: Disjoint sub-range `[s, e)` guaranteed by recursive binary partitioning.
        unsafe { func(s, e, ctx_ptr.as_ptr()) };
    });
}

/// C-ABI `par_reduce_f64`: parallel reduction over `[start, end)` returning `f64`.
///
/// # Safety
/// `func` and `ctx` must be safe for concurrent invocation on disjoint sub-ranges of `[start, end)`.
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_par_reduce_f64(
    start: usize,
    end: usize,
    grain: usize,
    op: u32,
    init: f64,
    func: ParReduceF64ChunkFn,
    ctx: *mut c_void,
) -> f64 {
    let ctx_ptr = SendPtr(ctx);
    let tag = ReduceOpTag::from_u32(op);
    dispatch_par_reduce_raw(
        start,
        end,
        grain,
        init,
        move |s, e| {
            // SAFETY: Disjoint sub-range `[s, e)`.
            unsafe { func(s, e, ctx_ptr.as_ptr()) }
        },
        move |a, b| match tag {
            ReduceOpTag::Add => a + b,
            ReduceOpTag::Mul => a * b,
            ReduceOpTag::Min => a.min(b),
            ReduceOpTag::Max => a.max(b),
            _ => a + b,
        },
    )
}

/// C-ABI `par_reduce_f32`: parallel reduction over `[start, end)` returning `f32`.
///
/// # Safety
/// `func` and `ctx` must be safe for concurrent invocation on disjoint sub-ranges of `[start, end)`.
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_par_reduce_f32(
    start: usize,
    end: usize,
    grain: usize,
    op: u32,
    init: f32,
    func: ParReduceF32ChunkFn,
    ctx: *mut c_void,
) -> f32 {
    let ctx_ptr = SendPtr(ctx);
    let tag = ReduceOpTag::from_u32(op);
    dispatch_par_reduce_raw(
        start,
        end,
        grain,
        init,
        move |s, e| {
            // SAFETY: Disjoint sub-range `[s, e)`.
            unsafe { func(s, e, ctx_ptr.as_ptr()) }
        },
        move |a, b| match tag {
            ReduceOpTag::Add => a + b,
            ReduceOpTag::Mul => a * b,
            ReduceOpTag::Min => a.min(b),
            ReduceOpTag::Max => a.max(b),
            _ => a + b,
        },
    )
}

/// C-ABI `par_reduce_i64`: parallel reduction over `[start, end)` returning `i64`.
///
/// # Safety
/// `func` and `ctx` must be safe for concurrent invocation on disjoint sub-ranges of `[start, end)`.
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_par_reduce_i64(
    start: usize,
    end: usize,
    grain: usize,
    op: u32,
    init: i64,
    func: ParReduceI64ChunkFn,
    ctx: *mut c_void,
) -> i64 {
    let ctx_ptr = SendPtr(ctx);
    let tag = ReduceOpTag::from_u32(op);
    dispatch_par_reduce_raw(
        start,
        end,
        grain,
        init,
        move |s, e| {
            // SAFETY: Disjoint sub-range `[s, e)`.
            unsafe { func(s, e, ctx_ptr.as_ptr()) }
        },
        move |a, b| match tag {
            ReduceOpTag::Add => a.wrapping_add(b),
            ReduceOpTag::Mul => a.wrapping_mul(b),
            ReduceOpTag::Min => a.min(b),
            ReduceOpTag::Max => a.max(b),
            ReduceOpTag::BitAnd => a & b,
            ReduceOpTag::BitOr => a | b,
            ReduceOpTag::BitXor => a ^ b,
        },
    )
}

/// C-ABI `par_reduce_u64`: parallel reduction over `[start, end)` returning `u64`.
///
/// # Safety
/// `func` and `ctx` must be safe for concurrent invocation on disjoint sub-ranges of `[start, end)`.
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_par_reduce_u64(
    start: usize,
    end: usize,
    grain: usize,
    op: u32,
    init: u64,
    func: ParReduceU64ChunkFn,
    ctx: *mut c_void,
) -> u64 {
    let ctx_ptr = SendPtr(ctx);
    let tag = ReduceOpTag::from_u32(op);
    dispatch_par_reduce_raw(
        start,
        end,
        grain,
        init,
        move |s, e| {
            // SAFETY: Disjoint sub-range `[s, e)`.
            unsafe { func(s, e, ctx_ptr.as_ptr()) }
        },
        move |a, b| match tag {
            ReduceOpTag::Add => a.wrapping_add(b),
            ReduceOpTag::Mul => a.wrapping_mul(b),
            ReduceOpTag::Min => a.min(b),
            ReduceOpTag::Max => a.max(b),
            ReduceOpTag::BitAnd => a & b,
            ReduceOpTag::BitOr => a | b,
            ReduceOpTag::BitXor => a ^ b,
        },
    )
}

/// C-ABI `par_join`: executes `fn_a(ctx_a)` and `fn_b(ctx_b)` in parallel on the work-stealing pool.
///
/// # Safety
/// `(fn_a, ctx_a)` and `(fn_b, ctx_b)` must access disjoint mutable state (or only atomics / RO data).
#[no_mangle]
pub unsafe extern "C" fn noesis_rt_par_join(
    fn_a: ParJoinBranchFn,
    ctx_a: *mut c_void,
    fn_b: ParJoinBranchFn,
    ctx_b: *mut c_void,
) {
    let ptr_a = SendPtr(ctx_a);
    let ptr_b = SendPtr(ctx_b);
    dispatch_par_join_raw(
        move || {
            // SAFETY: Verified disjoint parallel arm A.
            unsafe { fn_a(ptr_a.as_ptr()) };
        },
        move || {
            // SAFETY: Verified disjoint parallel arm B.
            unsafe { fn_b(ptr_b.as_ptr()) };
        },
    );
}

/// C-ABI runtime function table bound into `dlopen`-loaded Noesis parallel `.so` libraries via
/// `noesis_rt_bind_vtable`.
#[repr(C)]
pub struct NoesisParallelVTable {
    pub abi_version: u32,
    pub par_for: unsafe extern "C" fn(usize, usize, usize, ParForChunkFn, *mut c_void),
    pub par_reduce_f64: unsafe extern "C" fn(
        usize,
        usize,
        usize,
        u32,
        f64,
        ParReduceF64ChunkFn,
        *mut c_void,
    ) -> f64,
    pub par_reduce_f32: unsafe extern "C" fn(
        usize,
        usize,
        usize,
        u32,
        f32,
        ParReduceF32ChunkFn,
        *mut c_void,
    ) -> f32,
    pub par_reduce_i64: unsafe extern "C" fn(
        usize,
        usize,
        usize,
        u32,
        i64,
        ParReduceI64ChunkFn,
        *mut c_void,
    ) -> i64,
    pub par_reduce_u64: unsafe extern "C" fn(
        usize,
        usize,
        usize,
        u32,
        u64,
        ParReduceU64ChunkFn,
        *mut c_void,
    ) -> u64,
    pub par_join: unsafe extern "C" fn(ParJoinBranchFn, *mut c_void, ParJoinBranchFn, *mut c_void),
    pub atomic_load_u32: unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32) -> u32,
    pub atomic_store_u32: unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32, u32),
    pub atomic_fetch_add_u32:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32, u32) -> u32,
    pub atomic_fetch_sub_u32:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32, u32) -> u32,
    pub atomic_fetch_and_u32:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32, u32) -> u32,
    pub atomic_fetch_or_u32:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32, u32) -> u32,
    pub atomic_fetch_xor_u32:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32, u32) -> u32,
    pub atomic_cas_u32:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU32, u32, u32, u32) -> bool,
    pub atomic_load_u64: unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u32) -> u64,
    pub atomic_store_u64: unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u64, u32),
    pub atomic_fetch_add_u64:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u64, u32) -> u64,
    pub atomic_fetch_sub_u64:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u64, u32) -> u64,
    pub atomic_fetch_and_u64:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u64, u32) -> u64,
    pub atomic_fetch_or_u64:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u64, u32) -> u64,
    pub atomic_fetch_xor_u64:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u64, u32) -> u64,
    pub atomic_cas_u64:
        unsafe extern "C" fn(*const std::sync::atomic::AtomicU64, u64, u64, u32) -> bool,
}

/// ABI version tag embedded in [`NoesisParallelVTable`].
pub const NOESIS_PARALLEL_ABI_VERSION: u32 = 1;

/// Static process-wide runtime vtable passed to `dlopen`-loaded Noesis parallel `.so` libraries.
pub static NOESIS_PARALLEL_VTABLE: NoesisParallelVTable = NoesisParallelVTable {
    abi_version: NOESIS_PARALLEL_ABI_VERSION,
    par_for: noesis_rt_par_for,
    par_reduce_f64: noesis_rt_par_reduce_f64,
    par_reduce_f32: noesis_rt_par_reduce_f32,
    par_reduce_i64: noesis_rt_par_reduce_i64,
    par_reduce_u64: noesis_rt_par_reduce_u64,
    par_join: noesis_rt_par_join,
    atomic_load_u32: noesis_atomic_load_u32,
    atomic_store_u32: noesis_atomic_store_u32,
    atomic_fetch_add_u32: noesis_atomic_fetch_add_u32,
    atomic_fetch_sub_u32: noesis_atomic_fetch_sub_u32,
    atomic_fetch_and_u32: noesis_atomic_fetch_and_u32,
    atomic_fetch_or_u32: noesis_atomic_fetch_or_u32,
    atomic_fetch_xor_u32: noesis_atomic_fetch_xor_u32,
    atomic_cas_u32: noesis_atomic_cas_u32,
    atomic_load_u64: noesis_atomic_load_u64,
    atomic_store_u64: noesis_atomic_store_u64,
    atomic_fetch_add_u64: noesis_atomic_fetch_add_u64,
    atomic_fetch_sub_u64: noesis_atomic_fetch_sub_u64,
    atomic_fetch_and_u64: noesis_atomic_fetch_and_u64,
    atomic_fetch_or_u64: noesis_atomic_fetch_or_u64,
    atomic_fetch_xor_u64: noesis_atomic_fetch_xor_u64,
    atomic_cas_u64: noesis_atomic_cas_u64,
};

/// Returns a static reference to [`NOESIS_PARALLEL_VTABLE`].
#[inline]
pub fn noesis_parallel_vtable() -> &'static NoesisParallelVTable {
    &NOESIS_PARALLEL_VTABLE
}
