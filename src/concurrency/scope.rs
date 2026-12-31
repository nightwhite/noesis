//! Structured concurrency (`task::scope`), tracked detached background work (`InFlightTracker`),
//! cancellation-safe `select2`, and bounded `timeout`.
//!
//! Guarantees:
//! - [`task::scope`] joins EVERY spawned child before returning (zero leaked tasks/threads) and
//!   immediately cancels sibling tasks via the scope's [`CancelToken`] on any child error or panic.
//! - [`InFlightTracker`] tracks detached background tasks via RAII guards and supports graceful
//!   [`InFlightTracker::shutdown_drain`] returning `Ok(DrainReport)` or `Err(DrainTimeout { remaining })`.
//! - [`select2`], [`select2_cancelable`], and [`select2_timeout`] are 100% cancellation-safe:
//!   messages on the non-selected channel are NEVER popped or dropped.

use std::any::Any;
use std::convert::Infallible;
use std::error::Error;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use super::cancel::{CancelListenerId, CancelToken};
use super::channels::{oneshot, CancelRecvTimeoutError, SelectSignal, Selectable};

fn panic_payload_to_string(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

// ============================================================================
// Structured Concurrency: task::scope
// ============================================================================

/// Error returned by [`task::scope`] when the scope body or any child task fails or panics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopeError {
    /// One or more spawned child tasks returned `Err`.
    TaskFailed { errors: Vec<String> },
    /// One or more spawned child tasks panicked.
    TaskPanicked { messages: Vec<String> },
    /// The scope closure itself panicked.
    BodyPanicked { message: String },
}

impl fmt::Display for ScopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TaskFailed { errors } => {
                write!(f, "scoped task failed: {}", errors.join("; "))
            }
            Self::TaskPanicked { messages } => {
                write!(f, "scoped task panicked: {}", messages.join("; "))
            }
            Self::BodyPanicked { message } => write!(f, "scope body panicked: {message}"),
        }
    }
}

impl Error for ScopeError {}

/// Error returned by [`ScopedTaskHandle::join`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JoinTaskError<E> {
    Failed(E),
    Panicked(String),
}

impl<E: fmt::Display> fmt::Display for JoinTaskError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed(e) => write!(f, "task failed: {e}"),
            Self::Panicked(msg) => write!(f, "task panicked: {msg}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> Error for JoinTaskError<E> {}

struct ScopeShared {
    token: CancelToken,
    errors: Mutex<Vec<String>>,
    panics: Mutex<Vec<String>>,
    active_tasks: AtomicUsize,
    spawned_tasks: AtomicUsize,
    completed_tasks: AtomicUsize,
}

impl ScopeShared {
    fn new(token: CancelToken) -> Self {
        Self {
            token,
            errors: Mutex::new(Vec::new()),
            panics: Mutex::new(Vec::new()),
            active_tasks: AtomicUsize::new(0),
            spawned_tasks: AtomicUsize::new(0),
            completed_tasks: AtomicUsize::new(0),
        }
    }
}

struct ScopeTaskGuard {
    shared: Arc<ScopeShared>,
}

impl Drop for ScopeTaskGuard {
    fn drop(&mut self) {
        self.shared.active_tasks.fetch_sub(1, Ordering::SeqCst);
        self.shared.completed_tasks.fetch_add(1, Ordering::SeqCst);
        if thread::panicking() {
            self.shared
                .token
                .cancel_with_reason("sibling task panicked");
        }
    }
}

/// Handle to a task spawned inside a [`TaskScope`].
///
/// Dropping this handle does NOT detach or leak the task: [`task::scope`] guarantees every
/// spawned task is joined before returning.
pub struct ScopedTaskHandle<'scope, T, E> {
    join_handle: thread::ScopedJoinHandle<'scope, Result<T, JoinTaskError<E>>>,
}

impl<T, E> ScopedTaskHandle<'_, T, E> {
    /// Waits for this specific task to complete and returns its typed result.
    pub fn join(self) -> Result<T, JoinTaskError<E>> {
        match self.join_handle.join() {
            Ok(res) => res,
            Err(payload) => Err(JoinTaskError::Panicked(panic_payload_to_string(&*payload))),
        }
    }
}

/// Scoped nursery passed to the closure of [`task::scope`].
pub struct TaskScope<'scope, 'env: 'scope> {
    std_scope: &'scope thread::Scope<'scope, 'env>,
    shared: Arc<ScopeShared>,
}

impl<'scope, 'env> TaskScope<'scope, 'env> {
    /// Returns the scope's shared [`CancelToken`].
    pub fn token(&self) -> &CancelToken {
        &self.shared.token
    }

    /// Creates a child [`CancelToken`] linked to this scope.
    pub fn child_token(&self) -> CancelToken {
        self.shared.token.child_token()
    }

    /// Explicitly cancels all tasks within this scope.
    pub fn cancel(&self) {
        self.shared.token.cancel();
    }

    /// Returns the number of currently executing child tasks.
    pub fn active_tasks(&self) -> usize {
        self.shared.active_tasks.load(Ordering::SeqCst)
    }

    /// Returns the total number of child tasks spawned in this scope.
    pub fn spawned_tasks(&self) -> usize {
        self.shared.spawned_tasks.load(Ordering::SeqCst)
    }

    /// Returns the number of child tasks that have finished.
    pub fn completed_tasks(&self) -> usize {
        self.shared.completed_tasks.load(Ordering::SeqCst)
    }

    /// Spawns a fallible scoped child task.
    ///
    /// If the task returns `Err(e)` or panics, the scope's [`CancelToken`] is immediately
    /// cancelled so all sibling tasks can abort cleanly. Every spawned child is guaranteed to
    /// complete before [`task::scope`] returns.
    pub fn spawn<F, T, E>(&self, f: F) -> ScopedTaskHandle<'scope, T, E>
    where
        F: FnOnce(CancelToken) -> Result<T, E> + Send + 'scope,
        T: Send + 'scope,
        E: fmt::Display + Send + 'scope,
    {
        let shared = Arc::clone(&self.shared);
        shared.active_tasks.fetch_add(1, Ordering::SeqCst);
        shared.spawned_tasks.fetch_add(1, Ordering::SeqCst);
        let tok = shared.token.child_token();

        let join_handle = self.std_scope.spawn(move || {
            let _guard = ScopeTaskGuard {
                shared: Arc::clone(&shared),
            };
            match catch_unwind(AssertUnwindSafe(|| f(tok))) {
                Ok(Ok(val)) => Ok(val),
                Ok(Err(err)) => {
                    let msg = err.to_string();
                    shared
                        .token
                        .cancel_with_reason(format!("sibling task failed: {msg}"));
                    shared
                        .errors
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(msg);
                    Err(JoinTaskError::Failed(err))
                }
                Err(payload) => {
                    let msg = panic_payload_to_string(&*payload);
                    shared
                        .token
                        .cancel_with_reason(format!("sibling task panicked: {msg}"));
                    shared
                        .panics
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(msg.clone());
                    Err(JoinTaskError::Panicked(msg))
                }
            }
        });

        ScopedTaskHandle { join_handle }
    }

    /// Spawns an infallible scoped child task (panics still auto-cancel siblings).
    pub fn spawn_ok<F, T>(&self, f: F) -> ScopedTaskHandle<'scope, T, Infallible>
    where
        F: FnOnce(CancelToken) -> T + Send + 'scope,
        T: Send + 'scope,
    {
        self.spawn(move |tok| Ok::<T, Infallible>(f(tok)))
    }
}

/// Structured concurrency entry points (`task::scope`, `task::scope_with_token`).
pub mod task {
    use super::*;

    /// Runs a structured concurrency scope backed by a fresh [`CancelToken`].
    ///
    /// Guarantees:
    /// 1. Every task spawned inside `f` completes before `scope` returns (zero leaked threads).
    /// 2. Any child returning `Err` or panicking immediately cancels the scope's [`CancelToken`]
    ///    to abort sibling tasks cooperatively.
    pub fn scope<'env, F, R>(f: F) -> Result<R, ScopeError>
    where
        F: for<'scope> FnOnce(&TaskScope<'scope, 'env>) -> R,
    {
        scope_with_token(CancelToken::new(), f)
    }

    /// Runs a structured concurrency scope linked to `parent_token`.
    ///
    /// Cancelling `parent_token` propagates into all tasks inside this scope, while errors
    /// inside this scope cancel only this scope's children and NOT `parent_token`.
    pub fn scope_with_token<'env, F, R>(parent_token: CancelToken, f: F) -> Result<R, ScopeError>
    where
        F: for<'scope> FnOnce(&TaskScope<'scope, 'env>) -> R,
    {
        let shared = Arc::new(ScopeShared::new(parent_token.child_token()));
        let body_result = thread::scope(|std_scope| {
            let task_scope = TaskScope {
                std_scope,
                shared: Arc::clone(&shared),
            };
            let res = catch_unwind(AssertUnwindSafe(|| f(&task_scope)));
            if res.is_err() {
                shared.token.cancel_with_reason("scope body panicked");
            }
            res
        });

        // At this point `std::thread::scope` has joined 100% of spawned child threads.
        debug_assert_eq!(shared.active_tasks.load(Ordering::SeqCst), 0);

        let panics = std::mem::take(&mut *shared.panics.lock().unwrap_or_else(|e| e.into_inner()));
        let errors = std::mem::take(&mut *shared.errors.lock().unwrap_or_else(|e| e.into_inner()));

        match body_result {
            Err(payload) => Err(ScopeError::BodyPanicked {
                message: panic_payload_to_string(&*payload),
            }),
            Ok(_) if !panics.is_empty() => Err(ScopeError::TaskPanicked { messages: panics }),
            Ok(_) if !errors.is_empty() => Err(ScopeError::TaskFailed { errors }),
            Ok(val) => Ok(val),
        }
    }
}

// ============================================================================
// InFlightTracker & Graceful Drain
// ============================================================================

/// Error returned by [`InFlightTracker::shutdown_drain`] when tasks remain after the deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainTimeout {
    pub remaining: usize,
}

impl fmt::Display for DrainTimeout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "shutdown drain timed out with {} task(s) still in flight",
            self.remaining
        )
    }
}

impl Error for DrainTimeout {}

/// Error returned when attempting to spawn onto a draining [`InFlightTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackerClosedError;

impl fmt::Display for TrackerClosedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("InFlightTracker is draining and no longer accepts new tasks")
    }
}

impl Error for TrackerClosedError {}

/// Summary returned when [`InFlightTracker::shutdown_drain`] completes cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainReport {
    pub total_spawned: u64,
    pub total_completed: u64,
    pub panics: usize,
    pub elapsed: Duration,
}

struct InFlightState {
    in_flight: usize,
    draining: bool,
    total_spawned: u64,
    total_completed: u64,
    panics: usize,
}

struct InFlightInner {
    token: CancelToken,
    state: Mutex<InFlightState>,
    drained_cv: Condvar,
}

/// RAII token tracking one in-flight background unit of work.
pub struct InFlightGuard {
    inner: Arc<InFlightInner>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.in_flight = guard.in_flight.saturating_sub(1);
        guard.total_completed += 1;
        if guard.in_flight == 0 {
            self.inner.drained_cv.notify_all();
        }
    }
}

/// Tracks detached background tasks and supports bounded graceful shutdown draining.
#[derive(Clone)]
pub struct InFlightTracker {
    inner: Arc<InFlightInner>,
}

impl fmt::Debug for InFlightTracker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InFlightTracker")
            .field("in_flight", &self.in_flight())
            .field("draining", &self.is_draining())
            .finish()
    }
}

impl Default for InFlightTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl InFlightTracker {
    /// Creates a new tracker with a fresh root [`CancelToken`].
    pub fn new() -> Self {
        Self::with_token(CancelToken::new())
    }

    /// Creates a new tracker linked to `token`.
    pub fn with_token(token: CancelToken) -> Self {
        Self {
            inner: Arc::new(InFlightInner {
                token,
                state: Mutex::new(InFlightState {
                    in_flight: 0,
                    draining: false,
                    total_spawned: 0,
                    total_completed: 0,
                    panics: 0,
                }),
                drained_cv: Condvar::new(),
            }),
        }
    }

    /// Returns the tracker's [`CancelToken`], which is cancelled by [`Self::shutdown_drain`].
    pub fn token(&self) -> &CancelToken {
        &self.inner.token
    }

    /// Returns the current number of active in-flight tasks.
    pub fn in_flight(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_flight
    }

    /// Returns total tasks accepted so far.
    pub fn total_spawned(&self) -> u64 {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_spawned
    }

    /// Returns total tasks completed so far.
    pub fn total_completed(&self) -> u64 {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_completed
    }

    /// Returns `true` once shutdown draining has begun.
    pub fn is_draining(&self) -> bool {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .draining
    }

    /// Acquires an RAII [`InFlightGuard`] for externally managed background work.
    pub fn acquire_guard(&self) -> Result<InFlightGuard, TrackerClosedError> {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.draining {
            return Err(TrackerClosedError);
        }
        guard.in_flight += 1;
        guard.total_spawned += 1;
        Ok(InFlightGuard {
            inner: Arc::clone(&self.inner),
        })
    }

    /// Spawns a tracked detached background task receiving a child [`CancelToken`].
    ///
    /// Returns `Err(TrackerClosedError)` once shutdown drain has started.
    pub fn spawn_detached<F>(&self, f: F) -> Result<(), TrackerClosedError>
    where
        F: FnOnce(CancelToken) + Send + 'static,
    {
        let inflight_guard = self.acquire_guard()?;
        let tok = self.inner.token.child_token();
        let inner_ref = Arc::clone(&self.inner);

        let spawned = thread::Builder::new().spawn(move || {
            let _guard = inflight_guard;
            if catch_unwind(AssertUnwindSafe(|| f(tok))).is_err() {
                let mut st = inner_ref.state.lock().unwrap_or_else(|e| e.into_inner());
                st.panics += 1;
            }
        });

        if spawned.is_err() {
            return Err(TrackerClosedError);
        }
        Ok(())
    }

    /// Initiates graceful shutdown: stops accepting new tasks, cancels the tracker's
    /// [`CancelToken`], and waits up to `timeout` for `in_flight() == 0`.
    pub fn shutdown_drain(&self, timeout: Duration) -> Result<DrainReport, DrainTimeout> {
        {
            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.draining = true;
        }
        self.inner.token.cancel_with_reason("shutdown_drain");
        self.wait_drained(timeout)
    }

    /// Waits up to `timeout` for all currently in-flight tasks to finish without cancelling
    /// the tracker's token (still stops accepting new spawns).
    pub fn drain(&self, timeout: Duration) -> Result<DrainReport, DrainTimeout> {
        {
            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.draining = true;
        }
        self.wait_drained(timeout)
    }

    fn wait_drained(&self, timeout: Duration) -> Result<DrainReport, DrainTimeout> {
        let start = Instant::now();
        let deadline = start + timeout;
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.in_flight > 0 {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return Err(DrainTimeout {
                    remaining: guard.in_flight,
                });
            };
            let (g, res) = self
                .inner
                .drained_cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
            if res.timed_out() && guard.in_flight > 0 {
                return Err(DrainTimeout {
                    remaining: guard.in_flight,
                });
            }
        }
        Ok(DrainReport {
            total_spawned: guard.total_spawned,
            total_completed: guard.total_completed,
            panics: guard.panics,
            elapsed: start.elapsed(),
        })
    }
}

// ============================================================================
// Cancellation-Safe select2
// ============================================================================

/// Result of racing two selectable channels with [`select2`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Select2<A, B> {
    First(A),
    Second(B),
}

/// Result of racing two selectable channels with [`select2_cancelable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Select2Cancel<A, B> {
    First(A),
    Second(B),
    Cancelled,
}

/// Result of racing two selectable channels with [`select2_timeout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Select2Timeout<A, B> {
    First(A),
    Second(B),
    Timeout,
}

static SELECT_FAIRNESS: AtomicUsize = AtomicUsize::new(0);

fn poll_pair_fair<A: Selectable, B: Selectable>(
    a: &A,
    b: &B,
) -> Option<Select2<A::Output, B::Output>> {
    let first_a = SELECT_FAIRNESS.fetch_add(1, Ordering::Relaxed) % 2 == 0;
    if first_a {
        if let Some(v) = a.try_poll() {
            return Some(Select2::First(v));
        }
        if let Some(v) = b.try_poll() {
            return Some(Select2::Second(v));
        }
    } else {
        if let Some(v) = b.try_poll() {
            return Some(Select2::Second(v));
        }
        if let Some(v) = a.try_poll() {
            return Some(Select2::First(v));
        }
    }
    None
}

struct SelectGuard<'a, S: Selectable> {
    src: &'a S,
    id: u64,
}

impl<S: Selectable> Drop for SelectGuard<'_, S> {
    fn drop(&mut self) {
        self.src.unregister_signal(self.id);
    }
}

struct TokenSignalGuard<'a> {
    token: &'a CancelToken,
    id: CancelListenerId,
}

impl Drop for TokenSignalGuard<'_> {
    fn drop(&mut self) {
        self.token.unregister(self.id);
    }
}

/// Races two selectable channels (`mpsc::Receiver` / `oneshot::Receiver` in any combination)
/// with 100% **cancellation safety**: only the winning branch is consumed; any message on the
/// non-selected branch stays intact in its channel.
pub fn select2<A: Selectable, B: Selectable>(a: &A, b: &B) -> Select2<A::Output, B::Output> {
    if let Some(res) = poll_pair_fair(a, b) {
        return res;
    }
    let signal = SelectSignal::new();
    let _ga = SelectGuard {
        src: a,
        id: a.register_signal(Arc::clone(&signal)),
    };
    let _gb = SelectGuard {
        src: b,
        id: b.register_signal(Arc::clone(&signal)),
    };
    loop {
        if let Some(res) = poll_pair_fair(a, b) {
            return res;
        }
        signal.wait();
    }
}

/// Cancellation-safe `select2` that returns [`Select2Cancel::Cancelled`] immediately when
/// `token` fires, without consuming from either channel.
pub fn select2_cancelable<A: Selectable, B: Selectable>(
    a: &A,
    b: &B,
    token: &CancelToken,
) -> Select2Cancel<A::Output, B::Output> {
    if token.is_cancelled() {
        return Select2Cancel::Cancelled;
    }
    if let Some(res) = poll_pair_fair(a, b) {
        return match res {
            Select2::First(v) => Select2Cancel::First(v),
            Select2::Second(v) => Select2Cancel::Second(v),
        };
    }

    let signal = SelectSignal::new();
    let _ga = SelectGuard {
        src: a,
        id: a.register_signal(Arc::clone(&signal)),
    };
    let _gb = SelectGuard {
        src: b,
        id: b.register_signal(Arc::clone(&signal)),
    };
    let sig_cb = Arc::clone(&signal);
    let _gt = TokenSignalGuard {
        token,
        id: token.on_cancel(move || sig_cb.notify()),
    };

    loop {
        if token.is_cancelled() {
            return Select2Cancel::Cancelled;
        }
        if let Some(res) = poll_pair_fair(a, b) {
            return match res {
                Select2::First(v) => Select2Cancel::First(v),
                Select2::Second(v) => Select2Cancel::Second(v),
            };
        }
        signal.wait();
    }
}

/// Cancellation-safe `select2` bounded by `dur`, never consuming from either channel on timeout.
pub fn select2_timeout<A: Selectable, B: Selectable>(
    a: &A,
    b: &B,
    dur: Duration,
) -> Select2Timeout<A::Output, B::Output> {
    if let Some(res) = poll_pair_fair(a, b) {
        return match res {
            Select2::First(v) => Select2Timeout::First(v),
            Select2::Second(v) => Select2Timeout::Second(v),
        };
    }

    let deadline = Instant::now() + dur;
    let signal = SelectSignal::new();
    let _ga = SelectGuard {
        src: a,
        id: a.register_signal(Arc::clone(&signal)),
    };
    let _gb = SelectGuard {
        src: b,
        id: b.register_signal(Arc::clone(&signal)),
    };

    loop {
        if let Some(res) = poll_pair_fair(a, b) {
            return match res {
                Select2::First(v) => Select2Timeout::First(v),
                Select2::Second(v) => Select2Timeout::Second(v),
            };
        }
        if !signal.wait_until(deadline) {
            // Re-poll once more right at deadline before declaring Timeout.
            if let Some(res) = poll_pair_fair(a, b) {
                return match res {
                    Select2::First(v) => Select2Timeout::First(v),
                    Select2::Second(v) => Select2Timeout::Second(v),
                };
            }
            return Select2Timeout::Timeout;
        }
    }
}

// ============================================================================
// Bounded Timeout Helper
// ============================================================================

/// Error returned by [`timeout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TimeoutError {
    Elapsed(Duration),
    Cancelled,
    Panicked(String),
}

impl fmt::Display for TimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Elapsed(d) => write!(f, "operation timed out after {d:?}"),
            Self::Cancelled => f.write_str("operation cancelled by CancelToken"),
            Self::Panicked(msg) => write!(f, "operation panicked: {msg}"),
        }
    }
}

impl Error for TimeoutError {}

/// Executes `op` with a child [`CancelToken`] bounded by `dur` and linked to `token`.
///
/// - If `op` finishes before `dur`, returns `Ok(val)`.
/// - If `dur` elapses first, cancels the operation's child token (leaving `token` uncancelled!)
///   and returns `Err(TimeoutError::Elapsed(dur))`.
/// - If `token` cancels first, returns `Err(TimeoutError::Cancelled)` immediately.
pub fn timeout<F, T>(dur: Duration, token: &CancelToken, op: F) -> Result<T, TimeoutError>
where
    F: FnOnce(CancelToken) -> T + Send + 'static,
    T: Send + 'static,
{
    if token.is_cancelled() {
        return Err(TimeoutError::Cancelled);
    }

    let op_token = token.child_token();
    let op_token_worker = op_token.clone();
    let (tx, rx) = oneshot::channel::<Result<T, String>>();

    let spawn_res = thread::Builder::new().spawn(move || {
        let out = match catch_unwind(AssertUnwindSafe(|| op(op_token_worker))) {
            Ok(val) => Ok(val),
            Err(payload) => Err(panic_payload_to_string(&*payload)),
        };
        let _ = tx.send(out);
    });
    if let Err(err) = spawn_res {
        op_token.cancel_with_reason("spawn failed");
        return Err(TimeoutError::Panicked(format!(
            "failed to spawn timeout worker: {err}"
        )));
    }

    match rx.recv_timeout_cancelable(dur, token) {
        Ok(Ok(val)) => Ok(val),
        Ok(Err(panic_msg)) => Err(TimeoutError::Panicked(panic_msg)),
        Err(CancelRecvTimeoutError::Timeout) => {
            op_token.cancel_with_reason("timeout elapsed");
            Err(TimeoutError::Elapsed(dur))
        }
        Err(CancelRecvTimeoutError::Cancelled) => {
            op_token.cancel_with_reason("parent cancelled");
            Err(TimeoutError::Cancelled)
        }
        Err(CancelRecvTimeoutError::Disconnected) => Err(TimeoutError::Panicked(
            "timeout worker terminated without result".to_string(),
        )),
    }
}
