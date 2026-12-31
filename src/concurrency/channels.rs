//! Bounded backpressured `mpsc` and single-shot `oneshot` channels with cancellation,
//! timeout, and cancellation-safe `select2` integration.
//!
//! Zero external Cargo dependencies; strictly FIFO; zero busy-waiting; instant wakeup on
//! [`CancelToken`] cancellation.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use super::cancel::{CancelListenerId, CancelToken};

// ============================================================================
// Shared Error Types
// ============================================================================

/// Error returned when sending to a channel whose receiver has been dropped or closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SendError<T>(pub T);

impl<T> fmt::Display for SendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("sending on a closed channel")
    }
}

impl<T: fmt::Debug> Error for SendError<T> {}

/// Error returned by non-blocking [`mpsc::Sender::try_send`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrySendError<T> {
    Full(T),
    Disconnected(T),
}

impl<T> fmt::Display for TrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("bounded channel is full"),
            Self::Disconnected(_) => f.write_str("sending on a closed channel"),
        }
    }
}

impl<T: fmt::Debug> Error for TrySendError<T> {}

/// Error returned by [`mpsc::Sender::send_timeout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SendTimeoutError<T> {
    Timeout(T),
    Disconnected(T),
}

impl<T> fmt::Display for SendTimeoutError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout(_) => f.write_str("timed out waiting for channel capacity"),
            Self::Disconnected(_) => f.write_str("sending on a closed channel"),
        }
    }
}

impl<T: fmt::Debug> Error for SendTimeoutError<T> {}

/// Error returned by [`mpsc::Sender::send_cancelable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelSendError<T> {
    Cancelled(T),
    Disconnected(T),
}

impl<T> fmt::Display for CancelSendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled(_) => f.write_str("send cancelled by CancelToken"),
            Self::Disconnected(_) => f.write_str("sending on a closed channel"),
        }
    }
}

impl<T: fmt::Debug> Error for CancelSendError<T> {}

/// Error returned by [`mpsc::Sender::send_timeout_cancelable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelSendTimeoutError<T> {
    Cancelled(T),
    Timeout(T),
    Disconnected(T),
}

impl<T> fmt::Display for CancelSendTimeoutError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled(_) => f.write_str("send cancelled by CancelToken"),
            Self::Timeout(_) => f.write_str("timed out waiting for channel capacity"),
            Self::Disconnected(_) => f.write_str("sending on a closed channel"),
        }
    }
}

impl<T: fmt::Debug> Error for CancelSendTimeoutError<T> {}

/// Error returned when receiving from an empty channel whose senders have all disconnected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecvError {
    Disconnected,
}

impl fmt::Display for RecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("receiving on a closed and empty channel")
    }
}

impl Error for RecvError {}

/// Error returned by non-blocking `try_recv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryRecvError {
    Empty,
    Disconnected,
}

impl fmt::Display for TryRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("channel is currently empty"),
            Self::Disconnected => f.write_str("receiving on a closed and empty channel"),
        }
    }
}

impl Error for TryRecvError {}

/// Error returned by `recv_timeout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecvTimeoutError {
    Timeout,
    Disconnected,
}

impl fmt::Display for RecvTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => f.write_str("timed out waiting for message"),
            Self::Disconnected => f.write_str("receiving on a closed and empty channel"),
        }
    }
}

impl Error for RecvTimeoutError {}

/// Error returned by `recv_cancelable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelRecvError {
    Cancelled,
    Disconnected,
}

impl fmt::Display for CancelRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("receive cancelled by CancelToken"),
            Self::Disconnected => f.write_str("receiving on a closed and empty channel"),
        }
    }
}

impl Error for CancelRecvError {}

/// Error returned by `recv_timeout_cancelable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelRecvTimeoutError {
    Cancelled,
    Timeout,
    Disconnected,
}

impl fmt::Display for CancelRecvTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("receive cancelled by CancelToken"),
            Self::Timeout => f.write_str("timed out waiting for message"),
            Self::Disconnected => f.write_str("receiving on a closed and empty channel"),
        }
    }
}

impl Error for CancelRecvTimeoutError {}

// ============================================================================
// Cancellation-Safe Select Signal & Selectable Trait
// ============================================================================

/// Internal wakeup signal shared between a `select2` waiter and selectable channels.
pub struct SelectSignal {
    ready: Mutex<bool>,
    cv: Condvar,
}

impl SelectSignal {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            ready: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    pub(crate) fn notify(&self) {
        let mut ready = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        *ready = true;
        self.cv.notify_all();
    }

    pub(crate) fn wait(&self) {
        let mut ready = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        while !*ready {
            ready = self.cv.wait(ready).unwrap_or_else(|e| e.into_inner());
        }
        *ready = false;
    }

    /// Waits until notified or `deadline` elapses. Returns `true` if notified, `false` if timed out.
    pub(crate) fn wait_until(&self, deadline: Instant) -> bool {
        let mut ready = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        while !*ready {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let (g, res) = self
                .cv
                .wait_timeout(ready, remaining)
                .unwrap_or_else(|e| e.into_inner());
            ready = g;
            if res.timed_out() && !*ready {
                return false;
            }
        }
        *ready = false;
        true
    }
}

/// Trait implemented by channel receivers that can be raced in [`crate::concurrency::scope::select2`]
/// with 100% cancellation safety (items are ONLY popped when that branch is selected).
pub trait Selectable {
    type Output;

    /// Non-blocking readiness check that consumes an item ONLY when immediately ready.
    fn try_poll(&self) -> Option<Self::Output>;

    /// Registers a wakeup signal invoked when readiness may change.
    fn register_signal(&self, signal: Arc<SelectSignal>) -> u64;

    /// Unregisters a previously registered wakeup signal.
    fn unregister_signal(&self, id: u64);
}

impl<S: Selectable + ?Sized> Selectable for &S {
    type Output = S::Output;

    fn try_poll(&self) -> Option<Self::Output> {
        (**self).try_poll()
    }

    fn register_signal(&self, signal: Arc<SelectSignal>) -> u64 {
        (**self).register_signal(signal)
    }

    fn unregister_signal(&self, id: u64) {
        (**self).unregister_signal(id)
    }
}

/// Helper RAII guard to unregister a `CancelToken` listener on scope exit.
struct UnregisterListener<'a> {
    token: &'a CancelToken,
    id: CancelListenerId,
}

impl Drop for UnregisterListener<'_> {
    fn drop(&mut self) {
        self.token.unregister(self.id);
    }
}

fn collect_live_signals(waiters: &mut Vec<(u64, Weak<SelectSignal>)>) -> Vec<Arc<SelectSignal>> {
    let mut live = Vec::new();
    waiters.retain(|(_, w)| {
        if let Some(arc) = w.upgrade() {
            live.push(arc);
            true
        } else {
            false
        }
    });
    live
}

fn notify_signals(signals: Vec<Arc<SelectSignal>>) {
    for sig in signals {
        sig.notify();
    }
}

// ============================================================================
// Bounded Multi-Producer, Single-Consumer (`mpsc`) Channel
// ============================================================================

pub mod mpsc {
    use super::*;

    struct MpscState<T> {
        queue: VecDeque<T>,
        capacity: usize,
        sender_count: usize,
        receiver_closed: bool,
        next_waiter_id: u64,
        recv_waiters: Vec<(u64, Weak<SelectSignal>)>,
        send_waiters: Vec<(u64, Weak<SelectSignal>)>,
    }

    struct MpscShared<T> {
        state: Mutex<MpscState<T>>,
        not_full: Condvar,
        not_empty: Condvar,
    }

    struct MpscSendWaiterGuard<'a, T> {
        shared: &'a MpscShared<T>,
        id: u64,
    }

    impl<T> Drop for MpscSendWaiterGuard<'_, T> {
        fn drop(&mut self) {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard
                .send_waiters
                .iter()
                .position(|(wid, _)| *wid == self.id)
            {
                guard.send_waiters.swap_remove(pos);
            }
        }
    }

    struct MpscRecvWaiterGuard<'a, T> {
        shared: &'a MpscShared<T>,
        id: u64,
    }

    impl<T> Drop for MpscRecvWaiterGuard<'_, T> {
        fn drop(&mut self) {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard
                .recv_waiters
                .iter()
                .position(|(wid, _)| *wid == self.id)
            {
                guard.recv_waiters.swap_remove(pos);
            }
        }
    }

    /// Creates a bounded multi-producer, single-consumer channel with strict backpressure.
    ///
    /// # Panics
    /// Panics if `capacity == 0`.
    pub fn channel<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
        assert!(capacity > 0, "mpsc::channel capacity must be >= 1");
        let shared = Arc::new(MpscShared {
            state: Mutex::new(MpscState {
                queue: VecDeque::with_capacity(capacity.min(1024)),
                capacity,
                sender_count: 1,
                receiver_closed: false,
                next_waiter_id: 1,
                recv_waiters: Vec::new(),
                send_waiters: Vec::new(),
            }),
            not_full: Condvar::new(),
            not_empty: Condvar::new(),
        });
        (
            Sender {
                shared: Arc::clone(&shared),
            },
            Receiver { shared },
        )
    }

    /// Sending half of a bounded [`mpsc`] channel. Cloneable for multiple producers.
    pub struct Sender<T> {
        shared: Arc<MpscShared<T>>,
    }

    impl<T> fmt::Debug for Sender<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("mpsc::Sender")
                .field("capacity", &self.capacity())
                .field("len", &self.len())
                .field("closed", &self.is_closed())
                .finish()
        }
    }

    impl<T> Clone for Sender<T> {
        fn clone(&self) -> Self {
            {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.sender_count += 1;
            }
            Self {
                shared: Arc::clone(&self.shared),
            }
        }
    }

    impl<T> Drop for Sender<T> {
        fn drop(&mut self) {
            let signals = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.sender_count -= 1;
                if guard.sender_count == 0 {
                    self.shared.not_empty.notify_all();
                    collect_live_signals(&mut guard.recv_waiters)
                } else {
                    Vec::new()
                }
            };
            notify_signals(signals);
        }
    }

    impl<T> Sender<T> {
        /// Returns the configured maximum buffer capacity.
        pub fn capacity(&self) -> usize {
            let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.capacity
        }

        /// Returns the current number of buffered items.
        pub fn len(&self) -> usize {
            let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.queue.len()
        }

        /// Returns `true` if the buffer currently has no items.
        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        /// Returns `true` if the buffer is currently at capacity.
        pub fn is_full(&self) -> bool {
            let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.queue.len() >= guard.capacity
        }

        /// Returns `true` if the receiver has been closed or dropped.
        pub fn is_closed(&self) -> bool {
            let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.receiver_closed
        }

        fn register_send_signal(&self, signal: Arc<SelectSignal>) -> u64 {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let id = guard.next_waiter_id;
            guard.next_waiter_id = guard.next_waiter_id.wrapping_add(1).max(1);
            guard.send_waiters.push((id, Arc::downgrade(&signal)));
            id
        }

        /// Non-blocking send; returns `Err(TrySendError::Full(value))` when at capacity.
        pub fn try_send(&self, value: T) -> Result<(), TrySendError<T>> {
            let signals = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.receiver_closed {
                    return Err(TrySendError::Disconnected(value));
                }
                if guard.queue.len() >= guard.capacity {
                    return Err(TrySendError::Full(value));
                }
                guard.queue.push_back(value);
                self.shared.not_empty.notify_one();
                collect_live_signals(&mut guard.recv_waiters)
            };
            notify_signals(signals);
            Ok(())
        }

        /// Blocking send; applies backpressure by waiting until buffer capacity is available.
        pub fn send(&self, value: T) -> Result<(), SendError<T>> {
            let signals = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if guard.receiver_closed {
                        return Err(SendError(value));
                    }
                    if guard.queue.len() < guard.capacity {
                        guard.queue.push_back(value);
                        self.shared.not_empty.notify_one();
                        break collect_live_signals(&mut guard.recv_waiters);
                    }
                    guard = self
                        .shared
                        .not_full
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
            };
            notify_signals(signals);
            Ok(())
        }

        /// Blocking send bounded by `timeout`.
        pub fn send_timeout(&self, value: T, timeout: Duration) -> Result<(), SendTimeoutError<T>> {
            let deadline = Instant::now() + timeout;
            let signals = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if guard.receiver_closed {
                        return Err(SendTimeoutError::Disconnected(value));
                    }
                    if guard.queue.len() < guard.capacity {
                        guard.queue.push_back(value);
                        self.shared.not_empty.notify_one();
                        break collect_live_signals(&mut guard.recv_waiters);
                    }
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        return Err(SendTimeoutError::Timeout(value));
                    };
                    let (g, res) = self
                        .shared
                        .not_full
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if res.timed_out()
                        && guard.queue.len() >= guard.capacity
                        && !guard.receiver_closed
                    {
                        return Err(SendTimeoutError::Timeout(value));
                    }
                }
            };
            notify_signals(signals);
            Ok(())
        }

        /// Blocking send that wakes immediately with `Err(CancelSendError::Cancelled(value))`
        /// if `token` is cancelled while waiting for buffer space.
        pub fn send_cancelable(
            &self,
            mut value: T,
            token: &CancelToken,
        ) -> Result<(), CancelSendError<T>> {
            if token.is_cancelled() {
                return Err(CancelSendError::Cancelled(value));
            }
            match self.try_send(value) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(v)) => return Err(CancelSendError::Disconnected(v)),
                Err(TrySendError::Full(v)) => value = v,
            }

            let signal = SelectSignal::new();
            let _wg = MpscSendWaiterGuard {
                shared: &self.shared,
                id: self.register_send_signal(Arc::clone(&signal)),
            };
            let sig_cb = Arc::clone(&signal);
            let _unreg = UnregisterListener {
                token,
                id: token.on_cancel(move || sig_cb.notify()),
            };

            loop {
                if token.is_cancelled() {
                    return Err(CancelSendError::Cancelled(value));
                }
                match self.try_send(value) {
                    Ok(()) => return Ok(()),
                    Err(TrySendError::Disconnected(v)) => {
                        return Err(CancelSendError::Disconnected(v))
                    }
                    Err(TrySendError::Full(v)) => value = v,
                }
                signal.wait();
            }
        }

        /// Blocking send bounded by both `timeout` and `token`.
        pub fn send_timeout_cancelable(
            &self,
            mut value: T,
            timeout: Duration,
            token: &CancelToken,
        ) -> Result<(), CancelSendTimeoutError<T>> {
            if token.is_cancelled() {
                return Err(CancelSendTimeoutError::Cancelled(value));
            }
            match self.try_send(value) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(v)) => {
                    return Err(CancelSendTimeoutError::Disconnected(v))
                }
                Err(TrySendError::Full(v)) => value = v,
            }

            let deadline = Instant::now() + timeout;
            let signal = SelectSignal::new();
            let _wg = MpscSendWaiterGuard {
                shared: &self.shared,
                id: self.register_send_signal(Arc::clone(&signal)),
            };
            let sig_cb = Arc::clone(&signal);
            let _unreg = UnregisterListener {
                token,
                id: token.on_cancel(move || sig_cb.notify()),
            };

            loop {
                if token.is_cancelled() {
                    return Err(CancelSendTimeoutError::Cancelled(value));
                }
                match self.try_send(value) {
                    Ok(()) => return Ok(()),
                    Err(TrySendError::Disconnected(v)) => {
                        return Err(CancelSendTimeoutError::Disconnected(v))
                    }
                    Err(TrySendError::Full(v)) => value = v,
                }
                if !signal.wait_until(deadline) {
                    if token.is_cancelled() {
                        return Err(CancelSendTimeoutError::Cancelled(value));
                    }
                    return match self.try_send(value) {
                        Ok(()) => Ok(()),
                        Err(TrySendError::Disconnected(v)) => {
                            Err(CancelSendTimeoutError::Disconnected(v))
                        }
                        Err(TrySendError::Full(v)) => Err(CancelSendTimeoutError::Timeout(v)),
                    };
                }
            }
        }
    }

    /// Receiving half of a bounded [`mpsc`] channel. Single consumer (not `Clone`).
    pub struct Receiver<T> {
        shared: Arc<MpscShared<T>>,
    }

    impl<T> fmt::Debug for Receiver<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("mpsc::Receiver")
                .field("capacity", &self.capacity())
                .field("len", &self.len())
                .finish()
        }
    }

    impl<T> Drop for Receiver<T> {
        fn drop(&mut self) {
            self.close();
        }
    }

    impl<T> Receiver<T> {
        /// Closes the receiving end so no further sends succeed, while allowing already
        /// buffered items to be drained.
        pub fn close(&self) {
            let signals = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.receiver_closed = true;
                self.shared.not_full.notify_all();
                collect_live_signals(&mut guard.send_waiters)
            };
            notify_signals(signals);
        }

        /// Returns the configured maximum buffer capacity.
        pub fn capacity(&self) -> usize {
            let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.capacity
        }

        /// Returns the current number of buffered items.
        pub fn len(&self) -> usize {
            let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.queue.len()
        }

        /// Returns `true` if no items are currently buffered.
        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        /// Non-blocking receive; drains buffered items even after all senders drop.
        pub fn try_recv(&self) -> Result<T, TryRecvError> {
            let (res, signals) = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(val) = guard.queue.pop_front() {
                    self.shared.not_full.notify_one();
                    let sigs = collect_live_signals(&mut guard.send_waiters);
                    (Ok(val), sigs)
                } else if guard.sender_count == 0 {
                    (Err(TryRecvError::Disconnected), Vec::new())
                } else {
                    (Err(TryRecvError::Empty), Vec::new())
                }
            };
            notify_signals(signals);
            res
        }

        /// Blocking receive; drains buffered items before reporting disconnection.
        pub fn recv(&self) -> Result<T, RecvError> {
            let (res, signals) = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(val) = guard.queue.pop_front() {
                        self.shared.not_full.notify_one();
                        let sigs = collect_live_signals(&mut guard.send_waiters);
                        break (Ok(val), sigs);
                    }
                    if guard.sender_count == 0 {
                        break (Err(RecvError::Disconnected), Vec::new());
                    }
                    guard = self
                        .shared
                        .not_empty
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
            };
            notify_signals(signals);
            res
        }

        /// Blocking receive bounded by `timeout`.
        pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
            let deadline = Instant::now() + timeout;
            let (res, signals) = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(val) = guard.queue.pop_front() {
                        self.shared.not_full.notify_one();
                        let sigs = collect_live_signals(&mut guard.send_waiters);
                        break (Ok(val), sigs);
                    }
                    if guard.sender_count == 0 {
                        break (Err(RecvTimeoutError::Disconnected), Vec::new());
                    }
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        break (Err(RecvTimeoutError::Timeout), Vec::new());
                    };
                    let (g, res) = self
                        .shared
                        .not_empty
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if res.timed_out() && guard.queue.is_empty() && guard.sender_count > 0 {
                        break (Err(RecvTimeoutError::Timeout), Vec::new());
                    }
                }
            };
            notify_signals(signals);
            res
        }

        /// Blocking receive that wakes immediately with `Err(CancelRecvError::Cancelled)`
        /// when `token` fires.
        pub fn recv_cancelable(&self, token: &CancelToken) -> Result<T, CancelRecvError> {
            if token.is_cancelled() {
                return Err(CancelRecvError::Cancelled);
            }
            match self.try_recv() {
                Ok(val) => return Ok(val),
                Err(TryRecvError::Disconnected) => return Err(CancelRecvError::Disconnected),
                Err(TryRecvError::Empty) => {}
            }

            let signal = SelectSignal::new();
            let _wg = MpscRecvWaiterGuard {
                shared: &self.shared,
                id: self.register_signal(Arc::clone(&signal)),
            };
            let sig_cb = Arc::clone(&signal);
            let _unreg = UnregisterListener {
                token,
                id: token.on_cancel(move || sig_cb.notify()),
            };

            loop {
                if token.is_cancelled() {
                    return Err(CancelRecvError::Cancelled);
                }
                match self.try_recv() {
                    Ok(val) => return Ok(val),
                    Err(TryRecvError::Disconnected) => return Err(CancelRecvError::Disconnected),
                    Err(TryRecvError::Empty) => {}
                }
                signal.wait();
            }
        }

        /// Blocking receive bounded by both `timeout` and `token`.
        pub fn recv_timeout_cancelable(
            &self,
            timeout: Duration,
            token: &CancelToken,
        ) -> Result<T, CancelRecvTimeoutError> {
            if token.is_cancelled() {
                return Err(CancelRecvTimeoutError::Cancelled);
            }
            match self.try_recv() {
                Ok(val) => return Ok(val),
                Err(TryRecvError::Disconnected) => {
                    return Err(CancelRecvTimeoutError::Disconnected)
                }
                Err(TryRecvError::Empty) => {}
            }

            let deadline = Instant::now() + timeout;
            let signal = SelectSignal::new();
            let _wg = MpscRecvWaiterGuard {
                shared: &self.shared,
                id: self.register_signal(Arc::clone(&signal)),
            };
            let sig_cb = Arc::clone(&signal);
            let _unreg = UnregisterListener {
                token,
                id: token.on_cancel(move || sig_cb.notify()),
            };

            loop {
                if token.is_cancelled() {
                    return Err(CancelRecvTimeoutError::Cancelled);
                }
                match self.try_recv() {
                    Ok(val) => return Ok(val),
                    Err(TryRecvError::Disconnected) => {
                        return Err(CancelRecvTimeoutError::Disconnected)
                    }
                    Err(TryRecvError::Empty) => {}
                }
                if !signal.wait_until(deadline) {
                    if token.is_cancelled() {
                        return Err(CancelRecvTimeoutError::Cancelled);
                    }
                    return match self.try_recv() {
                        Ok(val) => Ok(val),
                        Err(TryRecvError::Disconnected) => {
                            Err(CancelRecvTimeoutError::Disconnected)
                        }
                        Err(TryRecvError::Empty) => Err(CancelRecvTimeoutError::Timeout),
                    };
                }
            }
        }
    }

    impl<T> Selectable for Receiver<T> {
        type Output = Result<T, RecvError>;

        fn try_poll(&self) -> Option<Self::Output> {
            match self.try_recv() {
                Ok(val) => Some(Ok(val)),
                Err(TryRecvError::Disconnected) => Some(Err(RecvError::Disconnected)),
                Err(TryRecvError::Empty) => None,
            }
        }

        fn register_signal(&self, signal: Arc<SelectSignal>) -> u64 {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let id = guard.next_waiter_id;
            guard.next_waiter_id = guard.next_waiter_id.wrapping_add(1).max(1);
            guard.recv_waiters.push((id, Arc::downgrade(&signal)));
            id
        }

        fn unregister_signal(&self, id: u64) {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.recv_waiters.iter().position(|(wid, _)| *wid == id) {
                guard.recv_waiters.swap_remove(pos);
            }
        }
    }
}

// ============================================================================
// Single-Shot (`oneshot`) Channel
// ============================================================================

pub mod oneshot {
    use super::*;

    struct OneshotState<T> {
        value: Option<T>,
        sender_done: bool,
        receiver_closed: bool,
        next_waiter_id: u64,
        recv_waiters: Vec<(u64, Weak<SelectSignal>)>,
    }

    struct OneshotShared<T> {
        state: Mutex<OneshotState<T>>,
        cv: Condvar,
    }

    struct OneshotWaiterGuard<'a, T> {
        shared: &'a OneshotShared<T>,
        id: u64,
    }

    impl<T> Drop for OneshotWaiterGuard<'_, T> {
        fn drop(&mut self) {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard
                .recv_waiters
                .iter()
                .position(|(wid, _)| *wid == self.id)
            {
                guard.recv_waiters.swap_remove(pos);
            }
        }
    }

    /// Creates a single-shot one-producer, one-consumer channel.
    pub fn channel<T>() -> (Sender<T>, Receiver<T>) {
        let shared = Arc::new(OneshotShared {
            state: Mutex::new(OneshotState {
                value: None,
                sender_done: false,
                receiver_closed: false,
                next_waiter_id: 1,
                recv_waiters: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        (
            Sender {
                shared: Arc::clone(&shared),
                sent: false,
            },
            Receiver { shared },
        )
    }

    /// Single-use sending half of a [`oneshot`] channel.
    pub struct Sender<T> {
        shared: Arc<OneshotShared<T>>,
        sent: bool,
    }

    impl<T> fmt::Debug for Sender<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("oneshot::Sender")
                .field("closed", &self.is_closed())
                .finish()
        }
    }

    impl<T> Sender<T> {
        /// Sends `value` to the receiver, consuming this sender.
        ///
        /// Returns `Err(value)` if the receiver has already been dropped or closed.
        pub fn send(mut self, value: T) -> Result<(), T> {
            self.sent = true;
            let signals = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.sender_done = true;
                if guard.receiver_closed {
                    return Err(value);
                }
                guard.value = Some(value);
                self.shared.cv.notify_all();
                collect_live_signals(&mut guard.recv_waiters)
            };
            notify_signals(signals);
            Ok(())
        }

        /// Returns `true` if the receiver has already been dropped or closed.
        pub fn is_closed(&self) -> bool {
            let guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.receiver_closed
        }
    }

    impl<T> Drop for Sender<T> {
        fn drop(&mut self) {
            if self.sent {
                return;
            }
            let signals = {
                let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.sender_done = true;
                self.shared.cv.notify_all();
                collect_live_signals(&mut guard.recv_waiters)
            };
            notify_signals(signals);
        }
    }

    /// Receiving half of a [`oneshot`] channel.
    ///
    /// Methods borrow `&self` so `oneshot::Receiver<T>` can be raced in cancellation-safe
    /// `select2(&rx_a, &rx_b)` without losing ownership or dropping unread values when the
    /// other branch wins.
    pub struct Receiver<T> {
        shared: Arc<OneshotShared<T>>,
    }

    impl<T> fmt::Debug for Receiver<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("oneshot::Receiver").finish()
        }
    }

    impl<T> Drop for Receiver<T> {
        fn drop(&mut self) {
            self.close();
        }
    }

    impl<T> Receiver<T> {
        /// Marks the receiver closed so subsequent sends fail immediately.
        pub fn close(&self) {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.receiver_closed = true;
            self.shared.cv.notify_all();
        }

        /// Non-blocking receive.
        pub fn try_recv(&self) -> Result<T, TryRecvError> {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(val) = guard.value.take() {
                return Ok(val);
            }
            if guard.sender_done {
                Err(TryRecvError::Disconnected)
            } else {
                Err(TryRecvError::Empty)
            }
        }

        /// Blocking receive.
        pub fn recv(&self) -> Result<T, RecvError> {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(val) = guard.value.take() {
                    return Ok(val);
                }
                if guard.sender_done {
                    return Err(RecvError::Disconnected);
                }
                guard = self
                    .shared
                    .cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }

        /// Blocking receive bounded by `timeout`.
        pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
            let deadline = Instant::now() + timeout;
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(val) = guard.value.take() {
                    return Ok(val);
                }
                if guard.sender_done {
                    return Err(RecvTimeoutError::Disconnected);
                }
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return Err(RecvTimeoutError::Timeout);
                };
                let (g, res) = self
                    .shared
                    .cv
                    .wait_timeout(guard, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                guard = g;
                if res.timed_out() && guard.value.is_none() && !guard.sender_done {
                    return Err(RecvTimeoutError::Timeout);
                }
            }
        }

        /// Blocking receive that wakes immediately on `token` cancellation.
        pub fn recv_cancelable(&self, token: &CancelToken) -> Result<T, CancelRecvError> {
            if token.is_cancelled() {
                return Err(CancelRecvError::Cancelled);
            }
            match self.try_recv() {
                Ok(val) => return Ok(val),
                Err(TryRecvError::Disconnected) => return Err(CancelRecvError::Disconnected),
                Err(TryRecvError::Empty) => {}
            }

            let signal = SelectSignal::new();
            let _wg = OneshotWaiterGuard {
                shared: &self.shared,
                id: self.register_signal(Arc::clone(&signal)),
            };
            let sig_cb = Arc::clone(&signal);
            let _unreg = UnregisterListener {
                token,
                id: token.on_cancel(move || sig_cb.notify()),
            };

            loop {
                if token.is_cancelled() {
                    return Err(CancelRecvError::Cancelled);
                }
                match self.try_recv() {
                    Ok(val) => return Ok(val),
                    Err(TryRecvError::Disconnected) => return Err(CancelRecvError::Disconnected),
                    Err(TryRecvError::Empty) => {}
                }
                signal.wait();
            }
        }

        /// Blocking receive bounded by both `timeout` and `token`.
        pub fn recv_timeout_cancelable(
            &self,
            timeout: Duration,
            token: &CancelToken,
        ) -> Result<T, CancelRecvTimeoutError> {
            if token.is_cancelled() {
                return Err(CancelRecvTimeoutError::Cancelled);
            }
            match self.try_recv() {
                Ok(val) => return Ok(val),
                Err(TryRecvError::Disconnected) => {
                    return Err(CancelRecvTimeoutError::Disconnected)
                }
                Err(TryRecvError::Empty) => {}
            }

            let deadline = Instant::now() + timeout;
            let signal = SelectSignal::new();
            let _wg = OneshotWaiterGuard {
                shared: &self.shared,
                id: self.register_signal(Arc::clone(&signal)),
            };
            let sig_cb = Arc::clone(&signal);
            let _unreg = UnregisterListener {
                token,
                id: token.on_cancel(move || sig_cb.notify()),
            };

            loop {
                if token.is_cancelled() {
                    return Err(CancelRecvTimeoutError::Cancelled);
                }
                match self.try_recv() {
                    Ok(val) => return Ok(val),
                    Err(TryRecvError::Disconnected) => {
                        return Err(CancelRecvTimeoutError::Disconnected)
                    }
                    Err(TryRecvError::Empty) => {}
                }
                if !signal.wait_until(deadline) {
                    if token.is_cancelled() {
                        return Err(CancelRecvTimeoutError::Cancelled);
                    }
                    return match self.try_recv() {
                        Ok(val) => Ok(val),
                        Err(TryRecvError::Disconnected) => {
                            Err(CancelRecvTimeoutError::Disconnected)
                        }
                        Err(TryRecvError::Empty) => Err(CancelRecvTimeoutError::Timeout),
                    };
                }
            }
        }
    }

    impl<T> Selectable for Receiver<T> {
        type Output = Result<T, RecvError>;

        fn try_poll(&self) -> Option<Self::Output> {
            match self.try_recv() {
                Ok(val) => Some(Ok(val)),
                Err(TryRecvError::Disconnected) => Some(Err(RecvError::Disconnected)),
                Err(TryRecvError::Empty) => None,
            }
        }

        fn register_signal(&self, signal: Arc<SelectSignal>) -> u64 {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let id = guard.next_waiter_id;
            guard.next_waiter_id = guard.next_waiter_id.wrapping_add(1).max(1);
            guard.recv_waiters.push((id, Arc::downgrade(&signal)));
            id
        }

        fn unregister_signal(&self, id: u64) {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.recv_waiters.iter().position(|(wid, _)| *wid == id) {
                guard.recv_waiters.swap_remove(pos);
            }
        }
    }
}
