//! Lock-free bounded Vyukov MPMC ring channel and unbounded MPMC channel with
//! blocking, non-blocking, timeout, and linearizable disconnect semantics.
//!
//! Zero external Cargo dependencies:
//! - [`BoundedChannel<T>`]: Sequence-numbered lock-free Vyukov MPMC ring buffer with
//!   cacheline-padded head/tail cursors, closed bit embedded directly in `enqueue_pos`
//!   for linearizable close-vs-send ordering, and zero-syscall uncontended fast paths.
//! - [`UnboundedChannel<T>`]: Multi-producer, multi-consumer FIFO channel backed by
//!   [`NoesisMutex`] + futex wakeup.
//! - Split handle pairs [`bounded_channel`] (`BoundedSender` / `BoundedReceiver`) and
//!   [`unbounded_channel`] (`UnboundedSender` / `UnboundedReceiver`) with automatic
//!   disconnect when all senders or all receivers drop.

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::fmt;
use std::mem::MaybeUninit;
use std::sync::atomic::{fence, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::sync_os::sync::{futex, NoesisMutex};

// =============================================================================
// Channel Error Types
// =============================================================================

/// Error returned when sending into a disconnected/closed channel.
#[derive(PartialEq, Eq, Clone, Copy)]
pub struct SendError<T>(pub T);

impl<T> fmt::Debug for SendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SendError(..)")
    }
}

impl<T> fmt::Display for SendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("sending on a closed channel")
    }
}

impl<T> std::error::Error for SendError<T> {}

/// Error returned by non-blocking `try_send`.
#[derive(PartialEq, Eq, Clone, Copy)]
pub enum TrySendError<T> {
    /// Channel buffer is currently at capacity.
    Full(T),
    /// Channel is closed or all receivers have disconnected.
    Disconnected(T),
}

impl<T> TrySendError<T> {
    /// Extracts the unsent value.
    pub fn into_inner(self) -> T {
        match self {
            Self::Full(v) | Self::Disconnected(v) => v,
        }
    }

    /// Returns `true` if the error is [`TrySendError::Full`].
    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full(_))
    }

    /// Returns `true` if the error is [`TrySendError::Disconnected`].
    pub fn is_disconnected(&self) -> bool {
        matches!(self, Self::Disconnected(_))
    }
}

impl<T> fmt::Debug for TrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("TrySendError::Full(..)"),
            Self::Disconnected(_) => f.write_str("TrySendError::Disconnected(..)"),
        }
    }
}

impl<T> fmt::Display for TrySendError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full(_) => f.write_str("sending on a full channel"),
            Self::Disconnected(_) => f.write_str("sending on a closed channel"),
        }
    }
}

impl<T> std::error::Error for TrySendError<T> {}

/// Error returned by `send_timeout`.
#[derive(PartialEq, Eq, Clone, Copy)]
pub enum SendTimeoutError<T> {
    /// Timeout elapsed while the channel remained full.
    Timeout(T),
    /// Channel was closed or disconnected.
    Disconnected(T),
}

impl<T> SendTimeoutError<T> {
    /// Extracts the unsent value.
    pub fn into_inner(self) -> T {
        match self {
            Self::Timeout(v) | Self::Disconnected(v) => v,
        }
    }
}

impl<T> fmt::Debug for SendTimeoutError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout(_) => f.write_str("SendTimeoutError::Timeout(..)"),
            Self::Disconnected(_) => f.write_str("SendTimeoutError::Disconnected(..)"),
        }
    }
}

impl<T> fmt::Display for SendTimeoutError<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout(_) => f.write_str("timed out waiting to send on full channel"),
            Self::Disconnected(_) => f.write_str("sending on a closed channel"),
        }
    }
}

impl<T> std::error::Error for SendTimeoutError<T> {}

/// Error returned by blocking `recv` when the channel is closed and drained.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct RecvError;

impl fmt::Display for RecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("receiving on a closed and empty channel")
    }
}

impl std::error::Error for RecvError {}

/// Error returned by non-blocking `try_recv`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum TryRecvError {
    /// No message is currently available, but the channel is still open.
    Empty,
    /// Channel is closed and all previously sent messages have been drained.
    Disconnected,
}

impl fmt::Display for TryRecvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("receiving on an empty channel"),
            Self::Disconnected => f.write_str("receiving on a closed and empty channel"),
        }
    }
}

impl std::error::Error for TryRecvError {}

/// Error returned by `recv_timeout`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum RecvTimeoutError {
    /// Timeout elapsed with no message arriving.
    Timeout,
    /// Channel is closed and empty.
    Disconnected,
}

impl fmt::Display for RecvTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => f.write_str("timed out waiting on empty channel"),
            Self::Disconnected => f.write_str("receiving on a closed and empty channel"),
        }
    }
}

impl std::error::Error for RecvTimeoutError {}

// =============================================================================
// Cacheline Padding & Waiter Counter Guard
// =============================================================================

#[repr(align(64))]
struct CachePadded<T>(T);

struct WaiterGuard<'a>(&'a AtomicU32);

impl Drop for WaiterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

// =============================================================================
// 1. BoundedChannel<T> (Lock-Free Dmitry Vyukov Sequence-Numbered MPMC Ring)
// =============================================================================

/// Highest bit of `enqueue_pos` marks the channel closed atomically against in-flight sends.
const CLOSED_BIT: usize = 1usize << (usize::BITS - 1);
const POS_MASK: usize = !CLOSED_BIT;

#[repr(align(64))]
struct RingSlot<T> {
    sequence: AtomicUsize,
    data: UnsafeCell<MaybeUninit<T>>,
}

/// Lock-free bounded MPMC ring channel (Vyukov sequence-numbered algorithm).
///
/// Supports arbitrary capacities `>= 1` (using fast bitmask indexing when `capacity` is
/// a power of two and exact modulo otherwise), zero-lock fast paths, blocking/timeout
/// send & receive via futex parking, and linearizable [`close`](Self::close) draining.
pub struct BoundedChannel<T> {
    slots: Box<[RingSlot<T>]>,
    capacity: usize,
    pow2_mask: Option<usize>,
    enqueue_pos: CachePadded<AtomicUsize>,
    dequeue_pos: CachePadded<AtomicUsize>,
    send_waiters: CachePadded<AtomicU32>,
    send_epoch: CachePadded<AtomicU32>,
    recv_waiters: CachePadded<AtomicU32>,
    recv_epoch: CachePadded<AtomicU32>,
}

// SAFETY: `BoundedChannel<T>` transfers ownership of `T` safely between threads.
unsafe impl<T: Send> Send for BoundedChannel<T> {}
unsafe impl<T: Send> Sync for BoundedChannel<T> {}

impl<T> BoundedChannel<T> {
    /// Allocates a bounded lock-free MPMC ring with exact slot count `capacity` (`>= 1`).
    ///
    /// # Panics
    /// Panics if `capacity == 0`.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "BoundedChannel capacity must be at least 1");
        let mut slots = Vec::with_capacity(capacity);
        for i in 0..capacity {
            slots.push(RingSlot {
                sequence: AtomicUsize::new(i),
                data: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        let pow2_mask = if capacity.is_power_of_two() {
            Some(capacity - 1)
        } else {
            None
        };
        Self {
            slots: slots.into_boxed_slice(),
            capacity,
            pow2_mask,
            enqueue_pos: CachePadded(AtomicUsize::new(0)),
            dequeue_pos: CachePadded(AtomicUsize::new(0)),
            send_waiters: CachePadded(AtomicU32::new(0)),
            send_epoch: CachePadded(AtomicU32::new(0)),
            recv_waiters: CachePadded(AtomicU32::new(0)),
            recv_epoch: CachePadded(AtomicU32::new(0)),
        }
    }

    #[inline]
    fn slot_index(&self, pos: usize) -> usize {
        match self.pow2_mask {
            Some(mask) => pos & mask,
            None => pos % self.capacity,
        }
    }

    /// Fixed ring capacity in items.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` once [`close`](Self::close) has been called.
    #[inline]
    pub fn is_closed(&self) -> bool {
        (self.enqueue_pos.0.load(Ordering::Acquire) & CLOSED_BIT) != 0
    }

    /// Approximate number of buffered messages currently in the ring.
    pub fn len(&self) -> usize {
        let enq = self.enqueue_pos.0.load(Ordering::Acquire) & POS_MASK;
        let deq = self.dequeue_pos.0.load(Ordering::Acquire);
        enq.saturating_sub(deq).min(self.capacity)
    }

    /// Returns `true` when the ring currently contains zero messages.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when the ring is currently at full capacity.
    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity
    }

    /// Closes the channel. Subsequent sends fail with `Disconnected`; receivers continue
    /// draining all already-accepted messages before returning `Disconnected`.
    pub fn close(&self) {
        self.enqueue_pos.0.fetch_or(CLOSED_BIT, Ordering::SeqCst);
        self.recv_epoch.0.fetch_add(1, Ordering::Release);
        self.send_epoch.0.fetch_add(1, Ordering::Release);
        futex::wake_all(&self.recv_epoch.0);
        futex::wake_all(&self.send_epoch.0);
    }

    #[inline]
    fn wake_one_receiver(&self) {
        fence(Ordering::SeqCst);
        if self.recv_waiters.0.load(Ordering::SeqCst) > 0 {
            self.recv_epoch.0.fetch_add(1, Ordering::Release);
            futex::wake_one(&self.recv_epoch.0);
        }
    }

    #[inline]
    fn wake_one_sender(&self) {
        fence(Ordering::SeqCst);
        if self.send_waiters.0.load(Ordering::SeqCst) > 0 {
            self.send_epoch.0.fetch_add(1, Ordering::Release);
            futex::wake_one(&self.send_epoch.0);
        }
    }

    /// Attempts to enqueue `value` without blocking (lock-free Vyukov fast path).
    pub fn try_send(&self, value: T) -> Result<(), TrySendError<T>> {
        let mut raw = self.enqueue_pos.0.load(Ordering::Relaxed);
        loop {
            if (raw & CLOSED_BIT) != 0 {
                return Err(TrySendError::Disconnected(value));
            }
            let pos = raw;
            let slot = &self.slots[self.slot_index(pos)];
            let seq = slot.sequence.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos as isize);
            if diff == 0 {
                // Claim slot `pos`; CAS fails if another producer claimed `pos` OR `close()` set `CLOSED_BIT`.
                match self.enqueue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe {
                            (*slot.data.get()).write(value);
                        }
                        slot.sequence.store(pos.wrapping_add(1), Ordering::Release);
                        self.wake_one_receiver();
                        return Ok(());
                    }
                    Err(actual) => raw = actual,
                }
            } else if diff < 0 {
                if self.is_closed() {
                    return Err(TrySendError::Disconnected(value));
                }
                return Err(TrySendError::Full(value));
            } else {
                raw = self.enqueue_pos.0.load(Ordering::Relaxed);
            }
        }
    }

    /// Enqueues `value`, blocking until capacity is available or the channel closes.
    pub fn send(&self, mut value: T) -> Result<(), SendError<T>> {
        loop {
            match self.try_send(value) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(v)) => return Err(SendError(v)),
                Err(TrySendError::Full(v)) => value = v,
            }

            // Brief spin before parking to absorb short bursts without syscalls.
            for _ in 0..32 {
                std::hint::spin_loop();
                match self.try_send(value) {
                    Ok(()) => return Ok(()),
                    Err(TrySendError::Disconnected(v)) => return Err(SendError(v)),
                    Err(TrySendError::Full(v)) => value = v,
                }
            }

            self.send_waiters.0.fetch_add(1, Ordering::SeqCst);
            let _guard = WaiterGuard(&self.send_waiters.0);
            let epoch = self.send_epoch.0.load(Ordering::Acquire);
            match self.try_send(value) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(v)) => return Err(SendError(v)),
                Err(TrySendError::Full(v)) => value = v,
            }
            let _ = futex::wait(&self.send_epoch.0, epoch, None);
        }
    }

    /// Enqueues `value`, blocking up to `timeout` if full.
    pub fn send_timeout(&self, mut value: T, timeout: Duration) -> Result<(), SendTimeoutError<T>> {
        match self.try_send(value) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Disconnected(v)) => return Err(SendTimeoutError::Disconnected(v)),
            Err(TrySendError::Full(v)) => value = v,
        }
        let deadline = Instant::now() + timeout;
        loop {
            self.send_waiters.0.fetch_add(1, Ordering::SeqCst);
            let _guard = WaiterGuard(&self.send_waiters.0);
            let epoch = self.send_epoch.0.load(Ordering::Acquire);
            match self.try_send(value) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(v)) => {
                    return Err(SendTimeoutError::Disconnected(v))
                }
                Err(TrySendError::Full(v)) => value = v,
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(SendTimeoutError::Timeout(value));
            }
            let _ = futex::wait(&self.send_epoch.0, epoch, Some(deadline - now));
        }
    }

    /// Attempts to dequeue the next message without blocking (lock-free Vyukov fast path).
    pub fn try_recv(&self) -> Result<T, TryRecvError> {
        let mut pos = self.dequeue_pos.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[self.slot_index(pos)];
            let seq = slot.sequence.load(Ordering::Acquire);
            let diff = (seq as isize).wrapping_sub(pos.wrapping_add(1) as isize);
            if diff == 0 {
                match self.dequeue_pos.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let val = unsafe { (*slot.data.get()).assume_init_read() };
                        slot.sequence
                            .store(pos.wrapping_add(self.capacity), Ordering::Release);
                        self.wake_one_sender();
                        return Ok(val);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                let enq_raw = self.enqueue_pos.0.load(Ordering::Acquire);
                if (enq_raw & CLOSED_BIT) != 0 {
                    let enq_pos = enq_raw & POS_MASK;
                    if enq_pos == pos {
                        return Err(TryRecvError::Disconnected);
                    }
                    // A producer claimed `pos` prior to `close()` and is finishing its write.
                    std::hint::spin_loop();
                    pos = self.dequeue_pos.0.load(Ordering::Relaxed);
                    continue;
                }
                return Err(TryRecvError::Empty);
            } else {
                pos = self.dequeue_pos.0.load(Ordering::Relaxed);
            }
        }
    }

    /// Receives the next message, blocking until one arrives or the channel closes and drains.
    pub fn recv(&self) -> Result<T, RecvError> {
        loop {
            match self.try_recv() {
                Ok(v) => return Ok(v),
                Err(TryRecvError::Disconnected) => return Err(RecvError),
                Err(TryRecvError::Empty) => {}
            }

            for _ in 0..32 {
                std::hint::spin_loop();
                match self.try_recv() {
                    Ok(v) => return Ok(v),
                    Err(TryRecvError::Disconnected) => return Err(RecvError),
                    Err(TryRecvError::Empty) => {}
                }
            }

            self.recv_waiters.0.fetch_add(1, Ordering::SeqCst);
            let _guard = WaiterGuard(&self.recv_waiters.0);
            let epoch = self.recv_epoch.0.load(Ordering::Acquire);
            match self.try_recv() {
                Ok(v) => return Ok(v),
                Err(TryRecvError::Disconnected) => return Err(RecvError),
                Err(TryRecvError::Empty) => {}
            }
            let _ = futex::wait(&self.recv_epoch.0, epoch, None);
        }
    }

    /// Receives the next message, blocking up to `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
        match self.try_recv() {
            Ok(v) => return Ok(v),
            Err(TryRecvError::Disconnected) => return Err(RecvTimeoutError::Disconnected),
            Err(TryRecvError::Empty) => {}
        }
        let deadline = Instant::now() + timeout;
        loop {
            self.recv_waiters.0.fetch_add(1, Ordering::SeqCst);
            let _guard = WaiterGuard(&self.recv_waiters.0);
            let epoch = self.recv_epoch.0.load(Ordering::Acquire);
            match self.try_recv() {
                Ok(v) => return Ok(v),
                Err(TryRecvError::Disconnected) => return Err(RecvTimeoutError::Disconnected),
                Err(TryRecvError::Empty) => {}
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(RecvTimeoutError::Timeout);
            }
            let _ = futex::wait(&self.recv_epoch.0, epoch, Some(deadline - now));
        }
    }
}

impl<T> Drop for BoundedChannel<T> {
    fn drop(&mut self) {
        let mut deq = *self.dequeue_pos.0.get_mut();
        let enq = *self.enqueue_pos.0.get_mut() & POS_MASK;
        while deq != enq {
            let idx = self.slot_index(deq);
            let slot = &mut self.slots[idx];
            if *slot.sequence.get_mut() == deq.wrapping_add(1) {
                unsafe {
                    slot.data.get_mut().assume_init_drop();
                }
            }
            deq = deq.wrapping_add(1);
        }
    }
}

struct BoundedShared<T> {
    chan: BoundedChannel<T>,
    senders: AtomicUsize,
    receivers: AtomicUsize,
}

/// Cloneable sender handle for a [`BoundedChannel`].
pub struct BoundedSender<T> {
    shared: Arc<BoundedShared<T>>,
}

/// Cloneable receiver handle for a [`BoundedChannel`].
pub struct BoundedReceiver<T> {
    shared: Arc<BoundedShared<T>>,
}

/// Creates a split MPMC `(BoundedSender<T>, BoundedReceiver<T>)` pair with exact `capacity`.
pub fn bounded_channel<T>(capacity: usize) -> (BoundedSender<T>, BoundedReceiver<T>) {
    let shared = Arc::new(BoundedShared {
        chan: BoundedChannel::new(capacity),
        senders: AtomicUsize::new(1),
        receivers: AtomicUsize::new(1),
    });
    (
        BoundedSender {
            shared: Arc::clone(&shared),
        },
        BoundedReceiver { shared },
    )
}

impl<T> Clone for BoundedSender<T> {
    fn clone(&self) -> Self {
        self.shared.senders.fetch_add(1, Ordering::Relaxed);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> Drop for BoundedSender<T> {
    fn drop(&mut self) {
        if self.shared.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.chan.close();
        }
    }
}

impl<T> BoundedSender<T> {
    pub fn try_send(&self, value: T) -> Result<(), TrySendError<T>> {
        self.shared.chan.try_send(value)
    }

    pub fn send(&self, value: T) -> Result<(), SendError<T>> {
        self.shared.chan.send(value)
    }

    pub fn send_timeout(&self, value: T, timeout: Duration) -> Result<(), SendTimeoutError<T>> {
        self.shared.chan.send_timeout(value, timeout)
    }

    pub fn capacity(&self) -> usize {
        self.shared.chan.capacity()
    }

    pub fn len(&self) -> usize {
        self.shared.chan.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shared.chan.is_empty()
    }

    pub fn is_closed(&self) -> bool {
        self.shared.chan.is_closed()
    }
}

impl<T> Clone for BoundedReceiver<T> {
    fn clone(&self) -> Self {
        self.shared.receivers.fetch_add(1, Ordering::Relaxed);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> Drop for BoundedReceiver<T> {
    fn drop(&mut self) {
        if self.shared.receivers.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.chan.close();
        }
    }
}

impl<T> BoundedReceiver<T> {
    pub fn try_recv(&self) -> Result<T, TryRecvError> {
        self.shared.chan.try_recv()
    }

    pub fn recv(&self) -> Result<T, RecvError> {
        self.shared.chan.recv()
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
        self.shared.chan.recv_timeout(timeout)
    }

    pub fn capacity(&self) -> usize {
        self.shared.chan.capacity()
    }

    pub fn len(&self) -> usize {
        self.shared.chan.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shared.chan.is_empty()
    }

    pub fn is_closed(&self) -> bool {
        self.shared.chan.is_closed()
    }
}

// =============================================================================
// 2. UnboundedChannel<T> (MPMC Unbounded FIFO Channel)
// =============================================================================

struct UnboundedInner<T> {
    queue: VecDeque<T>,
    closed: bool,
}

/// Unbounded multi-producer, multi-consumer FIFO channel with futex wakeup and clean close.
pub struct UnboundedChannel<T> {
    inner: NoesisMutex<UnboundedInner<T>>,
    recv_waiters: AtomicU32,
    recv_epoch: AtomicU32,
}

impl<T> UnboundedChannel<T> {
    /// Creates a new open, empty unbounded channel.
    pub fn new() -> Self {
        Self {
            inner: NoesisMutex::new(UnboundedInner {
                queue: VecDeque::new(),
                closed: false,
            }),
            recv_waiters: AtomicU32::new(0),
            recv_epoch: AtomicU32::new(0),
        }
    }

    /// Creates a new unbounded channel with pre-allocated initial queue capacity.
    pub fn with_capacity(initial_capacity: usize) -> Self {
        Self {
            inner: NoesisMutex::new(UnboundedInner {
                queue: VecDeque::with_capacity(initial_capacity),
                closed: false,
            }),
            recv_waiters: AtomicU32::new(0),
            recv_epoch: AtomicU32::new(0),
        }
    }

    /// Enqueues `value` into the channel; fails with [`SendError`] if closed.
    pub fn send(&self, value: T) -> Result<(), SendError<T>> {
        let mut guard = self.inner.lock();
        if guard.closed {
            return Err(SendError(value));
        }
        guard.queue.push_back(value);
        let has_waiters = self.recv_waiters.load(Ordering::Acquire) > 0;
        if has_waiters {
            self.recv_epoch.fetch_add(1, Ordering::Release);
        }
        drop(guard);
        if has_waiters {
            futex::wake_one(&self.recv_epoch);
        }
        Ok(())
    }

    /// Attempts to dequeue the next FIFO message without blocking.
    pub fn try_recv(&self) -> Result<T, TryRecvError> {
        let mut guard = self.inner.lock();
        if let Some(v) = guard.queue.pop_front() {
            Ok(v)
        } else if guard.closed {
            Err(TryRecvError::Disconnected)
        } else {
            Err(TryRecvError::Empty)
        }
    }

    /// Dequeues the next message, blocking until one is available or the channel closes and drains.
    pub fn recv(&self) -> Result<T, RecvError> {
        loop {
            let epoch;
            {
                let mut guard = self.inner.lock();
                if let Some(v) = guard.queue.pop_front() {
                    return Ok(v);
                }
                if guard.closed {
                    return Err(RecvError);
                }
                self.recv_waiters.fetch_add(1, Ordering::AcqRel);
                epoch = self.recv_epoch.load(Ordering::Acquire);
            }
            let _waiter = WaiterGuard(&self.recv_waiters);
            let _ = futex::wait(&self.recv_epoch, epoch, None);
        }
    }

    /// Dequeues the next message, blocking up to `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
        let deadline = Instant::now() + timeout;
        loop {
            let epoch;
            {
                let mut guard = self.inner.lock();
                if let Some(v) = guard.queue.pop_front() {
                    return Ok(v);
                }
                if guard.closed {
                    return Err(RecvTimeoutError::Disconnected);
                }
                let now = Instant::now();
                if now >= deadline {
                    return Err(RecvTimeoutError::Timeout);
                }
                self.recv_waiters.fetch_add(1, Ordering::AcqRel);
                epoch = self.recv_epoch.load(Ordering::Acquire);
            }
            let _waiter = WaiterGuard(&self.recv_waiters);
            let now = Instant::now();
            if now >= deadline {
                return Err(RecvTimeoutError::Timeout);
            }
            let _ = futex::wait(&self.recv_epoch, epoch, Some(deadline - now));
        }
    }

    /// Closes the channel, rejecting further sends and waking all blocked receivers.
    pub fn close(&self) {
        let mut guard = self.inner.lock();
        guard.closed = true;
        self.recv_epoch.fetch_add(1, Ordering::Release);
        drop(guard);
        futex::wake_all(&self.recv_epoch);
    }

    /// Returns `true` if the channel has been closed.
    pub fn is_closed(&self) -> bool {
        self.inner.lock().closed
    }

    /// Current number of buffered messages.
    pub fn len(&self) -> usize {
        self.inner.lock().queue.len()
    }

    /// Returns `true` when zero messages are currently queued.
    pub fn is_empty(&self) -> bool {
        self.inner.lock().queue.is_empty()
    }
}

impl<T> Default for UnboundedChannel<T> {
    fn default() -> Self {
        Self::new()
    }
}

struct UnboundedShared<T> {
    chan: UnboundedChannel<T>,
    senders: AtomicUsize,
    receivers: AtomicUsize,
}

/// Cloneable sender handle for an [`UnboundedChannel`].
pub struct UnboundedSender<T> {
    shared: Arc<UnboundedShared<T>>,
}

/// Cloneable receiver handle for an [`UnboundedChannel`].
pub struct UnboundedReceiver<T> {
    shared: Arc<UnboundedShared<T>>,
}

/// Creates a split MPMC `(UnboundedSender<T>, UnboundedReceiver<T>)` pair.
pub fn unbounded_channel<T>() -> (UnboundedSender<T>, UnboundedReceiver<T>) {
    let shared = Arc::new(UnboundedShared {
        chan: UnboundedChannel::new(),
        senders: AtomicUsize::new(1),
        receivers: AtomicUsize::new(1),
    });
    (
        UnboundedSender {
            shared: Arc::clone(&shared),
        },
        UnboundedReceiver { shared },
    )
}

impl<T> Clone for UnboundedSender<T> {
    fn clone(&self) -> Self {
        self.shared.senders.fetch_add(1, Ordering::Relaxed);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> Drop for UnboundedSender<T> {
    fn drop(&mut self) {
        if self.shared.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.chan.close();
        }
    }
}

impl<T> UnboundedSender<T> {
    pub fn send(&self, value: T) -> Result<(), SendError<T>> {
        self.shared.chan.send(value)
    }

    pub fn is_closed(&self) -> bool {
        self.shared.chan.is_closed()
    }

    pub fn len(&self) -> usize {
        self.shared.chan.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shared.chan.is_empty()
    }
}

impl<T> Clone for UnboundedReceiver<T> {
    fn clone(&self) -> Self {
        self.shared.receivers.fetch_add(1, Ordering::Relaxed);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<T> Drop for UnboundedReceiver<T> {
    fn drop(&mut self) {
        if self.shared.receivers.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.shared.chan.close();
        }
    }
}

impl<T> UnboundedReceiver<T> {
    pub fn try_recv(&self) -> Result<T, TryRecvError> {
        self.shared.chan.try_recv()
    }

    pub fn recv(&self) -> Result<T, RecvError> {
        self.shared.chan.recv()
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<T, RecvTimeoutError> {
        self.shared.chan.recv_timeout(timeout)
    }

    pub fn is_closed(&self) -> bool {
        self.shared.chan.is_closed()
    }

    pub fn len(&self) -> usize {
        self.shared.chan.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shared.chan.is_empty()
    }
}
