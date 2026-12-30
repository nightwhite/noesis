//! Zero-Dependency Chase-Lev Lock-Free Work-Stealing Deque.
//!
//! Implements the classic Chase-Lev (2005) circular growable work-stealing deque with the
//! weak-memory-model memory-ordering proof of Lê, Pop, Cohen, and Nardelli (PPoPP 2013,
//! *"Correct and Efficient Work-Stealing for Weak Memory Models"*).
//!
//! # Guarantees
//! - **Single-owner LIFO end** ([`Worker`]): lock-free `push` and `pop` with dynamic 2x growth.
//! - **Multi-stealer FIFO end** ([`Stealer`]): cloneable, `Send + Sync`, lock-free `steal`.
//! - **Zero data races**: circular buffer slots are `AtomicPtr<T>`, so speculative reads in
//!   `steal` prior to `compare_exchange` never form a C11/Rust data race even under wrap-around.
//! - **Zero leaks & safe reclamation**: retired pre-resize buffers are kept alive for the
//!   lifetime of the shared `Arc<DequeInner<T>>` (bounded by `< 1x` live buffer memory because
//!   capacities strictly double) and freed alongside any unconsumed elements when the final
//!   handle drops.

use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{fence, AtomicIsize, AtomicPtr, Ordering};
use std::sync::Arc;

/// Default initial capacity of a work-stealing deque (must be a power of two).
const DEFAULT_MIN_CAPACITY: usize = 32;

/// Result of a single non-blocking steal attempt from the top (FIFO end) of a deque.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StealResult<T> {
    /// Successfully stole an item from the top of the deque.
    Success(T),
    /// The deque was observed empty.
    Empty,
    /// Lost a race with the owner's `pop` or another stealer; the caller may retry.
    Retry,
}

impl<T> StealResult<T> {
    /// Returns `true` if the steal succeeded.
    #[inline]
    pub fn is_success(&self) -> bool {
        matches!(self, Self::Success(_))
    }

    /// Returns `true` if the deque was observed empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Returns `true` if the steal lost a concurrent CAS race and should be retried.
    #[inline]
    pub fn is_retry(&self) -> bool {
        matches!(self, Self::Retry)
    }

    /// Extracts the stolen value if [`StealResult::Success`].
    #[inline]
    pub fn success(self) -> Option<T> {
        match self {
            Self::Success(v) => Some(v),
            Self::Empty | Self::Retry => None,
        }
    }
}

/// Cache-line-aligned wrapper preventing false sharing between `top`, `bottom`, and `buffer`.
#[repr(align(64))]
struct CachePadded<T>(T);

/// Power-of-two circular buffer storing boxed item pointers in atomic slots.
struct Buffer<T> {
    slots: Box<[AtomicPtr<T>]>,
    mask: usize,
}

impl<T> Buffer<T> {
    fn new(cap: usize) -> Self {
        debug_assert!(cap.is_power_of_two() && cap >= 2);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(AtomicPtr::new(ptr::null_mut()));
        }
        Self {
            slots: slots.into_boxed_slice(),
            mask: cap - 1,
        }
    }

    #[inline]
    fn cap(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn slot_index(&self, idx: isize) -> usize {
        (idx as usize) & self.mask
    }

    #[inline]
    fn store(&self, idx: isize, val: *mut T) {
        let pos = self.slot_index(idx);
        self.slots[pos].store(val, Ordering::Relaxed);
    }

    #[inline]
    fn load(&self, idx: isize) -> *mut T {
        let pos = self.slot_index(idx);
        self.slots[pos].load(Ordering::Relaxed)
    }
}

struct DequeInner<T> {
    /// FIFO steal index, incremented via `compare_exchange` by stealers or last-item `pop`.
    top: CachePadded<AtomicIsize>,
    /// LIFO owner index, modified exclusively by the single [`Worker`].
    bottom: CachePadded<AtomicIsize>,
    /// Current active circular buffer. Swapped only by [`Worker`] on resize (`Release`) and
    /// read by stealers (`Acquire`).
    buffer: CachePadded<AtomicPtr<Buffer<T>>>,
    /// Retired pre-resize buffers kept alive until all `Worker`/`Stealer` handles drop.
    /// Accessed exclusively by the single `Worker` in `grow`, and by `Drop` once `Arc` count is 0.
    retired: UnsafeCell<Vec<*mut Buffer<T>>>,
}

impl<T> DequeInner<T> {
    fn new(min_cap: usize) -> Self {
        let cap = min_cap.max(2).next_power_of_two();
        let buf = Box::into_raw(Box::new(Buffer::new(cap)));
        Self {
            top: CachePadded(AtomicIsize::new(0)),
            bottom: CachePadded(AtomicIsize::new(0)),
            buffer: CachePadded(AtomicPtr::new(buf)),
            retired: UnsafeCell::new(Vec::new()),
        }
    }

    /// Doubles the circular buffer capacity, copies active entries `[t..b)` into the new buffer,
    /// publishes it with `Release` ordering, and retires the previous buffer for safe reclamation
    /// on drop.
    ///
    /// # Safety
    /// Must be called exclusively by the single [`Worker`] thread.
    #[cold]
    unsafe fn grow(&self, old_buf: *mut Buffer<T>, t: isize, b: isize) -> *mut Buffer<T> {
        let old_ref = unsafe { &*old_buf };
        let new_cap = old_ref
            .cap()
            .checked_mul(2)
            .expect("chase-lev deque capacity overflow");
        let new_buf = Box::new(Buffer::new(new_cap));

        let len = b.wrapping_sub(t).max(0) as usize;
        for offset in 0..len {
            let idx = t.wrapping_add(offset as isize);
            let ptr = old_ref.load(idx);
            new_buf.store(idx, ptr);
        }

        let new_raw = Box::into_raw(new_buf);
        self.buffer.0.store(new_raw, Ordering::Release);
        // SAFETY: Only the single owner thread accesses `retired` while the deque is live.
        unsafe { (*self.retired.get()).push(old_buf) };
        new_raw
    }
}

impl<T> Drop for DequeInner<T> {
    fn drop(&mut self) {
        // Exclusive access guaranteed: all `Worker` and `Stealer` clones of `Arc<DequeInner<T>>`
        // have been dropped.
        let t = *self.top.0.get_mut();
        let b = *self.bottom.0.get_mut();
        let cur_buf = *self.buffer.0.get_mut();

        if !cur_buf.is_null() {
            // SAFETY: `cur_buf` was allocated by `Box::into_raw` and is now exclusively owned.
            let buf = unsafe { Box::from_raw(cur_buf) };
            let len = b.wrapping_sub(t).max(0) as usize;
            for offset in 0..len {
                let idx = t.wrapping_add(offset as isize);
                let item_ptr = buf.load(idx);
                if !item_ptr.is_null() {
                    // SAFETY: Every pointer in `[t..b)` was created via `Box::into_raw` in `push`
                    // and has neither been popped nor stolen.
                    unsafe { drop(Box::from_raw(item_ptr)) };
                }
            }
        }

        // Reclaim all retired pre-resize buffers (their item pointers were either copied forward
        // or already consumed).
        let retired = self.retired.get_mut();
        for old_buf in retired.drain(..) {
            if !old_buf.is_null() {
                // SAFETY: Each retired pointer came from `Box::into_raw(Box::new(Buffer::new(..)))`.
                unsafe { drop(Box::from_raw(old_buf)) };
            }
        }
    }
}

/// Owner handle for the LIFO end of a Chase-Lev work-stealing deque.
///
/// `Worker<T>` is `Send` (when `T: Send`) but deliberately `!Sync`: only one thread at a time
/// may call [`push`](Self::push) and [`pop`](Self::pop).
pub struct Worker<T> {
    inner: Arc<DequeInner<T>>,
    /// Ensures `Worker<T>` is `!Sync` while remaining `Send` via explicit `unsafe impl Send`.
    _not_sync: PhantomData<*mut ()>,
}

/// Stealer handle for the FIFO end of a Chase-Lev work-stealing deque.
///
/// `Stealer<T>` is cheaply `Clone`, `Send`, and `Sync` (when `T: Send`).
pub struct Stealer<T> {
    inner: Arc<DequeInner<T>>,
}

// SAFETY: `Worker<T>` has exclusive access to the LIFO end and transfers `T: Send` items across
// threads via atomic synchronization.
unsafe impl<T: Send> Send for Worker<T> {}
// SAFETY: `Stealer<T>` only performs synchronized lock-free atomic operations on `DequeInner<T>`
// and transfers `T: Send` items across threads.
unsafe impl<T: Send> Send for Stealer<T> {}
// SAFETY: Multiple threads may concurrently call `steal` through `&Stealer<T>`.
unsafe impl<T: Send> Sync for Stealer<T> {}

impl<T> Clone for Stealer<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Creates a new Chase-Lev work-stealing deque with the default initial capacity.
pub fn new_deque<T: Send>() -> (Worker<T>, Stealer<T>) {
    Worker::new()
}

impl<T> Worker<T> {
    /// Creates a new `(Worker, Stealer)` pair with default initial capacity.
    pub fn new() -> (Self, Stealer<T>) {
        Self::with_capacity(DEFAULT_MIN_CAPACITY)
    }

    /// Creates a new `(Worker, Stealer)` pair whose circular buffer holds at least `min_cap`
    /// items before its first resize (rounded up to a power of two).
    pub fn with_capacity(min_cap: usize) -> (Self, Stealer<T>) {
        let inner = Arc::new(DequeInner::new(min_cap));
        let stealer = Stealer {
            inner: Arc::clone(&inner),
        };
        let worker = Self {
            inner,
            _not_sync: PhantomData,
        };
        (worker, stealer)
    }

    /// Creates an additional [`Stealer`] handle attached to this deque.
    pub fn stealer(&self) -> Stealer<T> {
        Stealer {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Current circular buffer capacity (always a power of two).
    #[inline]
    pub fn capacity(&self) -> usize {
        let buf = self.inner.buffer.0.load(Ordering::Relaxed);
        // SAFETY: The owner thread is the only writer to `buffer`, so `buf` is valid.
        unsafe { (*buf).cap() }
    }

    /// Approximate number of items currently in the deque.
    #[inline]
    pub fn len(&self) -> usize {
        let b = self.inner.bottom.0.load(Ordering::Relaxed);
        let t = self.inner.top.0.load(Ordering::Relaxed);
        b.wrapping_sub(t).max(0) as usize
    }

    /// Returns `true` if the deque currently appears empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pushes `item` onto the bottom (LIFO end) of the deque, resizing automatically if full.
    #[inline]
    pub fn push(&self, item: T) {
        let b = self.inner.bottom.0.load(Ordering::Relaxed);
        let t = self.inner.top.0.load(Ordering::Acquire);
        let mut buf = self.inner.buffer.0.load(Ordering::Relaxed);

        // SAFETY: Only `self` mutates `buffer`, so `buf` remains live throughout `push`.
        let cap = unsafe { (*buf).cap() as isize };
        if b.wrapping_sub(t) >= cap {
            // SAFETY: Called exclusively by the owner thread.
            buf = unsafe { self.inner.grow(buf, t, b) };
        }

        let raw = Box::into_raw(Box::new(item));
        // SAFETY: `buf` is valid and has at least one free slot at `b`.
        unsafe { (*buf).store(b, raw) };
        // Release fence ensures the slot write (and any buffer growth) is visible before
        // stealers observe the incremented `bottom`.
        fence(Ordering::Release);
        self.inner
            .bottom
            .0
            .store(b.wrapping_add(1), Ordering::Relaxed);
    }

    /// Pops an item from the bottom (LIFO end) of the deque.
    #[inline]
    pub fn pop(&self) -> Option<T> {
        let b = self.inner.bottom.0.load(Ordering::Relaxed).wrapping_sub(1);
        let buf = self.inner.buffer.0.load(Ordering::Relaxed);
        self.inner.bottom.0.store(b, Ordering::Relaxed);
        // SeqCst fence pairs with the SeqCst fence in `Stealer::steal` (Dekker exclusion on the
        // last remaining slot).
        fence(Ordering::SeqCst);
        let t = self.inner.top.0.load(Ordering::Relaxed);

        if b.wrapping_sub(t) >= 0 {
            // SAFETY: `buf` is the current buffer and slot `b` was previously written by `push`.
            let raw = unsafe { (*buf).load(b) };
            if t == b {
                // Exactly one item remained; compete with concurrent stealers via CAS on `top`.
                let won = self
                    .inner
                    .top
                    .0
                    .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok();
                self.inner
                    .bottom
                    .0
                    .store(b.wrapping_add(1), Ordering::Relaxed);
                if won {
                    // SAFETY: CAS succeeded, giving us exclusive ownership of `raw`.
                    Some(unsafe { *Box::from_raw(raw) })
                } else {
                    None
                }
            } else {
                // Strictly more than one item (`t < b`); no stealer can observe slot `b`.
                // SAFETY: We hold exclusive ownership of `raw`.
                Some(unsafe { *Box::from_raw(raw) })
            }
        } else {
            // Deque was empty (`t > b`); restore `bottom`.
            self.inner
                .bottom
                .0
                .store(b.wrapping_add(1), Ordering::Relaxed);
            None
        }
    }
}

impl<T> Stealer<T> {
    /// Attempts a single non-blocking steal from the top (FIFO end) of the deque.
    #[inline]
    pub fn steal(&self) -> StealResult<T> {
        let t = self.inner.top.0.load(Ordering::Acquire);
        // SeqCst fence ensures `top` is loaded strictly before `bottom`, pairing with `pop`.
        fence(Ordering::SeqCst);
        let b = self.inner.bottom.0.load(Ordering::Acquire);

        if b.wrapping_sub(t) > 0 {
            let buf = self.inner.buffer.0.load(Ordering::Acquire);
            // SAFETY: `buf` stays allocated for the entire lifetime of `Arc<DequeInner<T>>`, and
            // loading an `AtomicPtr<T>` slot is race-free even if the owner concurrently writes it.
            let raw = unsafe { (*buf).load(t) };

            if self
                .inner
                .top
                .0
                .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                .is_err()
            {
                return StealResult::Retry;
            }
            // SAFETY: Winning the CAS on `top` from `t` to `t + 1` transfers exclusive ownership
            // of the boxed item that was written at slot `t` before `bottom` was released.
            StealResult::Success(unsafe { *Box::from_raw(raw) })
        } else {
            StealResult::Empty
        }
    }

    /// Repeatedly attempts to steal while encountering contention (`StealResult::Retry`),
    /// returning `Some(item)` on success or `None` once observed empty.
    #[inline]
    pub fn steal_loop(&self) -> Option<T> {
        loop {
            match self.steal() {
                StealResult::Success(v) => return Some(v),
                StealResult::Empty => return None,
                StealResult::Retry => std::hint::spin_loop(),
            }
        }
    }

    /// Returns `true` if the deque currently appears empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        let t = self.inner.top.0.load(Ordering::Relaxed);
        let b = self.inner.bottom.0.load(Ordering::Relaxed);
        b.wrapping_sub(t) <= 0
    }
}
