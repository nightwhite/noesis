//! Dynamic thread-local storage ([`TlsKey<T>`]) with guaranteed drop on thread exit,
//! plus a scoped per-thread bump arena registry ([`ThreadArena`], [`ThreadArenaRegistry`]).
//!
//! Zero external Cargo dependencies.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

// =============================================================================
// 1. Dynamic Thread-Local Storage (`TlsKey<T>`)
// =============================================================================

static NEXT_TLS_KEY_ID: AtomicU64 = AtomicU64::new(1);

struct TlsTable {
    slots: HashMap<u64, Box<dyn Any>>,
}

impl TlsTable {
    fn new() -> Self {
        Self {
            slots: HashMap::new(),
        }
    }
}

impl Drop for TlsTable {
    fn drop(&mut self) {
        // Drain iteratively so even destructors that insert/touch state cannot leave items behind.
        while !self.slots.is_empty() {
            let batch = std::mem::take(&mut self.slots);
            drop(batch);
        }
    }
}

thread_local! {
    static TLS_TABLE: RefCell<TlsTable> = RefCell::new(TlsTable::new());
}

/// Dynamic thread-local storage key storing an independent `T` per OS thread.
///
/// Unlike static `thread_local!` items, `TlsKey<T>` can be created dynamically at runtime,
/// shared across threads via `Arc<TlsKey<T>>` (or stored in a `static`), and automatically
/// invokes `T::drop()` on each thread when that thread exits.
///
/// Notice that `T` does **not** need to implement `Send` or `Sync` because each thread only
/// ever accesses and drops its own thread-local instance.
pub struct TlsKey<T: 'static> {
    id: u64,
    _marker: PhantomData<fn() -> T>,
}

// SAFETY: `TlsKey<T>` only stores an integer key ID; values live strictly on their owning thread.
unsafe impl<T: 'static> Send for TlsKey<T> {}
unsafe impl<T: 'static> Sync for TlsKey<T> {}

impl<T: 'static> TlsKey<T> {
    /// Allocates a new globally unique dynamic TLS key.
    pub fn new() -> Self {
        let id = NEXT_TLS_KEY_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            _marker: PhantomData,
        }
    }

    /// Returns the globally unique numeric identifier for this key.
    pub fn key_id(&self) -> u64 {
        self.id
    }

    /// Returns `true` if the calling thread currently holds a value for this key.
    pub fn is_set(&self) -> bool {
        TLS_TABLE
            .try_with(|cell| cell.borrow().slots.contains_key(&self.id))
            .unwrap_or(false)
    }

    /// Inserts or replaces the calling thread's value for this key, returning any prior value.
    pub fn set(&self, value: T) -> Option<T> {
        let boxed: Box<dyn Any> = Box::new(value);
        let prev = TLS_TABLE
            .try_with(|cell| cell.borrow_mut().slots.insert(self.id, boxed))
            .ok()
            .flatten();
        // Downcast/drop outside the RefCell borrow to stay re-entrancy safe.
        prev.and_then(|b| b.downcast::<T>().ok().map(|v| *v))
    }

    /// Removes and returns the calling thread's value for this key, if present.
    pub fn take(&self) -> Option<T> {
        let prev = TLS_TABLE
            .try_with(|cell| cell.borrow_mut().slots.remove(&self.id))
            .ok()
            .flatten();
        prev.and_then(|b| b.downcast::<T>().ok().map(|v| *v))
    }

    /// Borrows the calling thread's value immutably and runs `f`, returning `None` if unset.
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        TLS_TABLE
            .try_with(|cell| {
                let borrow = cell.borrow();
                let entry = borrow.slots.get(&self.id)?;
                let typed = entry.downcast_ref::<T>()?;
                Some(f(typed))
            })
            .ok()
            .flatten()
    }

    /// Borrows the calling thread's value mutably and runs `f`, returning `None` if unset.
    pub fn with_mut<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        TLS_TABLE
            .try_with(|cell| {
                let mut borrow = cell.borrow_mut();
                let entry = borrow.slots.get_mut(&self.id)?;
                let typed = entry.downcast_mut::<T>()?;
                Some(f(typed))
            })
            .ok()
            .flatten()
    }

    /// Ensures the calling thread's slot is initialized via `init`, then runs `f` with `&T`.
    ///
    /// `init` is executed outside any `RefCell` borrow so it may safely access other `TlsKey`s.
    pub fn get_or_init<R>(&self, init: impl FnOnce() -> T, f: impl FnOnce(&T) -> R) -> R {
        if !self.is_set() {
            let val = init();
            let _ = self.set(val);
        }
        self.with(f)
            .expect("TlsKey slot initialized on active thread")
    }

    /// Ensures the calling thread's slot is initialized via `init`, then runs `f` with `&mut T`.
    pub fn get_or_init_mut<R>(&self, init: impl FnOnce() -> T, f: impl FnOnce(&mut T) -> R) -> R {
        if !self.is_set() {
            let val = init();
            let _ = self.set(val);
        }
        self.with_mut(f)
            .expect("TlsKey slot initialized on active thread")
    }

    /// Returns a cloned copy of the calling thread's value, if present.
    pub fn get_cloned(&self) -> Option<T>
    where
        T: Clone,
    {
        self.with(Clone::clone)
    }
}

impl<T: 'static> Default for TlsKey<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: 'static> fmt::Debug for TlsKey<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsKey").field("id", &self.id).finish()
    }
}

// =============================================================================
// 2. Scoped Per-Thread Bump Arena & ThreadArenaRegistry
// =============================================================================

/// Fast thread-local bump allocator for scratch frames and scoped `!N2` arena allocations.
#[derive(Debug)]
pub struct ThreadArena {
    storage: Vec<u8>,
    offset: usize,
    alloc_count: usize,
}

impl ThreadArena {
    /// Creates a new fixed-capacity bump arena of `capacity_bytes` zeroed bytes.
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            storage: vec![0u8; capacity_bytes],
            offset: 0,
            alloc_count: 0,
        }
    }

    /// Total capacity in bytes.
    pub fn capacity(&self) -> usize {
        self.storage.len()
    }

    /// Bytes currently consumed.
    pub fn used(&self) -> usize {
        self.offset
    }

    /// Bytes remaining before capacity is exhausted.
    pub fn remaining(&self) -> usize {
        self.storage.len().saturating_sub(self.offset)
    }

    /// Number of successful allocations since the last reset.
    pub fn alloc_count(&self) -> usize {
        self.alloc_count
    }

    /// Records the current bump offset so temporary sub-allocations can be rewound.
    pub fn checkpoint(&self) -> usize {
        self.offset
    }

    /// Rewinds the arena bump pointer back to a prior [`checkpoint`](Self::checkpoint).
    pub fn rewind(&mut self, checkpoint: usize) {
        if checkpoint <= self.offset {
            self.offset = checkpoint;
        }
    }

    /// Resets the bump pointer to `0` without reallocating backing memory.
    pub fn reset(&mut self) {
        self.offset = 0;
        self.alloc_count = 0;
    }

    /// Allocates `len` zeroed bytes aligned to power-of-two `align` relative to the backing buffer.
    pub fn alloc_zeroed(&mut self, len: usize, align: usize) -> Option<&mut [u8]> {
        if !align.is_power_of_two() {
            return None;
        }
        let base = self.storage.as_ptr() as usize;
        let cur_addr = base.checked_add(self.offset)?;
        let aligned_addr = cur_addr.checked_add(align - 1)? & !(align - 1);
        let start = aligned_addr - base;
        let end = start.checked_add(len)?;
        if end > self.storage.len() {
            return None;
        }
        self.offset = end;
        self.alloc_count += 1;
        let slice = &mut self.storage[start..end];
        slice.fill(0);
        Some(slice)
    }

    /// Copies `bytes` into the arena with alignment `align` and returns the allocated slice.
    pub fn alloc_bytes(&mut self, bytes: &[u8], align: usize) -> Option<&mut [u8]> {
        let dst = self.alloc_zeroed(bytes.len(), align)?;
        dst.copy_from_slice(bytes);
        Some(dst)
    }

    /// Copies UTF-8 string `s` into the arena and returns the arena-backed `&str`.
    pub fn alloc_str(&mut self, s: &str) -> Option<&str> {
        let dst = self.alloc_bytes(s.as_bytes(), 1)?;
        std::str::from_utf8(dst).ok()
    }
}

struct ArenaStack {
    arenas: Vec<ThreadArena>,
}

impl ArenaStack {
    fn new() -> Self {
        Self { arenas: Vec::new() }
    }
}

thread_local! {
    static THREAD_ARENAS: RefCell<ArenaStack> = RefCell::new(ArenaStack::new());
}

/// RAII scope guard that pops the thread's active arena on drop.
pub struct ArenaScopeGuard {
    _not_send: PhantomData<*const ()>,
}

impl Drop for ArenaScopeGuard {
    fn drop(&mut self) {
        let _ = THREAD_ARENAS.try_with(|cell| {
            let _ = cell.borrow_mut().arenas.pop();
        });
    }
}

/// Scoped per-thread bump arena registry providing isolated LIFO scratch arenas per OS thread.
pub struct ThreadArenaRegistry;

impl ThreadArenaRegistry {
    /// Pushes a new scoped arena of `capacity_bytes` onto the calling thread's arena stack.
    ///
    /// Dropping the returned [`ArenaScopeGuard`] pops and releases the arena cleanly.
    pub fn enter_scope(capacity_bytes: usize) -> ArenaScopeGuard {
        THREAD_ARENAS.with(|cell| {
            cell.borrow_mut()
                .arenas
                .push(ThreadArena::new(capacity_bytes));
        });
        ArenaScopeGuard {
            _not_send: PhantomData,
        }
    }

    /// Runs `f` with mutable access to the innermost active arena on the calling thread.
    pub fn with_current<R>(f: impl FnOnce(&mut ThreadArena) -> R) -> Option<R> {
        THREAD_ARENAS
            .try_with(|cell| {
                let mut stack = cell.borrow_mut();
                let top = stack.arenas.last_mut()?;
                Some(f(top))
            })
            .ok()
            .flatten()
    }

    /// Number of active nested arena scopes on the calling thread.
    pub fn depth() -> usize {
        THREAD_ARENAS
            .try_with(|cell| cell.borrow().arenas.len())
            .unwrap_or(0)
    }

    /// Total bytes used across all active arena scopes on the calling thread.
    pub fn total_used_bytes() -> usize {
        THREAD_ARENAS
            .try_with(|cell| cell.borrow().arenas.iter().map(ThreadArena::used).sum())
            .unwrap_or(0)
    }

    /// Total capacity in bytes across all active arena scopes on the calling thread.
    pub fn total_capacity_bytes() -> usize {
        THREAD_ARENAS
            .try_with(|cell| cell.borrow().arenas.iter().map(ThreadArena::capacity).sum())
            .unwrap_or(0)
    }
}
