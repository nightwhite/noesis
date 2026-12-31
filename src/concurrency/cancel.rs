//! Hierarchical cancellation tokens, RAII drop guards, and lock-free cancellation probes.
//!
//! - [`CancelToken`] propagates cancellation parent -> child (and recursively to descendants),
//!   while cancelling a child NEVER cancels its parent or siblings.
//! - [`CancelGuard`] automatically cancels its token on drop (including stack unwinding during
//!   a panic) unless explicitly disarmed via [`CancelGuard::disarm`].
//! - Callback listeners registered via [`CancelToken::on_cancel`] are invoked outside internal
//!   locks to prevent lock-order inversions, fire at most once, and can be unregistered.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// Opaque identifier for a registered cancellation callback listener.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CancelListenerId(u64);

type ListenerFn = Box<dyn FnOnce() + Send + 'static>;

struct CancelInner {
    reason: Option<String>,
    children: Vec<Weak<CancelState>>,
    listeners: Vec<(u64, ListenerFn)>,
    next_listener_id: u64,
}

struct CancelState {
    cancelled: AtomicBool,
    inner: Mutex<CancelInner>,
    cv: Condvar,
}

impl CancelState {
    fn new(cancelled: bool, reason: Option<String>) -> Arc<Self> {
        Arc::new(Self {
            cancelled: AtomicBool::new(cancelled),
            inner: Mutex::new(CancelInner {
                reason,
                children: Vec::new(),
                listeners: Vec::new(),
                next_listener_id: 1,
            }),
            cv: Condvar::new(),
        })
    }
}

/// Cooperative, thread-safe, hierarchical cancellation token.
#[derive(Clone)]
pub struct CancelToken {
    state: Arc<CancelState>,
}

impl fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelToken")
            .field("cancelled", &self.is_cancelled())
            .field("reason", &self.reason())
            .finish()
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    /// Creates a new uncancelled root token.
    pub fn new() -> Self {
        Self {
            state: CancelState::new(false, None),
        }
    }

    /// Creates a token that is already in the cancelled state.
    pub fn already_cancelled(reason: Option<String>) -> Self {
        Self {
            state: CancelState::new(true, reason),
        }
    }

    /// Lock-free check for whether this token (or any ancestor) has been cancelled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::Acquire)
    }

    /// Returns the cancellation reason, if one was provided.
    pub fn reason(&self) -> Option<String> {
        let guard = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.reason.clone()
    }

    /// Cancels this token and all descendant child tokens.
    ///
    /// Returns `true` if this call transitioned the token from active to cancelled,
    /// or `false` if it was already cancelled.
    pub fn cancel(&self) -> bool {
        self.cancel_internal(None)
    }

    /// Cancels this token and all descendant child tokens with a diagnostic reason.
    ///
    /// Returns `true` if this call transitioned the token from active to cancelled.
    pub fn cancel_with_reason(&self, reason: impl Into<String>) -> bool {
        self.cancel_internal(Some(reason.into()))
    }

    fn cancel_internal(&self, reason: Option<String>) -> bool {
        let (listeners, children) = {
            let mut guard = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
            if self.state.cancelled.swap(true, Ordering::SeqCst) {
                return false;
            }
            guard.reason = reason.clone();
            let listeners = std::mem::take(&mut guard.listeners);
            let children = std::mem::take(&mut guard.children);
            self.state.cv.notify_all();
            (listeners, children)
        };

        // Invoke callbacks and propagate to children AFTER releasing our mutex so
        // listeners can safely inspect tokens or acquire other locks without deadlock.
        for (_, cb) in listeners {
            cb();
        }
        for weak in children {
            if let Some(child_state) = weak.upgrade() {
                let child = CancelToken { state: child_state };
                child.cancel_internal(reason.clone());
            }
        }
        true
    }

    /// Derives a child token linked to `self`.
    ///
    /// When `self` is cancelled, the child is automatically cancelled.
    /// Cancelling the child NEVER cancels `self` or any sibling tokens.
    pub fn child_token(&self) -> CancelToken {
        let mut guard = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self.state.cancelled.load(Ordering::Acquire) {
            return CancelToken {
                state: CancelState::new(true, guard.reason.clone()),
            };
        }
        let child_state = CancelState::new(false, None);
        if guard.children.len() >= 16 {
            guard.children.retain(|w| w.strong_count() > 0);
        }
        guard.children.push(Arc::downgrade(&child_state));
        CancelToken { state: child_state }
    }

    /// Creates an armed [`CancelGuard`] that cancels this token when dropped.
    pub fn drop_guard(&self) -> CancelGuard {
        CancelGuard::new(self.clone())
    }

    /// Creates an armed [`CancelGuard`] that cancels this token with `reason` when dropped.
    pub fn drop_guard_with_reason(&self, reason: impl Into<String>) -> CancelGuard {
        CancelGuard::with_reason(self.clone(), reason)
    }

    /// Registers a one-shot callback invoked when this token is cancelled.
    ///
    /// If the token is ALREADY cancelled, `f` is invoked immediately (outside internal locks)
    /// and an inert [`CancelListenerId`] is returned.
    pub fn on_cancel<F>(&self, f: F) -> CancelListenerId
    where
        F: FnOnce() + Send + 'static,
    {
        let immediate = {
            let mut guard = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
            if self.state.cancelled.load(Ordering::Acquire) {
                Some(f)
            } else {
                let id = guard.next_listener_id;
                guard.next_listener_id = guard.next_listener_id.wrapping_add(1).max(1);
                guard.listeners.push((id, Box::new(f)));
                return CancelListenerId(id);
            }
        };
        if let Some(cb) = immediate {
            cb();
        }
        CancelListenerId(0)
    }

    /// Unregisters a previously registered listener if it has not already fired.
    ///
    /// Returns `true` if the listener was found and removed.
    pub fn unregister(&self, id: CancelListenerId) -> bool {
        if id.0 == 0 {
            return false;
        }
        let mut guard = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.listeners.iter().position(|(lid, _)| *lid == id.0) {
            let _ = guard.listeners.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Blocks the current thread until this token is cancelled.
    pub fn wait(&self) {
        if self.is_cancelled() {
            return;
        }
        let mut guard = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        while !self.state.cancelled.load(Ordering::Acquire) {
            guard = self.state.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Blocks the current thread until this token is cancelled or `timeout` elapses.
    ///
    /// Returns `true` if cancelled, `false` if the timeout elapsed first.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        if self.is_cancelled() {
            return true;
        }
        let deadline = Instant::now() + timeout;
        let mut guard = self.state.inner.lock().unwrap_or_else(|e| e.into_inner());
        while !self.state.cancelled.load(Ordering::Acquire) {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return self.state.cancelled.load(Ordering::Acquire);
            };
            let (g, res) = self
                .state
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
            if res.timed_out() {
                return self.state.cancelled.load(Ordering::Acquire);
            }
        }
        true
    }
}

/// RAII guard that automatically cancels its [`CancelToken`] on drop unless disarmed.
#[derive(Debug)]
pub struct CancelGuard {
    token: CancelToken,
    armed: bool,
    reason: Option<String>,
}

impl CancelGuard {
    /// Creates a new armed `CancelGuard` for `token`.
    pub fn new(token: CancelToken) -> Self {
        Self {
            token,
            armed: true,
            reason: None,
        }
    }

    /// Creates a new armed `CancelGuard` that cancels `token` with `reason` on drop.
    pub fn with_reason(token: CancelToken, reason: impl Into<String>) -> Self {
        Self {
            token,
            armed: true,
            reason: Some(reason.into()),
        }
    }

    /// Disarms the guard and returns the underlying [`CancelToken`] without cancelling it.
    pub fn disarm(mut self) -> CancelToken {
        self.armed = false;
        self.token.clone()
    }

    /// Disarms the guard in place so dropping it will not cancel the token.
    pub fn disarm_in_place(&mut self) {
        self.armed = false;
    }

    /// Returns `true` if dropping this guard will cancel the token.
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Borrows the underlying [`CancelToken`].
    pub fn token(&self) -> &CancelToken {
        &self.token
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            match self.reason.take() {
                Some(reason) => {
                    self.token.cancel_with_reason(reason);
                }
                None => {
                    self.token.cancel();
                }
            }
        }
    }
}
