//! Structured Concurrency, Streaming Backpressure & Cancellation Safety (`R2-2`).
//!
//! Built with **zero external Cargo dependencies**:
//! - [`cancel`]: Hierarchical [`CancelToken`] (parent -> child propagation, child -> parent
//!   isolation), callback listeners, and RAII [`CancelGuard`].
//! - [`channels`]: Bounded backpressured [`mpsc::channel`] (`send`, `try_send`, `send_timeout`,
//!   `send_cancelable`, `recv`, `recv_timeout`, `recv_cancelable`) and [`oneshot::channel`].
//! - [`scope`]: [`task::scope`] structured concurrency joining every child with auto-sibling
//!   cancellation on error/panic, [`InFlightTracker`] + [`InFlightTracker::shutdown_drain`],
//!   100% cancellation-safe [`select2`] / [`select2_cancelable`] / [`select2_timeout`], and
//!   [`timeout`].
//! - [`stream`]: Pull/push backpressured [`Stream<T>`] (`from_mpsc`, `map`, `filter`, `take`,
//!   `buffered`, `collect_bounded`) enforcing strictly bounded memory under slow consumers.

pub mod cancel;
pub mod channels;
pub mod scope;
pub mod stream;

pub use cancel::{CancelGuard, CancelListenerId, CancelToken};
pub use channels::{
    mpsc, oneshot, CancelRecvError, CancelRecvTimeoutError, CancelSendError,
    CancelSendTimeoutError, RecvError, RecvTimeoutError, Selectable, SendError, SendTimeoutError,
    TryRecvError, TrySendError,
};
pub use scope::{
    select2, select2_cancelable, select2_timeout, task, timeout, DrainReport, DrainTimeout,
    InFlightGuard, InFlightTracker, JoinTaskError, ScopeError, ScopedTaskHandle, Select2,
    Select2Cancel, Select2Timeout, TaskScope, TimeoutError, TrackerClosedError,
};
pub use stream::{BackpressureMetrics, BoundExceeded, Stream};
