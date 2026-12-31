//! Pull/push backpressured [`Stream<T>`] abstraction enforcing strictly bounded memory
//! under slow consumers.
//!
//! Combinators:
//! - Sources: [`Stream::from_iter`], [`Stream::from_fn`], [`Stream::from_mpsc`],
//!   [`Stream::from_mpsc_cancelable`], [`Stream::push_channel`]
//! - Transforms: [`Stream::map`], [`Stream::filter`], [`Stream::take`], [`Stream::with_cancel`]
//! - Bounded async-style prefetch/backpressure: [`Stream::buffered`],
//!   [`Stream::buffered_with_metrics`], [`Stream::buffered_cancelable`]
//! - Bounded sink: [`Stream::collect_bounded`]

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::cancel::{CancelListenerId, CancelToken};
use super::channels::mpsc;

/// Telemetry for observing backpressure and peak in-flight occupancy in a [`Stream::buffered`] stage.
#[derive(Debug, Default)]
pub struct BackpressureMetrics {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    items_produced: AtomicU64,
    items_consumed: AtomicU64,
}

impl BackpressureMetrics {
    /// Creates a new zeroed metrics counter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current number of items in-flight (buffered + currently checked out by consumer).
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Maximum observed in-flight items across the stream's lifetime.
    pub fn peak_in_flight(&self) -> usize {
        self.peak_in_flight.load(Ordering::Acquire)
    }

    /// Total items pulled from upstream into the buffered stage.
    pub fn items_produced(&self) -> u64 {
        self.items_produced.load(Ordering::Acquire)
    }

    /// Total items completed by the downstream consumer.
    pub fn items_consumed(&self) -> u64 {
        self.items_consumed.load(Ordering::Acquire)
    }

    fn record_enter(&self) {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(now, Ordering::SeqCst);
        self.items_produced.fetch_add(1, Ordering::Relaxed);
    }

    fn record_exit(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.items_consumed.fetch_add(1, Ordering::Relaxed);
    }

    fn record_drop_remaining(&self, dropped: usize) {
        if dropped > 0 {
            self.in_flight.fetch_sub(dropped, Ordering::SeqCst);
        }
    }
}

/// Error returned by [`Stream::collect_bounded`] when the stream yields more than `limit` items.
#[derive(Debug, PartialEq, Eq)]
pub struct BoundExceeded<T> {
    pub limit: usize,
    pub collected: Vec<T>,
}

impl<T> fmt::Display for BoundExceeded<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "stream exceeded bounded collection limit of {} item(s)",
            self.limit
        )
    }
}

impl<T: fmt::Debug> Error for BoundExceeded<T> {}

trait StreamSource<T>: Send {
    fn next_item(&mut self) -> Option<T>;
}

struct IterSource<I>(I);
impl<T, I: Iterator<Item = T> + Send> StreamSource<T> for IterSource<I> {
    fn next_item(&mut self) -> Option<T> {
        self.0.next()
    }
}

struct FnSource<F>(F);
impl<T, F: FnMut() -> Option<T> + Send> StreamSource<T> for FnSource<F> {
    fn next_item(&mut self) -> Option<T> {
        (self.0)()
    }
}

struct MpscSource<T> {
    rx: mpsc::Receiver<T>,
    token: Option<CancelToken>,
}

impl<T: Send + 'static> StreamSource<T> for MpscSource<T> {
    fn next_item(&mut self) -> Option<T> {
        match &self.token {
            Some(tok) => self.rx.recv_cancelable(tok).ok(),
            None => self.rx.recv().ok(),
        }
    }
}

struct MapSource<T, F> {
    upstream: Box<dyn StreamSource<T>>,
    f: F,
}

impl<T, U, F: FnMut(T) -> U + Send> StreamSource<U> for MapSource<T, F> {
    fn next_item(&mut self) -> Option<U> {
        self.upstream.next_item().map(&mut self.f)
    }
}

struct FilterSource<T, F> {
    upstream: Box<dyn StreamSource<T>>,
    pred: F,
}

impl<T, F: FnMut(&T) -> bool + Send> StreamSource<T> for FilterSource<T, F> {
    fn next_item(&mut self) -> Option<T> {
        while let Some(item) = self.upstream.next_item() {
            if (self.pred)(&item) {
                return Some(item);
            }
        }
        None
    }
}

struct TakeSource<T> {
    upstream: Box<dyn StreamSource<T>>,
    remaining: usize,
}

impl<T> StreamSource<T> for TakeSource<T> {
    fn next_item(&mut self) -> Option<T> {
        if self.remaining == 0 {
            return None;
        }
        let item = self.upstream.next_item()?;
        self.remaining -= 1;
        Some(item)
    }
}

struct CancelSource<T> {
    upstream: Box<dyn StreamSource<T>>,
    token: CancelToken,
}

impl<T> StreamSource<T> for CancelSource<T> {
    fn next_item(&mut self) -> Option<T> {
        if self.token.is_cancelled() {
            return None;
        }
        self.upstream.next_item()
    }
}

struct BufferedState<T> {
    queue: VecDeque<T>,
    permits: usize,
    producer_done: bool,
    consumer_closed: bool,
}

struct BufferedShared<T> {
    state: Mutex<BufferedState<T>>,
    permits_cv: Condvar,
    not_empty: Condvar,
    metrics: Arc<BackpressureMetrics>,
}

struct ProducerExitGuard<T> {
    shared: Arc<BufferedShared<T>>,
}

impl<T> Drop for ProducerExitGuard<T> {
    fn drop(&mut self) {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.producer_done = true;
        self.shared.not_empty.notify_all();
    }
}

struct BufferedSource<T> {
    shared: Arc<BufferedShared<T>>,
    token: Option<CancelToken>,
    listener_id: Option<CancelListenerId>,
    checked_out: bool,
    producer: Option<JoinHandle<()>>,
}

impl<T> BufferedSource<T>
where
    T: Send + 'static,
{
    fn new(
        mut upstream: Box<dyn StreamSource<T>>,
        max_in_flight: usize,
        token: Option<CancelToken>,
        metrics: Arc<BackpressureMetrics>,
    ) -> Self {
        assert!(
            max_in_flight > 0,
            "Stream::buffered max_in_flight must be >= 1"
        );
        let shared = Arc::new(BufferedShared {
            state: Mutex::new(BufferedState {
                queue: VecDeque::with_capacity(max_in_flight.min(1024)),
                permits: max_in_flight,
                producer_done: false,
                consumer_closed: false,
            }),
            permits_cv: Condvar::new(),
            not_empty: Condvar::new(),
            metrics,
        });

        let listener_id = token.as_ref().map(|tok| {
            let sh = Arc::clone(&shared);
            tok.on_cancel(move || {
                let _g = sh.state.lock().unwrap_or_else(|e| e.into_inner());
                sh.permits_cv.notify_all();
                sh.not_empty.notify_all();
            })
        });

        let shared_prod = Arc::clone(&shared);
        let tok_prod = token.clone();
        let producer = thread::Builder::new()
            .spawn(move || {
                let _exit = ProducerExitGuard {
                    shared: Arc::clone(&shared_prod),
                };
                loop {
                    // Acquire a backpressure permit BEFORE pulling from upstream so total
                    // in-flight items (queued + checked out) NEVER exceed `max_in_flight`.
                    {
                        let mut guard = shared_prod.state.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.permits == 0
                            && !guard.consumer_closed
                            && !tok_prod.as_ref().is_some_and(CancelToken::is_cancelled)
                        {
                            guard = shared_prod
                                .permits_cv
                                .wait(guard)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.consumer_closed
                            || tok_prod.as_ref().is_some_and(CancelToken::is_cancelled)
                        {
                            break;
                        }
                        guard.permits -= 1;
                    }

                    let Some(item) = upstream.next_item() else {
                        // Upstream finished; restore unused permit and exit.
                        let mut guard = shared_prod.state.lock().unwrap_or_else(|e| e.into_inner());
                        guard.permits += 1;
                        guard.producer_done = true;
                        shared_prod.not_empty.notify_all();
                        break;
                    };

                    let mut guard = shared_prod.state.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.consumer_closed
                        || tok_prod.as_ref().is_some_and(CancelToken::is_cancelled)
                    {
                        guard.permits += 1;
                        break;
                    }
                    shared_prod.metrics.record_enter();
                    guard.queue.push_back(item);
                    shared_prod.not_empty.notify_one();
                }
            })
            .expect("failed to spawn Stream::buffered producer thread");

        Self {
            shared,
            token,
            listener_id,
            checked_out: false,
            producer: Some(producer),
        }
    }
}

impl<T> StreamSource<T> for BufferedSource<T>
where
    T: Send + 'static,
{
    fn next_item(&mut self) -> Option<T> {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.checked_out {
            self.checked_out = false;
            guard.permits += 1;
            self.shared.metrics.record_exit();
            self.shared.permits_cv.notify_one();
        }
        loop {
            if self.token.as_ref().is_some_and(CancelToken::is_cancelled) {
                return None;
            }
            if let Some(item) = guard.queue.pop_front() {
                self.checked_out = true;
                return Some(item);
            }
            if guard.producer_done {
                return None;
            }
            guard = self
                .shared
                .not_empty
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl<T> Drop for BufferedSource<T> {
    fn drop(&mut self) {
        if let (Some(tok), Some(id)) = (&self.token, self.listener_id.take()) {
            tok.unregister(id);
        }
        {
            let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.consumer_closed = true;
            let mut dropped = guard.queue.len();
            guard.queue.clear();
            if self.checked_out {
                self.checked_out = false;
                dropped += 1;
            }
            self.shared.metrics.record_drop_remaining(dropped);
            self.shared.permits_cv.notify_all();
        }
        if let Some(handle) = self.producer.take() {
            let _ = handle.join();
        }
    }
}

/// Pull/push backpressured streaming pipeline abstraction.
pub struct Stream<T> {
    source: Box<dyn StreamSource<T>>,
    metrics: Option<Arc<BackpressureMetrics>>,
}

impl<T> Stream<T> {
    /// Creates a `Stream<T>` from any `Send` iterator.
    #[allow(clippy::should_implement_trait)]
    pub fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
        I::IntoIter: Send + 'static,
    {
        Self {
            source: Box::new(IterSource(iter.into_iter())),
            metrics: None,
        }
    }

    /// Creates a `Stream<T>` from a pull closure.
    pub fn from_fn<F>(f: F) -> Self
    where
        F: FnMut() -> Option<T> + Send + 'static,
    {
        Self {
            source: Box::new(FnSource(f)),
            metrics: None,
        }
    }

    /// Creates a backpressured `Stream<T>` pulling from a bounded [`mpsc::Receiver`].
    pub fn from_mpsc(rx: mpsc::Receiver<T>) -> Self
    where
        T: Send + 'static,
    {
        Self {
            source: Box::new(MpscSource { rx, token: None }),
            metrics: None,
        }
    }

    /// Creates a cancelable backpressured `Stream<T>` pulling from a bounded [`mpsc::Receiver`].
    pub fn from_mpsc_cancelable(rx: mpsc::Receiver<T>, token: CancelToken) -> Self
    where
        T: Send + 'static,
    {
        Self {
            source: Box::new(MpscSource {
                rx,
                token: Some(token),
            }),
            metrics: None,
        }
    }

    /// Creates a paired push [`mpsc::Sender<T>`] and pull [`Stream<T>`] bounded by `capacity`.
    pub fn push_channel(capacity: usize) -> (mpsc::Sender<T>, Self)
    where
        T: Send + 'static,
    {
        let (tx, rx) = mpsc::channel(capacity);
        (tx, Self::from_mpsc(rx))
    }

    /// Pulls the next item from the stream, applying backpressure upstream as needed.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<T> {
        self.source.next_item()
    }

    /// Returns the attached [`BackpressureMetrics`] if a [`Self::buffered`] stage is present.
    pub fn metrics(&self) -> Option<Arc<BackpressureMetrics>> {
        self.metrics.clone()
    }

    /// Transforms each item lazily with `f`.
    pub fn map<U, F>(self, f: F) -> Stream<U>
    where
        T: 'static,
        F: FnMut(T) -> U + Send + 'static,
    {
        Stream {
            source: Box::new(MapSource {
                upstream: self.source,
                f,
            }),
            metrics: self.metrics,
        }
    }

    /// Keeps only items matching `pred`.
    pub fn filter<F>(self, pred: F) -> Stream<T>
    where
        T: 'static,
        F: FnMut(&T) -> bool + Send + 'static,
    {
        Stream {
            source: Box::new(FilterSource {
                upstream: self.source,
                pred,
            }),
            metrics: self.metrics,
        }
    }

    /// Yields at most `n` items then stops.
    pub fn take(self, n: usize) -> Stream<T>
    where
        T: 'static,
    {
        Stream {
            source: Box::new(TakeSource {
                upstream: self.source,
                remaining: n,
            }),
            metrics: self.metrics,
        }
    }

    /// Terminates the stream cleanly once `token` is cancelled.
    pub fn with_cancel(self, token: CancelToken) -> Stream<T>
    where
        T: 'static,
    {
        Stream {
            source: Box::new(CancelSource {
                upstream: self.source,
                token,
            }),
            metrics: self.metrics,
        }
    }

    /// Inserts a concurrent bounded prefetch/backpressure stage allowing at most
    /// `max_in_flight` items in-flight simultaneously (buffer + active item).
    pub fn buffered(self, max_in_flight: usize) -> Stream<T>
    where
        T: Send + 'static,
    {
        self.buffered_with_metrics(max_in_flight, Arc::new(BackpressureMetrics::new()))
    }

    /// Like [`Self::buffered`], attaching a caller-supplied [`BackpressureMetrics`] handle.
    pub fn buffered_with_metrics(
        self,
        max_in_flight: usize,
        metrics: Arc<BackpressureMetrics>,
    ) -> Stream<T>
    where
        T: Send + 'static,
    {
        let src = BufferedSource::new(self.source, max_in_flight, None, Arc::clone(&metrics));
        Stream {
            source: Box::new(src),
            metrics: Some(metrics),
        }
    }

    /// Like [`Self::buffered_with_metrics`], additionally aborting immediately when `token` fires.
    pub fn buffered_cancelable(
        self,
        max_in_flight: usize,
        token: CancelToken,
        metrics: Arc<BackpressureMetrics>,
    ) -> Stream<T>
    where
        T: Send + 'static,
    {
        let src = BufferedSource::new(
            self.source,
            max_in_flight,
            Some(token),
            Arc::clone(&metrics),
        );
        Stream {
            source: Box::new(src),
            metrics: Some(metrics),
        }
    }

    /// Collects items up to `limit`, returning `Err(BoundExceeded)` immediately if a
    /// `(limit + 1)`-th item arrives — guaranteeing bounded memory consumption.
    pub fn collect_bounded(mut self, limit: usize) -> Result<Vec<T>, BoundExceeded<T>> {
        let mut out = Vec::with_capacity(limit.min(1024));
        while let Some(item) = self.next() {
            if out.len() >= limit {
                return Err(BoundExceeded {
                    limit,
                    collected: out,
                });
            }
            out.push(item);
        }
        Ok(out)
    }
}

impl<T> Iterator for Stream<T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        Stream::next(self)
    }
}
