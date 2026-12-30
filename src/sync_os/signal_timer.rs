//! Async-signal-safe POSIX signal handling ([`SignalKind`], [`SignalFlag`], [`SignalGuard`])
//! and high-resolution timers ([`MonotonicInstant`], [`MonotonicTimer`], [`WallClock`],
//! [`WallTimestamp`], [`TimerWheel`]).
//!
//! Signal handlers write exclusively to static lock-free atomics (100% POSIX async-signal-safe),
//! and [`SignalGuard`] uses reference-counted RAII restoration to restore the exact prior OS
//! handler when the last guard for a signal is dropped.

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::sync_os::sync::NoesisMutex;

// =============================================================================
// 1. POSIX Signals (`SignalKind`, `SignalGuard`, `SignalFlag`)
// =============================================================================

/// Supported process signals for async-signal-safe trapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignalKind {
    SigInt = 0,
    SigTerm = 1,
    SigUsr1 = 2,
    SigUsr2 = 3,
    SigHup = 4,
    SigAlrm = 5,
}

const SIGNAL_SLOT_COUNT: usize = 6;

impl SignalKind {
    const fn slot(self) -> usize {
        self as usize
    }

    /// Human-readable POSIX signal name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::SigInt => "SIGINT",
            Self::SigTerm => "SIGTERM",
            Self::SigUsr1 => "SIGUSR1",
            Self::SigUsr2 => "SIGUSR2",
            Self::SigHup => "SIGHUP",
            Self::SigAlrm => "SIGALRM",
        }
    }

    /// Platform-specific OS signal number, or `None` if unsupported on the current target OS.
    pub const fn os_signum(self) -> Option<i32> {
        #[cfg(target_os = "linux")]
        {
            Some(match self {
                Self::SigHup => 1,
                Self::SigInt => 2,
                Self::SigUsr1 => 10,
                Self::SigUsr2 => 12,
                Self::SigAlrm => 14,
                Self::SigTerm => 15,
            })
        }
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        {
            Some(match self {
                Self::SigHup => 1,
                Self::SigInt => 2,
                Self::SigAlrm => 14,
                Self::SigTerm => 15,
                Self::SigUsr1 => 30,
                Self::SigUsr2 => 31,
            })
        }
        #[cfg(windows)]
        {
            match self {
                Self::SigInt => Some(2),
                Self::SigTerm => Some(15),
                _ => None,
            }
        }
        #[cfg(not(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            windows
        )))]
        {
            None
        }
    }

    const fn from_os_signum(sig: i32) -> Option<Self> {
        if let Some(n) = Self::SigInt.os_signum() {
            if sig == n {
                return Some(Self::SigInt);
            }
        }
        if let Some(n) = Self::SigTerm.os_signum() {
            if sig == n {
                return Some(Self::SigTerm);
            }
        }
        if let Some(n) = Self::SigUsr1.os_signum() {
            if sig == n {
                return Some(Self::SigUsr1);
            }
        }
        if let Some(n) = Self::SigUsr2.os_signum() {
            if sig == n {
                return Some(Self::SigUsr2);
            }
        }
        if let Some(n) = Self::SigHup.os_signum() {
            if sig == n {
                return Some(Self::SigHup);
            }
        }
        if let Some(n) = Self::SigAlrm.os_signum() {
            if sig == n {
                return Some(Self::SigAlrm);
            }
        }
        None
    }
}

static SIGNAL_FLAGS: [AtomicBool; SIGNAL_SLOT_COUNT] = [
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];

static SIGNAL_COUNTS: [AtomicU64; SIGNAL_SLOT_COUNT] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

#[derive(Clone, Copy)]
struct HandlerRegistrySlot {
    refcount: usize,
    prev_handler: usize,
}

static SIGNAL_REGISTRY: NoesisMutex<[HandlerRegistrySlot; SIGNAL_SLOT_COUNT]> = NoesisMutex::new(
    [HandlerRegistrySlot {
        refcount: 0,
        prev_handler: 0,
    }; SIGNAL_SLOT_COUNT],
);

const SIG_ERR: usize = usize::MAX;

unsafe extern "C" {
    fn signal(sig: std::ffi::c_int, handler: usize) -> usize;
    fn raise(sig: std::ffi::c_int) -> std::ffi::c_int;
}

/// Async-signal-safe C signal handler: touches ONLY lock-free static atomics.
extern "C" fn async_signal_safe_handler(sig: std::ffi::c_int) {
    if let Some(kind) = SignalKind::from_os_signum(sig) {
        let idx = kind.slot();
        SIGNAL_FLAGS[idx].store(true, Ordering::SeqCst);
        SIGNAL_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
    }
}

/// Sends `kind` to the calling process via POSIX/C `raise(signum)`.
pub fn raise_signal(kind: SignalKind) -> io::Result<()> {
    let signum = kind.os_signum().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!("signal {} is not supported on this platform", kind.name()),
        )
    })?;
    let rc = unsafe { raise(signum) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Returns the current active RAII guard reference count for `kind` (0 means OS default/prior handler).
pub fn active_signal_guard_count(kind: SignalKind) -> usize {
    SIGNAL_REGISTRY.lock()[kind.slot()].refcount
}

/// RAII signal handler registration guard.
///
/// Installs an async-signal-safe handler on first registration for `kind`, and restores the
/// exact original OS handler automatically when the final guard for `kind` is dropped.
#[derive(Debug)]
pub struct SignalGuard {
    kind: SignalKind,
}

impl SignalGuard {
    /// Installs (or increments refcount for) the async-signal-safe handler for `kind`.
    pub fn install(kind: SignalKind) -> io::Result<Self> {
        let signum = kind.os_signum().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                format!("signal {} is not supported on this platform", kind.name()),
            )
        })?;
        let idx = kind.slot();
        let mut reg = SIGNAL_REGISTRY.lock();
        if reg[idx].refcount == 0 {
            SIGNAL_FLAGS[idx].store(false, Ordering::SeqCst);
            SIGNAL_COUNTS[idx].store(0, Ordering::SeqCst);
            let handler_addr = async_signal_safe_handler as *const () as usize;
            let prev = unsafe { signal(signum, handler_addr) };
            if prev == SIG_ERR {
                return Err(io::Error::last_os_error());
            }
            reg[idx].prev_handler = prev;
        }
        reg[idx].refcount += 1;
        Ok(Self { kind })
    }

    /// Returns the signal kind managed by this guard.
    pub fn kind(&self) -> SignalKind {
        self.kind
    }
}

impl Drop for SignalGuard {
    fn drop(&mut self) {
        let idx = self.kind.slot();
        let mut reg = SIGNAL_REGISTRY.lock();
        if reg[idx].refcount > 0 {
            reg[idx].refcount -= 1;
            if reg[idx].refcount == 0 {
                if let Some(signum) = self.kind.os_signum() {
                    let prev = reg[idx].prev_handler;
                    unsafe {
                        let _ = signal(signum, prev);
                    }
                }
                reg[idx].prev_handler = 0;
            }
        }
    }
}

/// Async-signal-safe flag paired with an RAII [`SignalGuard`].
///
/// Dropping [`SignalFlag`] automatically unregisters/restores the previous OS signal handler.
#[derive(Debug)]
pub struct SignalFlag {
    guard: SignalGuard,
}

impl SignalFlag {
    /// Installs an async-signal-safe handler for `kind` and returns a [`SignalFlag`] handle.
    pub fn register(kind: SignalKind) -> io::Result<Self> {
        Ok(Self {
            guard: SignalGuard::install(kind)?,
        })
    }

    /// Signal kind observed by this flag.
    pub fn kind(&self) -> SignalKind {
        self.guard.kind()
    }

    /// Returns `true` if the signal has been delivered since registration or last clear.
    #[inline]
    pub fn is_triggered(&self) -> bool {
        SIGNAL_FLAGS[self.guard.kind.slot()].load(Ordering::Acquire)
    }

    /// Atomically reads and clears the triggered flag.
    #[inline]
    pub fn take(&self) -> bool {
        SIGNAL_FLAGS[self.guard.kind.slot()].swap(false, Ordering::AcqRel)
    }

    /// Total number of times this signal has been delivered since registration or last reset.
    #[inline]
    pub fn count(&self) -> u64 {
        SIGNAL_COUNTS[self.guard.kind.slot()].load(Ordering::Acquire)
    }

    /// Clears both the triggered flag and delivery counter.
    pub fn reset(&self) {
        let idx = self.guard.kind.slot();
        SIGNAL_FLAGS[idx].store(false, Ordering::Release);
        SIGNAL_COUNTS[idx].store(0, Ordering::Release);
    }

    /// Accesses the underlying RAII [`SignalGuard`].
    pub fn guard(&self) -> &SignalGuard {
        &self.guard
    }
}

// =============================================================================
// 2. High-Resolution Monotonic & Wall Clocks
// =============================================================================

/// High-resolution nanosecond monotonic timestamp (never jumps backwards).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonotonicInstant {
    nanos: u64,
}

/// Alias matching standard `Instant` naming within `noesis::sync_os::signal_timer`.
pub type Instant = MonotonicInstant;

impl MonotonicInstant {
    /// Reads the host's high-resolution monotonic clock in nanoseconds.
    #[inline]
    pub fn now() -> Self {
        #[cfg(unix)]
        {
            Self {
                nanos: crate::io_pal::os::clock_monotonic_ns(),
            }
        }
        #[cfg(not(unix))]
        {
            use std::sync::OnceLock;
            static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
            let base = *EPOCH.get_or_init(std::time::Instant::now);
            let elapsed = base.elapsed().as_nanos().min(u64::MAX as u128 - 1_000_000) as u64;
            Self {
                nanos: 1_000_000 + elapsed,
            }
        }
    }

    /// Constructs a monotonic instant directly from a nanosecond value (useful for deterministic tests).
    pub const fn from_nanos(nanos: u64) -> Self {
        Self { nanos }
    }

    /// Raw monotonic timestamp in nanoseconds.
    pub const fn as_nanos(self) -> u64 {
        self.nanos
    }

    /// Saturating duration elapsed since `earlier`.
    pub const fn duration_since(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.nanos.saturating_sub(earlier.nanos))
    }

    /// Duration elapsed from `self` until `MonotonicInstant::now()`.
    pub fn elapsed(self) -> Duration {
        Self::now().duration_since(self)
    }

    /// Adds `duration` to this instant, returning `None` on `u64` nanosecond overflow.
    pub fn checked_add(self, duration: Duration) -> Option<Self> {
        let add_ns = u64::try_from(duration.as_nanos()).ok()?;
        self.nanos.checked_add(add_ns).map(|nanos| Self { nanos })
    }
}

/// High-resolution stopwatch / interval timer backed by [`MonotonicInstant`].
#[derive(Debug, Clone, Copy)]
pub struct MonotonicTimer {
    start: MonotonicInstant,
}

impl MonotonicTimer {
    /// Starts a new monotonic timer at the current instant.
    pub fn start() -> Self {
        Self {
            start: MonotonicInstant::now(),
        }
    }

    /// Starts a timer anchored at an explicit `start` instant.
    pub const fn from_instant(start: MonotonicInstant) -> Self {
        Self { start }
    }

    /// Start timestamp of this timer.
    pub const fn started_at(&self) -> MonotonicInstant {
        self.start
    }

    /// Elapsed duration since `start` or the last `reset`/`lap`.
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    /// Elapsed nanoseconds.
    pub fn elapsed_nanos(&self) -> u64 {
        MonotonicInstant::now()
            .as_nanos()
            .saturating_sub(self.start.as_nanos())
    }

    /// Elapsed microseconds.
    pub fn elapsed_micros(&self) -> u64 {
        self.elapsed_nanos() / 1_000
    }

    /// Elapsed milliseconds.
    pub fn elapsed_millis(&self) -> u64 {
        self.elapsed_nanos() / 1_000_000
    }

    /// Returns elapsed duration since last mark and advances the mark to now.
    pub fn lap(&mut self) -> Duration {
        let now = MonotonicInstant::now();
        let d = now.duration_since(self.start);
        self.start = now;
        d
    }

    /// Resets the start instant to now.
    pub fn reset(&mut self) {
        self.start = MonotonicInstant::now();
    }
}

/// UTC wall-clock timestamp relative to the Unix epoch (`1970-01-01T00:00:00Z`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WallTimestamp {
    secs: i64,
    nanos: u32,
}

impl WallTimestamp {
    /// Constructs a [`WallTimestamp`] from whole seconds and sub-second nanoseconds (`< 1e9`).
    pub const fn from_unix_secs_nanos(secs: i64, nanos: u32) -> Self {
        Self {
            secs,
            nanos: nanos % 1_000_000_000,
        }
    }

    /// Whole seconds since `1970-01-01T00:00:00Z` (may be negative for pre-1970 dates).
    pub const fn as_secs(self) -> i64 {
        self.secs
    }

    /// Sub-second nanoseconds (`0..1_000_000_000`).
    pub const fn subsec_nanos(self) -> u32 {
        self.nanos
    }

    /// Total milliseconds since Unix epoch.
    pub const fn as_millis(self) -> i128 {
        (self.secs as i128) * 1_000 + (self.nanos as i128) / 1_000_000
    }

    /// Total nanoseconds since Unix epoch.
    pub const fn as_nanos(self) -> i128 {
        (self.secs as i128) * 1_000_000_000 + (self.nanos as i128)
    }

    /// Formats this timestamp as UTC RFC 3339 (`YYYY-MM-DDTHH:MM:SS.nnnnnnnnnZ`).
    pub fn format_rfc3339(self) -> String {
        let days = self.secs.div_euclid(86_400);
        let sod = self.secs.rem_euclid(86_400);
        let hour = sod / 3_600;
        let minute = (sod % 3_600) / 60;
        let second = sod % 60;

        // Howard Hinnant's exact civil_from_days algorithm (proleptic Gregorian calendar).
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64; // [0, 146096]
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
        let y = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
        let mp = (5 * doy + 2) / 153; // [0, 11]
        let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
        let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
        let year = if month <= 2 { y + 1 } else { y };

        format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{:09}Z",
            self.nanos
        )
    }
}

/// Host wall-clock accessor returning UTC [`WallTimestamp`] values.
pub struct WallClock;

impl WallClock {
    /// Captures the current system wall-clock timestamp.
    pub fn now() -> WallTimestamp {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => WallTimestamp {
                secs: d.as_secs() as i64,
                nanos: d.subsec_nanos(),
            },
            Err(e) => {
                let d = e.duration();
                let secs = d.as_secs() as i64;
                let sub = d.subsec_nanos();
                if sub == 0 {
                    WallTimestamp {
                        secs: -secs,
                        nanos: 0,
                    }
                } else {
                    WallTimestamp {
                        secs: -secs - 1,
                        nanos: 1_000_000_000 - sub,
                    }
                }
            }
        }
    }
}

// =============================================================================
// 3. Hashed Timer Wheel (`TimerWheel<T>`)
// =============================================================================

/// Unique identifier for a timer scheduled in a [`TimerWheel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimerId(pub u64);

/// Fired timer notification emitted by [`TimerWheel::advance_to`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiredTimer<T> {
    pub id: TimerId,
    pub deadline_ns: u64,
    pub payload: T,
}

#[derive(Debug)]
struct WheelEntry<T> {
    id: TimerId,
    deadline_ns: u64,
    rounds: u64,
    payload: T,
}

/// Hashed timer wheel providing O(1) amortized scheduling and deterministic deadline firing.
///
/// Entries fired within a single [`advance_to`](Self::advance_to) call are always sorted by
/// `(deadline_ns, id)` for strict determinism even across sub-tick resolutions.
#[derive(Debug)]
pub struct TimerWheel<T = u64> {
    base_ns: u64,
    current_ns: u64,
    tick_ns: u64,
    current_tick: u64,
    slots: Vec<Vec<WheelEntry<T>>>,
    slot_mask: usize,
    next_id: u64,
    len: usize,
}

impl<T> TimerWheel<T> {
    /// Creates a timer wheel anchored at `start_ns` with `tick_ns` per slot and `num_slots`
    /// buckets (rounded up to a power of two, minimum 4).
    pub fn new(start_ns: u64, tick_ns: u64, num_slots: usize) -> Self {
        let tick_ns = tick_ns.max(1);
        let slots_pow2 = num_slots.max(4).next_power_of_two();
        let mut slots = Vec::with_capacity(slots_pow2);
        for _ in 0..slots_pow2 {
            slots.push(Vec::new());
        }
        Self {
            base_ns: start_ns,
            current_ns: start_ns,
            tick_ns,
            current_tick: 0,
            slots,
            slot_mask: slots_pow2 - 1,
            next_id: 1,
            len: 0,
        }
    }

    /// Creates a 1 ms tick-resolution timer wheel with 256 slots anchored at `start_ns`.
    pub fn with_ms_resolution(start_ns: u64) -> Self {
        Self::new(start_ns, 1_000_000, 256)
    }

    /// Current monotonic clock position of the wheel in nanoseconds.
    pub fn current_ns(&self) -> u64 {
        self.current_ns
    }

    /// Tick granularity in nanoseconds.
    pub fn tick_ns(&self) -> u64 {
        self.tick_ns
    }

    /// Number of active pending timers.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero timers are currently scheduled.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn compute_slot_and_rounds(&self, deadline_ns: u64) -> (usize, u64) {
        let num_slots = self.slots.len() as u64;
        if deadline_ns <= self.current_ns {
            return ((self.current_tick as usize) & self.slot_mask, 0);
        }
        let due_tick = deadline_ns.saturating_sub(self.base_ns) / self.tick_ns;
        let delta_ticks = due_tick.saturating_sub(self.current_tick);
        let slot = (due_tick as usize) & self.slot_mask;
        let rounds = if delta_ticks == 0 {
            0
        } else {
            (delta_ticks - 1) / num_slots
        };
        (slot, rounds)
    }

    /// Schedules `payload` to fire when the wheel reaches or passes `deadline_ns`.
    pub fn schedule_at(&mut self, deadline_ns: u64, payload: T) -> TimerId {
        let id = TimerId(self.next_id);
        self.next_id += 1;
        let (slot, rounds) = self.compute_slot_and_rounds(deadline_ns);
        self.slots[slot].push(WheelEntry {
            id,
            deadline_ns,
            rounds,
            payload,
        });
        self.len += 1;
        id
    }

    /// Schedules `payload` to fire after `delay` relative to [`current_ns`](Self::current_ns).
    pub fn schedule_after(&mut self, delay: Duration, payload: T) -> TimerId {
        let add_ns = delay.as_nanos().min(u64::MAX as u128) as u64;
        let deadline = self.current_ns.saturating_add(add_ns);
        self.schedule_at(deadline, payload)
    }

    /// Cancels a pending timer by [`TimerId`], returning `true` if found and removed.
    pub fn cancel(&mut self, id: TimerId) -> bool {
        for bucket in &mut self.slots {
            if let Some(pos) = bucket.iter().position(|e| e.id == id) {
                bucket.swap_remove(pos);
                self.len -= 1;
                return true;
            }
        }
        false
    }

    /// Returns the earliest pending deadline across all wheel slots, if any.
    pub fn next_deadline_ns(&self) -> Option<u64> {
        self.slots
            .iter()
            .flat_map(|b| b.iter())
            .map(|e| e.deadline_ns)
            .min()
    }

    /// Advances the wheel monotonically to `now_ns` and returns all expired timers ordered by
    /// `(deadline_ns, id)`.
    pub fn advance_to(&mut self, now_ns: u64) -> Vec<FiredTimer<T>> {
        if now_ns < self.current_ns {
            return Vec::new();
        }
        self.current_ns = now_ns;
        let target_tick = now_ns.saturating_sub(self.base_ns) / self.tick_ns;
        let prev_tick = self.current_tick;
        let steps = target_tick.saturating_sub(prev_tick);
        let num_slots = self.slots.len() as u64;
        let mut fired = Vec::new();

        if steps == 0 {
            let idx = (prev_tick as usize) & self.slot_mask;
            self.drain_bucket_due(idx, now_ns, false, &mut fired);
        } else if steps < num_slots {
            // Drain any sub-tick entries still sitting in `prev_tick`'s bucket without decrementing rounds.
            let prev_idx = (prev_tick as usize) & self.slot_mask;
            self.drain_bucket_due(prev_idx, now_ns, false, &mut fired);
            for t in (prev_tick + 1)..=target_tick {
                let idx = (t as usize) & self.slot_mask;
                self.drain_bucket_due(idx, now_ns, true, &mut fired);
            }
        } else {
            // Giant jump (>= 1 full wheel revolution): scan every bucket once and recompute rounds.
            for idx in 0..self.slots.len() {
                let bucket = &mut self.slots[idx];
                let mut i = 0;
                while i < bucket.len() {
                    if bucket[i].deadline_ns <= now_ns {
                        let entry = bucket.swap_remove(i);
                        self.len -= 1;
                        fired.push(FiredTimer {
                            id: entry.id,
                            deadline_ns: entry.deadline_ns,
                            payload: entry.payload,
                        });
                    } else {
                        let due_tick =
                            bucket[i].deadline_ns.saturating_sub(self.base_ns) / self.tick_ns;
                        let rem = due_tick.saturating_sub(target_tick);
                        bucket[i].rounds = if rem == 0 { 0 } else { (rem - 1) / num_slots };
                        i += 1;
                    }
                }
            }
        }

        self.current_tick = target_tick;
        fired.sort_by_key(|f| (f.deadline_ns, f.id));
        fired
    }

    /// Advances the wheel by `delta` and returns all expired timers in deadline order.
    pub fn advance_by(&mut self, delta: Duration) -> Vec<FiredTimer<T>> {
        let add_ns = delta.as_nanos().min(u64::MAX as u128) as u64;
        let next = self.current_ns.saturating_add(add_ns);
        self.advance_to(next)
    }

    fn drain_bucket_due(
        &mut self,
        idx: usize,
        now_ns: u64,
        decrement_rounds: bool,
        fired: &mut Vec<FiredTimer<T>>,
    ) {
        let bucket = &mut self.slots[idx];
        let mut i = 0;
        while i < bucket.len() {
            if bucket[i].rounds > 0 {
                if decrement_rounds {
                    bucket[i].rounds -= 1;
                }
                i += 1;
            } else if bucket[i].deadline_ns <= now_ns {
                let entry = bucket.swap_remove(i);
                self.len -= 1;
                fired.push(FiredTimer {
                    id: entry.id,
                    deadline_ns: entry.deadline_ns,
                    payload: entry.payload,
                });
            } else {
                i += 1;
            }
        }
    }
}
