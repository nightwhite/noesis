//! `noesis::std::time` & `noesis::std::log` — Monotonic/UTC Timekeeping and
//! Zero-Allocation Structured Logging.
//!
//! - [`MonotonicInstant`]: High-resolution monotonic clock backed by
//!   [`crate::io_pal::clock_monotonic_ns`].
//! - [`UtcTimestamp`] & [`CivilDateTime`]: Pure-Rust Howard Hinnant `civil_from_days` /
//!   `days_from_civil` calendar conversion and RFC 3339 / ISO-8601 formatting with accurate
//!   Gregorian leap years and zero external dependencies.
//! - [`StructuredLogger`]: Atomic level-filtered (`Trace`/`Debug`/`Info`/`Warn`/`Error`/`Off`)
//!   structured JSON/text logger that formats entries on the stack and writes into a
//!   pre-allocated bounded ring buffer with zero heap allocations on the logging hot path.

use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::io_pal::clock_monotonic_ns;

// =============================================================================
// 1. MonotonicInstant
// =============================================================================

/// Monotonic high-resolution timestamp backed by [`crate::io_pal::clock_monotonic_ns`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonotonicInstant {
    nanos: u64,
}

impl MonotonicInstant {
    /// Captures the current monotonic clock reading in nanoseconds.
    #[inline]
    pub fn now() -> Self {
        Self {
            nanos: clock_monotonic_ns(),
        }
    }

    /// Constructs a `MonotonicInstant` from a raw nanosecond counter value.
    #[inline]
    pub const fn from_nanos(nanos: u64) -> Self {
        Self { nanos }
    }

    /// Returns the raw monotonic timestamp in nanoseconds.
    #[inline]
    pub const fn as_nanos(self) -> u64 {
        self.nanos
    }

    /// Returns the duration elapsed since `self` was captured.
    #[inline]
    pub fn elapsed(self) -> Duration {
        Duration::from_nanos(self.elapsed_ns())
    }

    /// Returns the nanoseconds elapsed since `self` was captured (saturating at `0`).
    #[inline]
    pub fn elapsed_ns(self) -> u64 {
        clock_monotonic_ns().saturating_sub(self.nanos)
    }

    /// Returns `self - earlier`, or `None` if `earlier > self`.
    #[inline]
    pub fn checked_duration_since(self, earlier: Self) -> Option<Duration> {
        self.nanos
            .checked_sub(earlier.nanos)
            .map(Duration::from_nanos)
    }

    /// Returns `self - earlier`, saturating at [`Duration::ZERO`].
    #[inline]
    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.nanos.saturating_sub(earlier.nanos))
    }

    /// Returns a new instant offset forward by `ns` nanoseconds (saturating).
    #[inline]
    pub const fn add_ns(self, ns: u64) -> Self {
        Self {
            nanos: self.nanos.saturating_add(ns),
        }
    }

    /// Returns a new instant offset forward by `ms` milliseconds (saturating).
    #[inline]
    pub const fn add_ms(self, ms: u64) -> Self {
        self.add_ns(ms.saturating_mul(1_000_000))
    }
}

// =============================================================================
// 2. UtcTimestamp & Pure-Rust Howard Hinnant Civil Calendar Algorithm
// =============================================================================

const SECS_PER_DAY: i64 = 86_400;
const NANOS_PER_SEC: u32 = 1_000_000_000;

/// Returns `true` if `year` is a proleptic Gregorian leap year.
#[inline]
pub const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Returns the number of days in `(year, month)` (`month` in `1..=12`), or `0` if invalid.
#[inline]
pub const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Pure-Rust Howard Hinnant `civil_from_days` algorithm.
///
/// Converts signed days since Unix epoch (`1970-01-01` = `0`) into proleptic Gregorian
/// `(year, month, day)` with `month` in `1..=12` and `day` in `1..=31`.
#[inline]
pub const fn civil_from_days(days_since_epoch: i64) -> (i32, u8, u8) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };
    (year as i32, m as u8, d as u8)
}

/// Pure-Rust Howard Hinnant `days_from_civil` algorithm (exact inverse of [`civil_from_days`]).
///
/// Converts proleptic Gregorian `(year, month, day)` into signed days since `1970-01-01`.
#[inline]
pub const fn days_from_civil(year: i32, month: u8, day: u8) -> i64 {
    let y = (year as i64) - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64; // [0, 399]
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + (doe as i64) - 719_468
}

/// Decomposed UTC civil date and time components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CivilDateTime {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub nanos: u32,
}

/// UTC wall-clock timestamp with nanosecond precision and zero-dependency ISO-8601 formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UtcTimestamp {
    secs: i64,
    nanos: u32,
}

impl UtcTimestamp {
    /// Captures the current system UTC wall-clock time.
    pub fn now() -> Self {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => Self {
                secs: d.as_secs() as i64,
                nanos: d.subsec_nanos(),
            },
            Err(err) => {
                let d = err.duration();
                let s = d.as_secs() as i64;
                let n = d.subsec_nanos();
                if n == 0 {
                    Self { secs: -s, nanos: 0 }
                } else {
                    Self {
                        secs: -s - 1,
                        nanos: NANOS_PER_SEC - n,
                    }
                }
            }
        }
    }

    /// Creates a `UtcTimestamp` from whole seconds since Unix epoch (`1970-01-01T00:00:00Z`).
    #[inline]
    pub const fn from_unix_secs(secs: i64) -> Self {
        Self { secs, nanos: 0 }
    }

    /// Creates a normalized `UtcTimestamp` from Unix seconds and subsecond nanoseconds.
    #[inline]
    pub const fn from_unix_nanos(secs: i64, nanos: u32) -> Self {
        let extra_secs = (nanos / NANOS_PER_SEC) as i64;
        let rem_nanos = nanos % NANOS_PER_SEC;
        Self {
            secs: secs.saturating_add(extra_secs),
            nanos: rem_nanos,
        }
    }

    /// Creates a `UtcTimestamp` from validated UTC civil calendar components.
    pub const fn from_ymd_hms(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: u8,
        nanos: u32,
    ) -> Option<Self> {
        if month < 1 || month > 12 {
            return None;
        }
        let max_day = days_in_month(year, month);
        if day < 1 || day > max_day {
            return None;
        }
        if hour > 23 || minute > 59 || second > 59 || nanos >= NANOS_PER_SEC {
            return None;
        }
        let days = days_from_civil(year, month, day);
        let secs =
            days * SECS_PER_DAY + (hour as i64) * 3600 + (minute as i64) * 60 + (second as i64);
        Some(Self { secs, nanos })
    }

    /// Whole seconds since `1970-01-01T00:00:00Z`.
    #[inline]
    pub const fn unix_secs(self) -> i64 {
        self.secs
    }

    /// Subsecond nanoseconds (`0..1_000_000_000`).
    #[inline]
    pub const fn subsec_nanos(self) -> u32 {
        self.nanos
    }

    /// Subsecond milliseconds (`0..1_000`).
    #[inline]
    pub const fn subsec_millis(self) -> u32 {
        self.nanos / 1_000_000
    }

    /// Decomposes this timestamp into UTC civil date and time components via Hinnant's algorithm.
    #[inline]
    pub const fn to_civil(self) -> CivilDateTime {
        let days = self.secs.div_euclid(SECS_PER_DAY);
        let sod = self.secs.rem_euclid(SECS_PER_DAY) as u32;
        let (year, month, day) = civil_from_days(days);
        let hour = (sod / 3600) as u8;
        let minute = ((sod % 3600) / 60) as u8;
        let second = (sod % 60) as u8;
        CivilDateTime {
            year,
            month,
            day,
            hour,
            minute,
            second,
            nanos: self.nanos,
        }
    }

    /// Formats this timestamp as ISO-8601 / RFC 3339 into a stack buffer with zero heap allocations.
    ///
    /// - When `nanos == 0`: `YYYY-MM-DDTHH:MM:SSZ`
    /// - When `nanos` is exact milliseconds: `YYYY-MM-DDTHH:MM:SS.mmmZ`
    /// - Otherwise: `YYYY-MM-DDTHH:MM:SS.nnnnnnnnnZ`
    pub fn format_iso8601_stack(self, buf: &mut [u8; 36]) -> &str {
        let c = self.to_civil();
        let mut len = 0usize;

        if c.year < 0 {
            buf[len] = b'-';
            len += 1;
            let abs_y = c.year.unsigned_abs();
            len += write_u32_padded(&mut buf[len..], abs_y, 4);
        } else {
            len += write_u32_padded(&mut buf[len..], c.year as u32, 4);
        }
        buf[len] = b'-';
        len += 1;
        len += write_2digits(&mut buf[len..], c.month);
        buf[len] = b'-';
        len += 1;
        len += write_2digits(&mut buf[len..], c.day);
        buf[len] = b'T';
        len += 1;
        len += write_2digits(&mut buf[len..], c.hour);
        buf[len] = b':';
        len += 1;
        len += write_2digits(&mut buf[len..], c.minute);
        buf[len] = b':';
        len += 1;
        len += write_2digits(&mut buf[len..], c.second);

        if c.nanos > 0 {
            buf[len] = b'.';
            len += 1;
            if c.nanos % 1_000_000 == 0 {
                len += write_u32_padded(&mut buf[len..], c.nanos / 1_000_000, 3);
            } else {
                len += write_u32_padded(&mut buf[len..], c.nanos, 9);
            }
        }
        buf[len] = b'Z';
        len += 1;

        // SAFETY: Every written byte is strictly ASCII (`0-9`, `-`, `:`, `.`, `T`, `Z`).
        std::str::from_utf8(&buf[..len]).expect("ASCII ISO-8601 timestamp")
    }

    /// Formats this timestamp as an ISO-8601 / RFC 3339 UTC string.
    pub fn to_iso8601(self) -> String {
        let mut stack = [0u8; 36];
        self.format_iso8601_stack(&mut stack).to_string()
    }
}

impl fmt::Display for UtcTimestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut stack = [0u8; 36];
        f.write_str(self.format_iso8601_stack(&mut stack))
    }
}

#[inline]
fn write_2digits(dst: &mut [u8], v: u8) -> usize {
    dst[0] = b'0' + (v / 10);
    dst[1] = b'0' + (v % 10);
    2
}

#[inline]
fn write_u32_padded(dst: &mut [u8], mut v: u32, min_digits: usize) -> usize {
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
    if v == 0 {
        tmp[0] = b'0';
        n = 1;
    } else {
        while v > 0 {
            tmp[n] = b'0' + (v % 10) as u8;
            v /= 10;
            n += 1;
        }
    }
    let width = n.max(min_digits);
    let pad = width - n;
    for b in dst.iter_mut().take(pad) {
        *b = b'0';
    }
    for i in 0..n {
        dst[pad + i] = tmp[n - 1 - i];
    }
    width
}

// =============================================================================
// 3. StructuredLogger (Zero-Allocation Stack Formatting + Pre-Allocated Ring Sink)
// =============================================================================

/// Severity level for [`StructuredLogger`] filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LogLevel {
    Trace = 0,
    Debug = 1,
    Info = 2,
    Warn = 3,
    Error = 4,
    Off = 5,
}

impl LogLevel {
    /// Returns the canonical uppercase ASCII level name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Trace => "TRACE",
            Self::Debug => "DEBUG",
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
            Self::Off => "OFF",
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Trace,
            1 => Self::Debug,
            2 => Self::Info,
            3 => Self::Warn,
            4 => Self::Error,
            _ => Self::Off,
        }
    }
}

impl fmt::Display for LogLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output wire format for [`StructuredLogger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    /// Compact single-line RFC 8259 JSON object (`{"ts":...,"level":...,"msg":...}`).
    Json,
    /// Structured human/machine-readable key=value text line.
    Text,
}

/// Zero-allocation borrowed structured log field value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LogValue<'a> {
    Str(&'a str),
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Null,
}

impl<'a> From<&'a str> for LogValue<'a> {
    fn from(v: &'a str) -> Self {
        Self::Str(v)
    }
}

impl From<i64> for LogValue<'_> {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<i32> for LogValue<'_> {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<u64> for LogValue<'_> {
    fn from(v: u64) -> Self {
        Self::UInt(v)
    }
}

impl From<usize> for LogValue<'_> {
    fn from(v: usize) -> Self {
        Self::UInt(v as u64)
    }
}

impl From<f64> for LogValue<'_> {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<bool> for LogValue<'_> {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

/// Borrowed key-value pair attached to a structured log event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogField<'a> {
    pub key: &'a str,
    pub value: LogValue<'a>,
}

impl<'a> LogField<'a> {
    #[inline]
    pub const fn new(key: &'a str, value: LogValue<'a>) -> Self {
        Self { key, value }
    }

    #[inline]
    pub const fn str(key: &'a str, value: &'a str) -> Self {
        Self::new(key, LogValue::Str(value))
    }

    #[inline]
    pub const fn int(key: &'a str, value: i64) -> Self {
        Self::new(key, LogValue::Int(value))
    }

    #[inline]
    pub const fn uint(key: &'a str, value: u64) -> Self {
        Self::new(key, LogValue::UInt(value))
    }

    #[inline]
    pub const fn float(key: &'a str, value: f64) -> Self {
        Self::new(key, LogValue::Float(value))
    }

    #[inline]
    pub const fn bool(key: &'a str, value: bool) -> Self {
        Self::new(key, LogValue::Bool(value))
    }
}

/// Maximum byte length of a single formatted log line inside the fixed ring buffer.
pub const MAX_LOG_LINE_BYTES: usize = 1024;

/// Fixed-capacity stack line formatter (zero heap allocations).
struct StackLineWriter {
    buf: [u8; MAX_LOG_LINE_BYTES],
    len: usize,
    limit: usize,
    truncated: bool,
}

impl StackLineWriter {
    fn new(limit: usize) -> Self {
        Self {
            buf: [0u8; MAX_LOG_LINE_BYTES],
            len: 0,
            limit: limit.min(MAX_LOG_LINE_BYTES),
            truncated: false,
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.len)
    }

    #[inline]
    fn push_byte(&mut self, b: u8) -> bool {
        if self.len < self.limit {
            self.buf[self.len] = b;
            self.len += 1;
            true
        } else {
            self.truncated = true;
            false
        }
    }

    #[inline]
    fn push_bytes(&mut self, src: &[u8]) -> bool {
        if src.len() <= self.remaining() {
            self.buf[self.len..self.len + src.len()].copy_from_slice(src);
            self.len += src.len();
            true
        } else {
            self.truncated = true;
            false
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> bool {
        self.push_bytes(s.as_bytes())
    }

    fn push_u64(&mut self, mut v: u64) -> bool {
        let mut tmp = [0u8; 20];
        let mut n = 0usize;
        if v == 0 {
            return self.push_byte(b'0');
        }
        while v > 0 {
            tmp[n] = b'0' + (v % 10) as u8;
            v /= 10;
            n += 1;
        }
        if n > self.remaining() {
            self.truncated = true;
            return false;
        }
        for i in 0..n {
            self.buf[self.len + i] = tmp[n - 1 - i];
        }
        self.len += n;
        true
    }

    fn push_i64(&mut self, v: i64) -> bool {
        if v < 0 {
            let abs = v.unsigned_abs();
            if self.remaining() < 2 {
                self.truncated = true;
                return false;
            }
            self.push_byte(b'-') && self.push_u64(abs)
        } else {
            self.push_u64(v as u64)
        }
    }

    fn push_f64(&mut self, v: f64) -> bool {
        use std::fmt::Write as _;
        if !v.is_finite() {
            return self.push_str("null");
        }
        // Format into a small stack buffer via core::fmt::Write without heap allocation.
        struct FmtBuf {
            data: [u8; 48],
            len: usize,
        }
        impl fmt::Write for FmtBuf {
            fn write_str(&mut self, s: &str) -> fmt::Result {
                let bytes = s.as_bytes();
                if self.len + bytes.len() > self.data.len() {
                    return Err(fmt::Error);
                }
                self.data[self.len..self.len + bytes.len()].copy_from_slice(bytes);
                self.len += bytes.len();
                Ok(())
            }
        }
        let mut fb = FmtBuf {
            data: [0u8; 48],
            len: 0,
        };
        if write!(&mut fb, "{v}").is_err() {
            return self.push_str("null");
        }
        self.push_bytes(&fb.data[..fb.len])
    }

    /// Writes a quoted, RFC 8259-escaped JSON string atomically (rolls back on overflow).
    fn push_json_str(&mut self, s: &str) -> bool {
        let mark = self.len;
        if !self.push_byte(b'"') {
            return false;
        }
        for ch in s.chars() {
            let ok = match ch {
                '"' => self.push_bytes(b"\\\""),
                '\\' => self.push_bytes(b"\\\\"),
                '\x08' => self.push_bytes(b"\\b"),
                '\x0c' => self.push_bytes(b"\\f"),
                '\n' => self.push_bytes(b"\\n"),
                '\r' => self.push_bytes(b"\\r"),
                '\t' => self.push_bytes(b"\\t"),
                c if (c as u32) < 0x20 => {
                    const HEX: &[u8; 16] = b"0123456789abcdef";
                    let code = c as usize;
                    let esc = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX[(code >> 4) & 0xF],
                        HEX[code & 0xF],
                    ];
                    self.push_bytes(&esc)
                }
                c => {
                    let mut utf8 = [0u8; 4];
                    self.push_bytes(c.encode_utf8(&mut utf8).as_bytes())
                }
            };
            if !ok {
                self.len = mark;
                self.truncated = true;
                return false;
            }
        }
        if !self.push_byte(b'"') {
            self.len = mark;
            self.truncated = true;
            return false;
        }
        true
    }

    fn push_json_value(&mut self, val: LogValue<'_>) -> bool {
        match val {
            LogValue::Str(s) => self.push_json_str(s),
            LogValue::Int(v) => self.push_i64(v),
            LogValue::UInt(v) => self.push_u64(v),
            LogValue::Float(v) => self.push_f64(v),
            LogValue::Bool(true) => self.push_str("true"),
            LogValue::Bool(false) => self.push_str("false"),
            LogValue::Null => self.push_str("null"),
        }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Formats a structured log entry onto the stack in RFC 8259 JSON or text format
/// with zero heap allocations.
fn format_log_entry(
    format: LogFormat,
    ts: UtcTimestamp,
    level: LogLevel,
    target: &str,
    msg: &str,
    fields: &[LogField<'_>],
) -> StackLineWriter {
    let mut ts_stack = [0u8; 36];
    let ts_str = ts.format_iso8601_stack(&mut ts_stack);

    match format {
        LogFormat::Json => {
            // Reserve 1 byte for closing `}` so even truncated entries remain valid RFC 8259 JSON.
            let mut w = StackLineWriter::new(MAX_LOG_LINE_BYTES - 1);
            let _ = w.push_str("{\"ts\":");
            let _ = w.push_json_str(ts_str);
            let _ = w.push_str(",\"level\":");
            let _ = w.push_json_str(level.as_str());
            if !target.is_empty() {
                let mark = w.len;
                if !(w.push_str(",\"target\":") && w.push_json_str(target)) {
                    w.len = mark;
                }
            }
            let msg_mark = w.len;
            if !(w.push_str(",\"msg\":") && w.push_json_str(msg)) {
                w.len = msg_mark;
                let _ = w.push_str(",\"msg\":\"<truncated>\"");
            }
            for f in fields {
                let mark = w.len;
                let ok = w.push_byte(b',')
                    && w.push_json_str(f.key)
                    && w.push_byte(b':')
                    && w.push_json_value(f.value);
                if !ok {
                    w.len = mark;
                    break;
                }
            }
            w.limit = MAX_LOG_LINE_BYTES;
            let _ = w.push_byte(b'}');
            w
        }
        LogFormat::Text => {
            let mut w = StackLineWriter::new(MAX_LOG_LINE_BYTES);
            let _ = w.push_str(ts_str);
            let _ = w.push_byte(b' ');
            let _ = w.push_str(level.as_str());
            if !target.is_empty() {
                let _ = w.push_str(" [");
                let _ = w.push_str(target);
                let _ = w.push_byte(b']');
            }
            let _ = w.push_byte(b' ');
            let _ = w.push_str(msg);
            for f in fields {
                let mark = w.len;
                let ok = w.push_byte(b' ')
                    && w.push_str(f.key)
                    && w.push_byte(b'=')
                    && match f.value {
                        LogValue::Str(s) => w.push_json_str(s),
                        other => w.push_json_value(other),
                    };
                if !ok {
                    w.len = mark;
                    break;
                }
            }
            w
        }
    }
}

#[derive(Clone)]
struct RingSlot {
    data: [u8; MAX_LOG_LINE_BYTES],
    len: usize,
    seq: u64,
    level: LogLevel,
}

impl RingSlot {
    fn empty() -> Self {
        Self {
            data: [0u8; MAX_LOG_LINE_BYTES],
            len: 0,
            seq: 0,
            level: LogLevel::Info,
        }
    }
}

struct BoundedRingSink {
    slots: Box<[RingSlot]>,
    head: usize,
    count: usize,
    next_seq: u64,
}

impl BoundedRingSink {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let slots = vec![RingSlot::empty(); cap].into_boxed_slice();
        Self {
            slots,
            head: 0,
            count: 0,
            next_seq: 1,
        }
    }

    /// Writes `bytes` into the next pre-allocated slot with zero heap allocations.
    /// Returns `true` if an older entry was overwritten.
    fn push(&mut self, level: LogLevel, bytes: &[u8]) -> bool {
        let cap = self.slots.len();
        let overwritten = self.count == cap;
        let idx = (self.head + self.count) % cap;
        let slot = &mut self.slots[idx];
        let copy_len = bytes.len().min(MAX_LOG_LINE_BYTES);
        slot.data[..copy_len].copy_from_slice(&bytes[..copy_len]);
        slot.len = copy_len;
        slot.seq = self.next_seq;
        slot.level = level;
        self.next_seq += 1;

        if overwritten {
            self.head = (self.head + 1) % cap;
        } else {
            self.count += 1;
        }
        overwritten
    }

    fn snapshot_lines(&self) -> Vec<String> {
        let cap = self.slots.len();
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            let slot = &self.slots[(self.head + i) % cap];
            let s = std::str::from_utf8(&slot.data[..slot.len]).unwrap_or("");
            out.push(s.to_string());
        }
        out
    }

    fn drain_lines(&mut self) -> Vec<String> {
        let out = self.snapshot_lines();
        self.head = 0;
        self.count = 0;
        out
    }
}

/// Telemetry counters for [`StructuredLogger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogStats {
    pub logged: u64,
    pub filtered: u64,
    pub overwritten: u64,
    pub buffered: usize,
    pub capacity: usize,
}

/// Thread-safe, atomic-level-filtered structured JSON/text logger with a pre-allocated
/// bounded ring-buffered sink (zero heap allocations during logging).
pub struct StructuredLogger {
    min_level: AtomicU8,
    format: LogFormat,
    sink: Mutex<BoundedRingSink>,
    capacity: usize,
    logged_count: AtomicU64,
    filtered_count: AtomicU64,
    overwritten_count: AtomicU64,
}

impl StructuredLogger {
    /// Creates a new logger with initial `min_level`, `format`, and bounded ring `capacity`.
    pub fn new(min_level: LogLevel, format: LogFormat, capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            min_level: AtomicU8::new(min_level as u8),
            format,
            sink: Mutex::new(BoundedRingSink::new(cap)),
            capacity: cap,
            logged_count: AtomicU64::new(0),
            filtered_count: AtomicU64::new(0),
            overwritten_count: AtomicU64::new(0),
        }
    }

    /// Creates a JSON-formatted structured logger with the given level and ring capacity.
    pub fn json(min_level: LogLevel, capacity: usize) -> Self {
        Self::new(min_level, LogFormat::Json, capacity)
    }

    /// Creates a text-formatted structured logger with the given level and ring capacity.
    pub fn text(min_level: LogLevel, capacity: usize) -> Self {
        Self::new(min_level, LogFormat::Text, capacity)
    }

    /// Returns the currently active minimum log level.
    #[inline]
    pub fn level(&self) -> LogLevel {
        LogLevel::from_u8(self.min_level.load(Ordering::Acquire))
    }

    /// Atomically updates the minimum log level at runtime (lock-free).
    #[inline]
    pub fn set_level(&self, level: LogLevel) {
        self.min_level.store(level as u8, Ordering::Release);
    }

    /// Returns `true` if an event at `level` passes the current atomic filter.
    #[inline]
    pub fn enabled(&self, level: LogLevel) -> bool {
        level != LogLevel::Off && (level as u8) >= self.min_level.load(Ordering::Relaxed)
    }

    /// Returns the configured ring buffer capacity (number of log lines).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Logs a structured record using the current UTC wall-clock timestamp.
    ///
    /// Performs zero heap allocations on the hot path: formats into a stack buffer and
    /// copies into the pre-allocated ring slot. Returns `true` if emitted, `false` if filtered.
    pub fn log(&self, level: LogLevel, target: &str, msg: &str, fields: &[LogField<'_>]) -> bool {
        if !self.enabled(level) {
            self.filtered_count.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.log_at(UtcTimestamp::now(), level, target, msg, fields)
    }

    /// Logs a structured record at an explicit [`UtcTimestamp`] (useful for deterministic tests).
    pub fn log_at(
        &self,
        ts: UtcTimestamp,
        level: LogLevel,
        target: &str,
        msg: &str,
        fields: &[LogField<'_>],
    ) -> bool {
        if !self.enabled(level) {
            self.filtered_count.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let formatted = format_log_entry(self.format, ts, level, target, msg, fields);
        let overwritten = {
            let mut guard = self.sink.lock().unwrap_or_else(|e| e.into_inner());
            guard.push(level, formatted.as_bytes())
        };
        self.logged_count.fetch_add(1, Ordering::Relaxed);
        if overwritten {
            self.overwritten_count.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    pub fn trace(&self, target: &str, msg: &str, fields: &[LogField<'_>]) -> bool {
        self.log(LogLevel::Trace, target, msg, fields)
    }

    pub fn debug(&self, target: &str, msg: &str, fields: &[LogField<'_>]) -> bool {
        self.log(LogLevel::Debug, target, msg, fields)
    }

    pub fn info(&self, target: &str, msg: &str, fields: &[LogField<'_>]) -> bool {
        self.log(LogLevel::Info, target, msg, fields)
    }

    pub fn warn(&self, target: &str, msg: &str, fields: &[LogField<'_>]) -> bool {
        self.log(LogLevel::Warn, target, msg, fields)
    }

    pub fn error(&self, target: &str, msg: &str, fields: &[LogField<'_>]) -> bool {
        self.log(LogLevel::Error, target, msg, fields)
    }

    /// Snapshots all currently buffered log lines in oldest-to-newest order without draining.
    pub fn snapshot(&self) -> Vec<String> {
        let guard = self.sink.lock().unwrap_or_else(|e| e.into_inner());
        guard.snapshot_lines()
    }

    /// Drains and returns all currently buffered log lines in oldest-to-newest order.
    pub fn drain(&self) -> Vec<String> {
        let mut guard = self.sink.lock().unwrap_or_else(|e| e.into_inner());
        guard.drain_lines()
    }

    /// Returns current logger counters and ring utilization.
    pub fn stats(&self) -> LogStats {
        let buffered = {
            let guard = self.sink.lock().unwrap_or_else(|e| e.into_inner());
            guard.count
        };
        LogStats {
            logged: self.logged_count.load(Ordering::Relaxed),
            filtered: self.filtered_count.load(Ordering::Relaxed),
            overwritten: self.overwritten_count.load(Ordering::Relaxed),
            buffered,
            capacity: self.capacity,
        }
    }
}

impl fmt::Debug for StructuredLogger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredLogger")
            .field("level", &self.level())
            .field("format", &self.format)
            .field("stats", &self.stats())
            .finish()
    }
}
