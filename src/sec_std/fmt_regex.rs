#![forbid(unsafe_code)]
//! `noesis::sec_std::fmt_regex` — Zero-Allocation UTF-8 Formatter & Linear-Time Regex Engine.
//!
//! Zero external dependencies and `#![forbid(unsafe_code)]`. Provides:
//! - [`FixedFmtBuf<const N: usize>`]: Stack-allocated UTF-8 formatter supporting
//!   strings, signed/unsigned integers, `0x` hex, byte-slice hex, fixed-precision floats,
//!   JSON escaping / JSON object fields, `core::fmt::Write`, checked error returns, and
//!   UTF-8 codepoint-boundary-safe truncation with **0 heap allocations**.
//! - [`Regex`]: Thompson NFA + bounded subset-construction ASCII DFA engine guaranteed
//!   linear-time $O(n \cdot m)$ worst-case execution, immune to catastrophic ReDoS
//!   backtracking (`(a+)+b`, `a?^k a^k`, `(a*)*b`). Supports literals, `.`, `[a-z]`,
//!   `[^...]`, `\d`/`\D`/`\w`/`\W`/`\s`/`\S`, `*`, `+`, `?`, `{m,n}`, `|`, `(...)`,
//!   `(?:...)`, `^`, `$`, `is_match`, `find`, and `find_all`.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

// =============================================================================
// 1. Zero-Allocation UTF-8 Formatter (`FixedFmtBuf<const N: usize>`)
// =============================================================================

/// Error returned when a checked write would exceed [`FixedFmtBuf`]'s fixed stack capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmtError {
    /// Not enough space remaining in the fixed stack buffer.
    BufferFull { needed: usize, remaining: usize },
}

impl fmt::Display for FmtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BufferFull { needed, remaining } => write!(
                f,
                "FixedFmtBuf capacity exceeded (needed {needed} bytes, {remaining} remaining)"
            ),
        }
    }
}

impl std::error::Error for FmtError {}

/// Zero-allocation fixed-capacity UTF-8 formatting buffer backed strictly by `[u8; N]`.
///
/// Guarantees that the active prefix `buf[..len]` is always valid UTF-8, even when
/// [`Self::push_str_truncating`] truncates multi-byte Unicode strings.
#[derive(Clone)]
pub struct FixedFmtBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
    truncated: bool,
}

impl<const N: usize> Default for FixedFmtBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> FixedFmtBuf<N> {
    /// Creates an empty zero-allocation formatter buffer of capacity `N` bytes.
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
            truncated: false,
        }
    }

    /// Returns the number of valid UTF-8 bytes currently written.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no bytes have been written.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the total compile-time byte capacity `N`.
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Returns the remaining free bytes available before capacity `N` is reached.
    pub const fn remaining(&self) -> usize {
        N - self.len
    }

    /// Returns `true` if a truncating write dropped one or more characters.
    pub const fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Resets the buffer length to `0` and clears the truncation flag.
    pub fn clear(&mut self) {
        self.len = 0;
        self.truncated = false;
    }

    /// Returns the written bytes slice.
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// Returns the formatted content as a guaranteed-valid UTF-8 `&str` without `unsafe`.
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len])
            .expect("FixedFmtBuf maintains valid UTF-8 invariant")
    }

    /// Appends `s` atomically; returns [`FmtError::BufferFull`] without modifying the buffer
    /// if `s.len() > self.remaining()`.
    pub fn push_str(&mut self, s: &str) -> Result<(), FmtError> {
        let bytes = s.as_bytes();
        let remaining = self.remaining();
        if bytes.len() > remaining {
            return Err(FmtError::BufferFull {
                needed: bytes.len(),
                remaining,
            });
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }

    /// Appends as many complete UTF-8 characters of `s` as fit in `remaining()` bytes,
    /// never splitting a multi-byte UTF-8 sequence, and sets [`Self::is_truncated`] if any
    /// characters were dropped.
    pub fn push_str_truncating(&mut self, s: &str) {
        let remaining = self.remaining();
        if s.len() <= remaining {
            self.buf[self.len..self.len + s.len()].copy_from_slice(s.as_bytes());
            self.len += s.len();
            return;
        }
        let mut cut = remaining;
        while cut > 0 && !s.is_char_boundary(cut) {
            cut -= 1;
        }
        self.buf[self.len..self.len + cut].copy_from_slice(&s.as_bytes()[..cut]);
        self.len += cut;
        self.truncated = true;
    }

    /// Appends a single UTF-8 character atomically.
    pub fn push_char(&mut self, c: char) -> Result<(), FmtError> {
        let mut tmp = [0u8; 4];
        let s = c.encode_utf8(&mut tmp);
        self.push_str(s)
    }

    /// Formats an unsigned 64-bit integer in base 10 with zero heap allocations.
    pub fn push_u64(&mut self, val: u64) -> Result<(), FmtError> {
        let mut tmp = [0u8; 24];
        let s = fmt_u128_decimal(u128::from(val), &mut tmp);
        self.push_str(s)
    }

    /// Formats a signed 64-bit integer in base 10 (including `i64::MIN`) with zero allocations.
    pub fn push_i64(&mut self, val: i64) -> Result<(), FmtError> {
        let mut tmp = [0u8; 25];
        let mag = val.unsigned_abs();
        let mut i = tmp.len();
        let mut v = mag;
        if v == 0 {
            i -= 1;
            tmp[i] = b'0';
        } else {
            while v > 0 {
                i -= 1;
                tmp[i] = b'0' + (v % 10) as u8;
                v /= 10;
            }
        }
        if val < 0 {
            i -= 1;
            tmp[i] = b'-';
        }
        let s = std::str::from_utf8(&tmp[i..]).expect("ASCII digits are valid UTF-8");
        self.push_str(s)
    }

    /// Formats a `u64` in hexadecimal, optionally prefixed with `0x` / `0X`.
    pub fn push_hex_u64(
        &mut self,
        val: u64,
        with_prefix: bool,
        uppercase: bool,
    ) -> Result<(), FmtError> {
        const HEX_LO: &[u8; 16] = b"0123456789abcdef";
        const HEX_HI: &[u8; 16] = b"0123456789ABCDEF";
        let digits = if uppercase { HEX_HI } else { HEX_LO };

        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        let mut v = val;
        if v == 0 {
            i -= 1;
            tmp[i] = b'0';
        } else {
            while v > 0 {
                i -= 1;
                tmp[i] = digits[(v & 0x0f) as usize];
                v >>= 4;
            }
        }
        if with_prefix {
            i -= 1;
            tmp[i] = b'x';
            i -= 1;
            tmp[i] = b'0';
        }
        let s = std::str::from_utf8(&tmp[i..]).expect("ASCII hex is valid UTF-8");
        self.push_str(s)
    }

    /// Formats raw bytes as contiguous lowercase or uppercase hexadecimal without allocations.
    pub fn push_hex_bytes(&mut self, bytes: &[u8], uppercase: bool) -> Result<(), FmtError> {
        const HEX_LO: &[u8; 16] = b"0123456789abcdef";
        const HEX_HI: &[u8; 16] = b"0123456789ABCDEF";
        let needed = bytes.len() * 2;
        let remaining = self.remaining();
        if needed > remaining {
            return Err(FmtError::BufferFull { needed, remaining });
        }
        let digits = if uppercase { HEX_HI } else { HEX_LO };
        for &b in bytes {
            self.buf[self.len] = digits[usize::from(b >> 4)];
            self.buf[self.len + 1] = digits[usize::from(b & 0x0f)];
            self.len += 2;
        }
        Ok(())
    }

    /// Formats a finite or non-finite `f64` with fixed decimal precision (`0..=12` digits)
    /// and zero heap allocations.
    pub fn push_fixed_f64(&mut self, val: f64, precision: usize) -> Result<(), FmtError> {
        if val.is_nan() {
            return self.push_str("NaN");
        }
        if val.is_infinite() {
            return self.push_str(if val.is_sign_negative() {
                "-inf"
            } else {
                "inf"
            });
        }

        let prec = precision.min(12);
        let mut pow10: u128 = 1;
        for _ in 0..prec {
            pow10 *= 10;
        }
        let abs = val.abs();
        let scaled = abs * (pow10 as f64);
        if scaled >= (u128::MAX as f64) {
            return self.push_str(if val < 0.0 { "-overflow" } else { "overflow" });
        }
        let rounded = (scaled + 0.5).floor() as u128;
        let int_part = rounded / pow10;
        let mut frac_part = rounded % pow10;

        let mut tmp = [0u8; 64];
        let mut end = tmp.len();

        if prec > 0 {
            for _ in 0..prec {
                end -= 1;
                tmp[end] = b'0' + (frac_part % 10) as u8;
                frac_part /= 10;
            }
            end -= 1;
            tmp[end] = b'.';
        }

        let mut iv = int_part;
        if iv == 0 {
            end -= 1;
            tmp[end] = b'0';
        } else {
            while iv > 0 {
                end -= 1;
                tmp[end] = b'0' + (iv % 10) as u8;
                iv /= 10;
            }
        }
        if val < 0.0 && rounded > 0 {
            end -= 1;
            tmp[end] = b'-';
        }
        let s = std::str::from_utf8(&tmp[end..]).expect("ASCII float is valid UTF-8");
        self.push_str(s)
    }

    /// Writes `s` with RFC 8259 JSON string escaping (without surrounding quotes) atomically.
    pub fn push_json_escaped(&mut self, s: &str) -> Result<(), FmtError> {
        let mut needed = 0usize;
        for c in s.chars() {
            needed += json_escaped_char_len(c);
        }
        let remaining = self.remaining();
        if needed > remaining {
            return Err(FmtError::BufferFull { needed, remaining });
        }

        const HEX: &[u8; 16] = b"0123456789abcdef";
        for c in s.chars() {
            match c {
                '"' => {
                    self.buf[self.len..self.len + 2].copy_from_slice(b"\\\"");
                    self.len += 2;
                }
                '\\' => {
                    self.buf[self.len..self.len + 2].copy_from_slice(b"\\\\");
                    self.len += 2;
                }
                '\x08' => {
                    self.buf[self.len..self.len + 2].copy_from_slice(b"\\b");
                    self.len += 2;
                }
                '\x0c' => {
                    self.buf[self.len..self.len + 2].copy_from_slice(b"\\f");
                    self.len += 2;
                }
                '\n' => {
                    self.buf[self.len..self.len + 2].copy_from_slice(b"\\n");
                    self.len += 2;
                }
                '\r' => {
                    self.buf[self.len..self.len + 2].copy_from_slice(b"\\r");
                    self.len += 2;
                }
                '\t' => {
                    self.buf[self.len..self.len + 2].copy_from_slice(b"\\t");
                    self.len += 2;
                }
                c if (c as u32) < 0x20 => {
                    let b = c as u8;
                    let esc = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX[usize::from(b >> 4)],
                        HEX[usize::from(b & 0x0f)],
                    ];
                    self.buf[self.len..self.len + 6].copy_from_slice(&esc);
                    self.len += 6;
                }
                c => {
                    let mut tmp = [0u8; 4];
                    let enc = c.encode_utf8(&mut tmp).as_bytes();
                    self.buf[self.len..self.len + enc.len()].copy_from_slice(enc);
                    self.len += enc.len();
                }
            }
        }
        Ok(())
    }

    /// Writes a quoted, RFC 8259 JSON-escaped string `"..."` atomically.
    pub fn push_json_string(&mut self, s: &str) -> Result<(), FmtError> {
        let mut needed = 2usize;
        for c in s.chars() {
            needed += json_escaped_char_len(c);
        }
        let remaining = self.remaining();
        if needed > remaining {
            return Err(FmtError::BufferFull { needed, remaining });
        }
        self.push_char('"')?;
        self.push_json_escaped(s)?;
        self.push_char('"')
    }

    /// Writes `"key":"escaped_val"` atomically with zero heap allocations.
    pub fn push_json_field_str(&mut self, key: &str, val: &str) -> Result<(), FmtError> {
        let saved = self.len;
        if let Err(e) = self
            .push_json_string(key)
            .and_then(|()| self.push_char(':'))
            .and_then(|()| self.push_json_string(val))
        {
            self.len = saved;
            return Err(e);
        }
        Ok(())
    }

    /// Writes `"key":<i64>` atomically with zero heap allocations.
    pub fn push_json_field_i64(&mut self, key: &str, val: i64) -> Result<(), FmtError> {
        let saved = self.len;
        if let Err(e) = self
            .push_json_string(key)
            .and_then(|()| self.push_char(':'))
            .and_then(|()| self.push_i64(val))
        {
            self.len = saved;
            return Err(e);
        }
        Ok(())
    }

    /// Writes `"key":<u64>` atomically with zero heap allocations.
    pub fn push_json_field_u64(&mut self, key: &str, val: u64) -> Result<(), FmtError> {
        let saved = self.len;
        if let Err(e) = self
            .push_json_string(key)
            .and_then(|()| self.push_char(':'))
            .and_then(|()| self.push_u64(val))
        {
            self.len = saved;
            return Err(e);
        }
        Ok(())
    }

    /// Writes `"key":<f64>` with fixed decimal precision atomically.
    pub fn push_json_field_f64(
        &mut self,
        key: &str,
        val: f64,
        precision: usize,
    ) -> Result<(), FmtError> {
        let saved = self.len;
        if let Err(e) = self
            .push_json_string(key)
            .and_then(|()| self.push_char(':'))
            .and_then(|()| self.push_fixed_f64(val, precision))
        {
            self.len = saved;
            return Err(e);
        }
        Ok(())
    }

    /// Writes `"key":true` or `"key":false` atomically.
    pub fn push_json_field_bool(&mut self, key: &str, val: bool) -> Result<(), FmtError> {
        let saved = self.len;
        if let Err(e) = self
            .push_json_string(key)
            .and_then(|()| self.push_char(':'))
            .and_then(|()| self.push_str(if val { "true" } else { "false" }))
        {
            self.len = saved;
            return Err(e);
        }
        Ok(())
    }
}

impl<const N: usize> fmt::Write for FixedFmtBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s).map_err(|_| fmt::Error)
    }
}

impl<const N: usize> fmt::Display for FixedFmtBuf<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<const N: usize> fmt::Debug for FixedFmtBuf<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FixedFmtBuf")
            .field("len", &self.len)
            .field("capacity", &N)
            .field("truncated", &self.truncated)
            .field("str", &self.as_str())
            .finish()
    }
}

fn fmt_u128_decimal(mut val: u128, dst: &mut [u8]) -> &str {
    let mut i = dst.len();
    if val == 0 {
        i -= 1;
        dst[i] = b'0';
    } else {
        while val > 0 {
            i -= 1;
            dst[i] = b'0' + (val % 10) as u8;
            val /= 10;
        }
    }
    std::str::from_utf8(&dst[i..]).expect("ASCII decimal digits are valid UTF-8")
}

fn json_escaped_char_len(c: char) -> usize {
    match c {
        '"' | '\\' | '\x08' | '\x0c' | '\n' | '\r' | '\t' => 2,
        c if (c as u32) < 0x20 => 6,
        c => c.len_utf8(),
    }
}

// =============================================================================
// 2. Linear-Time Thompson NFA + Bounded ASCII DFA Regex Engine
// =============================================================================

/// Errors returned when compiling an invalid regular expression pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegexError {
    /// Syntax error at a specific byte offset in the pattern.
    Syntax { pos: usize, message: String },
    /// Compiled NFA exceeded safety state limit (e.g. huge `{100000}` expansion).
    TooLarge,
}

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { pos, message } => {
                write!(f, "regex syntax error at byte {pos}: {message}")
            }
            Self::TooLarge => write!(f, "compiled regex exceeds state limit"),
        }
    }
}

impl std::error::Error for RegexError {}

/// Leftmost match span returned by [`Regex::find`] and [`Regex::find_all`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegexMatch<'a> {
    start: usize,
    end: usize,
    text: &'a str,
}

impl<'a> RegexMatch<'a> {
    /// Start byte offset in the input string.
    pub const fn start(&self) -> usize {
        self.start
    }

    /// Exclusive end byte offset in the input string.
    pub const fn end(&self) -> usize {
        self.end
    }

    /// Matched UTF-8 slice.
    pub const fn as_str(&self) -> &'a str {
        self.text
    }
}

#[derive(Debug, Clone)]
struct CharClass {
    negated: bool,
    ranges: Vec<(char, char)>,
}

impl CharClass {
    fn matches(&self, ch: char) -> bool {
        let hit = self.ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
        if self.negated {
            !hit
        } else {
            hit
        }
    }

    fn digit(negated: bool) -> Self {
        Self {
            negated,
            ranges: vec![('0', '9')],
        }
    }

    fn word(negated: bool) -> Self {
        Self {
            negated,
            ranges: vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')],
        }
    }

    fn space(negated: bool) -> Self {
        Self {
            negated,
            ranges: vec![('\t', '\r'), (' ', ' ')],
        }
    }
}

#[derive(Debug, Clone)]
enum Expr {
    Empty,
    Literal(char),
    AnyChar,
    Class(CharClass),
    AnchorStart,
    AnchorEnd,
    Concat(Vec<Expr>),
    Alt(Vec<Expr>),
    Repeat {
        inner: Box<Expr>,
        min: usize,
        max: Option<usize>,
    },
}

struct Parser<'a> {
    chars: Vec<(usize, char)>,
    idx: usize,
    pat: &'a str,
}

impl<'a> Parser<'a> {
    fn new(pat: &'a str) -> Self {
        Self {
            chars: pat.char_indices().collect(),
            idx: 0,
            pat,
        }
    }

    fn pos(&self) -> usize {
        self.chars.get(self.idx).map_or(self.pat.len(), |&(p, _)| p)
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.idx).map(|&(_, c)| c)
    }

    fn next_char(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.idx += 1;
        Some(c)
    }

    fn err(&self, message: impl Into<String>) -> RegexError {
        RegexError::Syntax {
            pos: self.pos(),
            message: message.into(),
        }
    }

    fn parse_all(mut self) -> Result<Expr, RegexError> {
        let expr = self.parse_alt()?;
        if let Some(c) = self.peek() {
            return Err(self.err(format!("unexpected trailing character '{c}'")));
        }
        Ok(expr)
    }

    fn parse_alt(&mut self) -> Result<Expr, RegexError> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.next_char();
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().expect("single branch"))
        } else {
            Ok(Expr::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<Expr, RegexError> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            items.push(self.parse_quantified()?);
        }
        match items.len() {
            0 => Ok(Expr::Empty),
            1 => Ok(items.pop().expect("single item")),
            _ => Ok(Expr::Concat(items)),
        }
    }

    fn parse_quantified(&mut self) -> Result<Expr, RegexError> {
        let atom = self.parse_atom()?;
        match self.peek() {
            Some('*') => {
                self.next_char();
                self.reject_stacked_quantifier()?;
                Ok(Expr::Repeat {
                    inner: Box::new(atom),
                    min: 0,
                    max: None,
                })
            }
            Some('+') => {
                self.next_char();
                self.reject_stacked_quantifier()?;
                Ok(Expr::Repeat {
                    inner: Box::new(atom),
                    min: 1,
                    max: None,
                })
            }
            Some('?') => {
                self.next_char();
                self.reject_stacked_quantifier()?;
                Ok(Expr::Repeat {
                    inner: Box::new(atom),
                    min: 0,
                    max: Some(1),
                })
            }
            Some('{') => {
                let (min, max) = self.parse_counted_quantifier()?;
                self.reject_stacked_quantifier()?;
                Ok(Expr::Repeat {
                    inner: Box::new(atom),
                    min,
                    max,
                })
            }
            _ => Ok(atom),
        }
    }

    fn reject_stacked_quantifier(&self) -> Result<(), RegexError> {
        if matches!(self.peek(), Some('*' | '+' | '?' | '{')) {
            return Err(self.err("stacked quantifiers are not supported"));
        }
        Ok(())
    }

    fn parse_counted_quantifier(&mut self) -> Result<(usize, Option<usize>), RegexError> {
        self.next_char(); // '{'
        let min = self.parse_usize()?;
        match self.peek() {
            Some('}') => {
                self.next_char();
                Ok((min, Some(min)))
            }
            Some(',') => {
                self.next_char();
                if self.peek() == Some('}') {
                    self.next_char();
                    Ok((min, None))
                } else {
                    let max = self.parse_usize()?;
                    if self.next_char() != Some('}') {
                        return Err(self.err("expected '}' to close counted quantifier"));
                    }
                    if max < min {
                        return Err(self.err("counted quantifier max < min"));
                    }
                    Ok((min, Some(max)))
                }
            }
            _ => Err(self.err("invalid counted quantifier syntax")),
        }
    }

    fn parse_usize(&mut self) -> Result<usize, RegexError> {
        let mut val = 0usize;
        let mut digits = 0usize;
        while let Some(c) = self.peek() {
            if let Some(d) = c.to_digit(10) {
                self.next_char();
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(d as usize))
                    .ok_or_else(|| self.err("quantifier bound overflow"))?;
                digits += 1;
            } else {
                break;
            }
        }
        if digits == 0 {
            return Err(self.err("expected decimal integer in quantifier"));
        }
        Ok(val)
    }

    fn parse_atom(&mut self) -> Result<Expr, RegexError> {
        let Some(c) = self.next_char() else {
            return Err(self.err("unexpected end of pattern"));
        };
        match c {
            '.' => Ok(Expr::AnyChar),
            '^' => Ok(Expr::AnchorStart),
            '$' => Ok(Expr::AnchorEnd),
            '*' | '+' | '?' | '{' | '}' => Err(self.err(format!("dangling quantifier '{c}'"))),
            '(' => {
                // Support optional non-capturing `(?:...)` prefix.
                if self.peek() == Some('?') {
                    self.next_char();
                    if self.next_char() != Some(':') {
                        return Err(
                            self.err("only non-capturing '(?:...)' group modifier supported")
                        );
                    }
                }
                let inner = self.parse_alt()?;
                if self.next_char() != Some(')') {
                    return Err(self.err("unclosed '(' group"));
                }
                Ok(inner)
            }
            '[' => self.parse_class(),
            '\\' => self.parse_escape(),
            lit => Ok(Expr::Literal(lit)),
        }
    }

    fn parse_escape(&mut self) -> Result<Expr, RegexError> {
        let Some(c) = self.next_char() else {
            return Err(self.err("trailing backslash at end of pattern"));
        };
        match c {
            'd' => Ok(Expr::Class(CharClass::digit(false))),
            'D' => Ok(Expr::Class(CharClass::digit(true))),
            'w' => Ok(Expr::Class(CharClass::word(false))),
            'W' => Ok(Expr::Class(CharClass::word(true))),
            's' => Ok(Expr::Class(CharClass::space(false))),
            'S' => Ok(Expr::Class(CharClass::space(true))),
            'n' => Ok(Expr::Literal('\n')),
            'r' => Ok(Expr::Literal('\r')),
            't' => Ok(Expr::Literal('\t')),
            other => Ok(Expr::Literal(other)),
        }
    }

    fn parse_class(&mut self) -> Result<Expr, RegexError> {
        let negated = if self.peek() == Some('^') {
            self.next_char();
            true
        } else {
            false
        };
        let mut ranges: Vec<(char, char)> = Vec::new();
        let mut first = true;

        loop {
            let Some(c) = self.next_char() else {
                return Err(self.err("unclosed '[' character class"));
            };
            if c == ']' && !first {
                break;
            }
            first = false;

            if c == '\\' {
                let Some(esc) = self.next_char() else {
                    return Err(self.err("trailing backslash inside character class"));
                };
                match esc {
                    'd' => ranges.push(('0', '9')),
                    'w' => {
                        ranges.push(('0', '9'));
                        ranges.push(('A', 'Z'));
                        ranges.push(('_', '_'));
                        ranges.push(('a', 'z'));
                    }
                    's' => {
                        ranges.push(('\t', '\r'));
                        ranges.push((' ', ' '));
                    }
                    'n' => self.push_class_char_or_range('\n', &mut ranges)?,
                    'r' => self.push_class_char_or_range('\r', &mut ranges)?,
                    't' => self.push_class_char_or_range('\t', &mut ranges)?,
                    other => self.push_class_char_or_range(other, &mut ranges)?,
                }
            } else {
                self.push_class_char_or_range(c, &mut ranges)?;
            }
        }

        Ok(Expr::Class(CharClass { negated, ranges }))
    }

    fn push_class_char_or_range(
        &mut self,
        start: char,
        ranges: &mut Vec<(char, char)>,
    ) -> Result<(), RegexError> {
        if self.peek() == Some('-') && self.chars.get(self.idx + 1).map(|&(_, c)| c) != Some(']') {
            self.next_char(); // '-'
            let Some(raw_end) = self.next_char() else {
                return Err(self.err("unterminated character range in '[...]'"));
            };
            let end = if raw_end == '\\' {
                match self.next_char() {
                    Some('n') => '\n',
                    Some('r') => '\r',
                    Some('t') => '\t',
                    Some(other) => other,
                    None => return Err(self.err("trailing backslash in character range")),
                }
            } else {
                raw_end
            };
            if end < start {
                return Err(self.err(format!(
                    "character class range out of order: '{start}-{end}'"
                )));
            }
            ranges.push((start, end));
        } else {
            ranges.push((start, start));
        }
        Ok(())
    }
}

const MAX_NFA_STATES: usize = 8192;
const MAX_DFA_STATES: usize = 128;

#[derive(Debug, Clone)]
enum NfaState {
    Match,
    Char(char, usize),
    AnyChar(usize),
    Class(CharClass, usize),
    Split(usize, usize),
    AnchorStart(usize),
    AnchorEnd(usize),
    Jump(usize),
}

struct NfaCompiler {
    states: Vec<NfaState>,
    has_anchors: bool,
}

impl NfaCompiler {
    fn new() -> Self {
        Self {
            states: Vec::new(),
            has_anchors: false,
        }
    }

    fn push(&mut self, st: NfaState) -> Result<usize, RegexError> {
        if self.states.len() >= MAX_NFA_STATES {
            return Err(RegexError::TooLarge);
        }
        let id = self.states.len();
        self.states.push(st);
        Ok(id)
    }

    /// Compiles `expr` with exit wired to `next`, returning the entry state id.
    fn compile(&mut self, expr: &Expr, next: usize) -> Result<usize, RegexError> {
        match expr {
            Expr::Empty => Ok(next),
            Expr::Literal(c) => self.push(NfaState::Char(*c, next)),
            Expr::AnyChar => self.push(NfaState::AnyChar(next)),
            Expr::Class(cls) => self.push(NfaState::Class(cls.clone(), next)),
            Expr::AnchorStart => {
                self.has_anchors = true;
                self.push(NfaState::AnchorStart(next))
            }
            Expr::AnchorEnd => {
                self.has_anchors = true;
                self.push(NfaState::AnchorEnd(next))
            }
            Expr::Concat(items) => {
                let mut cur_next = next;
                for item in items.iter().rev() {
                    cur_next = self.compile(item, cur_next)?;
                }
                Ok(cur_next)
            }
            Expr::Alt(branches) => {
                let mut entry = self.compile(branches.last().expect("non-empty alt"), next)?;
                for branch in branches[..branches.len() - 1].iter().rev() {
                    let lhs = self.compile(branch, next)?;
                    entry = self.push(NfaState::Split(lhs, entry))?;
                }
                Ok(entry)
            }
            Expr::Repeat { inner, min, max } => {
                let mut tail = next;
                match max {
                    None => {
                        // Unbounded tail: `(inner)*`
                        let split_id = self.push(NfaState::Jump(0))?;
                        let body_entry = self.compile(inner, split_id)?;
                        self.states[split_id] = NfaState::Split(body_entry, tail);
                        tail = split_id;
                    }
                    Some(max_n) => {
                        // Optional copies `(max_n - min)` times.
                        for _ in *min..*max_n {
                            let body_entry = self.compile(inner, tail)?;
                            tail = self.push(NfaState::Split(body_entry, tail))?;
                        }
                    }
                }
                // Required copies `min` times.
                for _ in 0..*min {
                    tail = self.compile(inner, tail)?;
                }
                Ok(tail)
            }
        }
    }
}

/// Compact precompiled ASCII subset-construction DFA for $O(n)$ `is_match` fast-path.
#[derive(Debug, Clone)]
struct AsciiDfa {
    /// Maps ASCII byte `0..128` to equivalence class `0..num_classes`.
    byte_class: [u8; 128],
    num_classes: usize,
    /// Flat transition table: `transitions[state * num_classes + class] -> next_state`.
    transitions: Vec<u16>,
    /// Whether DFA state `s` contains the NFA `Match` state.
    accepting: Vec<bool>,
}

impl AsciiDfa {
    fn try_build(states: &[NfaState], start: usize) -> Option<Self> {
        // Compute ASCII equivalence classes by splitting on every literal/class boundary.
        let mut class_sig: [Vec<u32>; 128] = std::array::from_fn(|_| Vec::new());
        for (sid, st) in states.iter().enumerate() {
            match st {
                NfaState::Char(c, _) => {
                    if (*c as u32) < 128 {
                        class_sig[*c as usize].push(sid as u32);
                    }
                }
                NfaState::AnyChar(_) => {
                    for (b, sig) in class_sig.iter_mut().enumerate() {
                        if b as u8 != b'\n' {
                            sig.push(sid as u32);
                        }
                    }
                }
                NfaState::Class(cls, _) => {
                    for (b, sig) in class_sig.iter_mut().enumerate() {
                        if cls.matches(b as u8 as char) {
                            sig.push(sid as u32);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut sig_map: HashMap<Vec<u32>, u8> = HashMap::new();
        let mut byte_class = [0u8; 128];
        let mut class_rep: Vec<char> = Vec::new();
        for b in 0..128 {
            let sig = std::mem::take(&mut class_sig[b]);
            let cid = match sig_map.get(&sig) {
                Some(&id) => id,
                None => {
                    let id = class_rep.len() as u8;
                    class_rep.push(b as u8 as char);
                    sig_map.insert(sig, id);
                    id
                }
            };
            byte_class[b] = cid;
        }
        let num_classes = class_rep.len();

        let eps_closure = |seeds: &[usize]| -> (Vec<usize>, bool) {
            let mut set = BTreeSet::new();
            let mut stack: Vec<usize> = seeds.to_vec();
            let mut is_match = false;
            while let Some(s) = stack.pop() {
                if !set.insert(s) {
                    continue;
                }
                match states[s] {
                    NfaState::Match => is_match = true,
                    NfaState::Jump(t) => stack.push(t),
                    NfaState::Split(a, b) => {
                        stack.push(b);
                        stack.push(a);
                    }
                    _ => {}
                }
            }
            (set.into_iter().collect(), is_match)
        };

        let (start_set, start_acc) = eps_closure(&[start]);
        let mut state_ids: HashMap<Vec<usize>, u16> = HashMap::new();
        state_ids.insert(start_set.clone(), 0);
        let mut queue: Vec<Vec<usize>> = vec![start_set];
        let mut accepting: Vec<bool> = vec![start_acc];
        let mut transitions: Vec<u16> = Vec::new();

        let mut idx = 0usize;
        while idx < queue.len() {
            let cur_set = queue[idx].clone();
            idx += 1;

            for &rep_ch in &class_rep {
                // Unanchored search: always allow starting a fresh match after every byte.
                let mut next_seeds = vec![start];
                for &s in &cur_set {
                    match &states[s] {
                        NfaState::Char(c, next) if *c == rep_ch => next_seeds.push(*next),
                        NfaState::AnyChar(next) if rep_ch != '\n' => next_seeds.push(*next),
                        NfaState::Class(cls, next) if cls.matches(rep_ch) => next_seeds.push(*next),
                        _ => {}
                    }
                }
                let (next_set, is_acc) = eps_closure(&next_seeds);
                let next_id = if let Some(&existing) = state_ids.get(&next_set) {
                    existing
                } else {
                    if queue.len() >= MAX_DFA_STATES {
                        return None;
                    }
                    let id = queue.len() as u16;
                    state_ids.insert(next_set.clone(), id);
                    queue.push(next_set);
                    accepting.push(is_acc);
                    id
                };
                transitions.push(next_id);
            }
        }

        Some(Self {
            byte_class,
            num_classes,
            transitions,
            accepting,
        })
    }

    fn is_match_ascii(&self, bytes: &[u8]) -> bool {
        let mut state = 0usize;
        if self.accepting[state] {
            return true;
        }
        for &b in bytes {
            let cls = usize::from(self.byte_class[usize::from(b)]);
            state = usize::from(self.transitions[state * self.num_classes + cls]);
            if self.accepting[state] {
                return true;
            }
        }
        false
    }
}

/// Linear-time Thompson NFA / bounded ASCII DFA regular expression engine.
///
/// Guaranteed $O(n \cdot m)$ worst-case execution time (no exponential backtracking /
/// immune to ReDoS).
#[derive(Debug, Clone)]
pub struct Regex {
    pattern: String,
    states: Vec<NfaState>,
    start: usize,
    ascii_dfa: Option<AsciiDfa>,
}

impl Regex {
    /// Compiles a regular expression pattern into a linear-time Thompson NFA (+ bounded
    /// ASCII DFA fast-path when applicable).
    pub fn new(pattern: &str) -> Result<Self, RegexError> {
        let expr = Parser::new(pattern).parse_all()?;
        let mut compiler = NfaCompiler::new();
        let match_state = compiler.push(NfaState::Match)?;
        let start = compiler.compile(&expr, match_state)?;

        let ascii_dfa = if !compiler.has_anchors && compiler.states.len() <= 256 {
            AsciiDfa::try_build(&compiler.states, start)
        } else {
            None
        };

        Ok(Self {
            pattern: pattern.to_string(),
            states: compiler.states,
            start,
            ascii_dfa,
        })
    }

    /// Returns the original pattern string.
    pub fn as_str(&self) -> &str {
        &self.pattern
    }

    /// Returns the compiled Thompson NFA state count $m$.
    pub fn nfa_state_count(&self) -> usize {
        self.states.len()
    }

    /// Returns `true` if a precompiled subset-construction ASCII DFA is active for `is_match`.
    pub const fn uses_dfa(&self) -> bool {
        self.ascii_dfa.is_some()
    }

    /// Returns `true` if the pattern matches anywhere within `text`, in guaranteed
    /// $O(n)$ (DFA fast-path) or $O(n \cdot m)$ (Thompson NFA) time.
    pub fn is_match(&self, text: &str) -> bool {
        if let Some(dfa) = &self.ascii_dfa {
            if text.is_ascii() {
                return dfa.is_match_ascii(text.as_bytes());
            }
        }
        self.find_from(text, 0).is_some()
    }

    /// Returns the leftmost-longest match in `text` in guaranteed $O(n \cdot m)$ time.
    pub fn find<'a>(&self, text: &'a str) -> Option<RegexMatch<'a>> {
        self.find_from(text, 0)
    }

    /// Returns all non-overlapping leftmost-longest matches in `text` in linear time.
    pub fn find_all<'a>(&self, text: &'a str) -> Vec<RegexMatch<'a>> {
        let mut matches = Vec::new();
        let mut cursor = 0usize;
        while cursor <= text.len() {
            let Some(m) = self.find_from(text, cursor) else {
                break;
            };
            let next_cursor = if m.end > m.start {
                m.end
            } else if m.end < text.len() {
                // Advance by one UTF-8 scalar value after a zero-width match to guarantee progress.
                let ch_len = text[m.end..].chars().next().map_or(1, char::len_utf8);
                m.end + ch_len
            } else {
                text.len() + 1
            };
            matches.push(m);
            cursor = next_cursor;
        }
        matches
    }

    /// Core Thompson NFA simulation starting unanchored search at byte offset `search_from`
    /// while preserving true `^` (`pos == 0`) and `$` (`pos == text.len()`) anchor semantics.
    fn find_from<'a>(&self, text: &'a str, search_from: usize) -> Option<RegexMatch<'a>> {
        let n_states = self.states.len();
        let mut curr: Vec<usize> = Vec::with_capacity(n_states);
        let mut next: Vec<usize> = Vec::with_capacity(n_states);
        let mut curr_start: Vec<usize> = vec![0; n_states];
        let mut next_start: Vec<usize> = vec![0; n_states];
        let mut curr_gen: Vec<u32> = vec![0; n_states];
        let mut next_gen: Vec<u32> = vec![0; n_states];
        let mut stack: Vec<usize> = Vec::with_capacity(n_states);
        let mut gen: u32 = 1;

        let text_len = text.len();
        let mut best: Option<(usize, usize)> = None;

        // Adds `(seed_state, thread_start)` and its entire epsilon closure at byte offset `pos`.
        // Because existing threads are processed in non-decreasing order of `thread_start` before
        // any new thread at `pos` is injected, the first visit to any state in a generation
        // always carries the minimum possible `thread_start` (strict O(m) per input char!).
        let add_closure = |seed: usize,
                           thread_start: usize,
                           pos: usize,
                           list: &mut Vec<usize>,
                           starts: &mut [usize],
                           gens: &mut [u32],
                           cur_gen: u32,
                           stack: &mut Vec<usize>| {
            stack.clear();
            stack.push(seed);
            while let Some(s) = stack.pop() {
                if gens[s] == cur_gen {
                    continue;
                }
                gens[s] = cur_gen;
                starts[s] = thread_start;
                match self.states[s] {
                    NfaState::Jump(t) => stack.push(t),
                    NfaState::Split(a, b) => {
                        stack.push(b);
                        stack.push(a);
                    }
                    NfaState::AnchorStart(t) => {
                        if pos == 0 {
                            stack.push(t);
                        }
                    }
                    NfaState::AnchorEnd(t) => {
                        if pos == text_len {
                            stack.push(t);
                        }
                    }
                    _ => list.push(s),
                }
            }
        };

        // Initial injection at `search_from`.
        add_closure(
            self.start,
            search_from,
            search_from,
            &mut curr,
            &mut curr_start,
            &mut curr_gen,
            gen,
            &mut stack,
        );

        let check_matches =
            |list: &[usize], starts: &[usize], pos: usize, best: &mut Option<(usize, usize)>| {
                for &s in list {
                    if matches!(self.states[s], NfaState::Match) {
                        let st = starts[s];
                        match *best {
                            None => *best = Some((st, pos)),
                            Some((best_st, best_end)) => {
                                if st < best_st || (st == best_st && pos > best_end) {
                                    *best = Some((st, pos));
                                }
                            }
                        }
                    }
                }
            };

        check_matches(&curr, &curr_start, search_from, &mut best);

        for (rel_pos, ch) in text[search_from..].char_indices() {
            let pos = search_from + rel_pos;
            let next_pos = pos + ch.len_utf8();

            // Inject fresh start thread at `pos` only while no earlier match start has been locked.
            if best.is_none() && pos > search_from {
                add_closure(
                    self.start,
                    pos,
                    pos,
                    &mut curr,
                    &mut curr_start,
                    &mut curr_gen,
                    gen,
                    &mut stack,
                );
                check_matches(&curr, &curr_start, pos, &mut best);
            }

            gen = gen.wrapping_add(1);
            if gen == 0 {
                curr_gen.fill(0);
                next_gen.fill(0);
                gen = 1;
            }
            next.clear();

            for &s in &curr {
                let st = curr_start[s];
                // Once we have a match starting at `best_st`, prune threads that started later.
                if let Some((best_st, _)) = best {
                    if st > best_st {
                        break;
                    }
                }
                let target = match &self.states[s] {
                    NfaState::Char(c, t) if *c == ch => Some(*t),
                    NfaState::AnyChar(t) if ch != '\n' => Some(*t),
                    NfaState::Class(cls, t) if cls.matches(ch) => Some(*t),
                    _ => None,
                };
                if let Some(t) = target {
                    add_closure(
                        t,
                        st,
                        next_pos,
                        &mut next,
                        &mut next_start,
                        &mut next_gen,
                        gen,
                        &mut stack,
                    );
                }
            }

            std::mem::swap(&mut curr, &mut next);
            std::mem::swap(&mut curr_start, &mut next_start);
            std::mem::swap(&mut curr_gen, &mut next_gen);

            check_matches(&curr, &curr_start, next_pos, &mut best);

            if best.is_some() && curr.is_empty() {
                break;
            }
        }

        // Check zero-width / `$`-anchored match at EOF if no match was found yet.
        if best.is_none() && search_from < text_len {
            add_closure(
                self.start,
                text_len,
                text_len,
                &mut curr,
                &mut curr_start,
                &mut curr_gen,
                gen,
                &mut stack,
            );
            check_matches(&curr, &curr_start, text_len, &mut best);
        }

        best.map(|(start, end)| RegexMatch {
            start,
            end,
            text: &text[start..end],
        })
    }
}
