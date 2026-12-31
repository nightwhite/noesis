//! `noesis::std::http` — Zero-Copy HTTP/1.1 Parser, Response Writer, JSON Validator,
//! and Live Loopback Router/Server & Keep-Alive Client.
//!
//! Architecture:
//! - **Zero-Copy Parser ([`HttpRequestView`], [`parse_request`])**: Borrows method, target,
//!   path, query, version, headers (`[HeaderView<'a>; MAX_INLINE_HEADERS]`), and non-chunked
//!   body directly from an [`OwnedBuf`] slice with zero per-header `String` allocations.
//! - **RFC 9110 / 9112 Compliance**: Supports `GET`/`POST`/`PUT`/`DELETE`/`HEAD`,
//!   case-insensitive header lookup, zero-copy query iteration, `Content-Length`,
//!   `Transfer-Encoding: chunked` decoding (plus in-place zero-alloc chunked decoder),
//!   HTTP/1.1 `Connection: keep-alive` pipelining, and malformed-request rejection
//!   (`400 Bad Request`, `413 Payload Too Large`, `431 Request Header Fields Too Large`).
//! - **Zero-`unsafe` JSON Integration**: Pairs the 64-byte branchless JSON structural tape
//!   tokenizer from `examples/sys/json_parser.noe` ([`scan_json_structural_tape`]) with
//!   strict RFC 8259 parsing from [`crate::mcp::json::parse_json`].
//! - **Zero-Copy Response Writer & Live Loopback Engine**: [`write_response_into_buf`] and
//!   [`HttpResponseWriter`] serialize HTTP/1.1 responses directly into reusable [`OwnedBuf`]s;
//!   [`HttpServer`] and [`HttpClient`] run over [`AsyncTcpListener`], [`AsyncTcpStream`],
//!   and [`CompletionRing`] with concurrent route handling, keep-alive connection reuse,
//!   and instantaneous graceful shutdown.

use std::borrow::Cow;
use std::fmt;
use std::io;
use std::net::SocketAddrV4;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::io_pal::coroutine::{CoroCtx, CoroPoll, CoroTask};
use crate::io_pal::os::{errno_to_io_error, pipe_nonblock, write_fd, OwnedFd};
use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::CompletionRing;
use crate::mcp::json::{parse_json, JsonValue};
use crate::net_std::net::{poll_two_fds_readable, AsyncTcpListener, AsyncTcpStream};

/// Maximum number of inline zero-copy headers stored directly inside [`HttpRequestView`]
/// and [`HttpResponseView`] without heap allocation.
pub const MAX_INLINE_HEADERS: usize = 64;

/// Default maximum header block size (`16 KiB`) before rejecting with `431`.
pub const DEFAULT_MAX_HEADER_BYTES: usize = 16 * 1024;

/// Default maximum payload body size (`1 MiB`) before rejecting with `413`.
pub const DEFAULT_MAX_BODY_BYTES: usize = 1024 * 1024;

// =============================================================================
// 1. Zero-Unsafe JSON Structural Tape Scanner (mirrors examples/sys/json_parser.noe)
// =============================================================================

/// Summary produced by Noesis's zero-`unsafe` 64-byte branchless JSON structural tape scanner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonTapeSummary {
    /// Byte offsets of every out-of-string structural token (`{ } [ ] : ,`).
    pub structural_offsets: Vec<u32>,
    /// True if a string literal remained unclosed at EOF (malformed JSON).
    pub unclosed_string: bool,
    /// Total input bytes scanned.
    pub bytes_scanned: usize,
}

/// Zero-`unsafe` 64-byte branchless JSON structural tape indexer mirroring
/// `examples/sys/json_parser.noe::json_structural_index`.
///
/// Computes `q_mask` (`"`), `bs_mask` (`\`), and `s_mask` (`{ } [ ] : ,`) per 64-byte
/// block, resolves arbitrary consecutive backslash escape runs in O(1) bit ops, builds the
/// in-string mask via O(1) prefix-XOR with inter-block carry, and emits exact structural
/// byte offsets via `trailing_zeros` / `blsr`.
pub fn scan_json_structural_tape(bytes: &[u8]) -> JsonTapeSummary {
    let mut offsets = Vec::with_capacity(bytes.len() / 8);
    let blocks = bytes.len() / 64;
    let aligned_len = blocks * 64;
    let mut prev_escaped: u64 = 0;
    let mut prev_in_string: u64 = 0;

    for blk in 0..blocks {
        let base = blk * 64;
        let mut q_mask: u64 = 0;
        let mut bs_mask: u64 = 0;
        let mut s_mask: u64 = 0;

        for lane in 0..64 {
            let b = bytes[base + lane];
            // Collapsed bracket predicate matching json_parser.noe:
            // (((b | 32) - 123) & 253) == 0 covers `{` (123), `}` (125), `[` (91), `]` (93).
            let bracket = (((b | 32).wrapping_sub(123)) & 253) == 0;
            let is_quote = b == b'"';
            let is_bs = b == b'\\';
            let is_struct = bracket || b == b':' || b == b',';
            let bit = 1u64 << lane;
            if is_quote {
                q_mask |= bit;
            }
            if is_bs {
                bs_mask |= bit;
            }
            if is_struct {
                s_mask |= bit;
            }
        }

        // Branchless O(1) backslash escape propagation across 64 bytes.
        let bs_no_carry = bs_mask & !prev_escaped;
        let starts = bs_no_carry & !(bs_no_carry << 1);
        let even_starts = starts & 0x5555_5555_5555_5555;
        let odd_starts = starts & 0xAAAA_AAAA_AAAA_AAAA;
        let (even_sum, _) = bs_no_carry.overflowing_add(even_starts);
        let (odd_sum, odd_carry) = bs_no_carry.overflowing_add(odd_starts);
        let escaped_even = (even_sum ^ bs_no_carry) & 0xAAAA_AAAA_AAAA_AAAA;
        let escaped_odd = (odd_sum ^ bs_no_carry) & 0x5555_5555_5555_5555;
        let escaped = escaped_even | escaped_odd | prev_escaped;
        prev_escaped = u64::from(odd_carry);

        // Branchless O(1) prefix-XOR in-string mask across 64 bytes.
        let unescaped_quotes = q_mask & !escaped;
        let mut in_str = unescaped_quotes ^ (unescaped_quotes << 1);
        in_str ^= in_str << 2;
        in_str ^= in_str << 4;
        in_str ^= in_str << 8;
        in_str ^= in_str << 16;
        in_str ^= in_str << 32;
        in_str ^= prev_in_string;
        prev_in_string = 0u64.wrapping_sub(in_str >> 63);

        // Emit exact byte offsets of out-of-string structural tokens via tzcnt/blsr.
        let mut struct_out = s_mask & !in_str;
        while struct_out != 0 {
            let lane = struct_out.trailing_zeros();
            offsets.push((base as u32) + lane);
            struct_out &= struct_out - 1;
        }
    }

    // Scalar tail scanner for `bytes.len() % 64`.
    let mut in_string = prev_in_string != 0;
    let mut escaped = prev_escaped != 0;
    for (idx, &b) in bytes.iter().enumerate().skip(aligned_len) {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else {
            let bracket = (((b | 32).wrapping_sub(123)) & 253) == 0;
            if bracket || b == b':' || b == b',' {
                offsets.push(idx as u32);
            }
        }
    }

    JsonTapeSummary {
        structural_offsets: offsets,
        unclosed_string: in_string,
        bytes_scanned: bytes.len(),
    }
}

/// Validates raw UTF-8 bytes as strict RFC 8259 JSON using both Noesis's zero-`unsafe`
/// structural tape scanner ([`scan_json_structural_tape`]) and [`crate::mcp::json::parse_json`].
pub fn validate_json_bytes(bytes: &[u8]) -> Result<(JsonValue, JsonTapeSummary), HttpParseError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| HttpParseError::InvalidJsonBody(format!("invalid UTF-8 in JSON body: {e}")))?;
    let tape = scan_json_structural_tape(bytes);
    if tape.unclosed_string {
        return Err(HttpParseError::InvalidJsonBody(
            "unclosed string literal detected by JSON structural tape scanner".to_string(),
        ));
    }
    let val = parse_json(text).map_err(|e| HttpParseError::InvalidJsonBody(e.to_string()))?;
    Ok((val, tape))
}

// =============================================================================
// 2. Core HTTP/1.1 Types & Limits
// =============================================================================

/// Supported HTTP/1.1 request methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
    Delete,
    Head,
    Patch,
    Options,
}

impl HttpMethod {
    /// Parses an uppercase RFC 9110 method token.
    pub fn parse(token: &[u8]) -> Option<Self> {
        match token {
            b"GET" => Some(Self::Get),
            b"POST" => Some(Self::Post),
            b"PUT" => Some(Self::Put),
            b"DELETE" => Some(Self::Delete),
            b"HEAD" => Some(Self::Head),
            b"PATCH" => Some(Self::Patch),
            b"OPTIONS" => Some(Self::Options),
            _ => None,
        }
    }

    /// Canonical wire spelling of this HTTP method.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Delete => "DELETE",
            Self::Head => "HEAD",
            Self::Patch => "PATCH",
            Self::Options => "OPTIONS",
        }
    }
}

impl fmt::Display for HttpMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Supported HTTP wire versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HttpVersion {
    Http10,
    Http11,
}

impl HttpVersion {
    pub fn parse(token: &[u8]) -> Option<Self> {
        match token {
            b"HTTP/1.1" => Some(Self::Http11),
            b"HTTP/1.0" => Some(Self::Http10),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Http10 => "HTTP/1.0",
            Self::Http11 => "HTTP/1.1",
        }
    }
}

impl fmt::Display for HttpVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// HTTP status code and reason phrase pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HttpStatus {
    pub code: u16,
    pub reason: &'static str,
}

impl HttpStatus {
    pub const OK: Self = Self::new(200, "OK");
    pub const CREATED: Self = Self::new(201, "Created");
    pub const NO_CONTENT: Self = Self::new(204, "No Content");
    pub const NOT_MODIFIED: Self = Self::new(304, "Not Modified");
    pub const BAD_REQUEST: Self = Self::new(400, "Bad Request");
    pub const NOT_FOUND: Self = Self::new(404, "Not Found");
    pub const METHOD_NOT_ALLOWED: Self = Self::new(405, "Method Not Allowed");
    pub const PAYLOAD_TOO_LARGE: Self = Self::new(413, "Payload Too Large");
    pub const TOO_MANY_REQUESTS: Self = Self::new(429, "Too Many Requests");
    pub const HEADER_FIELDS_TOO_LARGE: Self = Self::new(431, "Request Header Fields Too Large");
    pub const INTERNAL_SERVER_ERROR: Self = Self::new(500, "Internal Server Error");

    pub const fn new(code: u16, reason: &'static str) -> Self {
        Self { code, reason }
    }

    pub const fn from_code(code: u16) -> Self {
        match code {
            200 => Self::OK,
            201 => Self::CREATED,
            204 => Self::NO_CONTENT,
            304 => Self::NOT_MODIFIED,
            400 => Self::BAD_REQUEST,
            404 => Self::NOT_FOUND,
            405 => Self::METHOD_NOT_ALLOWED,
            413 => Self::PAYLOAD_TOO_LARGE,
            429 => Self::TOO_MANY_REQUESTS,
            431 => Self::HEADER_FIELDS_TOO_LARGE,
            500 => Self::INTERNAL_SERVER_ERROR,
            _ => Self::new(code, "Unknown"),
        }
    }
}

/// Zero-copy borrowed HTTP header `(name, value)` pointing directly into the wire buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderView<'a> {
    pub name: &'a str,
    pub value: &'a str,
}

impl HeaderView<'_> {
    const EMPTY: Self = Self {
        name: "",
        value: "",
    };
}

/// Zero-copy borrowed query parameter `(key, value)` pointing directly into the request target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryParam<'a> {
    pub key: &'a str,
    pub value: &'a str,
}

/// Zero-copy iterator over `&`-delimited query parameters.
#[derive(Debug, Clone)]
pub struct QueryIter<'a> {
    rest: &'a str,
}

impl<'a> Iterator for QueryIter<'a> {
    type Item = QueryParam<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.rest.is_empty() {
                return None;
            }
            let pair = match self.rest.find('&') {
                Some(idx) => {
                    let p = &self.rest[..idx];
                    self.rest = &self.rest[idx + 1..];
                    p
                }
                None => {
                    let p = self.rest;
                    self.rest = "";
                    p
                }
            };
            if pair.is_empty() {
                continue;
            }
            return Some(match pair.find('=') {
                Some(eq) => QueryParam {
                    key: &pair[..eq],
                    value: &pair[eq + 1..],
                },
                None => QueryParam {
                    key: pair,
                    value: "",
                },
            });
        }
    }
}

/// Decodes `%XX` percent-encoding (and `+` as space when `plus_as_space` is true).
pub fn percent_decode(input: &str, plus_as_space: bool) -> Result<String, HttpParseError> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err(HttpParseError::BadRequest(
                        "truncated percent-encoding escape".to_string(),
                    ));
                }
                let hi = hex_nibble(bytes[i + 1]).ok_or_else(|| {
                    HttpParseError::BadRequest("invalid hex digit in percent-encoding".to_string())
                })?;
                let lo = hex_nibble(bytes[i + 2]).ok_or_else(|| {
                    HttpParseError::BadRequest("invalid hex digit in percent-encoding".to_string())
                })?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b'+' if plus_as_space => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|e| {
        HttpParseError::BadRequest(format!("invalid UTF-8 after percent-decoding: {e}"))
    })
}

/// Safety and framing limits enforced by the HTTP/1.1 parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpLimits {
    pub max_header_bytes: usize,
    pub max_headers: usize,
    pub max_body_bytes: usize,
}

impl Default for HttpLimits {
    fn default() -> Self {
        Self {
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_headers: MAX_INLINE_HEADERS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

/// Errors returned by HTTP/1.1 parsing and JSON validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpParseError {
    /// More bytes are required from the transport before the message is complete.
    Incomplete,
    /// RFC 9110 / 9112 syntax or framing error (`400 Bad Request`).
    BadRequest(String),
    /// Request body exceeds `HttpLimits::max_body_bytes` (`413 Payload Too Large`).
    PayloadTooLarge { size: usize, limit: usize },
    /// Header section size or header count exceeds limits (`431 Header Fields Too Large`).
    HeaderFieldsTooLarge { size: usize, limit: usize },
    /// Request body with `application/json` failed RFC 8259 / tape verification (`400`).
    InvalidJsonBody(String),
}

impl HttpParseError {
    /// Maps this error to its corresponding RFC 9110 HTTP status code (`400` / `413` / `431`).
    pub const fn status(&self) -> HttpStatus {
        match self {
            Self::Incomplete | Self::BadRequest(_) | Self::InvalidJsonBody(_) => {
                HttpStatus::BAD_REQUEST
            }
            Self::PayloadTooLarge { .. } => HttpStatus::PAYLOAD_TOO_LARGE,
            Self::HeaderFieldsTooLarge { .. } => HttpStatus::HEADER_FIELDS_TOO_LARGE,
        }
    }

    /// Numeric HTTP status code (`400`, `413`, or `431`).
    pub const fn status_code(&self) -> u16 {
        self.status().code
    }
}

impl fmt::Display for HttpParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete => f.write_str("incomplete HTTP message"),
            Self::BadRequest(msg) => write!(f, "400 Bad Request: {msg}"),
            Self::PayloadTooLarge { size, limit } => {
                write!(
                    f,
                    "413 Payload Too Large: body size {size} exceeds limit {limit}"
                )
            }
            Self::HeaderFieldsTooLarge { size, limit } => {
                write!(
                    f,
                    "431 Request Header Fields Too Large: {size} exceeds limit {limit}"
                )
            }
            Self::InvalidJsonBody(msg) => write!(f, "400 Bad Request (invalid JSON): {msg}"),
        }
    }
}

impl std::error::Error for HttpParseError {}

// =============================================================================
// 3. Zero-Copy HTTP/1.1 Request Parser & Chunked Transfer-Encoding Decoder
// =============================================================================

/// Zero-copy HTTP/1.1 request view borrowing directly from an [`OwnedBuf`] or byte slice.
///
/// Stores up to [`MAX_INLINE_HEADERS`] [`HeaderView`]s inline without heap allocation.
#[derive(Debug, Clone)]
pub struct HttpRequestView<'a> {
    method: HttpMethod,
    target: &'a str,
    path: &'a str,
    query: Option<&'a str>,
    version: HttpVersion,
    headers: [HeaderView<'a>; MAX_INLINE_HEADERS],
    header_count: usize,
    body: Cow<'a, [u8]>,
    chunked: bool,
}

impl<'a> HttpRequestView<'a> {
    pub const fn method(&self) -> HttpMethod {
        self.method
    }

    /// Full raw request-target (`path` + optional `?query`).
    pub const fn target(&self) -> &'a str {
        self.target
    }

    /// Path portion of the request-target before `?`.
    pub const fn path(&self) -> &'a str {
        self.path
    }

    /// Raw query string after `?`, if present.
    pub const fn query(&self) -> Option<&'a str> {
        self.query
    }

    pub const fn version(&self) -> HttpVersion {
        self.version
    }

    /// Slice of all parsed zero-copy request headers.
    pub fn headers(&self) -> &[HeaderView<'a>] {
        &self.headers[..self.header_count]
    }

    /// Case-insensitive ASCII lookup for the first header matching `name` (zero allocations).
    pub fn header(&self, name: &str) -> Option<&'a str> {
        self.headers()
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
            .map(|h| h.value)
    }

    /// Iterates over all values of headers matching `name` (case-insensitive).
    pub fn headers_named<'b>(&'b self, name: &'b str) -> impl Iterator<Item = &'a str> + 'b {
        self.headers()
            .iter()
            .filter(move |h| h.name.eq_ignore_ascii_case(name))
            .map(|h| h.value)
    }

    /// Zero-copy iterator over query string `key=value` parameters.
    pub fn query_params(&self) -> QueryIter<'a> {
        QueryIter {
            rest: self.query.unwrap_or(""),
        }
    }

    /// Zero-copy lookup of the first query parameter with exact key `key`.
    pub fn query_param(&self, key: &str) -> Option<&'a str> {
        self.query_params().find(|p| p.key == key).map(|p| p.value)
    }

    /// Request body bytes (borrowed directly from input buffer for non-chunked bodies).
    pub fn body(&self) -> &[u8] {
        self.body.as_ref()
    }

    /// Returns `true` if the body slice is borrowed directly from the input buffer without copy.
    pub fn is_body_zero_copy(&self) -> bool {
        matches!(self.body, Cow::Borrowed(_))
    }

    /// Returns `true` if the request was framed with `Transfer-Encoding: chunked`.
    pub const fn is_chunked(&self) -> bool {
        self.chunked
    }

    /// Returns `true` if the connection should remain open for HTTP/1.1 keep-alive reuse.
    pub fn keep_alive(&self) -> bool {
        let mut saw_close = false;
        let mut saw_keep_alive = false;
        for val in self.headers_named("connection") {
            for tok in val.split(',') {
                let t = tok.trim();
                if t.eq_ignore_ascii_case("close") {
                    saw_close = true;
                } else if t.eq_ignore_ascii_case("keep-alive") {
                    saw_keep_alive = true;
                }
            }
        }
        match self.version {
            HttpVersion::Http11 => !saw_close,
            HttpVersion::Http10 => saw_keep_alive && !saw_close,
        }
    }

    /// Returns `true` if `Content-Type` starts with `application/json` (case-insensitive).
    pub fn is_json_content_type(&self) -> bool {
        self.header("content-type").is_some_and(is_json_media_type)
    }

    /// Validates and parses the request body as strict RFC 8259 JSON via Noesis's zero-`unsafe`
    /// structural tape scanner + [`crate::mcp::json::parse_json`].
    pub fn validate_json_body(&self) -> Result<(JsonValue, JsonTapeSummary), HttpParseError> {
        validate_json_bytes(self.body())
    }

    /// Parses the request body as strict RFC 8259 [`JsonValue`].
    pub fn json(&self) -> Result<JsonValue, HttpParseError> {
        self.validate_json_body().map(|(v, _)| v)
    }
}

/// Result of parsing a single HTTP/1.1 request, including exact wire bytes consumed
/// for HTTP/1.1 pipelining.
#[derive(Debug, Clone)]
pub struct ParsedRequest<'a> {
    pub request: HttpRequestView<'a>,
    pub consumed: usize,
}

#[inline]
fn is_json_media_type(ct: &str) -> bool {
    let media = ct.split(';').next().unwrap_or("").trim();
    media.eq_ignore_ascii_case("application/json") || media.to_ascii_lowercase().ends_with("+json")
}

#[inline]
fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

#[inline]
fn is_valid_field_value_byte(b: u8) -> bool {
    b == b'\t' || (0x20..=0x7E).contains(&b) || b >= 0x80
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn find_crlf(haystack: &[u8]) -> Option<usize> {
    haystack.windows(2).position(|w| w == b"\r\n")
}

fn find_header_terminator(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn trim_ows(bytes: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = bytes.len();
    while start < end && matches!(bytes[start], b' ' | b'\t') {
        start += 1;
    }
    while end > start && matches!(bytes[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    &bytes[start..end]
}

/// Parses a single header block (`headers_raw`, excluding the trailing `\r\n\r\n`) into
/// `headers` with zero heap allocations.
fn parse_header_lines<'a>(
    mut rest: &'a [u8],
    limits: HttpLimits,
    headers: &mut [HeaderView<'a>; MAX_INLINE_HEADERS],
) -> Result<usize, HttpParseError> {
    let max_headers = limits.max_headers.min(MAX_INLINE_HEADERS);
    let mut count = 0usize;

    while !rest.is_empty() {
        let line_end = match find_crlf(rest) {
            Some(pos) => pos,
            None => rest.len(),
        };
        let line = &rest[..line_end];
        rest = if line_end + 2 <= rest.len() {
            &rest[line_end + 2..]
        } else {
            &[]
        };

        if line.is_empty() {
            continue;
        }
        if line.contains(&b'\r') || line.contains(&b'\n') {
            return Err(HttpParseError::BadRequest(
                "bare CR or LF inside header line".to_string(),
            ));
        }

        let Some(colon) = line.iter().position(|&b| b == b':') else {
            return Err(HttpParseError::BadRequest(
                "header line missing `:` separator".to_string(),
            ));
        };
        if colon == 0 {
            return Err(HttpParseError::BadRequest("empty header name".to_string()));
        }

        let name_bytes = &line[..colon];
        // RFC 9112 §5.1: No whitespace allowed before colon; every byte must be a valid tchar.
        if !name_bytes.iter().all(|&b| is_http_tchar(b)) {
            return Err(HttpParseError::BadRequest(
                "invalid character or whitespace in header name".to_string(),
            ));
        }

        let val_bytes = trim_ows(&line[colon + 1..]);
        if !val_bytes.iter().all(|&b| is_valid_field_value_byte(b)) {
            return Err(HttpParseError::BadRequest(
                "invalid control character in header value".to_string(),
            ));
        }

        if count >= max_headers {
            return Err(HttpParseError::HeaderFieldsTooLarge {
                size: count + 1,
                limit: max_headers,
            });
        }

        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| HttpParseError::BadRequest("non-UTF-8 HTTP header name".to_string()))?;
        let value = std::str::from_utf8(val_bytes)
            .map_err(|_| HttpParseError::BadRequest("non-UTF-8 HTTP header value".to_string()))?;

        headers[count] = HeaderView { name, value };
        count += 1;
    }

    Ok(count)
}

fn parse_chunk_size_line(line: &[u8]) -> Result<usize, HttpParseError> {
    if line.is_empty() || line.contains(&b'\r') || line.contains(&b'\n') {
        return Err(HttpParseError::BadRequest(
            "malformed chunk size line".to_string(),
        ));
    }
    // Optional chunk extension begins at `;`.
    let size_part = match line.iter().position(|&b| b == b';') {
        Some(semi) => trim_ows(&line[..semi]),
        None => trim_ows(line),
    };
    if size_part.is_empty() {
        return Err(HttpParseError::BadRequest("empty chunk size".to_string()));
    }
    let mut size: usize = 0;
    for &b in size_part {
        let digit = hex_nibble(b)
            .ok_or_else(|| HttpParseError::BadRequest("non-hex digit in chunk size".to_string()))?;
        size = size
            .checked_mul(16)
            .and_then(|v| v.checked_add(usize::from(digit)))
            .ok_or_else(|| HttpParseError::BadRequest("chunk size overflow".to_string()))?;
    }
    Ok(size)
}

/// Scans optional RFC 9112 §7.1.2 trailer headers following the `0\r\n` last chunk.
fn skip_chunked_trailers(buf: &[u8], mut cursor: usize) -> Result<usize, HttpParseError> {
    loop {
        if cursor >= buf.len() {
            return Err(HttpParseError::Incomplete);
        }
        let Some(rel_crlf) = find_crlf(&buf[cursor..]) else {
            return Err(HttpParseError::Incomplete);
        };
        if rel_crlf == 0 {
            return Ok(cursor + 2);
        }
        let trailer_line = &buf[cursor..cursor + rel_crlf];
        if !trailer_line.contains(&b':') {
            return Err(HttpParseError::BadRequest(
                "malformed chunked trailer header".to_string(),
            ));
        }
        cursor += rel_crlf + 2;
    }
}

/// Decodes an HTTP/1.1 `Transfer-Encoding: chunked` body from `wire`, returning
/// `(decoded_bytes, total_wire_bytes_consumed)`.
pub fn decode_chunked(
    wire: &[u8],
    max_body_bytes: usize,
) -> Result<(Vec<u8>, usize), HttpParseError> {
    let mut out = Vec::new();
    let mut cursor = 0usize;

    loop {
        let Some(rel_crlf) = find_crlf(&wire[cursor..]) else {
            return Err(HttpParseError::Incomplete);
        };
        let chunk_size = parse_chunk_size_line(&wire[cursor..cursor + rel_crlf])?;
        cursor += rel_crlf + 2;

        if chunk_size == 0 {
            let end = skip_chunked_trailers(wire, cursor)?;
            return Ok((out, end));
        }

        let new_total =
            out.len()
                .checked_add(chunk_size)
                .ok_or(HttpParseError::PayloadTooLarge {
                    size: usize::MAX,
                    limit: max_body_bytes,
                })?;
        if new_total > max_body_bytes {
            return Err(HttpParseError::PayloadTooLarge {
                size: new_total,
                limit: max_body_bytes,
            });
        }

        let needed = cursor
            .checked_add(chunk_size)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| HttpParseError::BadRequest("chunk offset overflow".to_string()))?;
        if wire.len() < needed {
            return Err(HttpParseError::Incomplete);
        }

        out.extend_from_slice(&wire[cursor..cursor + chunk_size]);
        cursor += chunk_size;

        if &wire[cursor..cursor + 2] != b"\r\n" {
            return Err(HttpParseError::BadRequest(
                "missing CRLF after chunk data".to_string(),
            ));
        }
        cursor += 2;
    }
}

/// Zero-allocation in-place decoder for HTTP/1.1 `Transfer-Encoding: chunked` directly inside
/// a mutable slice (such as an [`OwnedBuf`]).
///
/// Overwrites the prefix `wire[0..decoded_len]` with the decoded body and returns
/// `(decoded_len, total_wire_bytes_consumed)`.
pub fn decode_chunked_in_place(
    wire: &mut [u8],
    max_body_bytes: usize,
) -> Result<(usize, usize), HttpParseError> {
    let mut read_cursor = 0usize;
    let mut write_cursor = 0usize;

    loop {
        let Some(rel_crlf) = find_crlf(&wire[read_cursor..]) else {
            return Err(HttpParseError::Incomplete);
        };
        let chunk_size = parse_chunk_size_line(&wire[read_cursor..read_cursor + rel_crlf])?;
        read_cursor += rel_crlf + 2;

        if chunk_size == 0 {
            let end = skip_chunked_trailers(wire, read_cursor)?;
            return Ok((write_cursor, end));
        }

        let new_total =
            write_cursor
                .checked_add(chunk_size)
                .ok_or(HttpParseError::PayloadTooLarge {
                    size: usize::MAX,
                    limit: max_body_bytes,
                })?;
        if new_total > max_body_bytes {
            return Err(HttpParseError::PayloadTooLarge {
                size: new_total,
                limit: max_body_bytes,
            });
        }

        let needed = read_cursor
            .checked_add(chunk_size)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| HttpParseError::BadRequest("chunk offset overflow".to_string()))?;
        if wire.len() < needed {
            return Err(HttpParseError::Incomplete);
        }
        if &wire[read_cursor + chunk_size..read_cursor + chunk_size + 2] != b"\r\n" {
            return Err(HttpParseError::BadRequest(
                "missing CRLF after chunk data".to_string(),
            ));
        }

        wire.copy_within(read_cursor..read_cursor + chunk_size, write_cursor);
        write_cursor += chunk_size;
        read_cursor += chunk_size + 2;
    }
}

/// Parses an HTTP/1.1 (or HTTP/1.0) request directly from `buf` with zero per-header
/// `String` allocations.
pub fn parse_request<'a>(
    buf: &'a [u8],
    limits: HttpLimits,
) -> Result<ParsedRequest<'a>, HttpParseError> {
    if buf.is_empty() {
        return Err(HttpParseError::Incomplete);
    }

    let Some(header_delim) = find_header_terminator(buf) else {
        if buf.len() > limits.max_header_bytes {
            return Err(HttpParseError::HeaderFieldsTooLarge {
                size: buf.len(),
                limit: limits.max_header_bytes,
            });
        }
        return Err(HttpParseError::Incomplete);
    };

    let header_total = header_delim + 4;
    if header_total > limits.max_header_bytes {
        return Err(HttpParseError::HeaderFieldsTooLarge {
            size: header_total,
            limit: limits.max_header_bytes,
        });
    }

    let head_bytes = &buf[..header_delim];
    let (req_line, headers_block) = match find_crlf(head_bytes) {
        Some(pos) => (&head_bytes[..pos], &head_bytes[pos + 2..]),
        None => (head_bytes, &[][..]),
    };

    // Parse request line: `<METHOD> <SP> <TARGET> <SP> <VERSION>`
    if req_line.contains(&b'\r') || req_line.contains(&b'\n') {
        return Err(HttpParseError::BadRequest(
            "bare CR or LF in request line".to_string(),
        ));
    }
    let Some(sp1) = req_line.iter().position(|&b| b == b' ') else {
        return Err(HttpParseError::BadRequest(
            "request line missing SP after method".to_string(),
        ));
    };
    let rest_after_method = &req_line[sp1 + 1..];
    let Some(sp2_rel) = rest_after_method.iter().position(|&b| b == b' ') else {
        return Err(HttpParseError::BadRequest(
            "request line missing SP before HTTP version".to_string(),
        ));
    };
    let method_bytes = &req_line[..sp1];
    let target_bytes = &rest_after_method[..sp2_rel];
    let version_bytes = &rest_after_method[sp2_rel + 1..];

    if version_bytes.contains(&b' ') {
        return Err(HttpParseError::BadRequest(
            "unexpected extra whitespace in request line".to_string(),
        ));
    }

    let method = HttpMethod::parse(method_bytes).ok_or_else(|| {
        HttpParseError::BadRequest(format!(
            "invalid or unsupported HTTP method `{}`",
            String::from_utf8_lossy(method_bytes)
        ))
    })?;

    if target_bytes.is_empty() || !target_bytes.iter().all(|&b| (0x21..=0x7E).contains(&b)) {
        return Err(HttpParseError::BadRequest(
            "invalid or empty request target".to_string(),
        ));
    }
    let target = std::str::from_utf8(target_bytes)
        .map_err(|_| HttpParseError::BadRequest("non-UTF-8 request target".to_string()))?;
    if !target.starts_with('/') && target != "*" {
        return Err(HttpParseError::BadRequest(format!(
            "request target `{target}` must be origin-form starting with `/`"
        )));
    }

    let version = HttpVersion::parse(version_bytes).ok_or_else(|| {
        HttpParseError::BadRequest(format!(
            "invalid HTTP version `{}`",
            String::from_utf8_lossy(version_bytes)
        ))
    })?;

    let mut headers = [HeaderView::EMPTY; MAX_INLINE_HEADERS];
    let header_count = parse_header_lines(headers_block, limits, &mut headers)?;

    // Validate RFC 9112 framing headers: Host, Content-Length, Transfer-Encoding.
    let mut host_count = 0usize;
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    for h in &headers[..header_count] {
        if h.name.eq_ignore_ascii_case("host") {
            host_count += 1;
            if h.value.is_empty() || h.value.bytes().any(|b| b.is_ascii_whitespace()) {
                return Err(HttpParseError::BadRequest(
                    "invalid Host header value".to_string(),
                ));
            }
        } else if h.name.eq_ignore_ascii_case("content-length") {
            if h.value.is_empty() || !h.value.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HttpParseError::BadRequest(format!(
                    "invalid Content-Length `{}`",
                    h.value
                )));
            }
            let parsed_len = h.value.parse::<usize>().map_err(|_| {
                HttpParseError::BadRequest(format!("Content-Length overflow `{}`", h.value))
            })?;
            if let Some(prev) = content_length {
                if prev != parsed_len {
                    return Err(HttpParseError::BadRequest(
                        "conflicting duplicate Content-Length headers".to_string(),
                    ));
                }
            }
            content_length = Some(parsed_len);
        } else if h.name.eq_ignore_ascii_case("transfer-encoding") {
            if h.value.eq_ignore_ascii_case("chunked") {
                is_chunked = true;
            } else {
                return Err(HttpParseError::BadRequest(format!(
                    "unsupported Transfer-Encoding `{}`",
                    h.value
                )));
            }
        }
    }

    if version == HttpVersion::Http11 && host_count != 1 {
        return Err(HttpParseError::BadRequest(if host_count == 0 {
            "HTTP/1.1 request missing required Host header".to_string()
        } else {
            "HTTP/1.1 request contains duplicate Host headers".to_string()
        }));
    }

    if is_chunked && content_length.is_some() {
        return Err(HttpParseError::BadRequest(
            "request cannot specify both Transfer-Encoding and Content-Length".to_string(),
        ));
    }

    let body_start = header_total;
    let (body, consumed) = if is_chunked {
        let (decoded, chunk_wire_len) = decode_chunked(&buf[body_start..], limits.max_body_bytes)?;
        (Cow::Owned(decoded), body_start + chunk_wire_len)
    } else if let Some(cl) = content_length {
        if cl > limits.max_body_bytes {
            return Err(HttpParseError::PayloadTooLarge {
                size: cl,
                limit: limits.max_body_bytes,
            });
        }
        let body_end = body_start
            .checked_add(cl)
            .ok_or(HttpParseError::PayloadTooLarge {
                size: cl,
                limit: limits.max_body_bytes,
            })?;
        if buf.len() < body_end {
            return Err(HttpParseError::Incomplete);
        }
        (Cow::Borrowed(&buf[body_start..body_end]), body_end)
    } else {
        (Cow::Borrowed(&buf[body_start..body_start]), body_start)
    };

    let (path, query) = match target.find('?') {
        Some(q) => (&target[..q], Some(&target[q + 1..])),
        None => (target, None),
    };

    Ok(ParsedRequest {
        request: HttpRequestView {
            method,
            target,
            path,
            query,
            version,
            headers,
            header_count,
            body,
            chunked: is_chunked,
        },
        consumed,
    })
}

/// Convenience wrapper parsing an [`HttpRequestView`] directly from an [`OwnedBuf`].
pub fn parse_request_owned<'a>(
    buf: &'a OwnedBuf,
    limits: HttpLimits,
) -> Result<ParsedRequest<'a>, HttpParseError> {
    parse_request(buf.as_slice(), limits)
}

// =============================================================================
// 4. Zero-Copy HTTP/1.1 Response Representation & Direct OwnedBuf Writer
// =============================================================================

/// HTTP/1.1 response constructed by route handlers and serialized directly into an [`OwnedBuf`].
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: HttpStatus,
    pub headers: Vec<(Cow<'static, str>, Cow<'static, str>)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn new(status: HttpStatus) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    pub fn ok(body: impl Into<Vec<u8>>) -> Self {
        Self {
            status: HttpStatus::OK,
            headers: vec![(
                Cow::Borrowed("Content-Type"),
                Cow::Borrowed("text/plain; charset=utf-8"),
            )],
            body: body.into(),
        }
    }

    pub fn text(status: HttpStatus, body: impl Into<String>) -> Self {
        Self {
            status,
            headers: vec![(
                Cow::Borrowed("Content-Type"),
                Cow::Borrowed("text/plain; charset=utf-8"),
            )],
            body: body.into().into_bytes(),
        }
    }

    pub fn json_raw(status: HttpStatus, json_body: impl Into<String>) -> Self {
        Self {
            status,
            headers: vec![(
                Cow::Borrowed("Content-Type"),
                Cow::Borrowed("application/json"),
            )],
            body: json_body.into().into_bytes(),
        }
    }

    pub fn json_value(status: HttpStatus, value: &JsonValue) -> Self {
        Self::json_raw(status, value.to_json_string())
    }

    pub fn not_found(path: &str) -> Self {
        let val = JsonValue::object([
            ("error", JsonValue::from("not_found")),
            ("path", JsonValue::from(path)),
        ]);
        Self::json_value(HttpStatus::NOT_FOUND, &val)
    }

    pub fn bad_request(message: &str) -> Self {
        let val = JsonValue::object([
            ("error", JsonValue::from("bad_request")),
            ("message", JsonValue::from(message)),
        ]);
        Self::json_value(HttpStatus::BAD_REQUEST, &val)
    }

    pub fn error(status: HttpStatus, message: &str) -> Self {
        let val = JsonValue::object([
            ("error", JsonValue::from(status.reason)),
            ("status", JsonValue::from(i64::from(status.code))),
            ("message", JsonValue::from(message)),
        ]);
        Self::json_value(status, &val)
    }

    pub fn with_header(
        mut self,
        name: impl Into<Cow<'static, str>>,
        value: impl Into<Cow<'static, str>>,
    ) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn with_body(mut self, body: impl Into<Vec<u8>>) -> Self {
        self.body = body.into();
        self
    }
}

/// Formats an unsigned integer into a stack byte buffer without heap allocation.
fn format_usize_stack(mut val: usize, dst: &mut [u8; 24]) -> &[u8] {
    if val == 0 {
        dst[23] = b'0';
        return &dst[23..];
    }
    let mut i = 24;
    while val > 0 {
        i -= 1;
        dst[i] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    &dst[i..]
}

/// Streaming zero-allocation HTTP/1.1 response serializer writing directly into an [`OwnedBuf`].
pub struct HttpResponseWriter<'a> {
    buf: &'a mut OwnedBuf,
}

impl<'a> HttpResponseWriter<'a> {
    /// Clears `buf` and prepares to write a fresh HTTP/1.1 response directly into it.
    pub fn new(buf: &'a mut OwnedBuf) -> Self {
        buf.clear();
        Self { buf }
    }

    /// Writes `HTTP/1.1 <code> <reason>\r\n`.
    pub fn write_status(&mut self, status: HttpStatus) -> io::Result<&mut Self> {
        let mut num = [0u8; 24];
        self.buf.append_bytes(b"HTTP/1.1 ")?;
        self.buf
            .append_bytes(format_usize_stack(usize::from(status.code), &mut num))?;
        self.buf.append_bytes(b" ")?;
        self.buf.append_bytes(status.reason.as_bytes())?;
        self.buf.append_bytes(b"\r\n")?;
        Ok(self)
    }

    /// Writes `<name>: <value>\r\n`.
    pub fn write_header(&mut self, name: &str, value: &str) -> io::Result<&mut Self> {
        self.buf.append_bytes(name.as_bytes())?;
        self.buf.append_bytes(b": ")?;
        self.buf.append_bytes(value.as_bytes())?;
        self.buf.append_bytes(b"\r\n")?;
        Ok(self)
    }

    /// Writes `Content-Length: <len>\r\n` using stack decimal formatting (zero allocs).
    pub fn write_content_length(&mut self, len: usize) -> io::Result<&mut Self> {
        let mut num = [0u8; 24];
        self.buf.append_bytes(b"Content-Length: ")?;
        self.buf.append_bytes(format_usize_stack(len, &mut num))?;
        self.buf.append_bytes(b"\r\n")?;
        Ok(self)
    }

    /// Ends the header block (`\r\n`) and appends `body`, returning total bytes written.
    pub fn finish_with_body(&mut self, body: &[u8]) -> io::Result<usize> {
        self.buf.append_bytes(b"\r\n")?;
        if !body.is_empty() {
            self.buf.append_bytes(body)?;
        }
        Ok(self.buf.len())
    }
}

/// Serializes `resp` directly into `buf` with zero intermediate heap allocations, preserving
/// `buf.raw_addr()` and `buf.token_id()`.
///
/// Automatically emits `Content-Length` and `Connection: keep-alive` / `close` unless
/// explicitly supplied in `resp.headers`. When `is_head` is `true`, preserves accurate
/// `Content-Length` while omitting body bytes per RFC 9110 §9.3.2.
pub fn write_response_into_buf(
    resp: &HttpResponse,
    keep_alive: bool,
    is_head: bool,
    buf: &mut OwnedBuf,
) -> io::Result<usize> {
    let mut writer = HttpResponseWriter::new(buf);
    writer.write_status(resp.status)?;

    let mut has_content_length = false;
    let mut has_connection = false;
    for (name, value) in &resp.headers {
        if name.eq_ignore_ascii_case("content-length") {
            has_content_length = true;
        } else if name.eq_ignore_ascii_case("connection") {
            has_connection = true;
        }
        writer.write_header(name, value)?;
    }
    if !has_content_length {
        writer.write_content_length(resp.body.len())?;
    }
    if !has_connection {
        writer.write_header(
            "Connection",
            if keep_alive { "keep-alive" } else { "close" },
        )?;
    }

    let wire_body = if is_head {
        &[][..]
    } else {
        resp.body.as_slice()
    };
    writer.finish_with_body(wire_body)
}

// =============================================================================
// 5. Zero-Copy HTTP/1.1 Response Parser (for HttpClient)
// =============================================================================

/// Zero-copy view of a parsed HTTP/1.1 response.
#[derive(Debug, Clone)]
pub struct HttpResponseView<'a> {
    pub version: HttpVersion,
    pub status: u16,
    pub reason: &'a str,
    headers: [HeaderView<'a>; MAX_INLINE_HEADERS],
    header_count: usize,
    body: Cow<'a, [u8]>,
}

impl<'a> HttpResponseView<'a> {
    pub fn headers(&self) -> &[HeaderView<'a>] {
        &self.headers[..self.header_count]
    }

    pub fn header(&self, name: &str) -> Option<&'a str> {
        self.headers()
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
            .map(|h| h.value)
    }

    pub fn body(&self) -> &[u8] {
        self.body.as_ref()
    }

    pub fn keep_alive(&self) -> bool {
        let mut saw_close = false;
        let mut saw_keep_alive = false;
        for h in self.headers() {
            if h.name.eq_ignore_ascii_case("connection") {
                for tok in h.value.split(',') {
                    let t = tok.trim();
                    if t.eq_ignore_ascii_case("close") {
                        saw_close = true;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        saw_keep_alive = true;
                    }
                }
            }
        }
        match self.version {
            HttpVersion::Http11 => !saw_close,
            HttpVersion::Http10 => saw_keep_alive && !saw_close,
        }
    }
}

/// Parsed HTTP/1.1 response along with exact wire bytes consumed.
#[derive(Debug, Clone)]
pub struct ParsedResponse<'a> {
    pub response: HttpResponseView<'a>,
    pub consumed: usize,
}

/// Parses an HTTP/1.1 response from `buf`.
pub fn parse_response<'a>(
    buf: &'a [u8],
    is_head: bool,
    limits: HttpLimits,
) -> Result<ParsedResponse<'a>, HttpParseError> {
    if buf.is_empty() {
        return Err(HttpParseError::Incomplete);
    }
    let Some(header_delim) = find_header_terminator(buf) else {
        if buf.len() > limits.max_header_bytes {
            return Err(HttpParseError::HeaderFieldsTooLarge {
                size: buf.len(),
                limit: limits.max_header_bytes,
            });
        }
        return Err(HttpParseError::Incomplete);
    };
    let header_total = header_delim + 4;
    if header_total > limits.max_header_bytes {
        return Err(HttpParseError::HeaderFieldsTooLarge {
            size: header_total,
            limit: limits.max_header_bytes,
        });
    }

    let head_bytes = &buf[..header_delim];
    let (status_line, headers_block) = match find_crlf(head_bytes) {
        Some(pos) => (&head_bytes[..pos], &head_bytes[pos + 2..]),
        None => (head_bytes, &[][..]),
    };

    let Some(sp1) = status_line.iter().position(|&b| b == b' ') else {
        return Err(HttpParseError::BadRequest(
            "malformed HTTP response status line".to_string(),
        ));
    };
    let version = HttpVersion::parse(&status_line[..sp1]).ok_or_else(|| {
        HttpParseError::BadRequest("invalid HTTP version in response".to_string())
    })?;
    let after_ver = &status_line[sp1 + 1..];
    let (code_bytes, reason_bytes) = match after_ver.iter().position(|&b| b == b' ') {
        Some(sp2) => (&after_ver[..sp2], &after_ver[sp2 + 1..]),
        None => (after_ver, &[][..]),
    };
    if code_bytes.len() != 3 || !code_bytes.iter().all(|b| b.is_ascii_digit()) {
        return Err(HttpParseError::BadRequest(
            "invalid 3-digit HTTP status code".to_string(),
        ));
    }
    let status = std::str::from_utf8(code_bytes)
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| HttpParseError::BadRequest("invalid HTTP status code".to_string()))?;
    let reason = std::str::from_utf8(reason_bytes)
        .map_err(|_| HttpParseError::BadRequest("non-UTF-8 response reason phrase".to_string()))?;

    let mut headers = [HeaderView::EMPTY; MAX_INLINE_HEADERS];
    let header_count = parse_header_lines(headers_block, limits, &mut headers)?;

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for h in &headers[..header_count] {
        if h.name.eq_ignore_ascii_case("content-length") {
            content_length = Some(h.value.parse::<usize>().map_err(|_| {
                HttpParseError::BadRequest("invalid response Content-Length".to_string())
            })?);
        } else if h.name.eq_ignore_ascii_case("transfer-encoding")
            && h.value.eq_ignore_ascii_case("chunked")
        {
            is_chunked = true;
        }
    }

    let body_start = header_total;
    let (body, consumed) =
        if is_head || status == 204 || status == 304 || (100..200).contains(&status) {
            (Cow::Borrowed(&buf[body_start..body_start]), body_start)
        } else if is_chunked {
            let (decoded, wire_len) = decode_chunked(&buf[body_start..], limits.max_body_bytes)?;
            (Cow::Owned(decoded), body_start + wire_len)
        } else if let Some(cl) = content_length {
            if cl > limits.max_body_bytes {
                return Err(HttpParseError::PayloadTooLarge {
                    size: cl,
                    limit: limits.max_body_bytes,
                });
            }
            let body_end = body_start
                .checked_add(cl)
                .ok_or(HttpParseError::PayloadTooLarge {
                    size: cl,
                    limit: limits.max_body_bytes,
                })?;
            if buf.len() < body_end {
                return Err(HttpParseError::Incomplete);
            }
            (Cow::Borrowed(&buf[body_start..body_end]), body_end)
        } else {
            (Cow::Borrowed(&buf[body_start..body_start]), body_start)
        };

    Ok(ParsedResponse {
        response: HttpResponseView {
            version,
            status,
            reason,
            headers,
            header_count,
            body,
        },
        consumed,
    })
}

// =============================================================================
// 6. Live Loopback HttpRouter & HttpServer (CompletionRing + OwnedBuf)
// =============================================================================

type RouteHandler = Box<dyn Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static>;

struct RouteEntry {
    method: HttpMethod,
    path: String,
    handler: RouteHandler,
}

/// HTTP/1.1 method + path router for [`HttpServer`].
#[derive(Default)]
pub struct HttpRouter {
    routes: Vec<RouteEntry>,
    fallback: Option<RouteHandler>,
}

impl HttpRouter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn route<F>(mut self, method: HttpMethod, path: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static,
    {
        self.routes.push(RouteEntry {
            method,
            path: path.into(),
            handler: Box::new(handler),
        });
        self
    }

    pub fn get<F>(self, path: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static,
    {
        self.route(HttpMethod::Get, path, handler)
    }

    pub fn post<F>(self, path: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static,
    {
        self.route(HttpMethod::Post, path, handler)
    }

    pub fn put<F>(self, path: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static,
    {
        self.route(HttpMethod::Put, path, handler)
    }

    pub fn delete<F>(self, path: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static,
    {
        self.route(HttpMethod::Delete, path, handler)
    }

    pub fn head<F>(self, path: impl Into<String>, handler: F) -> Self
    where
        F: Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static,
    {
        self.route(HttpMethod::Head, path, handler)
    }

    /// Registers a catch-all fallback handler invoked when no exact route matches.
    pub fn fallback<F>(mut self, handler: F) -> Self
    where
        F: Fn(&HttpRequestView<'_>) -> HttpResponse + Send + Sync + 'static,
    {
        self.fallback = Some(Box::new(handler));
        self
    }

    /// Dispatches `req` against registered routes, invoking any registered fallback
    /// handler on miss or returning `404` / `405`.
    pub fn dispatch(&self, req: &HttpRequestView<'_>) -> HttpResponse {
        let mut path_matched = false;
        for entry in &self.routes {
            if entry.path == req.path() {
                path_matched = true;
                // Automatically serve HEAD via registered GET handler if no explicit HEAD exists.
                if entry.method == req.method() {
                    return (entry.handler)(req);
                }
            }
        }
        if req.method() == HttpMethod::Head {
            for entry in &self.routes {
                if entry.path == req.path() && entry.method == HttpMethod::Get {
                    return (entry.handler)(req);
                }
            }
        }
        if path_matched {
            HttpResponse::error(HttpStatus::METHOD_NOT_ALLOWED, "method not allowed")
        } else if let Some(fb) = &self.fallback {
            (fb)(req)
        } else {
            HttpResponse::not_found(req.path())
        }
    }
}

/// Configuration for [`HttpServer`].
#[derive(Debug, Clone, Copy)]
pub struct HttpServerConfig {
    pub limits: HttpLimits,
    /// When `true` (default), requests declaring `Content-Type: application/json` are
    /// automatically validated via Noesis's zero-`unsafe` JSON verifier before dispatch.
    pub validate_json_bodies: bool,
    /// Initial per-connection reusable rx/tx [`OwnedBuf`] size.
    pub initial_buf_size: usize,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            limits: HttpLimits::default(),
            validate_json_bodies: true,
            initial_buf_size: 16 * 1024,
        }
    }
}

/// Live HTTP/1.1 server built over [`AsyncTcpListener`], [`CompletionRing`], and
/// reusable [`OwnedBuf`]s.
pub struct HttpServer {
    listener: AsyncTcpListener,
    router: Arc<HttpRouter>,
    config: HttpServerConfig,
}

impl HttpServer {
    /// Binds a loopback HTTP/1.1 server on `127.0.0.1:port` (`0` = ephemeral port).
    pub fn bind_loopback(port: u16, router: HttpRouter) -> io::Result<Self> {
        Self::with_config(port, router, HttpServerConfig::default())
    }

    /// Binds a loopback HTTP/1.1 server with custom limits and configuration.
    pub fn with_config(
        port: u16,
        router: HttpRouter,
        config: HttpServerConfig,
    ) -> io::Result<Self> {
        let listener = AsyncTcpListener::bind_loopback(port)?;
        Ok(Self {
            listener,
            router: Arc::new(router),
            config,
        })
    }

    /// Binds an HTTP/1.1 server on an explicit IPv4 socket address (`0.0.0.0:port`, `127.0.0.1:0`, etc.).
    pub fn bind_addr(
        addr: SocketAddrV4,
        router: HttpRouter,
        config: HttpServerConfig,
    ) -> io::Result<Self> {
        let listener = AsyncTcpListener::bind_addr(addr)?;
        Ok(Self {
            listener,
            router: Arc::new(router),
            config,
        })
    }

    pub fn port(&self) -> u16 {
        self.listener.port()
    }

    pub fn local_addr(&self) -> SocketAddrV4 {
        self.listener.local_addr()
    }

    /// Spawns the completion-ring accept loop and returns a handle for telemetry and
    /// graceful shutdown.
    pub fn start(self) -> io::Result<HttpServerHandle> {
        let port = self.listener.port();
        let (shutdown_rfd, shutdown_wfd) = pipe_nonblock()?;
        let shutdown_rfd = Arc::new(shutdown_rfd);
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let requests_served = Arc::new(AtomicU64::new(0));
        let connections_accepted = Arc::new(AtomicU64::new(0));
        let active_connections = Arc::new(AtomicUsize::new(0));

        let listener = self.listener;
        let router = self.router;
        let config = self.config;
        let shutdown_for_accept = Arc::clone(&shutdown_flag);
        let rfd_for_accept = Arc::clone(&shutdown_rfd);
        let reqs_for_accept = Arc::clone(&requests_served);
        let conns_for_accept = Arc::clone(&connections_accepted);
        let active_for_accept = Arc::clone(&active_connections);

        let accept_thread = thread::Builder::new()
            .name(format!("noesis-http-accept-{port}"))
            .spawn(move || {
                let Ok(mut ring) = CompletionRing::new(32) else {
                    return;
                };
                let mut workers: Vec<JoinHandle<()>> = Vec::new();

                while !shutdown_for_accept.load(Ordering::Acquire) {
                    let stream = match listener.accept_on(&mut ring) {
                        Ok(s) => s,
                        Err(_) => {
                            if shutdown_for_accept.load(Ordering::Acquire) {
                                break;
                            }
                            continue;
                        }
                    };
                    if shutdown_for_accept.load(Ordering::Acquire) {
                        // Drop the self-connect wake socket and exit cleanly.
                        drop(stream);
                        break;
                    }

                    // Reap already-finished worker threads so memory stays bounded.
                    workers.retain(|h| !h.is_finished());

                    conns_for_accept.fetch_add(1, Ordering::Release);
                    active_for_accept.fetch_add(1, Ordering::Relaxed);

                    let router_c = Arc::clone(&router);
                    let shutdown_c = Arc::clone(&shutdown_for_accept);
                    let wake_rfd = Arc::clone(&rfd_for_accept);
                    let reqs_c = Arc::clone(&reqs_for_accept);
                    let active_c = Arc::clone(&active_for_accept);

                    if let Ok(handle) = thread::Builder::new()
                        .name(format!("noesis-http-conn-{port}"))
                        .spawn(move || {
                            serve_connection(
                                stream,
                                &router_c,
                                config,
                                &shutdown_c,
                                &wake_rfd,
                                &reqs_c,
                            );
                            active_c.fetch_sub(1, Ordering::Relaxed);
                        })
                    {
                        workers.push(handle);
                    } else {
                        active_for_accept.fetch_sub(1, Ordering::Relaxed);
                    }
                }

                for w in workers {
                    let _ = w.join();
                }
            })?;

        Ok(HttpServerHandle {
            port,
            shutdown_flag,
            shutdown_wfd: Mutex::new(Some(shutdown_wfd)),
            requests_served,
            connections_accepted,
            active_connections,
            accept_thread: Some(accept_thread),
        })
    }
}

fn serve_connection(
    stream: AsyncTcpStream,
    router: &HttpRouter,
    config: HttpServerConfig,
    shutdown: &AtomicBool,
    wake_rfd: &OwnedFd,
    requests_served: &AtomicU64,
) {
    let Ok(mut ring) = CompletionRing::new(16) else {
        return;
    };
    let initial_cap = config
        .initial_buf_size
        .max(config.limits.max_header_bytes.min(64 * 1024))
        .max(4096);
    let max_rx_cap = config
        .limits
        .max_header_bytes
        .saturating_add(config.limits.max_body_bytes)
        .saturating_add(4096);

    let mut rx_buf = OwnedBuf::new(initial_cap);
    let mut read_chunk = OwnedBuf::new(initial_cap.min(64 * 1024));
    let mut tx_buf = OwnedBuf::new(initial_cap);
    let mut valid_start = 0usize;
    let mut valid_end = 0usize;

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        // First try parsing any already-buffered bytes (supports pipelining seamlessly).
        if valid_start < valid_end {
            let slice = &rx_buf.as_full_slice()[valid_start..valid_end];
            match parse_request(slice, config.limits) {
                Ok(parsed) => {
                    let req = &parsed.request;
                    let keep_alive = req.keep_alive() && !shutdown.load(Ordering::Acquire);
                    let is_head = req.method() == HttpMethod::Head;

                    let resp = if config.validate_json_bodies
                        && req.is_json_content_type()
                        && !req.body().is_empty()
                    {
                        match req.validate_json_body() {
                            Ok(_) => router.dispatch(req),
                            Err(err) => HttpResponse::bad_request(&err.to_string()),
                        }
                    } else {
                        router.dispatch(req)
                    };

                    let needed_tx = resp.body.len() + 512 + resp.headers.len() * 64;
                    if needed_tx > tx_buf.capacity() {
                        tx_buf = OwnedBuf::new(needed_tx);
                    }
                    if write_response_into_buf(&resp, keep_alive, is_head, &mut tx_buf).is_err() {
                        break;
                    }
                    // Publish before writing to the socket so a client that has already read
                    // the response observes the updated counter without a scheduling race.
                    requests_served.fetch_add(1, Ordering::Release);
                    match stream.write_all_owned(&mut ring, tx_buf) {
                        Ok(returned) => tx_buf = returned,
                        Err(_) => break,
                    }

                    valid_start += parsed.consumed;
                    if valid_start == valid_end {
                        valid_start = 0;
                        valid_end = 0;
                    }
                    if !keep_alive {
                        break;
                    }
                    continue;
                }
                Err(HttpParseError::Incomplete) => {
                    // Need more bytes from socket; fall through to read below.
                }
                Err(err) => {
                    let resp = HttpResponse::error(err.status(), &err.to_string());
                    let needed_tx = resp.body.len() + 512;
                    if needed_tx > tx_buf.capacity() {
                        tx_buf = OwnedBuf::new(needed_tx);
                    }
                    if write_response_into_buf(&resp, false, false, &mut tx_buf).is_ok() {
                        let _ = stream.write_all_owned(&mut ring, tx_buf);
                    }
                    break;
                }
            }
        }

        // Compact rx_buf if we have consumed prefix bytes.
        if valid_start > 0 {
            let rem = valid_end - valid_start;
            if rem > 0 {
                rx_buf
                    .as_full_mut_slice()
                    .copy_within(valid_start..valid_end, 0);
            }
            valid_start = 0;
            valid_end = rem;
        }

        // Wait until either the client socket has data or server shutdown wakes us.
        match poll_two_fds_readable(stream.as_raw_fd(), wake_rfd.as_raw_fd(), 5_000) {
            Ok((sock_ready, wake_ready)) => {
                if wake_ready || shutdown.load(Ordering::Acquire) {
                    break;
                }
                if !sock_ready {
                    // Idle keep-alive timeout; re-check shutdown flag and continue waiting.
                    continue;
                }
            }
            Err(_) => break,
        }

        // Zero-copy read directly into `rx_buf` when empty; otherwise read into `read_chunk`.
        if valid_end == 0 {
            match stream.read_owned(&mut ring, rx_buf) {
                Ok((returned, 0)) => {
                    let _ = returned;
                    break;
                }
                Ok((returned, n)) => {
                    rx_buf = returned;
                    valid_end = n;
                }
                Err(_) => break,
            }
        } else {
            read_chunk.clear();
            match stream.read_owned(&mut ring, read_chunk) {
                Ok((returned, 0)) => {
                    let _ = returned;
                    // Truncated request mid-flight -> best-effort 400 and close.
                    let resp = HttpResponse::bad_request("unexpected EOF mid-request");
                    if write_response_into_buf(&resp, false, false, &mut tx_buf).is_ok() {
                        let _ = stream.write_all_owned(&mut ring, tx_buf);
                    }
                    break;
                }
                Ok((returned, n)) => {
                    read_chunk = returned;
                    let required = valid_end + n;
                    if required > max_rx_cap {
                        let resp = HttpResponse::error(
                            HttpStatus::PAYLOAD_TOO_LARGE,
                            "request exceeds server buffer limit",
                        );
                        if write_response_into_buf(&resp, false, false, &mut tx_buf).is_ok() {
                            let _ = stream.write_all_owned(&mut ring, tx_buf);
                        }
                        break;
                    }
                    if required > rx_buf.capacity() {
                        let new_cap = (rx_buf.capacity() * 2).max(required).min(max_rx_cap);
                        let mut grown = OwnedBuf::new(new_cap);
                        grown.as_full_mut_slice()[..valid_end]
                            .copy_from_slice(&rx_buf.as_full_slice()[..valid_end]);
                        rx_buf = grown;
                    }
                    rx_buf.as_full_mut_slice()[valid_end..valid_end + n]
                        .copy_from_slice(&read_chunk.as_slice()[..n]);
                    valid_end += n;
                }
                Err(_) => break,
            }
        }
    }
}

/// Handle to a running [`HttpServer`], providing telemetry and clean graceful shutdown.
pub struct HttpServerHandle {
    port: u16,
    shutdown_flag: Arc<AtomicBool>,
    shutdown_wfd: Mutex<Option<OwnedFd>>,
    requests_served: Arc<AtomicU64>,
    connections_accepted: Arc<AtomicU64>,
    active_connections: Arc<AtomicUsize>,
    accept_thread: Option<JoinHandle<()>>,
}

impl HttpServerHandle {
    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn requests_served(&self) -> u64 {
        self.requests_served.load(Ordering::Acquire)
    }

    pub fn connections_accepted(&self) -> u64 {
        self.connections_accepted.load(Ordering::Acquire)
    }

    pub fn active_connections(&self) -> usize {
        self.active_connections.load(Ordering::Relaxed)
    }

    /// Signals all keep-alive workers and the accept loop to stop immediately and joins
    /// all background threads cleanly.
    pub fn shutdown(&mut self) {
        if !self.shutdown_flag.swap(true, Ordering::AcqRel) {
            // Wake any keep-alive connection threads blocked in poll.
            if let Ok(mut guard) = self.shutdown_wfd.lock() {
                if let Some(wfd) = guard.take() {
                    let _ = write_fd(wfd.as_raw_fd(), b"x");
                    drop(wfd);
                }
            }
            // Wake the completion-ring accept loop with a loopback self-connect.
            let _ = AsyncTcpStream::connect_loopback(self.port);
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for HttpServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// =============================================================================
// 7. Live Loopback Keep-Alive HttpClient (CompletionRing + OwnedBuf)
// =============================================================================

/// Owned HTTP/1.1 client response returned by [`HttpClient`].
#[derive(Debug, Clone)]
pub struct ClientResponse {
    pub version: HttpVersion,
    pub status: u16,
    pub reason: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub keep_alive: bool,
}

impl ClientResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn body_str(&self) -> Result<&str, std::str::Utf8Error> {
        std::str::from_utf8(&self.body)
    }

    pub fn json(&self) -> Result<JsonValue, HttpParseError> {
        validate_json_bytes(&self.body).map(|(v, _)| v)
    }
}

/// Loopback HTTP/1.1 client built over [`AsyncTcpStream`], [`CompletionRing`], and reusable
/// [`OwnedBuf`]s with transparent HTTP/1.1 keep-alive connection reuse.
pub struct HttpClient {
    port: u16,
    stream: AsyncTcpStream,
    ring: CompletionRing,
    tx_buf: OwnedBuf,
    rx_buf: OwnedBuf,
    rx_start: usize,
    rx_end: usize,
    limits: HttpLimits,
    keep_alive_open: bool,
    connection_count: u64,
    requests_on_current_conn: u64,
}

impl HttpClient {
    /// Connects a new keep-alive HTTP/1.1 client to `127.0.0.1:port`.
    pub fn connect_loopback(port: u16) -> io::Result<Self> {
        let stream = AsyncTcpStream::connect_loopback(port)?;
        let ring = CompletionRing::new(16)?;
        Ok(Self {
            port,
            stream,
            ring,
            tx_buf: OwnedBuf::new(16 * 1024),
            rx_buf: OwnedBuf::new(16 * 1024),
            rx_start: 0,
            rx_end: 0,
            limits: HttpLimits::default(),
            keep_alive_open: true,
            connection_count: 1,
            requests_on_current_conn: 0,
        })
    }

    /// Total TCP connections established by this client (`1` when keep-alive reuse succeeds).
    pub fn connection_count(&self) -> u64 {
        self.connection_count
    }

    /// Number of HTTP requests completed over the currently active TCP connection.
    pub fn requests_on_current_conn(&self) -> u64 {
        self.requests_on_current_conn
    }

    fn ensure_connected(&mut self) -> io::Result<()> {
        if !self.keep_alive_open {
            self.stream = AsyncTcpStream::connect_loopback(self.port)?;
            self.rx_start = 0;
            self.rx_end = 0;
            self.keep_alive_open = true;
            self.connection_count += 1;
            self.requests_on_current_conn = 0;
        }
        Ok(())
    }

    /// Sends an HTTP/1.1 request over the active keep-alive connection and reads the response.
    pub fn request(
        &mut self,
        method: HttpMethod,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> io::Result<ClientResponse> {
        self.ensure_connected()?;

        let est_len = method.as_str().len()
            + path.len()
            + body.len()
            + 128
            + headers
                .iter()
                .map(|(k, v)| k.len() + v.len() + 4)
                .sum::<usize>();
        if est_len > self.tx_buf.capacity() {
            self.tx_buf = OwnedBuf::new(est_len);
        }
        self.tx_buf.clear();

        let mut has_host = false;
        let mut has_conn = false;
        let mut has_cl = false;
        for (k, _) in headers {
            if k.eq_ignore_ascii_case("host") {
                has_host = true;
            } else if k.eq_ignore_ascii_case("connection") {
                has_conn = true;
            } else if k.eq_ignore_ascii_case("content-length") {
                has_cl = true;
            }
        }

        let mut num = [0u8; 24];
        self.tx_buf.append_bytes(method.as_str().as_bytes())?;
        self.tx_buf.append_bytes(b" ")?;
        self.tx_buf.append_bytes(path.as_bytes())?;
        self.tx_buf.append_bytes(b" HTTP/1.1\r\n")?;
        if !has_host {
            self.tx_buf.append_bytes(b"Host: 127.0.0.1:")?;
            self.tx_buf
                .append_bytes(format_usize_stack(usize::from(self.port), &mut num))?;
            self.tx_buf.append_bytes(b"\r\n")?;
        }
        if !has_conn {
            self.tx_buf.append_bytes(b"Connection: keep-alive\r\n")?;
        }
        if !has_cl && (!body.is_empty() || matches!(method, HttpMethod::Post | HttpMethod::Put)) {
            self.tx_buf.append_bytes(b"Content-Length: ")?;
            self.tx_buf
                .append_bytes(format_usize_stack(body.len(), &mut num))?;
            self.tx_buf.append_bytes(b"\r\n")?;
        }
        for (k, v) in headers {
            self.tx_buf.append_bytes(k.as_bytes())?;
            self.tx_buf.append_bytes(b": ")?;
            self.tx_buf.append_bytes(v.as_bytes())?;
            self.tx_buf.append_bytes(b"\r\n")?;
        }
        self.tx_buf.append_bytes(b"\r\n")?;
        if !body.is_empty() {
            self.tx_buf.append_bytes(body)?;
        }

        let tx = std::mem::replace(&mut self.tx_buf, OwnedBuf::new(0));
        self.tx_buf = self.stream.write_all_owned(&mut self.ring, tx)?;
        self.read_response(method == HttpMethod::Head)
    }

    /// Sends raw pre-encoded HTTP bytes over the socket and reads one HTTP response.
    pub fn send_raw(&mut self, raw: &[u8]) -> io::Result<ClientResponse> {
        self.ensure_connected()?;
        if raw.len() > self.tx_buf.capacity() {
            self.tx_buf = OwnedBuf::new(raw.len());
        }
        self.tx_buf.write_bytes(raw)?;
        let tx = std::mem::replace(&mut self.tx_buf, OwnedBuf::new(0));
        self.tx_buf = self.stream.write_all_owned(&mut self.ring, tx)?;
        self.read_response(false)
    }

    pub fn get(&mut self, path: &str) -> io::Result<ClientResponse> {
        self.request(HttpMethod::Get, path, &[], b"")
    }

    pub fn head(&mut self, path: &str) -> io::Result<ClientResponse> {
        self.request(HttpMethod::Head, path, &[], b"")
    }

    pub fn delete(&mut self, path: &str) -> io::Result<ClientResponse> {
        self.request(HttpMethod::Delete, path, &[], b"")
    }

    pub fn post_json(&mut self, path: &str, json_body: &str) -> io::Result<ClientResponse> {
        self.request(
            HttpMethod::Post,
            path,
            &[("Content-Type", "application/json")],
            json_body.as_bytes(),
        )
    }

    pub fn put_json(&mut self, path: &str, json_body: &str) -> io::Result<ClientResponse> {
        self.request(
            HttpMethod::Put,
            path,
            &[("Content-Type", "application/json")],
            json_body.as_bytes(),
        )
    }

    fn read_response(&mut self, is_head: bool) -> io::Result<ClientResponse> {
        let mut read_chunk = OwnedBuf::new(16 * 1024);

        loop {
            if self.rx_start < self.rx_end {
                let slice = &self.rx_buf.as_full_slice()[self.rx_start..self.rx_end];
                match parse_response(slice, is_head, self.limits) {
                    Ok(parsed) => {
                        let keep_alive = parsed.response.keep_alive();
                        let resp = ClientResponse {
                            version: parsed.response.version,
                            status: parsed.response.status,
                            reason: parsed.response.reason.to_string(),
                            headers: parsed
                                .response
                                .headers()
                                .iter()
                                .map(|h| (h.name.to_string(), h.value.to_string()))
                                .collect(),
                            body: parsed.response.body().to_vec(),
                            keep_alive,
                        };
                        self.rx_start += parsed.consumed;
                        if self.rx_start == self.rx_end {
                            self.rx_start = 0;
                            self.rx_end = 0;
                        }
                        self.requests_on_current_conn += 1;
                        self.keep_alive_open = keep_alive;
                        return Ok(resp);
                    }
                    Err(HttpParseError::Incomplete) => {}
                    Err(err) => {
                        self.keep_alive_open = false;
                        return Err(io::Error::new(io::ErrorKind::InvalidData, err.to_string()));
                    }
                }
            }

            if self.rx_start > 0 {
                let rem = self.rx_end - self.rx_start;
                if rem > 0 {
                    self.rx_buf
                        .as_full_mut_slice()
                        .copy_within(self.rx_start..self.rx_end, 0);
                }
                self.rx_start = 0;
                self.rx_end = rem;
            }

            if self.rx_end == 0 {
                let rx = std::mem::replace(&mut self.rx_buf, OwnedBuf::new(0));
                let (returned, n) = self.stream.read_owned(&mut self.ring, rx)?;
                self.rx_buf = returned;
                if n == 0 {
                    self.keep_alive_open = false;
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "server closed connection before response completed",
                    ));
                }
                self.rx_end = n;
            } else {
                read_chunk.clear();
                let (returned, n) = self.stream.read_owned(&mut self.ring, read_chunk)?;
                read_chunk = returned;
                if n == 0 {
                    self.keep_alive_open = false;
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "server closed connection mid-response",
                    ));
                }
                let needed = self.rx_end + n;
                if needed > self.rx_buf.capacity() {
                    let mut grown = OwnedBuf::new((self.rx_buf.capacity() * 2).max(needed));
                    grown.as_full_mut_slice()[..self.rx_end]
                        .copy_from_slice(&self.rx_buf.as_full_slice()[..self.rx_end]);
                    self.rx_buf = grown;
                }
                self.rx_buf.as_full_mut_slice()[self.rx_end..self.rx_end + n]
                    .copy_from_slice(&read_chunk.as_slice()[..n]);
                self.rx_end += n;
            }
        }
    }
}

// =============================================================================
// 8. ArenaExecutor Coroutine Integration (`ArenaHttpRequestTask`)
// =============================================================================

#[cfg(target_os = "linux")]
const ARENA_EAGAIN: i32 = 11;
#[cfg(not(target_os = "linux"))]
const ARENA_EAGAIN: i32 = 35;
const ARENA_EINTR: i32 = 4;

enum ArenaHttpState {
    StartWrite,
    WaitWrite { token: u64, expected_len: usize },
    StartRead,
    WaitRead { token: u64 },
    WaitReadable { token: u64 },
    Done,
}

/// Zero-`Pin` [`CoroTask`] state machine executing an HTTP/1.1 request/response exchange
/// over [`AsyncTcpStream`] inside a bounded [`crate::io_pal::ArenaExecutor`] with zero
/// per-task heap boxing (`heap_allocs_per_task == 0`).
///
/// Completes with `CoroPoll::Ready(status_code as i64)` on HTTP success (storing the parsed
/// [`ClientResponse`] in `out_slot`), or `CoroPoll::Ready(-1)` on transport/parse failure.
pub struct ArenaHttpRequestTask {
    stream: AsyncTcpStream,
    tx_buf: Option<OwnedBuf>,
    rx_buf: Option<OwnedBuf>,
    accum: Vec<u8>,
    is_head: bool,
    limits: HttpLimits,
    state: ArenaHttpState,
    out_slot: Arc<Mutex<Option<io::Result<ClientResponse>>>>,
}

impl ArenaHttpRequestTask {
    /// Creates an arena coroutine task from an already-connected stream and raw HTTP request.
    pub fn new(
        stream: AsyncTcpStream,
        request_buf: OwnedBuf,
        is_head: bool,
        out_slot: Arc<Mutex<Option<io::Result<ClientResponse>>>>,
    ) -> Self {
        Self {
            stream,
            tx_buf: Some(request_buf),
            rx_buf: Some(OwnedBuf::new(4096)),
            accum: Vec::new(),
            is_head,
            limits: HttpLimits::default(),
            state: ArenaHttpState::StartWrite,
            out_slot,
        }
    }

    /// Connects to `127.0.0.1:port` and prepares an HTTP/1.1 `GET <path>` arena coroutine.
    pub fn get_loopback(
        port: u16,
        path: &str,
        out_slot: Arc<Mutex<Option<io::Result<ClientResponse>>>>,
    ) -> io::Result<Self> {
        let stream = AsyncTcpStream::connect_loopback(port)?;
        let raw =
            format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        Ok(Self::new(
            stream,
            OwnedBuf::from_bytes(raw.as_bytes()),
            false,
            out_slot,
        ))
    }

    fn finish_err(&mut self, err: io::Error) -> CoroPoll {
        if let Ok(mut guard) = self.out_slot.lock() {
            *guard = Some(Err(err));
        }
        self.state = ArenaHttpState::Done;
        CoroPoll::Ready(-1)
    }
}

impl CoroTask for ArenaHttpRequestTask {
    fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll {
        loop {
            match std::mem::replace(&mut self.state, ArenaHttpState::Done) {
                ArenaHttpState::StartWrite => {
                    let Some(buf) = self.tx_buf.take() else {
                        return self.finish_err(io::Error::other("missing tx OwnedBuf"));
                    };
                    let expected_len = buf.len();
                    match cx.submit_write(self.stream.as_raw_fd(), buf, None) {
                        Ok(token) => {
                            self.state = ArenaHttpState::WaitWrite {
                                token,
                                expected_len,
                            };
                            return CoroPoll::PendingIo(token);
                        }
                        Err(e) => return self.finish_err(e),
                    }
                }
                ArenaHttpState::WaitWrite {
                    token,
                    expected_len,
                } => {
                    let Some(mut cqe) = cx.take_completion(token) else {
                        self.state = ArenaHttpState::WaitWrite {
                            token,
                            expected_len,
                        };
                        return CoroPoll::PendingIo(token);
                    };
                    let Some(mut buf) = cqe.take_buf() else {
                        return self.finish_err(io::Error::other("write CQE missing OwnedBuf"));
                    };
                    if cqe.res == -ARENA_EINTR || cqe.res == -ARENA_EAGAIN {
                        self.tx_buf = Some(buf);
                        self.state = ArenaHttpState::StartWrite;
                        return cx.yield_now();
                    }
                    if cqe.res < 0 {
                        return self.finish_err(errno_to_io_error(-cqe.res));
                    }
                    let written = cqe.res as usize;
                    if written == 0 && expected_len > 0 {
                        return self.finish_err(io::Error::new(
                            io::ErrorKind::WriteZero,
                            "arena HTTP write returned 0 bytes",
                        ));
                    }
                    if written < expected_len {
                        let remaining = expected_len - written;
                        buf.as_mut_slice().copy_within(written..expected_len, 0);
                        buf.set_len(remaining);
                        self.tx_buf = Some(buf);
                        self.state = ArenaHttpState::StartWrite;
                        continue;
                    }
                    self.tx_buf = Some(buf);
                    self.state = ArenaHttpState::StartRead;
                }
                ArenaHttpState::StartRead => {
                    let Some(mut buf) = self.rx_buf.take() else {
                        return self.finish_err(io::Error::other("missing rx OwnedBuf"));
                    };
                    buf.clear();
                    match cx.submit_read(self.stream.as_raw_fd(), buf, None) {
                        Ok(token) => {
                            self.state = ArenaHttpState::WaitRead { token };
                            return CoroPoll::PendingIo(token);
                        }
                        Err(e) => return self.finish_err(e),
                    }
                }
                ArenaHttpState::WaitRead { token } => {
                    let Some(mut cqe) = cx.take_completion(token) else {
                        self.state = ArenaHttpState::WaitRead { token };
                        return CoroPoll::PendingIo(token);
                    };
                    let Some(buf) = cqe.take_buf() else {
                        return self.finish_err(io::Error::other("read CQE missing OwnedBuf"));
                    };
                    if cqe.res == -ARENA_EINTR {
                        self.rx_buf = Some(buf);
                        self.state = ArenaHttpState::StartRead;
                        continue;
                    }
                    if cqe.res == -ARENA_EAGAIN {
                        self.rx_buf = Some(buf);
                        match cx.submit_poll_readable(self.stream.as_raw_fd()) {
                            Ok(poll_tok) => {
                                self.state = ArenaHttpState::WaitReadable { token: poll_tok };
                                return CoroPoll::PendingIo(poll_tok);
                            }
                            Err(e) => return self.finish_err(e),
                        }
                    }
                    if cqe.res < 0 {
                        return self.finish_err(errno_to_io_error(-cqe.res));
                    }
                    let n = cqe.res as usize;
                    if n == 0 {
                        return self.finish_err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "EOF before complete HTTP response in arena coroutine",
                        ));
                    }
                    self.accum.extend_from_slice(&buf.as_slice()[..n]);
                    self.rx_buf = Some(buf);

                    match parse_response(&self.accum, self.is_head, self.limits) {
                        Ok(parsed) => {
                            let status = parsed.response.status;
                            let resp = ClientResponse {
                                version: parsed.response.version,
                                status,
                                reason: parsed.response.reason.to_string(),
                                headers: parsed
                                    .response
                                    .headers()
                                    .iter()
                                    .map(|h| (h.name.to_string(), h.value.to_string()))
                                    .collect(),
                                body: parsed.response.body().to_vec(),
                                keep_alive: parsed.response.keep_alive(),
                            };
                            if let Ok(mut guard) = self.out_slot.lock() {
                                *guard = Some(Ok(resp));
                            }
                            self.state = ArenaHttpState::Done;
                            return CoroPoll::Ready(i64::from(status));
                        }
                        Err(HttpParseError::Incomplete) => {
                            self.state = ArenaHttpState::StartRead;
                        }
                        Err(err) => {
                            return self.finish_err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                err.to_string(),
                            ));
                        }
                    }
                }
                ArenaHttpState::WaitReadable { token } => {
                    let Some(cqe) = cx.take_completion(token) else {
                        self.state = ArenaHttpState::WaitReadable { token };
                        return CoroPoll::PendingIo(token);
                    };
                    if cqe.res < 0 && cqe.res != -ARENA_EINTR {
                        return self.finish_err(errno_to_io_error(-cqe.res));
                    }
                    self.state = ArenaHttpState::StartRead;
                }
                ArenaHttpState::Done => return CoroPoll::Ready(0),
            }
        }
    }
}
