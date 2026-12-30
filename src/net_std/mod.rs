//! `noesis::std` — Network, File, Protocol, Time, and Structured Logging Standard Library.
//!
//! Built directly on top of [`crate::io_pal`] (`CompletionRing`, `OwnedBuf`, `OwnedFd`,
//! `clock_monotonic_ns`) with **zero external Cargo dependencies**:
//! - [`net`]: `AsyncTcpListener`, `AsyncTcpStream`, `UdpEndpoint`, `UnixDomainListener`,
//!   and `UnixDomainStream` over completion rings and move-only [`OwnedBuf`] zero-copy I/O.
//! - [`fs`]: Zero-copy `read_file_owned`, `write_file_owned`, chunked `FileRingReader` /
//!   `FileRingWriter`, and fixed-buffer zero-copy `BufferedLineScanner`.
//! - [`http`]: Zero-copy HTTP/1.1 request/response parser & `OwnedBuf` writer with
//!   `Transfer-Encoding: chunked`, keep-alive pipelining, RFC 9110 error rejection,
//!   Noesis zero-`unsafe` JSON structural tape + RFC 8259 validation, and live loopback
//!   `HttpRouter` / `HttpServer` / `HttpClient`.
//! - [`time_log`]: `MonotonicInstant`, `UtcTimestamp` (pure-Rust Hinnant civil-from-days
//!   ISO-8601), and zero-allocation atomic-filtered `StructuredLogger` with ring-buffered sink.

pub mod fs;
pub mod http;
pub mod net;
pub mod time_log;

pub use fs::{
    read_file_owned, write_file_owned, BufferedLineScanner, FileRingReader, FileRingWriter,
    RingFileRead, DEFAULT_FILE_CHUNK_SIZE, DEFAULT_MAX_LINE_LEN,
};
pub use http::{
    decode_chunked, decode_chunked_in_place, parse_request, parse_request_owned, parse_response,
    percent_decode, scan_json_structural_tape, validate_json_bytes, write_response_into_buf,
    ArenaHttpRequestTask, ClientResponse, HeaderView, HttpClient, HttpLimits, HttpMethod,
    HttpParseError, HttpRequestView, HttpResponse, HttpResponseView, HttpResponseWriter,
    HttpRouter, HttpServer, HttpServerConfig, HttpServerHandle, HttpStatus, HttpVersion,
    JsonTapeSummary, ParsedRequest, ParsedResponse, QueryIter, QueryParam, DEFAULT_MAX_BODY_BYTES,
    DEFAULT_MAX_HEADER_BYTES, MAX_INLINE_HEADERS,
};
pub use net::{
    AsyncTcpListener, AsyncTcpStream, UdpEndpoint, UnixDomainListener, UnixDomainStream,
};
pub use time_log::{
    civil_from_days, days_from_civil, days_in_month, is_leap_year, CivilDateTime, LogField,
    LogFormat, LogLevel, LogStats, LogValue, MonotonicInstant, StructuredLogger, UtcTimestamp,
    MAX_LOG_LINE_BYTES,
};
