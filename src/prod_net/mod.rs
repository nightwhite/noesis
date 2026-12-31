//! `noesis::prod_net` — Production Public TLS, HTTP/2, SSE, WebSocket, Slowloris & SSRF-Safe HTTP.
//!
//! Built with **zero external Cargo dependencies**:
//! - [`tls_ffi`]: Dynamic `trusted [ffi]` loader for system OpenSSL/BoringSSL (`libssl.so.3` /
//!   `libssl.so.1.1` / `libssl.dylib`) with X.509 CA chain verification, SNI, ALPN, and clean
//!   pure-Rust [`crate::sec_std::tls13`] fallback on Windows or when `libssl` is absent.
//! - [`h2`]: Zero-`unsafe` RFC 7540 HTTP/2 binary framing engine, RFC 7541 HPACK static table +
//!   literal codec, flow-control window accounting, and live multiplexed `H2Server` / `H2Client`.
//! - [`sse_ws`]: Zero-`unsafe` Server-Sent Events (`SseEvent`, `SseWriter`, `SseParser`,
//!   `SseClient`) and RFC 6455 WebSocket (`compute_ws_accept_key`, `WsFrame`, `WsConnection`).
//! - [`http_prod`]: Zero-`unsafe` hardened `ProdHttpServer` (Slowloris header-read timeout,
//!   max-header-bytes guard, middleware, SSE & WebSocket routes) and `ProdHttpClient`
//!   (keep-alive connection pool, HTTP proxy, default-on `SsrfPolicy`).

pub mod h2;
pub mod http_prod;
pub mod sse_ws;
pub mod tls_ffi;

pub use h2::{
    hpack_decode, hpack_encode, FlowControlWindow, H2Client, H2Error, H2Frame, H2FrameHeader,
    H2Request, H2Response, H2Server, DEFAULT_INITIAL_WINDOW_SIZE, DEFAULT_MAX_FRAME_SIZE,
    H2_CLIENT_PREFACE, HPACK_STATIC_TABLE,
};
pub use http_prod::{
    PoolStats, ProdHttpClient, ProdHttpClientConfig, ProdHttpError, ProdHttpServer,
    ProdHttpServerConfig, ProdHttpServerHandle, ProdRequest, ProdResponse, SsrfPolicy,
};
pub use sse_ws::{
    base64_encode, compute_ws_accept_key, sha1, ws_xor_unmask, SseClient, SseEvent, SseParser,
    SseWriter, SseWsError, WsConnection, WsFrame, WsOpcode,
};
pub use tls_ffi::{
    decode_alpn_wire, encode_alpn_wire, OpenSslContext, OpenSslSetupReport, StdTcpTransport,
    TlsBackendKind, TlsConfig, TlsFfiError, TlsProvider, TlsStream, TlsVerifyMode,
};
