#![forbid(unsafe_code)]
//! `noesis::prod_net::http_prod` — Hardened Production HTTP/1.1 Server & SSRF-Safe Pooled Client.
//!
//! Zero-dependency, `#![forbid(unsafe_code)]` implementation of:
//! - [`ProdHttpServer`]:
//!   - **Slowloris & oversized-header protection** (`header_timeout` enforced cumulatively across
//!     partial reads -> `408 Request Timeout`, `max_header_bytes` -> `431 Request Header Fields Too Large`)
//!   - Standard JSON/text routes + composable middleware hooks
//!   - Incremental **SSE streaming routes** (`GET /events`) backed by [`SseWriter`]
//!   - RFC 6455 **WebSocket upgrade routes** (`GET /ws`) backed by [`WsConnection`]
//!   - Persistent HTTP/1.1 keep-alive connection handling
//! - [`ProdHttpClient`]:
//!   - **Keep-alive TCP connection pool** with [`PoolStats`] (`connections_created`, `connections_reused`)
//!   - Optional HTTP proxy support (`proxy: Option<String>`)
//!   - **SSRF-safe DNS/IP resolver policy** ([`SsrfPolicy`]) blocking private, loopback,
//!     link-local, and cloud-metadata IPs by default before dialing.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::prod_net::sse_ws::{SseWriter, WsConnection};

// =============================================================================
// 1. Errors, Requests & Responses
// =============================================================================

/// Errors returned by [`ProdHttpServer`] or [`ProdHttpClient`].
#[derive(Debug)]
pub enum ProdHttpError {
    Io(io::Error),
    InvalidUrl(String),
    SsrfBlocked(String),
    InvalidResponse(String),
    ProtocolError(String),
}

impl fmt::Display for ProdHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "HTTP I/O error: {e}"),
            Self::InvalidUrl(m) => write!(f, "invalid HTTP URL: {m}"),
            Self::SsrfBlocked(m) => write!(f, "SSRF policy blocked request: {m}"),
            Self::InvalidResponse(m) => write!(f, "invalid HTTP response: {m}"),
            Self::ProtocolError(m) => write!(f, "HTTP protocol error: {m}"),
        }
    }
}

impl std::error::Error for ProdHttpError {}

impl From<io::Error> for ProdHttpError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Parsed HTTP/1.1 request delivered to [`ProdHttpServer`] routes and middleware.
#[derive(Debug, Clone)]
pub struct ProdRequest {
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub version: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl ProdRequest {
    /// Looks up a header value case-insensitively.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// HTTP/1.1 response produced by [`ProdHttpServer`] routes or returned by [`ProdHttpClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProdResponse {
    pub status: u16,
    pub reason: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl ProdResponse {
    /// Constructs a `200 OK` `text/plain; charset=utf-8` response.
    pub fn ok_text(body: impl Into<String>) -> Self {
        Self {
            status: 200,
            reason: "OK".to_string(),
            headers: vec![(
                "Content-Type".to_string(),
                "text/plain; charset=utf-8".to_string(),
            )],
            body: body.into().into_bytes(),
        }
    }

    /// Constructs a `200 OK` `application/json` response.
    pub fn ok_json(body: impl Into<String>) -> Self {
        Self {
            status: 200,
            reason: "OK".to_string(),
            headers: vec![("Content-Type".to_string(), "application/json".to_string())],
            body: body.into().into_bytes(),
        }
    }

    /// Constructs a response with an arbitrary status code, reason phrase, and body.
    pub fn with_status(status: u16, reason: impl Into<String>, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            reason: reason.into(),
            headers: vec![("Content-Type".to_string(), "text/plain".to_string())],
            body: body.into(),
        }
    }

    /// Appends a response header.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Looks up a header value case-insensitively.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

// =============================================================================
// 2. Hardened `ProdHttpServer` (Slowloris Guard + Standard + SSE + WebSocket)
// =============================================================================

/// Configuration for [`ProdHttpServer`].
#[derive(Debug, Clone)]
pub struct ProdHttpServerConfig {
    /// Maximum cumulative duration allowed to receive the complete HTTP header block
    /// ending in `\r\n\r\n`. Slowloris clients exceeding this receive `408 Request Timeout`.
    pub header_timeout: Duration,
    /// Maximum allowed HTTP header block size before rejecting with `431`.
    pub max_header_bytes: usize,
    /// Maximum allowed HTTP request body size.
    pub max_body_bytes: usize,
    /// Idle keep-alive timeout between consecutive requests on a persistent connection.
    pub keep_alive_timeout: Duration,
    /// Maximum requests served over a single keep-alive TCP connection.
    pub max_requests_per_conn: usize,
}

impl Default for ProdHttpServerConfig {
    fn default() -> Self {
        Self {
            header_timeout: Duration::from_secs(5),
            max_header_bytes: 16 * 1024,
            max_body_bytes: 4 * 1024 * 1024,
            keep_alive_timeout: Duration::from_secs(15),
            max_requests_per_conn: 100,
        }
    }
}

type RouteHandler = Arc<dyn Fn(&ProdRequest) -> ProdResponse + Send + Sync>;
type SseRouteHandler = Arc<dyn Fn(&ProdRequest, &mut SseWriter<TcpStream>) + Send + Sync>;
type WsRouteHandler = Arc<dyn Fn(&ProdRequest, &mut WsConnection) + Send + Sync>;
type MiddlewareHook = Arc<dyn Fn(&ProdRequest, &mut ProdResponse) + Send + Sync>;

struct ServerState {
    config: ProdHttpServerConfig,
    routes: HashMap<(String, String), RouteHandler>,
    sse_routes: HashMap<String, SseRouteHandler>,
    ws_routes: HashMap<String, WsRouteHandler>,
    middlewares: Vec<MiddlewareHook>,
    slowloris_timeouts: AtomicU64,
    total_requests: AtomicU64,
    stop: AtomicBool,
}

/// Hardened HTTP/1.1 production server builder supporting standard routes, middleware,
/// SSE streaming routes, RFC 6455 WebSocket upgrade routes, and Slowloris protection.
pub struct ProdHttpServer {
    listener: TcpListener,
    addr: SocketAddr,
    config: ProdHttpServerConfig,
    routes: HashMap<(String, String), RouteHandler>,
    sse_routes: HashMap<String, SseRouteHandler>,
    ws_routes: HashMap<String, WsRouteHandler>,
    middlewares: Vec<MiddlewareHook>,
}

impl ProdHttpServer {
    /// Binds a new [`ProdHttpServer`] on `127.0.0.1:0`.
    pub fn bind_loopback(config: ProdHttpServerConfig) -> io::Result<Self> {
        Self::bind("127.0.0.1:0", config)
    }

    /// Binds a new [`ProdHttpServer`] on `bind_addr`.
    pub fn bind(bind_addr: &str, config: ProdHttpServerConfig) -> io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        let addr = listener.local_addr()?;
        Ok(Self {
            listener,
            addr,
            config,
            routes: HashMap::new(),
            sse_routes: HashMap::new(),
            ws_routes: HashMap::new(),
            middlewares: Vec::new(),
        })
    }

    /// Returns the bound local socket address.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Registers a standard HTTP route for `(method, path)`.
    pub fn route<F>(&mut self, method: &str, path: &str, handler: F) -> &mut Self
    where
        F: Fn(&ProdRequest) -> ProdResponse + Send + Sync + 'static,
    {
        self.routes.insert(
            (method.to_ascii_uppercase(), path.to_string()),
            Arc::new(handler),
        );
        self
    }

    /// Registers a response middleware hook invoked on all standard HTTP routes.
    pub fn add_middleware<F>(&mut self, hook: F) -> &mut Self
    where
        F: Fn(&ProdRequest, &mut ProdResponse) + Send + Sync + 'static,
    {
        self.middlewares.push(Arc::new(hook));
        self
    }

    /// Registers a Server-Sent Events streaming route (`GET <path>`).
    pub fn sse_route<F>(&mut self, path: &str, handler: F) -> &mut Self
    where
        F: Fn(&ProdRequest, &mut SseWriter<TcpStream>) + Send + Sync + 'static,
    {
        self.sse_routes.insert(path.to_string(), Arc::new(handler));
        self
    }

    /// Registers an RFC 6455 WebSocket upgrade route (`GET <path>`).
    pub fn ws_route<F>(&mut self, path: &str, handler: F) -> &mut Self
    where
        F: Fn(&ProdRequest, &mut WsConnection) + Send + Sync + 'static,
    {
        self.ws_routes.insert(path.to_string(), Arc::new(handler));
        self
    }

    /// Starts the accept loop on a background thread and returns a [`ProdHttpServerHandle`].
    pub fn start(self) -> io::Result<ProdHttpServerHandle> {
        let state = Arc::new(ServerState {
            config: self.config,
            routes: self.routes,
            sse_routes: self.sse_routes,
            ws_routes: self.ws_routes,
            middlewares: self.middlewares,
            slowloris_timeouts: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        });
        let listener = self.listener;
        let addr = self.addr;
        let bg_state = Arc::clone(&state);

        let thread = thread::spawn(move || {
            for incoming in listener.incoming() {
                if bg_state.stop.load(Ordering::Acquire) {
                    break;
                }
                let Ok(stream) = incoming else {
                    continue;
                };
                if bg_state.stop.load(Ordering::Acquire) {
                    break;
                }
                let st = Arc::clone(&bg_state);
                thread::spawn(move || {
                    handle_http_client(stream, st);
                });
            }
        });

        Ok(ProdHttpServerHandle {
            addr,
            state,
            thread: Some(thread),
        })
    }
}

/// Running handle for a [`ProdHttpServer`] exposing address, telemetry, and graceful shutdown.
pub struct ProdHttpServerHandle {
    addr: SocketAddr,
    state: Arc<ServerState>,
    thread: Option<JoinHandle<()>>,
}

impl ProdHttpServerHandle {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn slowloris_timeouts(&self) -> u64 {
        self.state.slowloris_timeouts.load(Ordering::Relaxed)
    }

    pub fn total_requests(&self) -> u64 {
        self.state.total_requests.load(Ordering::Relaxed)
    }

    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        if !self.state.stop.swap(true, Ordering::AcqRel) {
            let _ = TcpStream::connect(self.addr);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for ProdHttpServerHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

enum ReadHeadOutcome {
    Complete { head: Vec<u8>, leftover: Vec<u8> },
    EofClean,
    Timeout408,
    TooLarge431,
    IoError,
}

fn read_request_head_guarded(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    config: &ProdHttpServerConfig,
    is_keepalive_idle: bool,
) -> ReadHeadOutcome {
    let mut tmp = [0u8; 2048];
    let mut deadline: Option<Instant> = if is_keepalive_idle && buf.is_empty() {
        None
    } else {
        Some(Instant::now() + config.header_timeout)
    };

    loop {
        if let Some(end) = find_crlf_crlf(buf) {
            let leftover = buf.split_off(end);
            let head = std::mem::take(buf);
            return ReadHeadOutcome::Complete { head, leftover };
        }
        if buf.len() > config.max_header_bytes {
            return ReadHeadOutcome::TooLarge431;
        }

        let timeout = if let Some(dl) = deadline {
            let now = Instant::now();
            if now >= dl {
                return ReadHeadOutcome::Timeout408;
            }
            dl - now
        } else {
            config.keep_alive_timeout
        };
        let _ = stream.set_read_timeout(Some(timeout.max(Duration::from_millis(1))));

        match stream.read(&mut tmp) {
            Ok(0) => {
                if buf.is_empty() {
                    return ReadHeadOutcome::EofClean;
                }
                return ReadHeadOutcome::IoError;
            }
            Ok(n) => {
                if deadline.is_none() {
                    deadline = Some(Instant::now() + config.header_timeout);
                }
                buf.extend_from_slice(&tmp[..n]);
                if buf.len() > config.max_header_bytes && find_crlf_crlf(buf).is_none() {
                    return ReadHeadOutcome::TooLarge431;
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                if deadline.is_none() && buf.is_empty() {
                    // Clean idle keep-alive expiration.
                    return ReadHeadOutcome::EofClean;
                }
                return ReadHeadOutcome::Timeout408;
            }
            Err(_) => return ReadHeadOutcome::IoError,
        }
    }
}

fn handle_http_client(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_nodelay(true);
    let mut carry = Vec::new();
    let mut handled = 0usize;

    while handled < state.config.max_requests_per_conn && !state.stop.load(Ordering::Acquire) {
        let head_outcome =
            read_request_head_guarded(&mut stream, &mut carry, &state.config, handled > 0);
        let (head_bytes, mut leftover) = match head_outcome {
            ReadHeadOutcome::Complete { head, leftover } => (head, leftover),
            ReadHeadOutcome::EofClean | ReadHeadOutcome::IoError => return,
            ReadHeadOutcome::Timeout408 => {
                state.slowloris_timeouts.fetch_add(1, Ordering::Relaxed);
                let _ = stream.write_all(
                    b"HTTP/1.1 408 Request Timeout\r\nContent-Type: text/plain\r\nContent-Length: 15\r\nConnection: close\r\n\r\nRequest Timeout",
                );
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }
            ReadHeadOutcome::TooLarge431 => {
                let _ = stream.write_all(
                    b"HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Type: text/plain\r\nContent-Length: 18\r\nConnection: close\r\n\r\nHeaders Too Large\n",
                );
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
                return;
            }
        };

        let Some(mut req) = parse_http_request_head(&head_bytes) else {
            let _ = stream.write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 11\r\nConnection: close\r\n\r\nBad Request",
            );
            let _ = stream.flush();
            return;
        };

        // Read Content-Length body if present.
        let content_len = req
            .header("content-length")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        if content_len > state.config.max_body_bytes {
            let _ = stream.write_all(
                b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            let _ = stream.flush();
            return;
        }
        if content_len > 0 {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
            let mut body = Vec::with_capacity(content_len);
            let take = leftover.len().min(content_len);
            body.extend_from_slice(&leftover[..take]);
            leftover.drain(..take);
            while body.len() < content_len {
                let mut tmp = [0u8; 4096];
                let want = (content_len - body.len()).min(tmp.len());
                match stream.read(&mut tmp[..want]) {
                    Ok(0) | Err(_) => return,
                    Ok(n) => body.extend_from_slice(&tmp[..n]),
                }
            }
            req.body = body;
        }
        carry = leftover;

        state.total_requests.fetch_add(1, Ordering::Relaxed);
        handled += 1;

        // 1. Check WebSocket upgrade route.
        if req.method == "GET" {
            if let Some(ws_handler) = state.ws_routes.get(&req.path) {
                let is_upgrade = req
                    .header("upgrade")
                    .map(|v| v.eq_ignore_ascii_case("websocket"))
                    .unwrap_or(false);
                if is_upgrade {
                    if let Some(key) = req.header("sec-websocket-key") {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                        if let Ok(mut ws) = WsConnection::accept_upgrade(stream, key, carry) {
                            ws_handler(&req, &mut ws);
                        }
                        return;
                    }
                }
            }
        }

        // 2. Check SSE streaming route.
        if req.method == "GET" {
            if let Some(sse_handler) = state.sse_routes.get(&req.path) {
                let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
                if let Ok(mut writer) = SseWriter::begin(stream) {
                    sse_handler(&req, &mut writer);
                    let _ = writer.finish();
                }
                return;
            }
        }

        // 3. Standard HTTP route + middleware hooks.
        let mut resp =
            if let Some(handler) = state.routes.get(&(req.method.clone(), req.path.clone())) {
                handler(&req)
            } else {
                ProdResponse::with_status(404, "Not Found", b"Not Found".to_vec())
            };
        for mw in &state.middlewares {
            mw(&req, &mut resp);
        }

        let client_wants_close = req
            .header("connection")
            .map(|v| v.to_ascii_lowercase().contains("close"))
            .unwrap_or(false);
        let keep_alive = !client_wants_close && handled < state.config.max_requests_per_conn;

        if write_http_response(&mut stream, &resp, keep_alive).is_err() || !keep_alive {
            return;
        }
    }
}

fn parse_http_request_head(head: &[u8]) -> Option<ProdRequest> {
    let text = std::str::from_utf8(head).ok()?;
    let mut lines = text.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_ascii_uppercase();
    let target = parts.next()?;
    let version = parts.next()?.to_string();

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q.to_string())),
        None => (target.to_string(), None),
    };

    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    Some(ProdRequest {
        method,
        path,
        query,
        version,
        headers,
        body: Vec::new(),
    })
}

fn write_http_response(
    stream: &mut TcpStream,
    resp: &ProdResponse,
    keep_alive: bool,
) -> io::Result<()> {
    let mut out = format!("HTTP/1.1 {} {}\r\n", resp.status, resp.reason);
    let mut has_content_len = false;
    let mut has_connection = false;
    for (k, v) in &resp.headers {
        if k.eq_ignore_ascii_case("content-length") {
            has_content_len = true;
        } else if k.eq_ignore_ascii_case("connection") {
            has_connection = true;
        }
        out.push_str(k);
        out.push_str(": ");
        out.push_str(v);
        out.push_str("\r\n");
    }
    if !has_content_len {
        out.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
    }
    if !has_connection {
        out.push_str(if keep_alive {
            "Connection: keep-alive\r\n"
        } else {
            "Connection: close\r\n"
        });
    }
    out.push_str("\r\n");
    stream.write_all(out.as_bytes())?;
    if !resp.body.is_empty() {
        stream.write_all(&resp.body)?;
    }
    stream.flush()
}

// =============================================================================
// 3. SSRF-Safe DNS/IP Resolver Policy (`SsrfPolicy`)
// =============================================================================

/// Outbound SSRF protection policy validated BEFORE any TCP socket dial.
#[derive(Debug, Clone)]
pub struct SsrfPolicy {
    pub block_loopback: bool,
    pub block_private: bool,
    pub block_link_local: bool,
    pub block_multicast_and_unspecified: bool,
}

impl Default for SsrfPolicy {
    /// Strict production SSRF policy blocking loopback, RFC 1918 private, CGNAT,
    /// link-local / cloud metadata (`169.254.0.0/16`, `fe80::/10`), ULA (`fc00::/7`),
    /// multicast, and unspecified addresses.
    fn default() -> Self {
        Self {
            block_loopback: true,
            block_private: true,
            block_link_local: true,
            block_multicast_and_unspecified: true,
        }
    }
}

impl SsrfPolicy {
    /// Explicit test-only override allowing loopback (`127.0.0.0/8`, `::1`, `localhost`)
    /// while CONTINUING to block RFC 1918 private, ULA, and cloud-metadata ranges.
    pub fn allow_loopback_for_tests() -> Self {
        Self {
            block_loopback: false,
            ..Self::default()
        }
    }

    /// Validates a single [`IpAddr`] against this SSRF policy.
    pub fn check_ip(&self, ip: IpAddr) -> Result<(), ProdHttpError> {
        match ip {
            IpAddr::V4(v4) => self.check_ipv4(v4),
            IpAddr::V6(v6) => self.check_ipv6(v6),
        }
    }

    fn check_ipv4(&self, ip: Ipv4Addr) -> Result<(), ProdHttpError> {
        let [a, b, _, _] = ip.octets();
        if self.block_loopback && a == 127 {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "loopback IPv4 {ip} is blocked"
            )));
        }
        if self.block_private
            && (a == 10
                || (a == 172 && (16..=31).contains(&b))
                || (a == 192 && b == 168)
                || (a == 100 && (64..=127).contains(&b)))
        {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "private IPv4 {ip} is blocked"
            )));
        }
        if self.block_link_local && a == 169 && b == 254 {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "link-local / cloud metadata IPv4 {ip} is blocked"
            )));
        }
        if self.block_multicast_and_unspecified && (a == 0 || a >= 224) {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "unspecified/multicast/reserved IPv4 {ip} is blocked"
            )));
        }
        Ok(())
    }

    fn check_ipv6(&self, ip: Ipv6Addr) -> Result<(), ProdHttpError> {
        if let Some(mapped) = ip.to_ipv4_mapped() {
            return self.check_ipv4(mapped);
        }
        let seg0 = ip.segments()[0];
        if self.block_loopback && ip.is_loopback() {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "loopback IPv6 {ip} is blocked"
            )));
        }
        // fc00::/7 (Unique Local Addresses)
        if self.block_private && (seg0 & 0xfe00) == 0xfc00 {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "private ULA IPv6 {ip} is blocked"
            )));
        }
        // fe80::/10 (Link-Local)
        if self.block_link_local && (seg0 & 0xffc0) == 0xfe80 {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "link-local IPv6 {ip} is blocked"
            )));
        }
        if self.block_multicast_and_unspecified && (ip.is_unspecified() || ip.is_multicast()) {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "unspecified/multicast IPv6 {ip} is blocked"
            )));
        }
        Ok(())
    }

    /// Resolves `(host, port)` and validates EVERY resolved address against the SSRF policy
    /// BEFORE returning any dialable [`SocketAddr`].
    pub fn resolve_and_validate(
        &self,
        host: &str,
        port: u16,
    ) -> Result<Vec<SocketAddr>, ProdHttpError> {
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        if let Ok(ip) = bare.parse::<IpAddr>() {
            self.check_ip(ip)?;
            return Ok(vec![SocketAddr::new(ip, port)]);
        }
        let lower = bare.to_ascii_lowercase();
        if self.block_loopback && (lower == "localhost" || lower.ends_with(".localhost")) {
            return Err(ProdHttpError::SsrfBlocked(format!(
                "loopback hostname `{host}` is blocked"
            )));
        }
        let addrs: Vec<SocketAddr> = (bare, port).to_socket_addrs()?.collect();
        if addrs.is_empty() {
            return Err(ProdHttpError::InvalidUrl(format!(
                "DNS resolution returned no addresses for `{host}`"
            )));
        }
        for addr in &addrs {
            self.check_ip(addr.ip())?;
        }
        Ok(addrs)
    }
}

// =============================================================================
// 4. Outbound `ProdHttpClient` (Keep-Alive Pool + Proxy + SSRF Guard)
// =============================================================================

/// Connection pool reuse telemetry returned by [`ProdHttpClient::pool_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub connections_created: u64,
    pub connections_reused: u64,
}

/// Configuration for [`ProdHttpClient`].
#[derive(Debug, Clone)]
pub struct ProdHttpClientConfig {
    pub ssrf_policy: SsrfPolicy,
    /// Optional HTTP proxy URL (e.g. `Some("http://127.0.0.1:8080".into())`).
    pub proxy: Option<String>,
    pub connect_timeout: Duration,
    pub io_timeout: Duration,
    pub max_idle_per_host: usize,
}

impl Default for ProdHttpClientConfig {
    fn default() -> Self {
        Self {
            ssrf_policy: SsrfPolicy::default(),
            proxy: None,
            connect_timeout: Duration::from_secs(5),
            io_timeout: Duration::from_secs(15),
            max_idle_per_host: 8,
        }
    }
}

struct PooledConn {
    stream: TcpStream,
    leftover: Vec<u8>,
}

/// Production outbound HTTP/1.1 client with keep-alive pooling, optional HTTP proxy,
/// and default-on SSRF-safe DNS/IP validation.
pub struct ProdHttpClient {
    config: ProdHttpClientConfig,
    pool: Mutex<HashMap<String, Vec<PooledConn>>>,
    connections_created: AtomicU64,
    connections_reused: AtomicU64,
}

impl Default for ProdHttpClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ProdHttpClient {
    /// Creates a client with strict default [`SsrfPolicy`] and keep-alive pooling enabled.
    pub fn new() -> Self {
        Self::with_config(ProdHttpClientConfig::default())
    }

    /// Creates a client with custom [`ProdHttpClientConfig`].
    pub fn with_config(config: ProdHttpClientConfig) -> Self {
        Self {
            config,
            pool: Mutex::new(HashMap::new()),
            connections_created: AtomicU64::new(0),
            connections_reused: AtomicU64::new(0),
        }
    }

    /// Returns connection pool creation and reuse counters.
    pub fn pool_stats(&self) -> PoolStats {
        PoolStats {
            connections_created: self.connections_created.load(Ordering::Relaxed),
            connections_reused: self.connections_reused.load(Ordering::Relaxed),
        }
    }

    /// Performs an HTTP `GET` request.
    pub fn get(&self, url: &str) -> Result<ProdResponse, ProdHttpError> {
        self.request("GET", url, &[], &[])
    }

    /// Performs an HTTP `POST` request with `content_type` and `body`.
    pub fn post(
        &self,
        url: &str,
        content_type: &str,
        body: &[u8],
    ) -> Result<ProdResponse, ProdHttpError> {
        self.request("POST", url, &[("Content-Type", content_type)], body)
    }

    /// Performs an HTTP/1.1 request, enforcing [`SsrfPolicy`] BEFORE dialing and reusing
    /// idle keep-alive connections from the pool whenever available.
    pub fn request(
        &self,
        method: &str,
        url: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<ProdResponse, ProdHttpError> {
        let target = parse_http_url(url)?;

        // Always enforce SSRF policy on the target host BEFORE dialing or touching the pool!
        let target_addrs = self
            .config
            .ssrf_policy
            .resolve_and_validate(&target.host, target.port)?;

        let (dial_key, dial_addrs, request_target) = if let Some(ref proxy_url) = self.config.proxy
        {
            let proxy = parse_http_url(proxy_url)?;
            let proxy_addrs = self
                .config
                .ssrf_policy
                .resolve_and_validate(&proxy.host, proxy.port)?;
            (
                format!("proxy:{}:{}", proxy.host, proxy.port),
                proxy_addrs,
                url.to_string(),
            )
        } else {
            (
                format!("{}:{}", target.host, target.port),
                target_addrs,
                target.path_and_query.clone(),
            )
        };

        let req_wire = build_client_request(
            method,
            &request_target,
            &target.host_header(),
            extra_headers,
            body,
        );

        // 1. Try reusing an idle pooled connection first.
        if let Some(mut pooled) = self.pop_pooled(&dial_key) {
            if let Ok((resp, keep_alive)) =
                exchange_http1(&mut pooled.stream, &mut pooled.leftover, &req_wire)
            {
                self.connections_reused.fetch_add(1, Ordering::Relaxed);
                if keep_alive {
                    self.push_pooled(dial_key, pooled);
                }
                return Ok(resp);
            }
        }

        // 2. Dial a fresh SSRF-validated TCP connection.
        let mut stream = connect_validated(&dial_addrs, self.config.connect_timeout)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(self.config.io_timeout));
        let _ = stream.set_write_timeout(Some(self.config.io_timeout));
        self.connections_created.fetch_add(1, Ordering::Relaxed);

        let mut leftover = Vec::new();
        let (resp, keep_alive) = exchange_http1(&mut stream, &mut leftover, &req_wire)?;
        if keep_alive {
            self.push_pooled(dial_key, PooledConn { stream, leftover });
        }
        Ok(resp)
    }

    fn pop_pooled(&self, key: &str) -> Option<PooledConn> {
        let mut guard = self.pool.lock().ok()?;
        guard.get_mut(key).and_then(Vec::pop)
    }

    fn push_pooled(&self, key: String, conn: PooledConn) {
        if let Ok(mut guard) = self.pool.lock() {
            let bucket = guard.entry(key).or_default();
            if bucket.len() < self.config.max_idle_per_host {
                bucket.push(conn);
            }
        }
    }
}

struct ParsedUrl {
    host: String,
    port: u16,
    path_and_query: String,
}

impl ParsedUrl {
    fn host_header(&self) -> String {
        if self.port == 80 {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, ProdHttpError> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| ProdHttpError::InvalidUrl(format!("expected http:// URL, got `{url}`")))?;
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, "/".to_string()),
    };
    if authority.is_empty() {
        return Err(ProdHttpError::InvalidUrl("empty host in URL".into()));
    }
    let (host, port) = if authority.starts_with('[') {
        // IPv6 literal: `[::1]:8080` or `[::1]`
        let end = authority
            .find(']')
            .ok_or_else(|| ProdHttpError::InvalidUrl("unclosed IPv6 bracket".into()))?;
        let host = authority[..=end].to_string();
        let after = &authority[end + 1..];
        let port = if let Some(p_str) = after.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|_| ProdHttpError::InvalidUrl(format!("invalid port `{p_str}`")))?
        } else {
            80
        };
        (host, port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .map_err(|_| ProdHttpError::InvalidUrl(format!("invalid port `{p_str}`")))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), 80)
    };
    Ok(ParsedUrl {
        host,
        port,
        path_and_query,
    })
}

fn connect_validated(addrs: &[SocketAddr], timeout: Duration) -> Result<TcpStream, ProdHttpError> {
    let mut last_err = None;
    for &addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => return Ok(s),
            Err(e) => last_err = Some(e),
        }
    }
    Err(ProdHttpError::Io(last_err.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::AddrNotAvailable, "no reachable addresses")
    })))
}

fn build_client_request(
    method: &str,
    target: &str,
    host_header: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> Vec<u8> {
    let mut out =
        format!("{method} {target} HTTP/1.1\r\nHost: {host_header}\r\nConnection: keep-alive\r\n");
    for &(k, v) in extra_headers {
        out.push_str(k);
        out.push_str(": ");
        out.push_str(v);
        out.push_str("\r\n");
    }
    if !body.is_empty() {
        out.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    out.push_str("\r\n");
    let mut bytes = out.into_bytes();
    bytes.extend_from_slice(body);
    bytes
}

fn exchange_http1(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    req_wire: &[u8],
) -> Result<(ProdResponse, bool), ProdHttpError> {
    stream.write_all(req_wire)?;
    stream.flush()?;

    // Read response header block.
    let mut tmp = [0u8; 4096];
    let head_end = loop {
        if let Some(end) = find_crlf_crlf(buf) {
            break end;
        }
        if buf.len() > 64 * 1024 {
            return Err(ProdHttpError::InvalidResponse(
                "response headers exceeded 64 KiB".into(),
            ));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(ProdHttpError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EOF while reading HTTP response headers",
            )));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let mut leftover = buf.split_off(head_end);
    let head_str = std::str::from_utf8(buf)
        .map_err(|_| ProdHttpError::InvalidResponse("non-UTF-8 response headers".into()))?;
    let mut lines = head_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| ProdHttpError::InvalidResponse("missing HTTP status line".into()))?;
    let mut parts = status_line.splitn(3, ' ');
    let _ver = parts.next();
    let status = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            ProdHttpError::InvalidResponse(format!("invalid status line `{status_line}`"))
        })?;
    let reason = parts.next().unwrap_or("").to_string();

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut server_close = false;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let k_t = k.trim();
            let v_t = v.trim();
            if k_t.eq_ignore_ascii_case("content-length") {
                content_length = v_t.parse::<usize>().ok();
            } else if k_t.eq_ignore_ascii_case("transfer-encoding")
                && v_t.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k_t.eq_ignore_ascii_case("connection")
                && v_t.to_ascii_lowercase().contains("close")
            {
                server_close = true;
            }
            headers.push((k_t.to_string(), v_t.to_string()));
        }
    }

    let body = if is_chunked {
        read_chunked_body(stream, &mut leftover)?
    } else if let Some(len) = content_length {
        while leftover.len() < len {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(ProdHttpError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "EOF reading Content-Length body",
                )));
            }
            leftover.extend_from_slice(&tmp[..n]);
        }
        let body = leftover[..len].to_vec();
        leftover.drain(..len);
        body
    } else {
        server_close = true;
        loop {
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => leftover.extend_from_slice(&tmp[..n]),
                Err(e) => return Err(ProdHttpError::Io(e)),
            }
        }
        std::mem::take(&mut leftover)
    };

    *buf = leftover;
    let keep_alive = !server_close;
    Ok((
        ProdResponse {
            status,
            reason,
            headers,
            body,
        },
        keep_alive,
    ))
}

fn read_chunked_body(stream: &mut TcpStream, buf: &mut Vec<u8>) -> Result<Vec<u8>, ProdHttpError> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let crlf = loop {
            if let Some(pos) = buf.windows(2).position(|w| w == b"\r\n") {
                break pos;
            }
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(ProdHttpError::InvalidResponse(
                    "EOF reading chunk size".into(),
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        };
        let size_str = std::str::from_utf8(&buf[..crlf])
            .map_err(|_| ProdHttpError::InvalidResponse("invalid chunk size UTF-8".into()))?;
        let hex = size_str.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| ProdHttpError::InvalidResponse(format!("invalid chunk size `{hex}`")))?;
        buf.drain(..crlf + 2);
        if chunk_len == 0 {
            // Drain trailing `\r\n`.
            while buf.len() < 2 {
                let n = stream.read(&mut tmp)?;
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            if buf.starts_with(b"\r\n") {
                buf.drain(..2);
            }
            return Ok(out);
        }
        while buf.len() < chunk_len + 2 {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(ProdHttpError::InvalidResponse(
                    "EOF reading chunk payload".into(),
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&buf[..chunk_len]);
        buf.drain(..chunk_len + 2);
    }
}

fn find_crlf_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}
