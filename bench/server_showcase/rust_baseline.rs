//! Idiomatic Multi-Threaded Safe Rust HTTP/1.1 + JSON + `HashMap` KV + AoS Vector Baseline Server.
//!
//! Zero `unsafe` code, zero external Cargo dependencies.
//! Implements the exact same 4 HTTP/1.1 keep-alive endpoints (`/health`, `/kv`, `/json/scan`,
//! `/vector/rerank`) and `404`/`400` error responses as [`super::noesis_server::NoesisShowcaseServer`]
//! using idiomatic Safe Rust (`std::net::TcpListener`, `BufReader<TcpStream>`, per-request
//! `String`/`Vec` HTTP parsing, `std::collections::HashMap<u64, u64>`, idiomatic byte state-machine
//! JSON tape scanner, and AoS `Vec<Vec<f32>>` dot-product reranking).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::noesis_server::{MAX_SHOWCASE_BODY_BYTES, MAX_SHOWCASE_HEADER_BYTES, MAX_TOP_K};
use super::ShowcaseDataset;

struct BaselineShared {
    kv: HashMap<u64, u64>,
    /// Idiomatic Rust AoS `Vec<Vec<f32>>` vector embedding index (`1024 × 128`).
    vectors: Vec<Vec<f32>>,
    vec_rows: usize,
    vec_cols: usize,
    shutdown: AtomicBool,
    requests_served: AtomicU64,
    connections_accepted: AtomicU64,
}

/// Live idiomatic multi-threaded Safe Rust HTTP/1.1 keep-alive baseline server.
pub struct RustBaselineServer {
    port: u16,
    shared: Arc<BaselineShared>,
    accept_thread: Option<JoinHandle<()>>,
}

impl RustBaselineServer {
    /// Binds `127.0.0.1:0` and spawns the multi-threaded `std::net` accept loop.
    pub fn start(dataset: Arc<ShowcaseDataset>) -> io::Result<Self> {
        let mut kv = HashMap::with_capacity(dataset.kv_entries.len());
        for &(k, v) in &dataset.kv_entries {
            kv.insert(k, v);
        }
        let vectors = dataset.dequantized_aos_f32();
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();

        let shared = Arc::new(BaselineShared {
            kv,
            vectors,
            vec_rows: dataset.vec_rows,
            vec_cols: dataset.vec_cols,
            shutdown: AtomicBool::new(false),
            requests_served: AtomicU64::new(0),
            connections_accepted: AtomicU64::new(0),
        });

        let shared_accept = Arc::clone(&shared);
        let accept_thread = thread::Builder::new()
            .name(format!("rust-baseline-accept-{port}"))
            .spawn(move || {
                let mut workers: Vec<JoinHandle<()>> = Vec::new();
                for incoming in listener.incoming() {
                    if shared_accept.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok(stream) = incoming else {
                        if shared_accept.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        continue;
                    };
                    if shared_accept.shutdown.load(Ordering::Acquire) {
                        drop(stream);
                        break;
                    }
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));
                    workers.retain(|h| !h.is_finished());

                    shared_accept
                        .connections_accepted
                        .fetch_add(1, Ordering::Relaxed);
                    let shared_conn = Arc::clone(&shared_accept);
                    if let Ok(handle) = thread::Builder::new()
                        .name(format!("rust-baseline-conn-{port}"))
                        .spawn(move || serve_baseline_connection(stream, &shared_conn))
                    {
                        workers.push(handle);
                    }
                }
                for h in workers {
                    let _ = h.join();
                }
            })?;

        Ok(Self {
            port,
            shared,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn requests_served(&self) -> u64 {
        self.shared.requests_served.load(Ordering::Relaxed)
    }

    pub fn connections_accepted(&self) -> u64 {
        self.shared.connections_accepted.load(Ordering::Relaxed)
    }

    /// Signals all connection threads to exit and joins every thread cleanly.
    pub fn shutdown(&mut self) {
        if !self.shared.shutdown.swap(true, Ordering::AcqRel) {
            let _ = TcpStream::connect(("127.0.0.1", self.port));
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RustBaselineServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ParsedHttpReq {
    method: String,
    path: String,
    query: Option<String>,
    version: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl ParsedHttpReq {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn query_param(&self, key: &str) -> Option<&str> {
        let q = self.query.as_deref()?;
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    fn keep_alive(&self) -> bool {
        let mut saw_close = false;
        let mut saw_keep_alive = false;
        for (k, v) in &self.headers {
            if k.eq_ignore_ascii_case("connection") {
                for tok in v.split(',') {
                    let t = tok.trim();
                    if t.eq_ignore_ascii_case("close") {
                        saw_close = true;
                    } else if t.eq_ignore_ascii_case("keep-alive") {
                        saw_keep_alive = true;
                    }
                }
            }
        }
        if self.version == "HTTP/1.1" {
            !saw_close
        } else {
            saw_keep_alive && !saw_close
        }
    }
}

enum ReadReqResult {
    Ok(ParsedHttpReq),
    Eof,
    Error(u16, &'static str),
}

fn read_line_with_shutdown(
    reader: &mut BufReader<TcpStream>,
    line: &mut String,
    shutdown: &AtomicBool,
) -> io::Result<usize> {
    loop {
        if shutdown.load(Ordering::Acquire) {
            return Ok(0);
        }
        match reader.read_line(line) {
            Ok(n) => return Ok(n),
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                if shutdown.load(Ordering::Acquire) {
                    return Ok(0);
                }
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

fn read_exact_with_shutdown(
    reader: &mut BufReader<TcpStream>,
    buf: &mut [u8],
    shutdown: &AtomicBool,
) -> io::Result<()> {
    let mut offset = 0usize;
    while offset < buf.len() {
        if shutdown.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "server shutting down",
            ));
        }
        match reader.read(&mut buf[offset..]) {
            Ok(0) => {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "EOF mid-body"));
            }
            Ok(n) => offset += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn read_http_request(reader: &mut BufReader<TcpStream>, shutdown: &AtomicBool) -> ReadReqResult {
    let mut req_line = String::new();
    match read_line_with_shutdown(reader, &mut req_line, shutdown) {
        Ok(0) => return ReadReqResult::Eof,
        Ok(_) => {}
        Err(_) => return ReadReqResult::Eof,
    }
    let mut header_bytes = req_line.len();
    let trimmed = req_line.trim_end_matches(&['\r', '\n'][..]);
    let mut parts = trimmed.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return ReadReqResult::Error(400, "Bad Request");
    };
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return ReadReqResult::Error(400, "Bad Request");
    }

    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        match read_line_with_shutdown(reader, &mut line, shutdown) {
            Ok(0) => return ReadReqResult::Error(400, "Bad Request"),
            Ok(n) => {
                header_bytes += n;
                if header_bytes > MAX_SHOWCASE_HEADER_BYTES {
                    return ReadReqResult::Error(431, "Request Header Fields Too Large");
                }
            }
            Err(_) => return ReadReqResult::Eof,
        }
        let clean = line.trim_end_matches(&['\r', '\n'][..]);
        if clean.is_empty() {
            break;
        }
        let Some((name, val)) = clean.split_once(':') else {
            return ReadReqResult::Error(400, "Bad Request");
        };
        headers.push((name.trim().to_string(), val.trim().to_string()));
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q.to_string())),
        None => (target.to_string(), None),
    };

    let mut req = ParsedHttpReq {
        method: method.to_string(),
        path,
        query,
        version: version.to_string(),
        headers,
        body: Vec::new(),
    };

    if let Some(cl_str) = req.header("content-length") {
        let Ok(cl) = cl_str.parse::<usize>() else {
            return ReadReqResult::Error(400, "Bad Request");
        };
        if cl > MAX_SHOWCASE_BODY_BYTES {
            return ReadReqResult::Error(413, "Payload Too Large");
        }
        if cl > 0 {
            let mut body = vec![0u8; cl];
            if read_exact_with_shutdown(reader, &mut body, shutdown).is_err() {
                return ReadReqResult::Eof;
            }
            req.body = body;
        }
    }

    ReadReqResult::Ok(req)
}

fn serve_baseline_connection(stream: TcpStream, shared: &BaselineShared) {
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::with_capacity(16 * 1024, stream);

    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        let req = match read_http_request(&mut reader, &shared.shutdown) {
            ReadReqResult::Ok(r) => r,
            ReadReqResult::Eof => break,
            ReadReqResult::Error(code, reason) => {
                let wire =
                    format_http_response(code, reason, false, false, r#"{"error":"bad_request"}"#);
                let _ = writer.write_all(wire.as_bytes());
                break;
            }
        };

        let keep_alive = req.keep_alive() && !shared.shutdown.load(Ordering::Acquire);
        let is_head = req.method == "HEAD";
        let (code, reason, body) = dispatch_baseline(&req, shared);
        let wire = format_http_response(code, reason, keep_alive, is_head, &body);
        shared.requests_served.fetch_add(1, Ordering::Release);
        if writer.write_all(wire.as_bytes()).is_err() {
            break;
        }

        if !keep_alive {
            break;
        }
    }
}

fn format_http_response(
    code: u16,
    reason: &str,
    keep_alive: bool,
    is_head: bool,
    body: &str,
) -> String {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut out = String::with_capacity(body.len() + 128);
    let _ = write!(
        out,
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    if !is_head {
        out.push_str(body);
    }
    out
}

fn dispatch_baseline(req: &ParsedHttpReq, shared: &BaselineShared) -> (u16, &'static str, String) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET" | "HEAD", "/health") => (200, "OK", r#"{"status":"ok"}"#.to_string()),
        ("GET" | "HEAD", "/kv") => {
            let Some(key_str) = req.query_param("key") else {
                return (400, "Bad Request", r#"{"error":"invalid_key"}"#.to_string());
            };
            let Ok(key) = key_str.parse::<u64>() else {
                return (400, "Bad Request", r#"{"error":"invalid_key"}"#.to_string());
            };
            match shared.kv.get(&key) {
                Some(&val) => (
                    200,
                    "OK",
                    format!(r#"{{"found":true,"key":{key},"value":{val}}}"#),
                ),
                None => (200, "OK", format!(r#"{{"found":false,"key":{key}}}"#)),
            }
        }
        ("POST", "/json/scan") => handle_baseline_json_scan(req),
        ("POST", "/vector/rerank") => handle_baseline_vector_rerank(req, shared),
        _ => (
            404,
            "Not Found",
            format!(
                r#"{{"error":"not_found","path":"{}"}}"#,
                escape_json_string(&req.path)
            ),
        ),
    }
}

/// Idiomatic Safe Rust byte state-machine JSON structural tape scanner (mirrors `Noesis-Bench`).
fn rust_json_structural_index(buf: &[u8], tape: &mut [u32]) -> usize {
    if buf.len() > tape.len() {
        return 0;
    }
    let mut in_string = false;
    let mut escaped = false;
    let mut w = 0usize;
    for (i, &b) in buf.iter().enumerate() {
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
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            tape[w] = i as u32;
            w += 1;
        }
    }
    w
}

/// Strict RFC 8259 scanner mirroring `stdlib/core/json_tape.noe::json_tape_scan_checked`.
fn rust_json_tape_scan_checked(buf: &[u8], tape: &mut [u32]) -> Result<usize, u32> {
    let mut w = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;

    for (i, &b) in buf.iter().enumerate() {
        if in_string {
            if b < 0x20 {
                return Err(4);
            }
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
            match b {
                b'{' => brace_depth += 1,
                b'}' => {
                    if brace_depth == 0 {
                        return Err(3);
                    }
                    brace_depth -= 1;
                }
                b'[' => bracket_depth += 1,
                b']' => {
                    if bracket_depth == 0 {
                        return Err(3);
                    }
                    bracket_depth -= 1;
                }
                _ => {}
            }
            if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
                if w >= tape.len() {
                    return Err(2);
                }
                tape[w] = i as u32;
                w += 1;
            }
        }
    }
    if in_string {
        return Err(1);
    }
    if brace_depth != 0 || bracket_depth != 0 {
        return Err(3);
    }
    Ok(w)
}

fn handle_baseline_json_scan(req: &ParsedHttpReq) -> (u16, &'static str, String) {
    let body = &req.body;
    let strict = req.query_param("strict") == Some("1");
    let mut tape = vec![0u32; body.len().max(1)];

    if strict {
        return match rust_json_tape_scan_checked(body, &mut tape) {
            Ok(count) => (
                200,
                "OK",
                format!(
                    r#"{{"bytes":{},"structural_tokens":{},"valid":true}}"#,
                    body.len(),
                    count
                ),
            ),
            Err(code) => (
                400,
                "Bad Request",
                format!(r#"{{"valid":false,"error_code":{code}}}"#),
            ),
        };
    }

    let count = rust_json_structural_index(body, &mut tape);
    let first_offset = if count > 0 { tape[0] } else { 0 };
    let last_offset = if count > 0 { tape[count - 1] } else { 0 };
    (
        200,
        "OK",
        format!(
            r#"{{"bytes":{},"structural_tokens":{},"first_offset":{},"last_offset":{}}}"#,
            body.len(),
            count,
            first_offset,
            last_offset
        ),
    )
}

/// Idiomatic Safe Rust JSON request parser allocating `Vec<f32>` (comparable to `serde_json`).
fn parse_baseline_rerank_body(body: &[u8]) -> Result<(Option<usize>, Vec<f32>), &'static str> {
    let text = std::str::from_utf8(body).map_err(|_| "non-UTF-8 body")?;
    let bytes = text.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err("expected `{`");
    }
    i = skip_ws(bytes, i + 1);

    let mut parsed_k: Option<usize> = None;
    let mut query: Option<Vec<f32>> = None;
    let mut expect_more = false;

    while i < bytes.len() {
        if bytes[i] == b'}' {
            if expect_more {
                return Err("trailing comma");
            }
            i = skip_ws(bytes, i + 1);
            if i != bytes.len() {
                return Err("trailing bytes");
            }
            return match query {
                Some(q) => Ok((parsed_k, q)),
                None => Err("missing query"),
            };
        }
        if bytes[i] != b'"' {
            return Err("expected key");
        }
        let k_start = i + 1;
        let Some(rel_end) = bytes[k_start..].iter().position(|&b| b == b'"') else {
            return Err("unterminated key");
        };
        let key = &text[k_start..k_start + rel_end];
        i = skip_ws(bytes, k_start + rel_end + 1);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err("expected `:`");
        }
        i = skip_ws(bytes, i + 1);

        match key {
            "k" => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let val = text[start..i].parse::<usize>().map_err(|_| "invalid k")?;
                parsed_k = Some(val);
                i = skip_ws(bytes, i);
            }
            "query" => {
                if query.is_some() || i >= bytes.len() || bytes[i] != b'[' {
                    return Err("invalid query");
                }
                i = skip_ws(bytes, i + 1);
                let mut vec = Vec::new();
                if i < bytes.len() && bytes[i] == b']' {
                    i = skip_ws(bytes, i + 1);
                } else {
                    loop {
                        let start = i;
                        while i < bytes.len()
                            && matches!(bytes[i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                        {
                            i += 1;
                        }
                        if i == start {
                            return Err("expected float");
                        }
                        let v = text[start..i].parse::<f32>().map_err(|_| "bad float")?;
                        if !v.is_finite() {
                            return Err("non-finite float");
                        }
                        vec.push(v);
                        i = skip_ws(bytes, i);
                        if i >= bytes.len() {
                            return Err("unterminated array");
                        }
                        if bytes[i] == b',' {
                            i = skip_ws(bytes, i + 1);
                        } else if bytes[i] == b']' {
                            i = skip_ws(bytes, i + 1);
                            break;
                        } else {
                            return Err("expected `,` or `]`");
                        }
                    }
                }
                query = Some(vec);
            }
            _ => return Err("unknown field"),
        }

        if i < bytes.len() && bytes[i] == b',' {
            i = skip_ws(bytes, i + 1);
            expect_more = true;
        } else {
            expect_more = false;
        }
    }
    Err("unterminated object")
}

#[inline]
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn handle_baseline_vector_rerank(
    req: &ParsedHttpReq,
    shared: &BaselineShared,
) -> (u16, &'static str, String) {
    let Ok((body_k, query)) = parse_baseline_rerank_body(&req.body) else {
        return (
            400,
            "Bad Request",
            r#"{"error":"invalid_vector_query"}"#.to_string(),
        );
    };
    if query.len() != shared.vec_cols {
        return (
            400,
            "Bad Request",
            r#"{"error":"invalid_vector_query"}"#.to_string(),
        );
    }
    let query_k = req.query_param("k").and_then(|s| s.parse::<usize>().ok());
    let k = body_k.or(query_k).unwrap_or(5);
    if k == 0 || k > MAX_TOP_K {
        return (
            400,
            "Bad Request",
            r#"{"error":"invalid_vector_query"}"#.to_string(),
        );
    }

    // Idiomatic Safe Rust AoS `Vec<Vec<f32>>` dot-product scoring + sort + truncate.
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(shared.vec_rows);
    for (doc_id, row) in shared.vectors.iter().enumerate() {
        let mut dot = 0.0_f32;
        for (&a, &b) in row.iter().zip(query.iter()) {
            dot += a * b;
        }
        scored.push((doc_id, dot));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(k.min(shared.vec_rows));

    let mut out = String::with_capacity(256);
    out.push_str(r#"{"top_k":["#);
    for (idx, &(doc_id, score)) in scored.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, r#"{{"id":{doc_id},"score":{score:.6}}}"#);
    }
    let _ = write!(
        out,
        r#"],"rows_scored":{},"dims":{}}}"#,
        shared.vec_rows, shared.vec_cols
    );
    (200, "OK", out)
}

fn escape_json_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}
