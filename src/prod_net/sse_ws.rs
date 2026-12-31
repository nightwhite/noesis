#![forbid(unsafe_code)]
//! `noesis::prod_net::sse_ws` — Server-Sent Events (SSE) & RFC 6455 WebSocket Engine.
//!
//! Zero-dependency, `#![forbid(unsafe_code)]` implementation of:
//! - **Server-Sent Events (WHATWG SSE)**:
//!   - [`SseEvent`] (`event`, `id`, `data`, `retry_ms`)
//!   - [`SseWriter`] HTTP chunked streaming writer with immediate flush
//!   - [`SseParser`] incremental event state machine
//!   - [`SseClient`] live streaming client over `TcpStream`
//! - **RFC 6455 WebSocket**:
//!   - Pure-Rust RFC 3174 SHA-1 + RFC 4648 Base64 [`compute_ws_accept_key`]
//!   - HTTP `101 Switching Protocols` upgrade handshake
//!   - Masked/unmasked `Text`/`Binary`/`Ping`/`Pong`/`Close` [`WsFrame`] codec
//!   - Live [`WsConnection`] client & server messaging.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::sec_std::csprng;

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

// =============================================================================
// 1. Error Type
// =============================================================================

/// Errors returned by SSE or WebSocket handshakes, framing, or streaming I/O.
#[derive(Debug)]
pub enum SseWsError {
    Io(io::Error),
    InvalidHandshake(String),
    InvalidFrame(String),
    ProtocolError(String),
}

impl fmt::Display for SseWsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "SSE/WS I/O error: {e}"),
            Self::InvalidHandshake(m) => write!(f, "invalid SSE/WS handshake: {m}"),
            Self::InvalidFrame(m) => write!(f, "invalid WebSocket frame: {m}"),
            Self::ProtocolError(m) => write!(f, "SSE/WS protocol error: {m}"),
        }
    }
}

impl std::error::Error for SseWsError {}

impl From<io::Error> for SseWsError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

// =============================================================================
// 2. Pure-Rust RFC 3174 SHA-1 + RFC 4648 Base64 + RFC 6455 Accept Key
// =============================================================================

/// Pure-Rust RFC 3174 / FIPS 180-4 SHA-1 digest (used strictly for RFC 6455
/// `Sec-WebSocket-Accept` handshake computation).
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;

        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6_u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Pure-Rust RFC 4648 standard Base64 encoder.
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Computes the RFC 6455 Section 1.3 `Sec-WebSocket-Accept` response header value
/// from a client's `Sec-WebSocket-Key`.
pub fn compute_ws_accept_key(client_key: &str) -> String {
    let mut combined = String::with_capacity(client_key.trim().len() + WS_GUID.len());
    combined.push_str(client_key.trim());
    combined.push_str(WS_GUID);
    let digest = sha1(combined.as_bytes());
    base64_encode(&digest)
}

// =============================================================================
// 3. Server-Sent Events (SSE)
// =============================================================================

/// A single Server-Sent Event (`event:`, `id:`, `data:`, `retry:`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub id: Option<String>,
    pub data: String,
    pub retry_ms: Option<u64>,
}

impl SseEvent {
    /// Creates an SSE event carrying `data`.
    pub fn new(data: impl Into<String>) -> Self {
        Self {
            event: None,
            id: None,
            data: data.into(),
            retry_ms: None,
        }
    }

    pub fn with_event(mut self, event: impl Into<String>) -> Self {
        self.event = Some(event.into());
        self
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_retry_ms(mut self, retry_ms: u64) -> Self {
        self.retry_ms = Some(retry_ms);
        self
    }

    /// Formats the event according to the WHATWG SSE text wire format.
    pub fn encode(&self) -> String {
        let mut out = String::new();
        if let Some(ref id) = self.id {
            out.push_str("id: ");
            out.push_str(id);
            out.push('\n');
        }
        if let Some(ref ev) = self.event {
            out.push_str("event: ");
            out.push_str(ev);
            out.push('\n');
        }
        if let Some(retry) = self.retry_ms {
            out.push_str(&format!("retry: {retry}\n"));
        }
        if self.data.is_empty() {
            out.push_str("data:\n");
        } else {
            for line in self.data.split('\n') {
                out.push_str("data: ");
                out.push_str(line.trim_end_matches('\r'));
                out.push('\n');
            }
        }
        out.push('\n');
        out
    }
}

/// Chunked HTTP/1.1 Server-Sent Events writer with immediate flush per event.
pub struct SseWriter<W: Write> {
    writer: W,
    finished: bool,
}

impl<W: Write> SseWriter<W> {
    /// Writes the HTTP/1.1 `200 OK` SSE headers (`Content-Type: text/event-stream`,
    /// `Cache-Control: no-cache`, `Transfer-Encoding: chunked`) and flushes immediately.
    pub fn begin(mut writer: W) -> io::Result<Self> {
        writer.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nTransfer-Encoding: chunked\r\n\r\n",
        )?;
        writer.flush()?;
        Ok(Self {
            writer,
            finished: false,
        })
    }

    /// Writes a single [`SseEvent`] as an HTTP chunk and immediately flushes the stream.
    pub fn send_event(&mut self, event: &SseEvent) -> io::Result<()> {
        let encoded = event.encode();
        self.write_chunk(encoded.as_bytes())
    }

    /// Writes an SSE heartbeat comment (`: <comment>\n\n`) and flushes immediately.
    pub fn send_comment(&mut self, comment: &str) -> io::Result<()> {
        let line = format!(": {comment}\n\n");
        self.write_chunk(line.as_bytes())
    }

    /// Writes the terminating `0\r\n\r\n` HTTP chunk and flushes.
    pub fn finish(&mut self) -> io::Result<()> {
        if !self.finished {
            self.writer.write_all(b"0\r\n\r\n")?;
            self.writer.flush()?;
            self.finished = true;
        }
        Ok(())
    }

    fn write_chunk(&mut self, payload: &[u8]) -> io::Result<()> {
        if payload.is_empty() {
            return Ok(());
        }
        let header = format!("{:x}\r\n", payload.len());
        self.writer.write_all(header.as_bytes())?;
        self.writer.write_all(payload)?;
        self.writer.write_all(b"\r\n")?;
        self.writer.flush()
    }
}

/// Incremental WHATWG Server-Sent Events parser.
#[derive(Debug, Default)]
pub struct SseParser {
    line_buf: Vec<u8>,
    event: Option<String>,
    id: Option<String>,
    retry_ms: Option<u64>,
    data_lines: Vec<String>,
    has_fields: bool,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw SSE UTF-8 payload bytes and returns any completed events in order.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        let mut events = Vec::new();
        for &b in bytes {
            if b == b'\n' {
                if self.line_buf.last() == Some(&b'\r') {
                    self.line_buf.pop();
                }
                let line = String::from_utf8_lossy(&self.line_buf).into_owned();
                self.line_buf.clear();
                if let Some(ev) = self.process_line(&line) {
                    events.push(ev);
                }
            } else {
                self.line_buf.push(b);
            }
        }
        events
    }

    fn process_line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            if !self.has_fields {
                return None;
            }
            let ev = SseEvent {
                event: self.event.take(),
                id: self.id.clone(),
                data: self.data_lines.join("\n"),
                retry_ms: self.retry_ms.take(),
            };
            self.data_lines.clear();
            self.has_fields = false;
            return Some(ev);
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, raw_val) = match line.split_once(':') {
            Some((k, v)) => (k, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => {
                self.event = Some(raw_val.to_string());
                self.has_fields = true;
            }
            "id" => {
                self.id = Some(raw_val.to_string());
                self.has_fields = true;
            }
            "data" => {
                self.data_lines.push(raw_val.to_string());
                self.has_fields = true;
            }
            "retry" => {
                if let Ok(ms) = raw_val.parse::<u64>() {
                    self.retry_ms = Some(ms);
                    self.has_fields = true;
                }
            }
            _ => {}
        }
        None
    }
}

/// Incremental HTTP/1.1 Server-Sent Events client over `TcpStream`.
pub struct SseClient {
    stream: TcpStream,
    raw_buf: Vec<u8>,
    chunked: bool,
    eof: bool,
    parser: SseParser,
    queued: VecDeque<SseEvent>,
}

impl SseClient {
    /// Connects to an SSE endpoint (`GET <path>`) and validates the `200 OK`
    /// `Content-Type: text/event-stream` response headers.
    pub fn connect(addr: &str, path: &str) -> Result<Self, SseWsError> {
        let mut stream = TcpStream::connect(addr)?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n"
        );
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let (header_bytes, leftover) = read_http_head(&mut stream, 16 * 1024)?;
        let header_str = std::str::from_utf8(&header_bytes)
            .map_err(|_| SseWsError::InvalidHandshake("non-UTF-8 SSE response headers".into()))?;
        let mut lines = header_str.split("\r\n");
        let status_line = lines.next().unwrap_or("");
        if !status_line.contains(" 200 ") {
            return Err(SseWsError::InvalidHandshake(format!(
                "expected HTTP 200 for SSE, got `{status_line}`"
            )));
        }

        let mut is_event_stream = false;
        let mut chunked = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                if k.eq_ignore_ascii_case("content-type")
                    && v.to_ascii_lowercase().contains("text/event-stream")
                {
                    is_event_stream = true;
                }
                if k.eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                }
            }
        }
        if !is_event_stream {
            return Err(SseWsError::InvalidHandshake(
                "SSE response missing Content-Type: text/event-stream".into(),
            ));
        }

        let mut client = Self {
            stream,
            raw_buf: leftover,
            chunked,
            eof: false,
            parser: SseParser::new(),
            queued: VecDeque::new(),
        };
        client.drain_buffered()?;
        Ok(client)
    }

    /// Reads the next incremental [`SseEvent`] from the stream, or `Ok(None)` on clean EOF.
    pub fn next_event(&mut self) -> Result<Option<SseEvent>, SseWsError> {
        loop {
            if let Some(ev) = self.queued.pop_front() {
                return Ok(Some(ev));
            }
            if self.eof {
                return Ok(None);
            }
            let mut tmp = [0u8; 2048];
            let n = self.stream.read(&mut tmp)?;
            if n == 0 {
                self.eof = true;
                return Ok(self.queued.pop_front());
            }
            self.raw_buf.extend_from_slice(&tmp[..n]);
            self.drain_buffered()?;
        }
    }

    fn drain_buffered(&mut self) -> Result<(), SseWsError> {
        if !self.chunked {
            let chunk = std::mem::take(&mut self.raw_buf);
            for ev in self.parser.push_bytes(&chunk) {
                self.queued.push_back(ev);
            }
            return Ok(());
        }

        while let Some(crlf) = find_crlf(&self.raw_buf) {
            let size_line = std::str::from_utf8(&self.raw_buf[..crlf])
                .map_err(|_| SseWsError::ProtocolError("invalid chunk size UTF-8".into()))?;
            let size_hex = size_line.split(';').next().unwrap_or("").trim();
            let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| {
                SseWsError::ProtocolError(format!("invalid hex chunk size `{size_hex}`"))
            })?;
            let total_needed = crlf + 2 + chunk_size + 2;
            if chunk_size == 0 {
                if self.raw_buf.len() >= crlf + 4 {
                    self.raw_buf.drain(..crlf + 4);
                    self.eof = true;
                }
                break;
            }
            if self.raw_buf.len() < total_needed {
                break;
            }
            let payload: Vec<u8> = self.raw_buf[crlf + 2..crlf + 2 + chunk_size].to_vec();
            self.raw_buf.drain(..total_needed);
            for ev in self.parser.push_bytes(&payload) {
                self.queued.push_back(ev);
            }
        }
        Ok(())
    }
}

// =============================================================================
// 4. RFC 6455 WebSocket Frames & Live `WsConnection`
// =============================================================================

/// RFC 6455 WebSocket frame opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsOpcode {
    Continuation = 0x0,
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xA,
}

impl WsOpcode {
    pub fn from_u8(v: u8) -> Result<Self, SseWsError> {
        match v {
            0x0 => Ok(Self::Continuation),
            0x1 => Ok(Self::Text),
            0x2 => Ok(Self::Binary),
            0x8 => Ok(Self::Close),
            0x9 => Ok(Self::Ping),
            0xA => Ok(Self::Pong),
            other => Err(SseWsError::InvalidFrame(format!(
                "unsupported WebSocket opcode 0x{other:x}"
            ))),
        }
    }
}

/// Decoded or outgoing RFC 6455 WebSocket frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsFrame {
    pub fin: bool,
    pub opcode: WsOpcode,
    pub mask: Option<[u8; 4]>,
    pub payload: Vec<u8>,
}

impl WsFrame {
    pub fn text(s: impl Into<String>) -> Self {
        Self {
            fin: true,
            opcode: WsOpcode::Text,
            mask: None,
            payload: s.into().into_bytes(),
        }
    }

    pub fn binary(data: impl Into<Vec<u8>>) -> Self {
        Self {
            fin: true,
            opcode: WsOpcode::Binary,
            mask: None,
            payload: data.into(),
        }
    }

    pub fn ping(data: impl Into<Vec<u8>>) -> Self {
        Self {
            fin: true,
            opcode: WsOpcode::Ping,
            mask: None,
            payload: data.into(),
        }
    }

    pub fn pong(data: impl Into<Vec<u8>>) -> Self {
        Self {
            fin: true,
            opcode: WsOpcode::Pong,
            mask: None,
            payload: data.into(),
        }
    }

    pub fn close(code: u16, reason: &str) -> Self {
        let mut payload = Vec::with_capacity(2 + reason.len());
        payload.extend_from_slice(&code.to_be_bytes());
        payload.extend_from_slice(reason.as_bytes());
        Self {
            fin: true,
            opcode: WsOpcode::Close,
            mask: None,
            payload,
        }
    }

    pub fn with_mask(mut self, mask: [u8; 4]) -> Self {
        self.mask = Some(mask);
        self
    }

    /// Encodes the frame in RFC 6455 wire format, applying XOR masking if `self.mask` is set.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(14 + self.payload.len());
        let b0 = (if self.fin { 0x80 } else { 0 }) | (self.opcode as u8 & 0x0f);
        out.push(b0);

        let mask_bit = if self.mask.is_some() { 0x80u8 } else { 0 };
        let len = self.payload.len();
        if len <= 125 {
            out.push(mask_bit | (len as u8));
        } else if len <= 65_535 {
            out.push(mask_bit | 126);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            out.push(mask_bit | 127);
            out.extend_from_slice(&(len as u64).to_be_bytes());
        }

        if let Some(mask) = self.mask {
            out.extend_from_slice(&mask);
            for (i, &byte) in self.payload.iter().enumerate() {
                out.push(byte ^ mask[i & 3]);
            }
        } else {
            out.extend_from_slice(&self.payload);
        }
        out
    }

    /// Reads and decodes a single RFC 6455 frame from `reader`, unmasking payload in place.
    pub fn decode<R: Read>(reader: &mut R) -> Result<Self, SseWsError> {
        let mut head = [0u8; 2];
        reader.read_exact(&mut head)?;
        let fin = (head[0] & 0x80) != 0;
        let opcode = WsOpcode::from_u8(head[0] & 0x0f)?;
        let masked = (head[1] & 0x80) != 0;
        let len_tag = head[1] & 0x7f;

        let payload_len: usize = match len_tag {
            0..=125 => usize::from(len_tag),
            126 => {
                let mut ext = [0u8; 2];
                reader.read_exact(&mut ext)?;
                usize::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0u8; 8];
                reader.read_exact(&mut ext)?;
                let raw = u64::from_be_bytes(ext);
                if raw > 16 * 1024 * 1024 {
                    return Err(SseWsError::InvalidFrame(format!(
                        "WebSocket payload length {raw} exceeds 16 MiB limit"
                    )));
                }
                raw as usize
            }
            _ => unreachable!(),
        };

        let mask = if masked {
            let mut m = [0u8; 4];
            reader.read_exact(&mut m)?;
            Some(m)
        } else {
            None
        };

        let mut payload = vec![0u8; payload_len];
        if payload_len > 0 {
            reader.read_exact(&mut payload)?;
        }
        if let Some(m) = mask {
            ws_xor_unmask(&mut payload, m);
        }

        Ok(Self {
            fin,
            opcode,
            mask,
            payload,
        })
    }
}

/// Pure-Rust RFC 6455 Section 5.3 XOR unmasking helper.
pub fn ws_xor_unmask(payload: &mut [u8], mask: [u8; 4]) {
    for (i, b) in payload.iter_mut().enumerate() {
        *b ^= mask[i & 3];
    }
}

/// Live RFC 6455 WebSocket connection (client or upgraded server endpoint).
pub struct WsConnection {
    stream: TcpStream,
    leftover: Vec<u8>,
    leftover_pos: usize,
    is_client: bool,
    accept_key: Option<String>,
}

impl WsConnection {
    /// Connects to a WebSocket server and performs the RFC 6455 HTTP `101 Switching Protocols`
    /// upgrade handshake, verifying `Sec-WebSocket-Accept`.
    pub fn connect(addr: &str, path: &str) -> Result<Self, SseWsError> {
        let mut stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));

        let nonce: [u8; 16] = csprng::random_bytes()?;
        let client_key = base64_encode(&nonce);
        let expected_accept = compute_ws_accept_key(&client_key);

        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {client_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let (head, leftover) = read_http_head(&mut stream, 16 * 1024)?;
        let head_str = std::str::from_utf8(&head)
            .map_err(|_| SseWsError::InvalidHandshake("non-UTF-8 WS upgrade response".into()))?;
        let mut lines = head_str.split("\r\n");
        let status = lines.next().unwrap_or("");
        if !status.contains(" 101 ") {
            return Err(SseWsError::InvalidHandshake(format!(
                "expected 101 Switching Protocols, got `{status}`"
            )));
        }

        let mut got_accept = None;
        let mut got_upgrade = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let v = v.trim();
                if k.eq_ignore_ascii_case("sec-websocket-accept") {
                    got_accept = Some(v.to_string());
                } else if k.eq_ignore_ascii_case("upgrade") && v.eq_ignore_ascii_case("websocket") {
                    got_upgrade = true;
                }
            }
        }
        if !got_upgrade {
            return Err(SseWsError::InvalidHandshake(
                "missing `Upgrade: websocket` header".into(),
            ));
        }
        let Some(accept) = got_accept else {
            return Err(SseWsError::InvalidHandshake(
                "missing `Sec-WebSocket-Accept` header".into(),
            ));
        };
        if accept != expected_accept {
            return Err(SseWsError::InvalidHandshake(format!(
                "Sec-WebSocket-Accept mismatch: expected `{expected_accept}`, got `{accept}`"
            )));
        }

        Ok(Self {
            stream,
            leftover,
            leftover_pos: 0,
            is_client: true,
            accept_key: Some(accept),
        })
    }

    /// Completes a server-side HTTP `101 Switching Protocols` upgrade from a client's
    /// `Sec-WebSocket-Key`.
    pub fn accept_upgrade(
        mut stream: TcpStream,
        client_key: &str,
        leftover: Vec<u8>,
    ) -> Result<Self, SseWsError> {
        let _ = stream.set_nodelay(true);
        let accept = compute_ws_accept_key(client_key);
        let resp = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        stream.write_all(resp.as_bytes())?;
        stream.flush()?;
        Ok(Self {
            stream,
            leftover,
            leftover_pos: 0,
            is_client: false,
            accept_key: Some(accept),
        })
    }

    /// Returns the negotiated `Sec-WebSocket-Accept` value.
    pub fn accept_key(&self) -> Option<&str> {
        self.accept_key.as_deref()
    }

    /// Sends a WebSocket frame (automatically masking client-to-server frames per RFC 6455 §5.1).
    pub fn send_frame(&mut self, frame: &WsFrame) -> Result<(), SseWsError> {
        let wire = if self.is_client && frame.mask.is_none() {
            let mask: [u8; 4] = csprng::random_bytes()?;
            let mut masked = frame.clone();
            masked.mask = Some(mask);
            masked.encode()
        } else {
            frame.encode()
        };
        self.stream.write_all(&wire)?;
        self.stream.flush()?;
        Ok(())
    }

    pub fn send_text(&mut self, msg: &str) -> Result<(), SseWsError> {
        self.send_frame(&WsFrame::text(msg))
    }

    pub fn send_binary(&mut self, data: &[u8]) -> Result<(), SseWsError> {
        self.send_frame(&WsFrame::binary(data))
    }

    pub fn send_ping(&mut self, payload: &[u8]) -> Result<(), SseWsError> {
        self.send_frame(&WsFrame::ping(payload))
    }

    pub fn send_pong(&mut self, payload: &[u8]) -> Result<(), SseWsError> {
        self.send_frame(&WsFrame::pong(payload))
    }

    pub fn send_close(&mut self, code: u16, reason: &str) -> Result<(), SseWsError> {
        self.send_frame(&WsFrame::close(code, reason))
    }

    /// Receives and decodes the next WebSocket frame.
    pub fn recv_frame(&mut self) -> Result<WsFrame, SseWsError> {
        let mut reader = PrefixedReader {
            prefix: &self.leftover,
            prefix_pos: &mut self.leftover_pos,
            stream: &mut self.stream,
        };
        WsFrame::decode(&mut reader)
    }
}

struct PrefixedReader<'a> {
    prefix: &'a [u8],
    prefix_pos: &'a mut usize,
    stream: &'a mut TcpStream,
}

impl Read for PrefixedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if *self.prefix_pos < self.prefix.len() {
            let avail = &self.prefix[*self.prefix_pos..];
            let take = avail.len().min(buf.len());
            buf[..take].copy_from_slice(&avail[..take]);
            *self.prefix_pos += take;
            return Ok(take);
        }
        self.stream.read(buf)
    }
}

// =============================================================================
// 5. Internal HTTP Head Helpers
// =============================================================================

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn read_http_head(
    stream: &mut TcpStream,
    max_bytes: usize,
) -> Result<(Vec<u8>, Vec<u8>), SseWsError> {
    let mut buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 512];
    loop {
        if let Some(end) = find_header_end(&buf) {
            let leftover = buf.split_off(end);
            return Ok((buf, leftover));
        }
        if buf.len() >= max_bytes {
            return Err(SseWsError::InvalidHandshake(
                "HTTP upgrade/SSE response headers exceeded limit".into(),
            ));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(SseWsError::InvalidHandshake(
                "unexpected EOF reading HTTP response headers".into(),
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}
