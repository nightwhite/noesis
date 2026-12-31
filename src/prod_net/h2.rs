#![forbid(unsafe_code)]
//! `noesis::prod_net::h2` — Zero-Dependency RFC 7540 HTTP/2 Binary Framing Engine.
//!
//! Pure-Rust `#![forbid(unsafe_code)]` implementation of:
//! - RFC 7540 client connection preface (`PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n`)
//! - Binary frame header & payload encoder/decoder (`DATA`, `HEADERS`, `RST_STREAM`,
//!   `SETTINGS`, `PING`, `GOAWAY`, `WINDOW_UPDATE`)
//! - RFC 7541 HPACK 61-entry static table + literal header block encoder/decoder
//! - Connection & per-stream flow-control window accounting (`FlowControlWindow`)
//! - Live loopback [`H2Server`] and [`H2Client`] supporting multiplexed concurrent streams.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

// =============================================================================
// 1. RFC 7540 Wire Constants & Errors
// =============================================================================

/// RFC 7540 Section 3.5 HTTP/2 client connection preface (24 bytes).
pub const H2_CLIENT_PREFACE: &[u8; 24] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

/// Fixed 9-byte RFC 7540 frame header size.
pub const H2_FRAME_HEADER_LEN: usize = 9;

/// RFC 7540 Section 6.5.2 default initial flow-control window size (`65_535`).
pub const DEFAULT_INITIAL_WINDOW_SIZE: i64 = 65_535;

/// RFC 7540 Section 6.5.2 maximum window size (`2^31 - 1`).
pub const MAX_WINDOW_SIZE: i64 = 0x7fff_ffff;

/// RFC 7540 Section 6.5.2 default max frame payload size (`16_384`).
pub const DEFAULT_MAX_FRAME_SIZE: u32 = 16_384;

/// Frame type identifiers (RFC 7540 Section 6).
pub const FRAME_DATA: u8 = 0x0;
pub const FRAME_HEADERS: u8 = 0x1;
pub const FRAME_PRIORITY: u8 = 0x2;
pub const FRAME_RST_STREAM: u8 = 0x3;
pub const FRAME_SETTINGS: u8 = 0x4;
pub const FRAME_PUSH_PROMISE: u8 = 0x5;
pub const FRAME_PING: u8 = 0x6;
pub const FRAME_GOAWAY: u8 = 0x7;
pub const FRAME_WINDOW_UPDATE: u8 = 0x8;
pub const FRAME_CONTINUATION: u8 = 0x9;

/// Frame flags.
pub const FLAG_END_STREAM: u8 = 0x01;
pub const FLAG_ACK: u8 = 0x01;
pub const FLAG_END_HEADERS: u8 = 0x04;
pub const FLAG_PADDED: u8 = 0x08;
pub const FLAG_PRIORITY: u8 = 0x20;

/// Settings identifiers (RFC 7540 Section 6.5.2).
pub const SETTINGS_HEADER_TABLE_SIZE: u16 = 0x1;
pub const SETTINGS_ENABLE_PUSH: u16 = 0x2;
pub const SETTINGS_MAX_CONCURRENT_STREAMS: u16 = 0x3;
pub const SETTINGS_INITIAL_WINDOW_SIZE: u16 = 0x4;
pub const SETTINGS_MAX_FRAME_SIZE: u16 = 0x5;
pub const SETTINGS_MAX_HEADER_LIST_SIZE: u16 = 0x6;

/// Errors returned by HTTP/2 framing, HPACK, flow control, or live connections.
#[derive(Debug)]
pub enum H2Error {
    Io(io::Error),
    InvalidPreface,
    FrameTooLarge(u32),
    InvalidFrame(String),
    HpackError(String),
    FlowControlError(String),
    ProtocolError(String),
    StreamReset {
        stream_id: u32,
        error_code: u32,
    },
    GoAway {
        last_stream_id: u32,
        error_code: u32,
    },
}

impl fmt::Display for H2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "H2 I/O error: {e}"),
            Self::InvalidPreface => write!(f, "invalid HTTP/2 connection preface"),
            Self::FrameTooLarge(n) => write!(f, "H2 frame length {n} exceeds maximum"),
            Self::InvalidFrame(m) => write!(f, "invalid H2 frame: {m}"),
            Self::HpackError(m) => write!(f, "HPACK decode error: {m}"),
            Self::FlowControlError(m) => write!(f, "H2 flow control error: {m}"),
            Self::ProtocolError(m) => write!(f, "H2 protocol error: {m}"),
            Self::StreamReset {
                stream_id,
                error_code,
            } => write!(
                f,
                "H2 stream {stream_id} reset (error_code=0x{error_code:x})"
            ),
            Self::GoAway {
                last_stream_id,
                error_code,
            } => write!(
                f,
                "H2 GOAWAY (last_stream_id={last_stream_id}, error_code=0x{error_code:x})"
            ),
        }
    }
}

impl std::error::Error for H2Error {}

impl From<io::Error> for H2Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

// =============================================================================
// 2. RFC 7540 Binary Frame Header & Frame Codec
// =============================================================================

/// Decoded 9-byte RFC 7540 frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H2FrameHeader {
    pub length: u32,
    pub frame_type: u8,
    pub flags: u8,
    pub stream_id: u32,
}

impl H2FrameHeader {
    /// Encodes the 9-byte frame header in network byte order.
    pub fn encode(&self) -> Result<[u8; 9], H2Error> {
        if self.length > 0x00ff_ffff {
            return Err(H2Error::FrameTooLarge(self.length));
        }
        let sid = self.stream_id & 0x7fff_ffff;
        Ok([
            ((self.length >> 16) & 0xff) as u8,
            ((self.length >> 8) & 0xff) as u8,
            (self.length & 0xff) as u8,
            self.frame_type,
            self.flags,
            ((sid >> 24) & 0x7f) as u8,
            ((sid >> 16) & 0xff) as u8,
            ((sid >> 8) & 0xff) as u8,
            (sid & 0xff) as u8,
        ])
    }

    /// Decodes a 9-byte frame header, masking off the reserved R bit of `stream_id`.
    pub fn decode(raw: &[u8; 9]) -> Self {
        let length = (u32::from(raw[0]) << 16) | (u32::from(raw[1]) << 8) | u32::from(raw[2]);
        let frame_type = raw[3];
        let flags = raw[4];
        let stream_id = ((u32::from(raw[5]) << 24)
            | (u32::from(raw[6]) << 16)
            | (u32::from(raw[7]) << 8)
            | u32::from(raw[8]))
            & 0x7fff_ffff;
        Self {
            length,
            frame_type,
            flags,
            stream_id,
        }
    }
}

/// Typed RFC 7540 HTTP/2 frame representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum H2Frame {
    Data {
        stream_id: u32,
        data: Vec<u8>,
        end_stream: bool,
    },
    Headers {
        stream_id: u32,
        header_block: Vec<u8>,
        end_stream: bool,
        end_headers: bool,
    },
    RstStream {
        stream_id: u32,
        error_code: u32,
    },
    Settings {
        ack: bool,
        entries: Vec<(u16, u32)>,
    },
    Ping {
        ack: bool,
        opaque: [u8; 8],
    },
    GoAway {
        last_stream_id: u32,
        error_code: u32,
        debug_data: Vec<u8>,
    },
    WindowUpdate {
        stream_id: u32,
        increment: u32,
    },
    Unknown {
        header: H2FrameHeader,
        payload: Vec<u8>,
    },
}

impl H2Frame {
    /// Encodes the frame (header + payload) into a newly allocated byte buffer.
    pub fn encode(&self) -> Result<Vec<u8>, H2Error> {
        let mut out = Vec::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    /// Writes the encoded frame directly to `writer`.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<(), H2Error> {
        match self {
            Self::Data {
                stream_id,
                data,
                end_stream,
            } => {
                if *stream_id == 0 {
                    return Err(H2Error::InvalidFrame(
                        "DATA frame cannot use stream 0".into(),
                    ));
                }
                let hdr = H2FrameHeader {
                    length: u32::try_from(data.len())
                        .map_err(|_| H2Error::FrameTooLarge(u32::MAX))?,
                    frame_type: FRAME_DATA,
                    flags: if *end_stream { FLAG_END_STREAM } else { 0 },
                    stream_id: *stream_id,
                };
                writer.write_all(&hdr.encode()?)?;
                writer.write_all(data)?;
            }
            Self::Headers {
                stream_id,
                header_block,
                end_stream,
                end_headers,
            } => {
                if *stream_id == 0 {
                    return Err(H2Error::InvalidFrame(
                        "HEADERS frame cannot use stream 0".into(),
                    ));
                }
                let mut flags = 0u8;
                if *end_stream {
                    flags |= FLAG_END_STREAM;
                }
                if *end_headers {
                    flags |= FLAG_END_HEADERS;
                }
                let hdr = H2FrameHeader {
                    length: u32::try_from(header_block.len())
                        .map_err(|_| H2Error::FrameTooLarge(u32::MAX))?,
                    frame_type: FRAME_HEADERS,
                    flags,
                    stream_id: *stream_id,
                };
                writer.write_all(&hdr.encode()?)?;
                writer.write_all(header_block)?;
            }
            Self::RstStream {
                stream_id,
                error_code,
            } => {
                if *stream_id == 0 {
                    return Err(H2Error::InvalidFrame(
                        "RST_STREAM frame cannot use stream 0".into(),
                    ));
                }
                let hdr = H2FrameHeader {
                    length: 4,
                    frame_type: FRAME_RST_STREAM,
                    flags: 0,
                    stream_id: *stream_id,
                };
                writer.write_all(&hdr.encode()?)?;
                writer.write_all(&error_code.to_be_bytes())?;
            }
            Self::Settings { ack, entries } => {
                if *ack && !entries.is_empty() {
                    return Err(H2Error::InvalidFrame(
                        "SETTINGS ACK must have empty payload".into(),
                    ));
                }
                let hdr = H2FrameHeader {
                    length: (entries.len() * 6) as u32,
                    frame_type: FRAME_SETTINGS,
                    flags: if *ack { FLAG_ACK } else { 0 },
                    stream_id: 0,
                };
                writer.write_all(&hdr.encode()?)?;
                for &(id, val) in entries {
                    writer.write_all(&id.to_be_bytes())?;
                    writer.write_all(&val.to_be_bytes())?;
                }
            }
            Self::Ping { ack, opaque } => {
                let hdr = H2FrameHeader {
                    length: 8,
                    frame_type: FRAME_PING,
                    flags: if *ack { FLAG_ACK } else { 0 },
                    stream_id: 0,
                };
                writer.write_all(&hdr.encode()?)?;
                writer.write_all(opaque)?;
            }
            Self::GoAway {
                last_stream_id,
                error_code,
                debug_data,
            } => {
                let len = 8usize.saturating_add(debug_data.len());
                let hdr = H2FrameHeader {
                    length: u32::try_from(len).map_err(|_| H2Error::FrameTooLarge(u32::MAX))?,
                    frame_type: FRAME_GOAWAY,
                    flags: 0,
                    stream_id: 0,
                };
                writer.write_all(&hdr.encode()?)?;
                writer.write_all(&(last_stream_id & 0x7fff_ffff).to_be_bytes())?;
                writer.write_all(&error_code.to_be_bytes())?;
                writer.write_all(debug_data)?;
            }
            Self::WindowUpdate {
                stream_id,
                increment,
            } => {
                if *increment == 0 || *increment > 0x7fff_ffff {
                    return Err(H2Error::FlowControlError(format!(
                        "invalid WINDOW_UPDATE increment {increment}"
                    )));
                }
                let hdr = H2FrameHeader {
                    length: 4,
                    frame_type: FRAME_WINDOW_UPDATE,
                    flags: 0,
                    stream_id: *stream_id,
                };
                writer.write_all(&hdr.encode()?)?;
                writer.write_all(&(increment & 0x7fff_ffff).to_be_bytes())?;
            }
            Self::Unknown { header, payload } => {
                let hdr = H2FrameHeader {
                    length: payload.len() as u32,
                    ..*header
                };
                writer.write_all(&hdr.encode()?)?;
                writer.write_all(payload)?;
            }
        }
        Ok(())
    }

    /// Reads and decodes one RFC 7540 frame from `reader`.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self, H2Error> {
        let mut raw_hdr = [0u8; H2_FRAME_HEADER_LEN];
        reader.read_exact(&mut raw_hdr)?;
        let header = H2FrameHeader::decode(&raw_hdr);
        // Protect against absurd allocations (1 MiB upper cap for framing).
        if header.length > 1024 * 1024 {
            return Err(H2Error::FrameTooLarge(header.length));
        }
        let mut payload = vec![0u8; header.length as usize];
        if !payload.is_empty() {
            reader.read_exact(&mut payload)?;
        }

        match header.frame_type {
            FRAME_DATA => {
                if header.stream_id == 0 {
                    return Err(H2Error::InvalidFrame("DATA frame on stream 0".into()));
                }
                let data = strip_padding(&payload, header.flags)?;
                Ok(Self::Data {
                    stream_id: header.stream_id,
                    data: data.to_vec(),
                    end_stream: (header.flags & FLAG_END_STREAM) != 0,
                })
            }
            FRAME_HEADERS => {
                if header.stream_id == 0 {
                    return Err(H2Error::InvalidFrame("HEADERS frame on stream 0".into()));
                }
                let mut slice = strip_padding(&payload, header.flags)?;
                if (header.flags & FLAG_PRIORITY) != 0 {
                    if slice.len() < 5 {
                        return Err(H2Error::InvalidFrame(
                            "truncated PRIORITY fields in HEADERS".into(),
                        ));
                    }
                    slice = &slice[5..];
                }
                Ok(Self::Headers {
                    stream_id: header.stream_id,
                    header_block: slice.to_vec(),
                    end_stream: (header.flags & FLAG_END_STREAM) != 0,
                    end_headers: (header.flags & FLAG_END_HEADERS) != 0,
                })
            }
            FRAME_RST_STREAM => {
                if header.stream_id == 0 || payload.len() != 4 {
                    return Err(H2Error::InvalidFrame("invalid RST_STREAM frame".into()));
                }
                let error_code =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                Ok(Self::RstStream {
                    stream_id: header.stream_id,
                    error_code,
                })
            }
            FRAME_SETTINGS => {
                if header.stream_id != 0 {
                    return Err(H2Error::InvalidFrame(
                        "SETTINGS frame must use stream 0".into(),
                    ));
                }
                let ack = (header.flags & FLAG_ACK) != 0;
                if ack && !payload.is_empty() {
                    return Err(H2Error::InvalidFrame(
                        "SETTINGS ACK must have 0-byte payload".into(),
                    ));
                }
                if payload.len() % 6 != 0 {
                    return Err(H2Error::InvalidFrame(
                        "SETTINGS payload length not multiple of 6".into(),
                    ));
                }
                let mut entries = Vec::with_capacity(payload.len() / 6);
                for chunk in payload.chunks_exact(6) {
                    let id = u16::from_be_bytes([chunk[0], chunk[1]]);
                    let val = u32::from_be_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]);
                    entries.push((id, val));
                }
                Ok(Self::Settings { ack, entries })
            }
            FRAME_PING => {
                if header.stream_id != 0 || payload.len() != 8 {
                    return Err(H2Error::InvalidFrame("invalid PING frame".into()));
                }
                let mut opaque = [0u8; 8];
                opaque.copy_from_slice(&payload);
                Ok(Self::Ping {
                    ack: (header.flags & FLAG_ACK) != 0,
                    opaque,
                })
            }
            FRAME_GOAWAY => {
                if header.stream_id != 0 || payload.len() < 8 {
                    return Err(H2Error::InvalidFrame("invalid GOAWAY frame".into()));
                }
                let last_stream_id =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                        & 0x7fff_ffff;
                let error_code =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                Ok(Self::GoAway {
                    last_stream_id,
                    error_code,
                    debug_data: payload[8..].to_vec(),
                })
            }
            FRAME_WINDOW_UPDATE => {
                if payload.len() != 4 {
                    return Err(H2Error::InvalidFrame(
                        "WINDOW_UPDATE length must be 4".into(),
                    ));
                }
                let increment =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                        & 0x7fff_ffff;
                if increment == 0 {
                    return Err(H2Error::FlowControlError(
                        "WINDOW_UPDATE increment cannot be 0".into(),
                    ));
                }
                Ok(Self::WindowUpdate {
                    stream_id: header.stream_id,
                    increment,
                })
            }
            _ => Ok(Self::Unknown { header, payload }),
        }
    }
}

fn strip_padding(payload: &[u8], flags: u8) -> Result<&[u8], H2Error> {
    if (flags & FLAG_PADDED) == 0 {
        return Ok(payload);
    }
    if payload.is_empty() {
        return Err(H2Error::InvalidFrame(
            "padded frame missing pad length".into(),
        ));
    }
    let pad_len = usize::from(payload[0]);
    if 1 + pad_len > payload.len() {
        return Err(H2Error::InvalidFrame(
            "pad length exceeds frame payload".into(),
        ));
    }
    Ok(&payload[1..payload.len() - pad_len])
}

// =============================================================================
// 3. RFC 7541 HPACK Static Table + Literal Header Block Codec
// =============================================================================

/// Complete RFC 7541 Appendix A 61-entry HPACK static table (1-indexed).
pub const HPACK_STATIC_TABLE: &[(&str, &str)] = &[
    (":authority", ""),
    (":method", "GET"),
    (":method", "POST"),
    (":path", "/"),
    (":path", "/index.html"),
    (":scheme", "http"),
    (":scheme", "https"),
    (":status", "200"),
    (":status", "204"),
    (":status", "206"),
    (":status", "304"),
    (":status", "400"),
    (":status", "404"),
    (":status", "500"),
    ("accept-charset", ""),
    ("accept-encoding", "gzip, deflate"),
    ("accept-language", ""),
    ("accept-ranges", ""),
    ("accept", ""),
    ("access-control-allow-origin", ""),
    ("age", ""),
    ("allow", ""),
    ("authorization", ""),
    ("cache-control", ""),
    ("content-disposition", ""),
    ("content-encoding", ""),
    ("content-language", ""),
    ("content-length", ""),
    ("content-location", ""),
    ("content-range", ""),
    ("content-type", ""),
    ("cookie", ""),
    ("date", ""),
    ("etag", ""),
    ("expect", ""),
    ("expires", ""),
    ("from", ""),
    ("host", ""),
    ("if-match", ""),
    ("if-modified-since", ""),
    ("if-none-match", ""),
    ("if-range", ""),
    ("if-unmodified-since", ""),
    ("last-modified", ""),
    ("link", ""),
    ("location", ""),
    ("max-forwards", ""),
    ("proxy-authenticate", ""),
    ("proxy-authorization", ""),
    ("range", ""),
    ("referer", ""),
    ("refresh", ""),
    ("retry-after", ""),
    ("server", ""),
    ("set-cookie", ""),
    ("strict-transport-security", ""),
    ("transfer-encoding", ""),
    ("user-agent", ""),
    ("vary", ""),
    ("via", ""),
    ("www-authenticate", ""),
];

fn encode_hpack_int(out: &mut Vec<u8>, prefix_bits: u8, prefix_mask: u8, mut value: usize) {
    let max_prefix = (1usize << prefix_bits) - 1;
    if value < max_prefix {
        out.push(prefix_mask | (value as u8));
    } else {
        out.push(prefix_mask | (max_prefix as u8));
        value -= max_prefix;
        while value >= 128 {
            out.push(((value & 0x7f) as u8) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }
}

fn decode_hpack_int(buf: &[u8], pos: &mut usize, prefix_bits: u8) -> Result<usize, H2Error> {
    if *pos >= buf.len() {
        return Err(H2Error::HpackError(
            "unexpected EOF reading HPACK integer".into(),
        ));
    }
    let max_prefix = (1usize << prefix_bits) - 1;
    let first = usize::from(buf[*pos]) & max_prefix;
    *pos += 1;
    if first < max_prefix {
        return Ok(first);
    }
    let mut val = max_prefix;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err(H2Error::HpackError(
                "truncated HPACK integer continuation".into(),
            ));
        }
        let b = buf[*pos];
        *pos += 1;
        if shift > 28 {
            return Err(H2Error::HpackError("HPACK integer overflow".into()));
        }
        val = val
            .checked_add(usize::from(b & 0x7f) << shift)
            .ok_or_else(|| H2Error::HpackError("HPACK integer overflow".into()))?;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn encode_hpack_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    encode_hpack_int(out, 7, 0x00, bytes.len());
    out.extend_from_slice(bytes);
}

fn decode_hpack_str(buf: &[u8], pos: &mut usize) -> Result<String, H2Error> {
    if *pos >= buf.len() {
        return Err(H2Error::HpackError(
            "unexpected EOF reading HPACK string".into(),
        ));
    }
    let huffman = (buf[*pos] & 0x80) != 0;
    let len = decode_hpack_int(buf, pos, 7)?;
    if *pos + len > buf.len() {
        return Err(H2Error::HpackError("truncated HPACK string literal".into()));
    }
    let raw = &buf[*pos..*pos + len];
    *pos += len;
    if huffman {
        return Err(H2Error::HpackError(
            "Huffman-encoded HPACK strings are not supported in stateless decoder".into(),
        ));
    }
    std::str::from_utf8(raw)
        .map(str::to_string)
        .map_err(|_| H2Error::HpackError("non-UTF-8 HPACK string".into()))
}

/// Encodes HTTP/2 headers into an RFC 7541 HPACK header block using the static table
/// and literal without indexing representations.
pub fn hpack_encode(headers: &[(String, String)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, value) in headers {
        let lower_name = name.to_ascii_lowercase();
        if let Some(exact_idx) = HPACK_STATIC_TABLE
            .iter()
            .position(|&(k, v)| k == lower_name && v == value)
        {
            // Indexed Header Field Representation (RFC 7541 Section 6.1)
            encode_hpack_int(&mut out, 7, 0x80, exact_idx + 1);
        } else if let Some(name_idx) = HPACK_STATIC_TABLE
            .iter()
            .position(|&(k, _)| k == lower_name)
        {
            // Literal Header Field without Indexing - Indexed Name (Section 6.2.2)
            encode_hpack_int(&mut out, 4, 0x00, name_idx + 1);
            encode_hpack_str(&mut out, value);
        } else {
            // Literal Header Field without Indexing - New Name (Section 6.2.2)
            out.push(0x00);
            encode_hpack_str(&mut out, &lower_name);
            encode_hpack_str(&mut out, value);
        }
    }
    out
}

/// Decodes an RFC 7541 HPACK header block into `(name, value)` pairs.
pub fn hpack_decode(block: &[u8]) -> Result<Vec<(String, String)>, H2Error> {
    let mut out = Vec::new();
    let mut dynamic_table: VecDeque<(String, String)> = VecDeque::new();
    let mut pos = 0usize;

    let lookup =
        |idx: usize, dyn_tbl: &VecDeque<(String, String)>| -> Result<(String, String), H2Error> {
            if idx == 0 {
                return Err(H2Error::HpackError("HPACK index 0 is invalid".into()));
            }
            if idx <= HPACK_STATIC_TABLE.len() {
                let (k, v) = HPACK_STATIC_TABLE[idx - 1];
                Ok((k.to_string(), v.to_string()))
            } else {
                let d_idx = idx - HPACK_STATIC_TABLE.len() - 1;
                dyn_tbl
                    .get(d_idx)
                    .cloned()
                    .ok_or_else(|| H2Error::HpackError(format!("HPACK index {idx} out of range")))
            }
        };

    while pos < block.len() {
        let first = block[pos];
        if (first & 0x80) != 0 {
            // Indexed Header Field
            let idx = decode_hpack_int(block, &mut pos, 7)?;
            out.push(lookup(idx, &dynamic_table)?);
        } else if (first & 0xc0) == 0x40 {
            // Literal Header Field with Incremental Indexing
            let idx = decode_hpack_int(block, &mut pos, 6)?;
            let name = if idx == 0 {
                decode_hpack_str(block, &mut pos)?
            } else {
                lookup(idx, &dynamic_table)?.0
            };
            let value = decode_hpack_str(block, &mut pos)?;
            dynamic_table.push_front((name.clone(), value.clone()));
            out.push((name, value));
        } else if (first & 0xe0) == 0x20 {
            // Dynamic Table Size Update
            let _new_max = decode_hpack_int(block, &mut pos, 5)?;
        } else {
            // Literal Header Field without Indexing (0000xxxx) or Never Indexed (0001xxxx)
            let idx = decode_hpack_int(block, &mut pos, 4)?;
            let name = if idx == 0 {
                decode_hpack_str(block, &mut pos)?
            } else {
                lookup(idx, &dynamic_table)?.0
            };
            let value = decode_hpack_str(block, &mut pos)?;
            out.push((name, value));
        }
    }
    Ok(out)
}

// =============================================================================
// 4. Flow-Control Window Accounting
// =============================================================================

/// RFC 7540 connection or per-stream flow-control window tracker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowControlWindow {
    send_window: i64,
    recv_window: i64,
}

impl Default for FlowControlWindow {
    fn default() -> Self {
        Self::new(DEFAULT_INITIAL_WINDOW_SIZE)
    }
}

impl FlowControlWindow {
    pub fn new(initial: i64) -> Self {
        Self {
            send_window: initial,
            recv_window: initial,
        }
    }

    pub fn send_window(&self) -> i64 {
        self.send_window
    }

    pub fn recv_window(&self) -> i64 {
        self.recv_window
    }

    pub fn consume_send(&mut self, bytes: usize) -> Result<(), H2Error> {
        let n = bytes as i64;
        if n > self.send_window {
            return Err(H2Error::FlowControlError(format!(
                "send window exhausted (need {n}, available {})",
                self.send_window
            )));
        }
        self.send_window -= n;
        Ok(())
    }

    pub fn credit_send(&mut self, increment: u32) -> Result<(), H2Error> {
        let next = self.send_window + i64::from(increment);
        if next > MAX_WINDOW_SIZE {
            return Err(H2Error::FlowControlError(format!(
                "send window overflow ({next} > {MAX_WINDOW_SIZE})"
            )));
        }
        self.send_window = next;
        Ok(())
    }

    pub fn consume_recv(&mut self, bytes: usize) -> Result<(), H2Error> {
        let n = bytes as i64;
        if n > self.recv_window {
            return Err(H2Error::FlowControlError(format!(
                "recv window exceeded (received {n}, available {})",
                self.recv_window
            )));
        }
        self.recv_window -= n;
        Ok(())
    }

    pub fn credit_recv(&mut self, increment: u32) -> Result<(), H2Error> {
        let next = self.recv_window + i64::from(increment);
        if next > MAX_WINDOW_SIZE {
            return Err(H2Error::FlowControlError(format!(
                "recv window overflow ({next} > {MAX_WINDOW_SIZE})"
            )));
        }
        self.recv_window = next;
        Ok(())
    }
}

// =============================================================================
// 5. Request / Response Types & Live Multiplexed `H2Server` + `H2Client`
// =============================================================================

/// Decoded HTTP/2 request delivered to an [`H2Server`] handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H2Request {
    pub stream_id: u32,
    pub method: String,
    pub path: String,
    pub scheme: String,
    pub authority: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl H2Request {
    /// Looks up a header value case-insensitively.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// HTTP/2 response returned by an [`H2Server`] handler or received by [`H2Client`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H2Response {
    pub stream_id: u32,
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl H2Response {
    /// Looks up a header value case-insensitively.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

type H2Handler = Arc<dyn Fn(H2Request) -> H2Response + Send + Sync>;

/// Live loopback RFC 7540 HTTP/2 server supporting concurrent multiplexed streams.
pub struct H2Server {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl H2Server {
    /// Binds a live HTTP/2 server on `127.0.0.1:0` and spawns its accept loop.
    pub fn bind_loopback<F>(handler: F) -> io::Result<Self>
    where
        F: Fn(H2Request) -> H2Response + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handler: H2Handler = Arc::new(handler);

        let thread = thread::spawn(move || {
            for incoming in listener.incoming() {
                if stop_bg.load(Ordering::Acquire) {
                    break;
                }
                let Ok(stream) = incoming else {
                    continue;
                };
                if stop_bg.load(Ordering::Acquire) {
                    break;
                }
                let h = Arc::clone(&handler);
                let s = Arc::clone(&stop_bg);
                thread::spawn(move || {
                    let _ = handle_h2_connection(stream, h, s);
                });
            }
        });

        Ok(Self {
            addr,
            stop,
            thread: Some(thread),
        })
    }

    /// Returns the bound loopback socket address.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Gracefully stops the server accept loop and joins its background thread.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        if !self.stop.swap(true, Ordering::AcqRel) {
            // Wake blocking accept().
            let _ = TcpStream::connect(self.addr);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for H2Server {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

struct ServerStreamState {
    method: String,
    path: String,
    scheme: String,
    authority: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    window: FlowControlWindow,
}

fn handle_h2_connection(
    mut stream: TcpStream,
    handler: H2Handler,
    stop: Arc<AtomicBool>,
) -> Result<(), H2Error> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));

    // 1. Validate 24-byte HTTP/2 client connection preface.
    let mut preface = [0u8; 24];
    stream.read_exact(&mut preface)?;
    if &preface != H2_CLIENT_PREFACE {
        return Err(H2Error::InvalidPreface);
    }

    // 2. Send server initial SETTINGS frame.
    let server_settings = H2Frame::Settings {
        ack: false,
        entries: vec![
            (SETTINGS_MAX_CONCURRENT_STREAMS, 128),
            (
                SETTINGS_INITIAL_WINDOW_SIZE,
                DEFAULT_INITIAL_WINDOW_SIZE as u32,
            ),
            (SETTINGS_MAX_FRAME_SIZE, DEFAULT_MAX_FRAME_SIZE),
        ],
    };
    server_settings.write_to(&mut stream)?;
    stream.flush()?;

    let mut conn_win = FlowControlWindow::default();
    let mut streams: BTreeMap<u32, ServerStreamState> = BTreeMap::new();

    while !stop.load(Ordering::Acquire) {
        let frame = match H2Frame::read_from(&mut stream) {
            Ok(f) => f,
            Err(H2Error::Io(e))
                if matches!(
                    e.kind(),
                    io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(e) => return Err(e),
        };

        match frame {
            H2Frame::Settings { ack, .. } => {
                if !ack {
                    H2Frame::Settings {
                        ack: true,
                        entries: Vec::new(),
                    }
                    .write_to(&mut stream)?;
                    stream.flush()?;
                }
            }
            H2Frame::Ping { ack, opaque } => {
                if !ack {
                    H2Frame::Ping { ack: true, opaque }.write_to(&mut stream)?;
                    stream.flush()?;
                }
            }
            H2Frame::WindowUpdate {
                stream_id,
                increment,
            } => {
                if stream_id == 0 {
                    conn_win.credit_send(increment)?;
                } else if let Some(st) = streams.get_mut(&stream_id) {
                    st.window.credit_send(increment)?;
                }
            }
            H2Frame::Headers {
                stream_id,
                header_block,
                end_stream,
                ..
            } => {
                let decoded = hpack_decode(&header_block)?;
                let mut method = String::new();
                let mut path = String::new();
                let mut scheme = String::new();
                let mut authority = String::new();
                let mut regular = Vec::new();
                for (k, v) in decoded {
                    match k.as_str() {
                        ":method" => method = v,
                        ":path" => path = v,
                        ":scheme" => scheme = v,
                        ":authority" => authority = v,
                        _ => regular.push((k, v)),
                    }
                }
                streams.insert(
                    stream_id,
                    ServerStreamState {
                        method,
                        path,
                        scheme,
                        authority,
                        headers: regular,
                        body: Vec::new(),
                        window: FlowControlWindow::default(),
                    },
                );
                if end_stream {
                    if let Some(st) = streams.remove(&stream_id) {
                        send_h2_response(&mut stream, &mut conn_win, stream_id, st, &handler)?;
                    }
                }
            }
            H2Frame::Data {
                stream_id,
                data,
                end_stream,
            } => {
                let data_len = data.len();
                if data_len > 0 {
                    conn_win.consume_recv(data_len)?;
                    if let Some(st) = streams.get_mut(&stream_id) {
                        st.window.consume_recv(data_len)?;
                        st.body.extend_from_slice(&data);
                    }
                    // Replenish connection & stream receive windows immediately.
                    conn_win.credit_recv(data_len as u32)?;
                    H2Frame::WindowUpdate {
                        stream_id: 0,
                        increment: data_len as u32,
                    }
                    .write_to(&mut stream)?;
                    H2Frame::WindowUpdate {
                        stream_id,
                        increment: data_len as u32,
                    }
                    .write_to(&mut stream)?;
                    stream.flush()?;
                }
                if end_stream {
                    if let Some(st) = streams.remove(&stream_id) {
                        send_h2_response(&mut stream, &mut conn_win, stream_id, st, &handler)?;
                    }
                }
            }
            H2Frame::RstStream { stream_id, .. } => {
                streams.remove(&stream_id);
            }
            H2Frame::GoAway { .. } => {
                break;
            }
            H2Frame::Unknown { .. } => {}
        }
    }
    Ok(())
}

fn send_h2_response(
    stream: &mut TcpStream,
    conn_win: &mut FlowControlWindow,
    stream_id: u32,
    st: ServerStreamState,
    handler: &H2Handler,
) -> Result<(), H2Error> {
    let req = H2Request {
        stream_id,
        method: st.method,
        path: st.path,
        scheme: st.scheme,
        authority: st.authority,
        headers: st.headers,
        body: st.body,
    };
    let mut stream_win = st.window;
    let resp = handler(req);

    let mut hdrs = Vec::with_capacity(resp.headers.len() + 1);
    hdrs.push((":status".to_string(), resp.status.to_string()));
    hdrs.extend(resp.headers);
    let header_block = hpack_encode(&hdrs);

    let has_body = !resp.body.is_empty();
    H2Frame::Headers {
        stream_id,
        header_block,
        end_stream: !has_body,
        end_headers: true,
    }
    .write_to(stream)?;

    if has_body {
        let mut offset = 0usize;
        let max_chunk = DEFAULT_MAX_FRAME_SIZE as usize;
        while offset < resp.body.len() {
            let end = (offset + max_chunk).min(resp.body.len());
            let chunk = &resp.body[offset..end];
            conn_win.consume_send(chunk.len())?;
            stream_win.consume_send(chunk.len())?;
            H2Frame::Data {
                stream_id,
                data: chunk.to_vec(),
                end_stream: end == resp.body.len(),
            }
            .write_to(stream)?;
            offset = end;
        }
    }
    stream.flush()?;
    Ok(())
}

/// Live RFC 7540 HTTP/2 client supporting multiplexed concurrent streams.
pub struct H2Client {
    stream: TcpStream,
    authority: String,
    next_stream_id: u32,
    settings_acked: bool,
    conn_window: FlowControlWindow,
    stream_windows: BTreeMap<u32, FlowControlWindow>,
    pending_responses: BTreeMap<u32, PendingClientStream>,
}

struct PendingClientStream {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    done: bool,
}

impl H2Client {
    /// Connects to an HTTP/2 server, exchanges the 24-byte connection preface,
    /// `SETTINGS`, and `SETTINGS ACK`.
    pub fn connect(addr: SocketAddr) -> Result<Self, H2Error> {
        let mut stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));

        // 1. Send client preface + client SETTINGS.
        stream.write_all(H2_CLIENT_PREFACE)?;
        H2Frame::Settings {
            ack: false,
            entries: vec![
                (SETTINGS_ENABLE_PUSH, 0),
                (
                    SETTINGS_INITIAL_WINDOW_SIZE,
                    DEFAULT_INITIAL_WINDOW_SIZE as u32,
                ),
            ],
        }
        .write_to(&mut stream)?;
        stream.flush()?;

        let mut client = Self {
            stream,
            authority: addr.to_string(),
            next_stream_id: 1,
            settings_acked: false,
            conn_window: FlowControlWindow::default(),
            stream_windows: BTreeMap::new(),
            pending_responses: BTreeMap::new(),
        };

        // 2. Complete initial SETTINGS handshake with server (receive server SETTINGS + ACK).
        let mut got_server_settings = false;
        while !got_server_settings || !client.settings_acked {
            match H2Frame::read_from(&mut client.stream)? {
                H2Frame::Settings { ack: false, .. } => {
                    got_server_settings = true;
                    H2Frame::Settings {
                        ack: true,
                        entries: Vec::new(),
                    }
                    .write_to(&mut client.stream)?;
                    client.stream.flush()?;
                }
                H2Frame::Settings { ack: true, .. } => {
                    client.settings_acked = true;
                }
                other => {
                    client.process_incoming_frame(other)?;
                }
            }
        }

        Ok(client)
    }

    /// Returns true if the server acknowledged the client's `SETTINGS` frame.
    pub fn settings_acked(&self) -> bool {
        self.settings_acked
    }

    /// Returns `(send_window, recv_window)` for the HTTP/2 connection.
    pub fn connection_windows(&self) -> (i64, i64) {
        (
            self.conn_window.send_window(),
            self.conn_window.recv_window(),
        )
    }

    /// Sends an HTTP/2 `PING` frame and waits for the matching `PING ACK` (`PONG`).
    pub fn ping(&mut self, opaque: [u8; 8]) -> Result<[u8; 8], H2Error> {
        H2Frame::Ping { ack: false, opaque }.write_to(&mut self.stream)?;
        self.stream.flush()?;
        loop {
            match H2Frame::read_from(&mut self.stream)? {
                H2Frame::Ping { ack: true, opaque } => return Ok(opaque),
                other => self.process_incoming_frame(other)?,
            }
        }
    }

    /// Opens a new odd-numbered HTTP/2 client stream by sending a `HEADERS` frame.
    pub fn open_stream(
        &mut self,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        end_stream: bool,
    ) -> Result<u32, H2Error> {
        let stream_id = self.next_stream_id;
        self.next_stream_id += 2;

        let mut hdrs = Vec::with_capacity(4 + extra_headers.len());
        hdrs.push((":method".to_string(), method.to_string()));
        hdrs.push((":scheme".to_string(), "http".to_string()));
        hdrs.push((":path".to_string(), path.to_string()));
        hdrs.push((":authority".to_string(), self.authority.clone()));
        for &(k, v) in extra_headers {
            hdrs.push((k.to_ascii_lowercase(), v.to_string()));
        }

        let header_block = hpack_encode(&hdrs);
        self.stream_windows
            .insert(stream_id, FlowControlWindow::default());
        H2Frame::Headers {
            stream_id,
            header_block,
            end_stream,
            end_headers: true,
        }
        .write_to(&mut self.stream)?;
        self.stream.flush()?;
        Ok(stream_id)
    }

    /// Sends a `DATA` frame on an open stream, updating flow-control windows.
    pub fn send_data(
        &mut self,
        stream_id: u32,
        data: &[u8],
        end_stream: bool,
    ) -> Result<(), H2Error> {
        if !data.is_empty() {
            self.conn_window.consume_send(data.len())?;
            if let Some(win) = self.stream_windows.get_mut(&stream_id) {
                win.consume_send(data.len())?;
            }
        }
        H2Frame::Data {
            stream_id,
            data: data.to_vec(),
            end_stream,
        }
        .write_to(&mut self.stream)?;
        self.stream.flush()?;
        Ok(())
    }

    /// Collects complete responses for all specified multiplexed `stream_ids`.
    pub fn collect_responses(
        &mut self,
        stream_ids: &[u32],
    ) -> Result<BTreeMap<u32, H2Response>, H2Error> {
        while !stream_ids.iter().all(|id| {
            self.pending_responses
                .get(id)
                .map(|s| s.done)
                .unwrap_or(false)
        }) {
            let frame = H2Frame::read_from(&mut self.stream)?;
            self.process_incoming_frame(frame)?;
        }

        let mut out = BTreeMap::new();
        for &id in stream_ids {
            if let Some(st) = self.pending_responses.remove(&id) {
                self.stream_windows.remove(&id);
                out.insert(
                    id,
                    H2Response {
                        stream_id: id,
                        status: st.status,
                        headers: st.headers,
                        body: st.body,
                    },
                );
            }
        }
        Ok(out)
    }

    /// Sends a graceful `GOAWAY` frame to close the HTTP/2 session.
    pub fn send_goaway(&mut self, error_code: u32) -> Result<(), H2Error> {
        H2Frame::GoAway {
            last_stream_id: self.next_stream_id.saturating_sub(2),
            error_code,
            debug_data: Vec::new(),
        }
        .write_to(&mut self.stream)?;
        self.stream.flush()?;
        Ok(())
    }

    fn process_incoming_frame(&mut self, frame: H2Frame) -> Result<(), H2Error> {
        match frame {
            H2Frame::Settings { ack: false, .. } => {
                H2Frame::Settings {
                    ack: true,
                    entries: Vec::new(),
                }
                .write_to(&mut self.stream)?;
                self.stream.flush()?;
            }
            H2Frame::Settings { ack: true, .. } => {
                self.settings_acked = true;
            }
            H2Frame::Ping { ack: false, opaque } => {
                H2Frame::Ping { ack: true, opaque }.write_to(&mut self.stream)?;
                self.stream.flush()?;
            }
            H2Frame::Ping { ack: true, .. } => {}
            H2Frame::WindowUpdate {
                stream_id,
                increment,
            } => {
                if stream_id == 0 {
                    self.conn_window.credit_send(increment)?;
                } else if let Some(win) = self.stream_windows.get_mut(&stream_id) {
                    win.credit_send(increment)?;
                }
            }
            H2Frame::Headers {
                stream_id,
                header_block,
                end_stream,
                ..
            } => {
                let decoded = hpack_decode(&header_block)?;
                let mut status = 200u16;
                let mut headers = Vec::new();
                for (k, v) in decoded {
                    if k == ":status" {
                        status = v.parse::<u16>().map_err(|_| {
                            H2Error::ProtocolError(format!("invalid :status `{v}`"))
                        })?;
                    } else {
                        headers.push((k, v));
                    }
                }
                self.pending_responses.insert(
                    stream_id,
                    PendingClientStream {
                        status,
                        headers,
                        body: Vec::new(),
                        done: end_stream,
                    },
                );
            }
            H2Frame::Data {
                stream_id,
                data,
                end_stream,
            } => {
                if !data.is_empty() {
                    self.conn_window.consume_recv(data.len())?;
                    if let Some(win) = self.stream_windows.get_mut(&stream_id) {
                        win.consume_recv(data.len())?;
                    }
                }
                let entry = self.pending_responses.entry(stream_id).or_insert_with(|| {
                    PendingClientStream {
                        status: 200,
                        headers: Vec::new(),
                        body: Vec::new(),
                        done: false,
                    }
                });
                entry.body.extend_from_slice(&data);
                if end_stream {
                    entry.done = true;
                }
            }
            H2Frame::RstStream {
                stream_id,
                error_code,
            } => {
                return Err(H2Error::StreamReset {
                    stream_id,
                    error_code,
                });
            }
            H2Frame::GoAway {
                last_stream_id,
                error_code,
                ..
            } => {
                return Err(H2Error::GoAway {
                    last_stream_id,
                    error_code,
                });
            }
            H2Frame::Unknown { .. } => {}
        }
        Ok(())
    }
}
