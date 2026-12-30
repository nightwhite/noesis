#![forbid(unsafe_code)]
//! `noesis::sec_std::tls13` — Zero-`unsafe` RFC 8446 TLS 1.3 & Live Loopback HTTPS.
//!
//! Built directly on [`crate::sec_std::crypto`] (`SHA-256`, `HMAC-SHA256`,
//! `HKDF-SHA256`, `ChaCha20-Poly1305`, `X25519`, `Ed25519`), [`crate::sec_std::csprng`],
//! and [`crate::net_std`] (`AsyncTcpListener`, `AsyncTcpStream`, `HttpRouter`,
//! `parse_request`, `parse_response`, `write_response_into_buf`) with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
//!
//! Implemented RFC 8446 features:
//! - Cipher suite `TLS_CHACHA20_POLY1305_SHA256` (`0x1303`)
//! - Ephemeral `X25519` (`0x001d`) key exchange with low-order point rejection
//! - `Ed25519` (`0x0807`) server identity `Certificate` & RFC 8446 Section 4.4.3
//!   `CertificateVerify` signature generation and verification
//! - Full RFC 8446 Section 7.1 HKDF key schedule (`early_secret` -> `handshake_secret` ->
//!   `master_secret`, `c hs traffic` / `s hs traffic` / `c ap traffic` / `s ap traffic`)
//! - Transcript `SHA-256` hashing and constant-time `Finished` MAC verification
//! - Sequence-number-XOR-IV AEAD record framing (`0x17` outer `ApplicationData` with
//!   encrypted inner content type and `0x15` Alert handling)
//! - In-band `KeyUpdate` (`0x18`) traffic key rotation (`"traffic upd"`)
//! - Live loopback [`TlsServer`] / [`TlsClient`] and [`HttpsServer`] / [`HttpsClient`]

use std::fmt;
use std::io;
use std::net::SocketAddrV4;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::io_pal::os::{pipe_nonblock, write_fd, OwnedFd};
use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::CompletionRing;
use crate::net_std::http::{
    parse_request, parse_response, validate_json_bytes, write_response_into_buf, ClientResponse,
    HttpLimits, HttpMethod, HttpParseError, HttpResponse, HttpRouter, HttpStatus,
};
use crate::net_std::net::{poll_two_fds_readable, AsyncTcpListener, AsyncTcpStream};
use crate::sec_std::crypto::{
    chacha20_poly1305_decrypt, chacha20_poly1305_encrypt, ct_eq, ed25519_public_key, ed25519_sign,
    ed25519_verify, hkdf_expand_label, hkdf_extract, hmac_sha256, sha256, x25519_basepoint,
    x25519_checked, zeroize, CryptoError, Sha256Hasher,
};
use crate::sec_std::csprng;

// =============================================================================
// 1. RFC 8446 Wire Constants
// =============================================================================

/// RFC 8446 TLS 1.3 protocol version (`0x0304`).
pub const TLS_VERSION_1_3: u16 = 0x0304;
/// Legacy TLS 1.2 wire version field (`0x0303`).
pub const TLS_LEGACY_VERSION_1_2: u16 = 0x0303;
/// Legacy TLS 1.0 outer record header version used for initial `ClientHello` (`0x0301`).
pub const TLS_LEGACY_VERSION_1_0: u16 = 0x0301;

/// `TLS_CHACHA20_POLY1305_SHA256` cipher suite identifier (`0x1303`).
pub const TLS_CHACHA20_POLY1305_SHA256: u16 = 0x1303;
/// Named group `x25519` (`0x001d`).
pub const NAMED_GROUP_X25519: u16 = 0x001d;
/// Signature scheme `ed25519` (`0x0807`).
pub const SIGNATURE_SCHEME_ED25519: u16 = 0x0807;

/// Record ContentType: Alert (`21`).
pub const CONTENT_TYPE_ALERT: u8 = 0x15;
/// Record ContentType: Handshake (`22`).
pub const CONTENT_TYPE_HANDSHAKE: u8 = 0x16;
/// Record ContentType: ApplicationData (`23`).
pub const CONTENT_TYPE_APPLICATION_DATA: u8 = 0x17;

const HS_CLIENT_HELLO: u8 = 1;
const HS_SERVER_HELLO: u8 = 2;
const HS_ENCRYPTED_EXTENSIONS: u8 = 8;
const HS_CERTIFICATE: u8 = 11;
const HS_CERTIFICATE_VERIFY: u8 = 15;
const HS_FINISHED: u8 = 20;
const HS_KEY_UPDATE: u8 = 24;

const EXT_SERVER_NAME: u16 = 0x0000;
const EXT_SUPPORTED_GROUPS: u16 = 0x000a;
const EXT_SIGNATURE_ALGORITHMS: u16 = 0x000d;
const EXT_SUPPORTED_VERSIONS: u16 = 0x002b;
const EXT_KEY_SHARE: u16 = 0x0033;

const ALERT_LEVEL_WARNING: u8 = 1;
const ALERT_LEVEL_FATAL: u8 = 2;
const ALERT_CLOSE_NOTIFY: u8 = 0;
const ALERT_UNEXPECTED_MESSAGE: u8 = 10;
const ALERT_BAD_RECORD_MAC: u8 = 20;
const ALERT_HANDSHAKE_FAILURE: u8 = 40;
const ALERT_BAD_CERTIFICATE: u8 = 42;
const ALERT_DECRYPT_ERROR: u8 = 51;
const ALERT_PROTOCOL_VERSION: u8 = 70;

const MAX_RECORD_PLAINTEXT: usize = 16 * 1024;
const MAX_RECORD_CIPHERTEXT: usize = MAX_RECORD_PLAINTEXT + 256;
const CERT_MAGIC: &[u8; 4] = b"NCRT";

// =============================================================================
// 2. Errors & Identities
// =============================================================================

/// Errors returned by TLS 1.3 handshake, record framing, or HTTPS operations.
#[derive(Debug)]
pub enum TlsError {
    /// Underlying socket / transport I/O failure.
    Io(io::Error),
    /// Cryptographic primitive failure (HKDF, X25519 low-order point, AEAD).
    Crypto(CryptoError),
    /// Record AEAD tag verification failed (tampered ciphertext, header/AAD, or nonce desync).
    BadRecordMac,
    /// Server `CertificateVerify` Ed25519 signature verification failed.
    InvalidSignature,
    /// Server certificate public key was not in the client's trusted key set or mismatched SNI.
    UntrustedCertificate(String),
    /// Handshake `Finished` HMAC verification failed.
    BadFinishedMac,
    /// Peer sent an unsupported protocol version or cipher suite.
    UnsupportedVersionOrCipher(String),
    /// Malformed or unexpected TLS record or handshake message.
    UnexpectedMessage(String),
    /// Peer sent a TLS Alert record `(level, description)`.
    PeerAlert(u8, u8),
    /// Record sequence number exhausted `u64::MAX`.
    SequenceOverflow,
    /// HTTP parsing or validation error over TLS.
    Http(String),
}

impl fmt::Display for TlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "TLS I/O error: {e}"),
            Self::Crypto(e) => write!(f, "TLS crypto error: {e}"),
            Self::BadRecordMac => {
                write!(f, "TLS record AEAD authentication failed (bad_record_mac)")
            }
            Self::InvalidSignature => write!(f, "TLS CertificateVerify Ed25519 signature invalid"),
            Self::UntrustedCertificate(msg) => write!(f, "TLS untrusted server certificate: {msg}"),
            Self::BadFinishedMac => write!(f, "TLS Finished verify_data MAC mismatch"),
            Self::UnsupportedVersionOrCipher(msg) => {
                write!(f, "TLS unsupported version or cipher suite: {msg}")
            }
            Self::UnexpectedMessage(msg) => write!(f, "TLS unexpected or malformed message: {msg}"),
            Self::PeerAlert(lvl, desc) => {
                write!(f, "TLS peer alert (level={lvl}, description={desc})")
            }
            Self::SequenceOverflow => write!(f, "TLS record sequence number overflow"),
            Self::Http(msg) => write!(f, "HTTPS protocol error: {msg}"),
        }
    }
}

impl std::error::Error for TlsError {}

impl From<io::Error> for TlsError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<CryptoError> for TlsError {
    fn from(err: CryptoError) -> Self {
        Self::Crypto(err)
    }
}

/// Server Ed25519 identity used to sign TLS 1.3 `CertificateVerify` handshake transcripts.
#[derive(Clone)]
pub struct TlsServerIdentity {
    subject: String,
    public_key: [u8; 32],
    signing_seed: [u8; 32],
}

impl TlsServerIdentity {
    /// Generates a fresh Ed25519 server identity from the OS CSPRNG.
    pub fn generate(subject: impl Into<String>) -> io::Result<Self> {
        let seed: [u8; 32] = csprng::random_bytes()?;
        Ok(Self::from_seed(seed, subject))
    }

    /// Creates a deterministic server identity from a 32-byte Ed25519 secret seed.
    pub fn from_seed(seed: [u8; 32], subject: impl Into<String>) -> Self {
        let public_key = ed25519_public_key(&seed);
        Self {
            subject: subject.into(),
            public_key,
            signing_seed: seed,
        }
    }

    /// Constructs a server identity with an explicit advertised certificate public key
    /// and separate signing seed (useful for negative testing of invalid `CertificateVerify`
    /// signatures against a pinned server key).
    pub fn from_raw_parts(
        subject: impl Into<String>,
        advertised_public_key: [u8; 32],
        signing_seed: [u8; 32],
    ) -> Self {
        Self {
            subject: subject.into(),
            public_key: advertised_public_key,
            signing_seed,
        }
    }

    /// Returns the server's subject name (e.g. `"localhost"`).
    pub fn subject(&self) -> &str {
        &self.subject
    }

    /// Returns the server's 32-byte Ed25519 public key.
    pub const fn public_key(&self) -> [u8; 32] {
        self.public_key
    }

    fn encode_certificate(&self) -> Vec<u8> {
        let subj = self.subject.as_bytes();
        let subj_len = subj.len().min(u16::MAX as usize);
        let mut cert = Vec::with_capacity(4 + 1 + 2 + subj_len + 2 + 32);
        cert.extend_from_slice(CERT_MAGIC);
        cert.push(1); // format version 1
        cert.extend_from_slice(&(subj_len as u16).to_be_bytes());
        cert.extend_from_slice(&subj[..subj_len]);
        cert.extend_from_slice(&SIGNATURE_SCHEME_ED25519.to_be_bytes());
        cert.extend_from_slice(&self.public_key);
        cert
    }
}

impl Drop for TlsServerIdentity {
    fn drop(&mut self) {
        zeroize(&mut self.signing_seed);
    }
}

impl fmt::Debug for TlsServerIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsServerIdentity")
            .field("subject", &self.subject)
            .field("public_key", &self.public_key)
            .field("signing_seed", &"[REDACTED]")
            .finish()
    }
}

/// Decoded server certificate payload extracted from a TLS 1.3 `Certificate` message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsCertificate {
    pub subject: String,
    pub public_key: [u8; 32],
}

impl TlsCertificate {
    fn decode(bytes: &[u8]) -> Result<Self, TlsError> {
        if bytes.len() < 4 + 1 + 2 + 2 + 32 || &bytes[..4] != CERT_MAGIC {
            return Err(TlsError::UnexpectedMessage(
                "invalid Noesis TLS certificate magic/length".to_string(),
            ));
        }
        if bytes[4] != 1 {
            return Err(TlsError::UnexpectedMessage(format!(
                "unsupported certificate version {}",
                bytes[4]
            )));
        }
        let subj_len = usize::from(u16::from_be_bytes([bytes[5], bytes[6]]));
        let needed = 7 + subj_len + 2 + 32;
        if bytes.len() != needed {
            return Err(TlsError::UnexpectedMessage(
                "certificate payload length mismatch".to_string(),
            ));
        }
        let subject = std::str::from_utf8(&bytes[7..7 + subj_len])
            .map_err(|_| TlsError::UnexpectedMessage("non-UTF-8 certificate subject".to_string()))?
            .to_string();
        let algo_pos = 7 + subj_len;
        let algo = u16::from_be_bytes([bytes[algo_pos], bytes[algo_pos + 1]]);
        if algo != SIGNATURE_SCHEME_ED25519 {
            return Err(TlsError::UnsupportedVersionOrCipher(format!(
                "unsupported certificate key algorithm 0x{algo:04x}"
            )));
        }
        let mut public_key = [0u8; 32];
        public_key.copy_from_slice(&bytes[algo_pos + 2..algo_pos + 34]);
        Ok(Self {
            subject,
            public_key,
        })
    }
}

/// Client-side TLS 1.3 verification configuration.
#[derive(Debug, Clone)]
pub struct TlsClientConfig {
    /// Expected server SNI / subject name (e.g. `"localhost"`).
    pub server_name: String,
    /// Pinned trusted Ed25519 server public keys. Empty list rejects all servers unless
    /// `allow_any_self_signed` is explicitly set (default `false`).
    pub trusted_public_keys: Vec<[u8; 32]>,
    /// Whether to require the certificate subject to match `server_name`.
    pub verify_server_name: bool,
}

impl TlsClientConfig {
    /// Creates a client configuration trusting a specific pinned server Ed25519 public key.
    pub fn pinned(server_name: impl Into<String>, server_public_key: [u8; 32]) -> Self {
        Self {
            server_name: server_name.into(),
            trusted_public_keys: vec![server_public_key],
            verify_server_name: true,
        }
    }

    fn verify_certificate(&self, cert: &TlsCertificate) -> Result<(), TlsError> {
        if self.verify_server_name && cert.subject != self.server_name {
            return Err(TlsError::UntrustedCertificate(format!(
                "subject '{}' does not match expected server_name '{}'",
                cert.subject, self.server_name
            )));
        }
        let trusted = self
            .trusted_public_keys
            .iter()
            .any(|pk| ct_eq(pk, &cert.public_key));
        if !trusted {
            return Err(TlsError::UntrustedCertificate(
                "server Ed25519 public key is not in trusted_public_keys".to_string(),
            ));
        }
        Ok(())
    }
}

// =============================================================================
// 3. Underlying Transport Abstraction over `crate::net_std::AsyncTcpStream`
// =============================================================================

/// Byte-stream transport trait underlying [`TlsStream`].
pub trait TlsTransport {
    /// Writes all bytes in `buf` to the peer.
    fn write_all_bytes(&mut self, buf: &[u8]) -> io::Result<()>;
    /// Reads at least 1 byte into `buf` (or returns `Ok(0)` on clean EOF).
    fn read_some_bytes(&mut self, buf: &mut [u8]) -> io::Result<usize>;
    /// Reads exact `buf.len()` bytes or returns `UnexpectedEof`.
    fn read_exact_bytes(&mut self, mut buf: &mut [u8]) -> io::Result<()> {
        while !buf.is_empty() {
            let n = self.read_some_bytes(buf)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF on TLS transport",
                ));
            }
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

/// Zero-`unsafe` TCP transport backed by [`AsyncTcpStream`], [`CompletionRing`], and
/// reusable [`OwnedBuf`]s.
pub struct NetTcpTransport {
    stream: AsyncTcpStream,
    ring: CompletionRing,
    tx_buf: OwnedBuf,
    rx_buf: OwnedBuf,
    rx_start: usize,
    rx_end: usize,
}

impl NetTcpTransport {
    /// Wraps a connected [`AsyncTcpStream`] with its own [`CompletionRing`] and buffers.
    pub fn new(stream: AsyncTcpStream) -> io::Result<Self> {
        let ring = CompletionRing::new(16)?;
        Ok(Self {
            stream,
            ring,
            tx_buf: OwnedBuf::new(32 * 1024),
            rx_buf: OwnedBuf::new(32 * 1024),
            rx_start: 0,
            rx_end: 0,
        })
    }

    /// Connects a loopback TCP transport to `127.0.0.1:port`.
    pub fn connect_loopback(port: u16) -> io::Result<Self> {
        let stream = AsyncTcpStream::connect_loopback(port)?;
        Self::new(stream)
    }

    /// Returns the underlying raw file descriptor for shutdown polling.
    pub fn as_raw_fd(&self) -> i32 {
        self.stream.as_raw_fd()
    }

    /// Returns true if buffered unread wire bytes are already sitting in `rx_buf`.
    pub fn has_buffered_rx(&self) -> bool {
        self.rx_start < self.rx_end
    }
}

impl TlsTransport for NetTcpTransport {
    fn write_all_bytes(&mut self, buf: &[u8]) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if buf.len() > self.tx_buf.capacity() {
            self.tx_buf = OwnedBuf::new(buf.len());
        }
        self.tx_buf.write_bytes(buf)?;
        let tx = std::mem::replace(&mut self.tx_buf, OwnedBuf::new(0));
        self.tx_buf = self.stream.write_all_owned(&mut self.ring, tx)?;
        Ok(())
    }

    fn read_some_bytes(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.rx_start < self.rx_end {
            let avail = self.rx_end - self.rx_start;
            let take = avail.min(out.len());
            out[..take]
                .copy_from_slice(&self.rx_buf.as_full_slice()[self.rx_start..self.rx_start + take]);
            self.rx_start += take;
            if self.rx_start == self.rx_end {
                self.rx_start = 0;
                self.rx_end = 0;
            }
            return Ok(take);
        }

        let rx = std::mem::replace(&mut self.rx_buf, OwnedBuf::new(0));
        let (returned, n) = self.stream.read_owned(&mut self.ring, rx)?;
        self.rx_buf = returned;
        if n == 0 {
            return Ok(0);
        }
        let take = n.min(out.len());
        out[..take].copy_from_slice(&self.rx_buf.as_full_slice()[..take]);
        if take < n {
            self.rx_start = take;
            self.rx_end = n;
        }
        Ok(take)
    }
}

// =============================================================================
// 4. TLS 1.3 Key Schedule & AEAD Record Cipher State
// =============================================================================

struct TrafficCipher {
    secret: [u8; 32],
    key: [u8; 32],
    iv: [u8; 12],
    seq: u64,
}

impl TrafficCipher {
    fn from_secret(secret: [u8; 32]) -> Result<Self, TlsError> {
        let mut key = [0u8; 32];
        let mut iv = [0u8; 12];
        hkdf_expand_label(&secret, b"key", b"", &mut key)?;
        hkdf_expand_label(&secret, b"iv", b"", &mut iv)?;
        Ok(Self {
            secret,
            key,
            iv,
            seq: 0,
        })
    }

    fn update_key(&mut self) -> Result<(), TlsError> {
        let mut next_secret = [0u8; 32];
        hkdf_expand_label(&self.secret, b"traffic upd", b"", &mut next_secret)?;
        let mut next_key = [0u8; 32];
        let mut next_iv = [0u8; 12];
        hkdf_expand_label(&next_secret, b"key", b"", &mut next_key)?;
        hkdf_expand_label(&next_secret, b"iv", b"", &mut next_iv)?;
        zeroize(&mut self.secret);
        zeroize(&mut self.key);
        zeroize(&mut self.iv);
        self.secret = next_secret;
        self.key = next_key;
        self.iv = next_iv;
        self.seq = 0;
        Ok(())
    }

    fn build_nonce(&self) -> [u8; 12] {
        let mut nonce = self.iv;
        let seq_be = self.seq.to_be_bytes();
        for i in 0..8 {
            nonce[4 + i] ^= seq_be[i];
        }
        nonce
    }

    fn encrypt_record(&mut self, inner_type: u8, plaintext: &[u8]) -> Result<Vec<u8>, TlsError> {
        if plaintext.len() > MAX_RECORD_PLAINTEXT {
            return Err(TlsError::UnexpectedMessage(
                "plaintext exceeds TLS 1.3 max record fragment (16 KiB)".to_string(),
            ));
        }
        if self.seq == u64::MAX {
            return Err(TlsError::SequenceOverflow);
        }

        let mut inner = Vec::with_capacity(plaintext.len() + 1);
        inner.extend_from_slice(plaintext);
        inner.push(inner_type);

        let encrypted_len = inner.len() + 16;
        let header = [
            CONTENT_TYPE_APPLICATION_DATA,
            (TLS_LEGACY_VERSION_1_2 >> 8) as u8,
            TLS_LEGACY_VERSION_1_2 as u8,
            (encrypted_len >> 8) as u8,
            encrypted_len as u8,
        ];
        let nonce = self.build_nonce();
        let (ct, tag) = chacha20_poly1305_encrypt(&self.key, &nonce, &header, &inner);
        self.seq += 1;

        let mut record = Vec::with_capacity(5 + encrypted_len);
        record.extend_from_slice(&header);
        record.extend_from_slice(&ct);
        record.extend_from_slice(&tag);
        Ok(record)
    }

    fn decrypt_record(
        &mut self,
        outer_header: [u8; 5],
        payload: &[u8],
    ) -> Result<(u8, Vec<u8>), TlsError> {
        if outer_header[0] != CONTENT_TYPE_APPLICATION_DATA {
            return Err(TlsError::UnexpectedMessage(format!(
                "expected encrypted outer record type 0x17, got 0x{:02x}",
                outer_header[0]
            )));
        }
        if outer_header[1] != 0x03 || outer_header[2] != 0x03 {
            return Err(TlsError::UnsupportedVersionOrCipher(format!(
                "unexpected encrypted record legacy version 0x{:02x}{:02x}",
                outer_header[1], outer_header[2]
            )));
        }
        if payload.len() < 17 {
            return Err(TlsError::BadRecordMac);
        }
        if self.seq == u64::MAX {
            return Err(TlsError::SequenceOverflow);
        }

        let ct_len = payload.len() - 16;
        let ct = &payload[..ct_len];
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&payload[ct_len..]);

        let nonce = self.build_nonce();
        let mut inner = chacha20_poly1305_decrypt(&self.key, &nonce, &outer_header, ct, &tag)
            .map_err(|_| TlsError::BadRecordMac)?;
        self.seq += 1;

        // RFC 8446 Section 5.4: strip zero padding to locate the inner ContentType byte.
        while inner.last() == Some(&0) {
            inner.pop();
        }
        let inner_type = inner.pop().ok_or_else(|| {
            TlsError::UnexpectedMessage("TLSInnerPlaintext missing content type byte".to_string())
        })?;
        Ok((inner_type, inner))
    }
}

impl Drop for TrafficCipher {
    fn drop(&mut self) {
        zeroize(&mut self.secret);
        zeroize(&mut self.key);
        zeroize(&mut self.iv);
    }
}

/// Computes RFC 8446 Section 7.1 `Derive-Secret(Secret, Label, TranscriptHash)`.
fn derive_secret(
    secret: &[u8; 32],
    label: &[u8],
    transcript_hash: &[u8; 32],
) -> Result<[u8; 32], TlsError> {
    let mut out = [0u8; 32];
    hkdf_expand_label(secret, label, transcript_hash, &mut out)?;
    Ok(out)
}

/// Computes RFC 8446 Section 4.4.4 `Finished` verify_data for a traffic secret & transcript hash.
fn compute_finished_mac(
    base_key: &[u8; 32],
    transcript_hash: &[u8; 32],
) -> Result<[u8; 32], TlsError> {
    let mut finished_key = [0u8; 32];
    hkdf_expand_label(base_key, b"finished", b"", &mut finished_key)?;
    let mac = hmac_sha256(&finished_key, transcript_hash);
    zeroize(&mut finished_key);
    Ok(mac)
}

/// Builds the exact 130-byte RFC 8446 Section 4.4.3 server `CertificateVerify` signing payload.
pub fn build_server_cert_verify_input(transcript_hash: &[u8; 32]) -> [u8; 130] {
    const CONTEXT: &[u8; 33] = b"TLS 1.3, server CertificateVerify";
    let mut out = [0u8; 130];
    out[..64].fill(0x20);
    out[64..97].copy_from_slice(CONTEXT);
    out[97] = 0x00;
    out[98..130].copy_from_slice(transcript_hash);
    out
}

// =============================================================================
// 5. Handshake Message Serialization & Parsing
// =============================================================================

fn wrap_handshake_msg(hs_type: u8, body: &[u8]) -> Vec<u8> {
    let len = body.len();
    let mut out = Vec::with_capacity(4 + len);
    out.push(hs_type);
    out.push(((len >> 16) & 0xff) as u8);
    out.push(((len >> 8) & 0xff) as u8);
    out.push((len & 0xff) as u8);
    out.extend_from_slice(body);
    out
}

fn parse_handshake_msg(raw: &[u8]) -> Result<(u8, &[u8], usize), TlsError> {
    if raw.len() < 4 {
        return Err(TlsError::UnexpectedMessage(
            "truncated TLS handshake message header".to_string(),
        ));
    }
    let hs_type = raw[0];
    let len = (usize::from(raw[1]) << 16) | (usize::from(raw[2]) << 8) | usize::from(raw[3]);
    if raw.len() < 4 + len {
        return Err(TlsError::UnexpectedMessage(
            "truncated TLS handshake message body".to_string(),
        ));
    }
    Ok((hs_type, &raw[4..4 + len], 4 + len))
}

fn write_plaintext_record<T: TlsTransport>(
    transport: &mut T,
    content_type: u8,
    legacy_version: u16,
    payload: &[u8],
) -> Result<(), TlsError> {
    let mut record = Vec::with_capacity(5 + payload.len());
    record.push(content_type);
    record.extend_from_slice(&legacy_version.to_be_bytes());
    record.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    record.extend_from_slice(payload);
    transport.write_all_bytes(&record)?;
    Ok(())
}

fn read_raw_record<T: TlsTransport>(transport: &mut T) -> Result<([u8; 5], Vec<u8>), TlsError> {
    let mut header = [0u8; 5];
    transport.read_exact_bytes(&mut header)?;
    let len = usize::from(u16::from_be_bytes([header[3], header[4]]));
    if len > MAX_RECORD_CIPHERTEXT {
        return Err(TlsError::UnexpectedMessage(format!(
            "TLS record length {len} exceeds maximum {MAX_RECORD_CIPHERTEXT}"
        )));
    }
    let mut body = vec![0u8; len];
    transport.read_exact_bytes(&mut body)?;
    Ok((header, body))
}

fn push_ext(dst: &mut Vec<u8>, ext_type: u16, data: &[u8]) {
    dst.extend_from_slice(&ext_type.to_be_bytes());
    dst.extend_from_slice(&(data.len() as u16).to_be_bytes());
    dst.extend_from_slice(data);
}

fn build_client_hello(
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    client_x25519_pub: &[u8; 32],
    server_name: &str,
) -> Vec<u8> {
    let mut body = Vec::with_capacity(256);
    body.extend_from_slice(&TLS_LEGACY_VERSION_1_2.to_be_bytes());
    body.extend_from_slice(client_random);
    body.push(session_id.len() as u8);
    body.extend_from_slice(session_id);
    // Cipher suites: TLS_CHACHA20_POLY1305_SHA256 (0x1303)
    body.extend_from_slice(&2u16.to_be_bytes());
    body.extend_from_slice(&TLS_CHACHA20_POLY1305_SHA256.to_be_bytes());
    // Legacy compression methods: [null]
    body.push(1);
    body.push(0);

    let mut exts = Vec::with_capacity(128);
    // supported_versions: [0x0304]
    push_ext(&mut exts, EXT_SUPPORTED_VERSIONS, &[2, 0x03, 0x04]);
    // supported_groups: [x25519]
    push_ext(&mut exts, EXT_SUPPORTED_GROUPS, &[0, 2, 0x00, 0x1d]);
    // signature_algorithms: [ed25519]
    push_ext(&mut exts, EXT_SIGNATURE_ALGORITHMS, &[0, 2, 0x08, 0x07]);
    // key_share: client_shares = [(x25519, 32-byte key)]
    let mut ks = Vec::with_capacity(38);
    ks.extend_from_slice(&36u16.to_be_bytes());
    ks.extend_from_slice(&NAMED_GROUP_X25519.to_be_bytes());
    ks.extend_from_slice(&32u16.to_be_bytes());
    ks.extend_from_slice(client_x25519_pub);
    push_ext(&mut exts, EXT_KEY_SHARE, &ks);
    // server_name (SNI)
    if !server_name.is_empty() {
        let name_bytes = server_name.as_bytes();
        let entry_len = 1 + 2 + name_bytes.len();
        let mut sni = Vec::with_capacity(2 + entry_len);
        sni.extend_from_slice(&(entry_len as u16).to_be_bytes());
        sni.push(0); // host_name
        sni.extend_from_slice(&(name_bytes.len() as u16).to_be_bytes());
        sni.extend_from_slice(name_bytes);
        push_ext(&mut exts, EXT_SERVER_NAME, &sni);
    }

    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(&exts);
    wrap_handshake_msg(HS_CLIENT_HELLO, &body)
}

struct ParsedClientHello {
    session_id: Vec<u8>,
    client_x25519_pub: [u8; 32],
    server_name: Option<String>,
}

fn parse_client_hello(body: &[u8]) -> Result<ParsedClientHello, TlsError> {
    if body.len() < 2 + 32 + 1 {
        return Err(TlsError::UnexpectedMessage(
            "ClientHello truncated".to_string(),
        ));
    }
    let mut pos = 2 + 32; // skip legacy_version + random
    let sid_len = usize::from(body[pos]);
    pos += 1;
    if pos + sid_len + 2 > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "ClientHello session_id truncated".to_string(),
        ));
    }
    let session_id = body[pos..pos + sid_len].to_vec();
    pos += sid_len;

    let cs_len = usize::from(u16::from_be_bytes([body[pos], body[pos + 1]]));
    pos += 2;
    if cs_len == 0 || cs_len % 2 != 0 || pos + cs_len + 1 > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "ClientHello cipher_suites malformed".to_string(),
        ));
    }
    let mut supports_chacha = false;
    for chunk in body[pos..pos + cs_len].chunks_exact(2) {
        if u16::from_be_bytes([chunk[0], chunk[1]]) == TLS_CHACHA20_POLY1305_SHA256 {
            supports_chacha = true;
        }
    }
    if !supports_chacha {
        return Err(TlsError::UnsupportedVersionOrCipher(
            "client does not offer TLS_CHACHA20_POLY1305_SHA256".to_string(),
        ));
    }
    pos += cs_len;

    let comp_len = usize::from(body[pos]);
    pos += 1;
    if pos + comp_len + 2 > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "ClientHello compression_methods truncated".to_string(),
        ));
    }
    pos += comp_len;

    let exts_len = usize::from(u16::from_be_bytes([body[pos], body[pos + 1]]));
    pos += 2;
    if pos + exts_len > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "ClientHello extensions truncated".to_string(),
        ));
    }
    let exts_end = pos + exts_len;

    let mut supports_tls13 = false;
    let mut client_key_share: Option<[u8; 32]> = None;
    let mut server_name: Option<String> = None;

    while pos + 4 <= exts_end {
        let ext_type = u16::from_be_bytes([body[pos], body[pos + 1]]);
        let ext_len = usize::from(u16::from_be_bytes([body[pos + 2], body[pos + 3]]));
        pos += 4;
        if pos + ext_len > exts_end {
            return Err(TlsError::UnexpectedMessage(
                "ClientHello extension truncated".to_string(),
            ));
        }
        let ext_data = &body[pos..pos + ext_len];
        pos += ext_len;

        match ext_type {
            EXT_SUPPORTED_VERSIONS => {
                if ext_data.is_empty() {
                    continue;
                }
                let list_len = usize::from(ext_data[0]);
                if list_len < ext_data.len() {
                    for v in ext_data[1..1 + list_len].chunks_exact(2) {
                        if u16::from_be_bytes([v[0], v[1]]) == TLS_VERSION_1_3 {
                            supports_tls13 = true;
                        }
                    }
                }
            }
            EXT_KEY_SHARE => {
                if ext_data.len() < 2 {
                    continue;
                }
                let list_len = usize::from(u16::from_be_bytes([ext_data[0], ext_data[1]]));
                let mut kpos = 2;
                let kend = (2 + list_len).min(ext_data.len());
                while kpos + 4 <= kend {
                    let group = u16::from_be_bytes([ext_data[kpos], ext_data[kpos + 1]]);
                    let klen =
                        usize::from(u16::from_be_bytes([ext_data[kpos + 2], ext_data[kpos + 3]]));
                    kpos += 4;
                    if kpos + klen > kend {
                        break;
                    }
                    if group == NAMED_GROUP_X25519 && klen == 32 {
                        let mut pk = [0u8; 32];
                        pk.copy_from_slice(&ext_data[kpos..kpos + 32]);
                        client_key_share = Some(pk);
                    }
                    kpos += klen;
                }
            }
            EXT_SERVER_NAME if ext_data.len() >= 5 && ext_data[2] == 0 => {
                let nlen = usize::from(u16::from_be_bytes([ext_data[3], ext_data[4]]));
                if 5 + nlen <= ext_data.len() {
                    if let Ok(s) = std::str::from_utf8(&ext_data[5..5 + nlen]) {
                        server_name = Some(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    if !supports_tls13 {
        return Err(TlsError::UnsupportedVersionOrCipher(
            "client does not support TLS 1.3 (0x0304)".to_string(),
        ));
    }
    let client_x25519_pub = client_key_share.ok_or_else(|| {
        TlsError::UnsupportedVersionOrCipher("client missing X25519 key_share".to_string())
    })?;

    Ok(ParsedClientHello {
        session_id,
        client_x25519_pub,
        server_name,
    })
}

fn build_server_hello(
    server_random: &[u8; 32],
    session_id: &[u8],
    server_x25519_pub: &[u8; 32],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(128);
    body.extend_from_slice(&TLS_LEGACY_VERSION_1_2.to_be_bytes());
    body.extend_from_slice(server_random);
    body.push(session_id.len() as u8);
    body.extend_from_slice(session_id);
    body.extend_from_slice(&TLS_CHACHA20_POLY1305_SHA256.to_be_bytes());
    body.push(0); // legacy_compression_method

    let mut exts = Vec::with_capacity(64);
    push_ext(&mut exts, EXT_SUPPORTED_VERSIONS, &[0x03, 0x04]);
    let mut ks = Vec::with_capacity(36);
    ks.extend_from_slice(&NAMED_GROUP_X25519.to_be_bytes());
    ks.extend_from_slice(&32u16.to_be_bytes());
    ks.extend_from_slice(server_x25519_pub);
    push_ext(&mut exts, EXT_KEY_SHARE, &ks);

    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(&exts);
    wrap_handshake_msg(HS_SERVER_HELLO, &body)
}

struct ParsedServerHello {
    server_x25519_pub: [u8; 32],
}

fn parse_server_hello(body: &[u8]) -> Result<ParsedServerHello, TlsError> {
    if body.len() < 2 + 32 + 1 {
        return Err(TlsError::UnexpectedMessage(
            "ServerHello truncated".to_string(),
        ));
    }
    let mut pos = 2 + 32;
    let sid_len = usize::from(body[pos]);
    pos += 1;
    if pos + sid_len + 2 + 1 + 2 > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "ServerHello fields truncated".to_string(),
        ));
    }
    pos += sid_len;

    let cipher = u16::from_be_bytes([body[pos], body[pos + 1]]);
    pos += 2;
    if cipher != TLS_CHACHA20_POLY1305_SHA256 {
        return Err(TlsError::UnsupportedVersionOrCipher(format!(
            "server selected unsupported cipher suite 0x{cipher:04x}"
        )));
    }
    if body[pos] != 0 {
        return Err(TlsError::UnexpectedMessage(
            "ServerHello non-zero compression method".to_string(),
        ));
    }
    pos += 1;

    let exts_len = usize::from(u16::from_be_bytes([body[pos], body[pos + 1]]));
    pos += 2;
    if pos + exts_len > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "ServerHello extensions truncated".to_string(),
        ));
    }
    let exts_end = pos + exts_len;

    let mut version_ok = false;
    let mut server_pub: Option<[u8; 32]> = None;

    while pos + 4 <= exts_end {
        let ext_type = u16::from_be_bytes([body[pos], body[pos + 1]]);
        let ext_len = usize::from(u16::from_be_bytes([body[pos + 2], body[pos + 3]]));
        pos += 4;
        if pos + ext_len > exts_end {
            return Err(TlsError::UnexpectedMessage(
                "ServerHello extension truncated".to_string(),
            ));
        }
        let ext_data = &body[pos..pos + ext_len];
        pos += ext_len;

        match ext_type {
            EXT_SUPPORTED_VERSIONS => {
                if ext_data.len() == 2
                    && u16::from_be_bytes([ext_data[0], ext_data[1]]) == TLS_VERSION_1_3
                {
                    version_ok = true;
                }
            }
            EXT_KEY_SHARE
                if ext_data.len() == 36
                    && u16::from_be_bytes([ext_data[0], ext_data[1]]) == NAMED_GROUP_X25519
                    && u16::from_be_bytes([ext_data[2], ext_data[3]]) == 32 =>
            {
                let mut pk = [0u8; 32];
                pk.copy_from_slice(&ext_data[4..36]);
                server_pub = Some(pk);
            }
            _ => {}
        }
    }

    if !version_ok {
        return Err(TlsError::UnsupportedVersionOrCipher(
            "server did not confirm TLS 1.3 (0x0304)".to_string(),
        ));
    }
    let server_x25519_pub = server_pub.ok_or_else(|| {
        TlsError::UnsupportedVersionOrCipher("server missing X25519 key_share".to_string())
    })?;
    Ok(ParsedServerHello { server_x25519_pub })
}

fn build_encrypted_extensions() -> Vec<u8> {
    // Empty extensions list (2-byte length = 0).
    wrap_handshake_msg(HS_ENCRYPTED_EXTENSIONS, &[0, 0])
}

fn build_certificate_msg(identity: &TlsServerIdentity) -> Vec<u8> {
    let cert_bytes = identity.encode_certificate();
    // CertificateEntry: opaque cert_data<1..2^24-1> + Extension extensions<0..2^16-1> (0)
    let entry_len = 3 + cert_bytes.len() + 2;
    let mut body = Vec::with_capacity(1 + 3 + entry_len);
    body.push(0); // certificate_request_context (empty)
    body.push(((entry_len >> 16) & 0xff) as u8);
    body.push(((entry_len >> 8) & 0xff) as u8);
    body.push((entry_len & 0xff) as u8);
    body.push(((cert_bytes.len() >> 16) & 0xff) as u8);
    body.push(((cert_bytes.len() >> 8) & 0xff) as u8);
    body.push((cert_bytes.len() & 0xff) as u8);
    body.extend_from_slice(&cert_bytes);
    body.extend_from_slice(&0u16.to_be_bytes()); // entry extensions
    wrap_handshake_msg(HS_CERTIFICATE, &body)
}

fn parse_certificate_msg(body: &[u8]) -> Result<TlsCertificate, TlsError> {
    if body.len() < 1 + 3 {
        return Err(TlsError::UnexpectedMessage(
            "Certificate message truncated".to_string(),
        ));
    }
    let ctx_len = usize::from(body[0]);
    let mut pos = 1 + ctx_len;
    if pos + 3 > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "Certificate list header truncated".to_string(),
        ));
    }
    let list_len = (usize::from(body[pos]) << 16)
        | (usize::from(body[pos + 1]) << 8)
        | usize::from(body[pos + 2]);
    pos += 3;
    if list_len < 5 || pos + list_len > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "Certificate list empty or truncated".to_string(),
        ));
    }
    let cert_len = (usize::from(body[pos]) << 16)
        | (usize::from(body[pos + 1]) << 8)
        | usize::from(body[pos + 2]);
    pos += 3;
    if pos + cert_len > body.len() {
        return Err(TlsError::UnexpectedMessage(
            "Certificate entry truncated".to_string(),
        ));
    }
    TlsCertificate::decode(&body[pos..pos + cert_len])
}

fn build_certificate_verify_msg(signature: &[u8; 64]) -> Vec<u8> {
    let mut body = Vec::with_capacity(2 + 2 + 64);
    body.extend_from_slice(&SIGNATURE_SCHEME_ED25519.to_be_bytes());
    body.extend_from_slice(&64u16.to_be_bytes());
    body.extend_from_slice(signature);
    wrap_handshake_msg(HS_CERTIFICATE_VERIFY, &body)
}

fn parse_certificate_verify_msg(body: &[u8]) -> Result<[u8; 64], TlsError> {
    if body.len() != 68 {
        return Err(TlsError::UnexpectedMessage(
            "CertificateVerify length invalid for Ed25519".to_string(),
        ));
    }
    let scheme = u16::from_be_bytes([body[0], body[1]]);
    if scheme != SIGNATURE_SCHEME_ED25519 {
        return Err(TlsError::UnsupportedVersionOrCipher(format!(
            "unsupported CertificateVerify scheme 0x{scheme:04x}"
        )));
    }
    let sig_len = u16::from_be_bytes([body[2], body[3]]);
    if sig_len != 64 {
        return Err(TlsError::UnexpectedMessage(
            "Ed25519 CertificateVerify signature length != 64".to_string(),
        ));
    }
    let mut sig = [0u8; 64];
    sig.copy_from_slice(&body[4..68]);
    Ok(sig)
}

fn build_finished_msg(verify_data: &[u8; 32]) -> Vec<u8> {
    wrap_handshake_msg(HS_FINISHED, verify_data)
}

fn build_key_update_msg(request_peer_update: bool) -> Vec<u8> {
    wrap_handshake_msg(HS_KEY_UPDATE, &[u8::from(request_peer_update)])
}

// =============================================================================
// 6. TlsStream<T> (Full RFC 8446 Client & Server State Machine)
// =============================================================================

/// Authenticated, encrypted RFC 8446 TLS 1.3 connection over any [`TlsTransport`].
pub struct TlsStream<T: TlsTransport> {
    transport: T,
    read_cipher: TrafficCipher,
    write_cipher: TrafficCipher,
    read_app_buf: Vec<u8>,
    read_app_pos: usize,
    peer_server_name: Option<String>,
    peer_public_key: Option<[u8; 32]>,
    key_updates_sent: u64,
    key_updates_received: u64,
    records_sent: u64,
    records_received: u64,
    peer_closed: bool,
}

impl<T: TlsTransport> TlsStream<T> {
    /// Performs a complete RFC 8446 TLS 1.3 client handshake over `transport`.
    pub fn client_handshake(mut transport: T, config: &TlsClientConfig) -> Result<Self, TlsError> {
        let client_random: [u8; 32] = csprng::random_bytes()?;
        let session_id: [u8; 32] = csprng::random_bytes()?;
        let mut client_priv: [u8; 32] = csprng::random_bytes()?;
        let client_pub = x25519_basepoint(&client_priv);

        let mut transcript = Sha256Hasher::new();

        // 1. Send ClientHello
        let ch = build_client_hello(
            &client_random,
            &session_id,
            &client_pub,
            &config.server_name,
        );
        transcript.update(&ch);
        write_plaintext_record(
            &mut transport,
            CONTENT_TYPE_HANDSHAKE,
            TLS_LEGACY_VERSION_1_0,
            &ch,
        )?;

        // 2. Receive ServerHello
        let (sh_hdr, sh_rec) = read_raw_record(&mut transport)?;
        if sh_hdr[0] == CONTENT_TYPE_ALERT && sh_rec.len() >= 2 {
            zeroize(&mut client_priv);
            return Err(TlsError::PeerAlert(sh_rec[0], sh_rec[1]));
        }
        if sh_hdr[0] != CONTENT_TYPE_HANDSHAKE {
            zeroize(&mut client_priv);
            return Err(TlsError::UnexpectedMessage(format!(
                "expected ServerHello handshake record, got 0x{:02x}",
                sh_hdr[0]
            )));
        }
        let (hs_type, sh_body, sh_consumed) = parse_handshake_msg(&sh_rec)?;
        if hs_type != HS_SERVER_HELLO || sh_consumed != sh_rec.len() {
            zeroize(&mut client_priv);
            return Err(TlsError::UnexpectedMessage(
                "expected ServerHello message".to_string(),
            ));
        }
        let parsed_sh = parse_server_hello(sh_body)?;
        transcript.update(&sh_rec);

        // 3. Key schedule: handshake secrets
        let mut shared_secret = match x25519_checked(&client_priv, &parsed_sh.server_x25519_pub) {
            Ok(s) => s,
            Err(e) => {
                zeroize(&mut client_priv);
                return Err(TlsError::Crypto(e));
            }
        };
        zeroize(&mut client_priv);

        let empty_hash = sha256(b"");
        let early_secret = hkdf_extract(&[0u8; 32], &[0u8; 32]);
        let derived_early = derive_secret(&early_secret, b"derived", &empty_hash)?;
        let handshake_secret = hkdf_extract(&derived_early, &shared_secret);
        zeroize(&mut shared_secret);

        let th_ch_sh = transcript.finalize_cloned();
        let c_hs_traffic = derive_secret(&handshake_secret, b"c hs traffic", &th_ch_sh)?;
        let s_hs_traffic = derive_secret(&handshake_secret, b"s hs traffic", &th_ch_sh)?;

        let mut hs_read = TrafficCipher::from_secret(s_hs_traffic)?;
        let mut hs_write = TrafficCipher::from_secret(c_hs_traffic)?;

        // 4. Read server encrypted handshake flight:
        //    EncryptedExtensions, Certificate, CertificateVerify, Finished
        let mut hs_stream_buf: Vec<u8> = Vec::new();
        let read_next_hs_msg = |transport: &mut T,
                                hs_read: &mut TrafficCipher,
                                buf: &mut Vec<u8>|
         -> Result<(u8, Vec<u8>, Vec<u8>), TlsError> {
            loop {
                if buf.len() >= 4 {
                    let msg_len = (usize::from(buf[1]) << 16)
                        | (usize::from(buf[2]) << 8)
                        | usize::from(buf[3]);
                    if buf.len() >= 4 + msg_len {
                        let raw: Vec<u8> = buf.drain(..4 + msg_len).collect();
                        let hs_type = raw[0];
                        let body = raw[4..].to_vec();
                        return Ok((hs_type, body, raw));
                    }
                }
                let (hdr, payload) = read_raw_record(transport)?;
                let (inner_type, plain) = hs_read.decrypt_record(hdr, &payload)?;
                if inner_type == CONTENT_TYPE_ALERT && plain.len() >= 2 {
                    return Err(TlsError::PeerAlert(plain[0], plain[1]));
                }
                if inner_type != CONTENT_TYPE_HANDSHAKE {
                    return Err(TlsError::UnexpectedMessage(format!(
                        "expected encrypted handshake record, got 0x{inner_type:02x}"
                    )));
                }
                buf.extend_from_slice(&plain);
            }
        };

        // 4a. EncryptedExtensions
        let (ee_type, _ee_body, ee_raw) =
            read_next_hs_msg(&mut transport, &mut hs_read, &mut hs_stream_buf)?;
        if ee_type != HS_ENCRYPTED_EXTENSIONS {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_UNEXPECTED_MESSAGE,
            );
            return Err(TlsError::UnexpectedMessage(
                "expected EncryptedExtensions".to_string(),
            ));
        }
        transcript.update(&ee_raw);

        // 4b. Certificate
        let (cert_type, cert_body, cert_raw) =
            read_next_hs_msg(&mut transport, &mut hs_read, &mut hs_stream_buf)?;
        if cert_type != HS_CERTIFICATE {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_UNEXPECTED_MESSAGE,
            );
            return Err(TlsError::UnexpectedMessage(
                "expected server Certificate".to_string(),
            ));
        }
        let cert = parse_certificate_msg(&cert_body)?;
        if let Err(e) = config.verify_certificate(&cert) {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_BAD_CERTIFICATE,
            );
            return Err(e);
        }
        transcript.update(&cert_raw);
        let th_cert = transcript.finalize_cloned();

        // 4c. CertificateVerify (RFC 8446 Section 4.4.3 Ed25519 signature)
        let (cv_type, cv_body, cv_raw) =
            read_next_hs_msg(&mut transport, &mut hs_read, &mut hs_stream_buf)?;
        if cv_type != HS_CERTIFICATE_VERIFY {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_UNEXPECTED_MESSAGE,
            );
            return Err(TlsError::UnexpectedMessage(
                "expected server CertificateVerify".to_string(),
            ));
        }
        let server_sig = parse_certificate_verify_msg(&cv_body)?;
        let verify_input = build_server_cert_verify_input(&th_cert);
        if !ed25519_verify(&cert.public_key, &verify_input, &server_sig) {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_DECRYPT_ERROR,
            );
            return Err(TlsError::InvalidSignature);
        }
        transcript.update(&cv_raw);
        let th_cv = transcript.finalize_cloned();

        // 4d. Server Finished
        let (sfin_type, sfin_body, sfin_raw) =
            read_next_hs_msg(&mut transport, &mut hs_read, &mut hs_stream_buf)?;
        if sfin_type != HS_FINISHED || sfin_body.len() != 32 {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_UNEXPECTED_MESSAGE,
            );
            return Err(TlsError::UnexpectedMessage(
                "expected 32-byte server Finished".to_string(),
            ));
        }
        let expected_sfin = compute_finished_mac(&s_hs_traffic, &th_cv)?;
        if !ct_eq(&sfin_body, &expected_sfin) {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_DECRYPT_ERROR,
            );
            return Err(TlsError::BadFinishedMac);
        }
        transcript.update(&sfin_raw);
        let th_sfin = transcript.finalize_cloned();

        // 5. Derive Application Traffic Secrets
        let derived_hs = derive_secret(&handshake_secret, b"derived", &empty_hash)?;
        let master_secret = hkdf_extract(&derived_hs, &[0u8; 32]);
        let c_ap_traffic = derive_secret(&master_secret, b"c ap traffic", &th_sfin)?;
        let s_ap_traffic = derive_secret(&master_secret, b"s ap traffic", &th_sfin)?;

        // 6. Send Client Finished (encrypted under c_hs_traffic)
        let client_verify_data = compute_finished_mac(&c_hs_traffic, &th_sfin)?;
        let cfin_msg = build_finished_msg(&client_verify_data);
        let cfin_rec = hs_write.encrypt_record(CONTENT_TYPE_HANDSHAKE, &cfin_msg)?;
        transport.write_all_bytes(&cfin_rec)?;

        // 7. Install Application Traffic Ciphers
        let read_cipher = TrafficCipher::from_secret(s_ap_traffic)?;
        let write_cipher = TrafficCipher::from_secret(c_ap_traffic)?;

        Ok(Self {
            transport,
            read_cipher,
            write_cipher,
            read_app_buf: Vec::new(),
            read_app_pos: 0,
            peer_server_name: Some(cert.subject),
            peer_public_key: Some(cert.public_key),
            key_updates_sent: 0,
            key_updates_received: 0,
            records_sent: 0,
            records_received: 0,
            peer_closed: false,
        })
    }

    /// Performs a complete RFC 8446 TLS 1.3 server handshake over `transport`.
    pub fn server_handshake(
        mut transport: T,
        identity: &TlsServerIdentity,
    ) -> Result<Self, TlsError> {
        let mut transcript = Sha256Hasher::new();

        // 1. Read ClientHello
        let (ch_hdr, ch_rec) = read_raw_record(&mut transport)?;
        if ch_hdr[0] != CONTENT_TYPE_HANDSHAKE {
            let _ = write_plaintext_record(
                &mut transport,
                CONTENT_TYPE_ALERT,
                TLS_LEGACY_VERSION_1_2,
                &[ALERT_LEVEL_FATAL, ALERT_UNEXPECTED_MESSAGE],
            );
            return Err(TlsError::UnexpectedMessage(format!(
                "expected ClientHello handshake record, got 0x{:02x}",
                ch_hdr[0]
            )));
        }
        let (hs_type, ch_body, ch_consumed) = parse_handshake_msg(&ch_rec)?;
        if hs_type != HS_CLIENT_HELLO || ch_consumed != ch_rec.len() {
            let _ = write_plaintext_record(
                &mut transport,
                CONTENT_TYPE_ALERT,
                TLS_LEGACY_VERSION_1_2,
                &[ALERT_LEVEL_FATAL, ALERT_UNEXPECTED_MESSAGE],
            );
            return Err(TlsError::UnexpectedMessage(
                "expected ClientHello message".to_string(),
            ));
        }
        let parsed_ch = match parse_client_hello(ch_body) {
            Ok(p) => p,
            Err(e) => {
                let alert = match &e {
                    TlsError::UnsupportedVersionOrCipher(_) => ALERT_PROTOCOL_VERSION,
                    _ => ALERT_HANDSHAKE_FAILURE,
                };
                let _ = write_plaintext_record(
                    &mut transport,
                    CONTENT_TYPE_ALERT,
                    TLS_LEGACY_VERSION_1_2,
                    &[ALERT_LEVEL_FATAL, alert],
                );
                return Err(e);
            }
        };
        transcript.update(&ch_rec);

        // 2. Generate ephemeral X25519 key pair & compute shared secret
        let server_random: [u8; 32] = csprng::random_bytes()?;
        let mut server_priv: [u8; 32] = csprng::random_bytes()?;
        let server_pub = x25519_basepoint(&server_priv);
        let mut shared_secret = match x25519_checked(&server_priv, &parsed_ch.client_x25519_pub) {
            Ok(s) => s,
            Err(e) => {
                zeroize(&mut server_priv);
                return Err(TlsError::Crypto(e));
            }
        };
        zeroize(&mut server_priv);

        // 3. Send ServerHello
        let sh = build_server_hello(&server_random, &parsed_ch.session_id, &server_pub);
        transcript.update(&sh);
        write_plaintext_record(
            &mut transport,
            CONTENT_TYPE_HANDSHAKE,
            TLS_LEGACY_VERSION_1_2,
            &sh,
        )?;

        // 4. Derive Handshake Traffic Secrets
        let empty_hash = sha256(b"");
        let early_secret = hkdf_extract(&[0u8; 32], &[0u8; 32]);
        let derived_early = derive_secret(&early_secret, b"derived", &empty_hash)?;
        let handshake_secret = hkdf_extract(&derived_early, &shared_secret);
        zeroize(&mut shared_secret);

        let th_ch_sh = transcript.finalize_cloned();
        let c_hs_traffic = derive_secret(&handshake_secret, b"c hs traffic", &th_ch_sh)?;
        let s_hs_traffic = derive_secret(&handshake_secret, b"s hs traffic", &th_ch_sh)?;

        let mut hs_write = TrafficCipher::from_secret(s_hs_traffic)?;
        let mut hs_read = TrafficCipher::from_secret(c_hs_traffic)?;

        // 5. Build & send encrypted server flight:
        //    EncryptedExtensions, Certificate, CertificateVerify, Finished
        let ee = build_encrypted_extensions();
        transcript.update(&ee);

        let cert_msg = build_certificate_msg(identity);
        transcript.update(&cert_msg);
        let th_cert = transcript.finalize_cloned();

        let cv_input = build_server_cert_verify_input(&th_cert);
        let sig = ed25519_sign(&identity.signing_seed, &cv_input);
        let cv_msg = build_certificate_verify_msg(&sig);
        transcript.update(&cv_msg);
        let th_cv = transcript.finalize_cloned();

        let sfin_mac = compute_finished_mac(&s_hs_traffic, &th_cv)?;
        let sfin_msg = build_finished_msg(&sfin_mac);
        transcript.update(&sfin_msg);
        let th_sfin = transcript.finalize_cloned();

        let mut flight =
            Vec::with_capacity(ee.len() + cert_msg.len() + cv_msg.len() + sfin_msg.len());
        flight.extend_from_slice(&ee);
        flight.extend_from_slice(&cert_msg);
        flight.extend_from_slice(&cv_msg);
        flight.extend_from_slice(&sfin_msg);
        let flight_rec = hs_write.encrypt_record(CONTENT_TYPE_HANDSHAKE, &flight)?;
        transport.write_all_bytes(&flight_rec)?;

        // 6. Derive Application Traffic Secrets
        let derived_hs = derive_secret(&handshake_secret, b"derived", &empty_hash)?;
        let master_secret = hkdf_extract(&derived_hs, &[0u8; 32]);
        let c_ap_traffic = derive_secret(&master_secret, b"c ap traffic", &th_sfin)?;
        let s_ap_traffic = derive_secret(&master_secret, b"s ap traffic", &th_sfin)?;

        // 7. Read & verify Client Finished
        let (cfin_hdr, cfin_payload) = read_raw_record(&mut transport)?;
        let (inner_type, plain) = match hs_read.decrypt_record(cfin_hdr, &cfin_payload) {
            Ok(v) => v,
            Err(e) => {
                Self::try_send_encrypted_alert(
                    &mut transport,
                    &mut hs_write,
                    ALERT_LEVEL_FATAL,
                    ALERT_BAD_RECORD_MAC,
                );
                return Err(e);
            }
        };
        if inner_type == CONTENT_TYPE_ALERT && plain.len() >= 2 {
            return Err(TlsError::PeerAlert(plain[0], plain[1]));
        }
        if inner_type != CONTENT_TYPE_HANDSHAKE {
            return Err(TlsError::UnexpectedMessage(
                "expected encrypted client Finished handshake record".to_string(),
            ));
        }
        let (cfin_type, cfin_body, cfin_consumed) = parse_handshake_msg(&plain)?;
        if cfin_type != HS_FINISHED || cfin_body.len() != 32 || cfin_consumed != plain.len() {
            return Err(TlsError::UnexpectedMessage(
                "malformed client Finished message".to_string(),
            ));
        }
        let expected_cfin = compute_finished_mac(&c_hs_traffic, &th_sfin)?;
        if !ct_eq(cfin_body, &expected_cfin) {
            Self::try_send_encrypted_alert(
                &mut transport,
                &mut hs_write,
                ALERT_LEVEL_FATAL,
                ALERT_DECRYPT_ERROR,
            );
            return Err(TlsError::BadFinishedMac);
        }

        // 8. Install Application Traffic Ciphers
        let read_cipher = TrafficCipher::from_secret(c_ap_traffic)?;
        let write_cipher = TrafficCipher::from_secret(s_ap_traffic)?;

        Ok(Self {
            transport,
            read_cipher,
            write_cipher,
            read_app_buf: Vec::new(),
            read_app_pos: 0,
            peer_server_name: parsed_ch.server_name,
            peer_public_key: None,
            key_updates_sent: 0,
            key_updates_received: 0,
            records_sent: 0,
            records_received: 0,
            peer_closed: false,
        })
    }

    fn try_send_encrypted_alert(
        transport: &mut T,
        cipher: &mut TrafficCipher,
        level: u8,
        desc: u8,
    ) {
        if let Ok(rec) = cipher.encrypt_record(CONTENT_TYPE_ALERT, &[level, desc]) {
            let _ = transport.write_all_bytes(&rec);
        }
    }

    /// Returns the negotiated TLS protocol version (`0x0304`).
    pub const fn protocol_version(&self) -> u16 {
        TLS_VERSION_1_3
    }

    /// Returns the negotiated cipher suite (`0x1303` = `TLS_CHACHA20_POLY1305_SHA256`).
    pub const fn cipher_suite(&self) -> u16 {
        TLS_CHACHA20_POLY1305_SHA256
    }

    /// Returns the peer's SNI / certificate subject name, if negotiated.
    pub fn peer_server_name(&self) -> Option<&str> {
        self.peer_server_name.as_deref()
    }

    /// Returns the verified server Ed25519 public key (populated on client connections).
    pub const fn peer_public_key(&self) -> Option<[u8; 32]> {
        self.peer_public_key
    }

    /// Number of TLS 1.3 `KeyUpdate` rotations initiated by this side.
    pub const fn key_updates_sent(&self) -> u64 {
        self.key_updates_sent
    }

    /// Number of TLS 1.3 `KeyUpdate` rotations received from the peer.
    pub const fn key_updates_received(&self) -> u64 {
        self.key_updates_received
    }

    /// Number of encrypted application records transmitted.
    pub const fn records_sent(&self) -> u64 {
        self.records_sent
    }

    /// Number of encrypted records decrypted after handshake completion.
    pub const fn records_received(&self) -> u64 {
        self.records_received
    }

    /// Returns a reference to the underlying transport.
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// Returns true if decrypted unread application bytes are currently buffered.
    pub fn has_buffered_app_data(&self) -> bool {
        self.read_app_pos < self.read_app_buf.len()
    }

    /// Encrypts and writes all application bytes in `data`, automatically fragmenting into
    /// RFC 8446 `<= 16 KiB` records.
    pub fn write_app_data(&mut self, data: &[u8]) -> Result<(), TlsError> {
        if data.is_empty() {
            return Ok(());
        }
        for chunk in data.chunks(MAX_RECORD_PLAINTEXT) {
            let rec = self
                .write_cipher
                .encrypt_record(CONTENT_TYPE_APPLICATION_DATA, chunk)?;
            self.transport.write_all_bytes(&rec)?;
            self.records_sent += 1;
        }
        Ok(())
    }

    /// Initiates an RFC 8446 Section 4.6.3 `KeyUpdate`, rotating this side's outbound
    /// traffic key immediately and optionally requesting the peer to rotate its own write key.
    pub fn key_update(&mut self, request_peer_update: bool) -> Result<(), TlsError> {
        let ku = build_key_update_msg(request_peer_update);
        let rec = self
            .write_cipher
            .encrypt_record(CONTENT_TYPE_HANDSHAKE, &ku)?;
        self.transport.write_all_bytes(&rec)?;
        self.write_cipher.update_key()?;
        self.key_updates_sent += 1;
        self.records_sent += 1;
        Ok(())
    }

    /// Sends an encrypted TLS 1.3 `close_notify` alert for graceful transport shutdown.
    pub fn send_close_notify(&mut self) -> Result<(), TlsError> {
        let rec = self.write_cipher.encrypt_record(
            CONTENT_TYPE_ALERT,
            &[ALERT_LEVEL_WARNING, ALERT_CLOSE_NOTIFY],
        )?;
        self.transport.write_all_bytes(&rec)?;
        Ok(())
    }

    /// Reads decrypted application data into `out`, transparently handling post-handshake
    /// `KeyUpdate` rotations and `close_notify` alerts (`Ok(0)` on clean EOF).
    pub fn read_app_data(&mut self, out: &mut [u8]) -> Result<usize, TlsError> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.read_app_pos < self.read_app_buf.len() {
            let avail = self.read_app_buf.len() - self.read_app_pos;
            let take = avail.min(out.len());
            out[..take]
                .copy_from_slice(&self.read_app_buf[self.read_app_pos..self.read_app_pos + take]);
            self.read_app_pos += take;
            if self.read_app_pos == self.read_app_buf.len() {
                self.read_app_buf.clear();
                self.read_app_pos = 0;
            }
            return Ok(take);
        }
        if self.peer_closed {
            return Ok(0);
        }

        loop {
            let (hdr, payload) = match read_raw_record(&mut self.transport) {
                Ok(v) => v,
                Err(TlsError::Io(ref e)) if e.kind() == io::ErrorKind::UnexpectedEof => {
                    self.peer_closed = true;
                    return Ok(0);
                }
                Err(e) => return Err(e),
            };
            let (inner_type, plain) = match self.read_cipher.decrypt_record(hdr, &payload) {
                Ok(v) => v,
                Err(e) => {
                    Self::try_send_encrypted_alert(
                        &mut self.transport,
                        &mut self.write_cipher,
                        ALERT_LEVEL_FATAL,
                        ALERT_BAD_RECORD_MAC,
                    );
                    return Err(e);
                }
            };
            self.records_received += 1;

            match inner_type {
                CONTENT_TYPE_APPLICATION_DATA => {
                    if plain.is_empty() {
                        continue;
                    }
                    let take = plain.len().min(out.len());
                    out[..take].copy_from_slice(&plain[..take]);
                    if take < plain.len() {
                        self.read_app_buf = plain;
                        self.read_app_pos = take;
                    }
                    return Ok(take);
                }
                CONTENT_TYPE_HANDSHAKE => {
                    // Handle post-handshake KeyUpdate (RFC 8446 Section 4.6.3)
                    let (hs_type, hs_body, consumed) = parse_handshake_msg(&plain)?;
                    if hs_type == HS_KEY_UPDATE && hs_body.len() == 1 && consumed == plain.len() {
                        let req = hs_body[0];
                        if req > 1 {
                            return Err(TlsError::UnexpectedMessage(format!(
                                "invalid KeyUpdate request value {req}"
                            )));
                        }
                        self.read_cipher.update_key()?;
                        self.key_updates_received += 1;
                        if req == 1 {
                            // Peer requested us to update our own write traffic key.
                            self.key_update(false)?;
                        }
                        continue;
                    }
                    return Err(TlsError::UnexpectedMessage(format!(
                        "unexpected post-handshake message type {hs_type}"
                    )));
                }
                CONTENT_TYPE_ALERT => {
                    if plain.len() < 2 {
                        return Err(TlsError::UnexpectedMessage(
                            "truncated TLS alert payload".to_string(),
                        ));
                    }
                    let level = plain[0];
                    let desc = plain[1];
                    if desc == ALERT_CLOSE_NOTIFY {
                        self.peer_closed = true;
                        return Ok(0);
                    }
                    return Err(TlsError::PeerAlert(level, desc));
                }
                other => {
                    return Err(TlsError::UnexpectedMessage(format!(
                        "unexpected inner TLS record content type 0x{other:02x}"
                    )));
                }
            }
        }
    }
}

/// Type alias for a TLS 1.3 stream running over [`crate::net_std::AsyncTcpStream`].
pub type TlsTcpStream = TlsStream<NetTcpTransport>;

// =============================================================================
// 7. Live Loopback TlsServer & TlsClient
// =============================================================================

/// Live loopback TLS 1.3 server bound to an [`AsyncTcpListener`].
pub struct TlsServer {
    listener: AsyncTcpListener,
    identity: TlsServerIdentity,
}

impl TlsServer {
    /// Binds a TLS 1.3 listener on `127.0.0.1:port` (`0` = ephemeral port).
    pub fn bind_loopback(port: u16, identity: TlsServerIdentity) -> io::Result<Self> {
        let listener = AsyncTcpListener::bind_loopback(port)?;
        Ok(Self { listener, identity })
    }

    pub fn port(&self) -> u16 {
        self.listener.port()
    }

    pub fn local_addr(&self) -> SocketAddrV4 {
        self.listener.local_addr()
    }

    pub fn identity(&self) -> &TlsServerIdentity {
        &self.identity
    }

    /// Accepts one TCP connection via [`CompletionRing`] and executes the TLS 1.3 server handshake.
    pub fn accept_tls(&self, ring: &mut CompletionRing) -> Result<TlsTcpStream, TlsError> {
        let tcp = self.listener.accept_on(ring)?;
        let transport = NetTcpTransport::new(tcp)?;
        TlsStream::server_handshake(transport, &self.identity)
    }
}

/// Live loopback TLS 1.3 client helper.
pub struct TlsClient;

impl TlsClient {
    /// Connects to `127.0.0.1:port` over [`AsyncTcpStream`] and completes the TLS 1.3 handshake.
    pub fn connect_loopback(port: u16, config: &TlsClientConfig) -> Result<TlsTcpStream, TlsError> {
        let transport = NetTcpTransport::connect_loopback(port)?;
        TlsStream::client_handshake(transport, config)
    }
}

// =============================================================================
// 8. Live Loopback HttpsServer & HttpsClient over `crate::net_std`
// =============================================================================

/// Live loopback HTTPS/1.1 server running [`HttpRouter`] over zero-`unsafe` TLS 1.3 sockets.
pub struct HttpsServer {
    listener: AsyncTcpListener,
    identity: Arc<TlsServerIdentity>,
    router: Arc<HttpRouter>,
    limits: HttpLimits,
    validate_json_bodies: bool,
}

impl HttpsServer {
    /// Binds an HTTPS server on `127.0.0.1:port` (`0` = ephemeral port).
    pub fn bind_loopback(
        port: u16,
        identity: TlsServerIdentity,
        router: HttpRouter,
    ) -> io::Result<Self> {
        let listener = AsyncTcpListener::bind_loopback(port)?;
        Ok(Self {
            listener,
            identity: Arc::new(identity),
            router: Arc::new(router),
            limits: HttpLimits::default(),
            validate_json_bodies: true,
        })
    }

    pub fn port(&self) -> u16 {
        self.listener.port()
    }

    pub fn local_addr(&self) -> SocketAddrV4 {
        self.listener.local_addr()
    }

    /// Spawns the TLS accept loop and returns a handle for telemetry and clean shutdown.
    pub fn start(self) -> io::Result<HttpsServerHandle> {
        let port = self.listener.port();
        let (shutdown_rfd, shutdown_wfd) = pipe_nonblock()?;
        let shutdown_rfd = Arc::new(shutdown_rfd);
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let requests_served = Arc::new(AtomicU64::new(0));
        let tls_handshakes_ok = Arc::new(AtomicU64::new(0));
        let tls_handshakes_failed = Arc::new(AtomicU64::new(0));

        let listener = self.listener;
        let identity = self.identity;
        let router = self.router;
        let limits = self.limits;
        let validate_json = self.validate_json_bodies;

        let shutdown_c = Arc::clone(&shutdown_flag);
        let rfd_c = Arc::clone(&shutdown_rfd);
        let reqs_c = Arc::clone(&requests_served);
        let ok_c = Arc::clone(&tls_handshakes_ok);
        let fail_c = Arc::clone(&tls_handshakes_failed);

        let accept_thread = thread::Builder::new()
            .name(format!("noesis-https-accept-{port}"))
            .spawn(move || {
                let Ok(mut ring) = CompletionRing::new(32) else {
                    return;
                };
                let mut workers: Vec<JoinHandle<()>> = Vec::new();

                while !shutdown_c.load(Ordering::Acquire) {
                    let stream = match listener.accept_on(&mut ring) {
                        Ok(s) => s,
                        Err(_) => {
                            if shutdown_c.load(Ordering::Acquire) {
                                break;
                            }
                            continue;
                        }
                    };
                    if shutdown_c.load(Ordering::Acquire) {
                        drop(stream);
                        break;
                    }

                    workers.retain(|h| !h.is_finished());

                    let id_w = Arc::clone(&identity);
                    let router_w = Arc::clone(&router);
                    let shutdown_w = Arc::clone(&shutdown_c);
                    let wake_rfd = Arc::clone(&rfd_c);
                    let reqs_w = Arc::clone(&reqs_c);
                    let ok_w = Arc::clone(&ok_c);
                    let fail_w = Arc::clone(&fail_c);

                    if let Ok(handle) = thread::Builder::new()
                        .name(format!("noesis-https-conn-{port}"))
                        .spawn(move || {
                            serve_https_connection(
                                stream,
                                &id_w,
                                &router_w,
                                limits,
                                validate_json,
                                &shutdown_w,
                                &wake_rfd,
                                &reqs_w,
                                &ok_w,
                                &fail_w,
                            );
                        })
                    {
                        workers.push(handle);
                    }
                }

                for h in workers {
                    let _ = h.join();
                }
            })?;

        Ok(HttpsServerHandle {
            port,
            shutdown_flag,
            shutdown_wfd: Mutex::new(Some(shutdown_wfd)),
            requests_served,
            tls_handshakes_ok,
            tls_handshakes_failed,
            accept_thread: Some(accept_thread),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_https_connection(
    stream: AsyncTcpStream,
    identity: &TlsServerIdentity,
    router: &HttpRouter,
    limits: HttpLimits,
    validate_json_bodies: bool,
    shutdown_flag: &AtomicBool,
    wake_rfd: &OwnedFd,
    requests_served: &AtomicU64,
    tls_handshakes_ok: &AtomicU64,
    tls_handshakes_failed: &AtomicU64,
) {
    let Ok(transport) = NetTcpTransport::new(stream) else {
        tls_handshakes_failed.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let mut tls = match TlsStream::server_handshake(transport, identity) {
        Ok(s) => {
            tls_handshakes_ok.fetch_add(1, Ordering::Relaxed);
            s
        }
        Err(_) => {
            tls_handshakes_failed.fetch_add(1, Ordering::Relaxed);
            return;
        }
    };

    let mut accum: Vec<u8> = Vec::with_capacity(16 * 1024);
    let mut rx_chunk = [0u8; 16 * 1024];
    let mut tx_buf = OwnedBuf::new(16 * 1024);

    loop {
        if shutdown_flag.load(Ordering::Acquire) {
            let _ = tls.send_close_notify();
            break;
        }

        // Try parsing a complete HTTP request from accumulated decrypted bytes.
        if !accum.is_empty() {
            match parse_request(&accum, limits) {
                Ok(parsed) => {
                    let keep_alive = parsed.request.keep_alive();
                    let is_head = parsed.request.method() == HttpMethod::Head;
                    let json_err = if validate_json_bodies
                        && parsed.request.header("content-type").is_some_and(|ct| {
                            ct.to_ascii_lowercase().starts_with("application/json")
                        })
                        && !parsed.request.body().is_empty()
                    {
                        validate_json_bytes(parsed.request.body()).err()
                    } else {
                        None
                    };

                    let response = if let Some(err) = json_err {
                        HttpResponse::bad_request(&err.to_string())
                    } else {
                        router.dispatch(&parsed.request)
                    };

                    let consumed = parsed.consumed;
                    accum.drain(..consumed);

                    if write_response_into_buf(&response, keep_alive, is_head, &mut tx_buf).is_err()
                    {
                        break;
                    }
                    if tls.write_app_data(tx_buf.as_slice()).is_err() {
                        break;
                    }
                    requests_served.fetch_add(1, Ordering::Relaxed);
                    if !keep_alive {
                        let _ = tls.send_close_notify();
                        break;
                    }
                    continue;
                }
                Err(HttpParseError::Incomplete) => {}
                Err(err) => {
                    let status = match err {
                        HttpParseError::PayloadTooLarge { .. } => HttpStatus::PAYLOAD_TOO_LARGE,
                        HttpParseError::HeaderFieldsTooLarge { .. } => {
                            HttpStatus::HEADER_FIELDS_TOO_LARGE
                        }
                        _ => HttpStatus::BAD_REQUEST,
                    };
                    let resp = HttpResponse::error(status, &err.to_string());
                    if write_response_into_buf(&resp, false, false, &mut tx_buf).is_ok() {
                        let _ = tls.write_app_data(tx_buf.as_slice());
                    }
                    let _ = tls.send_close_notify();
                    break;
                }
            }
        }

        // Wait for socket readability or shutdown wake pipe before blocking in TLS read.
        if !tls.has_buffered_app_data() && !tls.transport().has_buffered_rx() {
            match poll_two_fds_readable(tls.transport().as_raw_fd(), wake_rfd.as_raw_fd(), 250) {
                Ok((_, true)) => {
                    let _ = tls.send_close_notify();
                    break;
                }
                Ok((false, false)) => continue,
                Ok((true, false)) => {}
                Err(_) => break,
            }
        }

        match tls.read_app_data(&mut rx_chunk) {
            Ok(0) => break,
            Ok(n) => {
                accum.extend_from_slice(&rx_chunk[..n]);
                if accum.len() > limits.max_header_bytes + limits.max_body_bytes + 4096 {
                    let resp = HttpResponse::error(
                        HttpStatus::PAYLOAD_TOO_LARGE,
                        "request exceeds HTTPS buffer limit",
                    );
                    if write_response_into_buf(&resp, false, false, &mut tx_buf).is_ok() {
                        let _ = tls.write_app_data(tx_buf.as_slice());
                    }
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

/// Handle to a running [`HttpsServer`], providing telemetry and graceful shutdown.
pub struct HttpsServerHandle {
    port: u16,
    shutdown_flag: Arc<AtomicBool>,
    shutdown_wfd: Mutex<Option<OwnedFd>>,
    requests_served: Arc<AtomicU64>,
    tls_handshakes_ok: Arc<AtomicU64>,
    tls_handshakes_failed: Arc<AtomicU64>,
    accept_thread: Option<JoinHandle<()>>,
}

impl HttpsServerHandle {
    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn requests_served(&self) -> u64 {
        self.requests_served.load(Ordering::Relaxed)
    }

    pub fn tls_handshakes_ok(&self) -> u64 {
        self.tls_handshakes_ok.load(Ordering::Relaxed)
    }

    pub fn tls_handshakes_failed(&self) -> u64 {
        self.tls_handshakes_failed.load(Ordering::Relaxed)
    }

    /// Gracefully stops the HTTPS server and joins all worker threads.
    pub fn shutdown(&mut self) {
        if !self.shutdown_flag.swap(true, Ordering::AcqRel) {
            if let Ok(mut guard) = self.shutdown_wfd.lock() {
                if let Some(wfd) = guard.take() {
                    let _ = write_fd(wfd.as_raw_fd(), b"x");
                    drop(wfd);
                }
            }
            let _ = AsyncTcpStream::connect_loopback(self.port);
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for HttpsServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Live loopback HTTPS/1.1 client running over zero-`unsafe` TLS 1.3.
pub struct HttpsClient {
    port: u16,
    tls: TlsTcpStream,
    rx_accum: Vec<u8>,
    limits: HttpLimits,
}

impl HttpsClient {
    /// Connects to `127.0.0.1:port` and completes the TLS 1.3 handshake.
    pub fn connect_loopback(port: u16, config: &TlsClientConfig) -> Result<Self, TlsError> {
        let tls = TlsClient::connect_loopback(port, config)?;
        Ok(Self {
            port,
            tls,
            rx_accum: Vec::with_capacity(16 * 1024),
            limits: HttpLimits::default(),
        })
    }

    /// Provides read access to the underlying [`TlsTcpStream`] telemetry.
    pub const fn tls(&self) -> &TlsTcpStream {
        &self.tls
    }

    /// Triggers an in-band TLS 1.3 `KeyUpdate` over the active HTTPS connection.
    pub fn key_update(&mut self, request_peer_update: bool) -> Result<(), TlsError> {
        self.tls.key_update(request_peer_update)
    }

    /// Executes an HTTPS `GET` request.
    pub fn get(&mut self, path: &str) -> Result<ClientResponse, TlsError> {
        self.request(HttpMethod::Get, path, &[], b"")
    }

    /// Executes an HTTPS `POST` request with `Content-Type: application/json`.
    pub fn post_json(&mut self, path: &str, json_body: &str) -> Result<ClientResponse, TlsError> {
        self.request(
            HttpMethod::Post,
            path,
            &[("Content-Type", "application/json")],
            json_body.as_bytes(),
        )
    }

    /// Executes an arbitrary HTTP/1.1 request over the encrypted TLS 1.3 session.
    pub fn request(
        &mut self,
        method: HttpMethod,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<ClientResponse, TlsError> {
        let mut req = Vec::with_capacity(128 + path.len() + body.len());
        req.extend_from_slice(method.as_str().as_bytes());
        req.push(b' ');
        req.extend_from_slice(path.as_bytes());
        req.extend_from_slice(b" HTTP/1.1\r\n");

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
        if !has_host {
            req.extend_from_slice(format!("Host: 127.0.0.1:{}\r\n", self.port).as_bytes());
        }
        if !has_conn {
            req.extend_from_slice(b"Connection: keep-alive\r\n");
        }
        if !has_cl && (!body.is_empty() || matches!(method, HttpMethod::Post | HttpMethod::Put)) {
            req.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
        }
        for (k, v) in headers {
            req.extend_from_slice(k.as_bytes());
            req.extend_from_slice(b": ");
            req.extend_from_slice(v.as_bytes());
            req.extend_from_slice(b"\r\n");
        }
        req.extend_from_slice(b"\r\n");
        req.extend_from_slice(body);

        self.tls.write_app_data(&req)?;

        let is_head = method == HttpMethod::Head;
        let mut chunk = [0u8; 16 * 1024];
        loop {
            if !self.rx_accum.is_empty() {
                match parse_response(&self.rx_accum, is_head, self.limits) {
                    Ok(parsed) => {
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
                            keep_alive: parsed.response.keep_alive(),
                        };
                        let consumed = parsed.consumed;
                        self.rx_accum.drain(..consumed);
                        return Ok(resp);
                    }
                    Err(HttpParseError::Incomplete) => {}
                    Err(err) => return Err(TlsError::Http(err.to_string())),
                }
            }

            let n = self.tls.read_app_data(&mut chunk)?;
            if n == 0 {
                return Err(TlsError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "HTTPS server closed connection before response completed",
                )));
            }
            self.rx_accum.extend_from_slice(&chunk[..n]);
        }
    }
}
