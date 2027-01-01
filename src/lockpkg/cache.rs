//! Local & Remote-Protocol Content-Addressed Artifact Cache (`ContentCache`).
//!
//! Stores verified `.noeb` v2 binary capsules, emitted LLVM 18 `.ll` IR, and compiled
//! native/cross-target artifacts (`.o`, `.so`, `.a`, `.s`, `.ll`, executables) keyed by
//! the canonical NIR/build tuple (plus executable provenance when linking a bin):
//! - **100% deterministic incremental rebuilds**: Comment, indentation, and formatting
//!   edits keep the identical canonical NIR structural hash and produce an instant
//!   verified cache hit (`hit == true`). LLVM executables first validate the resolved
//!   driver/linker recipe and any linked runtime; other artifact kinds keep v1 offline hits.
//! - **Cryptographic integrity on every read**: Every cached `meta.txt`, `module.noeb`,
//!   `module.ll`, and `artifact.<ext>` is verified against BLAKE3-256 digests and lossless
//!   `.noeb` v2 decoding. Any 1-byte corruption is immediately detected, reported via
//!   [`CacheError::CorruptedEntry`], evicted, and cleanly rebuilt in `compile_*_cached`.
//! - **Remote CAS protocol (`NCA1`)**: Includes a self-verifying binary envelope codec
//!   ([`RemoteCacheEnvelope`]), a pluggable [`RemoteCacheClient`] trait, a shareable
//!   [`InMemoryRemoteCache`], and a zero-dependency HTTP/1.1 CAS client
//!   ([`HttpRemoteCacheClient`]).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::is_sys_dialect;
use crate::lockpkg::manifest::normalize_blake3_hex;
use crate::nir::{
    blake3_256, compile_nir_llvm, decode_noeb_v2, digest_to_hex, encode_noeb_v2, lower_n2_module,
    lower_source_to_nir, Blake3Hasher, CrateType, LlvmBuildOptions, NirModule, TargetTriple,
};
use crate::sys::{parse_sys_noe, verify_sys_module};

/// 4-byte magic header for remote content-addressed cache envelopes (`NCA1`).
pub const REMOTE_ENVELOPE_MAGIC: &[u8; 4] = b"NCA1";

static TEMP_BUILD_SEQ: AtomicU64 = AtomicU64::new(0);

/// Error returned by [`ContentCache`] and remote CAS operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    /// Cached entry on disk or from remote failed cryptographic integrity verification.
    CorruptedEntry { cache_key: String, detail: String },
    /// Expected and actual BLAKE3-256 digests diverged.
    IntegrityMismatch {
        expected: String,
        actual: String,
        detail: String,
    },
    /// Invalid cache key or semantic hash string.
    InvalidKey(String),
    /// Parsing, verification, NIR lowering, or Direct LLVM compilation failed.
    CompilationFailed(String),
    /// Remote CAS transport or protocol error.
    RemoteError(String),
    /// Local filesystem I/O error.
    Io(String),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CorruptedEntry { cache_key, detail } => {
                write!(f, "corrupted cache entry `{cache_key}`: {detail}")
            }
            Self::IntegrityMismatch {
                expected,
                actual,
                detail,
            } => write!(
                f,
                "cache BLAKE3 integrity mismatch ({detail}): expected {expected}, got {actual}"
            ),
            Self::InvalidKey(msg) => write!(f, "invalid cache key: {msg}"),
            Self::CompilationFailed(msg) => write!(f, "cached build failed: {msg}"),
            Self::RemoteError(msg) => write!(f, "remote cache error: {msg}"),
            Self::Io(msg) => write!(f, "cache I/O error: {msg}"),
        }
    }
}

impl std::error::Error for CacheError {}

/// Canonical build tuple determining the content-addressed artifact cache key:
/// `BLAKE3(semantic_hash || target || crate_type || opt_level || opt_flags || symbol_prefix)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArtifactKey {
    pub semantic_hash: String,
    pub target_triple: TargetTriple,
    pub crate_type: CrateType,
    pub opt_level: u8,
    pub run_nir_opt: bool,
    pub fast_math: bool,
    pub march_native: bool,
    pub freestanding: bool,
    pub prefer_vector_width: Option<u16>,
    pub symbol_prefix: String,
}

impl ArtifactKey {
    /// Constructs an [`ArtifactKey`] from a module's canonical 64-hex NIR structural hash
    /// and [`LlvmBuildOptions`]. For a linked executable this is only the historical
    /// tuple; [`ContentCache::compile_nir_cached`] returns the prepared recipe's
    /// actual opaque key in [`CachedArtifact::cache_key`]. Raw tuple lookups do not
    /// establish executable provenance.
    pub fn from_build_options(
        semantic_hash: impl Into<String>,
        options: &LlvmBuildOptions,
    ) -> Self {
        let raw = semantic_hash.into();
        let norm = normalize_blake3_hex(&raw).unwrap_or(raw);
        Self {
            semantic_hash: norm,
            target_triple: options.target.triple,
            crate_type: options.crate_type,
            opt_level: options.target.opt_level.min(3),
            run_nir_opt: options.run_nir_opt,
            fast_math: options.opt_config.fast_math,
            march_native: options.target.march_native,
            freestanding: options.target.freestanding,
            prefer_vector_width: options.target.prefer_vector_width,
            symbol_prefix: options.symbol_prefix.clone(),
        }
    }

    /// Computes the deterministic 64-character lowercase hex BLAKE3-256 cache key.
    pub fn cache_key_hex(&self) -> String {
        let mut h = Blake3Hasher::new();
        h.update(b"noesis-artifact-cache-v1\0");
        h.update(self.semantic_hash.as_bytes());
        h.update(b"\0");
        h.update(self.target_triple.triple_str().as_bytes());
        h.update(b"\0");
        h.update(self.crate_type.name().as_bytes());
        h.update(b"\0");
        let flags: u8 = u8::from(self.run_nir_opt)
            | (u8::from(self.fast_math) << 1)
            | (u8::from(self.march_native) << 2)
            | (u8::from(self.freestanding) << 3);
        h.update(&[self.opt_level, flags]);
        let vw = self.prefer_vector_width.unwrap_or(0).to_le_bytes();
        h.update(&vw);
        h.update(b"\0");
        h.update(self.symbol_prefix.as_bytes());
        digest_to_hex(&h.finalize())
    }
}

/// Complete integrity-verified cached artifact bundle (`.noeb` v2 + `.ll` + compiled binary).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedArtifact {
    pub cache_key: String,
    pub semantic_hash: String,
    pub target: String,
    pub crate_type: CrateType,
    pub opt_level: u8,
    pub compiler: String,
    pub noeb_v2_bytes: Vec<u8>,
    pub noeb_blake3: String,
    pub llvm_ir: String,
    pub llvm_ir_blake3: String,
    pub artifact_bytes: Vec<u8>,
    pub artifact_blake3: String,
}

impl CachedArtifact {
    /// Builds a [`CachedArtifact`] and computes all inner BLAKE3-256 digests.
    pub fn new(
        key: &ArtifactKey,
        compiler: impl Into<String>,
        noeb_v2_bytes: Vec<u8>,
        llvm_ir: String,
        artifact_bytes: Vec<u8>,
    ) -> Self {
        let noeb_blake3 = digest_to_hex(&blake3_256(&noeb_v2_bytes));
        let llvm_ir_blake3 = digest_to_hex(&blake3_256(llvm_ir.as_bytes()));
        let artifact_blake3 = digest_to_hex(&blake3_256(&artifact_bytes));
        Self {
            cache_key: key.cache_key_hex(),
            semantic_hash: key.semantic_hash.clone(),
            target: key.target_triple.triple_str().to_string(),
            crate_type: key.crate_type,
            opt_level: key.opt_level,
            compiler: compiler.into(),
            noeb_v2_bytes,
            noeb_blake3,
            llvm_ir,
            llvm_ir_blake3,
            artifact_bytes,
            artifact_blake3,
        }
    }

    /// Cryptographically verifies every payload byte and the embedded `.noeb` v2 capsule.
    pub fn verify_integrity(&self) -> Result<(), CacheError> {
        let actual_noeb = digest_to_hex(&blake3_256(&self.noeb_v2_bytes));
        if actual_noeb != self.noeb_blake3 {
            return Err(CacheError::CorruptedEntry {
                cache_key: self.cache_key.clone(),
                detail: format!(
                    "module.noeb BLAKE3 mismatch: expected {}, got {actual_noeb}",
                    self.noeb_blake3
                ),
            });
        }

        let decoded =
            decode_noeb_v2(&self.noeb_v2_bytes).map_err(|e| CacheError::CorruptedEntry {
                cache_key: self.cache_key.clone(),
                detail: format!("module.noeb decode/integrity failed: {e}"),
            })?;
        let decoded_hash = decoded.structural_hash_hex();
        if decoded_hash != self.semantic_hash {
            return Err(CacheError::CorruptedEntry {
                cache_key: self.cache_key.clone(),
                detail: format!(
                    "module.noeb semantic hash mismatch: expected {}, got {decoded_hash}",
                    self.semantic_hash
                ),
            });
        }

        let actual_ll = digest_to_hex(&blake3_256(self.llvm_ir.as_bytes()));
        if actual_ll != self.llvm_ir_blake3 {
            return Err(CacheError::CorruptedEntry {
                cache_key: self.cache_key.clone(),
                detail: format!(
                    "module.ll BLAKE3 mismatch: expected {}, got {actual_ll}",
                    self.llvm_ir_blake3
                ),
            });
        }

        let actual_art = digest_to_hex(&blake3_256(&self.artifact_bytes));
        if actual_art != self.artifact_blake3 {
            return Err(CacheError::CorruptedEntry {
                cache_key: self.cache_key.clone(),
                detail: format!(
                    "compiled artifact BLAKE3 mismatch: expected {}, got {actual_art}",
                    self.artifact_blake3
                ),
            });
        }

        Ok(())
    }

    fn artifact_filename(&self) -> String {
        artifact_filename_for(self.crate_type)
    }
}

fn artifact_filename_for(crate_type: CrateType) -> String {
    let ext = crate_type.default_extension();
    if ext.is_empty() {
        "artifact.bin".to_string()
    } else {
        format!("artifact.{ext}")
    }
}

/// Self-verifying binary wire envelope (`NCA1`) for pushing and fetching cached artifacts
/// over remote content-addressed storage protocols.
pub struct RemoteCacheEnvelope;

impl RemoteCacheEnvelope {
    /// Returns the canonical content-addressed HTTP/CAS path for `cache_key`:
    /// `/v1/cas/artifacts/<key[0..2]>/<key>.nca`.
    pub fn remote_cas_path(cache_key: &str) -> Result<String, CacheError> {
        let norm = normalize_blake3_hex(cache_key)
            .ok_or_else(|| CacheError::InvalidKey(cache_key.to_string()))?;
        Ok(format!("/v1/cas/artifacts/{}/{norm}.nca", &norm[..2]))
    }

    /// Encodes a [`CachedArtifact`] into an integrity-sealed `NCA1` binary envelope.
    pub fn encode(artifact: &CachedArtifact) -> Vec<u8> {
        let mut payload = Vec::with_capacity(
            256 + artifact.noeb_v2_bytes.len()
                + artifact.llvm_ir.len()
                + artifact.artifact_bytes.len(),
        );
        push_bytes(&mut payload, artifact.cache_key.as_bytes());
        push_bytes(&mut payload, artifact.semantic_hash.as_bytes());
        push_bytes(&mut payload, artifact.target.as_bytes());
        push_bytes(&mut payload, artifact.crate_type.name().as_bytes());
        payload.push(artifact.opt_level);
        push_bytes(&mut payload, artifact.compiler.as_bytes());
        push_bytes(&mut payload, &artifact.noeb_v2_bytes);
        push_bytes(&mut payload, artifact.llvm_ir.as_bytes());
        push_bytes(&mut payload, &artifact.artifact_bytes);

        let digest = blake3_256(&payload);
        let mut out = Vec::with_capacity(4 + 32 + payload.len());
        out.extend_from_slice(REMOTE_ENVELOPE_MAGIC);
        out.extend_from_slice(&digest);
        out.extend_from_slice(&payload);
        out
    }

    /// Decodes and cryptographically verifies an `NCA1` remote cache envelope.
    pub fn decode(bytes: &[u8]) -> Result<CachedArtifact, CacheError> {
        const HEADER: usize = 4 + 32;
        if bytes.len() < HEADER {
            return Err(CacheError::CorruptedEntry {
                cache_key: "<remote>".to_string(),
                detail: format!("truncated remote envelope: {} bytes", bytes.len()),
            });
        }
        if &bytes[..4] != REMOTE_ENVELOPE_MAGIC {
            return Err(CacheError::CorruptedEntry {
                cache_key: "<remote>".to_string(),
                detail: "invalid remote envelope magic (expected NCA1)".to_string(),
            });
        }
        let mut expected = [0u8; 32];
        expected.copy_from_slice(&bytes[4..HEADER]);
        let payload = &bytes[HEADER..];
        let actual = blake3_256(payload);
        if actual != expected {
            return Err(CacheError::CorruptedEntry {
                cache_key: "<remote>".to_string(),
                detail: format!(
                    "remote envelope BLAKE3 mismatch: expected {}, got {}",
                    digest_to_hex(&expected),
                    digest_to_hex(&actual)
                ),
            });
        }

        let mut cursor = 0usize;
        let cache_key = read_string(payload, &mut cursor, "cache_key")?;
        let semantic_hash = read_string(payload, &mut cursor, "semantic_hash")?;
        let target = read_string(payload, &mut cursor, "target")?;
        let crate_type_str = read_string(payload, &mut cursor, "crate_type")?;
        let crate_type =
            CrateType::parse(&crate_type_str).ok_or_else(|| CacheError::CorruptedEntry {
                cache_key: cache_key.clone(),
                detail: format!("unknown crate_type `{crate_type_str}` in envelope"),
            })?;
        if cursor >= payload.len() {
            return Err(CacheError::CorruptedEntry {
                cache_key: cache_key.clone(),
                detail: "truncated opt_level in envelope".to_string(),
            });
        }
        let opt_level = payload[cursor];
        cursor += 1;
        let compiler = read_string(payload, &mut cursor, "compiler")?;
        let noeb_v2_bytes = read_bytes(payload, &mut cursor, "noeb_v2_bytes")?;
        let llvm_ir = read_string(payload, &mut cursor, "llvm_ir")?;
        let artifact_bytes = read_bytes(payload, &mut cursor, "artifact_bytes")?;

        if cursor != payload.len() {
            return Err(CacheError::CorruptedEntry {
                cache_key: cache_key.clone(),
                detail: "unexpected trailing bytes in remote envelope".to_string(),
            });
        }

        let noeb_blake3 = digest_to_hex(&blake3_256(&noeb_v2_bytes));
        let llvm_ir_blake3 = digest_to_hex(&blake3_256(llvm_ir.as_bytes()));
        let artifact_blake3 = digest_to_hex(&blake3_256(&artifact_bytes));

        let artifact = CachedArtifact {
            cache_key,
            semantic_hash,
            target,
            crate_type,
            opt_level,
            compiler,
            noeb_v2_bytes,
            noeb_blake3,
            llvm_ir,
            llvm_ir_blake3,
            artifact_bytes,
            artifact_blake3,
        };
        artifact.verify_integrity()?;
        Ok(artifact)
    }
}

fn push_bytes(buf: &mut Vec<u8>, data: &[u8]) {
    let len = data.len() as u32;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(data);
}

fn read_bytes(payload: &[u8], cursor: &mut usize, label: &str) -> Result<Vec<u8>, CacheError> {
    if *cursor + 4 > payload.len() {
        return Err(CacheError::CorruptedEntry {
            cache_key: "<remote>".to_string(),
            detail: format!("truncated length prefix for `{label}`"),
        });
    }
    let len = u32::from_le_bytes([
        payload[*cursor],
        payload[*cursor + 1],
        payload[*cursor + 2],
        payload[*cursor + 3],
    ]) as usize;
    *cursor += 4;
    if *cursor + len > payload.len() {
        return Err(CacheError::CorruptedEntry {
            cache_key: "<remote>".to_string(),
            detail: format!("truncated body for `{label}` (need {len} bytes)"),
        });
    }
    let slice = payload[*cursor..*cursor + len].to_vec();
    *cursor += len;
    Ok(slice)
}

fn read_string(payload: &[u8], cursor: &mut usize, label: &str) -> Result<String, CacheError> {
    let raw = read_bytes(payload, cursor, label)?;
    String::from_utf8(raw).map_err(|_| CacheError::CorruptedEntry {
        cache_key: "<remote>".to_string(),
        detail: format!("invalid UTF-8 in remote envelope field `{label}`"),
    })
}

/// Pluggable remote content-addressed cache client interface.
pub trait RemoteCacheClient: Send + Sync {
    /// Fetches a raw `NCA1` envelope by 64-hex `cache_key`, returning `Ok(None)` on 404 miss.
    fn fetch(&self, cache_key: &str) -> Result<Option<Vec<u8>>, CacheError>;
    /// Uploads a raw `NCA1` envelope under 64-hex `cache_key`.
    fn push(&self, cache_key: &str, envelope: &[u8]) -> Result<(), CacheError>;
}

/// Shareable in-memory remote CAS server for deterministic testing & multi-node CI simulation.
#[derive(Debug, Clone, Default)]
pub struct InMemoryRemoteCache {
    entries: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
}

impl InMemoryRemoteCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored artifact envelopes in this remote cache.
    pub fn len(&self) -> usize {
        self.entries.lock().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Directly injects raw bytes under `cache_key` (useful for corruption-handling tests).
    pub fn put_raw(&self, cache_key: impl Into<String>, bytes: Vec<u8>) {
        if let Ok(mut guard) = self.entries.lock() {
            guard.insert(cache_key.into(), bytes);
        }
    }

    /// Retrieves raw envelope bytes stored under `cache_key`.
    pub fn get_raw(&self, cache_key: &str) -> Option<Vec<u8>> {
        self.entries
            .lock()
            .ok()
            .and_then(|guard| guard.get(cache_key).cloned())
    }
}

impl RemoteCacheClient for InMemoryRemoteCache {
    fn fetch(&self, cache_key: &str) -> Result<Option<Vec<u8>>, CacheError> {
        let guard = self
            .entries
            .lock()
            .map_err(|_| CacheError::RemoteError("remote cache lock poisoned".to_string()))?;
        Ok(guard.get(cache_key).cloned())
    }

    fn push(&self, cache_key: &str, envelope: &[u8]) -> Result<(), CacheError> {
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| CacheError::RemoteError("remote cache lock poisoned".to_string()))?;
        guard.insert(cache_key.to_string(), envelope.to_vec());
        Ok(())
    }
}

/// Minimal zero-dependency HTTP/1.1 remote CAS client (`GET` / `PUT` of `NCA1` envelopes).
#[derive(Debug, Clone)]
pub struct HttpRemoteCacheClient {
    host_port: String,
    timeout: Duration,
}

impl HttpRemoteCacheClient {
    /// Creates an HTTP/1.1 CAS client targeting `host:port` (e.g. `"127.0.0.1:8080"`).
    pub fn new(host_port: impl Into<String>) -> Self {
        Self {
            host_port: host_port.into(),
            timeout: Duration::from_secs(5),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn connect(&self) -> Result<TcpStream, CacheError> {
        let stream = TcpStream::connect(&self.host_port).map_err(|e| {
            CacheError::RemoteError(format!("failed to connect to `{}`: {e}", self.host_port))
        })?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));
        Ok(stream)
    }
}

impl RemoteCacheClient for HttpRemoteCacheClient {
    fn fetch(&self, cache_key: &str) -> Result<Option<Vec<u8>>, CacheError> {
        let path = RemoteCacheEnvelope::remote_cas_path(cache_key)?;
        let mut stream = self.connect()?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            self.host_port
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| CacheError::RemoteError(format!("HTTP GET write failed: {e}")))?;

        let mut resp = Vec::new();
        stream
            .read_to_end(&mut resp)
            .map_err(|e| CacheError::RemoteError(format!("HTTP GET read failed: {e}")))?;
        let (status, body) = parse_http_response(&resp)?;
        match status {
            200 => Ok(Some(body)),
            404 => Ok(None),
            code => Err(CacheError::RemoteError(format!(
                "HTTP GET {path} returned unexpected status {code}"
            ))),
        }
    }

    fn push(&self, cache_key: &str, envelope: &[u8]) -> Result<(), CacheError> {
        let path = RemoteCacheEnvelope::remote_cas_path(cache_key)?;
        let mut stream = self.connect()?;
        let header = format!(
            "PUT {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host_port,
            envelope.len()
        );
        stream
            .write_all(header.as_bytes())
            .and_then(|()| stream.write_all(envelope))
            .map_err(|e| CacheError::RemoteError(format!("HTTP PUT write failed: {e}")))?;

        let mut resp = Vec::new();
        stream
            .read_to_end(&mut resp)
            .map_err(|e| CacheError::RemoteError(format!("HTTP PUT read failed: {e}")))?;
        let (status, _) = parse_http_response(&resp)?;
        if (200..300).contains(&status) {
            Ok(())
        } else {
            Err(CacheError::RemoteError(format!(
                "HTTP PUT {path} returned unexpected status {status}"
            )))
        }
    }
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, Vec<u8>), CacheError> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            CacheError::RemoteError("malformed HTTP response: missing header terminator".into())
        })?;
    let head = std::str::from_utf8(&raw[..sep])
        .map_err(|_| CacheError::RemoteError("invalid UTF-8 in HTTP response headers".into()))?;
    let status_line = head.lines().next().unwrap_or("");
    let code_str = status_line.split_whitespace().nth(1).ok_or_else(|| {
        CacheError::RemoteError(format!("malformed HTTP status line `{status_line}`"))
    })?;
    let status: u16 = code_str
        .parse()
        .map_err(|_| CacheError::RemoteError(format!("invalid HTTP status code `{code_str}`")))?;
    Ok((status, raw[sep + 4..].to_vec()))
}

/// Telemetry counters tracking cache hit/miss/corruption behavior.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub remote_hits: u64,
    pub stores: u64,
    pub corruptions_detected: u64,
    pub evictions: u64,
}

impl CacheStats {
    /// Returns hit ratio in `[0.0, 1.0]`, or `0.0` when no lookups have occurred.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

/// Outcome of a cached compilation via [`ContentCache::compile_source_cached`] or
/// [`ContentCache::compile_nir_cached`].
#[derive(Debug, Clone)]
pub struct BuildCacheResult {
    pub artifact: CachedArtifact,
    pub hit: bool,
    pub from_remote: bool,
    pub rebuilt_after_corruption: bool,
    pub output_path: Option<PathBuf>,
}

/// Resolves the default on-disk cache root directory for Noesis CLI & compiler artifacts:
/// 1. `NOESIS_CACHE_DIR` (if set and non-empty)
/// 2. `$XDG_CACHE_HOME/noesis` (if set and non-empty)
/// 3. `$HOME/.cache/noesis` (if set and non-empty)
/// 4. `%LOCALAPPDATA%\noesis` (if `LOCALAPPDATA` is set and non-empty)
/// 5. `<temp_dir>/noesis-cache` fallback
pub fn default_cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("NOESIS_CACHE_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("noesis");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join(".cache").join("noesis");
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("noesis");
        }
    }
    std::env::temp_dir().join("noesis-cache")
}

/// Returns `true` when persistent disk caching is explicitly disabled via `NOESIS_NO_CACHE`.
pub fn cache_disabled_by_env() -> bool {
    match std::env::var("NOESIS_NO_CACHE") {
        Ok(val) => matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Content-addressed local disk artifact cache with optional remote CAS tier.
pub struct ContentCache {
    root_dir: PathBuf,
    remote: Option<Box<dyn RemoteCacheClient>>,
    stats: CacheStats,
}

impl ContentCache {
    /// Initializes a local content-addressed cache rooted at `root_dir`.
    pub fn new(root_dir: impl Into<PathBuf>) -> Result<Self, CacheError> {
        let root_dir = root_dir.into();
        fs::create_dir_all(root_dir.join("v1")).map_err(|e| {
            CacheError::Io(format!(
                "failed to create cache directory `{}`: {e}",
                root_dir.display()
            ))
        })?;
        Ok(Self {
            root_dir,
            remote: None,
            stats: CacheStats::default(),
        })
    }

    /// Attaches a remote CAS backend (checked on local misses and populated on local builds).
    pub fn with_remote<R: RemoteCacheClient + 'static>(mut self, remote: R) -> Self {
        self.remote = Some(Box::new(remote));
        self
    }

    /// Root directory of this local cache.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Current cache telemetry counters.
    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    /// Returns the canonical on-disk directory `<root>/v1/<key[0..2]>/<key>` for `cache_key`.
    pub fn entry_dir(&self, cache_key: &str) -> Result<PathBuf, CacheError> {
        let norm = normalize_blake3_hex(cache_key)
            .ok_or_else(|| CacheError::InvalidKey(cache_key.to_string()))?;
        Ok(self.root_dir.join("v1").join(&norm[..2]).join(norm))
    }

    /// Looks up `key` in the local disk cache and verifies all BLAKE3-256 digests and
    /// `.noeb` v2 integrity on read.
    ///
    /// - Returns `Ok(Some(artifact))` on a valid hit (incrementing `stats.hits`).
    /// - Returns `Ok(None)` when absent (incrementing `stats.misses`).
    /// - Returns `Err(CacheError::CorruptedEntry)` if ANY file on disk was modified,
    ///   truncated, or missing (incrementing `stats.corruptions_detected`).
    pub fn get(&mut self, key: &ArtifactKey) -> Result<Option<CachedArtifact>, CacheError> {
        let key_hex = key.cache_key_hex();
        self.get_named(Some(key), key_hex)
    }

    /// Reads a raw entry by its exact returned 64-hex key, including a prepared
    /// executable. This verifies stored bytes, not the active compiler's provenance.
    /// Use compile_nir_cached to request an executable matching current build inputs.
    pub fn get_by_cache_key(
        &mut self,
        cache_key: &str,
    ) -> Result<Option<CachedArtifact>, CacheError> {
        let norm = normalize_blake3_hex(cache_key)
            .ok_or_else(|| CacheError::InvalidKey(cache_key.into()))?;
        self.get_named(None, norm)
    }

    fn get_named(
        &mut self,
        key: Option<&ArtifactKey>,
        key_hex: String,
    ) -> Result<Option<CachedArtifact>, CacheError> {
        let dir = self.entry_dir(&key_hex)?;
        if !dir.exists() {
            self.stats.misses += 1;
            return Ok(None);
        }

        match self.read_and_verify_entry(&dir, &key_hex) {
            Ok(artifact) => {
                if key.is_some_and(|key| {
                    artifact.semantic_hash != key.semantic_hash
                        || artifact.crate_type != key.crate_type
                        || artifact.opt_level != key.opt_level
                        || artifact.target != key.target_triple.triple_str()
                }) {
                    self.stats.corruptions_detected += 1;
                    return Err(CacheError::CorruptedEntry {
                        cache_key: key_hex,
                        detail: "cached metadata does not match requested ArtifactKey".to_string(),
                    });
                }
                self.stats.hits += 1;
                Ok(Some(artifact))
            }
            Err(err @ CacheError::CorruptedEntry { .. }) => {
                self.stats.corruptions_detected += 1;
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    /// Verifies and stores `artifact` atomically into the local content-addressed cache.
    pub fn put(&mut self, artifact: &CachedArtifact) -> Result<(), CacheError> {
        artifact.verify_integrity()?;
        let dir = self.entry_dir(&artifact.cache_key)?;
        fs::create_dir_all(&dir).map_err(|e| {
            CacheError::Io(format!(
                "failed to create cache entry dir `{}`: {e}",
                dir.display()
            ))
        })?;

        let noeb_path = dir.join("module.noeb");
        let ll_path = dir.join("module.ll");
        let art_path = dir.join(artifact.artifact_filename());
        let meta_path = dir.join("meta.txt");

        fs::write(&noeb_path, &artifact.noeb_v2_bytes).map_err(|e| {
            CacheError::Io(format!("failed to write `{}`: {e}", noeb_path.display()))
        })?;
        fs::write(&ll_path, artifact.llvm_ir.as_bytes())
            .map_err(|e| CacheError::Io(format!("failed to write `{}`: {e}", ll_path.display())))?;
        fs::write(&art_path, &artifact.artifact_bytes).map_err(|e| {
            CacheError::Io(format!("failed to write `{}`: {e}", art_path.display()))
        })?;
        fs::write(&meta_path, render_meta_file(artifact)).map_err(|e| {
            CacheError::Io(format!("failed to write `{}`: {e}", meta_path.display()))
        })?;

        self.stats.stores += 1;
        Ok(())
    }

    /// Removes a cached entry from local disk, returning `true` if an entry existed.
    pub fn evict(&mut self, key: &ArtifactKey) -> Result<bool, CacheError> {
        self.evict_by_cache_key(&key.cache_key_hex())
    }

    /// Evicts an exact opaque cache key. Tuple-based evict retains historical v1 semantics.
    pub fn evict_by_cache_key(&mut self, key_hex: &str) -> Result<bool, CacheError> {
        let dir = self.entry_dir(key_hex)?;
        if !dir.exists() {
            return Ok(false);
        }
        fs::remove_dir_all(&dir).map_err(|e| {
            CacheError::Io(format!(
                "failed to evict cache entry `{}`: {e}",
                dir.display()
            ))
        })?;
        self.stats.evictions += 1;
        Ok(true)
    }

    /// Parses & verifies `.noe` source (lowering `!N2` via `parse_sys_noe`, `verify_sys_module`,
    /// and `lower_n2_module`, or `!N1` via `lower_source_to_nir`), then builds or retrieves
    /// the cached artifact through [`Self::compile_nir_cached`].
    pub fn compile_source_cached(
        &mut self,
        source: &str,
        options: &LlvmBuildOptions,
        out_path: Option<&Path>,
    ) -> Result<BuildCacheResult, CacheError> {
        let nir = if is_sys_dialect(source) {
            let sys_mod = parse_sys_noe(source)
                .map_err(|e| CacheError::CompilationFailed(format!("parse failed: {e}")))?;
            verify_sys_module(&sys_mod)
                .map_err(|e| CacheError::CompilationFailed(format!("verification failed: {e}")))?;
            lower_n2_module(&sys_mod)
                .map_err(|e| CacheError::CompilationFailed(format!("NIR lowering failed: {e}")))?
        } else {
            lower_source_to_nir(source)
                .map_err(|e| CacheError::CompilationFailed(format!("NIR lowering failed: {e}")))?
        };
        self.compile_nir_cached(&nir, options, out_path)
    }

    /// Retrieves a verified artifact from local cache (or remote CAS on miss), or compiles
    /// `nir` via Direct LLVM 18 IR (`compile_nir_llvm`), stores it, and returns the result.
    ///
    /// If a local cache entry is corrupted, it is automatically detected, evicted, and
    /// rebuilt cleanly (`rebuilt_after_corruption == true`).
    pub fn compile_nir_cached(
        &mut self,
        nir: &NirModule,
        options: &LlvmBuildOptions,
        out_path: Option<&Path>,
    ) -> Result<BuildCacheResult, CacheError> {
        let semantic_hash = nir.structural_hash_hex();
        let key = ArtifactKey::from_build_options(&semantic_hash, options);
        let recipe = if options.crate_type == CrateType::Bin {
            Some(
                crate::nir::llvm::executable::Executable::prepare(nir, options)
                    .map_err(|e| CacheError::CompilationFailed(e.to_string()))?,
            )
        } else {
            None
        };
        let v1 = key.cache_key_hex();
        let key_hex = recipe.as_ref().map(|r| r.cache_key(&v1)).unwrap_or(v1);
        let mut rebuilt_after_corruption = false;

        // 1. Try local disk cache first
        match self.get_named(Some(&key), key_hex.clone()) {
            Ok(Some(artifact)) => {
                if let Some(dest) = out_path {
                    materialize_artifact(dest, &artifact.artifact_bytes, artifact.crate_type)?;
                }
                return Ok(BuildCacheResult {
                    artifact,
                    hit: true,
                    from_remote: false,
                    rebuilt_after_corruption: false,
                    output_path: out_path.map(Path::to_path_buf),
                });
            }
            Ok(None) => {}
            Err(CacheError::CorruptedEntry { .. }) => {
                rebuilt_after_corruption = true;
                let _ = self.evict_by_cache_key(&key_hex);
            }
            Err(e) => return Err(e),
        }

        // 2. Try remote CAS tier (if configured)
        if let Some(remote) = &self.remote {
            if let Some(envelope) = remote.fetch(&key_hex)? {
                match RemoteCacheEnvelope::decode(&envelope) {
                    Ok(artifact)
                        if artifact.cache_key == key_hex
                            && artifact.semantic_hash == semantic_hash
                            && artifact.crate_type == key.crate_type
                            && artifact.target == key.target_triple.triple_str()
                            && artifact.opt_level == key.opt_level =>
                    {
                        self.put(&artifact)?;
                        // Adjust miss counter from step 1 into a remote hit when not recovering.
                        if !rebuilt_after_corruption && self.stats.misses > 0 {
                            self.stats.misses -= 1;
                        }
                        self.stats.hits += 1;
                        self.stats.remote_hits += 1;
                        if let Some(dest) = out_path {
                            materialize_artifact(
                                dest,
                                &artifact.artifact_bytes,
                                artifact.crate_type,
                            )?;
                        }
                        return Ok(BuildCacheResult {
                            artifact,
                            hit: true,
                            from_remote: true,
                            rebuilt_after_corruption,
                            output_path: out_path.map(Path::to_path_buf),
                        });
                    }
                    Ok(_) | Err(_) => {
                        self.stats.corruptions_detected += 1;
                        rebuilt_after_corruption = true;
                    }
                }
            }
        }

        // 3. Cache miss (or corruption recovery): compile deterministically via Direct LLVM 18
        if rebuilt_after_corruption {
            self.stats.misses += 1;
        }
        let noeb_v2_bytes = encode_noeb_v2(nir);
        let seq = TEMP_BUILD_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            "tmp_{}_{}_{}",
            std::process::id(),
            seq,
            artifact_filename_for(options.crate_type)
        );
        let tmp_path = self.root_dir.join(tmp_name);

        let build_res = match recipe {
            Some(r) => r.build(options, &tmp_path),
            None => compile_nir_llvm(nir, options, &tmp_path),
        }
        .map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            CacheError::CompilationFailed(e.to_string())
        })?;
        let artifact_bytes = fs::read(&tmp_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            CacheError::Io(format!(
                "failed to read freshly compiled artifact `{}`: {e}",
                tmp_path.display()
            ))
        })?;
        let _ = fs::remove_file(&tmp_path);

        let mut artifact = CachedArtifact::new(
            &key,
            build_res.compiler,
            noeb_v2_bytes,
            build_res.llvm_ir,
            artifact_bytes,
        );
        artifact.cache_key = key_hex.clone();

        self.put(&artifact)?;

        if let Some(remote) = &self.remote {
            let envelope = RemoteCacheEnvelope::encode(&artifact);
            remote.push(&key_hex, &envelope)?;
        }

        if let Some(dest) = out_path {
            materialize_artifact(dest, &artifact.artifact_bytes, artifact.crate_type)?;
        }

        Ok(BuildCacheResult {
            artifact,
            hit: false,
            from_remote: false,
            rebuilt_after_corruption,
            output_path: out_path.map(Path::to_path_buf),
        })
    }

    fn read_and_verify_entry(
        &self,
        dir: &Path,
        expected_key: &str,
    ) -> Result<CachedArtifact, CacheError> {
        let meta_path = dir.join("meta.txt");
        let meta_text = fs::read_to_string(&meta_path).map_err(|e| CacheError::CorruptedEntry {
            cache_key: expected_key.to_string(),
            detail: format!("missing or unreadable meta.txt: {e}"),
        })?;
        let meta = parse_and_verify_meta(&meta_text, expected_key)?;

        let noeb_bytes =
            fs::read(dir.join("module.noeb")).map_err(|e| CacheError::CorruptedEntry {
                cache_key: expected_key.to_string(),
                detail: format!("missing or unreadable module.noeb: {e}"),
            })?;
        let llvm_ir =
            fs::read_to_string(dir.join("module.ll")).map_err(|e| CacheError::CorruptedEntry {
                cache_key: expected_key.to_string(),
                detail: format!("missing or unreadable module.ll: {e}"),
            })?;
        let art_file = artifact_filename_for(meta.crate_type);
        let artifact_bytes =
            fs::read(dir.join(&art_file)).map_err(|e| CacheError::CorruptedEntry {
                cache_key: expected_key.to_string(),
                detail: format!("missing or unreadable `{art_file}`: {e}"),
            })?;

        let artifact = CachedArtifact {
            cache_key: meta.cache_key,
            semantic_hash: meta.semantic_hash,
            target: meta.target,
            crate_type: meta.crate_type,
            opt_level: meta.opt_level,
            compiler: meta.compiler,
            noeb_v2_bytes: noeb_bytes,
            noeb_blake3: meta.noeb_blake3,
            llvm_ir,
            llvm_ir_blake3: meta.llvm_ir_blake3,
            artifact_bytes,
            artifact_blake3: meta.artifact_blake3,
        };
        artifact.verify_integrity()?;
        Ok(artifact)
    }
}

fn materialize_artifact(
    dest: &Path,
    bytes: &[u8],
    crate_type: CrateType,
) -> Result<(), CacheError> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                CacheError::Io(format!(
                    "failed to create output dir `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
    }
    fs::write(dest, bytes).map_err(|e| {
        CacheError::Io(format!(
            "failed to write output artifact `{}`: {e}",
            dest.display()
        ))
    })?;
    #[cfg(unix)]
    if crate_type == CrateType::Bin {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o755);
        fs::set_permissions(dest, perms).map_err(|e| {
            CacheError::Io(format!(
                "failed to set executable permissions on `{}`: {e}",
                dest.display()
            ))
        })?;
    }
    #[cfg(not(unix))]
    let _ = crate_type;
    Ok(())
}

struct ParsedMeta {
    cache_key: String,
    semantic_hash: String,
    target: String,
    crate_type: CrateType,
    opt_level: u8,
    compiler: String,
    noeb_blake3: String,
    llvm_ir_blake3: String,
    artifact_blake3: String,
}

fn render_meta_body(a: &CachedArtifact) -> String {
    format!(
        "cache_key={}\nsemantic_hash={}\ntarget={}\ncrate_type={}\nopt_level={}\ncompiler={}\nnoeb_blake3={}\nllvm_ir_blake3={}\nartifact_blake3={}\n",
        a.cache_key,
        a.semantic_hash,
        a.target,
        a.crate_type.name(),
        a.opt_level,
        a.compiler,
        a.noeb_blake3,
        a.llvm_ir_blake3,
        a.artifact_blake3,
    )
}

fn render_meta_file(a: &CachedArtifact) -> String {
    let body = render_meta_body(a);
    let mut tagged = Vec::with_capacity(body.len() + 20);
    tagged.extend_from_slice(b"noesis-cache-meta-v1\0");
    tagged.extend_from_slice(body.as_bytes());
    let digest = digest_to_hex(&blake3_256(&tagged));
    format!("{body}meta_digest={digest}\n")
}

fn parse_and_verify_meta(text: &str, expected_key: &str) -> Result<ParsedMeta, CacheError> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let Some((k, v)) = t.split_once('=') else {
            return Err(CacheError::CorruptedEntry {
                cache_key: expected_key.to_string(),
                detail: format!("malformed meta.txt line `{t}`"),
            });
        };
        map.insert(k.trim().to_string(), v.trim().to_string());
    }

    let get = |k: &str| -> Result<String, CacheError> {
        map.get(k)
            .cloned()
            .ok_or_else(|| CacheError::CorruptedEntry {
                cache_key: expected_key.to_string(),
                detail: format!("missing `{k}` in meta.txt"),
            })
    };

    let cache_key = get("cache_key")?;
    let semantic_hash = get("semantic_hash")?;
    let target = get("target")?;
    let crate_type_s = get("crate_type")?;
    let crate_type = CrateType::parse(&crate_type_s).ok_or_else(|| CacheError::CorruptedEntry {
        cache_key: expected_key.to_string(),
        detail: format!("unknown crate_type `{crate_type_s}` in meta.txt"),
    })?;
    let opt_level: u8 = get("opt_level")?
        .parse()
        .map_err(|_| CacheError::CorruptedEntry {
            cache_key: expected_key.to_string(),
            detail: "invalid opt_level in meta.txt".to_string(),
        })?;
    let compiler = get("compiler")?;
    let noeb_blake3 = get("noeb_blake3")?;
    let llvm_ir_blake3 = get("llvm_ir_blake3")?;
    let artifact_blake3 = get("artifact_blake3")?;
    let meta_digest = get("meta_digest")?;

    if cache_key != expected_key {
        return Err(CacheError::CorruptedEntry {
            cache_key: expected_key.to_string(),
            detail: format!("meta.txt cache_key `{cache_key}` does not match `{expected_key}`"),
        });
    }

    let reconstructed_body = format!(
        "cache_key={cache_key}\nsemantic_hash={semantic_hash}\ntarget={target}\ncrate_type={}\nopt_level={opt_level}\ncompiler={compiler}\nnoeb_blake3={noeb_blake3}\nllvm_ir_blake3={llvm_ir_blake3}\nartifact_blake3={artifact_blake3}\n",
        crate_type.name()
    );
    let mut tagged = Vec::with_capacity(reconstructed_body.len() + 24);
    tagged.extend_from_slice(b"noesis-cache-meta-v1\0");
    tagged.extend_from_slice(reconstructed_body.as_bytes());
    let computed_digest = digest_to_hex(&blake3_256(&tagged));
    if computed_digest != meta_digest {
        return Err(CacheError::CorruptedEntry {
            cache_key: expected_key.to_string(),
            detail: format!(
                "meta.txt digest tamper detected: expected {meta_digest}, got {computed_digest}"
            ),
        });
    }

    Ok(ParsedMeta {
        cache_key,
        semantic_hash,
        target,
        crate_type,
        opt_level,
        compiler,
        noeb_blake3,
        llvm_ir_blake3,
        artifact_blake3,
    })
}
