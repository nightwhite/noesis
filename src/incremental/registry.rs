//! Signed Content-Addressed Package Registry Server & Client over `crate::net_std` HTTP/1.1.
//!
//! Provides supply-chain-verified distribution of `.noeb` v2 + `.noe` capsules:
//! - **RFC 8032 Ed25519 Signatures**: Uses [`crate::sec_std::crypto::Ed25519Keypair`] and
//!   [`crate::sec_std::crypto::ed25519_verify`] to authenticate every [`PublishAttestation`]
//!   on **both** publish (`POST /v1/publish`) and fetch (`GET /v1/capsules/<blake3>`).
//! - **SLSA-Style Reproducible Build Attestations**: Binds `(name, semantic_blake3,
//!   source_sha256, compiler_version, zero_unsafe, eliminated_bcs, publisher_pubkey)` and
//!   re-verifies that `.noe` source deterministically reproduces the exact `.noeb` v2
//!   semantic BLAKE3-256 hash and bounds-check elimination count.
//! - **Key Trust, Pinning & Revocation ([`KeyTrustStore`])**: Supports global trusted
//!   publisher keys, per-package key pinning, and strict key revocation (revoked keys are
//!   always rejected even if previously trusted or pinned).
//! - **Live Loopback HTTP/1.1 Engine**: Built directly over [`crate::net_std`]
//!   (`AsyncTcpListener`, `AsyncTcpStream`, `parse_request`, `write_response_into_buf`,
//!   `HttpClient`) and [`crate::io_pal`] (`CompletionRing`, `OwnedBuf`) with zero
//!   external Cargo dependencies and `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use crate::io_pal::os::{pipe_nonblock, write_fd, OwnedFd};
use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::CompletionRing;
use crate::is_sys_dialect;
use crate::lockpkg::{
    normalize_blake3_hex, parse_manifest, DependencySpec, LockError, MemoryPackageRegistry,
    NoesisManifest, PackageProvider, PackageUnit,
};
use crate::mcp::json::{parse_json, JsonValue};
use crate::net_std::http::{
    parse_request, validate_json_bytes, write_response_into_buf, ClientResponse, HttpClient,
    HttpLimits, HttpMethod, HttpParseError, HttpRequestView, HttpResponse, HttpStatus,
};
use crate::net_std::net::{poll_two_fds_readable, AsyncTcpListener, AsyncTcpStream};
use crate::nir::{
    decode_noeb_v2, digest_to_hex, encode_noeb_v2, lower_n2_module, lower_source_to_nir, NirModule,
};
use crate::sec_std::crypto::{ct_eq, ed25519_verify, sha256, Ed25519Keypair};
use crate::sys::frontend::enforce_app_iron_law;
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Canonical compiler version tag embedded in SLSA-style [`PublishAttestation`] records.
pub const DEFAULT_COMPILER_VERSION: &str = concat!("noesis-", env!("CARGO_PKG_VERSION"));

const ATTESTATION_DOMAIN: &[u8] = b"noesis-registry-attestation-v1\0";
const REGISTRY_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Structured error returned by registry attestation, server, and client operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    /// RFC 8032 Ed25519 signature verification failed (forged or mutated attestation).
    InvalidSignature(String),
    /// Publisher public key is not present in the configured [`KeyTrustStore`].
    UntrustedKey { pubkey_hex: String },
    /// Publisher public key has been explicitly revoked.
    KeyRevoked { pubkey_hex: String, reason: String },
    /// Publisher public key does not match the pinned key(s) for this package name.
    PinMismatch { package: String, pubkey_hex: String },
    /// Cryptographic hash or SLSA reproducible-build verification failed (e.g. 1-byte tamper).
    IntegrityMismatch(String),
    /// Requested capsule BLAKE3 digest does not exist on the registry.
    NotFound(String),
    /// Source compilation / formal verification failed while building a capsule.
    VerificationFailed(String),
    /// Invalid JSON, hex encoding, URL path, or HTTP status framing.
    ProtocolError(String),
    /// Underlying socket / completion-ring I/O error.
    Io(String),
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSignature(msg) => write!(f, "registry invalid Ed25519 signature: {msg}"),
            Self::UntrustedKey { pubkey_hex } => {
                write!(f, "registry untrusted publisher key `{pubkey_hex}`")
            }
            Self::KeyRevoked { pubkey_hex, reason } => {
                write!(f, "registry revoked publisher key `{pubkey_hex}`: {reason}")
            }
            Self::PinMismatch {
                package,
                pubkey_hex,
            } => write!(
                f,
                "registry key pin mismatch for package `{package}`: key `{pubkey_hex}` is not pinned"
            ),
            Self::IntegrityMismatch(msg) => {
                write!(f, "registry cryptographic integrity mismatch: {msg}")
            }
            Self::NotFound(hash) => write!(f, "registry capsule `{hash}` not found"),
            Self::VerificationFailed(msg) => {
                write!(f, "registry module verification failed: {msg}")
            }
            Self::ProtocolError(msg) => write!(f, "registry protocol error: {msg}"),
            Self::Io(msg) => write!(f, "registry I/O error: {msg}"),
        }
    }
}

impl std::error::Error for RegistryError {}

// =============================================================================
// Hex Encoding Utilities (Zero Dependencies)
// =============================================================================

/// Encodes raw bytes as lowercase hexadecimal.
pub fn encode_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decodes a hexadecimal string into raw bytes.
pub fn decode_hex(hex: &str) -> Result<Vec<u8>, RegistryError> {
    let s = hex.trim();
    if s.len() % 2 != 0 {
        return Err(RegistryError::ProtocolError(format!(
            "odd-length hex string ({} chars)",
            s.len()
        )));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

/// Decodes a fixed-length `[u8; N]` byte array from hexadecimal.
pub fn decode_hex_fixed<const N: usize>(hex: &str, label: &str) -> Result<[u8; N], RegistryError> {
    let raw = decode_hex(hex)?;
    if raw.len() != N {
        return Err(RegistryError::ProtocolError(format!(
            "invalid `{label}` hex length: expected {} bytes ({} hex chars), got {} bytes",
            N,
            N * 2,
            raw.len()
        )));
    }
    let mut arr = [0u8; N];
    arr.copy_from_slice(&raw);
    Ok(arr)
}

fn hex_nibble(b: u8) -> Result<u8, RegistryError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(RegistryError::ProtocolError(format!(
            "invalid hex byte 0x{b:02x}"
        ))),
    }
}

// =============================================================================
// 1. SLSA-Style Reproducible Build Attestation (`PublishAttestation`)
// =============================================================================

/// SLSA-style Ed25519-signed reproducible build attestation binding a published
/// `.noeb` v2 capsule to its verified `.noe` source, semantic BLAKE3-256 hash,
/// compiler version, zero-`unsafe` proof, and eliminated bounds-check count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishAttestation {
    pub name: String,
    pub semantic_blake3: String,
    pub source_sha256: String,
    pub compiler_version: String,
    pub zero_unsafe: bool,
    pub eliminated_bcs: usize,
    pub publisher_pubkey: [u8; 32],
    pub signature: [u8; 64],
}

impl PublishAttestation {
    /// Produces the unambiguous length-prefixed canonical byte payload signed under Ed25519.
    pub fn canonical_signing_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            ATTESTATION_DOMAIN.len()
                + self.name.len()
                + self.semantic_blake3.len()
                + self.source_sha256.len()
                + self.compiler_version.len()
                + 64,
        );
        buf.extend_from_slice(ATTESTATION_DOMAIN);
        push_len_prefixed(&mut buf, self.name.as_bytes());
        push_len_prefixed(&mut buf, self.semantic_blake3.as_bytes());
        push_len_prefixed(&mut buf, self.source_sha256.as_bytes());
        push_len_prefixed(&mut buf, self.compiler_version.as_bytes());
        buf.push(u8::from(self.zero_unsafe));
        buf.extend_from_slice(&(self.eliminated_bcs as u64).to_le_bytes());
        buf.extend_from_slice(&self.publisher_pubkey);
        buf
    }

    /// Parses, formally verifies (`verify_sys_module` + iron-law check for `!N2`), lowers to
    /// canonical NIR, encodes `.noeb` v2, and signs a [`PublishAttestation`] with `keypair`.
    pub fn sign_verified_source(
        name: impl Into<String>,
        source: &str,
        keypair: &Ed25519Keypair,
    ) -> Result<(Self, Vec<u8>), RegistryError> {
        Self::sign_with_compiler_version(name, source, DEFAULT_COMPILER_VERSION, keypair)
    }

    /// Variant of [`Self::sign_verified_source`] allowing an explicit compiler version string.
    pub fn sign_with_compiler_version(
        name: impl Into<String>,
        source: &str,
        compiler_version: impl Into<String>,
        keypair: &Ed25519Keypair,
    ) -> Result<(Self, Vec<u8>), RegistryError> {
        let name = name.into();
        let compiler_version = compiler_version.into();
        let (nir, zero_unsafe, eliminated_bcs) = verify_and_lower_source(&name, source)?;
        let noeb_v2 = encode_noeb_v2(&nir);
        let semantic_blake3 = nir.structural_hash_hex();
        let source_sha256 = encode_hex(&sha256(source.as_bytes()));

        let mut att = Self {
            name,
            semantic_blake3,
            source_sha256,
            compiler_version,
            zero_unsafe,
            eliminated_bcs,
            publisher_pubkey: *keypair.public_key(),
            signature: [0u8; 64],
        };
        let msg = att.canonical_signing_bytes();
        att.signature = keypair.sign(&msg);
        Ok((att, noeb_v2))
    }

    /// Verifies the RFC 8032 Ed25519 signature over [`Self::canonical_signing_bytes`].
    pub fn verify_signature(&self) -> Result<(), RegistryError> {
        let msg = self.canonical_signing_bytes();
        if !ed25519_verify(&self.publisher_pubkey, &msg, &self.signature) {
            return Err(RegistryError::InvalidSignature(format!(
                "Ed25519 verification failed for `{}` (semantic_blake3={})",
                self.name, self.semantic_blake3
            )));
        }
        Ok(())
    }

    /// Performs full cryptographic + SLSA reproducible-build verification of a capsule:
    /// 1. Validates `semantic_blake3` and `source_sha256` formatting,
    /// 2. Verifies RFC 8032 Ed25519 signature,
    /// 3. Decodes & BLAKE3-verifies `.noeb` v2 and checks `nir.structural_hash_hex() == semantic_blake3`,
    /// 4. If `.noe` source is provided, checks `SHA-256(source) == source_sha256`, re-verifies
    ///    and re-lowers `source` to NIR, and confirms exact reproducible parity for
    ///    `semantic_blake3`, `zero_unsafe`, and `eliminated_bcs`.
    pub fn verify_capsule(
        &self,
        source: Option<&str>,
        noeb_v2: &[u8],
    ) -> Result<NirModule, RegistryError> {
        let norm_blake3 = normalize_blake3_hex(&self.semantic_blake3).ok_or_else(|| {
            RegistryError::IntegrityMismatch(format!(
                "invalid semantic_blake3 digest `{}`",
                self.semantic_blake3
            ))
        })?;
        if norm_blake3 != self.semantic_blake3 {
            return Err(RegistryError::IntegrityMismatch(format!(
                "non-canonical semantic_blake3 `{}` (expected lowercase 64-hex)",
                self.semantic_blake3
            )));
        }

        // 1. Ed25519 signature check.
        self.verify_signature()?;

        // 2. Decode `.noeb` v2 (checks `NOE\x02` magic + embedded BLAKE3 payload integrity).
        let nir = decode_noeb_v2(noeb_v2).map_err(|e| {
            RegistryError::IntegrityMismatch(format!(".noeb v2 decode/integrity failed: {e}"))
        })?;
        let actual_blake3 = nir.structural_hash_hex();
        if !ct_eq(actual_blake3.as_bytes(), self.semantic_blake3.as_bytes()) {
            return Err(RegistryError::IntegrityMismatch(format!(
                ".noeb v2 semantic BLAKE3 mismatch: attestation={}, actual={actual_blake3}",
                self.semantic_blake3
            )));
        }

        // 3. Source SHA-256 + SLSA reproducible-build verification.
        if let Some(src) = source {
            let actual_sha = encode_hex(&sha256(src.as_bytes()));
            if !ct_eq(actual_sha.as_bytes(), self.source_sha256.as_bytes()) {
                return Err(RegistryError::IntegrityMismatch(format!(
                    ".noe source SHA-256 mismatch: attestation={}, actual={actual_sha}",
                    self.source_sha256
                )));
            }
            let (rebuilt_nir, zero_unsafe, eliminated_bcs) =
                verify_and_lower_source(&self.name, src)?;
            let rebuilt_blake3 = rebuilt_nir.structural_hash_hex();
            if !ct_eq(rebuilt_blake3.as_bytes(), self.semantic_blake3.as_bytes()) {
                return Err(RegistryError::IntegrityMismatch(format!(
                    "reproducible build mismatch: source lowered to {rebuilt_blake3}, attestation claims {}",
                    self.semantic_blake3
                )));
            }
            if zero_unsafe != self.zero_unsafe {
                return Err(RegistryError::IntegrityMismatch(format!(
                    "reproducible zero_unsafe mismatch: source={}, attestation={}",
                    zero_unsafe, self.zero_unsafe
                )));
            }
            if eliminated_bcs != self.eliminated_bcs {
                return Err(RegistryError::IntegrityMismatch(format!(
                    "reproducible eliminated_bcs mismatch: source={eliminated_bcs}, attestation={}",
                    self.eliminated_bcs
                )));
            }
        }

        Ok(nir)
    }

    pub fn publisher_pubkey_hex(&self) -> String {
        encode_hex(&self.publisher_pubkey)
    }

    pub fn signature_hex(&self) -> String {
        encode_hex(&self.signature)
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("name", JsonValue::from(self.name.as_str())),
            (
                "semantic_blake3",
                JsonValue::from(self.semantic_blake3.as_str()),
            ),
            (
                "source_sha256",
                JsonValue::from(self.source_sha256.as_str()),
            ),
            (
                "compiler_version",
                JsonValue::from(self.compiler_version.as_str()),
            ),
            ("zero_unsafe", JsonValue::from(self.zero_unsafe)),
            (
                "eliminated_bcs",
                JsonValue::UInt(self.eliminated_bcs as u64),
            ),
            (
                "publisher_pubkey",
                JsonValue::from(self.publisher_pubkey_hex()),
            ),
            ("signature", JsonValue::from(self.signature_hex())),
        ])
    }

    pub fn from_json(val: &JsonValue) -> Result<Self, RegistryError> {
        let name = json_req_str(val, "name")?;
        let semantic_blake3 = json_req_str(val, "semantic_blake3")?;
        let source_sha256 = json_req_str(val, "source_sha256")?;
        let compiler_version = json_req_str(val, "compiler_version")?;
        let zero_unsafe = val
            .get("zero_unsafe")
            .and_then(JsonValue::as_bool)
            .ok_or_else(|| RegistryError::ProtocolError("missing bool `zero_unsafe`".into()))?;
        let eliminated_bcs = val
            .get("eliminated_bcs")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                RegistryError::ProtocolError("missing integer `eliminated_bcs`".into())
            })?;
        let pubkey_hex = json_req_str(val, "publisher_pubkey")?;
        let sig_hex = json_req_str(val, "signature")?;
        let publisher_pubkey = decode_hex_fixed::<32>(&pubkey_hex, "publisher_pubkey")?;
        let signature = decode_hex_fixed::<64>(&sig_hex, "signature")?;

        Ok(Self {
            name,
            semantic_blake3,
            source_sha256,
            compiler_version,
            zero_unsafe,
            eliminated_bcs,
            publisher_pubkey,
            signature,
        })
    }
}

/// Complete published capsule bundle combining its signed [`PublishAttestation`],
/// canonical `.noeb` v2 binary, `.noe` source, and optional `noesis.toml` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedCapsule {
    pub attestation: PublishAttestation,
    pub noeb_v2_bytes: Vec<u8>,
    pub source_noe: String,
    pub manifest_toml: Option<String>,
}

impl PublishedCapsule {
    /// Verifies `source`, encodes `.noeb` v2, and creates a signed [`PublishedCapsule`].
    pub fn from_signed_source(
        name: impl Into<String>,
        source: impl Into<String>,
        manifest_toml: Option<String>,
        keypair: &Ed25519Keypair,
    ) -> Result<Self, RegistryError> {
        let source_noe = source.into();
        let (attestation, noeb_v2_bytes) =
            PublishAttestation::sign_verified_source(name, &source_noe, keypair)?;
        Ok(Self {
            attestation,
            noeb_v2_bytes,
            source_noe,
            manifest_toml,
        })
    }

    /// Runs full trust-store + Ed25519 + BLAKE3 + SHA-256 + reproducible-build verification.
    pub fn verify(&self, trust_store: &KeyTrustStore) -> Result<NirModule, RegistryError> {
        trust_store.verify_publisher(&self.attestation.name, &self.attestation.publisher_pubkey)?;
        self.attestation
            .verify_capsule(Some(&self.source_noe), &self.noeb_v2_bytes)
    }

    /// Converts this verified capsule into a [`PackageUnit`] for [`crate::lockpkg::PackageResolver`].
    pub fn to_package_unit(&self, origin: impl Into<String>) -> Result<PackageUnit, RegistryError> {
        let manifest = if let Some(toml) = &self.manifest_toml {
            parse_manifest(toml).map_err(|e| {
                RegistryError::ProtocolError(format!("invalid embedded manifest_toml: {e}"))
            })?
        } else {
            NoesisManifest::new(&self.attestation.name)
        };
        Ok(PackageUnit {
            manifest,
            source: self.source_noe.clone(),
            source_origin: origin.into(),
            noeb_v2: if self.source_noe.is_empty() {
                Some(self.noeb_v2_bytes.clone())
            } else {
                None
            },
        })
    }

    pub fn to_json(&self) -> JsonValue {
        let manifest_val = match &self.manifest_toml {
            Some(s) => JsonValue::from(s.as_str()),
            None => JsonValue::Null,
        };
        JsonValue::object([
            ("attestation", self.attestation.to_json()),
            (
                "noeb_v2_hex",
                JsonValue::from(encode_hex(&self.noeb_v2_bytes)),
            ),
            ("source_noe", JsonValue::from(self.source_noe.as_str())),
            ("manifest_toml", manifest_val),
        ])
    }

    pub fn from_json(val: &JsonValue) -> Result<Self, RegistryError> {
        let att_val = val
            .get("attestation")
            .ok_or_else(|| RegistryError::ProtocolError("missing `attestation` object".into()))?;
        let attestation = PublishAttestation::from_json(att_val)?;
        let noeb_hex = json_req_str(val, "noeb_v2_hex")?;
        let noeb_v2_bytes = decode_hex(&noeb_hex)?;
        let source_noe = json_req_str(val, "source_noe")?;
        let manifest_toml = match val.get("manifest_toml") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Str(s)) => Some(s.clone()),
            Some(_) => {
                return Err(RegistryError::ProtocolError(
                    "`manifest_toml` must be string or null".into(),
                ))
            }
        };
        Ok(Self {
            attestation,
            noeb_v2_bytes,
            source_noe,
            manifest_toml,
        })
    }
}

/// Summary record returned by `GET /v1/index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryIndexEntry {
    pub name: String,
    pub semantic_blake3: String,
    pub source_sha256: String,
    pub compiler_version: String,
    pub zero_unsafe: bool,
    pub eliminated_bcs: usize,
    pub publisher_pubkey_hex: String,
    pub noeb_size: usize,
    pub source_size: usize,
}

impl RegistryIndexEntry {
    fn from_capsule(cap: &PublishedCapsule) -> Self {
        Self {
            name: cap.attestation.name.clone(),
            semantic_blake3: cap.attestation.semantic_blake3.clone(),
            source_sha256: cap.attestation.source_sha256.clone(),
            compiler_version: cap.attestation.compiler_version.clone(),
            zero_unsafe: cap.attestation.zero_unsafe,
            eliminated_bcs: cap.attestation.eliminated_bcs,
            publisher_pubkey_hex: cap.attestation.publisher_pubkey_hex(),
            noeb_size: cap.noeb_v2_bytes.len(),
            source_size: cap.source_noe.len(),
        }
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("name", JsonValue::from(self.name.as_str())),
            (
                "semantic_blake3",
                JsonValue::from(self.semantic_blake3.as_str()),
            ),
            (
                "source_sha256",
                JsonValue::from(self.source_sha256.as_str()),
            ),
            (
                "compiler_version",
                JsonValue::from(self.compiler_version.as_str()),
            ),
            ("zero_unsafe", JsonValue::from(self.zero_unsafe)),
            (
                "eliminated_bcs",
                JsonValue::UInt(self.eliminated_bcs as u64),
            ),
            (
                "publisher_pubkey",
                JsonValue::from(self.publisher_pubkey_hex.as_str()),
            ),
            ("noeb_size", JsonValue::UInt(self.noeb_size as u64)),
            ("source_size", JsonValue::UInt(self.source_size as u64)),
        ])
    }

    fn from_json(val: &JsonValue) -> Result<Self, RegistryError> {
        Ok(Self {
            name: json_req_str(val, "name")?,
            semantic_blake3: json_req_str(val, "semantic_blake3")?,
            source_sha256: json_req_str(val, "source_sha256")?,
            compiler_version: json_req_str(val, "compiler_version")?,
            zero_unsafe: val
                .get("zero_unsafe")
                .and_then(JsonValue::as_bool)
                .ok_or_else(|| RegistryError::ProtocolError("missing `zero_unsafe`".into()))?,
            eliminated_bcs: val
                .get("eliminated_bcs")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| RegistryError::ProtocolError("missing `eliminated_bcs`".into()))?,
            publisher_pubkey_hex: json_req_str(val, "publisher_pubkey")?,
            noeb_size: val
                .get("noeb_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| RegistryError::ProtocolError("missing `noeb_size`".into()))?,
            source_size: val
                .get("source_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| RegistryError::ProtocolError("missing `source_size`".into()))?,
        })
    }
}

/// Receipt returned after a successful `POST /v1/publish`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishReceipt {
    pub status_code: u16,
    pub name: String,
    pub semantic_blake3: String,
    pub publisher_pubkey_hex: String,
    pub already_existed: bool,
}

// =============================================================================
// 2. Key Trust, Pinning & Revocation Store (`KeyTrustStore`)
// =============================================================================

/// Policy store governing trusted Ed25519 publisher keys, per-package key pins,
/// and strict cryptographic key revocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyTrustStore {
    trusted_keys: BTreeMap<[u8; 32], String>,
    revoked_keys: BTreeMap<[u8; 32], String>,
    pinned_packages: BTreeMap<String, BTreeSet<[u8; 32]>>,
}

impl KeyTrustStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a publisher Ed25519 public key as trusted.
    pub fn trust_key(&mut self, pubkey: [u8; 32], label: impl Into<String>) {
        self.trusted_keys.insert(pubkey, label.into());
    }

    /// Builder variant of [`Self::trust_key`].
    pub fn with_trusted_key(mut self, pubkey: [u8; 32], label: impl Into<String>) -> Self {
        self.trust_key(pubkey, label);
        self
    }

    /// Permanently revokes a publisher Ed25519 public key.
    ///
    /// Revocation strictly overrides both global trust and per-package pins.
    pub fn revoke_key(&mut self, pubkey: [u8; 32], reason: impl Into<String>) {
        self.revoked_keys.insert(pubkey, reason.into());
    }

    /// Pins `pkg_name` to require signatures from `pubkey` (among any pinned keys for `pkg_name`).
    pub fn pin_package_key(&mut self, pkg_name: impl Into<String>, pubkey: [u8; 32]) {
        self.pinned_packages
            .entry(pkg_name.into())
            .or_default()
            .insert(pubkey);
    }

    /// Builder variant of [`Self::pin_package_key`].
    pub fn with_pinned_package(mut self, pkg_name: impl Into<String>, pubkey: [u8; 32]) -> Self {
        self.pin_package_key(pkg_name, pubkey);
        self
    }

    pub fn is_revoked(&self, pubkey: &[u8; 32]) -> bool {
        self.revoked_keys.contains_key(pubkey)
    }

    pub fn is_trusted(&self, pubkey: &[u8; 32]) -> bool {
        self.trusted_keys.contains_key(pubkey) && !self.revoked_keys.contains_key(pubkey)
    }

    pub fn revocation_reason(&self, pubkey: &[u8; 32]) -> Option<&str> {
        self.revoked_keys.get(pubkey).map(String::as_str)
    }

    /// Verifies that `pubkey` is trusted, not revoked, and satisfies any package pin for `pkg_name`.
    pub fn verify_publisher(&self, pkg_name: &str, pubkey: &[u8; 32]) -> Result<(), RegistryError> {
        let pubkey_hex = encode_hex(pubkey);
        if let Some(reason) = self.revoked_keys.get(pubkey) {
            return Err(RegistryError::KeyRevoked {
                pubkey_hex,
                reason: reason.clone(),
            });
        }
        if !self.trusted_keys.contains_key(pubkey) {
            return Err(RegistryError::UntrustedKey { pubkey_hex });
        }
        if let Some(pins) = self.pinned_packages.get(pkg_name) {
            if !pins.contains(pubkey) {
                return Err(RegistryError::PinMismatch {
                    package: pkg_name.to_string(),
                    pubkey_hex,
                });
            }
        }
        Ok(())
    }

    /// Verifies that a signer key (e.g. vendor manifest authority) is trusted and not revoked.
    pub fn verify_key_only(&self, pubkey: &[u8; 32]) -> Result<(), RegistryError> {
        let pubkey_hex = encode_hex(pubkey);
        if let Some(reason) = self.revoked_keys.get(pubkey) {
            return Err(RegistryError::KeyRevoked {
                pubkey_hex,
                reason: reason.clone(),
            });
        }
        if !self.trusted_keys.contains_key(pubkey) {
            return Err(RegistryError::UntrustedKey { pubkey_hex });
        }
        Ok(())
    }

    pub fn trusted_key_hexes(&self) -> Vec<String> {
        self.trusted_keys.keys().map(|k| encode_hex(k)).collect()
    }

    pub fn revoked_key_hexes(&self) -> Vec<String> {
        self.revoked_keys.keys().map(|k| encode_hex(k)).collect()
    }
}

// =============================================================================
// 3. Live Loopback HTTP/1.1 Signed Registry Server (`SignedRegistryServer`)
// =============================================================================

struct RegistryState {
    trust_store: RwLock<KeyTrustStore>,
    capsules: RwLock<BTreeMap<String, PublishedCapsule>>,
}

impl RegistryState {
    fn new(trust_store: KeyTrustStore) -> Self {
        Self {
            trust_store: RwLock::new(trust_store),
            capsules: RwLock::new(BTreeMap::new()),
        }
    }

    fn dispatch(&self, req: &HttpRequestView<'_>) -> HttpResponse {
        let path = req.path();
        match (req.method(), path) {
            (HttpMethod::Post, "/v1/publish") => self.handle_publish(req),
            (HttpMethod::Get, "/v1/index") => self.handle_index(req),
            (HttpMethod::Get, "/v1/keys") => self.handle_keys(),
            (HttpMethod::Get, p) if p.starts_with("/v1/capsules/") => {
                let hash_part = &p["/v1/capsules/".len()..];
                self.handle_get_capsule(hash_part)
            }
            (_, "/v1/publish" | "/v1/index" | "/v1/keys") => {
                HttpResponse::error(HttpStatus::METHOD_NOT_ALLOWED, "method not allowed")
            }
            (_, p) if p.starts_with("/v1/capsules/") => {
                HttpResponse::error(HttpStatus::METHOD_NOT_ALLOWED, "method not allowed")
            }
            _ => HttpResponse::not_found(path),
        }
    }

    fn handle_publish(&self, req: &HttpRequestView<'_>) -> HttpResponse {
        let (json_val, _) = match validate_json_bytes(req.body()) {
            Ok(v) => v,
            Err(e) => return HttpResponse::bad_request(&e.to_string()),
        };
        let capsule = match PublishedCapsule::from_json(&json_val) {
            Ok(c) => c,
            Err(e) => return HttpResponse::bad_request(&e.to_string()),
        };

        // 1. Check trust store (revocation, trust, package pinning).
        let trust_check = {
            let Ok(guard) = self.trust_store.read() else {
                return HttpResponse::error(
                    HttpStatus::INTERNAL_SERVER_ERROR,
                    "trust store lock poisoned",
                );
            };
            guard.verify_publisher(
                &capsule.attestation.name,
                &capsule.attestation.publisher_pubkey,
            )
        };
        if let Err(err) = trust_check {
            return registry_err_to_http(&err);
        }

        // 2. Verify Ed25519 signature + .noeb v2 BLAKE3 + .noe SHA-256 + reproducible build!
        if let Err(err) = capsule
            .attestation
            .verify_capsule(Some(&capsule.source_noe), &capsule.noeb_v2_bytes)
        {
            return registry_err_to_http(&err);
        }

        let blake3_key = capsule.attestation.semantic_blake3.clone();
        let pkg_name = capsule.attestation.name.clone();
        let pubkey_hex = capsule.attestation.publisher_pubkey_hex();

        let Ok(mut store) = self.capsules.write() else {
            return HttpResponse::error(
                HttpStatus::INTERNAL_SERVER_ERROR,
                "capsule store lock poisoned",
            );
        };
        let already_existed = store.contains_key(&blake3_key);
        if !already_existed {
            store.insert(blake3_key.clone(), capsule);
        }

        let status = if already_existed {
            HttpStatus::OK
        } else {
            HttpStatus::CREATED
        };
        let body = JsonValue::object([
            ("status", JsonValue::from("published")),
            ("name", JsonValue::from(pkg_name.as_str())),
            ("semantic_blake3", JsonValue::from(blake3_key.as_str())),
            ("publisher_pubkey", JsonValue::from(pubkey_hex.as_str())),
            ("already_existed", JsonValue::from(already_existed)),
        ]);
        HttpResponse::json_value(status, &body)
    }

    fn handle_get_capsule(&self, raw_hash: &str) -> HttpResponse {
        let Some(norm_hash) = normalize_blake3_hex(raw_hash) else {
            return HttpResponse::bad_request(&format!(
                "invalid BLAKE3-256 capsule digest `{raw_hash}`"
            ));
        };
        let Ok(store) = self.capsules.read() else {
            return HttpResponse::error(
                HttpStatus::INTERNAL_SERVER_ERROR,
                "capsule store lock poisoned",
            );
        };
        let Some(capsule) = store.get(&norm_hash) else {
            return HttpResponse::not_found(&format!("/v1/capsules/{norm_hash}"));
        };
        HttpResponse::json_value(HttpStatus::OK, &capsule.to_json())
    }

    fn handle_index(&self, req: &HttpRequestView<'_>) -> HttpResponse {
        let filter_name = req.query_param("name");
        let Ok(store) = self.capsules.read() else {
            return HttpResponse::error(
                HttpStatus::INTERNAL_SERVER_ERROR,
                "capsule store lock poisoned",
            );
        };

        let mut entries: Vec<RegistryIndexEntry> = store
            .values()
            .filter(|c| match filter_name {
                None => true,
                Some(wanted) => c.attestation.name == wanted,
            })
            .map(RegistryIndexEntry::from_capsule)
            .collect();
        entries.sort_by(|a, b| {
            a.name
                .cmp(&b.name)
                .then_with(|| a.semantic_blake3.cmp(&b.semantic_blake3))
        });

        let json_entries: Vec<JsonValue> =
            entries.iter().map(RegistryIndexEntry::to_json).collect();
        let body = JsonValue::object([
            ("schema", JsonValue::from("noesis-registry-index-v1")),
            ("count", JsonValue::UInt(json_entries.len() as u64)),
            ("capsules", JsonValue::Array(json_entries)),
        ]);
        HttpResponse::json_value(HttpStatus::OK, &body)
    }

    fn handle_keys(&self) -> HttpResponse {
        let Ok(guard) = self.trust_store.read() else {
            return HttpResponse::error(
                HttpStatus::INTERNAL_SERVER_ERROR,
                "trust store lock poisoned",
            );
        };
        let trusted: Vec<JsonValue> = guard
            .trusted_key_hexes()
            .into_iter()
            .map(JsonValue::from)
            .collect();
        let revoked: Vec<JsonValue> = guard
            .revoked_key_hexes()
            .into_iter()
            .map(JsonValue::from)
            .collect();
        let body = JsonValue::object([
            ("trusted_keys", JsonValue::Array(trusted)),
            ("revoked_keys", JsonValue::Array(revoked)),
        ]);
        HttpResponse::json_value(HttpStatus::OK, &body)
    }
}

fn registry_err_to_http(err: &RegistryError) -> HttpResponse {
    let (status, code) = match err {
        RegistryError::InvalidSignature(_) => {
            (HttpStatus::new(401, "Unauthorized"), "invalid_signature")
        }
        RegistryError::UntrustedKey { .. } => (HttpStatus::new(403, "Forbidden"), "untrusted_key"),
        RegistryError::KeyRevoked { .. } => (HttpStatus::new(403, "Forbidden"), "key_revoked"),
        RegistryError::PinMismatch { .. } => (HttpStatus::new(403, "Forbidden"), "pin_mismatch"),
        RegistryError::IntegrityMismatch(_) => (
            HttpStatus::new(422, "Unprocessable Entity"),
            "integrity_mismatch",
        ),
        RegistryError::VerificationFailed(_) => (
            HttpStatus::new(422, "Unprocessable Entity"),
            "verification_failed",
        ),
        RegistryError::NotFound(_) => (HttpStatus::NOT_FOUND, "not_found"),
        RegistryError::ProtocolError(_) => (HttpStatus::BAD_REQUEST, "protocol_error"),
        RegistryError::Io(_) => (HttpStatus::INTERNAL_SERVER_ERROR, "io_error"),
    };
    let val = JsonValue::object([
        ("error", JsonValue::from(code)),
        ("message", JsonValue::from(err.to_string())),
    ]);
    HttpResponse::json_value(status, &val)
}

/// Live loopback HTTP/1.1 signed content-addressed package registry server built
/// over [`crate::net_std`] (`AsyncTcpListener`, `CompletionRing`, `OwnedBuf`, zero-copy HTTP/1.1).
pub struct SignedRegistryServer {
    port: u16,
    state: Arc<RegistryState>,
    shutdown_flag: Arc<AtomicBool>,
    shutdown_wfd: Mutex<Option<OwnedFd>>,
    requests_served: Arc<AtomicU64>,
    accept_thread: Option<JoinHandle<()>>,
}

impl SignedRegistryServer {
    /// Binds and starts a live loopback HTTP/1.1 signed registry server on `127.0.0.1:port`
    /// (`0` allocates an ephemeral port).
    pub fn start_loopback(port: u16, trust_store: KeyTrustStore) -> Result<Self, RegistryError> {
        let listener = AsyncTcpListener::bind_loopback(port)
            .map_err(|e| RegistryError::Io(format!("failed to bind registry listener: {e}")))?;
        let bound_port = listener.port();
        let (shutdown_rfd, shutdown_wfd) = pipe_nonblock()
            .map_err(|e| RegistryError::Io(format!("failed to create shutdown pipe: {e}")))?;

        let state = Arc::new(RegistryState::new(trust_store));
        let shutdown_rfd = Arc::new(shutdown_rfd);
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let requests_served = Arc::new(AtomicU64::new(0));

        let state_accept = Arc::clone(&state);
        let shutdown_accept = Arc::clone(&shutdown_flag);
        let rfd_accept = Arc::clone(&shutdown_rfd);
        let reqs_accept = Arc::clone(&requests_served);

        let accept_thread = thread::Builder::new()
            .name(format!("noesis-registry-accept-{bound_port}"))
            .spawn(move || {
                let Ok(mut ring) = CompletionRing::new(32) else {
                    return;
                };
                let mut workers: Vec<JoinHandle<()>> = Vec::new();
                while !shutdown_accept.load(Ordering::Acquire) {
                    let stream = match listener.accept_on(&mut ring) {
                        Ok(s) => s,
                        Err(_) => {
                            if shutdown_accept.load(Ordering::Acquire) {
                                break;
                            }
                            continue;
                        }
                    };
                    if shutdown_accept.load(Ordering::Acquire) {
                        drop(stream);
                        break;
                    }
                    workers.retain(|h| !h.is_finished());

                    let state_c = Arc::clone(&state_accept);
                    let shutdown_c = Arc::clone(&shutdown_accept);
                    let wake_rfd = Arc::clone(&rfd_accept);
                    let reqs_c = Arc::clone(&reqs_accept);

                    if let Ok(handle) = thread::Builder::new()
                        .name(format!("noesis-registry-conn-{bound_port}"))
                        .spawn(move || {
                            serve_registry_connection(
                                stream,
                                &state_c,
                                &shutdown_c,
                                &wake_rfd,
                                &reqs_c,
                            );
                        })
                    {
                        workers.push(handle);
                    }
                }
                for w in workers {
                    let _ = w.join();
                }
            })
            .map_err(|e| {
                RegistryError::Io(format!("failed to spawn registry accept thread: {e}"))
            })?;

        Ok(Self {
            port: bound_port,
            state,
            shutdown_flag,
            shutdown_wfd: Mutex::new(Some(shutdown_wfd)),
            requests_served,
            accept_thread: Some(accept_thread),
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn requests_served(&self) -> u64 {
        self.requests_served.load(Ordering::Relaxed)
    }

    pub fn capsule_count(&self) -> usize {
        self.state.capsules.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Dynamically trusts an additional publisher Ed25519 key on the running registry.
    pub fn trust_key(&self, pubkey: [u8; 32], label: impl Into<String>) {
        if let Ok(mut guard) = self.state.trust_store.write() {
            guard.trust_key(pubkey, label);
        }
    }

    /// Dynamically revokes a publisher Ed25519 key on the running registry.
    pub fn revoke_key(&self, pubkey: [u8; 32], reason: impl Into<String>) {
        if let Ok(mut guard) = self.state.trust_store.write() {
            guard.revoke_key(pubkey, reason);
        }
    }

    /// Dynamically pins a package name to a publisher Ed25519 key on the running registry.
    pub fn pin_package_key(&self, pkg_name: impl Into<String>, pubkey: [u8; 32]) {
        if let Ok(mut guard) = self.state.trust_store.write() {
            guard.pin_package_key(pkg_name, pubkey);
        }
    }

    /// Adversarial test helper: flips 1 byte in a stored `.noeb` v2 payload to simulate a
    /// compromised mirror / MITM attack and verify client-side fetch tamper rejection.
    pub fn tamper_stored_noeb_byte(
        &self,
        semantic_blake3: &str,
        byte_offset: usize,
        xor_mask: u8,
    ) -> bool {
        let Some(norm) = normalize_blake3_hex(semantic_blake3) else {
            return false;
        };
        if let Ok(mut store) = self.state.capsules.write() {
            if let Some(cap) = store.get_mut(&norm) {
                if byte_offset < cap.noeb_v2_bytes.len() {
                    cap.noeb_v2_bytes[byte_offset] ^= xor_mask;
                    return true;
                }
            }
        }
        false
    }

    /// Adversarial test helper: mutates the stored `.noe` source string to simulate a
    /// compromised mirror serving tampered source alongside a previously signed attestation.
    pub fn tamper_stored_source(&self, semantic_blake3: &str, tampered_source: String) -> bool {
        let Some(norm) = normalize_blake3_hex(semantic_blake3) else {
            return false;
        };
        if let Ok(mut store) = self.state.capsules.write() {
            if let Some(cap) = store.get_mut(&norm) {
                cap.source_noe = tampered_source;
                return true;
            }
        }
        false
    }

    /// Adversarial test helper: flips 1 byte in a stored Ed25519 signature to verify
    /// client-side signature rejection on `GET /v1/capsules/<blake3>`.
    pub fn tamper_stored_signature_byte(
        &self,
        semantic_blake3: &str,
        byte_offset: usize,
        xor_mask: u8,
    ) -> bool {
        let Some(norm) = normalize_blake3_hex(semantic_blake3) else {
            return false;
        };
        if let Ok(mut store) = self.state.capsules.write() {
            if let Some(cap) = store.get_mut(&norm) {
                if byte_offset < 64 {
                    cap.attestation.signature[byte_offset] ^= xor_mask;
                    return true;
                }
            }
        }
        false
    }

    /// Gracefully stops the accept loop and joins all active HTTP/1.1 connection threads.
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

impl Drop for SignedRegistryServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn serve_registry_connection(
    stream: AsyncTcpStream,
    state: &RegistryState,
    shutdown: &AtomicBool,
    wake_rfd: &OwnedFd,
    requests_served: &AtomicU64,
) {
    let Ok(mut ring) = CompletionRing::new(16) else {
        return;
    };
    let limits = HttpLimits {
        max_body_bytes: REGISTRY_MAX_BODY_BYTES,
        ..HttpLimits::default()
    };
    let initial_cap = 32 * 1024;
    let max_rx_cap = limits.max_header_bytes + limits.max_body_bytes + 4096;

    let mut rx_buf = OwnedBuf::new(initial_cap);
    let mut read_chunk = OwnedBuf::new(32 * 1024);
    let mut tx_buf = OwnedBuf::new(initial_cap);
    let mut valid_start = 0usize;
    let mut valid_end = 0usize;

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        if valid_start < valid_end {
            let slice = &rx_buf.as_full_slice()[valid_start..valid_end];
            match parse_request(slice, limits) {
                Ok(parsed) => {
                    let req = &parsed.request;
                    let keep_alive = req.keep_alive() && !shutdown.load(Ordering::Acquire);
                    let is_head = req.method() == HttpMethod::Head;
                    let resp = state.dispatch(req);

                    let needed_tx = resp.body.len() + 512 + resp.headers.len() * 64;
                    if needed_tx > tx_buf.capacity() {
                        tx_buf = OwnedBuf::new(needed_tx);
                    }
                    if write_response_into_buf(&resp, keep_alive, is_head, &mut tx_buf).is_err() {
                        break;
                    }
                    match stream.write_all_owned(&mut ring, tx_buf) {
                        Ok(returned) => tx_buf = returned,
                        Err(_) => break,
                    }
                    requests_served.fetch_add(1, Ordering::Relaxed);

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
                Err(HttpParseError::Incomplete) => {}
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

        match poll_two_fds_readable(stream.as_raw_fd(), wake_rfd.as_raw_fd(), 5_000) {
            Ok((sock_ready, wake_ready)) => {
                if wake_ready || shutdown.load(Ordering::Acquire) {
                    break;
                }
                if !sock_ready {
                    continue;
                }
            }
            Err(_) => break,
        }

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
                    break;
                }
                Ok((returned, n)) => {
                    read_chunk = returned;
                    let required = valid_end + n;
                    if required > max_rx_cap {
                        let resp = HttpResponse::error(
                            HttpStatus::PAYLOAD_TOO_LARGE,
                            "request exceeds registry buffer limit",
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

// =============================================================================
// 4. Signed HTTP/1.1 Registry Client (`RegistryClient`)
// =============================================================================

/// Loopback HTTP/1.1 client for [`SignedRegistryServer`] built over [`crate::net_std::http::HttpClient`].
///
/// Enforces Ed25519 signature verification, [`KeyTrustStore`] trust/pinning/revocation,
/// BLAKE3-256 `.noeb` integrity, SHA-256 `.noe` integrity, and SLSA reproducible build
/// verification on **every** fetched capsule.
pub struct RegistryClient {
    port: u16,
    http: HttpClient,
    trust_store: KeyTrustStore,
}

impl RegistryClient {
    /// Connects a keep-alive HTTP/1.1 [`RegistryClient`] to `127.0.0.1:port`.
    pub fn connect_loopback(port: u16, trust_store: KeyTrustStore) -> Result<Self, RegistryError> {
        let http = HttpClient::connect_loopback(port)
            .map_err(|e| RegistryError::Io(format!("failed to connect to registry:{port}: {e}")))?;
        Ok(Self {
            port,
            http,
            trust_store,
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn trust_store(&self) -> &KeyTrustStore {
        &self.trust_store
    }

    pub fn trust_store_mut(&mut self) -> &mut KeyTrustStore {
        &mut self.trust_store
    }

    /// Publishes an already-constructed [`PublishedCapsule`] via `POST /v1/publish`.
    pub fn publish(&mut self, capsule: &PublishedCapsule) -> Result<PublishReceipt, RegistryError> {
        let json_body = capsule.to_json().to_json_string();
        let resp = self
            .http
            .post_json("/v1/publish", &json_body)
            .map_err(|e| RegistryError::Io(format!("POST /v1/publish transport error: {e}")))?;
        decode_publish_response(&resp)
    }

    /// Compiles, verifies, signs with `keypair`, and publishes a `.noe` module to the registry.
    pub fn publish_signed_source(
        &mut self,
        name: &str,
        source: &str,
        manifest_toml: Option<&str>,
        keypair: &Ed25519Keypair,
    ) -> Result<(PublishAttestation, PublishReceipt), RegistryError> {
        let capsule = PublishedCapsule::from_signed_source(
            name,
            source,
            manifest_toml.map(str::to_string),
            keypair,
        )?;
        let receipt = self.publish(&capsule)?;
        Ok((capsule.attestation, receipt))
    }

    /// Sends a raw JSON string to `POST /v1/publish` (useful for testing rejection of
    /// wire-forged signatures or tampered payloads).
    pub fn raw_post_publish_json(
        &mut self,
        json_body: &str,
    ) -> Result<ClientResponse, RegistryError> {
        self.http
            .post_json("/v1/publish", json_body)
            .map_err(|e| RegistryError::Io(format!("POST /v1/publish transport error: {e}")))
    }

    /// Fetches `GET /v1/capsules/<semantic_blake3>` and enforces full client-side verification:
    /// 1. Requested digest matches `attestation.semantic_blake3`,
    /// 2. Publisher key is trusted, not revoked, and satisfies package pins in `self.trust_store`,
    /// 3. RFC 8032 Ed25519 signature verifies over canonical attestation bytes,
    /// 4. `.noeb` v2 BLAKE3, `.noe` SHA-256, and SLSA reproducible build parity all succeed.
    pub fn fetch_capsule(
        &mut self,
        semantic_blake3: &str,
    ) -> Result<PublishedCapsule, RegistryError> {
        let norm = normalize_blake3_hex(semantic_blake3).ok_or_else(|| {
            RegistryError::ProtocolError(format!("invalid BLAKE3 digest `{semantic_blake3}`"))
        })?;
        let path = format!("/v1/capsules/{norm}");
        let resp = self
            .http
            .get(&path)
            .map_err(|e| RegistryError::Io(format!("GET {path} transport error: {e}")))?;

        if resp.status == 404 {
            return Err(RegistryError::NotFound(norm));
        }
        if resp.status != 200 {
            return Err(parse_http_error_response(&resp));
        }

        let json_val = resp.json().map_err(|e| {
            RegistryError::ProtocolError(format!("invalid JSON from GET {path}: {e}"))
        })?;
        let capsule = PublishedCapsule::from_json(&json_val)?;

        if !ct_eq(
            capsule.attestation.semantic_blake3.as_bytes(),
            norm.as_bytes(),
        ) {
            return Err(RegistryError::IntegrityMismatch(format!(
                "requested capsule `{norm}`, server returned `{}`",
                capsule.attestation.semantic_blake3
            )));
        }

        // Full client-side verification on fetch!
        capsule.verify(&self.trust_store)?;
        Ok(capsule)
    }

    /// Fetches the deterministic sorted package index from `GET /v1/index`.
    pub fn fetch_index(&mut self) -> Result<Vec<RegistryIndexEntry>, RegistryError> {
        self.fetch_index_path("/v1/index")
    }

    /// Fetches index entries filtered to a specific package name (`GET /v1/index?name=<name>`).
    pub fn fetch_index_for_package(
        &mut self,
        name: &str,
    ) -> Result<Vec<RegistryIndexEntry>, RegistryError> {
        let path = format!("/v1/index?name={name}");
        self.fetch_index_path(&path)
    }

    fn fetch_index_path(&mut self, path: &str) -> Result<Vec<RegistryIndexEntry>, RegistryError> {
        let resp = self
            .http
            .get(path)
            .map_err(|e| RegistryError::Io(format!("GET {path} transport error: {e}")))?;
        if resp.status != 200 {
            return Err(parse_http_error_response(&resp));
        }
        let json_val = resp.json().map_err(|e| {
            RegistryError::ProtocolError(format!("invalid JSON from GET {path}: {e}"))
        })?;
        let arr = json_val
            .get("capsules")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                RegistryError::ProtocolError("index response missing `capsules` array".into())
            })?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(RegistryIndexEntry::from_json(item)?);
        }
        Ok(out)
    }
}

/// [`PackageProvider`] adapter resolving dependencies directly from a live
/// [`SignedRegistryServer`] via [`RegistryClient`], recording every verified
/// [`PublishAttestation`] for downstream vendoring (`noesis vendor`).
pub struct RegistryPackageProvider {
    client: Mutex<RegistryClient>,
    fallback: MemoryPackageRegistry,
    fetched_attestations: Mutex<BTreeMap<String, PublishAttestation>>,
}

impl RegistryPackageProvider {
    pub fn new(client: RegistryClient) -> Self {
        Self {
            client: Mutex::new(client),
            fallback: MemoryPackageRegistry::new(),
            fetched_attestations: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn with_fallback(mut self, fallback: MemoryPackageRegistry) -> Self {
        self.fallback = fallback;
        self
    }

    /// Returns all verified publisher [`PublishAttestation`] records fetched during resolution,
    /// keyed by 64-hex `semantic_blake3`.
    pub fn fetched_attestations(&self) -> BTreeMap<String, PublishAttestation> {
        self.fetched_attestations
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl PackageProvider for RegistryPackageProvider {
    fn resolve_dependency(
        &self,
        requester: &str,
        dep_alias: &str,
        spec: &DependencySpec,
    ) -> Result<PackageUnit, LockError> {
        // Core stdlib and local path deps delegate to the fallback provider first when applicable.
        if spec.path.is_some() || spec.registry.as_deref() == Some("core") {
            return self.fallback.resolve_dependency(requester, dep_alias, spec);
        }

        let mut client = self
            .client
            .lock()
            .map_err(|_| LockError::Io("registry client lock poisoned".into()))?;

        // 1. Exact BLAKE3 hash fetch from live signed registry.
        if let Some(hash) = &spec.blake3 {
            let norm = normalize_blake3_hex(hash).ok_or_else(|| LockError::MissingHash {
                package: dep_alias.to_string(),
            })?;
            match client.fetch_capsule(&norm) {
                Ok(cap) => {
                    let origin = format!("registry:http://127.0.0.1:{}#{norm}", client.port());
                    if let Ok(mut map) = self.fetched_attestations.lock() {
                        map.insert(norm, cap.attestation.clone());
                    }
                    return cap.to_package_unit(origin).map_err(|e| {
                        LockError::VerificationFailed {
                            package: dep_alias.to_string(),
                            message: e.to_string(),
                        }
                    });
                }
                Err(RegistryError::NotFound(_)) => {
                    drop(client);
                    return self.fallback.resolve_dependency(requester, dep_alias, spec);
                }
                Err(err) => {
                    return Err(LockError::VerificationFailed {
                        package: dep_alias.to_string(),
                        message: err.to_string(),
                    });
                }
            }
        }

        // 2. Named lookup via GET /v1/index?name=<pkg> followed by verified capsule fetch.
        if spec.registry.is_some() {
            let pkg_name = spec.effective_package_name(dep_alias);
            let entries = client.fetch_index_for_package(pkg_name).map_err(|e| {
                LockError::MissingPackage {
                    requester: requester.to_string(),
                    dep_alias: dep_alias.to_string(),
                    detail: e.to_string(),
                }
            })?;
            if let Some(entry) = entries.first() {
                let cap = client.fetch_capsule(&entry.semantic_blake3).map_err(|e| {
                    LockError::VerificationFailed {
                        package: dep_alias.to_string(),
                        message: e.to_string(),
                    }
                })?;
                let origin = format!(
                    "registry:http://127.0.0.1:{}#{}",
                    client.port(),
                    entry.semantic_blake3
                );
                if let Ok(mut map) = self.fetched_attestations.lock() {
                    map.insert(entry.semantic_blake3.clone(), cap.attestation.clone());
                }
                return cap
                    .to_package_unit(origin)
                    .map_err(|e| LockError::VerificationFailed {
                        package: dep_alias.to_string(),
                        message: e.to_string(),
                    });
            }
        }

        drop(client);
        self.fallback.resolve_dependency(requester, dep_alias, spec)
    }
}

// =============================================================================
// Internal Helpers
// =============================================================================

fn push_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn json_req_str(val: &JsonValue, key: &str) -> Result<String, RegistryError> {
    val.get(key)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .ok_or_else(|| RegistryError::ProtocolError(format!("missing string field `{key}`")))
}

fn verify_and_lower_source(
    pkg_name: &str,
    source: &str,
) -> Result<(NirModule, bool, usize), RegistryError> {
    if is_sys_dialect(source) {
        enforce_app_iron_law(pkg_name, source).map_err(|e| {
            RegistryError::VerificationFailed(format!("iron-law violation in `{pkg_name}`: {e}"))
        })?;
        let sys_mod = parse_sys_noe(source).map_err(|e| {
            RegistryError::VerificationFailed(format!("parse error in `{pkg_name}`: {e}"))
        })?;
        let cert = verify_sys_module(&sys_mod).map_err(|e| {
            RegistryError::VerificationFailed(format!("proof error in `{pkg_name}`: {e}"))
        })?;
        let nir = lower_n2_module(&sys_mod).map_err(|e| {
            RegistryError::VerificationFailed(format!("NIR lowering error in `{pkg_name}`: {e}"))
        })?;
        Ok((nir, true, cert.total_eliminated_bounds_checks()))
    } else {
        let nir = lower_source_to_nir(source).map_err(|e| {
            RegistryError::VerificationFailed(format!("!N1 lowering error in `{pkg_name}`: {e}"))
        })?;
        Ok((nir, true, 0))
    }
}

fn decode_publish_response(resp: &ClientResponse) -> Result<PublishReceipt, RegistryError> {
    if resp.status == 200 || resp.status == 201 {
        let val = resp.json().map_err(|e| {
            RegistryError::ProtocolError(format!("invalid publish response JSON: {e}"))
        })?;
        return Ok(PublishReceipt {
            status_code: resp.status,
            name: json_req_str(&val, "name")?,
            semantic_blake3: json_req_str(&val, "semantic_blake3")?,
            publisher_pubkey_hex: json_req_str(&val, "publisher_pubkey")?,
            already_existed: val
                .get("already_existed")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
        });
    }
    Err(parse_http_error_response(resp))
}

fn parse_http_error_response(resp: &ClientResponse) -> RegistryError {
    let parsed = resp.body_str().ok().and_then(|s| parse_json(s).ok());
    let err_code = parsed
        .as_ref()
        .and_then(|v| v.get("error"))
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown");
    let message = parsed
        .as_ref()
        .and_then(|v| v.get("message"))
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("HTTP {} {}", resp.status, resp.reason));

    match err_code {
        "invalid_signature" => RegistryError::InvalidSignature(message),
        "untrusted_key" => RegistryError::UntrustedKey {
            pubkey_hex: message,
        },
        "key_revoked" => RegistryError::KeyRevoked {
            pubkey_hex: String::new(),
            reason: message,
        },
        "pin_mismatch" => RegistryError::PinMismatch {
            package: String::new(),
            pubkey_hex: message,
        },
        "integrity_mismatch" => RegistryError::IntegrityMismatch(message),
        "verification_failed" => RegistryError::VerificationFailed(message),
        "not_found" => RegistryError::NotFound(message),
        _ => match resp.status {
            401 => RegistryError::InvalidSignature(message),
            403 => RegistryError::UntrustedKey {
                pubkey_hex: message,
            },
            404 => RegistryError::NotFound(message),
            422 => RegistryError::IntegrityMismatch(message),
            _ => RegistryError::ProtocolError(format!("HTTP {}: {message}", resp.status)),
        },
    }
}

/// Computes the canonical 64-hex SHA-256 digest of UTF-8 source bytes.
pub fn source_sha256_hex(source: &str) -> String {
    encode_hex(&sha256(source.as_bytes()))
}

/// Re-exports canonical BLAKE3 hex formatter helper for tests and vendor manifests.
pub fn blake3_bytes_hex(bytes: &[u8]) -> String {
    digest_to_hex(&crate::nir::blake3_256(bytes))
}
