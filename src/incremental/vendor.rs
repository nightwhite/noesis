//! Air-Gapped Offline Dependency Vendoring (`noesis vendor`).
//!
//! Exports a complete, bit-deterministic, self-contained `vendor/` directory + Ed25519-signed
//! `vendor-manifest.json` + BLAKE3-sealed `noesis.lock`, and verifies/compiles the entire
//! transitive workspace dependency graph in strict [`ResolutionMode::OfflineOnly`] mode with
//! **ZERO network access** and **ZERO external filesystem fallbacks**:
//!
//! ```text
//! vendor/
//!   noesis.lock                       # Deterministic BLAKE3-sealed DAG lockfile
//!   vendor-manifest.json              # Ed25519-signed canonical RFC 8259 manifest
//!   packages/
//!     <name>-<blake3[0..12]>/
//!       noesis.toml                   # Dependency-pinned package manifest
//!       module.noe                    # Verified source text
//!       module.noeb                   # Canonical .noeb v2 capsule
//!       attestation.json              # Signed Ed25519 PublishAttestation
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::incremental::query_db::{CompiledModuleArtifact, QueryDb};
use crate::incremental::registry::{
    blake3_bytes_hex, decode_hex_fixed, encode_hex, source_sha256_hex, KeyTrustStore,
    PublishAttestation, RegistryError,
};
use crate::lockpkg::{
    compute_module_identity, normalize_blake3_hex, parse_manifest, DependencySpec, LockError,
    Lockfile, NoesisManifest, PackageProvider, PackageResolver, PackageUnit,
};
use crate::mcp::json::{parse_json, JsonValue};
use crate::nir::{encode_noeb_v2, LlvmBuildOptions};
use crate::sec_std::crypto::{ct_eq, ed25519_verify, Ed25519Keypair};
use crate::sys::frontend::TrustedPolicy;

/// Schema identifier embedded inside `vendor-manifest.json`.
pub const VENDOR_MANIFEST_SCHEMA: &str = "noesis-vendor-manifest-v1";
const VENDOR_MANIFEST_DOMAIN: &[u8] = b"noesis-vendor-manifest-v1\0";

/// Resolution policy controlling whether external network/filesystem providers are allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionMode {
    /// Standard resolution allowing local paths, core stdlib, and signed remote registries.
    Online,
    /// Air-gapped enterprise CI/CD mode: ZERO network access, ZERO external fallback.
    /// Every transitive dependency MUST be present and cryptographically verified in `vendor/`.
    OfflineOnly,
}

/// Structured error returned by vendoring and offline air-gapped verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VendorError {
    /// A referenced dependency is missing from `vendor/` in [`ResolutionMode::OfflineOnly`] mode.
    UnvendoredDependency {
        requester: String,
        dependency: String,
        detail: String,
    },
    /// Cryptographic BLAKE3, SHA-256, lockfile, or attestation integrity mismatch.
    IntegrityMismatch(String),
    /// Ed25519 signature or trust/revocation failure on `vendor-manifest.json` or a package.
    SignatureError(String),
    /// Underlying lockfile resolution error (cycle, manifest error, verification failure).
    Lock(LockError),
    /// Registry/attestation verification error.
    Registry(RegistryError),
    /// Offline incremental compilation via [`QueryDb`] failed.
    BuildFailed(String),
    /// Malformed `vendor-manifest.json` or directory structure.
    InvalidManifest(String),
    /// Local filesystem I/O error.
    Io(String),
}

impl fmt::Display for VendorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnvendoredDependency {
                requester,
                dependency,
                detail,
            } => write!(
                f,
                "offline air-gap error: unvendored dependency `{dependency}` required by `{requester}` ({detail})"
            ),
            Self::IntegrityMismatch(msg) => write!(f, "vendor integrity mismatch: {msg}"),
            Self::SignatureError(msg) => write!(f, "vendor signature error: {msg}"),
            Self::Lock(e) => write!(f, "vendor lock error: {e}"),
            Self::Registry(e) => write!(f, "vendor registry/attestation error: {e}"),
            Self::BuildFailed(msg) => write!(f, "offline vendor build failed: {msg}"),
            Self::InvalidManifest(msg) => write!(f, "invalid vendor-manifest.json: {msg}"),
            Self::Io(msg) => write!(f, "vendor I/O error: {msg}"),
        }
    }
}

impl std::error::Error for VendorError {}

impl From<LockError> for VendorError {
    fn from(value: LockError) -> Self {
        match value {
            LockError::MissingPackage {
                requester,
                dep_alias,
                detail,
            } => Self::UnvendoredDependency {
                requester,
                dependency: dep_alias,
                detail,
            },
            other => Self::Lock(other),
        }
    }
}

impl From<RegistryError> for VendorError {
    fn from(value: RegistryError) -> Self {
        match value {
            RegistryError::InvalidSignature(m) => Self::SignatureError(m),
            RegistryError::UntrustedKey { pubkey_hex } => {
                Self::SignatureError(format!("untrusted key `{pubkey_hex}`"))
            }
            RegistryError::KeyRevoked { pubkey_hex, reason } => {
                Self::SignatureError(format!("revoked key `{pubkey_hex}`: {reason}"))
            }
            RegistryError::PinMismatch {
                package,
                pubkey_hex,
            } => Self::SignatureError(format!(
                "key pin mismatch for `{package}` (key `{pubkey_hex}`)"
            )),
            RegistryError::IntegrityMismatch(m) => Self::IntegrityMismatch(m),
            other => Self::Registry(other),
        }
    }
}

/// Configuration passed to [`vendor_workspace`] / [`vendor_workspace_dir`].
pub struct VendorOptions {
    /// Target directory where `vendor-manifest.json`, `noesis.lock`, and `packages/` are written.
    pub vendor_dir: PathBuf,
    /// Ed25519 keypair used to sign `vendor-manifest.json` (and any local/core packages
    /// that do not already carry an upstream publisher [`PublishAttestation`]).
    pub signer: Ed25519Keypair,
    /// Optional upstream publisher attestations keyed by 64-hex `semantic_blake3`
    /// (e.g. collected from [`crate::incremental::registry::RegistryPackageProvider`]).
    pub package_attestations: BTreeMap<String, PublishAttestation>,
    /// Optional [`KeyTrustStore`] enforced on upstream publisher attestations while vendoring.
    pub trust_store: Option<KeyTrustStore>,
}

impl VendorOptions {
    pub fn new(vendor_dir: impl Into<PathBuf>, signer: Ed25519Keypair) -> Self {
        Self {
            vendor_dir: vendor_dir.into(),
            signer,
            package_attestations: BTreeMap::new(),
            trust_store: None,
        }
    }

    pub fn with_attestations(mut self, attestations: BTreeMap<String, PublishAttestation>) -> Self {
        self.package_attestations = attestations;
        self
    }

    pub fn with_trust_store(mut self, trust_store: KeyTrustStore) -> Self {
        self.trust_store = Some(trust_store);
        self
    }
}

/// Single deterministic vendored dependency entry stored in `vendor-manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VendoredPackageRecord {
    pub name: String,
    pub version: String,
    pub semantic_blake3: String,
    pub source_sha256: String,
    pub noeb_blake3: String,
    pub relative_dir: String,
    pub symbol_prefix: String,
    pub original_source: String,
    pub zero_unsafe: bool,
    pub eliminated_bcs: usize,
    pub dependencies: BTreeMap<String, String>,
    pub attestation: PublishAttestation,
}

impl VendoredPackageRecord {
    fn write_canonical_bytes(&self, buf: &mut Vec<u8>) {
        push_lp(buf, self.name.as_bytes());
        push_lp(buf, self.version.as_bytes());
        push_lp(buf, self.semantic_blake3.as_bytes());
        push_lp(buf, self.source_sha256.as_bytes());
        push_lp(buf, self.noeb_blake3.as_bytes());
        push_lp(buf, self.relative_dir.as_bytes());
        push_lp(buf, self.symbol_prefix.as_bytes());
        push_lp(buf, self.original_source.as_bytes());
        buf.push(u8::from(self.zero_unsafe));
        buf.extend_from_slice(&(self.eliminated_bcs as u64).to_le_bytes());
        buf.extend_from_slice(&(self.dependencies.len() as u32).to_le_bytes());
        for (alias, hash) in &self.dependencies {
            push_lp(buf, alias.as_bytes());
            push_lp(buf, hash.as_bytes());
        }
        let att_bytes = self.attestation.canonical_signing_bytes();
        push_lp(buf, &att_bytes);
        buf.extend_from_slice(&self.attestation.signature);
    }

    pub fn to_json(&self) -> JsonValue {
        let deps_obj = JsonValue::object(
            self.dependencies
                .iter()
                .map(|(k, v)| (k.as_str(), JsonValue::from(v.as_str()))),
        );
        JsonValue::object([
            ("name", JsonValue::from(self.name.as_str())),
            ("version", JsonValue::from(self.version.as_str())),
            (
                "semantic_blake3",
                JsonValue::from(self.semantic_blake3.as_str()),
            ),
            (
                "source_sha256",
                JsonValue::from(self.source_sha256.as_str()),
            ),
            ("noeb_blake3", JsonValue::from(self.noeb_blake3.as_str())),
            ("relative_dir", JsonValue::from(self.relative_dir.as_str())),
            (
                "symbol_prefix",
                JsonValue::from(self.symbol_prefix.as_str()),
            ),
            (
                "original_source",
                JsonValue::from(self.original_source.as_str()),
            ),
            ("zero_unsafe", JsonValue::from(self.zero_unsafe)),
            (
                "eliminated_bcs",
                JsonValue::UInt(self.eliminated_bcs as u64),
            ),
            ("dependencies", deps_obj),
            ("attestation", self.attestation.to_json()),
        ])
    }

    pub fn from_json(val: &JsonValue) -> Result<Self, VendorError> {
        let name = req_str(val, "name")?;
        let version = req_str(val, "version")?;
        let semantic_blake3 = req_str(val, "semantic_blake3")?;
        let source_sha256 = req_str(val, "source_sha256")?;
        let noeb_blake3 = req_str(val, "noeb_blake3")?;
        let relative_dir = req_str(val, "relative_dir")?;
        let symbol_prefix = req_str(val, "symbol_prefix")?;
        let original_source = req_str(val, "original_source")?;
        let zero_unsafe = val
            .get("zero_unsafe")
            .and_then(JsonValue::as_bool)
            .ok_or_else(|| VendorError::InvalidManifest("missing bool `zero_unsafe`".into()))?;
        let eliminated_bcs = val
            .get("eliminated_bcs")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| {
                VendorError::InvalidManifest("missing integer `eliminated_bcs`".into())
            })?;
        let deps_map = val
            .get("dependencies")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| VendorError::InvalidManifest("missing `dependencies` object".into()))?;
        let mut dependencies = BTreeMap::new();
        for (k, v) in deps_map {
            let h = v.as_str().ok_or_else(|| {
                VendorError::InvalidManifest(format!("dependency `{k}` hash must be string"))
            })?;
            dependencies.insert(k.clone(), h.to_string());
        }
        let att_val = val
            .get("attestation")
            .ok_or_else(|| VendorError::InvalidManifest("missing `attestation` object".into()))?;
        let attestation = PublishAttestation::from_json(att_val)?;

        Ok(Self {
            name,
            version,
            semantic_blake3,
            source_sha256,
            noeb_blake3,
            relative_dir,
            symbol_prefix,
            original_source,
            zero_unsafe,
            eliminated_bcs,
            dependencies,
            attestation,
        })
    }
}

/// Top-level Ed25519-signed `vendor-manifest.json` sealing the complete `vendor/` tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VendorManifest {
    pub schema: String,
    pub root_name: String,
    pub root_hash: String,
    pub lock_digest: String,
    pub packages: Vec<VendoredPackageRecord>,
    pub signer_pubkey: [u8; 32],
    pub manifest_signature: [u8; 64],
}

impl VendorManifest {
    /// Deterministic canonical signing payload covering every field and every vendored package.
    pub fn canonical_signing_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(256 + self.packages.len() * 320);
        buf.extend_from_slice(VENDOR_MANIFEST_DOMAIN);
        push_lp(&mut buf, self.schema.as_bytes());
        push_lp(&mut buf, self.root_name.as_bytes());
        push_lp(&mut buf, self.root_hash.as_bytes());
        push_lp(&mut buf, self.lock_digest.as_bytes());
        buf.extend_from_slice(&(self.packages.len() as u32).to_le_bytes());
        for pkg in &self.packages {
            pkg.write_canonical_bytes(&mut buf);
        }
        buf.extend_from_slice(&self.signer_pubkey);
        buf
    }

    /// Verifies the RFC 8032 Ed25519 signature sealing this `vendor-manifest.json`.
    pub fn verify_signature(&self) -> Result<(), VendorError> {
        if self.schema != VENDOR_MANIFEST_SCHEMA {
            return Err(VendorError::InvalidManifest(format!(
                "unsupported schema `{}` (expected `{VENDOR_MANIFEST_SCHEMA}`)",
                self.schema
            )));
        }
        let msg = self.canonical_signing_bytes();
        if !ed25519_verify(&self.signer_pubkey, &msg, &self.manifest_signature) {
            return Err(VendorError::SignatureError(
                "vendor-manifest.json Ed25519 signature verification failed".into(),
            ));
        }
        Ok(())
    }

    pub fn to_json(&self) -> JsonValue {
        let pkgs: Vec<JsonValue> = self
            .packages
            .iter()
            .map(VendoredPackageRecord::to_json)
            .collect();
        JsonValue::object([
            ("schema", JsonValue::from(self.schema.as_str())),
            ("root_name", JsonValue::from(self.root_name.as_str())),
            ("root_hash", JsonValue::from(self.root_hash.as_str())),
            ("lock_digest", JsonValue::from(self.lock_digest.as_str())),
            ("package_count", JsonValue::UInt(pkgs.len() as u64)),
            ("packages", JsonValue::Array(pkgs)),
            (
                "signer_pubkey",
                JsonValue::from(encode_hex(&self.signer_pubkey)),
            ),
            (
                "manifest_signature",
                JsonValue::from(encode_hex(&self.manifest_signature)),
            ),
        ])
    }

    pub fn from_json(val: &JsonValue) -> Result<Self, VendorError> {
        let schema = req_str(val, "schema")?;
        let root_name = req_str(val, "root_name")?;
        let root_hash = req_str(val, "root_hash")?;
        let lock_digest = req_str(val, "lock_digest")?;
        let arr = val
            .get("packages")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| VendorError::InvalidManifest("missing `packages` array".into()))?;
        let mut packages = Vec::with_capacity(arr.len());
        for item in arr {
            packages.push(VendoredPackageRecord::from_json(item)?);
        }
        let signer_hex = req_str(val, "signer_pubkey")?;
        let sig_hex = req_str(val, "manifest_signature")?;
        let signer_pubkey = decode_hex_fixed::<32>(&signer_hex, "signer_pubkey")?;
        let manifest_signature = decode_hex_fixed::<64>(&sig_hex, "manifest_signature")?;

        Ok(Self {
            schema,
            root_name,
            root_hash,
            lock_digest,
            packages,
            signer_pubkey,
            manifest_signature,
        })
    }
}

/// Summary returned by [`vendor_workspace`] / [`vendor_workspace_dir`].
#[derive(Debug, Clone)]
pub struct VendorReport {
    pub vendor_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub lockfile_path: PathBuf,
    pub root_name: String,
    pub root_hash: String,
    pub lock_digest: String,
    pub vendored_packages: Vec<VendoredPackageRecord>,
    pub manifest_blake3: String,
}

/// Summary returned by [`verify_vendored_offline`] / [`verify_vendored_workspace_dir_offline`].
#[derive(Debug, Clone)]
pub struct OfflineBuildReport {
    pub mode: ResolutionMode,
    pub lockfile: Lockfile,
    pub verified_packages: usize,
    pub compiled_artifacts: BTreeMap<String, CompiledModuleArtifact>,
    pub total_eliminated_bcs: usize,
    pub all_zero_unsafe: bool,
}

// =============================================================================
// 1. Vendoring Export (`vendor_workspace` & `vendor_workspace_dir`)
// =============================================================================

struct RecordingProvider<'a> {
    inner: &'a dyn PackageProvider,
    trusted_policy: TrustedPolicy,
    units_by_hash: Mutex<BTreeMap<String, PackageUnit>>,
}

impl<'a> RecordingProvider<'a> {
    fn new(inner: &'a dyn PackageProvider, trusted_policy: TrustedPolicy) -> Self {
        Self {
            inner,
            trusted_policy,
            units_by_hash: Mutex::new(BTreeMap::new()),
        }
    }

    fn take_units(self) -> BTreeMap<String, PackageUnit> {
        self.units_by_hash.into_inner().unwrap_or_default()
    }
}

impl PackageProvider for RecordingProvider<'_> {
    fn resolve_dependency(
        &self,
        requester: &str,
        dep_alias: &str,
        spec: &DependencySpec,
    ) -> Result<PackageUnit, LockError> {
        let unit = self.inner.resolve_dependency(requester, dep_alias, spec)?;
        let ident = compute_module_identity(
            &unit.manifest.package.name,
            &unit.source,
            unit.noeb_v2.as_deref(),
            &self.trusted_policy,
        )?;
        if let Ok(mut map) = self.units_by_hash.lock() {
            map.entry(ident.blake3_hash).or_insert_with(|| unit.clone());
        }
        Ok(unit)
    }
}

/// Vendors all transitive dependencies of `root` resolved through `provider` into a
/// self-contained, deterministic `vendor/` directory with Ed25519-signed `vendor-manifest.json`
/// and BLAKE3-sealed `noesis.lock`.
pub fn vendor_workspace(
    root: &PackageUnit,
    provider: &dyn PackageProvider,
    options: &VendorOptions,
) -> Result<VendorReport, VendorError> {
    let trusted_policy = root.manifest.to_trusted_policy();
    let recorder = RecordingProvider::new(provider, trusted_policy.clone());
    let lockfile = PackageResolver::resolve(root, &recorder)?;
    let recorded_units = recorder.take_units();

    let packages_dir = options.vendor_dir.join("packages");
    if options.vendor_dir.exists() {
        // Clear any stale vendored packages so export is 100% deterministic.
        if packages_dir.exists() {
            fs::remove_dir_all(&packages_dir).map_err(|e| {
                VendorError::Io(format!("failed to clean `{}`: {e}", packages_dir.display()))
            })?;
        }
    }
    fs::create_dir_all(&packages_dir).map_err(|e| {
        VendorError::Io(format!(
            "failed to create `{}`: {e}",
            packages_dir.display()
        ))
    })?;

    let mut vendored_records = Vec::new();
    for (hash, locked) in &lockfile.packages {
        if hash == &lockfile.root_hash {
            continue;
        }
        let unit = recorded_units
            .get(hash)
            .ok_or_else(|| VendorError::UnvendoredDependency {
                requester: lockfile.root_name.clone(),
                dependency: locked.name.clone(),
                detail: format!("resolved package unit missing for BLAKE3 `{hash}`"),
            })?;

        let ident = compute_module_identity(
            &unit.manifest.package.name,
            &unit.source,
            unit.noeb_v2.as_deref(),
            &trusted_policy,
        )?;
        if ident.blake3_hash != *hash {
            return Err(VendorError::IntegrityMismatch(format!(
                "package `{}` hash diverged during vendoring: locked={}, computed={}",
                locked.name, hash, ident.blake3_hash
            )));
        }

        let noeb_bytes = if let Some(raw) = &unit.noeb_v2 {
            raw.clone()
        } else {
            encode_noeb_v2(&ident.nir)
        };
        let noeb_blake3 = blake3_bytes_hex(&noeb_bytes);
        let source_sha256 = source_sha256_hex(&unit.source);

        // Preserve verified upstream publisher attestation if provided; otherwise sign with vendor signer.
        let attestation = if let Some(upstream_att) = options.package_attestations.get(hash) {
            if let Some(ts) = &options.trust_store {
                ts.verify_publisher(&upstream_att.name, &upstream_att.publisher_pubkey)?;
            }
            upstream_att.verify_capsule(Some(&unit.source), &noeb_bytes)?;
            upstream_att.clone()
        } else {
            let (att, _) = PublishAttestation::sign_verified_source(
                &locked.name,
                &unit.source,
                &options.signer,
            )?;
            att
        };

        let dir_name = format!("{}-{}", sanitize_dir_segment(&locked.name), &hash[..12]);
        let relative_dir = format!("packages/{dir_name}");
        let pkg_dir = options.vendor_dir.join(&relative_dir);
        fs::create_dir_all(&pkg_dir).map_err(|e| {
            VendorError::Io(format!("failed to create `{}`: {e}", pkg_dir.display()))
        })?;

        // Write normalized pinned manifest so offline builds never need external paths/registries.
        let mut vendored_manifest = unit.manifest.clone();
        vendored_manifest.package.entry = "module.noe".to_string();
        let mut pinned_deps = BTreeMap::new();
        for (alias, dep_hash) in &locked.dependencies {
            let mut spec = DependencySpec::by_hash(dep_hash.clone());
            if let Some(dep_pkg) = lockfile.packages.get(dep_hash) {
                if dep_pkg.name != *alias {
                    spec = spec.with_package(dep_pkg.name.clone());
                }
            }
            pinned_deps.insert(alias.clone(), spec);
        }
        vendored_manifest.dependencies = pinned_deps;

        write_file(
            &pkg_dir.join("noesis.toml"),
            vendored_manifest.to_toml_string().as_bytes(),
        )?;
        write_file(&pkg_dir.join("module.noe"), unit.source.as_bytes())?;
        write_file(&pkg_dir.join("module.noeb"), &noeb_bytes)?;
        write_file(
            &pkg_dir.join("attestation.json"),
            attestation.to_json().to_json_string().as_bytes(),
        )?;

        vendored_records.push(VendoredPackageRecord {
            name: locked.name.clone(),
            version: locked.version.clone(),
            semantic_blake3: hash.clone(),
            source_sha256,
            noeb_blake3,
            relative_dir,
            symbol_prefix: locked.symbol_prefix.clone(),
            original_source: locked.source.clone(),
            zero_unsafe: attestation.zero_unsafe,
            eliminated_bcs: attestation.eliminated_bcs,
            dependencies: locked.dependencies.clone(),
            attestation,
        });
    }

    // Already sorted by `semantic_blake3` because we iterated `lockfile.packages` (BTreeMap).
    let lockfile_path = options.vendor_dir.join("noesis.lock");
    lockfile.save_to_file(&lockfile_path)?;

    let mut manifest = VendorManifest {
        schema: VENDOR_MANIFEST_SCHEMA.to_string(),
        root_name: lockfile.root_name.clone(),
        root_hash: lockfile.root_hash.clone(),
        lock_digest: lockfile.lock_digest.clone(),
        packages: vendored_records,
        signer_pubkey: *options.signer.public_key(),
        manifest_signature: [0u8; 64],
    };
    let sign_msg = manifest.canonical_signing_bytes();
    manifest.manifest_signature = options.signer.sign(&sign_msg);

    let manifest_json = manifest.to_json().to_json_string();
    let manifest_blake3 = blake3_bytes_hex(manifest_json.as_bytes());
    let manifest_path = options.vendor_dir.join("vendor-manifest.json");
    write_file(&manifest_path, manifest_json.as_bytes())?;

    Ok(VendorReport {
        vendor_dir: options.vendor_dir.clone(),
        manifest_path,
        lockfile_path,
        root_name: lockfile.root_name,
        root_hash: lockfile.root_hash,
        lock_digest: lockfile.lock_digest,
        vendored_packages: manifest.packages,
        manifest_blake3,
    })
}

/// Convenience helper loading `noesis.toml` + entry `.noe` from `workspace_dir` and
/// vendoring all transitive dependencies into `options.vendor_dir`.
pub fn vendor_workspace_dir(
    workspace_dir: &Path,
    provider: &dyn PackageProvider,
    options: &VendorOptions,
) -> Result<VendorReport, VendorError> {
    let root = load_workspace_root_unit(workspace_dir)?;
    vendor_workspace(&root, provider, options)
}

// =============================================================================
// 2. Air-Gapped Offline Resolver (`OfflineVendorProvider`, `ResolutionMode::OfflineOnly`)
// =============================================================================

/// Strict air-gapped [`PackageProvider`] serving dependencies **exclusively** from a
/// cryptographically verified `vendor/` directory (ZERO network sockets, ZERO `core`
/// stdlib fallback, ZERO external path reads).
#[derive(Debug, Clone)]
pub struct OfflineVendorProvider {
    mode: ResolutionMode,
    vendor_dir: PathBuf,
    manifest: VendorManifest,
    lockfile: Lockfile,
    units_by_hash: BTreeMap<String, PackageUnit>,
    locked_edges: BTreeMap<(String, String), String>,
    hashes_by_name: BTreeMap<String, Vec<String>>,
}

impl OfflineVendorProvider {
    /// Loads and cryptographically verifies an entire `vendor/` tree against `trust_store`:
    /// 1. Parses `vendor-manifest.json`, verifies `signer_pubkey` is trusted & not revoked,
    ///    and verifies its RFC 8032 Ed25519 signature.
    /// 2. Loads & BLAKE3-verifies `vendor/noesis.lock` and checks `lock_digest` parity.
    /// 3. For every vendored dependency, verifies `attestation.json` Ed25519 signature +
    ///    publisher trust/pinning/revocation + `.noeb` v2 BLAKE3 + `.noe` SHA-256 +
    ///    SLSA reproducible build parity.
    pub fn load(vendor_dir: &Path, trust_store: &KeyTrustStore) -> Result<Self, VendorError> {
        let manifest_path = vendor_dir.join("vendor-manifest.json");
        let manifest_text = fs::read_to_string(&manifest_path).map_err(|e| {
            VendorError::Io(format!("failed to read `{}`: {e}", manifest_path.display()))
        })?;
        let manifest_json =
            parse_json(&manifest_text).map_err(|e| VendorError::InvalidManifest(e.to_string()))?;
        let manifest = VendorManifest::from_json(&manifest_json)?;

        // 1. Verify top-level vendor manifest signer key & Ed25519 signature.
        trust_store.verify_key_only(&manifest.signer_pubkey)?;
        manifest.verify_signature()?;

        // 2. Load & verify `vendor/noesis.lock` BLAKE3 seal & DAG.
        let lockfile_path = vendor_dir.join("noesis.lock");
        let lockfile = Lockfile::load_from_file(&lockfile_path)?;
        if !ct_eq(
            lockfile.lock_digest.as_bytes(),
            manifest.lock_digest.as_bytes(),
        ) {
            return Err(VendorError::IntegrityMismatch(format!(
                "vendor/noesis.lock digest `{}` does not match signed vendor-manifest.json `{}`",
                lockfile.lock_digest, manifest.lock_digest
            )));
        }
        if lockfile.root_hash != manifest.root_hash || lockfile.root_name != manifest.root_name {
            return Err(VendorError::IntegrityMismatch(
                "vendor/noesis.lock root identity disagrees with vendor-manifest.json".into(),
            ));
        }

        // 3. Verify every vendored package directory on disk.
        let mut units_by_hash = BTreeMap::new();
        let mut hashes_by_name: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut seen_hashes = BTreeSet::new();

        for rec in &manifest.packages {
            if !seen_hashes.insert(rec.semantic_blake3.clone()) {
                return Err(VendorError::InvalidManifest(format!(
                    "duplicate vendored package hash `{}` in vendor-manifest.json",
                    rec.semantic_blake3
                )));
            }
            let locked = lockfile.packages.get(&rec.semantic_blake3).ok_or_else(|| {
                VendorError::IntegrityMismatch(format!(
                    "vendored package `{}` ({}) not found in vendor/noesis.lock",
                    rec.name, rec.semantic_blake3
                ))
            })?;

            let pkg_dir = vendor_dir.join(&rec.relative_dir);
            let toml_text = fs::read_to_string(pkg_dir.join("noesis.toml")).map_err(|e| {
                VendorError::Io(format!(
                    "missing vendored manifest `{}/noesis.toml`: {e}",
                    pkg_dir.display()
                ))
            })?;
            let source_noe = fs::read_to_string(pkg_dir.join("module.noe")).map_err(|e| {
                VendorError::Io(format!(
                    "missing vendored source `{}/module.noe`: {e}",
                    pkg_dir.display()
                ))
            })?;
            let noeb_bytes = fs::read(pkg_dir.join("module.noeb")).map_err(|e| {
                VendorError::Io(format!(
                    "missing vendored capsule `{}/module.noeb`: {e}",
                    pkg_dir.display()
                ))
            })?;
            let att_text = fs::read_to_string(pkg_dir.join("attestation.json")).map_err(|e| {
                VendorError::Io(format!(
                    "missing vendored attestation `{}/attestation.json`: {e}",
                    pkg_dir.display()
                ))
            })?;

            // Parse & verify per-package attestation file matches signed vendor-manifest.json.
            let att_json = parse_json(&att_text).map_err(|e| {
                VendorError::InvalidManifest(format!(
                    "invalid `{}/attestation.json`: {e}",
                    rec.relative_dir
                ))
            })?;
            let disk_att = PublishAttestation::from_json(&att_json)?;
            if disk_att != rec.attestation {
                return Err(VendorError::IntegrityMismatch(format!(
                    "`{}/attestation.json` does not match signed vendor-manifest.json",
                    rec.relative_dir
                )));
            }

            // Enforce trust store (trusted, not revoked, package pin) on package publisher!
            trust_store.verify_publisher(&disk_att.name, &disk_att.publisher_pubkey)?;

            // Enforce Ed25519 signature + .noeb BLAKE3 + .noe SHA-256 + SLSA reproducible build!
            let nir = disk_att.verify_capsule(Some(&source_noe), &noeb_bytes)?;
            let actual_noeb_blake3 = blake3_bytes_hex(&noeb_bytes);
            if !ct_eq(actual_noeb_blake3.as_bytes(), rec.noeb_blake3.as_bytes()) {
                return Err(VendorError::IntegrityMismatch(format!(
                    "`{}/module.noeb` BLAKE3 mismatch: expected {}, got {actual_noeb_blake3}",
                    rec.relative_dir, rec.noeb_blake3
                )));
            }
            if nir.structural_hash_hex() != rec.semantic_blake3
                || rec.semantic_blake3 != locked.blake3_hash
            {
                return Err(VendorError::IntegrityMismatch(format!(
                    "semantic BLAKE3 mismatch for vendored package `{}`",
                    rec.name
                )));
            }

            let parsed_manifest = parse_manifest(&toml_text).map_err(|e| {
                VendorError::InvalidManifest(format!(
                    "invalid `{}/noesis.toml`: {e}",
                    rec.relative_dir
                ))
            })?;
            if parsed_manifest.package.name != locked.name {
                return Err(VendorError::IntegrityMismatch(format!(
                    "vendored `{}/noesis.toml` name `{}` disagrees with lockfile `{}`",
                    rec.relative_dir, parsed_manifest.package.name, locked.name
                )));
            }

            // Construct PackageUnit from verified source so `PackageResolver` computes full
            // proof metrics (`eliminated_bounds_checks`) and verifies DAG edges cleanly.
            let unit = PackageUnit::from_source(
                parsed_manifest,
                source_noe,
                format!("vendor:{}", rec.relative_dir),
            );
            units_by_hash.insert(rec.semantic_blake3.clone(), unit);
            hashes_by_name
                .entry(rec.name.clone())
                .or_default()
                .push(rec.semantic_blake3.clone());
        }

        // Ensure EVERY non-root dependency in `vendor/noesis.lock` was actually vendored!
        for (hash, locked) in &lockfile.packages {
            if hash == &lockfile.root_hash {
                continue;
            }
            if !units_by_hash.contains_key(hash) {
                return Err(VendorError::UnvendoredDependency {
                    requester: lockfile.root_name.clone(),
                    dependency: locked.name.clone(),
                    detail: format!(
                        "locked dependency `{}` ({hash}) is missing from vendor-manifest.json",
                        locked.name
                    ),
                });
            }
        }

        // Build deterministic `(requester_name, dep_alias) -> target_hash` lookup from verified lockfile.
        let mut locked_edges = BTreeMap::new();
        for pkg in lockfile.packages.values() {
            for (alias, dep_hash) in &pkg.dependencies {
                locked_edges.insert((pkg.name.clone(), alias.clone()), dep_hash.clone());
            }
        }

        Ok(Self {
            mode: ResolutionMode::OfflineOnly,
            vendor_dir: vendor_dir.to_path_buf(),
            manifest,
            lockfile,
            units_by_hash,
            locked_edges,
            hashes_by_name,
        })
    }

    pub fn mode(&self) -> ResolutionMode {
        self.mode
    }

    pub fn vendor_dir(&self) -> &Path {
        &self.vendor_dir
    }

    pub fn manifest(&self) -> &VendorManifest {
        &self.manifest
    }

    pub fn lockfile(&self) -> &Lockfile {
        &self.lockfile
    }

    pub fn vendored_count(&self) -> usize {
        self.units_by_hash.len()
    }

    pub fn get_by_hash(&self, blake3_hash: &str) -> Option<&PackageUnit> {
        let norm = normalize_blake3_hex(blake3_hash)?;
        self.units_by_hash.get(&norm)
    }
}

impl PackageProvider for OfflineVendorProvider {
    fn resolve_dependency(
        &self,
        requester: &str,
        dep_alias: &str,
        spec: &DependencySpec,
    ) -> Result<PackageUnit, LockError> {
        // 1. Explicit BLAKE3 pin: MUST exist verbatim in `vendor/` (never fall back to network!).
        if let Some(raw_hash) = &spec.blake3 {
            let norm = normalize_blake3_hex(raw_hash).ok_or_else(|| LockError::MissingHash {
                package: dep_alias.to_string(),
            })?;
            if let Some(unit) = self.units_by_hash.get(&norm) {
                return Ok(unit.clone());
            }
            return Err(LockError::MissingPackage {
                requester: requester.to_string(),
                dep_alias: dep_alias.to_string(),
                detail: format!(
                    "OfflineOnly mode: BLAKE3 `{norm}` is not vendored in `{}`",
                    self.vendor_dir.display()
                ),
            });
        }

        // 2. Locked edge lookup from the cryptographically verified `vendor/noesis.lock`.
        if let Some(target_hash) = self
            .locked_edges
            .get(&(requester.to_string(), dep_alias.to_string()))
        {
            if let Some(unit) = self.units_by_hash.get(target_hash) {
                let wanted = spec.effective_package_name(dep_alias);
                if spec.registry.is_some() && unit.manifest.package.name != wanted {
                    return Err(LockError::MissingPackage {
                        requester: requester.to_string(),
                        dep_alias: dep_alias.to_string(),
                        detail: format!(
                            "OfflineOnly mode: vendored package `{}` does not match requested `{wanted}`",
                            unit.manifest.package.name
                        ),
                    });
                }
                return Ok(unit.clone());
            }
        }

        // 3. Unique-name fallback ONLY within already-verified vendored packages (zero network!).
        let pkg_name = spec.effective_package_name(dep_alias);
        if let Some(hashes) = self.hashes_by_name.get(pkg_name) {
            if hashes.len() == 1 {
                if let Some(unit) = self.units_by_hash.get(&hashes[0]) {
                    return Ok(unit.clone());
                }
            }
        }

        Err(LockError::MissingPackage {
            requester: requester.to_string(),
            dep_alias: dep_alias.to_string(),
            detail: format!(
                "OfflineOnly mode: dependency `{dep_alias}` is not vendored in `{}` (network disabled)",
                self.vendor_dir.display()
            ),
        })
    }
}

// =============================================================================
// 3. Air-Gapped Offline Verification & Compilation (`verify_vendored_offline`)
// =============================================================================

/// Verifies a `vendor/` directory and compiles the complete workspace (`root` + every
/// transitive dependency in topological `build_order`) in strict [`ResolutionMode::OfflineOnly`]
/// mode with **ZERO network access**.
///
/// Fails cleanly if:
/// - `vendor-manifest.json` or any package attestation fails Ed25519 verification or key trust/revocation,
/// - any file (`noesis.lock`, `module.noeb`, `module.noe`, `attestation.json`) was tampered by 1 byte,
/// - `root` (or any transitive package) references ANY unvendored dependency.
pub fn verify_vendored_offline(
    root: &PackageUnit,
    vendor_dir: &Path,
    trust_store: &KeyTrustStore,
    build_options: &LlvmBuildOptions,
    cache_dir: Option<&Path>,
) -> Result<OfflineBuildReport, VendorError> {
    let offline = OfflineVendorProvider::load(vendor_dir, trust_store)?;

    // Resolve strictly offline (ZERO network access, ZERO external path/core fallback!).
    let resolved_lockfile = PackageResolver::resolve(root, &offline)?;

    // Compile every module in deterministic topological order through `QueryDb`.
    let mut db = match cache_dir {
        Some(dir) => {
            QueryDb::with_disk_cache(dir).map_err(|e| VendorError::BuildFailed(e.to_string()))?
        }
        None => QueryDb::new(),
    }
    .with_build_options(build_options.clone())
    .with_isolated_symbol_prefixes(true);

    let mut module_keys = Vec::with_capacity(resolved_lockfile.build_order.len());
    for hash in &resolved_lockfile.build_order {
        let locked = resolved_lockfile
            .packages
            .get(hash)
            .ok_or_else(|| VendorError::IntegrityMismatch(format!("missing locked `{hash}`")))?;
        let unit_source = if hash == &resolved_lockfile.root_hash {
            root.source.clone()
        } else {
            offline
                .get_by_hash(hash)
                .ok_or_else(|| VendorError::UnvendoredDependency {
                    requester: resolved_lockfile.root_name.clone(),
                    dependency: locked.name.clone(),
                    detail: format!("OfflineOnly mode: missing vendored unit `{hash}`"),
                })?
                .source
                .clone()
        };
        let mod_id = format!("{}@{}", locked.name, &hash[..12]);
        db.set_module_source(&mod_id, unit_source);
        module_keys.push((mod_id, hash.clone()));
    }

    let mut compiled_artifacts = BTreeMap::new();
    let mut total_eliminated_bcs = 0usize;
    let mut all_zero_unsafe = true;

    for (mod_id, hash) in module_keys {
        let art = db
            .compile_obj(&mod_id)
            .map_err(|e| VendorError::BuildFailed(e.to_string()))?;
        if art.semantic_hash != hash {
            return Err(VendorError::IntegrityMismatch(format!(
                "compiled `{mod_id}` semantic hash `{}` diverged from locked `{hash}`",
                art.semantic_hash
            )));
        }
        total_eliminated_bcs += art.eliminated_bounds_checks;
        all_zero_unsafe &= art.zero_unsafe;
        compiled_artifacts.insert(mod_id, art);
    }

    Ok(OfflineBuildReport {
        mode: ResolutionMode::OfflineOnly,
        lockfile: resolved_lockfile,
        verified_packages: offline.vendored_count(),
        compiled_artifacts,
        total_eliminated_bcs,
        all_zero_unsafe,
    })
}

/// Convenience helper loading the root workspace from `workspace_dir` and running
/// [`verify_vendored_offline`].
pub fn verify_vendored_workspace_dir_offline(
    workspace_dir: &Path,
    vendor_dir: &Path,
    trust_store: &KeyTrustStore,
    build_options: &LlvmBuildOptions,
    cache_dir: Option<&Path>,
) -> Result<OfflineBuildReport, VendorError> {
    let root = load_workspace_root_unit(workspace_dir)?;
    verify_vendored_offline(&root, vendor_dir, trust_store, build_options, cache_dir)
}

// =============================================================================
// Internal Helpers
// =============================================================================

fn load_workspace_root_unit(workspace_dir: &Path) -> Result<PackageUnit, VendorError> {
    let manifest_path = workspace_dir.join("noesis.toml");
    let manifest = NoesisManifest::load_from_file(&manifest_path).map_err(LockError::from)?;
    let entry_path = workspace_dir.join(&manifest.package.entry);
    let source = fs::read_to_string(&entry_path).map_err(|e| {
        VendorError::Io(format!(
            "failed to read workspace entry `{}`: {e}",
            entry_path.display()
        ))
    })?;
    Ok(PackageUnit::from_source(
        manifest,
        source,
        format!("path:{}", workspace_dir.display()),
    ))
}

fn sanitize_dir_segment(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("pkg");
    }
    out
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), VendorError> {
    fs::write(path, bytes)
        .map_err(|e| VendorError::Io(format!("failed to write `{}`: {e}", path.display())))
}

fn push_lp(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn req_str(val: &JsonValue, key: &str) -> Result<String, VendorError> {
    val.get(key)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .ok_or_else(|| VendorError::InvalidManifest(format!("missing string field `{key}`")))
}
