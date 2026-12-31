//! BLAKE3 Content-Addressed Module Graph, Deterministic Package Manager (`noesis.lock`),
//! Content-Addressed Artifact Cache, and AI-Agent Semantic Signature & Contract Index.
//!
//! Built with **zero external Cargo dependencies** and `#![forbid(unsafe_code)]`:
//! - [`manifest`]: Strict zero-dependency `noesis.toml` parser, validator, and serializer
//!   (`[package]`, `[dependencies]` pinned by BLAKE3 hash / path / registry, `[trusted]`
//!   allowlist integrating with [`crate::sys::frontend::TrustedPolicy`], `[build]` settings).
//! - [`lockfile`]: Deterministic `noesis.lock` content-addressed lockfile, canonical DAG
//!   resolver, Kahn topological build ordering, 3-color DFS cycle detection, diamond
//!   deduplication, zero-collision multi-version symbol isolation (`noesis_<name>_<hash12>`),
//!   and BLAKE3-256 tamper detection ([`LockError::IntegrityMismatch`]).
//! - [`cache`]: Local disk & remote-protocol (`NCA1` / HTTP/1.1) content-addressed artifact
//!   cache ([`ContentCache`]) storing `.noeb` v2 + emitted `.ll` + compiled `.o`/`.so`/`.a`
//!   keyed by `BLAKE3(canonical_nir_hash || target || crate_type || opt_flags)` with
//!   cryptographic read verification & transparent corruption recovery.
//! - [`semantic_index`]: AI-Agent semantic signature & Hoare-contract index ([`SemanticIndex`])
//!   across verified `.noe`/`.noeb` capsules and all 9 embedded `noesis::core` stdlib modules
//!   with structured [`SignatureQuery`] filtering and strict RFC 8259 JSON export.

#![forbid(unsafe_code)]

pub mod cache;
pub mod lockfile;
pub mod manifest;
pub mod semantic_index;

pub use cache::{
    cache_disabled_by_env, default_cache_dir, ArtifactKey, BuildCacheResult, CacheError,
    CacheStats, CachedArtifact, ContentCache, HttpRemoteCacheClient, InMemoryRemoteCache,
    RemoteCacheClient, RemoteCacheEnvelope, REMOTE_ENVELOPE_MAGIC,
};
pub use lockfile::{
    compute_module_identity, content_symbol_prefix, ComputedModuleIdentity, FsPackageProvider,
    LockError, LockedPackage, Lockfile, MemoryPackageRegistry, PackageProvider, PackageResolver,
    PackageUnit, LOCKFILE_VERSION,
};
pub use manifest::{
    is_valid_blake3_hex, is_valid_pkg_name, normalize_blake3_hex, parse_manifest, BuildProfile,
    BuildSettings, DependencySpec, ManifestError, NoesisManifest, PackageMeta, TrustedGrantSpec,
    TrustedSection,
};
pub use semantic_index::{
    compute_signature_hash, format_signature, normalize_type_str, IndexError, IndexedFunction,
    IndexedModule, SemanticIndex, SignatureQuery,
};

use crate::nir::{decode_noeb_v2, lower_n2_module, lower_source_to_nir};
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Computes the canonical 64-hex BLAKE3-256 semantic NIR hash of a verified `!N2` `.noe` module
/// via `parse_sys_noe` -> `verify_sys_module` -> `lower_n2_module` -> `NirModule::structural_hash_hex()`.
///
/// Invariant to comments, indentation, blank lines, and token spacing.
pub fn semantic_hash_n2_source(src: &str) -> Result<String, String> {
    let sys_mod = parse_sys_noe(src).map_err(|e| e.to_string())?;
    verify_sys_module(&sys_mod).map_err(|e| e.to_string())?;
    let nir = lower_n2_module(&sys_mod)?;
    Ok(nir.structural_hash_hex())
}

/// Computes the canonical 64-hex BLAKE3-256 semantic NIR hash of either `!N1` or `!N2` `.noe` source.
pub fn semantic_hash_source(src: &str) -> Result<String, String> {
    let nir = lower_source_to_nir(src)?;
    Ok(nir.structural_hash_hex())
}

/// Decodes, integrity-verifies, and returns the canonical 64-hex BLAKE3-256 semantic NIR hash
/// of a `.noeb` v2 binary capsule.
pub fn semantic_hash_noeb_v2(bytes: &[u8]) -> Result<String, String> {
    let nir = decode_noeb_v2(bytes).map_err(|e| e.to_string())?;
    Ok(nir.structural_hash_hex())
}
