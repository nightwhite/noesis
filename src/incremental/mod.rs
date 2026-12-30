//! Demand-Driven Incremental Compilation Engine, Signed Content-Addressed Package Registry,
//! and Air-Gapped Offline Dependency Vendoring (`noesis vendor`).
//!
//! Built with **zero external Cargo dependencies** and `#![forbid(unsafe_code)]`:
//! - [`query_db`]: Salsa-inspired demand-driven query database ([`QueryDb`]) tracking
//!   `parse_module -> verify_module -> lower_nir -> semantic_hash -> compile_obj` with
//!   monotonic [`Revision`] numbers, fine-grained dependency edges, **early-cutoff
//!   invalidation**, per-function & per-module BLAKE3 semantic fingerprints, and
//!   cross-process persistent caching via [`crate::lockpkg::ContentCache`].
//! - [`registry`]: Live loopback HTTP/1.1 content-addressed package registry server
//!   ([`SignedRegistryServer`]) and keep-alive client ([`RegistryClient`]) over
//!   [`crate::net_std`] with RFC 8032 Ed25519 signature verification via
//!   [`crate::sec_std::crypto`], SLSA-style reproducible build attestations
//!   ([`PublishAttestation`]), key pinning & revocation ([`KeyTrustStore`]), and
//!   1-byte tamper rejection on both publish and fetch.
//! - [`vendor`]: Air-gapped offline dependency vendoring ([`vendor_workspace`],
//!   [`OfflineVendorProvider`], [`verify_vendored_offline`]) exporting a deterministic
//!   `vendor/` tree + Ed25519-signed `vendor-manifest.json` + BLAKE3-sealed `noesis.lock`
//!   and compiling workspaces in strict [`ResolutionMode::OfflineOnly`] mode with zero
//!   network access.

#![forbid(unsafe_code)]

pub mod query_db;
pub mod registry;
pub mod vendor;

pub use query_db::{
    compute_function_semantic_hash, compute_module_fingerprint, normalize_source_for_early_cutoff,
    CompiledModuleArtifact, ModuleFingerprint, ParsedAst, QueryDb, QueryError, QueryKey,
    QueryStats, Revision, VerifiedModule, WorkspaceBuildReport,
};
pub use registry::{
    blake3_bytes_hex, decode_hex, decode_hex_fixed, encode_hex, source_sha256_hex, KeyTrustStore,
    PublishAttestation, PublishReceipt, PublishedCapsule, RegistryClient, RegistryError,
    RegistryIndexEntry, RegistryPackageProvider, SignedRegistryServer, DEFAULT_COMPILER_VERSION,
};
pub use vendor::{
    vendor_workspace, vendor_workspace_dir, verify_vendored_offline,
    verify_vendored_workspace_dir_offline, OfflineBuildReport, OfflineVendorProvider,
    ResolutionMode, VendorError, VendorManifest, VendorOptions, VendorReport,
    VendoredPackageRecord, VENDOR_MANIFEST_SCHEMA,
};
