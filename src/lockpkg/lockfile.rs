//! Deterministic `noesis.lock` Content-Addressed Lockfile & Canonical Module DAG Resolver.
//!
//! Eliminates semver dependency hell and global C-ABI symbol collisions by keying
//! every resolved module node by its **canonical 64-hex BLAKE3-256 NIR structural hash**
//! (`lower_n2_module` + [`NirModule::structural_hash_hex`]):
//! - **Semantic invariance**: Comments, indentation, and blank-line formatting changes
//!   produce the exact same BLAKE3-256 hash and never invalidate the lockfile.
//! - **Zero-collision multi-version coexistence**: Two dependencies requiring different
//!   implementations of `hash_util` resolve cleanly to two distinct content-addressed
//!   nodes with isolated symbol prefixes (`noesis_<name>_<hash12>`).
//! - **Exact diamond deduplication**: Identical semantic modules reached through
//!   multiple paths collapse into a single locked node.
//! - **Cycle & tamper detection**: 3-color DFS detects dependency cycles with full
//!   traces; Kahn's algorithm produces a bit-deterministic topological `build_order`;
//!   a BLAKE3-256 `lock_digest` integrity seal detects any 1-byte lockfile tampering
//!   via [`LockError::IntegrityMismatch`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::core_lib::get_core_module;
use crate::is_sys_dialect;
use crate::lockpkg::manifest::{
    collect_logical_lines, format_toml_key, format_toml_string, format_toml_string_array,
    normalize_blake3_hex, parse_toml_value, split_key_value, DependencySpec, ManifestError,
    NoesisManifest, TomlValue,
};
use crate::nir::{
    blake3_256, decode_noeb_v2, digest_to_hex, lower_n2_module, lower_source_to_nir, NirModule,
};
use crate::sys::frontend::{enforce_app_iron_law, TrustedPolicy};
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Lockfile format schema version.
pub const LOCKFILE_VERSION: u32 = 1;

/// Structured error returned during dependency resolution, lockfile parsing,
/// cycle detection, or cryptographic integrity verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockError {
    /// Syntax or schema error while parsing `noesis.lock`.
    Parse { line: usize, message: String },
    /// Required dependency could not be located in any configured provider/registry.
    MissingPackage {
        requester: String,
        dep_alias: String,
        detail: String,
    },
    /// Required BLAKE3-256 content hash was missing or empty.
    MissingHash { package: String },
    /// Dependency graph contains a cycle (`a -> b -> a`).
    CycleDetected { cycle: Vec<String> },
    /// Cryptographic BLAKE3-256 integrity failure (pinned hash mismatch, tampered
    /// `noesis.lock` digest, or modified module source vs locked digest).
    IntegrityMismatch {
        package: String,
        expected_hash: String,
        actual_hash: String,
        reason: String,
    },
    /// Module failed parsing, iron-law checking, formal verification, or NIR lowering.
    VerificationFailed { package: String, message: String },
    /// Underlying `noesis.toml` manifest error.
    Manifest(ManifestError),
    /// Filesystem I/O failure.
    Io(String),
}

impl fmt::Display for LockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse { line, message } => {
                write!(f, "noesis.lock parse error on line {line}: {message}")
            }
            Self::MissingPackage {
                requester,
                dep_alias,
                detail,
            } => write!(
                f,
                "missing dependency `{dep_alias}` required by `{requester}`: {detail}"
            ),
            Self::MissingHash { package } => {
                write!(f, "missing BLAKE3-256 hash for package `{package}`")
            }
            Self::CycleDetected { cycle } => {
                write!(f, "dependency cycle detected: {}", cycle.join(" -> "))
            }
            Self::IntegrityMismatch {
                package,
                expected_hash,
                actual_hash,
                reason,
            } => write!(
                f,
                "BLAKE3-256 integrity mismatch for `{package}` ({reason}): expected {expected_hash}, got {actual_hash}"
            ),
            Self::VerificationFailed { package, message } => {
                write!(f, "module verification failed for `{package}`: {message}")
            }
            Self::Manifest(e) => write!(f, "{e}"),
            Self::Io(msg) => write!(f, "lockfile I/O error: {msg}"),
        }
    }
}

impl std::error::Error for LockError {}

impl From<ManifestError> for LockError {
    fn from(value: ManifestError) -> Self {
        Self::Manifest(value)
    }
}

/// Computes a collision-free C-ABI / LLVM symbol prefix for a content-addressed package:
/// `noesis_<sanitized_name>_<hash[..12]>`.
pub fn content_symbol_prefix(pkg_name: &str, blake3_hash: &str) -> String {
    let mut sanitized = String::with_capacity(pkg_name.len());
    for ch in pkg_name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            sanitized.push(ch.to_ascii_lowercase());
        } else {
            sanitized.push('_');
        }
    }
    if sanitized.is_empty() {
        sanitized.push_str("pkg");
    }
    let short_hash = if blake3_hash.len() >= 12 {
        &blake3_hash[..12]
    } else {
        blake3_hash
    };
    format!("noesis_{sanitized}_{short_hash}")
}

/// Verified semantic identity extracted from a `.noe` source or `.noeb` v2 binary capsule.
#[derive(Debug, Clone)]
pub struct ComputedModuleIdentity {
    pub nir: NirModule,
    pub blake3_hash: String,
    pub exports: Vec<String>,
    pub eliminated_bounds_checks: usize,
    pub zero_unsafe: bool,
    pub zero_trusted: bool,
}

/// Parses, formally verifies (`!N2`), lowers to canonical [`NirModule`], and computes
/// the semantic BLAKE3-256 hash (`NirModule::structural_hash_hex()`) of a package unit.
pub fn compute_module_identity(
    pkg_name: &str,
    source: &str,
    noeb_v2: Option<&[u8]>,
    trusted_policy: &TrustedPolicy,
) -> Result<ComputedModuleIdentity, LockError> {
    if let Some(bytes) = noeb_v2 {
        let nir = decode_noeb_v2(bytes).map_err(|e| LockError::VerificationFailed {
            package: pkg_name.to_string(),
            message: e.to_string(),
        })?;
        let blake3_hash = nir.structural_hash_hex();
        let mut exports: Vec<String> = nir.functions.iter().map(|f| f.name.clone()).collect();
        exports.sort();
        exports.dedup();
        return Ok(ComputedModuleIdentity {
            nir,
            blake3_hash,
            exports,
            eliminated_bounds_checks: 0,
            zero_unsafe: true,
            zero_trusted: true,
        });
    }

    if is_sys_dialect(source) {
        let zero_trusted = match enforce_app_iron_law(pkg_name, source) {
            Ok(()) => true,
            Err(err) => {
                if matches!(trusted_policy, TrustedPolicy::ForbidAll) {
                    return Err(LockError::VerificationFailed {
                        package: pkg_name.to_string(),
                        message: format!("iron-law violation: {err}"),
                    });
                }
                false
            }
        };
        let sys_mod = parse_sys_noe(source).map_err(|e| LockError::VerificationFailed {
            package: pkg_name.to_string(),
            message: e.to_string(),
        })?;
        let cert = verify_sys_module(&sys_mod).map_err(|e| LockError::VerificationFailed {
            package: pkg_name.to_string(),
            message: e.to_string(),
        })?;
        let nir = lower_n2_module(&sys_mod).map_err(|e| LockError::VerificationFailed {
            package: pkg_name.to_string(),
            message: e,
        })?;
        let blake3_hash = nir.structural_hash_hex();
        let mut exports: Vec<String> = nir.functions.iter().map(|f| f.name.clone()).collect();
        exports.sort();
        exports.dedup();
        return Ok(ComputedModuleIdentity {
            nir,
            blake3_hash,
            exports,
            eliminated_bounds_checks: cert.total_eliminated_bounds_checks(),
            zero_unsafe: true,
            zero_trusted,
        });
    }

    let nir = lower_source_to_nir(source).map_err(|e| LockError::VerificationFailed {
        package: pkg_name.to_string(),
        message: e,
    })?;
    let blake3_hash = nir.structural_hash_hex();
    let mut exports: Vec<String> = nir.functions.iter().map(|f| f.name.clone()).collect();
    exports.sort();
    exports.dedup();
    Ok(ComputedModuleIdentity {
        nir,
        blake3_hash,
        exports,
        eliminated_bounds_checks: 0,
        zero_unsafe: true,
        zero_trusted: true,
    })
}

/// A resolvable package unit combining its `noesis.toml` manifest and `.noe` / `.noeb` payload.
#[derive(Debug, Clone)]
pub struct PackageUnit {
    pub manifest: NoesisManifest,
    pub source: String,
    pub source_origin: String,
    pub noeb_v2: Option<Vec<u8>>,
}

impl PackageUnit {
    /// Creates a package unit from an explicit manifest and `.noe` source text.
    pub fn from_source(
        manifest: NoesisManifest,
        source: impl Into<String>,
        source_origin: impl Into<String>,
    ) -> Self {
        Self {
            manifest,
            source: source.into(),
            source_origin: source_origin.into(),
            noeb_v2: None,
        }
    }

    /// Creates a leaf package unit with a synthetic manifest and `.noe` source text.
    pub fn standalone(
        name: impl Into<String>,
        source: impl Into<String>,
        source_origin: impl Into<String>,
    ) -> Self {
        Self {
            manifest: NoesisManifest::new(name),
            source: source.into(),
            source_origin: source_origin.into(),
            noeb_v2: None,
        }
    }

    /// Creates a package unit backed by a precompiled `.noeb` v2 binary capsule.
    pub fn from_noeb_v2(
        manifest: NoesisManifest,
        noeb_v2: Vec<u8>,
        source_origin: impl Into<String>,
    ) -> Self {
        Self {
            manifest,
            source: String::new(),
            source_origin: source_origin.into(),
            noeb_v2: Some(noeb_v2),
        }
    }
}

/// Source abstraction supplying candidate packages during content-addressed DAG resolution.
pub trait PackageProvider {
    fn resolve_dependency(
        &self,
        requester: &str,
        dep_alias: &str,
        spec: &DependencySpec,
    ) -> Result<PackageUnit, LockError>;
}

/// Deterministic in-memory content-addressed package registry supporting lookups by:
/// 1. Exact canonical BLAKE3-256 semantic hash (`blake3 = "..."`),
/// 2. Local virtual path (`path = "..."`),
/// 3. Named registry + package name (`registry = "..."`), including automatic built-in
///    resolution of all 9 embedded `noesis::core` stdlib modules (`registry = "core"`).
#[derive(Debug, Clone, Default)]
pub struct MemoryPackageRegistry {
    by_hash: BTreeMap<String, PackageUnit>,
    by_path: BTreeMap<String, PackageUnit>,
    by_registry_name: BTreeMap<(String, String), PackageUnit>,
    enable_core_stdlib: bool,
}

impl MemoryPackageRegistry {
    /// Creates an empty registry with built-in `registry = "core"` resolution enabled.
    pub fn new() -> Self {
        Self {
            by_hash: BTreeMap::new(),
            by_path: BTreeMap::new(),
            by_registry_name: BTreeMap::new(),
            enable_core_stdlib: true,
        }
    }

    /// Disables or enables built-in `noesis::core` resolution for `registry = "core"`.
    pub fn with_core_stdlib(mut self, enabled: bool) -> Self {
        self.enable_core_stdlib = enabled;
        self
    }

    /// Verifies and registers a standalone `.noe` module by its canonical BLAKE3-256 hash,
    /// returning the computed 64-hex semantic hash.
    pub fn register_source(
        &mut self,
        name: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<String, LockError> {
        let pkg_name = name.into();
        let src = source.into();
        let ident = compute_module_identity(&pkg_name, &src, None, &TrustedPolicy::ForbidAll)?;
        let hash = ident.blake3_hash;
        let unit = PackageUnit::standalone(pkg_name, src, format!("blake3:{hash}"));
        self.by_hash.insert(hash.clone(), unit);
        Ok(hash)
    }

    /// Verifies and registers a complete [`PackageUnit`] by its canonical BLAKE3-256 hash,
    /// returning the computed 64-hex semantic hash.
    pub fn register_unit(&mut self, unit: PackageUnit) -> Result<String, LockError> {
        let ident = compute_module_identity(
            &unit.manifest.package.name,
            &unit.source,
            unit.noeb_v2.as_deref(),
            &unit.manifest.to_trusted_policy(),
        )?;
        let hash = ident.blake3_hash;
        self.by_hash.insert(hash.clone(), unit);
        Ok(hash)
    }

    /// Registers a [`PackageUnit`] at a virtual path (and also indexes it by canonical BLAKE3 hash).
    pub fn register_path(
        &mut self,
        path: impl Into<String>,
        unit: PackageUnit,
    ) -> Result<String, LockError> {
        let path_key = path.into();
        let hash = self.register_unit(unit.clone())?;
        self.by_path.insert(path_key, unit);
        Ok(hash)
    }

    /// Registers a [`PackageUnit`] under `(registry_name, package_name)` and by canonical BLAKE3 hash.
    pub fn register_in_registry(
        &mut self,
        registry: impl Into<String>,
        unit: PackageUnit,
    ) -> Result<String, LockError> {
        let reg = registry.into();
        let pkg_name = unit.manifest.package.name.clone();
        let hash = self.register_unit(unit.clone())?;
        self.by_registry_name.insert((reg, pkg_name), unit);
        Ok(hash)
    }

    /// Returns a registered [`PackageUnit`] by canonical BLAKE3-256 hash.
    pub fn get_by_hash(&self, hash: &str) -> Option<&PackageUnit> {
        let norm = normalize_blake3_hex(hash)?;
        self.by_hash.get(&norm)
    }

    /// Returns the map of `blake3_hash -> source` for all registered units.
    pub fn sources_by_hash(&self) -> BTreeMap<String, String> {
        self.by_hash
            .iter()
            .map(|(h, u)| (h.clone(), u.source.clone()))
            .collect()
    }
}

impl PackageProvider for MemoryPackageRegistry {
    fn resolve_dependency(
        &self,
        requester: &str,
        dep_alias: &str,
        spec: &DependencySpec,
    ) -> Result<PackageUnit, LockError> {
        // 1. Local path lookup (if specified)
        if let Some(path) = &spec.path {
            if let Some(unit) = self.by_path.get(path) {
                return Ok(unit.clone());
            }
            return Err(LockError::MissingPackage {
                requester: requester.to_string(),
                dep_alias: dep_alias.to_string(),
                detail: format!("path `{path}` not registered in MemoryPackageRegistry"),
            });
        }

        // 2. Exact BLAKE3 hash lookup (true content addressing — takes precedence over registry names!)
        if let Some(hash) = &spec.blake3 {
            let norm = normalize_blake3_hex(hash).ok_or_else(|| LockError::MissingHash {
                package: dep_alias.to_string(),
            })?;
            if let Some(unit) = self.by_hash.get(&norm) {
                return Ok(unit.clone());
            }
            // Fall through to core stdlib or registry lookup if `registry` is also set
            if spec.registry.is_none() {
                return Err(LockError::MissingPackage {
                    requester: requester.to_string(),
                    dep_alias: dep_alias.to_string(),
                    detail: format!("no module found with BLAKE3-256 hash `{norm}`"),
                });
            }
        }

        // 3. Registry lookup (including built-in `registry = "core"`)
        if let Some(reg) = &spec.registry {
            let pkg_name = spec.effective_package_name(dep_alias);
            if let Some(unit) = self
                .by_registry_name
                .get(&(reg.clone(), pkg_name.to_string()))
            {
                return Ok(unit.clone());
            }
            if self.enable_core_stdlib && reg == "core" {
                if let Some(core_info) = get_core_module(pkg_name) {
                    let mut manifest = NoesisManifest::new(core_info.name);
                    manifest.package.description = Some(core_info.summary.to_string());
                    manifest.package.entry = core_info.file_path.to_string();
                    return Ok(PackageUnit::from_source(
                        manifest,
                        core_info.source,
                        format!("core:{}", core_info.name),
                    ));
                }
            }
            return Err(LockError::MissingPackage {
                requester: requester.to_string(),
                dep_alias: dep_alias.to_string(),
                detail: format!("package `{pkg_name}` not found in registry `{reg}`"),
            });
        }

        Err(LockError::MissingHash {
            package: dep_alias.to_string(),
        })
    }
}

/// Filesystem-backed package provider resolving local `path` dependencies relative to
/// a workspace root, with optional fallback to a [`MemoryPackageRegistry`] and `core` stdlib.
#[derive(Debug, Clone)]
pub struct FsPackageProvider {
    root_dir: PathBuf,
    fallback: MemoryPackageRegistry,
}

impl FsPackageProvider {
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
            fallback: MemoryPackageRegistry::new(),
        }
    }

    pub fn with_fallback(mut self, fallback: MemoryPackageRegistry) -> Self {
        self.fallback = fallback;
        self
    }

    /// Loads a package directory (containing `noesis.toml` + entry `.noe`) or a direct `.noe` file.
    pub fn load_path_unit(
        &self,
        dep_alias: &str,
        rel_or_abs: &str,
    ) -> Result<PackageUnit, LockError> {
        let candidate = {
            let p = Path::new(rel_or_abs);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.root_dir.join(p)
            }
        };

        if candidate.is_dir() {
            let manifest_path = candidate.join("noesis.toml");
            let manifest = NoesisManifest::load_from_file(&manifest_path)?;
            let entry_path = candidate.join(&manifest.package.entry);
            let source = fs::read_to_string(&entry_path).map_err(|e| {
                LockError::Io(format!(
                    "failed to read entry `{}` for package `{}`: {e}",
                    entry_path.display(),
                    manifest.package.name
                ))
            })?;
            return Ok(PackageUnit::from_source(
                manifest,
                source,
                format!("path:{rel_or_abs}"),
            ));
        }

        if candidate.is_file() {
            let source = fs::read_to_string(&candidate).map_err(|e| {
                LockError::Io(format!(
                    "failed to read module `{}`: {e}",
                    candidate.display()
                ))
            })?;
            let stem = candidate
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(dep_alias);
            let mut manifest = NoesisManifest::new(stem);
            manifest.package.entry = rel_or_abs.to_string();
            return Ok(PackageUnit::from_source(
                manifest,
                source,
                format!("path:{rel_or_abs}"),
            ));
        }

        Err(LockError::MissingPackage {
            requester: self.root_dir.display().to_string(),
            dep_alias: dep_alias.to_string(),
            detail: format!("filesystem path `{}` does not exist", candidate.display()),
        })
    }
}

impl PackageProvider for FsPackageProvider {
    fn resolve_dependency(
        &self,
        requester: &str,
        dep_alias: &str,
        spec: &DependencySpec,
    ) -> Result<PackageUnit, LockError> {
        if let Some(path) = &spec.path {
            return self.load_path_unit(dep_alias, path);
        }
        self.fallback.resolve_dependency(requester, dep_alias, spec)
    }
}

/// A single content-addressed, formally verified node in `noesis.lock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockedPackage {
    pub name: String,
    pub version: String,
    pub blake3_hash: String,
    pub symbol_prefix: String,
    pub source: String,
    pub exports: Vec<String>,
    pub eliminated_bounds_checks: usize,
    pub zero_unsafe: bool,
    /// Map from local dependency alias in this package's `noesis.toml` -> target `blake3_hash`.
    pub dependencies: BTreeMap<String, String>,
}

/// Deterministic, tamper-evident content-addressed `noesis.lock` lockfile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lockfile {
    pub lock_version: u32,
    pub root_name: String,
    pub root_hash: String,
    /// All resolved packages keyed and sorted canonically by 64-hex `blake3_hash`.
    pub packages: BTreeMap<String, LockedPackage>,
    /// Deterministic topological build order (dependencies strictly before dependents).
    pub build_order: Vec<String>,
    /// Cryptographic BLAKE3-256 integrity seal over the canonical lockfile body.
    pub lock_digest: String,
}

impl Lockfile {
    /// Computes the canonical BLAKE3-256 tamper-detection seal over all fields of this lockfile
    /// (excluding `lock_digest` itself).
    pub fn compute_digest(&self) -> String {
        let canonical = self.render_body_without_digest();
        let mut tagged = Vec::with_capacity(canonical.len() + 24);
        tagged.extend_from_slice(b"noesis-lock-v1\0");
        tagged.extend_from_slice(canonical.as_bytes());
        digest_to_hex(&blake3_256(&tagged))
    }

    /// Serializes this lockfile into canonical, deterministic `noesis.lock` format.
    pub fn to_lock_string(&self) -> String {
        let mut out = String::with_capacity(512 + self.packages.len() * 256);
        out.push_str("# Auto-generated by noesis lockpkg — DO NOT EDIT MANUALLY\n");
        out.push_str("# Content-addressed by canonical NIR BLAKE3-256 structural hash.\n\n");
        out.push_str(&self.render_body_without_digest());
        out.push_str(&format!(
            "\nlock_digest = {}\n",
            format_toml_string(&self.lock_digest)
        ));
        out
    }

    fn render_body_without_digest(&self) -> String {
        let mut out = String::with_capacity(512 + self.packages.len() * 256);
        out.push_str(&format!("lock_version = {}\n", self.lock_version));
        out.push_str(&format!(
            "root_name = {}\n",
            format_toml_string(&self.root_name)
        ));
        out.push_str(&format!(
            "root_hash = {}\n",
            format_toml_string(&self.root_hash)
        ));
        out.push_str(&format!(
            "build_order = {}\n",
            format_toml_string_array(&self.build_order)
        ));

        for pkg in self.packages.values() {
            out.push_str("\n[[package]]\n");
            out.push_str(&format!("name = {}\n", format_toml_string(&pkg.name)));
            out.push_str(&format!("version = {}\n", format_toml_string(&pkg.version)));
            out.push_str(&format!(
                "blake3 = {}\n",
                format_toml_string(&pkg.blake3_hash)
            ));
            out.push_str(&format!(
                "symbol_prefix = {}\n",
                format_toml_string(&pkg.symbol_prefix)
            ));
            out.push_str(&format!("source = {}\n", format_toml_string(&pkg.source)));
            out.push_str(&format!(
                "exports = {}\n",
                format_toml_string_array(&pkg.exports)
            ));
            out.push_str(&format!(
                "eliminated_bounds_checks = {}\n",
                pkg.eliminated_bounds_checks
            ));
            out.push_str(&format!("zero_unsafe = {}\n", pkg.zero_unsafe));

            if !pkg.dependencies.is_empty() {
                let pairs: Vec<String> = pkg
                    .dependencies
                    .iter()
                    .map(|(alias, hash)| {
                        format!("{} = {}", format_toml_key(alias), format_toml_string(hash))
                    })
                    .collect();
                out.push_str(&format!("dependencies = {{ {} }}\n", pairs.join(", ")));
            } else {
                out.push_str("dependencies = {}\n");
            }
        }
        out
    }

    /// Parses a `noesis.lock` document and performs strict structural, DAG, and
    /// cryptographic BLAKE3-256 tamper verification.
    pub fn parse(input: &str) -> Result<Self, LockError> {
        let logical = collect_logical_lines(input).map_err(|e| LockError::Parse {
            line: e.line.unwrap_or(1),
            message: e.message,
        })?;

        let mut lock_version: Option<u32> = None;
        let mut root_name: Option<String> = None;
        let mut root_hash: Option<String> = None;
        let mut build_order: Option<Vec<String>> = None;
        let mut lock_digest: Option<String> = None;

        let mut raw_packages: Vec<PartialLockedPackage> = Vec::new();
        let mut in_package = false;

        for (line_no, line) in logical {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "[[package]]" {
                raw_packages.push(PartialLockedPackage::default());
                in_package = true;
                continue;
            }
            if trimmed.starts_with('[') {
                return Err(LockError::Parse {
                    line: line_no,
                    message: format!("unexpected section header `{trimmed}` in noesis.lock"),
                });
            }

            let (key, val_str) =
                split_key_value(trimmed, line_no).map_err(|e| LockError::Parse {
                    line: line_no,
                    message: e.message,
                })?;
            let val = parse_toml_value(val_str, line_no).map_err(|e| LockError::Parse {
                line: line_no,
                message: e.message,
            })?;

            if !in_package {
                match key.as_str() {
                    "lock_version" => match val {
                        TomlValue::Int(v) => lock_version = Some(v as u32),
                        _ => {
                            return Err(LockError::Parse {
                                line: line_no,
                                message: "lock_version must be an integer".to_string(),
                            })
                        }
                    },
                    "root_name" => root_name = Some(lock_expect_str(&val, "root_name", line_no)?),
                    "root_hash" => {
                        let s = lock_expect_str(&val, "root_hash", line_no)?;
                        let norm =
                            normalize_blake3_hex(&s).ok_or_else(|| LockError::MissingHash {
                                package: "<root>".to_string(),
                            })?;
                        root_hash = Some(norm);
                    }
                    "build_order" => {
                        build_order = Some(lock_expect_str_vec(&val, "build_order", line_no)?);
                    }
                    "lock_digest" => {
                        let s = lock_expect_str(&val, "lock_digest", line_no)?;
                        let norm = normalize_blake3_hex(&s).ok_or_else(|| {
                            LockError::IntegrityMismatch {
                                package: "noesis.lock".to_string(),
                                expected_hash: "<valid 64-hex BLAKE3>".to_string(),
                                actual_hash: s,
                                reason: "malformed lock_digest field".to_string(),
                            }
                        })?;
                        lock_digest = Some(norm);
                    }
                    _ => {
                        return Err(LockError::Parse {
                            line: line_no,
                            message: format!("unknown top-level key `{key}` in noesis.lock"),
                        });
                    }
                }
            } else {
                // Allow trailing `lock_digest` after the last `[[package]]` block.
                if key == "lock_digest" {
                    let s = lock_expect_str(&val, "lock_digest", line_no)?;
                    let norm =
                        normalize_blake3_hex(&s).ok_or_else(|| LockError::IntegrityMismatch {
                            package: "noesis.lock".to_string(),
                            expected_hash: "<valid 64-hex BLAKE3>".to_string(),
                            actual_hash: s,
                            reason: "malformed lock_digest field".to_string(),
                        })?;
                    lock_digest = Some(norm);
                    continue;
                }

                let pkg = raw_packages.last_mut().ok_or_else(|| LockError::Parse {
                    line: line_no,
                    message: "internal parser state error".to_string(),
                })?;

                match key.as_str() {
                    "name" => pkg.name = Some(lock_expect_str(&val, "package.name", line_no)?),
                    "version" => {
                        pkg.version = Some(lock_expect_str(&val, "package.version", line_no)?);
                    }
                    "blake3" => {
                        let s = lock_expect_str(&val, "package.blake3", line_no)?;
                        let norm =
                            normalize_blake3_hex(&s).ok_or_else(|| LockError::MissingHash {
                                package: pkg
                                    .name
                                    .clone()
                                    .unwrap_or_else(|| "<unnamed>".to_string()),
                            })?;
                        pkg.blake3_hash = Some(norm);
                    }
                    "symbol_prefix" => {
                        pkg.symbol_prefix =
                            Some(lock_expect_str(&val, "package.symbol_prefix", line_no)?);
                    }
                    "source" => {
                        pkg.source = Some(lock_expect_str(&val, "package.source", line_no)?);
                    }
                    "exports" => {
                        pkg.exports = lock_expect_str_vec(&val, "package.exports", line_no)?;
                    }
                    "eliminated_bounds_checks" => match val {
                        TomlValue::Int(n) => pkg.eliminated_bounds_checks = n as usize,
                        _ => {
                            return Err(LockError::Parse {
                                line: line_no,
                                message: "eliminated_bounds_checks must be an integer".to_string(),
                            })
                        }
                    },
                    "zero_unsafe" => match val {
                        TomlValue::Bool(b) => pkg.zero_unsafe = b,
                        _ => {
                            return Err(LockError::Parse {
                                line: line_no,
                                message: "zero_unsafe must be a boolean".to_string(),
                            })
                        }
                    },
                    "dependencies" => {
                        let TomlValue::InlineTable(map) = val else {
                            return Err(LockError::Parse {
                                line: line_no,
                                message: "package.dependencies must be an inline table".to_string(),
                            });
                        };
                        for (alias, dep_v) in map {
                            let raw_h = lock_expect_str(&dep_v, "dependency hash", line_no)?;
                            let norm = normalize_blake3_hex(&raw_h).ok_or_else(|| {
                                LockError::MissingHash {
                                    package: alias.clone(),
                                }
                            })?;
                            pkg.dependencies.insert(alias, norm);
                        }
                    }
                    _ => {
                        return Err(LockError::Parse {
                            line: line_no,
                            message: format!("unknown key `{key}` in [[package]]"),
                        });
                    }
                }
            }
        }

        let lock_version = lock_version.ok_or_else(|| LockError::Parse {
            line: 1,
            message: "missing `lock_version`".to_string(),
        })?;
        if lock_version != LOCKFILE_VERSION {
            return Err(LockError::Parse {
                line: 1,
                message: format!(
                    "unsupported lock_version `{lock_version}` (expected {LOCKFILE_VERSION})"
                ),
            });
        }
        let root_name = root_name.ok_or_else(|| LockError::Parse {
            line: 1,
            message: "missing `root_name`".to_string(),
        })?;
        let root_hash = root_hash.ok_or_else(|| LockError::MissingHash {
            package: root_name.clone(),
        })?;
        let build_order = build_order.ok_or_else(|| LockError::Parse {
            line: 1,
            message: "missing `build_order`".to_string(),
        })?;
        let lock_digest = lock_digest.ok_or_else(|| LockError::MissingHash {
            package: "noesis.lock (lock_digest)".to_string(),
        })?;

        let mut packages = BTreeMap::new();
        for partial in raw_packages {
            let name = partial.name.ok_or_else(|| LockError::Parse {
                line: 1,
                message: "[[package]] missing `name`".to_string(),
            })?;
            let blake3_hash = partial.blake3_hash.ok_or_else(|| LockError::MissingHash {
                package: name.clone(),
            })?;
            let version = partial.version.unwrap_or_else(|| "0.1.0".to_string());
            let symbol_prefix = partial
                .symbol_prefix
                .unwrap_or_else(|| content_symbol_prefix(&name, &blake3_hash));
            let source = partial.source.unwrap_or_default();
            if packages
                .insert(
                    blake3_hash.clone(),
                    LockedPackage {
                        name,
                        version,
                        blake3_hash,
                        symbol_prefix,
                        source,
                        exports: partial.exports,
                        eliminated_bounds_checks: partial.eliminated_bounds_checks,
                        zero_unsafe: partial.zero_unsafe,
                        dependencies: partial.dependencies,
                    },
                )
                .is_some()
            {
                return Err(LockError::Parse {
                    line: 1,
                    message: "duplicate [[package]] entry for the same BLAKE3 hash".to_string(),
                });
            }
        }

        let lockfile = Self {
            lock_version,
            root_name,
            root_hash,
            packages,
            build_order,
            lock_digest,
        };

        // 1. Cryptographic tamper verification on lockfile digest!
        let computed = lockfile.compute_digest();
        if computed != lockfile.lock_digest {
            return Err(LockError::IntegrityMismatch {
                package: "noesis.lock".to_string(),
                expected_hash: lockfile.lock_digest,
                actual_hash: computed,
                reason: "lockfile digest tamper detected".to_string(),
            });
        }

        // 2. Structural DAG & topological order validation.
        lockfile.validate_dag()?;
        Ok(lockfile)
    }

    /// Validates that `root_hash` exists, all dependency references resolve to locked nodes,
    /// `build_order` contains every package exactly once, and dependencies strictly precede dependents.
    pub fn validate_dag(&self) -> Result<(), LockError> {
        if !self.packages.contains_key(&self.root_hash) {
            return Err(LockError::MissingHash {
                package: self.root_name.clone(),
            });
        }
        for pkg in self.packages.values() {
            for (alias, dep_hash) in &pkg.dependencies {
                if !self.packages.contains_key(dep_hash) {
                    return Err(LockError::MissingPackage {
                        requester: pkg.name.clone(),
                        dep_alias: alias.clone(),
                        detail: format!(
                            "locked dependency hash `{dep_hash}` missing from lockfile"
                        ),
                    });
                }
            }
        }
        let expected_order = compute_topological_order(&self.packages)?;
        if self.build_order.len() != self.packages.len() {
            return Err(LockError::IntegrityMismatch {
                package: "noesis.lock".to_string(),
                expected_hash: format!("{} packages", self.packages.len()),
                actual_hash: format!("{} in build_order", self.build_order.len()),
                reason: "build_order length mismatch".to_string(),
            });
        }
        let pos: BTreeMap<&str, usize> = self
            .build_order
            .iter()
            .enumerate()
            .map(|(i, h)| (h.as_str(), i))
            .collect();
        if pos.len() != self.packages.len() {
            return Err(LockError::Parse {
                line: 1,
                message: "duplicate hash entry in build_order".to_string(),
            });
        }
        for pkg in self.packages.values() {
            let Some(&pkg_pos) = pos.get(pkg.blake3_hash.as_str()) else {
                return Err(LockError::MissingHash {
                    package: pkg.name.clone(),
                });
            };
            for dep_hash in pkg.dependencies.values() {
                let Some(&dep_pos) = pos.get(dep_hash.as_str()) else {
                    return Err(LockError::MissingHash {
                        package: pkg.name.clone(),
                    });
                };
                if dep_pos >= pkg_pos {
                    return Err(LockError::CycleDetected {
                        cycle: vec![pkg.name.clone(), dep_hash.clone(), pkg.name.clone()],
                    });
                }
            }
        }
        let _ = expected_order;
        Ok(())
    }

    /// Re-verifies a single locked package against raw `.noe` source text by lowering to
    /// canonical NIR and checking `NirModule::structural_hash_hex() == locked_hash`.
    pub fn verify_package_source(
        &self,
        expected_hash: &str,
        source: &str,
    ) -> Result<ComputedModuleIdentity, LockError> {
        let norm = normalize_blake3_hex(expected_hash).ok_or_else(|| LockError::MissingHash {
            package: expected_hash.to_string(),
        })?;
        let pkg = self
            .packages
            .get(&norm)
            .ok_or_else(|| LockError::MissingHash {
                package: norm.clone(),
            })?;
        let ident = compute_module_identity(&pkg.name, source, None, &TrustedPolicy::ForbidAll)?;
        if ident.blake3_hash != pkg.blake3_hash {
            return Err(LockError::IntegrityMismatch {
                package: pkg.name.clone(),
                expected_hash: pkg.blake3_hash.clone(),
                actual_hash: ident.blake3_hash,
                reason: "module source semantic hash does not match noesis.lock".to_string(),
            });
        }
        Ok(ident)
    }

    /// Verifies every locked package in `sources_by_hash` against its canonical semantic hash.
    pub fn verify_against_sources(
        &self,
        sources_by_hash: &BTreeMap<String, String>,
    ) -> Result<(), LockError> {
        for (hash, pkg) in &self.packages {
            let Some(src) = sources_by_hash.get(hash) else {
                return Err(LockError::MissingPackage {
                    requester: self.root_name.clone(),
                    dep_alias: pkg.name.clone(),
                    detail: format!("source missing for locked BLAKE3 hash `{hash}`"),
                });
            };
            self.verify_package_source(hash, src)?;
        }
        Ok(())
    }

    /// Returns all locked packages matching human package `name` (potentially multiple
    /// distinct content-addressed hashes coexisting with zero semver conflict!).
    pub fn packages_by_name(&self, name: &str) -> Vec<&LockedPackage> {
        self.packages.values().filter(|p| p.name == name).collect()
    }

    /// Returns all package names that have 2 or more distinct BLAKE3 versions coexisting
    /// cleanly in this lockfile (demonstrating zero semver-collision isolation).
    pub fn multi_version_packages(&self) -> BTreeMap<String, Vec<&LockedPackage>> {
        let mut grouped: BTreeMap<String, Vec<&LockedPackage>> = BTreeMap::new();
        for pkg in self.packages.values() {
            grouped.entry(pkg.name.clone()).or_default().push(pkg);
        }
        grouped.retain(|_, v| v.len() > 1);
        grouped
    }

    /// Returns the locked packages ordered in deterministic topological `build_order`.
    pub fn ordered_packages(&self) -> Vec<&LockedPackage> {
        self.build_order
            .iter()
            .filter_map(|h| self.packages.get(h))
            .collect()
    }

    /// Writes this lockfile deterministically to `path`.
    pub fn save_to_file(&self, path: &Path) -> Result<(), LockError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    LockError::Io(format!(
                        "failed to create directory `{}`: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        fs::write(path, self.to_lock_string())
            .map_err(|e| LockError::Io(format!("failed to write `{}`: {e}", path.display())))
    }

    /// Reads, parses, and cryptographically verifies a `noesis.lock` file from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, LockError> {
        let content = fs::read_to_string(path)
            .map_err(|e| LockError::Io(format!("failed to read `{}`: {e}", path.display())))?;
        Self::parse(&content)
    }
}

/// Content-addressed DAG resolver producing deterministic [`Lockfile`] graphs.
pub struct PackageResolver;

impl PackageResolver {
    /// Resolves `root` and all transitive dependencies via `provider`, enforcing:
    /// - Canonical BLAKE3-256 semantic hashing (`lower_n2_module` + `structural_hash_hex`),
    /// - Exact verification of any pinned `blake3` hashes in manifests,
    /// - 3-color DFS cycle detection with full trace,
    /// - Exact diamond deduplication by semantic BLAKE3 hash,
    /// - Zero-conflict coexistence of distinct hashes sharing the same package name,
    /// - Deterministic Kahn topological `build_order` and tamper-evident `lock_digest`.
    pub fn resolve(
        root: &PackageUnit,
        provider: &dyn PackageProvider,
    ) -> Result<Lockfile, LockError> {
        root.manifest.validate()?;
        let trusted_policy = root.manifest.to_trusted_policy();

        let mut packages: BTreeMap<String, LockedPackage> = BTreeMap::new();
        let mut active_stack: Vec<(String, String)> = Vec::new();

        let root_hash = Self::visit_unit(
            root,
            provider,
            &trusted_policy,
            &mut packages,
            &mut active_stack,
        )?;

        let build_order = compute_topological_order(&packages)?;

        let mut lockfile = Lockfile {
            lock_version: LOCKFILE_VERSION,
            root_name: root.manifest.package.name.clone(),
            root_hash,
            packages,
            build_order,
            lock_digest: String::new(),
        };
        lockfile.lock_digest = lockfile.compute_digest();
        Ok(lockfile)
    }

    /// Loads `noesis.toml` + entry `.noe` from `workspace_dir` and resolves all dependencies
    /// using [`FsPackageProvider`].
    pub fn resolve_workspace_dir(workspace_dir: &Path) -> Result<Lockfile, LockError> {
        let manifest_path = workspace_dir.join("noesis.toml");
        let manifest = NoesisManifest::load_from_file(&manifest_path)?;
        let entry_path = workspace_dir.join(&manifest.package.entry);
        let source = fs::read_to_string(&entry_path).map_err(|e| {
            LockError::Io(format!(
                "failed to read workspace entry `{}`: {e}",
                entry_path.display()
            ))
        })?;
        let root = PackageUnit::from_source(
            manifest,
            source,
            format!("path:{}", workspace_dir.display()),
        );
        let provider = FsPackageProvider::new(workspace_dir);
        Self::resolve(&root, &provider)
    }

    fn visit_unit(
        unit: &PackageUnit,
        provider: &dyn PackageProvider,
        trusted_policy: &TrustedPolicy,
        packages: &mut BTreeMap<String, LockedPackage>,
        active_stack: &mut Vec<(String, String)>,
    ) -> Result<String, LockError> {
        unit.manifest.validate()?;
        let pkg_name = unit.manifest.package.name.clone();
        let ident = compute_module_identity(
            &pkg_name,
            &unit.source,
            unit.noeb_v2.as_deref(),
            trusted_policy,
        )?;
        let hash = ident.blake3_hash;

        // 3-color DFS Gray check: cycle detection!
        if let Some(cycle_start) = active_stack.iter().position(|(_, h)| h == &hash) {
            let mut cycle: Vec<String> = active_stack[cycle_start..]
                .iter()
                .map(|(n, _)| n.clone())
                .collect();
            cycle.push(pkg_name);
            return Err(LockError::CycleDetected { cycle });
        }

        // 3-color DFS Black check: diamond deduplication by canonical semantic BLAKE3 hash!
        if packages.contains_key(&hash) {
            return Ok(hash);
        }

        active_stack.push((pkg_name.clone(), hash.clone()));

        let mut dep_edges: BTreeMap<String, String> = BTreeMap::new();
        for (alias, dep_spec) in &unit.manifest.dependencies {
            let child_unit = provider.resolve_dependency(&pkg_name, alias, dep_spec)?;

            // Check pinned hash immediately so tamper/mismatch is reported cleanly even before recursing.
            if let Some(expected) = &dep_spec.blake3 {
                let norm_expected =
                    normalize_blake3_hex(expected).ok_or_else(|| LockError::MissingHash {
                        package: alias.clone(),
                    })?;
                let child_ident = compute_module_identity(
                    &child_unit.manifest.package.name,
                    &child_unit.source,
                    child_unit.noeb_v2.as_deref(),
                    trusted_policy,
                )?;
                if child_ident.blake3_hash != norm_expected {
                    active_stack.pop();
                    return Err(LockError::IntegrityMismatch {
                        package: alias.clone(),
                        expected_hash: norm_expected,
                        actual_hash: child_ident.blake3_hash,
                        reason: format!(
                            "pinned dependency `{alias}` in `{pkg_name}` does not match resolved NIR hash"
                        ),
                    });
                }
            }

            let child_hash = Self::visit_unit(
                &child_unit,
                provider,
                trusted_policy,
                packages,
                active_stack,
            )?;
            dep_edges.insert(alias.clone(), child_hash);
        }

        active_stack.pop();

        let locked = LockedPackage {
            name: pkg_name.clone(),
            version: unit.manifest.package.version.clone(),
            blake3_hash: hash.clone(),
            symbol_prefix: content_symbol_prefix(&pkg_name, &hash),
            source: unit.source_origin.clone(),
            exports: ident.exports,
            eliminated_bounds_checks: ident.eliminated_bounds_checks,
            zero_unsafe: ident.zero_unsafe,
            dependencies: dep_edges,
        };
        packages.insert(hash.clone(), locked);
        Ok(hash)
    }
}

/// Computes a 100% deterministic Kahn topological ordering (dependencies before dependents)
/// breaking ties lexicographically by canonical 64-hex `blake3_hash`.
fn compute_topological_order(
    packages: &BTreeMap<String, LockedPackage>,
) -> Result<Vec<String>, LockError> {
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for hash in packages.keys() {
        in_degree.insert(hash.clone(), 0);
        dependents.insert(hash.clone(), Vec::new());
    }

    for (hash, pkg) in packages {
        // Deduplicate edges when two local aliases point to the same semantic hash.
        let unique_deps: BTreeSet<&String> = pkg.dependencies.values().collect();
        for dep_hash in unique_deps {
            if let Some(list) = dependents.get_mut(dep_hash) {
                list.push(hash.clone());
            } else {
                return Err(LockError::MissingHash {
                    package: dep_hash.clone(),
                });
            }
            if let Some(deg) = in_degree.get_mut(hash) {
                *deg += 1;
            }
        }
    }

    let mut ready: BTreeSet<String> = in_degree
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(h, _)| h.clone())
        .collect();

    let mut order = Vec::with_capacity(packages.len());
    while let Some(next_hash) = ready.pop_first() {
        order.push(next_hash.clone());
        if let Some(children) = dependents.get(&next_hash) {
            for child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(child.clone());
                    }
                }
            }
        }
    }

    if order.len() != packages.len() {
        let remaining: Vec<String> = in_degree
            .into_iter()
            .filter(|(_, deg)| *deg > 0)
            .map(|(h, _)| packages.get(&h).map(|p| p.name.clone()).unwrap_or(h))
            .collect();
        return Err(LockError::CycleDetected { cycle: remaining });
    }

    Ok(order)
}

#[derive(Default)]
struct PartialLockedPackage {
    name: Option<String>,
    version: Option<String>,
    blake3_hash: Option<String>,
    symbol_prefix: Option<String>,
    source: Option<String>,
    exports: Vec<String>,
    eliminated_bounds_checks: usize,
    zero_unsafe: bool,
    dependencies: BTreeMap<String, String>,
}

fn lock_expect_str(val: &TomlValue, field: &str, line: usize) -> Result<String, LockError> {
    match val {
        TomlValue::Str(s) => Ok(s.clone()),
        _ => Err(LockError::Parse {
            line,
            message: format!("expected string for `{field}`"),
        }),
    }
}

fn lock_expect_str_vec(
    val: &TomlValue,
    field: &str,
    line: usize,
) -> Result<Vec<String>, LockError> {
    let TomlValue::Array(items) = val else {
        return Err(LockError::Parse {
            line,
            message: format!("expected array of strings for `{field}`"),
        });
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(lock_expect_str(item, field, line)?);
    }
    Ok(out)
}
