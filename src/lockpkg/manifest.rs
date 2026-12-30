//! Strict Zero-Dependency `noesis.toml` Manifest Parser, Validator & Serializer.
//!
//! Supports the complete content-addressed Noesis package manifest schema without
//! external TOML crates:
//! - `[package]`: Package identity (`name`, `version`, `edition`, `entry`, `description`,
//!   `authors`, `license`). `version` is human metadata only — true dependency identity
//!   is the canonical BLAKE3-256 semantic NIR hash.
//! - `[dependencies]`: Content-addressed dependencies pinned by `blake3` hash, local
//!   `path`, or `registry` (including `"core"` for the embedded `noesis::core` stdlib),
//!   plus optional `package` rename aliases and explicit `exports` lists.
//! - `[trusted]`: Manifest allowlist gating `!N2 trusted` hardware/FFI PAL modules by
//!   exact BLAKE3-256 digest and capability subset (`ffi`, `mmio`, `asm`), converting
//!   directly into [`crate::sys::frontend::TrustedPolicy`].
//! - `[build]`: Deterministic target triple, crate type, build profile, optimization
//!   level, NIR optimizer toggles, and exported symbol prefix.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;

use crate::nir::{CrateType, LlvmBuildOptions, OptConfig, TargetSpec, TargetTriple};
use crate::sys::frontend::{
    TrustedCapability, TrustedManifestPolicy, TrustedModuleGrant, TrustedPolicy,
};

/// Error returned when parsing, validating, or loading a `noesis.toml` manifest fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestError {
    pub line: Option<usize>,
    pub message: String,
}

impl ManifestError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            line: None,
            message: message.into(),
        }
    }

    pub fn at_line(line: usize, message: impl Into<String>) -> Self {
        Self {
            line: Some(line),
            message: message.into(),
        }
    }
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(line) => write!(f, "noesis.toml error on line {line}: {}", self.message),
            None => write!(f, "noesis.toml error: {}", self.message),
        }
    }
}

impl std::error::Error for ManifestError {}

/// Validates and normalizes a BLAKE3-256 hex digest (optionally prefixed with `"blake3:"`).
///
/// Returns `Some(lowercase_64_hex)` if valid, or `None` if malformed.
pub fn normalize_blake3_hex(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix("blake3:").unwrap_or(trimmed);
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(hex.to_ascii_lowercase())
}

/// Returns `true` if `s` is a valid 64-character BLAKE3-256 hexadecimal digest
/// (with or without a leading `"blake3:"` prefix).
pub fn is_valid_blake3_hex(s: &str) -> bool {
    normalize_blake3_hex(s).is_some()
}

/// Validates a package or dependency alias name (`[A-Za-z_][A-Za-z0-9_-]*`).
pub fn is_valid_pkg_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// `[package]` metadata block in `noesis.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageMeta {
    pub name: String,
    pub version: String,
    pub edition: String,
    pub entry: String,
    pub description: Option<String>,
    pub authors: Vec<String>,
    pub license: Option<String>,
}

impl PackageMeta {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: "0.1.0".to_string(),
            edition: "N2".to_string(),
            entry: "src/lib.noe".to_string(),
            description: None,
            authors: Vec::new(),
            license: None,
        }
    }
}

/// Single entry inside `[dependencies]` pinning a dependency by BLAKE3 hash,
/// local filesystem path, and/or registry source.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DependencySpec {
    /// Optional canonical package name when different from the local dependency alias.
    pub package: Option<String>,
    /// Optional pinned canonical 64-hex BLAKE3-256 NIR structural hash.
    pub blake3: Option<String>,
    /// Optional local path to a `.noe` file or package directory containing `noesis.toml`.
    pub path: Option<String>,
    /// Optional registry identifier or base URL (e.g. `"core"` or `"https://registry.noesis.dev"`).
    pub registry: Option<String>,
    /// Optional explicit symbol export list expected from this dependency.
    pub exports: Vec<String>,
}

impl DependencySpec {
    /// Creates a dependency pinned solely by its canonical BLAKE3-256 semantic hash.
    pub fn by_hash(blake3: impl Into<String>) -> Self {
        let raw = blake3.into();
        let normalized = normalize_blake3_hex(&raw).unwrap_or(raw);
        Self {
            blake3: Some(normalized),
            ..Self::default()
        }
    }

    /// Creates a local path dependency (optionally further pinned with `.with_blake3(...)`).
    pub fn by_path(path: impl Into<String>) -> Self {
        Self {
            path: Some(path.into()),
            ..Self::default()
        }
    }

    /// Creates a registry dependency (e.g. `registry = "core"` for `noesis::core`).
    pub fn by_registry(registry: impl Into<String>) -> Self {
        Self {
            registry: Some(registry.into()),
            ..Self::default()
        }
    }

    pub fn with_package(mut self, package: impl Into<String>) -> Self {
        self.package = Some(package.into());
        self
    }

    pub fn with_blake3(mut self, blake3: impl Into<String>) -> Self {
        let raw = blake3.into();
        self.blake3 = Some(normalize_blake3_hex(&raw).unwrap_or(raw));
        self
    }

    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    pub fn with_registry(mut self, registry: impl Into<String>) -> Self {
        self.registry = Some(registry.into());
        self
    }

    pub fn with_exports<I, S>(mut self, exports: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.exports = exports.into_iter().map(Into::into).collect();
        self
    }

    /// Effective canonical package name (falling back to the local dependency alias).
    pub fn effective_package_name<'a>(&'a self, alias: &'a str) -> &'a str {
        self.package.as_deref().unwrap_or(alias)
    }
}

/// Single audited `!N2 trusted` module allowlist entry under `[trusted]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedGrantSpec {
    pub module_name: String,
    pub blake3: String,
    pub capabilities: BTreeSet<TrustedCapability>,
    pub auditor: Option<String>,
}

impl TrustedGrantSpec {
    pub fn to_module_grant(&self) -> TrustedModuleGrant {
        let mut grant = TrustedModuleGrant::new(
            self.module_name.clone(),
            self.blake3.clone(),
            self.capabilities.iter().copied(),
        );
        if let Some(auditor) = &self.auditor {
            grant = grant.with_auditor(auditor.clone());
        }
        grant
    }
}

/// `[trusted]` allowlist section in `noesis.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrustedSection {
    /// Explicit iron-law toggle. `None` defaults to `false` unless grants are listed;
    /// `Some(false)` forbids all trusted modules and rejects non-empty `grants`.
    pub allow_trusted: Option<bool>,
    /// Audited module grants keyed by module name.
    pub grants: BTreeMap<String, TrustedGrantSpec>,
}

impl TrustedSection {
    /// Converts this manifest `[trusted]` section into a compiler [`TrustedPolicy`].
    pub fn to_trusted_policy(&self) -> TrustedPolicy {
        if self.allow_trusted == Some(false) || self.grants.is_empty() {
            return TrustedPolicy::ForbidAll;
        }
        let mut policy = TrustedManifestPolicy::new();
        for grant in self.grants.values() {
            policy = policy.with_grant(grant.to_module_grant());
        }
        TrustedPolicy::AllowManifest(policy)
    }
}

/// Named build profile in `[build]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuildProfile {
    Debug,
    Release,
    Size,
}

impl BuildProfile {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "debug" | "dev" => Some(Self::Debug),
            "release" | "prod" | "fast" => Some(Self::Release),
            "size" | "minsize" | "compact" => Some(Self::Size),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Release => "release",
            Self::Size => "size",
        }
    }

    pub const fn default_opt_level(self) -> u8 {
        match self {
            Self::Debug => 0,
            Self::Release => 3,
            Self::Size => 2,
        }
    }
}

impl fmt::Display for BuildProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `[build]` target, crate type, profile, and optimizer settings in `noesis.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildSettings {
    pub target: TargetTriple,
    pub crate_type: CrateType,
    pub profile: BuildProfile,
    pub opt_level: u8,
    pub run_nir_opt: bool,
    pub fast_math: bool,
    pub freestanding: bool,
    pub march_native: bool,
    pub symbol_prefix: String,
}

impl Default for BuildSettings {
    fn default() -> Self {
        let host = TargetSpec::host();
        Self {
            target: host.triple,
            crate_type: CrateType::Cdylib,
            profile: BuildProfile::Release,
            opt_level: 3,
            run_nir_opt: true,
            fast_math: false,
            freestanding: host.freestanding,
            march_native: host.march_native,
            symbol_prefix: "noesis".to_string(),
        }
    }
}

impl BuildSettings {
    /// Materializes deterministic [`LlvmBuildOptions`] from this `[build]` section.
    pub fn to_llvm_build_options(&self) -> LlvmBuildOptions {
        let mut target = TargetSpec::for_triple(self.target);
        target.opt_level = self.opt_level.min(3);
        target.freestanding = self.freestanding || self.target.is_no_std();
        target.march_native = self.march_native && self.target == TargetTriple::X86_64Linux;
        if !target.march_native {
            target.prefer_vector_width = None;
        }
        let opt_config = OptConfig {
            fast_math: self.fast_math,
            ..OptConfig::default()
        };

        LlvmBuildOptions {
            target,
            crate_type: self.crate_type,
            symbol_prefix: self.symbol_prefix.clone(),
            run_nir_opt: self.run_nir_opt,
            opt_config,
            emit_main_entrypoint: self.crate_type == CrateType::Bin,
        }
    }
}

/// Complete parsed and validated `noesis.toml` package manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoesisManifest {
    pub package: PackageMeta,
    pub dependencies: BTreeMap<String, DependencySpec>,
    pub trusted: TrustedSection,
    pub build: BuildSettings,
}

impl NoesisManifest {
    /// Creates a minimal valid manifest for package `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            package: PackageMeta::new(name),
            dependencies: BTreeMap::new(),
            trusted: TrustedSection::default(),
            build: BuildSettings::default(),
        }
    }

    /// Parses and validates a `noesis.toml` manifest string.
    pub fn parse(input: &str) -> Result<Self, ManifestError> {
        parse_manifest(input)
    }

    /// Reads, parses, and validates a `noesis.toml` file from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, ManifestError> {
        let content = fs::read_to_string(path)
            .map_err(|e| ManifestError::new(format!("failed to read `{}`: {e}", path.display())))?;
        parse_manifest(&content)
    }

    /// Serializes this manifest deterministically and writes it to `path`.
    pub fn save_to_file(&self, path: &Path) -> Result<(), ManifestError> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    ManifestError::new(format!(
                        "failed to create directory `{}`: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        fs::write(path, self.to_toml_string())
            .map_err(|e| ManifestError::new(format!("failed to write `{}`: {e}", path.display())))
    }

    /// Converts the manifest's `[trusted]` section into a compiler [`TrustedPolicy`].
    pub fn to_trusted_policy(&self) -> TrustedPolicy {
        self.trusted.to_trusted_policy()
    }

    /// Validates all semantic invariants of the manifest.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if !is_valid_pkg_name(&self.package.name) {
            return Err(ManifestError::new(format!(
                "invalid package name `{}`: expected [A-Za-z_][A-Za-z0-9_-]*",
                self.package.name
            )));
        }
        if self.package.version.trim().is_empty() {
            return Err(ManifestError::new("package.version must not be empty"));
        }
        if self.package.entry.trim().is_empty() {
            return Err(ManifestError::new("package.entry must not be empty"));
        }

        for (alias, dep) in &self.dependencies {
            if !is_valid_pkg_name(alias) {
                return Err(ManifestError::new(format!(
                    "invalid dependency alias `{alias}`"
                )));
            }
            if let Some(pkg) = &dep.package {
                if !is_valid_pkg_name(pkg) {
                    return Err(ManifestError::new(format!(
                        "dependency `{alias}` has invalid package name `{pkg}`"
                    )));
                }
            }
            if dep.blake3.is_none() && dep.path.is_none() && dep.registry.is_none() {
                return Err(ManifestError::new(format!(
                    "dependency `{alias}` must specify at least one of `blake3`, `path`, or `registry`"
                )));
            }
            if let Some(hash) = &dep.blake3 {
                if !is_valid_blake3_hex(hash) {
                    return Err(ManifestError::new(format!(
                        "dependency `{alias}` has invalid BLAKE3-256 hash `{hash}` (expected 64 hex chars)"
                    )));
                }
            }
        }

        if self.trusted.allow_trusted == Some(false) && !self.trusted.grants.is_empty() {
            return Err(ManifestError::new(
                "[trusted] sets `allow_trusted = false` while also declaring trusted module grants",
            ));
        }
        for (key, grant) in &self.trusted.grants {
            if !is_valid_blake3_hex(&grant.blake3) {
                return Err(ManifestError::new(format!(
                    "trusted grant `{key}` has invalid BLAKE3-256 hash `{}` (expected 64 hex chars)",
                    grant.blake3
                )));
            }
            if grant.capabilities.is_empty() {
                return Err(ManifestError::new(format!(
                    "trusted grant `{key}` must declare at least one capability (`ffi`, `mmio`, or `asm`)"
                )));
            }
        }

        if self.build.opt_level > 3 {
            return Err(ManifestError::new(format!(
                "build.opt_level must be in 0..=3, got {}",
                self.build.opt_level
            )));
        }

        Ok(())
    }

    /// Serializes this manifest into canonical, deterministic, round-trippable `noesis.toml` text.
    pub fn to_toml_string(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("[package]\n");
        out.push_str(&format!(
            "name = {}\n",
            format_toml_string(&self.package.name)
        ));
        out.push_str(&format!(
            "version = {}\n",
            format_toml_string(&self.package.version)
        ));
        out.push_str(&format!(
            "edition = {}\n",
            format_toml_string(&self.package.edition)
        ));
        out.push_str(&format!(
            "entry = {}\n",
            format_toml_string(&self.package.entry)
        ));
        if let Some(desc) = &self.package.description {
            out.push_str(&format!("description = {}\n", format_toml_string(desc)));
        }
        if !self.package.authors.is_empty() {
            out.push_str(&format!(
                "authors = {}\n",
                format_toml_string_array(&self.package.authors)
            ));
        }
        if let Some(lic) = &self.package.license {
            out.push_str(&format!("license = {}\n", format_toml_string(lic)));
        }

        if !self.dependencies.is_empty() {
            out.push_str("\n[dependencies]\n");
            for (alias, dep) in &self.dependencies {
                let mut fields: Vec<String> = Vec::new();
                if let Some(pkg) = &dep.package {
                    fields.push(format!("package = {}", format_toml_string(pkg)));
                }
                if let Some(hash) = &dep.blake3 {
                    let norm = normalize_blake3_hex(hash).unwrap_or_else(|| hash.clone());
                    fields.push(format!("blake3 = {}", format_toml_string(&norm)));
                }
                if let Some(path) = &dep.path {
                    fields.push(format!("path = {}", format_toml_string(path)));
                }
                if let Some(reg) = &dep.registry {
                    fields.push(format!("registry = {}", format_toml_string(reg)));
                }
                if !dep.exports.is_empty() {
                    fields.push(format!(
                        "exports = {}",
                        format_toml_string_array(&dep.exports)
                    ));
                }
                if fields.len() == 1 && dep.blake3.is_some() {
                    let norm = normalize_blake3_hex(dep.blake3.as_deref().unwrap_or_default())
                        .unwrap_or_default();
                    out.push_str(&format!(
                        "{alias} = {}\n",
                        format_toml_string(&format!("blake3:{norm}"))
                    ));
                } else {
                    out.push_str(&format!("{alias} = {{ {} }}\n", fields.join(", ")));
                }
            }
        }

        if self.trusted.allow_trusted.is_some() || !self.trusted.grants.is_empty() {
            out.push_str("\n[trusted]\n");
            if let Some(allow) = self.trusted.allow_trusted {
                out.push_str(&format!("allow_trusted = {allow}\n"));
            }
            for (name, grant) in &self.trusted.grants {
                let caps: Vec<String> = grant
                    .capabilities
                    .iter()
                    .map(|c| c.as_str().to_string())
                    .collect();
                let mut fields = vec![
                    format!("blake3 = {}", format_toml_string(&grant.blake3)),
                    format!("capabilities = {}", format_toml_string_array(&caps)),
                ];
                if let Some(auditor) = &grant.auditor {
                    fields.push(format!("auditor = {}", format_toml_string(auditor)));
                }
                out.push_str(&format!(
                    "{} = {{ {} }}\n",
                    format_toml_key(name),
                    fields.join(", ")
                ));
            }
        }

        out.push_str("\n[build]\n");
        out.push_str(&format!(
            "target = {}\n",
            format_toml_string(self.build.target.triple_str())
        ));
        out.push_str(&format!(
            "crate_type = {}\n",
            format_toml_string(self.build.crate_type.name())
        ));
        out.push_str(&format!(
            "profile = {}\n",
            format_toml_string(self.build.profile.as_str())
        ));
        out.push_str(&format!("opt_level = {}\n", self.build.opt_level));
        out.push_str(&format!("run_nir_opt = {}\n", self.build.run_nir_opt));
        out.push_str(&format!("fast_math = {}\n", self.build.fast_math));
        out.push_str(&format!("freestanding = {}\n", self.build.freestanding));
        out.push_str(&format!("march_native = {}\n", self.build.march_native));
        out.push_str(&format!(
            "symbol_prefix = {}\n",
            format_toml_string(&self.build.symbol_prefix)
        ));

        out
    }
}

/// Parses and validates a `noesis.toml` manifest string using a strict zero-dependency parser.
pub fn parse_manifest(input: &str) -> Result<NoesisManifest, ManifestError> {
    let mut section = Section::Root;
    let mut seen_sections: BTreeSet<String> = BTreeSet::new();
    let mut seen_keys: BTreeSet<(String, String)> = BTreeSet::new();

    let mut pkg_name: Option<String> = None;
    let mut pkg_version = "0.1.0".to_string();
    let mut pkg_edition = "N2".to_string();
    let mut pkg_entry = "src/lib.noe".to_string();
    let mut pkg_description: Option<String> = None;
    let mut pkg_authors: Vec<String> = Vec::new();
    let mut pkg_license: Option<String> = None;

    let mut dependencies: BTreeMap<String, DependencySpec> = BTreeMap::new();
    let mut trusted = TrustedSection::default();

    let mut build = BuildSettings::default();
    let mut explicit_opt_level = false;
    let mut explicit_freestanding = false;
    let mut explicit_march_native = false;

    let logical_lines = collect_logical_lines(input)?;

    for (line_no, raw_line) in logical_lines {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed.starts_with('[') {
            if !trimmed.ends_with(']') || trimmed.starts_with("[[") {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("malformed section header `{trimmed}`"),
                ));
            }
            let inner = trimmed[1..trimmed.len() - 1].trim();
            let segments = parse_header_segments(inner, line_no)?;
            let canonical_sec = segments.join(".");
            if !seen_sections.insert(canonical_sec.clone()) {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("duplicate section header `[{inner}]`"),
                ));
            }

            section = match segments.as_slice() {
                [s] if s == "package" => Section::Package,
                [s] if s == "dependencies" => Section::Dependencies,
                [s, dep] if s == "dependencies" => {
                    if !is_valid_pkg_name(dep) {
                        return Err(ManifestError::at_line(
                            line_no,
                            format!("invalid dependency alias `{dep}`"),
                        ));
                    }
                    if dependencies.contains_key(dep) {
                        return Err(ManifestError::at_line(
                            line_no,
                            format!("duplicate dependency `{dep}`"),
                        ));
                    }
                    dependencies.insert(dep.clone(), DependencySpec::default());
                    Section::DependencySub(dep.clone())
                }
                [s] if s == "trusted" => Section::Trusted,
                [s, mod_name] if s == "trusted" => {
                    if trusted.grants.contains_key(mod_name) {
                        return Err(ManifestError::at_line(
                            line_no,
                            format!("duplicate trusted module grant `{mod_name}`"),
                        ));
                    }
                    trusted.grants.insert(
                        mod_name.clone(),
                        TrustedGrantSpec {
                            module_name: mod_name.clone(),
                            blake3: String::new(),
                            capabilities: BTreeSet::new(),
                            auditor: None,
                        },
                    );
                    Section::TrustedSub(mod_name.clone())
                }
                [s] if s == "build" => Section::Build,
                _ => {
                    return Err(ManifestError::at_line(
                        line_no,
                        format!("unknown manifest section `[{inner}]`"),
                    ));
                }
            };
            continue;
        }

        let (key, val_str) = split_key_value(trimmed, line_no)?;
        let sec_label = section.label();
        if !seen_keys.insert((sec_label.clone(), key.clone())) {
            return Err(ManifestError::at_line(
                line_no,
                format!("duplicate key `{key}` in section [{sec_label}]"),
            ));
        }
        let value = parse_toml_value(val_str, line_no)?;

        match &section {
            Section::Root => {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("key `{key}` must appear under a section header (e.g. [package])"),
                ));
            }
            Section::Package => match key.as_str() {
                "name" => pkg_name = Some(expect_string(&value, "package.name", line_no)?),
                "version" => pkg_version = expect_string(&value, "package.version", line_no)?,
                "edition" => pkg_edition = expect_string(&value, "package.edition", line_no)?,
                "entry" => pkg_entry = expect_string(&value, "package.entry", line_no)?,
                "description" => {
                    pkg_description = Some(expect_string(&value, "package.description", line_no)?);
                }
                "authors" => {
                    pkg_authors = expect_string_array(&value, "package.authors", line_no)?;
                }
                "license" => {
                    pkg_license = Some(expect_string(&value, "package.license", line_no)?);
                }
                _ => {
                    return Err(ManifestError::at_line(
                        line_no,
                        format!("unknown key `{key}` in [package]"),
                    ));
                }
            },
            Section::Dependencies => {
                if !is_valid_pkg_name(&key) {
                    return Err(ManifestError::at_line(
                        line_no,
                        format!("invalid dependency alias `{key}`"),
                    ));
                }
                if dependencies.contains_key(&key) {
                    return Err(ManifestError::at_line(
                        line_no,
                        format!("duplicate dependency `{key}`"),
                    ));
                }
                let dep = parse_dependency_value(&key, &value, line_no)?;
                dependencies.insert(key, dep);
            }
            Section::DependencySub(dep_alias) => {
                let dep = dependencies.get_mut(dep_alias).ok_or_else(|| {
                    ManifestError::at_line(line_no, format!("missing dependency `{dep_alias}`"))
                })?;
                apply_dependency_field(dep_alias, dep, &key, &value, line_no)?;
            }
            Section::Trusted => {
                if key == "allow_trusted" {
                    trusted.allow_trusted =
                        Some(expect_bool(&value, "trusted.allow_trusted", line_no)?);
                } else {
                    if trusted.grants.contains_key(&key) {
                        return Err(ManifestError::at_line(
                            line_no,
                            format!("duplicate trusted module grant `{key}`"),
                        ));
                    }
                    let grant = parse_trusted_grant_inline(&key, &value, line_no)?;
                    trusted.grants.insert(key, grant);
                }
            }
            Section::TrustedSub(mod_name) => {
                let grant = trusted.grants.get_mut(mod_name).ok_or_else(|| {
                    ManifestError::at_line(line_no, format!("missing trusted grant `{mod_name}`"))
                })?;
                apply_trusted_grant_field(mod_name, grant, &key, &value, line_no)?;
            }
            Section::Build => match key.as_str() {
                "target" => {
                    let s = expect_string(&value, "build.target", line_no)?;
                    let triple = TargetTriple::parse(&s).ok_or_else(|| {
                        ManifestError::at_line(
                            line_no,
                            format!("unknown build target `{s}` (expected x86_64, aarch64, wasm32, or no_std)"),
                        )
                    })?;
                    build.target = triple;
                    if !explicit_freestanding {
                        build.freestanding = triple.is_no_std();
                    }
                    if !explicit_march_native {
                        build.march_native =
                            triple == TargetTriple::X86_64Linux && cfg!(target_arch = "x86_64");
                    }
                }
                "crate_type" => {
                    let s = expect_string(&value, "build.crate_type", line_no)?;
                    build.crate_type = CrateType::parse(&s).ok_or_else(|| {
                        ManifestError::at_line(
                            line_no,
                            format!(
                                "unknown build crate_type `{s}` (expected bin, cdylib, staticlib, obj, asm, or llvm-ir)"
                            ),
                        )
                    })?;
                }
                "profile" => {
                    let s = expect_string(&value, "build.profile", line_no)?;
                    let prof = BuildProfile::parse(&s).ok_or_else(|| {
                        ManifestError::at_line(
                            line_no,
                            format!(
                                "unknown build profile `{s}` (expected debug, release, or size)"
                            ),
                        )
                    })?;
                    build.profile = prof;
                    if !explicit_opt_level {
                        build.opt_level = prof.default_opt_level();
                    }
                }
                "opt_level" => {
                    let n = expect_u64(&value, "build.opt_level", line_no)?;
                    if n > 3 {
                        return Err(ManifestError::at_line(
                            line_no,
                            format!("build.opt_level must be in 0..=3, got {n}"),
                        ));
                    }
                    build.opt_level = n as u8;
                    explicit_opt_level = true;
                }
                "run_nir_opt" => {
                    build.run_nir_opt = expect_bool(&value, "build.run_nir_opt", line_no)?;
                }
                "fast_math" => {
                    build.fast_math = expect_bool(&value, "build.fast_math", line_no)?;
                }
                "freestanding" => {
                    build.freestanding = expect_bool(&value, "build.freestanding", line_no)?;
                    explicit_freestanding = true;
                }
                "march_native" => {
                    build.march_native = expect_bool(&value, "build.march_native", line_no)?;
                    explicit_march_native = true;
                }
                "symbol_prefix" => {
                    build.symbol_prefix = expect_string(&value, "build.symbol_prefix", line_no)?;
                }
                _ => {
                    return Err(ManifestError::at_line(
                        line_no,
                        format!("unknown key `{key}` in [build]"),
                    ));
                }
            },
        }
    }

    let Some(name) = pkg_name else {
        return Err(ManifestError::new(
            "missing required `[package]` section with `name` field",
        ));
    };

    let manifest = NoesisManifest {
        package: PackageMeta {
            name,
            version: pkg_version,
            edition: pkg_edition,
            entry: pkg_entry,
            description: pkg_description,
            authors: pkg_authors,
            license: pkg_license,
        },
        dependencies,
        trusted,
        build,
    };
    manifest.validate()?;
    Ok(manifest)
}

#[derive(Debug, Clone)]
enum Section {
    Root,
    Package,
    Dependencies,
    DependencySub(String),
    Trusted,
    TrustedSub(String),
    Build,
}

impl Section {
    fn label(&self) -> String {
        match self {
            Self::Root => "<root>".to_string(),
            Self::Package => "package".to_string(),
            Self::Dependencies => "dependencies".to_string(),
            Self::DependencySub(d) => format!("dependencies.{d}"),
            Self::Trusted => "trusted".to_string(),
            Self::TrustedSub(m) => format!("trusted.{m}"),
            Self::Build => "build".to_string(),
        }
    }
}

/// Internal TOML AST value for zero-dependency parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TomlValue {
    Str(String),
    Int(u64),
    Bool(bool),
    Array(Vec<TomlValue>),
    InlineTable(BTreeMap<String, TomlValue>),
}

fn parse_dependency_value(
    alias: &str,
    value: &TomlValue,
    line_no: usize,
) -> Result<DependencySpec, ManifestError> {
    match value {
        TomlValue::Str(s) => {
            let norm = normalize_blake3_hex(s).ok_or_else(|| {
                ManifestError::at_line(
                    line_no,
                    format!(
                        "dependency `{alias}` shorthand string must be a 64-hex BLAKE3-256 digest (optional `blake3:` prefix), got `{s}`"
                    ),
                )
            })?;
            Ok(DependencySpec {
                blake3: Some(norm),
                ..DependencySpec::default()
            })
        }
        TomlValue::InlineTable(map) => {
            let mut dep = DependencySpec::default();
            for (k, v) in map {
                apply_dependency_field(alias, &mut dep, k, v, line_no)?;
            }
            Ok(dep)
        }
        _ => Err(ManifestError::at_line(
            line_no,
            format!("dependency `{alias}` must be a BLAKE3 hash string or inline table"),
        )),
    }
}

fn apply_dependency_field(
    alias: &str,
    dep: &mut DependencySpec,
    key: &str,
    value: &TomlValue,
    line_no: usize,
) -> Result<(), ManifestError> {
    match key {
        "package" => dep.package = Some(expect_string(value, "dependency.package", line_no)?),
        "blake3" | "hash" => {
            let raw = expect_string(value, "dependency.blake3", line_no)?;
            let norm = normalize_blake3_hex(&raw).ok_or_else(|| {
                ManifestError::at_line(
                    line_no,
                    format!("dependency `{alias}` has invalid BLAKE3-256 hash `{raw}`"),
                )
            })?;
            dep.blake3 = Some(norm);
        }
        "path" => dep.path = Some(expect_string(value, "dependency.path", line_no)?),
        "registry" => dep.registry = Some(expect_string(value, "dependency.registry", line_no)?),
        "exports" | "features" => {
            dep.exports = expect_string_array(value, "dependency.exports", line_no)?;
        }
        _ => {
            return Err(ManifestError::at_line(
                line_no,
                format!("unknown key `{key}` in dependency `{alias}`"),
            ));
        }
    }
    Ok(())
}

fn parse_trusted_grant_inline(
    mod_name: &str,
    value: &TomlValue,
    line_no: usize,
) -> Result<TrustedGrantSpec, ManifestError> {
    let TomlValue::InlineTable(map) = value else {
        return Err(ManifestError::at_line(
            line_no,
            format!("trusted grant `{mod_name}` must be an inline table {{ blake3 = \"...\", capabilities = [...] }}"),
        ));
    };
    let mut grant = TrustedGrantSpec {
        module_name: mod_name.to_string(),
        blake3: String::new(),
        capabilities: BTreeSet::new(),
        auditor: None,
    };
    for (k, v) in map {
        apply_trusted_grant_field(mod_name, &mut grant, k, v, line_no)?;
    }
    Ok(grant)
}

fn apply_trusted_grant_field(
    mod_name: &str,
    grant: &mut TrustedGrantSpec,
    key: &str,
    value: &TomlValue,
    line_no: usize,
) -> Result<(), ManifestError> {
    match key {
        "blake3" | "hash" => {
            let raw = expect_string(value, "trusted.blake3", line_no)?;
            let norm = normalize_blake3_hex(&raw).ok_or_else(|| {
                ManifestError::at_line(
                    line_no,
                    format!("trusted grant `{mod_name}` has invalid BLAKE3-256 hash `{raw}`"),
                )
            })?;
            grant.blake3 = norm;
        }
        "capabilities" => {
            let caps = expect_string_array(value, "trusted.capabilities", line_no)?;
            for cap_s in caps {
                let cap = TrustedCapability::parse(&cap_s).ok_or_else(|| {
                    ManifestError::at_line(
                        line_no,
                        format!(
                            "trusted grant `{mod_name}` has unknown capability `{cap_s}` (expected `ffi`, `mmio`, or `asm`)"
                        ),
                    )
                })?;
                grant.capabilities.insert(cap);
            }
        }
        "auditor" => {
            grant.auditor = Some(expect_string(value, "trusted.auditor", line_no)?);
        }
        _ => {
            return Err(ManifestError::at_line(
                line_no,
                format!("unknown key `{key}` in trusted grant `{mod_name}`"),
            ));
        }
    }
    Ok(())
}

fn expect_string(v: &TomlValue, field: &str, line_no: usize) -> Result<String, ManifestError> {
    match v {
        TomlValue::Str(s) => Ok(s.clone()),
        _ => Err(ManifestError::at_line(
            line_no,
            format!("expected string value for `{field}`"),
        )),
    }
}

fn expect_bool(v: &TomlValue, field: &str, line_no: usize) -> Result<bool, ManifestError> {
    match v {
        TomlValue::Bool(b) => Ok(*b),
        _ => Err(ManifestError::at_line(
            line_no,
            format!("expected boolean value for `{field}`"),
        )),
    }
}

fn expect_u64(v: &TomlValue, field: &str, line_no: usize) -> Result<u64, ManifestError> {
    match v {
        TomlValue::Int(n) => Ok(*n),
        _ => Err(ManifestError::at_line(
            line_no,
            format!("expected non-negative integer value for `{field}`"),
        )),
    }
}

fn expect_string_array(
    v: &TomlValue,
    field: &str,
    line_no: usize,
) -> Result<Vec<String>, ManifestError> {
    let TomlValue::Array(items) = v else {
        return Err(ManifestError::at_line(
            line_no,
            format!("expected array of strings for `{field}`"),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            TomlValue::Str(s) => out.push(s.clone()),
            _ => {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("expected string element inside `{field}` array"),
                ));
            }
        }
    }
    Ok(out)
}

/// Joins multi-line `[...]` array / `{...}` inline-table statements while stripping
/// TOML `#` comments outside string literals, preserving the starting 1-based line number.
pub(crate) fn collect_logical_lines(input: &str) -> Result<Vec<(usize, String)>, ManifestError> {
    let mut logical: Vec<(usize, String)> = Vec::new();
    let mut current = String::new();
    let mut start_line = 0usize;
    let mut bracket_depth: i32 = 0;
    let mut brace_depth: i32 = 0;

    for (idx, raw_line) in input.lines().enumerate() {
        let line_no = idx + 1;
        let stripped = strip_toml_comment(raw_line, line_no)?;
        let trimmed = stripped.trim();
        if trimmed.is_empty() && bracket_depth == 0 && brace_depth == 0 {
            continue;
        }
        if current.is_empty() {
            start_line = line_no;
        } else if !trimmed.is_empty() {
            current.push(' ');
        }
        current.push_str(trimmed);

        let (d_brack, d_brace) = scan_delimiters(trimmed, line_no)?;
        bracket_depth += d_brack;
        brace_depth += d_brace;
        if bracket_depth < 0 || brace_depth < 0 {
            return Err(ManifestError::at_line(
                line_no,
                "unexpected closing delimiter `]` or `}`",
            ));
        }
        if bracket_depth == 0 && brace_depth == 0 {
            logical.push((start_line, std::mem::take(&mut current)));
        }
    }

    if bracket_depth != 0 || brace_depth != 0 {
        return Err(ManifestError::at_line(
            start_line,
            "unclosed `[` array or `{` inline table before end of file",
        ));
    }
    Ok(logical)
}

fn strip_toml_comment(line: &str, line_no: usize) -> Result<&str, ManifestError> {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'#' => return Ok(&line[..i]),
                _ => {}
            }
        }
        i += 1;
    }
    if in_double || in_single {
        return Err(ManifestError::at_line(
            line_no,
            "unterminated string literal",
        ));
    }
    Ok(line)
}

fn scan_delimiters(s: &str, line_no: usize) -> Result<(i32, i32), ManifestError> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_double = false;
    let mut in_single = false;
    let mut d_brack = 0i32;
    let mut d_brace = 0i32;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                in_single = false;
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'[' => d_brack += 1,
                b']' => d_brack -= 1,
                b'{' => d_brace += 1,
                b'}' => d_brace -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    if in_double || in_single {
        return Err(ManifestError::at_line(
            line_no,
            "unterminated string literal",
        ));
    }
    Ok((d_brack, d_brace))
}

fn parse_header_segments(inner: &str, line_no: usize) -> Result<Vec<String>, ManifestError> {
    let mut segments = Vec::new();
    let mut rest = inner.trim();
    if rest.is_empty() {
        return Err(ManifestError::at_line(line_no, "empty section header `[]`"));
    }
    loop {
        rest = rest.trim_start();
        let (seg, after) = parse_key_token(rest, line_no)?;
        segments.push(seg);
        let after = after.trim_start();
        if after.is_empty() {
            break;
        }
        if let Some(next) = after.strip_prefix('.') {
            rest = next;
        } else {
            return Err(ManifestError::at_line(
                line_no,
                format!("unexpected token `{after}` in section header"),
            ));
        }
    }
    Ok(segments)
}

pub(crate) fn split_key_value(line: &str, line_no: usize) -> Result<(String, &str), ManifestError> {
    let (key, rest) = parse_key_token(line.trim_start(), line_no)?;
    let rest = rest.trim_start();
    let Some(val_part) = rest.strip_prefix('=') else {
        return Err(ManifestError::at_line(
            line_no,
            format!("expected `=` after key `{key}`"),
        ));
    };
    Ok((key, val_part.trim()))
}

fn parse_key_token(s: &str, line_no: usize) -> Result<(String, &str), ManifestError> {
    if s.starts_with('"') || s.starts_with('\'') {
        return parse_string_prefix(s, line_no);
    }
    let end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
        .unwrap_or(s.len());
    if end == 0 {
        return Err(ManifestError::at_line(
            line_no,
            format!("expected key name near `{s}`"),
        ));
    }
    Ok((s[..end].to_string(), &s[end..]))
}

pub(crate) fn parse_toml_value(s: &str, line_no: usize) -> Result<TomlValue, ManifestError> {
    let (val, rest) = parse_value_prefix(s.trim(), line_no)?;
    if !rest.trim().is_empty() {
        return Err(ManifestError::at_line(
            line_no,
            format!("unexpected trailing characters `{}`", rest.trim()),
        ));
    }
    Ok(val)
}

fn parse_value_prefix(s: &str, line_no: usize) -> Result<(TomlValue, &str), ManifestError> {
    let s = s.trim_start();
    if s.is_empty() {
        return Err(ManifestError::at_line(line_no, "missing value after `=`"));
    }
    if s.starts_with('"') || s.starts_with('\'') {
        let (st, rest) = parse_string_prefix(s, line_no)?;
        return Ok((TomlValue::Str(st), rest));
    }
    if let Some(after_open) = s.strip_prefix('[') {
        let mut items = Vec::new();
        let mut rest = after_open.trim_start();
        if let Some(after_close) = rest.strip_prefix(']') {
            return Ok((TomlValue::Array(items), after_close));
        }
        loop {
            let (item, next) = parse_value_prefix(rest, line_no)?;
            items.push(item);
            rest = next.trim_start();
            if let Some(after_close) = rest.strip_prefix(']') {
                return Ok((TomlValue::Array(items), after_close));
            }
            if let Some(after_comma) = rest.strip_prefix(',') {
                rest = after_comma.trim_start();
                if let Some(after_close) = rest.strip_prefix(']') {
                    return Ok((TomlValue::Array(items), after_close));
                }
            } else {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("expected `,` or `]` inside array near `{rest}`"),
                ));
            }
        }
    }
    if let Some(after_open) = s.strip_prefix('{') {
        let mut map = BTreeMap::new();
        let mut rest = after_open.trim_start();
        if let Some(after_close) = rest.strip_prefix('}') {
            return Ok((TomlValue::InlineTable(map), after_close));
        }
        loop {
            let (k, after_k) = parse_key_token(rest, line_no)?;
            let after_k = after_k.trim_start();
            let Some(after_eq) = after_k.strip_prefix('=') else {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("expected `=` after inline table key `{k}`"),
                ));
            };
            let (v, next) = parse_value_prefix(after_eq.trim_start(), line_no)?;
            if map.insert(k.clone(), v).is_some() {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("duplicate key `{k}` inside inline table"),
                ));
            }
            rest = next.trim_start();
            if let Some(after_close) = rest.strip_prefix('}') {
                return Ok((TomlValue::InlineTable(map), after_close));
            }
            if let Some(after_comma) = rest.strip_prefix(',') {
                rest = after_comma.trim_start();
                if let Some(after_close) = rest.strip_prefix('}') {
                    return Ok((TomlValue::InlineTable(map), after_close));
                }
            } else {
                return Err(ManifestError::at_line(
                    line_no,
                    format!("expected `,` or `}}` inside inline table near `{rest}`"),
                ));
            }
        }
    }

    // Bare scalar: bool or integer
    let end = s
        .find(|c: char| c.is_whitespace() || c == ',' || c == ']' || c == '}')
        .unwrap_or(s.len());
    let tok = &s[..end];
    let rest = &s[end..];
    if tok == "true" {
        return Ok((TomlValue::Bool(true), rest));
    }
    if tok == "false" {
        return Ok((TomlValue::Bool(false), rest));
    }
    let clean_int: String = tok.chars().filter(|&c| c != '_').collect();
    if !clean_int.is_empty() && clean_int.bytes().all(|b| b.is_ascii_digit()) {
        let parsed = clean_int.parse::<u64>().map_err(|_| {
            ManifestError::at_line(line_no, format!("integer literal out of range: `{tok}`"))
        })?;
        return Ok((TomlValue::Int(parsed), rest));
    }
    Err(ManifestError::at_line(
        line_no,
        format!("invalid TOML value `{tok}`"),
    ))
}

fn parse_string_prefix(s: &str, line_no: usize) -> Result<(String, &str), ManifestError> {
    if let Some(after) = s.strip_prefix('\'') {
        let Some(end) = after.find('\'') else {
            return Err(ManifestError::at_line(
                line_no,
                "unterminated single-quoted string",
            ));
        };
        return Ok((after[..end].to_string(), &after[end + 1..]));
    }
    let Some(after) = s.strip_prefix('"') else {
        return Err(ManifestError::at_line(
            line_no,
            "expected quoted string literal",
        ));
    };
    let mut out = String::new();
    let mut chars = after.char_indices();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Ok((out, &after[idx + 1..])),
            '\\' => {
                let Some((_, esc)) = chars.next() else {
                    return Err(ManifestError::at_line(
                        line_no,
                        "trailing backslash in string literal",
                    ));
                };
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            let Some((_, h)) = chars.next() else {
                                return Err(ManifestError::at_line(
                                    line_no,
                                    "truncated \\uXXXX unicode escape",
                                ));
                            };
                            hex.push(h);
                        }
                        let code = u32::from_str_radix(&hex, 16).map_err(|_| {
                            ManifestError::at_line(
                                line_no,
                                format!("invalid \\u{hex} unicode escape"),
                            )
                        })?;
                        let decoded = char::from_u32(code).ok_or_else(|| {
                            ManifestError::at_line(
                                line_no,
                                format!("invalid unicode scalar value \\u{hex}"),
                            )
                        })?;
                        out.push(decoded);
                    }
                    other => {
                        return Err(ManifestError::at_line(
                            line_no,
                            format!("unsupported escape sequence `\\{other}`"),
                        ));
                    }
                }
            }
            c if (c as u32) < 0x20 && c != '\t' => {
                return Err(ManifestError::at_line(
                    line_no,
                    "unescaped control character in string literal",
                ));
            }
            c => out.push(c),
        }
    }
    Err(ManifestError::at_line(
        line_no,
        "unterminated double-quoted string",
    ))
}

/// Formats a string as a properly escaped TOML double-quoted literal.
pub(crate) fn format_toml_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn format_toml_key(k: &str) -> String {
    if !k.is_empty()
        && k.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        k.to_string()
    } else {
        format_toml_string(k)
    }
}

pub(crate) fn format_toml_string_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format_toml_string(item));
    }
    out.push(']');
    out
}
