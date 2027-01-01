//! Salsa-Inspired Demand-Driven Incremental Query Compilation Engine (`QueryDb`).
//!
//! Caches every compiler phase with monotonic [`Revision`] tracking, fine-grained
//! dependency edges, and **early-cutoff invalidation**:
//!
//! ```text
//! ModuleSource(M) ──► CanonicalSource(M) ──► ParseModule(M) ──► VerifyModule(M)
//!                                                                     │
//! BuildOptions ────────────────────────────────────────────┐          ▼
//!                                                          │      LowerNir(M)
//!                                                          │          │
//!                                                          ▼          ▼
//!                                                    CompileObj(M) ◄─ SemanticHash(M)
//! ```
//!
//! Key guarantees:
//! - **Early-cutoff invalidation**: Editing comments, blank lines, or whitespace — or
//!   modifying an unrelated module or unused private function — stops propagation as soon
//!   as a query produces an equal value (`new_val == old_val`), preserving `changed_at`
//!   so downstream `verify_module`, `lower_nir`, `semantic_hash`, and `compile_obj` stay
//!   cached. Linked executables also revalidate the external toolchain recipe.
//! - **Per-function & per-module BLAKE3 semantic fingerprints**: Computes both module-level
//!   canonical NIR BLAKE3-256 digests and per-function semantic hashes.
//! - **Cross-process persistent caching**: Composes directly with
//!   [`crate::lockpkg::ContentCache`] so cold process restarts recover verified `.noeb` v2,
//!   `.ll`, and `.o` artifacts directly from disk; executables resolve the link job before lookup.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::ir::Module as N1Module;
use crate::is_sys_dialect;
use crate::lockpkg::{content_symbol_prefix, ArtifactKey, ContentCache};
use crate::nir::{
    blake3_256, compile_nir_llvm, digest_to_hex, emit_llvm_ir_detailed, encode_canonical_payload,
    encode_noeb_v2, lower_n1_module, lower_n2_module, CrateType, LlvmBuildOptions, NirDialect,
    NirFunction, NirModule, TargetSpec,
};
use crate::parser::parse_noe;
use crate::sys::frontend::{
    enforce_app_iron_law, lower_frontend_source, lower_frontend_source_with_loader,
    MemoryModuleLoader,
};
use crate::sys::{parse_sys_noe, verify_sys_module, ProofCertificate, Rhs, Stmt, SysModule};

static TEMP_OBJ_SEQ: AtomicU64 = AtomicU64::new(0);

/// Monotonic Salsa-style database revision incremented on every distinct input mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Revision(pub u64);

impl Revision {
    pub const ZERO: Self = Self(0);
    pub const INITIAL: Self = Self(1);

    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

impl fmt::Display for Revision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rev#{}", self.0)
    }
}

/// Telemetry counters exposed by [`QueryDb`] for observability and performance regression tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueryStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub early_cutoffs: u64,
    pub disk_cache_hits: u64,
}

impl QueryStats {
    /// Returns the delta `(after - before)` between two [`QueryStats`] snapshots.
    pub fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            cache_hits: self.cache_hits.saturating_sub(earlier.cache_hits),
            cache_misses: self.cache_misses.saturating_sub(earlier.cache_misses),
            early_cutoffs: self.early_cutoffs.saturating_sub(earlier.early_cutoffs),
            disk_cache_hits: self.disk_cache_hits.saturating_sub(earlier.disk_cache_hits),
        }
    }
}

/// Node identifier in the [`QueryDb`] fine-grained dependency graph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QueryKey {
    /// Input: raw `.noe` source text of a workspace module.
    ModuleSource(String),
    /// Input: compiler [`LlvmBuildOptions`] (target, crate type, optimization level, flags).
    BuildOptions,
    /// Derived: comment-stripped, whitespace-normalized canonical frontend source for imports.
    CanonicalSource(String),
    /// Derived: parsed AST (`!N2` [`SysModule`] or `!N1` [`N1Module`]).
    ParseModule(String),
    /// Derived: Octagon/Presburger formal verification certificate & zero-unsafe audit.
    VerifyModule(String),
    /// Derived: lowered canonical typed SSA/CFG [`NirModule`].
    LowerNir(String),
    /// Derived: canonical BLAKE3-256 module + per-function semantic fingerprint.
    SemanticHash(String),
    /// Derived: Direct LLVM 18 compiled artifact (`.noeb` v2 + `.ll` + `.o`/`.so`/`.a`).
    CompileObj(String),
}

impl fmt::Display for QueryKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModuleSource(m) => write!(f, "module_source({m})"),
            Self::BuildOptions => write!(f, "build_options"),
            Self::CanonicalSource(m) => write!(f, "canonical_source({m})"),
            Self::ParseModule(m) => write!(f, "parse_module({m})"),
            Self::VerifyModule(m) => write!(f, "verify_module({m})"),
            Self::LowerNir(m) => write!(f, "lower_nir({m})"),
            Self::SemanticHash(m) => write!(f, "semantic_hash({m})"),
            Self::CompileObj(m) => write!(f, "compile_obj({m})"),
        }
    }
}

/// Structured error returned by [`QueryDb`] queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryError {
    ModuleNotFound(String),
    ParseFailed { module: String, message: String },
    VerifyFailed { module: String, message: String },
    LowerFailed { module: String, message: String },
    CompileFailed { module: String, message: String },
    CacheError(String),
    CycleDetected(Vec<QueryKey>),
    Io(String),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModuleNotFound(m) => write!(f, "query error: module `{m}` not found in QueryDb"),
            Self::ParseFailed { module, message } => {
                write!(f, "query error: parse_module(`{module}`) failed: {message}")
            }
            Self::VerifyFailed { module, message } => {
                write!(
                    f,
                    "query error: verify_module(`{module}`) failed: {message}"
                )
            }
            Self::LowerFailed { module, message } => {
                write!(f, "query error: lower_nir(`{module}`) failed: {message}")
            }
            Self::CompileFailed { module, message } => {
                write!(f, "query error: compile_obj(`{module}`) failed: {message}")
            }
            Self::CacheError(msg) => write!(f, "query cache error: {msg}"),
            Self::CycleDetected(chain) => {
                let parts: Vec<String> = chain.iter().map(ToString::to_string).collect();
                write!(f, "query cycle detected: {}", parts.join(" -> "))
            }
            Self::Io(msg) => write!(f, "query I/O error: {msg}"),
        }
    }
}

impl std::error::Error for QueryError {}

/// Parsed AST cached by `parse_module`.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedAst {
    SysN2(SysModule),
    ReflexN1(N1Module),
}

impl ParsedAst {
    pub fn dialect(&self) -> NirDialect {
        match self {
            Self::SysN2(_) => NirDialect::SystemsN2,
            Self::ReflexN1(_) => NirDialect::ReflexN1,
        }
    }

    pub fn function_count(&self) -> usize {
        match self {
            Self::SysN2(m) => m.functions.len(),
            Self::ReflexN1(_) => 1,
        }
    }
}

/// Formal Octagon/Presburger verification certificate cached by `verify_module`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedModule {
    pub module: String,
    pub dialect: NirDialect,
    pub certificate: Option<ProofCertificate>,
    pub eliminated_bounds_checks: usize,
    pub zero_unsafe: bool,
}

/// Canonical semantic BLAKE3-256 fingerprint cached by `semantic_hash`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleFingerprint {
    /// Canonical 64-hex BLAKE3-256 structural hash of the full lowered [`NirModule`].
    pub module_blake3: String,
    /// Per-function canonical 64-hex BLAKE3-256 semantic hashes keyed by function name.
    pub function_blake3: BTreeMap<String, String>,
    /// Sorted list of exported function names.
    pub exports: Vec<String>,
}

/// Compiled native/IR artifact cached by `compile_obj`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledModuleArtifact {
    pub module: String,
    pub semantic_hash: String,
    pub cache_key: String,
    pub crate_type: CrateType,
    pub target: String,
    pub compiler: String,
    pub noeb_v2_bytes: Vec<u8>,
    pub llvm_ir: String,
    pub object_bytes: Vec<u8>,
    pub eliminated_bounds_checks: usize,
    pub zero_unsafe: bool,
    pub from_disk_cache: bool,
}

/// Summary returned by [`QueryDb::build_workspace`] across all registered modules.
#[derive(Debug, Clone)]
pub struct WorkspaceBuildReport {
    pub revision: Revision,
    pub artifacts: BTreeMap<String, CompiledModuleArtifact>,
    pub stats_delta: QueryStats,
    pub recompiled_modules: Vec<String>,
    pub cached_modules: Vec<String>,
    pub elapsed_micros: u128,
}

#[derive(Debug, Clone)]
struct InputCell<V> {
    value: V,
    changed_at: Revision,
}

#[derive(Debug, Clone)]
struct QueryMemo<V> {
    value: V,
    changed_at: Revision,
    verified_at: Revision,
    dependencies: Vec<QueryKey>,
    executions: u64,
}

/// Salsa-inspired demand-driven incremental compilation database.
pub struct QueryDb {
    revision: Revision,
    modules: BTreeMap<String, InputCell<String>>,
    build_options: InputCell<LlvmBuildOptions>,
    isolated_symbol_prefixes: bool,
    disk_cache: Option<ContentCache>,

    canonical_memos: BTreeMap<String, QueryMemo<String>>,
    parse_memos: BTreeMap<String, QueryMemo<ParsedAst>>,
    verify_memos: BTreeMap<String, QueryMemo<VerifiedModule>>,
    nir_memos: BTreeMap<String, QueryMemo<NirModule>>,
    hash_memos: BTreeMap<String, QueryMemo<ModuleFingerprint>>,
    obj_memos: BTreeMap<String, QueryMemo<CompiledModuleArtifact>>,

    stats: QueryStats,
    llvm_compilations: u64,
}

impl Default for QueryDb {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryDb {
    /// Creates an in-memory [`QueryDb`] targeting host relocatable `.o` objects (`CrateType::Obj`).
    pub fn new() -> Self {
        let mut target = TargetSpec::host();
        target.opt_level = 2;
        let opts = LlvmBuildOptions {
            target,
            crate_type: CrateType::Obj,
            symbol_prefix: "noesis".to_string(),
            run_nir_opt: true,
            ..LlvmBuildOptions::default()
        };
        Self {
            revision: Revision::INITIAL,
            modules: BTreeMap::new(),
            build_options: InputCell {
                value: opts,
                changed_at: Revision::INITIAL,
            },
            isolated_symbol_prefixes: false,
            disk_cache: None,
            canonical_memos: BTreeMap::new(),
            parse_memos: BTreeMap::new(),
            verify_memos: BTreeMap::new(),
            nir_memos: BTreeMap::new(),
            hash_memos: BTreeMap::new(),
            obj_memos: BTreeMap::new(),
            stats: QueryStats::default(),
            llvm_compilations: 0,
        }
    }

    /// Creates a [`QueryDb`] backed by a persistent content-addressed [`ContentCache`]
    /// directory on disk for instant cold-restart recovery.
    pub fn with_disk_cache(cache_dir: impl Into<PathBuf>) -> Result<Self, QueryError> {
        let cache =
            ContentCache::new(cache_dir).map_err(|e| QueryError::CacheError(e.to_string()))?;
        let mut db = Self::new();
        db.disk_cache = Some(cache);
        Ok(db)
    }

    /// Attaches an existing [`ContentCache`] instance to this [`QueryDb`].
    pub fn attach_disk_cache(mut self, cache: ContentCache) -> Self {
        self.disk_cache = Some(cache);
        self
    }

    /// Configures initial [`LlvmBuildOptions`] via builder style.
    pub fn with_build_options(mut self, options: LlvmBuildOptions) -> Self {
        self.build_options = InputCell {
            value: options,
            changed_at: self.revision,
        };
        self
    }

    /// Enables or disables content-addressed per-module symbol prefixes
    /// (`noesis_<module>_<hash12>`) during `compile_obj`.
    pub fn with_isolated_symbol_prefixes(mut self, enabled: bool) -> Self {
        self.isolated_symbol_prefixes = enabled;
        self
    }

    /// Returns the current monotonic database revision.
    pub fn current_revision(&self) -> Revision {
        self.revision
    }

    /// Returns cumulative query execution statistics.
    pub fn stats(&self) -> QueryStats {
        self.stats
    }

    /// Resets query counters to zero (useful before measuring a warm incremental step).
    pub fn reset_stats(&mut self) {
        self.stats = QueryStats::default();
    }

    /// Total number of actual Direct LLVM 18 backend invocations performed by this DB
    /// (excluding both in-memory memo hits and disk [`ContentCache`] hits).
    pub fn llvm_compile_count(&self) -> u64 {
        self.llvm_compilations
    }

    /// Accesses the attached persistent [`ContentCache`], if configured.
    pub fn disk_cache(&self) -> Option<&ContentCache> {
        self.disk_cache.as_ref()
    }

    /// Mutably accesses the attached persistent [`ContentCache`], if configured.
    pub fn disk_cache_mut(&mut self) -> Option<&mut ContentCache> {
        self.disk_cache.as_mut()
    }

    /// Lists all registered module names in deterministic sorted order.
    pub fn module_names(&self) -> Vec<String> {
        self.modules.keys().cloned().collect()
    }

    /// Inserts or updates a module's source text.
    ///
    /// If the exact same source string is already stored, this is a zero-cost no-op and
    /// does not advance [`Self::current_revision`]. Otherwise advances the revision and
    /// marks only `ModuleSource(module)` as changed at the new revision.
    pub fn set_module_source(
        &mut self,
        module: impl Into<String>,
        source: impl Into<String>,
    ) -> Revision {
        let name = module.into();
        let src = source.into();
        if let Some(existing) = self.modules.get(&name) {
            if existing.value == src {
                return self.revision;
            }
        }
        self.revision = self.revision.next();
        self.modules.insert(
            name,
            InputCell {
                value: src,
                changed_at: self.revision,
            },
        );
        self.revision
    }

    /// Removes a module from the workspace, advancing the revision if it existed.
    pub fn remove_module(&mut self, module: &str) -> Revision {
        if self.modules.remove(module).is_some() {
            self.revision = self.revision.next();
            self.canonical_memos.remove(module);
            self.parse_memos.remove(module);
            self.verify_memos.remove(module);
            self.nir_memos.remove(module);
            self.hash_memos.remove(module);
            self.obj_memos.remove(module);
        }
        self.revision
    }

    /// Updates [`LlvmBuildOptions`]. Only `compile_obj` queries depend on `BuildOptions`;
    /// `parse_module`, `verify_module`, `lower_nir`, and `semantic_hash` remain 100% cached.
    pub fn set_build_options(&mut self, options: LlvmBuildOptions) -> Revision {
        if llvm_build_options_eq(&self.build_options.value, &options) {
            return self.revision;
        }
        self.revision = self.revision.next();
        self.build_options = InputCell {
            value: options,
            changed_at: self.revision,
        };
        self.revision
    }

    /// Returns the number of times a specific derived query was actually recomputed.
    pub fn query_executions(&self, key: &QueryKey) -> u64 {
        match key {
            QueryKey::ModuleSource(_) | QueryKey::BuildOptions => 0,
            QueryKey::CanonicalSource(m) => self
                .canonical_memos
                .get(m)
                .map_or(0, |memo| memo.executions),
            QueryKey::ParseModule(m) => self.parse_memos.get(m).map_or(0, |memo| memo.executions),
            QueryKey::VerifyModule(m) => self.verify_memos.get(m).map_or(0, |memo| memo.executions),
            QueryKey::LowerNir(m) => self.nir_memos.get(m).map_or(0, |memo| memo.executions),
            QueryKey::SemanticHash(m) => self.hash_memos.get(m).map_or(0, |memo| memo.executions),
            QueryKey::CompileObj(m) => self.obj_memos.get(m).map_or(0, |memo| memo.executions),
        }
    }

    /// Returns the last revision at which `key`'s output value semantically changed.
    pub fn query_changed_at(&self, key: &QueryKey) -> Option<Revision> {
        match key {
            QueryKey::ModuleSource(m) => self.modules.get(m).map(|c| c.changed_at),
            QueryKey::BuildOptions => Some(self.build_options.changed_at),
            QueryKey::CanonicalSource(m) => self.canonical_memos.get(m).map(|memo| memo.changed_at),
            QueryKey::ParseModule(m) => self.parse_memos.get(m).map(|memo| memo.changed_at),
            QueryKey::VerifyModule(m) => self.verify_memos.get(m).map(|memo| memo.changed_at),
            QueryKey::LowerNir(m) => self.nir_memos.get(m).map(|memo| memo.changed_at),
            QueryKey::SemanticHash(m) => self.hash_memos.get(m).map(|memo| memo.changed_at),
            QueryKey::CompileObj(m) => self.obj_memos.get(m).map(|memo| memo.changed_at),
        }
    }

    /// Returns the last revision at which `key` was verified up-to-date.
    pub fn query_verified_at(&self, key: &QueryKey) -> Option<Revision> {
        match key {
            QueryKey::ModuleSource(m) => self.modules.get(m).map(|_| self.revision),
            QueryKey::BuildOptions => Some(self.revision),
            QueryKey::CanonicalSource(m) => {
                self.canonical_memos.get(m).map(|memo| memo.verified_at)
            }
            QueryKey::ParseModule(m) => self.parse_memos.get(m).map(|memo| memo.verified_at),
            QueryKey::VerifyModule(m) => self.verify_memos.get(m).map(|memo| memo.verified_at),
            QueryKey::LowerNir(m) => self.nir_memos.get(m).map(|memo| memo.verified_at),
            QueryKey::SemanticHash(m) => self.hash_memos.get(m).map(|memo| memo.verified_at),
            QueryKey::CompileObj(m) => self.obj_memos.get(m).map(|memo| memo.verified_at),
        }
    }

    /// Returns the recorded upstream dependency edges of `key`.
    pub fn query_dependencies(&self, key: &QueryKey) -> Option<Vec<QueryKey>> {
        match key {
            QueryKey::ModuleSource(_) | QueryKey::BuildOptions => Some(Vec::new()),
            QueryKey::CanonicalSource(m) => self
                .canonical_memos
                .get(m)
                .map(|memo| memo.dependencies.clone()),
            QueryKey::ParseModule(m) => self
                .parse_memos
                .get(m)
                .map(|memo| memo.dependencies.clone()),
            QueryKey::VerifyModule(m) => self
                .verify_memos
                .get(m)
                .map(|memo| memo.dependencies.clone()),
            QueryKey::LowerNir(m) => self.nir_memos.get(m).map(|memo| memo.dependencies.clone()),
            QueryKey::SemanticHash(m) => {
                self.hash_memos.get(m).map(|memo| memo.dependencies.clone())
            }
            QueryKey::CompileObj(m) => self.obj_memos.get(m).map(|memo| memo.dependencies.clone()),
        }
    }

    /// Exports the full recorded fine-grained query dependency graph.
    pub fn dependency_graph(&self) -> BTreeMap<QueryKey, Vec<QueryKey>> {
        let mut graph = BTreeMap::new();
        for (m, memo) in &self.canonical_memos {
            graph.insert(
                QueryKey::CanonicalSource(m.clone()),
                memo.dependencies.clone(),
            );
        }
        for (m, memo) in &self.parse_memos {
            graph.insert(QueryKey::ParseModule(m.clone()), memo.dependencies.clone());
        }
        for (m, memo) in &self.verify_memos {
            graph.insert(QueryKey::VerifyModule(m.clone()), memo.dependencies.clone());
        }
        for (m, memo) in &self.nir_memos {
            graph.insert(QueryKey::LowerNir(m.clone()), memo.dependencies.clone());
        }
        for (m, memo) in &self.hash_memos {
            graph.insert(QueryKey::SemanticHash(m.clone()), memo.dependencies.clone());
        }
        for (m, memo) in &self.obj_memos {
            graph.insert(QueryKey::CompileObj(m.clone()), memo.dependencies.clone());
        }
        graph
    }

    // -------------------------------------------------------------------------
    // Public Demand-Driven Query Entrypoints
    // -------------------------------------------------------------------------

    /// Demand-driven query: parses `module` into its canonical AST (`!N2` or `!N1`),
    /// resolving any `use` imports through tracked [`QueryKey::CanonicalSource`] edges.
    pub fn parse_module(&mut self, module: &str) -> Result<ParsedAst, QueryError> {
        let mut stack = Vec::new();
        self.eval_parse_module(module, &mut stack)?;
        Ok(self.parse_memos[module].value.clone())
    }

    /// Demand-driven query: runs Octagon/Presburger formal verification (`verify_sys_module`)
    /// and zero-`unsafe` iron-law checking on `module`.
    pub fn verify_module(&mut self, module: &str) -> Result<VerifiedModule, QueryError> {
        let mut stack = Vec::new();
        self.eval_verify_module(module, &mut stack)?;
        Ok(self.verify_memos[module].value.clone())
    }

    /// Demand-driven query: lowers verified `module` into canonical typed SSA/CFG [`NirModule`].
    pub fn lower_nir(&mut self, module: &str) -> Result<NirModule, QueryError> {
        let mut stack = Vec::new();
        self.eval_lower_nir(module, &mut stack)?;
        Ok(self.nir_memos[module].value.clone())
    }

    /// Demand-driven query: computes canonical BLAKE3-256 module and per-function hashes.
    pub fn semantic_hash(&mut self, module: &str) -> Result<ModuleFingerprint, QueryError> {
        let mut stack = Vec::new();
        self.eval_semantic_hash(module, &mut stack)?;
        Ok(self.hash_memos[module].value.clone())
    }

    /// Demand-driven query: compiles `module` to Direct LLVM 18 `.o`/`.ll` + `.noeb` v2,
    /// consulting in-memory Salsa memos first and persistent [`ContentCache`] on cold restarts.
    pub fn compile_obj(&mut self, module: &str) -> Result<CompiledModuleArtifact, QueryError> {
        let mut stack = Vec::new();
        self.eval_compile_obj(module, &mut stack)?;
        Ok(self.obj_memos[module].value.clone())
    }

    /// Incrementally builds every registered module in deterministic sorted order, returning
    /// exact per-module cache vs recompile attribution and measured wall-clock latency.
    pub fn build_workspace(&mut self) -> Result<WorkspaceBuildReport, QueryError> {
        let started = Instant::now();
        let before_stats = self.stats;
        let names = self.module_names();
        let mut artifacts = BTreeMap::new();
        let mut recompiled_modules = Vec::new();
        let mut cached_modules = Vec::new();

        for name in names {
            let prev_execs = self.query_executions(&QueryKey::CompileObj(name.clone()));
            let art = self.compile_obj(&name)?;
            let new_execs = self.query_executions(&QueryKey::CompileObj(name.clone()));
            if new_execs > prev_execs && !art.from_disk_cache {
                recompiled_modules.push(name.clone());
            } else {
                cached_modules.push(name.clone());
            }
            artifacts.insert(name, art);
        }

        let elapsed_micros = started.elapsed().as_micros();
        Ok(WorkspaceBuildReport {
            revision: self.revision,
            artifacts,
            stats_delta: self.stats.delta_since(&before_stats),
            recompiled_modules,
            cached_modules,
            elapsed_micros,
        })
    }

    // -------------------------------------------------------------------------
    // Internal Salsa Memo Validation & Early-Cutoff Engine
    // -------------------------------------------------------------------------

    fn ensure_dep_changed_at(
        &mut self,
        dep: &QueryKey,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Option<Revision>, QueryError> {
        match dep {
            QueryKey::ModuleSource(m) => Ok(self.modules.get(m).map(|c| c.changed_at)),
            QueryKey::BuildOptions => Ok(Some(self.build_options.changed_at)),
            QueryKey::CanonicalSource(m) => {
                if !self.modules.contains_key(m) {
                    return Ok(None);
                }
                self.eval_canonical_source(m, stack).map(Some)
            }
            QueryKey::ParseModule(m) => {
                if !self.modules.contains_key(m) {
                    return Ok(None);
                }
                self.eval_parse_module(m, stack).map(Some)
            }
            QueryKey::VerifyModule(m) => {
                if !self.modules.contains_key(m) {
                    return Ok(None);
                }
                self.eval_verify_module(m, stack).map(Some)
            }
            QueryKey::LowerNir(m) => {
                if !self.modules.contains_key(m) {
                    return Ok(None);
                }
                self.eval_lower_nir(m, stack).map(Some)
            }
            QueryKey::SemanticHash(m) => {
                if !self.modules.contains_key(m) {
                    return Ok(None);
                }
                self.eval_semantic_hash(m, stack).map(Some)
            }
            QueryKey::CompileObj(m) => {
                if !self.modules.contains_key(m) {
                    return Ok(None);
                }
                self.eval_compile_obj(m, stack).map(Some)
            }
        }
    }

    /// Checks whether all recorded dependencies of a memo are unchanged since `verified_at`.
    fn deps_unchanged(
        &mut self,
        deps: &[QueryKey],
        verified_at: Revision,
        stack: &mut Vec<QueryKey>,
    ) -> Result<bool, QueryError> {
        for dep in deps {
            match self.ensure_dep_changed_at(dep, stack)? {
                Some(dep_changed_at) if dep_changed_at <= verified_at => {}
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    fn push_cycle_guard(key: QueryKey, stack: &mut Vec<QueryKey>) -> Result<(), QueryError> {
        if let Some(pos) = stack.iter().position(|k| k == &key) {
            let mut cycle = stack[pos..].to_vec();
            cycle.push(key);
            return Err(QueryError::CycleDetected(cycle));
        }
        stack.push(key);
        Ok(())
    }

    fn eval_canonical_source(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let key = QueryKey::CanonicalSource(module.to_string());
        Self::push_cycle_guard(key, stack)?;
        let res = self.eval_canonical_source_inner(module, stack);
        stack.pop();
        res
    }

    fn eval_canonical_source_inner(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let current_rev = self.revision;
        if let Some(memo) = self.canonical_memos.get(module) {
            if memo.verified_at == current_rev {
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
            let deps = memo.dependencies.clone();
            let verified_at = memo.verified_at;
            if self.deps_unchanged(&deps, verified_at, stack)? {
                let memo = self.canonical_memos.get_mut(module).unwrap();
                memo.verified_at = current_rev;
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
        }

        let raw_src = self
            .modules
            .get(module)
            .map(|c| c.value.clone())
            .ok_or_else(|| QueryError::ModuleNotFound(module.to_string()))?;

        self.stats.cache_misses += 1;
        let normalized = normalize_source_for_early_cutoff(&raw_src);
        let deps = vec![QueryKey::ModuleSource(module.to_string())];

        if let Some(old) = self.canonical_memos.get_mut(module) {
            old.executions += 1;
            old.verified_at = current_rev;
            old.dependencies = deps;
            if old.value == normalized {
                self.stats.early_cutoffs += 1;
                return Ok(old.changed_at);
            }
            old.value = normalized;
            old.changed_at = current_rev;
            Ok(current_rev)
        } else {
            self.canonical_memos.insert(
                module.to_string(),
                QueryMemo {
                    value: normalized,
                    changed_at: current_rev,
                    verified_at: current_rev,
                    dependencies: deps,
                    executions: 1,
                },
            );
            Ok(current_rev)
        }
    }

    fn eval_parse_module(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let key = QueryKey::ParseModule(module.to_string());
        Self::push_cycle_guard(key, stack)?;
        let res = self.eval_parse_module_inner(module, stack);
        stack.pop();
        res
    }

    fn eval_parse_module_inner(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let current_rev = self.revision;
        if let Some(memo) = self.parse_memos.get(module) {
            if memo.verified_at == current_rev {
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
            let deps = memo.dependencies.clone();
            let verified_at = memo.verified_at;
            if self.deps_unchanged(&deps, verified_at, stack)? {
                let memo = self.parse_memos.get_mut(module).unwrap();
                memo.verified_at = current_rev;
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
        }

        let raw_src = self
            .modules
            .get(module)
            .map(|c| c.value.clone())
            .ok_or_else(|| QueryError::ModuleNotFound(module.to_string()))?;

        self.stats.cache_misses += 1;
        let mut deps = vec![QueryKey::ModuleSource(module.to_string())];

        let parsed = if is_sys_dialect(&raw_src) {
            let direct_imports = extract_use_modules(&raw_src);
            if !direct_imports.is_empty() {
                // Collect transitive `use` dependencies via tracked CanonicalSource queries so
                // comment/whitespace edits in imported modules hit early-cutoff without
                // re-parsing downstream importers!
                let mut loader = MemoryModuleLoader::new();
                let mut visited = BTreeSet::new();
                let mut imported_prefixes = Vec::new();
                visited.insert(module.to_string());
                let mut queue: Vec<String> = direct_imports;

                while let Some(dep_mod) = queue.pop() {
                    if !visited.insert(dep_mod.clone()) {
                        continue;
                    }
                    if !self.modules.contains_key(&dep_mod) {
                        return Err(QueryError::ParseFailed {
                            module: module.to_string(),
                            message: format!(
                                "imported module `{dep_mod}` not registered in QueryDb"
                            ),
                        });
                    }
                    self.eval_canonical_source(&dep_mod, stack)?;
                    deps.push(QueryKey::CanonicalSource(dep_mod.clone()));
                    imported_prefixes.push(format!("{}__", dep_mod.replace("::", "__")));
                    let dep_canon = self.canonical_memos[&dep_mod].value.clone();
                    for transitive in extract_use_modules(&dep_canon) {
                        if !visited.contains(&transitive) {
                            queue.push(transitive);
                        }
                    }
                    loader.insert(dep_mod, dep_canon);
                }

                let lowered = lower_frontend_source_with_loader(module, &raw_src, &loader)
                    .map_err(|e| QueryError::ParseFailed {
                        module: module.to_string(),
                        message: e.to_string(),
                    })?;
                let mut sys_mod = parse_sys_noe(&lowered).map_err(|e| QueryError::ParseFailed {
                    module: module.to_string(),
                    message: e.to_string(),
                })?;
                prune_unreachable_imported_functions(&mut sys_mod, &imported_prefixes);
                ParsedAst::SysN2(sys_mod)
            } else {
                // Fast path: direct canonical `!N2` parse; fallback to extended single-file
                // `!N2` frontend (handles `pub`, generics, structs, enums, consts) when needed.
                match parse_sys_noe(&raw_src) {
                    Ok(sys_mod) => ParsedAst::SysN2(sys_mod),
                    Err(direct_err) => {
                        if looks_like_extended_n2(&raw_src) {
                            let lowered = lower_frontend_source(&raw_src).map_err(|e| {
                                QueryError::ParseFailed {
                                    module: module.to_string(),
                                    message: e.to_string(),
                                }
                            })?;
                            let sys_mod =
                                parse_sys_noe(&lowered).map_err(|e| QueryError::ParseFailed {
                                    module: module.to_string(),
                                    message: e.to_string(),
                                })?;
                            ParsedAst::SysN2(sys_mod)
                        } else {
                            return Err(QueryError::ParseFailed {
                                module: module.to_string(),
                                message: direct_err.to_string(),
                            });
                        }
                    }
                }
            }
        } else {
            let n1 = parse_noe(&raw_src).map_err(|e| QueryError::ParseFailed {
                module: module.to_string(),
                message: e.to_string(),
            })?;
            ParsedAst::ReflexN1(n1)
        };

        if let Some(old) = self.parse_memos.get_mut(module) {
            old.executions += 1;
            old.verified_at = current_rev;
            old.dependencies = deps;
            if old.value == parsed {
                self.stats.early_cutoffs += 1;
                return Ok(old.changed_at);
            }
            old.value = parsed;
            old.changed_at = current_rev;
            Ok(current_rev)
        } else {
            self.parse_memos.insert(
                module.to_string(),
                QueryMemo {
                    value: parsed,
                    changed_at: current_rev,
                    verified_at: current_rev,
                    dependencies: deps,
                    executions: 1,
                },
            );
            Ok(current_rev)
        }
    }

    fn eval_verify_module(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let key = QueryKey::VerifyModule(module.to_string());
        Self::push_cycle_guard(key, stack)?;
        let res = self.eval_verify_module_inner(module, stack);
        stack.pop();
        res
    }

    fn eval_verify_module_inner(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let current_rev = self.revision;
        if let Some(memo) = self.verify_memos.get(module) {
            if memo.verified_at == current_rev {
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
            let deps = memo.dependencies.clone();
            let verified_at = memo.verified_at;
            if self.deps_unchanged(&deps, verified_at, stack)? {
                let memo = self.verify_memos.get_mut(module).unwrap();
                memo.verified_at = current_rev;
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
        }

        // Pull upstream parsed AST (may itself early-cutoff!).
        self.eval_parse_module(module, stack)?;
        let raw_src = self
            .modules
            .get(module)
            .map(|c| c.value.as_str())
            .ok_or_else(|| QueryError::ModuleNotFound(module.to_string()))?;

        self.stats.cache_misses += 1;
        let deps = vec![QueryKey::ParseModule(module.to_string())];

        let verified = match &self.parse_memos[module].value {
            ParsedAst::SysN2(sys_mod) => {
                enforce_app_iron_law(module, raw_src).map_err(|e| QueryError::VerifyFailed {
                    module: module.to_string(),
                    message: e.to_string(),
                })?;
                let cert = verify_sys_module(sys_mod).map_err(|e| QueryError::VerifyFailed {
                    module: module.to_string(),
                    message: e.to_string(),
                })?;
                let eliminated = cert.total_eliminated_bounds_checks();
                VerifiedModule {
                    module: module.to_string(),
                    dialect: NirDialect::SystemsN2,
                    certificate: Some(cert),
                    eliminated_bounds_checks: eliminated,
                    zero_unsafe: true,
                }
            }
            ParsedAst::ReflexN1(_) => VerifiedModule {
                module: module.to_string(),
                dialect: NirDialect::ReflexN1,
                certificate: None,
                eliminated_bounds_checks: 0,
                zero_unsafe: true,
            },
        };

        if let Some(old) = self.verify_memos.get_mut(module) {
            old.executions += 1;
            old.verified_at = current_rev;
            old.dependencies = deps;
            if old.value == verified {
                self.stats.early_cutoffs += 1;
                return Ok(old.changed_at);
            }
            old.value = verified;
            old.changed_at = current_rev;
            Ok(current_rev)
        } else {
            self.verify_memos.insert(
                module.to_string(),
                QueryMemo {
                    value: verified,
                    changed_at: current_rev,
                    verified_at: current_rev,
                    dependencies: deps,
                    executions: 1,
                },
            );
            Ok(current_rev)
        }
    }

    fn eval_lower_nir(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let key = QueryKey::LowerNir(module.to_string());
        Self::push_cycle_guard(key, stack)?;
        let res = self.eval_lower_nir_inner(module, stack);
        stack.pop();
        res
    }

    fn eval_lower_nir_inner(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let current_rev = self.revision;
        if let Some(memo) = self.nir_memos.get(module) {
            if memo.verified_at == current_rev {
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
            let deps = memo.dependencies.clone();
            let verified_at = memo.verified_at;
            if self.deps_unchanged(&deps, verified_at, stack)? {
                let memo = self.nir_memos.get_mut(module).unwrap();
                memo.verified_at = current_rev;
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
        }

        // Enforce verification strictly before NIR lowering.
        self.eval_verify_module(module, stack)?;

        self.stats.cache_misses += 1;
        let deps = vec![
            QueryKey::ParseModule(module.to_string()),
            QueryKey::VerifyModule(module.to_string()),
        ];

        let nir = match &self.parse_memos[module].value {
            ParsedAst::SysN2(sys_mod) => {
                lower_n2_module(sys_mod).map_err(|e| QueryError::LowerFailed {
                    module: module.to_string(),
                    message: e,
                })?
            }
            ParsedAst::ReflexN1(n1_mod) => {
                lower_n1_module(n1_mod).map_err(|e| QueryError::LowerFailed {
                    module: module.to_string(),
                    message: e,
                })?
            }
        };

        if let Some(old) = self.nir_memos.get_mut(module) {
            old.executions += 1;
            old.verified_at = current_rev;
            old.dependencies = deps;
            if old.value == nir {
                self.stats.early_cutoffs += 1;
                return Ok(old.changed_at);
            }
            old.value = nir;
            old.changed_at = current_rev;
            Ok(current_rev)
        } else {
            self.nir_memos.insert(
                module.to_string(),
                QueryMemo {
                    value: nir,
                    changed_at: current_rev,
                    verified_at: current_rev,
                    dependencies: deps,
                    executions: 1,
                },
            );
            Ok(current_rev)
        }
    }

    fn eval_semantic_hash(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let key = QueryKey::SemanticHash(module.to_string());
        Self::push_cycle_guard(key, stack)?;
        let res = self.eval_semantic_hash_inner(module, stack);
        stack.pop();
        res
    }

    fn eval_semantic_hash_inner(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let current_rev = self.revision;
        if let Some(memo) = self.hash_memos.get(module) {
            if memo.verified_at == current_rev {
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
            let deps = memo.dependencies.clone();
            let verified_at = memo.verified_at;
            if self.deps_unchanged(&deps, verified_at, stack)? {
                let memo = self.hash_memos.get_mut(module).unwrap();
                memo.verified_at = current_rev;
                self.stats.cache_hits += 1;
                return Ok(memo.changed_at);
            }
        }

        self.eval_lower_nir(module, stack)?;

        self.stats.cache_misses += 1;
        let deps = vec![QueryKey::LowerNir(module.to_string())];
        let fingerprint = compute_module_fingerprint(&self.nir_memos[module].value);

        if let Some(old) = self.hash_memos.get_mut(module) {
            old.executions += 1;
            old.verified_at = current_rev;
            old.dependencies = deps;
            if old.value == fingerprint {
                self.stats.early_cutoffs += 1;
                return Ok(old.changed_at);
            }
            old.value = fingerprint;
            old.changed_at = current_rev;
            Ok(current_rev)
        } else {
            self.hash_memos.insert(
                module.to_string(),
                QueryMemo {
                    value: fingerprint,
                    changed_at: current_rev,
                    verified_at: current_rev,
                    dependencies: deps,
                    executions: 1,
                },
            );
            Ok(current_rev)
        }
    }

    fn eval_compile_obj(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let key = QueryKey::CompileObj(module.to_string());
        Self::push_cycle_guard(key, stack)?;
        let res = self.eval_compile_obj_inner(module, stack);
        stack.pop();
        res
    }

    fn eval_compile_obj_inner(
        &mut self,
        module: &str,
        stack: &mut Vec<QueryKey>,
    ) -> Result<Revision, QueryError> {
        let current_rev = self.revision;
        // External executable toolchain inputs can change without a new source revision.
        // Never let a revision-only memo bypass the persistent executable recipe.
        if self.build_options.value.crate_type != CrateType::Bin {
            if let Some(memo) = self.obj_memos.get(module) {
                if memo.verified_at == current_rev {
                    self.stats.cache_hits += 1;
                    return Ok(memo.changed_at);
                }
                let deps = memo.dependencies.clone();
                let verified_at = memo.verified_at;
                if self.deps_unchanged(&deps, verified_at, stack)? {
                    let memo = self.obj_memos.get_mut(module).unwrap();
                    memo.verified_at = current_rev;
                    self.stats.cache_hits += 1;
                    return Ok(memo.changed_at);
                }
            }
        }

        // Pull upstream semantic hash + verified metadata + NIR (borrowing disjoint fields).
        self.eval_semantic_hash(module, stack)?;
        let semantic_hash = self.hash_memos[module].value.module_blake3.clone();
        let nir = &self.nir_memos[module].value;
        let eliminated_bounds_checks = self.verify_memos[module].value.eliminated_bounds_checks;
        let zero_unsafe = self.verify_memos[module].value.zero_unsafe;

        let mut opts = self.build_options.value.clone();
        if self.isolated_symbol_prefixes {
            opts.symbol_prefix = content_symbol_prefix(module, &semantic_hash);
        }

        self.stats.cache_misses += 1;
        let deps = vec![
            QueryKey::SemanticHash(module.to_string()),
            QueryKey::BuildOptions,
        ];

        let compiled = if let Some(cache) = self.disk_cache.as_mut() {
            let res = cache.compile_nir_cached(nir, &opts, None).map_err(|e| {
                QueryError::CompileFailed {
                    module: module.to_string(),
                    message: e.to_string(),
                }
            })?;
            if res.hit {
                self.stats.disk_cache_hits += 1;
            } else {
                self.llvm_compilations += 1;
            }
            CompiledModuleArtifact {
                module: module.to_string(),
                semantic_hash: res.artifact.semantic_hash,
                cache_key: res.artifact.cache_key,
                crate_type: res.artifact.crate_type,
                target: res.artifact.target,
                compiler: res.artifact.compiler,
                noeb_v2_bytes: res.artifact.noeb_v2_bytes,
                llvm_ir: res.artifact.llvm_ir,
                object_bytes: res.artifact.artifact_bytes,
                eliminated_bounds_checks,
                zero_unsafe,
                from_disk_cache: res.hit,
            }
        } else if opts.crate_type == CrateType::LlvmIr {
            let artifact_key = ArtifactKey::from_build_options(&semantic_hash, &opts);
            let noeb_v2_bytes = encode_noeb_v2(nir);
            let emitted =
                emit_llvm_ir_detailed(nir, &opts).map_err(|e| QueryError::CompileFailed {
                    module: module.to_string(),
                    message: e.to_string(),
                })?;
            let object_bytes = emitted.llvm_ir.as_bytes().to_vec();
            self.llvm_compilations += 1;

            CompiledModuleArtifact {
                module: module.to_string(),
                semantic_hash,
                cache_key: artifact_key.cache_key_hex(),
                crate_type: CrateType::LlvmIr,
                target: opts.target.triple.triple_str().to_string(),
                compiler: "builtin".to_string(),
                noeb_v2_bytes,
                llvm_ir: emitted.llvm_ir,
                object_bytes,
                eliminated_bounds_checks,
                zero_unsafe,
                from_disk_cache: false,
            }
        } else {
            let artifact_key = ArtifactKey::from_build_options(&semantic_hash, &opts);
            let noeb_v2_bytes = encode_noeb_v2(nir);
            let seq = TEMP_OBJ_SEQ.fetch_add(1, Ordering::Relaxed);
            let ext = opts.crate_type.default_extension();
            let suffix = if ext.is_empty() { "bin" } else { ext };
            let tmp_path = std::env::temp_dir()
                .join(format!("noesis_qdb_{}_{seq}.{suffix}", std::process::id()));
            let mut cache_key = artifact_key.cache_key_hex();
            let build_res = if opts.crate_type == CrateType::Bin {
                let recipe = crate::nir::llvm::executable::Executable::prepare(nir, &opts)
                    .map_err(|e| QueryError::CompileFailed {
                        module: module.to_owned(),
                        message: e.to_string(),
                    })?;
                cache_key = recipe.cache_key(&cache_key);
                if let Some(memo) = self.obj_memos.get_mut(module) {
                    if memo.value.cache_key == cache_key
                        && memo.value.semantic_hash == semantic_hash
                    {
                        memo.verified_at = current_rev;
                        memo.dependencies = deps;
                        self.stats.cache_misses -= 1;
                        self.stats.cache_hits += 1;
                        return Ok(memo.changed_at);
                    }
                }
                recipe.build(&opts, &tmp_path)
            } else {
                compile_nir_llvm(nir, &opts, &tmp_path)
            }
            .map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                QueryError::CompileFailed {
                    module: module.to_string(),
                    message: e.to_string(),
                }
            })?;
            let object_bytes = fs::read(&tmp_path).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                QueryError::Io(format!(
                    "failed to read compiled object `{}`: {e}",
                    tmp_path.display()
                ))
            })?;
            let _ = fs::remove_file(&tmp_path);
            self.llvm_compilations += 1;

            CompiledModuleArtifact {
                module: module.to_string(),
                semantic_hash,
                cache_key,
                crate_type: build_res.crate_type,
                target: build_res.target.triple.triple_str().to_string(),
                compiler: build_res.compiler,
                noeb_v2_bytes,
                llvm_ir: build_res.llvm_ir,
                object_bytes,
                eliminated_bounds_checks,
                zero_unsafe,
                from_disk_cache: false,
            }
        };

        if let Some(old) = self.obj_memos.get_mut(module) {
            old.executions += 1;
            old.verified_at = current_rev;
            old.dependencies = deps;
            if old.value.semantic_hash == compiled.semantic_hash
                && old.value.cache_key == compiled.cache_key
                && old.value.object_bytes == compiled.object_bytes
                && old.value.llvm_ir == compiled.llvm_ir
            {
                old.value.from_disk_cache = compiled.from_disk_cache;
                self.stats.early_cutoffs += 1;
                return Ok(old.changed_at);
            }
            old.value = compiled;
            old.changed_at = current_rev;
            Ok(current_rev)
        } else {
            self.obj_memos.insert(
                module.to_string(),
                QueryMemo {
                    value: compiled,
                    changed_at: current_rev,
                    verified_at: current_rev,
                    dependencies: deps,
                    executions: 1,
                },
            );
            Ok(current_rev)
        }
    }
}

/// Computes canonical module + per-function BLAKE3-256 semantic hashes from a [`NirModule`].
pub fn compute_module_fingerprint(nir: &NirModule) -> ModuleFingerprint {
    let module_blake3 = nir.structural_hash_hex();
    let mut function_blake3 = BTreeMap::new();
    let mut exports = Vec::with_capacity(nir.functions.len());

    for func in &nir.functions {
        exports.push(func.name.clone());
        let fn_hash = compute_function_semantic_hash(nir, func);
        function_blake3.insert(func.name.clone(), fn_hash);
    }
    exports.sort();
    exports.dedup();

    ModuleFingerprint {
        module_blake3,
        function_blake3,
        exports,
    }
}

/// Computes a deterministic 64-hex BLAKE3-256 semantic hash for a single [`NirFunction`]
/// together with its enclosing dialect, schemas, and inline `@Q8` cells.
pub fn compute_function_semantic_hash(module: &NirModule, func: &NirFunction) -> String {
    let single = NirModule {
        dialect: module.dialect,
        schemas: module.schemas.clone(),
        cells: module.cells.clone(),
        extern_fns: module.extern_fns.clone(),
        functions: vec![func.clone()],
        entry: Some(0),
    };
    let canonical = encode_canonical_payload(&single);
    let mut tagged = Vec::with_capacity(canonical.len() + 24);
    tagged.extend_from_slice(b"noesis-fn-semantic-v1\0");
    tagged.extend_from_slice(&canonical);
    digest_to_hex(&blake3_256(&tagged))
}

/// Strips `//` comments and normalizes blank lines and inter-token spaces while
/// preserving string literals and significant line breaks.
pub fn normalize_source_for_early_cutoff(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for raw_line in src.lines() {
        let mut line = String::with_capacity(raw_line.len());
        let bytes = raw_line.as_bytes();
        let mut i = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        let mut pending_space = false;

        while i < bytes.len() {
            let b = bytes[i];
            if in_string {
                if pending_space && !line.is_empty() {
                    line.push(' ');
                    pending_space = false;
                }
                let ch = raw_line[i..].chars().next().unwrap();
                line.push(ch);
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_string = false;
                }
                i += ch.len_utf8();
                continue;
            }

            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                break;
            }
            if b == b' ' || b == b'\t' || b == b'\r' {
                if !line.is_empty() {
                    pending_space = true;
                }
                i += 1;
                continue;
            }
            if pending_space && !line.is_empty() {
                line.push(' ');
                pending_space = false;
            }
            if b == b'"' {
                in_string = true;
                line.push('"');
                i += 1;
                continue;
            }
            let ch = raw_line[i..].chars().next().unwrap();
            line.push(ch);
            i += ch.len_utf8();
        }

        if !line.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&line);
        }
    }
    out
}

/// Extracts all module paths referenced by explicit `use <mod::path> <sym>` or
/// `pub use <mod::path> <sym>` declarations in a `!N2` source file.
fn extract_use_modules(src: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut seen = BTreeSet::new();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        let rest = if let Some(r) = trimmed.strip_prefix("pub use ") {
            r
        } else if let Some(r) = trimmed.strip_prefix("use ") {
            r
        } else {
            continue;
        };
        if let Some(mod_path) = rest.split_whitespace().next() {
            if !mod_path.is_empty() && seen.insert(mod_path.to_string()) {
                deps.push(mod_path.to_string());
            }
        }
    }
    deps
}

fn looks_like_extended_n2(src: &str) -> bool {
    for line in src.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if t.starts_with("pub ")
            || t.starts_with("use ")
            || t.starts_with("struct ")
            || t.starts_with("enum ")
            || t.starts_with("const ")
            || t.starts_with("const_table ")
            || t.starts_with("interface ")
            || t.starts_with("impl ")
            || t.starts_with("match ")
            || t.starts_with("cfg ")
            || (t.starts_with("fn ") && t.contains('<'))
        {
            return true;
        }
    }
    false
}

fn llvm_build_options_eq(a: &LlvmBuildOptions, b: &LlvmBuildOptions) -> bool {
    a.target.triple == b.target.triple
        && a.target.opt_level == b.target.opt_level
        && a.target.march_native == b.target.march_native
        && a.target.freestanding == b.target.freestanding
        && a.target.prefer_vector_width == b.target.prefer_vector_width
        && a.crate_type == b.crate_type
        && a.symbol_prefix == b.symbol_prefix
        && a.run_nir_opt == b.run_nir_opt
        && if a.crate_type == CrateType::Bin {
            a.opt_config == b.opt_config
        } else {
            a.opt_config.fast_math == b.opt_config.fast_math
        }
        && a.emit_main_entrypoint == b.emit_main_entrypoint
}

/// Retains all root-module functions plus every imported function transitively reachable
/// via the call graph, enabling fine-grained Salsa early-cutoff when dead private functions
/// in an imported module are edited.
fn prune_unreachable_imported_functions(sys_mod: &mut SysModule, imported_prefixes: &[String]) {
    if imported_prefixes.is_empty() {
        return;
    }
    let fn_index: BTreeMap<String, usize> = sys_mod
        .functions
        .iter()
        .enumerate()
        .map(|(idx, f)| (f.name.clone(), idx))
        .collect();

    let mut reachable: BTreeSet<String> = BTreeSet::new();
    let mut worklist: Vec<String> = Vec::new();
    for f in &sys_mod.functions {
        let is_imported = imported_prefixes.iter().any(|p| f.name.starts_with(p));
        if !is_imported && reachable.insert(f.name.clone()) {
            worklist.push(f.name.clone());
        }
    }

    while let Some(cur) = worklist.pop() {
        if let Some(&idx) = fn_index.get(&cur) {
            let mut callees = Vec::new();
            collect_callees_in_stmts(&sys_mod.functions[idx].body, &mut callees);
            for callee in callees {
                if fn_index.contains_key(&callee) && reachable.insert(callee.clone()) {
                    worklist.push(callee);
                }
            }
        }
    }

    sys_mod.functions.retain(|f| reachable.contains(&f.name));
}

fn collect_callees_in_stmts(stmts: &[Stmt], out: &mut Vec<String>) {
    for stmt in stmts {
        match stmt {
            Stmt::CallVoid { callee, .. } => out.push(callee.clone()),
            Stmt::Let { rhs, .. } => match rhs {
                Rhs::Call { callee, .. } => out.push(callee.clone()),
                Rhs::Reduce { body, .. } => collect_callees_in_stmts(body, out),
                _ => {}
            },
            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                collect_callees_in_stmts(body, out);
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_callees_in_stmts(then_body, out);
                collect_callees_in_stmts(else_body, out);
            }
            _ => {}
        }
    }
}
