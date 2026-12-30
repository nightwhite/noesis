//! AI-Agent Semantic Signature & Contract Index (`SemanticIndex`).
//!
//! Enables coding agents and MCP servers to discover, filter, and reuse already-proven
//! `.noe` and `.noeb` v2 capsules by:
//! - Exact canonical parameter types (`params`) and return type (`ret_type`),
//! - Hoare-style formal contracts (`requires` / `ensures` clauses),
//! - Formal safety guarantees (`zero_unsafe`, `zero_trusted`, `eliminated_bounds_checks`),
//! - Canonical BLAKE3-256 semantic NIR module hash (`module_hash`) & signature hash,
//! - Machine-consumable strict RFC 8259 JSON export & roundtrip deserialization.
//!
//! Pre-populates all 9 embedded `noesis::core` standard library modules (`arena_vec`,
//! `swisstable`, `btree`, `sort`, `json_tape`, `lz4`, `blake3`, `utf8`, `q8_tensor`)
//! in one call via [`SemanticIndex::with_core_stdlib`].

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::core_lib::core_modules;
use crate::mcp::json::{parse_json, JsonValue};
use crate::nir::{
    decode_noeb_v2, digest_to_hex, lower_n2_module, Blake3Hasher, NirDialect, NirInst, NirModule,
};
use crate::sys::frontend::enforce_app_iron_law;
use crate::sys::{parse_sys_noe, verify_sys_module, FnProofSummary, ProofCertificate};

/// Error returned when indexing a module or parsing an exported semantic index JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexError(pub String);

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "semantic index error: {}", self.0)
    }
}

impl std::error::Error for IndexError {}

/// Canonicalizes a Noesis type string for whitespace-insensitive matching
/// (e.g. `"res<usize,u32>"` -> `"res<usize, u32>"`, `"ro< u8 >"` -> `"ro<u8>"`).
pub fn normalize_type_str(ty: &str) -> String {
    let trimmed = ty.trim();
    if let Some((prefix, rest)) = trimmed.split_once('<') {
        if let Some(inner) = rest.strip_suffix('>') {
            let parts: Vec<String> = inner.split(',').map(|p| p.trim().to_string()).collect();
            return format!("{}<{}>", prefix.trim(), parts.join(", "));
        }
    }
    trimmed.to_string()
}

/// Computes a canonical BLAKE3-256 hash over `(params, ret_type, requires, ensures)`.
pub fn compute_signature_hash(
    params: &[String],
    ret_type: &str,
    requires: &[String],
    ensures: &[String],
) -> String {
    let mut h = Blake3Hasher::new();
    h.update(b"noesis-sig-v1\0");
    h.update(&(params.len() as u32).to_le_bytes());
    for p in params {
        let norm = normalize_type_str(p);
        h.update(&(norm.len() as u32).to_le_bytes());
        h.update(norm.as_bytes());
    }
    let norm_ret = normalize_type_str(ret_type);
    h.update(&(norm_ret.len() as u32).to_le_bytes());
    h.update(norm_ret.as_bytes());

    h.update(&(requires.len() as u32).to_le_bytes());
    for r in requires {
        h.update(&(r.len() as u32).to_le_bytes());
        h.update(r.as_bytes());
    }
    h.update(&(ensures.len() as u32).to_le_bytes());
    for e in ensures {
        h.update(&(e.len() as u32).to_le_bytes());
        h.update(e.as_bytes());
    }
    digest_to_hex(&h.finalize())
}

/// Formats a canonical signature string `fn(p0, p1) -> ret`.
pub fn format_signature(params: &[String], ret_type: &str) -> String {
    format!("fn({}) -> {}", params.join(", "), ret_type)
}

/// Module-level summary stored in [`SemanticIndex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedModule {
    pub module_name: String,
    pub module_hash: String,
    pub function_count: usize,
    pub total_eliminated_bounds_checks: usize,
    pub zero_unsafe: bool,
    pub zero_trusted: bool,
    pub summary: Option<String>,
    pub exports: Vec<String>,
}

/// Single verified function indexed by canonical type signature, formal contracts,
/// proof metrics, and semantic BLAKE3-256 module hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedFunction {
    pub module_name: String,
    pub module_hash: String,
    pub fn_name: String,
    pub params: Vec<String>,
    pub ret_type: String,
    pub signature: String,
    pub signature_hash: String,
    pub requires: Vec<String>,
    pub ensures: Vec<String>,
    pub eliminated_bounds_checks: usize,
    pub module_eliminated_bounds_checks: usize,
    pub zero_unsafe: bool,
    pub zero_trusted: bool,
    pub is_exported: bool,
    pub simd_loops: usize,
    pub entry_guards: usize,
    pub summary: Option<String>,
}

impl IndexedFunction {
    /// Serializes this indexed function entry into a strict RFC 8259 [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::object([
            ("module_name", JsonValue::Str(self.module_name.clone())),
            ("module_hash", JsonValue::Str(self.module_hash.clone())),
            ("fn_name", JsonValue::Str(self.fn_name.clone())),
            (
                "params",
                JsonValue::Array(self.params.iter().cloned().map(JsonValue::Str).collect()),
            ),
            ("ret_type", JsonValue::Str(self.ret_type.clone())),
            ("signature", JsonValue::Str(self.signature.clone())),
            (
                "signature_hash",
                JsonValue::Str(self.signature_hash.clone()),
            ),
            (
                "requires",
                JsonValue::Array(self.requires.iter().cloned().map(JsonValue::Str).collect()),
            ),
            (
                "ensures",
                JsonValue::Array(self.ensures.iter().cloned().map(JsonValue::Str).collect()),
            ),
            (
                "eliminated_bounds_checks",
                JsonValue::UInt(self.eliminated_bounds_checks as u64),
            ),
            (
                "module_eliminated_bounds_checks",
                JsonValue::UInt(self.module_eliminated_bounds_checks as u64),
            ),
            ("zero_unsafe", JsonValue::Bool(self.zero_unsafe)),
            ("zero_trusted", JsonValue::Bool(self.zero_trusted)),
            ("is_exported", JsonValue::Bool(self.is_exported)),
            ("simd_loops", JsonValue::UInt(self.simd_loops as u64)),
            ("entry_guards", JsonValue::UInt(self.entry_guards as u64)),
            (
                "summary",
                match &self.summary {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
        ])
    }

    fn from_json_value(v: &JsonValue) -> Result<Self, IndexError> {
        let obj = v
            .as_object()
            .ok_or_else(|| IndexError("expected JSON object for IndexedFunction".into()))?;
        let get_str = |k: &str| -> Result<String, IndexError> {
            obj.get(k)
                .and_then(|x| x.as_str())
                .map(ToOwned::to_owned)
                .ok_or_else(|| IndexError(format!("missing string field `{k}`")))
        };
        let get_str_vec = |k: &str| -> Result<Vec<String>, IndexError> {
            let arr = obj
                .get(k)
                .and_then(|x| x.as_array())
                .ok_or_else(|| IndexError(format!("missing array field `{k}`")))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(
                    item.as_str()
                        .ok_or_else(|| IndexError(format!("non-string element in `{k}`")))?
                        .to_string(),
                );
            }
            Ok(out)
        };
        let get_usize = |k: &str| -> Result<usize, IndexError> {
            obj.get(k)
                .and_then(|x| x.as_usize())
                .ok_or_else(|| IndexError(format!("missing integer field `{k}`")))
        };
        let get_bool = |k: &str| -> Result<bool, IndexError> {
            obj.get(k)
                .and_then(|x| x.as_bool())
                .ok_or_else(|| IndexError(format!("missing boolean field `{k}`")))
        };

        let module_name = get_str("module_name")?;
        let module_hash = get_str("module_hash")?;
        let fn_name = get_str("fn_name")?;
        let params = get_str_vec("params")?;
        let ret_type = get_str("ret_type")?;
        let signature = obj
            .get("signature")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format_signature(&params, &ret_type));
        let requires = get_str_vec("requires")?;
        let ensures = get_str_vec("ensures")?;
        let signature_hash = obj
            .get("signature_hash")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| compute_signature_hash(&params, &ret_type, &requires, &ensures));
        let eliminated_bounds_checks = get_usize("eliminated_bounds_checks")?;
        let module_eliminated_bounds_checks = obj
            .get("module_eliminated_bounds_checks")
            .and_then(|x| x.as_usize())
            .unwrap_or(eliminated_bounds_checks);
        let zero_unsafe = get_bool("zero_unsafe")?;
        let zero_trusted = get_bool("zero_trusted")?;
        let is_exported = obj
            .get("is_exported")
            .and_then(|x| x.as_bool())
            .unwrap_or(true);
        let simd_loops = obj
            .get("simd_loops")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let entry_guards = obj
            .get("entry_guards")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let summary = obj
            .get("summary")
            .and_then(|x| x.as_str())
            .map(ToOwned::to_owned);

        Ok(Self {
            module_name,
            module_hash,
            fn_name,
            params,
            ret_type,
            signature,
            signature_hash,
            requires,
            ensures,
            eliminated_bounds_checks,
            module_eliminated_bounds_checks,
            zero_unsafe,
            zero_trusted,
            is_exported,
            simd_loops,
            entry_guards,
            summary,
        })
    }
}

/// Structured query for searching [`SemanticIndex`] by exact type signature,
/// formal contracts, safety status, and proof metrics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SignatureQuery {
    /// Exact ordered parameter type list (whitespace-normalized). `None` matches any params.
    pub params: Option<Vec<String>>,
    /// Exact return type (whitespace-normalized). `None` matches any return type.
    pub ret_type: Option<String>,
    /// When `true`, matches only functions proven `zero_unsafe == true`.
    pub require_zero_unsafe: bool,
    /// When `true`, matches only functions proven `zero_trusted == true`.
    pub require_zero_trusted: bool,
    /// Minimum per-function statically eliminated bounds checks.
    pub min_eliminated_bcs: Option<usize>,
    /// Case-insensitive substring matched against `fn_name` or `module_name`.
    pub name_contains: Option<String>,
    /// Every predicate substring here must match at least one `requires` clause.
    pub requires_contains: Vec<String>,
    /// Every predicate substring here must match at least one `ensures` clause.
    pub ensures_contains: Vec<String>,
    /// Restrict results to a specific module name (exact or prefix match).
    pub module_name: Option<String>,
    /// Restrict results to publicly exported module functions only.
    pub exported_only: bool,
}

impl SignatureQuery {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_params<I, S>(mut self, params: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.params = Some(params.into_iter().map(Into::into).collect());
        self
    }

    pub fn with_ret_type(mut self, ret_type: impl Into<String>) -> Self {
        self.ret_type = Some(ret_type.into());
        self
    }

    pub fn with_zero_unsafe(mut self) -> Self {
        self.require_zero_unsafe = true;
        self
    }

    pub fn with_zero_trusted(mut self) -> Self {
        self.require_zero_trusted = true;
        self
    }

    pub fn with_min_eliminated_bcs(mut self, min: usize) -> Self {
        self.min_eliminated_bcs = Some(min);
        self
    }

    pub fn with_name_contains(mut self, needle: impl Into<String>) -> Self {
        self.name_contains = Some(needle.into());
        self
    }

    pub fn with_requires(mut self, pred: impl Into<String>) -> Self {
        self.requires_contains.push(pred.into());
        self
    }

    pub fn with_ensures(mut self, pred: impl Into<String>) -> Self {
        self.ensures_contains.push(pred.into());
        self
    }

    pub fn with_module_name(mut self, module_name: impl Into<String>) -> Self {
        self.module_name = Some(module_name.into());
        self
    }

    pub fn exported_only(mut self) -> Self {
        self.exported_only = true;
        self
    }

    fn matches(&self, entry: &IndexedFunction) -> bool {
        if self.require_zero_unsafe && !entry.zero_unsafe {
            return false;
        }
        if self.require_zero_trusted && !entry.zero_trusted {
            return false;
        }
        if self.exported_only && !entry.is_exported {
            return false;
        }
        if let Some(min_bcs) = self.min_eliminated_bcs {
            if entry.eliminated_bounds_checks < min_bcs {
                return false;
            }
        }
        if let Some(target_mod) = &self.module_name {
            if entry.module_name != *target_mod
                && !entry.module_name.ends_with(&format!("::{target_mod}"))
            {
                return false;
            }
        }
        if let Some(expected_params) = &self.params {
            if expected_params.len() != entry.params.len() {
                return false;
            }
            for (want, actual) in expected_params.iter().zip(entry.params.iter()) {
                if normalize_type_str(want) != normalize_type_str(actual) {
                    return false;
                }
            }
        }
        if let Some(expected_ret) = &self.ret_type {
            if normalize_type_str(expected_ret) != normalize_type_str(&entry.ret_type) {
                return false;
            }
        }
        if let Some(needle) = &self.name_contains {
            let n = needle.to_ascii_lowercase();
            let in_fn = entry.fn_name.to_ascii_lowercase().contains(&n);
            let in_mod = entry.module_name.to_ascii_lowercase().contains(&n);
            if !in_fn && !in_mod {
                return false;
            }
        }
        for req_needle in &self.requires_contains {
            let norm_needle = normalize_clause_text(req_needle);
            let found = entry
                .requires
                .iter()
                .any(|c| normalize_clause_text(c).contains(&norm_needle));
            if !found {
                return false;
            }
        }
        for ens_needle in &self.ensures_contains {
            let norm_needle = normalize_clause_text(ens_needle);
            let found = entry
                .ensures
                .iter()
                .any(|c| normalize_clause_text(c).contains(&norm_needle));
            if !found {
                return false;
            }
        }
        true
    }

    fn to_json_value(&self) -> JsonValue {
        JsonValue::object([
            (
                "params",
                match &self.params {
                    Some(ps) => JsonValue::Array(ps.iter().cloned().map(JsonValue::Str).collect()),
                    None => JsonValue::Null,
                },
            ),
            (
                "ret_type",
                match &self.ret_type {
                    Some(r) => JsonValue::Str(r.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "require_zero_unsafe",
                JsonValue::Bool(self.require_zero_unsafe),
            ),
            (
                "require_zero_trusted",
                JsonValue::Bool(self.require_zero_trusted),
            ),
            (
                "min_eliminated_bcs",
                match self.min_eliminated_bcs {
                    Some(n) => JsonValue::UInt(n as u64),
                    None => JsonValue::Null,
                },
            ),
            (
                "name_contains",
                match &self.name_contains {
                    Some(n) => JsonValue::Str(n.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "requires_contains",
                JsonValue::Array(
                    self.requires_contains
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
            (
                "ensures_contains",
                JsonValue::Array(
                    self.ensures_contains
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
            (
                "module_name",
                match &self.module_name {
                    Some(m) => JsonValue::Str(m.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("exported_only", JsonValue::Bool(self.exported_only)),
        ])
    }
}

fn normalize_clause_text(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Content-addressed semantic signature & contract index for AI-Agent capsule discovery.
#[derive(Debug, Clone, Default)]
pub struct SemanticIndex {
    modules: BTreeMap<(String, String), IndexedModule>,
    functions: Vec<IndexedFunction>,
}

impl SemanticIndex {
    /// Creates an empty [`SemanticIndex`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`SemanticIndex`] pre-populated with all 9 embedded `noesis::core` stdlib modules.
    pub fn with_core_stdlib() -> Result<Self, IndexError> {
        let mut idx = Self::new();
        idx.index_core_stdlib()?;
        Ok(idx)
    }

    /// Verifies and indexes all 9 embedded `noesis::core` standard library modules from
    /// [`crate::core_lib::core_modules`], returning the count of indexed modules (`9`).
    pub fn index_core_stdlib(&mut self) -> Result<usize, IndexError> {
        let mut count = 0usize;
        for info in core_modules() {
            let (sys_mod, cert) = info.parse_and_verify().map_err(IndexError)?;
            let nir = lower_n2_module(&sys_mod).map_err(|e| {
                IndexError(format!("{}: NIR lowering failed: {e}", info.module_path))
            })?;
            let exports: Vec<String> = info.exports.iter().map(|s| (*s).to_string()).collect();
            self.insert_verified_n2(
                info.module_path.to_string(),
                &sys_mod,
                &cert,
                &nir,
                true,
                Some(info.summary.to_string()),
                Some(&exports),
            );
            count += 1;
        }
        Ok(count)
    }

    /// Parses, formally verifies, lowers to canonical NIR, and indexes a `!N2` `.noe` source module.
    pub fn index_n2_source(
        &mut self,
        module_name: impl Into<String>,
        src: &str,
        summary: Option<String>,
    ) -> Result<IndexedModule, IndexError> {
        let mod_name = module_name.into();
        let zero_trusted = enforce_app_iron_law(&mod_name, src).is_ok();
        let sys_mod =
            parse_sys_noe(src).map_err(|e| IndexError(format!("{mod_name}: parse failed: {e}")))?;
        let cert = verify_sys_module(&sys_mod)
            .map_err(|e| IndexError(format!("{mod_name}: formal verification failed: {e}")))?;
        let nir = lower_n2_module(&sys_mod)
            .map_err(|e| IndexError(format!("{mod_name}: NIR lowering failed: {e}")))?;

        Ok(self.insert_verified_n2(mod_name, &sys_mod, &cert, &nir, zero_trusted, summary, None))
    }

    /// Decodes, integrity-verifies, and indexes a `.noeb` v2 binary capsule (including any
    /// embedded `requires`/`ensures` contract instructions and proven memory accesses).
    pub fn index_noeb_v2(
        &mut self,
        module_name: impl Into<String>,
        noeb_bytes: &[u8],
        summary: Option<String>,
    ) -> Result<IndexedModule, IndexError> {
        let mod_name = module_name.into();
        let nir = decode_noeb_v2(noeb_bytes)
            .map_err(|e| IndexError(format!("{mod_name}: .noeb v2 decode failed: {e}")))?;
        Ok(self.index_nir_module(mod_name, &nir, None, true, summary))
    }

    /// Indexes an already-lowered [`NirModule`] (optionally enriched with a [`ProofCertificate`]).
    pub fn index_nir_module(
        &mut self,
        module_name: impl Into<String>,
        nir: &NirModule,
        cert: Option<&ProofCertificate>,
        zero_trusted: bool,
        summary: Option<String>,
    ) -> IndexedModule {
        let mod_name = module_name.into();
        let module_hash = nir.structural_hash_hex();
        self.remove_existing(&mod_name, &module_hash);

        let cert_map: HashMap<&str, &FnProofSummary> = cert
            .map(|c| c.functions.iter().map(|f| (f.name.as_str(), f)).collect())
            .unwrap_or_default();

        let mut direct_bcs: HashMap<&str, usize> = HashMap::with_capacity(nir.functions.len());
        let mut total_bcs = 0usize;
        for f in &nir.functions {
            let bcs = if let Some(s) = cert_map.get(f.name.as_str()) {
                s.proven_loads + s.proven_stores + s.proven_q8_loads
            } else if nir.dialect == NirDialect::SystemsN2 {
                count_nir_proven_mem_ops(f)
            } else {
                0
            };
            direct_bcs.insert(f.name.as_str(), bcs);
            total_bcs += bcs;
        }
        let transitive_bcs = compute_transitive_bcs(nir, &direct_bcs);

        let mut exports = Vec::with_capacity(nir.functions.len());
        for f in &nir.functions {
            let bcs = transitive_bcs.get(f.name.as_str()).copied().unwrap_or(0);
            let params: Vec<String> = f
                .params
                .iter()
                .map(|p| normalize_type_str(&p.ty.display_name()))
                .collect();
            let ret_type = normalize_type_str(&f.ret_type.display_name());
            let (requires, ensures) = extract_nir_contracts(f);
            let signature = format_signature(&params, &ret_type);
            let signature_hash = compute_signature_hash(&params, &ret_type, &requires, &ensures);
            let (simd_loops, entry_guards) = cert_map
                .get(f.name.as_str())
                .map(|s| (s.simd_loops, s.entry_guards))
                .unwrap_or((0, 0));

            exports.push(f.name.clone());
            self.functions.push(IndexedFunction {
                module_name: mod_name.clone(),
                module_hash: module_hash.clone(),
                fn_name: f.name.clone(),
                params,
                ret_type,
                signature,
                signature_hash,
                requires,
                ensures,
                eliminated_bounds_checks: bcs,
                module_eliminated_bounds_checks: total_bcs,
                zero_unsafe: true,
                zero_trusted,
                is_exported: true,
                simd_loops,
                entry_guards,
                summary: summary.clone(),
            });
        }
        exports.sort();

        let indexed_mod = IndexedModule {
            module_name: mod_name.clone(),
            module_hash: module_hash.clone(),
            function_count: nir.functions.len(),
            total_eliminated_bounds_checks: total_bcs,
            zero_unsafe: true,
            zero_trusted,
            summary,
            exports,
        };
        self.modules
            .insert((mod_name, module_hash), indexed_mod.clone());
        indexed_mod
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_verified_n2(
        &mut self,
        mod_name: String,
        sys_mod: &crate::sys::SysModule,
        cert: &ProofCertificate,
        nir: &NirModule,
        zero_trusted: bool,
        summary: Option<String>,
        explicit_exports: Option<&[String]>,
    ) -> IndexedModule {
        let module_hash = nir.structural_hash_hex();
        self.remove_existing(&mod_name, &module_hash);

        let cert_map: HashMap<&str, &FnProofSummary> = cert
            .functions
            .iter()
            .map(|f| (f.name.as_str(), f))
            .collect();
        let direct_bcs: HashMap<&str, usize> = cert_map
            .iter()
            .map(|(&name, s)| (name, s.proven_loads + s.proven_stores + s.proven_q8_loads))
            .collect();
        let transitive_bcs = compute_transitive_bcs(nir, &direct_bcs);
        let total_bcs = cert.total_eliminated_bounds_checks();

        let mut exports = Vec::new();
        for func in &sys_mod.functions {
            let params: Vec<String> = func
                .params
                .iter()
                .map(|p| normalize_type_str(&p.ty.display_name()))
                .collect();
            let ret_type = normalize_type_str(&func.ret_type.display_name());
            let requires: Vec<String> = func
                .requires_clauses()
                .into_iter()
                .map(ToString::to_string)
                .collect();
            let ensures: Vec<String> = func
                .ensures_clauses()
                .into_iter()
                .map(ToString::to_string)
                .collect();
            let signature = format_signature(&params, &ret_type);
            let signature_hash = compute_signature_hash(&params, &ret_type, &requires, &ensures);

            let (simd_loops, entry_guards) = cert_map
                .get(func.name.as_str())
                .map(|s| (s.simd_loops, s.entry_guards))
                .unwrap_or((0, 0));
            let bcs = transitive_bcs
                .get(func.name.as_str())
                .copied()
                .unwrap_or_else(|| direct_bcs.get(func.name.as_str()).copied().unwrap_or(0));

            let is_exported = match explicit_exports {
                Some(list) => list.iter().any(|e| e == &func.name),
                None => true,
            };
            if is_exported {
                exports.push(func.name.clone());
            }

            self.functions.push(IndexedFunction {
                module_name: mod_name.clone(),
                module_hash: module_hash.clone(),
                fn_name: func.name.clone(),
                params,
                ret_type,
                signature,
                signature_hash,
                requires,
                ensures,
                eliminated_bounds_checks: bcs,
                module_eliminated_bounds_checks: total_bcs,
                zero_unsafe: true,
                zero_trusted,
                is_exported,
                simd_loops,
                entry_guards,
                summary: summary.clone(),
            });
        }
        exports.sort();

        let indexed_mod = IndexedModule {
            module_name: mod_name.clone(),
            module_hash: module_hash.clone(),
            function_count: sys_mod.functions.len(),
            total_eliminated_bounds_checks: total_bcs,
            zero_unsafe: true,
            zero_trusted,
            summary,
            exports,
        };
        self.modules
            .insert((mod_name, module_hash), indexed_mod.clone());
        indexed_mod
    }

    fn remove_existing(&mut self, mod_name: &str, module_hash: &str) {
        if self
            .modules
            .remove(&(mod_name.to_string(), module_hash.to_string()))
            .is_some()
        {
            self.functions
                .retain(|f| !(f.module_name == mod_name && f.module_hash == module_hash));
        }
    }

    /// Queries the semantic index, returning deterministic ranked matches
    /// (highest `eliminated_bounds_checks` first, then lexicographical by module & function name).
    pub fn query(&self, query: &SignatureQuery) -> Vec<&IndexedFunction> {
        let mut results: Vec<&IndexedFunction> = self
            .functions
            .iter()
            .filter(|entry| query.matches(entry))
            .collect();
        results.sort_by(|a, b| {
            b.eliminated_bounds_checks
                .cmp(&a.eliminated_bounds_checks)
                .then_with(|| a.module_name.cmp(&b.module_name))
                .then_with(|| a.fn_name.cmp(&b.fn_name))
                .then_with(|| a.module_hash.cmp(&b.module_hash))
        });
        results
    }

    /// Returns all indexed functions belonging to a module with canonical BLAKE3-256 `module_hash`.
    pub fn functions_by_hash(&self, module_hash: &str) -> Vec<&IndexedFunction> {
        let norm = module_hash.trim().to_ascii_lowercase();
        let mut out: Vec<&IndexedFunction> = self
            .functions
            .iter()
            .filter(|f| f.module_hash == norm)
            .collect();
        out.sort_by(|a, b| a.fn_name.cmp(&b.fn_name));
        out
    }

    /// Total number of indexed modules.
    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    /// Total number of indexed functions.
    pub fn function_count(&self) -> usize {
        self.functions.len()
    }

    /// Total statically eliminated bounds checks summed across all indexed modules.
    pub fn total_eliminated_bounds_checks(&self) -> usize {
        self.modules
            .values()
            .map(|m| m.total_eliminated_bounds_checks)
            .sum()
    }

    /// Returns all indexed module summaries sorted by `(module_name, module_hash)`.
    pub fn modules(&self) -> Vec<&IndexedModule> {
        self.modules.values().collect()
    }

    /// Returns all indexed function entries.
    pub fn functions(&self) -> &[IndexedFunction] {
        &self.functions
    }

    /// Exports the entire semantic index as a strict RFC 8259 [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        let mut sorted_fns: Vec<&IndexedFunction> = self.functions.iter().collect();
        sorted_fns.sort_by(|a, b| {
            a.module_name
                .cmp(&b.module_name)
                .then_with(|| a.module_hash.cmp(&b.module_hash))
                .then_with(|| a.fn_name.cmp(&b.fn_name))
        });

        let modules_json: Vec<JsonValue> = self
            .modules
            .values()
            .map(|m| {
                JsonValue::object([
                    ("module_name", JsonValue::Str(m.module_name.clone())),
                    ("module_hash", JsonValue::Str(m.module_hash.clone())),
                    ("function_count", JsonValue::UInt(m.function_count as u64)),
                    (
                        "total_eliminated_bounds_checks",
                        JsonValue::UInt(m.total_eliminated_bounds_checks as u64),
                    ),
                    ("zero_unsafe", JsonValue::Bool(m.zero_unsafe)),
                    ("zero_trusted", JsonValue::Bool(m.zero_trusted)),
                    (
                        "summary",
                        match &m.summary {
                            Some(s) => JsonValue::Str(s.clone()),
                            None => JsonValue::Null,
                        },
                    ),
                    (
                        "exports",
                        JsonValue::Array(m.exports.iter().cloned().map(JsonValue::Str).collect()),
                    ),
                ])
            })
            .collect();

        JsonValue::object([
            ("schema", JsonValue::Str("noesis.semantic_index.v1".into())),
            ("module_count", JsonValue::UInt(self.modules.len() as u64)),
            (
                "function_count",
                JsonValue::UInt(self.functions.len() as u64),
            ),
            (
                "total_eliminated_bounds_checks",
                JsonValue::UInt(self.total_eliminated_bounds_checks() as u64),
            ),
            ("modules", JsonValue::Array(modules_json)),
            (
                "functions",
                JsonValue::Array(sorted_fns.into_iter().map(|f| f.to_json_value()).collect()),
            ),
        ])
    }

    /// Exports the entire semantic index as a compact, strict RFC 8259 JSON string.
    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }

    /// Executes `query` and formats an MCP/Agent-ready strict RFC 8259 JSON response string.
    pub fn query_to_json(&self, query: &SignatureQuery) -> String {
        let matches = self.query(query);
        let payload = JsonValue::object([
            (
                "schema",
                JsonValue::Str("noesis.semantic_query_result.v1".into()),
            ),
            ("query", query.to_json_value()),
            ("match_count", JsonValue::UInt(matches.len() as u64)),
            (
                "matches",
                JsonValue::Array(matches.into_iter().map(|m| m.to_json_value()).collect()),
            ),
        ]);
        payload.to_json_string()
    }

    /// Reconstructs a [`SemanticIndex`] from an exported RFC 8259 JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, IndexError> {
        let root = parse_json(json).map_err(|e| IndexError(format!("invalid JSON: {e}")))?;
        let obj = root
            .as_object()
            .ok_or_else(|| IndexError("semantic index JSON root must be an object".into()))?;
        let fn_arr = obj
            .get("functions")
            .and_then(|v| v.as_array())
            .ok_or_else(|| IndexError("missing `functions` array in semantic index JSON".into()))?;

        let mut functions = Vec::with_capacity(fn_arr.len());
        for item in fn_arr {
            functions.push(IndexedFunction::from_json_value(item)?);
        }

        let mut modules: BTreeMap<(String, String), IndexedModule> = BTreeMap::new();
        if let Some(mod_arr) = obj.get("modules").and_then(|v| v.as_array()) {
            for item in mod_arr {
                let mobj = item
                    .as_object()
                    .ok_or_else(|| IndexError("expected object inside `modules`".into()))?;
                let module_name = mobj
                    .get("module_name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| IndexError("module missing `module_name`".into()))?
                    .to_string();
                let module_hash = mobj
                    .get("module_hash")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| IndexError("module missing `module_hash`".into()))?
                    .to_string();
                let function_count = mobj
                    .get("function_count")
                    .and_then(|v| v.as_usize())
                    .unwrap_or(0);
                let total_eliminated_bounds_checks = mobj
                    .get("total_eliminated_bounds_checks")
                    .and_then(|v| v.as_usize())
                    .unwrap_or(0);
                let zero_unsafe = mobj
                    .get("zero_unsafe")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let zero_trusted = mobj
                    .get("zero_trusted")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let summary = mobj
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned);
                let exports = mobj
                    .get("exports")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();

                modules.insert(
                    (module_name.clone(), module_hash.clone()),
                    IndexedModule {
                        module_name,
                        module_hash,
                        function_count,
                        total_eliminated_bounds_checks,
                        zero_unsafe,
                        zero_trusted,
                        summary,
                        exports,
                    },
                );
            }
        } else {
            // Reconstruct module table from functions if `modules` array was omitted.
            for f in &functions {
                let entry = modules
                    .entry((f.module_name.clone(), f.module_hash.clone()))
                    .or_insert_with(|| IndexedModule {
                        module_name: f.module_name.clone(),
                        module_hash: f.module_hash.clone(),
                        function_count: 0,
                        total_eliminated_bounds_checks: 0,
                        zero_unsafe: f.zero_unsafe,
                        zero_trusted: f.zero_trusted,
                        summary: f.summary.clone(),
                        exports: Vec::new(),
                    });
                entry.function_count += 1;
                entry.total_eliminated_bounds_checks += f.eliminated_bounds_checks;
                if f.is_exported {
                    entry.exports.push(f.fn_name.clone());
                }
            }
        }

        Ok(Self { modules, functions })
    }
}

fn extract_nir_contracts(func: &crate::nir::NirFunction) -> (Vec<String>, Vec<String>) {
    let mut requires = Vec::new();
    let mut ensures = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                NirInst::Requires(c) => requires.push(c.to_string()),
                NirInst::Ensures(c) => ensures.push(c.to_string()),
                _ => {}
            }
        }
    }
    (requires, ensures)
}

fn count_nir_proven_mem_ops(func: &crate::nir::NirFunction) -> usize {
    let mut count = 0usize;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if matches!(
                inst,
                NirInst::SliceLoad { .. }
                    | NirInst::SliceStore { .. }
                    | NirInst::Q8Load { .. }
                    | NirInst::VLoad { .. }
                    | NirInst::VStore { .. }
            ) {
                count += 1;
            }
        }
    }
    count
}

/// Computes transitive eliminated bounds checks for each function across its
/// intra-module call graph so exported entrypoints delegating to internal proven
/// helpers (e.g. `blake3_hash_short` -> `blake3_load_le32` / `blake3_store_le32`)
/// accurately reflect all proven bounds checks eliminated during execution.
fn compute_transitive_bcs<'a>(
    nir: &'a NirModule,
    direct_bcs: &HashMap<&'a str, usize>,
) -> HashMap<&'a str, usize> {
    let mut callees: HashMap<&'a str, Vec<&'a str>> = HashMap::with_capacity(nir.functions.len());
    for f in &nir.functions {
        let mut edges = Vec::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let NirInst::Call { callee, .. } = inst {
                    edges.push(callee.as_str());
                }
            }
        }
        callees.insert(f.name.as_str(), edges);
    }

    let mut out = HashMap::with_capacity(nir.functions.len());
    for f in &nir.functions {
        let mut visited: std::collections::HashSet<&'a str> = std::collections::HashSet::new();
        let mut stack = vec![f.name.as_str()];
        let mut sum = 0usize;
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            sum += direct_bcs.get(cur).copied().unwrap_or(0);
            if let Some(nexts) = callees.get(cur) {
                for &n in nexts {
                    if !visited.contains(n) {
                        stack.push(n);
                    }
                }
            }
        }
        out.insert(f.name.as_str(), sum);
    }
    out
}
