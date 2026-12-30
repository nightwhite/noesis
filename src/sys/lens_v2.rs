#![forbid(unsafe_code)]
//! Enterprise `noesis lens v2`: Cryptographically Signed Formal Audit Certificate,
//! Static WCET & Peak Memory Bound Analyzer, Multi-Format (RFC 8259 JSON / Standalone HTML)
//! Renderers, and Human-Readable Rust-Like Pseudocode Decompiler.
//!
//! Solves the enterprise trust paradox for post-human `!N2` `.noe` and `.noeb` v2 modules:
//! humans never author raw SSA `.noe`, so `lens v2` projects any verified module into:
//! 1. [`AuditCertificateV2`]: machine-verifiable formal safety, contract, resource, and WCET
//!    certificate bound to both the BLAKE3-256 semantic NIR digest and artifact SHA-256 digest.
//! 2. [`SignedAuditCertificate`]: RFC 8032 Ed25519 cryptographic attestation over the canonical
//!    RFC 8259 JSON payload (using zero-dependency `crate::sec_std::crypto`), detecting any
//!    1-byte tampering of bounds counts, hashes, contracts, WCET bounds, or signatures.
//! 3. Standalone self-contained HTML executive/auditor report (zero external JS/CSS/CDN links,
//!    strict XSS-safe HTML escaping).
//! 4. Clean, human-auditable Rust-like pseudocode decompilation with reconstructed semantic
//!    identifiers, precedence-aware infix expressions, structured control flow, contract
//!    attributes, and inline `// [PROVEN SAFE: 0 bounds check]` proof annotations.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::{self, Write as _};

use crate::ir::ReflexCell;
use crate::mcp::json::{parse_json, JsonValue};
use crate::nir::codec::{decode_noeb_v2, encode_canonical_payload, encode_noeb_v2, NOEB_V2_MAGIC};
use crate::nir::ir::{
    BlockId, NirBinOp, NirBlock, NirConst, NirDialect, NirFunction, NirInst, NirLoopKind,
    NirModule, NirOperand, NirSchema, NirTerminator, NirType, NirUnaryOp, ValueId,
};
use crate::nir::load_nir_bytes;
use crate::nir::lower_n2::lower_n2_module;
use crate::sec_std::crypto::{ct_eq, ed25519_public_key, ed25519_sign, ed25519_verify, sha256};
use crate::sys::ast::{
    BinAluOp, CmpOp, ContractClause, ContractExpr, Function, Operand, ReduceKind, Rhs, ScalarType,
    SchemaDef, SimdBinOp, SimdCmpOp, SimdReduceOp, Stmt, SysModule, SysType, UnaryAluOp,
};
use crate::sys::parser::parse_sys_noe;
use crate::sys::prover::{verify_sys_module, FnProofSummary, ProofCertificate};

/// Schema identifier embedded in every `AuditCertificateV2` JSON document.
pub const CERTIFICATE_SCHEMA_VERSION: &str = "noesis.lens.v2";

/// Signature suite identifier embedded in every `SignedAuditCertificate`.
pub const SIGNATURE_ALGORITHM: &str = "ed25519-rfc8032-sha256";

/// Domain separation prefix bound into every Ed25519 certificate signature.
pub const SIGNATURE_DOMAIN_SEPARATOR: &[u8] = b"noesis.lens.v2.audit_certificate\0";

/// Assumed target pointer / `usize` width in bytes for static memory & stack sizing (64-bit).
const TARGET_USIZE_BYTES: u64 = 8;

/// Maximum depth for single-use pure expression inlining in the pseudocode decompiler.
const MAX_INLINE_DEPTH: usize = 3;

/// Maximum rendered length for an inlined expression before keeping a named `let` binding.
const MAX_INLINE_CHARS: usize = 68;

// =============================================================================
// 1. Public Error & Certificate Data Model
// =============================================================================

/// Errors returned while constructing an [`AuditCertificateV2`] or decompiling source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LensError {
    Parse(String),
    Proof(String),
    Nir(String),
    InvalidInput(String),
}

impl fmt::Display for LensError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(msg) => write!(f, "lens v2 parse error: {msg}"),
            Self::Proof(msg) => write!(f, "lens v2 formal proof error: {msg}"),
            Self::Nir(msg) => write!(f, "lens v2 NIR error: {msg}"),
            Self::InvalidInput(msg) => write!(f, "lens v2 invalid input: {msg}"),
        }
    }
}

impl std::error::Error for LensError {}

/// Errors returned while verifying a [`SignedAuditCertificate`] or signed JSON envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LensVerifyError {
    UnsupportedSchemaVersion(String),
    UnsupportedAlgorithm(String),
    InvalidPublicKeyHex(String),
    InvalidSignatureHex(String),
    InvalidPayloadHashHex(String),
    InvalidEnvelopeJson(String),
    CanonicalPayloadMismatch,
    PayloadHashMismatch { expected: String, actual: String },
    KeyFingerprintMismatch { expected: String, actual: String },
    PublicKeyMismatch,
    SignatureInvalid,
}

impl fmt::Display for LensVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion(v) => {
                write!(f, "unsupported audit certificate schema version `{v}`")
            }
            Self::UnsupportedAlgorithm(a) => {
                write!(f, "unsupported signature algorithm `{a}`")
            }
            Self::InvalidPublicKeyHex(msg) => write!(f, "invalid Ed25519 public key hex: {msg}"),
            Self::InvalidSignatureHex(msg) => write!(f, "invalid Ed25519 signature hex: {msg}"),
            Self::InvalidPayloadHashHex(msg) => write!(f, "invalid payload SHA-256 hex: {msg}"),
            Self::InvalidEnvelopeJson(msg) => write!(f, "invalid signed certificate JSON: {msg}"),
            Self::CanonicalPayloadMismatch => write!(
                f,
                "certificate struct fields do not match signed canonical payload JSON (tampering detected)"
            ),
            Self::PayloadHashMismatch { expected, actual } => write!(
                f,
                "canonical payload SHA-256 mismatch: expected {expected}, computed {actual} (tampering detected)"
            ),
            Self::KeyFingerprintMismatch { expected, actual } => write!(
                f,
                "Ed25519 key fingerprint mismatch: expected {expected}, computed {actual}"
            ),
            Self::PublicKeyMismatch => {
                write!(f, "certificate public key does not match pinned trusted key")
            }
            Self::SignatureInvalid => {
                write!(f, "RFC 8032 Ed25519 cryptographic signature verification failed")
            }
        }
    }
}

impl std::error::Error for LensVerifyError {}

/// Single field in a columnar SoA schema inventory record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaFieldEntry {
    pub name: String,
    pub ty: String,
    pub byte_size: u16,
}

/// Columnar SoA schema inventory record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaInventoryEntry {
    pub name: String,
    pub align: Option<u16>,
    pub fields: Vec<SchemaFieldEntry>,
    pub row_stride_bytes: usize,
}

/// Inline `@Q8` quantized Reflex Cell inventory record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReflexCellEntry {
    pub id: u16,
    pub rows: u16,
    pub cols: u16,
    pub param_count: usize,
    pub scale: String,
    pub bias: String,
}

/// Cryptographic and structural identity of an audited Noesis module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleIdentity {
    pub dialect: String,
    /// Deterministic 64-hex-char BLAKE3-256 semantic hash of the canonical NIR module.
    pub blake3_semantic_hash: String,
    /// Deterministic 64-hex-char FIPS 180-4 SHA-256 digest of the audited source or `.noeb` bytes.
    pub source_sha256: String,
    /// Footprint of the canonical `.noeb` v2 binary encoding in bytes.
    pub noeb_v2_bytes: usize,
    pub schemas: Vec<SchemaInventoryEntry>,
    pub cells: Vec<ReflexCellEntry>,
    pub function_names: Vec<String>,
}

/// Hoare-style `requires` / `ensures` contract summary for a single function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionContracts {
    pub function: String,
    pub requires: Vec<String>,
    pub ensures: Vec<String>,
}

/// Formal memory, alias, ownership, and contract safety guarantees across the module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetyGuarantees {
    /// Always `true` for verified `!N2` modules (`!N2` has no `unsafe` keyword).
    pub zero_unsafe: bool,
    /// Number of unverified / trusted escape-hatch sites (`0` for standard verified modules).
    pub trusted_sites: usize,
    /// Total inner-loop/scalar/SIMD/`@Q8` bounds checks statically discharged at compile time.
    pub eliminated_bounds_checks: usize,
    pub proven_loads: usize,
    pub proven_stores: usize,
    pub proven_q8_loads: usize,
    pub entry_guards: usize,
    pub simd_loops: usize,
    pub slice_splits: usize,
    pub soa_projections: usize,
    pub noalias_mut_slices: usize,
    pub linear_own_allocs: usize,
    pub linear_own_frees: usize,
    pub linear_own_moves: usize,
    pub contract_summary: Vec<FunctionContracts>,
}

/// Allocation backing region for a static memory bound site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocKind {
    Arena,
    OwnHeap,
}

impl AllocKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Arena => "arena",
            Self::OwnHeap => "own_heap",
        }
    }
}

/// Individual static/symbolic allocation site recorded in a function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocSiteBound {
    pub kind: AllocKind,
    pub elem_type: String,
    pub align: Option<u16>,
    /// Exact payload byte size when statically constant (`None` if data-dependent).
    pub constant_bytes: Option<u64>,
    /// Worst-case alignment bump padding bytes (`align - 1`, or `0` when unaligned).
    pub align_padding_bytes: u64,
    /// Human/machine-readable symbolic byte expression (e.g. `128 * 8 B` or `len(%1) * 8 B`).
    pub symbolic_expr: String,
    pub in_loop: bool,
}

/// Peak stack, arena, and linear `own<T>` heap memory bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBoundSummary {
    /// Conservative static peak stack frame footprint in bytes (16-byte aligned, call-DAG aware).
    pub peak_stack_bytes: usize,
    /// Exact sum of constant `arena_alloc` payload bytes along the worst-case control path.
    pub static_arena_bytes: u64,
    /// Worst-case alignment bump-padding overhead across `arena_alloc align(N)` sites.
    pub arena_align_padding_bytes: u64,
    /// Symbolic upper-bound expression for total arena usage (e.g. `"2176 B"` or `"8 B + len(%1) * 8 B"`).
    pub arena_symbolic_bound: String,
    /// Exact sum of constant `own_alloc` payload bytes along the worst-case control path.
    pub static_own_heap_bytes: u64,
    /// Symbolic upper-bound expression for linear `own<T>` heap usage.
    pub own_symbolic_bound: String,
    pub has_dynamic_arena: bool,
    pub has_dynamic_own: bool,
    pub alloc_sites: Vec<AllocSiteBound>,
}

/// Static asymptotic loop trip-count complexity class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexityClass {
    /// Constant time: straight-line code or loops with statically constant trip counts.
    O1,
    /// Logarithmic time: halving/doubling loop progress (binary search, heap sift).
    OLogN,
    /// Linear time: single data-dependent loop dimension.
    ON,
    /// Linearithmic time: `O(N)` loop invoking `O(log N)` inner loop or helper.
    ONLogN,
    /// Bilinear / 2D nested loop time: two nested data-dependent dimensions (`R * C`).
    ORxC,
    /// Higher-order polynomial time (`O(N^k)`, `k >= 3`).
    OPoly(u8),
}

impl ComplexityClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::O1 => "O(1)",
            Self::OLogN => "O(log N)",
            Self::ON => "O(N)",
            Self::ONLogN => "O(N log N)",
            Self::ORxC => "O(R*C)",
            Self::OPoly(3) => "O(N^3)",
            Self::OPoly(_) => "O(N^k)",
        }
    }

    pub fn display_string(self) -> String {
        match self {
            Self::OPoly(k) => format!("O(N^{k})"),
            _ => self.as_str().to_string(),
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::O1 => 0,
            Self::OLogN => 1,
            Self::ON => 2,
            Self::ONLogN => 3,
            Self::ORxC => 4,
            Self::OPoly(k) => 4u8.saturating_add(k.saturating_sub(2)),
        }
    }

    /// Upper bound of two sequential execution regions (`max(self, other)`).
    pub fn seq(self, other: Self) -> Self {
        if self.rank() >= other.rank() {
            self
        } else {
            other
        }
    }

    /// Composition of an outer loop class `self` wrapping an inner body class `body`.
    pub fn nest(self, body: Self) -> Self {
        match (self, body) {
            (Self::O1, b) => b,
            (a, Self::O1) => a,
            (Self::OLogN, Self::OLogN) => Self::ON,
            (Self::OLogN, Self::ON) | (Self::ON, Self::OLogN) => Self::ONLogN,
            (Self::OLogN, Self::ONLogN) | (Self::ONLogN, Self::OLogN) => Self::ORxC,
            (Self::ON, Self::ON) => Self::ORxC,
            (Self::ON, Self::ONLogN) | (Self::ONLogN, Self::ON) => Self::ORxC,
            (Self::ON, Self::ORxC) | (Self::ORxC, Self::ON) => Self::OPoly(3),
            (Self::OLogN, Self::ORxC) | (Self::ORxC, Self::OLogN) => Self::OPoly(3),
            (Self::ORxC, Self::ORxC) => Self::OPoly(4),
            (Self::OPoly(k), Self::ON) | (Self::ON, Self::OPoly(k)) => {
                Self::OPoly(k.saturating_add(1))
            }
            (Self::OPoly(a), Self::OPoly(b)) => Self::OPoly(a.saturating_add(b)),
            (Self::OPoly(k), _) | (_, Self::OPoly(k)) => Self::OPoly(k.saturating_add(1)),
            (Self::ONLogN, Self::ONLogN) => Self::ORxC,
            (Self::ONLogN, Self::ORxC) | (Self::ORxC, Self::ONLogN) => Self::OPoly(3),
        }
    }
}

impl Ord for ComplexityClass {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank().cmp(&other.rank())
    }
}

impl PartialOrd for ComplexityClass {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Static hardware operation counts and weighted cycle estimates for one function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpWeightBreakdown {
    pub alu_ops: usize,
    pub simd_ops: usize,
    pub mem_loads: usize,
    pub mem_stores: usize,
    pub branches: usize,
    pub calls: usize,
    pub alu_cycles: u64,
    pub simd_cycles: u64,
    pub mem_cycles: u64,
    pub branch_cycles: u64,
    pub call_cycles: u64,
    pub total_weighted_cycles: u64,
}

impl OpWeightBreakdown {
    fn add_assign(&mut self, other: &Self) {
        self.alu_ops += other.alu_ops;
        self.simd_ops += other.simd_ops;
        self.mem_loads += other.mem_loads;
        self.mem_stores += other.mem_stores;
        self.branches += other.branches;
        self.calls += other.calls;
        self.alu_cycles = self.alu_cycles.saturating_add(other.alu_cycles);
        self.simd_cycles = self.simd_cycles.saturating_add(other.simd_cycles);
        self.mem_cycles = self.mem_cycles.saturating_add(other.mem_cycles);
        self.branch_cycles = self.branch_cycles.saturating_add(other.branch_cycles);
        self.call_cycles = self.call_cycles.saturating_add(other.call_cycles);
        self.total_weighted_cycles = self
            .total_weighted_cycles
            .saturating_add(other.total_weighted_cycles);
    }

    fn scale_cycles(&self, factor: u64) -> Self {
        Self {
            alu_ops: self.alu_ops,
            simd_ops: self.simd_ops,
            mem_loads: self.mem_loads,
            mem_stores: self.mem_stores,
            branches: self.branches,
            calls: self.calls,
            alu_cycles: self.alu_cycles.saturating_mul(factor),
            simd_cycles: self.simd_cycles.saturating_mul(factor),
            mem_cycles: self.mem_cycles.saturating_mul(factor),
            branch_cycles: self.branch_cycles.saturating_mul(factor),
            call_cycles: self.call_cycles.saturating_mul(factor),
            total_weighted_cycles: self.total_weighted_cycles.saturating_mul(factor),
        }
    }

    fn max_branch(a: &Self, b: &Self) -> Self {
        if a.total_weighted_cycles >= b.total_weighted_cycles {
            a.clone()
        } else {
            b.clone()
        }
    }
}

/// Static Worst-Case Execution Time (WCET) estimate for a single function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WcetEstimate {
    pub complexity_class: ComplexityClass,
    pub max_loop_depth: usize,
    pub dynamic_loop_count: usize,
    pub constant_loop_count: usize,
    /// Exact worst-case cycle bound when `complexity_class == ComplexityClass::O1`.
    pub static_wcet_cycles: Option<u64>,
    /// Symbolic worst-case cycle expression (e.g. `"18 + 24 * N cycles"`).
    pub wcet_formula: String,
    pub op_weights: OpWeightBreakdown,
}

/// Per-function formal verification, resource, WCET, and pseudocode audit entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionAuditReport {
    pub name: String,
    pub signature: String,
    pub ssa_regs: usize,
    pub proven_loads: usize,
    pub proven_stores: usize,
    pub proven_q8_loads: usize,
    pub eliminated_bounds_checks: usize,
    pub entry_guards: usize,
    pub simd_loops: usize,
    pub arena_allocs: usize,
    pub own_allocs: usize,
    pub slice_splits: usize,
    pub soa_projections: usize,
    pub noalias_mut_slices: usize,
    pub requires: Vec<String>,
    pub ensures: Vec<String>,
    pub memory: MemoryBoundSummary,
    pub wcet: WcetEstimate,
    pub pseudocode: String,
}

/// Complete Enterprise `noesis lens v2` Formal Audit Certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditCertificateV2 {
    pub schema_version: String,
    pub identity: ModuleIdentity,
    pub safety: SafetyGuarantees,
    pub memory: MemoryBoundSummary,
    pub worst_case_complexity: ComplexityClass,
    pub functions: Vec<FunctionAuditReport>,
    pub pseudocode: String,
}

/// Cryptographically Signed Enterprise Audit Certificate (RFC 8032 Ed25519 + SHA-256).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedAuditCertificate {
    pub certificate: AuditCertificateV2,
    /// Exact canonical RFC 8259 JSON payload covered by `payload_sha256` and `signature_hex`.
    pub canonical_payload_json: String,
    /// Lowercase 64-hex-char SHA-256 digest of `canonical_payload_json`.
    pub payload_sha256: String,
    /// Signature suite identifier (`"ed25519-rfc8032-sha256"`).
    pub algorithm: String,
    /// Lowercase 64-hex-char 32-byte Ed25519 public key.
    pub public_key_hex: String,
    /// Human-readable SHA-256 fingerprint of the Ed25519 public key.
    pub key_fingerprint: String,
    /// Lowercase 128-hex-char 64-byte RFC 8032 Ed25519 signature.
    pub signature_hex: String,
}

// =============================================================================
// 2. Top-Level Certificate Generators (`!N2` Source, `SysModule`, `.noeb` v2 `NirModule`)
// =============================================================================

/// Parses, formally verifies, analyzes, and decompiles a `!N2` `.noe` source module
/// into an [`AuditCertificateV2`].
pub fn generate_audit_certificate_from_source(
    source: &str,
) -> Result<AuditCertificateV2, LensError> {
    let sys_mod = parse_sys_noe(source).map_err(|e| LensError::Parse(e.to_string()))?;
    generate_audit_certificate_from_sys(&sys_mod, Some(source.as_bytes()))
}

/// Formally verifies, analyzes, and decompiles a parsed `!N2` [`SysModule`] into an
/// [`AuditCertificateV2`].
///
/// When `source_bytes` is `Some`, `identity.source_sha256` is the SHA-256 digest of those exact
/// bytes; otherwise it is the SHA-256 digest of the canonical NIR payload bytes.
pub fn generate_audit_certificate_from_sys(
    module: &SysModule,
    source_bytes: Option<&[u8]>,
) -> Result<AuditCertificateV2, LensError> {
    let proof = verify_sys_module(module).map_err(|e| LensError::Proof(e.to_string()))?;
    let nir = lower_n2_module(module).map_err(LensError::Nir)?;
    let noeb = encode_noeb_v2(&nir);
    let blake3_semantic_hash = nir.structural_hash_hex();
    let source_digest = match source_bytes {
        Some(raw) => sha256(raw),
        None => sha256(&encode_canonical_payload(&nir)),
    };

    build_sys_certificate(
        module,
        &proof,
        blake3_semantic_hash,
        bytes_to_hex(&source_digest),
        noeb.len(),
    )
}

/// Validates, analyzes, and decompiles a `.noeb` v2 [`NirModule`] directly into an
/// [`AuditCertificateV2`] (supports both `SystemsN2` and `ReflexN1` dialects).
pub fn generate_audit_certificate_from_nir(
    nir: &NirModule,
) -> Result<AuditCertificateV2, LensError> {
    nir.validate().map_err(LensError::Nir)?;
    let noeb = encode_noeb_v2(nir);
    let source_sha256 = bytes_to_hex(&sha256(&noeb));
    build_nir_certificate(nir, source_sha256, noeb.len())
}

/// Auto-detects any Noesis artifact (`.noeb` v2 `NOE\x02`, UTF-8 `!N2` `.noe`, or `!N1` `.noe`/`.noeb`)
/// and produces an [`AuditCertificateV2`] whose `source_sha256` matches the exact input bytes.
pub fn generate_audit_certificate_from_bytes(raw: &[u8]) -> Result<AuditCertificateV2, LensError> {
    if raw.starts_with(NOEB_V2_MAGIC) {
        let nir = decode_noeb_v2(raw).map_err(|e| LensError::Nir(e.to_string()))?;
        let source_sha256 = bytes_to_hex(&sha256(raw));
        return build_nir_certificate(&nir, source_sha256, raw.len());
    }
    if let Ok(text) = std::str::from_utf8(raw) {
        if crate::is_sys_dialect(text) {
            return generate_audit_certificate_from_source(text);
        }
    }
    let nir = load_nir_bytes(raw).map_err(LensError::Nir)?;
    let noeb = encode_noeb_v2(&nir);
    let source_sha256 = bytes_to_hex(&sha256(raw));
    build_nir_certificate(&nir, source_sha256, noeb.len())
}

fn build_sys_certificate(
    module: &SysModule,
    proof: &ProofCertificate,
    blake3_semantic_hash: String,
    source_sha256: String,
    noeb_v2_bytes: usize,
) -> Result<AuditCertificateV2, LensError> {
    let schemas: Vec<SchemaInventoryEntry> =
        module.schemas.iter().map(schema_def_to_inventory).collect();
    let cells: Vec<ReflexCellEntry> = module.cells.iter().map(reflex_cell_to_entry).collect();
    let function_names: Vec<String> = module.functions.iter().map(|f| f.name.clone()).collect();

    // Build function map for call-graph-aware stack & WCET propagation.
    let fn_map: HashMap<&str, &Function> = module
        .functions
        .iter()
        .map(|f| (f.name.as_str(), f))
        .collect();

    let mut stack_cache: HashMap<String, usize> = HashMap::new();
    let mut wcet_cache: HashMap<String, WcetEstimate> = HashMap::new();

    for f in &module.functions {
        let mut visiting = HashSet::new();
        let _ = compute_sys_peak_stack(f, &fn_map, &mut stack_cache, &mut visiting);
        let mut visiting_w = HashSet::new();
        let _ = analyze_sys_wcet(f, &fn_map, &mut wcet_cache, &mut visiting_w);
    }

    let mut fn_reports = Vec::with_capacity(module.functions.len());
    let mut total_proven_loads = 0usize;
    let mut total_proven_stores = 0usize;
    let mut total_proven_q8_loads = 0usize;
    let mut total_entry_guards = 0usize;
    let mut total_simd_loops = 0usize;
    let mut total_slice_splits = 0usize;
    let mut total_soa_projections = 0usize;
    let mut total_noalias_mut = 0usize;
    let mut total_own_allocs = 0usize;
    let mut total_own_frees = 0usize;
    let mut total_own_moves = 0usize;
    let mut contract_summary = Vec::new();

    let mut module_peak_stack = 0usize;
    let mut module_max_static_arena = 0u64;
    let mut module_max_arena_align = 0u64;
    let mut module_max_static_own = 0u64;
    let mut module_has_dyn_arena = false;
    let mut module_has_dyn_own = false;
    let mut module_arena_exprs: Vec<String> = Vec::new();
    let mut module_own_exprs: Vec<String> = Vec::new();
    let mut module_alloc_sites: Vec<AllocSiteBound> = Vec::new();
    let mut worst_case_complexity = ComplexityClass::O1;

    for (idx, func) in module.functions.iter().enumerate() {
        let summary: &FnProofSummary = proof.functions.get(idx).ok_or_else(|| {
            LensError::Proof(format!(
                "missing proof summary for function `{}`",
                func.name
            ))
        })?;

        let own_counts = count_sys_own_ops(func.executable_body());
        let peak_stack = *stack_cache.get(&func.name).unwrap_or(&0);
        let mem = analyze_sys_memory(func, peak_stack);
        let wcet = wcet_cache
            .get(&func.name)
            .cloned()
            .unwrap_or_else(|| WcetEstimate {
                complexity_class: ComplexityClass::O1,
                max_loop_depth: 0,
                dynamic_loop_count: 0,
                constant_loop_count: 0,
                static_wcet_cycles: Some(0),
                wcet_formula: "0 cycles (exact O(1))".to_string(),
                op_weights: OpWeightBreakdown::default(),
            });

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
        if !requires.is_empty() || !ensures.is_empty() {
            contract_summary.push(FunctionContracts {
                function: func.name.clone(),
                requires: requires.clone(),
                ensures: ensures.clone(),
            });
        }

        let eliminated = summary.proven_loads + summary.proven_stores + summary.proven_q8_loads;
        total_proven_loads += summary.proven_loads;
        total_proven_stores += summary.proven_stores;
        total_proven_q8_loads += summary.proven_q8_loads;
        total_entry_guards += summary.entry_guards;
        total_simd_loops += summary.simd_loops;
        total_slice_splits += summary.slice_splits;
        total_soa_projections += summary.soa_projections;
        total_noalias_mut += summary.noalias_mut_slices;
        total_own_allocs += own_counts.allocs;
        total_own_frees += own_counts.frees;
        total_own_moves += own_counts.moves;

        module_peak_stack = module_peak_stack.max(mem.peak_stack_bytes);
        module_max_static_arena = module_max_static_arena.max(mem.static_arena_bytes);
        module_max_arena_align = module_max_arena_align.max(mem.arena_align_padding_bytes);
        module_max_static_own = module_max_static_own.max(mem.static_own_heap_bytes);
        module_has_dyn_arena |= mem.has_dynamic_arena;
        module_has_dyn_own |= mem.has_dynamic_own;
        if mem.static_arena_bytes > 0 || mem.has_dynamic_arena {
            module_arena_exprs.push(format!("{}: {}", func.name, mem.arena_symbolic_bound));
        }
        if mem.static_own_heap_bytes > 0 || mem.has_dynamic_own {
            module_own_exprs.push(format!("{}: {}", func.name, mem.own_symbolic_bound));
        }
        module_alloc_sites.extend(mem.alloc_sites.clone());
        worst_case_complexity = worst_case_complexity.seq(wcet.complexity_class);

        let fn_pseudo = decompile_function_to_pseudocode(func, &module.schemas);
        let signature = format_sys_fn_signature(func);

        fn_reports.push(FunctionAuditReport {
            name: func.name.clone(),
            signature,
            ssa_regs: summary.ssa_regs,
            proven_loads: summary.proven_loads,
            proven_stores: summary.proven_stores,
            proven_q8_loads: summary.proven_q8_loads,
            eliminated_bounds_checks: eliminated,
            entry_guards: summary.entry_guards,
            simd_loops: summary.simd_loops,
            arena_allocs: summary.arena_allocs,
            own_allocs: own_counts.allocs,
            slice_splits: summary.slice_splits,
            soa_projections: summary.soa_projections,
            noalias_mut_slices: summary.noalias_mut_slices,
            requires,
            ensures,
            memory: mem,
            wcet,
            pseudocode: fn_pseudo,
        });
    }

    let module_arena_symbolic = if module_arena_exprs.is_empty() {
        "0 B".to_string()
    } else if module_arena_exprs.len() == 1 && !module_has_dyn_arena {
        format_bytes_with_padding(module_max_static_arena, module_max_arena_align)
    } else {
        format!("max({})", module_arena_exprs.join("; "))
    };
    let module_own_symbolic = if module_own_exprs.is_empty() {
        "0 B".to_string()
    } else if module_own_exprs.len() == 1 && !module_has_dyn_own {
        format!("{module_max_static_own} B")
    } else {
        format!("max({})", module_own_exprs.join("; "))
    };

    let pseudocode = decompile_to_pseudocode(module);

    Ok(AuditCertificateV2 {
        schema_version: CERTIFICATE_SCHEMA_VERSION.to_string(),
        identity: ModuleIdentity {
            dialect: NirDialect::SystemsN2.name().to_string(),
            blake3_semantic_hash,
            source_sha256,
            noeb_v2_bytes,
            schemas,
            cells,
            function_names,
        },
        safety: SafetyGuarantees {
            zero_unsafe: true,
            trusted_sites: 0,
            eliminated_bounds_checks: total_proven_loads
                + total_proven_stores
                + total_proven_q8_loads,
            proven_loads: total_proven_loads,
            proven_stores: total_proven_stores,
            proven_q8_loads: total_proven_q8_loads,
            entry_guards: total_entry_guards,
            simd_loops: total_simd_loops,
            slice_splits: total_slice_splits,
            soa_projections: total_soa_projections,
            noalias_mut_slices: total_noalias_mut,
            linear_own_allocs: total_own_allocs,
            linear_own_frees: total_own_frees,
            linear_own_moves: total_own_moves,
            contract_summary,
        },
        memory: MemoryBoundSummary {
            peak_stack_bytes: module_peak_stack,
            static_arena_bytes: module_max_static_arena,
            arena_align_padding_bytes: module_max_arena_align,
            arena_symbolic_bound: module_arena_symbolic,
            static_own_heap_bytes: module_max_static_own,
            own_symbolic_bound: module_own_symbolic,
            has_dynamic_arena: module_has_dyn_arena,
            has_dynamic_own: module_has_dyn_own,
            alloc_sites: module_alloc_sites,
        },
        worst_case_complexity,
        functions: fn_reports,
        pseudocode,
    })
}

fn build_nir_certificate(
    nir: &NirModule,
    source_sha256: String,
    noeb_v2_bytes: usize,
) -> Result<AuditCertificateV2, LensError> {
    let blake3_semantic_hash = nir.structural_hash_hex();
    let schemas: Vec<SchemaInventoryEntry> =
        nir.schemas.iter().map(nir_schema_to_inventory).collect();
    let cells: Vec<ReflexCellEntry> = nir.cells.iter().map(reflex_cell_to_entry).collect();
    let function_names: Vec<String> = nir.functions.iter().map(|f| f.name.clone()).collect();

    let fn_map: HashMap<&str, &NirFunction> =
        nir.functions.iter().map(|f| (f.name.as_str(), f)).collect();

    let mut stack_cache: HashMap<String, usize> = HashMap::new();
    let mut wcet_cache: HashMap<String, WcetEstimate> = HashMap::new();
    for f in &nir.functions {
        let mut visiting = HashSet::new();
        let _ = compute_nir_peak_stack(f, &fn_map, &mut stack_cache, &mut visiting);
        let mut visiting_w = HashSet::new();
        let _ = analyze_nir_wcet(f, &fn_map, &mut wcet_cache, &mut visiting_w);
    }

    let mut fn_reports = Vec::with_capacity(nir.functions.len());
    let mut total_proven_loads = 0usize;
    let mut total_proven_stores = 0usize;
    let mut total_proven_q8_loads = 0usize;
    let mut total_entry_guards = 0usize;
    let mut total_simd_loops = 0usize;
    let mut total_slice_splits = 0usize;
    let mut total_soa_projections = 0usize;
    let mut total_noalias_mut = 0usize;
    let mut total_own_allocs = 0usize;
    let mut total_own_frees = 0usize;
    let mut total_own_moves = 0usize;
    let mut contract_summary = Vec::new();

    let mut module_peak_stack = 0usize;
    let mut module_max_static_arena = 0u64;
    let mut module_max_arena_align = 0u64;
    let mut module_max_static_own = 0u64;
    let mut module_has_dyn_arena = false;
    let mut module_has_dyn_own = false;
    let mut module_arena_exprs: Vec<String> = Vec::new();
    let mut module_own_exprs: Vec<String> = Vec::new();
    let mut module_alloc_sites: Vec<AllocSiteBound> = Vec::new();
    let mut worst_case_complexity = ComplexityClass::O1;

    for func in &nir.functions {
        let mut proven_loads = 0usize;
        let mut proven_stores = 0usize;
        let mut proven_q8_loads = 0usize;
        let mut entry_guards = 0usize;
        let mut arena_allocs = 0usize;
        let mut own_allocs = 0usize;
        let mut own_frees = 0usize;
        let mut own_moves = 0usize;
        let mut slice_splits = 0usize;
        let mut soa_projections = 0usize;
        let mut noalias_mut_slices = func
            .params
            .iter()
            .filter(|p| matches!(p.ty, NirType::MutSlice(_)))
            .count();
        let mut requires = Vec::new();
        let mut ensures = Vec::new();

        for blk in &func.blocks {
            for inst in &blk.insts {
                match inst {
                    NirInst::SliceLoad { .. } | NirInst::VLoad { .. } => proven_loads += 1,
                    NirInst::SliceStore { .. } | NirInst::VStore { .. } => proven_stores += 1,
                    NirInst::Q8Load { .. }
                    | NirInst::CellLookup { .. }
                    | NirInst::CellMatVec { .. } => proven_q8_loads += 1,
                    NirInst::GuardLe { .. } | NirInst::GuardPow2 { .. } => entry_guards += 1,
                    NirInst::ArenaAlloc { .. } => {
                        arena_allocs += 1;
                        noalias_mut_slices += 1;
                        entry_guards += 1;
                    }
                    NirInst::OwnAlloc { .. } => own_allocs += 1,
                    NirInst::OwnMut { .. } => noalias_mut_slices += 1,
                    NirInst::OwnMove { .. } => own_moves += 1,
                    NirInst::OwnFree { .. } => own_frees += 1,
                    NirInst::SplitMut { .. } => {
                        slice_splits += 1;
                        noalias_mut_slices += 1;
                    }
                    NirInst::ColRo { .. } => soa_projections += 1,
                    NirInst::ColMut { .. } => {
                        soa_projections += 1;
                        noalias_mut_slices += 1;
                    }
                    NirInst::Requires(c) => requires.push(c.to_string()),
                    NirInst::Ensures(c) => ensures.push(c.to_string()),
                    _ => {}
                }
            }
        }

        let simd_loops = func
            .loop_hints
            .iter()
            .filter(|h| {
                matches!(
                    h.kind,
                    NirLoopKind::ForRange { parallel: true } | NirLoopKind::Reduce { .. }
                )
            })
            .count();

        if !requires.is_empty() || !ensures.is_empty() {
            contract_summary.push(FunctionContracts {
                function: func.name.clone(),
                requires: requires.clone(),
                ensures: ensures.clone(),
            });
        }

        let peak_stack = *stack_cache.get(&func.name).unwrap_or(&0);
        let mem = analyze_nir_memory(func, peak_stack);
        let wcet = wcet_cache
            .get(&func.name)
            .cloned()
            .unwrap_or_else(|| WcetEstimate {
                complexity_class: ComplexityClass::O1,
                max_loop_depth: 0,
                dynamic_loop_count: 0,
                constant_loop_count: 0,
                static_wcet_cycles: Some(0),
                wcet_formula: "0 cycles (exact O(1))".to_string(),
                op_weights: OpWeightBreakdown::default(),
            });

        let eliminated = proven_loads + proven_stores + proven_q8_loads;
        total_proven_loads += proven_loads;
        total_proven_stores += proven_stores;
        total_proven_q8_loads += proven_q8_loads;
        total_entry_guards += entry_guards;
        total_simd_loops += simd_loops;
        total_slice_splits += slice_splits;
        total_soa_projections += soa_projections;
        total_noalias_mut += noalias_mut_slices;
        total_own_allocs += own_allocs;
        total_own_frees += own_frees;
        total_own_moves += own_moves;

        module_peak_stack = module_peak_stack.max(mem.peak_stack_bytes);
        module_max_static_arena = module_max_static_arena.max(mem.static_arena_bytes);
        module_max_arena_align = module_max_arena_align.max(mem.arena_align_padding_bytes);
        module_max_static_own = module_max_static_own.max(mem.static_own_heap_bytes);
        module_has_dyn_arena |= mem.has_dynamic_arena;
        module_has_dyn_own |= mem.has_dynamic_own;
        if mem.static_arena_bytes > 0 || mem.has_dynamic_arena {
            module_arena_exprs.push(format!("{}: {}", func.name, mem.arena_symbolic_bound));
        }
        if mem.static_own_heap_bytes > 0 || mem.has_dynamic_own {
            module_own_exprs.push(format!("{}: {}", func.name, mem.own_symbolic_bound));
        }
        module_alloc_sites.extend(mem.alloc_sites.clone());
        worst_case_complexity = worst_case_complexity.seq(wcet.complexity_class);

        let fn_pseudo = decompile_nir_function_to_pseudocode(func);
        let signature = format_nir_fn_signature(func);

        fn_reports.push(FunctionAuditReport {
            name: func.name.clone(),
            signature,
            ssa_regs: func.value_types.len(),
            proven_loads,
            proven_stores,
            proven_q8_loads,
            eliminated_bounds_checks: eliminated,
            entry_guards,
            simd_loops,
            arena_allocs,
            own_allocs,
            slice_splits,
            soa_projections,
            noalias_mut_slices,
            requires,
            ensures,
            memory: mem,
            wcet,
            pseudocode: fn_pseudo,
        });
    }

    let module_arena_symbolic = if module_arena_exprs.is_empty() {
        "0 B".to_string()
    } else if module_arena_exprs.len() == 1 && !module_has_dyn_arena {
        format_bytes_with_padding(module_max_static_arena, module_max_arena_align)
    } else {
        format!("max({})", module_arena_exprs.join("; "))
    };
    let module_own_symbolic = if module_own_exprs.is_empty() {
        "0 B".to_string()
    } else if module_own_exprs.len() == 1 && !module_has_dyn_own {
        format!("{module_max_static_own} B")
    } else {
        format!("max({})", module_own_exprs.join("; "))
    };

    let pseudocode = decompile_nir_to_pseudocode(nir);

    Ok(AuditCertificateV2 {
        schema_version: CERTIFICATE_SCHEMA_VERSION.to_string(),
        identity: ModuleIdentity {
            dialect: nir.dialect.name().to_string(),
            blake3_semantic_hash,
            source_sha256,
            noeb_v2_bytes,
            schemas,
            cells,
            function_names,
        },
        safety: SafetyGuarantees {
            zero_unsafe: true,
            trusted_sites: 0,
            eliminated_bounds_checks: total_proven_loads
                + total_proven_stores
                + total_proven_q8_loads,
            proven_loads: total_proven_loads,
            proven_stores: total_proven_stores,
            proven_q8_loads: total_proven_q8_loads,
            entry_guards: total_entry_guards,
            simd_loops: total_simd_loops,
            slice_splits: total_slice_splits,
            soa_projections: total_soa_projections,
            noalias_mut_slices: total_noalias_mut,
            linear_own_allocs: total_own_allocs,
            linear_own_frees: total_own_frees,
            linear_own_moves: total_own_moves,
            contract_summary,
        },
        memory: MemoryBoundSummary {
            peak_stack_bytes: module_peak_stack,
            static_arena_bytes: module_max_static_arena,
            arena_align_padding_bytes: module_max_arena_align,
            arena_symbolic_bound: module_arena_symbolic,
            static_own_heap_bytes: module_max_static_own,
            own_symbolic_bound: module_own_symbolic,
            has_dynamic_arena: module_has_dyn_arena,
            has_dynamic_own: module_has_dyn_own,
            alloc_sites: module_alloc_sites,
        },
        worst_case_complexity,
        functions: fn_reports,
        pseudocode,
    })
}

fn scalar_byte_width(s: ScalarType) -> u64 {
    s.byte_size().map(u64::from).unwrap_or(TARGET_USIZE_BYTES)
}

fn sys_type_stack_bytes(ty: &SysType) -> usize {
    match ty {
        SysType::Scalar(s) => scalar_byte_width(*s) as usize,
        SysType::Vec(elem, lanes) => (scalar_byte_width(*elem) * u64::from(*lanes)) as usize,
        SysType::RoSlice(_) | SysType::MutSlice(_) | SysType::Own(_) => 16, // (ptr, len)
        SysType::SoaRo(_) | SysType::SoaMut(_) => 16,                       // (table_ptr, len)
        SysType::Arena => 24,                                               // (ptr, len, offset)
        SysType::Res(ok, err) => {
            let payload = scalar_byte_width(*ok).max(scalar_byte_width(*err)) as usize;
            align_up(payload + 1, payload.clamp(1, 8))
        }
        SysType::Void => 0,
    }
}

fn nir_type_stack_bytes(ty: &NirType) -> usize {
    match ty {
        NirType::Scalar(s) => scalar_byte_width(*s) as usize,
        NirType::Vec(elem, lanes) => (scalar_byte_width(*elem) * u64::from(*lanes)) as usize,
        NirType::RoSlice(_)
        | NirType::MutSlice(_)
        | NirType::Own(_)
        | NirType::SoaRo(_)
        | NirType::SoaMut(_) => 16,
        NirType::Arena => 24,
        NirType::Res(ok, err) => {
            let payload = scalar_byte_width(*ok).max(scalar_byte_width(*err)) as usize;
            align_up(payload + 1, payload.clamp(1, 8))
        }
        NirType::Void => 0,
        NirType::ReflexVec | NirType::ReflexSeq | NirType::ReflexBuf | NirType::ReflexDyn => 24,
    }
}

fn align_up(n: usize, align: usize) -> usize {
    if align <= 1 {
        return n;
    }
    let rem = n % align;
    if rem == 0 {
        n
    } else {
        n + (align - rem)
    }
}

fn schema_def_to_inventory(s: &SchemaDef) -> SchemaInventoryEntry {
    let mut stride = 0usize;
    let fields = s
        .fields
        .iter()
        .map(|f| {
            let w = scalar_byte_width(f.ty) as u16;
            stride += usize::from(w);
            SchemaFieldEntry {
                name: f.name.clone(),
                ty: f.ty.name().to_string(),
                byte_size: w,
            }
        })
        .collect();
    SchemaInventoryEntry {
        name: s.name.clone(),
        align: s.align,
        fields,
        row_stride_bytes: stride,
    }
}

fn nir_schema_to_inventory(s: &NirSchema) -> SchemaInventoryEntry {
    let mut stride = 0usize;
    let fields = s
        .fields
        .iter()
        .map(|f| {
            let w = scalar_byte_width(f.ty) as u16;
            stride += usize::from(w);
            SchemaFieldEntry {
                name: f.name.clone(),
                ty: f.ty.name().to_string(),
                byte_size: w,
            }
        })
        .collect();
    SchemaInventoryEntry {
        name: s.name.clone(),
        align: s.align,
        fields,
        row_stride_bytes: stride,
    }
}

fn reflex_cell_to_entry(c: &ReflexCell) -> ReflexCellEntry {
    ReflexCellEntry {
        id: c.id,
        rows: c.rows,
        cols: c.cols,
        param_count: c.expected_len(),
        scale: format!("{:.6}", c.scale),
        bias: format!("{:.6}", c.bias),
    }
}

#[derive(Default)]
struct OwnOpCounts {
    allocs: usize,
    frees: usize,
    moves: usize,
}

fn count_sys_own_ops(stmts: &[Stmt]) -> OwnOpCounts {
    let mut c = OwnOpCounts::default();
    for s in stmts {
        match s {
            Stmt::OwnAlloc { .. } => c.allocs += 1,
            Stmt::OwnFree { .. } => c.frees += 1,
            Stmt::OwnMove { .. } => c.moves += 1,
            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                let sub = count_sys_own_ops(body);
                c.allocs += sub.allocs;
                c.frees += sub.frees;
                c.moves += sub.moves;
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                let a = count_sys_own_ops(then_body);
                let b = count_sys_own_ops(else_body);
                c.allocs += a.allocs + b.allocs;
                c.frees += a.frees + b.frees;
                c.moves += a.moves + b.moves;
            }
            Stmt::Let {
                rhs: Rhs::Reduce { body, .. },
                ..
            } => {
                let sub = count_sys_own_ops(body);
                c.allocs += sub.allocs;
                c.frees += sub.frees;
                c.moves += sub.moves;
            }
            _ => {}
        }
    }
    c
}

// =============================================================================
// 3. Static Memory Bound & Peak Stack Analyzer (AST & NIR)
// =============================================================================

fn compute_sys_peak_stack(
    func: &Function,
    fn_map: &HashMap<&str, &Function>,
    cache: &mut HashMap<String, usize>,
    visiting: &mut HashSet<String>,
) -> usize {
    if let Some(&cached) = cache.get(&func.name) {
        return cached;
    }
    if !visiting.insert(func.name.clone()) {
        return 0;
    }

    let mut local_bytes = 16usize; // Saved frame pointer & return address
    for p in &func.params {
        local_bytes += sys_type_stack_bytes(&p.ty);
    }
    let mut callees = Vec::new();
    accumulate_sys_stack(func.executable_body(), &mut local_bytes, &mut callees);
    let self_frame = align_up(local_bytes, 16);

    let mut max_callee = 0usize;
    for callee_name in callees {
        if let Some(&callee_fn) = fn_map.get(callee_name.as_str()) {
            let sub = compute_sys_peak_stack(callee_fn, fn_map, cache, visiting);
            max_callee = max_callee.max(sub);
        }
    }

    visiting.remove(&func.name);
    let total = self_frame + max_callee;
    cache.insert(func.name.clone(), total);
    total
}

fn accumulate_sys_stack(stmts: &[Stmt], local_bytes: &mut usize, callees: &mut Vec<String>) {
    for stmt in stmts {
        match stmt {
            Stmt::Var { ty, .. } => {
                *local_bytes += sys_type_stack_bytes(ty).max(8);
            }
            Stmt::Let { ty, rhs, .. } => {
                // Only count oversized vector or aggregate spills conservatively; scalars stay in registers.
                if matches!(ty, SysType::Vec(_, _) | SysType::Res(_, _)) {
                    *local_bytes += sys_type_stack_bytes(ty);
                }
                match rhs {
                    Rhs::Call { callee, .. } => callees.push(callee.clone()),
                    Rhs::Reduce { acc_type, body, .. } => {
                        *local_bytes += scalar_byte_width(*acc_type) as usize;
                        accumulate_sys_stack(body, local_bytes, callees);
                    }
                    _ => {}
                }
            }
            Stmt::CallVoid { callee, .. } => callees.push(callee.clone()),
            Stmt::ArenaAlloc { .. } | Stmt::OwnAlloc { .. } | Stmt::OwnMove { .. } => {
                *local_bytes += 16; // Slice / Own fat pointer descriptor
            }
            Stmt::SplitMut { .. } => {
                *local_bytes += 32;
            }
            Stmt::ForRange { body, .. } | Stmt::WhileLt { body, .. } => {
                *local_bytes += TARGET_USIZE_BYTES as usize;
                accumulate_sys_stack(body, local_bytes, callees);
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                let mut then_bytes = 0usize;
                let mut else_bytes = 0usize;
                accumulate_sys_stack(then_body, &mut then_bytes, callees);
                accumulate_sys_stack(else_body, &mut else_bytes, callees);
                *local_bytes += then_bytes.max(else_bytes);
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
enum SymUsize {
    Const(u64),
    Expr(String),
}

impl SymUsize {
    fn as_const(&self) -> Option<u64> {
        match self {
            Self::Const(v) => Some(*v),
            Self::Expr(_) => None,
        }
    }

    fn display(&self) -> String {
        match self {
            Self::Const(v) => v.to_string(),
            Self::Expr(s) => s.clone(),
        }
    }
}

#[derive(Default)]
struct AllocPathSummary {
    static_arena_bytes: u64,
    arena_align_padding: u64,
    dyn_arena_terms: Vec<String>,
    static_own_bytes: u64,
    dyn_own_terms: Vec<String>,
    sites: Vec<AllocSiteBound>,
}

impl AllocPathSummary {
    fn merge_seq(&mut self, other: Self) {
        self.static_arena_bytes = self
            .static_arena_bytes
            .saturating_add(other.static_arena_bytes);
        self.arena_align_padding = self
            .arena_align_padding
            .saturating_add(other.arena_align_padding);
        self.dyn_arena_terms.extend(other.dyn_arena_terms);
        self.static_own_bytes = self.static_own_bytes.saturating_add(other.static_own_bytes);
        self.dyn_own_terms.extend(other.dyn_own_terms);
        self.sites.extend(other.sites);
    }

    fn merge_branch(mut a: Self, b: Self) -> Self {
        let mut sites = a.sites;
        sites.extend(b.sites);
        let static_arena = a.static_arena_bytes.max(b.static_arena_bytes);
        let arena_align = a.arena_align_padding.max(b.arena_align_padding);
        let static_own = a.static_own_bytes.max(b.static_own_bytes);
        let dyn_arena = match (a.dyn_arena_terms.is_empty(), b.dyn_arena_terms.is_empty()) {
            (true, true) => Vec::new(),
            (false, true) => a.dyn_arena_terms,
            (true, false) => b.dyn_arena_terms,
            (false, false) => vec![format!(
                "max({}, {})",
                a.dyn_arena_terms.join(" + "),
                b.dyn_arena_terms.join(" + ")
            )],
        };
        let dyn_own = match (a.dyn_own_terms.is_empty(), b.dyn_own_terms.is_empty()) {
            (true, true) => Vec::new(),
            (false, true) => a.dyn_own_terms,
            (true, false) => b.dyn_own_terms,
            (false, false) => vec![format!(
                "max({}, {})",
                a.dyn_own_terms.join(" + "),
                b.dyn_own_terms.join(" + ")
            )],
        };
        a.static_arena_bytes = static_arena;
        a.arena_align_padding = arena_align;
        a.dyn_arena_terms = dyn_arena;
        a.static_own_bytes = static_own;
        a.dyn_own_terms = dyn_own;
        a.sites = sites;
        a
    }
}

fn eval_sys_sym_operand(op: &Operand, env: &HashMap<u32, SymUsize>) -> SymUsize {
    match op {
        Operand::IntLit(v) if *v >= 0 => SymUsize::Const(*v as u64),
        Operand::UIntLit(v) if *v <= u128::from(u64::MAX) => SymUsize::Const(*v as u64),
        Operand::Reg(r) => env
            .get(r)
            .cloned()
            .unwrap_or_else(|| SymUsize::Expr(format!("%{r}"))),
        _ => SymUsize::Expr("?".to_string()),
    }
}

fn analyze_sys_memory(func: &Function, peak_stack_bytes: usize) -> MemoryBoundSummary {
    let mut env: HashMap<u32, SymUsize> = HashMap::new();
    for p in &func.params {
        env.insert(p.reg, SymUsize::Expr(format!("%{}", p.reg)));
    }
    let summary = collect_sys_allocs(func.executable_body(), &mut env, false);
    finalize_memory_summary(peak_stack_bytes, summary)
}

fn collect_sys_allocs(
    stmts: &[Stmt],
    env: &mut HashMap<u32, SymUsize>,
    in_loop: bool,
) -> AllocPathSummary {
    let mut acc = AllocPathSummary::default();
    for stmt in stmts {
        match stmt {
            Stmt::Let { reg, rhs, .. } => {
                if let Some(sym) = eval_sys_sym_rhs(rhs, env) {
                    env.insert(*reg, sym);
                }
            }
            Stmt::Var { reg, init, .. } => {
                let s = eval_sys_sym_operand(init, env);
                env.insert(*reg, s);
            }
            Stmt::Set { reg, .. } => {
                env.insert(*reg, SymUsize::Expr(format!("%{reg}")));
            }
            Stmt::ArenaAlloc {
                elem_ty,
                count,
                align,
                ..
            } => {
                let elem_bytes = scalar_byte_width(*elem_ty);
                let pad = align.map(|a| u64::from(a).saturating_sub(1)).unwrap_or(0);
                let c = eval_sys_sym_operand(count, env);
                match c.as_const() {
                    Some(n) => {
                        let bytes = n.saturating_mul(elem_bytes);
                        acc.static_arena_bytes = acc.static_arena_bytes.saturating_add(bytes);
                        acc.arena_align_padding = acc.arena_align_padding.saturating_add(pad);
                        let symbolic_expr = if pad > 0 {
                            format!("{n} * {elem_bytes} B (= {bytes} B, +<={pad} B align)")
                        } else {
                            format!("{n} * {elem_bytes} B (= {bytes} B)")
                        };
                        acc.sites.push(AllocSiteBound {
                            kind: AllocKind::Arena,
                            elem_type: elem_ty.name().to_string(),
                            align: *align,
                            constant_bytes: Some(bytes),
                            align_padding_bytes: pad,
                            symbolic_expr,
                            in_loop,
                        });
                    }
                    None => {
                        acc.arena_align_padding = acc.arena_align_padding.saturating_add(pad);
                        let expr = format!("{} * {elem_bytes} B", c.display());
                        acc.dyn_arena_terms.push(expr.clone());
                        acc.sites.push(AllocSiteBound {
                            kind: AllocKind::Arena,
                            elem_type: elem_ty.name().to_string(),
                            align: *align,
                            constant_bytes: None,
                            align_padding_bytes: pad,
                            symbolic_expr: expr,
                            in_loop,
                        });
                    }
                }
            }
            Stmt::OwnAlloc {
                elem_ty,
                count,
                align,
                ..
            } => {
                let elem_bytes = scalar_byte_width(*elem_ty);
                let c = eval_sys_sym_operand(count, env);
                match c.as_const() {
                    Some(n) => {
                        let bytes = n.saturating_mul(elem_bytes);
                        acc.static_own_bytes = acc.static_own_bytes.saturating_add(bytes);
                        let symbolic_expr = format!("{n} * {elem_bytes} B (= {bytes} B)");
                        acc.sites.push(AllocSiteBound {
                            kind: AllocKind::OwnHeap,
                            elem_type: elem_ty.name().to_string(),
                            align: *align,
                            constant_bytes: Some(bytes),
                            align_padding_bytes: 0,
                            symbolic_expr,
                            in_loop,
                        });
                    }
                    None => {
                        let expr = format!("{} * {elem_bytes} B", c.display());
                        acc.dyn_own_terms.push(expr.clone());
                        acc.sites.push(AllocSiteBound {
                            kind: AllocKind::OwnHeap,
                            elem_type: elem_ty.name().to_string(),
                            align: *align,
                            constant_bytes: None,
                            align_padding_bytes: 0,
                            symbolic_expr: expr,
                            in_loop,
                        });
                    }
                }
            }
            Stmt::ForRange {
                start, end, body, ..
            } => {
                let mut sub_env = env.clone();
                let mut sub = collect_sys_allocs(body, &mut sub_env, true);
                if !sub.sites.is_empty() {
                    let s_val = eval_sys_sym_operand(start, env);
                    let e_val = eval_sys_sym_operand(end, env);
                    match (s_val.as_const(), e_val.as_const()) {
                        (Some(lo), Some(hi)) => {
                            let trips = hi.saturating_sub(lo);
                            sub.static_arena_bytes = sub.static_arena_bytes.saturating_mul(trips);
                            sub.arena_align_padding = sub.arena_align_padding.saturating_mul(trips);
                            sub.static_own_bytes = sub.static_own_bytes.saturating_mul(trips);
                        }
                        _ => {
                            let trips_expr = if matches!(s_val.as_const(), Some(0)) {
                                e_val.display()
                            } else {
                                format!("({} - {})", e_val.display(), s_val.display())
                            };
                            if sub.static_arena_bytes > 0 {
                                sub.dyn_arena_terms
                                    .push(format!("{trips_expr} * {} B", sub.static_arena_bytes));
                                sub.static_arena_bytes = 0;
                            }
                            if sub.static_own_bytes > 0 {
                                sub.dyn_own_terms
                                    .push(format!("{trips_expr} * {} B", sub.static_own_bytes));
                                sub.static_own_bytes = 0;
                            }
                        }
                    }
                }
                acc.merge_seq(sub);
            }
            Stmt::WhileLt { body, .. } => {
                let mut sub_env = env.clone();
                let mut sub = collect_sys_allocs(body, &mut sub_env, true);
                if sub.static_arena_bytes > 0 {
                    sub.dyn_arena_terms
                        .push(format!("N * {} B", sub.static_arena_bytes));
                    sub.static_arena_bytes = 0;
                }
                if sub.static_own_bytes > 0 {
                    sub.dyn_own_terms
                        .push(format!("N * {} B", sub.static_own_bytes));
                    sub.static_own_bytes = 0;
                }
                acc.merge_seq(sub);
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                let mut then_env = env.clone();
                let mut else_env = env.clone();
                let a = collect_sys_allocs(then_body, &mut then_env, in_loop);
                let b = collect_sys_allocs(else_body, &mut else_env, in_loop);
                acc.merge_seq(AllocPathSummary::merge_branch(a, b));
            }
            _ => {}
        }
    }
    acc
}

fn eval_sys_sym_rhs(rhs: &Rhs, env: &HashMap<u32, SymUsize>) -> Option<SymUsize> {
    match rhs {
        Rhs::Const(op) => Some(eval_sys_sym_operand(op, env)),
        Rhs::Len(slice_reg) => Some(SymUsize::Expr(format!("len(%{slice_reg})"))),
        Rhs::MulChecked(a, b) => {
            let sa = eval_sys_sym_operand(a, env);
            let sb = eval_sys_sym_operand(b, env);
            match (sa.as_const(), sb.as_const()) {
                (Some(x), Some(y)) => Some(SymUsize::Const(x.saturating_mul(y))),
                _ => Some(SymUsize::Expr(format!(
                    "({} * {})",
                    sa.display(),
                    sb.display()
                ))),
            }
        }
        Rhs::BinOp(op, a, b) => {
            let sa = eval_sys_sym_operand(a, env);
            let sb = eval_sys_sym_operand(b, env);
            match (op, sa.as_const(), sb.as_const()) {
                (BinAluOp::Add, Some(x), Some(y)) => Some(SymUsize::Const(x.saturating_add(y))),
                (BinAluOp::Sub, Some(x), Some(y)) => Some(SymUsize::Const(x.saturating_sub(y))),
                (BinAluOp::Mul, Some(x), Some(y)) => Some(SymUsize::Const(x.saturating_mul(y))),
                (BinAluOp::Div, Some(x), Some(y)) if y > 0 => Some(SymUsize::Const(x / y)),
                (BinAluOp::Shl, Some(x), Some(y)) if y < 64 => Some(SymUsize::Const(x << y)),
                (BinAluOp::Shr, Some(x), Some(y)) if y < 64 => Some(SymUsize::Const(x >> y)),
                (BinAluOp::Min, Some(x), Some(y)) => Some(SymUsize::Const(x.min(y))),
                (BinAluOp::Max, Some(x), Some(y)) => Some(SymUsize::Const(x.max(y))),
                (BinAluOp::Add, _, _) => Some(SymUsize::Expr(format!(
                    "({} + {})",
                    sa.display(),
                    sb.display()
                ))),
                (BinAluOp::Sub, _, _) => Some(SymUsize::Expr(format!(
                    "({} - {})",
                    sa.display(),
                    sb.display()
                ))),
                (BinAluOp::Mul, _, _) => Some(SymUsize::Expr(format!(
                    "({} * {})",
                    sa.display(),
                    sb.display()
                ))),
                (BinAluOp::Min, _, _) => Some(SymUsize::Expr(format!(
                    "min({}, {})",
                    sa.display(),
                    sb.display()
                ))),
                (BinAluOp::Max, _, _) => Some(SymUsize::Expr(format!(
                    "max({}, {})",
                    sa.display(),
                    sb.display()
                ))),
                _ => None,
            }
        }
        _ => None,
    }
}

fn format_bytes_with_padding(static_bytes: u64, align_padding: u64) -> String {
    if align_padding > 0 {
        format!("{static_bytes} B (+ <={align_padding} B align)")
    } else {
        format!("{static_bytes} B")
    }
}

fn finalize_memory_summary(peak_stack_bytes: usize, acc: AllocPathSummary) -> MemoryBoundSummary {
    let has_dynamic_arena = !acc.dyn_arena_terms.is_empty();
    let has_dynamic_own = !acc.dyn_own_terms.is_empty();

    let arena_symbolic_bound = match (acc.static_arena_bytes, acc.dyn_arena_terms.is_empty()) {
        (0, true) => "0 B".to_string(),
        (n, true) => format_bytes_with_padding(n, acc.arena_align_padding),
        (0, false) => {
            if acc.arena_align_padding > 0 {
                format!(
                    "{} (+ <={} B align)",
                    acc.dyn_arena_terms.join(" + "),
                    acc.arena_align_padding
                )
            } else {
                acc.dyn_arena_terms.join(" + ")
            }
        }
        (n, false) => {
            if acc.arena_align_padding > 0 {
                format!(
                    "{n} B + {} (+ <={} B align)",
                    acc.dyn_arena_terms.join(" + "),
                    acc.arena_align_padding
                )
            } else {
                format!("{n} B + {}", acc.dyn_arena_terms.join(" + "))
            }
        }
    };

    let own_symbolic_bound = match (acc.static_own_bytes, acc.dyn_own_terms.is_empty()) {
        (0, true) => "0 B".to_string(),
        (n, true) => format!("{n} B"),
        (0, false) => acc.dyn_own_terms.join(" + "),
        (n, false) => format!("{n} B + {}", acc.dyn_own_terms.join(" + ")),
    };

    MemoryBoundSummary {
        peak_stack_bytes,
        static_arena_bytes: acc.static_arena_bytes,
        arena_align_padding_bytes: acc.arena_align_padding,
        arena_symbolic_bound,
        static_own_heap_bytes: acc.static_own_bytes,
        own_symbolic_bound,
        has_dynamic_arena,
        has_dynamic_own,
        alloc_sites: acc.sites,
    }
}

fn compute_nir_peak_stack(
    func: &NirFunction,
    fn_map: &HashMap<&str, &NirFunction>,
    cache: &mut HashMap<String, usize>,
    visiting: &mut HashSet<String>,
) -> usize {
    if let Some(&cached) = cache.get(&func.name) {
        return cached;
    }
    if !visiting.insert(func.name.clone()) {
        return 0;
    }
    let mut local_bytes = 16usize;
    for p in &func.params {
        local_bytes += nir_type_stack_bytes(&p.ty);
    }
    for s in &func.slots {
        local_bytes += nir_type_stack_bytes(&s.ty).max(8);
    }
    let mut callees = Vec::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            match inst {
                NirInst::Call { callee, .. } => callees.push(callee.clone()),
                NirInst::ArenaAlloc { .. } | NirInst::OwnAlloc { .. } => local_bytes += 16,
                NirInst::SplitMut { .. } => local_bytes += 32,
                _ => {}
            }
        }
    }
    let self_frame = align_up(local_bytes, 16);
    let mut max_callee = 0usize;
    for cname in callees {
        if let Some(&cfn) = fn_map.get(cname.as_str()) {
            max_callee = max_callee.max(compute_nir_peak_stack(cfn, fn_map, cache, visiting));
        }
    }
    visiting.remove(&func.name);
    let total = self_frame + max_callee;
    cache.insert(func.name.clone(), total);
    total
}

fn analyze_nir_memory(func: &NirFunction, peak_stack_bytes: usize) -> MemoryBoundSummary {
    let mut env: HashMap<u32, SymUsize> = HashMap::new();
    for p in &func.params {
        env.insert(p.value.0, SymUsize::Expr(format!("%v{}", p.value.0)));
    }
    let loop_blocks = compute_nir_loop_block_membership(func);
    let mut acc = AllocPathSummary::default();
    for blk in &func.blocks {
        let in_loop = loop_blocks.get(&blk.id).copied().unwrap_or(0) > 0;
        for inst in &blk.insts {
            match inst {
                NirInst::Copy { dst, src } => {
                    env.insert(dst.0, eval_nir_sym_operand(*src, &env));
                }
                NirInst::Len { dst, src } => {
                    env.insert(dst.0, SymUsize::Expr(format!("len(%v{})", src.0)));
                }
                NirInst::MulChecked { dst, lhs, rhs } => {
                    let a = eval_nir_sym_operand(*lhs, &env);
                    let b = eval_nir_sym_operand(*rhs, &env);
                    let v = match (a.as_const(), b.as_const()) {
                        (Some(x), Some(y)) => SymUsize::Const(x.saturating_mul(y)),
                        _ => SymUsize::Expr(format!("({} * {})", a.display(), b.display())),
                    };
                    env.insert(dst.0, v);
                }
                NirInst::ArenaAlloc {
                    dst, count, align, ..
                } => {
                    let elem = func
                        .value_types
                        .get(dst.0 as usize)
                        .and_then(NirType::slice_elem)
                        .unwrap_or(ScalarType::U8);
                    let elem_bytes = scalar_byte_width(elem);
                    let pad = align.map(|a| u64::from(a).saturating_sub(1)).unwrap_or(0);
                    let c = eval_nir_sym_operand(*count, &env);
                    match c.as_const() {
                        Some(n) if !in_loop => {
                            let bytes = n.saturating_mul(elem_bytes);
                            acc.static_arena_bytes = acc.static_arena_bytes.saturating_add(bytes);
                            acc.arena_align_padding = acc.arena_align_padding.saturating_add(pad);
                            acc.sites.push(AllocSiteBound {
                                kind: AllocKind::Arena,
                                elem_type: elem.name().to_string(),
                                align: *align,
                                constant_bytes: Some(bytes),
                                align_padding_bytes: pad,
                                symbolic_expr: format!("{n} * {elem_bytes} B (= {bytes} B)"),
                                in_loop: false,
                            });
                        }
                        _ => {
                            acc.arena_align_padding = acc.arena_align_padding.saturating_add(pad);
                            let expr = if in_loop {
                                format!("N * {} * {elem_bytes} B", c.display())
                            } else {
                                format!("{} * {elem_bytes} B", c.display())
                            };
                            acc.dyn_arena_terms.push(expr.clone());
                            acc.sites.push(AllocSiteBound {
                                kind: AllocKind::Arena,
                                elem_type: elem.name().to_string(),
                                align: *align,
                                constant_bytes: None,
                                align_padding_bytes: pad,
                                symbolic_expr: expr,
                                in_loop,
                            });
                        }
                    }
                }
                NirInst::OwnAlloc {
                    dst, count, align, ..
                } => {
                    let elem = func
                        .value_types
                        .get(dst.0 as usize)
                        .and_then(NirType::slice_elem)
                        .unwrap_or(ScalarType::U8);
                    let elem_bytes = scalar_byte_width(elem);
                    let c = eval_nir_sym_operand(*count, &env);
                    match c.as_const() {
                        Some(n) if !in_loop => {
                            let bytes = n.saturating_mul(elem_bytes);
                            acc.static_own_bytes = acc.static_own_bytes.saturating_add(bytes);
                            acc.sites.push(AllocSiteBound {
                                kind: AllocKind::OwnHeap,
                                elem_type: elem.name().to_string(),
                                align: *align,
                                constant_bytes: Some(bytes),
                                align_padding_bytes: 0,
                                symbolic_expr: format!("{n} * {elem_bytes} B (= {bytes} B)"),
                                in_loop: false,
                            });
                        }
                        _ => {
                            let expr = if in_loop {
                                format!("N * {} * {elem_bytes} B", c.display())
                            } else {
                                format!("{} * {elem_bytes} B", c.display())
                            };
                            acc.dyn_own_terms.push(expr.clone());
                            acc.sites.push(AllocSiteBound {
                                kind: AllocKind::OwnHeap,
                                elem_type: elem.name().to_string(),
                                align: *align,
                                constant_bytes: None,
                                align_padding_bytes: 0,
                                symbolic_expr: expr,
                                in_loop,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    finalize_memory_summary(peak_stack_bytes, acc)
}

fn eval_nir_sym_operand(op: NirOperand, env: &HashMap<u32, SymUsize>) -> SymUsize {
    match op {
        NirOperand::Const(c) => match c {
            NirConst::Usize(v) | NirConst::U64(v) => SymUsize::Const(v),
            NirConst::U32(v) => SymUsize::Const(u64::from(v)),
            NirConst::U16(v) => SymUsize::Const(u64::from(v)),
            NirConst::U8(v) => SymUsize::Const(u64::from(v)),
            NirConst::I64(v) if v >= 0 => SymUsize::Const(v as u64),
            NirConst::I32(v) if v >= 0 => SymUsize::Const(v as u64),
            _ => SymUsize::Expr(c.format_short()),
        },
        NirOperand::Value(v) => env
            .get(&v.0)
            .cloned()
            .unwrap_or_else(|| SymUsize::Expr(format!("%v{}", v.0))),
    }
}

// =============================================================================
// 4. Static WCET & Asymptotic Complexity Cost Model (AST & NIR)
// =============================================================================

fn bin_alu_cycles(op: BinAluOp) -> u64 {
    match op {
        BinAluOp::Add
        | BinAluOp::Sub
        | BinAluOp::Min
        | BinAluOp::Max
        | BinAluOp::And
        | BinAluOp::Or
        | BinAluOp::Xor
        | BinAluOp::Shl
        | BinAluOp::Shr => 1,
        BinAluOp::Mul
        | BinAluOp::Rotl
        | BinAluOp::Rotr
        | BinAluOp::AddSat
        | BinAluOp::SubSat
        | BinAluOp::MulHi => 3,
        BinAluOp::Div | BinAluOp::Rem => 12,
        BinAluOp::Atan2 => 18,
    }
}

fn unary_alu_cycles(op: UnaryAluOp) -> u64 {
    match op {
        UnaryAluOp::Neg
        | UnaryAluOp::Abs
        | UnaryAluOp::Not
        | UnaryAluOp::Floor
        | UnaryAluOp::Popcnt
        | UnaryAluOp::Clz
        | UnaryAluOp::Ctz
        | UnaryAluOp::Bswap
        | UnaryAluOp::Bitrev => 1,
        UnaryAluOp::Sqrt
        | UnaryAluOp::Sin
        | UnaryAluOp::Cos
        | UnaryAluOp::Tanh
        | UnaryAluOp::Exp => 14,
    }
}

fn nir_bin_cycles(op: NirBinOp) -> u64 {
    match op {
        NirBinOp::Add
        | NirBinOp::Sub
        | NirBinOp::Min
        | NirBinOp::Max
        | NirBinOp::And
        | NirBinOp::Or
        | NirBinOp::Xor
        | NirBinOp::Shl
        | NirBinOp::Shr
        | NirBinOp::GtFloat
        | NirBinOp::LtFloat => 1,
        NirBinOp::Mul
        | NirBinOp::Rotl
        | NirBinOp::Rotr
        | NirBinOp::AddSat
        | NirBinOp::SubSat
        | NirBinOp::MulHi
        | NirBinOp::VecIndex => 3,
        NirBinOp::Div | NirBinOp::Rem | NirBinOp::EuclidMod => 12,
        NirBinOp::Pow | NirBinOp::Atan2 | NirBinOp::Dot => 16,
    }
}

fn nir_unary_cycles(op: NirUnaryOp) -> u64 {
    match op {
        NirUnaryOp::Neg
        | NirUnaryOp::Abs
        | NirUnaryOp::Not
        | NirUnaryOp::Floor
        | NirUnaryOp::Popcnt
        | NirUnaryOp::Clz
        | NirUnaryOp::Ctz
        | NirUnaryOp::Bswap
        | NirUnaryOp::Bitrev => 1,
        NirUnaryOp::Sqrt
        | NirUnaryOp::Sin
        | NirUnaryOp::Cos
        | NirUnaryOp::Tanh
        | NirUnaryOp::Exp
        | NirUnaryOp::ArgMax
        | NirUnaryOp::Sum => 14,
    }
}

#[derive(Clone, Default)]
struct RegOriginMap {
    consts: HashMap<u32, u64>,
    add_const: HashMap<u32, (u32, u64)>,
    add_bounded: HashMap<u32, (u32, u64)>, // e.g., x + popcnt(u64) <= x + 64
    bounded_max: HashMap<u32, u64>,        // e.g., popcnt(u64) <= 64
    shr_of: HashMap<u32, u32>,             // dst = shr src k (k >= 1)
    div_of: HashMap<u32, u32>,             // dst = div src c (c >= 2)
    shl_or_mul2_of: HashMap<u32, u32>,     // dst = shl src k | mul src c (c >= 2)
    sub_pair: HashMap<u32, (u32, u32)>,    // dst = sub a b
    add_pair: HashMap<u32, (u32, u32)>,    // dst = add a b
    sel_pair: HashMap<u32, (u32, u32)>,    // dst = sel _ a b
    var_sources: HashMap<u32, Vec<u32>>,   // local var init/set sources inside loop body
}

impl RegOriginMap {
    fn record_let(&mut self, reg: u32, rhs: &Rhs) {
        match rhs {
            Rhs::Const(op) => {
                if let Some(c) = self.eval_const(op) {
                    self.consts.insert(reg, c);
                    self.bounded_max.insert(reg, c);
                }
            }
            Rhs::Cast(_, op) => {
                if let Some(c) = self.eval_const(op) {
                    self.consts.insert(reg, c);
                    self.bounded_max.insert(reg, c);
                } else if let Operand::Reg(r) = op {
                    if let Some(&b) = self.bounded_max.get(r) {
                        self.bounded_max.insert(reg, b);
                    }
                }
            }
            Rhs::UnaryOp(UnaryAluOp::Popcnt, _) => {
                self.bounded_max.insert(reg, 64);
            }
            Rhs::BinOp(BinAluOp::Add, a, b) => {
                if let (Some(x), Some(y)) = (self.eval_const(a), self.eval_const(b)) {
                    self.consts.insert(reg, x.saturating_add(y));
                }
                if let (Operand::Reg(ra), Some(c)) = (a, self.eval_const(b)) {
                    self.add_const.insert(reg, (*ra, c));
                } else if let (Some(c), Operand::Reg(rb)) = (self.eval_const(a), b) {
                    self.add_const.insert(reg, (*rb, c));
                } else if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
                    self.add_pair.insert(reg, (*ra, *rb));
                    if let Some(&bound) = self.bounded_max.get(rb) {
                        self.add_bounded.insert(reg, (*ra, bound));
                    } else if let Some(&bound) = self.bounded_max.get(ra) {
                        self.add_bounded.insert(reg, (*rb, bound));
                    }
                }
            }
            Rhs::BinOp(BinAluOp::Sub, a, b) => {
                if let (Some(x), Some(y)) = (self.eval_const(a), self.eval_const(b)) {
                    self.consts.insert(reg, x.saturating_sub(y));
                }
                if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
                    self.sub_pair.insert(reg, (*ra, *rb));
                }
            }
            Rhs::BinOp(BinAluOp::Shr, a, b) => {
                if let (Some(x), Some(y)) = (self.eval_const(a), self.eval_const(b)) {
                    if y < 64 {
                        self.consts.insert(reg, x >> y);
                    }
                }
                if let (Operand::Reg(ra), Some(shift)) = (a, self.eval_const(b)) {
                    if shift >= 1 {
                        self.shr_of.insert(reg, *ra);
                    }
                }
            }
            Rhs::BinOp(BinAluOp::Div, a, b) => {
                if let (Operand::Reg(ra), Some(div)) = (a, self.eval_const(b)) {
                    if div >= 2 {
                        self.div_of.insert(reg, *ra);
                    }
                }
            }
            Rhs::BinOp(BinAluOp::Shl, a, b) => {
                if let (Operand::Reg(ra), Some(shift)) = (a, self.eval_const(b)) {
                    if shift >= 1 {
                        self.shl_or_mul2_of.insert(reg, *ra);
                    }
                }
            }
            Rhs::BinOp(BinAluOp::Mul, a, b) => {
                if let (Operand::Reg(ra), Some(m)) = (a, self.eval_const(b)) {
                    if m >= 2 {
                        self.shl_or_mul2_of.insert(reg, *ra);
                    }
                } else if let (Some(m), Operand::Reg(rb)) = (self.eval_const(a), b) {
                    if m >= 2 {
                        self.shl_or_mul2_of.insert(reg, *rb);
                    }
                }
            }
            Rhs::Select(_, a, b) => {
                if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
                    self.sel_pair.insert(reg, (*ra, *rb));
                }
            }
            _ => {}
        }
    }

    fn eval_const(&self, op: &Operand) -> Option<u64> {
        match op {
            Operand::IntLit(v) if *v >= 0 => Some(*v as u64),
            Operand::UIntLit(v) if *v <= u128::from(u64::MAX) => Some(*v as u64),
            Operand::Reg(r) => self.consts.get(r).copied(),
            _ => None,
        }
    }

    /// Returns `Some(max_trips)` if `end - start` is provably bounded by a static constant.
    fn const_trip_bound(&self, start: &Operand, end: &Operand) -> Option<u64> {
        if let (Some(lo), Some(hi)) = (self.eval_const(start), self.eval_const(end)) {
            return Some(hi.saturating_sub(lo));
        }
        if let (Operand::Reg(s_reg), Operand::Reg(e_reg)) = (start, end) {
            if let Some(&(base, k)) = self.add_const.get(e_reg) {
                if base == *s_reg {
                    return Some(k);
                }
            }
            if let Some(&(base, bound)) = self.add_bounded.get(e_reg) {
                if base == *s_reg {
                    return Some(bound);
                }
            }
        }
        if let Some(0) = self.eval_const(start) {
            if let Operand::Reg(e_reg) = end {
                if let Some(&bound) = self.bounded_max.get(e_reg) {
                    return Some(bound);
                }
            }
        }
        None
    }
}

/// Detects whether a `while_lt lhs rhs` loop makes logarithmic progress (halving span or doubling cursor).
fn is_logarithmic_while(lhs: &Operand, rhs: &Operand, body: &[Stmt], outer: &RegOriginMap) -> bool {
    let mut local = outer.clone();
    let mut updates: Vec<(u32, Operand)> = Vec::new();
    collect_while_updates(body, &mut local, &mut updates);

    // Pattern 1: `while_lt C %span` where `%span` is updated via `shr %span k`, `div %span c`,
    // or `sub %span (shr %span k)` (Shar's binary search: `half = span >> 1; span -= half`).
    if let Operand::Reg(rhs_reg) = rhs {
        for &(target, ref val) in &updates {
            if target == *rhs_reg {
                if let Operand::Reg(v) = val {
                    if local.shr_of.get(v) == Some(rhs_reg) || local.div_of.get(v) == Some(rhs_reg)
                    {
                        return true;
                    }
                    if let Some(&(a, b)) = local.sub_pair.get(v) {
                        if a == *rhs_reg
                            && (local.shr_of.get(&b) == Some(rhs_reg)
                                || local.div_of.get(&b) == Some(rhs_reg))
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }

    // Pattern 2: `while_lt %idx bound` where `%idx` doubles each step (`2*idx`, `2*idx+1`, `idx << 1`),
    // e.g. binary heap `sift_down`.
    if let Operand::Reg(lhs_reg) = lhs {
        for &(target, ref val) in &updates {
            if target == *lhs_reg {
                if let Operand::Reg(v) = val {
                    if reg_doubles_from(*v, *lhs_reg, &local, 0) {
                        return true;
                    }
                }
            }
        }
    }

    // Pattern 3: Classic binary search `while_lt %lo %hi` where `%mid = %lo + ((%hi - %lo) >> 1)`
    // and either `%lo` or `%hi` is updated from `%mid`.
    if let (Operand::Reg(lo_r), Operand::Reg(hi_r)) = (lhs, rhs) {
        let mut lo_updated = false;
        let mut hi_updated = false;
        for &(target, ref val) in &updates {
            if let Operand::Reg(v) = val {
                let uses_half_diff = reg_uses_halved_diff(*v, *lo_r, *hi_r, &local, 0);
                if target == *lo_r && uses_half_diff {
                    lo_updated = true;
                }
                if target == *hi_r && uses_half_diff {
                    hi_updated = true;
                }
            }
        }
        if lo_updated || hi_updated {
            return true;
        }
    }

    false
}

fn reg_doubles_from(reg: u32, root: u32, map: &RegOriginMap, depth: usize) -> bool {
    if depth > 6 {
        return false;
    }
    if map.shl_or_mul2_of.get(&reg) == Some(&root) {
        return true;
    }
    if let Some(&(base, _)) = map.add_const.get(&reg) {
        if reg_doubles_from(base, root, map, depth + 1) {
            return true;
        }
    }
    if let Some(&(a, b)) = map.sel_pair.get(&reg) {
        if reg_doubles_from(a, root, map, depth + 1) && reg_doubles_from(b, root, map, depth + 1) {
            return true;
        }
    }
    if let Some(srcs) = map.var_sources.get(&reg) {
        if !srcs.is_empty()
            && srcs
                .iter()
                .all(|&s| s != reg && reg_doubles_from(s, root, map, depth + 1))
        {
            return true;
        }
    }
    false
}

fn reg_uses_halved_diff(reg: u32, lo: u32, hi: u32, map: &RegOriginMap, depth: usize) -> bool {
    if depth > 4 {
        return false;
    }
    if let Some(&src) = map.shr_of.get(&reg).or_else(|| map.div_of.get(&reg)) {
        if map.sub_pair.get(&src) == Some(&(hi, lo)) {
            return true;
        }
    }
    if let Some(&(a, b)) = map.add_pair.get(&reg) {
        if (a == lo && reg_uses_halved_diff(b, lo, hi, map, depth + 1))
            || (b == lo && reg_uses_halved_diff(a, lo, hi, map, depth + 1))
        {
            return true;
        }
    }
    if let Some(&(base, _)) = map.add_const.get(&reg) {
        if reg_uses_halved_diff(base, lo, hi, map, depth + 1) {
            return true;
        }
    }
    if let Some(&(a, b)) = map.sel_pair.get(&reg) {
        if reg_uses_halved_diff(a, lo, hi, map, depth + 1)
            || reg_uses_halved_diff(b, lo, hi, map, depth + 1)
        {
            return true;
        }
    }
    false
}

fn collect_while_updates(body: &[Stmt], map: &mut RegOriginMap, updates: &mut Vec<(u32, Operand)>) {
    for stmt in body {
        match stmt {
            Stmt::Let { reg, rhs, .. } => map.record_let(*reg, rhs),
            Stmt::Var {
                reg,
                init: Operand::Reg(r),
                ..
            } => {
                map.var_sources.entry(*reg).or_default().push(*r);
            }
            Stmt::Set { reg, value } => {
                if let Operand::Reg(r) = value {
                    map.var_sources.entry(*reg).or_default().push(*r);
                }
                updates.push((*reg, value.clone()));
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_while_updates(then_body, map, updates);
                collect_while_updates(else_body, map, updates);
            }
            _ => {}
        }
    }
}

struct BlockWcet {
    complexity: ComplexityClass,
    max_loop_depth: usize,
    dynamic_loops: usize,
    constant_loops: usize,
    op_weights: OpWeightBreakdown,
    /// Weighted cycles strictly outside any dynamic loop (constant preamble/epilogue).
    non_loop_cycles: u64,
    /// Peak weighted cycles per single iteration of the dominant dynamic loop chain.
    dominant_loop_body_cycles: u64,
}

impl Default for BlockWcet {
    fn default() -> Self {
        Self {
            complexity: ComplexityClass::O1,
            max_loop_depth: 0,
            dynamic_loops: 0,
            constant_loops: 0,
            op_weights: OpWeightBreakdown::default(),
            non_loop_cycles: 0,
            dominant_loop_body_cycles: 0,
        }
    }
}

fn analyze_sys_wcet(
    func: &Function,
    fn_map: &HashMap<&str, &Function>,
    cache: &mut HashMap<String, WcetEstimate>,
    visiting: &mut HashSet<String>,
) -> WcetEstimate {
    if let Some(cached) = cache.get(&func.name) {
        return cached.clone();
    }
    if !visiting.insert(func.name.clone()) {
        return WcetEstimate {
            complexity_class: ComplexityClass::ON,
            max_loop_depth: 1,
            dynamic_loop_count: 1,
            constant_loop_count: 0,
            static_wcet_cycles: None,
            wcet_formula: "recursive (bounded externally)".to_string(),
            op_weights: OpWeightBreakdown::default(),
        };
    }

    let mut origins = RegOriginMap::default();
    let bw = analyze_sys_block_wcet(
        func.executable_body(),
        0,
        &mut origins,
        fn_map,
        cache,
        visiting,
    );

    visiting.remove(&func.name);

    let static_wcet_cycles = if bw.complexity == ComplexityClass::O1 {
        Some(bw.op_weights.total_weighted_cycles)
    } else {
        None
    };

    let wcet_formula = format_wcet_formula(
        bw.complexity,
        bw.non_loop_cycles,
        bw.dominant_loop_body_cycles.max(1),
        bw.op_weights.total_weighted_cycles,
    );

    let est = WcetEstimate {
        complexity_class: bw.complexity,
        max_loop_depth: bw.max_loop_depth,
        dynamic_loop_count: bw.dynamic_loops,
        constant_loop_count: bw.constant_loops,
        static_wcet_cycles,
        wcet_formula,
        op_weights: bw.op_weights,
    };
    cache.insert(func.name.clone(), est.clone());
    est
}

fn format_wcet_formula(
    class: ComplexityClass,
    base_cycles: u64,
    loop_cycles: u64,
    total_cycles: u64,
) -> String {
    match class {
        ComplexityClass::O1 => format!("{total_cycles} cycles (exact O(1))"),
        ComplexityClass::OLogN => format!("{base_cycles} + {loop_cycles} * log2(N) cycles"),
        ComplexityClass::ON => format!("{base_cycles} + {loop_cycles} * N cycles"),
        ComplexityClass::ONLogN => format!("{base_cycles} + {loop_cycles} * N * log2(N) cycles"),
        ComplexityClass::ORxC => format!("{base_cycles} + {loop_cycles} * R * C cycles"),
        ComplexityClass::OPoly(k) => format!("{base_cycles} + {loop_cycles} * N^{k} cycles"),
    }
}

fn analyze_sys_block_wcet(
    stmts: &[Stmt],
    loop_depth: usize,
    origins: &mut RegOriginMap,
    fn_map: &HashMap<&str, &Function>,
    cache: &mut HashMap<String, WcetEstimate>,
    visiting: &mut HashSet<String>,
) -> BlockWcet {
    let mut out = BlockWcet::default();

    for stmt in stmts {
        match stmt {
            Stmt::Requires(_) | Stmt::Ensures(_) => {}
            Stmt::GuardLe { .. } | Stmt::GuardPow2 { .. } => {
                out.op_weights.branches += 1;
                out.op_weights.branch_cycles += 2;
                out.op_weights.total_weighted_cycles += 2;
                if loop_depth == 0 {
                    out.non_loop_cycles += 2;
                }
            }
            Stmt::ArenaAlloc { .. } => {
                out.op_weights.alu_ops += 2;
                out.op_weights.branches += 1;
                out.op_weights.alu_cycles += 2;
                out.op_weights.branch_cycles += 2;
                out.op_weights.total_weighted_cycles += 4;
                if loop_depth == 0 {
                    out.non_loop_cycles += 4;
                }
            }
            Stmt::OwnAlloc { .. } | Stmt::OwnFree { .. } => {
                out.op_weights.calls += 1;
                out.op_weights.call_cycles += 20;
                out.op_weights.total_weighted_cycles += 20;
                if loop_depth == 0 {
                    out.non_loop_cycles += 20;
                }
            }
            Stmt::OwnRo { .. }
            | Stmt::OwnMut { .. }
            | Stmt::OwnMove { .. }
            | Stmt::ColRo { .. }
            | Stmt::ColMut { .. }
            | Stmt::SplitMut { .. }
            | Stmt::Var { .. }
            | Stmt::Set { .. } => {
                out.op_weights.alu_ops += 1;
                out.op_weights.alu_cycles += 1;
                out.op_weights.total_weighted_cycles += 1;
                if loop_depth == 0 {
                    out.non_loop_cycles += 1;
                }
            }
            Stmt::TryRet { .. } => {
                out.op_weights.branches += 1;
                out.op_weights.branch_cycles += 2;
                out.op_weights.total_weighted_cycles += 2;
                if loop_depth == 0 {
                    out.non_loop_cycles += 2;
                }
            }
            Stmt::CallVoid { callee, .. } => {
                let (callee_class, callee_cycles) =
                    resolve_sys_callee_wcet(callee, fn_map, cache, visiting);
                out.op_weights.calls += 1;
                out.op_weights.call_cycles =
                    out.op_weights.call_cycles.saturating_add(callee_cycles);
                out.op_weights.total_weighted_cycles = out
                    .op_weights
                    .total_weighted_cycles
                    .saturating_add(callee_cycles);
                out.complexity = out.complexity.seq(callee_class);
                if loop_depth == 0 && callee_class == ComplexityClass::O1 {
                    out.non_loop_cycles = out.non_loop_cycles.saturating_add(callee_cycles);
                } else if callee_class != ComplexityClass::O1 {
                    out.dominant_loop_body_cycles =
                        out.dominant_loop_body_cycles.max(callee_cycles);
                }
            }
            Stmt::Store { .. } => {
                out.op_weights.mem_stores += 1;
                out.op_weights.mem_cycles += 3;
                out.op_weights.total_weighted_cycles += 3;
                if loop_depth == 0 {
                    out.non_loop_cycles += 3;
                }
            }
            Stmt::VStore { .. } => {
                out.op_weights.mem_stores += 1;
                out.op_weights.simd_ops += 1;
                out.op_weights.mem_cycles += 4;
                out.op_weights.simd_cycles += 1;
                out.op_weights.total_weighted_cycles += 5;
                if loop_depth == 0 {
                    out.non_loop_cycles += 5;
                }
            }
            Stmt::Prefetch { .. } => {
                out.op_weights.mem_loads += 1;
                out.op_weights.mem_cycles += 1;
                out.op_weights.total_weighted_cycles += 1;
                if loop_depth == 0 {
                    out.non_loop_cycles += 1;
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Return(_) => {
                out.op_weights.branches += 1;
                out.op_weights.branch_cycles += 1;
                out.op_weights.total_weighted_cycles += 1;
                if loop_depth == 0 {
                    out.non_loop_cycles += 1;
                }
            }
            Stmt::Let { reg, rhs, .. } => {
                origins.record_let(*reg, rhs);
                match rhs {
                    Rhs::Reduce { count, body, .. } => {
                        let mut sub_origins = origins.clone();
                        let inner = analyze_sys_block_wcet(
                            body,
                            loop_depth + 1,
                            &mut sub_origins,
                            fn_map,
                            cache,
                            visiting,
                        );
                        out.max_loop_depth = out
                            .max_loop_depth
                            .max(inner.max_loop_depth.max(loop_depth + 1));
                        out.op_weights.branches += 1;
                        out.op_weights.simd_ops += 1;
                        out.op_weights.branch_cycles += 1;
                        out.op_weights.simd_cycles += 1;
                        out.op_weights.total_weighted_cycles += 2;
                        if let Some(trips) = origins.eval_const(count) {
                            out.constant_loops += 1 + inner.constant_loops;
                            out.dynamic_loops += inner.dynamic_loops;
                            let scaled = inner.op_weights.scale_cycles(trips.max(1));
                            out.op_weights.add_assign(&scaled);
                            out.complexity = out.complexity.seq(inner.complexity);
                            if loop_depth == 0 && inner.complexity == ComplexityClass::O1 {
                                out.non_loop_cycles = out
                                    .non_loop_cycles
                                    .saturating_add(scaled.total_weighted_cycles);
                            }
                        } else {
                            out.dynamic_loops += 1 + inner.dynamic_loops;
                            out.constant_loops += inner.constant_loops;
                            out.op_weights.add_assign(&inner.op_weights);
                            let loop_class = ComplexityClass::ON.nest(inner.complexity);
                            out.complexity = out.complexity.seq(loop_class);
                            out.dominant_loop_body_cycles = out
                                .dominant_loop_body_cycles
                                .max(inner.op_weights.total_weighted_cycles.max(1));
                        }
                    }
                    Rhs::Call { callee, .. } => {
                        let (callee_class, callee_cycles) =
                            resolve_sys_callee_wcet(callee, fn_map, cache, visiting);
                        out.op_weights.calls += 1;
                        out.op_weights.call_cycles =
                            out.op_weights.call_cycles.saturating_add(callee_cycles);
                        out.op_weights.total_weighted_cycles = out
                            .op_weights
                            .total_weighted_cycles
                            .saturating_add(callee_cycles);
                        out.complexity = out.complexity.seq(callee_class);
                        if loop_depth == 0 && callee_class == ComplexityClass::O1 {
                            out.non_loop_cycles = out.non_loop_cycles.saturating_add(callee_cycles);
                        } else if callee_class != ComplexityClass::O1 {
                            out.dominant_loop_body_cycles =
                                out.dominant_loop_body_cycles.max(callee_cycles);
                        }
                    }
                    other => {
                        let w = sys_rhs_op_weight(other);
                        out.op_weights.add_assign(&w);
                        if loop_depth == 0 {
                            out.non_loop_cycles =
                                out.non_loop_cycles.saturating_add(w.total_weighted_cycles);
                        }
                    }
                }
            }
            Stmt::ForRange {
                start,
                end,
                parallel,
                body,
                ..
            } => {
                let mut sub_origins = origins.clone();
                let inner = analyze_sys_block_wcet(
                    body,
                    loop_depth + 1,
                    &mut sub_origins,
                    fn_map,
                    cache,
                    visiting,
                );
                out.max_loop_depth = out
                    .max_loop_depth
                    .max(inner.max_loop_depth.max(loop_depth + 1));
                out.op_weights.branches += 1;
                out.op_weights.branch_cycles += 1;
                out.op_weights.total_weighted_cycles += 1;
                if *parallel {
                    out.op_weights.simd_ops += 1;
                    out.op_weights.simd_cycles += 1;
                    out.op_weights.total_weighted_cycles += 1;
                }
                if let Some(trips) = origins.const_trip_bound(start, end) {
                    out.constant_loops += 1 + inner.constant_loops;
                    out.dynamic_loops += inner.dynamic_loops;
                    let scaled = inner.op_weights.scale_cycles(trips.max(1));
                    out.op_weights.add_assign(&scaled);
                    out.complexity = out.complexity.seq(inner.complexity);
                    if loop_depth == 0 && inner.complexity == ComplexityClass::O1 {
                        out.non_loop_cycles = out
                            .non_loop_cycles
                            .saturating_add(scaled.total_weighted_cycles);
                    }
                } else {
                    out.dynamic_loops += 1 + inner.dynamic_loops;
                    out.constant_loops += inner.constant_loops;
                    out.op_weights.add_assign(&inner.op_weights);
                    let loop_class = ComplexityClass::ON.nest(inner.complexity);
                    out.complexity = out.complexity.seq(loop_class);
                    out.dominant_loop_body_cycles = out
                        .dominant_loop_body_cycles
                        .max(inner.op_weights.total_weighted_cycles.max(1));
                }
            }
            Stmt::WhileLt { lhs, rhs, body } => {
                let is_log = is_logarithmic_while(lhs, rhs, body, origins);
                let mut sub_origins = origins.clone();
                let inner = analyze_sys_block_wcet(
                    body,
                    loop_depth + 1,
                    &mut sub_origins,
                    fn_map,
                    cache,
                    visiting,
                );
                out.max_loop_depth = out
                    .max_loop_depth
                    .max(inner.max_loop_depth.max(loop_depth + 1));
                out.dynamic_loops += 1 + inner.dynamic_loops;
                out.constant_loops += inner.constant_loops;
                out.op_weights.branches += 1;
                out.op_weights.branch_cycles += 2;
                out.op_weights.total_weighted_cycles += 2;
                out.op_weights.add_assign(&inner.op_weights);
                let this_loop = if is_log {
                    ComplexityClass::OLogN
                } else {
                    ComplexityClass::ON
                };
                let combined = this_loop.nest(inner.complexity);
                out.complexity = out.complexity.seq(combined);
                out.dominant_loop_body_cycles = out
                    .dominant_loop_body_cycles
                    .max(inner.op_weights.total_weighted_cycles.max(1));
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                out.op_weights.branches += 1;
                out.op_weights.branch_cycles += 2;
                out.op_weights.total_weighted_cycles += 2;
                if loop_depth == 0 {
                    out.non_loop_cycles += 2;
                }
                let mut t_orig = origins.clone();
                let mut e_orig = origins.clone();
                let t = analyze_sys_block_wcet(
                    then_body,
                    loop_depth,
                    &mut t_orig,
                    fn_map,
                    cache,
                    visiting,
                );
                let e = analyze_sys_block_wcet(
                    else_body,
                    loop_depth,
                    &mut e_orig,
                    fn_map,
                    cache,
                    visiting,
                );
                out.max_loop_depth = out
                    .max_loop_depth
                    .max(t.max_loop_depth)
                    .max(e.max_loop_depth);
                out.dynamic_loops += t.dynamic_loops.max(e.dynamic_loops);
                out.constant_loops += t.constant_loops.max(e.constant_loops);
                out.complexity = out.complexity.seq(t.complexity).seq(e.complexity);
                let worst = OpWeightBreakdown::max_branch(&t.op_weights, &e.op_weights);
                out.op_weights.add_assign(&worst);
                if loop_depth == 0 {
                    out.non_loop_cycles = out
                        .non_loop_cycles
                        .saturating_add(t.non_loop_cycles.max(e.non_loop_cycles));
                }
                out.dominant_loop_body_cycles = out
                    .dominant_loop_body_cycles
                    .max(t.dominant_loop_body_cycles)
                    .max(e.dominant_loop_body_cycles);
            }
        }
    }
    out
}

fn resolve_sys_callee_wcet(
    callee: &str,
    fn_map: &HashMap<&str, &Function>,
    cache: &mut HashMap<String, WcetEstimate>,
    visiting: &mut HashSet<String>,
) -> (ComplexityClass, u64) {
    if let Some(&cfn) = fn_map.get(callee) {
        let est = analyze_sys_wcet(cfn, fn_map, cache, visiting);
        let c = est
            .static_wcet_cycles
            .unwrap_or(est.op_weights.total_weighted_cycles.max(8));
        (est.complexity_class, c.saturating_add(4))
    } else {
        (ComplexityClass::O1, 8)
    }
}

fn sys_rhs_op_weight(rhs: &Rhs) -> OpWeightBreakdown {
    let mut w = OpWeightBreakdown::default();
    match rhs {
        Rhs::Const(_)
        | Rhs::Len(_)
        | Rhs::Cmp(_, _, _)
        | Rhs::Select(_, _, _)
        | Rhs::Cast(_, _)
        | Rhs::Ok(_)
        | Rhs::Err(_)
        | Rhs::IsOk(_)
        | Rhs::UnwrapOk(_)
        | Rhs::UnwrapErr(_) => {
            w.alu_ops = 1;
            w.alu_cycles = 1;
            w.total_weighted_cycles = 1;
        }
        Rhs::MulChecked(_, _) | Rhs::Fma(_, _, _) => {
            w.alu_ops = 1;
            w.alu_cycles = 3;
            w.total_weighted_cycles = 3;
        }
        Rhs::Clamp(_, _, _) => {
            w.alu_ops = 2;
            w.alu_cycles = 2;
            w.total_weighted_cycles = 2;
        }
        Rhs::BinOp(op, _, _) => {
            let cyc = bin_alu_cycles(*op);
            w.alu_ops = 1;
            w.alu_cycles = cyc;
            w.total_weighted_cycles = cyc;
        }
        Rhs::UnaryOp(op, _) => {
            let cyc = unary_alu_cycles(*op);
            w.alu_ops = 1;
            w.alu_cycles = cyc;
            w.total_weighted_cycles = cyc;
        }
        Rhs::Load { .. } => {
            w.mem_loads = 1;
            w.mem_cycles = 3;
            w.total_weighted_cycles = 3;
        }
        Rhs::Q8Load { .. } => {
            w.mem_loads = 1;
            w.alu_ops = 2;
            w.mem_cycles = 3;
            w.alu_cycles = 4;
            w.total_weighted_cycles = 7;
        }
        Rhs::VLoad { .. } => {
            w.mem_loads = 1;
            w.simd_ops = 1;
            w.mem_cycles = 4;
            w.simd_cycles = 1;
            w.total_weighted_cycles = 5;
        }
        Rhs::VSplat { .. }
        | Rhs::VBinOp(_, _, _)
        | Rhs::VFma(_, _, _)
        | Rhs::VCmp(_, _, _)
        | Rhs::VSelect(_, _, _)
        | Rhs::VExtract { .. }
        | Rhs::VShuffle { .. } => {
            w.simd_ops = 1;
            w.simd_cycles = 2;
            w.total_weighted_cycles = 2;
        }
        Rhs::VReduce(_, _) => {
            w.simd_ops = 1;
            w.simd_cycles = 4;
            w.total_weighted_cycles = 4;
        }
        Rhs::Call { .. } | Rhs::Reduce { .. } => {}
    }
    w
}

/// Computes static nesting depth per basic block in a `NirFunction` using `loop_hints`.
fn compute_nir_loop_block_membership(func: &NirFunction) -> HashMap<BlockId, usize> {
    let mut depth_map: HashMap<BlockId, usize> = HashMap::new();
    for hint in &func.loop_hints {
        // Blocks belonging to a loop are those reachable from header without exiting through `exit`
        // that can reach `latch` (or simply block IDs in [header..=latch] for structured NIR lowering).
        let lo = hint.header.0.min(hint.latch.0);
        let hi = hint.header.0.max(hint.latch.0);
        for blk in &func.blocks {
            if blk.id.0 >= lo && blk.id.0 <= hi && blk.id != hint.exit {
                *depth_map.entry(blk.id).or_insert(0) += 1;
            }
        }
    }
    depth_map
}

fn analyze_nir_wcet(
    func: &NirFunction,
    fn_map: &HashMap<&str, &NirFunction>,
    cache: &mut HashMap<String, WcetEstimate>,
    visiting: &mut HashSet<String>,
) -> WcetEstimate {
    if let Some(cached) = cache.get(&func.name) {
        return cached.clone();
    }
    if !visiting.insert(func.name.clone()) {
        return WcetEstimate {
            complexity_class: ComplexityClass::ON,
            max_loop_depth: 1,
            dynamic_loop_count: 1,
            constant_loop_count: 0,
            static_wcet_cycles: None,
            wcet_formula: "recursive (bounded externally)".to_string(),
            op_weights: OpWeightBreakdown::default(),
        };
    }

    let depth_map = compute_nir_loop_block_membership(func);
    let mut op_weights = OpWeightBreakdown::default();
    let mut max_loop_depth = 0usize;
    let mut non_loop_cycles = 0u64;
    let mut loop_body_cycles = 0u64;
    let mut callee_worst_class = ComplexityClass::O1;

    let mut const_loops = 0usize;
    let mut dyn_loops = 0usize;
    let mut dyn_depth_max = 0usize;
    let mut has_log_loop = false;

    for hint in &func.loop_hints {
        match hint.kind {
            NirLoopKind::ReflexGenerate { .. } => const_loops += 1,
            NirLoopKind::WhileLt => {
                // Check if loop body halves a slot (logarithmic).
                if nir_loop_is_logarithmic(func, hint.header, hint.latch) {
                    has_log_loop = true;
                }
                dyn_loops += 1;
            }
            NirLoopKind::ForRange { .. } | NirLoopKind::Reduce { .. } => {
                if nir_loop_has_const_bound(func, hint.header) {
                    const_loops += 1;
                } else {
                    dyn_loops += 1;
                }
            }
        }
    }

    for blk in &func.blocks {
        let d = depth_map.get(&blk.id).copied().unwrap_or(0);
        max_loop_depth = max_loop_depth.max(d);
        if d > 0 && dyn_loops > 0 {
            dyn_depth_max = dyn_depth_max.max(d.min(dyn_loops));
        }
        let mut blk_cyc = 0u64;
        for inst in &blk.insts {
            match inst {
                NirInst::Requires(_) | NirInst::Ensures(_) => {}
                NirInst::Call { callee, .. } => {
                    op_weights.calls += 1;
                    let (cc, cyc) = if let Some(&cfn) = fn_map.get(callee.as_str()) {
                        let sub = analyze_nir_wcet(cfn, fn_map, cache, visiting);
                        (
                            sub.complexity_class,
                            sub.static_wcet_cycles
                                .unwrap_or(sub.op_weights.total_weighted_cycles.max(8))
                                .saturating_add(4),
                        )
                    } else {
                        (ComplexityClass::O1, 8)
                    };
                    op_weights.call_cycles = op_weights.call_cycles.saturating_add(cyc);
                    op_weights.total_weighted_cycles =
                        op_weights.total_weighted_cycles.saturating_add(cyc);
                    blk_cyc = blk_cyc.saturating_add(cyc);
                    if d > 0 {
                        let nested = if has_log_loop && dyn_loops == 1 {
                            ComplexityClass::OLogN.nest(cc)
                        } else {
                            ComplexityClass::ON.nest(cc)
                        };
                        callee_worst_class = callee_worst_class.seq(nested);
                    } else {
                        callee_worst_class = callee_worst_class.seq(cc);
                    }
                }
                other => {
                    let w = nir_inst_op_weight(other);
                    blk_cyc = blk_cyc.saturating_add(w.total_weighted_cycles);
                    op_weights.add_assign(&w);
                }
            }
        }
        match blk.terminator {
            NirTerminator::CondBranch { .. } => {
                op_weights.branches += 1;
                op_weights.branch_cycles += 2;
                op_weights.total_weighted_cycles += 2;
                blk_cyc += 2;
            }
            NirTerminator::Jump(_) | NirTerminator::Return(_) => {
                op_weights.branches += 1;
                op_weights.branch_cycles += 1;
                op_weights.total_weighted_cycles += 1;
                blk_cyc += 1;
            }
            NirTerminator::Unreachable => {}
        }
        if d == 0 {
            non_loop_cycles = non_loop_cycles.saturating_add(blk_cyc);
        } else {
            loop_body_cycles = loop_body_cycles.saturating_add(blk_cyc);
        }
    }

    let loop_class = match (dyn_depth_max, has_log_loop) {
        (0, _) => ComplexityClass::O1,
        (1, true) if dyn_loops == 1 => ComplexityClass::OLogN,
        (1, _) => ComplexityClass::ON,
        (2, true) => ComplexityClass::ONLogN,
        (2, false) => ComplexityClass::ORxC,
        (k, _) => ComplexityClass::OPoly(k.min(u8::MAX as usize) as u8),
    };
    let complexity_class = loop_class.seq(callee_worst_class);

    visiting.remove(&func.name);

    let static_wcet_cycles = if complexity_class == ComplexityClass::O1 {
        Some(op_weights.total_weighted_cycles)
    } else {
        None
    };
    let wcet_formula = format_wcet_formula(
        complexity_class,
        non_loop_cycles,
        loop_body_cycles.max(1),
        op_weights.total_weighted_cycles,
    );

    let est = WcetEstimate {
        complexity_class,
        max_loop_depth,
        dynamic_loop_count: dyn_loops,
        constant_loop_count: const_loops,
        static_wcet_cycles,
        wcet_formula,
        op_weights,
    };
    cache.insert(func.name.clone(), est.clone());
    est
}

fn nir_loop_has_const_bound(func: &NirFunction, header: BlockId) -> bool {
    let Some(blk) = func.blocks.get(header.0 as usize) else {
        return false;
    };
    for inst in &blk.insts {
        if let NirInst::Cmp {
            op: CmpOp::Lt,
            rhs: NirOperand::Const(_),
            ..
        } = inst
        {
            return true;
        }
    }
    false
}

fn nir_loop_is_logarithmic(func: &NirFunction, header: BlockId, latch: BlockId) -> bool {
    let lo = header.0.min(latch.0);
    let hi = header.0.max(latch.0);
    let mut has_shr_or_div = false;
    for blk in &func.blocks {
        if blk.id.0 >= lo && blk.id.0 <= hi {
            for inst in &blk.insts {
                if let NirInst::BinOp {
                    op: NirBinOp::Shr | NirBinOp::Div,
                    rhs: NirOperand::Const(NirConst::Usize(k)),
                    ..
                } = inst
                {
                    if *k >= 1 {
                        has_shr_or_div = true;
                    }
                }
            }
        }
    }
    has_shr_or_div
}

fn nir_inst_op_weight(inst: &NirInst) -> OpWeightBreakdown {
    let mut w = OpWeightBreakdown::default();
    match inst {
        NirInst::Copy { .. }
        | NirInst::SlotLoad { .. }
        | NirInst::SlotStore { .. }
        | NirInst::Len { .. }
        | NirInst::Cmp { .. }
        | NirInst::Select { .. }
        | NirInst::Cast { .. }
        | NirInst::ColRo { .. }
        | NirInst::ColMut { .. }
        | NirInst::SplitMut { .. }
        | NirInst::OwnRo { .. }
        | NirInst::OwnMut { .. }
        | NirInst::OwnMove { .. }
        | NirInst::ResOk { .. }
        | NirInst::ResErr { .. }
        | NirInst::ResIsOk { .. }
        | NirInst::ResUnwrapOk { .. }
        | NirInst::ResUnwrapErr { .. }
        | NirInst::VecPack { .. }
        | NirInst::SeqBufNew { .. }
        | NirInst::SeqBufPush { .. }
        | NirInst::SeqBufFinish { .. } => {
            w.alu_ops = 1;
            w.alu_cycles = 1;
            w.total_weighted_cycles = 1;
        }
        NirInst::MulChecked { .. } | NirInst::Fma { .. } => {
            w.alu_ops = 1;
            w.alu_cycles = 3;
            w.total_weighted_cycles = 3;
        }
        NirInst::Clamp { .. } => {
            w.alu_ops = 2;
            w.alu_cycles = 2;
            w.total_weighted_cycles = 2;
        }
        NirInst::BinOp { op, .. } => {
            let cyc = nir_bin_cycles(*op);
            w.alu_ops = 1;
            w.alu_cycles = cyc;
            w.total_weighted_cycles = cyc;
        }
        NirInst::UnaryOp { op, .. } => {
            let cyc = nir_unary_cycles(*op);
            w.alu_ops = 1;
            w.alu_cycles = cyc;
            w.total_weighted_cycles = cyc;
        }
        NirInst::SliceLoad { .. } => {
            w.mem_loads = 1;
            w.mem_cycles = 3;
            w.total_weighted_cycles = 3;
        }
        NirInst::SliceStore { .. } => {
            w.mem_stores = 1;
            w.mem_cycles = 3;
            w.total_weighted_cycles = 3;
        }
        NirInst::Prefetch { .. } => {
            w.mem_loads = 1;
            w.mem_cycles = 1;
            w.total_weighted_cycles = 1;
        }
        NirInst::GuardLe { .. } | NirInst::GuardPow2 { .. } => {
            w.branches = 1;
            w.branch_cycles = 2;
            w.total_weighted_cycles = 2;
        }
        NirInst::ArenaAlloc { .. } => {
            w.alu_ops = 2;
            w.branches = 1;
            w.alu_cycles = 2;
            w.branch_cycles = 2;
            w.total_weighted_cycles = 4;
        }
        NirInst::OwnAlloc { .. } | NirInst::OwnFree { .. } => {
            w.calls = 1;
            w.call_cycles = 20;
            w.total_weighted_cycles = 20;
        }
        NirInst::Q8Load { .. } | NirInst::CellLookup { .. } | NirInst::CellMatVec { .. } => {
            w.mem_loads = 1;
            w.alu_ops = 2;
            w.mem_cycles = 3;
            w.alu_cycles = 4;
            w.total_weighted_cycles = 7;
        }
        NirInst::VLoad { .. } => {
            w.mem_loads = 1;
            w.simd_ops = 1;
            w.mem_cycles = 4;
            w.simd_cycles = 1;
            w.total_weighted_cycles = 5;
        }
        NirInst::VStore { .. } => {
            w.mem_stores = 1;
            w.simd_ops = 1;
            w.mem_cycles = 4;
            w.simd_cycles = 1;
            w.total_weighted_cycles = 5;
        }
        NirInst::VSplat { .. }
        | NirInst::VBinOp { .. }
        | NirInst::VFma { .. }
        | NirInst::VCmp { .. }
        | NirInst::VSelect { .. }
        | NirInst::VExtract { .. }
        | NirInst::VShuffle { .. } => {
            w.simd_ops = 1;
            w.simd_cycles = 2;
            w.total_weighted_cycles = 2;
        }
        NirInst::VReduce { .. } => {
            w.simd_ops = 1;
            w.simd_cycles = 4;
            w.total_weighted_cycles = 4;
        }
        NirInst::Call { .. } | NirInst::Requires(_) | NirInst::Ensures(_) => {}
    }
    w
}

// =============================================================================
// 5. Cryptographic Attestation (RFC 8032 Ed25519 + SHA-256)
// =============================================================================

fn build_signing_message(payload_digest: &[u8; 32], canonical_json: &[u8]) -> Vec<u8> {
    let mut msg =
        Vec::with_capacity(SIGNATURE_DOMAIN_SEPARATOR.len() + 32 + 8 + canonical_json.len());
    msg.extend_from_slice(SIGNATURE_DOMAIN_SEPARATOR);
    msg.extend_from_slice(payload_digest);
    msg.extend_from_slice(&(canonical_json.len() as u64).to_be_bytes());
    msg.extend_from_slice(canonical_json);
    msg
}

/// Computes a concise human-readable Ed25519 public key fingerprint (`SHA256:xxxx:xxxx:xxxx:xxxx`).
pub fn format_key_fingerprint(public_key: &[u8; 32]) -> String {
    let h = sha256(public_key);
    format!(
        "SHA256:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}",
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    )
}

/// Signs an [`AuditCertificateV2`] using a 32-byte RFC 8032 Ed25519 seed from
/// `crate::sec_std::crypto::ed25519_sign`.
pub fn sign_certificate(
    cert: &AuditCertificateV2,
    ed25519_seed: &[u8; 32],
) -> SignedAuditCertificate {
    let canonical_payload_json = render_certificate_json(cert);
    let payload_digest = sha256(canonical_payload_json.as_bytes());
    let payload_sha256 = bytes_to_hex(&payload_digest);
    let msg = build_signing_message(&payload_digest, canonical_payload_json.as_bytes());
    let public_key = ed25519_public_key(ed25519_seed);
    let signature = ed25519_sign(ed25519_seed, &msg);

    SignedAuditCertificate {
        certificate: cert.clone(),
        canonical_payload_json,
        payload_sha256,
        algorithm: SIGNATURE_ALGORITHM.to_string(),
        public_key_hex: bytes_to_hex(&public_key),
        key_fingerprint: format_key_fingerprint(&public_key),
        signature_hex: bytes_to_hex(&signature),
    }
}

/// Strictly verifies a [`SignedAuditCertificate`]:
/// 1. Checks schema version and signature algorithm.
/// 2. Re-serializes `signed.certificate` and compares in constant time against
///    `signed.canonical_payload_json` (catching any mutation to struct fields).
/// 3. Recomputes SHA-256 over `signed.canonical_payload_json` and compares in constant time
///    against `signed.payload_sha256`.
/// 4. Validates Ed25519 public key, fingerprint, and RFC 8032 signature over the domain-separated
///    message.
pub fn verify_signed_certificate(signed: &SignedAuditCertificate) -> Result<(), LensVerifyError> {
    if signed.certificate.schema_version != CERTIFICATE_SCHEMA_VERSION {
        return Err(LensVerifyError::UnsupportedSchemaVersion(
            signed.certificate.schema_version.clone(),
        ));
    }
    if signed.algorithm != SIGNATURE_ALGORITHM {
        return Err(LensVerifyError::UnsupportedAlgorithm(
            signed.algorithm.clone(),
        ));
    }

    let recomputed_canonical = render_certificate_json(&signed.certificate);
    if !ct_eq(
        recomputed_canonical.as_bytes(),
        signed.canonical_payload_json.as_bytes(),
    ) {
        return Err(LensVerifyError::CanonicalPayloadMismatch);
    }

    let expected_digest = decode_hex_fixed::<32>(&signed.payload_sha256)
        .map_err(LensVerifyError::InvalidPayloadHashHex)?;
    let actual_digest = sha256(signed.canonical_payload_json.as_bytes());
    if !ct_eq(&expected_digest, &actual_digest) {
        return Err(LensVerifyError::PayloadHashMismatch {
            expected: signed.payload_sha256.clone(),
            actual: bytes_to_hex(&actual_digest),
        });
    }

    let public_key = decode_hex_fixed::<32>(&signed.public_key_hex)
        .map_err(LensVerifyError::InvalidPublicKeyHex)?;
    let expected_fp = format_key_fingerprint(&public_key);
    if !ct_eq(signed.key_fingerprint.as_bytes(), expected_fp.as_bytes()) {
        return Err(LensVerifyError::KeyFingerprintMismatch {
            expected: expected_fp,
            actual: signed.key_fingerprint.clone(),
        });
    }

    let signature = decode_hex_fixed::<64>(&signed.signature_hex)
        .map_err(LensVerifyError::InvalidSignatureHex)?;
    let msg = build_signing_message(&actual_digest, signed.canonical_payload_json.as_bytes());
    if !ed25519_verify(&public_key, &msg, &signature) {
        return Err(LensVerifyError::SignatureInvalid);
    }
    Ok(())
}

/// Verifies a [`SignedAuditCertificate`] and additionally pins the signer against an expected
/// 32-byte Ed25519 public key in constant time.
pub fn verify_signed_certificate_with_key(
    signed: &SignedAuditCertificate,
    expected_public_key: &[u8; 32],
) -> Result<(), LensVerifyError> {
    let pk = decode_hex_fixed::<32>(&signed.public_key_hex)
        .map_err(LensVerifyError::InvalidPublicKeyHex)?;
    if !ct_eq(&pk, expected_public_key) {
        return Err(LensVerifyError::PublicKeyMismatch);
    }
    verify_signed_certificate(signed)
}

/// Parses and cryptographically verifies a signed certificate JSON envelope emitted by
/// [`render_signed_certificate_json`], detecting any 1-byte tampering of the JSON document.
pub fn verify_signed_certificate_json(json_text: &str) -> Result<(), LensVerifyError> {
    let root =
        parse_json(json_text).map_err(|e| LensVerifyError::InvalidEnvelopeJson(e.to_string()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| LensVerifyError::InvalidEnvelopeJson("root must be a JSON object".into()))?;

    let algorithm = obj
        .get("algorithm")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| LensVerifyError::InvalidEnvelopeJson("missing string `algorithm`".into()))?;
    if algorithm != SIGNATURE_ALGORITHM {
        return Err(LensVerifyError::UnsupportedAlgorithm(algorithm.to_string()));
    }

    let cert_val = obj.get("certificate").ok_or_else(|| {
        LensVerifyError::InvalidEnvelopeJson("missing `certificate` object".into())
    })?;
    let schema_ver = cert_val
        .get("schema_version")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            LensVerifyError::InvalidEnvelopeJson("missing `certificate.schema_version`".into())
        })?;
    if schema_ver != CERTIFICATE_SCHEMA_VERSION {
        return Err(LensVerifyError::UnsupportedSchemaVersion(
            schema_ver.to_string(),
        ));
    }

    let payload_sha256 = obj
        .get("payload_sha256")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            LensVerifyError::InvalidEnvelopeJson("missing string `payload_sha256`".into())
        })?;
    let public_key_hex = obj
        .get("public_key_hex")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            LensVerifyError::InvalidEnvelopeJson("missing string `public_key_hex`".into())
        })?;
    let key_fingerprint = obj
        .get("key_fingerprint")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            LensVerifyError::InvalidEnvelopeJson("missing string `key_fingerprint`".into())
        })?;
    let signature_hex = obj
        .get("signature_hex")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            LensVerifyError::InvalidEnvelopeJson("missing string `signature_hex`".into())
        })?;

    // Canonical re-serialization (BTreeMap-sorted keys) guarantees byte-for-byte reproducibility.
    let canonical_payload = cert_val.to_json_string();
    let expected_digest =
        decode_hex_fixed::<32>(payload_sha256).map_err(LensVerifyError::InvalidPayloadHashHex)?;
    let actual_digest = sha256(canonical_payload.as_bytes());
    if !ct_eq(&expected_digest, &actual_digest) {
        return Err(LensVerifyError::PayloadHashMismatch {
            expected: payload_sha256.to_string(),
            actual: bytes_to_hex(&actual_digest),
        });
    }

    let public_key =
        decode_hex_fixed::<32>(public_key_hex).map_err(LensVerifyError::InvalidPublicKeyHex)?;
    let expected_fp = format_key_fingerprint(&public_key);
    if !ct_eq(key_fingerprint.as_bytes(), expected_fp.as_bytes()) {
        return Err(LensVerifyError::KeyFingerprintMismatch {
            expected: expected_fp,
            actual: key_fingerprint.to_string(),
        });
    }

    let signature =
        decode_hex_fixed::<64>(signature_hex).map_err(LensVerifyError::InvalidSignatureHex)?;
    let msg = build_signing_message(&actual_digest, canonical_payload.as_bytes());
    if !ed25519_verify(&public_key, &msg, &signature) {
        return Err(LensVerifyError::SignatureInvalid);
    }
    Ok(())
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn decode_hex_fixed<const N: usize>(hex: &str) -> Result<[u8; N], String> {
    if hex.len() != N * 2 {
        return Err(format!(
            "expected {} hex chars ({N} bytes), got {}",
            N * 2,
            hex.len()
        ));
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = hex_nibble(bytes[i * 2])
            .ok_or_else(|| format!("invalid hex byte at offset {}", i * 2))?;
        let lo = hex_nibble(bytes[i * 2 + 1])
            .ok_or_else(|| format!("invalid hex byte at offset {}", i * 2 + 1))?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// =============================================================================
// 6. Strict RFC 8259 JSON Serialization
// =============================================================================

fn memory_to_json(mem: &MemoryBoundSummary) -> JsonValue {
    let sites: Vec<JsonValue> = mem
        .alloc_sites
        .iter()
        .map(|s| {
            let mut m = BTreeMap::new();
            m.insert(
                "kind".to_string(),
                JsonValue::Str(s.kind.as_str().to_string()),
            );
            m.insert("elem_type".to_string(), JsonValue::Str(s.elem_type.clone()));
            m.insert(
                "align".to_string(),
                s.align
                    .map_or(JsonValue::Null, |a| JsonValue::UInt(u64::from(a))),
            );
            m.insert(
                "constant_bytes".to_string(),
                s.constant_bytes.map_or(JsonValue::Null, JsonValue::UInt),
            );
            m.insert(
                "align_padding_bytes".to_string(),
                JsonValue::UInt(s.align_padding_bytes),
            );
            m.insert(
                "symbolic_expr".to_string(),
                JsonValue::Str(s.symbolic_expr.clone()),
            );
            m.insert("in_loop".to_string(), JsonValue::Bool(s.in_loop));
            JsonValue::Object(m)
        })
        .collect();

    JsonValue::object([
        (
            "peak_stack_bytes",
            JsonValue::UInt(mem.peak_stack_bytes as u64),
        ),
        (
            "static_arena_bytes",
            JsonValue::UInt(mem.static_arena_bytes),
        ),
        (
            "arena_align_padding_bytes",
            JsonValue::UInt(mem.arena_align_padding_bytes),
        ),
        (
            "arena_symbolic_bound",
            JsonValue::Str(mem.arena_symbolic_bound.clone()),
        ),
        (
            "static_own_heap_bytes",
            JsonValue::UInt(mem.static_own_heap_bytes),
        ),
        (
            "own_symbolic_bound",
            JsonValue::Str(mem.own_symbolic_bound.clone()),
        ),
        ("has_dynamic_arena", JsonValue::Bool(mem.has_dynamic_arena)),
        ("has_dynamic_own", JsonValue::Bool(mem.has_dynamic_own)),
        ("alloc_sites", JsonValue::Array(sites)),
    ])
}

fn op_weights_to_json(w: &OpWeightBreakdown) -> JsonValue {
    JsonValue::object([
        ("alu_ops", JsonValue::UInt(w.alu_ops as u64)),
        ("simd_ops", JsonValue::UInt(w.simd_ops as u64)),
        ("mem_loads", JsonValue::UInt(w.mem_loads as u64)),
        ("mem_stores", JsonValue::UInt(w.mem_stores as u64)),
        ("branches", JsonValue::UInt(w.branches as u64)),
        ("calls", JsonValue::UInt(w.calls as u64)),
        ("alu_cycles", JsonValue::UInt(w.alu_cycles)),
        ("simd_cycles", JsonValue::UInt(w.simd_cycles)),
        ("mem_cycles", JsonValue::UInt(w.mem_cycles)),
        ("branch_cycles", JsonValue::UInt(w.branch_cycles)),
        ("call_cycles", JsonValue::UInt(w.call_cycles)),
        (
            "total_weighted_cycles",
            JsonValue::UInt(w.total_weighted_cycles),
        ),
    ])
}

fn wcet_to_json(w: &WcetEstimate) -> JsonValue {
    JsonValue::object([
        (
            "complexity_class",
            JsonValue::Str(w.complexity_class.display_string()),
        ),
        ("max_loop_depth", JsonValue::UInt(w.max_loop_depth as u64)),
        (
            "dynamic_loop_count",
            JsonValue::UInt(w.dynamic_loop_count as u64),
        ),
        (
            "constant_loop_count",
            JsonValue::UInt(w.constant_loop_count as u64),
        ),
        (
            "static_wcet_cycles",
            w.static_wcet_cycles
                .map_or(JsonValue::Null, JsonValue::UInt),
        ),
        ("wcet_formula", JsonValue::Str(w.wcet_formula.clone())),
        ("op_weights", op_weights_to_json(&w.op_weights)),
    ])
}

/// Converts an [`AuditCertificateV2`] into a canonical [`JsonValue`] tree.
pub fn certificate_to_json_value(cert: &AuditCertificateV2) -> JsonValue {
    let schemas: Vec<JsonValue> = cert
        .identity
        .schemas
        .iter()
        .map(|s| {
            let fields = s
                .fields
                .iter()
                .map(|f| {
                    JsonValue::object([
                        ("name", JsonValue::Str(f.name.clone())),
                        ("type", JsonValue::Str(f.ty.clone())),
                        ("byte_size", JsonValue::UInt(u64::from(f.byte_size))),
                    ])
                })
                .collect();
            JsonValue::object([
                ("name", JsonValue::Str(s.name.clone())),
                (
                    "align",
                    s.align
                        .map_or(JsonValue::Null, |a| JsonValue::UInt(u64::from(a))),
                ),
                ("fields", JsonValue::Array(fields)),
                (
                    "row_stride_bytes",
                    JsonValue::UInt(s.row_stride_bytes as u64),
                ),
            ])
        })
        .collect();

    let cells: Vec<JsonValue> = cert
        .identity
        .cells
        .iter()
        .map(|c| {
            JsonValue::object([
                ("id", JsonValue::UInt(u64::from(c.id))),
                ("rows", JsonValue::UInt(u64::from(c.rows))),
                ("cols", JsonValue::UInt(u64::from(c.cols))),
                ("param_count", JsonValue::UInt(c.param_count as u64)),
                ("scale", JsonValue::Str(c.scale.clone())),
                ("bias", JsonValue::Str(c.bias.clone())),
            ])
        })
        .collect();

    let fn_names: Vec<JsonValue> = cert
        .identity
        .function_names
        .iter()
        .map(|n| JsonValue::Str(n.clone()))
        .collect();

    let identity = JsonValue::object([
        ("dialect", JsonValue::Str(cert.identity.dialect.clone())),
        (
            "blake3_semantic_hash",
            JsonValue::Str(cert.identity.blake3_semantic_hash.clone()),
        ),
        (
            "source_sha256",
            JsonValue::Str(cert.identity.source_sha256.clone()),
        ),
        (
            "noeb_v2_bytes",
            JsonValue::UInt(cert.identity.noeb_v2_bytes as u64),
        ),
        ("schemas", JsonValue::Array(schemas)),
        ("cells", JsonValue::Array(cells)),
        ("function_names", JsonValue::Array(fn_names)),
    ]);

    let contracts: Vec<JsonValue> = cert
        .safety
        .contract_summary
        .iter()
        .map(|c| {
            JsonValue::object([
                ("function", JsonValue::Str(c.function.clone())),
                (
                    "requires",
                    JsonValue::Array(c.requires.iter().cloned().map(JsonValue::Str).collect()),
                ),
                (
                    "ensures",
                    JsonValue::Array(c.ensures.iter().cloned().map(JsonValue::Str).collect()),
                ),
            ])
        })
        .collect();

    let safety = JsonValue::object([
        ("zero_unsafe", JsonValue::Bool(cert.safety.zero_unsafe)),
        (
            "trusted_sites",
            JsonValue::UInt(cert.safety.trusted_sites as u64),
        ),
        (
            "eliminated_bounds_checks",
            JsonValue::UInt(cert.safety.eliminated_bounds_checks as u64),
        ),
        (
            "proven_loads",
            JsonValue::UInt(cert.safety.proven_loads as u64),
        ),
        (
            "proven_stores",
            JsonValue::UInt(cert.safety.proven_stores as u64),
        ),
        (
            "proven_q8_loads",
            JsonValue::UInt(cert.safety.proven_q8_loads as u64),
        ),
        (
            "entry_guards",
            JsonValue::UInt(cert.safety.entry_guards as u64),
        ),
        ("simd_loops", JsonValue::UInt(cert.safety.simd_loops as u64)),
        (
            "slice_splits",
            JsonValue::UInt(cert.safety.slice_splits as u64),
        ),
        (
            "soa_projections",
            JsonValue::UInt(cert.safety.soa_projections as u64),
        ),
        (
            "noalias_mut_slices",
            JsonValue::UInt(cert.safety.noalias_mut_slices as u64),
        ),
        (
            "linear_own_allocs",
            JsonValue::UInt(cert.safety.linear_own_allocs as u64),
        ),
        (
            "linear_own_frees",
            JsonValue::UInt(cert.safety.linear_own_frees as u64),
        ),
        (
            "linear_own_moves",
            JsonValue::UInt(cert.safety.linear_own_moves as u64),
        ),
        ("contract_summary", JsonValue::Array(contracts)),
    ]);

    let functions: Vec<JsonValue> = cert
        .functions
        .iter()
        .map(|f| {
            JsonValue::object([
                ("name", JsonValue::Str(f.name.clone())),
                ("signature", JsonValue::Str(f.signature.clone())),
                ("ssa_regs", JsonValue::UInt(f.ssa_regs as u64)),
                ("proven_loads", JsonValue::UInt(f.proven_loads as u64)),
                ("proven_stores", JsonValue::UInt(f.proven_stores as u64)),
                ("proven_q8_loads", JsonValue::UInt(f.proven_q8_loads as u64)),
                (
                    "eliminated_bounds_checks",
                    JsonValue::UInt(f.eliminated_bounds_checks as u64),
                ),
                ("entry_guards", JsonValue::UInt(f.entry_guards as u64)),
                ("simd_loops", JsonValue::UInt(f.simd_loops as u64)),
                ("arena_allocs", JsonValue::UInt(f.arena_allocs as u64)),
                ("own_allocs", JsonValue::UInt(f.own_allocs as u64)),
                ("slice_splits", JsonValue::UInt(f.slice_splits as u64)),
                ("soa_projections", JsonValue::UInt(f.soa_projections as u64)),
                (
                    "noalias_mut_slices",
                    JsonValue::UInt(f.noalias_mut_slices as u64),
                ),
                (
                    "requires",
                    JsonValue::Array(f.requires.iter().cloned().map(JsonValue::Str).collect()),
                ),
                (
                    "ensures",
                    JsonValue::Array(f.ensures.iter().cloned().map(JsonValue::Str).collect()),
                ),
                ("memory", memory_to_json(&f.memory)),
                ("wcet", wcet_to_json(&f.wcet)),
                ("pseudocode", JsonValue::Str(f.pseudocode.clone())),
            ])
        })
        .collect();

    JsonValue::object([
        (
            "schema_version",
            JsonValue::Str(cert.schema_version.clone()),
        ),
        ("identity", identity),
        ("safety", safety),
        ("memory", memory_to_json(&cert.memory)),
        (
            "worst_case_complexity",
            JsonValue::Str(cert.worst_case_complexity.display_string()),
        ),
        ("functions", JsonValue::Array(functions)),
        ("pseudocode", JsonValue::Str(cert.pseudocode.clone())),
    ])
}

/// Renders an [`AuditCertificateV2`] into deterministic, canonical RFC 8259 JSON.
pub fn render_certificate_json(cert: &AuditCertificateV2) -> String {
    certificate_to_json_value(cert).to_json_string()
}

/// Renders an [`AuditCertificateV2`] into human-formatted (2-space indented) RFC 8259 JSON.
pub fn render_certificate_json_pretty(cert: &AuditCertificateV2) -> String {
    let val = certificate_to_json_value(cert);
    let mut out = String::with_capacity(2048);
    write_json_pretty(&val, &mut out, 0);
    out.push('\n');
    out
}

/// Renders a [`SignedAuditCertificate`] as a strict RFC 8259 JSON envelope verifiable by
/// [`verify_signed_certificate_json`].
pub fn render_signed_certificate_json(signed: &SignedAuditCertificate) -> String {
    let env = JsonValue::object([
        ("algorithm", JsonValue::Str(signed.algorithm.clone())),
        (
            "certificate",
            certificate_to_json_value(&signed.certificate),
        ),
        (
            "key_fingerprint",
            JsonValue::Str(signed.key_fingerprint.clone()),
        ),
        (
            "payload_sha256",
            JsonValue::Str(signed.payload_sha256.clone()),
        ),
        (
            "public_key_hex",
            JsonValue::Str(signed.public_key_hex.clone()),
        ),
        (
            "signature_hex",
            JsonValue::Str(signed.signature_hex.clone()),
        ),
    ]);
    env.to_json_string()
}

fn write_json_pretty(val: &JsonValue, out: &mut String, indent: usize) {
    match val {
        JsonValue::Null
        | JsonValue::Bool(_)
        | JsonValue::Int(_)
        | JsonValue::UInt(_)
        | JsonValue::Float(_)
        | JsonValue::Str(_) => {
            out.push_str(&val.to_json_string());
        }
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(",\n");
                }
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                write_json_pretty(item, out, indent + 2);
            }
            out.push('\n');
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push_str(",\n");
                }
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                out.push_str(&JsonValue::Str(k.clone()).to_json_string());
                out.push_str(": ");
                write_json_pretty(v, out, indent + 2);
            }
            out.push('\n');
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
    }
}

// =============================================================================
// 7. Standalone Self-Contained XSS-Safe HTML Audit Certificate Renderer
// =============================================================================

/// Strictly escapes HTML special characters (`&`, `<`, `>`, `"`, `'`) to prevent XSS.
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Renders an unsigned [`AuditCertificateV2`] as a standalone self-contained HTML report
/// (zero external JS/CSS/CDN links, strictly HTML-escaped).
pub fn render_certificate_html(cert: &AuditCertificateV2) -> String {
    render_html_impl(cert, None)
}

/// Renders a [`SignedAuditCertificate`] as a standalone self-contained HTML report featuring
/// the Ed25519 signature attestation badge, public key fingerprint, and payload digest.
pub fn render_signed_certificate_html(signed: &SignedAuditCertificate) -> String {
    render_html_impl(&signed.certificate, Some(signed))
}

fn render_html_impl(cert: &AuditCertificateV2, signed: Option<&SignedAuditCertificate>) -> String {
    let mut html = String::with_capacity(8192);
    html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n");
    html.push_str("<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    html.push_str("<title>Noesis Lens v2 — Formal Audit Certificate</title>\n");
    html.push_str("<style>\n");
    html.push_str(LENS_V2_EMBEDDED_CSS);
    html.push_str("\n</style>\n</head>\n<body>\n<div class=\"container\">\n");

    // Header + Safety Badges
    html.push_str("<header class=\"hero\">\n");
    html.push_str("<div class=\"hero-title\">");
    html.push_str("<h1>NOESIS LENS v2 — FORMAL SAFETY &amp; AUDIT CERTIFICATE</h1>\n");
    let _ = writeln!(
        html,
        "<p class=\"subtitle\">Schema: <code>{}</code> &middot; Dialect: <code>{}</code> &middot; Functions: <strong>{}</strong> &middot; Worst-Case Complexity: <strong>{}</strong></p>",
        escape_html(&cert.schema_version),
        escape_html(&cert.identity.dialect),
        cert.functions.len(),
        escape_html(&cert.worst_case_complexity.display_string())
    );
    html.push_str("</div>\n<div class=\"badges\">\n");
    if cert.safety.zero_unsafe && cert.safety.trusted_sites == 0 {
        html.push_str("<span class=\"badge badge-ok\">0 UNSAFE</span>\n");
    } else {
        let _ = writeln!(
            html,
            "<span class=\"badge badge-warn\">{} TRUSTED SITES</span>",
            cert.safety.trusted_sites
        );
    }
    let _ = writeln!(
        html,
        "<span class=\"badge badge-ok\">0 BOUNDS CHECKS ({} PROVEN)</span>",
        cert.safety.eliminated_bounds_checks
    );
    let _ = writeln!(
        html,
        "<span class=\"badge badge-info\">{} NOALIAS MUT SLICES</span>",
        cert.safety.noalias_mut_slices
    );
    if let Some(sig) = signed {
        let _ = writeln!(
            html,
            "<span class=\"badge badge-sig\">ED25519 SIGNED &middot; {}</span>",
            escape_html(&sig.key_fingerprint)
        );
    } else {
        html.push_str("<span class=\"badge badge-muted\">UNSIGNED CERTIFICATE</span>\n");
    }
    html.push_str("</div>\n</header>\n");

    // Cryptographic Identity & Attestation
    html.push_str(
        "<section class=\"card\">\n<h2>1. Cryptographic Identity &amp; Attestation</h2>\n",
    );
    html.push_str("<table class=\"kv-table\">\n");
    let _ = writeln!(
        html,
        "<tr><th>BLAKE3-256 Semantic Hash</th><td><code>{}</code></td></tr>",
        escape_html(&cert.identity.blake3_semantic_hash)
    );
    let _ = writeln!(
        html,
        "<tr><th>Source / Artifact SHA-256</th><td><code>{}</code></td></tr>",
        escape_html(&cert.identity.source_sha256)
    );
    let _ = writeln!(
        html,
        "<tr><th>.noeb v2 Canonical Footprint</th><td>{} bytes</td></tr>",
        cert.identity.noeb_v2_bytes
    );
    if let Some(sig) = signed {
        let _ = writeln!(
            html,
            "<tr><th>Signature Suite</th><td><code>{}</code></td></tr>",
            escape_html(&sig.algorithm)
        );
        let _ = writeln!(
            html,
            "<tr><th>Ed25519 Key Fingerprint</th><td><code>{}</code></td></tr>",
            escape_html(&sig.key_fingerprint)
        );
        let _ = writeln!(
            html,
            "<tr><th>Ed25519 Public Key</th><td><code>{}</code></td></tr>",
            escape_html(&sig.public_key_hex)
        );
        let _ = writeln!(
            html,
            "<tr><th>Canonical Payload SHA-256</th><td><code>{}</code></td></tr>",
            escape_html(&sig.payload_sha256)
        );
        let _ = writeln!(
            html,
            "<tr><th>Ed25519 Signature</th><td><code class=\"wrap\">{}</code></td></tr>",
            escape_html(&sig.signature_hex)
        );
    }
    html.push_str("</table>\n</section>\n");

    // Safety & Memory Summary Grid
    html.push_str(
        "<section class=\"card\">\n<h2>2. Formal Safety Guarantees &amp; Resource Bounds</h2>\n",
    );
    html.push_str("<div class=\"metrics-grid\">\n");
    write_metric_card(
        &mut html,
        "Eliminated Bounds Checks",
        &cert.safety.eliminated_bounds_checks.to_string(),
        &format!(
            "{} loads · {} stores · {} @Q8",
            cert.safety.proven_loads, cert.safety.proven_stores, cert.safety.proven_q8_loads
        ),
    );
    write_metric_card(
        &mut html,
        "Peak Stack Bound",
        &format!("{} B", cert.memory.peak_stack_bytes),
        "16-byte aligned call-DAG upper bound",
    );
    write_metric_card(
        &mut html,
        "Arena Allocation Bound",
        &cert.memory.arena_symbolic_bound,
        &format!("static constant sum: {} B", cert.memory.static_arena_bytes),
    );
    write_metric_card(
        &mut html,
        "Linear own<T> Heap Bound",
        &cert.memory.own_symbolic_bound,
        &format!(
            "{} allocs · {} frees · {} moves",
            cert.safety.linear_own_allocs,
            cert.safety.linear_own_frees,
            cert.safety.linear_own_moves
        ),
    );
    html.push_str("</div>\n</section>\n");

    // Schemas & Inline @Q8 Reflex Cells (when present)
    if !cert.identity.schemas.is_empty() || !cert.identity.cells.is_empty() {
        html.push_str(
            "<section class=\"card\">\n<h2>3. Columnar SoA Schemas &amp; @Q8 Reflex Cells</h2>\n",
        );
        if !cert.identity.schemas.is_empty() {
            html.push_str("<table><thead><tr><th>Schema</th><th>Alignment</th><th>Row Stride</th><th>Fields</th></tr></thead><tbody>\n");
            for s in &cert.identity.schemas {
                let align_str = s
                    .align
                    .map_or_else(|| "natural".to_string(), |a| format!("align({a})"));
                let field_list: Vec<String> = s
                    .fields
                    .iter()
                    .map(|f| format!("{}:{}", f.name, f.ty))
                    .collect();
                let _ = writeln!(
                    html,
                    "<tr><td><code>{}</code></td><td>{}</td><td>{} B</td><td><code>{}</code></td></tr>",
                    escape_html(&s.name),
                    escape_html(&align_str),
                    s.row_stride_bytes,
                    escape_html(&field_list.join(", "))
                );
            }
            html.push_str("</tbody></table>\n");
        }
        if !cert.identity.cells.is_empty() {
            html.push_str("<table><thead><tr><th>Cell</th><th>Shape</th><th>Params</th><th>Scale</th><th>Bias</th></tr></thead><tbody>\n");
            for c in &cert.identity.cells {
                let _ = writeln!(
                    html,
                    "<tr><td><code>~{}</code></td><td>{}x{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                    c.id,
                    c.rows,
                    c.cols,
                    c.param_count,
                    escape_html(&c.scale),
                    escape_html(&c.bias)
                );
            }
            html.push_str("</tbody></table>\n");
        }
        html.push_str("</section>\n");
    }

    // Formal Contracts
    html.push_str(
        "<section class=\"card\">\n<h2>4. Formal Hoare Contracts (requires / ensures)</h2>\n",
    );
    if cert.safety.contract_summary.is_empty() {
        html.push_str("<p class=\"muted\">No explicit cross-function <code>requires</code>/<code>ensures</code> contracts declared (all safety obligations discharged via local guards &amp; Octagon bounds prover).</p>\n");
    } else {
        html.push_str("<table><thead><tr><th>Function</th><th>Preconditions (requires)</th><th>Postconditions (ensures)</th></tr></thead><tbody>\n");
        for c in &cert.safety.contract_summary {
            let req = if c.requires.is_empty() {
                "—".to_string()
            } else {
                c.requires.join("; ")
            };
            let ens = if c.ensures.is_empty() {
                "—".to_string()
            } else {
                c.ensures.join("; ")
            };
            let _ = writeln!(
                html,
                "<tr><td><code>{}</code></td><td><code>{}</code></td><td><code>{}</code></td></tr>",
                escape_html(&c.function),
                escape_html(&req),
                escape_html(&ens)
            );
        }
        html.push_str("</tbody></table>\n");
    }
    html.push_str("</section>\n");

    // Per-Function WCET & Op-Weight Table
    html.push_str("<section class=\"card\">\n<h2>5. Static WCET Cost Model &amp; Per-Function Breakdown</h2>\n");
    html.push_str("<div class=\"table-scroll\"><table><thead><tr>");
    html.push_str("<th>Function</th><th>Class</th><th>WCET Estimate</th><th>ALU</th><th>SIMD</th><th>Loads</th><th>Stores</th><th>Branches</th><th>Calls</th><th>Stack</th><th>Arena / Own</th><th>0-BC Proven</th>");
    html.push_str("</tr></thead><tbody>\n");
    for f in &cert.functions {
        let alloc_desc = match (
            f.memory.arena_symbolic_bound != "0 B",
            f.memory.own_symbolic_bound != "0 B",
        ) {
            (false, false) => "0 B".to_string(),
            (true, false) => format!("arena: {}", f.memory.arena_symbolic_bound),
            (false, true) => format!("own: {}", f.memory.own_symbolic_bound),
            (true, true) => format!(
                "arena: {}; own: {}",
                f.memory.arena_symbolic_bound, f.memory.own_symbolic_bound
            ),
        };
        let _ = writeln!(
            html,
            "<tr><td><code>{}</code></td><td><span class=\"pill\">{}</span></td><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{} B</td><td><code>{}</code></td><td>{}</td></tr>",
            escape_html(&f.name),
            escape_html(&f.wcet.complexity_class.display_string()),
            escape_html(&f.wcet.wcet_formula),
            f.wcet.op_weights.alu_ops,
            f.wcet.op_weights.simd_ops,
            f.wcet.op_weights.mem_loads,
            f.wcet.op_weights.mem_stores,
            f.wcet.op_weights.branches,
            f.wcet.op_weights.calls,
            f.memory.peak_stack_bytes,
            escape_html(&alloc_desc),
            f.eliminated_bounds_checks
        );
    }
    html.push_str("</tbody></table></div>\n</section>\n");

    // Side-by-Side Proof Summary & Human-Readable Rust-Like Decompiled Pseudocode
    html.push_str(
        "<section class=\"card\">\n<h2>6. Human-Auditable Decompiled Rust-Like Pseudocode</h2>\n",
    );
    for f in &cert.functions {
        html.push_str("<div class=\"audit-split\">\n<aside class=\"proof-sidebar\">\n");
        let _ = writeln!(html, "<h3><code>{}</code></h3>", escape_html(&f.name));
        let _ = writeln!(
            html,
            "<p class=\"mono-sm\">{}</p>",
            escape_html(&f.signature)
        );
        let _ = writeln!(
            html,
            "<ul><li><strong>Complexity:</strong> {}</li><li><strong>WCET:</strong> {}</li><li><strong>0-BC Discharged:</strong> {} ({} ld, {} st, {} q8)</li><li><strong>Peak Stack:</strong> {} B</li><li><strong>Arena Bound:</strong> {}</li><li><strong>Linear own&lt;T&gt;:</strong> {}</li></ul>",
            escape_html(&f.wcet.complexity_class.display_string()),
            escape_html(&f.wcet.wcet_formula),
            f.eliminated_bounds_checks,
            f.proven_loads,
            f.proven_stores,
            f.proven_q8_loads,
            f.memory.peak_stack_bytes,
            escape_html(&f.memory.arena_symbolic_bound),
            escape_html(&f.memory.own_symbolic_bound)
        );
        html.push_str("</aside>\n<pre class=\"code-pane\"><code>");
        html.push_str(&escape_html(&f.pseudocode));
        html.push_str("</code></pre>\n</div>\n");
    }
    html.push_str("</section>\n");

    html.push_str("<footer>Generated offline by <strong>Noesis Lens v2</strong> &middot; Zero external dependencies &middot; Deterministic formal proof projection</footer>\n");
    html.push_str("</div>\n</body>\n</html>\n");
    html
}

fn write_metric_card(html: &mut String, label: &str, value: &str, sub: &str) {
    let _ = writeln!(
        html,
        "<div class=\"metric\"><div class=\"metric-label\">{}</div><div class=\"metric-val\">{}</div><div class=\"metric-sub\">{}</div></div>",
        escape_html(label),
        escape_html(value),
        escape_html(sub)
    );
}

const LENS_V2_EMBEDDED_CSS: &str = r#"
:root {
  --bg: #0b1020;
  --panel: #121a2f;
  --panel-alt: #17223d;
  --border: #253457;
  --text: #e6edf7;
  --muted: #93a4c3;
  --ok: #10b981;
  --info: #38bdf8;
  --sig: #a78bfa;
  --warn: #f59e0b;
  --code-bg: #080d1a;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.5;
}
.container { max-width: 1240px; margin: 0 auto; padding: 28px 20px 48px; }
.hero {
  background: linear-gradient(135deg, #131f3b 0%, #0e1629 100%);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 22px 24px;
  margin-bottom: 20px;
}
.hero h1 { margin: 0 0 6px; font-size: 1.35rem; letter-spacing: 0.03em; }
.subtitle { margin: 0 0 14px; color: var(--muted); font-size: 0.92rem; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; }
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.04em;
}
.badge-ok { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
.badge-info { background: rgba(56, 189, 248, 0.15); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.45); }
.badge-sig { background: rgba(167, 139, 250, 0.16); color: #c4b5fd; border: 1px solid rgba(167, 139, 250, 0.5); }
.badge-warn { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.5); }
.badge-muted { background: rgba(147, 164, 195, 0.12); color: var(--muted); border: 1px solid var(--border); }
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px 22px;
  margin-bottom: 18px;
}
.card h2 { margin: 0 0 14px; font-size: 1.05rem; color: #dbeafe; }
.metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
.metric {
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px;
}
.metric-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
.metric-val { font-size: 1.2rem; font-weight: 700; margin: 4px 0; color: #f8fafc; word-break: break-word; }
.metric-sub { font-size: 0.8rem; color: var(--muted); }
.table-scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); }
.kv-table th { width: 240px; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
code.wrap { word-break: break-all; }
.pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 6px;
  background: rgba(56, 189, 248, 0.14);
  color: #7dd3fc;
  font-weight: 600;
  font-size: 0.78rem;
  white-space: nowrap;
}
.audit-split {
  display: grid;
  grid-template-columns: 300px minmax(0, 1fr);
  gap: 14px;
  margin-bottom: 16px;
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
  background: var(--panel-alt);
}
@media (max-width: 860px) { .audit-split { grid-template-columns: 1fr; } }
.proof-sidebar { padding: 14px 16px; border-right: 1px solid var(--border); font-size: 0.83rem; }
.proof-sidebar h3 { margin: 0 0 6px; font-size: 0.96rem; color: #93c5fd; }
.proof-sidebar ul { margin: 10px 0 0; padding-left: 16px; color: var(--muted); }
.proof-sidebar li { margin-bottom: 4px; }
.mono-sm { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.76rem; color: #cbd5e1; word-break: break-word; }
.code-pane {
  margin: 0;
  padding: 14px 16px;
  background: var(--code-bg);
  color: #e2e8f0;
  font-size: 0.81rem;
  line-height: 1.48;
  overflow-x: auto;
}
.muted { color: var(--muted); font-size: 0.88rem; }
footer { text-align: center; color: var(--muted); font-size: 0.8rem; margin-top: 22px; }
"#;

// =============================================================================
// 8. Human-Readable Rust-Like Pseudocode Decompiler (`!N2` AST & `NIR`)
// =============================================================================

/// Parses a `!N2` `.noe` source string and decompiles it into readable Rust-like pseudocode.
pub fn decompile_source_to_pseudocode(source: &str) -> Result<String, LensError> {
    let module = parse_sys_noe(source).map_err(|e| LensError::Parse(e.to_string()))?;
    Ok(decompile_to_pseudocode(&module))
}

/// Decompiles an entire `!N2` [`SysModule`] (SoA schemas, inline `@Q8` cells, and functions)
/// into clean, human-auditable Rust-like pseudocode.
pub fn decompile_to_pseudocode(module: &SysModule) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str(
        "// ============================================================================\n",
    );
    out.push_str("// Noesis Lens v2 — Decompiled Rust-Like Audit Projection (0 `unsafe`, 0-BC)\n");
    out.push_str(
        "// ============================================================================\n",
    );

    for schema in &module.schemas {
        out.push('\n');
        if let Some(a) = schema.align {
            let _ = writeln!(out, "#[repr(SoA, align({a}))]");
        } else {
            out.push_str("#[repr(SoA)]\n");
        }
        let _ = writeln!(out, "pub struct {} {{", schema.name);
        for f in &schema.fields {
            let _ = writeln!(out, "    pub {}: [{}],", f.name, f.ty.name());
        }
        out.push_str("}\n");
    }

    for cell in &module.cells {
        out.push('\n');
        let _ = writeln!(
            out,
            "// @Q8 Inline Reflex Table ~{}: shape {}x{} ({} quantized params, dequant = (q + {:.6}) * {:.6})",
            cell.id,
            cell.rows,
            cell.cols,
            cell.expected_len(),
            cell.bias,
            cell.scale
        );
    }

    for func in &module.functions {
        out.push('\n');
        out.push_str(&decompile_function_to_pseudocode(func, &module.schemas));
    }

    out
}

/// Decompiles a single `!N2` [`Function`] into clean Rust-like pseudocode with semantic
/// variable names, infix expressions, contract attributes, and inline proof annotations.
pub fn decompile_function_to_pseudocode(func: &Function, _module_schemas: &[SchemaDef]) -> String {
    let mut ctx = DecompileCtx::new(func);
    let mut out = String::with_capacity(512);

    // Emit Hoare contract attributes using reconstructed parameter names.
    for req in func.requires_clauses() {
        let _ = writeln!(out, "#[requires({})]", ctx.format_contract(req));
    }
    for ens in func.ensures_clauses() {
        let _ = writeln!(out, "#[ensures({})]", ctx.format_contract(ens));
    }

    // Function signature
    let params_str: Vec<String> = func
        .params
        .iter()
        .map(|p| {
            let name = ctx.name_of(p.reg);
            format!("{name}: {}", format_rust_type(&p.ty))
        })
        .collect();
    if func.ret_type == SysType::Void {
        let _ = writeln!(out, "pub fn {}({}) {{", func.name, params_str.join(", "));
    } else {
        let _ = writeln!(
            out,
            "pub fn {}({}) -> {} {{",
            func.name,
            params_str.join(", "),
            format_rust_type(&func.ret_type)
        );
    }

    ctx.emit_block(func.executable_body(), 1, 0, &mut out);
    out.push_str("}\n");
    out
}

fn format_sys_fn_signature(func: &Function) -> String {
    let ctx = DecompileCtx::new(func);
    let params: Vec<String> = func
        .params
        .iter()
        .map(|p| format!("{}: {}", ctx.name_of(p.reg), format_rust_type(&p.ty)))
        .collect();
    if func.ret_type == SysType::Void {
        format!("fn {}({})", func.name, params.join(", "))
    } else {
        format!(
            "fn {}({}) -> {}",
            func.name,
            params.join(", "),
            format_rust_type(&func.ret_type)
        )
    }
}

fn format_nir_fn_signature(func: &NirFunction) -> String {
    let params: Vec<String> = func
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            format!(
                "{}: {}",
                default_nir_param_name(&p.ty, i),
                format_nir_rust_type(&p.ty)
            )
        })
        .collect();
    if func.ret_type == NirType::Void {
        format!("fn {}({})", func.name, params.join(", "))
    } else {
        format!(
            "fn {}({}) -> {}",
            func.name,
            params.join(", "),
            format_nir_rust_type(&func.ret_type)
        )
    }
}

fn format_rust_type(ty: &SysType) -> String {
    match ty {
        SysType::Scalar(s) => s.name().to_string(),
        SysType::Vec(elem, lanes) => format!("Simd<{}, {lanes}>", elem.name()),
        SysType::RoSlice(s) => format!("&[{}]", s.name()),
        SysType::MutSlice(s) => format!("&mut [{}]", s.name()),
        SysType::Own(s) => format!("Own<[{}]>", s.name()),
        SysType::SoaRo(name) => format!("&SoA<{name}>"),
        SysType::SoaMut(name) => format!("&mut SoA<{name}>"),
        SysType::Res(ok, err) => format!("Result<{}, {}>", ok.name(), err.name()),
        SysType::Arena => "&mut Arena".to_string(),
        SysType::Void => "()".to_string(),
    }
}

fn format_nir_rust_type(ty: &NirType) -> String {
    match ty {
        NirType::Scalar(s) => s.name().to_string(),
        NirType::Vec(elem, lanes) => format!("Simd<{}, {lanes}>", elem.name()),
        NirType::RoSlice(s) => format!("&[{}]", s.name()),
        NirType::MutSlice(s) => format!("&mut [{}]", s.name()),
        NirType::Own(s) => format!("Own<[{}]>", s.name()),
        NirType::SoaRo(name) => format!("&SoA<{name}>"),
        NirType::SoaMut(name) => format!("&mut SoA<{name}>"),
        NirType::Res(ok, err) => format!("Result<{}, {}>", ok.name(), err.name()),
        NirType::Arena => "&mut Arena".to_string(),
        NirType::Void => "()".to_string(),
        NirType::ReflexVec => "Vec<f64>".to_string(),
        NirType::ReflexSeq => "Vec<Vec<f64>>".to_string(),
        NirType::ReflexBuf => "SeqBuf<f64>".to_string(),
        NirType::ReflexDyn => "ReflexVal".to_string(),
    }
}

fn to_snake_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 4);
    for (idx, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if idx > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    if out.is_empty() {
        "tbl".to_string()
    } else {
        out
    }
}

#[derive(Clone)]
struct InlinedExpr {
    text: String,
    prec: u8,
    depth: usize,
    deps_on_vars: HashSet<u32>,
}

struct DecompileCtx {
    ret_type: SysType,
    names: HashMap<u32, String>,
    used_names: HashSet<String>,
    reg_types: HashMap<u32, SysType>,
    mutable_vars: HashSet<u32>,
    pow2_regs: HashSet<u32>,
    use_counts: HashMap<u32, usize>,
    inlined: HashMap<u32, InlinedExpr>,
    counters: HashMap<&'static str, usize>,
}

impl DecompileCtx {
    fn new(func: &Function) -> Self {
        let mut reg_types = HashMap::new();
        let mut mutable_vars = HashSet::new();
        let mut use_counts = HashMap::new();
        let mut mul_checked_pair: Option<(u32, u32)> = None;

        for p in &func.params {
            reg_types.insert(p.reg, p.ty.clone());
        }
        prescan_stmts(
            func.executable_body(),
            &mut reg_types,
            &mut mutable_vars,
            &mut use_counts,
            &mut mul_checked_pair,
        );

        let mut ctx = Self {
            ret_type: func.ret_type.clone(),
            names: HashMap::new(),
            used_names: HashSet::new(),
            reg_types,
            mutable_vars,
            pow2_regs: HashSet::new(),
            use_counts,
            inlined: HashMap::new(),
            counters: HashMap::new(),
        };

        let arena_count = func
            .params
            .iter()
            .filter(|p| p.ty == SysType::Arena)
            .count();

        for p in &func.params {
            let base = if let Some((r_reg, c_reg)) = mul_checked_pair {
                if p.reg == r_reg && p.ty == SysType::Scalar(ScalarType::Usize) {
                    "rows".to_string()
                } else if p.reg == c_reg && p.ty == SysType::Scalar(ScalarType::Usize) {
                    "cols".to_string()
                } else {
                    default_sys_param_name(&p.ty, p.reg, arena_count)
                }
            } else {
                default_sys_param_name(&p.ty, p.reg, arena_count)
            };
            ctx.assign_name(p.reg, base);
        }

        ctx
    }

    fn assign_name(&mut self, reg: u32, preferred: String) -> String {
        if let Some(existing) = self.names.get(&reg) {
            return existing.clone();
        }
        let chosen = if self.used_names.insert(preferred.clone()) {
            preferred
        } else {
            let mut suffix = 2usize;
            loop {
                let cand = format!("{preferred}_{suffix}");
                if self.used_names.insert(cand.clone()) {
                    break cand;
                }
                suffix += 1;
            }
        };
        self.names.insert(reg, chosen.clone());
        chosen
    }

    fn next_numbered(&mut self, prefix: &'static str) -> String {
        let entry = self.counters.entry(prefix).or_insert(0);
        let idx = *entry;
        *entry += 1;
        format!("{prefix}_{idx}")
    }

    fn assign_numbered(&mut self, reg: u32, prefix: &'static str) -> String {
        let pref = self.next_numbered(prefix);
        self.assign_name(reg, pref)
    }

    fn name_of(&self, reg: u32) -> String {
        self.names
            .get(&reg)
            .cloned()
            .unwrap_or_else(|| format!("v_{reg}"))
    }

    fn is_bool_reg(&self, op: &Operand) -> bool {
        match op {
            Operand::BoolLit(_) => true,
            Operand::Reg(r) => self.reg_types.get(r) == Some(&SysType::Scalar(ScalarType::Bool)),
            _ => false,
        }
    }

    fn format_contract(&self, clause: &ContractClause) -> String {
        match clause {
            ContractClause::Cmp { op, lhs, rhs } => {
                format!(
                    "{} {} {}",
                    self.format_contract_expr(lhs),
                    op.symbol(),
                    self.format_contract_expr(rhs)
                )
            }
            ContractClause::Pow2(e) => {
                format!("{}.is_power_of_two()", self.format_contract_expr(e))
            }
        }
    }

    fn format_contract_expr(&self, expr: &ContractExpr) -> String {
        match expr {
            ContractExpr::Param(r) => self.name_of(*r),
            ContractExpr::IntLit(v) => v.to_string(),
            ContractExpr::Len(r) => format!("{}.len()", self.name_of(*r)),
            ContractExpr::RetVal => "ret".to_string(),
            ContractExpr::RetLen => "ret.len()".to_string(),
        }
    }

    fn invalidate_var_deps(&mut self, var_reg: u32) {
        self.inlined
            .retain(|_, expr| !expr.deps_on_vars.contains(&var_reg));
    }

    fn invalidate_all_var_deps(&mut self) {
        self.inlined.retain(|_, expr| expr.deps_on_vars.is_empty());
    }

    fn format_operand(
        &self,
        op: &Operand,
        min_prec: u8,
        prefer_hex: bool,
    ) -> (String, usize, HashSet<u32>) {
        match op {
            Operand::Reg(r) => {
                if let Some(inl) = self.inlined.get(r) {
                    let s = if inl.prec < min_prec {
                        format!("({})", inl.text)
                    } else {
                        inl.text.clone()
                    };
                    (s, inl.depth, inl.deps_on_vars.clone())
                } else {
                    let mut deps = HashSet::new();
                    if self.mutable_vars.contains(r) {
                        deps.insert(*r);
                    }
                    (self.name_of(*r), 0, deps)
                }
            }
            Operand::IntLit(v) => (format_int_lit(*v, prefer_hex), 0, HashSet::new()),
            Operand::UIntLit(v) => (format_uint_lit(*v, prefer_hex), 0, HashSet::new()),
            Operand::FloatLit(v) => (format_float_lit(*v), 0, HashSet::new()),
            Operand::BoolLit(b) => (b.to_string(), 0, HashSet::new()),
        }
    }

    fn default_ret_expr(&self) -> &'static str {
        match &self.ret_type {
            SysType::Void => "",
            SysType::Scalar(ScalarType::Bool) => " false",
            SysType::Scalar(
                ScalarType::F32 | ScalarType::F64 | ScalarType::F16 | ScalarType::BF16,
            ) => " 0.0",
            SysType::Scalar(_) => " 0",
            SysType::Res(_, _) => " Err(0)",
            SysType::Own(_) => " Own::empty()",
            _ => " Default::default()",
        }
    }

    fn emit_block(&mut self, stmts: &[Stmt], indent: usize, loop_depth: usize, out: &mut String) {
        let pad = "    ".repeat(indent);
        let mut i = 0usize;
        while i < stmts.len() {
            let stmt = &stmts[i];

            // Peephole 1: `%r:res<T,E> = call foo(...); try_ret %dst:T %r` -> `let dst: T = foo(...)?;`
            if let Stmt::Let {
                reg: call_reg,
                rhs: Rhs::Call { callee, args },
                ..
            } = stmt
            {
                if let Some(Stmt::TryRet {
                    dst_reg,
                    dst_ty,
                    res_reg,
                }) = stmts.get(i + 1)
                {
                    if res_reg == call_reg
                        && self.use_counts.get(call_reg).copied().unwrap_or(0) == 1
                    {
                        let arg_strs: Vec<String> = args
                            .iter()
                            .map(|a| self.format_operand(a, 0, false).0)
                            .collect();
                        let dst_name = self.assign_numbered(*dst_reg, "val");
                        let _ = writeln!(
                            out,
                            "{pad}let {dst_name}: {} = {}({})?;",
                            dst_ty.name(),
                            callee,
                            arg_strs.join(", ")
                        );
                        i += 2;
                        continue;
                    }
                }
            }

            // Peephole 2: `%r:res<T,E> = ok/err <v>; ret %r` -> `return Ok(v);` / `return Err(v);`
            if let Stmt::Let {
                reg: res_reg,
                rhs: Rhs::Ok(val),
                ..
            } = stmt
            {
                if let Some(Stmt::Return(Some(Operand::Reg(ret_r)))) = stmts.get(i + 1) {
                    if ret_r == res_reg && self.use_counts.get(res_reg).copied().unwrap_or(0) == 1 {
                        let (v_str, _, _) = self.format_operand(val, 0, false);
                        let _ = writeln!(out, "{pad}return Ok({v_str});");
                        i += 2;
                        continue;
                    }
                }
            }
            if let Stmt::Let {
                reg: res_reg,
                rhs: Rhs::Err(err_val),
                ..
            } = stmt
            {
                if let Some(Stmt::Return(Some(Operand::Reg(ret_r)))) = stmts.get(i + 1) {
                    if ret_r == res_reg && self.use_counts.get(res_reg).copied().unwrap_or(0) == 1 {
                        let (e_str, _, _) = self.format_operand(err_val, 0, false);
                        let _ = writeln!(out, "{pad}return Err({e_str});");
                        i += 2;
                        continue;
                    }
                }
            }

            // Peephole 3: `%r = <pure>; set %v = %r` -> `v += rhs;` or `v = expr;`
            if let Stmt::Let {
                reg: let_reg, rhs, ..
            } = stmt
            {
                if is_pure_inlineable_rhs(rhs)
                    && self.use_counts.get(let_reg).copied().unwrap_or(0) == 1
                {
                    if let Some(Stmt::Set {
                        reg: set_reg,
                        value: Operand::Reg(val_r),
                    }) = stmts.get(i + 1)
                    {
                        if val_r == let_reg {
                            let target_name = self.name_of(*set_reg);
                            let emitted_compound = match rhs {
                                Rhs::BinOp(BinAluOp::Add, Operand::Reg(lhs), other)
                                    if lhs == set_reg =>
                                {
                                    let (s, _, _) = self.format_operand(other, 0, false);
                                    let _ = writeln!(out, "{pad}{target_name} += {s};");
                                    true
                                }
                                Rhs::BinOp(BinAluOp::Sub, Operand::Reg(lhs), other)
                                    if lhs == set_reg =>
                                {
                                    let (s, _, _) = self.format_operand(other, 0, false);
                                    let _ = writeln!(out, "{pad}{target_name} -= {s};");
                                    true
                                }
                                Rhs::BinOp(BinAluOp::Or, Operand::Reg(lhs), other)
                                    if lhs == set_reg && !self.is_bool_reg(other) =>
                                {
                                    let (s, _, _) = self.format_operand(other, 0, true);
                                    let _ = writeln!(out, "{pad}{target_name} |= {s};");
                                    true
                                }
                                Rhs::BinOp(BinAluOp::And, Operand::Reg(lhs), other)
                                    if lhs == set_reg && !self.is_bool_reg(other) =>
                                {
                                    let (s, _, _) = self.format_operand(other, 0, true);
                                    let _ = writeln!(out, "{pad}{target_name} &= {s};");
                                    true
                                }
                                Rhs::BinOp(BinAluOp::Xor, Operand::Reg(lhs), other)
                                    if lhs == set_reg =>
                                {
                                    let (s, _, _) = self.format_operand(other, 0, true);
                                    let _ = writeln!(out, "{pad}{target_name} ^= {s};");
                                    true
                                }
                                _ => false,
                            };
                            if !emitted_compound {
                                let (expr_str, _, _, _) = self.format_pure_rhs(rhs);
                                let _ = writeln!(out, "{pad}{target_name} = {expr_str};");
                            }
                            self.invalidate_var_deps(*set_reg);
                            i += 2;
                            continue;
                        }
                    }

                    // Peephole 4: `%r = <pure cmp/bool>; if_cond %r ...` -> `if <expr> { ... }`
                    if let Some(Stmt::If {
                        cond: Operand::Reg(cond_r),
                        then_body,
                        else_body,
                    }) = stmts.get(i + 1)
                    {
                        if cond_r == let_reg {
                            let (expr_str, _, _, _) = self.format_pure_rhs(rhs);
                            let _ = writeln!(out, "{pad}if {expr_str} {{");
                            let saved = self.inlined.clone();
                            self.emit_block(then_body, indent + 1, loop_depth, out);
                            if !else_body.is_empty() {
                                let _ = writeln!(out, "{pad}}} else {{");
                                self.inlined = saved;
                                self.emit_block(else_body, indent + 1, loop_depth, out);
                            }
                            self.invalidate_all_var_deps();
                            let _ = writeln!(out, "{pad}}}");
                            i += 2;
                            continue;
                        }
                    }
                }
            }

            match stmt {
                Stmt::Requires(_) | Stmt::Ensures(_) => {}
                Stmt::GuardLe { lhs, rhs } => {
                    let (l, _, _) = self.format_operand(lhs, 31, false);
                    let (r, _, _) = self.format_operand(rhs, 31, false);
                    let _ = writeln!(
                        out,
                        "{pad}if !({l} <= {r}) {{ return{}; }} // [PROOF GUARD: {l} <= {r}]",
                        self.default_ret_expr()
                    );
                }
                Stmt::GuardPow2 { op } => {
                    if let Operand::Reg(r) = op {
                        self.pow2_regs.insert(*r);
                    }
                    let (x, _, _) = self.format_operand(op, 100, false);
                    let _ = writeln!(
                        out,
                        "{pad}if !{x}.is_power_of_two() {{ return{}; }} // [PROOF GUARD: pow2({x})]",
                        self.default_ret_expr()
                    );
                }
                Stmt::ArenaAlloc {
                    dst_reg,
                    elem_ty,
                    arena_reg,
                    count,
                    align,
                } => {
                    let dst = self.assign_numbered(*dst_reg, "arena_buf");
                    let arena = self.name_of(*arena_reg);
                    let (cnt, _, _) = self.format_operand(count, 0, false);
                    let align_note = align.map(|a| format!(", align({a})")).unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: &mut [{}] = {arena}.alloc_slice::<{}>({cnt})?; // [LINEAR NOALIAS{align_note}]",
                        elem_ty.name(),
                        elem_ty.name()
                    );
                }
                Stmt::OwnAlloc {
                    dst_reg,
                    elem_ty,
                    count,
                    align,
                } => {
                    let dst = self.assign_numbered(*dst_reg, "owned_buf");
                    let (cnt, _, _) = self.format_operand(count, 0, false);
                    let align_note = align.map(|a| format!(", align({a})")).unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: Own<[{}]> = Own::alloc_zeroed::<{}>({cnt}); // [LINEAR OWN{align_note}]",
                        elem_ty.name(),
                        elem_ty.name()
                    );
                }
                Stmt::OwnRo {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    let dst = self.assign_numbered(*dst_reg, "borrow_ro");
                    let owner = self.name_of(*owner_reg);
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: &[{}] = {owner}.as_slice(); // [LINEAR BORROW RO]",
                        elem_ty.name()
                    );
                }
                Stmt::OwnMut {
                    dst_reg,
                    elem_ty,
                    owner_reg,
                } => {
                    let dst = self.assign_numbered(*dst_reg, "borrow_mut");
                    let owner = self.name_of(*owner_reg);
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: &mut [{}] = {owner}.as_mut_slice(); // [LINEAR BORROW MUT, NOALIAS]",
                        elem_ty.name()
                    );
                }
                Stmt::OwnMove {
                    dst_reg,
                    elem_ty,
                    src_reg,
                } => {
                    let dst = self.assign_numbered(*dst_reg, "moved_buf");
                    let src = self.name_of(*src_reg);
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: Own<[{}]> = {src}; // [LINEAR MOVE]",
                        elem_ty.name()
                    );
                }
                Stmt::OwnFree { owner_reg } => {
                    let owner = self.name_of(*owner_reg);
                    let _ = writeln!(out, "{pad}drop({owner}); // [LINEAR FREE: exact-once]");
                }
                Stmt::SplitMut {
                    src_reg,
                    mid,
                    left_reg,
                    right_reg,
                } => {
                    let src = self.name_of(*src_reg);
                    let (m, _, _) = self.format_operand(mid, 0, false);
                    let left = self.assign_numbered(*left_reg, "left");
                    let right = self.assign_numbered(*right_reg, "right");
                    let _ = writeln!(
                        out,
                        "{pad}let ({left}, {right}) = {src}.split_at_mut({m}); // [DISJOINT LINEAR SPLIT]"
                    );
                }
                Stmt::ColRo {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field,
                } => {
                    let dst = self.assign_name(*dst_reg, format!("col_{field}"));
                    let tbl = self.name_of(*table_reg);
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: &[{}] = &{tbl}.{field}; // [SoA ZERO-COPY COL RO]",
                        elem_ty.name()
                    );
                }
                Stmt::ColMut {
                    dst_reg,
                    elem_ty,
                    table_reg,
                    field,
                } => {
                    let dst = self.assign_name(*dst_reg, format!("col_{field}"));
                    let tbl = self.name_of(*table_reg);
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: &mut [{}] = &mut {tbl}.{field}; // [SoA ZERO-COPY COL MUT, NOALIAS]",
                        elem_ty.name()
                    );
                }
                Stmt::TryRet {
                    dst_reg,
                    dst_ty,
                    res_reg,
                } => {
                    let dst = self.assign_numbered(*dst_reg, "val");
                    let res = self.name_of(*res_reg);
                    let _ = writeln!(out, "{pad}let {dst}: {} = {res}?;", dst_ty.name());
                }
                Stmt::CallVoid { callee, args } => {
                    let arg_strs: Vec<String> = args
                        .iter()
                        .map(|a| self.format_operand(a, 0, false).0)
                        .collect();
                    let _ = writeln!(out, "{pad}{callee}({});", arg_strs.join(", "));
                }
                Stmt::Var { reg, ty, init } => {
                    let preferred = match ty {
                        SysType::Scalar(ScalarType::Bool) => self.next_numbered("flag"),
                        SysType::Scalar(ScalarType::Usize) => {
                            if matches!(init, Operand::IntLit(0)) {
                                self.next_numbered("cursor")
                            } else {
                                self.next_numbered("span")
                            }
                        }
                        _ => self.next_numbered("acc"),
                    };
                    let name = self.assign_name(*reg, preferred);
                    let (init_str, _, _) = self.format_operand(init, 0, false);
                    let _ = writeln!(
                        out,
                        "{pad}let mut {name}: {} = {init_str};",
                        format_rust_type(ty)
                    );
                }
                Stmt::Set { reg, value } => {
                    let name = self.name_of(*reg);
                    let (val_str, _, _) = self.format_operand(value, 0, false);
                    let _ = writeln!(out, "{pad}{name} = {val_str};");
                    self.invalidate_var_deps(*reg);
                }
                Stmt::Store {
                    slice_reg,
                    index,
                    value,
                } => {
                    let slice = self.name_of(*slice_reg);
                    let (idx, _, _) = self.format_operand(index, 0, false);
                    let (val, _, _) = self.format_operand(value, 0, false);
                    let _ = writeln!(
                        out,
                        "{pad}{slice}[{idx}] = {val}; // [PROVEN SAFE: 0 bounds check]"
                    );
                }
                Stmt::VStore {
                    slice_reg,
                    index,
                    value,
                } => {
                    let slice = self.name_of(*slice_reg);
                    let (idx, _, _) = self.format_operand(index, 0, false);
                    let (val, _, _) = self.format_operand(value, 0, false);
                    let _ = writeln!(
                        out,
                        "{pad}{val}.store(&mut {slice}[{idx}..]); // [PROVEN SAFE: 0 bounds check, SIMD]"
                    );
                }
                Stmt::Prefetch { slice_reg, index } => {
                    let slice = self.name_of(*slice_reg);
                    let (idx, _, _) = self.format_operand(index, 0, false);
                    let _ = writeln!(
                        out,
                        "{pad}prefetch_read(&{slice}[{idx}]); // [NON-FAULTING HINT]"
                    );
                }
                Stmt::ForRange {
                    idx_reg,
                    start,
                    end,
                    parallel,
                    body,
                } => {
                    let (s, _, _) = self.format_operand(start, 0, false);
                    let (e, _, _) = self.format_operand(end, 0, false);
                    let idx_name = self.assign_name(*idx_reg, loop_var_name(loop_depth));
                    if *parallel {
                        let _ = writeln!(out, "{pad}// [SIMD PARALLEL LOOP]");
                    }
                    let _ = writeln!(out, "{pad}for {idx_name} in {s}..{e} {{");
                    self.invalidate_all_var_deps();
                    self.emit_block(body, indent + 1, loop_depth + 1, out);
                    self.invalidate_all_var_deps();
                    let _ = writeln!(out, "{pad}}}");
                }
                Stmt::WhileLt { lhs, rhs, body } => {
                    let (l, _, _) = self.format_operand(lhs, 31, false);
                    let (r, _, _) = self.format_operand(rhs, 31, false);
                    let _ = writeln!(out, "{pad}while {l} < {r} {{");
                    self.invalidate_all_var_deps();
                    self.emit_block(body, indent + 1, loop_depth + 1, out);
                    self.invalidate_all_var_deps();
                    let _ = writeln!(out, "{pad}}}");
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let (c, _, _) = self.format_operand(cond, 0, false);
                    let _ = writeln!(out, "{pad}if {c} {{");
                    let saved = self.inlined.clone();
                    self.emit_block(then_body, indent + 1, loop_depth, out);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.inlined = saved;
                        self.emit_block(else_body, indent + 1, loop_depth, out);
                    }
                    self.invalidate_all_var_deps();
                    let _ = writeln!(out, "{pad}}}");
                }
                Stmt::Break => {
                    let _ = writeln!(out, "{pad}break;");
                }
                Stmt::Continue => {
                    let _ = writeln!(out, "{pad}continue;");
                }
                Stmt::Return(val) => match val {
                    Some(op) => {
                        let (v, _, _) = self.format_operand(op, 0, false);
                        let _ = writeln!(out, "{pad}return {v};");
                    }
                    None => {
                        let _ = writeln!(out, "{pad}return;");
                    }
                },
                Stmt::Let { reg, ty, rhs } => {
                    self.emit_let(*reg, ty, rhs, indent, loop_depth, out);
                }
            }
            i += 1;
        }
    }

    fn emit_let(
        &mut self,
        reg: u32,
        ty: &SysType,
        rhs: &Rhs,
        indent: usize,
        loop_depth: usize,
        out: &mut String,
    ) {
        let pad = "    ".repeat(indent);
        match rhs {
            Rhs::Reduce {
                kind,
                acc_type,
                init,
                count,
                idx_reg,
                body,
                yield_op,
            } => {
                let acc_pref = match kind {
                    ReduceKind::Add => "acc_sum",
                    ReduceKind::Max => "acc_max",
                    ReduceKind::Min => "acc_min",
                    ReduceKind::Xor => "acc_xor",
                };
                let acc_name = self.assign_name(reg, acc_pref.to_string());
                let (init_s, _, _) = self.format_operand(init, 0, false);
                let (cnt_s, _, _) = self.format_operand(count, 0, false);
                let idx_name = self.assign_name(*idx_reg, loop_var_name(loop_depth));
                let kind_label = match kind {
                    ReduceKind::Add => "reduce_add",
                    ReduceKind::Max => "reduce_max",
                    ReduceKind::Min => "reduce_min",
                    ReduceKind::Xor => "reduce_xor",
                };
                let _ = writeln!(
                    out,
                    "{pad}let mut {acc_name}: {} = {init_s};",
                    acc_type.name()
                );
                let _ = writeln!(out, "{pad}// [SIMD ASSOCIATIVE REDUCTION: {kind_label}]");
                let _ = writeln!(out, "{pad}for {idx_name} in 0..{cnt_s} {{");
                self.invalidate_all_var_deps();
                self.emit_block(body, indent + 1, loop_depth + 1, out);
                let (y_str, _, _) = self.format_operand(yield_op, 0, false);
                let inner_pad = "    ".repeat(indent + 1);
                match kind {
                    ReduceKind::Add => {
                        let _ = writeln!(out, "{inner_pad}{acc_name} += {y_str};");
                    }
                    ReduceKind::Max => {
                        let _ = writeln!(out, "{inner_pad}{acc_name} = {acc_name}.max({y_str});");
                    }
                    ReduceKind::Min => {
                        let _ = writeln!(out, "{inner_pad}{acc_name} = {acc_name}.min({y_str});");
                    }
                    ReduceKind::Xor => {
                        let _ = writeln!(out, "{inner_pad}{acc_name} ^= {y_str};");
                    }
                }
                self.invalidate_all_var_deps();
                let _ = writeln!(out, "{pad}}}");
            }
            Rhs::Load { slice_reg, index } => {
                let slice = self.name_of(*slice_reg);
                let (idx, _, _) = self.format_operand(index, 0, false);
                let pref = if *ty == SysType::Scalar(ScalarType::U8) {
                    self.next_numbered("byte")
                } else {
                    self.next_numbered("elem")
                };
                let dst = self.assign_name(reg, pref);
                let _ = writeln!(
                    out,
                    "{pad}let {dst}: {} = {slice}[{idx}]; // [PROVEN SAFE: 0 bounds check]",
                    format_rust_type(ty)
                );
            }
            Rhs::Q8Load { cell_id, row, col } => {
                let (r, _, _) = self.format_operand(row, 0, false);
                let (c, _, _) = self.format_operand(col, 0, false);
                let dst = self.assign_numbered(reg, "w_q8");
                let _ = writeln!(
                    out,
                    "{pad}let {dst}: {} = q8_cell_{cell_id}[{r}][{c}]; // [PROVEN SAFE: 0 bounds check, @Q8 dequant]",
                    format_rust_type(ty)
                );
            }
            Rhs::VLoad { slice_reg, index } => {
                let slice = self.name_of(*slice_reg);
                let (idx, _, _) = self.format_operand(index, 0, false);
                let dst = self.assign_numbered(reg, "vec");
                let ty_s = format_rust_type(ty);
                let _ = writeln!(
                    out,
                    "{pad}let {dst}: {ty_s} = {ty_s}::load(&{slice}[{idx}..]); // [PROVEN SAFE: 0 bounds check, SIMD]"
                );
            }
            Rhs::Call { callee, args } => {
                let arg_strs: Vec<String> = args
                    .iter()
                    .map(|a| self.format_operand(a, 0, false).0)
                    .collect();
                let dst = self.assign_numbered(reg, "call_res");
                let _ = writeln!(
                    out,
                    "{pad}let {dst}: {} = {callee}({});",
                    format_rust_type(ty),
                    arg_strs.join(", ")
                );
            }
            Rhs::Len(slice_reg) => {
                let slice_name = self.name_of(*slice_reg);
                let pref = if let Some(suffix) = slice_name
                    .strip_prefix("in_")
                    .or_else(|| slice_name.strip_prefix("out_"))
                {
                    format!("len_{suffix}")
                } else {
                    format!("len_{slice_name}")
                };
                let dst = self.assign_name(reg, pref);
                let _ = writeln!(out, "{pad}let {dst}: usize = {slice_name}.len();");
            }
            _ => {
                let (expr_str, prec, depth, deps) = self.format_pure_rhs(rhs);
                let uses = self.use_counts.get(&reg).copied().unwrap_or(0);
                let can_inline = uses == 1
                    && deps.is_empty()
                    && depth < MAX_INLINE_DEPTH
                    && expr_str.len() <= MAX_INLINE_CHARS
                    && !matches!(rhs, Rhs::MulChecked(_, _))
                    && !self.is_pow2_mask_def(rhs);

                if can_inline {
                    self.inlined.insert(
                        reg,
                        InlinedExpr {
                            text: expr_str,
                            prec,
                            depth: depth + 1,
                            deps_on_vars: deps,
                        },
                    );
                } else {
                    let pref = self.suggest_let_name(rhs, ty);
                    let dst = self.assign_name(reg, pref);
                    let _ = writeln!(
                        out,
                        "{pad}let {dst}: {} = {expr_str};",
                        format_rust_type(ty)
                    );
                }
            }
        }
    }

    fn is_pow2_mask_def(&self, rhs: &Rhs) -> bool {
        matches!(
            rhs,
            Rhs::BinOp(BinAluOp::Sub, Operand::Reg(cap), Operand::IntLit(1))
                if self.pow2_regs.contains(cap)
        )
    }

    fn suggest_let_name(&mut self, rhs: &Rhs, ty: &SysType) -> String {
        if self.is_pow2_mask_def(rhs) {
            return "mask".to_string();
        }
        match rhs {
            Rhs::MulChecked(_, _) => self.next_numbered("checked_len"),
            Rhs::Cmp(_, _, _) => self.next_numbered("cond"),
            Rhs::Select(_, _, _) => self.next_numbered("sel"),
            Rhs::VSplat { .. }
            | Rhs::VBinOp(_, _, _)
            | Rhs::VFma(_, _, _)
            | Rhs::VSelect(_, _, _)
            | Rhs::VShuffle { .. } => self.next_numbered("vec"),
            Rhs::VCmp(_, _, _) => self.next_numbered("vmask"),
            Rhs::VReduce(_, _) | Rhs::VExtract { .. } => self.next_numbered("vscalar"),
            Rhs::Ok(_) | Rhs::Err(_) => self.next_numbered("result"),
            Rhs::BinOp(BinAluOp::And, _, _) if matches!(ty, SysType::Scalar(ScalarType::Usize)) => {
                self.next_numbered("slot")
            }
            Rhs::BinOp(BinAluOp::And | BinAluOp::Or | BinAluOp::Xor, _, _)
                if matches!(ty, SysType::Scalar(ScalarType::U64)) =>
            {
                self.next_numbered("bits")
            }
            Rhs::BinOp(BinAluOp::Mul, _, _) if matches!(ty, SysType::Scalar(ScalarType::Usize)) => {
                self.next_numbered("offset")
            }
            _ => self.next_numbered("val"),
        }
    }

    fn format_pure_rhs(&self, rhs: &Rhs) -> (String, u8, usize, HashSet<u32>) {
        match rhs {
            Rhs::Const(op) => {
                let (s, d, deps) = self.format_operand(op, 0, false);
                (s, 100, d, deps)
            }
            Rhs::Len(r) => (
                format!("{}.len()", self.name_of(*r)),
                100,
                0,
                HashSet::new(),
            ),
            Rhs::MulChecked(a, b) => {
                let (sa, da, mut deps) = self.format_operand(a, 0, false);
                let (sb, db, db_set) = self.format_operand(b, 0, false);
                deps.extend(db_set);
                (
                    format!("{sa}.checked_mul({sb}).unwrap_or(0)"),
                    100,
                    da.max(db),
                    deps,
                )
            }
            Rhs::BinOp(op, a, b) => {
                let is_bool = self.is_bool_reg(a) && self.is_bool_reg(b);
                let prefer_hex = matches!(
                    op,
                    BinAluOp::And | BinAluOp::Or | BinAluOp::Xor | BinAluOp::Mul
                );
                match op {
                    BinAluOp::Min => {
                        let (sa, da, mut deps) = self.format_operand(a, 100, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("{sa}.min({sb})"), 100, da.max(db), deps)
                    }
                    BinAluOp::Max => {
                        let (sa, da, mut deps) = self.format_operand(a, 100, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("{sa}.max({sb})"), 100, da.max(db), deps)
                    }
                    BinAluOp::Atan2 => {
                        let (sa, da, mut deps) = self.format_operand(a, 100, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("{sa}.atan2({sb})"), 100, da.max(db), deps)
                    }
                    BinAluOp::Rotl => {
                        let (sa, da, mut deps) = self.format_operand(a, 100, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("{sa}.rotate_left({sb})"), 100, da.max(db), deps)
                    }
                    BinAluOp::Rotr => {
                        let (sa, da, mut deps) = self.format_operand(a, 100, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("{sa}.rotate_right({sb})"), 100, da.max(db), deps)
                    }
                    BinAluOp::AddSat => {
                        let (sa, da, mut deps) = self.format_operand(a, 100, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("{sa}.saturating_add({sb})"), 100, da.max(db), deps)
                    }
                    BinAluOp::SubSat => {
                        let (sa, da, mut deps) = self.format_operand(a, 100, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("{sa}.saturating_sub({sb})"), 100, da.max(db), deps)
                    }
                    BinAluOp::MulHi => {
                        let (sa, da, mut deps) = self.format_operand(a, 0, false);
                        let (sb, db, db_set) = self.format_operand(b, 0, false);
                        deps.extend(db_set);
                        (format!("mul_hi({sa}, {sb})"), 100, da.max(db), deps)
                    }
                    _ => {
                        let (sym, prec) = match op {
                            BinAluOp::Add => ("+", 60u8),
                            BinAluOp::Sub => ("-", 60),
                            BinAluOp::Mul => ("*", 70),
                            BinAluOp::Div => ("/", 70),
                            BinAluOp::Rem => ("%", 70),
                            BinAluOp::Shl => ("<<", 55),
                            BinAluOp::Shr => (">>", 55),
                            BinAluOp::And if is_bool => ("&&", 20),
                            BinAluOp::Or if is_bool => ("||", 15),
                            BinAluOp::And => ("&", 50),
                            BinAluOp::Xor => ("^", 45),
                            BinAluOp::Or => ("|", 40),
                            _ => unreachable!(),
                        };
                        let (sa, da, mut deps) = self.format_operand(a, prec, prefer_hex);
                        let (sb, db, db_set) = self.format_operand(b, prec + 1, prefer_hex);
                        deps.extend(db_set);
                        (format!("{sa} {sym} {sb}"), prec, da.max(db), deps)
                    }
                }
            }
            Rhs::Fma(a, b, c) => {
                let (sa, da, mut deps) = self.format_operand(a, 70, false);
                let (sb, db, db_set) = self.format_operand(b, 71, false);
                let (sc, dc, dc_set) = self.format_operand(c, 61, false);
                deps.extend(db_set);
                deps.extend(dc_set);
                (format!("{sa} * {sb} + {sc}"), 60, da.max(db).max(dc), deps)
            }
            Rhs::Clamp(x, lo, hi) => {
                let (sx, dx, mut deps) = self.format_operand(x, 100, false);
                let (sl, dl, dl_set) = self.format_operand(lo, 0, false);
                let (sh, dh, dh_set) = self.format_operand(hi, 0, false);
                deps.extend(dl_set);
                deps.extend(dh_set);
                (
                    format!("{sx}.clamp({sl}, {sh})"),
                    100,
                    dx.max(dl).max(dh),
                    deps,
                )
            }
            Rhs::UnaryOp(op, a) => {
                let (sa, da, deps) = self.format_operand(a, 90, false);
                let (txt, prec) = match op {
                    UnaryAluOp::Neg => (format!("-{sa}"), 90),
                    UnaryAluOp::Not => (format!("!{sa}"), 90),
                    UnaryAluOp::Abs => (format!("{sa}.abs()"), 100),
                    UnaryAluOp::Sqrt => (format!("{sa}.sqrt()"), 100),
                    UnaryAluOp::Sin => (format!("{sa}.sin()"), 100),
                    UnaryAluOp::Cos => (format!("{sa}.cos()"), 100),
                    UnaryAluOp::Tanh => (format!("{sa}.tanh()"), 100),
                    UnaryAluOp::Exp => (format!("{sa}.exp()"), 100),
                    UnaryAluOp::Floor => (format!("{sa}.floor()"), 100),
                    UnaryAluOp::Popcnt => (format!("{sa}.count_ones()"), 100),
                    UnaryAluOp::Clz => (format!("{sa}.leading_zeros()"), 100),
                    UnaryAluOp::Ctz => (format!("{sa}.trailing_zeros()"), 100),
                    UnaryAluOp::Bswap => (format!("{sa}.swap_bytes()"), 100),
                    UnaryAluOp::Bitrev => (format!("{sa}.reverse_bits()"), 100),
                };
                (txt, prec, da, deps)
            }
            Rhs::Cmp(op, a, b) => {
                let sym = match op {
                    CmpOp::Eq => "==",
                    CmpOp::Ne => "!=",
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::Ge => ">=",
                };
                let (sa, da, mut deps) = self.format_operand(a, 51, false);
                let (sb, db, db_set) = self.format_operand(b, 51, false);
                deps.extend(db_set);
                (format!("{sa} {sym} {sb}"), 30, da.max(db), deps)
            }
            Rhs::Select(c, a, b) => {
                let (sc, dc, mut deps) = self.format_operand(c, 0, false);
                let (sa, da, da_set) = self.format_operand(a, 0, false);
                let (sb, db, db_set) = self.format_operand(b, 0, false);
                deps.extend(da_set);
                deps.extend(db_set);
                (
                    format!("if {sc} {{ {sa} }} else {{ {sb} }}"),
                    5,
                    dc.max(da).max(db),
                    deps,
                )
            }
            Rhs::Cast(ty, a) => {
                let (sa, da, deps) = self.format_operand(a, 85, false);
                (format!("{sa} as {}", ty.name()), 85, da, deps)
            }
            Rhs::VSplat {
                elem_ty,
                lanes,
                value,
            } => {
                let (sv, dv, deps) = self.format_operand(value, 0, false);
                (
                    format!("Simd::<{}, {lanes}>::splat({sv})", elem_ty.name()),
                    100,
                    dv,
                    deps,
                )
            }
            Rhs::VBinOp(op, a, b) => {
                let (sa, da, mut deps) = self.format_operand(a, 70, false);
                let (sb, db, db_set) = self.format_operand(b, 71, false);
                deps.extend(db_set);
                let (txt, prec) = match op {
                    SimdBinOp::Add => (format!("{sa} + {sb}"), 60),
                    SimdBinOp::Sub => (format!("{sa} - {sb}"), 60),
                    SimdBinOp::Mul => (format!("{sa} * {sb}"), 70),
                    SimdBinOp::Div => (format!("{sa} / {sb}"), 70),
                    SimdBinOp::Min => (format!("{sa}.simd_min({sb})"), 100),
                    SimdBinOp::Max => (format!("{sa}.simd_max({sb})"), 100),
                    SimdBinOp::And => (format!("{sa} & {sb}"), 50),
                    SimdBinOp::Or => (format!("{sa} | {sb}"), 40),
                    SimdBinOp::Xor => (format!("{sa} ^ {sb}"), 45),
                };
                (txt, prec, da.max(db), deps)
            }
            Rhs::VFma(a, b, c) => {
                let (sa, da, mut deps) = self.format_operand(a, 70, false);
                let (sb, db, db_set) = self.format_operand(b, 71, false);
                let (sc, dc, dc_set) = self.format_operand(c, 61, false);
                deps.extend(db_set);
                deps.extend(dc_set);
                (format!("{sa} * {sb} + {sc}"), 60, da.max(db).max(dc), deps)
            }
            Rhs::VCmp(op, a, b) => {
                let (sa, da, mut deps) = self.format_operand(a, 100, false);
                let (sb, db, db_set) = self.format_operand(b, 0, false);
                deps.extend(db_set);
                let m = match op {
                    SimdCmpOp::Lt => "simd_lt",
                    SimdCmpOp::Le => "simd_le",
                    SimdCmpOp::Eq => "simd_eq",
                    SimdCmpOp::Gt => "simd_gt",
                };
                (format!("{sa}.{m}({sb})"), 100, da.max(db), deps)
            }
            Rhs::VSelect(mask, a, b) => {
                let (sm, dm, mut deps) = self.format_operand(mask, 100, false);
                let (sa, da, da_set) = self.format_operand(a, 0, false);
                let (sb, db, db_set) = self.format_operand(b, 0, false);
                deps.extend(da_set);
                deps.extend(db_set);
                (
                    format!("{sm}.select({sa}, {sb})"),
                    100,
                    dm.max(da).max(db),
                    deps,
                )
            }
            Rhs::VReduce(op, v) => {
                let (sv, dv, deps) = self.format_operand(v, 100, false);
                let m = match op {
                    SimdReduceOp::Add => "reduce_sum",
                    SimdReduceOp::Max => "reduce_max",
                    SimdReduceOp::Min => "reduce_min",
                };
                (format!("{sv}.{m}()"), 100, dv, deps)
            }
            Rhs::VExtract { vec, lane } => {
                let (sv, dv, deps) = self.format_operand(vec, 100, false);
                (format!("{sv}[{lane}]"), 100, dv, deps)
            }
            Rhs::VShuffle { lhs, rhs, indices } => {
                let (sa, da, mut deps) = self.format_operand(lhs, 0, false);
                let (sb, db, db_set) = self.format_operand(rhs, 0, false);
                deps.extend(db_set);
                let idx_list: Vec<String> = indices.iter().map(ToString::to_string).collect();
                (
                    format!("simd_shuffle({sa}, {sb}, [{}])", idx_list.join(", ")),
                    100,
                    da.max(db),
                    deps,
                )
            }
            Rhs::Ok(v) => {
                let (sv, dv, deps) = self.format_operand(v, 0, false);
                (format!("Ok({sv})"), 100, dv, deps)
            }
            Rhs::Err(e) => {
                let (se, de, deps) = self.format_operand(e, 0, false);
                (format!("Err({se})"), 100, de, deps)
            }
            Rhs::IsOk(r) => (
                format!("{}.is_ok()", self.name_of(*r)),
                100,
                0,
                HashSet::new(),
            ),
            Rhs::UnwrapOk(r) => (
                format!("{}.unwrap_ok()", self.name_of(*r)),
                100,
                0,
                HashSet::new(),
            ),
            Rhs::UnwrapErr(r) => (
                format!("{}.unwrap_err()", self.name_of(*r)),
                100,
                0,
                HashSet::new(),
            ),
            Rhs::Load { .. }
            | Rhs::Q8Load { .. }
            | Rhs::VLoad { .. }
            | Rhs::Call { .. }
            | Rhs::Reduce { .. } => (String::new(), 100, 0, HashSet::new()),
        }
    }
}

fn is_pure_inlineable_rhs(rhs: &Rhs) -> bool {
    !matches!(
        rhs,
        Rhs::Load { .. }
            | Rhs::Q8Load { .. }
            | Rhs::VLoad { .. }
            | Rhs::Call { .. }
            | Rhs::Reduce { .. }
            | Rhs::Len(_)
            | Rhs::MulChecked(_, _)
    )
}

fn default_sys_param_name(ty: &SysType, reg: u32, arena_count: usize) -> String {
    match ty {
        SysType::RoSlice(_) => format!("in_{reg}"),
        SysType::MutSlice(_) => format!("out_{reg}"),
        SysType::Arena => {
            if arena_count == 1 {
                "arena".to_string()
            } else {
                format!("arena_{reg}")
            }
        }
        SysType::Own(_) => format!("own_{reg}"),
        SysType::SoaRo(s) => format!("{}_{reg}", to_snake_ident(s)),
        SysType::SoaMut(s) => format!("{}_{reg}", to_snake_ident(s)),
        SysType::Res(_, _) => format!("res_{reg}"),
        SysType::Scalar(ScalarType::Bool) => format!("flag_{reg}"),
        SysType::Scalar(_) => format!("arg_{reg}"),
        SysType::Vec(_, _) => format!("vec_{reg}"),
        SysType::Void => format!("unit_{reg}"),
    }
}

fn default_nir_param_name(ty: &NirType, idx: usize) -> String {
    match ty {
        NirType::RoSlice(_) => format!("in_{idx}"),
        NirType::MutSlice(_) => format!("out_{idx}"),
        NirType::Arena => format!("arena_{idx}"),
        NirType::Own(_) => format!("own_{idx}"),
        NirType::SoaRo(s) | NirType::SoaMut(s) => format!("{}_{idx}", to_snake_ident(s)),
        NirType::Res(_, _) => format!("res_{idx}"),
        NirType::Scalar(ScalarType::Bool) => format!("flag_{idx}"),
        _ => format!("arg_{idx}"),
    }
}

fn loop_var_name(depth: usize) -> String {
    match depth {
        0 => "idx_i".to_string(),
        1 => "idx_j".to_string(),
        2 => "idx_k".to_string(),
        3 => "idx_m".to_string(),
        d => format!("idx_{d}"),
    }
}

fn format_int_lit(v: i128, prefer_hex: bool) -> String {
    if v >= 0 && (v >= 0x1_0000 || (prefer_hex && v >= 0x10)) {
        format!("0x{v:x}")
    } else {
        v.to_string()
    }
}

fn format_uint_lit(v: u128, prefer_hex: bool) -> String {
    if v >= 0x1_0000 || (prefer_hex && v >= 0x10) {
        format!("0x{v:x}")
    } else {
        v.to_string()
    }
}

fn format_float_lit(v: f64) -> String {
    let s = format!("{v}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        format!("{s}.0")
    } else {
        s
    }
}

fn prescan_stmts(
    stmts: &[Stmt],
    reg_types: &mut HashMap<u32, SysType>,
    mutable_vars: &mut HashSet<u32>,
    use_counts: &mut HashMap<u32, usize>,
    mul_checked_pair: &mut Option<(u32, u32)>,
) {
    let bump = |op: &Operand, uses: &mut HashMap<u32, usize>| {
        if let Operand::Reg(r) = op {
            *uses.entry(*r).or_insert(0) += 1;
        }
    };
    let bump_reg = |r: u32, uses: &mut HashMap<u32, usize>| {
        *uses.entry(r).or_insert(0) += 1;
    };

    for stmt in stmts {
        match stmt {
            Stmt::Requires(_) | Stmt::Ensures(_) | Stmt::Break | Stmt::Continue => {}
            Stmt::GuardLe { lhs, rhs } => {
                bump(lhs, use_counts);
                bump(rhs, use_counts);
            }
            Stmt::GuardPow2 { op } => bump(op, use_counts),
            Stmt::ArenaAlloc {
                dst_reg,
                elem_ty,
                arena_reg,
                count,
                ..
            } => {
                reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                bump_reg(*arena_reg, use_counts);
                bump(count, use_counts);
            }
            Stmt::OwnAlloc {
                dst_reg,
                elem_ty,
                count,
                ..
            } => {
                reg_types.insert(*dst_reg, SysType::Own(*elem_ty));
                bump(count, use_counts);
            }
            Stmt::OwnRo {
                dst_reg,
                elem_ty,
                owner_reg,
            } => {
                reg_types.insert(*dst_reg, SysType::RoSlice(*elem_ty));
                bump_reg(*owner_reg, use_counts);
            }
            Stmt::OwnMut {
                dst_reg,
                elem_ty,
                owner_reg,
            } => {
                reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                bump_reg(*owner_reg, use_counts);
            }
            Stmt::OwnMove {
                dst_reg,
                elem_ty,
                src_reg,
            } => {
                reg_types.insert(*dst_reg, SysType::Own(*elem_ty));
                bump_reg(*src_reg, use_counts);
            }
            Stmt::OwnFree { owner_reg } => bump_reg(*owner_reg, use_counts),
            Stmt::SplitMut {
                src_reg,
                mid,
                left_reg,
                right_reg,
            } => {
                if let Some(ty) = reg_types.get(src_reg).cloned() {
                    reg_types.insert(*left_reg, ty.clone());
                    reg_types.insert(*right_reg, ty);
                }
                bump_reg(*src_reg, use_counts);
                bump(mid, use_counts);
            }
            Stmt::ColRo {
                dst_reg,
                elem_ty,
                table_reg,
                ..
            } => {
                reg_types.insert(*dst_reg, SysType::RoSlice(*elem_ty));
                bump_reg(*table_reg, use_counts);
            }
            Stmt::ColMut {
                dst_reg,
                elem_ty,
                table_reg,
                ..
            } => {
                reg_types.insert(*dst_reg, SysType::MutSlice(*elem_ty));
                bump_reg(*table_reg, use_counts);
            }
            Stmt::TryRet {
                dst_reg,
                dst_ty,
                res_reg,
            } => {
                reg_types.insert(*dst_reg, SysType::Scalar(*dst_ty));
                bump_reg(*res_reg, use_counts);
            }
            Stmt::CallVoid { args, .. } => {
                for a in args {
                    bump(a, use_counts);
                }
            }
            Stmt::Var { reg, ty, init } => {
                reg_types.insert(*reg, ty.clone());
                mutable_vars.insert(*reg);
                bump(init, use_counts);
            }
            Stmt::Set { reg, value } => {
                bump_reg(*reg, use_counts);
                bump(value, use_counts);
            }
            Stmt::Store {
                slice_reg,
                index,
                value,
            }
            | Stmt::VStore {
                slice_reg,
                index,
                value,
            } => {
                bump_reg(*slice_reg, use_counts);
                bump(index, use_counts);
                bump(value, use_counts);
            }
            Stmt::Prefetch { slice_reg, index } => {
                bump_reg(*slice_reg, use_counts);
                bump(index, use_counts);
            }
            Stmt::ForRange {
                idx_reg,
                start,
                end,
                body,
                ..
            } => {
                reg_types.insert(*idx_reg, SysType::Scalar(ScalarType::Usize));
                bump(start, use_counts);
                bump(end, use_counts);
                prescan_stmts(body, reg_types, mutable_vars, use_counts, mul_checked_pair);
            }
            Stmt::WhileLt { lhs, rhs, body } => {
                bump(lhs, use_counts);
                bump(rhs, use_counts);
                prescan_stmts(body, reg_types, mutable_vars, use_counts, mul_checked_pair);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                bump(cond, use_counts);
                prescan_stmts(
                    then_body,
                    reg_types,
                    mutable_vars,
                    use_counts,
                    mul_checked_pair,
                );
                prescan_stmts(
                    else_body,
                    reg_types,
                    mutable_vars,
                    use_counts,
                    mul_checked_pair,
                );
            }
            Stmt::Return(op) => {
                if let Some(o) = op {
                    bump(o, use_counts);
                }
            }
            Stmt::Let { reg, ty, rhs } => {
                reg_types.insert(*reg, ty.clone());
                match rhs {
                    Rhs::Const(op)
                    | Rhs::UnaryOp(_, op)
                    | Rhs::Cast(_, op)
                    | Rhs::VSplat { value: op, .. }
                    | Rhs::VReduce(_, op)
                    | Rhs::VExtract { vec: op, .. }
                    | Rhs::Ok(op)
                    | Rhs::Err(op) => bump(op, use_counts),
                    Rhs::Len(r) | Rhs::IsOk(r) | Rhs::UnwrapOk(r) | Rhs::UnwrapErr(r) => {
                        bump_reg(*r, use_counts)
                    }
                    Rhs::MulChecked(a, b) => {
                        if mul_checked_pair.is_none() {
                            if let (Operand::Reg(ra), Operand::Reg(rb)) = (a, b) {
                                *mul_checked_pair = Some((*ra, *rb));
                            }
                        }
                        bump(a, use_counts);
                        bump(b, use_counts);
                    }
                    Rhs::BinOp(_, a, b)
                    | Rhs::Cmp(_, a, b)
                    | Rhs::VBinOp(_, a, b)
                    | Rhs::VCmp(_, a, b)
                    | Rhs::VShuffle { lhs: a, rhs: b, .. } => {
                        bump(a, use_counts);
                        bump(b, use_counts);
                    }
                    Rhs::Fma(a, b, c)
                    | Rhs::Clamp(a, b, c)
                    | Rhs::Select(a, b, c)
                    | Rhs::VFma(a, b, c)
                    | Rhs::VSelect(a, b, c) => {
                        bump(a, use_counts);
                        bump(b, use_counts);
                        bump(c, use_counts);
                    }
                    Rhs::Load { slice_reg, index } | Rhs::VLoad { slice_reg, index } => {
                        bump_reg(*slice_reg, use_counts);
                        bump(index, use_counts);
                    }
                    Rhs::Q8Load { row, col, .. } => {
                        bump(row, use_counts);
                        bump(col, use_counts);
                    }
                    Rhs::Call { args, .. } => {
                        for a in args {
                            bump(a, use_counts);
                        }
                    }
                    Rhs::Reduce {
                        init,
                        count,
                        idx_reg,
                        body,
                        yield_op,
                        ..
                    } => {
                        reg_types.insert(*idx_reg, SysType::Scalar(ScalarType::Usize));
                        bump(init, use_counts);
                        bump(count, use_counts);
                        prescan_stmts(body, reg_types, mutable_vars, use_counts, mul_checked_pair);
                        bump(yield_op, use_counts);
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// NIR (`.noeb` v2) Decompiler
// -----------------------------------------------------------------------------

/// Decompiles a `.noeb` v2 [`NirModule`] directly into readable Rust-like audit pseudocode.
pub fn decompile_nir_to_pseudocode(nir: &NirModule) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str(
        "// ============================================================================\n",
    );
    let _ = writeln!(
        out,
        "// Noesis Lens v2 — Decompiled NIR ({}) Audit Projection (0 `unsafe`, 0-BC)",
        nir.dialect.name()
    );
    out.push_str(
        "// ============================================================================\n",
    );

    for schema in &nir.schemas {
        out.push('\n');
        if let Some(a) = schema.align {
            let _ = writeln!(out, "#[repr(SoA, align({a}))]");
        } else {
            out.push_str("#[repr(SoA)]\n");
        }
        let _ = writeln!(out, "pub struct {} {{", schema.name);
        for f in &schema.fields {
            let _ = writeln!(out, "    pub {}: [{}],", f.name, f.ty.name());
        }
        out.push_str("}\n");
    }

    for cell in &nir.cells {
        out.push('\n');
        let _ = writeln!(
            out,
            "// @Q8 Inline Reflex Table ~{}: shape {}x{} ({} quantized params)",
            cell.id,
            cell.rows,
            cell.cols,
            cell.expected_len()
        );
    }

    for func in &nir.functions {
        out.push('\n');
        out.push_str(&decompile_nir_function_to_pseudocode(func));
    }
    out
}

fn decompile_nir_function_to_pseudocode(func: &NirFunction) -> String {
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut out = String::with_capacity(512);

    // Emit contract attributes found in entry block.
    if let Some(entry) = func.blocks.first() {
        for inst in &entry.insts {
            match inst {
                NirInst::Requires(c) => {
                    let _ = writeln!(out, "#[requires({c})]");
                }
                NirInst::Ensures(c) => {
                    let _ = writeln!(out, "#[ensures({c})]");
                }
                _ => {}
            }
        }
    }

    let mut params_str = Vec::with_capacity(func.params.len());
    for (idx, p) in func.params.iter().enumerate() {
        let pname = default_nir_param_name(&p.ty, idx);
        names.insert(p.value.0, pname.clone());
        params_str.push(format!("{pname}: {}", format_nir_rust_type(&p.ty)));
    }

    if func.ret_type == NirType::Void {
        let _ = writeln!(out, "pub fn {}({}) {{", func.name, params_str.join(", "));
    } else {
        let _ = writeln!(
            out,
            "pub fn {}({}) -> {} {{",
            func.name,
            params_str.join(", "),
            format_nir_rust_type(&func.ret_type)
        );
    }

    for slot in &func.slots {
        let _ = writeln!(
            out,
            "    let mut slot_{}: {};",
            slot.id.0,
            format_nir_rust_type(&slot.ty)
        );
    }

    let loop_headers: HashMap<BlockId, NirLoopKind> =
        func.loop_hints.iter().map(|h| (h.header, h.kind)).collect();

    let multi_block = func.blocks.len() > 1;
    for blk in &func.blocks {
        if let Some(kind) = loop_headers.get(&blk.id) {
            let label = match kind {
                NirLoopKind::ForRange { parallel: true } => "SIMD PARALLEL for_range",
                NirLoopKind::ForRange { parallel: false } => "for_range",
                NirLoopKind::WhileLt => "while_lt",
                NirLoopKind::Reduce { kind, .. } => match kind {
                    ReduceKind::Add => "SIMD reduce_add",
                    ReduceKind::Max => "SIMD reduce_max",
                    ReduceKind::Min => "SIMD reduce_min",
                    ReduceKind::Xor => "SIMD reduce_xor",
                },
                NirLoopKind::ReflexGenerate { .. } => "reflex_generate",
            };
            let _ = writeln!(out, "    // [LOOP HEADER bb{}: {label}]", blk.id.0);
        }
        if multi_block {
            let _ = writeln!(out, "    'bb{}: {{", blk.id.0);
        }
        let indent = if multi_block { "        " } else { "    " };
        emit_nir_block(func, blk, indent, &mut names, &mut out);
        if multi_block {
            out.push_str("    }\n");
        }
    }
    out.push_str("}\n");
    out
}

fn nir_val_name(v: ValueId, names: &HashMap<u32, String>) -> String {
    names
        .get(&v.0)
        .cloned()
        .unwrap_or_else(|| format!("v_{}", v.0))
}

fn nir_op_str(op: NirOperand, names: &HashMap<u32, String>) -> String {
    match op {
        NirOperand::Value(v) => nir_val_name(v, names),
        NirOperand::Const(c) => match c {
            NirConst::Bool(b) => b.to_string(),
            NirConst::F32(v) => format_float_lit(f64::from(v)),
            NirConst::F64(v) => format_float_lit(v),
            NirConst::Usize(v) => v.to_string(),
            NirConst::U64(v) => format_uint_lit(u128::from(v), false),
            NirConst::I64(v) => format_int_lit(i128::from(v), false),
            NirConst::U32(v) => v.to_string(),
            NirConst::I32(v) => v.to_string(),
            NirConst::U16(v) => v.to_string(),
            NirConst::I16(v) => v.to_string(),
            NirConst::U8(v) => v.to_string(),
            NirConst::I8(v) => v.to_string(),
            NirConst::U128(v) => format_uint_lit(v, false),
            NirConst::I128(v) => format_int_lit(v, false),
            NirConst::F16(bits) => format!("f16::from_bits(0x{bits:04x})"),
            NirConst::BF16(bits) => format!("bf16::from_bits(0x{bits:04x})"),
        },
    }
}

fn emit_nir_block(
    func: &NirFunction,
    blk: &NirBlock,
    pad: &str,
    names: &mut HashMap<u32, String>,
    out: &mut String,
) {
    for inst in &blk.insts {
        match inst {
            NirInst::Requires(_) | NirInst::Ensures(_) => {}
            NirInst::Copy { dst, src } => {
                let d = nir_val_name(*dst, names);
                let s = nir_op_str(*src, names);
                let _ = writeln!(out, "{pad}let {d} = {s};");
            }
            NirInst::SlotLoad { dst, slot } => {
                let d = nir_val_name(*dst, names);
                let _ = writeln!(out, "{pad}let {d} = slot_{};", slot.0);
            }
            NirInst::SlotStore { slot, value } => {
                let v = nir_op_str(*value, names);
                let _ = writeln!(out, "{pad}slot_{} = {v};", slot.0);
            }
            NirInst::Len { dst, src } => {
                let sname = nir_val_name(*src, names);
                let dname = format!("len_{sname}");
                names.insert(dst.0, dname.clone());
                let _ = writeln!(out, "{pad}let {dname}: usize = {sname}.len();");
            }
            NirInst::MulChecked { dst, lhs, rhs } => {
                let d = nir_val_name(*dst, names);
                let a = nir_op_str(*lhs, names);
                let b = nir_op_str(*rhs, names);
                let _ = writeln!(
                    out,
                    "{pad}let {d}: usize = {a}.checked_mul({b}).unwrap_or(0);"
                );
            }
            NirInst::BinOp { dst, op, lhs, rhs } => {
                let d = nir_val_name(*dst, names);
                let a = nir_op_str(*lhs, names);
                let b = nir_op_str(*rhs, names);
                let expr = match op {
                    NirBinOp::Add => format!("{a} + {b}"),
                    NirBinOp::Sub => format!("{a} - {b}"),
                    NirBinOp::Mul => format!("{a} * {b}"),
                    NirBinOp::Div => format!("{a} / {b}"),
                    NirBinOp::Rem => format!("{a} % {b}"),
                    NirBinOp::And => format!("{a} & {b}"),
                    NirBinOp::Or => format!("{a} | {b}"),
                    NirBinOp::Xor => format!("{a} ^ {b}"),
                    NirBinOp::Shl => format!("{a} << {b}"),
                    NirBinOp::Shr => format!("{a} >> {b}"),
                    NirBinOp::Min => format!("{a}.min({b})"),
                    NirBinOp::Max => format!("{a}.max({b})"),
                    other => format!("{}({a}, {b})", other.name()),
                };
                let _ = writeln!(out, "{pad}let {d} = {expr};");
            }
            NirInst::Fma { dst, a, b, c } => {
                let d = nir_val_name(*dst, names);
                let sa = nir_op_str(*a, names);
                let sb = nir_op_str(*b, names);
                let sc = nir_op_str(*c, names);
                let _ = writeln!(out, "{pad}let {d} = {sa} * {sb} + {sc};");
            }
            NirInst::Clamp { dst, x, lo, hi } => {
                let d = nir_val_name(*dst, names);
                let sx = nir_op_str(*x, names);
                let sl = nir_op_str(*lo, names);
                let sh = nir_op_str(*hi, names);
                let _ = writeln!(out, "{pad}let {d} = {sx}.clamp({sl}, {sh});");
            }
            NirInst::UnaryOp { dst, op, src } => {
                let d = nir_val_name(*dst, names);
                let s = nir_op_str(*src, names);
                let expr = match op {
                    NirUnaryOp::Neg => format!("-{s}"),
                    NirUnaryOp::Not => format!("!{s}"),
                    NirUnaryOp::Popcnt => format!("{s}.count_ones()"),
                    NirUnaryOp::Clz => format!("{s}.leading_zeros()"),
                    NirUnaryOp::Ctz => format!("{s}.trailing_zeros()"),
                    other => format!("{s}.{}()", other.name()),
                };
                let _ = writeln!(out, "{pad}let {d} = {expr};");
            }
            NirInst::Cmp { dst, op, lhs, rhs } => {
                let d = nir_val_name(*dst, names);
                let a = nir_op_str(*lhs, names);
                let b = nir_op_str(*rhs, names);
                let sym = match op {
                    CmpOp::Eq => "==",
                    CmpOp::Ne => "!=",
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                    CmpOp::Gt => ">",
                    CmpOp::Ge => ">=",
                };
                let _ = writeln!(out, "{pad}let {d}: bool = {a} {sym} {b};");
            }
            NirInst::Select {
                dst,
                cond,
                on_true,
                on_false,
            } => {
                let d = nir_val_name(*dst, names);
                let c = nir_op_str(*cond, names);
                let t = nir_op_str(*on_true, names);
                let f = nir_op_str(*on_false, names);
                let _ = writeln!(out, "{pad}let {d} = if {c} {{ {t} }} else {{ {f} }};");
            }
            NirInst::Cast { dst, src } => {
                let d = nir_val_name(*dst, names);
                let s = nir_op_str(*src, names);
                let ty = func
                    .value_types
                    .get(dst.0 as usize)
                    .map(format_nir_rust_type)
                    .unwrap_or_else(|| "_".to_string());
                let _ = writeln!(out, "{pad}let {d}: {ty} = {s} as {ty};");
            }
            NirInst::SliceLoad { dst, slice, index } => {
                let d = nir_val_name(*dst, names);
                let sl = nir_val_name(*slice, names);
                let ix = nir_op_str(*index, names);
                let _ = writeln!(
                    out,
                    "{pad}let {d} = {sl}[{ix}]; // [PROVEN SAFE: 0 bounds check]"
                );
            }
            NirInst::SliceStore {
                slice,
                index,
                value,
            } => {
                let sl = nir_val_name(*slice, names);
                let ix = nir_op_str(*index, names);
                let val = nir_op_str(*value, names);
                let _ = writeln!(
                    out,
                    "{pad}{sl}[{ix}] = {val}; // [PROVEN SAFE: 0 bounds check]"
                );
            }
            NirInst::Prefetch { slice, index } => {
                let sl = nir_val_name(*slice, names);
                let ix = nir_op_str(*index, names);
                let _ = writeln!(out, "{pad}prefetch_read(&{sl}[{ix}]);");
            }
            NirInst::GuardLe { lhs, rhs } => {
                let a = nir_op_str(*lhs, names);
                let b = nir_op_str(*rhs, names);
                let _ = writeln!(
                    out,
                    "{pad}if !({a} <= {b}) {{ return; }} // [PROOF GUARD: {a} <= {b}]"
                );
            }
            NirInst::GuardPow2 { op } => {
                let x = nir_op_str(*op, names);
                let _ = writeln!(
                    out,
                    "{pad}if !{x}.is_power_of_two() {{ return; }} // [PROOF GUARD: pow2({x})]"
                );
            }
            NirInst::ArenaAlloc {
                dst,
                arena,
                count,
                align,
            } => {
                let d = nir_val_name(*dst, names);
                let ar = nir_val_name(*arena, names);
                let c = nir_op_str(*count, names);
                let al = align.map(|a| format!(", align({a})")).unwrap_or_default();
                let _ = writeln!(
                    out,
                    "{pad}let {d} = {ar}.alloc_slice({c})?; // [LINEAR NOALIAS{al}]"
                );
            }
            NirInst::OwnAlloc { dst, count, align } => {
                let d = nir_val_name(*dst, names);
                let c = nir_op_str(*count, names);
                let al = align.map(|a| format!(", align({a})")).unwrap_or_default();
                let _ = writeln!(
                    out,
                    "{pad}let {d} = Own::alloc_zeroed({c}); // [LINEAR OWN{al}]"
                );
            }
            NirInst::OwnRo { dst, owner } => {
                let d = nir_val_name(*dst, names);
                let o = nir_val_name(*owner, names);
                let _ = writeln!(out, "{pad}let {d} = {o}.as_slice();");
            }
            NirInst::OwnMut { dst, owner } => {
                let d = nir_val_name(*dst, names);
                let o = nir_val_name(*owner, names);
                let _ = writeln!(out, "{pad}let {d} = {o}.as_mut_slice();");
            }
            NirInst::OwnMove { dst, src } => {
                let d = nir_val_name(*dst, names);
                let s = nir_val_name(*src, names);
                let _ = writeln!(out, "{pad}let {d} = {s}; // [LINEAR MOVE]");
            }
            NirInst::OwnFree { owner } => {
                let o = nir_val_name(*owner, names);
                let _ = writeln!(out, "{pad}drop({o}); // [LINEAR FREE]");
            }
            NirInst::SplitMut {
                src,
                mid,
                left,
                right,
            } => {
                let s = nir_val_name(*src, names);
                let m = nir_op_str(*mid, names);
                let l = nir_val_name(*left, names);
                let r = nir_val_name(*right, names);
                let _ = writeln!(out, "{pad}let ({l}, {r}) = {s}.split_at_mut({m});");
            }
            NirInst::ColRo { dst, table, field } => {
                let d = format!("col_{field}");
                names.insert(dst.0, d.clone());
                let t = nir_val_name(*table, names);
                let _ = writeln!(out, "{pad}let {d} = &{t}.{field}; // [SoA COL RO]");
            }
            NirInst::ColMut { dst, table, field } => {
                let d = format!("col_{field}");
                names.insert(dst.0, d.clone());
                let t = nir_val_name(*table, names);
                let _ = writeln!(out, "{pad}let {d} = &mut {t}.{field}; // [SoA COL MUT]");
            }
            NirInst::ResOk { dst, value } => {
                let d = nir_val_name(*dst, names);
                let v = nir_op_str(*value, names);
                let _ = writeln!(out, "{pad}let {d} = Ok({v});");
            }
            NirInst::ResErr { dst, error } => {
                let d = nir_val_name(*dst, names);
                let e = nir_op_str(*error, names);
                let _ = writeln!(out, "{pad}let {d} = Err({e});");
            }
            NirInst::ResIsOk { dst, res } => {
                let d = nir_val_name(*dst, names);
                let r = nir_val_name(*res, names);
                let _ = writeln!(out, "{pad}let {d}: bool = {r}.is_ok();");
            }
            NirInst::ResUnwrapOk { dst, res } => {
                let d = nir_val_name(*dst, names);
                let r = nir_val_name(*res, names);
                let _ = writeln!(out, "{pad}let {d} = {r}.unwrap_ok();");
            }
            NirInst::ResUnwrapErr { dst, res } => {
                let d = nir_val_name(*dst, names);
                let r = nir_val_name(*res, names);
                let _ = writeln!(out, "{pad}let {d} = {r}.unwrap_err();");
            }
            NirInst::Call { dst, callee, args } => {
                let a: Vec<String> = args.iter().map(|x| nir_op_str(*x, names)).collect();
                if let Some(d) = dst {
                    let dn = nir_val_name(*d, names);
                    let _ = writeln!(out, "{pad}let {dn} = {callee}({});", a.join(", "));
                } else {
                    let _ = writeln!(out, "{pad}{callee}({});", a.join(", "));
                }
            }
            NirInst::Q8Load {
                dst,
                cell_id,
                row,
                col,
            } => {
                let d = nir_val_name(*dst, names);
                let r = nir_op_str(*row, names);
                let c = nir_op_str(*col, names);
                let _ = writeln!(
                    out,
                    "{pad}let {d}: f32 = q8_cell_{cell_id}[{r}][{c}]; // [PROVEN SAFE: 0 bounds check, @Q8]"
                );
            }
            NirInst::CellLookup {
                dst,
                cell_id,
                row_index,
            } => {
                let d = nir_val_name(*dst, names);
                let r = nir_op_str(*row_index, names);
                let _ = writeln!(
                    out,
                    "{pad}let {d} = q8_cell_{cell_id}.row({r}); // [PROVEN SAFE: @Q8]"
                );
            }
            NirInst::CellMatVec {
                dst,
                cell_id,
                vector,
            } => {
                let d = nir_val_name(*dst, names);
                let v = nir_op_str(*vector, names);
                let _ = writeln!(
                    out,
                    "{pad}let {d} = q8_cell_{cell_id}.matvec({v}); // [PROVEN SAFE: @Q8]"
                );
            }
            NirInst::VecPack { dst, items } => {
                let d = nir_val_name(*dst, names);
                let xs: Vec<String> = items.iter().map(|x| nir_op_str(*x, names)).collect();
                let _ = writeln!(out, "{pad}let {d} = vec![{}];", xs.join(", "));
            }
            NirInst::SeqBufNew { slot, capacity } => {
                let _ = writeln!(
                    out,
                    "{pad}slot_{} = SeqBuf::with_capacity({capacity});",
                    slot.0
                );
            }
            NirInst::SeqBufPush { slot, elem } => {
                let e = nir_op_str(*elem, names);
                let _ = writeln!(out, "{pad}slot_{}.push({e});", slot.0);
            }
            NirInst::SeqBufFinish { dst, slot } => {
                let d = nir_val_name(*dst, names);
                let _ = writeln!(out, "{pad}let {d} = slot_{}.finish();", slot.0);
            }
            NirInst::VSplat { dst, value } => {
                let d = nir_val_name(*dst, names);
                let v = nir_op_str(*value, names);
                let _ = writeln!(out, "{pad}let {d} = Simd::splat({v});");
            }
            NirInst::VLoad { dst, slice, index } => {
                let d = nir_val_name(*dst, names);
                let sl = nir_val_name(*slice, names);
                let ix = nir_op_str(*index, names);
                let _ = writeln!(
                    out,
                    "{pad}let {d} = Simd::load(&{sl}[{ix}..]); // [PROVEN SAFE: 0 bounds check, SIMD]"
                );
            }
            NirInst::VStore {
                slice,
                index,
                value,
            } => {
                let sl = nir_val_name(*slice, names);
                let ix = nir_op_str(*index, names);
                let v = nir_op_str(*value, names);
                let _ = writeln!(
                    out,
                    "{pad}{v}.store(&mut {sl}[{ix}..]); // [PROVEN SAFE: 0 bounds check, SIMD]"
                );
            }
            NirInst::VBinOp { dst, op, lhs, rhs } => {
                let d = nir_val_name(*dst, names);
                let a = nir_op_str(*lhs, names);
                let b = nir_op_str(*rhs, names);
                let _ = writeln!(out, "{pad}let {d} = {}({a}, {b});", op.name());
            }
            NirInst::VFma { dst, a, b, c } => {
                let d = nir_val_name(*dst, names);
                let sa = nir_op_str(*a, names);
                let sb = nir_op_str(*b, names);
                let sc = nir_op_str(*c, names);
                let _ = writeln!(out, "{pad}let {d} = {sa} * {sb} + {sc};");
            }
            NirInst::VCmp { dst, op, lhs, rhs } => {
                let d = nir_val_name(*dst, names);
                let a = nir_op_str(*lhs, names);
                let b = nir_op_str(*rhs, names);
                let _ = writeln!(out, "{pad}let {d} = {}({a}, {b});", op.name());
            }
            NirInst::VSelect {
                dst,
                mask,
                on_true,
                on_false,
            } => {
                let d = nir_val_name(*dst, names);
                let m = nir_op_str(*mask, names);
                let t = nir_op_str(*on_true, names);
                let f = nir_op_str(*on_false, names);
                let _ = writeln!(out, "{pad}let {d} = {m}.select({t}, {f});");
            }
            NirInst::VReduce { dst, op, vec } => {
                let d = nir_val_name(*dst, names);
                let v = nir_op_str(*vec, names);
                let _ = writeln!(out, "{pad}let {d} = {}({v});", op.name());
            }
            NirInst::VExtract { dst, vec, lane } => {
                let d = nir_val_name(*dst, names);
                let v = nir_op_str(*vec, names);
                let _ = writeln!(out, "{pad}let {d} = {v}[{lane}];");
            }
            NirInst::VShuffle {
                dst,
                lhs,
                rhs,
                indices,
            } => {
                let d = nir_val_name(*dst, names);
                let a = nir_op_str(*lhs, names);
                let b = nir_op_str(*rhs, names);
                let idxs: Vec<String> = indices.iter().map(ToString::to_string).collect();
                let _ = writeln!(
                    out,
                    "{pad}let {d} = simd_shuffle({a}, {b}, [{}]);",
                    idxs.join(", ")
                );
            }
        }
    }

    match &blk.terminator {
        NirTerminator::Jump(bb) => {
            let _ = writeln!(out, "{pad}goto 'bb{};", bb.0);
        }
        NirTerminator::CondBranch {
            cond,
            then_bb,
            else_bb,
        } => {
            let c = nir_op_str(*cond, names);
            let _ = writeln!(
                out,
                "{pad}if {c} {{ goto 'bb{}; }} else {{ goto 'bb{}; }}",
                then_bb.0, else_bb.0
            );
        }
        NirTerminator::Return(Some(val)) => {
            let v = nir_op_str(*val, names);
            let _ = writeln!(out, "{pad}return {v};");
        }
        NirTerminator::Return(None) => {
            let _ = writeln!(out, "{pad}return;");
        }
        NirTerminator::Unreachable => {
            let _ = writeln!(out, "{pad}unreachable!();");
        }
    }
}
