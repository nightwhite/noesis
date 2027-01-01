//! Isolated `trusted` Hardware & FFI Boundary for Noesis `!N2`.
//!
//! Preserves the strict **0-`unsafe` iron law for all user-space `.noe` application code**
//! while providing an explicitly capability-gated, manifest-audited `trusted` PAL boundary
//! for OS kernels, device drivers, custom allocators, and C/libc/GPU library interop:
//!
//! 1. **Iron Law Enforcement (`E3008`)**: Normal `!N2` modules are statically forbidden from
//!    containing `extern "C"`, `repr(C)`, `volatile_ld`, `volatile_st`, `asm`, `ptr<T>`,
//!    `const_ptr<T>`, or `cb<...>`. Even `!N2 trusted` modules are rejected under the default
//!    [`TrustedPolicy::ForbidAll`] unless explicitly permitted by [`TrustedPolicy::AllowManifest`]
//!    (checking module name + BLAKE3-256 content digest + capability subset) or
//!    [`TrustedPolicy::AllowAll`].
//! 2. **`repr(C)` ABI Layout Engine**: Computes exact System V C-ABI struct layouts
//!    (`size`, `align`, and per-field `offset`/`size`/`align`) for both `x86_64` and `aarch64`,
//!    supporting scalars, fixed arrays `[T; N]`, pointers `ptr<T>`, callbacks `cb<...>`, and
//!    nested `repr(C)` structs, and emits C11 `_Static_assert` checks for every field.
//! 3. **`extern "C"` Foreign Functions & C Callbacks**: Enforces strict C-ABI boundary typing,
//!    supports calling foreign symbols via `extern_call`, passing Rust/C callbacks as
//!    `cb<(...) -> R>` and invoking them via `cb_call`, and obtaining native C function pointers
//!    to local trusted functions via `fn_ptr`.
//! 4. **Hardware MMIO (`volatile_ld` / `volatile_st`)**: Type-checks MMIO register widths
//!    (`u8`/`u16`/`u32`/`u64`/`i32`/`i64`), statically rejects misaligned constant byte offsets,
//!    and lowers directly to C11 `*(volatile T *)` / LLVM `load volatile` / `store volatile` so
//!    `-O3` cannot eliminate, coalesce, or reorder register accesses.
//! 5. **Structured Inline Assembly (`asm`)**: Validates template operand indices, balanced
//!    delimiters, fresh SSA output registers, defined inputs, constraint syntax, and register
//!    clobbers, lowering directly to GCC/Clang extended `__asm__ volatile(...)`.
//! 6. **Native Compilation Driver & `noesis lens` Audit Certificate**: Compiles verified
//!    `trusted` modules to native shared libraries via `clang-18 -O3 -march=native` and emits
//!    both human-readable and machine-auditable JSON [`TrustedAuditCertificate`] reports.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::nir::hash::{blake3_256, digest_to_hex};
use crate::sys::ast::{is_valid_ident, ScalarType};
use crate::sys::diag::escape_json_str;
use crate::sys::frontend::{
    is_valid_reg_token, split_array_type, split_top_level_commas,
    strip_inline_comment_outside_strings, validate_literal_for_scalar, FrontendError,
    FrontendErrorKind,
};

/// Structured diagnostic code for all `trusted` PAL boundary, policy, manifest, and capability violations.
pub const ERR_TRUSTED_BOUNDARY: &str = "E3008";

/// Hardware / FFI capability tags explicitly declared on `!N2 trusted [...]` headers
/// and granted in [`TrustedManifestPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustedCapability {
    /// Foreign function interface (`extern "C"`, `extern_call`, `repr(C)`, `cb<...>`, `cb_call`, `fn_ptr`).
    Ffi,
    /// Memory-mapped hardware register I/O (`volatile_ld`, `volatile_st`).
    Mmio,
    /// Structured target inline assembly (`asm`).
    Asm,
}

impl TrustedCapability {
    pub const ALL: [Self; 3] = [Self::Ffi, Self::Mmio, Self::Asm];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "ffi" => Some(Self::Ffi),
            "mmio" => Some(Self::Mmio),
            "asm" => Some(Self::Asm),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ffi => "ffi",
            Self::Mmio => "mmio",
            Self::Asm => "asm",
        }
    }
}

impl std::fmt::Display for TrustedCapability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Target ABI architecture for `repr(C)` struct layout and inline assembly validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiTarget {
    X86_64,
    Aarch64,
}

impl AbiTarget {
    /// Detects the active host target architecture (defaults to `X86_64` on non-aarch64 hosts).
    pub fn host() -> Self {
        if cfg!(target_arch = "aarch64") {
            Self::Aarch64
        } else {
            Self::X86_64
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
        }
    }

    pub fn pointer_size(self) -> usize {
        match self {
            Self::X86_64 | Self::Aarch64 => 8,
        }
    }

    pub fn pointer_align(self) -> usize {
        match self {
            Self::X86_64 | Self::Aarch64 => 8,
        }
    }
}

impl std::fmt::Display for AbiTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Manifest authorization entry pinning a specific audited `trusted` PAL module by name,
/// exact BLAKE3-256 source digest, and permitted capability subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedModuleGrant {
    pub module_name: String,
    pub blake3_hex: String,
    pub allowed_capabilities: BTreeSet<TrustedCapability>,
    pub auditor: Option<String>,
}

impl TrustedModuleGrant {
    pub fn new(
        module_name: impl Into<String>,
        blake3_hex: impl Into<String>,
        capabilities: impl IntoIterator<Item = TrustedCapability>,
    ) -> Self {
        Self {
            module_name: module_name.into(),
            blake3_hex: blake3_hex.into().to_ascii_lowercase(),
            allowed_capabilities: capabilities.into_iter().collect(),
            auditor: None,
        }
    }

    pub fn with_auditor(mut self, auditor: impl Into<String>) -> Self {
        self.auditor = Some(auditor.into());
        self
    }
}

/// Manifest-level allowlist gating which `trusted` PAL modules may compile inside a workspace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrustedManifestPolicy {
    pub grants: BTreeMap<String, TrustedModuleGrant>,
}

impl TrustedManifestPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_grant(mut self, grant: TrustedModuleGrant) -> Self {
        self.grants.insert(grant.module_name.clone(), grant);
        self
    }

    pub fn allow_module(
        mut self,
        module_name: impl Into<String>,
        blake3_hex: impl Into<String>,
        capabilities: impl IntoIterator<Item = TrustedCapability>,
    ) -> Self {
        let grant = TrustedModuleGrant::new(module_name, blake3_hex, capabilities);
        self.grants.insert(grant.module_name.clone(), grant);
        self
    }

    pub fn allow_source(
        self,
        module_name: impl Into<String>,
        src: &str,
        capabilities: impl IntoIterator<Item = TrustedCapability>,
    ) -> Self {
        let digest = compute_source_blake3_hex(src);
        self.allow_module(module_name, digest, capabilities)
    }
}

/// Compiler-level policy governing `trusted` hardware/FFI PAL modules.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum TrustedPolicy {
    /// Strict iron law (default for all application crates): 0 `trusted` modules permitted.
    #[default]
    ForbidAll,
    /// Manifest-pinned allowlist checking module name, BLAKE3-256 hash, and capability subset.
    AllowManifest(TrustedManifestPolicy),
    /// Explicit build-flag override allowing any well-formed `!N2 trusted` module.
    AllowAll,
}

/// Structured category for errors raised by the `trusted` boundary verifier and codegen driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrustedErrorKind {
    /// `E3008`: Hardware/FFI primitive used outside `!N2 trusted`, or `TrustedPolicy::ForbidAll`.
    BoundaryViolation,
    /// `E3008`: Module missing from manifest or BLAKE3-256 digest mismatch.
    ManifestViolation,
    /// `E3008`: Capability (`ffi`, `mmio`, `asm`) used without declaration or manifest grant.
    CapabilityDenied,
    /// Syntax/parse error in a `trusted` PAL module.
    ParseError,
    /// Invalid `repr(C)` struct declaration, cyclic layout, or unsupported field type.
    ReprCAbiError,
    /// Invalid `extern "C"` signature, callback mismatch, or non-C-ABI type crossing FFI.
    FfiAbiError,
    /// Invalid `volatile_ld`/`volatile_st` width, pointer mutability, or unaligned MMIO offset.
    MmioError,
    /// Invalid inline `asm` syntax, constraint, operand index, register freshness, or clobber.
    AsmError,
    /// Native C11/LLVM backend compilation failure.
    CodegenError,
}

/// Structured diagnostic returned when a `trusted` boundary rule, verifier check, or native build fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedError {
    pub code: &'static str,
    pub kind: TrustedErrorKind,
    pub module: Option<String>,
    pub line: Option<usize>,
    pub message: String,
    pub hint: String,
}

impl TrustedError {
    fn boundary(
        module: Option<&str>,
        line: Option<usize>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code: ERR_TRUSTED_BOUNDARY,
            kind: TrustedErrorKind::BoundaryViolation,
            module: module.map(str::to_string),
            line,
            message: message.into(),
            hint: hint.into(),
        }
    }

    fn manifest(
        module: Option<&str>,
        line: Option<usize>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code: ERR_TRUSTED_BOUNDARY,
            kind: TrustedErrorKind::ManifestViolation,
            module: module.map(str::to_string),
            line,
            message: message.into(),
            hint: hint.into(),
        }
    }

    fn capability(
        module: Option<&str>,
        line: Option<usize>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code: ERR_TRUSTED_BOUNDARY,
            kind: TrustedErrorKind::CapabilityDenied,
            module: module.map(str::to_string),
            line,
            message: message.into(),
            hint: hint.into(),
        }
    }

    fn other(
        code: &'static str,
        kind: TrustedErrorKind,
        line: Option<usize>,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> Self {
        Self {
            code,
            kind,
            module: None,
            line,
            message: message.into(),
            hint: hint.into(),
        }
    }

    fn with_module(mut self, module: &str) -> Self {
        if self.module.is_none() {
            self.module = Some(module.to_string());
        }
        self
    }
}

impl std::fmt::Display for TrustedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "noesis trusted error [{}]", self.code)?;
        match (&self.module, self.line) {
            (Some(m), Some(l)) => write!(f, " ({m}:{l})")?,
            (Some(m), None) => write!(f, " ({m})")?,
            (None, Some(l)) => write!(f, " (line {l})")?,
            (None, None) => {}
        }
        write!(f, ": {}", self.message)?;
        if !self.hint.is_empty() {
            write!(f, " (hint: {})", self.hint)?;
        }
        Ok(())
    }
}

impl std::error::Error for TrustedError {}

impl From<TrustedError> for FrontendError {
    fn from(err: TrustedError) -> Self {
        let kind = match err.kind {
            TrustedErrorKind::BoundaryViolation
            | TrustedErrorKind::ManifestViolation
            | TrustedErrorKind::CapabilityDenied => FrontendErrorKind::TrustedBoundaryViolation,
            TrustedErrorKind::ParseError => FrontendErrorKind::ParseError,
            TrustedErrorKind::ReprCAbiError | TrustedErrorKind::FfiAbiError => {
                FrontendErrorKind::TrustedAbiError
            }
            TrustedErrorKind::MmioError => FrontendErrorKind::TrustedMmioError,
            TrustedErrorKind::AsmError => FrontendErrorKind::TrustedAsmError,
            TrustedErrorKind::CodegenError => FrontendErrorKind::ProofError,
        };
        FrontendError {
            kind,
            module: err.module,
            line: err.line,
            message: format!("[{}] {}", err.code, err.message),
        }
    }
}

/// Computes the canonical 64-character lowercase BLAKE3-256 hex digest of a `.noe` source string.
pub fn compute_source_blake3_hex(src: &str) -> String {
    digest_to_hex(&blake3_256(src.as_bytes()))
}

// ===========================================================================
// Tokenizer & Iron Law Scanner
// ===========================================================================

/// Tokenizes one `trusted` `!N2` source line while keeping balanced `<...>` (correctly ignoring
/// `->` arrows inside `cb<(...) -> R>`), balanced `(...)`, balanced `[...]`, and double-quoted
/// strings `"..."` grouped into single tokens.
pub(crate) fn tokenize_trusted_line(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        let mut angle_depth = 0usize;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut in_str = false;
        let mut escaped = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 && b.is_ascii_whitespace()
            {
                break;
            }
            if b == b'"' {
                in_str = true;
            } else if b == b'[' {
                bracket_depth += 1;
            } else if b == b']' && bracket_depth > 0 {
                bracket_depth -= 1;
            } else if b == b'(' {
                paren_depth += 1;
            } else if b == b')' && paren_depth > 0 {
                paren_depth -= 1;
            } else if b == b'<'
                && paren_depth == 0
                && bracket_depth == 0
                && i > start
                && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
            {
                angle_depth += 1;
            } else if b == b'>'
                && angle_depth > 0
                && paren_depth == 0
                && bracket_depth == 0
                && !(i > start && bytes[i - 1] == b'-')
            {
                angle_depth -= 1;
            }
            i += 1;
        }
        out.push(&line[start..i]);
    }
    out
}

fn lex_trusted_lines(src: &str) -> Vec<(usize, Vec<&str>)> {
    let mut lines = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        let clean = if trimmed.starts_with('~') {
            trimmed
        } else {
            strip_inline_comment_outside_strings(trimmed).trim()
        };
        if clean.is_empty() {
            continue;
        }
        lines.push((idx + 1, tokenize_trusted_line(clean)));
    }
    lines
}

/// Checks whether a type or token fragment references a raw pointer or C callback type
/// (`ptr<...>`, `const_ptr<...>`, `cb<...>`).
fn detect_forbidden_type_primitive(tok: &str) -> Option<&'static str> {
    if tok.starts_with('"') {
        return None;
    }
    let bytes = tok.as_bytes();
    for &(needle, label) in &[
        ("const_ptr<", "const_ptr<T>"),
        ("ptr<", "ptr<T>"),
        ("cb<", "cb<...>"),
    ] {
        let mut search_from = 0usize;
        while let Some(rel) = tok[search_from..].find(needle) {
            let pos = search_from + rel;
            let boundary_ok = pos == 0 || {
                let prev = bytes[pos - 1];
                !(prev.is_ascii_alphanumeric() || prev == b'_')
            };
            if boundary_ok {
                return Some(label);
            }
            search_from = pos + needle.len();
        }
    }
    None
}

/// Scans an application `.noe` module and enforces the **0-`trusted` Iron Law**:
/// rejects `!N2 trusted` headers and any hardware/FFI primitive (`extern "C"`, `extern_call`,
/// `repr(C)`, `volatile_ld`, `volatile_st`, `asm`, `ptr<T>`, `const_ptr<T>`, `cb<...>`,
/// `cb_call`, `fn_ptr`, raw pointer ops) with structured error code **`E3008`**.
pub fn enforce_app_iron_law(module_name: &str, src: &str) -> Result<(), TrustedError> {
    let lines = lex_trusted_lines(src);
    if lines.is_empty() {
        return Ok(());
    }
    let (hdr_line, ref hdr_toks) = lines[0];
    if hdr_toks.len() >= 2 && hdr_toks[0] == "!N2" && hdr_toks[1] == "trusted" {
        return Err(TrustedError::boundary(
            Some(module_name),
            Some(hdr_line),
            "trusted PAL module `!N2 trusted` is forbidden under `TrustedPolicy::ForbidAll` (0 trusted code allowed in application crates)",
            "compile this module via `compile_trusted_shared_lib` / `verify_trusted_module` with an explicit `TrustedManifestPolicy` or `TrustedPolicy::AllowAll`",
        ));
    }

    for (line_no, toks) in lines.iter().skip(1) {
        if toks.is_empty() || toks[0].starts_with('~') {
            continue;
        }
        let head = toks[0];
        if head == "extern" && !(toks.len() >= 2 && toks[1] == "fn") {
            return Err(TrustedError::boundary(
                Some(module_name),
                Some(*line_no),
                "hardware/FFI primitive `extern \"C\"` forbidden outside `trusted` PAL module",
                "move foreign declarations into an isolated `!N2 trusted [ffi]` PAL module",
            ));
        }
        if head == "repr(C)" {
            return Err(TrustedError::boundary(
                Some(module_name),
                Some(*line_no),
                "hardware/FFI primitive `repr(C)` forbidden outside `trusted` PAL module",
                "move `repr(C)` ABI structs into an isolated `!N2 trusted [ffi]` PAL module",
            ));
        }
        if head == "asm" {
            return Err(TrustedError::boundary(
                Some(module_name),
                Some(*line_no),
                "hardware/FFI primitive `asm` forbidden outside `trusted` PAL module",
                "move inline assembly into an isolated `!N2 trusted [asm]` PAL module",
            ));
        }
        if matches!(
            head,
            "volatile_ld" | "volatile_st" | "extern_call" | "cb_call" | "ptr_st" | "ptr_field_set"
        ) {
            return Err(TrustedError::boundary(
                Some(module_name),
                Some(*line_no),
                format!("hardware/FFI primitive `{head}` forbidden outside `trusted` PAL module"),
                "move hardware/FFI operations into an isolated `!N2 trusted` PAL module",
            ));
        }
        // Check RHS opcodes on `%dst = <op> ...`
        if toks.len() >= 3
            && toks[1] == "="
            && matches!(
                toks[2],
                "volatile_ld"
                    | "volatile_st"
                    | "extern_call"
                    | "cb_call"
                    | "fn_ptr"
                    | "ptr_ld"
                    | "ptr_field_get"
                    | "ptr_add"
                    | "ptr_byte_add"
                    | "ptr_cast"
                    | "ptr_null"
                    | "ptr_is_null"
                    | "addr_of"
                    | "slice_as_ptr"
            )
        {
            return Err(TrustedError::boundary(
                Some(module_name),
                Some(*line_no),
                format!(
                    "hardware/FFI primitive `{}` forbidden outside `trusted` PAL module",
                    toks[2]
                ),
                "move hardware/FFI operations into an isolated `!N2 trusted` PAL module",
            ));
        }
        for &tok in toks {
            if let Some(prim) = detect_forbidden_type_primitive(tok) {
                return Err(TrustedError::boundary(
                    Some(module_name),
                    Some(*line_no),
                    format!(
                        "hardware/FFI primitive `{prim}` forbidden outside `trusted` PAL module"
                    ),
                    "replace raw pointers/callbacks with safe `!N2` slices (`ro<T>`/`mut<T>`) or isolate in a `!N2 trusted` PAL module",
                ));
            }
        }
    }
    Ok(())
}

// ===========================================================================
// C-ABI Type System & `repr(C)` Layout Engine
// ===========================================================================

/// Concrete type supported inside a `trusted` PAL module.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TrustedType {
    Void,
    Scalar(ScalarType),
    Ptr(Box<TrustedType>),
    ConstPtr(Box<TrustedType>),
    Array(Box<TrustedType>, usize),
    Struct(String),
    Callback {
        params: Vec<TrustedType>,
        ret: Box<TrustedType>,
    },
    /// Safe `!N2` read-only slice bridge parameter (`ro<T>`) — allowed on trusted PAL entry
    /// functions, FORBIDDEN across `extern "C"` boundaries!
    RoSlice(ScalarType),
    /// Safe `!N2` mutable slice bridge parameter (`mut<T>`) — allowed on trusted PAL entry
    /// functions, FORBIDDEN across `extern "C"` boundaries!
    MutSlice(ScalarType),
}

impl TrustedType {
    pub fn display_name(&self) -> String {
        match self {
            Self::Void => "void".to_string(),
            Self::Scalar(s) => s.name().to_string(),
            Self::Ptr(inner) => format!("ptr<{}>", inner.display_name()),
            Self::ConstPtr(inner) => format!("const_ptr<{}>", inner.display_name()),
            Self::Array(elem, n) => format!("[{}; {n}]", elem.display_name()),
            Self::Struct(name) => name.clone(),
            Self::Callback { params, ret } => {
                let ps: Vec<String> = params.iter().map(Self::display_name).collect();
                format!("cb<({}) -> {}>", ps.join(", "), ret.display_name())
            }
            Self::RoSlice(s) => format!("ro<{}>", s.name()),
            Self::MutSlice(s) => format!("mut<{}>", s.name()),
        }
    }

    pub fn is_c_abi_value(&self) -> bool {
        match self {
            Self::Void | Self::RoSlice(_) | Self::MutSlice(_) => false,
            Self::Scalar(s) => !s.is_soft_float(),
            Self::Ptr(inner) | Self::ConstPtr(inner) => inner.is_c_abi_pointee(),
            Self::Array(elem, n) => *n >= 1 && elem.is_c_abi_value(),
            Self::Struct(_) => true,
            Self::Callback { params, ret } => {
                params.iter().all(Self::is_c_abi_param) && ret.is_c_abi_return()
            }
        }
    }

    pub fn is_c_abi_pointee(&self) -> bool {
        matches!(self, Self::Void) || self.is_c_abi_value()
    }

    pub fn is_c_abi_param(&self) -> bool {
        self.is_c_abi_value() && !matches!(self, Self::Array(_, _))
    }

    pub fn is_c_abi_return(&self) -> bool {
        matches!(self, Self::Void) || (self.is_c_abi_value() && !matches!(self, Self::Array(_, _)))
    }

    pub fn is_pointer(&self) -> bool {
        matches!(self, Self::Ptr(_) | Self::ConstPtr(_))
    }

    pub fn pointee(&self) -> Option<&TrustedType> {
        match self {
            Self::Ptr(inner) | Self::ConstPtr(inner) => Some(inner),
            _ => None,
        }
    }

    pub fn is_mut_pointer(&self) -> bool {
        matches!(self, Self::Ptr(_))
    }

    pub fn is_mmio_scalar(s: ScalarType) -> bool {
        matches!(
            s,
            ScalarType::U8
                | ScalarType::U16
                | ScalarType::U32
                | ScalarType::U64
                | ScalarType::I32
                | ScalarType::I64
        )
    }

    pub fn contains_pointer_or_callback(&self) -> bool {
        match self {
            Self::Ptr(_) | Self::ConstPtr(_) | Self::Callback { .. } => true,
            Self::Array(elem, _) => elem.contains_pointer_or_callback(),
            _ => false,
        }
    }
}

/// Exact C-ABI layout metadata for a single field inside a `repr(C)` struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReprCFieldLayout {
    pub name: String,
    pub ty_name: String,
    pub offset: usize,
    pub size: usize,
    pub align: usize,
}

/// Exact System V / AAPCS64 C-ABI layout for a `repr(C)` struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReprCLayout {
    pub name: String,
    pub target: AbiTarget,
    pub size: usize,
    pub align: usize,
    pub fields: Vec<ReprCFieldLayout>,
}

#[derive(Debug, Clone)]
struct ReprCStructDef {
    name: String,
    line: usize,
    fields: Vec<(usize, String, TrustedType)>,
}

fn align_up(offset: usize, align: usize, line: usize) -> Result<usize, TrustedError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::ReprCAbiError,
            Some(line),
            format!("invalid alignment `{align}`"),
            "alignments must be non-zero powers of two",
        ));
    }
    let rem = offset % align;
    if rem == 0 {
        Ok(offset)
    } else {
        offset.checked_add(align - rem).ok_or_else(|| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::ReprCAbiError,
                Some(line),
                "struct size overflow while computing C-ABI padding",
                "reduce field sizes or array lengths",
            )
        })
    }
}

/// Returns `(size, align)` in bytes for any C-ABI scalar on `target` (System V x86_64 & AAPCS64).
pub fn scalar_c_abi_size_align(s: ScalarType, target: AbiTarget) -> Result<(usize, usize), String> {
    match s {
        ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => Ok((1, 1)),
        ScalarType::I16 | ScalarType::U16 => Ok((2, 2)),
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => Ok((4, 4)),
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => Ok((8, 8)),
        ScalarType::Usize => Ok((target.pointer_size(), target.pointer_align())),
        ScalarType::I128 | ScalarType::U128 => Ok((16, 16)),
        ScalarType::F16 | ScalarType::BF16 => Err(format!(
            "`{}` is a software half-float and not a standard C-ABI scalar",
            s.name()
        )),
    }
}

fn layout_of_trusted_type(
    ty: &TrustedType,
    target: AbiTarget,
    structs: &BTreeMap<String, ReprCStructDef>,
    cache: &mut BTreeMap<String, ReprCLayout>,
    visiting: &mut Vec<String>,
    line: usize,
) -> Result<(usize, usize), TrustedError> {
    match ty {
        TrustedType::Scalar(s) => scalar_c_abi_size_align(*s, target).map_err(|msg| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::ReprCAbiError,
                Some(line),
                msg,
                "use a standard C-ABI scalar (`u8`..`u64`, `i8`..`i64`, `usize`, `f32`, `f64`, `bool`)",
            )
        }),
        TrustedType::Ptr(_) | TrustedType::ConstPtr(_) | TrustedType::Callback { .. } => {
            Ok((target.pointer_size(), target.pointer_align()))
        }
        TrustedType::Array(elem, n) => {
            if *n == 0 {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "zero-length fixed array `[T; 0]` is forbidden in `repr(C)` structs",
                    "use length >= 1",
                ));
            }
            let (elem_sz, elem_al) =
                layout_of_trusted_type(elem, target, structs, cache, visiting, line)?;
            let total = elem_sz.checked_mul(*n).ok_or_else(|| {
                TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    format!("array `{}` byte size overflow", ty.display_name()),
                    "reduce array length",
                )
            })?;
            Ok((total, elem_al))
        }
        TrustedType::Struct(sname) => {
            if let Some(existing) = cache.get(sname) {
                return Ok((existing.size, existing.align));
            }
            if let Some(pos) = visiting.iter().position(|x| x == sname) {
                let mut chain = visiting[pos..].to_vec();
                chain.push(sname.clone());
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    format!(
                        "recursive by-value `repr(C)` struct cycle detected: {}",
                        chain.join(" -> ")
                    ),
                    "break the recursion using `ptr<T>` instead of by-value embedding",
                ));
            }
            let sdef = structs.get(sname).ok_or_else(|| {
                TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    format!("unknown `repr(C)` struct `{sname}`"),
                    "declare `repr(C) struct <Name> ... end` in the same trusted PAL module",
                )
            })?;
            visiting.push(sname.clone());
            let mut offset = 0usize;
            let mut max_align = 1usize;
            let mut field_layouts = Vec::with_capacity(sdef.fields.len());
            for (fline, fname, fty) in &sdef.fields {
                let (fsz, fal) =
                    layout_of_trusted_type(fty, target, structs, cache, visiting, *fline)?;
                offset = align_up(offset, fal, *fline)?;
                field_layouts.push(ReprCFieldLayout {
                    name: fname.clone(),
                    ty_name: fty.display_name(),
                    offset,
                    size: fsz,
                    align: fal,
                });
                offset = offset.checked_add(fsz).ok_or_else(|| {
                    TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(*fline),
                        format!("`repr(C)` struct `{sname}` size overflow at field `{fname}`"),
                        "reduce field sizes",
                    )
                })?;
                max_align = max_align.max(fal);
            }
            visiting.pop();
            let total_size = align_up(offset, max_align, sdef.line)?;
            cache.insert(
                sname.clone(),
                ReprCLayout {
                    name: sname.clone(),
                    target,
                    size: total_size,
                    align: max_align,
                    fields: field_layouts,
                },
            );
            Ok((total_size, max_align))
        }
        other => Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::ReprCAbiError,
            Some(line),
            format!(
                "type `{}` is not permitted inside a `repr(C)` struct",
                other.display_name()
            ),
            "use C-ABI scalars, fixed arrays `[T; N]`, pointers `ptr<T>`, callbacks `cb<...>`, or nested `repr(C)` structs",
        )),
    }
}

/// Topologically orders `repr(C)` structs by by-value field dependency (so C11 struct bodies are
/// always defined after any embedded by-value structs, while `ptr<T>` uses forward typedefs).
fn topo_order_repr_c_structs(structs: &BTreeMap<String, ReprCStructDef>) -> Vec<String> {
    fn collect_value_deps(ty: &TrustedType, out: &mut Vec<String>) {
        match ty {
            TrustedType::Struct(s) => out.push(s.clone()),
            TrustedType::Array(elem, _) => collect_value_deps(elem, out),
            _ => {}
        }
    }
    fn dfs(
        name: &str,
        structs: &BTreeMap<String, ReprCStructDef>,
        visited: &mut HashSet<String>,
        order: &mut Vec<String>,
    ) {
        if !visited.insert(name.to_string()) {
            return;
        }
        if let Some(sdef) = structs.get(name) {
            let mut deps = Vec::new();
            for (_, _, fty) in &sdef.fields {
                collect_value_deps(fty, &mut deps);
            }
            for d in deps {
                dfs(&d, structs, visited, order);
            }
        }
        order.push(name.to_string());
    }
    let mut visited = HashSet::new();
    let mut order = Vec::with_capacity(structs.len());
    for name in structs.keys() {
        dfs(name, structs, &mut visited, &mut order);
    }
    order
}

/// Parses all `repr(C) struct` declarations from a trusted module source and computes exact
/// C-ABI layouts for the requested [`AbiTarget`] (`X86_64` or `Aarch64`).
pub fn compute_repr_c_layouts(
    src: &str,
    target: AbiTarget,
) -> Result<BTreeMap<String, ReprCLayout>, TrustedError> {
    let module = parse_trusted_module(src)?;
    let mut cache = BTreeMap::new();
    let mut visiting = Vec::new();
    for (name, sdef) in &module.repr_c_structs {
        let _ = layout_of_trusted_type(
            &TrustedType::Struct(name.clone()),
            target,
            &module.repr_c_structs,
            &mut cache,
            &mut visiting,
            sdef.line,
        )?;
    }
    Ok(cache)
}

// ===========================================================================
// Trusted Module AST & Parser
// ===========================================================================

#[derive(Debug, Clone)]
struct TrustedHeader {
    line: usize,
    declared_caps: BTreeSet<TrustedCapability>,
    rationale: Option<String>,
}

#[derive(Debug, Clone)]
struct ExternFnDecl {
    name: String,
    link_symbol: String,
    line: usize,
    params: Vec<(String, TrustedType)>,
    ret_type: TrustedType,
}

#[derive(Debug, Clone)]
struct TrustedFn {
    name: String,
    line: usize,
    params: Vec<(String, TrustedType)>,
    ret_type: TrustedType,
    body: Vec<TrustedStmt>,
}

#[derive(Debug, Clone)]
enum TrustedOperand {
    Reg(String),
    Literal(String),
}

#[derive(Debug, Clone)]
struct AsmOutputSpec {
    reg: String,
    ty: TrustedType,
    constraint: String,
}

#[derive(Debug, Clone)]
struct AsmInputSpec {
    operand: TrustedOperand,
    constraint: String,
}

#[derive(Debug, Clone)]
struct AsmStmt {
    line: usize,
    template: String,
    outputs: Vec<AsmOutputSpec>,
    inputs: Vec<AsmInputSpec>,
    clobbers: Vec<String>,
}

#[derive(Debug, Clone)]
enum TrustedRhs {
    Const(TrustedOperand),
    BinOp(String, TrustedOperand, TrustedOperand),
    UnaryOp(String, TrustedOperand),
    Cmp(String, TrustedOperand, TrustedOperand),
    Sel(TrustedOperand, TrustedOperand, TrustedOperand),
    Cast(ScalarType, TrustedOperand),
    Len(String),
    SliceAsPtr(String),
    SliceLoad(String, TrustedOperand),
    StructMake(String, Vec<TrustedOperand>),
    ArrMake(TrustedType, Vec<TrustedOperand>),
    ZeroVal(TrustedType),
    FieldGet(String, String),
    FieldSet(String, String, TrustedOperand),
    AddrOf(String),
    PtrFieldGet(String, String),
    PtrLoad(String, TrustedOperand),
    PtrAdd(String, TrustedOperand),
    PtrByteAdd(String, TrustedOperand),
    PtrCast(TrustedType, String),
    PtrNull(TrustedType),
    PtrIsNull(String),
    SizeOf(TrustedType),
    AlignOf(TrustedType),
    Call(String, Vec<TrustedOperand>),
    ExternCall(String, Vec<TrustedOperand>),
    FnPtr(String),
    CbCall(String, Vec<TrustedOperand>),
    VolatileLd {
        ty: ScalarType,
        base: TrustedOperand,
        byte_offset: TrustedOperand,
    },
}

#[derive(Debug, Clone)]
enum TrustedStmt {
    Let {
        line: usize,
        reg: String,
        ty: TrustedType,
        rhs: TrustedRhs,
    },
    Var {
        line: usize,
        reg: String,
        ty: TrustedType,
        init: TrustedOperand,
    },
    Set {
        line: usize,
        reg: String,
        val: TrustedOperand,
    },
    SliceStore {
        line: usize,
        slice_reg: String,
        index: TrustedOperand,
        val: TrustedOperand,
    },
    PtrFieldSet {
        line: usize,
        ptr_reg: String,
        path: String,
        val: TrustedOperand,
    },
    PtrStore {
        line: usize,
        ptr_reg: String,
        index: TrustedOperand,
        val: TrustedOperand,
    },
    CallVoid {
        line: usize,
        callee: String,
        args: Vec<TrustedOperand>,
    },
    ExternCallVoid {
        line: usize,
        callee: String,
        args: Vec<TrustedOperand>,
    },
    CbCallVoid {
        line: usize,
        cb_reg: String,
        args: Vec<TrustedOperand>,
    },
    VolatileSt {
        line: usize,
        ty: ScalarType,
        base: TrustedOperand,
        byte_offset: TrustedOperand,
        val: TrustedOperand,
    },
    Asm(AsmStmt),
    If {
        line: usize,
        cond: TrustedOperand,
        then_body: Vec<TrustedStmt>,
        else_body: Vec<TrustedStmt>,
    },
    ForRange {
        line: usize,
        idx_reg: String,
        start: TrustedOperand,
        end: TrustedOperand,
        body: Vec<TrustedStmt>,
    },
    WhileLt {
        line: usize,
        lhs: TrustedOperand,
        rhs: TrustedOperand,
        body: Vec<TrustedStmt>,
    },
    Break {
        line: usize,
    },
    Continue {
        line: usize,
    },
    Return {
        line: usize,
        val: Option<TrustedOperand>,
    },
}

#[derive(Debug, Clone)]
struct TrustedModule {
    header: TrustedHeader,
    repr_c_structs: BTreeMap<String, ReprCStructDef>,
    extern_fns: BTreeMap<String, ExternFnDecl>,
    functions: Vec<TrustedFn>,
}

fn unquote_string_literal(raw: &str, line: usize) -> Result<String, TrustedError> {
    if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line),
            format!("expected double-quoted string literal, got `{raw}`"),
            "enclose the string in double quotes `\"...\"`",
        ));
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('0') => out.push('\0'),
                Some(other) => {
                    return Err(TrustedError::other(
                        "E1001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("unsupported escape sequence `\\{other}` in string literal"),
                        "supported escapes: \\n, \\t, \\r, \\\\, \\\", \\0",
                    ));
                }
                None => {
                    return Err(TrustedError::other(
                        "E1001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        "unterminated escape at end of string literal",
                        "close the string literal properly",
                    ));
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn parse_trusted_header(line_no: usize, toks: &[&str]) -> Result<TrustedHeader, TrustedError> {
    if toks.is_empty() || toks[0] != "!N2" {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            "expected `!N2 trusted` header on first active line",
            "begin trusted PAL modules with `!N2 trusted` or `!N2 trusted [ffi, mmio, asm]`",
        ));
    }
    if toks.len() < 2 || toks[1] != "trusted" {
        return Err(TrustedError::boundary(
            None,
            Some(line_no),
            "module header is not declared `!N2 trusted`; hardware/FFI primitives require an explicit `trusted` PAL module",
            "change the header to `!N2 trusted [ffi, mmio, asm]` and authorize it in `TrustedPolicy`",
        ));
    }
    let mut idx = 2usize;
    let mut declared_caps = BTreeSet::new();
    if idx < toks.len() && toks[idx].starts_with('[') {
        let raw_caps = toks[idx];
        let Some(inner) = raw_caps.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line_no),
                format!("malformed capability list `{raw_caps}`"),
                "use `[ffi]`, `[mmio]`, `[asm]`, or a comma-separated combination like `[ffi, mmio]`",
            ));
        };
        let parts = split_top_level_commas(inner);
        if parts.is_empty() || parts.iter().all(|p| p.trim().is_empty()) {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line_no),
                "capability list `[]` cannot be empty",
                "specify at least one capability: `ffi`, `mmio`, or `asm`",
            ));
        }
        for p in parts {
            let cap = TrustedCapability::parse(p).ok_or_else(|| {
                TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    format!("unknown trusted capability tag `{p}`"),
                    "valid capability tags are `ffi`, `mmio`, and `asm`",
                )
            })?;
            declared_caps.insert(cap);
        }
        idx += 1;
    } else {
        for cap in TrustedCapability::ALL {
            declared_caps.insert(cap);
        }
    }

    let rationale = if idx < toks.len() && toks[idx].starts_with('"') {
        let r = unquote_string_literal(toks[idx], line_no)?;
        idx += 1;
        Some(r)
    } else {
        None
    };

    if idx != toks.len() {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            format!(
                "unexpected trailing token `{}` in `!N2 trusted` header",
                toks[idx]
            ),
            "syntax: `!N2 trusted [[ffi, mmio, asm]] [\"audit rationale\"]`",
        ));
    }

    Ok(TrustedHeader {
        line: line_no,
        declared_caps,
        rationale,
    })
}

fn parse_trusted_type(
    raw: &str,
    line: usize,
    known_structs: &HashSet<String>,
) -> Result<TrustedType, TrustedError> {
    let t = raw.trim();
    if t == "void" {
        return Ok(TrustedType::Void);
    }
    if let Some(s) = ScalarType::parse(t) {
        return Ok(TrustedType::Scalar(s));
    }
    if let Some(inner) = t.strip_prefix("ptr<").and_then(|s| s.strip_suffix('>')) {
        let inner_ty = parse_trusted_type(inner, line, known_structs)?;
        if !inner_ty.is_c_abi_pointee() {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line),
                format!("`{t}` cannot point to non-C-ABI type `{inner}`"),
                "use a C-ABI scalar, `void`, `repr(C)` struct, fixed array, or pointer as pointee",
            ));
        }
        return Ok(TrustedType::Ptr(Box::new(inner_ty)));
    }
    if let Some(inner) = t
        .strip_prefix("const_ptr<")
        .and_then(|s| s.strip_suffix('>'))
    {
        let inner_ty = parse_trusted_type(inner, line, known_structs)?;
        if !inner_ty.is_c_abi_pointee() {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line),
                format!("`{t}` cannot point to non-C-ABI type `{inner}`"),
                "use a C-ABI scalar, `void`, `repr(C)` struct, fixed array, or pointer as pointee",
            ));
        }
        return Ok(TrustedType::ConstPtr(Box::new(inner_ty)));
    }
    if let Some(inner) = t.strip_prefix("cb<").and_then(|s| s.strip_suffix('>')) {
        let inner = inner.trim();
        let rest = inner.strip_prefix('(').ok_or_else(|| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line),
                format!("malformed callback type `{t}` (expected `cb<(Args...) -> Ret>`)"),
                "example: `cb<(ptr<u8>, usize) -> i32>`",
            )
        })?;
        // Find matching `)`
        let bytes = rest.as_bytes();
        let mut depth = 1usize;
        let mut close_idx = None;
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 {
                    close_idx = Some(i);
                    break;
                }
            }
        }
        let cidx = close_idx.ok_or_else(|| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line),
                format!("unclosed parameter list in callback type `{t}`"),
                "syntax: `cb<(T1, T2) -> Ret>`",
            )
        })?;
        let params_raw = rest[..cidx].trim();
        let after = rest[cidx + 1..].trim();
        let ret_raw = after
            .strip_prefix("->")
            .ok_or_else(|| {
                TrustedError::other(
                    "E2001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    format!("missing `-> <Ret>` in callback type `{t}`"),
                    "syntax: `cb<(T1, T2) -> Ret>`",
                )
            })?
            .trim();
        let mut params = Vec::new();
        if !params_raw.is_empty() {
            for p in split_top_level_commas(params_raw) {
                let pty = parse_trusted_type(p, line, known_structs)?;
                if !pty.is_c_abi_param() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "callback parameter type `{}` in `{t}` is not C-ABI safe",
                            pty.display_name()
                        ),
                        "callback parameters must be C-ABI scalars, pointers, callbacks, or `repr(C)` structs",
                    ));
                }
                params.push(pty);
            }
        }
        let ret = parse_trusted_type(ret_raw, line, known_structs)?;
        if !ret.is_c_abi_return() {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line),
                format!(
                    "callback return type `{}` in `{t}` is not C-ABI safe",
                    ret.display_name()
                ),
                "callback return types must be `void`, C-ABI scalars, pointers, callbacks, or `repr(C)` structs",
            ));
        }
        return Ok(TrustedType::Callback {
            params,
            ret: Box::new(ret),
        });
    }
    if let Some((elem_s, len_s)) = split_array_type(t) {
        let len = len_s.parse::<usize>().map_err(|_| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::ReprCAbiError,
                Some(line),
                format!("invalid fixed array length `{len_s}` in `{t}`"),
                "use a positive integer constant",
            )
        })?;
        if len == 0 {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::ReprCAbiError,
                Some(line),
                format!("fixed array `{t}` must have length >= 1"),
                "C-ABI fixed arrays require length >= 1",
            ));
        }
        let elem = parse_trusted_type(elem_s, line, known_structs)?;
        if !elem.is_c_abi_value() {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::ReprCAbiError,
                Some(line),
                format!("fixed array element type `{elem_s}` in `{t}` is not C-ABI safe"),
                "use C-ABI scalars, pointers, callbacks, fixed arrays, or `repr(C)` structs",
            ));
        }
        return Ok(TrustedType::Array(Box::new(elem), len));
    }
    if let Some(inner) = t.strip_prefix("ro<").and_then(|s| s.strip_suffix('>')) {
        let elem = ScalarType::parse(inner.trim()).ok_or_else(|| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line),
                format!("unsupported element type `{inner}` in `{t}`"),
                "use a scalar element type in `ro<T>`",
            )
        })?;
        return Ok(TrustedType::RoSlice(elem));
    }
    if let Some(inner) = t.strip_prefix("mut<").and_then(|s| s.strip_suffix('>')) {
        let elem = ScalarType::parse(inner.trim()).ok_or_else(|| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line),
                format!("unsupported element type `{inner}` in `{t}`"),
                "use a scalar element type in `mut<T>`",
            )
        })?;
        return Ok(TrustedType::MutSlice(elem));
    }
    if known_structs.contains(t) {
        return Ok(TrustedType::Struct(t.to_string()));
    }
    // Provide sharp diagnostics for known non-C-ABI Noesis types crossing trusted/FFI boundaries.
    if t.starts_with("own<")
        || t.starts_with("res<")
        || t.starts_with("soa_ro<")
        || t.starts_with("soa_mut<")
        || t.starts_with("vec<")
        || t.starts_with("dyn<")
        || matches!(t, "str" | "arena")
    {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::FfiAbiError,
            Some(line),
            format!("non-C-ABI type `{t}` cannot be used across `extern \"C\"` / `trusted` ABI boundary"),
            "pass C-ABI scalars, `ptr<T>` + `usize`, callbacks `cb<...>`, or `repr(C)` structs instead",
        ));
    }
    Err(TrustedError::other(
        "E2001",
        TrustedErrorKind::FfiAbiError,
        Some(line),
        format!("unknown or non-C-ABI type `{t}`"),
        "declare `repr(C) struct <Name>` or use a valid C-ABI type (`u8`..`u64`, `i8`..`i64`, `usize`, `f32`, `f64`, `bool`, `ptr<T>`, `const_ptr<T>`, `cb<...>`, `[T; N]`)",
    ))
}

fn parse_operand(tok: &str) -> TrustedOperand {
    if tok.starts_with('%') && is_valid_reg_token(tok) {
        TrustedOperand::Reg(tok.to_string())
    } else {
        TrustedOperand::Literal(tok.to_string())
    }
}

fn parse_param_list(
    toks: &[&str],
    line: usize,
    known_structs: &HashSet<String>,
) -> Result<Vec<(String, TrustedType)>, TrustedError> {
    let mut raw_items: Vec<String> = Vec::new();
    for &chunk in toks {
        let inner = chunk
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(chunk);
        for sub in tokenize_trusted_line(inner) {
            let cleaned = sub.trim_end_matches(',').trim();
            if !cleaned.is_empty() {
                raw_items.push(cleaned.to_string());
            }
        }
    }
    let mut params = Vec::with_capacity(raw_items.len());
    let mut seen = HashSet::new();
    for item in raw_items {
        let (reg_part, ty_part) = item.split_once(':').ok_or_else(|| {
            TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line),
                format!("parameter `{item}` must have form `%<reg>:<type>`"),
                "example: `%0:ptr<u8>` or `%x:i32`",
            )
        })?;
        if !is_valid_reg_token(reg_part) {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line),
                format!("invalid parameter register `{reg_part}`"),
                "registers must start with `%` followed by digits or a valid identifier",
            ));
        }
        if !seen.insert(reg_part.to_string()) {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line),
                format!("duplicate parameter register `{reg_part}`"),
                "each function parameter must have a distinct register name",
            ));
        }
        let ty = parse_trusted_type(ty_part, line, known_structs)?;
        params.push((reg_part.to_string(), ty));
    }
    Ok(params)
}

fn parse_trusted_module(src: &str) -> Result<TrustedModule, TrustedError> {
    let lines = lex_trusted_lines(src);
    if lines.is_empty() {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(1),
            "empty source: expected `!N2 trusted` header",
            "add `!N2 trusted [ffi, mmio, asm]` on the first line",
        ));
    }
    let header = parse_trusted_header(lines[0].0, &lines[0].1)?;

    // Pass 1: Scan top-level `repr(C) struct` names so pointers & nested fields can forward-reference.
    let mut known_structs: HashSet<String> = HashSet::new();
    {
        let mut p = 1usize;
        while p < lines.len() {
            let (line_no, ref toks) = lines[p];
            if toks[0] == "repr(C)" {
                if toks.len() != 3 || toks[1] != "struct" {
                    return Err(TrustedError::other(
                        "E1001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line_no),
                        "invalid `repr(C)` declaration (expected `repr(C) struct <Name>`)",
                        "syntax: `repr(C) struct MyStruct` followed by `<field>:<type>` lines and `end`",
                    ));
                }
                let sname = toks[2];
                if !is_valid_ident(sname)
                    || ScalarType::parse(sname).is_some()
                    || matches!(sname, "void" | "end" | "fn" | "struct" | "extern" | "asm")
                {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line_no),
                        format!("invalid `repr(C)` struct identifier `{sname}`"),
                        "choose a valid non-keyword identifier",
                    ));
                }
                if !known_structs.insert(sname.to_string()) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line_no),
                        format!("duplicate `repr(C)` struct definition `{sname}`"),
                        "each `repr(C)` struct name must be unique",
                    ));
                }
                p += 1;
                while p < lines.len() && lines[p].1[0] != "end" {
                    p += 1;
                }
                if p < lines.len() {
                    p += 1;
                }
            } else if toks[0] == "fn" {
                p += 1;
                let mut depth = 0usize;
                while p < lines.len() {
                    let h = lines[p].1[0];
                    if h == "end" {
                        if depth == 0 {
                            p += 1;
                            break;
                        }
                        depth -= 1;
                    } else if matches!(h, "if_cond" | "for_range" | "while_lt") {
                        depth += 1;
                    }
                    p += 1;
                }
            } else {
                p += 1;
            }
        }
    }

    // Pass 2: Full parse of `repr(C) struct`, `extern "C" fn`, and `fn` items.
    let mut repr_c_structs: BTreeMap<String, ReprCStructDef> = BTreeMap::new();
    let mut extern_fns: BTreeMap<String, ExternFnDecl> = BTreeMap::new();
    let mut functions: Vec<TrustedFn> = Vec::new();
    let mut fn_names: HashSet<String> = HashSet::new();

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        let head = toks[0];
        if head == "repr(C)" {
            let sname = toks[2].to_string();
            pos += 1;
            let mut fields = Vec::new();
            let mut seen_fields = HashSet::new();
            let mut closed = false;
            while pos < lines.len() {
                let (fl, ref ft) = lines[pos];
                pos += 1;
                if ft.len() == 1 && ft[0] == "end" {
                    closed = true;
                    break;
                }
                // Accept both `field:type` and `field: type`
                let (fname, fty_s) = if ft.len() == 1 {
                    ft[0].split_once(':').ok_or_else(|| {
                        TrustedError::other(
                            "E1001",
                            TrustedErrorKind::ReprCAbiError,
                            Some(fl),
                            format!("malformed field `{}` in `repr(C) struct {sname}`", ft[0]),
                            "expected `<field>:<type>`",
                        )
                    })?
                } else if ft.len() == 2 && ft[0].ends_with(':') {
                    (&ft[0][..ft[0].len() - 1], ft[1])
                } else if ft.len() == 3 && ft[1] == ":" {
                    (ft[0], ft[2])
                } else {
                    return Err(TrustedError::other(
                        "E1001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(fl),
                        format!(
                            "malformed field `{}` in `repr(C) struct {sname}`",
                            ft.join(" ")
                        ),
                        "expected `<field>:<type>` or `<field>: <type>`",
                    ));
                };
                if !is_valid_ident(fname) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(fl),
                        format!("invalid field name `{fname}` in `repr(C) struct {sname}`"),
                        "field names must be valid identifiers",
                    ));
                }
                if !seen_fields.insert(fname.to_string()) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(fl),
                        format!("duplicate field `{fname}` in `repr(C) struct {sname}`"),
                        "each struct field name must be unique",
                    ));
                }
                let fty = parse_trusted_type(fty_s, fl, &known_structs)?;
                if !fty.is_c_abi_value() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(fl),
                        format!(
                            "field `{sname}.{fname}` has non-C-ABI type `{}`",
                            fty.display_name()
                        ),
                        "`repr(C)` fields must be C-ABI scalars, `[T; N]`, `ptr<T>`, `const_ptr<T>`, `cb<...>`, or nested `repr(C)` structs",
                    ));
                }
                fields.push((fl, fname.to_string(), fty));
            }
            if !closed {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line_no),
                    format!("unclosed `repr(C) struct {sname}` (missing `end`)"),
                    "terminate struct declaration with `end`",
                ));
            }
            if fields.is_empty() {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line_no),
                    format!("`repr(C) struct {sname}` must declare at least one field"),
                    "ISO C prohibits empty structs",
                ));
            }
            repr_c_structs.insert(
                sname.clone(),
                ReprCStructDef {
                    name: sname,
                    line: line_no,
                    fields,
                },
            );
        } else if head == "struct" {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::ReprCAbiError,
                Some(line_no),
                "non-`repr(C)` `struct` is forbidden in `trusted` FFI modules",
                "use `repr(C) struct <Name> ... end` to specify an explicit C-ABI layout",
            ));
        } else if head == "extern" {
            let decl = parse_extern_fn_decl(line_no, toks, &known_structs)?;
            if extern_fns.contains_key(&decl.name) || fn_names.contains(&decl.name) {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line_no),
                    format!("duplicate `extern \"C\"` symbol `{}`", decl.name),
                    "declare each foreign symbol once",
                ));
            }
            extern_fns.insert(decl.name.clone(), decl);
            pos += 1;
        } else if head == "fn" {
            let f = parse_trusted_fn(&lines, &mut pos, &known_structs)?;
            if !fn_names.insert(f.name.clone()) || extern_fns.contains_key(&f.name) {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ParseError,
                    Some(f.line),
                    format!("duplicate function definition `{}`", f.name),
                    "function names must be unique within a module",
                ));
            }
            functions.push(f);
        } else {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line_no),
                format!("unexpected top-level token `{head}` in trusted module"),
                "expected `repr(C) struct`, `extern \"C\" fn`, or `fn`",
            ));
        }
    }

    Ok(TrustedModule {
        header,
        repr_c_structs,
        extern_fns,
        functions,
    })
}

fn parse_extern_fn_decl(
    line_no: usize,
    toks: &[&str],
    known_structs: &HashSet<String>,
) -> Result<ExternFnDecl, TrustedError> {
    // Syntax:
    //   extern "C" fn <sym> [= "<link_sym>"] [params...] -> <ret>
    if toks.len() < 6 || toks[0] != "extern" || toks[1] != "\"C\"" || toks[2] != "fn" {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::FfiAbiError,
            Some(line_no),
            "invalid `extern \"C\"` declaration",
            "syntax: `extern \"C\" fn <sym> [%0:<c_ty> ...] -> <c_ret>`",
        ));
    }
    let arrow_idx = toks.iter().position(|&t| t == "->").ok_or_else(|| {
        TrustedError::other(
            "E1001",
            TrustedErrorKind::FfiAbiError,
            Some(line_no),
            format!("`extern \"C\" fn {}` missing `-> <c_ret>`", toks[3]),
            "specify an explicit C return type (`void`, scalar, `ptr<T>`, `cb<...>`, or `repr(C)` struct)",
        )
    })?;
    if arrow_idx + 2 != toks.len() {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::FfiAbiError,
            Some(line_no),
            "expected exactly one return type token after `->`",
            "syntax: `extern \"C\" fn <sym> [params...] -> <c_ret>`",
        ));
    }

    let (name_raw, inline_paren) = if let Some(pi) = toks[3].find('(') {
        if !toks[3].ends_with(')') {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::FfiAbiError,
                Some(line_no),
                format!("unclosed parameter list in `{}`", toks[3]),
                "balance parentheses",
            ));
        }
        (&toks[3][..pi], Some(&toks[3][pi..]))
    } else {
        (toks[3], None)
    };
    if !is_valid_ident(name_raw) {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::FfiAbiError,
            Some(line_no),
            format!("invalid `extern \"C\"` function name `{name_raw}`"),
            "use a valid C identifier",
        ));
    }

    let mut param_start = 4usize;
    let link_symbol =
        if inline_paren.is_none() && param_start + 1 < arrow_idx && toks[param_start] == "=" {
            let sym = unquote_string_literal(toks[param_start + 1], line_no)?;
            if !is_valid_ident(&sym) {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line_no),
                    format!("invalid C link symbol `{sym}`"),
                    "link symbol must be a valid C identifier",
                ));
            }
            param_start += 2;
            sym
        } else {
            name_raw.to_string()
        };

    let mut param_chunks: Vec<&str> = Vec::new();
    if let Some(ip) = inline_paren {
        param_chunks.push(ip);
    }
    param_chunks.extend_from_slice(&toks[param_start..arrow_idx]);
    let params = parse_param_list(&param_chunks, line_no, known_structs)?;

    for (reg, pty) in &params {
        if !pty.is_c_abi_param() {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line_no),
                format!(
                    "non-C-ABI parameter `{reg}:{}` rejected on `extern \"C\" fn {name_raw}`",
                    pty.display_name()
                ),
                "only C-ABI scalars, `ptr<T>`, `const_ptr<T>`, `cb<...>`, and `repr(C)` structs may cross `extern \"C\"`",
            ));
        }
    }

    let ret_type = parse_trusted_type(toks[arrow_idx + 1], line_no, known_structs)?;
    if !ret_type.is_c_abi_return() {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::FfiAbiError,
            Some(line_no),
            format!(
                "non-C-ABI return type `{}` rejected on `extern \"C\" fn {name_raw}`",
                ret_type.display_name()
            ),
            "only `void`, C-ABI scalars, `ptr<T>`, `const_ptr<T>`, `cb<...>`, and `repr(C)` structs may be returned from `extern \"C\"`",
        ));
    }

    Ok(ExternFnDecl {
        name: name_raw.to_string(),
        link_symbol,
        line: line_no,
        params,
        ret_type,
    })
}

fn parse_trusted_fn(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    known_structs: &HashSet<String>,
) -> Result<TrustedFn, TrustedError> {
    let (line_no, ref toks) = lines[*pos];
    if toks.len() < 4 || toks[0] != "fn" {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            "invalid `fn` header in trusted module",
            "syntax: `fn <name> [params...] -> <ret>`",
        ));
    }
    let arrow_idx = toks.iter().position(|&t| t == "->").ok_or_else(|| {
        TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            format!("function `{}` missing `-> <ret>`", toks[1]),
            "specify explicit return type",
        )
    })?;
    if arrow_idx + 2 != toks.len() {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            "expected exactly one return type token after `->`",
            "syntax: `fn <name> [params...] -> <ret>`",
        ));
    }

    let (name_raw, inline_paren) = if let Some(pi) = toks[1].find('(') {
        if !toks[1].ends_with(')') {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line_no),
                format!("unclosed parameter list in `{}`", toks[1]),
                "balance parentheses",
            ));
        }
        (&toks[1][..pi], Some(&toks[1][pi..]))
    } else {
        (toks[1], None)
    };
    if !is_valid_ident(name_raw) {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            format!("invalid function identifier `{name_raw}`"),
            "use a valid identifier",
        ));
    }

    let mut param_chunks = Vec::new();
    if let Some(ip) = inline_paren {
        param_chunks.push(ip);
    }
    param_chunks.extend_from_slice(&toks[2..arrow_idx]);
    let params = parse_param_list(&param_chunks, line_no, known_structs)?;
    for (reg, pty) in &params {
        if matches!(pty, TrustedType::Void | TrustedType::Array(_, _)) {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::FfiAbiError,
                Some(line_no),
                format!(
                    "parameter `{reg}:{}` cannot be passed directly by value in C ABI",
                    pty.display_name()
                ),
                "pass a pointer `ptr<T>` or wrap inside a `repr(C)` struct",
            ));
        }
    }

    let ret_type = parse_trusted_type(toks[arrow_idx + 1], line_no, known_structs)?;
    if !ret_type.is_c_abi_return() {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::FfiAbiError,
            Some(line_no),
            format!(
                "function `{name_raw}` return type `{}` is not C-ABI compatible",
                ret_type.display_name()
            ),
            "return `void`, a C-ABI scalar, `ptr<T>`, `const_ptr<T>`, `cb<...>`, or a `repr(C)` struct",
        ));
    }

    *pos += 1;
    let body = parse_stmt_block(lines, pos, known_structs, false)?;
    if *pos >= lines.len() || lines[*pos].1 != ["end"] {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            format!("unclosed function `{name_raw}` (missing `end`)"),
            "close the function body with `end`",
        ));
    }
    *pos += 1;

    Ok(TrustedFn {
        name: name_raw.to_string(),
        line: line_no,
        params,
        ret_type,
        body,
    })
}

fn parse_stmt_block(
    lines: &[(usize, Vec<&str>)],
    pos: &mut usize,
    known_structs: &HashSet<String>,
    allow_else: bool,
) -> Result<Vec<TrustedStmt>, TrustedError> {
    let mut stmts = Vec::new();
    while *pos < lines.len() {
        let (line_no, ref toks) = lines[*pos];
        let head = toks[0];
        if head == "end" || (allow_else && head == "else_br") {
            break;
        }
        if head == "else_br" {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::ParseError,
                Some(line_no),
                "unexpected `else_br` without matching `if_cond`",
                "place `else_br` inside an `if_cond ... end` block",
            ));
        }

        if head == "if_cond" {
            if toks.len() != 2 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `if_cond <bool_operand>`",
                    "pass a boolean register or literal",
                ));
            }
            let cond = parse_operand(toks[1]);
            *pos += 1;
            let then_body = parse_stmt_block(lines, pos, known_structs, true)?;
            let else_body = if *pos < lines.len() && lines[*pos].1 == ["else_br"] {
                *pos += 1;
                parse_stmt_block(lines, pos, known_structs, false)?
            } else {
                Vec::new()
            };
            if *pos >= lines.len() || lines[*pos].1 != ["end"] {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "unclosed `if_cond` block (missing `end`)",
                    "terminate `if_cond` with `end`",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::If {
                line: line_no,
                cond,
                then_body,
                else_body,
            });
            continue;
        }

        if head == "for_range" {
            if toks.len() != 4 || !is_valid_reg_token(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `for_range %idx <start> <end>`",
                    "example: `for_range %i 0 %n`",
                ));
            }
            let idx_reg = toks[1].to_string();
            let start = parse_operand(toks[2]);
            let end = parse_operand(toks[3]);
            *pos += 1;
            let body = parse_stmt_block(lines, pos, known_structs, false)?;
            if *pos >= lines.len() || lines[*pos].1 != ["end"] {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "unclosed `for_range` block (missing `end`)",
                    "terminate `for_range` with `end`",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::ForRange {
                line: line_no,
                idx_reg,
                start,
                end,
                body,
            });
            continue;
        }

        if head == "while_lt" {
            if toks.len() != 3 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `while_lt <lhs> <rhs>`",
                    "example: `while_lt %i %n`",
                ));
            }
            let lhs = parse_operand(toks[1]);
            let rhs = parse_operand(toks[2]);
            *pos += 1;
            let body = parse_stmt_block(lines, pos, known_structs, false)?;
            if *pos >= lines.len() || lines[*pos].1 != ["end"] {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "unclosed `while_lt` block (missing `end`)",
                    "terminate `while_lt` with `end`",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::WhileLt {
                line: line_no,
                lhs,
                rhs,
                body,
            });
            continue;
        }

        if head == "break" {
            if toks.len() != 1 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "`break` takes no arguments",
                    "write `break` on its own line",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::Break { line: line_no });
            continue;
        }

        if head == "continue" {
            if toks.len() != 1 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "`continue` takes no arguments",
                    "write `continue` on its own line",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::Continue { line: line_no });
            continue;
        }

        if head == "ret" {
            let val = match toks.len() {
                1 => None,
                2 => Some(parse_operand(toks[1])),
                _ => {
                    return Err(TrustedError::other(
                        "E1001",
                        TrustedErrorKind::ParseError,
                        Some(line_no),
                        "syntax: `ret` or `ret <val>`",
                        "return at most one operand",
                    ));
                }
            };
            *pos += 1;
            stmts.push(TrustedStmt::Return { line: line_no, val });
            continue;
        }

        if head == "var" {
            if toks.len() != 4 || toks[2] != "=" {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `var %name:<type> = <init>`",
                    "example: `var %acc:u64 = 0`",
                ));
            }
            let (reg_s, ty_s) = toks[1].split_once(':').ok_or_else(|| {
                TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    format!("`var` binding `{}` must specify `%reg:<type>`", toks[1]),
                    "example: `var %acc:u64 = 0`",
                )
            })?;
            if !is_valid_reg_token(reg_s) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    format!("invalid register `{reg_s}`"),
                    "registers start with `%`",
                ));
            }
            let ty = parse_trusted_type(ty_s, line_no, known_structs)?;
            *pos += 1;
            stmts.push(TrustedStmt::Var {
                line: line_no,
                reg: reg_s.to_string(),
                ty,
                init: parse_operand(toks[3]),
            });
            continue;
        }

        if head == "set" {
            if toks.len() != 4 || toks[2] != "=" || !is_valid_reg_token(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `set %var = <val>`",
                    "example: `set %acc = %next`",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::Set {
                line: line_no,
                reg: toks[1].to_string(),
                val: parse_operand(toks[3]),
            });
            continue;
        }

        if head == "st" {
            if toks.len() != 4 || !is_valid_reg_token(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `st %slice <idx> <val>`",
                    "example: `st %buf %i %v`",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::SliceStore {
                line: line_no,
                slice_reg: toks[1].to_string(),
                index: parse_operand(toks[2]),
                val: parse_operand(toks[3]),
            });
            continue;
        }

        if head == "ptr_field_set" {
            if toks.len() != 4 || !is_valid_reg_token(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `ptr_field_set %ptr <field.path> <val>`",
                    "example: `ptr_field_set %pkt flags 7`",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::PtrFieldSet {
                line: line_no,
                ptr_reg: toks[1].to_string(),
                path: toks[2].to_string(),
                val: parse_operand(toks[3]),
            });
            continue;
        }

        if head == "ptr_st" {
            if toks.len() != 4 || !is_valid_reg_token(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `ptr_st %ptr <idx> <val>`",
                    "example: `ptr_st %p 0 %val`",
                ));
            }
            *pos += 1;
            stmts.push(TrustedStmt::PtrStore {
                line: line_no,
                ptr_reg: toks[1].to_string(),
                index: parse_operand(toks[2]),
                val: parse_operand(toks[3]),
            });
            continue;
        }

        if head == "volatile_st" {
            if toks.len() != 5 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::MmioError,
                    Some(line_no),
                    "syntax: `volatile_st <T> %base <byte_offset> <val>`",
                    "example: `volatile_st u32 %mmio 4 %cmd`",
                ));
            }
            let ty = parse_mmio_scalar_type(toks[1], line_no)?;
            *pos += 1;
            stmts.push(TrustedStmt::VolatileSt {
                line: line_no,
                ty,
                base: parse_operand(toks[2]),
                byte_offset: parse_operand(toks[3]),
                val: parse_operand(toks[4]),
            });
            continue;
        }

        if head == "volatile_ld" {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::MmioError,
                Some(line_no),
                "`volatile_ld` must bind its loaded value to an SSA register",
                "syntax: `%r:<T> = volatile_ld <T> %base <byte_offset>`",
            ));
        }

        if head == "call" {
            if toks.len() < 2 || !is_valid_ident(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    "syntax: `call <fn_name> [args...]`",
                    "provide a valid function name",
                ));
            }
            let args = toks[2..].iter().map(|t| parse_operand(t)).collect();
            *pos += 1;
            stmts.push(TrustedStmt::CallVoid {
                line: line_no,
                callee: toks[1].to_string(),
                args,
            });
            continue;
        }

        if head == "extern_call" {
            if toks.len() < 2 || !is_valid_ident(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line_no),
                    "syntax: `extern_call <sym> [args...]`",
                    "provide a declared `extern \"C\"` symbol name",
                ));
            }
            let args = toks[2..].iter().map(|t| parse_operand(t)).collect();
            *pos += 1;
            stmts.push(TrustedStmt::ExternCallVoid {
                line: line_no,
                callee: toks[1].to_string(),
                args,
            });
            continue;
        }

        if head == "cb_call" {
            if toks.len() < 2 || !is_valid_reg_token(toks[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line_no),
                    "syntax: `cb_call %cb [args...]`",
                    "provide a callback register of type `cb<(...) -> void>`",
                ));
            }
            let args = toks[2..].iter().map(|t| parse_operand(t)).collect();
            *pos += 1;
            stmts.push(TrustedStmt::CbCallVoid {
                line: line_no,
                cb_reg: toks[1].to_string(),
                args,
            });
            continue;
        }

        if head == "asm" {
            let asm_stmt = parse_asm_stmt(line_no, toks, known_structs)?;
            *pos += 1;
            stmts.push(TrustedStmt::Asm(asm_stmt));
            continue;
        }

        // SSA let binding: `%dst:<ty> = <rhs...>`
        if toks.len() >= 3 && toks[1] == "=" {
            let (reg_s, ty_s) = toks[0].split_once(':').ok_or_else(|| {
                TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    format!(
                        "SSA binding `{}` must declare explicit type `%reg:<type>`",
                        toks[0]
                    ),
                    "example: `%r:u64 = add %a %b`",
                )
            })?;
            if !is_valid_reg_token(reg_s) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line_no),
                    format!("invalid SSA register `{reg_s}`"),
                    "registers start with `%`",
                ));
            }
            let ty = parse_trusted_type(ty_s, line_no, known_structs)?;
            let rhs = parse_rhs(line_no, &toks[2..], known_structs)?;
            *pos += 1;
            stmts.push(TrustedStmt::Let {
                line: line_no,
                reg: reg_s.to_string(),
                ty,
                rhs,
            });
            continue;
        }

        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line_no),
            format!("unrecognized statement `{}`", toks.join(" ")),
            "check `!N2 trusted` statement syntax",
        ));
    }
    Ok(stmts)
}

fn parse_mmio_scalar_type(tok: &str, line: usize) -> Result<ScalarType, TrustedError> {
    let s = ScalarType::parse(tok).ok_or_else(|| {
        TrustedError::other(
            "E2001",
            TrustedErrorKind::MmioError,
            Some(line),
            format!("invalid MMIO register type `{tok}`"),
            "MMIO `volatile_ld`/`volatile_st` supports `u8`, `u16`, `u32`, `u64`, `i32`, `i64`",
        )
    })?;
    if !TrustedType::is_mmio_scalar(s) {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::MmioError,
            Some(line),
            format!("unsupported MMIO access width `{tok}`"),
            "MMIO `volatile_ld`/`volatile_st` supports only `u8`, `u16`, `u32`, `u64`, `i32`, `i64`",
        ));
    }
    Ok(s)
}

fn parse_rhs(
    line: usize,
    rhs: &[&str],
    known_structs: &HashSet<String>,
) -> Result<TrustedRhs, TrustedError> {
    if rhs.is_empty() {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line),
            "empty right-hand side in assignment",
            "provide an expression after `=`",
        ));
    }
    let op = rhs[0];
    if rhs.len() == 1 {
        return Ok(TrustedRhs::Const(parse_operand(op)));
    }
    match op {
        "const" if rhs.len() == 2 => Ok(TrustedRhs::Const(parse_operand(rhs[1]))),
        "add" | "sub" | "mul" | "div" | "rem" | "and" | "or" | "xor" | "shl" | "shr" | "min"
        | "max" => {
            if rhs.len() != 3 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    format!("binary op `{op}` requires 2 operands"),
                    format!("syntax: `{op} <a> <b>`"),
                ));
            }
            Ok(TrustedRhs::BinOp(
                op.to_string(),
                parse_operand(rhs[1]),
                parse_operand(rhs[2]),
            ))
        }
        "neg" | "not" | "abs" => {
            if rhs.len() != 2 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    format!("unary op `{op}` requires 1 operand"),
                    format!("syntax: `{op} <x>`"),
                ));
            }
            Ok(TrustedRhs::UnaryOp(op.to_string(), parse_operand(rhs[1])))
        }
        "eq" | "ne" | "lt" | "le" | "gt" | "ge" => {
            if rhs.len() != 3 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    format!("comparison `{op}` requires 2 operands"),
                    format!("syntax: `{op} <a> <b>`"),
                ));
            }
            Ok(TrustedRhs::Cmp(
                op.to_string(),
                parse_operand(rhs[1]),
                parse_operand(rhs[2]),
            ))
        }
        "sel" => {
            if rhs.len() != 4 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    "`sel` requires 3 operands: `sel <cond> <then_val> <else_val>`",
                    "example: `%r:i32 = sel %c %a %b`",
                ));
            }
            Ok(TrustedRhs::Sel(
                parse_operand(rhs[1]),
                parse_operand(rhs[2]),
                parse_operand(rhs[3]),
            ))
        }
        "cast" => {
            if rhs.len() != 3 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    "syntax: `cast <ScalarType> <operand>`",
                    "example: `%x:u64 = cast u64 %y`",
                ));
            }
            let target = ScalarType::parse(rhs[1]).ok_or_else(|| {
                TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    format!("invalid scalar cast target `{}`", rhs[1]),
                    "use a valid scalar type (`u8`..`u64`, `i8`..`i64`, `usize`, `f32`, `f64`, `bool`)",
                )
            })?;
            Ok(TrustedRhs::Cast(target, parse_operand(rhs[2])))
        }
        "len" => {
            if rhs.len() != 2 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    "syntax: `len %slice`",
                    "pass a slice register",
                ));
            }
            Ok(TrustedRhs::Len(rhs[1].to_string()))
        }
        "slice_as_ptr" => {
            if rhs.len() != 2 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `slice_as_ptr %slice`",
                    "pass a `ro<T>` or `mut<T>` slice register",
                ));
            }
            Ok(TrustedRhs::SliceAsPtr(rhs[1].to_string()))
        }
        "ld" => {
            if rhs.len() != 3 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    "syntax: `ld %slice <idx>`",
                    "example: `%b:u8 = ld %s %i`",
                ));
            }
            Ok(TrustedRhs::SliceLoad(
                rhs[1].to_string(),
                parse_operand(rhs[2]),
            ))
        }
        "struct_make" => {
            if rhs.len() < 3 || !is_valid_ident(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "syntax: `struct_make <StructName> <field_vals...>`",
                    "provide struct name and one operand per field",
                ));
            }
            let args = rhs[2..].iter().map(|t| parse_operand(t)).collect();
            Ok(TrustedRhs::StructMake(rhs[1].to_string(), args))
        }
        "arr_make" => {
            if rhs.len() < 3 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "syntax: `arr_make <[T; N]> <elem_vals...>`",
                    "provide fixed array type and N element operands",
                ));
            }
            let ty = parse_trusted_type(rhs[1], line, known_structs)?;
            let args = rhs[2..].iter().map(|t| parse_operand(t)).collect();
            Ok(TrustedRhs::ArrMake(ty, args))
        }
        "zero_val" => {
            if rhs.len() != 2 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    "syntax: `zero_val <Type>`",
                    "example: `%z:Packet = zero_val Packet`",
                ));
            }
            let ty = parse_trusted_type(rhs[1], line, known_structs)?;
            Ok(TrustedRhs::ZeroVal(ty))
        }
        "field_get" => {
            if rhs.len() != 3 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "syntax: `field_get %struct <field.path>`",
                    "example: `%v:u32 = field_get %hdr magic`",
                ));
            }
            Ok(TrustedRhs::FieldGet(rhs[1].to_string(), rhs[2].to_string()))
        }
        "field_set" => {
            if rhs.len() != 4 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "syntax: `field_set %struct <field.path> <val>`",
                    "example: `%hdr2:Hdr = field_set %hdr magic 42`",
                ));
            }
            Ok(TrustedRhs::FieldSet(
                rhs[1].to_string(),
                rhs[2].to_string(),
                parse_operand(rhs[3]),
            ))
        }
        "addr_of" => {
            if rhs.len() != 2 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `addr_of %local`",
                    "pass a local register or `var` to obtain its C pointer",
                ));
            }
            Ok(TrustedRhs::AddrOf(rhs[1].to_string()))
        }
        "ptr_field_get" => {
            if rhs.len() != 3 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "syntax: `ptr_field_get %ptr <field.path>`",
                    "example: `%m:u32 = ptr_field_get %pkt magic`",
                ));
            }
            Ok(TrustedRhs::PtrFieldGet(
                rhs[1].to_string(),
                rhs[2].to_string(),
            ))
        }
        "ptr_ld" => {
            if rhs.len() != 3 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `ptr_ld %ptr <idx>`",
                    "example: `%v:u32 = ptr_ld %p 0`",
                ));
            }
            Ok(TrustedRhs::PtrLoad(
                rhs[1].to_string(),
                parse_operand(rhs[2]),
            ))
        }
        "ptr_add" => {
            if rhs.len() != 3 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `ptr_add %ptr <elem_count>`",
                    "example: `%p2:ptr<u32> = ptr_add %p 1`",
                ));
            }
            Ok(TrustedRhs::PtrAdd(
                rhs[1].to_string(),
                parse_operand(rhs[2]),
            ))
        }
        "ptr_byte_add" => {
            if rhs.len() != 3 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `ptr_byte_add %ptr <byte_offset>`",
                    "example: `%p2:ptr<u8> = ptr_byte_add %p 16`",
                ));
            }
            Ok(TrustedRhs::PtrByteAdd(
                rhs[1].to_string(),
                parse_operand(rhs[2]),
            ))
        }
        "ptr_cast" => {
            if rhs.len() != 3 || !is_valid_reg_token(rhs[2]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `ptr_cast <TargetPtrType> %ptr`",
                    "example: `%vp:const_ptr<void> = ptr_cast const_ptr<void> %p`",
                ));
            }
            let ty = parse_trusted_type(rhs[1], line, known_structs)?;
            Ok(TrustedRhs::PtrCast(ty, rhs[2].to_string()))
        }
        "ptr_null" => {
            if rhs.len() != 2 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `ptr_null <PtrType>`",
                    "example: `%n:ptr<u8> = ptr_null ptr<u8>`",
                ));
            }
            let ty = parse_trusted_type(rhs[1], line, known_structs)?;
            Ok(TrustedRhs::PtrNull(ty))
        }
        "ptr_is_null" => {
            if rhs.len() != 2 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `ptr_is_null %ptr`",
                    "pass a pointer register",
                ));
            }
            Ok(TrustedRhs::PtrIsNull(rhs[1].to_string()))
        }
        "sizeof" => {
            if rhs.len() != 2 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "syntax: `sizeof <CType>`",
                    "example: `%s:usize = sizeof Packet`",
                ));
            }
            let ty = parse_trusted_type(rhs[1], line, known_structs)?;
            Ok(TrustedRhs::SizeOf(ty))
        }
        "alignof" => {
            if rhs.len() != 2 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    "syntax: `alignof <CType>`",
                    "example: `%a:usize = alignof Packet`",
                ));
            }
            let ty = parse_trusted_type(rhs[1], line, known_structs)?;
            Ok(TrustedRhs::AlignOf(ty))
        }
        "call" => {
            if rhs.len() < 2 || !is_valid_ident(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::ParseError,
                    Some(line),
                    "syntax: `call <local_fn> [args...]`",
                    "provide a local function identifier",
                ));
            }
            let args = rhs[2..].iter().map(|t| parse_operand(t)).collect();
            Ok(TrustedRhs::Call(rhs[1].to_string(), args))
        }
        "extern_call" => {
            if rhs.len() < 2 || !is_valid_ident(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `extern_call <sym> [args...]`",
                    "provide a declared `extern \"C\"` symbol name",
                ));
            }
            let args = rhs[2..].iter().map(|t| parse_operand(t)).collect();
            Ok(TrustedRhs::ExternCall(rhs[1].to_string(), args))
        }
        "fn_ptr" => {
            if rhs.len() != 2 || !is_valid_ident(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `fn_ptr <local_fn>`",
                    "provide a local trusted function name",
                ));
            }
            Ok(TrustedRhs::FnPtr(rhs[1].to_string()))
        }
        "cb_call" => {
            if rhs.len() < 2 || !is_valid_reg_token(rhs[1]) {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    "syntax: `cb_call %cb [args...]`",
                    "provide a callback register of type `cb<(...) -> Ret>`",
                ));
            }
            let args = rhs[2..].iter().map(|t| parse_operand(t)).collect();
            Ok(TrustedRhs::CbCall(rhs[1].to_string(), args))
        }
        "volatile_ld" => {
            if rhs.len() != 4 {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::MmioError,
                    Some(line),
                    "syntax: `%dst:<T> = volatile_ld <T> %base <byte_offset>`",
                    "example: `%status:u32 = volatile_ld u32 %mmio 0`",
                ));
            }
            let ty = parse_mmio_scalar_type(rhs[1], line)?;
            Ok(TrustedRhs::VolatileLd {
                ty,
                base: parse_operand(rhs[2]),
                byte_offset: parse_operand(rhs[3]),
            })
        }
        _ => Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(line),
            format!("unrecognized expression `{}`", rhs.join(" ")),
            "check `!N2 trusted` expression syntax",
        )),
    }
}

fn parse_asm_stmt(
    line: usize,
    toks: &[&str],
    known_structs: &HashSet<String>,
) -> Result<AsmStmt, TrustedError> {
    // Syntax:
    //   asm "<template>" [out(%r:u64 = "=r", ...)] [in(%a = "r", ...)] [clobber("cc", "memory")]
    if toks.len() < 2 {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::AsmError,
            Some(line),
            "invalid `asm` statement: missing assembly template string",
            "syntax: `asm \"<template>\" [out(...)] [in(...)] [clobber(...)]`",
        ));
    }
    let template = unquote_string_literal(toks[1], line)?;
    let mut outputs: Vec<AsmOutputSpec> = Vec::new();
    let mut inputs: Vec<AsmInputSpec> = Vec::new();
    let mut clobbers: Vec<String> = Vec::new();
    let mut seen_out = false;
    let mut seen_in = false;
    let mut seen_clobber = false;

    for &clause in &toks[2..] {
        if let Some(inner) = clause
            .strip_prefix("out(")
            .and_then(|s| s.strip_suffix(')'))
        {
            if seen_out {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::AsmError,
                    Some(line),
                    "duplicate `out(...)` clause on `asm` statement",
                    "combine multiple outputs in a single `out(%a:u32 = \"=a\", %d:u32 = \"=d\")`",
                ));
            }
            seen_out = true;
            if !inner.trim().is_empty() {
                for item in split_top_level_commas(inner) {
                    let (lhs, rhs) = item.split_once('=').ok_or_else(|| {
                        TrustedError::other(
                            "E1001",
                            TrustedErrorKind::AsmError,
                            Some(line),
                            format!("malformed `asm` output `{item}` (expected `%reg:<ty> = \"=constraint\"`)"),
                            "example: `out(%r:u64 = \"=r\")`",
                        )
                    })?;
                    let (reg_s, ty_s) = lhs.trim().split_once(':').ok_or_else(|| {
                        TrustedError::other(
                            "E1001",
                            TrustedErrorKind::AsmError,
                            Some(line),
                            format!("`asm` output `{}` must specify `%reg:<type>`", lhs.trim()),
                            "example: `%r:u64 = \"=r\"`",
                        )
                    })?;
                    if !is_valid_reg_token(reg_s) {
                        return Err(TrustedError::other(
                            "E1001",
                            TrustedErrorKind::AsmError,
                            Some(line),
                            format!("invalid `asm` output register `{reg_s}`"),
                            "registers start with `%`",
                        ));
                    }
                    let ty = parse_trusted_type(ty_s, line, known_structs)?;
                    let constraint = unquote_string_literal(rhs.trim(), line)?;
                    outputs.push(AsmOutputSpec {
                        reg: reg_s.to_string(),
                        ty,
                        constraint,
                    });
                }
            }
        } else if let Some(inner) = clause.strip_prefix("in(").and_then(|s| s.strip_suffix(')')) {
            if seen_in {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::AsmError,
                    Some(line),
                    "duplicate `in(...)` clause on `asm` statement",
                    "combine multiple inputs in a single `in(%a = \"r\", %b = \"r\")`",
                ));
            }
            seen_in = true;
            if !inner.trim().is_empty() {
                for item in split_top_level_commas(inner) {
                    let (lhs, rhs) = item.split_once('=').ok_or_else(|| {
                        TrustedError::other(
                            "E1001",
                            TrustedErrorKind::AsmError,
                            Some(line),
                            format!(
                                "malformed `asm` input `{item}` (expected `%reg = \"constraint\"`)"
                            ),
                            "example: `in(%a = \"r\")`",
                        )
                    })?;
                    let op = parse_operand(lhs.trim());
                    let constraint = unquote_string_literal(rhs.trim(), line)?;
                    inputs.push(AsmInputSpec {
                        operand: op,
                        constraint,
                    });
                }
            }
        } else if let Some(inner) = clause
            .strip_prefix("clobber(")
            .and_then(|s| s.strip_suffix(')'))
        {
            if seen_clobber {
                return Err(TrustedError::other(
                    "E1001",
                    TrustedErrorKind::AsmError,
                    Some(line),
                    "duplicate `clobber(...)` clause on `asm` statement",
                    "combine clobbers in a single `clobber(\"cc\", \"memory\")`",
                ));
            }
            seen_clobber = true;
            if !inner.trim().is_empty() {
                for item in split_top_level_commas(inner) {
                    let clob = unquote_string_literal(item.trim(), line)?;
                    clobbers.push(clob);
                }
            }
        } else {
            return Err(TrustedError::other(
                "E1001",
                TrustedErrorKind::AsmError,
                Some(line),
                format!("unexpected `asm` clause `{clause}`"),
                "valid clauses are `out(...)`, `in(...)`, and `clobber(...)`",
            ));
        }
    }

    Ok(AsmStmt {
        line,
        template,
        outputs,
        inputs,
        clobbers,
    })
}

// ===========================================================================
// Audit Certificate Types & Verification Engine
// ===========================================================================

/// Audited `extern "C"` import entry recorded in [`TrustedAuditCertificate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternImportAudit {
    pub name: String,
    pub link_symbol: String,
    pub params: Vec<String>,
    pub ret_type: String,
    pub line: usize,
    pub call_sites: Vec<(String, usize)>,
}

/// Audited hardware MMIO access site (`volatile_ld` / `volatile_st`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MmioAccessAudit {
    pub func: String,
    pub line: usize,
    pub is_store: bool,
    pub access_type: String,
    pub align_bytes: usize,
    pub const_byte_offset: Option<u64>,
    pub statically_aligned: bool,
}

/// Audited structured inline `asm` block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmBlockAudit {
    pub func: String,
    pub line: usize,
    pub template: String,
    pub outputs: Vec<(String, String, String)>,
    pub inputs: Vec<(String, String)>,
    pub clobbers: Vec<String>,
}

/// Explicit human/machine-auditable safety proof obligation discharged at the `trusted` boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofObligation {
    pub id: String,
    pub category: String,
    pub func: Option<String>,
    pub line: usize,
    pub description: String,
}

/// Complete machine-auditable certificate emitted for every verified `!N2 trusted` PAL module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedAuditCertificate {
    pub module_name: String,
    pub target: AbiTarget,
    pub blake3_hex: String,
    pub rationale: Option<String>,
    pub declared_capabilities: Vec<TrustedCapability>,
    pub used_capabilities: Vec<TrustedCapability>,
    pub policy_mode: String,
    pub auditor: Option<String>,
    pub functions: Vec<String>,
    pub repr_c_layouts: Vec<ReprCLayout>,
    pub extern_imports: Vec<ExternImportAudit>,
    pub callback_sites: Vec<(String, usize, String)>,
    pub mmio_accesses: Vec<MmioAccessAudit>,
    pub asm_blocks: Vec<AsmBlockAudit>,
    pub proof_obligations: Vec<ProofObligation>,
}

/// Verified `trusted` PAL module ready for C11/LLVM native lowering and `noesis lens` auditing.
#[derive(Debug, Clone)]
pub struct VerifiedTrustedModule {
    module: TrustedModule,
    layouts: BTreeMap<String, ReprCLayout>,
    struct_order: Vec<String>,
    pub certificate: TrustedAuditCertificate,
}

impl VerifiedTrustedModule {
    pub fn layout_of(&self, struct_name: &str) -> Option<&ReprCLayout> {
        self.layouts.get(struct_name)
    }

    pub fn layouts(&self) -> &BTreeMap<String, ReprCLayout> {
        &self.layouts
    }
}

#[derive(Debug, Clone)]
struct VarBinding {
    ty: TrustedType,
    is_mut: bool,
    const_u64: Option<u64>,
}

struct VerifyCtx<'a> {
    module_name: &'a str,
    target: AbiTarget,
    declared_caps: &'a BTreeSet<TrustedCapability>,
    structs: &'a BTreeMap<String, ReprCStructDef>,
    layouts: &'a BTreeMap<String, ReprCLayout>,
    extern_fns: &'a BTreeMap<String, ExternFnDecl>,
    fn_sigs: &'a HashMap<String, (Vec<TrustedType>, TrustedType)>,
    used_caps: BTreeSet<TrustedCapability>,
    extern_calls: BTreeMap<String, Vec<(String, usize)>>,
    callback_sites: Vec<(String, usize, String)>,
    mmio_accesses: Vec<MmioAccessAudit>,
    asm_blocks: Vec<AsmBlockAudit>,
    obligations: Vec<ProofObligation>,
    obligation_seq: usize,
}

impl<'a> VerifyCtx<'a> {
    fn require_cap(
        &mut self,
        cap: TrustedCapability,
        line: usize,
        op_desc: &str,
    ) -> Result<(), TrustedError> {
        if !self.declared_caps.contains(&cap) {
            return Err(TrustedError::capability(
                Some(self.module_name),
                Some(line),
                format!(
                    "primitive `{op_desc}` requires capability `{cap}`, which is not declared in `!N2 trusted [...]` header"
                ),
                format!("add `{cap}` to the `!N2 trusted [...]` capability list and manifest policy"),
            ));
        }
        self.used_caps.insert(cap);
        Ok(())
    }

    fn push_obligation(
        &mut self,
        category: &str,
        func: Option<&str>,
        line: usize,
        description: impl Into<String>,
    ) {
        self.obligation_seq += 1;
        self.obligations.push(ProofObligation {
            id: format!("PO-{:03}", self.obligation_seq),
            category: category.to_string(),
            func: func.map(str::to_string),
            line,
            description: description.into(),
        });
    }

    fn resolve_struct_path(
        &self,
        root_ty: &TrustedType,
        path: &str,
        line: usize,
    ) -> Result<TrustedType, TrustedError> {
        let mut cur = root_ty.clone();
        for seg in path.split('.') {
            if seg.is_empty() {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::ReprCAbiError,
                    Some(line),
                    format!("malformed field path `{path}`"),
                    "use dot-separated field names like `hdr.magic`",
                ));
            }
            match cur {
                TrustedType::Struct(sname) => {
                    let sdef = self.structs.get(&sname).ok_or_else(|| {
                        TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ReprCAbiError,
                            Some(line),
                            format!("unknown `repr(C)` struct `{sname}`"),
                            "declare struct before accessing fields",
                        )
                    })?;
                    let (_, _, fty) = sdef
                        .fields
                        .iter()
                        .find(|(_, fname, _)| fname == seg)
                        .ok_or_else(|| {
                            TrustedError::other(
                                "E2001",
                                TrustedErrorKind::ReprCAbiError,
                                Some(line),
                                format!("`repr(C) struct {sname}` has no field `{seg}`"),
                                "check struct field spelling",
                            )
                        })?;
                    cur = fty.clone();
                }
                TrustedType::Array(elem, len) => {
                    let idx = seg.parse::<usize>().map_err(|_| {
                        TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ReprCAbiError,
                            Some(line),
                            format!("cannot access named field `{seg}` on fixed array"),
                            "index fixed arrays with a constant integer segment like `arr.0`",
                        )
                    })?;
                    if idx >= len {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ReprCAbiError,
                            Some(line),
                            format!("static array index `{idx}` out of bounds for length `{len}`"),
                            format!("use an index in `0..{len}`"),
                        ));
                    }
                    cur = *elem;
                }
                other => {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "cannot access field `{seg}` on non-composite type `{}`",
                            other.display_name()
                        ),
                        "field paths require a `repr(C)` struct or fixed array",
                    ));
                }
            }
        }
        Ok(cur)
    }

    fn verify_fn(&mut self, f: &TrustedFn) -> Result<(), TrustedError> {
        let mut scopes: Vec<HashMap<String, VarBinding>> = vec![HashMap::new()];
        for (reg, ty) in &f.params {
            if matches!(ty, TrustedType::Callback { .. }) {
                self.require_cap(TrustedCapability::Ffi, f.line, "cb<...>")?;
            } else if matches!(ty, TrustedType::Struct(_)) {
                self.require_cap(TrustedCapability::Ffi, f.line, "repr(C) struct param")?;
            }
            scopes[0].insert(
                reg.clone(),
                VarBinding {
                    ty: ty.clone(),
                    is_mut: false,
                    const_u64: None,
                },
            );
        }
        if matches!(f.ret_type, TrustedType::Callback { .. }) {
            self.require_cap(TrustedCapability::Ffi, f.line, "cb<...>")?;
        } else if matches!(f.ret_type, TrustedType::Struct(_)) {
            self.require_cap(TrustedCapability::Ffi, f.line, "repr(C) struct return")?;
        }
        self.verify_stmts(&f.name, &f.ret_type, &f.body, &mut scopes, 0)
    }

    fn lookup_reg<'b>(
        scopes: &'b [HashMap<String, VarBinding>],
        reg: &str,
    ) -> Option<&'b VarBinding> {
        scopes.iter().rev().find_map(|s| s.get(reg))
    }

    fn reg_exists_any(scopes: &[HashMap<String, VarBinding>], reg: &str) -> bool {
        scopes.iter().any(|s| s.contains_key(reg))
    }

    fn parse_nonneg_u64_lit(tok: &str) -> Option<u64> {
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).ok()
        } else {
            tok.parse::<u64>().ok()
        }
    }

    fn eval_const_u64(scopes: &[HashMap<String, VarBinding>], op: &TrustedOperand) -> Option<u64> {
        match op {
            TrustedOperand::Literal(s) => Self::parse_nonneg_u64_lit(s),
            TrustedOperand::Reg(r) => Self::lookup_reg(scopes, r).and_then(|b| b.const_u64),
        }
    }

    fn types_compatible(expected: &TrustedType, actual: &TrustedType) -> bool {
        if expected == actual {
            return true;
        }
        // Safe const-qualification widening: `ptr<T>` -> `const_ptr<T>`
        match (expected, actual) {
            (TrustedType::ConstPtr(e), TrustedType::Ptr(a)) => e == a,
            _ => false,
        }
    }

    fn check_operand(
        &self,
        scopes: &[HashMap<String, VarBinding>],
        op: &TrustedOperand,
        expected: &TrustedType,
        line: usize,
        context: &str,
    ) -> Result<(), TrustedError> {
        match op {
            TrustedOperand::Reg(r) => {
                let binding = Self::lookup_reg(scopes, r).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("undefined register `{r}` in {context}"),
                        "define every SSA register before use",
                    )
                })?;
                if !Self::types_compatible(expected, &binding.ty) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "type mismatch in {context}: expected `{}`, got `{r}:{}`",
                            expected.display_name(),
                            binding.ty.display_name()
                        ),
                        "ensure operand types match explicitly",
                    ));
                }
                Ok(())
            }
            TrustedOperand::Literal(lit) => match expected {
                TrustedType::Scalar(s) => validate_literal_for_scalar(lit, *s).map_err(|msg| {
                    TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("invalid literal in {context}: {msg}"),
                        "use a literal matching the expected scalar type",
                    )
                }),
                _ => Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::FfiAbiError,
                    Some(line),
                    format!(
                        "literal `{lit}` cannot be used where `{}` is expected in {context}",
                        expected.display_name()
                    ),
                    "pass a typed register of the expected type",
                )),
            },
        }
    }

    fn infer_operand_type(
        &self,
        scopes: &[HashMap<String, VarBinding>],
        op: &TrustedOperand,
        line: usize,
    ) -> Result<Option<TrustedType>, TrustedError> {
        match op {
            TrustedOperand::Reg(r) => {
                let b = Self::lookup_reg(scopes, r).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("undefined register `{r}`"),
                        "define register before use",
                    )
                })?;
                Ok(Some(b.ty.clone()))
            }
            TrustedOperand::Literal(_) => Ok(None),
        }
    }

    fn check_mmio_base_and_offset(
        &self,
        scopes: &[HashMap<String, VarBinding>],
        base: &TrustedOperand,
        byte_offset: &TrustedOperand,
        access_ty: ScalarType,
        is_store: bool,
        line: usize,
    ) -> Result<(Option<u64>, usize), TrustedError> {
        let base_ty = match base {
            TrustedOperand::Reg(r) => {
                let b = Self::lookup_reg(scopes, r).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::MmioError,
                        Some(line),
                        format!("undefined MMIO base register `{r}`"),
                        "pass a pointer (`ptr<T>`) or `usize`/`u64` MMIO base address",
                    )
                })?;
                b.ty.clone()
            }
            TrustedOperand::Literal(lit) => {
                if Self::parse_nonneg_u64_lit(lit).is_none() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::MmioError,
                        Some(line),
                        format!("invalid MMIO base address literal `{lit}`"),
                        "use a non-negative integer MMIO address or pointer register",
                    ));
                }
                TrustedType::Scalar(ScalarType::Usize)
            }
        };

        match &base_ty {
            TrustedType::Ptr(_) => {}
            TrustedType::ConstPtr(_) => {
                if is_store {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::MmioError,
                        Some(line),
                        format!(
                            "`volatile_st` cannot write through read-only `{}`",
                            base_ty.display_name()
                        ),
                        "use a mutable `ptr<T>` or physical address for `volatile_st`",
                    ));
                }
            }
            TrustedType::Scalar(ScalarType::Usize | ScalarType::U64) => {}
            other => {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::MmioError,
                    Some(line),
                    format!(
                        "invalid MMIO base type `{}` (expected `ptr<T>`, `const_ptr<T>`, `usize`, or `u64`)",
                        other.display_name()
                    ),
                    "pass a pointer or 64-bit integer MMIO base address",
                ));
            }
        }

        // Validate offset type (must be non-negative literal or unsigned integer register).
        match byte_offset {
            TrustedOperand::Literal(lit) => {
                if Self::parse_nonneg_u64_lit(lit).is_none() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::MmioError,
                        Some(line),
                        format!(
                            "invalid MMIO byte offset `{lit}` (must be a non-negative integer)"
                        ),
                        "use a non-negative aligned byte offset like `0`, `4`, `8`, or `0x10`",
                    ));
                }
            }
            TrustedOperand::Reg(r) => {
                let b = Self::lookup_reg(scopes, r).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::MmioError,
                        Some(line),
                        format!("undefined MMIO offset register `{r}`"),
                        "define the byte-offset register before use",
                    )
                })?;
                if !matches!(
                    b.ty,
                    TrustedType::Scalar(ScalarType::Usize | ScalarType::U64 | ScalarType::U32)
                ) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::MmioError,
                        Some(line),
                        format!(
                            "MMIO byte offset `{r}` has type `{}` (expected `usize`, `u64`, or `u32`)",
                            b.ty.display_name()
                        ),
                        "cast the byte offset to `usize`",
                    ));
                }
            }
        }

        let (_, align) = scalar_c_abi_size_align(access_ty, self.target).unwrap();
        let const_off = Self::eval_const_u64(scopes, byte_offset);
        if let Some(off) = const_off {
            if off % (align as u64) != 0 {
                let op_name = if is_store {
                    "volatile_st"
                } else {
                    "volatile_ld"
                };
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::MmioError,
                    Some(line),
                    format!(
                        "misaligned MMIO access: `{op_name} {}` requires {align}-byte alignment, got constant byte offset {off}",
                        access_ty.name()
                    ),
                    format!("align the byte offset to a multiple of {align} bytes"),
                ));
            }
        }
        Ok((const_off, align))
    }

    fn verify_asm(
        &mut self,
        fn_name: &str,
        asm: &AsmStmt,
        scopes: &mut [HashMap<String, VarBinding>],
    ) -> Result<(), TrustedError> {
        self.require_cap(TrustedCapability::Asm, asm.line, "asm")?;

        if asm.template.trim().is_empty() && asm.clobbers.is_empty() {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::AsmError,
                Some(asm.line),
                "empty `asm` template requires at least one clobber (e.g. `clobber(\"memory\")`)",
                "provide a target instruction like `asm \"nop\"` or a barrier like `asm \"\" clobber(\"memory\")`",
            ));
        }

        // Check balanced delimiters in template.
        let mut paren = 0i32;
        let mut bracket = 0i32;
        for ch in asm.template.chars() {
            match ch {
                '(' => paren += 1,
                ')' => {
                    paren -= 1;
                    if paren < 0 {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::AsmError,
                            Some(asm.line),
                            "unbalanced `)` in `asm` template",
                            "balance parentheses in assembly operand syntax",
                        ));
                    }
                }
                '[' => bracket += 1,
                ']' => {
                    bracket -= 1;
                    if bracket < 0 {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::AsmError,
                            Some(asm.line),
                            "unbalanced `]` in `asm` template",
                            "balance square brackets in assembly memory operands",
                        ));
                    }
                }
                _ => {}
            }
        }
        if paren != 0 || bracket != 0 {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::AsmError,
                Some(asm.line),
                "unbalanced delimiters (`()` or `[]`) in `asm` template",
                "ensure every opened delimiter is closed",
            ));
        }

        // Validate inputs first (must already be defined before binding new outputs!).
        let num_outputs = asm.outputs.len();
        let mut audit_inputs = Vec::with_capacity(asm.inputs.len());
        for inp in &asm.inputs {
            validate_asm_input_constraint(&inp.constraint, num_outputs, asm.line)?;
            match &inp.operand {
                TrustedOperand::Reg(r) => {
                    let b = Self::lookup_reg(scopes, r).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::AsmError,
                            Some(asm.line),
                            format!("undefined `asm` input register `{r}`"),
                            "define input registers before passing them to `asm in(...)`",
                        )
                    })?;
                    if !matches!(
                        b.ty,
                        TrustedType::Scalar(_) | TrustedType::Ptr(_) | TrustedType::ConstPtr(_)
                    ) {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::AsmError,
                            Some(asm.line),
                            format!(
                                "`asm` input `{r}` has non-register type `{}`",
                                b.ty.display_name()
                            ),
                            "`asm` inputs must be scalars or pointers",
                        ));
                    }
                    audit_inputs.push((r.clone(), inp.constraint.clone()));
                }
                TrustedOperand::Literal(lit) => {
                    if lit.parse::<i128>().is_err()
                        && lit
                            .strip_prefix("0x")
                            .or_else(|| lit.strip_prefix("0X"))
                            .and_then(|h| i128::from_str_radix(h, 16).ok())
                            .is_none()
                    {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::AsmError,
                            Some(asm.line),
                            format!("invalid `asm` input immediate `{lit}`"),
                            "use an integer literal or defined register",
                        ));
                    }
                    audit_inputs.push((lit.clone(), inp.constraint.clone()));
                }
            }
        }

        // Validate outputs (fresh SSA registers, scalar/pointer types, valid `=` output constraints).
        let mut seen_out_regs = HashSet::new();
        let mut audit_outputs = Vec::with_capacity(asm.outputs.len());
        for out_spec in &asm.outputs {
            if !seen_out_regs.insert(out_spec.reg.clone())
                || Self::reg_exists_any(scopes, &out_spec.reg)
            {
                return Err(TrustedError::other(
                    "E3003",
                    TrustedErrorKind::AsmError,
                    Some(asm.line),
                    format!(
                        "`asm` output register `{}` is not fresh (already defined in scope)",
                        out_spec.reg
                    ),
                    "bind every `asm` output to a fresh SSA register",
                ));
            }
            if !matches!(
                out_spec.ty,
                TrustedType::Scalar(_) | TrustedType::Ptr(_) | TrustedType::ConstPtr(_)
            ) {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::AsmError,
                    Some(asm.line),
                    format!(
                        "`asm` output `{}:{}` must be a scalar or pointer type",
                        out_spec.reg,
                        out_spec.ty.display_name()
                    ),
                    "use a scalar (`u32`/`u64`/`i64`/...) or `ptr<T>`",
                ));
            }
            validate_asm_output_constraint(&out_spec.constraint, asm.line)?;
            audit_outputs.push((
                out_spec.reg.clone(),
                out_spec.ty.display_name(),
                out_spec.constraint.clone(),
            ));
        }

        // Validate template `%<idx>` operand references against `outputs.len() + inputs.len()`.
        let total_operands = asm.outputs.len() + asm.inputs.len();
        validate_asm_template_operand_refs(&asm.template, total_operands, asm.line)?;

        // Validate clobbers (valid register/special names, no duplicates, no stack/PC corruption).
        let mut seen_clobbers = HashSet::new();
        for clob in &asm.clobbers {
            if !seen_clobbers.insert(clob.as_str()) {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::AsmError,
                    Some(asm.line),
                    format!("duplicate `asm` clobber `\"{clob}\"`"),
                    "list each clobber at most once",
                ));
            }
            validate_asm_clobber(clob, asm.line)?;
        }

        // Bind fresh SSA output registers into the current lexical scope.
        let top = scopes.last_mut().expect("non-empty scope stack");
        for out_spec in &asm.outputs {
            top.insert(
                out_spec.reg.clone(),
                VarBinding {
                    ty: out_spec.ty.clone(),
                    is_mut: false,
                    const_u64: None,
                },
            );
        }

        self.asm_blocks.push(AsmBlockAudit {
            func: fn_name.to_string(),
            line: asm.line,
            template: asm.template.clone(),
            outputs: audit_outputs,
            inputs: audit_inputs,
            clobbers: asm.clobbers.clone(),
        });
        self.push_obligation(
            "asm",
            Some(fn_name),
            asm.line,
            format!(
                "inline `asm \"{}\"` preserves ABI registers/stack outside declared clobbers [{}]",
                asm.template,
                asm.clobbers.join(", ")
            ),
        );
        Ok(())
    }

    fn verify_stmts(
        &mut self,
        fn_name: &str,
        ret_type: &TrustedType,
        stmts: &[TrustedStmt],
        scopes: &mut Vec<HashMap<String, VarBinding>>,
        loop_depth: usize,
    ) -> Result<(), TrustedError> {
        for stmt in stmts {
            match stmt {
                TrustedStmt::Var {
                    line,
                    reg,
                    ty,
                    init,
                } => {
                    if Self::reg_exists_any(scopes, reg) {
                        return Err(TrustedError::other(
                            "E3003",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!("duplicate register `{reg}` in `{fn_name}`"),
                            "use a fresh register name",
                        ));
                    }
                    self.check_operand(scopes, init, ty, *line, "`var` initializer")?;
                    scopes.last_mut().unwrap().insert(
                        reg.clone(),
                        VarBinding {
                            ty: ty.clone(),
                            is_mut: true,
                            const_u64: None,
                        },
                    );
                }
                TrustedStmt::Set { line, reg, val } => {
                    let binding = Self::lookup_reg(scopes, reg).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!("undefined variable `{reg}` in `set`"),
                            "declare mutable variables with `var %name:<ty> = <init>`",
                        )
                    })?;
                    if !binding.is_mut {
                        return Err(TrustedError::other(
                            "E3003",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!("cannot mutate immutable SSA register `{reg}` with `set`"),
                            "declare with `var` if mutation is needed",
                        ));
                    }
                    let expected = binding.ty.clone();
                    self.check_operand(scopes, val, &expected, *line, "`set`")?;
                }
                TrustedStmt::SliceStore {
                    line,
                    slice_reg,
                    index,
                    val,
                } => {
                    let b = Self::lookup_reg(scopes, slice_reg).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!("undefined slice `{slice_reg}`"),
                            "define slice parameter before storing",
                        )
                    })?;
                    let TrustedType::MutSlice(elem) = b.ty else {
                        return Err(TrustedError::other(
                            "E3004",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!(
                                "`st` requires a `mut<T>` slice, got `{}`",
                                b.ty.display_name()
                            ),
                            "use `mut<T>` for mutable slices",
                        ));
                    };
                    self.check_operand(
                        scopes,
                        index,
                        &TrustedType::Scalar(ScalarType::Usize),
                        *line,
                        "`st` index",
                    )?;
                    self.check_operand(
                        scopes,
                        val,
                        &TrustedType::Scalar(elem),
                        *line,
                        "`st` value",
                    )?;
                }
                TrustedStmt::PtrFieldSet {
                    line,
                    ptr_reg,
                    path,
                    val,
                } => {
                    self.require_cap(TrustedCapability::Ffi, *line, "ptr_field_set")?;
                    let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::ReprCAbiError,
                            Some(*line),
                            format!("undefined pointer `{ptr_reg}` in `ptr_field_set`"),
                            "define pointer before use",
                        )
                    })?;
                    let TrustedType::Ptr(inner) = &b.ty else {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ReprCAbiError,
                            Some(*line),
                            format!(
                                "`ptr_field_set` requires mutable `ptr<Struct>`, got `{}`",
                                b.ty.display_name()
                            ),
                            "use `ptr<T>` (not `const_ptr<T>`) for writes",
                        ));
                    };
                    let fty = self.resolve_struct_path(inner, path, *line)?;
                    self.check_operand(scopes, val, &fty, *line, "`ptr_field_set`")?;
                }
                TrustedStmt::PtrStore {
                    line,
                    ptr_reg,
                    index,
                    val,
                } => {
                    let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!("undefined pointer `{ptr_reg}` in `ptr_st`"),
                            "define pointer before use",
                        )
                    })?;
                    let TrustedType::Ptr(inner) = &b.ty else {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!(
                                "`ptr_st` requires mutable `ptr<T>`, got `{}`",
                                b.ty.display_name()
                            ),
                            "use a typed mutable `ptr<T>`",
                        ));
                    };
                    if matches!(**inner, TrustedType::Void) {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            "cannot dereference `ptr<void>` with `ptr_st`",
                            "cast `ptr<void>` to a typed pointer via `ptr_cast` first",
                        ));
                    }
                    let elem_ty = (**inner).clone();
                    self.check_operand(
                        scopes,
                        index,
                        &TrustedType::Scalar(ScalarType::Usize),
                        *line,
                        "`ptr_st` index",
                    )?;
                    self.check_operand(scopes, val, &elem_ty, *line, "`ptr_st` value")?;
                }
                TrustedStmt::CallVoid { line, callee, args } => {
                    let (param_tys, callee_ret) = self.fn_sigs.get(callee).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!("call to undefined local function `{callee}`"),
                            "define the function or use `extern_call` for `extern \"C\"` symbols",
                        )
                    })?;
                    if *callee_ret != TrustedType::Void {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!("standalone `call {callee}` requires a `-> void` function"),
                            "bind non-void return values with `%r:<ty> = call ...`",
                        ));
                    }
                    if args.len() != param_tys.len() {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!(
                                "`call {callee}` expected {} arguments, got {}",
                                param_tys.len(),
                                args.len()
                            ),
                            "match the declared parameter count",
                        ));
                    }
                    for (arg, pty) in args.iter().zip(param_tys.iter()) {
                        self.check_operand(scopes, arg, pty, *line, &format!("`call {callee}`"))?;
                    }
                }
                TrustedStmt::ExternCallVoid { line, callee, args } => {
                    self.require_cap(TrustedCapability::Ffi, *line, "extern_call")?;
                    let decl = self.extern_fns.get(callee).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!("`extern_call` to undeclared foreign symbol `{callee}`"),
                            "declare `extern \"C\" fn <sym> ... -> <ret>` at top level",
                        )
                    })?;
                    if decl.ret_type != TrustedType::Void {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!(
                                "standalone `extern_call {callee}` requires `-> void` return type, got `{}`",
                                decl.ret_type.display_name()
                            ),
                            "bind the return value with `%r:<ty> = extern_call ...`",
                        ));
                    }
                    if args.len() != decl.params.len() {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!(
                                "`extern_call {callee}` expected {} arguments, got {}",
                                decl.params.len(),
                                args.len()
                            ),
                            "match the `extern \"C\"` declaration arity",
                        ));
                    }
                    for (arg, (_, pty)) in args.iter().zip(decl.params.iter()) {
                        self.check_operand(
                            scopes,
                            arg,
                            pty,
                            *line,
                            &format!("`extern_call {callee}`"),
                        )?;
                    }
                    self.extern_calls
                        .entry(callee.clone())
                        .or_default()
                        .push((fn_name.to_string(), *line));
                    self.push_obligation(
                        "ffi",
                        Some(fn_name),
                        *line,
                        format!(
                            "foreign symbol `{}` satisfies C-ABI preconditions & memory safety contract",
                            decl.link_symbol
                        ),
                    );
                }
                TrustedStmt::CbCallVoid { line, cb_reg, args } => {
                    self.require_cap(TrustedCapability::Ffi, *line, "cb_call")?;
                    let b = Self::lookup_reg(scopes, cb_reg).ok_or_else(|| {
                        TrustedError::other(
                            "E2002",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!("undefined callback register `{cb_reg}`"),
                            "pass a `cb<(...) -> void>` function pointer",
                        )
                    })?;
                    let TrustedType::Callback { params, ret } = &b.ty else {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!(
                                "`cb_call` target `{cb_reg}` must have type `cb<...>`, got `{}`",
                                b.ty.display_name()
                            ),
                            "declare parameter or local as `cb<(...) -> Ret>`",
                        ));
                    };
                    if **ret != TrustedType::Void {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!(
                                "standalone `cb_call {cb_reg}` requires `-> void`, got `{}`",
                                ret.display_name()
                            ),
                            "bind return value with `%r:<ty> = cb_call ...`",
                        ));
                    }
                    if args.len() != params.len() {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(*line),
                            format!(
                                "`cb_call {cb_reg}` expected {} arguments, got {}",
                                params.len(),
                                args.len()
                            ),
                            "match callback signature arity",
                        ));
                    }
                    let sig = b.ty.display_name();
                    let params_owned = params.clone();
                    for (arg, pty) in args.iter().zip(params_owned.iter()) {
                        self.check_operand(scopes, arg, pty, *line, "`cb_call`")?;
                    }
                    self.callback_sites
                        .push((fn_name.to_string(), *line, sig.clone()));
                    self.push_obligation(
                        "callback",
                        Some(fn_name),
                        *line,
                        format!("callback `{cb_reg}:{sig}` is non-null and upholds C-ABI contract"),
                    );
                }
                TrustedStmt::VolatileSt {
                    line,
                    ty,
                    base,
                    byte_offset,
                    val,
                } => {
                    self.require_cap(TrustedCapability::Mmio, *line, "volatile_st")?;
                    let (const_off, align) = self.check_mmio_base_and_offset(
                        scopes,
                        base,
                        byte_offset,
                        *ty,
                        true,
                        *line,
                    )?;
                    self.check_operand(
                        scopes,
                        val,
                        &TrustedType::Scalar(*ty),
                        *line,
                        "`volatile_st` value",
                    )?;
                    self.mmio_accesses.push(MmioAccessAudit {
                        func: fn_name.to_string(),
                        line: *line,
                        is_store: true,
                        access_type: ty.name().to_string(),
                        align_bytes: align,
                        const_byte_offset: const_off,
                        statically_aligned: const_off.is_some(),
                    });
                    self.push_obligation(
                        "mmio",
                        Some(fn_name),
                        *line,
                        format!(
                            "`volatile_st {}` targets valid {align}-byte aligned MMIO register address",
                            ty.name()
                        ),
                    );
                }
                TrustedStmt::Asm(asm) => {
                    self.verify_asm(fn_name, asm, scopes)?;
                }
                TrustedStmt::If {
                    line,
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.check_operand(
                        scopes,
                        cond,
                        &TrustedType::Scalar(ScalarType::Bool),
                        *line,
                        "`if_cond`",
                    )?;
                    scopes.push(HashMap::new());
                    self.verify_stmts(fn_name, ret_type, then_body, scopes, loop_depth)?;
                    scopes.pop();
                    if !else_body.is_empty() {
                        scopes.push(HashMap::new());
                        self.verify_stmts(fn_name, ret_type, else_body, scopes, loop_depth)?;
                        scopes.pop();
                    }
                }
                TrustedStmt::ForRange {
                    line,
                    idx_reg,
                    start,
                    end,
                    body,
                } => {
                    self.check_operand(
                        scopes,
                        start,
                        &TrustedType::Scalar(ScalarType::Usize),
                        *line,
                        "`for_range` start",
                    )?;
                    self.check_operand(
                        scopes,
                        end,
                        &TrustedType::Scalar(ScalarType::Usize),
                        *line,
                        "`for_range` end",
                    )?;
                    scopes.push(HashMap::new());
                    scopes.last_mut().unwrap().insert(
                        idx_reg.clone(),
                        VarBinding {
                            ty: TrustedType::Scalar(ScalarType::Usize),
                            is_mut: false,
                            const_u64: None,
                        },
                    );
                    self.verify_stmts(fn_name, ret_type, body, scopes, loop_depth + 1)?;
                    scopes.pop();
                }
                TrustedStmt::WhileLt {
                    line,
                    lhs,
                    rhs,
                    body,
                } => {
                    let lt = self.infer_operand_type(scopes, lhs, *line)?;
                    let rt = self.infer_operand_type(scopes, rhs, *line)?;
                    let cmp_ty = lt.or(rt).unwrap_or(TrustedType::Scalar(ScalarType::Usize));
                    if !matches!(cmp_ty, TrustedType::Scalar(s) if s.is_numeric()) {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!(
                                "`while_lt` requires numeric operands, got `{}`",
                                cmp_ty.display_name()
                            ),
                            "compare numeric scalar registers",
                        ));
                    }
                    self.check_operand(scopes, lhs, &cmp_ty, *line, "`while_lt` lhs")?;
                    self.check_operand(scopes, rhs, &cmp_ty, *line, "`while_lt` rhs")?;
                    scopes.push(HashMap::new());
                    self.verify_stmts(fn_name, ret_type, body, scopes, loop_depth + 1)?;
                    scopes.pop();
                }
                TrustedStmt::Break { line } | TrustedStmt::Continue { line } => {
                    if loop_depth == 0 {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            "`break`/`continue` used outside a loop",
                            "place inside `for_range` or `while_lt`",
                        ));
                    }
                }
                TrustedStmt::Return { line, val } => match (ret_type, val) {
                    (TrustedType::Void, None) => {}
                    (TrustedType::Void, Some(_)) => {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!("void function `{fn_name}` cannot return a value"),
                            "write `ret` without an operand",
                        ));
                    }
                    (expected, None) => {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!(
                                "function `{fn_name}` must return a value of type `{}`",
                                expected.display_name()
                            ),
                            "write `ret <val>`",
                        ));
                    }
                    (expected, Some(v)) => {
                        self.check_operand(scopes, v, expected, *line, "`ret`")?;
                    }
                },
                TrustedStmt::Let { line, reg, ty, rhs } => {
                    if Self::reg_exists_any(scopes, reg) {
                        return Err(TrustedError::other(
                            "E3003",
                            TrustedErrorKind::ParseError,
                            Some(*line),
                            format!(
                                "SSA single-assignment violation: register `{reg}` already defined"
                            ),
                            "use a fresh register name or `var`/`set`",
                        ));
                    }
                    let const_u64 = self.verify_rhs(fn_name, *line, ty, rhs, scopes)?;
                    scopes.last_mut().unwrap().insert(
                        reg.clone(),
                        VarBinding {
                            ty: ty.clone(),
                            is_mut: false,
                            const_u64,
                        },
                    );
                }
            }
        }
        Ok(())
    }

    fn verify_rhs(
        &mut self,
        fn_name: &str,
        line: usize,
        dst_ty: &TrustedType,
        rhs: &TrustedRhs,
        scopes: &[HashMap<String, VarBinding>],
    ) -> Result<Option<u64>, TrustedError> {
        match rhs {
            TrustedRhs::Const(op) => {
                self.check_operand(scopes, op, dst_ty, line, "binding")?;
                Ok(Self::eval_const_u64(scopes, op))
            }
            TrustedRhs::BinOp(op_name, a, b) => {
                let TrustedType::Scalar(s) = *dst_ty else {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("binary op `{op_name}` requires scalar result type"),
                        "use a numeric scalar type",
                    ));
                };
                if matches!(
                    op_name.as_str(),
                    "and" | "or" | "xor" | "shl" | "shr" | "rem"
                ) && !s.is_integer()
                {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!(
                            "bitwise/rem op `{op_name}` requires integer type, got `{}`",
                            s.name()
                        ),
                        "use an integer scalar type",
                    ));
                }
                self.check_operand(scopes, a, dst_ty, line, op_name)?;
                self.check_operand(scopes, b, dst_ty, line, op_name)?;
                let const_res = match (
                    Self::eval_const_u64(scopes, a),
                    Self::eval_const_u64(scopes, b),
                ) {
                    (Some(x), Some(y)) => match op_name.as_str() {
                        "add" => x.checked_add(y),
                        "sub" => x.checked_sub(y),
                        "mul" => x.checked_mul(y),
                        "shl" if y < 64 => x.checked_shl(y as u32),
                        "shr" if y < 64 => x.checked_shr(y as u32),
                        "and" => Some(x & y),
                        "or" => Some(x | y),
                        "xor" => Some(x ^ y),
                        _ => None,
                    },
                    _ => None,
                };
                Ok(const_res)
            }
            TrustedRhs::UnaryOp(op_name, x) => {
                let TrustedType::Scalar(_) = *dst_ty else {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("unary op `{op_name}` requires scalar type"),
                        "use a scalar type",
                    ));
                };
                self.check_operand(scopes, x, dst_ty, line, op_name)?;
                Ok(None)
            }
            TrustedRhs::Cmp(op_name, a, b) => {
                if *dst_ty != TrustedType::Scalar(ScalarType::Bool) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!(
                            "comparison `{op_name}` must produce `bool`, got `{}`",
                            dst_ty.display_name()
                        ),
                        "annotate destination register with `:bool`",
                    ));
                }
                let at = self.infer_operand_type(scopes, a, line)?;
                let bt = self.infer_operand_type(scopes, b, line)?;
                let cmp_ty = at.or(bt).unwrap_or(TrustedType::Scalar(ScalarType::I64));
                self.check_operand(scopes, a, &cmp_ty, line, op_name)?;
                self.check_operand(scopes, b, &cmp_ty, line, op_name)?;
                Ok(None)
            }
            TrustedRhs::Sel(cond, t_val, f_val) => {
                self.check_operand(
                    scopes,
                    cond,
                    &TrustedType::Scalar(ScalarType::Bool),
                    line,
                    "`sel` condition",
                )?;
                self.check_operand(scopes, t_val, dst_ty, line, "`sel` true branch")?;
                self.check_operand(scopes, f_val, dst_ty, line, "`sel` false branch")?;
                Ok(None)
            }
            TrustedRhs::Cast(target, x) => {
                if *dst_ty != TrustedType::Scalar(*target) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!(
                            "`cast {}` destination type must be `{}`, got `{}`",
                            target.name(),
                            target.name(),
                            dst_ty.display_name()
                        ),
                        "match destination register type to cast target",
                    ));
                }
                let src_ty = self.infer_operand_type(scopes, x, line)?;
                if let Some(st) = src_ty {
                    if !matches!(
                        st,
                        TrustedType::Scalar(_) | TrustedType::Ptr(_) | TrustedType::ConstPtr(_)
                    ) {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(line),
                            format!(
                                "cannot scalar-cast `{}` to `{}`",
                                st.display_name(),
                                target.name()
                            ),
                            "cast scalars or pointer-to-integer (`usize`/`u64`)",
                        ));
                    }
                    if st.is_pointer() && !matches!(target, ScalarType::Usize | ScalarType::U64) {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(line),
                            format!(
                                "pointer `{}` may only be cast to `usize` or `u64`, not `{}`",
                                st.display_name(),
                                target.name()
                            ),
                            "use `cast usize` or `cast u64` for pointer-to-integer conversion",
                        ));
                    }
                }
                Ok(Self::eval_const_u64(scopes, x))
            }
            TrustedRhs::Len(slice_reg) => {
                if *dst_ty != TrustedType::Scalar(ScalarType::Usize) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("`len` returns `usize`, got `{}`", dst_ty.display_name()),
                        "annotate destination with `:usize`",
                    ));
                }
                let b = Self::lookup_reg(scopes, slice_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("undefined slice `{slice_reg}` in `len`"),
                        "define slice parameter before use",
                    )
                })?;
                if !matches!(b.ty, TrustedType::RoSlice(_) | TrustedType::MutSlice(_)) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("`len` requires a slice, got `{}`", b.ty.display_name()),
                        "pass a `ro<T>` or `mut<T>` parameter",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::SliceAsPtr(slice_reg) => {
                let b = Self::lookup_reg(scopes, slice_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined slice `{slice_reg}` in `slice_as_ptr`"),
                        "pass a `ro<T>` or `mut<T>` slice parameter",
                    )
                })?;
                let expected = match b.ty {
                    TrustedType::RoSlice(s) => {
                        TrustedType::ConstPtr(Box::new(TrustedType::Scalar(s)))
                    }
                    TrustedType::MutSlice(s) => TrustedType::Ptr(Box::new(TrustedType::Scalar(s))),
                    _ => {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::FfiAbiError,
                            Some(line),
                            format!(
                                "`slice_as_ptr` requires `ro<T>` or `mut<T>`, got `{}`",
                                b.ty.display_name()
                            ),
                            "pass a slice parameter",
                        ));
                    }
                };
                if !Self::types_compatible(dst_ty, &expected) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`slice_as_ptr` on `{}` yields `{}`, got `{}`",
                            b.ty.display_name(),
                            expected.display_name(),
                            dst_ty.display_name()
                        ),
                        "match pointer mutability and element type (`ro<T>` -> `const_ptr<T>`, `mut<T>` -> `ptr<T>`)",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::SliceLoad(slice_reg, idx) => {
                let b = Self::lookup_reg(scopes, slice_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("undefined slice `{slice_reg}` in `ld`"),
                        "define slice before loading",
                    )
                })?;
                let elem = match b.ty {
                    TrustedType::RoSlice(s) | TrustedType::MutSlice(s) => s,
                    _ => {
                        return Err(TrustedError::other(
                            "E2001",
                            TrustedErrorKind::ParseError,
                            Some(line),
                            format!("`ld` requires a slice, got `{}`", b.ty.display_name()),
                            "use `ptr_ld` for raw pointers",
                        ));
                    }
                };
                if *dst_ty != TrustedType::Scalar(elem) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!(
                            "`ld` from `{}` returns `{}`, got `{}`",
                            b.ty.display_name(),
                            elem.name(),
                            dst_ty.display_name()
                        ),
                        "match element type",
                    ));
                }
                self.check_operand(
                    scopes,
                    idx,
                    &TrustedType::Scalar(ScalarType::Usize),
                    line,
                    "`ld` index",
                )?;
                Ok(None)
            }
            TrustedRhs::StructMake(sname, args) => {
                self.require_cap(TrustedCapability::Ffi, line, "struct_make")?;
                if *dst_ty != TrustedType::Struct(sname.clone()) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`struct_make {sname}` must bind to `:{sname}`, got `{}`",
                            dst_ty.display_name()
                        ),
                        "match destination type to struct name",
                    ));
                }
                let sdef = self.structs.get(sname).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!("undefined `repr(C)` struct `{sname}`"),
                        "declare `repr(C) struct` at top level",
                    )
                })?;
                if args.len() != sdef.fields.len() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`struct_make {sname}` expected {} fields, got {}",
                            sdef.fields.len(),
                            args.len()
                        ),
                        "provide one value per declared field in order",
                    ));
                }
                for (arg, (_, fname, fty)) in args.iter().zip(sdef.fields.iter()) {
                    self.check_operand(
                        scopes,
                        arg,
                        fty,
                        line,
                        &format!("`struct_make {sname}.{fname}`"),
                    )?;
                }
                Ok(None)
            }
            TrustedRhs::ArrMake(arr_ty, args) => {
                if dst_ty != arr_ty {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`arr_make {}` does not match destination `{}`",
                            arr_ty.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination type to array type",
                    ));
                }
                let TrustedType::Array(elem_ty, len) = arr_ty else {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`arr_make` requires `[T; N]`, got `{}`",
                            arr_ty.display_name()
                        ),
                        "specify fixed array type `[T; N]`",
                    ));
                };
                if args.len() != *len {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!("`arr_make` expected {len} elements, got {}", args.len()),
                        "provide exact element count",
                    ));
                }
                for arg in args {
                    self.check_operand(scopes, arg, elem_ty, line, "`arr_make` element")?;
                }
                Ok(None)
            }
            TrustedRhs::ZeroVal(ty) => {
                if dst_ty != ty {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!(
                            "`zero_val {}` does not match destination `{}`",
                            ty.display_name(),
                            dst_ty.display_name()
                        ),
                        "match types",
                    ));
                }
                if !ty.is_c_abi_value() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("cannot construct `zero_val` for `{}`", ty.display_name()),
                        "use a value type",
                    ));
                }
                Ok(if matches!(ty, TrustedType::Scalar(s) if s.is_integer()) {
                    Some(0)
                } else {
                    None
                })
            }
            TrustedRhs::FieldGet(reg, path) => {
                self.require_cap(TrustedCapability::Ffi, line, "field_get")?;
                let b = Self::lookup_reg(scopes, reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!("undefined struct register `{reg}` in `field_get`"),
                        "define struct register before reading fields",
                    )
                })?;
                let fty = self.resolve_struct_path(&b.ty, path, line)?;
                if !Self::types_compatible(dst_ty, &fty) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`field_get {reg} {path}` has type `{}`, destination is `{}`",
                            fty.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination register type to field type",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::FieldSet(reg, path, val) => {
                self.require_cap(TrustedCapability::Ffi, line, "field_set")?;
                let b = Self::lookup_reg(scopes, reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!("undefined struct register `{reg}` in `field_set`"),
                        "define struct register before updating",
                    )
                })?;
                if *dst_ty != b.ty {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`field_set` result must have type `{}`, got `{}`",
                            b.ty.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination type to struct type",
                    ));
                }
                let fty = self.resolve_struct_path(&b.ty, path, line)?;
                self.check_operand(scopes, val, &fty, line, "`field_set`")?;
                Ok(None)
            }
            TrustedRhs::AddrOf(reg) => {
                let b = Self::lookup_reg(scopes, reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined local `{reg}` in `addr_of`"),
                        "define local binding before taking its address",
                    )
                })?;
                if !b.ty.is_c_abi_value() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "cannot take C address of non-C-ABI type `{}`",
                            b.ty.display_name()
                        ),
                        "use a C-ABI scalar, `repr(C)` struct, or fixed array",
                    ));
                }
                let expected_mut = TrustedType::Ptr(Box::new(b.ty.clone()));
                let expected_const = TrustedType::ConstPtr(Box::new(b.ty.clone()));
                if *dst_ty != expected_mut && *dst_ty != expected_const {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`addr_of {reg}` yields `{}` or `{}`, got `{}`",
                            expected_mut.display_name(),
                            expected_const.display_name(),
                            dst_ty.display_name()
                        ),
                        "match pointer pointee type to the local's type",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::PtrFieldGet(ptr_reg, path) => {
                self.require_cap(TrustedCapability::Ffi, line, "ptr_field_get")?;
                let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!("undefined pointer `{ptr_reg}` in `ptr_field_get`"),
                        "define pointer before dereferencing",
                    )
                })?;
                let inner = b.ty.pointee().ok_or_else(|| {
                    TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`ptr_field_get` requires `ptr<S>` or `const_ptr<S>`, got `{}`",
                            b.ty.display_name()
                        ),
                        "pass a pointer to a `repr(C)` struct",
                    )
                })?;
                let fty = self.resolve_struct_path(inner, path, line)?;
                if !Self::types_compatible(dst_ty, &fty) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!(
                            "`ptr_field_get {ptr_reg} {path}` has type `{}`, destination is `{}`",
                            fty.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination type to field type",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::PtrLoad(ptr_reg, idx) => {
                let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined pointer `{ptr_reg}` in `ptr_ld`"),
                        "define pointer before loading",
                    )
                })?;
                let inner = b.ty.pointee().ok_or_else(|| {
                    TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("`ptr_ld` requires a pointer, got `{}`", b.ty.display_name()),
                        "pass `ptr<T>` or `const_ptr<T>`",
                    )
                })?;
                if matches!(inner, TrustedType::Void) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        "cannot dereference `ptr<void>` / `const_ptr<void>` with `ptr_ld`",
                        "cast to a typed pointer via `ptr_cast` first",
                    ));
                }
                if !Self::types_compatible(dst_ty, inner) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_ld` from `{}` yields `{}`, got `{}`",
                            b.ty.display_name(),
                            inner.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination type to pointee type",
                    ));
                }
                self.check_operand(
                    scopes,
                    idx,
                    &TrustedType::Scalar(ScalarType::Usize),
                    line,
                    "`ptr_ld` index",
                )?;
                Ok(None)
            }
            TrustedRhs::PtrAdd(ptr_reg, count) => {
                let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined pointer `{ptr_reg}` in `ptr_add`"),
                        "define pointer first",
                    )
                })?;
                if !b.ty.is_pointer() || matches!(b.ty.pointee(), Some(TrustedType::Void)) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_add` requires a typed non-void pointer, got `{}`",
                            b.ty.display_name()
                        ),
                        "use `ptr_byte_add` for byte-offset arithmetic on `ptr<void>`",
                    ));
                }
                if !Self::types_compatible(dst_ty, &b.ty) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_add` preserves `{}`, destination is `{}`",
                            b.ty.display_name(),
                            dst_ty.display_name()
                        ),
                        "match pointer type",
                    ));
                }
                self.check_operand(
                    scopes,
                    count,
                    &TrustedType::Scalar(ScalarType::Usize),
                    line,
                    "`ptr_add` count",
                )?;
                Ok(None)
            }
            TrustedRhs::PtrByteAdd(ptr_reg, bytes) => {
                let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined pointer `{ptr_reg}` in `ptr_byte_add`"),
                        "define pointer first",
                    )
                })?;
                if !b.ty.is_pointer() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_byte_add` requires a pointer, got `{}`",
                            b.ty.display_name()
                        ),
                        "pass `ptr<T>` or `const_ptr<T>`",
                    ));
                }
                if !Self::types_compatible(dst_ty, &b.ty) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_byte_add` preserves `{}`, destination is `{}`",
                            b.ty.display_name(),
                            dst_ty.display_name()
                        ),
                        "match pointer type",
                    ));
                }
                self.check_operand(
                    scopes,
                    bytes,
                    &TrustedType::Scalar(ScalarType::Usize),
                    line,
                    "`ptr_byte_add` bytes",
                )?;
                Ok(None)
            }
            TrustedRhs::PtrCast(target_ty, ptr_reg) => {
                if !target_ty.is_pointer() || dst_ty != target_ty {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_cast` requires matching pointer target & destination type, got `{}` / `{}`",
                            target_ty.display_name(),
                            dst_ty.display_name()
                        ),
                        "example: `%vp:const_ptr<void> = ptr_cast const_ptr<void> %p`",
                    ));
                }
                let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined source `{ptr_reg}` in `ptr_cast`"),
                        "define source pointer or `usize`/`u64` address first",
                    )
                })?;
                if !b.ty.is_pointer()
                    && !matches!(
                        b.ty,
                        TrustedType::Scalar(ScalarType::Usize | ScalarType::U64)
                    )
                {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_cast` source must be a pointer or `usize`/`u64`, got `{}`",
                            b.ty.display_name()
                        ),
                        "cast only pointers or integer addresses",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::PtrNull(ty) => {
                if !ty.is_pointer() || dst_ty != ty {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_null` requires matching pointer type, got `{}`",
                            ty.display_name()
                        ),
                        "example: `%p:ptr<u8> = ptr_null ptr<u8>`",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::PtrIsNull(ptr_reg) => {
                if *dst_ty != TrustedType::Scalar(ScalarType::Bool) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_is_null` returns `bool`, got `{}`",
                            dst_ty.display_name()
                        ),
                        "annotate destination with `:bool`",
                    ));
                }
                let b = Self::lookup_reg(scopes, ptr_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined pointer `{ptr_reg}` in `ptr_is_null`"),
                        "define pointer first",
                    )
                })?;
                if !b.ty.is_pointer() && !matches!(b.ty, TrustedType::Callback { .. }) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`ptr_is_null` requires a pointer or callback, got `{}`",
                            b.ty.display_name()
                        ),
                        "pass `ptr<T>`, `const_ptr<T>`, or `cb<...>`",
                    ));
                }
                Ok(None)
            }
            TrustedRhs::SizeOf(ty) => {
                if *dst_ty != TrustedType::Scalar(ScalarType::Usize) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!("`sizeof` returns `usize`, got `{}`", dst_ty.display_name()),
                        "annotate destination with `:usize`",
                    ));
                }
                let mut cache = self.layouts.clone();
                let mut visiting = Vec::new();
                let (sz, _) = layout_of_trusted_type(
                    ty,
                    self.target,
                    self.structs,
                    &mut cache,
                    &mut visiting,
                    line,
                )?;
                Ok(Some(sz as u64))
            }
            TrustedRhs::AlignOf(ty) => {
                if *dst_ty != TrustedType::Scalar(ScalarType::Usize) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ReprCAbiError,
                        Some(line),
                        format!("`alignof` returns `usize`, got `{}`", dst_ty.display_name()),
                        "annotate destination with `:usize`",
                    ));
                }
                let mut cache = self.layouts.clone();
                let mut visiting = Vec::new();
                let (_, al) = layout_of_trusted_type(
                    ty,
                    self.target,
                    self.structs,
                    &mut cache,
                    &mut visiting,
                    line,
                )?;
                Ok(Some(al as u64))
            }
            TrustedRhs::Call(callee, args) => {
                let (param_tys, callee_ret) = self.fn_sigs.get(callee).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!("call to undefined local function `{callee}`"),
                        "define the function or use `extern_call` for `extern \"C\"` symbols",
                    )
                })?;
                if !Self::types_compatible(dst_ty, callee_ret) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!(
                            "`call {callee}` returns `{}`, destination is `{}`",
                            callee_ret.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination type to function return type",
                    ));
                }
                if args.len() != param_tys.len() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::ParseError,
                        Some(line),
                        format!(
                            "`call {callee}` expected {} arguments, got {}",
                            param_tys.len(),
                            args.len()
                        ),
                        "match parameter arity",
                    ));
                }
                for (arg, pty) in args.iter().zip(param_tys.iter()) {
                    self.check_operand(scopes, arg, pty, line, &format!("`call {callee}`"))?;
                }
                Ok(None)
            }
            TrustedRhs::ExternCall(callee, args) => {
                self.require_cap(TrustedCapability::Ffi, line, "extern_call")?;
                let decl = self.extern_fns.get(callee).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("`extern_call` to undeclared foreign symbol `{callee}`"),
                        "declare `extern \"C\" fn <sym> ... -> <ret>` at top level",
                    )
                })?;
                if !Self::types_compatible(dst_ty, &decl.ret_type) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`extern_call {callee}` returns `{}`, destination is `{}`",
                            decl.ret_type.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination type to `extern \"C\"` return type",
                    ));
                }
                if args.len() != decl.params.len() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`extern_call {callee}` expected {} arguments, got {}",
                            decl.params.len(),
                            args.len()
                        ),
                        "match `extern \"C\"` parameter count",
                    ));
                }
                for (arg, (_, pty)) in args.iter().zip(decl.params.iter()) {
                    self.check_operand(scopes, arg, pty, line, &format!("`extern_call {callee}`"))?;
                }
                self.extern_calls
                    .entry(callee.clone())
                    .or_default()
                    .push((fn_name.to_string(), line));
                self.push_obligation(
                    "ffi",
                    Some(fn_name),
                    line,
                    format!(
                        "foreign symbol `{}` satisfies C-ABI preconditions & memory safety contract",
                        decl.link_symbol
                    ),
                );
                Ok(None)
            }
            TrustedRhs::FnPtr(target_fn) => {
                self.require_cap(TrustedCapability::Ffi, line, "fn_ptr")?;
                let (param_tys, ret_ty) = self.fn_sigs.get(target_fn).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("`fn_ptr` references undefined local function `{target_fn}`"),
                        "define the local `trusted` function first",
                    )
                })?;
                if !param_tys.iter().all(TrustedType::is_c_abi_param) || !ret_ty.is_c_abi_return() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "function `{target_fn}` contains non-C-ABI slice parameters and cannot be exposed as a C callback `fn_ptr`"
                        ),
                        "use only C-ABI parameters (`ptr<T>`, scalars, `repr(C)` structs) on callback functions",
                    ));
                }
                let expected_cb = TrustedType::Callback {
                    params: param_tys.clone(),
                    ret: Box::new(ret_ty.clone()),
                };
                if *dst_ty != expected_cb {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`fn_ptr {target_fn}` has C callback type `{}`, destination is `{}`",
                            expected_cb.display_name(),
                            dst_ty.display_name()
                        ),
                        "match callback signature exactly",
                    ));
                }
                self.callback_sites.push((
                    fn_name.to_string(),
                    line,
                    format!("fn_ptr {target_fn}: {}", expected_cb.display_name()),
                ));
                Ok(None)
            }
            TrustedRhs::CbCall(cb_reg, args) => {
                self.require_cap(TrustedCapability::Ffi, line, "cb_call")?;
                let b = Self::lookup_reg(scopes, cb_reg).ok_or_else(|| {
                    TrustedError::other(
                        "E2002",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!("undefined callback register `{cb_reg}`"),
                        "pass a `cb<(...) -> Ret>` function pointer",
                    )
                })?;
                let TrustedType::Callback { params, ret } = &b.ty else {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`cb_call` target `{cb_reg}` must have type `cb<...>`, got `{}`",
                            b.ty.display_name()
                        ),
                        "declare callback as `cb<(...) -> Ret>`",
                    ));
                };
                if !Self::types_compatible(dst_ty, ret) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`cb_call {cb_reg}` returns `{}`, destination is `{}`",
                            ret.display_name(),
                            dst_ty.display_name()
                        ),
                        "match destination type to callback return type",
                    ));
                }
                if args.len() != params.len() {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::FfiAbiError,
                        Some(line),
                        format!(
                            "`cb_call {cb_reg}` expected {} arguments, got {}",
                            params.len(),
                            args.len()
                        ),
                        "match callback arity",
                    ));
                }
                let sig = b.ty.display_name();
                let params_owned = params.clone();
                for (arg, pty) in args.iter().zip(params_owned.iter()) {
                    self.check_operand(scopes, arg, pty, line, "`cb_call`")?;
                }
                self.callback_sites
                    .push((fn_name.to_string(), line, sig.clone()));
                self.push_obligation(
                    "callback",
                    Some(fn_name),
                    line,
                    format!("callback `{cb_reg}:{sig}` is non-null and upholds C-ABI contract"),
                );
                Ok(None)
            }
            TrustedRhs::VolatileLd {
                ty,
                base,
                byte_offset,
            } => {
                self.require_cap(TrustedCapability::Mmio, line, "volatile_ld")?;
                if *dst_ty != TrustedType::Scalar(*ty) {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::MmioError,
                        Some(line),
                        format!(
                            "`volatile_ld {}` destination must have type `{}`, got `{}`",
                            ty.name(),
                            ty.name(),
                            dst_ty.display_name()
                        ),
                        "match destination register type to MMIO access width",
                    ));
                }
                let (const_off, align) =
                    self.check_mmio_base_and_offset(scopes, base, byte_offset, *ty, false, line)?;
                self.mmio_accesses.push(MmioAccessAudit {
                    func: fn_name.to_string(),
                    line,
                    is_store: false,
                    access_type: ty.name().to_string(),
                    align_bytes: align,
                    const_byte_offset: const_off,
                    statically_aligned: const_off.is_some(),
                });
                self.push_obligation(
                    "mmio",
                    Some(fn_name),
                    line,
                    format!(
                        "`volatile_ld {}` targets valid {align}-byte aligned MMIO register address",
                        ty.name()
                    ),
                );
                Ok(None)
            }
        }
    }
}

fn validate_asm_output_constraint(constraint: &str, line: usize) -> Result<(), TrustedError> {
    if constraint.is_empty() || !constraint.starts_with('=') {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::AsmError,
            Some(line),
            format!("invalid `asm` output constraint `\"{constraint}\"` (must start with `=`)"),
            "use a GCC/Clang write-only output constraint like `\"=r\"`, `\"=&r\"`, `\"=a\"`, `\"=d\"`, or `\"=m\"`",
        ));
    }
    let rest = constraint.strip_prefix("=&").unwrap_or(&constraint[1..]);
    if rest.is_empty()
        || !rest.chars().all(|c| {
            matches!(
                c,
                'r' | 'a' | 'b' | 'c' | 'd' | 'S' | 'D' | 'q' | 'm' | 'g' | 'x' | 'v' | 'w'
            )
        })
    {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::AsmError,
            Some(line),
            format!("unsupported `asm` output constraint `\"{constraint}\"`"),
            "valid output constraints include `=r`, `=&r`, `=a`, `=b`, `=c`, `=d`, `=S`, `=D`, `=q`, `=m`, `=rm`, `=x`, `=v`, `=w`",
        ));
    }
    Ok(())
}

fn validate_asm_input_constraint(
    constraint: &str,
    num_outputs: usize,
    line: usize,
) -> Result<(), TrustedError> {
    if constraint.is_empty() || constraint.starts_with('=') || constraint.starts_with('+') {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::AsmError,
            Some(line),
            format!(
                "invalid `asm` input constraint `\"{constraint}\"` (input constraints cannot use `=` or `+`)"
            ),
            "use an input constraint like `\"r\"`, `\"a\"`, `\"d\"`, `\"m\"`, `\"i\"`, or a matching output index like `\"0\"`",
        ));
    }
    if constraint.bytes().all(|b| b.is_ascii_digit()) {
        let idx = constraint.parse::<usize>().map_err(|_| {
            TrustedError::other(
                "E2001",
                TrustedErrorKind::AsmError,
                Some(line),
                format!("invalid matching output index `\"{constraint}\"`"),
                "use a valid output operand index",
            )
        })?;
        if idx >= num_outputs {
            return Err(TrustedError::other(
                "E2001",
                TrustedErrorKind::AsmError,
                Some(line),
                format!(
                    "`asm` matching input constraint `\"{idx}\"` references output #{idx}, but only {num_outputs} output(s) are declared"
                ),
                "match an existing output index in `0..num_outputs`",
            ));
        }
        return Ok(());
    }
    if !constraint.chars().all(|c| {
        matches!(
            c,
            'r' | 'a'
                | 'b'
                | 'c'
                | 'd'
                | 'S'
                | 'D'
                | 'q'
                | 'm'
                | 'i'
                | 'n'
                | 'I'
                | 'N'
                | 'g'
                | 'x'
                | 'v'
                | 'w'
        )
    }) {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::AsmError,
            Some(line),
            format!("unsupported `asm` input constraint `\"{constraint}\"`"),
            "use valid register/memory/immediate constraints (`r`, `a`, `d`, `m`, `i`, `rm`, or matching digit `0`)",
        ));
    }
    Ok(())
}

fn validate_asm_template_operand_refs(
    template: &str,
    total_operands: usize,
    line: usize,
) -> Result<(), TrustedError> {
    let bytes = template.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 >= bytes.len() {
                return Err(TrustedError::other(
                    "E2001",
                    TrustedErrorKind::AsmError,
                    Some(line),
                    "dangling `%` at end of `asm` template",
                    "escape literal `%` as `%%` or specify a valid operand index `%0`",
                ));
            }
            let next = bytes[i + 1];
            if next == b'%' || next == b'=' {
                i += 2;
                continue;
            }
            // Support optional x86/ARM size modifiers like `%k0`, `%q1`, `%w0`, `%b0`, `%x0`.
            let mut j = i + 1;
            if matches!(
                next,
                b'b' | b'h' | b'w' | b'k' | b'q' | b'x' | b's' | b'd' | b'v' | b'c' | b'a'
            ) && j + 1 < bytes.len()
                && bytes[j + 1].is_ascii_digit()
            {
                j += 1;
            }
            if bytes[j].is_ascii_digit() {
                let start = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let idx: usize = template[start..j].parse().unwrap_or(usize::MAX);
                if idx >= total_operands {
                    return Err(TrustedError::other(
                        "E2001",
                        TrustedErrorKind::AsmError,
                        Some(line),
                        format!(
                            "`asm` template references operand `%{idx}`, but only {total_operands} operand(s) are bound"
                        ),
                        "ensure every `%<n>` placeholder refers to a bound output or input operand",
                    ));
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    Ok(())
}

fn validate_asm_clobber(clob: &str, line: usize) -> Result<(), TrustedError> {
    if matches!(
        clob,
        "rsp" | "rbp" | "rip" | "esp" | "ebp" | "sp" | "fp" | "pc"
    ) {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::AsmError,
            Some(line),
            format!("clobbering reserved stack/frame/PC register `\"{clob}\"` is forbidden"),
            "never clobber stack, frame, or instruction pointer registers in inline `asm`",
        ));
    }
    let valid_special = matches!(
        clob,
        "cc" | "memory" | "dirflag" | "fpsr" | "flags" | "nzcv" | "st"
    );
    let valid_x86 = matches!(
        clob,
        "rax"
            | "rbx"
            | "rcx"
            | "rdx"
            | "rsi"
            | "rdi"
            | "eax"
            | "ebx"
            | "ecx"
            | "edx"
            | "esi"
            | "edi"
            | "ax"
            | "bx"
            | "cx"
            | "dx"
            | "al"
            | "ah"
            | "bl"
            | "bh"
            | "cl"
            | "ch"
            | "dl"
            | "dh"
    ) || parse_numbered_reg(clob, "r", 8, 15)
        || parse_numbered_reg(clob, "xmm", 0, 31)
        || parse_numbered_reg(clob, "ymm", 0, 31)
        || parse_numbered_reg(clob, "zmm", 0, 31)
        || parse_numbered_reg(clob, "k", 0, 7);
    let valid_arm = parse_numbered_reg(clob, "x", 0, 30)
        || parse_numbered_reg(clob, "w", 0, 30)
        || parse_numbered_reg(clob, "v", 0, 31)
        || parse_numbered_reg(clob, "q", 0, 31)
        || parse_numbered_reg(clob, "d", 0, 31)
        || parse_numbered_reg(clob, "s", 0, 31);

    if !(valid_special || valid_x86 || valid_arm) {
        return Err(TrustedError::other(
            "E2001",
            TrustedErrorKind::AsmError,
            Some(line),
            format!("unknown or unsupported `asm` clobber `\"{clob}\"`"),
            "valid clobbers include `\"cc\"`, `\"memory\"`, `\"rax\"`..`\"r15\"`, `\"xmm0\"`..`\"xmm31\"`, `\"x0\"`..`\"x30\"`, `\"nzcv\"`",
        ));
    }
    Ok(())
}

fn parse_numbered_reg(s: &str, prefix: &str, min: u32, max: u32) -> bool {
    let Some(rest) = s.strip_prefix(prefix) else {
        return false;
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    rest.parse::<u32>().is_ok_and(|n| n >= min && n <= max)
}

/// Verifies a `trusted` PAL module under an explicit `module_name`, [`TrustedPolicy`], and
/// [`AbiTarget`], enforcing the Iron Law, manifest BLAKE3-256 digest & capability policy,
/// `repr(C)` ABI layouts, `extern "C"` boundary types, MMIO alignment, and `asm` safety.
pub fn verify_trusted_module(
    module_name: &str,
    src: &str,
    policy: &TrustedPolicy,
    target: AbiTarget,
) -> Result<VerifiedTrustedModule, TrustedError> {
    let blake3_hex = compute_source_blake3_hex(src);

    // 1. Check module header & Iron Law first.
    let lines = lex_trusted_lines(src);
    if lines.is_empty() {
        return Err(TrustedError::other(
            "E1001",
            TrustedErrorKind::ParseError,
            Some(1),
            "empty source module",
            "begin with `!N2 trusted [...]`",
        )
        .with_module(module_name));
    }
    let is_trusted_header =
        lines[0].1.len() >= 2 && lines[0].1[0] == "!N2" && lines[0].1[1] == "trusted";
    if !is_trusted_header {
        // Run the Iron Law scanner so any forbidden hardware/FFI primitive emits exact `E3008`!
        enforce_app_iron_law(module_name, src)?;
        return Err(TrustedError::boundary(
            Some(module_name),
            Some(lines[0].0),
            "module is not declared `!N2 trusted`; cannot verify via trusted PAL pipeline",
            "declare `!N2 trusted [ffi, mmio, asm]` for PAL modules or compile normal modules with `compile_frontend_to_sys`",
        ));
    }

    // 2. Enforce TrustedPolicy (`ForbidAll` vs `AllowManifest` vs `AllowAll`).
    let module = parse_trusted_module(src).map_err(|e| e.with_module(module_name))?;
    let (policy_mode, auditor) = match policy {
        TrustedPolicy::ForbidAll => {
            return Err(TrustedError::boundary(
                Some(module_name),
                Some(module.header.line),
                format!(
                    "`!N2 trusted` module `{module_name}` rejected under `TrustedPolicy::ForbidAll` (application crates must contain 0 `trusted` code)"
                ),
                "add an explicit BLAKE3-pinned `TrustedManifestPolicy` grant or opt in via `TrustedPolicy::AllowAll`",
            ));
        }
        TrustedPolicy::AllowManifest(manifest) => {
            let grant = manifest.grants.get(module_name).ok_or_else(|| {
                TrustedError::manifest(
                    Some(module_name),
                    Some(module.header.line),
                    format!(
                        "trusted module `{module_name}` is not authorized in `TrustedManifestPolicy`"
                    ),
                    format!(
                        "add a manifest grant for `{module_name}` with BLAKE3-256 `{blake3_hex}`"
                    ),
                )
            })?;
            if grant.blake3_hex.to_ascii_lowercase() != blake3_hex {
                return Err(TrustedError::manifest(
                    Some(module_name),
                    Some(module.header.line),
                    format!(
                        "BLAKE3-256 content hash mismatch for trusted module `{module_name}`: manifest expects `{}`, source hashes to `{blake3_hex}`",
                        grant.blake3_hex
                    ),
                    "re-audit the modified trusted PAL source and update its pinned BLAKE3-256 hash in the manifest",
                ));
            }
            for cap in &module.header.declared_caps {
                if !grant.allowed_capabilities.contains(cap) {
                    return Err(TrustedError::capability(
                        Some(module_name),
                        Some(module.header.line),
                        format!(
                            "trusted module `{module_name}` requests capability `{cap}`, which is not granted by `TrustedManifestPolicy`"
                        ),
                        format!(
                            "remove `{cap}` from `!N2 trusted [...]` or explicitly grant `{cap}` in the manifest"
                        ),
                    ));
                }
            }
            ("manifest_verified".to_string(), grant.auditor.clone())
        }
        TrustedPolicy::AllowAll => ("allow_all".to_string(), None),
    };

    // 3. Enforce capability gates on top-level `repr(C)` and `extern "C"` declarations.
    let mut used_caps: BTreeSet<TrustedCapability> = BTreeSet::new();
    let mut obligations: Vec<ProofObligation> = Vec::new();
    let mut obligation_seq = 0usize;

    for sdef in module.repr_c_structs.values() {
        if !module
            .header
            .declared_caps
            .contains(&TrustedCapability::Ffi)
        {
            return Err(TrustedError::capability(
                Some(module_name),
                Some(sdef.line),
                format!(
                    "`repr(C) struct {}` requires capability `ffi`, which is not declared in `!N2 trusted [...]`",
                    sdef.name
                ),
                "add `ffi` to `!N2 trusted [ffi, ...]`",
            ));
        }
        used_caps.insert(TrustedCapability::Ffi);
    }

    for decl in module.extern_fns.values() {
        if !module
            .header
            .declared_caps
            .contains(&TrustedCapability::Ffi)
        {
            return Err(TrustedError::capability(
                Some(module_name),
                Some(decl.line),
                format!(
                    "`extern \"C\" fn {}` requires capability `ffi`, which is not declared in `!N2 trusted [...]`",
                    decl.name
                ),
                "add `ffi` to `!N2 trusted [ffi, ...]`",
            ));
        }
        used_caps.insert(TrustedCapability::Ffi);
    }

    // 4. Compute exact `repr(C)` ABI layouts for `target` (detects by-value cycles).
    let mut layouts = BTreeMap::new();
    let mut visiting = Vec::new();
    for (name, sdef) in &module.repr_c_structs {
        let _ = layout_of_trusted_type(
            &TrustedType::Struct(name.clone()),
            target,
            &module.repr_c_structs,
            &mut layouts,
            &mut visiting,
            sdef.line,
        )
        .map_err(|e| e.with_module(module_name))?;
        let lay = &layouts[name];
        obligation_seq += 1;
        obligations.push(ProofObligation {
            id: format!("PO-{obligation_seq:03}"),
            category: "abi".to_string(),
            func: None,
            line: sdef.line,
            description: format!(
                "`repr(C) struct {name}` matches {target} C ABI (size={}, align={}, _Static_assert verified)",
                lay.size, lay.align
            ),
        });
    }
    let struct_order = topo_order_repr_c_structs(&module.repr_c_structs);

    // 5. Build local function signature map and verify all functions.
    let mut fn_sigs: HashMap<String, (Vec<TrustedType>, TrustedType)> = HashMap::new();
    for f in &module.functions {
        fn_sigs.insert(
            f.name.clone(),
            (
                f.params.iter().map(|(_, t)| t.clone()).collect(),
                f.ret_type.clone(),
            ),
        );
    }

    let mut ctx = VerifyCtx {
        module_name,
        target,
        declared_caps: &module.header.declared_caps,
        structs: &module.repr_c_structs,
        layouts: &layouts,
        extern_fns: &module.extern_fns,
        fn_sigs: &fn_sigs,
        used_caps,
        extern_calls: BTreeMap::new(),
        callback_sites: Vec::new(),
        mmio_accesses: Vec::new(),
        asm_blocks: Vec::new(),
        obligations,
        obligation_seq,
    };

    for f in &module.functions {
        ctx.verify_fn(f).map_err(|e| e.with_module(module_name))?;
    }

    let extern_imports: Vec<ExternImportAudit> = module
        .extern_fns
        .values()
        .map(|decl| ExternImportAudit {
            name: decl.name.clone(),
            link_symbol: decl.link_symbol.clone(),
            params: decl.params.iter().map(|(_, t)| t.display_name()).collect(),
            ret_type: decl.ret_type.display_name(),
            line: decl.line,
            call_sites: ctx
                .extern_calls
                .get(&decl.name)
                .cloned()
                .unwrap_or_default(),
        })
        .collect();

    let repr_c_layouts: Vec<ReprCLayout> = struct_order
        .iter()
        .filter_map(|name| layouts.get(name).cloned())
        .collect();

    let certificate = TrustedAuditCertificate {
        module_name: module_name.to_string(),
        target,
        blake3_hex,
        rationale: module.header.rationale.clone(),
        declared_capabilities: module.header.declared_caps.iter().copied().collect(),
        used_capabilities: ctx.used_caps.into_iter().collect(),
        policy_mode,
        auditor,
        functions: module.functions.iter().map(|f| f.name.clone()).collect(),
        repr_c_layouts,
        extern_imports,
        callback_sites: ctx.callback_sites,
        mmio_accesses: ctx.mmio_accesses,
        asm_blocks: ctx.asm_blocks,
        proof_obligations: ctx.obligations,
    };

    Ok(VerifiedTrustedModule {
        module,
        layouts,
        struct_order,
        certificate,
    })
}

/// Convenience wrapper verifying a `trusted` PAL module using default module name `"trusted_pal"`
/// and the active host [`AbiTarget`].
pub fn verify_trusted_source(
    src: &str,
    policy: &TrustedPolicy,
) -> Result<VerifiedTrustedModule, TrustedError> {
    verify_trusted_module("trusted_pal", src, policy, AbiTarget::host())
}

// ===========================================================================
// C11 / LLVM Native Lowering & Shared Library Driver
// ===========================================================================

/// Native build outputs returned by [`compile_trusted_shared_lib`] and
/// [`compile_trusted_shared_lib_named`].
#[derive(Debug, Clone)]
pub struct TrustedNativeArtifacts {
    pub c_source: String,
    pub certificate: TrustedAuditCertificate,
    pub compiler: String,
}

fn c_reg_ident(reg: &str) -> String {
    let stripped = reg.strip_prefix('%').unwrap_or(reg);
    format!("r_{stripped}")
}

fn escape_c_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\0' => out.push_str("\\0"),
            other => out.push(other),
        }
    }
    out
}

struct CbTypedefTable {
    entries: Vec<(Vec<TrustedType>, TrustedType, String)>,
}

impl CbTypedefTable {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn intern(&mut self, params: &[TrustedType], ret: &TrustedType) -> String {
        for (p, r, name) in &self.entries {
            if p == params && r == ret {
                return name.clone();
            }
        }
        // Intern nested callback types first so typedef order is always valid.
        for p in params {
            self.collect_from_type(p);
        }
        self.collect_from_type(ret);
        let name = format!("noesis_cb_{}", self.entries.len());
        self.entries
            .push((params.to_vec(), ret.clone(), name.clone()));
        name
    }

    fn collect_from_type(&mut self, ty: &TrustedType) {
        match ty {
            TrustedType::Ptr(inner)
            | TrustedType::ConstPtr(inner)
            | TrustedType::Array(inner, _) => {
                self.collect_from_type(inner);
            }
            TrustedType::Callback { params, ret } => {
                let _ = self.intern(params, ret);
            }
            _ => {}
        }
    }

    fn lookup(&self, params: &[TrustedType], ret: &TrustedType) -> String {
        for (p, r, name) in &self.entries {
            if p == params && r == ret {
                return name.clone();
            }
        }
        unreachable!("callback typedef was not interned before codegen")
    }
}

fn c_type_expr(ty: &TrustedType, cbs: &CbTypedefTable) -> String {
    match ty {
        TrustedType::Void => "void".to_string(),
        TrustedType::Scalar(s) => s.c_type().to_string(),
        TrustedType::Ptr(inner) => format!("{} *", c_type_expr(inner, cbs)),
        TrustedType::ConstPtr(inner) => format!("const {} *", c_type_expr(inner, cbs)),
        TrustedType::Struct(name) => name.clone(),
        TrustedType::Callback { params, ret } => cbs.lookup(params, ret),
        TrustedType::Array(elem, _) => format!("{} *", c_type_expr(elem, cbs)),
        TrustedType::RoSlice(s) => format!("const {} *", s.c_type()),
        TrustedType::MutSlice(s) => format!("{} *", s.c_type()),
    }
}

fn format_c_var_decl(ty: &TrustedType, ident: &str, cbs: &CbTypedefTable) -> String {
    match ty {
        TrustedType::Array(_, _) => {
            let mut dims = Vec::new();
            let mut cur = ty;
            while let TrustedType::Array(elem, n) = cur {
                dims.push(*n);
                cur = elem;
            }
            let base = c_type_expr(cur, cbs);
            let mut suffix = String::new();
            for d in dims {
                let _ = write!(suffix, "[{d}]");
            }
            format!("{base} {ident}{suffix}")
        }
        _ => format!("{} {ident}", c_type_expr(ty, cbs)),
    }
}

fn collect_cbs_in_stmts(stmts: &[TrustedStmt], cbs: &mut CbTypedefTable) {
    for stmt in stmts {
        match stmt {
            TrustedStmt::Let { ty, rhs, .. } => {
                cbs.collect_from_type(ty);
                match rhs {
                    TrustedRhs::ZeroVal(t)
                    | TrustedRhs::ArrMake(t, _)
                    | TrustedRhs::PtrCast(t, _)
                    | TrustedRhs::PtrNull(t)
                    | TrustedRhs::SizeOf(t)
                    | TrustedRhs::AlignOf(t) => cbs.collect_from_type(t),
                    _ => {}
                }
            }
            TrustedStmt::Var { ty, .. } => cbs.collect_from_type(ty),
            TrustedStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_cbs_in_stmts(then_body, cbs);
                collect_cbs_in_stmts(else_body, cbs);
            }
            TrustedStmt::ForRange { body, .. } | TrustedStmt::WhileLt { body, .. } => {
                collect_cbs_in_stmts(body, cbs);
            }
            _ => {}
        }
    }
}

fn format_c_field_path(
    root_expr: &str,
    arrow: bool,
    root_ty: &TrustedType,
    path: &str,
    structs: &BTreeMap<String, ReprCStructDef>,
) -> String {
    let mut expr = root_expr.to_string();
    let mut cur_ty = root_ty.clone();
    let mut first = true;
    for seg in path.split('.') {
        match cur_ty {
            TrustedType::Struct(sname) => {
                if first && arrow {
                    expr.push_str("->");
                } else {
                    expr.push('.');
                }
                expr.push_str(seg);
                let sdef = &structs[&sname];
                let (_, _, fty) = sdef.fields.iter().find(|(_, n, _)| n == seg).unwrap();
                cur_ty = fty.clone();
            }
            TrustedType::Array(elem, _) => {
                let _ = write!(expr, "[{seg}]");
                cur_ty = *elem;
            }
            _ => unreachable!(),
        }
        first = false;
    }
    expr
}

fn fmt_trusted_operand(op: &TrustedOperand, expected: Option<&TrustedType>) -> String {
    match op {
        TrustedOperand::Reg(r) => c_reg_ident(r),
        TrustedOperand::Literal(lit) => match expected {
            Some(TrustedType::Scalar(ScalarType::Bool)) => lit.clone(),
            Some(TrustedType::Scalar(ScalarType::F32)) => {
                if lit.ends_with('f') {
                    lit.clone()
                } else if lit.contains('.') || lit.contains('e') || lit.contains('E') {
                    format!("{lit}f")
                } else {
                    format!("{lit}.0f")
                }
            }
            Some(TrustedType::Scalar(ScalarType::F64)) => {
                if lit.contains('.') || lit.contains('e') || lit.contains('E') {
                    lit.clone()
                } else {
                    format!("{lit}.0")
                }
            }
            Some(TrustedType::Scalar(ScalarType::U64)) => format!("((uint64_t){lit}ULL)"),
            Some(TrustedType::Scalar(ScalarType::Usize)) => format!("((size_t){lit}ULL)"),
            Some(TrustedType::Scalar(ScalarType::I64)) => format!("((int64_t){lit}LL)"),
            Some(TrustedType::Scalar(ScalarType::U32)) => format!("((uint32_t){lit}U)"),
            Some(TrustedType::Scalar(s)) => format!("(({}){lit})", s.c_type()),
            _ => lit.clone(),
        },
    }
}

/// Emits freestanding GNU C11 (`-std=gnu11`) source for a verified `trusted` PAL module,
/// including C11 `_Static_assert` ABI checks, `__asm__` symbol-aliased `extern "C"` prototypes,
/// true `volatile` MMIO pointer accesses, and GCC/Clang extended `__asm__ volatile(...)` blocks.
pub fn emit_trusted_c_source(verified: &VerifiedTrustedModule, symbol_prefix: &str) -> String {
    let module = &verified.module;
    let mut cbs = CbTypedefTable::new();
    for sdef in module.repr_c_structs.values() {
        for (_, _, fty) in &sdef.fields {
            cbs.collect_from_type(fty);
        }
    }
    for decl in module.extern_fns.values() {
        for (_, pty) in &decl.params {
            cbs.collect_from_type(pty);
        }
        cbs.collect_from_type(&decl.ret_type);
    }
    for f in &module.functions {
        for (_, pty) in &f.params {
            cbs.collect_from_type(pty);
        }
        cbs.collect_from_type(&f.ret_type);
        collect_cbs_in_stmts(&f.body, &mut cbs);
    }

    let mut out = String::new();
    out.push_str("/* Auto-generated by Noesis `!N2 trusted` Hardware & FFI Boundary */\n");
    let _ = writeln!(
        out,
        "/* Module: {} | Target: {} | BLAKE3-256: {} */",
        verified.certificate.module_name,
        verified.certificate.target,
        verified.certificate.blake3_hex
    );
    out.push_str("#include <stdint.h>\n");
    out.push_str("#include <stddef.h>\n");
    out.push_str("#include <stdbool.h>\n\n");

    // Helper macro so `__asm__` symbol aliasing stays portable on Linux ELF & macOS Mach-O.
    out.push_str("#define NOESIS_STR_HELPER(x) #x\n");
    out.push_str("#define NOESIS_STR(x) NOESIS_STR_HELPER(x)\n");
    out.push_str("#if defined(__USER_LABEL_PREFIX__)\n");
    out.push_str("#define NOESIS_ASM_SYM(name) __asm__(NOESIS_STR(__USER_LABEL_PREFIX__) name)\n");
    out.push_str("#else\n");
    out.push_str("#define NOESIS_ASM_SYM(name) __asm__(name)\n");
    out.push_str("#endif\n\n");

    // Forward-declare all `repr(C)` structs so self/mutually-recursive pointers & callbacks work.
    for sname in &verified.struct_order {
        let _ = writeln!(out, "typedef struct {sname} {sname};");
    }
    if !verified.struct_order.is_empty() {
        out.push('\n');
    }

    // Emit C callback function-pointer typedefs.
    for (params, ret, td_name) in &cbs.entries {
        let ret_c = c_type_expr(ret, &cbs);
        let p_c = if params.is_empty() {
            "void".to_string()
        } else {
            params
                .iter()
                .map(|p| c_type_expr(p, &cbs))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(out, "typedef {ret_c} (*{td_name})({p_c});");
    }
    if !cbs.entries.is_empty() {
        out.push('\n');
    }

    // Emit `repr(C)` struct bodies in topological dependency order + C11 `_Static_assert` checks.
    for sname in &verified.struct_order {
        let sdef = &module.repr_c_structs[sname];
        let layout = &verified.layouts[sname];
        let _ = writeln!(out, "struct {sname} {{");
        for (_, fname, fty) in &sdef.fields {
            let _ = writeln!(out, "  {};", format_c_var_decl(fty, fname, &cbs));
        }
        out.push_str("};\n");
        let _ = writeln!(
            out,
            "_Static_assert(sizeof({sname}) == {}, \"noesis repr(C) sizeof mismatch for {sname}\");",
            layout.size
        );
        let _ = writeln!(
            out,
            "_Static_assert(_Alignof({sname}) == {}, \"noesis repr(C) alignof mismatch for {sname}\");",
            layout.align
        );
        for fl in &layout.fields {
            let _ = writeln!(
                out,
                "_Static_assert(offsetof({sname}, {}) == {}, \"noesis repr(C) offsetof mismatch for {sname}.{}\");",
                fl.name, fl.offset, fl.name
            );
        }
        out.push('\n');
    }

    // Emit `extern "C"` declarations with `__asm__` symbol aliasing to avoid builtin/header clashes.
    for decl in module.extern_fns.values() {
        let ret_c = c_type_expr(&decl.ret_type, &cbs);
        let p_c = if decl.params.is_empty() {
            "void".to_string()
        } else {
            decl.params
                .iter()
                .map(|(_, t)| c_type_expr(t, &cbs))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(
            out,
            "extern {ret_c} noesis_ext_{}({p_c}) NOESIS_ASM_SYM(\"{}\");",
            decl.name,
            escape_c_string(&decl.link_symbol)
        );
    }
    if !module.extern_fns.is_empty() {
        out.push('\n');
    }

    // Forward-declare all local trusted functions.
    let mut fn_sigs: HashMap<String, (Vec<TrustedType>, TrustedType)> = HashMap::new();
    for f in &module.functions {
        fn_sigs.insert(
            f.name.clone(),
            (
                f.params.iter().map(|(_, t)| t.clone()).collect(),
                f.ret_type.clone(),
            ),
        );
        let _ = writeln!(out, "{};", trusted_c_fn_proto(f, symbol_prefix, &cbs));
    }
    if !module.functions.is_empty() {
        out.push('\n');
    }

    // Emit local trusted function bodies.
    for f in &module.functions {
        let _ = writeln!(out, "{} {{", trusted_c_fn_proto(f, symbol_prefix, &cbs));
        let mut reg_types: HashMap<String, TrustedType> = HashMap::new();
        for (reg, ty) in &f.params {
            reg_types.insert(reg.clone(), ty.clone());
        }
        let mut cg = TrustedCCodegen {
            prefix: symbol_prefix,
            structs: &module.repr_c_structs,
            extern_fns: &module.extern_fns,
            fn_sigs: &fn_sigs,
            cbs: &cbs,
            ret_type: &f.ret_type,
            reg_types,
            tmp_counter: 0,
        };
        cg.emit_stmts(&mut out, &f.body, 1);
        out.push_str("}\n\n");
    }

    out
}

fn trusted_c_fn_proto(f: &TrustedFn, prefix: &str, cbs: &CbTypedefTable) -> String {
    let ret_c = c_type_expr(&f.ret_type, cbs);
    let mut params = Vec::new();
    for (reg, ty) in &f.params {
        let ident = c_reg_ident(reg);
        match ty {
            TrustedType::RoSlice(s) => {
                params.push(format!(
                    "const {} *{ident}_ptr, size_t {ident}_len",
                    s.c_type()
                ));
            }
            TrustedType::MutSlice(s) => {
                params.push(format!("{} *{ident}_ptr, size_t {ident}_len", s.c_type()));
            }
            _ => {
                params.push(format!("{} {ident}", c_type_expr(ty, cbs)));
            }
        }
    }
    let param_str = if params.is_empty() {
        "void".to_string()
    } else {
        params.join(", ")
    };
    format!("{ret_c} {prefix}_{}({param_str})", f.name)
}

struct TrustedCCodegen<'a> {
    prefix: &'a str,
    structs: &'a BTreeMap<String, ReprCStructDef>,
    extern_fns: &'a BTreeMap<String, ExternFnDecl>,
    fn_sigs: &'a HashMap<String, (Vec<TrustedType>, TrustedType)>,
    cbs: &'a CbTypedefTable,
    ret_type: &'a TrustedType,
    reg_types: HashMap<String, TrustedType>,
    tmp_counter: usize,
}

impl<'a> TrustedCCodegen<'a> {
    fn format_args(&self, args: &[TrustedOperand], param_tys: &[TrustedType]) -> Vec<String> {
        let mut out = Vec::new();
        for (arg, pty) in args.iter().zip(param_tys.iter()) {
            match pty {
                TrustedType::RoSlice(_) | TrustedType::MutSlice(_) => {
                    if let TrustedOperand::Reg(r) = arg {
                        let id = c_reg_ident(r);
                        out.push(format!("{id}_ptr, {id}_len"));
                    }
                }
                _ => {
                    out.push(fmt_trusted_operand(arg, Some(pty)));
                }
            }
        }
        out
    }

    fn emit_stmts(&mut self, out: &mut String, stmts: &[TrustedStmt], indent: usize) {
        let pad = "  ".repeat(indent);
        for stmt in stmts {
            match stmt {
                TrustedStmt::Var { reg, ty, init, .. } => {
                    self.reg_types.insert(reg.clone(), ty.clone());
                    let id = c_reg_ident(reg);
                    let decl = format_c_var_decl(ty, &id, self.cbs);
                    let init_s = fmt_trusted_operand(init, Some(ty));
                    let _ = writeln!(out, "{pad}{decl} = {init_s};");
                }
                TrustedStmt::Set { reg, val, .. } => {
                    let ty = self.reg_types.get(reg).cloned();
                    let id = c_reg_ident(reg);
                    let val_s = fmt_trusted_operand(val, ty.as_ref());
                    let _ = writeln!(out, "{pad}{id} = {val_s};");
                }
                TrustedStmt::SliceStore {
                    slice_reg,
                    index,
                    val,
                    ..
                } => {
                    let elem_ty = match self.reg_types.get(slice_reg) {
                        Some(TrustedType::MutSlice(s)) => TrustedType::Scalar(*s),
                        _ => unreachable!(),
                    };
                    let id = c_reg_ident(slice_reg);
                    let idx_s =
                        fmt_trusted_operand(index, Some(&TrustedType::Scalar(ScalarType::Usize)));
                    let val_s = fmt_trusted_operand(val, Some(&elem_ty));
                    let _ = writeln!(out, "{pad}{id}_ptr[{idx_s}] = {val_s};");
                }
                TrustedStmt::PtrFieldSet {
                    ptr_reg, path, val, ..
                } => {
                    let inner_ty = self.reg_types[ptr_reg].pointee().unwrap().clone();
                    let id = c_reg_ident(ptr_reg);
                    let lhs = format_c_field_path(&id, true, &inner_ty, path, self.structs);
                    let fty = resolve_path_ty(&inner_ty, path, self.structs);
                    let val_s = fmt_trusted_operand(val, Some(&fty));
                    let _ = writeln!(out, "{pad}{lhs} = {val_s};");
                }
                TrustedStmt::PtrStore {
                    ptr_reg,
                    index,
                    val,
                    ..
                } => {
                    let elem_ty = self.reg_types[ptr_reg].pointee().unwrap().clone();
                    let id = c_reg_ident(ptr_reg);
                    let idx_s =
                        fmt_trusted_operand(index, Some(&TrustedType::Scalar(ScalarType::Usize)));
                    let val_s = fmt_trusted_operand(val, Some(&elem_ty));
                    let _ = writeln!(out, "{pad}{id}[{idx_s}] = {val_s};");
                }
                TrustedStmt::CallVoid { callee, args, .. } => {
                    let (ptys, _) = &self.fn_sigs[callee];
                    let c_args = self.format_args(args, ptys);
                    let _ = writeln!(out, "{pad}{}_{callee}({});", self.prefix, c_args.join(", "));
                }
                TrustedStmt::ExternCallVoid { callee, args, .. } => {
                    let decl = &self.extern_fns[callee];
                    let ptys: Vec<TrustedType> =
                        decl.params.iter().map(|(_, t)| t.clone()).collect();
                    let c_args = self.format_args(args, &ptys);
                    let _ = writeln!(out, "{pad}noesis_ext_{callee}({});", c_args.join(", "));
                }
                TrustedStmt::CbCallVoid { cb_reg, args, .. } => {
                    let TrustedType::Callback { params, .. } = self.reg_types[cb_reg].clone()
                    else {
                        unreachable!()
                    };
                    let c_args = self.format_args(args, &params);
                    let _ = writeln!(out, "{pad}{}({});", c_reg_ident(cb_reg), c_args.join(", "));
                }
                TrustedStmt::VolatileSt {
                    ty,
                    base,
                    byte_offset,
                    val,
                    ..
                } => {
                    let base_s = fmt_trusted_operand(base, None);
                    let off_s = fmt_trusted_operand(
                        byte_offset,
                        Some(&TrustedType::Scalar(ScalarType::Usize)),
                    );
                    let val_s = fmt_trusted_operand(val, Some(&TrustedType::Scalar(*ty)));
                    let c_ty = ty.c_type();
                    let _ = writeln!(
                        out,
                        "{pad}*(volatile {c_ty} *)(uintptr_t)((uintptr_t)({base_s}) + (size_t)({off_s})) = {val_s};"
                    );
                }
                TrustedStmt::Asm(asm) => {
                    for o in &asm.outputs {
                        self.reg_types.insert(o.reg.clone(), o.ty.clone());
                        let id = c_reg_ident(&o.reg);
                        let decl = format_c_var_decl(&o.ty, &id, self.cbs);
                        let _ = writeln!(out, "{pad}{decl} = ({})0;", c_type_expr(&o.ty, self.cbs));
                    }
                    let outs: Vec<String> = asm
                        .outputs
                        .iter()
                        .map(|o| {
                            format!(
                                "\"{}\"({})",
                                escape_c_string(&o.constraint),
                                c_reg_ident(&o.reg)
                            )
                        })
                        .collect();
                    let ins: Vec<String> = asm
                        .inputs
                        .iter()
                        .map(|i| {
                            let op_s = fmt_trusted_operand(&i.operand, None);
                            format!("\"{}\"({op_s})", escape_c_string(&i.constraint))
                        })
                        .collect();
                    let clobs: Vec<String> = asm
                        .clobbers
                        .iter()
                        .map(|c| format!("\"{}\"", escape_c_string(c)))
                        .collect();
                    let tpl = escape_c_string(&asm.template);
                    if outs.is_empty() && ins.is_empty() && clobs.is_empty() {
                        let _ = writeln!(out, "{pad}__asm__ volatile(\"{tpl}\");");
                    } else {
                        let _ = writeln!(
                            out,
                            "{pad}__asm__ volatile(\"{tpl}\" : {} : {} : {});",
                            outs.join(", "),
                            ins.join(", "),
                            clobs.join(", ")
                        );
                    }
                }
                TrustedStmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    let c_s =
                        fmt_trusted_operand(cond, Some(&TrustedType::Scalar(ScalarType::Bool)));
                    let _ = writeln!(out, "{pad}if ({c_s}) {{");
                    self.emit_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                TrustedStmt::ForRange {
                    idx_reg,
                    start,
                    end,
                    body,
                    ..
                } => {
                    self.tmp_counter += 1;
                    let tid = self.tmp_counter;
                    self.reg_types
                        .insert(idx_reg.clone(), TrustedType::Scalar(ScalarType::Usize));
                    let id = c_reg_ident(idx_reg);
                    let s_s =
                        fmt_trusted_operand(start, Some(&TrustedType::Scalar(ScalarType::Usize)));
                    let e_s =
                        fmt_trusted_operand(end, Some(&TrustedType::Scalar(ScalarType::Usize)));
                    let _ = writeln!(out, "{pad}const size_t noesis_end_{tid} = {e_s};");
                    let _ = writeln!(
                        out,
                        "{pad}for (size_t {id} = {s_s}; {id} < noesis_end_{tid}; ++{id}) {{"
                    );
                    self.emit_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                TrustedStmt::WhileLt { lhs, rhs, body, .. } => {
                    let lt = match lhs {
                        TrustedOperand::Reg(r) => self.reg_types.get(r),
                        _ => None,
                    };
                    let rt = match rhs {
                        TrustedOperand::Reg(r) => self.reg_types.get(r),
                        _ => None,
                    };
                    let ty = lt.or(rt).cloned();
                    let ls = fmt_trusted_operand(lhs, ty.as_ref());
                    let rs = fmt_trusted_operand(rhs, ty.as_ref());
                    let _ = writeln!(out, "{pad}while ({ls} < {rs}) {{");
                    self.emit_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                TrustedStmt::Break { .. } => {
                    let _ = writeln!(out, "{pad}break;");
                }
                TrustedStmt::Continue { .. } => {
                    let _ = writeln!(out, "{pad}continue;");
                }
                TrustedStmt::Return { val, .. } => match val {
                    None => {
                        let _ = writeln!(out, "{pad}return;");
                    }
                    Some(v) => {
                        let vs = fmt_trusted_operand(v, Some(self.ret_type));
                        let _ = writeln!(out, "{pad}return {vs};");
                    }
                },
                TrustedStmt::Let { reg, ty, rhs, .. } => {
                    self.reg_types.insert(reg.clone(), ty.clone());
                    self.emit_let(out, indent, reg, ty, rhs);
                }
            }
        }
    }

    fn emit_let(
        &mut self,
        out: &mut String,
        indent: usize,
        reg: &str,
        ty: &TrustedType,
        rhs: &TrustedRhs,
    ) {
        let pad = "  ".repeat(indent);
        let id = c_reg_ident(reg);
        let decl = format_c_var_decl(ty, &id, self.cbs);

        match rhs {
            TrustedRhs::Const(op) => {
                let s = fmt_trusted_operand(op, Some(ty));
                let _ = writeln!(out, "{pad}{decl} = {s};");
            }
            TrustedRhs::BinOp(op, a, b) => {
                let as_s = fmt_trusted_operand(a, Some(ty));
                let bs_s = fmt_trusted_operand(b, Some(ty));
                let expr = match op.as_str() {
                    "add" => format!("({as_s} + {bs_s})"),
                    "sub" => format!("({as_s} - {bs_s})"),
                    "mul" => format!("({as_s} * {bs_s})"),
                    "div" => format!("({as_s} / {bs_s})"),
                    "rem" => format!("({as_s} % {bs_s})"),
                    "and" => format!("({as_s} & {bs_s})"),
                    "or" => format!("({as_s} | {bs_s})"),
                    "xor" => format!("({as_s} ^ {bs_s})"),
                    "shl" => format!("({as_s} << {bs_s})"),
                    "shr" => format!("({as_s} >> {bs_s})"),
                    "min" => format!("(({as_s}) < ({bs_s}) ? ({as_s}) : ({bs_s}))"),
                    "max" => format!("(({as_s}) > ({bs_s}) ? ({as_s}) : ({bs_s}))"),
                    _ => unreachable!(),
                };
                let _ = writeln!(out, "{pad}{decl} = ({}){expr};", c_type_expr(ty, self.cbs));
            }
            TrustedRhs::UnaryOp(op, x) => {
                let xs = fmt_trusted_operand(x, Some(ty));
                let expr = match op.as_str() {
                    "neg" => format!("(-({xs}))"),
                    "not" => {
                        if *ty == TrustedType::Scalar(ScalarType::Bool) {
                            format!("(!({xs}))")
                        } else {
                            format!("(~({xs}))")
                        }
                    }
                    "abs" => format!("(({xs}) < 0 ? -({xs}) : ({xs}))"),
                    _ => unreachable!(),
                };
                let _ = writeln!(out, "{pad}{decl} = ({}){expr};", c_type_expr(ty, self.cbs));
            }
            TrustedRhs::Cmp(op, a, b) => {
                let at = match a {
                    TrustedOperand::Reg(r) => self.reg_types.get(r).cloned(),
                    _ => None,
                };
                let bt = match b {
                    TrustedOperand::Reg(r) => self.reg_types.get(r).cloned(),
                    _ => None,
                };
                let cmp_ty = at.or(bt);
                let as_s = fmt_trusted_operand(a, cmp_ty.as_ref());
                let bs_s = fmt_trusted_operand(b, cmp_ty.as_ref());
                let sym = match op.as_str() {
                    "eq" => "==",
                    "ne" => "!=",
                    "lt" => "<",
                    "le" => "<=",
                    "gt" => ">",
                    "ge" => ">=",
                    _ => unreachable!(),
                };
                let _ = writeln!(out, "{pad}{decl} = ({as_s} {sym} {bs_s});");
            }
            TrustedRhs::Sel(cond, t_val, f_val) => {
                let cs = fmt_trusted_operand(cond, Some(&TrustedType::Scalar(ScalarType::Bool)));
                let ts = fmt_trusted_operand(t_val, Some(ty));
                let fs = fmt_trusted_operand(f_val, Some(ty));
                let _ = writeln!(out, "{pad}{decl} = ({cs} ? {ts} : {fs});");
            }
            TrustedRhs::Cast(target, x) => {
                let src_ty = match x {
                    TrustedOperand::Reg(r) => self.reg_types.get(r).cloned(),
                    _ => None,
                };
                let xs = fmt_trusted_operand(x, src_ty.as_ref());
                if src_ty.as_ref().is_some_and(TrustedType::is_pointer) {
                    let _ = writeln!(out, "{pad}{decl} = ({})(uintptr_t)({xs});", target.c_type());
                } else {
                    let _ = writeln!(out, "{pad}{decl} = ({})({xs});", target.c_type());
                }
            }
            TrustedRhs::Len(slice_reg) => {
                let _ = writeln!(out, "{pad}{decl} = {}_len;", c_reg_ident(slice_reg));
            }
            TrustedRhs::SliceAsPtr(slice_reg) => {
                let _ = writeln!(
                    out,
                    "{pad}{decl} = ({})({}_ptr);",
                    c_type_expr(ty, self.cbs),
                    c_reg_ident(slice_reg)
                );
            }
            TrustedRhs::SliceLoad(slice_reg, idx) => {
                let idx_s = fmt_trusted_operand(idx, Some(&TrustedType::Scalar(ScalarType::Usize)));
                let _ = writeln!(
                    out,
                    "{pad}{decl} = {}_ptr[{idx_s}];",
                    c_reg_ident(slice_reg)
                );
            }
            TrustedRhs::StructMake(sname, args) => {
                let sdef = &self.structs[sname];
                let mut field_inits = Vec::with_capacity(args.len());
                for (arg, (_, fname, fty)) in args.iter().zip(sdef.fields.iter()) {
                    if matches!(fty, TrustedType::Array(_, _)) {
                        // In C, copying an array local into a struct initializer is done via assignment/copy below.
                        field_inits.push(format!(".{fname} = {{0}}"));
                    } else {
                        field_inits.push(format!(
                            ".{fname} = {}",
                            fmt_trusted_operand(arg, Some(fty))
                        ));
                    }
                }
                let _ = writeln!(
                    out,
                    "{pad}{decl} = ({sname}){{ {} }};",
                    field_inits.join(", ")
                );
                for (arg, (_, fname, fty)) in args.iter().zip(sdef.fields.iter()) {
                    if let TrustedType::Array(_, n) = fty {
                        if let TrustedOperand::Reg(ar) = arg {
                            let aid = c_reg_ident(ar);
                            self.tmp_counter += 1;
                            let tid = self.tmp_counter;
                            let _ = writeln!(
                                out,
                                "{pad}for (size_t noesis_ai_{tid} = 0; noesis_ai_{tid} < {n}ULL; ++noesis_ai_{tid}) {{ {id}.{fname}[noesis_ai_{tid}] = {aid}[noesis_ai_{tid}]; }}"
                            );
                        }
                    }
                }
            }
            TrustedRhs::ArrMake(arr_ty, args) => {
                let TrustedType::Array(elem_ty, _) = arr_ty else {
                    unreachable!()
                };
                let elems: Vec<String> = args
                    .iter()
                    .map(|a| fmt_trusted_operand(a, Some(elem_ty)))
                    .collect();
                let _ = writeln!(out, "{pad}{decl} = {{ {} }};", elems.join(", "));
            }
            TrustedRhs::ZeroVal(zty) => match zty {
                TrustedType::Struct(_) | TrustedType::Array(_, _) => {
                    let _ = writeln!(out, "{pad}{decl} = {{0}};");
                }
                TrustedType::Ptr(_) | TrustedType::ConstPtr(_) | TrustedType::Callback { .. } => {
                    let _ = writeln!(out, "{pad}{decl} = ({})0;", c_type_expr(zty, self.cbs));
                }
                TrustedType::Scalar(s) => {
                    let _ = writeln!(out, "{pad}{decl} = {};", s.zero_c_literal());
                }
                _ => unreachable!(),
            },
            TrustedRhs::FieldGet(sreg, path) => {
                let sty = self.reg_types[sreg].clone();
                let expr = format_c_field_path(&c_reg_ident(sreg), false, &sty, path, self.structs);
                if let TrustedType::Array(_, n) = ty {
                    let _ = writeln!(out, "{pad}{decl} = {{0}};");
                    self.tmp_counter += 1;
                    let tid = self.tmp_counter;
                    let _ = writeln!(
                        out,
                        "{pad}for (size_t noesis_ai_{tid} = 0; noesis_ai_{tid} < {n}ULL; ++noesis_ai_{tid}) {{ {id}[noesis_ai_{tid}] = {expr}[noesis_ai_{tid}]; }}"
                    );
                } else {
                    let _ = writeln!(out, "{pad}{decl} = {expr};");
                }
            }
            TrustedRhs::FieldSet(sreg, path, val) => {
                let sty = self.reg_types[sreg].clone();
                let fty = resolve_path_ty(&sty, path, self.structs);
                let _ = writeln!(out, "{pad}{decl} = {};", c_reg_ident(sreg));
                let lhs = format_c_field_path(&id, false, &sty, path, self.structs);
                let vs = fmt_trusted_operand(val, Some(&fty));
                let _ = writeln!(out, "{pad}{lhs} = {vs};");
            }
            TrustedRhs::AddrOf(target_reg) => {
                let _ = writeln!(
                    out,
                    "{pad}{decl} = ({})(&{});",
                    c_type_expr(ty, self.cbs),
                    c_reg_ident(target_reg)
                );
            }
            TrustedRhs::PtrFieldGet(ptr_reg, path) => {
                let inner_ty = self.reg_types[ptr_reg].pointee().unwrap().clone();
                let expr =
                    format_c_field_path(&c_reg_ident(ptr_reg), true, &inner_ty, path, self.structs);
                if let TrustedType::Array(_, n) = ty {
                    let _ = writeln!(out, "{pad}{decl} = {{0}};");
                    self.tmp_counter += 1;
                    let tid = self.tmp_counter;
                    let _ = writeln!(
                        out,
                        "{pad}for (size_t noesis_ai_{tid} = 0; noesis_ai_{tid} < {n}ULL; ++noesis_ai_{tid}) {{ {id}[noesis_ai_{tid}] = {expr}[noesis_ai_{tid}]; }}"
                    );
                } else {
                    let _ = writeln!(out, "{pad}{decl} = {expr};");
                }
            }
            TrustedRhs::PtrLoad(ptr_reg, idx) => {
                let idx_s = fmt_trusted_operand(idx, Some(&TrustedType::Scalar(ScalarType::Usize)));
                let _ = writeln!(out, "{pad}{decl} = {}[{idx_s}];", c_reg_ident(ptr_reg));
            }
            TrustedRhs::PtrAdd(ptr_reg, count) => {
                let cnt_s =
                    fmt_trusted_operand(count, Some(&TrustedType::Scalar(ScalarType::Usize)));
                let _ = writeln!(out, "{pad}{decl} = ({} + {cnt_s});", c_reg_ident(ptr_reg));
            }
            TrustedRhs::PtrByteAdd(ptr_reg, bytes) => {
                let b_s = fmt_trusted_operand(bytes, Some(&TrustedType::Scalar(ScalarType::Usize)));
                let c_ty = c_type_expr(ty, self.cbs);
                let _ = writeln!(
                    out,
                    "{pad}{decl} = ({c_ty})((uintptr_t)({}) + (size_t)({b_s}));",
                    c_reg_ident(ptr_reg)
                );
            }
            TrustedRhs::PtrCast(target_ty, src_reg) => {
                let c_ty = c_type_expr(target_ty, self.cbs);
                let src_is_ptr = self.reg_types[src_reg].is_pointer();
                if src_is_ptr {
                    let _ = writeln!(out, "{pad}{decl} = ({c_ty})({});", c_reg_ident(src_reg));
                } else {
                    let _ = writeln!(
                        out,
                        "{pad}{decl} = ({c_ty})(uintptr_t)({});",
                        c_reg_ident(src_reg)
                    );
                }
            }
            TrustedRhs::PtrNull(pty) => {
                let _ = writeln!(out, "{pad}{decl} = ({})0;", c_type_expr(pty, self.cbs));
            }
            TrustedRhs::PtrIsNull(ptr_reg) => {
                let _ = writeln!(out, "{pad}{decl} = ({} == 0);", c_reg_ident(ptr_reg));
            }
            TrustedRhs::SizeOf(sty) => {
                let _ = writeln!(
                    out,
                    "{pad}{decl} = sizeof({});",
                    format_c_var_decl(sty, "", self.cbs).trim()
                );
            }
            TrustedRhs::AlignOf(sty) => {
                let _ = writeln!(
                    out,
                    "{pad}{decl} = _Alignof({});",
                    format_c_var_decl(sty, "", self.cbs).trim()
                );
            }
            TrustedRhs::Call(callee, args) => {
                let (ptys, _) = &self.fn_sigs[callee];
                let c_args = self.format_args(args, ptys);
                let _ = writeln!(
                    out,
                    "{pad}{decl} = {}_{callee}({});",
                    self.prefix,
                    c_args.join(", ")
                );
            }
            TrustedRhs::ExternCall(callee, args) => {
                let edecl = &self.extern_fns[callee];
                let ptys: Vec<TrustedType> = edecl.params.iter().map(|(_, t)| t.clone()).collect();
                let c_args = self.format_args(args, &ptys);
                let _ = writeln!(
                    out,
                    "{pad}{decl} = noesis_ext_{callee}({});",
                    c_args.join(", ")
                );
            }
            TrustedRhs::FnPtr(target_fn) => {
                let _ = writeln!(out, "{pad}{decl} = &{}_{target_fn};", self.prefix);
            }
            TrustedRhs::CbCall(cb_reg, args) => {
                let TrustedType::Callback { params, .. } = self.reg_types[cb_reg].clone() else {
                    unreachable!()
                };
                let c_args = self.format_args(args, &params);
                let _ = writeln!(
                    out,
                    "{pad}{decl} = {}({});",
                    c_reg_ident(cb_reg),
                    c_args.join(", ")
                );
            }
            TrustedRhs::VolatileLd {
                ty: mty,
                base,
                byte_offset,
            } => {
                let base_s = fmt_trusted_operand(base, None);
                let off_s =
                    fmt_trusted_operand(byte_offset, Some(&TrustedType::Scalar(ScalarType::Usize)));
                let c_ty = mty.c_type();
                let _ = writeln!(
                    out,
                    "{pad}{decl} = *(const volatile {c_ty} *)(uintptr_t)((uintptr_t)({base_s}) + (size_t)({off_s}));"
                );
            }
        }
    }
}

fn resolve_path_ty(
    root_ty: &TrustedType,
    path: &str,
    structs: &BTreeMap<String, ReprCStructDef>,
) -> TrustedType {
    let mut cur = root_ty.clone();
    for seg in path.split('.') {
        match cur {
            TrustedType::Struct(sname) => {
                let sdef = &structs[&sname];
                let (_, _, fty) = sdef.fields.iter().find(|(_, n, _)| n == seg).unwrap();
                cur = fty.clone();
            }
            TrustedType::Array(elem, _) => {
                cur = *elem;
            }
            _ => unreachable!(),
        }
    }
    cur
}

fn detect_trusted_compiler() -> Result<String, TrustedError> {
    for candidate in ["clang-18", "clang", "gcc", "cc"] {
        if let Ok(out) = Command::new(candidate).arg("--version").output() {
            if out.status.success() {
                return Ok(candidate.to_string());
            }
        }
    }
    Err(TrustedError::other(
        "E0001",
        TrustedErrorKind::CodegenError,
        None,
        "no native C11/LLVM compiler found on PATH (tried `clang-18`, `clang`, `gcc`, `cc`)",
        "install `clang-18` or `clang`",
    ))
}

/// Verifies a `!N2 trusted` PAL module under `policy` and compiles it to a native `.so` shared
/// library via `clang-18 -O3 -march=native` (returning both generated C11 source and the
/// machine-auditable [`TrustedAuditCertificate`]).
pub fn compile_trusted_shared_lib(
    src: &str,
    policy: &TrustedPolicy,
    prefix: &str,
    out_so: &Path,
) -> Result<TrustedNativeArtifacts, TrustedError> {
    compile_trusted_shared_lib_named("trusted_pal", src, policy, prefix, out_so)
}

/// Verifies a named `!N2 trusted` PAL module under `policy` (required when pinning by module name
/// in [`TrustedManifestPolicy`]) and compiles it to a native `.so` shared library via
/// `clang-18 -O3 -march=native`.
pub fn compile_trusted_shared_lib_named(
    module_name: &str,
    src: &str,
    policy: &TrustedPolicy,
    prefix: &str,
    out_so: &Path,
) -> Result<TrustedNativeArtifacts, TrustedError> {
    let verified = verify_trusted_module(module_name, src, policy, AbiTarget::host())?;
    let c_source = emit_trusted_c_source(&verified, prefix);

    let tmp_c = out_so.with_extension("noesis_trusted.c");
    fs::write(&tmp_c, &c_source).map_err(|e| {
        TrustedError::other(
            "E0001",
            TrustedErrorKind::CodegenError,
            None,
            format!(
                "failed to write temporary trusted C file `{}`: {e}",
                tmp_c.display()
            ),
            "ensure the output directory is writable",
        )
    })?;

    let compiler = detect_trusted_compiler()?;
    let output = Command::new(&compiler)
        .args([
            "-std=gnu11",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
        ])
        .arg(&tmp_c)
        .arg("-o")
        .arg(out_so)
        .output()
        .map_err(|e| {
            TrustedError::other(
                "E0001",
                TrustedErrorKind::CodegenError,
                None,
                format!("failed to spawn `{compiler}`: {e}"),
                "verify compiler installation",
            )
        })?;

    let _ = fs::remove_file(&tmp_c);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(TrustedError::other(
            "E0001",
            TrustedErrorKind::CodegenError,
            None,
            format!("native backend `{compiler}` failed:\n{stderr}"),
            "check `repr(C)` layout, `extern \"C\"` signature, or inline `asm` syntax",
        ));
    }

    Ok(TrustedNativeArtifacts {
        c_source,
        certificate: verified.certificate,
        compiler,
    })
}

/// Lowers a verified `trusted` PAL module to optimized `-O3` LLVM IR via `clang-18 -S -emit-llvm`
/// (useful for machine-verifying `load volatile` / `store volatile` and inline `asm` preservation).
pub fn emit_trusted_llvm_ir(
    src: &str,
    policy: &TrustedPolicy,
    prefix: &str,
) -> Result<String, TrustedError> {
    let verified = verify_trusted_module("trusted_pal", src, policy, AbiTarget::host())?;
    let c_source = emit_trusted_c_source(&verified, prefix);

    let compiler = ["clang-18", "clang"]
        .into_iter()
        .find(|cand| {
            Command::new(cand)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        })
        .ok_or_else(|| {
            TrustedError::other(
                "E0001",
                TrustedErrorKind::CodegenError,
                None,
                "`clang-18` / `clang` is required to emit LLVM IR",
                "install `clang-18`",
            )
        })?;

    let mut child = Command::new(compiler)
        .args([
            "-std=gnu11",
            "-O3",
            "-march=native",
            "-S",
            "-emit-llvm",
            "-x",
            "c",
            "-",
            "-o",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            TrustedError::other(
                "E0001",
                TrustedErrorKind::CodegenError,
                None,
                format!("failed to invoke `{compiler}` for LLVM IR emission: {e}"),
                "check clang installation",
            )
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write as _;
        let _ = stdin.write_all(c_source.as_bytes());
    }
    let output = child.wait_with_output().map_err(|e| {
        TrustedError::other(
            "E0001",
            TrustedErrorKind::CodegenError,
            None,
            format!("failed waiting for `{compiler}`: {e}"),
            "check clang installation",
        )
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(TrustedError::other(
            "E0001",
            TrustedErrorKind::CodegenError,
            None,
            format!("LLVM IR emission failed:\n{stderr}"),
            "inspect generated C11 source",
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

// ===========================================================================
// `noesis lens` Human & JSON Audit Certificate Renderers
// ===========================================================================

/// Renders a human-readable `noesis lens` formal audit certificate listing every `repr(C)`
/// layout, `extern "C"` import, callback site, `volatile` MMIO access, inline `asm` block,
/// BLAKE3-256 module digest, and explicit proof obligation.
pub fn render_trusted_lens_report(cert: &TrustedAuditCertificate) -> String {
    let mut out = String::new();
    out.push_str("========================================================================\n");
    out.push_str("  NOESIS (!N2 TRUSTED PAL) — HARDWARE & FFI BOUNDARY AUDIT CERTIFICATE\n");
    out.push_str("========================================================================\n");
    let _ = writeln!(out, "  Module Name                 : {}", cert.module_name);
    let _ = writeln!(out, "  Target ABI                  : {}", cert.target);
    let _ = writeln!(out, "  BLAKE3-256 Content Digest   : {}", cert.blake3_hex);
    let _ = writeln!(out, "  Policy Enforcement          : {}", cert.policy_mode);
    if let Some(auditor) = &cert.auditor {
        let _ = writeln!(out, "  Manifest Auditor            : {auditor}");
    }
    if let Some(rationale) = &cert.rationale {
        let _ = writeln!(out, "  Declared Rationale          : {rationale}");
    }
    let decl_caps: Vec<&str> = cert
        .declared_capabilities
        .iter()
        .map(|c| c.as_str())
        .collect();
    let used_caps: Vec<&str> = cert.used_capabilities.iter().map(|c| c.as_str()).collect();
    let _ = writeln!(
        out,
        "  Declared Capabilities       : [{}]",
        decl_caps.join(", ")
    );
    let _ = writeln!(
        out,
        "  Active Capabilities Used    : [{}]",
        used_caps.join(", ")
    );
    let _ = writeln!(
        out,
        "  Audit Surface Summary       : {} fn(s), {} repr(C), {} extern \"C\", {} cb, {} MMIO, {} asm",
        cert.functions.len(),
        cert.repr_c_layouts.len(),
        cert.extern_imports.len(),
        cert.callback_sites.len(),
        cert.mmio_accesses.len(),
        cert.asm_blocks.len()
    );

    if !cert.repr_c_layouts.is_empty() {
        out.push_str("\n[repr(C) Struct ABI Layouts]\n");
        for lay in &cert.repr_c_layouts {
            let _ = writeln!(
                out,
                "  • struct {} (target={}, size={} B, align={} B)",
                lay.name, lay.target, lay.size, lay.align
            );
            for fl in &lay.fields {
                let _ = writeln!(
                    out,
                    "      +{:<4} {:<18} : {:<20} (size={} B, align={} B)",
                    fl.offset, fl.name, fl.ty_name, fl.size, fl.align
                );
            }
        }
    }

    if !cert.extern_imports.is_empty() {
        out.push_str("\n[extern \"C\" Foreign Symbol Imports]\n");
        for imp in &cert.extern_imports {
            let calls: Vec<String> = imp
                .call_sites
                .iter()
                .map(|(f, l)| format!("{f}:L{l}"))
                .collect();
            let _ = writeln!(
                out,
                "  • extern \"C\" fn {} (sym=\"{}\") ({}) -> {} [L{}, calls: {}]",
                imp.name,
                imp.link_symbol,
                imp.params.join(", "),
                imp.ret_type,
                imp.line,
                if calls.is_empty() {
                    "none".to_string()
                } else {
                    calls.join(", ")
                }
            );
        }
    }

    if !cert.callback_sites.is_empty() {
        out.push_str("\n[C-ABI Callback Boundary Sites]\n");
        for (func, line, sig) in &cert.callback_sites {
            let _ = writeln!(out, "  • {func}:L{line} | {sig}");
        }
    }

    if !cert.mmio_accesses.is_empty() {
        out.push_str("\n[Hardware MMIO Volatile Accesses]\n");
        for m in &cert.mmio_accesses {
            let kind = if m.is_store {
                "volatile_st"
            } else {
                "volatile_ld"
            };
            let off_str = match m.const_byte_offset {
                Some(o) => format!("const_offset=+{o} (statically aligned)"),
                None => "dynamic_offset (runtime alignment obligation)".to_string(),
            };
            let _ = writeln!(
                out,
                "  • {}:L{} | {} {} (align={} B, {})",
                m.func, m.line, kind, m.access_type, m.align_bytes, off_str
            );
        }
    }

    if !cert.asm_blocks.is_empty() {
        out.push_str("\n[Structured Inline Assembly Blocks]\n");
        for a in &cert.asm_blocks {
            let _ = writeln!(
                out,
                "  • {}:L{} | asm \"{}\" | out={} | in={} | clobber=[{}]",
                a.func,
                a.line,
                a.template,
                a.outputs.len(),
                a.inputs.len(),
                a.clobbers.join(", ")
            );
        }
    }

    out.push_str("\n[Explicit Human/Machine Proof Obligations]\n");
    if cert.proof_obligations.is_empty() {
        out.push_str("  (none — pure trusted PAL wrapper)\n");
    } else {
        for po in &cert.proof_obligations {
            let loc = match &po.func {
                Some(f) => format!("{f}:L{}", po.line),
                None => format!("L{}", po.line),
            };
            let _ = writeln!(
                out,
                "  • [{}] ({}, {loc}) {}",
                po.id, po.category, po.description
            );
        }
    }

    out.push_str("========================================================================\n");
    out
}

/// Renders a strict RFC 8259 JSON representation of [`TrustedAuditCertificate`] for CI policy
/// engines, manifest auditors, and AI agent consumption (zero external crate dependencies).
pub fn render_trusted_lens_json(cert: &TrustedAuditCertificate) -> String {
    let mut out = String::new();
    out.push('{');
    let _ = write!(
        out,
        "\"module\":\"{}\",\"target\":\"{}\",\"blake3\":\"{}\",\"policy_mode\":\"{}\",",
        escape_json_str(&cert.module_name),
        cert.target.as_str(),
        cert.blake3_hex,
        escape_json_str(&cert.policy_mode)
    );
    match &cert.rationale {
        Some(r) => {
            let _ = write!(out, "\"rationale\":\"{}\",", escape_json_str(r));
        }
        None => out.push_str("\"rationale\":null,"),
    }
    match &cert.auditor {
        Some(a) => {
            let _ = write!(out, "\"auditor\":\"{}\",", escape_json_str(a));
        }
        None => out.push_str("\"auditor\":null,"),
    }

    out.push_str("\"declared_capabilities\":[");
    for (i, c) in cert.declared_capabilities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", c.as_str());
    }
    out.push_str("],\"used_capabilities\":[");
    for (i, c) in cert.used_capabilities.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", c.as_str());
    }
    out.push_str("],\"functions\":[");
    for (i, f) in cert.functions.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", escape_json_str(f));
    }
    out.push_str("],\"repr_c_layouts\":[");
    for (i, lay) in cert.repr_c_layouts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"target\":\"{}\",\"size\":{},\"align\":{},\"fields\":[",
            escape_json_str(&lay.name),
            lay.target.as_str(),
            lay.size,
            lay.align
        );
        for (j, fl) in lay.fields.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":\"{}\",\"type\":\"{}\",\"offset\":{},\"size\":{},\"align\":{}}}",
                escape_json_str(&fl.name),
                escape_json_str(&fl.ty_name),
                fl.offset,
                fl.size,
                fl.align
            );
        }
        out.push_str("]}");
    }
    out.push_str("],\"extern_imports\":[");
    for (i, imp) in cert.extern_imports.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"link_symbol\":\"{}\",\"line\":{},\"ret_type\":\"{}\",\"params\":[",
            escape_json_str(&imp.name),
            escape_json_str(&imp.link_symbol),
            imp.line,
            escape_json_str(&imp.ret_type)
        );
        for (j, p) in imp.params.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", escape_json_str(p));
        }
        out.push_str("],\"call_sites\":[");
        for (j, (cf, cl)) in imp.call_sites.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"func\":\"{}\",\"line\":{}}}",
                escape_json_str(cf),
                cl
            );
        }
        out.push_str("]}");
    }
    out.push_str("],\"callback_sites\":[");
    for (i, (f, l, sig)) in cert.callback_sites.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"func\":\"{}\",\"line\":{},\"signature\":\"{}\"}}",
            escape_json_str(f),
            l,
            escape_json_str(sig)
        );
    }
    out.push_str("],\"mmio_accesses\":[");
    for (i, m) in cert.mmio_accesses.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let kind = if m.is_store {
            "volatile_st"
        } else {
            "volatile_ld"
        };
        let off_json = match m.const_byte_offset {
            Some(o) => o.to_string(),
            None => "null".to_string(),
        };
        let _ = write!(
            out,
            "{{\"func\":\"{}\",\"line\":{},\"op\":\"{kind}\",\"type\":\"{}\",\"align\":{},\"const_byte_offset\":{off_json},\"statically_aligned\":{}}}",
            escape_json_str(&m.func),
            m.line,
            escape_json_str(&m.access_type),
            m.align_bytes,
            m.statically_aligned
        );
    }
    out.push_str("],\"asm_blocks\":[");
    for (i, a) in cert.asm_blocks.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"func\":\"{}\",\"line\":{},\"template\":\"{}\",\"outputs\":[",
            escape_json_str(&a.func),
            a.line,
            escape_json_str(&a.template)
        );
        for (j, (r, t, c)) in a.outputs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"reg\":\"{}\",\"type\":\"{}\",\"constraint\":\"{}\"}}",
                escape_json_str(r),
                escape_json_str(t),
                escape_json_str(c)
            );
        }
        out.push_str("],\"inputs\":[");
        for (j, (op, c)) in a.inputs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"operand\":\"{}\",\"constraint\":\"{}\"}}",
                escape_json_str(op),
                escape_json_str(c)
            );
        }
        out.push_str("],\"clobbers\":[");
        for (j, c) in a.clobbers.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\"", escape_json_str(c));
        }
        out.push_str("]}");
    }
    out.push_str("],\"proof_obligations\":[");
    for (i, po) in cert.proof_obligations.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let fn_json = match &po.func {
            Some(f) => format!("\"{}\"", escape_json_str(f)),
            None => "null".to_string(),
        };
        let _ = write!(
            out,
            "{{\"id\":\"{}\",\"category\":\"{}\",\"func\":{fn_json},\"line\":{},\"description\":\"{}\"}}",
            escape_json_str(&po.id),
            escape_json_str(&po.category),
            po.line,
            escape_json_str(&po.description)
        );
    }
    out.push_str("]}");
    out
}
