//! Noesis `!N2` Extended Systems Frontend Pipeline.
//!
//! Zero-overhead, zero-dependency compile-time expansion, monomorphization, and desugaring
//! pipeline lowering extended `!N2` source modules into canonical `!N2` IR that passes
//! `verify_sys_module` (0 `unsafe`, 0 runtime bounds checks) and compiles natively via
//! LLVM/Clang `-O3`:
//!
//! 1. **Multi-File Modules** ([`modules`]): Explicit `use <mod::path> <symbol> [as <alias>]`,
//!    `pub` visibility enforcement, cycle detection, diamond deduplication, and `ModuleLoader`.
//! 2. **Monomorphized Generics** ([`generics`]): Generic functions (`fn max_val<T:Ord> ...`)
//!    with explicit constraints (`Ord`, `Eq`, `Num`, `Int`, `Float`) and generic SoA schemas
//!    (`schema Pair<K, V>`) with canonical mangling (`Pair__u64__f32`) and deduplication.
//! 3. **Tagged Algebraic `enum` & Exhaustive `match`** ([`enums`]): Multi-field scalar payload
//!    enums lowered to zero-overhead `u8` tag + typed payload SSA registers + `if_cond`/`else_br`
//!    dispatch chains with exhaustiveness and payload type checking.
//! 4. **Validated UTF-8 `str` Capability** ([`utf8`]): First-class `str` type (`ro<u8>` refinement)
//!    with `str_validate` (formally proven 0-`unsafe`, 0-BC RFC 3629 validator), `str_len`,
//!    `str_byte`, and SIMD-vectorized `str_is_ascii`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::sys::ast::{is_valid_ident, ScalarType, SysModule};
use crate::sys::parser::parse_sys_noe;
use crate::sys::prover::{verify_sys_module, ProofCertificate};

pub mod cfg_const;
pub mod closures;
pub mod enums;
pub mod generics;
pub mod modules;
pub mod n3;
pub mod n3_std_raii;
pub mod n3_types;
pub mod structs;
pub mod trusted;
pub mod utf8;

pub use cfg_const::CfgEnv;
pub use generics::{mangle_generic_name, TypeConstraint};
pub use modules::{FsModuleLoader, MemoryModuleLoader, ModuleLoader};
pub use n3::{
    is_n3_source, lower_n3_to_n2, lower_n3_to_n2_with_map, remap_n2_error_line, N3LowerOutput,
};
pub use trusted::{
    compile_trusted_shared_lib, compile_trusted_shared_lib_named, compute_repr_c_layouts,
    compute_source_blake3_hex, emit_trusted_c_source, emit_trusted_llvm_ir, enforce_app_iron_law,
    render_trusted_lens_json, render_trusted_lens_report, scalar_c_abi_size_align,
    verify_trusted_module, verify_trusted_source, AbiTarget, AsmBlockAudit, ExternImportAudit,
    MmioAccessAudit, ProofObligation, ReprCFieldLayout, ReprCLayout, TrustedAuditCertificate,
    TrustedCapability, TrustedError, TrustedErrorKind, TrustedManifestPolicy, TrustedModuleGrant,
    TrustedNativeArtifacts, TrustedPolicy, TrustedType, VerifiedTrustedModule,
    ERR_TRUSTED_BOUNDARY,
};
pub use utf8::{
    UTF8_ERR_BAD_CONT, UTF8_ERR_INVALID_LEAD, UTF8_ERR_OUT_OF_RANGE, UTF8_ERR_OVERLONG,
    UTF8_ERR_SURROGATE, UTF8_ERR_TRUNCATED,
};

/// Structured category for compile-time errors raised by the `!N2` frontend pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontendErrorKind {
    ParseError,
    ModuleNotFound,
    WildcardImportForbidden,
    PrivateSymbol,
    ImportCycle,
    UnknownSymbol,
    DuplicateSymbol,
    GenericArityMismatch,
    ConstraintViolation,
    UnknownTypeParam,
    EnumDefinitionError,
    NonExhaustiveMatch,
    DuplicateMatchArm,
    UnknownEnumVariant,
    EnumPayloadMismatch,
    Utf8TypeError,
    CfgError,
    ConstError,
    StructDefinitionError,
    StructFieldError,
    ArrayBoundsError,
    InterfaceViolation,
    FnPtrMismatch,
    ClosureError,
    TrustedBoundaryViolation,
    TrustedAbiError,
    TrustedMmioError,
    TrustedAsmError,
    SysParseError,
    ProofError,
}

/// Structured diagnostic returned when frontend lowering, parsing, or formal verification fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontendError {
    pub kind: FrontendErrorKind,
    pub module: Option<String>,
    pub line: Option<usize>,
    pub message: String,
}

impl FrontendError {
    pub fn new(kind: FrontendErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            module: None,
            line: None,
            message: message.into(),
        }
    }

    pub fn at_line(kind: FrontendErrorKind, line: usize, message: impl Into<String>) -> Self {
        Self {
            kind,
            module: None,
            line: Some(line),
            message: message.into(),
        }
    }

    pub fn in_module(
        kind: FrontendErrorKind,
        module: impl Into<String>,
        line: Option<usize>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            module: Some(module.into()),
            line,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for FrontendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "noesis frontend error [{:?}]", self.kind)?;
        match (&self.module, self.line) {
            (Some(m), Some(l)) => write!(f, " ({m}:{l})")?,
            (Some(m), None) => write!(f, " ({m})")?,
            (None, Some(l)) => write!(f, " (line {l})")?,
            (None, None) => {}
        }
        write!(f, ": {}", self.message)
    }
}

impl std::error::Error for FrontendError {}

/// Lowers a single-file extended `!N2` source string into canonical `!N2` IR using [`CfgEnv::host`].
///
/// Any `use` imports encountered without a loader will fail with [`FrontendErrorKind::ModuleNotFound`]
/// (or [`FrontendErrorKind::WildcardImportForbidden`] for wildcard imports).
pub fn lower_frontend_source(src: &str) -> Result<String, FrontendError> {
    let empty = MemoryModuleLoader::new();
    lower_frontend_source_with_cfg(src, &empty, &CfgEnv::host())
}

/// Lowers an extended `!N2` source using the provided [`ModuleLoader`] and [`CfgEnv`]
/// into canonical `!N2` IR ready for `parse_sys_noe`, `verify_sys_module`, and `compile_shared_lib`.
pub fn lower_frontend_source_with_cfg(
    src: &str,
    loader: &dyn ModuleLoader,
    cfg: &CfgEnv,
) -> Result<String, FrontendError> {
    lower_frontend_source_with_loader_and_cfg("main", src, loader, cfg)
}

/// Lowers a multi-file extended `!N2` source using the provided [`ModuleLoader`] (and
/// [`CfgEnv::host`]) into canonical `!N2` IR ready for `parse_sys_noe`, `verify_sys_module`,
/// and `compile_shared_lib`.
pub fn lower_frontend_source_with_loader(
    entry_module: &str,
    src: &str,
    loader: &dyn ModuleLoader,
) -> Result<String, FrontendError> {
    lower_frontend_source_with_loader_and_cfg(entry_module, src, loader, &CfgEnv::host())
}

/// Lowers a multi-file extended `!N2` source with explicit entry module name, [`ModuleLoader`],
/// and [`CfgEnv`] into canonical `!N2` IR.
pub fn lower_frontend_source_with_loader_and_cfg(
    entry_module: &str,
    src: &str,
    loader: &dyn ModuleLoader,
    cfg: &CfgEnv,
) -> Result<String, FrontendError> {
    trusted::enforce_app_iron_law(entry_module, src)?;
    let resolved = modules::resolve_modules_with_cfg(entry_module, src, loader, cfg)?;
    trusted::enforce_app_iron_law(entry_module, &resolved)?;
    // N3 lowers typed externs to canonical N2 declarations. The legacy extended
    // frontend passes predate these declarations and do not understand them.
    // Accept this path only as fully resolved, canonical N2; do not discard
    // declarations or bypass semantic verification in the compiler entrypoint.
    if is_n3_source(src) && resolved.lines().any(|line| line.starts_with("extern fn ")) {
        parse_sys_noe(&resolved).map_err(|e| {
            FrontendError::at_line(FrontendErrorKind::SysParseError, e.line, e.message)
        })?;
        return Ok(resolved);
    }
    let consts_lowered = cfg_const::lower_consts(&resolved)?;
    let monomorphized = generics::monomorphize_source(&consts_lowered)?;
    let closures_lowered = closures::lower_closures_and_interfaces(&monomorphized)?;
    let structs_lowered = structs::lower_structs_and_arrays(&closures_lowered)?;
    let enums_lowered = enums::lower_enums(&structs_lowered)?;
    let utf8_lowered = utf8::lower_utf8(&enums_lowered)?;
    let void_lowered = lower_void_calls(&utf8_lowered)?;
    normalize_named_regs(&void_lowered)
}

/// Loads an entry `.noe` file from disk, resolves sibling/nested imports via [`FsModuleLoader`],
/// and lowers the full program into canonical `!N2` IR.
pub fn lower_frontend_file(path: &Path) -> Result<String, FrontendError> {
    let src = fs::read_to_string(path).map_err(|e| {
        FrontendError::new(
            FrontendErrorKind::ModuleNotFound,
            format!("failed to read `{}`: {e}", path.display()),
        )
    })?;
    let root_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let entry_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| is_valid_ident(s))
        .unwrap_or("main");
    let loader = FsModuleLoader::new(root_dir);
    lower_frontend_source_with_loader(entry_name, &src, &loader)
}

/// Lowers, parses, and formally verifies a single-file extended `!N2` source into a
/// verified [`SysModule`] and [`ProofCertificate`].
pub fn compile_frontend_to_sys(src: &str) -> Result<(SysModule, ProofCertificate), FrontendError> {
    let empty = MemoryModuleLoader::new();
    compile_frontend_with_cfg(src, &empty, &CfgEnv::host())
}

/// Lowers, parses, and formally verifies a single-file extended `!N2` source under an explicit
/// [`CfgEnv`].
pub fn compile_frontend_to_sys_with_cfg(
    src: &str,
    cfg: &CfgEnv,
) -> Result<(SysModule, ProofCertificate), FrontendError> {
    let empty = MemoryModuleLoader::new();
    compile_frontend_with_cfg(src, &empty, cfg)
}

/// Lowers, parses, and formally verifies a multi-file extended `!N2` program using the
/// provided [`ModuleLoader`] and [`CfgEnv`].
pub fn compile_frontend_with_cfg(
    src: &str,
    loader: &dyn ModuleLoader,
    cfg: &CfgEnv,
) -> Result<(SysModule, ProofCertificate), FrontendError> {
    compile_frontend_with_loader_and_cfg("main", src, loader, cfg)
}

/// Lowers, parses, and formally verifies a multi-file extended `!N2` program using the
/// provided [`ModuleLoader`].
pub fn compile_frontend_with_loader(
    entry_module: &str,
    src: &str,
    loader: &dyn ModuleLoader,
) -> Result<(SysModule, ProofCertificate), FrontendError> {
    compile_frontend_with_loader_and_cfg(entry_module, src, loader, &CfgEnv::host())
}

/// Lowers, parses, and formally verifies a multi-file extended `!N2` program using an explicit
/// entry module name, [`ModuleLoader`], and [`CfgEnv`].
pub fn compile_frontend_with_loader_and_cfg(
    entry_module: &str,
    src: &str,
    loader: &dyn ModuleLoader,
    cfg: &CfgEnv,
) -> Result<(SysModule, ProofCertificate), FrontendError> {
    let canonical = lower_frontend_source_with_loader_and_cfg(entry_module, src, loader, cfg)?;
    let sys_mod = parse_sys_noe(&canonical)
        .map_err(|e| FrontendError::at_line(FrontendErrorKind::SysParseError, e.line, e.message))?;
    let cert = verify_sys_module(&sys_mod)
        .map_err(|e| FrontendError::new(FrontendErrorKind::ProofError, e.to_string()))?;
    Ok((sys_mod, cert))
}

/// Loads, lowers, parses, and formally verifies an extended `!N2` entry file from disk
/// (resolving imports via [`FsModuleLoader`] rooted at the entry file's directory).
pub fn compile_frontend_file(path: &Path) -> Result<(SysModule, ProofCertificate), FrontendError> {
    let canonical = lower_frontend_file(path)?;
    let sys_mod = parse_sys_noe(&canonical)
        .map_err(|e| FrontendError::at_line(FrontendErrorKind::SysParseError, e.line, e.message))?;
    let cert = verify_sys_module(&sys_mod)
        .map_err(|e| FrontendError::new(FrontendErrorKind::ProofError, e.to_string()))?;
    Ok((sys_mod, cert))
}

// ---------------------------------------------------------------------------
// Shared internal lexing / header-parsing / canonicalization utilities
// ---------------------------------------------------------------------------

/// Strips a trailing `// ...` comment outside double-quoted string literals.
pub(crate) fn strip_inline_comment_outside_strings(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut escaped = false;
    let mut i = 0usize;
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
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

/// Strips comments and empty lines, returning `(1-based line_no, tokens)` for each active line.
pub(crate) fn lex_frontend_lines(src: &str) -> Vec<(usize, Vec<&str>)> {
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
        lines.push((idx + 1, tokenize_frontend_line(clean)));
    }
    lines
}

fn is_fn_type_prefix(tok: &str) -> bool {
    let ty_part = match tok.split_once(':') {
        Some((_, rhs)) => rhs,
        None => tok,
    };
    ty_part.starts_with("fn(") && ty_part.ends_with(')')
}

/// Scans a single type atom starting at `pos` inside `line` (used when extending `fn(...) -> <Ret>`).
fn scan_type_atom_end(line: &str, mut i: usize) -> usize {
    let bytes = line.as_bytes();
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
        if angle_depth == 0
            && paren_depth == 0
            && bracket_depth == 0
            && (b.is_ascii_whitespace() || b == b'{' || b == b'}' || b == b',')
        {
            break;
        }
        if b == b'"' {
            in_str = true;
        } else if b == b'[' {
            bracket_depth += 1;
        } else if b == b']' && bracket_depth > 0 {
            bracket_depth -= 1;
        } else if b == b'<'
            && paren_depth == 0
            && bracket_depth == 0
            && i > start
            && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
        {
            angle_depth += 1;
        } else if b == b'>' && angle_depth > 0 && paren_depth == 0 && bracket_depth == 0 {
            angle_depth -= 1;
        } else if b == b'(' {
            paren_depth += 1;
        } else if b == b')' && paren_depth > 0 {
            paren_depth -= 1;
        }
        i += 1;
    }

    // Recursively extend higher-order `fn(...) -> fn(...) -> ...` return types.
    if is_fn_type_prefix(&line[start..i]) {
        i = extend_fn_arrow_return(line, i);
    }
    i
}

fn extend_fn_arrow_return(line: &str, mut i: usize) -> usize {
    let bytes = line.as_bytes();
    let mut j = i;
    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
        j += 1;
    }
    if j + 2 <= bytes.len() && &line[j..j + 2] == "->" {
        let mut k = j + 2;
        while k < bytes.len() && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if k < bytes.len() {
            i = scan_type_atom_end(line, k);
        }
    }
    i
}

/// Tokenizes one extended `!N2` line on ASCII whitespace while keeping balanced `<...>`
/// (when attached to an identifier), balanced `(...)`, balanced `[...]`, double-quoted strings
/// `"..."`, and `fn(...) -> <Ret>` function pointer types grouped into single tokens, and
/// isolating `{` / `}` braces.
pub(crate) fn tokenize_frontend_line(line: &str) -> Vec<&str> {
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
        if bytes[i] == b'{' || bytes[i] == b'}' {
            out.push(&line[i..i + 1]);
            i += 1;
            continue;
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
            if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 {
                if b.is_ascii_whitespace() || b == b'{' || b == b'}' {
                    break;
                }
                // Split `fn max_val<T:Ord>(%0:T %1:T)` right between `>` and `(`.
                if b == b'(' && i > start && bytes[i - 1] == b'>' {
                    break;
                }
            }
            if b == b'"' {
                in_str = true;
            } else if b == b'[' {
                bracket_depth += 1;
            } else if b == b']' && bracket_depth > 0 {
                bracket_depth -= 1;
            } else if b == b'<'
                && paren_depth == 0
                && bracket_depth == 0
                && i > start
                && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
            {
                angle_depth += 1;
            } else if b == b'>' && angle_depth > 0 && paren_depth == 0 && bracket_depth == 0 {
                angle_depth -= 1;
            } else if b == b'(' {
                paren_depth += 1;
            } else if b == b')' && paren_depth > 0 {
                paren_depth -= 1;
            }
            i += 1;
        }

        // Group `fn(Args...) -> Ret` (and `%f:fn(Args...) -> Ret`) into a single token.
        if is_fn_type_prefix(&line[start..i]) {
            i = extend_fn_arrow_return(line, i);
        }

        out.push(&line[start..i]);
    }
    out
}

/// Returns `true` if `toks` opens an explicit-capture closure block (`%c = closure(...) ...`).
pub(crate) fn is_closure_opener(toks: &[&str]) -> bool {
    toks.len() >= 3
        && toks[0].starts_with('%')
        && toks[1] == "="
        && (toks[2] == "closure" || toks[2].starts_with("closure("))
}

/// Splits `Foo<A, B>` into `Some(("Foo", "A, B"))` if `s` has balanced trailing `<...>`.
pub(crate) fn split_generic_angle(s: &str) -> Option<(&str, &str)> {
    if !s.ends_with('>') {
        return None;
    }
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut open_idx = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'<' {
            if depth == 0 {
                open_idx = Some(i);
            }
            depth += 1;
        } else if b == b'>' {
            if depth == 0 {
                return None;
            }
            depth -= 1;
            if depth == 0 && i != bytes.len() - 1 {
                return None;
            }
        }
    }
    if depth != 0 {
        return None;
    }
    let idx = open_idx?;
    Some((&s[..idx], &s[idx + 1..s.len() - 1]))
}

/// Splits a comma-separated list while ignoring commas nested inside `<...>`, `(...)`, `[...]`,
/// or double-quoted strings.
pub(crate) fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut angle = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b',' if angle == 0 && paren == 0 && bracket == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !out.is_empty() {
        out.push(tail);
    }
    out
}

/// Splits a fixed array type `[T; N]` into `Some((elem_str, len_str))` respecting nested `[...]`.
pub(crate) fn split_array_type(ty: &str) -> Option<(&str, &str)> {
    let t = ty.trim();
    let inner = t.strip_prefix('[')?.strip_suffix(']')?;
    let bytes = inner.as_bytes();
    let mut bracket = 0usize;
    let mut paren = 0usize;
    let mut angle = 0usize;
    let mut semi_idx = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b';' if bracket == 0 && paren == 0 && angle == 0 => {
                if semi_idx.is_some() {
                    return None;
                }
                semi_idx = Some(i);
            }
            _ => {}
        }
    }
    let idx = semi_idx?;
    let elem = inner[..idx].trim();
    let len = inner[idx + 1..].trim();
    if elem.is_empty() || len.is_empty() {
        return None;
    }
    Some((elem, len))
}

/// Parses a function pointer type `fn(T1, T2) -> Ret` into `Some((param_types, ret_type))`
/// with canonicalized component types.
pub(crate) fn parse_fn_ptr_type(ty: &str) -> Option<(Vec<String>, String)> {
    let t = ty.trim();
    let rest = t.strip_prefix("fn(")?;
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
    let idx = close_idx?;
    let params_raw = rest[..idx].trim();
    let after = rest[idx + 1..].trim();
    let ret_raw = after.strip_prefix("->")?.trim();
    if ret_raw.is_empty() {
        return None;
    }
    let params = if params_raw.is_empty() {
        Vec::new()
    } else {
        split_top_level_commas(params_raw)
            .into_iter()
            .map(|p| canonicalize_type_str(p.trim()))
            .collect()
    };
    Some((params, canonicalize_type_str(ret_raw)))
}

/// Canonicalizes spacing inside composite type expressions (`[f32; 4]`, `fn(f32, f32) -> f32`,
/// `res<usize, u32>`, `dyn<Scorer>`).
pub(crate) fn canonicalize_type_str(ty: &str) -> String {
    let t = ty.trim();
    if let Some((elem, len)) = split_array_type(t) {
        return format!("[{}; {}]", canonicalize_type_str(elem), len.trim());
    }
    if let Some((params, ret)) = parse_fn_ptr_type(t) {
        return format!("fn({}) -> {ret}", params.join(", "));
    }
    if let Some(inner) = t.strip_prefix("dyn<").and_then(|s| s.strip_suffix('>')) {
        return format!("dyn<{}>", inner.trim());
    }
    if let Some(inner) = t.strip_prefix("res<").and_then(|s| s.strip_suffix('>')) {
        let parts = split_top_level_commas(inner);
        if parts.len() == 2 {
            return format!("res<{}, {}>", parts[0].trim(), parts[1].trim());
        }
    }
    t.to_string()
}

/// Produces a valid `!N2` identifier suffix for any concrete type (including `[T; N]`).
pub(crate) fn mangle_type_ident(ty: &str) -> String {
    let t = canonicalize_type_str(ty);
    if let Some((elem, len)) = split_array_type(&t) {
        return format!("arr_{}_{}", mangle_type_ident(elem), len.trim());
    }
    t.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Parsed function signature header (works for both generic and concrete, paren and paren-free).
#[derive(Debug, Clone)]
pub(crate) struct ParsedFnHeader {
    /// Raw function name token, e.g. `max_val` or `max_val<T:Ord>`.
    pub name_spec: String,
    /// `(reg_tok, ty_str)` pairs, e.g. `("%0", "T")`.
    pub params: Vec<(String, String)>,
    /// Return type token, e.g. `"T"`, `"void"`, `"res<usize, u32>"`.
    pub ret_type: String,
}

/// Parses a function header line starting with `fn`.
/// Accepts both `!N2` paren-free params (`fn f %0:i32 %1:i32 -> i32`) and parenthesized params
/// (`fn f<T:Ord> (%0:T %1:T) -> T` or `fn f(%0:i32, %1:i32) -> i32`).
pub(crate) fn parse_fn_header(
    line_no: usize,
    toks: &[&str],
) -> Result<ParsedFnHeader, FrontendError> {
    if toks.len() < 4 || toks[0] != "fn" {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "invalid `fn` header: expected `fn <name>[<generics>] [params...] -> <ret_type>`",
        ));
    }
    let arrow_idx = toks.iter().position(|&t| t == "->").ok_or_else(|| {
        FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            format!("function header `{}` missing `-> <ret_type>`", toks[1]),
        )
    })?;
    if arrow_idx + 2 != toks.len() {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            line_no,
            "expected exactly one return type token after `->`",
        ));
    }

    // Support `fn foo(%0:i32)` without space before `(`.
    let (name_spec, inline_paren) = if let Some(paren_idx) = toks[1].find('(') {
        if !toks[1].ends_with(')') {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unclosed parameter list in `{}`", toks[1]),
            ));
        }
        (&toks[1][..paren_idx], Some(&toks[1][paren_idx..]))
    } else {
        (toks[1], None)
    };

    let mut raw_param_toks: Vec<String> = Vec::new();
    let mut push_param_chunk = |chunk: &str| {
        let inner = chunk
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(chunk);
        for tok in tokenize_frontend_line(inner) {
            let cleaned = tok.trim_end_matches(',').trim();
            if !cleaned.is_empty() {
                raw_param_toks.push(cleaned.to_string());
            }
        }
    };

    if let Some(p) = inline_paren {
        push_param_chunk(p);
    }
    for &p in &toks[2..arrow_idx] {
        push_param_chunk(p);
    }

    let mut params = Vec::with_capacity(raw_param_toks.len());
    for p_tok in raw_param_toks {
        let (reg_part, ty_part) = p_tok.split_once(':').ok_or_else(|| {
            FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("parameter `{p_tok}` must have form `%<id>:<type>`"),
            )
        })?;
        if !is_valid_reg_token(reg_part) {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("invalid parameter register `{reg_part}`"),
            ));
        }
        params.push((reg_part.to_string(), ty_part.to_string()));
    }

    Ok(ParsedFnHeader {
        name_spec: name_spec.to_string(),
        params,
        ret_type: toks[arrow_idx + 1].to_string(),
    })
}

/// Checks whether `tok` is a valid frontend register token: numeric `%0` or named `%val`.
pub(crate) fn is_valid_reg_token(tok: &str) -> bool {
    let Some(rest) = tok.strip_prefix('%') else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    if rest.bytes().all(|b| b.is_ascii_digit()) {
        rest.parse::<u32>().is_ok()
    } else {
        is_valid_ident(rest)
    }
}

/// Returns `Some(id)` if `tok` is a numeric SSA register `%<u32>`.
pub(crate) fn parse_numeric_reg(tok: &str) -> Option<u32> {
    let rest = tok.strip_prefix('%')?;
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        rest.parse::<u32>().ok()
    } else {
        None
    }
}

/// Formats a canonical zero literal for any `!N2` [`ScalarType`].
pub(crate) fn zero_n2_literal(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::F32 | ScalarType::F64 => "0.0",
        ScalarType::Bool => "false",
        _ => "0",
    }
}

/// Checks whether a literal operand token is valid for an expected [`ScalarType`].
pub(crate) fn validate_literal_for_scalar(tok: &str, expected: ScalarType) -> Result<(), String> {
    if tok == "true" || tok == "false" {
        return if expected == ScalarType::Bool {
            Ok(())
        } else {
            Err(format!(
                "boolean literal `{tok}` used where `{}` was expected",
                expected.name()
            ))
        };
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        let v =
            i128::from_str_radix(hex, 16).map_err(|_| format!("invalid hex literal `{tok}`"))?;
        if !expected.is_integer() {
            return Err(format!(
                "integer literal `{tok}` used where `{}` was expected",
                expected.name()
            ));
        }
        if is_unsigned_scalar(expected) && v < 0 {
            return Err(format!(
                "negative literal `{tok}` invalid for unsigned type `{}`",
                expected.name()
            ));
        }
        return Ok(());
    }
    if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
        if let Ok(iv) = tok.parse::<i128>() {
            if !expected.is_integer() {
                return Err(format!(
                    "integer literal `{tok}` used where `{}` was expected",
                    expected.name()
                ));
            }
            if is_unsigned_scalar(expected) && iv < 0 {
                return Err(format!(
                    "negative literal `{tok}` invalid for unsigned type `{}`",
                    expected.name()
                ));
            }
            return Ok(());
        }
    }
    if let Ok(fv) = tok.parse::<f64>() {
        if fv.is_finite() {
            return if expected.is_float() {
                Ok(())
            } else {
                Err(format!(
                    "float literal `{tok}` used where `{}` was expected",
                    expected.name()
                ))
            };
        }
    }
    Err(format!("invalid literal operand `{tok}`"))
}

pub(crate) fn is_unsigned_scalar(ty: ScalarType) -> bool {
    matches!(
        ty,
        ScalarType::U8 | ScalarType::U16 | ScalarType::U32 | ScalarType::U64 | ScalarType::Usize
    )
}

/// Computes the smallest unused numeric register ID strictly greater than all numeric
/// `%<u32>` registers appearing anywhere inside `lines`.
pub(crate) fn next_fresh_reg_id(lines: &[(usize, Vec<&str>)]) -> u32 {
    let mut max_id: Option<u32> = None;
    for (_, toks) in lines {
        for &tok in toks {
            let candidate = tok.split_once(':').map_or(tok, |(lhs, _)| lhs);
            if let Some(id) = parse_numeric_reg(candidate) {
                max_id = Some(max_id.map_or(id, |m| m.max(id)));
            }
            // Also scan inside parenthesized tokens like `(%0:i32 %1:i32)`, `span(%2, %3)`, or `closure(k:%0)`.
            if let Some(open) = tok.find('(') {
                if let Some(close) = tok.rfind(')') {
                    if open < close {
                        for sub in tokenize_frontend_line(&tok[open + 1..close]) {
                            let sub_clean = sub.trim_end_matches(',');
                            if let Some((lhs, rhs)) = sub_clean.split_once(':') {
                                if let Some(id) = parse_numeric_reg(lhs) {
                                    max_id = Some(max_id.map_or(id, |m| m.max(id)));
                                }
                                if let Some(id) = parse_numeric_reg(rhs) {
                                    max_id = Some(max_id.map_or(id, |m| m.max(id)));
                                }
                            } else if let Some(id) = parse_numeric_reg(sub_clean) {
                                max_id = Some(max_id.map_or(id, |m| m.max(id)));
                            }
                        }
                    }
                }
            }
        }
    }
    max_id.map_or(0, |m| m.saturating_add(1))
}

/// Rewrites standalone `call <callee> <args...>` statements (such as calls to `void`
/// functions like `call swap_idx__i32 %0 %i %j`) into canonical `!N2` value-returning
/// calls backed by a zero-overhead `<callee>__vcall -> u8` helper.
fn lower_void_calls(src: &str) -> Result<String, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            lines.first().map_or(1, |x| x.0),
            "expected `!N2` header on first active line",
        ));
    }

    // First pass: collect top-level items & function return types.
    struct RawFn {
        header: ParsedFnHeader,
        body: Vec<(usize, Vec<String>)>,
        next_reg: u32,
    }

    let mut top_cells: Vec<String> = Vec::new();
    let mut top_schemas: Vec<Vec<String>> = Vec::new();
    let mut funcs: Vec<RawFn> = Vec::new();
    let mut fn_ret_types: HashMap<String, String> = HashMap::new();

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if toks[0].starts_with('~') {
            top_cells.push(toks.join(" "));
            pos += 1;
        } else if toks[0] == "schema" {
            let mut s_lines = vec![toks.join(" ")];
            pos += 1;
            while pos < lines.len() {
                let (_, ref st) = lines[pos];
                if st[0] == "end" {
                    s_lines.push("end".to_string());
                    pos += 1;
                    break;
                }
                s_lines.push(format!("  {}", st.join(" ")));
                pos += 1;
            }
            top_schemas.push(s_lines);
        } else if toks[0] == "fn" {
            let header = parse_fn_header(line_no, toks)?;
            let fn_start = pos;
            pos += 1;
            let mut depth = 0usize;
            let mut body = Vec::new();
            while pos < lines.len() {
                let (bl, ref bt) = lines[pos];
                let head = bt[0];
                if head == "end" {
                    if depth == 0 {
                        pos += 1;
                        break;
                    }
                    depth -= 1;
                } else if matches!(head, "for_range" | "par_for" | "while_lt" | "if_cond") {
                    depth += 1;
                }
                body.push((bl, bt.iter().map(|s| (*s).to_string()).collect()));
                pos += 1;
            }
            let next_reg = next_fresh_reg_id(&lines[fn_start..pos]);
            fn_ret_types.insert(header.name_spec.clone(), header.ret_type.clone());
            funcs.push(RawFn {
                header,
                body,
                next_reg,
            });
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{}`", toks[0]),
            ));
        }
    }

    // Second pass: rewrite standalone `call <callee> <args...>` statements.
    let mut void_helpers_needed: HashSet<String> = HashSet::new();
    for f in &mut funcs {
        for (bl, bt) in &mut f.body {
            if bt.first().map(String::as_str) == Some("call") {
                if bt.len() < 2 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        *bl,
                        "`call` statement requires a function name",
                    ));
                }
                let callee = bt[1].clone();
                let ret_ty = fn_ret_types.get(&callee).ok_or_else(|| {
                    FrontendError::at_line(
                        FrontendErrorKind::UnknownSymbol,
                        *bl,
                        format!("call to undefined function `{callee}`"),
                    )
                })?;
                let fresh = f.next_reg;
                f.next_reg += 1;
                if ret_ty == "void" {
                    void_helpers_needed.insert(callee.clone());
                    let mut new_toks = Vec::with_capacity(bt.len() + 2);
                    new_toks.push(format!("%{fresh}:u8"));
                    new_toks.push("=".to_string());
                    new_toks.push("call".to_string());
                    new_toks.push(format!("{callee}__vcall"));
                    new_toks.extend_from_slice(&bt[2..]);
                    *bt = new_toks;
                } else {
                    let mut new_toks = Vec::with_capacity(bt.len() + 2);
                    new_toks.push(format!("%{fresh}:{ret_ty}"));
                    new_toks.push("=".to_string());
                    new_toks.extend(bt.iter().cloned());
                    *bt = new_toks;
                }
            }
        }
    }

    let mut out = String::new();
    out.push_str("!N2\n");
    for c in top_cells {
        out.push_str(&c);
        out.push('\n');
    }
    for s in top_schemas {
        for l in s {
            out.push_str(&l);
            out.push('\n');
        }
        out.push('\n');
    }

    for f in funcs {
        let params_str = f
            .header
            .params
            .iter()
            .map(|(r, t)| format!("{r}:{t}"))
            .collect::<Vec<_>>()
            .join(" ");
        let param_space = if params_str.is_empty() { "" } else { " " };

        if void_helpers_needed.contains(&f.header.name_spec) {
            // Emit `<name>__vcall ... -> u8` containing the rewritten body.
            out.push_str(&format!(
                "fn {}__vcall{param_space}{params_str} -> u8\n",
                f.header.name_spec
            ));
            let mut last_was_ret = false;
            for (_, bt) in &f.body {
                if bt.len() == 1 && bt[0] == "ret" {
                    out.push_str("  ret 0\n");
                    last_was_ret = true;
                } else {
                    out.push_str("  ");
                    out.push_str(&bt.join(" "));
                    out.push('\n');
                    last_was_ret = false;
                }
            }
            if !last_was_ret {
                out.push_str("  ret 0\n");
            }
            out.push_str("end\n\n");

            // Emit the original `-> void` FFI-compatible wrapper delegating to `__vcall`.
            let arg_regs = f
                .header
                .params
                .iter()
                .map(|(r, _)| r.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let arg_space = if arg_regs.is_empty() { "" } else { " " };
            out.push_str(&format!(
                "fn {}{param_space}{params_str} -> void\n",
                f.header.name_spec
            ));
            out.push_str(&format!(
                "  %{}:u8 = call {}__vcall{arg_space}{arg_regs}\n",
                f.next_reg, f.header.name_spec
            ));
            out.push_str("  ret\n");
            out.push_str("end\n\n");
        } else {
            out.push_str(&format!(
                "fn {}{param_space}{params_str} -> {}\n",
                f.header.name_spec, f.header.ret_type
            ));
            for (_, bt) in &f.body {
                out.push_str("  ");
                out.push_str(&bt.join(" "));
                out.push('\n');
            }
            out.push_str("end\n\n");
        }
    }

    Ok(out)
}

/// Normalizes any remaining named SSA registers (`%val`, `%idx`, etc.) in each function into
/// deterministic numeric SSA registers (`%0`, `%1`, ...) while preserving all existing numeric
/// register IDs untouched.
fn normalize_named_regs(src: &str) -> Result<String, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            lines.first().map_or(1, |x| x.0),
            "expected `!N2` header on first active line",
        ));
    }

    let mut out = String::new();
    out.push_str("!N2\n");

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if toks[0].starts_with('~') {
            out.push_str(&toks.join(" "));
            out.push('\n');
            pos += 1;
        } else if toks[0] == "schema" {
            out.push_str(&toks.join(" "));
            out.push('\n');
            pos += 1;
            while pos < lines.len() {
                let (_, ref st) = lines[pos];
                if st[0] == "end" {
                    out.push_str("end\n\n");
                    pos += 1;
                    break;
                }
                out.push_str("  ");
                out.push_str(&st.join(" "));
                out.push('\n');
                pos += 1;
            }
        } else if toks[0] == "fn" {
            let fn_start = pos;
            let header = parse_fn_header(line_no, toks)?;
            pos += 1;
            let mut depth = 0usize;
            while pos < lines.len() {
                let (_, ref bt) = lines[pos];
                if bt[0] == "end" {
                    if depth == 0 {
                        pos += 1;
                        break;
                    }
                    depth -= 1;
                } else if matches!(bt[0], "for_range" | "par_for" | "while_lt" | "if_cond") {
                    depth += 1;
                }
                pos += 1;
            }
            let fn_slice = &lines[fn_start..pos];
            let mut next_id = next_fresh_reg_id(fn_slice);
            let mut scopes: Vec<BTreeMap<String, u32>> = vec![BTreeMap::new()];

            let map_reg = |tok: &str,
                           scopes: &mut Vec<BTreeMap<String, u32>>,
                           next_id: &mut u32,
                           force_new_in_top_scope: bool|
             -> String {
                let (reg_part, ty_suffix) = match tok.split_once(':') {
                    Some((r, t)) => (r, Some(t)),
                    None => (tok, None),
                };
                if !reg_part.starts_with('%') || parse_numeric_reg(reg_part).is_some() {
                    return tok.to_string();
                }
                let name = &reg_part[1..];
                let id = if force_new_in_top_scope {
                    let id = *next_id;
                    *next_id += 1;
                    if let Some(top) = scopes.last_mut() {
                        top.insert(name.to_string(), id);
                    }
                    id
                } else {
                    let found = scopes.iter().rev().find_map(|s| s.get(name).copied());
                    if let Some(existing) = found {
                        existing
                    } else {
                        let id = *next_id;
                        *next_id += 1;
                        scopes[0].insert(name.to_string(), id);
                        id
                    }
                };
                match ty_suffix {
                    Some(t) => format!("%{id}:{t}"),
                    None => format!("%{id}"),
                }
            };

            let mut params_out = Vec::with_capacity(header.params.len());
            for (r, t) in &header.params {
                let r_norm = map_reg(r, &mut scopes, &mut next_id, false);
                params_out.push(format!("{r_norm}:{t}"));
            }
            let params_str = params_out.join(" ");
            let p_sp = if params_str.is_empty() { "" } else { " " };
            out.push_str(&format!(
                "fn {}{p_sp}{params_str} -> {}\n",
                header.name_spec, header.ret_type
            ));

            // Track lexical scopes for `for_range` / `par_for` / `reduce_*` loop index binders
            // so sibling loops can cleanly reuse named loop indices like `%i`.
            let mut block_kind_stack: Vec<&str> = Vec::new();
            for (_, bt) in &fn_slice[1..fn_slice.len() - 1] {
                let head = bt[0];
                if head == "end" {
                    if let Some(kind) = block_kind_stack.pop() {
                        if kind == "loop_scoped" {
                            scopes.pop();
                        }
                    }
                    out.push_str("  end\n");
                    continue;
                }
                if head == "yield" {
                    let mapped: Vec<String> = bt
                        .iter()
                        .map(|t| map_reg(t, &mut scopes, &mut next_id, false))
                        .collect();
                    out.push_str("  ");
                    out.push_str(&mapped.join(" "));
                    out.push('\n');
                    if let Some(kind) = block_kind_stack.pop() {
                        if kind == "reduce_scoped" {
                            scopes.pop();
                        }
                    }
                    continue;
                }
                if matches!(head, "for_range" | "par_for") && bt.len() == 4 {
                    let start_m = map_reg(bt[2], &mut scopes, &mut next_id, false);
                    let end_m = map_reg(bt[3], &mut scopes, &mut next_id, false);
                    scopes.push(BTreeMap::new());
                    block_kind_stack.push("loop_scoped");
                    let idx_m = map_reg(bt[1], &mut scopes, &mut next_id, true);
                    out.push_str(&format!("  {head} {idx_m} {start_m} {end_m}\n"));
                    continue;
                }
                if matches!(head, "while_lt" | "if_cond") {
                    block_kind_stack.push("plain");
                    let mapped: Vec<String> = bt
                        .iter()
                        .map(|t| map_reg(t, &mut scopes, &mut next_id, false))
                        .collect();
                    out.push_str("  ");
                    out.push_str(&mapped.join(" "));
                    out.push('\n');
                    continue;
                }
                if bt.len() == 6
                    && bt[1] == "="
                    && matches!(
                        bt[2],
                        "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"
                    )
                {
                    let dst_m = map_reg(bt[0], &mut scopes, &mut next_id, false);
                    let init_m = map_reg(bt[3], &mut scopes, &mut next_id, false);
                    let cnt_m = map_reg(bt[4], &mut scopes, &mut next_id, false);
                    scopes.push(BTreeMap::new());
                    block_kind_stack.push("reduce_scoped");
                    let idx_m = map_reg(bt[5], &mut scopes, &mut next_id, true);
                    out.push_str(&format!("  {dst_m} = {} {init_m} {cnt_m} {idx_m}\n", bt[2]));
                    continue;
                }
                let mapped: Vec<String> = bt
                    .iter()
                    .map(|t| map_reg(t, &mut scopes, &mut next_id, false))
                    .collect();
                out.push_str("  ");
                out.push_str(&mapped.join(" "));
                out.push('\n');
            }
            out.push_str("end\n\n");
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{}`", toks[0]),
            ));
        }
    }

    Ok(out)
}
