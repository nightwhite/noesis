#![forbid(unsafe_code)]
//! `noesis::bind` — Polyglot Zero-Copy Package Generator (`noesis bind`).
//!
//! Compiles any verified Noesis [`NirModule`] (or `.noe` / `.noeb` v2 artifact)
//! directly through the Tier-2 LLVM 18 backend into drop-in, zero-copy native
//! packages across six target ecosystems with **zero external Cargo dependencies**:
//! - [`BindTarget::Rust`]   — Complete publishable Safe Rust crate (`Cargo.toml`, `build.rs`,
//!   precompiled `.a`/`.so`, zero-`unsafe` public `src/lib.rs`, typed `SoA` views,
//!   `Result<T, E>` mapping, unit test scaffold).
//! - [`BindTarget::Python`] — Zero-copy PEP 3118 buffer-protocol Python package
//!   (`pyproject.toml`, `<pkg>/__init__.py` ctypes + `PyObject_GetBuffer` wrapper,
//!   CPython C extension `src/_<pkg>_py.c`, compiled native `.so`, PEP 561 stubs,
//!   and valid PEP 427 `.whl` ZIP archive with SHA-256 `RECORD` digests).
//! - [`BindTarget::Node`]   — Node.js N-API native addon (`package.json`, `binding.gyp`,
//!   `src/addon.c` using zero-copy `napi_get_typedarray_info` / `napi_get_buffer_info`,
//!   compiled `.a`, `index.js`, and strict TypeScript `index.d.ts`).
//! - [`BindTarget::C`]      — Standalone C/C++ package (`include/<name>.h` with `extern "C"`
//!   guards and typed SoA structs, `lib/lib<name>.a`, `lib/lib<name>.so`, `<name>.pc`,
//!   and `CMakeLists.txt`).
//! - [`BindTarget::Wasm`]   — WebAssembly `wasm32-simd128` package (`.o` / linked `.wasm`,
//!   ES module `index.mjs` with zero-copy `WebAssembly.Memory` TypedArray views,
//!   strict `index.d.ts`, and `package.json`).
//! - [`BindTarget::TypeScript`] — Zero-dependency TypeScript contract, typed Fetch/JSON-RPC
//!   client & JSON Schema Draft 2020-12 package (`index.d.ts`, `client.ts`, `client.mjs`,
//!   `schema.json`, and `package.json`).

pub mod c_pkg;
pub mod node_napi;
pub mod python_wheel;
pub mod rust_crate;
pub mod ts_pkg;
pub mod wasm_pkg;

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::is_sys_dialect;
use crate::nir::ir::{NirFunction, NirModule, NirSchema, NirType};
use crate::nir::llvm::{
    emit_llvm_ir_detailed, CrateType, LlvmBuildOptions, LlvmError, TargetSpec, TargetTriple,
};
use crate::nir::{load_nir_bytes, lower_n2_module, lower_source_to_nir, NOEB_V2_MAGIC};
use crate::sec_std::crypto::sha256;
use crate::sys::ast::ScalarType;
use crate::sys::frontend::n3::{is_n3_source, lower_n3_to_n2_with_map, remap_n2_error_line};
use crate::sys::prover::ProofCertificate;
use crate::sys::{parse_sys_noe, verify_sys_module};

/// Supported polyglot binding package targets for `noesis bind --lang <target>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindTarget {
    /// Complete publishable Safe Rust crate (`Cargo.toml` + `build.rs` + safe `src/lib.rs`).
    Rust,
    /// Zero-copy Python PEP 3118 buffer-protocol package + CPython C ext + PEP 427 `.whl`.
    Python,
    /// Node.js N-API native addon (`package.json`, `binding.gyp`, `src/addon.c`, `index.js`, `index.d.ts`).
    Node,
    /// Standalone C/C++ library package (`include/*.h`, `lib/*.a`, `lib/*.so`, `*.pc`, `CMakeLists.txt`).
    C,
    /// WebAssembly `wasm32-simd128` package (`.o`/`.wasm`, `index.mjs`, `index.d.ts`, `package.json`).
    Wasm,
    /// Zero-dependency TypeScript contract, typed Fetch/JSON-RPC client & JSON Schema package.
    TypeScript,
}

impl BindTarget {
    /// Canonical lowercase CLI name for `--lang`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::Node => "node",
            Self::C => "c",
            Self::Wasm => "wasm",
            Self::TypeScript => "ts",
        }
    }

    /// Parses a user-facing `--lang` target identifier.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "rust" | "rs" | "crate" => Some(Self::Rust),
            "python" | "py" | "wheel" | "whl" => Some(Self::Python),
            "node" | "nodejs" | "napi" | "n-api" | "js" => Some(Self::Node),
            "c" | "cpp" | "c++" | "cxx" | "native" => Some(Self::C),
            "wasm" | "wasm32" | "wasm32-simd128" | "webassembly" => Some(Self::Wasm),
            "ts" | "typescript" | "dts" => Some(Self::TypeScript),
            _ => None,
        }
    }

    /// All six supported targets in canonical order.
    pub const ALL: [BindTarget; 6] = [
        BindTarget::Rust,
        BindTarget::Python,
        BindTarget::Node,
        BindTarget::C,
        BindTarget::Wasm,
        BindTarget::TypeScript,
    ];
}

impl fmt::Display for BindTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Configuration controlling polyglot binding generation and native compilation.
#[derive(Debug, Clone)]
pub struct BindOptions {
    /// Target ecosystem to generate.
    pub target: BindTarget,
    /// Output directory where the generated package tree will be written.
    pub out_dir: PathBuf,
    /// Logical package/crate/library name (ASCII `[A-Za-z][A-Za-z0-9_-]*`).
    pub package_name: String,
    /// Package semantic version (default `"0.1.0"`).
    pub version: String,
    /// Exported C-ABI symbol prefix (default `"noesis"` -> `noesis_<fn>`).
    /// May be empty to export unprefixed function names.
    pub symbol_prefix: String,
    /// Native LLVM target specification used by `Rust`, `Python`, `Node`, and `C`.
    /// (`BindTarget::Wasm` always uses [`TargetSpec::wasm32_simd128`].)
    pub native_target: TargetSpec,
    /// Run mid-end NIR optimization passes prior to LLVM lowering (default `true`).
    pub run_nir_opt: bool,
    /// Package description embedded in manifests (`Cargo.toml`, `pyproject.toml`, `package.json`, `.pc`).
    pub description: String,
}

impl BindOptions {
    /// Constructs default options targeting `target` with package name and output directory.
    pub fn new(
        target: BindTarget,
        package_name: impl Into<String>,
        out_dir: impl Into<PathBuf>,
    ) -> Self {
        let pkg = package_name.into();
        let desc = format!("Zero-copy native Noesis bindings for `{pkg}`");
        Self {
            target,
            out_dir: out_dir.into(),
            package_name: pkg,
            version: "0.1.0".to_string(),
            symbol_prefix: "noesis".to_string(),
            native_target: TargetSpec::host(),
            run_nir_opt: true,
            description: desc,
        }
    }

    /// Sets the semantic version string (e.g. `"1.2.3"`).
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Sets the exported C-ABI symbol prefix (e.g. `"noesis"` or `""`).
    pub fn with_symbol_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.symbol_prefix = prefix.into();
        self
    }

    /// Sets the native LLVM compilation target specification.
    pub fn with_native_target(mut self, target: TargetSpec) -> Self {
        self.native_target = target;
        self
    }

    /// Enables or disables mid-end NIR optimization before LLVM compilation.
    pub fn with_nir_opt(mut self, enable: bool) -> Self {
        self.run_nir_opt = enable;
        self
    }

    /// Sets the human-readable package description embedded in package manifests.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }
}

/// Metadata for a single file produced inside a generated binding package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedFile {
    /// POSIX forward-slash path relative to `BindArtifactSet::out_dir`.
    pub relative_path: String,
    /// Full filesystem path on disk.
    pub path: PathBuf,
    /// Exact byte size on disk.
    pub bytes: usize,
    /// Lowercase hex SHA-256 digest of the file's contents.
    pub sha256_hex: String,
}

/// Complete manifest of all source, manifest, and compiled binary artifacts
/// generated by [`generate_binding_package`].
#[derive(Debug, Clone)]
pub struct BindArtifactSet {
    pub target: BindTarget,
    pub package_name: String,
    pub normalized_ident: String,
    pub version: String,
    pub symbol_prefix: String,
    pub module_blake3_hex: String,
    pub out_dir: PathBuf,
    /// Primary package entrypoint or archive (`Cargo.toml`, `.whl`, `package.json`, `.h`, `.wasm`/`.o`).
    pub primary_artifact: PathBuf,
    /// Paths to compiled native / WebAssembly / wheel binary artifacts.
    pub compiled_artifacts: Vec<PathBuf>,
    /// All generated files sorted deterministically by `relative_path`.
    pub files: Vec<GeneratedFile>,
    /// Number of exported Noesis functions bound in the package.
    pub exported_functions: usize,
    /// Number of columnar SoA schemas bound in the package.
    pub bound_schemas: usize,
}

impl BindArtifactSet {
    /// Looks up a generated file by its POSIX-normalized relative path.
    pub fn file(&self, relative_path: &str) -> Option<&GeneratedFile> {
        self.files.iter().find(|f| f.relative_path == relative_path)
    }

    /// Renders a concise deterministic manifest summary suitable for CLI output.
    pub fn manifest_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "noesis bind [{}] `{}` v{} (blake3={}, fns={}, schemas={})\n",
            self.target,
            self.package_name,
            self.version,
            &self.module_blake3_hex[..16],
            self.exported_functions,
            self.bound_schemas
        ));
        for f in &self.files {
            out.push_str(&format!(
                "  {:<44} {:>8} B  sha256:{}\n",
                f.relative_path,
                f.bytes,
                &f.sha256_hex[..16]
            ));
        }
        out
    }
}

/// Errors returned by `noesis bind` polyglot package generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    InvalidPackageName(String),
    InvalidVersion(String),
    InvalidSymbolPrefix(String),
    EmptyModule(String),
    UnsupportedSignature { function: String, detail: String },
    Parse(String),
    Verify(String),
    Lower(String),
    Llvm(LlvmError),
    LinkFailed { tool: String, stderr: String },
    Io(String),
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPackageName(m) => write!(f, "noesis bind invalid package name: {m}"),
            Self::InvalidVersion(m) => write!(f, "noesis bind invalid version: {m}"),
            Self::InvalidSymbolPrefix(m) => write!(f, "noesis bind invalid symbol prefix: {m}"),
            Self::EmptyModule(m) => write!(f, "noesis bind empty module: {m}"),
            Self::UnsupportedSignature { function, detail } => write!(
                f,
                "noesis bind unsupported FFI signature on function `{function}`: {detail}"
            ),
            Self::Parse(m) => write!(f, "noesis bind parse error: {m}"),
            Self::Verify(m) => write!(f, "noesis bind verification error: {m}"),
            Self::Lower(m) => write!(f, "noesis bind lowering error: {m}"),
            Self::Llvm(e) => write!(f, "noesis bind LLVM error: {e}"),
            Self::LinkFailed { tool, stderr } => {
                write!(f, "noesis bind linker `{tool}` failed:\n{stderr}")
            }
            Self::Io(m) => write!(f, "noesis bind I/O error: {m}"),
        }
    }
}

impl std::error::Error for BindError {}

impl From<LlvmError> for BindError {
    fn from(value: LlvmError) -> Self {
        Self::Llvm(value)
    }
}

/// Generates a complete polyglot binding package for `module` according to `options`.
pub fn generate_binding_package(
    module: &NirModule,
    options: &BindOptions,
) -> Result<BindArtifactSet, BindError> {
    generate_binding_package_with_proof(module, options, None)
}

fn generate_binding_package_with_proof(
    module: &NirModule,
    options: &BindOptions,
    proof: Option<&ProofCertificate>,
) -> Result<BindArtifactSet, BindError> {
    let meta = validate_options(options)?;
    validate_bindable_module(module)?;

    fs::create_dir_all(&options.out_dir).map_err(|e| {
        BindError::Io(format!(
            "failed to create output directory `{}`: {e}",
            options.out_dir.display()
        ))
    })?;

    let mut set = match options.target {
        BindTarget::Rust => rust_crate::generate_rust_crate(module, options, &meta)?,
        BindTarget::Python => python_wheel::generate_python_package(module, options, &meta)?,
        BindTarget::Node => node_napi::generate_node_napi_package(module, options, &meta)?,
        BindTarget::C => c_pkg::generate_c_package(module, options, &meta)?,
        BindTarget::Wasm => wasm_pkg::generate_wasm_package(module, options, &meta)?,
        BindTarget::TypeScript => ts_pkg::generate_ts_package(module, options, &meta, proof)?,
    };

    set.files
        .sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    Ok(set)
}

/// Parses, formally verifies (for `!N3` and `!N2`), lowers to NIR, and generates a polyglot
/// binding package directly from UTF-8 `.noe` source code.
pub fn generate_binding_package_from_source(
    source: &str,
    options: &BindOptions,
) -> Result<BindArtifactSet, BindError> {
    if is_n3_source(source) {
        let (n2_src, line_map) = lower_n3_for_bind(source)?;
        let sys_mod = parse_sys_noe(&n2_src)
            .map_err(|e| BindError::Parse(remap_n2_error_line(&e.to_string(), &line_map)))?;
        let proof = verify_sys_module(&sys_mod)
            .map_err(|e| BindError::Verify(remap_n2_error_line(&e.to_string(), &line_map)))?;
        let nir = lower_n2_module(&sys_mod).map_err(BindError::Lower)?;
        generate_binding_package_with_proof(&nir, options, Some(&proof))
    } else if is_sys_dialect(source) {
        let sys_mod = parse_sys_noe(source).map_err(|e| BindError::Parse(e.to_string()))?;
        let proof = verify_sys_module(&sys_mod).map_err(|e| BindError::Verify(e.to_string()))?;
        let nir = lower_n2_module(&sys_mod).map_err(BindError::Lower)?;
        generate_binding_package_with_proof(&nir, options, Some(&proof))
    } else {
        let nir = lower_source_to_nir(source).map_err(BindError::Lower)?;
        generate_binding_package(&nir, options)
    }
}

/// Lowers `!N3` source (including optional top-level `schema` definitions in either brace
/// `{ field: type, ... }` or `!N2` `schema ... end` form) into canonical `!N2` with a
/// 1:1 line map back to the original `!N3` source lines.
fn lower_n3_for_bind(source: &str) -> Result<(String, Vec<usize>), BindError> {
    let raw_lines: Vec<&str> = source.lines().collect();
    let mut stripped_lines: Vec<String> = Vec::with_capacity(raw_lines.len());
    let mut extracted_schemas: Vec<(usize, Vec<String>)> = Vec::new();

    let mut brace_depth: usize = 0;
    let mut i = 0usize;
    while i < raw_lines.len() {
        let line = raw_lines[i];
        let trimmed = strip_line_comment(line).trim();
        if brace_depth == 0
            && trimmed
                .strip_prefix("schema")
                .is_some_and(|rest| rest.starts_with(char::is_whitespace))
        {
            let start_line = i + 1;
            let (schema_n2_lines, consumed) = parse_n3_schema_block(&raw_lines, i)?;
            extracted_schemas.push((start_line, schema_n2_lines));
            for _ in 0..consumed {
                stripped_lines.push(String::new());
            }
            i += consumed;
            continue;
        }
        for ch in trimmed.chars() {
            match ch {
                '{' => brace_depth = brace_depth.saturating_add(1),
                '}' => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            }
        }
        stripped_lines.push(line.to_string());
        i += 1;
    }

    if extracted_schemas.is_empty() {
        let lowered =
            lower_n3_to_n2_with_map(source).map_err(|e| BindError::Parse(e.to_string()))?;
        return Ok((lowered.n2_source, lowered.line_map));
    }

    let stripped_src = format!("{}\n", stripped_lines.join("\n"));
    let lowered =
        lower_n3_to_n2_with_map(&stripped_src).map_err(|e| BindError::Parse(e.to_string()))?;

    let mut combined_lines: Vec<String> = Vec::new();
    let mut combined_map: Vec<usize> = Vec::new();
    let mut lowered_iter = lowered.n2_source.lines().zip(lowered.line_map);

    if let Some((hdr, hdr_line)) = lowered_iter.next() {
        combined_lines.push(hdr.to_string());
        combined_map.push(hdr_line);
    } else {
        combined_lines.push("!N2".to_string());
        combined_map.push(1);
    }

    for (src_line, schema_lines) in extracted_schemas {
        for sl in schema_lines {
            combined_lines.push(sl);
            combined_map.push(src_line);
        }
    }

    for (line, src_line) in lowered_iter {
        combined_lines.push(line.to_string());
        combined_map.push(src_line);
    }

    let mut out = combined_lines.join("\n");
    out.push('\n');
    Ok((out, combined_map))
}

fn strip_line_comment(line: &str) -> &str {
    line.split("//").next().unwrap_or(line)
}

fn parse_n3_schema_block(lines: &[&str], start: usize) -> Result<(Vec<String>, usize), BindError> {
    let first = strip_line_comment(lines[start]).trim();
    let line_no = start + 1;

    // Collect either a `{ ... }` block or a `!N2`-style `schema ... end` block.
    let mut consumed = 1usize;
    let mut header_part = first.to_string();
    let mut body_text = String::new();
    let is_brace_form = if let Some(brace_pos) = first.find('{') {
        header_part = first[..brace_pos].trim().to_string();
        let after = &first[brace_pos + 1..];
        if let Some(close_pos) = after.find('}') {
            body_text.push_str(&after[..close_pos]);
        } else {
            body_text.push_str(after);
            body_text.push('\n');
            let mut closed = false;
            while start + consumed < lines.len() {
                let cur = strip_line_comment(lines[start + consumed]).trim();
                consumed += 1;
                if let Some(close_pos) = cur.find('}') {
                    body_text.push_str(&cur[..close_pos]);
                    closed = true;
                    break;
                }
                body_text.push_str(cur);
                body_text.push('\n');
            }
            if !closed {
                return Err(BindError::Parse(format!(
                    "line {line_no}: unterminated `schema` block (missing `}}`)"
                )));
            }
        }
        true
    } else {
        // Check if the next non-empty line opens `{`, otherwise parse `!N2`-style until `end`.
        let mut look = start + 1;
        while look < lines.len() && strip_line_comment(lines[look]).trim().is_empty() {
            look += 1;
        }
        if look < lines.len() && strip_line_comment(lines[look]).trim().starts_with('{') {
            consumed = (look - start) + 1;
            let open_line = strip_line_comment(lines[look]).trim();
            let after = &open_line[1..];
            if let Some(close_pos) = after.find('}') {
                body_text.push_str(&after[..close_pos]);
            } else {
                body_text.push_str(after);
                body_text.push('\n');
                let mut closed = false;
                while start + consumed < lines.len() {
                    let cur = strip_line_comment(lines[start + consumed]).trim();
                    consumed += 1;
                    if let Some(close_pos) = cur.find('}') {
                        body_text.push_str(&cur[..close_pos]);
                        closed = true;
                        break;
                    }
                    body_text.push_str(cur);
                    body_text.push('\n');
                }
                if !closed {
                    return Err(BindError::Parse(format!(
                        "line {line_no}: unterminated `schema` block (missing `}}`)"
                    )));
                }
            }
            true
        } else {
            let mut closed = false;
            while start + consumed < lines.len() {
                let cur = strip_line_comment(lines[start + consumed]).trim();
                consumed += 1;
                if cur == "end" {
                    closed = true;
                    break;
                }
                if !cur.is_empty() {
                    body_text.push_str(cur);
                    body_text.push('\n');
                }
            }
            if !closed {
                return Err(BindError::Parse(format!(
                    "line {line_no}: unterminated `schema` block (expected `{{ ... }}` or `end`)"
                )));
            }
            false
        }
    };

    // Parse header tokens: `schema [align(N)] <Name>` or `schema <Name> [@align(N)|align(N)]`
    let hdr_tokens: Vec<&str> = header_part.split_whitespace().collect();
    let (align_spec, schema_name) = match hdr_tokens.as_slice() {
        ["schema", name] => (None, *name),
        ["schema", tok1, tok2] => {
            let t1 = tok1.trim_start_matches('@');
            let t2 = tok2.trim_start_matches('@');
            if t1.starts_with("align(") {
                (Some(t1.to_string()), *tok2)
            } else if t2.starts_with("align(") {
                (Some(t2.to_string()), *tok1)
            } else {
                return Err(BindError::Parse(format!(
                    "line {line_no}: invalid schema header `{header_part}`"
                )));
            }
        }
        _ => {
            return Err(BindError::Parse(format!(
                "line {line_no}: invalid schema header `{header_part}`"
            )));
        }
    };

    let mut out = Vec::new();
    if let Some(align) = align_spec {
        out.push(format!("schema {align} {schema_name}"));
    } else {
        out.push(format!("schema {schema_name}"));
    }

    let entries: Vec<&str> = if is_brace_form {
        body_text
            .split([',', ';', '\n'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        body_text
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    };

    for entry in entries {
        let (fname, fty) = entry.split_once(':').ok_or_else(|| {
            BindError::Parse(format!(
                "line {line_no}: invalid schema field `{entry}` (expected `field: type`)"
            ))
        })?;
        out.push(format!("  {}:{}", fname.trim(), fty.trim()));
    }
    out.push("end".to_string());

    Ok((out, consumed))
}

/// Loads a `.noe` source file or `.noeb` v2 binary capsule from disk, verifies `!N3`/`!N2`
/// proofs when given `.noe` source, and generates the requested polyglot binding package.
pub fn generate_binding_package_from_file(
    path: &Path,
    options: &BindOptions,
) -> Result<BindArtifactSet, BindError> {
    let raw = fs::read(path)
        .map_err(|e| BindError::Io(format!("failed to read `{}`: {e}", path.display())))?;
    if raw.starts_with(NOEB_V2_MAGIC) || raw.starts_with(b"NOE\x01") {
        let nir = load_nir_bytes(&raw).map_err(BindError::Lower)?;
        generate_binding_package(&nir, options)
    } else {
        let src = String::from_utf8(raw)
            .map_err(|e| BindError::Parse(format!("invalid UTF-8 in `{}`: {e}", path.display())))?;
        generate_binding_package_from_source(&src, options)
    }
}

// =============================================================================
// Shared Internal Metadata, Validation, ABI & Encoding Helpers
// =============================================================================

#[derive(Debug, Clone)]
pub(crate) struct NormalizedMeta {
    /// Original validated package name (e.g. `"systems-kernels"`).
    pub package_name: String,
    /// Cargo / npm kebab-or-snake lowercase package name.
    pub crate_name: String,
    /// Normalized lowercase C / Rust / Python / JS identifier (`[a-z][a-z0-9_]*`).
    pub ident: String,
    /// PascalCase identifier for generated classes/types.
    pub pascal_name: String,
    /// Validated version string.
    pub version: String,
    /// Validated C symbol prefix.
    pub symbol_prefix: String,
    /// Sanitized single-line description.
    pub description: String,
}

pub(crate) fn validate_options(options: &BindOptions) -> Result<NormalizedMeta, BindError> {
    let raw_pkg = options.package_name.trim();
    if raw_pkg.is_empty() || raw_pkg.len() > 128 {
        return Err(BindError::InvalidPackageName(format!(
            "`{raw_pkg}` must be 1..=128 ASCII characters"
        )));
    }
    let mut chars = raw_pkg.chars();
    let first = chars.next().unwrap();
    if !first.is_ascii_alphabetic() {
        return Err(BindError::InvalidPackageName(format!(
            "`{raw_pkg}` must start with an ASCII letter"
        )));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(BindError::InvalidPackageName(format!(
            "`{raw_pkg}` may only contain ASCII letters, digits, `_`, or `-`"
        )));
    }

    let crate_name = raw_pkg.to_ascii_lowercase();
    let ident = crate_name.replace('-', "_");
    let pascal_name = to_pascal_case(&ident);

    let ver = options.version.trim();
    if ver.is_empty() || ver.len() > 64 {
        return Err(BindError::InvalidVersion(format!(
            "`{ver}` must be 1..=64 characters"
        )));
    }
    if !ver.chars().next().unwrap().is_ascii_digit()
        || !ver
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '+' | '_'))
        || !ver.contains('.')
    {
        return Err(BindError::InvalidVersion(format!(
            "`{ver}` must be a valid version like `0.1.0`"
        )));
    }

    let prefix = options.symbol_prefix.trim();
    if !prefix.is_empty() {
        let mut pc = prefix.chars();
        let pf = pc.next().unwrap();
        if !(pf.is_ascii_alphabetic() || pf == '_')
            || !pc.all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(BindError::InvalidSymbolPrefix(format!(
                "`{prefix}` must be a valid C identifier or empty"
            )));
        }
    }

    let description = options
        .description
        .replace(['\r', '\n'], " ")
        .trim()
        .to_string();

    Ok(NormalizedMeta {
        package_name: raw_pkg.to_string(),
        crate_name,
        ident,
        pascal_name,
        version: ver.to_string(),
        symbol_prefix: prefix.to_string(),
        description,
    })
}

pub(crate) fn validate_bindable_module(module: &NirModule) -> Result<(), BindError> {
    module.validate().map_err(BindError::Lower)?;
    if module.functions.is_empty() {
        return Err(BindError::EmptyModule(
            "module contains 0 functions to export".to_string(),
        ));
    }

    for func in &module.functions {
        for (idx, param) in func.params.iter().enumerate() {
            match &param.ty {
                NirType::Scalar(_)
                | NirType::RoSlice(_)
                | NirType::MutSlice(_)
                | NirType::Own(_)
                | NirType::Res(_, _)
                | NirType::Arena => {}
                NirType::SoaRo(sname) | NirType::SoaMut(sname) => {
                    if module.schema(sname).is_none() {
                        return Err(BindError::UnsupportedSignature {
                            function: func.name.clone(),
                            detail: format!("parameter {idx} references unknown schema `{sname}`"),
                        });
                    }
                }
                other => {
                    return Err(BindError::UnsupportedSignature {
                        function: func.name.clone(),
                        detail: format!(
                            "parameter {idx} has non-FFI type `{}`",
                            other.display_name()
                        ),
                    });
                }
            }
        }
        match &func.ret_type {
            NirType::Void | NirType::Scalar(_) | NirType::Res(_, _) | NirType::Own(_) => {}
            other => {
                return Err(BindError::UnsupportedSignature {
                    function: func.name.clone(),
                    detail: format!(
                        "return type `{}` is not FFI-exportable",
                        other.display_name()
                    ),
                });
            }
        }
    }

    Ok(())
}

pub(crate) fn c_symbol_name(prefix: &str, fn_name: &str) -> String {
    if prefix.is_empty() {
        fn_name.to_string()
    } else {
        format!("{prefix}_{fn_name}")
    }
}

pub(crate) fn res_c_type_name(ok: ScalarType, err: ScalarType) -> String {
    format!("noesis_res_{}_{}", ok.name(), err.name())
}

pub(crate) fn own_c_type_name(elem: ScalarType) -> String {
    format!("noesis_own_{}", elem.name())
}

pub(crate) fn collect_res_types(module: &NirModule) -> Vec<(ScalarType, ScalarType)> {
    let mut out = Vec::new();
    let mut push = |ok: ScalarType, err: ScalarType| {
        if !out.contains(&(ok, err)) {
            out.push((ok, err));
        }
    };
    for f in &module.functions {
        for p in &f.params {
            if let NirType::Res(ok, err) = p.ty {
                push(ok, err);
            }
        }
        if let NirType::Res(ok, err) = f.ret_type {
            push(ok, err);
        }
    }
    out
}

pub(crate) fn collect_own_types(module: &NirModule) -> Vec<ScalarType> {
    let mut out = Vec::new();
    let mut push = |elem: ScalarType| {
        if !out.contains(&elem) {
            out.push(elem);
        }
    };
    for f in &module.functions {
        for p in &f.params {
            if let NirType::Own(elem) = p.ty {
                push(elem);
            }
        }
        if let NirType::Own(elem) = f.ret_type {
            push(elem);
        }
    }
    out
}

pub(crate) fn to_pascal_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cap_next = true;
    for ch in s.chars() {
        if ch == '_' || ch == '-' {
            cap_next = true;
        } else if cap_next {
            out.push(ch.to_ascii_uppercase());
            cap_next = false;
        } else {
            out.push(ch);
        }
    }
    if out.is_empty() {
        "NoesisModule".to_string()
    } else {
        out
    }
}

pub(crate) fn llvm_build_opts(
    options: &BindOptions,
    target: TargetSpec,
    crate_type: CrateType,
) -> LlvmBuildOptions {
    LlvmBuildOptions {
        target,
        crate_type,
        symbol_prefix: options.symbol_prefix.clone(),
        run_nir_opt: options.run_nir_opt,
        opt_config: Default::default(),
        emit_main_entrypoint: false,
    }
}

/// Probes emitted LLVM IR metadata (`uses_libm`, `uses_libc_alloc`) for linking configuration.
pub(crate) fn probe_llvm_link_needs(
    module: &NirModule,
    options: &BindOptions,
    target: TargetSpec,
) -> Result<(bool, bool), BindError> {
    let probe_opts = llvm_build_opts(options, target, CrateType::LlvmIr);
    let emitted = emit_llvm_ir_detailed(module, &probe_opts)?;
    Ok((emitted.uses_libm, emitted.uses_libc_alloc))
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

/// URL-safe Base64 encoding without padding (`=` stripped), as required by PEP 427 `RECORD`.
pub(crate) fn base64url_nopad(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n =
            (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8) | u32::from(input[i + 2]);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = u32::from(input[i]) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
    } else if rem == 2 {
        let n = (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
    }
    out
}

pub(crate) fn escape_toml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn escape_json_str(s: &str) -> String {
    escape_toml_str(s)
}

pub(crate) fn write_and_record(
    out_dir: &Path,
    relative_path: &str,
    bytes: &[u8],
    files: &mut Vec<GeneratedFile>,
) -> Result<PathBuf, BindError> {
    let full_path = out_dir.join(relative_path);
    if let Some(parent) = full_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            BindError::Io(format!(
                "failed to create directory `{}`: {e}",
                parent.display()
            ))
        })?;
    }
    fs::write(&full_path, bytes)
        .map_err(|e| BindError::Io(format!("failed to write `{}`: {e}", full_path.display())))?;
    files.push(GeneratedFile {
        relative_path: relative_path.to_string(),
        path: full_path.clone(),
        bytes: bytes.len(),
        sha256_hex: sha256_hex(bytes),
    });
    Ok(full_path)
}

pub(crate) fn record_existing_file(
    out_dir: &Path,
    relative_path: &str,
    files: &mut Vec<GeneratedFile>,
) -> Result<PathBuf, BindError> {
    let full_path = out_dir.join(relative_path);
    let bytes = fs::read(&full_path)
        .map_err(|e| BindError::Io(format!("failed to read `{}`: {e}", full_path.display())))?;
    files.push(GeneratedFile {
        relative_path: relative_path.to_string(),
        path: full_path.clone(),
        bytes: bytes.len(),
        sha256_hex: sha256_hex(&bytes),
    });
    Ok(full_path)
}

/// Platform tag used in PEP 427 `.whl` filenames and `WHEEL` metadata.
pub(crate) fn wheel_platform_tag(triple: TargetTriple) -> &'static str {
    match triple {
        TargetTriple::X86_64Linux | TargetTriple::NoStdX86_64 => "linux_x86_64",
        TargetTriple::Aarch64Linux => "linux_aarch64",
        TargetTriple::Wasm32Simd128 => "wasm32",
    }
}

/// Emits a standalone C11 / C++17 compatible header with exact LLVM C-ABI prototypes,
/// `res<T, E>` & `own<T>` structs, and typed columnar `SoA` view structs + inline helpers.
pub(crate) fn emit_c_header_from_nir(
    module: &NirModule,
    meta: &NormalizedMeta,
    module_blake3: &str,
) -> String {
    let guard = format!("NOESIS_BIND_{}_H", meta.ident.to_ascii_uppercase());
    let upper = meta.ident.to_ascii_uppercase();
    let schemas: HashMap<&str, &NirSchema> = module
        .schemas
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();
    let res_types = collect_res_types(module);
    let own_types = collect_own_types(module);

    let mut out = String::with_capacity(4096);
    out.push_str(&format!(
        "/* AUTO-GENERATED BY NOESIS BIND v{} — DO NOT EDIT BY HAND */\n",
        env!("CARGO_PKG_VERSION")
    ));
    out.push_str(&format!(
        "/* Package: {} v{} | NIR BLAKE3-256: {} */\n",
        meta.package_name, meta.version, module_blake3
    ));
    out.push_str("#pragma once\n");
    out.push_str(&format!("#ifndef {guard}\n#define {guard}\n\n"));
    out.push_str("#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n\n");
    out.push_str(&format!(
        "#define {upper}_VERSION \"{}\"\n#define {upper}_BLAKE3 \"{}\"\n\n",
        escape_toml_str(&meta.version),
        module_blake3
    ));
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");

    for &(ok, err) in &res_types {
        out.push_str(&format!(
            "typedef struct {{\n    bool is_ok;\n    {} ok;\n    {} err;\n}} {};\n\n",
            ok.c_type(),
            err.c_type(),
            res_c_type_name(ok, err)
        ));
    }

    for &elem in &own_types {
        out.push_str(&format!(
            "typedef struct {{\n    {} *ptr;\n    size_t len;\n}} {};\n\n",
            elem.c_type(),
            own_c_type_name(elem)
        ));
    }

    for schema in &module.schemas {
        let s_snake = schema.name.to_ascii_lowercase();
        out.push_str("typedef struct {\n");
        for fld in &schema.fields {
            out.push_str(&format!("    const {} *{};\n", fld.ty.c_type(), fld.name));
        }
        out.push_str("    size_t len;\n");
        out.push_str(&format!("}} {}_{}_soa_ro_t;\n\n", meta.ident, s_snake));

        out.push_str("typedef struct {\n");
        for fld in &schema.fields {
            out.push_str(&format!("    {} *{};\n", fld.ty.c_type(), fld.name));
        }
        out.push_str("    size_t len;\n");
        out.push_str(&format!("}} {}_{}_soa_mut_t;\n\n", meta.ident, s_snake));
    }

    for func in &module.functions {
        out.push_str(&format!(
            "{};\n",
            c_fn_prototype_nir(func, &schemas, &meta.symbol_prefix)
        ));
    }

    // Convenience inline wrappers accepting typed SoA view structs for functions with SoA params.
    let mut emitted_helpers = false;
    for func in &module.functions {
        let has_soa = func
            .params
            .iter()
            .any(|p| matches!(p.ty, NirType::SoaRo(_) | NirType::SoaMut(_)));
        if !has_soa {
            continue;
        }
        if !emitted_helpers {
            out.push_str("\n/* Typed SoA View Convenience Wrappers */\n");
            emitted_helpers = true;
        }
        let ret = c_ret_type_nir(&func.ret_type);
        let sym = c_symbol_name(&meta.symbol_prefix, &func.name);
        let mut h_params = Vec::new();
        let mut call_args = Vec::new();
        for (i, p) in func.params.iter().enumerate() {
            match &p.ty {
                NirType::Scalar(s) => {
                    h_params.push(format!("{} arg{i}", s.c_type()));
                    call_args.push(format!("arg{i}"));
                }
                NirType::Res(ok, err) => {
                    h_params.push(format!("{} arg{i}", res_c_type_name(*ok, *err)));
                    call_args.push(format!("arg{i}"));
                }
                NirType::Own(elem) => {
                    h_params.push(format!("{} arg{i}", own_c_type_name(*elem)));
                    call_args.push(format!("arg{i}"));
                }
                NirType::RoSlice(s) => {
                    h_params.push(format!(
                        "const {} *arg{i}_ptr, size_t arg{i}_len",
                        s.c_type()
                    ));
                    call_args.push(format!("arg{i}_ptr, arg{i}_len"));
                }
                NirType::MutSlice(s) => {
                    h_params.push(format!("{} *arg{i}_ptr, size_t arg{i}_len", s.c_type()));
                    call_args.push(format!("arg{i}_ptr, arg{i}_len"));
                }
                NirType::Arena => {
                    h_params.push(format!("uint8_t *arg{i}_ptr, size_t arg{i}_len"));
                    call_args.push(format!("arg{i}_ptr, arg{i}_len"));
                }
                NirType::SoaRo(sname) => {
                    let schema = schemas[sname.as_str()];
                    let s_snake = schema.name.to_ascii_lowercase();
                    h_params.push(format!("const {}_{}_soa_ro_t *arg{i}", meta.ident, s_snake));
                    for fld in &schema.fields {
                        call_args.push(format!("arg{i}->{}", fld.name));
                    }
                    call_args.push(format!("arg{i}->len"));
                }
                NirType::SoaMut(sname) => {
                    let schema = schemas[sname.as_str()];
                    let s_snake = schema.name.to_ascii_lowercase();
                    h_params.push(format!(
                        "const {}_{}_soa_mut_t *arg{i}",
                        meta.ident, s_snake
                    ));
                    for fld in &schema.fields {
                        call_args.push(format!("arg{i}->{}", fld.name));
                    }
                    call_args.push(format!("arg{i}->len"));
                }
                _ => {}
            }
        }
        let params_str = if h_params.is_empty() {
            "void".to_string()
        } else {
            h_params.join(", ")
        };
        let ret_stmt = if func.ret_type == NirType::Void {
            format!("    {sym}({});\n", call_args.join(", "))
        } else {
            format!("    return {sym}({});\n", call_args.join(", "))
        };
        out.push_str(&format!(
            "static inline {ret} {sym}_soa({params_str}) {{\n{ret_stmt}}}\n"
        ));
    }

    out.push_str("\n#ifdef __cplusplus\n}\n#endif\n\n");
    out.push_str(&format!("#endif /* {guard} */\n"));
    out
}

pub(crate) fn c_ret_type_nir(ret: &NirType) -> String {
    match ret {
        NirType::Scalar(s) => s.c_type().to_string(),
        NirType::Res(ok, err) => res_c_type_name(*ok, *err),
        NirType::Own(elem) => own_c_type_name(*elem),
        _ => "void".to_string(),
    }
}

pub(crate) fn c_fn_prototype_nir(
    func: &NirFunction,
    schemas: &HashMap<&str, &NirSchema>,
    prefix: &str,
) -> String {
    let ret = c_ret_type_nir(&func.ret_type);
    let sym = c_symbol_name(prefix, &func.name);
    let mut args = Vec::new();
    for (i, p) in func.params.iter().enumerate() {
        match &p.ty {
            NirType::Scalar(s) => args.push(format!("{} arg{i}", s.c_type())),
            NirType::Res(ok, err) => args.push(format!("{} arg{i}", res_c_type_name(*ok, *err))),
            NirType::Own(elem) => args.push(format!("{} arg{i}", own_c_type_name(*elem))),
            NirType::RoSlice(s) => {
                args.push(format!(
                    "const {} *arg{i}_ptr, size_t arg{i}_len",
                    s.c_type()
                ));
            }
            NirType::MutSlice(s) => {
                args.push(format!("{} *arg{i}_ptr, size_t arg{i}_len", s.c_type()));
            }
            NirType::Arena => {
                args.push(format!("uint8_t *arg{i}_ptr, size_t arg{i}_len"));
            }
            NirType::SoaRo(sname) => {
                let schema = schemas[sname.as_str()];
                for fld in &schema.fields {
                    args.push(format!(
                        "const {} *arg{i}_{}_ptr",
                        fld.ty.c_type(),
                        fld.name
                    ));
                }
                args.push(format!("size_t arg{i}_len"));
            }
            NirType::SoaMut(sname) => {
                let schema = schemas[sname.as_str()];
                for fld in &schema.fields {
                    args.push(format!("{} *arg{i}_{}_ptr", fld.ty.c_type(), fld.name));
                }
                args.push(format!("size_t arg{i}_len"));
            }
            _ => {}
        }
    }
    let arg_list = if args.is_empty() {
        "void".to_string()
    } else {
        args.join(", ")
    };
    format!("{ret} {sym}({arg_list})")
}
