//! Full Implementations of All 7 Built-In Noesis MCP Tools & Shared CLI Helpers.
//!
//! Exposed tools:
//! 1. `noesis_check`   — Formal type/alias/bounds/contract verification (`--diag json v2` + optional 1-turn patch)
//! 2. `noesis_mask`    — GBNF grammar, prompt card, or stateful `MaskEngine` prefix & vocab filtering
//! 3. `noesis_jit_run` — Sub-millisecond Tier-1 native `x86_64` JIT compile & typed execution
//! 4. `noesis_build`   — Tier-2 direct LLVM 18 IR emission & multi-target native compilation
//! 5. `noesis_tune`    — Hybrid Forward-Mode AutoDiff + CMA-ES continuous parameter optimization
//! 6. `noesis_lens`    — Formal safety, bounds-elimination & math audit certificate projection
//! 7. `noesis_skills`  — Embedded universal Coding Agent `SKILL.md` / compact card / JSON descriptor

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::jit::{JitArg, JitModule, JitValue};
use crate::mcp::json::{parse_json, JsonValue};
use crate::mcp::skills::{render_skills, SkillAgent, SkillFormat};
use crate::nir::llvm::{
    compile_nir_llvm, emit_llvm_ir_detailed, CrateType, LlvmBuildOptions, TargetSpec, TargetTriple,
};
use crate::nir::{
    decode_noeb_v2, load_nir_bytes, lower_n1_module, lower_n2_module, NirModule, NirType,
};
use crate::sys::ast::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, ScalarType,
};
use crate::sys::diag::{apply_diagnostic_patch, check_n3_file_report, check_source_report};
use crate::sys::mask::{emit_llm_prompt_card, emit_n2_gbnf, AdvanceStatus, MaskEngine};
use crate::sys::{emit_native_sources, parse_sys_noe, render_sys_lens_report, verify_sys_module};
use crate::tune::{
    emit_tuned_n1_noe, emit_tuned_noeb_v2, tune_module, Dataset, TuneConfig, TuneStrategy,
};
use crate::{
    decode_binary, is_sys_dialect, parse_noe, render_lens_report, render_nir_lens_report,
    NOEB_V2_MAGIC,
};

/// Result returned by [`dispatch_tool`].
#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub text: String,
    pub is_error: bool,
}

/// Dispatch failure distinguishing JSON-RPC `-32602` parameter errors from runtime tool errors.
#[derive(Debug, Clone)]
pub enum ToolError {
    /// Missing/invalid tool name or malformed argument types (maps to JSON-RPC `-32602`).
    InvalidParams(String),
    /// Valid call whose execution/compilation failed (returned inside MCP result with `isError: true`).
    Execution(String),
}

impl ToolOutput {
    fn ok_text(text: String) -> Self {
        Self {
            text,
            is_error: false,
        }
    }

    fn ok_json(val: JsonValue) -> Self {
        Self {
            text: val.to_json_string(),
            is_error: false,
        }
    }
}

/// Returns the MCP `tools/list` schema descriptors for all 7 built-in Noesis tools.
pub fn tool_definitions() -> Vec<JsonValue> {
    vec![
        tool_def(
            "noesis_check",
            "Check !N3, !N2 or !N1 text (--diag json v2), or inspect binary capsule integrity. File-backed !N3 resolves imports relative to the entry file; inline source never loads imports. One-turn patches apply only to !N2 source.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        (
                            "source",
                            prop("string", "Inline .noe source code to verify (provide `source` or `path`)."),
                        ),
                        (
                            "path",
                            prop("string", "Optional filesystem path to a .noe or .noeb v2 file (also used as display path when `source` is provided)."),
                        ),
                        (
                            "apply_patch",
                            prop("boolean", "If true and verification fails with a structured patch, automatically apply the minimal 1-turn patch and return `patched_source` + `patched_check`."),
                        ),
                    ]),
                ),
            ]),
        ),
        tool_def(
            "noesis_mask",
            "Emit the !N2 GBNF constrained-decoding grammar, compact LLM prompt card, OR run stateful type-/register-/capability-aware `MaskEngine` prefix validation with optional vocabulary token filtering.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        (
                            "mode",
                            prop("string", "Operation mode: `gbnf`, `prompt`, or `prefix` (defaults to `prefix` when `prefix` is supplied, else `gbnf`)."),
                        ),
                        (
                            "format",
                            prop("string", "Alias for `mode` (`gbnf`, `prompt`, or `prefix`)."),
                        ),
                        (
                            "prefix",
                            prop("string", "Partial or complete !N2 source prefix to feed into stateful `MaskEngine`."),
                        ),
                        (
                            "vocab",
                            JsonValue::object([
                                ("type", JsonValue::from("array")),
                                ("items", JsonValue::object([("type", JsonValue::from("string"))])),
                                ("description", JsonValue::from("Optional candidate token vocabulary filtered via `MaskEngine::filter_vocab`.")),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
        tool_def(
            "noesis_jit_run",
            "Compile a .noe module via the sub-millisecond pure-Rust Tier-1 native x86_64 JIT (`JitModule::compile_source`) and execute the target function with typed JSON arguments.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        (
                            "source",
                            prop("string", "Inline .noe source code to JIT-compile and execute (provide `source` or `path`)."),
                        ),
                        (
                            "path",
                            prop("string", "Filesystem path to a .noe or .noeb module."),
                        ),
                        (
                            "fn",
                            prop("string", "Function name to invoke (defaults to module entry function)."),
                        ),
                        (
                            "function",
                            prop("string", "Alias for `fn`."),
                        ),
                        (
                            "args",
                            JsonValue::object([
                                ("type", JsonValue::from("array")),
                                ("description", JsonValue::from("Positional JSON arguments matched to the function signature (scalars, arrays/strings for slices, byte capacity for arena, {\"ok\"|\"err\"} for res<T,E>).")),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
        tool_def(
            "noesis_build",
            "Compile a Noesis module via Tier-2 direct LLVM 18 IR (`NIR -> LLVM 18 IR`, zero C intermediary) for x86_64, aarch64, wasm32-simd128, or no_std, optionally writing native artifacts and Safe Rust/C FFI bindings.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        ("source", prop("string", "Inline .noe source code to compile (provide `source` or `path`).")),
                        ("path", prop("string", "Filesystem path to a .noe or .noeb module.")),
                        ("target", prop("string", "Target triple: `x86_64`, `aarch64`, `wasm32`, or `no_std` (default: host x86_64).")),
                        ("crate_type", prop("string", "Artifact type: `bin`, `cdylib`, `staticlib`, `obj`, `asm`, or `llvm-ir`.")),
                        ("output_path", prop("string", "Optional filesystem path to emit the compiled artifact via `compile_nir_llvm`.")),
                        ("prefix", prop("string", "Exported C-ABI symbol prefix (default: `noesis`).")),
                        ("run_nir_opt", prop("boolean", "Run NIR E-Graph & value-range optimizer before LLVM lowering (default: true).")),
                        ("emit_bindings", prop("boolean", "When true on !N2 input, also return generated Safe Rust FFI (`rust_ffi`) and C header (`c_header`).")),
                        ("ir_preview_lines", prop("integer", "Maximum number of LLVM IR lines to include in `llvm_ir_preview` (default: 60).")),
                    ]),
                ),
            ]),
        ),
        tool_def(
            "noesis_tune",
            "Continuously optimize inline @Q8 Reflex Cell weights and float constants via Hybrid Forward-Mode AutoDiff + Hansen CMA-ES against a supervised (inputs, targets) JSON dataset.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        ("source", prop("string", "Inline .noe source code to tune (provide `source` or `path`).")),
                        ("path", prop("string", "Filesystem path to a .noe or .noeb module.")),
                        (
                            "dataset",
                            JsonValue::object([
                                ("description", JsonValue::from("Supervised dataset: `{\"inputs\": [[...]], \"targets\": [[...]]}` or `[{\"input\": [...], \"target\": [...]}]`.")),
                            ]),
                        ),
                        ("strategy", prop("string", "Optimizer strategy: `hybrid` (default), `autodiff`, or `cmaes`.")),
                        ("iters", prop("integer", "Iteration budget (AutoDiff steps / CMA-ES generations).")),
                        ("seed", prop("integer", "Deterministic PRNG seed.")),
                        ("learning_rate", prop("number", "Peak Adam learning rate for AutoDiff.")),
                        ("target_loss", prop("number", "Early-stopping MSE loss target.")),
                        ("tune_cells", prop("boolean", "Tune inline @Q8 Reflex Cell weights (default: true).")),
                        ("tune_constants", prop("boolean", "Tune float constants (default: true).")),
                        ("function", prop("string", "Optional function name to target.")),
                        ("output_path", prop("string", "Optional path to write tuned `.noeb` v2 or `!N1` `.noe` artifact.")),
                    ]),
                ),
                ("required", JsonValue::Array(vec![JsonValue::from("dataset")])),
            ]),
        ),
        tool_def(
            "noesis_lens",
            "Project a human-auditable formal safety, bounds-elimination, linear capability, contract, and math audit certificate for a .noe or .noeb module.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        ("source", prop("string", "Inline .noe source code to audit (provide `source` or `path`).")),
                        ("path", prop("string", "Filesystem path to a .noe or .noeb module.")),
                    ]),
                ),
            ]),
        ),
        tool_def(
            "noesis_skills",
            "Return the built-in universal Coding Agent Noesis SKILL.md (or compact prompt card / JSON descriptor) embedded directly inside the single `noesis` binary.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        ("format", prop("string", "Output format: `md` (default), `compact`, or `json`.")),
                        ("agent", prop("string", "Optional agent dialect: `all`, `claude`, `codex`, `cursor`, or `antigravity`.")),
                    ]),
                ),
            ]),
        ),
        tool_def(
            "noesis_web_build",
            "Build a full-stack Noesis Web project (`web/` TS/TSX/JSX/CSS + `routes/` !N3 native routes) in sub-millisecond time without Node.js or Vite.",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                (
                    "properties",
                    JsonValue::object([
                        ("project_dir", prop("string", "Path to the Noesis Web project directory.")),
                        ("out_dir", prop("string", "Optional output directory (defaults to `<project_dir>/dist`).")),
                        ("minify", prop("boolean", "Minify JS & CSS bundles (default true).")),
                        ("gzip", prop("boolean", "Pre-compress assets with gzip (default true).")),
                        ("emit_native_so", prop("boolean", "Emit standalone Zero-LLVM ELF64 `.so` libraries for `!N3` routes (default false).")),
                    ]),
                ),
                ("required", JsonValue::Array(vec![JsonValue::from("project_dir")])),
            ]),
        ),
    ]
}

fn tool_def(name: &str, description: &str, input_schema: JsonValue) -> JsonValue {
    JsonValue::object([
        ("name", JsonValue::from(name)),
        ("description", JsonValue::from(description)),
        ("inputSchema", input_schema),
    ])
}

fn prop(ty: &str, description: &str) -> JsonValue {
    JsonValue::object([
        ("type", JsonValue::from(ty)),
        ("description", JsonValue::from(description)),
    ])
}

/// Dispatches an MCP `tools/call` invocation to one of the 8 built-in tools.
pub fn dispatch_tool(
    name: &str,
    args: &BTreeMap<String, JsonValue>,
) -> Result<ToolOutput, ToolError> {
    match name {
        "noesis_check" => tool_check(args),
        "noesis_mask" => tool_mask(args),
        "noesis_jit_run" => tool_jit_run(args),
        "noesis_build" => tool_build(args),
        "noesis_tune" => tool_tune(args),
        "noesis_lens" => tool_lens(args),
        "noesis_skills" => tool_skills(args),
        "noesis_web_build" => tool_web_build(args),
        other => Err(ToolError::InvalidParams(format!("unknown tool `{other}`"))),
    }
}

// ---------------------------------------------------------------------------
// Argument Parsing Helpers
// ---------------------------------------------------------------------------

fn opt_str<'a>(
    args: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<&'a str>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Str(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(ToolError::InvalidParams(format!(
            "parameter `{key}` must be a string"
        ))),
    }
}

fn opt_bool(args: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<bool>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ToolError::InvalidParams(format!(
            "parameter `{key}` must be a boolean"
        ))),
    }
}

fn opt_usize(args: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<usize>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v.as_usize().map(Some).ok_or_else(|| {
            ToolError::InvalidParams(format!("parameter `{key}` must be a non-negative integer"))
        }),
    }
}

fn opt_u64(args: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<u64>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            ToolError::InvalidParams(format!(
                "parameter `{key}` must be a non-negative 64-bit integer"
            ))
        }),
    }
}

fn opt_f64(args: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<f64>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| {
            ToolError::InvalidParams(format!("parameter `{key}` must be a finite number"))
        }),
    }
}

enum LoadedInput {
    Text { logical_path: String, src: String },
    Binary { path: String, raw: Vec<u8> },
}

fn load_source_or_path(args: &BTreeMap<String, JsonValue>) -> Result<LoadedInput, ToolError> {
    let source = opt_str(args, "source")?;
    let path = opt_str(args, "path")?;
    match (source, path) {
        (Some(src), path_opt) => Ok(LoadedInput::Text {
            logical_path: path_opt.unwrap_or("<inline>.noe").to_string(),
            src: src.to_string(),
        }),
        (None, Some(p)) => {
            let raw = fs::read(p)
                .map_err(|e| ToolError::Execution(format!("failed to read `{p}`: {e}")))?;
            if raw.starts_with(NOEB_V2_MAGIC) || raw.starts_with(b"NOE\x01") {
                Ok(LoadedInput::Binary {
                    path: p.to_string(),
                    raw,
                })
            } else {
                let src = String::from_utf8(raw)
                    .map_err(|e| ToolError::Execution(format!("invalid UTF-8 in `{p}`: {e}")))?;
                Ok(LoadedInput::Text {
                    logical_path: p.to_string(),
                    src,
                })
            }
        }
        (None, None) => Err(ToolError::InvalidParams(
            "expected either `source` (string) or `path` (string)".to_string(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Tool 1: `noesis_check`
// ---------------------------------------------------------------------------

fn tool_check(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let apply_patch = opt_bool(args, "apply_patch")?.unwrap_or(false);
    match load_source_or_path(args)? {
        LoadedInput::Binary { path, raw } => {
            if raw.starts_with(NOEB_V2_MAGIC) {
                match decode_noeb_v2(&raw) {
                    Ok(nir) => Ok(ToolOutput::ok_json(JsonValue::object([
                        ("ok", JsonValue::Bool(true)),
                        ("dialect", JsonValue::from(nir.dialect.name())),
                        ("path", JsonValue::from(path)),
                        ("functions_verified", JsonValue::from(nir.functions.len())),
                        ("blocks", JsonValue::from(nir.total_blocks())),
                        ("insts", JsonValue::from(nir.total_insts())),
                        ("blake3", JsonValue::from(nir.structural_hash_hex())),
                        ("diagnostics", JsonValue::Array(Vec::new())),
                    ]))),
                    Err(e) => Ok(ToolOutput::ok_json(JsonValue::object([
                        ("ok", JsonValue::Bool(false)),
                        ("dialect", JsonValue::from("nir-v2")),
                        ("path", JsonValue::from(path)),
                        (
                            "diagnostics",
                            JsonValue::Array(vec![JsonValue::object([
                                ("code", JsonValue::from("E4001")),
                                ("phase", JsonValue::from("decode")),
                                ("message", JsonValue::from(e.to_string())),
                            ])]),
                        ),
                    ]))),
                }
            } else {
                match decode_binary(&raw) {
                    Ok(m) => Ok(ToolOutput::ok_json(JsonValue::object([
                        ("ok", JsonValue::Bool(true)),
                        ("dialect", JsonValue::from("!N1")),
                        ("path", JsonValue::from(path)),
                        ("in_arity", JsonValue::from(m.in_arity)),
                        ("static_fuel_bound", JsonValue::from(m.static_fuel_bound())),
                        ("diagnostics", JsonValue::Array(Vec::new())),
                    ]))),
                    Err(e) => Ok(ToolOutput::ok_json(JsonValue::object([
                        ("ok", JsonValue::Bool(false)),
                        ("dialect", JsonValue::from("!N1")),
                        ("path", JsonValue::from(path)),
                        (
                            "diagnostics",
                            JsonValue::Array(vec![JsonValue::object([
                                ("code", JsonValue::from("E4001")),
                                ("phase", JsonValue::from("decode")),
                                ("message", JsonValue::from(e.to_string())),
                            ])]),
                        ),
                    ]))),
                }
            }
        }
        LoadedInput::Text { logical_path, src } => {
            // A display path accompanying inline source is not permission to load its imports.
            let report = if opt_str(args, "source")?.is_none()
                && crate::sys::frontend::n3::is_n3_source(&src)
            {
                check_n3_file_report(Path::new(&logical_path), &src)
            } else {
                check_source_report(&logical_path, &src)
            };
            let mut root = parse_json(&report.to_json())
                .map_err(|e| ToolError::Execution(format!("internal report JSON error: {e}")))?;

            if apply_patch && !report.ok {
                // Suggested IR edits are never edits to original N3 source.
                if let Some(patch) = report
                    .diagnostics
                    .first()
                    .filter(|_| report.dialect == "!N2")
                    .and_then(|d| d.patch.as_ref())
                {
                    let patched_source = apply_diagnostic_patch(&src, patch);
                    let recheck = check_source_report(&logical_path, &patched_source);
                    let recheck_json = parse_json(&recheck.to_json()).map_err(|e| {
                        ToolError::Execution(format!("internal recheck JSON error: {e}"))
                    })?;
                    if let Some(obj) = root.as_object_mut() {
                        obj.insert("patch_applied".to_string(), JsonValue::Bool(true));
                        obj.insert("patched_source".to_string(), JsonValue::Str(patched_source));
                        obj.insert("patched_check".to_string(), recheck_json);
                    }
                } else if let Some(obj) = root.as_object_mut() {
                    obj.insert("patch_applied".to_string(), JsonValue::Bool(false));
                }
            }
            Ok(ToolOutput::ok_json(root))
        }
    }
}

// ---------------------------------------------------------------------------
// Tool 2: `noesis_mask`
// ---------------------------------------------------------------------------

fn tool_mask(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let prefix_opt = opt_str(args, "prefix")?;
    let mode_raw = opt_str(args, "mode")?.or(opt_str(args, "format")?);
    let mode = match mode_raw {
        Some(m) => m.trim().to_ascii_lowercase(),
        None => {
            if prefix_opt.is_some() || args.contains_key("vocab") {
                "prefix".to_string()
            } else {
                "gbnf".to_string()
            }
        }
    };

    match mode.as_str() {
        "gbnf" => Ok(ToolOutput::ok_json(JsonValue::object([
            ("ok", JsonValue::Bool(true)),
            ("mode", JsonValue::from("gbnf")),
            ("gbnf", JsonValue::from(emit_n2_gbnf())),
        ]))),
        "prompt" | "card" => Ok(ToolOutput::ok_json(JsonValue::object([
            ("ok", JsonValue::Bool(true)),
            ("mode", JsonValue::from("prompt")),
            ("prompt", JsonValue::from(emit_llm_prompt_card())),
        ]))),
        "prefix" | "engine" | "state" => {
            let vocab_opt: Option<Vec<String>> = match args.get("vocab") {
                None | Some(JsonValue::Null) => None,
                Some(JsonValue::Array(arr)) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for (idx, item) in arr.iter().enumerate() {
                        let tok = item.as_str().ok_or_else(|| {
                            ToolError::InvalidParams(format!(
                                "parameter `vocab[{idx}]` must be a string"
                            ))
                        })?;
                        out.push(tok.to_string());
                    }
                    Some(out)
                }
                Some(_) => {
                    return Err(ToolError::InvalidParams(
                        "parameter `vocab` must be an array of strings".to_string(),
                    ));
                }
            };

            let prefix = prefix_opt.unwrap_or("");
            let mut engine = MaskEngine::new();
            match engine.advance(prefix) {
                Ok(status) => {
                    let state_json = parse_json(&engine.to_json_state()).map_err(|e| {
                        ToolError::Execution(format!("internal mask state JSON error: {e}"))
                    })?;
                    let allowed_cont = state_json
                        .get("allowed")
                        .cloned()
                        .unwrap_or(JsonValue::Null);
                    let status_str = match status {
                        AdvanceStatus::Complete => "complete",
                        AdvanceStatus::InProgress => "in_progress",
                    };
                    let mut map = BTreeMap::new();
                    map.insert("ok".to_string(), JsonValue::Bool(true));
                    map.insert("mode".to_string(), JsonValue::from("prefix"));
                    map.insert("status".to_string(), JsonValue::from(status_str));
                    map.insert("state".to_string(), state_json);
                    map.insert("allowed_continuations".to_string(), allowed_cont);

                    if let Some(vocab) = vocab_opt {
                        let refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
                        let accepted_idx = engine.filter_vocab(&refs);
                        let accepted_tokens: Vec<JsonValue> = accepted_idx
                            .iter()
                            .map(|&idx| JsonValue::from(vocab[idx].as_str()))
                            .collect();
                        let accepted_idx_json: Vec<JsonValue> =
                            accepted_idx.into_iter().map(JsonValue::from).collect();
                        map.insert(
                            "accepted_indices".to_string(),
                            JsonValue::Array(accepted_idx_json),
                        );
                        map.insert(
                            "accepted_tokens".to_string(),
                            JsonValue::Array(accepted_tokens),
                        );
                    }

                    Ok(ToolOutput::ok_json(JsonValue::Object(map)))
                }
                Err(err) => Ok(ToolOutput::ok_json(JsonValue::object([
                    ("ok", JsonValue::Bool(false)),
                    ("mode", JsonValue::from("prefix")),
                    (
                        "error",
                        JsonValue::object([
                            ("kind", JsonValue::from(format!("{:?}", err.kind))),
                            ("line", JsonValue::from(err.line)),
                            ("col", JsonValue::from(err.col)),
                            ("message", JsonValue::from(err.message)),
                        ]),
                    ),
                ]))),
            }
        }
        other => Err(ToolError::InvalidParams(format!(
            "invalid `mode` `{other}` (expected `gbnf`, `prompt`, or `prefix`)"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Tool 3: `noesis_jit_run`
// ---------------------------------------------------------------------------

fn parse_scalar_json_arg(ty: ScalarType, val: &JsonValue) -> Result<JitArg, String> {
    let parse_i128 = |v: &JsonValue| -> Result<i128, String> {
        if let Some(n) = v.as_i128() {
            return Ok(n);
        }
        if let Some(s) = v.as_str() {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                return i128::from_str_radix(hex, 16)
                    .map_err(|_| format!("invalid hex i128 `{t}`"));
            }
            return t
                .parse::<i128>()
                .map_err(|_| format!("invalid integer string `{t}`"));
        }
        Err(format!("expected `{}` integer", ty.name()))
    };

    let parse_u128 = |v: &JsonValue| -> Result<u128, String> {
        if let Some(n) = v.as_u128() {
            return Ok(n);
        }
        if let Some(s) = v.as_str() {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                return u128::from_str_radix(hex, 16)
                    .map_err(|_| format!("invalid hex u128 `{t}`"));
            }
            return t
                .parse::<u128>()
                .map_err(|_| format!("invalid unsigned integer string `{t}`"));
        }
        Err(format!("expected `{}` unsigned integer", ty.name()))
    };

    Ok(match ty {
        ScalarType::I8 => {
            JitArg::I8(i8::try_from(parse_i128(val)?).map_err(|_| "value out of i8 range")?)
        }
        ScalarType::I16 => {
            JitArg::I16(i16::try_from(parse_i128(val)?).map_err(|_| "value out of i16 range")?)
        }
        ScalarType::I32 => {
            JitArg::I32(i32::try_from(parse_i128(val)?).map_err(|_| "value out of i32 range")?)
        }
        ScalarType::I64 => {
            JitArg::I64(i64::try_from(parse_i128(val)?).map_err(|_| "value out of i64 range")?)
        }
        ScalarType::I128 => JitArg::I128(parse_i128(val)?),
        ScalarType::U8 => {
            JitArg::U8(u8::try_from(parse_u128(val)?).map_err(|_| "value out of u8 range")?)
        }
        ScalarType::U16 => {
            JitArg::U16(u16::try_from(parse_u128(val)?).map_err(|_| "value out of u16 range")?)
        }
        ScalarType::U32 => {
            JitArg::U32(u32::try_from(parse_u128(val)?).map_err(|_| "value out of u32 range")?)
        }
        ScalarType::U64 => {
            JitArg::U64(u64::try_from(parse_u128(val)?).map_err(|_| "value out of u64 range")?)
        }
        ScalarType::U128 => JitArg::U128(parse_u128(val)?),
        ScalarType::Usize => JitArg::Usize(
            usize::try_from(parse_u128(val)?).map_err(|_| "value out of usize range")?,
        ),
        ScalarType::F16 => {
            let f = val
                .as_f64()
                .ok_or_else(|| "expected float for f16".to_string())?;
            JitArg::F16(f32_to_f16_bits(f as f32))
        }
        ScalarType::BF16 => {
            let f = val
                .as_f64()
                .ok_or_else(|| "expected float for bf16".to_string())?;
            JitArg::BF16(f32_to_bf16_bits(f as f32))
        }
        ScalarType::F32 => {
            let f = val
                .as_f64()
                .ok_or_else(|| "expected float for f32".to_string())?;
            JitArg::F32(f as f32)
        }
        ScalarType::F64 => {
            let f = val
                .as_f64()
                .ok_or_else(|| "expected float for f64".to_string())?;
            JitArg::F64(f)
        }
        ScalarType::Bool => match val {
            JsonValue::Bool(b) => JitArg::Bool(*b),
            JsonValue::Int(0) => JitArg::Bool(false),
            JsonValue::Int(1) => JitArg::Bool(true),
            _ => return Err("expected boolean (`true`/`false`)".to_string()),
        },
    })
}

fn jit_arg_to_le_bytes(arg: &JitArg, out: &mut Vec<u8>) {
    match *arg {
        JitArg::I8(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::I128(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::U8(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::U128(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::Usize(v) => out.extend_from_slice(&(v as u64).to_le_bytes()),
        JitArg::F16(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::BF16(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
        JitArg::Bool(v) => out.push(u8::from(v)),
        _ => {}
    }
}

fn jit_arg_to_value(arg: JitArg) -> JitValue {
    match arg {
        JitArg::I8(v) => JitValue::I8(v),
        JitArg::I16(v) => JitValue::I16(v),
        JitArg::I32(v) => JitValue::I32(v),
        JitArg::I64(v) => JitValue::I64(v),
        JitArg::I128(v) => JitValue::I128(v),
        JitArg::U8(v) => JitValue::U8(v),
        JitArg::U16(v) => JitValue::U16(v),
        JitArg::U32(v) => JitValue::U32(v),
        JitArg::U64(v) => JitValue::U64(v),
        JitArg::U128(v) => JitValue::U128(v),
        JitArg::Usize(v) => JitValue::Usize(v),
        JitArg::F16(v) => JitValue::F16(v),
        JitArg::BF16(v) => JitValue::BF16(v),
        JitArg::F32(v) => JitValue::F32(v),
        JitArg::F64(v) => JitValue::F64(v),
        JitArg::Bool(v) => JitValue::Bool(v),
        _ => JitValue::Void,
    }
}

fn parse_slice_json_bytes(elem: ScalarType, val: &JsonValue) -> Result<(Vec<u8>, usize), String> {
    if elem == ScalarType::U8 {
        if let Some(s) = val.as_str() {
            let bytes = s.as_bytes().to_vec();
            let len = bytes.len();
            return Ok((bytes, len));
        }
    }
    let arr = val
        .as_array()
        .ok_or_else(|| format!("expected JSON array for slice<{}>", elem.name()))?;
    let mut bytes = Vec::new();
    for item in arr {
        let scalar = parse_scalar_json_arg(elem, item)?;
        jit_arg_to_le_bytes(&scalar, &mut bytes);
    }
    Ok((bytes, arr.len()))
}

fn decode_slice_bytes_to_json(elem: ScalarType, bytes: &[u8], len: usize) -> JsonValue {
    let mut out = Vec::with_capacity(len);
    let stride = match elem {
        ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => 2,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 4,
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize | ScalarType::F64 => 8,
        ScalarType::I128 | ScalarType::U128 => 16,
    };
    for i in 0..len {
        let off = i * stride;
        let val = match elem {
            ScalarType::I8 => JsonValue::from(i64::from(bytes[off] as i8)),
            ScalarType::I16 => {
                JsonValue::from(i64::from(i16::from_le_bytes([bytes[off], bytes[off + 1]])))
            }
            ScalarType::I32 => JsonValue::from(i64::from(i32::from_le_bytes(
                bytes[off..off + 4].try_into().unwrap(),
            ))),
            ScalarType::I64 => {
                JsonValue::from(i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()))
            }
            ScalarType::I128 => {
                let n = i128::from_le_bytes(bytes[off..off + 16].try_into().unwrap());
                i64::try_from(n)
                    .map(JsonValue::Int)
                    .unwrap_or_else(|_| JsonValue::Str(n.to_string()))
            }
            ScalarType::U8 => JsonValue::from(i64::from(bytes[off])),
            ScalarType::U16 => {
                JsonValue::from(i64::from(u16::from_le_bytes([bytes[off], bytes[off + 1]])))
            }
            ScalarType::U32 => JsonValue::from(i64::from(u32::from_le_bytes(
                bytes[off..off + 4].try_into().unwrap(),
            ))),
            ScalarType::U64 | ScalarType::Usize => {
                JsonValue::from(u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()))
            }
            ScalarType::U128 => {
                let n = u128::from_le_bytes(bytes[off..off + 16].try_into().unwrap());
                u64::try_from(n)
                    .map(JsonValue::from)
                    .unwrap_or_else(|_| JsonValue::Str(n.to_string()))
            }
            ScalarType::F16 => {
                let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                JsonValue::from(f64::from(f16_bits_to_f32(bits)))
            }
            ScalarType::BF16 => {
                let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                JsonValue::from(f64::from(bf16_bits_to_f32(bits)))
            }
            ScalarType::F32 => JsonValue::from(f64::from(f32::from_le_bytes(
                bytes[off..off + 4].try_into().unwrap(),
            ))),
            ScalarType::F64 => {
                JsonValue::from(f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()))
            }
            ScalarType::Bool => JsonValue::Bool(bytes[off] != 0),
        };
        out.push(val);
    }
    JsonValue::Array(out)
}

fn jit_value_to_json(val: &JitValue) -> JsonValue {
    match val {
        JitValue::Void => JsonValue::Null,
        JitValue::I8(v) => JsonValue::Int(i64::from(*v)),
        JitValue::I16(v) => JsonValue::Int(i64::from(*v)),
        JitValue::I32(v) => JsonValue::Int(i64::from(*v)),
        JitValue::I64(v) => JsonValue::Int(*v),
        JitValue::I128(v) => i64::try_from(*v)
            .map(JsonValue::Int)
            .unwrap_or_else(|_| JsonValue::Str(v.to_string())),
        JitValue::U8(v) => JsonValue::Int(i64::from(*v)),
        JitValue::U16(v) => JsonValue::Int(i64::from(*v)),
        JitValue::U32(v) => JsonValue::Int(i64::from(*v)),
        JitValue::U64(v) => JsonValue::from(*v),
        JitValue::U128(v) => u64::try_from(*v)
            .map(JsonValue::from)
            .unwrap_or_else(|_| JsonValue::Str(v.to_string())),
        JitValue::Usize(v) => JsonValue::from(*v),
        JitValue::F16(bits) => JsonValue::from(f64::from(f16_bits_to_f32(*bits))),
        JitValue::BF16(bits) => JsonValue::from(f64::from(bf16_bits_to_f32(*bits))),
        JitValue::F32(v) => JsonValue::from(f64::from(*v)),
        JitValue::F64(v) => JsonValue::from(*v),
        JitValue::Bool(b) => JsonValue::Bool(*b),
        JitValue::ResOk(inner) => JsonValue::object([("ok", jit_value_to_json(inner))]),
        JitValue::ResErr(inner) => JsonValue::object([("err", jit_value_to_json(inner))]),
        JitValue::Own { ptr, len } => JsonValue::object([
            ("own_ptr", JsonValue::from(format!("{ptr:p}"))),
            ("len", JsonValue::from(*len)),
        ]),
    }
}

fn tool_jit_run(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let fn_override = opt_str(args, "fn")?.or(opt_str(args, "function")?);
    let json_args: &[JsonValue] = match args.get("args") {
        None | Some(JsonValue::Null) => &[],
        Some(JsonValue::Array(arr)) => arr.as_slice(),
        Some(_) => {
            return Err(ToolError::InvalidParams(
                "parameter `args` must be a JSON array".to_string(),
            ));
        }
    };

    let (jit, maybe_nir) = match load_source_or_path(args)? {
        LoadedInput::Text { src, .. } => {
            let jit =
                JitModule::compile_source(&src).map_err(|e| ToolError::Execution(e.to_string()))?;
            // Only lower NIR lazily if a function parameter needs SoA schema metadata.
            let needs_schema = jit.function_names().iter().any(|name| {
                jit.function_meta(name).is_some_and(|m| {
                    m.params
                        .iter()
                        .any(|p| matches!(p, NirType::SoaRo(_) | NirType::SoaMut(_)))
                })
            });
            let nir = if needs_schema {
                crate::lower_source_to_nir(&src).ok()
            } else {
                None
            };
            (jit, nir)
        }
        LoadedInput::Binary { raw, .. } => {
            let nir = load_nir_bytes(&raw).map_err(ToolError::Execution)?;
            let jit = JitModule::compile(&nir).map_err(|e| ToolError::Execution(e.to_string()))?;
            (jit, Some(nir))
        }
    };

    let target_fn = fn_override
        .or_else(|| jit.entry_name())
        .ok_or_else(|| ToolError::Execution("module contains no functions".to_string()))?
        .to_string();
    let meta = jit
        .function_meta(&target_fn)
        .ok_or_else(|| ToolError::Execution(format!("function `{target_fn}` not found")))?
        .clone();

    if json_args.len() != meta.params.len() {
        return Err(ToolError::Execution(format!(
            "function `{target_fn}` expects {} argument(s), got {}",
            meta.params.len(),
            json_args.len()
        )));
    }

    enum OwnedJitArg {
        Direct(JitArg),
        RoBuf(Vec<u8>, usize),
        MutBuf(ScalarType, Vec<u8>, usize),
        ArenaBuf(Vec<u8>),
        SoaBuf {
            mutable: bool,
            field_names: Vec<String>,
            field_types: Vec<ScalarType>,
            cols: Vec<Vec<u8>>,
            len: usize,
        },
    }

    let mut owned: Vec<OwnedJitArg> = Vec::with_capacity(meta.params.len());
    for (idx, (param_ty, val)) in meta.params.iter().zip(json_args.iter()).enumerate() {
        match param_ty {
            NirType::Scalar(s) => {
                let arg = parse_scalar_json_arg(*s, val).map_err(|e| {
                    ToolError::Execution(format!("arg #{idx} (`{}`): {e}", s.name()))
                })?;
                owned.push(OwnedJitArg::Direct(arg));
            }
            NirType::RoSlice(s) => {
                let (buf, len) = parse_slice_json_bytes(*s, val).map_err(|e| {
                    ToolError::Execution(format!("arg #{idx} (`ro<{}>`): {e}", s.name()))
                })?;
                owned.push(OwnedJitArg::RoBuf(buf, len));
            }
            NirType::MutSlice(s) => {
                let (buf, len) = parse_slice_json_bytes(*s, val).map_err(|e| {
                    ToolError::Execution(format!("arg #{idx} (`mut<{}>`): {e}", s.name()))
                })?;
                owned.push(OwnedJitArg::MutBuf(*s, buf, len));
            }
            NirType::Arena => {
                let cap = val.as_usize().ok_or_else(|| {
                    ToolError::Execution(format!(
                        "arg #{idx} (`arena`): expected non-negative byte capacity integer"
                    ))
                })?;
                owned.push(OwnedJitArg::ArenaBuf(vec![0u8; cap]));
            }
            NirType::Res(ok_ty, err_ty) => {
                let obj = val.as_object().ok_or_else(|| {
                    ToolError::Execution(format!(
                        "arg #{idx} (`res`): expected JSON object `{{\"ok\": ...}}` or `{{\"err\": ...}}`"
                    ))
                })?;
                if let Some(ok_v) = obj.get("ok") {
                    let parsed = parse_scalar_json_arg(*ok_ty, ok_v)
                        .map_err(|e| ToolError::Execution(format!("arg #{idx} (`res.ok`): {e}")))?;
                    owned.push(OwnedJitArg::Direct(JitArg::res_ok(jit_arg_to_value(
                        parsed,
                    ))));
                } else if let Some(err_v) = obj.get("err") {
                    let parsed = parse_scalar_json_arg(*err_ty, err_v).map_err(|e| {
                        ToolError::Execution(format!("arg #{idx} (`res.err`): {e}"))
                    })?;
                    owned.push(OwnedJitArg::Direct(JitArg::res_err(jit_arg_to_value(
                        parsed,
                    ))));
                } else {
                    return Err(ToolError::Execution(format!(
                        "arg #{idx} (`res`): object must contain `ok` or `err` key"
                    )));
                }
            }
            NirType::SoaRo(schema_name) | NirType::SoaMut(schema_name) => {
                let mutable = matches!(param_ty, NirType::SoaMut(_));
                let schema = maybe_nir
                    .as_ref()
                    .and_then(|n| n.schemas.iter().find(|s| &s.name == schema_name))
                    .ok_or_else(|| {
                        ToolError::Execution(format!(
                            "arg #{idx}: schema `{schema_name}` metadata unavailable"
                        ))
                    })?;
                let mut cols = Vec::with_capacity(schema.fields.len());
                let mut field_names = Vec::with_capacity(schema.fields.len());
                let mut field_types = Vec::with_capacity(schema.fields.len());
                let mut shared_len: Option<usize> = None;

                for (col_idx, field) in schema.fields.iter().enumerate() {
                    let col_val = if let Some(obj) = val.as_object() {
                        obj.get(&field.name).ok_or_else(|| {
                            ToolError::Execution(format!(
                                "arg #{idx} (`{schema_name}`): missing column `{}`",
                                field.name
                            ))
                        })?
                    } else if let Some(arr) = val.as_array() {
                        arr.get(col_idx).ok_or_else(|| {
                            ToolError::Execution(format!(
                                "arg #{idx} (`{schema_name}`): expected {} columns, got {}",
                                schema.fields.len(),
                                arr.len()
                            ))
                        })?
                    } else {
                        return Err(ToolError::Execution(format!(
                            "arg #{idx} (`{schema_name}`): expected column array or field map"
                        )));
                    };
                    let (buf, len) = parse_slice_json_bytes(field.ty, col_val).map_err(|e| {
                        ToolError::Execution(format!(
                            "arg #{idx} (`{schema_name}.{}`): {e}",
                            field.name
                        ))
                    })?;
                    if let Some(prev) = shared_len {
                        if prev != len {
                            return Err(ToolError::Execution(format!(
                                "arg #{idx} (`{schema_name}`): mismatched column lengths ({prev} vs {len})"
                            )));
                        }
                    } else {
                        shared_len = Some(len);
                    }
                    cols.push(buf);
                    field_names.push(field.name.clone());
                    field_types.push(field.ty);
                }

                owned.push(OwnedJitArg::SoaBuf {
                    mutable,
                    field_names,
                    field_types,
                    cols,
                    len: shared_len.unwrap_or(0),
                });
            }
            other => {
                return Err(ToolError::Execution(format!(
                    "arg #{idx}: unsupported JSON marshaling for parameter type `{}`",
                    other.display_name()
                )));
            }
        }
    }

    let jit_args: Vec<JitArg> = owned
        .iter_mut()
        .map(|oa| match oa {
            OwnedJitArg::Direct(a) => a.clone(),
            OwnedJitArg::RoBuf(buf, len) => JitArg::RoSlice {
                ptr: buf.as_ptr(),
                len: *len,
            },
            OwnedJitArg::MutBuf(_, buf, len) => JitArg::MutSlice {
                ptr: buf.as_mut_ptr(),
                len: *len,
            },
            OwnedJitArg::ArenaBuf(buf) => JitArg::Arena {
                ptr: buf.as_mut_ptr(),
                len: buf.len(),
            },
            OwnedJitArg::SoaBuf { cols, len, .. } => JitArg::Soa {
                cols: cols.iter().map(|c| c.as_ptr()).collect(),
                len: *len,
            },
        })
        .collect();

    let result = jit
        .call_dynamic(&target_fn, &jit_args)
        .map_err(|e| ToolError::Execution(e.to_string()))?;

    let mut mutated_args = BTreeMap::new();
    for (idx, oa) in owned.iter().enumerate() {
        match oa {
            OwnedJitArg::MutBuf(elem, buf, len) => {
                mutated_args.insert(
                    idx.to_string(),
                    decode_slice_bytes_to_json(*elem, buf, *len),
                );
            }
            OwnedJitArg::SoaBuf {
                mutable: true,
                field_names,
                field_types,
                cols,
                len,
            } => {
                let mut col_map = BTreeMap::new();
                for ((name, ty), buf) in field_names.iter().zip(field_types.iter()).zip(cols.iter())
                {
                    col_map.insert(name.clone(), decode_slice_bytes_to_json(*ty, buf, *len));
                }
                mutated_args.insert(idx.to_string(), JsonValue::Object(col_map));
            }
            _ => {}
        }
    }

    let fn_list: Vec<JsonValue> = jit
        .function_names()
        .into_iter()
        .map(JsonValue::from)
        .collect();
    let mut out = BTreeMap::new();
    out.insert("ok".to_string(), JsonValue::Bool(true));
    out.insert("function".to_string(), JsonValue::from(target_fn));
    out.insert(
        "return_type".to_string(),
        JsonValue::from(meta.ret_type.display_name()),
    );
    out.insert("result".to_string(), jit_value_to_json(&result));
    out.insert(
        "result_display".to_string(),
        JsonValue::from(result.to_string()),
    );
    out.insert(
        "compile_time_us".to_string(),
        JsonValue::from(jit.compile_time_us),
    );
    out.insert("code_bytes".to_string(), JsonValue::from(jit.code_bytes));
    out.insert(
        "rodata_bytes".to_string(),
        JsonValue::from(jit.rodata_bytes),
    );
    out.insert("functions".to_string(), JsonValue::Array(fn_list));
    if !mutated_args.is_empty() {
        out.insert("mutated_args".to_string(), JsonValue::Object(mutated_args));
    }

    Ok(ToolOutput::ok_json(JsonValue::Object(out)))
}

// ---------------------------------------------------------------------------
// Tool 4: `noesis_build`
// ---------------------------------------------------------------------------

fn infer_crate_type_from_path(out_path: Option<&str>, has_main: bool) -> CrateType {
    if let Some(p) = out_path {
        match Path::new(p).extension().and_then(|e| e.to_str()) {
            Some("so") | Some("dylib") | Some("dll") => return CrateType::Cdylib,
            Some("a") => return CrateType::Staticlib,
            Some("o") | Some("obj") => return CrateType::Obj,
            Some("s") | Some("asm") => return CrateType::Asm,
            Some("ll") => return CrateType::LlvmIr,
            _ if has_main => return CrateType::Bin,
            _ => {}
        }
    }
    if out_path.is_none() {
        CrateType::LlvmIr
    } else if has_main {
        CrateType::Bin
    } else {
        CrateType::Cdylib
    }
}

fn preview_lines(text: &str, max_lines: usize) -> String {
    if max_lines == 0 {
        return String::new();
    }
    let mut lines: Vec<&str> = text.lines().take(max_lines).collect();
    let total = text.lines().count();
    if total > max_lines {
        lines.push("; ... (truncated)");
    }
    lines.join("\n")
}

fn tool_build(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let target = match opt_str(args, "target")? {
        Some(t) => TargetSpec::for_triple(TargetTriple::parse(t).ok_or_else(|| {
            ToolError::InvalidParams(format!(
                "invalid `target` `{t}` (expected `x86_64`, `aarch64`, `wasm32`, or `no_std`)"
            ))
        })?),
        None => TargetSpec::host(),
    };

    let crate_type_override = match opt_str(args, "crate_type")? {
        Some(ct) => Some(CrateType::parse(ct).ok_or_else(|| {
            ToolError::InvalidParams(format!(
                "invalid `crate_type` `{ct}` (expected `bin`, `cdylib`, `staticlib`, `obj`, `asm`, or `llvm-ir`)"
            ))
        })?),
        None => None,
    };

    let output_path = opt_str(args, "output_path")?;
    let prefix = opt_str(args, "prefix")?.unwrap_or("noesis");
    let run_nir_opt = opt_bool(args, "run_nir_opt")?.unwrap_or(true);
    let emit_bindings = opt_bool(args, "emit_bindings")?.unwrap_or(false);
    let ir_preview_lines = opt_usize(args, "ir_preview_lines")?.unwrap_or(60);

    let (nir, eliminated_bcs, maybe_sys_mod) = match load_source_or_path(args)? {
        LoadedInput::Binary { raw, .. } => {
            let nir = load_nir_bytes(&raw).map_err(ToolError::Execution)?;
            (nir, 0usize, None)
        }
        LoadedInput::Text { src, .. } => {
            if crate::sys::frontend::n3::is_n3_source(&src) || is_sys_dialect(&src) {
                let n2 = if crate::sys::frontend::n3::is_n3_source(&src) {
                    crate::sys::frontend::n3::lower_n3_to_n2(&src)
                        .map_err(|e| ToolError::Execution(e.to_string()))?
                } else {
                    src
                };
                let sys_mod =
                    parse_sys_noe(&n2).map_err(|e| ToolError::Execution(e.to_string()))?;
                let cert =
                    verify_sys_module(&sys_mod).map_err(|e| ToolError::Execution(e.to_string()))?;
                let bcs = cert.total_eliminated_bounds_checks();
                let nir = lower_n2_module(&sys_mod).map_err(ToolError::Execution)?;
                (nir, bcs, Some(sys_mod))
            } else {
                let m = parse_noe(&src).map_err(|e| ToolError::Execution(e.to_string()))?;
                let nir = lower_n1_module(&m).map_err(ToolError::Execution)?;
                (nir, 0usize, None)
            }
        }
    };

    let has_main = nir.functions.iter().any(|f| f.name == "main");
    let crate_type =
        crate_type_override.unwrap_or_else(|| infer_crate_type_from_path(output_path, has_main));
    let options = LlvmBuildOptions {
        target: target.clone(),
        crate_type,
        symbol_prefix: prefix.to_string(),
        run_nir_opt,
        emit_main_entrypoint: crate_type == CrateType::Bin,
        ..LlvmBuildOptions::default()
    };

    let mut out = BTreeMap::new();
    out.insert("ok".to_string(), JsonValue::Bool(true));
    out.insert("backend".to_string(), JsonValue::from("llvm"));
    out.insert(
        "eliminated_bounds_checks".to_string(),
        JsonValue::from(eliminated_bcs),
    );
    out.insert(
        "blake3".to_string(),
        JsonValue::from(nir.structural_hash_hex()),
    );

    if let Some(dest) = output_path {
        let built = compile_nir_llvm(&nir, &options, Path::new(dest))
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        out.insert(
            "target".to_string(),
            JsonValue::from(built.target.triple.triple_str()),
        );
        out.insert(
            "crate_type".to_string(),
            JsonValue::from(built.crate_type.name()),
        );
        out.insert("compiler".to_string(), JsonValue::from(built.compiler));
        out.insert("output_path".to_string(), JsonValue::from(dest));
        out.insert(
            "output_bytes".to_string(),
            JsonValue::from(built.output_bytes),
        );
        out.insert(
            "llvm_ir_bytes".to_string(),
            JsonValue::from(built.llvm_ir.len()),
        );
        out.insert(
            "llvm_ir_preview".to_string(),
            JsonValue::from(preview_lines(&built.llvm_ir, ir_preview_lines)),
        );
        out.insert(
            "narrow_simd_loops_emitted".to_string(),
            JsonValue::from(built.narrow_simd_loops_emitted),
        );
    } else {
        let emitted = emit_llvm_ir_detailed(&nir, &options)
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        out.insert(
            "target".to_string(),
            JsonValue::from(target.triple.triple_str()),
        );
        out.insert("crate_type".to_string(), JsonValue::from(crate_type.name()));
        out.insert("compiler".to_string(), JsonValue::from("builtin"));
        out.insert("output_path".to_string(), JsonValue::Null);
        out.insert(
            "output_bytes".to_string(),
            JsonValue::from(emitted.llvm_ir.len()),
        );
        out.insert(
            "llvm_ir_bytes".to_string(),
            JsonValue::from(emitted.llvm_ir.len()),
        );
        out.insert(
            "llvm_ir_preview".to_string(),
            JsonValue::from(preview_lines(&emitted.llvm_ir, ir_preview_lines)),
        );
        out.insert(
            "functions_emitted".to_string(),
            JsonValue::from(emitted.functions_emitted),
        );
        out.insert("uses_libm".to_string(), JsonValue::Bool(emitted.uses_libm));
        out.insert(
            "uses_libc_alloc".to_string(),
            JsonValue::Bool(emitted.uses_libc_alloc),
        );
        out.insert(
            "narrow_simd_loops_emitted".to_string(),
            JsonValue::from(emitted.narrow_simd_loops_emitted),
        );
    }

    if emit_bindings {
        if let Some(sys_mod) = maybe_sys_mod.as_ref() {
            let artifacts = emit_native_sources(sys_mod, prefix).map_err(ToolError::Execution)?;
            out.insert("c_header".to_string(), JsonValue::from(artifacts.c_header));
            out.insert("rust_ffi".to_string(), JsonValue::from(artifacts.rust_ffi));
        }
    }

    Ok(ToolOutput::ok_json(JsonValue::Object(out)))
}

// ---------------------------------------------------------------------------
// Tool 5: `noesis_tune` & Shared Dataset/Config Helpers
// ---------------------------------------------------------------------------

/// Parses a CLI/MCP strategy string into [`TuneStrategy`].
pub fn parse_tune_strategy(s: &str) -> Result<TuneStrategy, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "autodiff" | "ad" | "adam" => Ok(TuneStrategy::AutoDiff),
        "cmaes" | "cma-es" | "cma_es" => Ok(TuneStrategy::CmaEs),
        "hybrid" => Ok(TuneStrategy::Hybrid),
        other => Err(format!(
            "invalid tune strategy `{other}` (expected `autodiff`, `cmaes`, or `hybrid`)"
        )),
    }
}

fn parse_f64_row(val: &JsonValue, label: &str) -> Result<Vec<f64>, String> {
    if let Some(f) = val.as_f64() {
        return Ok(vec![f]);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{label} must be a number or array of numbers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let f = item
            .as_f64()
            .ok_or_else(|| format!("{label}[{idx}] must be a finite number"))?;
        out.push(f);
    }
    Ok(out)
}

/// Parses a supervised `(inputs, targets)` JSON dataset for both `noesis tune` CLI and `noesis_tune` MCP.
///
/// Supported JSON shapes:
/// 1. `{"inputs": [[x0, ...], ...], "targets": [[y0, ...], ...]}` (scalars auto-wrapped as 1-element vecs)
/// 2. `[{"input": [...], "target": [...]}, ...]` (also accepts `"inputs"` / `"targets"` keys)
/// 3. `[[[x0, ...], [y0, ...]], ...]`
pub fn parse_dataset_json(val: &JsonValue) -> Result<Dataset, String> {
    if let Some(obj) = val.as_object() {
        let inputs_arr = obj
            .get("inputs")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "dataset object must contain an `inputs` array".to_string())?;
        let targets_arr = obj
            .get("targets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "dataset object must contain a `targets` array".to_string())?;
        if inputs_arr.len() != targets_arr.len() {
            return Err(format!(
                "dataset `inputs` length ({}) does not match `targets` length ({})",
                inputs_arr.len(),
                targets_arr.len()
            ));
        }
        if inputs_arr.is_empty() {
            return Err("dataset must contain at least one sample".to_string());
        }
        let mut samples = Vec::with_capacity(inputs_arr.len());
        for (i, (inp, tgt)) in inputs_arr.iter().zip(targets_arr.iter()).enumerate() {
            let x = parse_f64_row(inp, &format!("inputs[{i}]"))?;
            let y = parse_f64_row(tgt, &format!("targets[{i}]"))?;
            samples.push((x, y));
        }
        return Ok(Dataset::new(samples));
    }

    if let Some(arr) = val.as_array() {
        if arr.is_empty() {
            return Err("dataset array must contain at least one sample".to_string());
        }
        let mut samples = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            if let Some(obj) = item.as_object() {
                let inp = obj
                    .get("input")
                    .or_else(|| obj.get("inputs"))
                    .ok_or_else(|| format!("dataset sample[{i}] missing `input` field"))?;
                let tgt = obj
                    .get("target")
                    .or_else(|| obj.get("targets"))
                    .ok_or_else(|| format!("dataset sample[{i}] missing `target` field"))?;
                let x = parse_f64_row(inp, &format!("dataset[{i}].input"))?;
                let y = parse_f64_row(tgt, &format!("dataset[{i}].target"))?;
                samples.push((x, y));
            } else if let Some(pair) = item.as_array() {
                if pair.len() != 2 {
                    return Err(format!(
                        "dataset tuple sample[{i}] must have exactly 2 elements `[input, target]`"
                    ));
                }
                let x = parse_f64_row(&pair[0], &format!("dataset[{i}][0]"))?;
                let y = parse_f64_row(&pair[1], &format!("dataset[{i}][1]"))?;
                samples.push((x, y));
            } else {
                return Err(format!(
                    "dataset sample[{i}] must be an object or `[input, target]` pair"
                ));
            }
        }
        return Ok(Dataset::new(samples));
    }

    Err(
        "dataset must be a JSON object `{\"inputs\": [...], \"targets\": [...]}` or an array of samples"
            .to_string(),
    )
}

/// Applies optional CLI/MCP iteration and seed overrides to a [`TuneConfig`].
pub fn apply_tune_overrides(
    config: &mut TuneConfig,
    strategy: TuneStrategy,
    iters: Option<usize>,
    seed: Option<u64>,
) {
    config.strategy = strategy;
    if let Some(n) = iters {
        let steps = n.max(1);
        config.autodiff.max_steps = steps;
        config.cmaes.max_generations = steps;
        config.cmaes.max_evals = (steps.saturating_mul(16)).max(64);
        config.polish_max_evals = (steps.saturating_mul(2)).min(250);
    }
    if let Some(s) = seed {
        config.autodiff.seed = s;
        config.cmaes.seed = s;
    }
}

/// Encodes raw bytes as lowercase hexadecimal.
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Encodes raw bytes as standard RFC 4648 Base64 (zero external dependencies).
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn load_nir_from_input(input: LoadedInput) -> Result<NirModule, ToolError> {
    match input {
        LoadedInput::Binary { raw, .. } => load_nir_bytes(&raw).map_err(ToolError::Execution),
        LoadedInput::Text { src, .. } => {
            if crate::sys::frontend::n3::is_n3_source(&src) || is_sys_dialect(&src) {
                let n2 = if crate::sys::frontend::n3::is_n3_source(&src) {
                    crate::sys::frontend::n3::lower_n3_to_n2(&src)
                        .map_err(|e| ToolError::Execution(e.to_string()))?
                } else {
                    src
                };
                let sys_mod =
                    parse_sys_noe(&n2).map_err(|e| ToolError::Execution(e.to_string()))?;
                verify_sys_module(&sys_mod).map_err(|e| ToolError::Execution(e.to_string()))?;
                lower_n2_module(&sys_mod).map_err(ToolError::Execution)
            } else {
                let n1_mod = parse_noe(&src).map_err(|e| ToolError::Execution(e.to_string()))?;
                lower_n1_module(&n1_mod).map_err(ToolError::Execution)
            }
        }
    }
}

fn tool_tune(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let dataset_val = args.get("dataset").ok_or_else(|| {
        ToolError::InvalidParams("missing required parameter `dataset`".to_string())
    })?;
    let dataset = parse_dataset_json(dataset_val).map_err(ToolError::InvalidParams)?;

    let strategy = match opt_str(args, "strategy")? {
        Some(s) => parse_tune_strategy(s).map_err(ToolError::InvalidParams)?,
        None => TuneStrategy::Hybrid,
    };
    let iters = opt_usize(args, "iters")?.or(opt_usize(args, "max_steps")?);
    let seed = opt_u64(args, "seed")?;
    let lr = opt_f64(args, "learning_rate")?;
    let target_loss = opt_f64(args, "target_loss")?;
    let tune_cells = opt_bool(args, "tune_cells")?;
    let tune_constants = opt_bool(args, "tune_constants")?;
    let function = opt_str(args, "function")?.map(str::to_string);
    let output_path = opt_str(args, "output_path")?;

    let nir = load_nir_from_input(load_source_or_path(args)?)?;

    let mut config = TuneConfig::default();
    apply_tune_overrides(&mut config, strategy, iters, seed);
    if let Some(rate) = lr {
        config.autodiff.learning_rate = rate;
    }
    if let Some(tl) = target_loss {
        config.target_loss = tl;
        config.autodiff.target_loss = tl;
        config.cmaes.target_fitness = tl;
    }
    if let Some(tc) = tune_cells {
        config.param_config.tune_cells = tc;
    }
    if let Some(tk) = tune_constants {
        config.param_config.tune_constants = tk;
    }
    config.param_config.function_name = function;

    let res =
        tune_module(&nir, &dataset, &config).map_err(|e| ToolError::Execution(e.to_string()))?;

    let noeb_bytes = emit_tuned_noeb_v2(&res.tuned_module);
    let tuned_noe = emit_tuned_n1_noe(&res.tuned_module).ok();

    if let Some(dest) = output_path {
        if dest.ends_with(".noe") {
            let text = tuned_noe.as_ref().ok_or_else(|| {
                ToolError::Execution(
                    "cannot write `.noe` text for a `!N2` module (use `.noeb` extension)"
                        .to_string(),
                )
            })?;
            fs::write(dest, format!("{text}\n"))
                .map_err(|e| ToolError::Execution(format!("failed to write `{dest}`: {e}")))?;
        } else {
            fs::write(dest, &noeb_bytes)
                .map_err(|e| ToolError::Execution(format!("failed to write `{dest}`: {e}")))?;
        }
    }

    let mut out = BTreeMap::new();
    out.insert("ok".to_string(), JsonValue::Bool(true));
    out.insert("method".to_string(), JsonValue::from(res.method.name()));
    out.insert(
        "initial_loss".to_string(),
        JsonValue::from(res.initial_loss),
    );
    out.insert("final_loss".to_string(), JsonValue::from(res.final_loss));
    out.insert("evals".to_string(), JsonValue::from(res.evals));
    out.insert("elapsed_ms".to_string(), JsonValue::from(res.elapsed_ms));
    out.insert(
        "param_count".to_string(),
        JsonValue::from(res.tuned_params.len()),
    );
    out.insert(
        "tuned_params".to_string(),
        JsonValue::Array(res.tuned_params.into_iter().map(JsonValue::from).collect()),
    );
    out.insert(
        "blake3".to_string(),
        JsonValue::from(res.tuned_module.structural_hash_hex()),
    );
    if let Some(noe_text) = tuned_noe {
        out.insert("tuned_noe".to_string(), JsonValue::from(noe_text));
    }
    out.insert("noeb_bytes".to_string(), JsonValue::from(noeb_bytes.len()));
    out.insert(
        "noeb_hex".to_string(),
        JsonValue::from(encode_hex(&noeb_bytes)),
    );
    out.insert(
        "noeb_base64".to_string(),
        JsonValue::from(encode_base64(&noeb_bytes)),
    );
    if let Some(dest) = output_path {
        out.insert("output_path".to_string(), JsonValue::from(dest));
    }

    Ok(ToolOutput::ok_json(JsonValue::Object(out)))
}

// ---------------------------------------------------------------------------
// Tool 6: `noesis_lens`
// ---------------------------------------------------------------------------

fn tool_lens(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let (dialect, report) = match load_source_or_path(args)? {
        LoadedInput::Binary { raw, .. } => {
            if raw.starts_with(NOEB_V2_MAGIC) {
                let nir = decode_noeb_v2(&raw).map_err(|e| ToolError::Execution(e.to_string()))?;
                (nir.dialect.name(), render_nir_lens_report(&nir))
            } else {
                let m = decode_binary(&raw).map_err(|e| ToolError::Execution(e.to_string()))?;
                ("!N1", render_lens_report(&m))
            }
        }
        LoadedInput::Text { src, .. } => {
            if crate::sys::frontend::n3::is_n3_source(&src) {
                let n2 = crate::sys::frontend::n3::lower_n3_to_n2(&src)
                    .map_err(|e| ToolError::Execution(e.to_string()))?;
                let sys_mod =
                    parse_sys_noe(&n2).map_err(|e| ToolError::Execution(e.to_string()))?;
                let rendered = render_sys_lens_report(&sys_mod).map_err(ToolError::Execution)?;
                ("!N3", rendered)
            } else if is_sys_dialect(&src) {
                let sys_mod =
                    parse_sys_noe(&src).map_err(|e| ToolError::Execution(e.to_string()))?;
                let rendered = render_sys_lens_report(&sys_mod).map_err(ToolError::Execution)?;
                ("!N2", rendered)
            } else {
                let m = parse_noe(&src).map_err(|e| ToolError::Execution(e.to_string()))?;
                ("!N1", render_lens_report(&m))
            }
        }
    };

    Ok(ToolOutput::ok_json(JsonValue::object([
        ("ok", JsonValue::Bool(true)),
        ("dialect", JsonValue::from(dialect)),
        ("report", JsonValue::from(report)),
    ])))
}

// ---------------------------------------------------------------------------
// Tool 7: `noesis_skills`
// ---------------------------------------------------------------------------

fn tool_skills(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let format = match opt_str(args, "format")? {
        Some(f) => SkillFormat::parse(f).map_err(ToolError::InvalidParams)?,
        None => SkillFormat::Md,
    };
    let agent = match opt_str(args, "agent")? {
        Some(a) => Some(SkillAgent::parse(a).map_err(ToolError::InvalidParams)?),
        None => None,
    };
    Ok(ToolOutput::ok_text(render_skills(format, agent)))
}

// ---------------------------------------------------------------------------
// Tool 8: `noesis_web_build`
// ---------------------------------------------------------------------------

fn tool_web_build(args: &BTreeMap<String, JsonValue>) -> Result<ToolOutput, ToolError> {
    let project_dir = opt_str(args, "project_dir")?
        .ok_or_else(|| ToolError::InvalidParams("missing required `project_dir`".to_string()))?;
    let project_path = Path::new(project_dir).to_path_buf();
    let out_dir = match opt_str(args, "out_dir")? {
        Some(o) => Path::new(o).to_path_buf(),
        None => project_path.join("dist"),
    };
    let minify = opt_bool(args, "minify")?.unwrap_or(true);
    let gzip = opt_bool(args, "gzip")?.unwrap_or(true);
    let emit_native_so = opt_bool(args, "emit_native_so")?.unwrap_or(false);

    let rep = crate::web::build_web_project(&crate::web::WebBuildOptions {
        project_dir: project_path,
        out_dir,
        minify,
        gzip,
        emit_native_so,
    })
    .map_err(ToolError::Execution)?;

    let css_val = match rep.frontend.css_bundle_path {
        Some(c) => JsonValue::from(c),
        None => JsonValue::Null,
    };

    Ok(ToolOutput::ok_json(JsonValue::object([
        ("ok", JsonValue::Bool(true)),
        ("total_us", JsonValue::Int(rep.total_us as i64)),
        ("frontend_us", JsonValue::Int(rep.frontend.total_us as i64)),
        (
            "routes_compile_us",
            JsonValue::Int(rep.routes_compile_us as i64),
        ),
        (
            "js_modules_bundled",
            JsonValue::Int(rep.frontend.js_modules_bundled as i64),
        ),
        (
            "css_files_bundled",
            JsonValue::Int(rep.frontend.css_files_bundled as i64),
        ),
        (
            "js_bundle_path",
            JsonValue::from(rep.frontend.js_bundle_path),
        ),
        ("css_bundle_path", css_val),
        (
            "js_raw_bytes",
            JsonValue::Int(rep.frontend.js_raw_bytes as i64),
        ),
        (
            "js_gzip_bytes",
            JsonValue::Int(rep.frontend.js_gzip_bytes as i64),
        ),
        (
            "routes_compiled",
            JsonValue::Int(rep.routes_compiled as i64),
        ),
        (
            "native_so_count",
            JsonValue::Int(rep.native_so_files.len() as i64),
        ),
    ])))
}
