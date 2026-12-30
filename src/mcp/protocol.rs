//! MCP `2024-11-05` JSON-RPC 2.0 Stdio Transport & Request Dispatcher.
//!
//! Supports BOTH standard stdio wire framings transparently on the same stream:
//! 1. **Newline-delimited JSON-RPC** (`{...}\n`) — canonical MCP `2024-11-05` stdio transport.
//! 2. **`Content-Length: N\r\n\r\n` framed JSON-RPC** — LSP/MCP header-framed stdio transport.
//!
//! Replies match the framing of each incoming message and flush stdout immediately.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

use crate::mcp::json::{parse_json, JsonValue};
use crate::mcp::skills::{compact_prompt_card, NOESIS_VERSION, SKILL_MD};
use crate::mcp::tools::{dispatch_tool, tool_definitions, ToolError};
use crate::sys::emit_n2_gbnf;

/// Supported Model Context Protocol revision.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Canonical MCP resource URI for the embedded universal Coding Agent skill.
pub const SKILL_RESOURCE_URI: &str = "noesis://skills/SKILL.md";
/// Canonical MCP resource URI for the compact `<550`-token LLM prompt card.
pub const PROMPT_CARD_RESOURCE_URI: &str = "noesis://skills/prompt-card";
/// Canonical MCP resource URI for the `!N2` GBNF constrained-decoding grammar.
pub const GBNF_RESOURCE_URI: &str = "noesis://mask/n2.gbnf";

/// JSON-RPC 2.0 Parse Error (`-32700`).
pub const ERR_PARSE_ERROR: i64 = -32700;
/// JSON-RPC 2.0 Invalid Request (`-32600`).
pub const ERR_INVALID_REQUEST: i64 = -32600;
/// JSON-RPC 2.0 Method Not Found (`-32601`).
pub const ERR_METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC 2.0 Invalid Params (`-32602`).
pub const ERR_INVALID_PARAMS: i64 = -32602;

const MAX_CONTENT_LENGTH: usize = 64 * 1024 * 1024; // 64 MiB safety cap

/// Wire framing detected on an incoming stdio message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    /// Single-line JSON-RPC terminated by `\n`.
    Newline,
    /// `Content-Length: <bytes>\r\n\r\n<payload>` header framing.
    ContentLength,
}

/// Stateful MCP `2024-11-05` JSON-RPC 2.0 server instance.
#[derive(Debug, Default)]
pub struct McpServer {
    initialized: bool,
}

impl McpServer {
    /// Creates a fresh MCP server instance.
    pub fn new() -> Self {
        Self { initialized: false }
    }

    /// Returns whether the client has completed MCP initialization.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Processes a single raw JSON-RPC payload and returns an optional compact JSON response string.
    ///
    /// Notifications (JSON-RPC objects with no `"id"` field) return `None` per JSON-RPC 2.0.
    pub fn handle_message(&mut self, raw: &str) -> Option<String> {
        let parsed = match parse_json(raw) {
            Ok(v) => v,
            Err(err) => {
                return Some(error_response(
                    JsonValue::Null,
                    ERR_PARSE_ERROR,
                    &format!("Parse error: {err}"),
                ));
            }
        };

        let Some(obj) = parsed.as_object() else {
            return Some(error_response(
                JsonValue::Null,
                ERR_INVALID_REQUEST,
                "Invalid Request: JSON-RPC message must be a JSON object",
            ));
        };

        let id_opt = obj.get("id").cloned();

        if let Some(version) = obj.get("jsonrpc") {
            if version.as_str() != Some("2.0") {
                return Some(error_response(
                    id_opt.unwrap_or(JsonValue::Null),
                    ERR_INVALID_REQUEST,
                    "Invalid Request: `jsonrpc` must be `\"2.0\"`",
                ));
            }
        }

        let Some(method) = obj.get("method").and_then(JsonValue::as_str) else {
            return Some(error_response(
                id_opt.unwrap_or(JsonValue::Null),
                ERR_INVALID_REQUEST,
                "Invalid Request: missing string `method` field",
            ));
        };

        let params = obj.get("params");

        // Handle notifications (no `id` field): never emit a response.
        let Some(id) = id_opt else {
            match method {
                "notifications/initialized" | "initialized" => {
                    self.initialized = true;
                }
                _ => {}
            }
            return None;
        };

        let result = match method {
            "initialize" => self.handle_initialize(params),
            "notifications/initialized" | "initialized" => {
                self.initialized = true;
                Ok(JsonValue::Object(BTreeMap::new()))
            }
            "ping" => Ok(JsonValue::Object(BTreeMap::new())),
            "tools/list" => Ok(JsonValue::object([(
                "tools",
                JsonValue::Array(tool_definitions()),
            )])),
            "tools/call" => self.handle_tools_call(params),
            "resources/list" => Ok(self.handle_resources_list()),
            "resources/read" => self.handle_resources_read(params),
            "prompts/list" => Ok(self.handle_prompts_list()),
            "prompts/get" => self.handle_prompts_get(params),
            other => Err((ERR_METHOD_NOT_FOUND, format!("Method not found: `{other}`"))),
        };

        Some(match result {
            Ok(res_val) => ok_response(id, res_val),
            Err((code, msg)) => error_response(id, code, &msg),
        })
    }

    fn handle_initialize(
        &mut self,
        params: Option<&JsonValue>,
    ) -> Result<JsonValue, (i64, String)> {
        if let Some(p) = params {
            if !p.is_null() && p.as_object().is_none() {
                return Err((
                    ERR_INVALID_PARAMS,
                    "Invalid params: `initialize` params must be an object".to_string(),
                ));
            }
        }
        self.initialized = true;
        Ok(JsonValue::object([
            ("protocolVersion", JsonValue::from(MCP_PROTOCOL_VERSION)),
            (
                "capabilities",
                JsonValue::object([
                    (
                        "tools",
                        JsonValue::object([("listChanged", JsonValue::Bool(false))]),
                    ),
                    (
                        "resources",
                        JsonValue::object([
                            ("subscribe", JsonValue::Bool(false)),
                            ("listChanged", JsonValue::Bool(false)),
                        ]),
                    ),
                    (
                        "prompts",
                        JsonValue::object([("listChanged", JsonValue::Bool(false))]),
                    ),
                ]),
            ),
            (
                "serverInfo",
                JsonValue::object([
                    ("name", JsonValue::from("noesis")),
                    ("version", JsonValue::from(NOESIS_VERSION)),
                ]),
            ),
            (
                "instructions",
                JsonValue::from(
                    "Noesis (!N2 / !N1) zero-unsafe systems compiler, verifier, sub-ms JIT, differentiable tuner, and LLVM 18 backend. Read `noesis://skills/SKILL.md` or call `noesis_skills` first for the complete grammar and 1-turn self-healing loop.",
                ),
            ),
        ]))
    }

    fn handle_tools_call(&self, params: Option<&JsonValue>) -> Result<JsonValue, (i64, String)> {
        let obj = params.and_then(JsonValue::as_object).ok_or_else(|| {
            (
                ERR_INVALID_PARAMS,
                "Invalid params: `tools/call` requires a params object".to_string(),
            )
        })?;
        let name = obj.get("name").and_then(JsonValue::as_str).ok_or_else(|| {
            (
                ERR_INVALID_PARAMS,
                "Invalid params: `tools/call` requires string `name`".to_string(),
            )
        })?;

        let empty = BTreeMap::new();
        let arg_map = match obj.get("arguments") {
            None | Some(JsonValue::Null) => &empty,
            Some(JsonValue::Object(m)) => m,
            Some(_) => {
                return Err((
                    ERR_INVALID_PARAMS,
                    "Invalid params: `tools/call` `arguments` must be an object".to_string(),
                ));
            }
        };

        match dispatch_tool(name, arg_map) {
            Ok(out) => Ok(tool_result_json(out.text, out.is_error)),
            Err(ToolError::InvalidParams(msg)) => {
                Err((ERR_INVALID_PARAMS, format!("Invalid params: {msg}")))
            }
            Err(ToolError::Execution(msg)) => {
                let err_payload = JsonValue::object([
                    ("ok", JsonValue::Bool(false)),
                    ("error", JsonValue::from(msg)),
                ])
                .to_json_string();
                Ok(tool_result_json(err_payload, true))
            }
        }
    }

    fn handle_resources_list(&self) -> JsonValue {
        JsonValue::object([(
            "resources",
            JsonValue::Array(vec![
                JsonValue::object([
                    ("uri", JsonValue::from(SKILL_RESOURCE_URI)),
                    ("name", JsonValue::from("Noesis Universal Coding Agent SKILL.md")),
                    (
                        "description",
                        JsonValue::from(
                            "Complete zero-unsafe !N2 / !N1 grammar, Octagon/Presburger prover patterns, 1-turn self-healing loop, and CLI/MCP workflow.",
                        ),
                    ),
                    ("mimeType", JsonValue::from("text/markdown")),
                ]),
                JsonValue::object([
                    ("uri", JsonValue::from(PROMPT_CARD_RESOURCE_URI)),
                    ("name", JsonValue::from("Noesis !N2 Compact Specification Card")),
                    (
                        "description",
                        JsonValue::from(
                            "Ultra-dense zero-shot !N2 specification card plus single-binary CLI/MCP summary.",
                        ),
                    ),
                    ("mimeType", JsonValue::from("text/plain")),
                ]),
                JsonValue::object([
                    ("uri", JsonValue::from(GBNF_RESOURCE_URI)),
                    ("name", JsonValue::from("Noesis !N2 GBNF Grammar")),
                    (
                        "description",
                        JsonValue::from(
                            "Complete GBNF constrained-decoding grammar compatible with llama.cpp, vLLM, and SGLang.",
                        ),
                    ),
                    ("mimeType", JsonValue::from("text/plain")),
                ]),
            ]),
        )])
    }

    fn handle_resources_read(
        &self,
        params: Option<&JsonValue>,
    ) -> Result<JsonValue, (i64, String)> {
        let obj = params.and_then(JsonValue::as_object).ok_or_else(|| {
            (
                ERR_INVALID_PARAMS,
                "Invalid params: `resources/read` requires a params object".to_string(),
            )
        })?;
        let uri = obj.get("uri").and_then(JsonValue::as_str).ok_or_else(|| {
            (
                ERR_INVALID_PARAMS,
                "Invalid params: `resources/read` requires string `uri`".to_string(),
            )
        })?;

        let (mime, text): (&str, String) = match uri {
            SKILL_RESOURCE_URI => ("text/markdown", SKILL_MD.to_string()),
            PROMPT_CARD_RESOURCE_URI => ("text/plain", compact_prompt_card()),
            GBNF_RESOURCE_URI => ("text/plain", emit_n2_gbnf()),
            other => {
                return Err((
                    ERR_INVALID_PARAMS,
                    format!("Invalid params: unknown resource URI `{other}`"),
                ));
            }
        };

        Ok(JsonValue::object([(
            "contents",
            JsonValue::Array(vec![JsonValue::object([
                ("uri", JsonValue::from(uri)),
                ("mimeType", JsonValue::from(mime)),
                ("text", JsonValue::from(text)),
            ])]),
        )]))
    }

    fn handle_prompts_list(&self) -> JsonValue {
        JsonValue::object([(
            "prompts",
            JsonValue::Array(vec![
                JsonValue::object([
                    ("name", JsonValue::from("synthesize_noesis_kernel")),
                    (
                        "description",
                        JsonValue::from(
                            "Synthesize, formally prove (0 unsafe, 0 bounds checks), JIT-test, and natively compile a Noesis !N2 systems kernel.",
                        ),
                    ),
                    (
                        "arguments",
                        JsonValue::Array(vec![
                            JsonValue::object([
                                ("name", JsonValue::from("task")),
                                (
                                    "description",
                                    JsonValue::from("Target algorithm or hot-path kernel to synthesize in !N2."),
                                ),
                                ("required", JsonValue::Bool(true)),
                            ]),
                            JsonValue::object([
                                ("name", JsonValue::from("target")),
                                (
                                    "description",
                                    JsonValue::from("Optional compilation target (`x86_64`, `aarch64`, `wasm32`, or `no_std`)."),
                                ),
                                ("required", JsonValue::Bool(false)),
                            ]),
                        ]),
                    ),
                ]),
                JsonValue::object([
                    ("name", JsonValue::from("heal_noesis_module")),
                    (
                        "description",
                        JsonValue::from(
                            "Run 1-turn self-healing repair on a Noesis !N2 module using `noesis_check` witness and structured patch diagnostics.",
                        ),
                    ),
                    (
                        "arguments",
                        JsonValue::Array(vec![JsonValue::object([
                            ("name", JsonValue::from("source")),
                            (
                                "description",
                                JsonValue::from("Noesis !N2 source text to verify and repair."),
                            ),
                            ("required", JsonValue::Bool(true)),
                        ])]),
                    ),
                ]),
            ]),
        )])
    }

    fn handle_prompts_get(&self, params: Option<&JsonValue>) -> Result<JsonValue, (i64, String)> {
        let obj = params.and_then(JsonValue::as_object).ok_or_else(|| {
            (
                ERR_INVALID_PARAMS,
                "Invalid params: `prompts/get` requires a params object".to_string(),
            )
        })?;
        let name = obj.get("name").and_then(JsonValue::as_str).ok_or_else(|| {
            (
                ERR_INVALID_PARAMS,
                "Invalid params: `prompts/get` requires string `name`".to_string(),
            )
        })?;
        let empty = BTreeMap::new();
        let arg_map = match obj.get("arguments") {
            None | Some(JsonValue::Null) => &empty,
            Some(JsonValue::Object(m)) => m,
            Some(_) => {
                return Err((
                    ERR_INVALID_PARAMS,
                    "Invalid params: `prompts/get` `arguments` must be an object".to_string(),
                ));
            }
        };

        match name {
            "synthesize_noesis_kernel" => {
                let task = arg_map
                    .get("task")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        (
                            ERR_INVALID_PARAMS,
                            "Invalid params: prompt `synthesize_noesis_kernel` requires string `task`"
                                .to_string(),
                        )
                    })?;
                let target = arg_map
                    .get("target")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("x86_64");
                let text = format!(
                    "Synthesize a zero-unsafe, zero-bounds-check Noesis !N2 kernel for:\n\
                     {task}\n\n\
                     Workflow:\n\
                     1. Follow the embedded specification card:\n\
                     {}\n\
                     2. Verify with `noesis_check` (pass `apply_patch: true` for 1-turn self-healing).\n\
                     3. Validate behavior immediately via `noesis_jit_run`.\n\
                     4. Compile for target `{target}` via `noesis_build` and audit with `noesis_lens`.",
                    compact_prompt_card()
                );
                Ok(JsonValue::object([
                    (
                        "description",
                        JsonValue::from("Synthesize and verify a zero-unsafe Noesis !N2 kernel"),
                    ),
                    (
                        "messages",
                        JsonValue::Array(vec![JsonValue::object([
                            ("role", JsonValue::from("user")),
                            (
                                "content",
                                JsonValue::object([
                                    ("type", JsonValue::from("text")),
                                    ("text", JsonValue::from(text)),
                                ]),
                            ),
                        ])]),
                    ),
                ]))
            }
            "heal_noesis_module" => {
                let source = arg_map
                    .get("source")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| {
                        (
                            ERR_INVALID_PARAMS,
                            "Invalid params: prompt `heal_noesis_module` requires string `source`"
                                .to_string(),
                        )
                    })?;
                let text = format!(
                    "Call `noesis_check` with `apply_patch: true` on the following Noesis module, inspect `diagnostics[0].witness` and `diagnostics[0].patch`, verify `patched_check.ok == true`, and return the healed module:\n\n```text\n{source}\n```"
                );
                Ok(JsonValue::object([
                    (
                        "description",
                        JsonValue::from("1-turn self-healing prompt for a Noesis !N2 module"),
                    ),
                    (
                        "messages",
                        JsonValue::Array(vec![JsonValue::object([
                            ("role", JsonValue::from("user")),
                            (
                                "content",
                                JsonValue::object([
                                    ("type", JsonValue::from("text")),
                                    ("text", JsonValue::from(text)),
                                ]),
                            ),
                        ])]),
                    ),
                ]))
            }
            other => Err((
                ERR_INVALID_PARAMS,
                format!("Invalid params: unknown prompt `{other}`"),
            )),
        }
    }
}

fn tool_result_json(text: String, is_error: bool) -> JsonValue {
    JsonValue::object([
        (
            "content",
            JsonValue::Array(vec![JsonValue::object([
                ("type", JsonValue::from("text")),
                ("text", JsonValue::from(text)),
            ])]),
        ),
        ("isError", JsonValue::Bool(is_error)),
    ])
}

fn ok_response(id: JsonValue, result: JsonValue) -> String {
    JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", id),
        ("result", result),
    ])
    .to_json_string()
}

fn error_response(id: JsonValue, code: i64, message: &str) -> String {
    JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", id),
        (
            "error",
            JsonValue::object([
                ("code", JsonValue::Int(code)),
                ("message", JsonValue::from(message)),
            ]),
        ),
    ])
    .to_json_string()
}

/// Reads the next framed message from `reader`, auto-detecting `Content-Length` headers vs
/// newline-delimited JSON-RPC. Returns `Ok(None)` on clean EOF.
pub fn read_next_message<R: BufRead>(
    reader: &mut R,
) -> io::Result<Option<(Framing, Result<String, String>)>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("content-length:") || lower.starts_with("content-type:") {
            let mut content_length: Option<usize> = None;
            let mut header_err: Option<String> = None;

            if let Some(val) = strip_header_ci(trimmed, "content-length:") {
                match val.trim().parse::<usize>() {
                    Ok(len) if len <= MAX_CONTENT_LENGTH => content_length = Some(len),
                    Ok(len) => {
                        header_err = Some(format!(
                            "Content-Length {len} exceeds maximum allowed ({MAX_CONTENT_LENGTH})"
                        ));
                    }
                    Err(_) => {
                        header_err = Some(format!("invalid Content-Length header value `{val}`"));
                    }
                }
            }

            // Read remaining headers until blank line (`\r\n` or `\n`).
            loop {
                let mut hdr = String::new();
                let m = reader.read_line(&mut hdr)?;
                if m == 0 {
                    return Ok(None);
                }
                let htrim = hdr.trim();
                if htrim.is_empty() {
                    break;
                }
                if let Some(val) = strip_header_ci(htrim, "content-length:") {
                    match val.trim().parse::<usize>() {
                        Ok(len) if len <= MAX_CONTENT_LENGTH => content_length = Some(len),
                        Ok(len) => {
                            header_err = Some(format!(
                                "Content-Length {len} exceeds maximum allowed ({MAX_CONTENT_LENGTH})"
                            ));
                        }
                        Err(_) => {
                            header_err =
                                Some(format!("invalid Content-Length header value `{val}`"));
                        }
                    }
                }
            }

            if let Some(err_msg) = header_err {
                return Ok(Some((Framing::ContentLength, Err(err_msg))));
            }
            let Some(len) = content_length else {
                return Ok(Some((
                    Framing::ContentLength,
                    Err("missing Content-Length header".to_string()),
                )));
            };

            let mut body = vec![0u8; len];
            reader.read_exact(&mut body)?;
            match String::from_utf8(body) {
                Ok(text) => return Ok(Some((Framing::ContentLength, Ok(text)))),
                Err(e) => {
                    return Ok(Some((
                        Framing::ContentLength,
                        Err(format!("invalid UTF-8 payload: {e}")),
                    )));
                }
            }
        }

        // Standard MCP 2024-11-05 newline-delimited JSON-RPC frame.
        return Ok(Some((Framing::Newline, Ok(trimmed.to_string()))));
    }
}

fn strip_header_ci<'a>(line: &'a str, prefix_lower: &str) -> Option<&'a str> {
    if line.len() >= prefix_lower.len()
        && line.is_char_boundary(prefix_lower.len())
        && line[..prefix_lower.len()].eq_ignore_ascii_case(prefix_lower)
    {
        Some(&line[prefix_lower.len()..])
    } else {
        None
    }
}

/// Writes a single JSON-RPC response using `framing` and flushes `writer`.
pub fn write_message<W: Write>(writer: &mut W, framing: Framing, payload: &str) -> io::Result<()> {
    match framing {
        Framing::Newline => {
            writer.write_all(payload.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        Framing::ContentLength => {
            write!(writer, "Content-Length: {}\r\n\r\n", payload.len())?;
            writer.write_all(payload.as_bytes())?;
        }
    }
    writer.flush()
}

/// Runs the MCP JSON-RPC 2.0 loop over arbitrary buffered reader & writer until EOF.
pub fn run_stdio_loop<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> io::Result<()> {
    let mut server = McpServer::new();
    while let Some((framing, payload_res)) = read_next_message(&mut reader)? {
        let reply = match payload_res {
            Ok(raw) => server.handle_message(&raw),
            Err(msg) => Some(error_response(
                JsonValue::Null,
                ERR_PARSE_ERROR,
                &format!("Parse error: {msg}"),
            )),
        };
        if let Some(resp) = reply {
            write_message(&mut writer, framing, &resp)?;
        }
    }
    Ok(())
}

/// Runs the production `noesis mcp` server on process stdin/stdout until EOF.
pub fn run_stdio_server() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_stdio_loop(stdin.lock(), stdout.lock())
}
