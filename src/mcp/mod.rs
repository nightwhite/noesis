//! Built-in Zero-Dependency Noesis MCP Server (`noesis mcp`) & Universal Agent Skills (`noesis skills`).
//!
//! Ships everything inside the single `noesis` binary with zero external Cargo dependencies:
//! - [`json`]: Strict RFC 8259 JSON parser & serializer.
//! - [`skills`]: Embedded universal Coding Agent `SKILL.md` (`include_str!`), compact prompt card,
//!   JSON descriptor, and zero-dep project directory installer (`claude`, `codex`, `cursor`, `antigravity`).
//! - [`tools`]: Full implementations of all 7 MCP tools (`noesis_check`, `noesis_mask`,
//!   `noesis_jit_run`, `noesis_build`, `noesis_tune`, `noesis_lens`, `noesis_skills`) plus shared
//!   CLI dataset/tune helpers.
//! - [`protocol`]: MCP `2024-11-05` JSON-RPC 2.0 stdio transport supporting both newline-delimited
//!   and `Content-Length` framed messages.

pub mod json;
pub mod protocol;
pub mod skills;
pub mod tools;

pub use json::{parse_json, write_json_string, JsonError, JsonValue};
pub use protocol::{
    read_next_message, run_stdio_loop, run_stdio_server, write_message, Framing, McpServer,
    ERR_INVALID_PARAMS, ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_PARSE_ERROR,
    GBNF_RESOURCE_URI, MCP_PROTOCOL_VERSION, PROMPT_CARD_RESOURCE_URI, SKILL_RESOURCE_URI,
};
pub use skills::{
    compact_prompt_card, cursor_mdc_content, install_skills, render_skills, skills_json_value,
    InstalledSkill, SkillAgent, SkillFormat, NOESIS_VERSION, SKILL_MD,
};
pub use tools::{
    apply_tune_overrides, dispatch_tool, encode_base64, encode_hex, parse_dataset_json,
    parse_tune_strategy, tool_definitions, ToolError, ToolOutput,
};
