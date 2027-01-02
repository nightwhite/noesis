//! Built-in Universal Coding Agent Skill (`noesis skills`) — Zero-Dependency Single Binary.
//!
//! Embeds [`SKILL_MD`] directly inside the `noesis` executable via `include_str!` so any
//! AI Coding Agent (Claude Code, Codex, Cursor, Antigravity, or custom MCP clients) can
//! consume it immediately with zero npm/pip/sidecar installers.

use std::fs;
use std::path::{Path, PathBuf};

use crate::mcp::json::JsonValue;
use crate::sys::emit_llm_prompt_card;

/// Universal Coding Agent `SKILL.md` embedded directly into the `noesis` binary.
pub const SKILL_MD: &str = include_str!("../../skills/noesis/SKILL.md");

/// Current crate version embedded at compile time.
pub const NOESIS_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Output format for `noesis skills --format <md|compact|json>` and MCP `noesis_skills`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SkillFormat {
    /// Full embedded `skills/noesis/SKILL.md` with YAML frontmatter.
    #[default]
    Md,
    /// Ultra-compact zero-shot LLM specification card + CLI/MCP quickstart.
    Compact,
    /// Machine-readable RFC 8259 JSON descriptor including `skill_md`, `prompt_card`, and `mcp_command`.
    Json,
}

impl SkillFormat {
    /// Parses a CLI or MCP `--format` string.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "md" | "markdown" | "full" => Ok(Self::Md),
            "compact" | "prompt" | "card" => Ok(Self::Compact),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "invalid skills format `{other}` (expected `md`, `compact`, or `json`)"
            )),
        }
    }
}

/// Target Coding Agent ecosystem for `noesis skills [--agent ...]` and `noesis skills install`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SkillAgent {
    #[default]
    All,
    Claude,
    Codex,
    Cursor,
    Antigravity,
}

impl SkillAgent {
    /// Parses a CLI or MCP `--agent` string.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "claude" | "claude-code" => Ok(Self::Claude),
            "codex" | "openai-codex" => Ok(Self::Codex),
            "cursor" => Ok(Self::Cursor),
            "antigravity" | "agy" => Ok(Self::Antigravity),
            other => Err(format!(
                "invalid --agent `{other}` (expected `all`, `claude`, `codex`, `cursor`, or `antigravity`)"
            )),
        }
    }

    /// Canonical lowercase agent name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Cursor => "cursor",
            Self::Antigravity => "antigravity",
        }
    }
}

/// Record of a single installed skill file created by [`install_skills`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledSkill {
    pub agent: &'static str,
    pub path: PathBuf,
    pub bytes: usize,
}

/// Returns the ultra-short LLM specification card combined with single-binary CLI/MCP commands.
pub fn compact_prompt_card() -> String {
    let mut card = emit_llm_prompt_card();
    if !card.ends_with('\n') {
        card.push('\n');
    }
    card.push_str(
        "\nSINGLE-BINARY WORKFLOW (`noesis`):\n\
         - Verify: `noesis check f.noe --diag json` (direct !N2 only: apply a non-null `diagnostics[0].patch` and recheck)\n\
         - Prefix mask / JIT / tune: `noesis mask --check-prefix -` | `noesis run --jit f.noe --fn <f> --args ...` | `noesis tune f.noe --dataset d.json`\n\
         - Multi-target LLVM 18 build & MCP: `noesis build f.noe --target x86_64|aarch64|wasm32|no_std --emit-rs ffi.rs --emit-h f.h` | `noesis mcp`\n",
    );
    card
}

/// Strips leading YAML frontmatter (`---\n...\n---\n`) from `SKILL_MD` and returns the body.
fn skill_md_body() -> &'static str {
    if let Some(rest) = SKILL_MD.strip_prefix("---\n") {
        if let Some(idx) = rest.find("\n---\n") {
            return rest[idx + "\n---\n".len()..].trim_start_matches('\n');
        }
    }
    SKILL_MD
}

/// Formats the embedded skill as a Cursor `.mdc` rule file.
pub fn cursor_mdc_content() -> String {
    format!(
        "---\n\
         description: Synthesize, formally prove, JIT-execute, continuously tune, and natively compile zero-unsafe, zero-bounds-check Noesis (!N2 / !N1) systems kernels via the single-binary `noesis` CLI or built-in `noesis mcp` server.\n\
         globs:\n\
         \x20 - \"**/*.noe\"\n\
         \x20 - \"**/Cargo.toml\"\n\
         alwaysApply: false\n\
         ---\n\n\
         {}",
        skill_md_body()
    )
}

/// Builds the RFC 8259 [`JsonValue`] descriptor emitted by `noesis skills --format json`.
pub fn skills_json_value() -> JsonValue {
    JsonValue::object([
        ("name", JsonValue::from("noesis")),
        ("version", JsonValue::from(NOESIS_VERSION)),
        ("skill_md", JsonValue::from(SKILL_MD)),
        ("prompt_card", JsonValue::from(compact_prompt_card())),
        (
            "mcp_command",
            JsonValue::Array(vec![JsonValue::from("noesis"), JsonValue::from("mcp")]),
        ),
    ])
}

/// Renders the built-in Noesis skill in the requested [`SkillFormat`] (and optional [`SkillAgent`]).
pub fn render_skills(format: SkillFormat, agent: Option<SkillAgent>) -> String {
    match format {
        SkillFormat::Md => match agent {
            Some(SkillAgent::Cursor) => cursor_mdc_content(),
            _ => SKILL_MD.to_string(),
        },
        SkillFormat::Compact => compact_prompt_card(),
        SkillFormat::Json => skills_json_value().to_json_string(),
    }
}

/// Writes the embedded Noesis skill file(s) into standard project agent directories under
/// `target_dir` with zero external dependencies.
///
/// Paths written:
/// - `claude`: `<target_dir>/.claude/skills/noesis/SKILL.md`
/// - `codex`: `<target_dir>/.codex/skills/noesis/SKILL.md`
/// - `cursor`: `<target_dir>/.cursor/rules/noesis.mdc`
/// - `antigravity`: `<target_dir>/.agent/skills/noesis/SKILL.md`
pub fn install_skills(target_dir: &Path, agent: SkillAgent) -> Result<Vec<InstalledSkill>, String> {
    let targets: Vec<(&'static str, PathBuf, String)> = match agent {
        SkillAgent::All => vec![
            (
                "claude",
                target_dir.join(".claude/skills/noesis/SKILL.md"),
                SKILL_MD.to_string(),
            ),
            (
                "codex",
                target_dir.join(".codex/skills/noesis/SKILL.md"),
                SKILL_MD.to_string(),
            ),
            (
                "cursor",
                target_dir.join(".cursor/rules/noesis.mdc"),
                cursor_mdc_content(),
            ),
            (
                "antigravity",
                target_dir.join(".agent/skills/noesis/SKILL.md"),
                SKILL_MD.to_string(),
            ),
        ],
        SkillAgent::Claude => vec![(
            "claude",
            target_dir.join(".claude/skills/noesis/SKILL.md"),
            SKILL_MD.to_string(),
        )],
        SkillAgent::Codex => vec![(
            "codex",
            target_dir.join(".codex/skills/noesis/SKILL.md"),
            SKILL_MD.to_string(),
        )],
        SkillAgent::Cursor => vec![(
            "cursor",
            target_dir.join(".cursor/rules/noesis.mdc"),
            cursor_mdc_content(),
        )],
        SkillAgent::Antigravity => vec![(
            "antigravity",
            target_dir.join(".agent/skills/noesis/SKILL.md"),
            SKILL_MD.to_string(),
        )],
    };

    let mut installed = Vec::with_capacity(targets.len());
    for (agent_name, dest, content) in targets {
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create directory `{}` for {agent_name}: {e}",
                    parent.display()
                )
            })?;
        }
        fs::write(&dest, content.as_bytes())
            .map_err(|e| format!("failed to write `{}` for {agent_name}: {e}", dest.display()))?;
        installed.push(InstalledSkill {
            agent: agent_name,
            path: dest,
            bytes: content.len(),
        });
    }
    Ok(installed)
}
