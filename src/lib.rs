//! # Noesis (`Νόησις`)
//!
//! An AI-native, zero-human-readability programming language built for **Agentic
//! Heuristic Learning (HL)** and minimal Kolmogorov program synthesis.
//!
//! Noesis eliminates human syntactic ceremony (no keywords, no brackets, no commas,
//! no indentation rules, no identifier naming) and unifies discrete prefix SSA
//! control flow with inline `@Q8` quantized parameter cells (`ReflexCell`).

pub mod base85;
pub mod binary;
pub mod ir;
pub mod lens;
pub mod parser;
pub mod vm;

pub use binary::{decode_binary, encode_binary, BinaryError};
pub use ir::{BinaryOp, Expr, Module, ReflexCell, UnaryOp, Value};
pub use lens::render_lens_report;
pub use parser::{emit_noe, emit_topology_only, parse_noe, ParseError};
pub use vm::{CellTelemetry, ExecTrace, NoesisVm, RegTelemetry, VmError};

/// Loads either a `.noe` ASCII glyph module or a `.noeb` (`NOE\x01`) binary capsule
/// automatically by inspecting the magic bytes.
pub fn load_module_bytes(raw: &[u8]) -> Result<Module, String> {
    if raw.starts_with(b"NOE\x01") {
        decode_binary(raw).map_err(|e| e.to_string())
    } else {
        let text =
            std::str::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in .noe source: {e}"))?;
        parse_noe(text).map_err(|e| e.to_string())
    }
}
