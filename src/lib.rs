//! # Noesis (`Νόησις`)
//!
//! **The Post-Human General Systems Programming Language.**
//!
//! Designed for Transformer attention rather than human retinas:
//! - **`!N2` General-Purpose Native Systems Dialect (`noesis::sys`)**: Model-agnostic
//!   zero-shot SSA primitives, compile-time linear capability alias checking, symbolic
//!   bounds proving (0 runtime bounds checks without `unsafe`), and native AVX-512/NEON
//!   machine-code compilation via LLVM/Clang with auto-generated Safe Rust & C FFI bindings.
//! - **`!N1` Compact Reflex Capsule Dialect**: Bracket-free prefix Polish SSA + inline `@Q8`
//!   quantized parameter cells compiling to sub-250-byte `.noeb` capsules for Heuristic Learning.

pub mod async_rt;
pub mod base85;
pub mod binary;
pub mod bind;
pub mod concurrency;
pub mod core_lib;
pub mod data_std;
pub mod eco_pkgs;
pub mod incremental;
pub mod io_pal;
pub mod ir;
pub mod jit;
pub mod lens;
pub mod lockpkg;
pub mod mcp;
pub mod model_fuzz;
pub mod native_multi;
pub mod net_std;
pub mod nir;
pub mod parallel;
pub mod parser;
pub mod prod_net;
pub mod release_matrix;
pub mod rt_c;
pub mod sec_std;
pub mod selfhost;
pub mod sync_os;
pub mod sys;
pub mod tune;
pub mod ub_oracle;
pub mod vm;
pub mod web;
pub mod workspace_tools;

pub use binary::{decode_binary, encode_binary, BinaryError};
pub use ir::{BinaryOp, Expr, Module, ReflexCell, UnaryOp, Value};
pub use lens::render_lens_report;
pub use nir::{
    blake3_256, compile_nir_llvm, decode_noeb_v2, emit_llvm_ir, encode_noeb_v2, load_nir_bytes,
    lower_n1_module, lower_n2_module, lower_source_to_nir, render_nir_lens_report, CrateType,
    LlvmBuildOptions, NirInterp, NirModule, NoebV2Error, TargetSpec, TargetTriple, NOEB_V2_MAGIC,
};
pub use parser::{emit_noe, emit_topology_only, parse_noe, ParseError};
pub use vm::{CellTelemetry, ExecTrace, NoesisVm, RegTelemetry, VmError};

/// Detects whether a UTF-8 `.noe` source uses the `!N2` General Systems dialect.
pub fn is_sys_dialect(src: &str) -> bool {
    for line in src.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        return t == "!N2" || t.starts_with("!N2 ");
    }
    false
}

/// Loads either a `.noe` (`!N1`) ASCII glyph module or a `.noeb` (`NOE\x01`) binary capsule.
pub fn load_module_bytes(raw: &[u8]) -> Result<Module, String> {
    if raw.starts_with(b"NOE\x01") {
        decode_binary(raw).map_err(|e| e.to_string())
    } else {
        let text =
            std::str::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in .noe source: {e}"))?;
        parse_noe(text).map_err(|e| e.to_string())
    }
}
