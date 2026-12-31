//! Unified Noesis Intermediate Representation (`NIR`), Pure-Rust BLAKE3-256
//! Structural Hashing, and Lossless `.noeb` v2 (`NOE\x02`) Binary Codec.
//!
//! Absorbs both legacy `!N1` reflex capsules and `!N2` general systems modules
//! into a single canonical typed SSA/CFG representation (`NirModule`) shared by
//! analyzers, binary serialization, interpreters, and native AOT backends.

pub mod codec;
pub mod hash;
pub mod interp;
pub mod ir;
pub mod llvm;
pub mod lower_n1;
pub mod lower_n2;
pub mod opt;

pub use codec::{
    decode_noeb_v2, encode_canonical_payload, encode_noeb_v2, NoebV2Error, NOEB_V2_MAGIC,
};
pub use hash::{blake3_256, digest_to_hex, Blake3Hasher};
pub use interp::{NirCellStats, NirExecStats, NirInterp, NirInterpError};
pub use ir::{
    BlockId, NirBinOp, NirBlock, NirConst, NirDialect, NirFunction, NirInst, NirLoopHint,
    NirLoopKind, NirModule, NirOperand, NirParam, NirSchema, NirSchemaField, NirSlot,
    NirTerminator, NirType, NirUnaryOp, SlotId, ValueId,
};
pub use llvm::{
    compile_nir_llvm, detect_archiver, detect_llvm_clang, emit_llvm_ir, emit_llvm_ir_detailed,
    CrateType, LlvmBuildOptions, LlvmBuildOutput, LlvmEmitOutput, LlvmError, TargetSpec,
    TargetTriple,
};
pub use lower_n1::{lower_n1_module, REFLEX_ENTRY_FN};
pub use lower_n2::lower_n2_module;
pub use opt::{
    analyze_and_prune_soa, analyze_function_ranges, compact_values, eliminate_redundant_guards,
    estimate_aos_stride_bytes, optimize_nir_function, optimize_nir_module, propagate_copies,
    prune_dead_col_ro, run_dce, run_licm, saturate_egraph, verify_ssa_dominance, ConstKey,
    CostModel, EClass, EGraph, ENode, ExtractionTable, FnEGraphStats, FnOptStats, Id, Interval,
    NarrowLaneType, NarrowSimdPlan, OptConfig, OptReport, SaturationStats, SoaColumnAccess,
    SoaSchemaReport, UnionFind, ValueRangeMap,
};

use crate::binary::decode_binary;
use crate::is_sys_dialect;
use crate::parser::parse_noe;
use crate::sys::parse_sys_noe;

/// Parses `!N3`, `!N2`, or `!N1` UTF-8 `.noe` source and lowers it into a unified [`NirModule`].
pub fn lower_source_to_nir(src: &str) -> Result<NirModule, String> {
    if crate::sys::frontend::n3::is_n3_source(src) {
        let out =
            crate::sys::frontend::n3::lower_n3_to_n2_with_map(src).map_err(|e| e.to_string())?;
        let sys_mod = parse_sys_noe(&out.n2_source).map_err(|e| {
            crate::sys::frontend::n3::remap_n2_error_line(&e.to_string(), &out.line_map)
        })?;
        lower_n2_module(&sys_mod)
    } else if is_sys_dialect(src) {
        let sys_mod = parse_sys_noe(src).map_err(|e| e.to_string())?;
        lower_n2_module(&sys_mod)
    } else {
        let n1_mod = parse_noe(src).map_err(|e| e.to_string())?;
        lower_n1_module(&n1_mod)
    }
}

/// Loads any Noesis artifact (`.noeb` v2 `NOE\x02`, legacy `.noeb` v1 `NOE\x01`,
/// or UTF-8 `.noe` source in `!N1`/`!N2` dialect) directly into a validated [`NirModule`].
pub fn load_nir_bytes(raw: &[u8]) -> Result<NirModule, String> {
    if raw.starts_with(NOEB_V2_MAGIC) {
        decode_noeb_v2(raw).map_err(|e| e.to_string())
    } else if raw.starts_with(b"NOE\x01") {
        let n1_mod = decode_binary(raw).map_err(|e| e.to_string())?;
        lower_n1_module(&n1_mod)
    } else {
        let text =
            std::str::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in .noe source: {e}"))?;
        lower_source_to_nir(text)
    }
}

/// Renders a human-inspectable formal audit certificate for any [`NirModule`] (used by `noesis lens`).
pub fn render_nir_lens_report(module: &NirModule) -> String {
    let encoded = encode_noeb_v2(module);
    let hash_hex = module.structural_hash_hex();
    let total_params: usize = module.cells.iter().map(|c| c.expected_len()).sum();

    let mut out = String::new();
    out.push_str("========================================================================\n");
    out.push_str("  NOESIS (UNIFIED NIR / .noeb v2) — FORMAL AUDIT & STRUCTURAL CERTIFICATE\n");
    out.push_str("========================================================================\n");
    out.push_str(&format!(
        "  Origin Dialect       : {}\n",
        module.dialect.name()
    ));
    out.push_str(&format!("  BLAKE3-256 Digest    : {hash_hex}\n"));
    out.push_str(&format!(
        "  Functions            : {} ({} CFG basic blocks, {} SSA instructions)\n",
        module.functions.len(),
        module.total_blocks(),
        module.total_insts()
    ));
    out.push_str(&format!(
        "  SoA Schemas          : {}\n",
        module.schemas.len()
    ));
    out.push_str(&format!(
        "  Inline @Q8 Cells     : {} ({} quantized params)\n",
        module.cells.len(),
        total_params
    ));
    out.push_str(&format!(
        "  .noeb v2 Footprint   : {} bytes (4B magic + 32B BLAKE3 + {}B canonical payload)\n",
        encoded.len(),
        encoded.len().saturating_sub(36)
    ));
    out.push_str("\n[Per-Function CFG/SSA Summary]\n");
    for f in &module.functions {
        out.push_str(&format!(
            "  • fn {:<24} | params={:<2} | ret={:<12} | vals={:<3} | slots={:<2} | bbs={:<3} | insts={:<3} | loops={}\n",
            f.name,
            f.params.len(),
            f.ret_type.display_name(),
            f.value_types.len(),
            f.slots.len(),
            f.blocks.len(),
            f.total_insts(),
            f.loop_hints.len()
        ));
    }
    out.push_str("========================================================================\n");
    out
}
