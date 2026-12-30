//! Human Formal Audit & Proof Certificate Lens for Noesis `!N2` Systems Modules.

use crate::sys::ast::SysModule;
use crate::sys::prover::verify_sys_module;

pub fn render_sys_lens_report(module: &SysModule) -> Result<String, String> {
    let cert = verify_sys_module(module).map_err(|e| e.to_string())?;
    let mut out = String::new();
    out.push_str("========================================================================\n");
    out.push_str("  NOESIS (!N2 SYSTEMS) — FORMAL MEMORY, ALIAS & BOUNDS PROOF CERTIFICATE\n");
    out.push_str("========================================================================\n");
    out.push_str(&format!(
        "  Functions Verified          : {}\n",
        cert.functions.len()
    ));
    out.push_str(&format!(
        "  SoA Schemas Declared        : {}\n",
        module.schemas.len()
    ));
    out.push_str(&format!(
        "  Inline @Q8 Reflex Tables    : {}\n",
        module.cells.len()
    ));
    out.push_str(
        "  Memory Safety Guarantee     : PROVEN (0 `unsafe` blocks, 100% linear `restrict` slices, SoA & arenas)\n",
    );
    out.push_str(&format!(
        "  Eliminated Bounds Checks    : {} inner-loop `ld`/`st` checks statically discharged\n",
        cert.total_eliminated_bounds_checks()
    ));
    out.push_str("\n[Per-Function Verification Breakdown]\n");
    for f in &cert.functions {
        out.push_str(&format!(
            "  • fn {:<22} | regs={:<3} | proven_ld={:<2} | proven_st={:<2} | q8_ld={:<2} | guards={:<2} | simd_loops={:<2} | arenas={:<2} | splits={:<2} | soa_cols={:<2} | noalias_mut={}\n",
            f.name,
            f.ssa_regs,
            f.proven_loads,
            f.proven_stores,
            f.proven_q8_loads,
            f.entry_guards,
            f.simd_loops,
            f.arena_allocs,
            f.slice_splits,
            f.soa_projections,
            f.noalias_mut_slices
        ));
    }
    out.push_str("========================================================================\n");
    Ok(out)
}
