//! Domain-General E-Graph Equality-Saturation Mid-End Superoptimizer &
//! Auto-SoA Lowering Pipeline over Unified `NIR`.
//!
//! Zero external dependencies — built purely in standard Rust:
//! - [`egraph`]: Union-find e-class table, hash-consing memo map, congruence-closure `rebuild()`,
//!   weighted cost-model extraction, and barrier-aware `NirBlock` lifting/re-emission.
//! - [`rules`]: Algebraic identities, exact constant folding, `!N2` FMA fusion, bitmask/shift
//!   strength reduction, and branchless `Select` canonicalization.
//! - [`range`]: Abstract interval propagation `[min, max]` (`i128`) with loop widening and
//!   [`NarrowSimdPlan`] emission for `u8` (64-wide AVX-512) / `u16` (32-wide) `Reduce` strip-mining.
//! - [`pass`]: CFG dominance, copy propagation, redundant guard elimination, LICM, DCE, and
//!   canonical dense SSA compaction.
//! - [`soa`]: Auto-SoA hot/cold column analysis, cache-line bandwidth savings estimation vs AoS,
//!   and safe dead `ColRo` projection pruning.

pub mod egraph;
pub mod pass;
pub mod range;
pub mod rules;
pub mod soa;

pub use egraph::{
    optimize_function_egraph, ConstKey, CostModel, EClass, EGraph, ENode, ExtractionTable,
    FnEGraphStats, Id, UnionFind,
};
pub use pass::{
    compact_values, eliminate_redundant_guards, propagate_copies, run_dce, run_licm,
    verify_ssa_dominance,
};
pub use range::{analyze_function_ranges, Interval, NarrowLaneType, NarrowSimdPlan, ValueRangeMap};
pub use rules::{saturate_egraph, SaturationStats};
pub use soa::{
    analyze_and_prune_soa, estimate_aos_stride_bytes, prune_dead_col_ro, scalar_size_align,
    SoaColumnAccess, SoaSchemaReport,
};

use crate::nir::ir::{NirFunction, NirModule, NirSchema};

/// Configuration knobs for the `NIR` mid-end optimization pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptConfig {
    /// Maximum equality-saturation rewrite iterations per basic block.
    pub max_iters: usize,
    /// Hard e-node budget per basic block before saturation terminates early.
    pub max_nodes: usize,
    /// Enable FMA fusion (`add(mul(a, b), c) -> fma(a, b, c)`) on `!N2` (`!total_arith`) floats.
    pub enable_fma: bool,
    /// Enable fast-math float identities (`x+0 -> x`, `x*0 -> 0`, `x-x -> 0`) on `!N2` floats.
    /// Note: `!N1` `total_arith` sanitized floats and all integer types are always exact.
    pub fast_math: bool,
    /// Enable E-Graph equality saturation, algebraic rewriting, and CSE.
    pub enable_egraph: bool,
    /// Enable value-range interval propagation & `NarrowSimdPlan` emission.
    pub enable_range_analysis: bool,
    /// Enable Loop-Invariant Code Motion (LICM).
    pub enable_licm: bool,
    /// Enable dominator-tree redundant `GuardLe` / `GuardPow2` elimination.
    pub enable_guard_elim: bool,
    /// Enable Dead Code Elimination (DCE).
    pub enable_dce: bool,
    /// Enable Auto-SoA layout analysis & safe dead `ColRo` projection pruning.
    pub enable_soa_opt: bool,
    /// Weighted hardware cost model for e-graph extraction.
    pub cost_model: CostModel,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            max_iters: 16,
            max_nodes: 4096,
            enable_fma: true,
            fast_math: false,
            enable_egraph: true,
            enable_range_analysis: true,
            enable_licm: true,
            enable_guard_elim: true,
            enable_dce: true,
            enable_soa_opt: true,
            cost_model: CostModel::default(),
        }
    }
}

impl OptConfig {
    /// Returns a configuration with `fast_math = true` for aggressive floating-point contraction.
    pub fn fast_math() -> Self {
        Self {
            fast_math: true,
            ..Self::default()
        }
    }
}

/// Per-function optimization telemetry emitted by [`optimize_nir_module`].
#[derive(Debug, Clone, PartialEq)]
pub struct FnOptStats {
    pub name: String,
    pub insts_before: usize,
    pub insts_after: usize,
    pub egraph_rewrites: usize,
    pub egraph_iters: usize,
    pub egraph_nodes_peak: usize,
    pub fma_fusions: usize,
    pub strength_reductions: usize,
    pub const_folds: usize,
    pub cse_eliminated: usize,
    pub dce_eliminated: usize,
    pub licm_hoisted: usize,
    pub guards_eliminated: usize,
    pub dead_col_ro_pruned: usize,
    pub narrow_simd_plans: Vec<NarrowSimdPlan>,
    pub soa_reports: Vec<SoaSchemaReport>,
}

/// Module-wide structured optimization report emitted by [`optimize_nir_module`].
#[derive(Debug, Clone, PartialEq)]
pub struct OptReport {
    pub functions: Vec<FnOptStats>,
    pub total_insts_before: usize,
    pub total_insts_after: usize,
    pub total_egraph_rewrites: usize,
    pub total_fma_fusions: usize,
    pub total_strength_reductions: usize,
    pub total_const_folds: usize,
    pub total_cse_eliminated: usize,
    pub total_dce_eliminated: usize,
    pub total_licm_hoisted: usize,
    pub total_guards_eliminated: usize,
    pub total_dead_col_ro_pruned: usize,
    pub narrow_simd_plans: Vec<NarrowSimdPlan>,
    pub soa_reports: Vec<SoaSchemaReport>,
}

impl OptReport {
    /// Renders a concise human-readable summary of all optimization passes across the module.
    pub fn render_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "NIR OptReport: insts {} -> {} | rewrites={} (fma={}, shift/mask={}, fold={}) | cse={} | dce={} | licm={} | guards={} | col_ro_pruned={} | simd_plans={} | soa_reports={}\n",
            self.total_insts_before,
            self.total_insts_after,
            self.total_egraph_rewrites,
            self.total_fma_fusions,
            self.total_strength_reductions,
            self.total_const_folds,
            self.total_cse_eliminated,
            self.total_dce_eliminated,
            self.total_licm_hoisted,
            self.total_guards_eliminated,
            self.total_dead_col_ro_pruned,
            self.narrow_simd_plans.len(),
            self.soa_reports.len(),
        ));
        for f in &self.functions {
            out.push_str(&format!(
                "  fn {:<28} insts {:>4} -> {:>4} | rw={:<3} cse={:<3} dce={:<3} licm={:<2} grd={:<2} simd={}\n",
                f.name,
                f.insts_before,
                f.insts_after,
                f.egraph_rewrites,
                f.cse_eliminated,
                f.dce_eliminated,
                f.licm_hoisted,
                f.guards_eliminated,
                f.narrow_simd_plans.len(),
            ));
        }
        out
    }
}

/// Runs the full mid-end optimization pipeline on `module`, validating both input and output
/// `NirModule` structural invariants and returning `(optimized_module, OptReport)`.
pub fn optimize_nir_module(
    module: &NirModule,
    config: &OptConfig,
) -> Result<(NirModule, OptReport), String> {
    module.validate()?;

    let mut opt_mod = module.clone();
    let schemas = opt_mod.schemas.clone();

    let mut fn_reports = Vec::with_capacity(opt_mod.functions.len());
    let mut total_insts_before = 0usize;
    let mut total_insts_after = 0usize;
    let mut total_egraph_rewrites = 0usize;
    let mut total_fma_fusions = 0usize;
    let mut total_strength_reductions = 0usize;
    let mut total_const_folds = 0usize;
    let mut total_cse_eliminated = 0usize;
    let mut total_dce_eliminated = 0usize;
    let mut total_licm_hoisted = 0usize;
    let mut total_guards_eliminated = 0usize;
    let mut total_dead_col_ro_pruned = 0usize;
    let mut all_simd_plans = Vec::new();
    let mut all_soa_reports = Vec::new();

    for func in &mut opt_mod.functions {
        let fstats = optimize_nir_function(func, &schemas, config);
        total_insts_before += fstats.insts_before;
        total_insts_after += fstats.insts_after;
        total_egraph_rewrites += fstats.egraph_rewrites;
        total_fma_fusions += fstats.fma_fusions;
        total_strength_reductions += fstats.strength_reductions;
        total_const_folds += fstats.const_folds;
        total_cse_eliminated += fstats.cse_eliminated;
        total_dce_eliminated += fstats.dce_eliminated;
        total_licm_hoisted += fstats.licm_hoisted;
        total_guards_eliminated += fstats.guards_eliminated;
        total_dead_col_ro_pruned += fstats.dead_col_ro_pruned;
        all_simd_plans.extend(fstats.narrow_simd_plans.iter().cloned());
        all_soa_reports.extend(fstats.soa_reports.iter().cloned());
        fn_reports.push(fstats);
    }

    opt_mod.validate()?;
    for func in &opt_mod.functions {
        verify_ssa_dominance(func)?;
    }

    let report = OptReport {
        functions: fn_reports,
        total_insts_before,
        total_insts_after,
        total_egraph_rewrites,
        total_fma_fusions,
        total_strength_reductions,
        total_const_folds,
        total_cse_eliminated,
        total_dce_eliminated,
        total_licm_hoisted,
        total_guards_eliminated,
        total_dead_col_ro_pruned,
        narrow_simd_plans: all_simd_plans,
        soa_reports: all_soa_reports,
    };

    Ok((opt_mod, report))
}

/// Runs the optimization pipeline on a single [`NirFunction`] in-place.
pub fn optimize_nir_function(
    func: &mut NirFunction,
    schemas: &[NirSchema],
    config: &OptConfig,
) -> FnOptStats {
    let insts_before = func.total_insts();
    let mut egraph_rewrites = 0usize;
    let mut egraph_iters = 0usize;
    let mut egraph_nodes_peak = 0usize;
    let mut fma_fusions = 0usize;
    let mut strength_reductions = 0usize;
    let mut const_folds = 0usize;
    let mut cse_eliminated = 0usize;
    let mut dce_eliminated = 0usize;
    let mut licm_hoisted = 0usize;
    let mut guards_eliminated = 0usize;

    // 0. Prune initially dead `ColRo` projections before E-Graph so Auto-SoA tracks them cleanly.
    let prior_dead_col_ro = if config.enable_soa_opt && !schemas.is_empty() {
        soa::prune_dead_col_ro(func)
    } else {
        std::collections::BTreeMap::new()
    };

    // 1. E-Graph equality saturation, algebraic rewrites, FMA fusion, strength reduction, CSE.
    if config.enable_egraph {
        let eg_stats = optimize_function_egraph(func, config);
        egraph_rewrites += eg_stats.rewrites;
        egraph_iters += eg_stats.iters;
        egraph_nodes_peak = egraph_nodes_peak.max(eg_stats.nodes_peak);
        fma_fusions += eg_stats.fma_fusions;
        strength_reductions += eg_stats.strength_reductions;
        const_folds += eg_stats.const_folds;
        cse_eliminated += eg_stats.cse_eliminated;
        propagate_copies(func);
    }

    // 2. Dominator-tree redundant guard elimination (`GuardLe` / `GuardPow2`).
    if config.enable_guard_elim {
        guards_eliminated += eliminate_redundant_guards(func);
    }

    // 3. Loop-Invariant Code Motion (LICM) hoisting pure invariants to dominating preheaders.
    if config.enable_licm {
        let hoisted = run_licm(func);
        licm_hoisted += hoisted;

        // If LICM hoisted instructions into preheaders, run a second E-Graph pass to CSE
        // hoisted `Len`/`ColRo`/ALU against existing preheader expressions.
        if hoisted > 0 && config.enable_egraph {
            let eg_stats2 = optimize_function_egraph(func, config);
            egraph_rewrites += eg_stats2.rewrites;
            egraph_iters += eg_stats2.iters;
            egraph_nodes_peak = egraph_nodes_peak.max(eg_stats2.nodes_peak);
            fma_fusions += eg_stats2.fma_fusions;
            strength_reductions += eg_stats2.strength_reductions;
            const_folds += eg_stats2.const_folds;
            cse_eliminated += eg_stats2.cse_eliminated;
            propagate_copies(func);
        }
    }

    // 4. Dead Code Elimination (keeping `ColRo` temporarily if Auto-SoA pruning is enabled
    //    so Auto-SoA gets exact dead `ColRo` pruning metrics).
    if config.enable_dce {
        dce_eliminated += pass::run_dce_inner(func, config.enable_soa_opt);
    }

    // 5. Auto-SoA layout analysis & safe dead `ColRo` pruning.
    let (soa_reports, dead_col_ro_pruned) = if config.enable_soa_opt {
        soa::analyze_and_prune_soa_with_prior(schemas, func, true, prior_dead_col_ro)
    } else {
        (Vec::new(), 0)
    };

    // Final DCE sweep in case pruning dead `ColRo` freed anything else.
    if config.enable_dce {
        dce_eliminated += run_dce(func);
    }

    // 6. Compact SSA ValueIds sequentially for canonical `.noeb` v2 implicit-dst encoding.
    compact_values(func);

    // 7. Value-Range interval propagation & Narrow-Lane SIMD strip-mining plans on `Reduce` loops.
    let narrow_simd_plans = if config.enable_range_analysis {
        analyze_function_ranges(func).narrow_simd_plans
    } else {
        Vec::new()
    };

    let insts_after = func.total_insts();

    FnOptStats {
        name: func.name.clone(),
        insts_before,
        insts_after,
        egraph_rewrites,
        egraph_iters,
        egraph_nodes_peak,
        fma_fusions,
        strength_reductions,
        const_folds,
        cse_eliminated,
        dce_eliminated,
        licm_hoisted,
        guards_eliminated,
        dead_col_ro_pruned,
        narrow_simd_plans,
        soa_reports,
    }
}
