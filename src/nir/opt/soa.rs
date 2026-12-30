//! Auto-SoA Layout Analysis & Dead Column Projection Pruning over `NIR`.
//!
//! Analyzes every `NirSchema` accessed via `soa_ro<S>` / `soa_mut<S>` (`ColRo` / `ColMut`)
//! across functions and loops, computes hot-vs-cold column access ratios and estimated
//! 64-byte cache-line memory bandwidth savings vs AoS (Array-of-Structs), and safely
//! prunes dead unused `ColRo` projections.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::nir::ir::{NirFunction, NirInst, NirOperand, NirSchema, NirType, ValueId};
use crate::nir::opt::pass::{count_value_uses, CfgInfo};
use crate::sys::ast::ScalarType;

/// Per-column access telemetry for a single field of a [`NirSchema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoaColumnAccess {
    pub field_name: String,
    pub ty: ScalarType,
    pub elem_bytes: usize,
    pub ro_projections: usize,
    pub mut_projections: usize,
    pub loads_total: usize,
    pub loads_in_loops: usize,
    pub stores_total: usize,
    pub stores_in_loops: usize,
    pub passed_to_calls: usize,
    pub is_hot: bool,
}

/// Auto-SoA layout efficiency report for one `(function, schema)` pair.
#[derive(Debug, Clone, PartialEq)]
pub struct SoaSchemaReport {
    pub function: String,
    pub schema_name: String,
    pub total_columns: usize,
    pub hot_columns: usize,
    pub cold_columns: usize,
    /// Fraction of schema columns actively accessed (`hot_columns / total_columns`).
    pub hot_column_ratio: f64,
    /// Fraction of schema columns untouched (`cold_columns / total_columns`).
    pub cold_column_ratio: f64,
    /// Equivalent C-ABI AoS struct stride in bytes (with natural field & tail alignment padding).
    pub aos_stride_bytes: usize,
    /// Sum of scalar element sizes (bytes) for actively accessed (hot) SoA columns.
    pub soa_hot_bytes_per_elem: usize,
    /// Estimated 64-byte cache-line memory bandwidth savings vs AoS in `[0.0, 1.0]`:
    /// `1.0 - (soa_hot_bytes_per_elem / aos_stride_bytes)`.
    pub cache_line_bandwidth_savings: f64,
    /// Elements-per-cache-line bandwidth speedup vs AoS (`aos_stride_bytes / soa_hot_bytes_per_elem`).
    pub bandwidth_multiplier: f64,
    /// Number of unused `ColRo` projections pruned for this schema in this function.
    pub dead_col_ro_pruned: usize,
    pub columns: Vec<SoaColumnAccess>,
}

/// Computes `(size_bytes, align_bytes)` for a machine scalar type under standard 64-bit C ABI.
pub fn scalar_size_align(ty: ScalarType) -> (usize, usize) {
    match ty {
        ScalarType::Bool | ScalarType::I8 | ScalarType::U8 => (1, 1),
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => (2, 2),
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => (4, 4),
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize | ScalarType::F64 => (8, 8),
        ScalarType::I128 | ScalarType::U128 => (16, 16),
    }
}

/// Computes the C-ABI Array-of-Structs (AoS) struct stride (in bytes) with natural
/// per-field alignment and struct tail alignment padding.
pub fn estimate_aos_stride_bytes(schema: &NirSchema) -> usize {
    let mut offset = 0usize;
    let mut max_align = 1usize;
    for f in &schema.fields {
        let (size, align) = scalar_size_align(f.ty);
        max_align = max_align.max(align);
        let rem = offset % align;
        if rem != 0 {
            offset += align - rem;
        }
        offset += size;
    }
    let tail_rem = offset % max_align;
    if tail_rem != 0 {
        offset += max_align - tail_rem;
    }
    offset
}

/// Safely prunes unused `ColRo` projections in `func`, returning per-schema pruned counts.
pub fn prune_dead_col_ro(func: &mut NirFunction) -> BTreeMap<String, usize> {
    let mut dead_pruned_by_schema: BTreeMap<String, usize> = BTreeMap::new();
    let use_counts = count_value_uses(func);
    for block in &mut func.blocks {
        let old = std::mem::take(&mut block.insts);
        let mut kept = Vec::with_capacity(old.len());
        for inst in old {
            if let NirInst::ColRo { dst, table, .. } = &inst {
                if use_counts[dst.0 as usize] == 0 {
                    if let Some(sname) = table_schema_name(&func.value_types, *table) {
                        *dead_pruned_by_schema.entry(sname.to_string()).or_insert(0) += 1;
                    }
                    continue;
                }
            }
            kept.push(inst);
        }
        block.insts = kept;
    }
    dead_pruned_by_schema
}

/// Prunes dead unused `ColRo` projections (when `prune_dead_col_ro_flag` is enabled) and
/// produces per-schema [`SoaSchemaReport`] telemetry for `func`.
pub fn analyze_and_prune_soa(
    schemas: &[NirSchema],
    func: &mut NirFunction,
    prune_dead_col_ro_flag: bool,
) -> (Vec<SoaSchemaReport>, usize) {
    analyze_and_prune_soa_with_prior(schemas, func, prune_dead_col_ro_flag, BTreeMap::new())
}

pub(crate) fn analyze_and_prune_soa_with_prior(
    schemas: &[NirSchema],
    func: &mut NirFunction,
    prune_dead_col_ro_flag: bool,
    mut dead_pruned_by_schema: BTreeMap<String, usize>,
) -> (Vec<SoaSchemaReport>, usize) {
    if schemas.is_empty() {
        return (Vec::new(), 0);
    }

    let schema_map: HashMap<&str, &NirSchema> =
        schemas.iter().map(|s| (s.name.as_str(), s)).collect();

    // Step 1: Safely prune dead unused `ColRo` projections (zero side effects, read-only).
    if prune_dead_col_ro_flag {
        for (sname, cnt) in prune_dead_col_ro(func) {
            *dead_pruned_by_schema.entry(sname).or_insert(0) += cnt;
        }
    }
    let total_pruned: usize = dead_pruned_by_schema.values().sum();

    // Step 2: Identify all basic blocks belonging to any natural loop for hot-loop accounting.
    let loop_blocks = collect_all_loop_blocks(func);

    // Step 3: Discover all schemas referenced by parameters or column projections in `func`.
    let mut referenced_schemas: BTreeSet<String> = BTreeSet::new();
    for p in &func.params {
        if let NirType::SoaRo(s) | NirType::SoaMut(s) = &p.ty {
            referenced_schemas.insert(s.clone());
        }
    }
    for sname in dead_pruned_by_schema.keys() {
        referenced_schemas.insert(sname.clone());
    }

    // Track `slice_vid -> (schema_name, field_name)` across `ColRo`, `ColMut`, `Copy`, `SplitMut`.
    let mut col_origin: HashMap<ValueId, (String, String)> = HashMap::new();
    let mut col_stats: BTreeMap<(String, String), ColCounts> = BTreeMap::new();

    for (bb_idx, block) in func.blocks.iter().enumerate() {
        let in_loop = loop_blocks.contains(&bb_idx);
        for inst in &block.insts {
            match inst {
                NirInst::ColRo { dst, table, field } => {
                    if let Some(sname) = table_schema_name(&func.value_types, *table) {
                        let sname = sname.to_string();
                        referenced_schemas.insert(sname.clone());
                        col_origin.insert(*dst, (sname.clone(), field.clone()));
                        col_stats
                            .entry((sname, field.clone()))
                            .or_default()
                            .ro_projections += 1;
                    }
                }
                NirInst::ColMut { dst, table, field } => {
                    if let Some(sname) = table_schema_name(&func.value_types, *table) {
                        let sname = sname.to_string();
                        referenced_schemas.insert(sname.clone());
                        col_origin.insert(*dst, (sname.clone(), field.clone()));
                        col_stats
                            .entry((sname, field.clone()))
                            .or_default()
                            .mut_projections += 1;
                    }
                }
                NirInst::Copy {
                    dst,
                    src: NirOperand::Value(v),
                } => {
                    if let Some(orig) = col_origin.get(v).cloned() {
                        col_origin.insert(*dst, orig);
                    }
                }
                NirInst::SplitMut {
                    src, left, right, ..
                } => {
                    if let Some(orig) = col_origin.get(src).cloned() {
                        col_origin.insert(*left, orig.clone());
                        col_origin.insert(*right, orig);
                    }
                }
                NirInst::SliceLoad { slice, .. } => {
                    if let Some(key) = col_origin.get(slice) {
                        let entry = col_stats.entry(key.clone()).or_default();
                        entry.loads_total += 1;
                        if in_loop {
                            entry.loads_in_loops += 1;
                        }
                    }
                }
                NirInst::SliceStore { slice, .. } => {
                    if let Some(key) = col_origin.get(slice) {
                        let entry = col_stats.entry(key.clone()).or_default();
                        entry.stores_total += 1;
                        if in_loop {
                            entry.stores_in_loops += 1;
                        }
                    }
                }
                NirInst::Call { args, .. } => {
                    for arg in args {
                        if let NirOperand::Value(v) = arg {
                            if let Some(key) = col_origin.get(v) {
                                col_stats.entry(key.clone()).or_default().passed_to_calls += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Step 4: Emit structured per-schema cache-line bandwidth & hot/cold column reports.
    let mut reports = Vec::new();
    for sname in referenced_schemas {
        let Some(&schema) = schema_map.get(sname.as_str()) else {
            continue;
        };
        let aos_stride = estimate_aos_stride_bytes(schema);
        let mut columns = Vec::with_capacity(schema.fields.len());
        let mut hot_columns = 0usize;
        let mut soa_hot_bytes = 0usize;

        for field in &schema.fields {
            let (elem_bytes, _) = scalar_size_align(field.ty);
            let counts = col_stats
                .get(&(sname.clone(), field.name.clone()))
                .copied()
                .unwrap_or_default();
            let is_hot = counts.loads_total > 0
                || counts.stores_total > 0
                || counts.passed_to_calls > 0
                || counts.mut_projections > 0;
            if is_hot {
                hot_columns += 1;
                soa_hot_bytes += elem_bytes;
            }
            columns.push(SoaColumnAccess {
                field_name: field.name.clone(),
                ty: field.ty,
                elem_bytes,
                ro_projections: counts.ro_projections,
                mut_projections: counts.mut_projections,
                loads_total: counts.loads_total,
                loads_in_loops: counts.loads_in_loops,
                stores_total: counts.stores_total,
                stores_in_loops: counts.stores_in_loops,
                passed_to_calls: counts.passed_to_calls,
                is_hot,
            });
        }

        let total_columns = schema.fields.len();
        let cold_columns = total_columns.saturating_sub(hot_columns);
        let hot_column_ratio = if total_columns > 0 {
            hot_columns as f64 / total_columns as f64
        } else {
            0.0
        };
        let cold_column_ratio = if total_columns > 0 {
            cold_columns as f64 / total_columns as f64
        } else {
            0.0
        };
        let cache_line_bandwidth_savings = if aos_stride > 0 {
            (1.0 - (soa_hot_bytes as f64 / aos_stride as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bandwidth_multiplier = if soa_hot_bytes > 0 {
            aos_stride as f64 / soa_hot_bytes as f64
        } else {
            1.0
        };

        reports.push(SoaSchemaReport {
            function: func.name.clone(),
            schema_name: sname.clone(),
            total_columns,
            hot_columns,
            cold_columns,
            hot_column_ratio,
            cold_column_ratio,
            aos_stride_bytes: aos_stride,
            soa_hot_bytes_per_elem: soa_hot_bytes,
            cache_line_bandwidth_savings,
            bandwidth_multiplier,
            dead_col_ro_pruned: dead_pruned_by_schema.get(&sname).copied().unwrap_or(0),
            columns,
        });
    }

    (reports, total_pruned)
}

#[derive(Debug, Clone, Copy, Default)]
struct ColCounts {
    ro_projections: usize,
    mut_projections: usize,
    loads_total: usize,
    loads_in_loops: usize,
    stores_total: usize,
    stores_in_loops: usize,
    passed_to_calls: usize,
}

fn table_schema_name(value_types: &[NirType], table: ValueId) -> Option<&str> {
    match value_types.get(table.0 as usize) {
        Some(NirType::SoaRo(s) | NirType::SoaMut(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn collect_all_loop_blocks(func: &NirFunction) -> BTreeSet<usize> {
    let mut all = BTreeSet::new();
    if func.blocks.is_empty() || func.loop_hints.is_empty() {
        return all;
    }
    let cfg = CfgInfo::build(func);
    for hint in &func.loop_hints {
        let h = hint.header.0 as usize;
        let l = hint.latch.0 as usize;
        if h < func.blocks.len() && l < func.blocks.len() {
            all.extend(cfg.natural_loop_blocks(h, l));
        }
    }
    all
}
