//! Tier-1 Multi-Arch Verification Matrix Runner & Structured JSON/Markdown Reporting.
//!
//! Compiles any verified Noesis module across all 8 [`Tier1Target`] platforms (plus optional
//! ThinLTO/Full LTO and PGO builds), verifying:
//! - Authentic binary magic & CPU architecture machine ID (ELF64/ELF32/Mach-O64/COFF/WASM)
//! - Code size (`.text` / `__text` / WASM Code) and total artifact size
//! - Compilation latency (`compile_ms`)
//! - Bit-exact BLAKE3-256 deterministic reproducibility across repeated builds
//! - Bare-metal `no_std` cleanliness (zero `.eh_frame`, zero libc/malloc/stdio symbols)

use std::time::Instant;

use crate::nir::{detect_llvm_clang, NirModule};
use crate::release_matrix::inspect::{inspect_object, BinaryFormat, TargetArch};
use crate::release_matrix::lto::{
    build_lto_pipeline, compile_bitcode_unit, LtoLinkKind, LtoMode, LtoModuleInput,
};
use crate::release_matrix::pgo::{compile_with_pgo, ExecutionProfile, PgoCompileConfig, PgoMode};
use crate::release_matrix::target::{
    compile_target_artifact, emit_retargeted_llvm_ir, lower_verified_source_to_nir,
    CrossCompileOptions, ReleaseArtifactKind, Tier1Target,
};
use crate::release_matrix::{unique_temp_path, MatrixError, TempPathGuard};

/// Configuration for [`run_tier1_matrix`] and [`run_tier1_matrix_nir`].
#[derive(Debug, Clone)]
pub struct MatrixConfig {
    /// Human-readable module name displayed in reports.
    pub module_name: String,
    /// Target subset to verify (defaults to all 8 [`Tier1Target::ALL`]).
    pub targets: Vec<Tier1Target>,
    /// LLVM optimization level (`0..=3`, default `3`).
    pub opt_level: u8,
    /// Exported C-ABI symbol prefix (default `"noesis"`).
    pub symbol_prefix: String,
    /// Run mid-end NIR optimizer prior to LLVM IR emission (default `true`).
    pub run_nir_opt: bool,
    /// Also compile target assembly (`.s`) for each target and record its byte size.
    pub emit_asm: bool,
    /// Compile each target twice and assert bit-exact BLAKE3-256 reproducibility (default `true`).
    pub verify_reproducibility: bool,
    /// LTO modes to verify on the host target (`[LtoMode::Thin, LtoMode::Full]` by default).
    pub lto_modes: Vec<LtoMode>,
    /// Optional execution profile to run an additional PGO (`!prof !"branch_weights"`) pass.
    pub pgo_profile: Option<ExecutionProfile>,
}

impl Default for MatrixConfig {
    fn default() -> Self {
        Self::all_tier1()
    }
}

impl MatrixConfig {
    /// Default full Tier-1 matrix across all 8 targets + ThinLTO & Full LTO + reproducibility checks.
    pub fn all_tier1() -> Self {
        Self {
            module_name: "noesis_module".to_string(),
            targets: Tier1Target::ALL.to_vec(),
            opt_level: 3,
            symbol_prefix: "noesis".to_string(),
            run_nir_opt: true,
            emit_asm: false,
            verify_reproducibility: true,
            lto_modes: vec![LtoMode::Thin, LtoMode::Full],
            pgo_profile: None,
        }
    }

    pub fn with_module_name(mut self, name: impl Into<String>) -> Self {
        self.module_name = name.into();
        self
    }

    pub fn with_targets(mut self, targets: Vec<Tier1Target>) -> Self {
        self.targets = targets;
        self
    }

    pub fn with_opt_level(mut self, opt_level: u8) -> Self {
        self.opt_level = opt_level.min(3);
        self
    }

    pub fn with_symbol_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.symbol_prefix = prefix.into();
        self
    }

    pub fn with_asm(mut self, emit_asm: bool) -> Self {
        self.emit_asm = emit_asm;
        self
    }

    pub fn with_reproducibility(mut self, verify: bool) -> Self {
        self.verify_reproducibility = verify;
        self
    }

    pub fn with_lto_modes(mut self, modes: Vec<LtoMode>) -> Self {
        self.lto_modes = modes;
        self
    }

    pub fn with_pgo_profile(mut self, profile: ExecutionProfile) -> Self {
        self.pgo_profile = Some(profile);
        self
    }
}

/// Per-target verification result inside a [`MatrixReport`].
#[derive(Debug, Clone)]
pub struct TargetMatrixEntry {
    pub target: Tier1Target,
    pub triple: String,
    pub datalayout: String,
    pub pointer_width_bits: u32,
    pub is_no_std: bool,
    pub format: BinaryFormat,
    pub arch: TargetArch,
    pub machine_id: u32,
    pub object_bytes: usize,
    pub text_bytes: usize,
    pub compile_ms: f64,
    pub blake3_hex: String,
    pub reproducible: bool,
    pub has_eh_frame: bool,
    pub defined_symbols: Vec<String>,
    pub undefined_symbols: Vec<String>,
    pub forbidden_no_std_symbols: Vec<String>,
    pub no_std_clean: bool,
    pub asm_bytes: Option<usize>,
    pub passed: bool,
    pub error: Option<String>,
}

/// LTO verification entry inside a [`MatrixReport`].
#[derive(Debug, Clone)]
pub struct LtoMatrixEntry {
    pub mode: LtoMode,
    pub target: Tier1Target,
    pub bitcode_bytes: usize,
    pub bitcode_blake3_hex: String,
    pub has_module_block: bool,
    pub has_thinlto_summary: bool,
    pub has_full_lto_summary: bool,
    pub linked_bytes: Option<usize>,
    pub linked_blake3_hex: Option<String>,
    pub compile_ms: f64,
    pub passed: bool,
    pub error: Option<String>,
}

/// PGO verification entry inside a [`MatrixReport`].
#[derive(Debug, Clone)]
pub struct PgoMatrixEntry {
    pub mode: PgoMode,
    pub target: Tier1Target,
    pub annotated_functions: usize,
    pub annotated_branches: usize,
    pub object_bytes: usize,
    pub blake3_hex: String,
    pub compile_ms: f64,
    pub passed: bool,
    pub error: Option<String>,
}

/// Complete structured report produced by [`run_tier1_matrix`] / [`run_tier1_matrix_nir`].
#[derive(Debug, Clone)]
pub struct MatrixReport {
    pub module_name: String,
    pub nir_hash_hex: String,
    pub compiler: String,
    pub total_ms: f64,
    pub targets: Vec<TargetMatrixEntry>,
    pub lto_results: Vec<LtoMatrixEntry>,
    pub pgo_result: Option<PgoMatrixEntry>,
}

impl MatrixReport {
    /// Returns `true` when every configured target, LTO mode, and PGO build succeeded cleanly.
    pub fn all_passed(&self) -> bool {
        self.targets.iter().all(|t| t.passed)
            && self.lto_results.iter().all(|l| l.passed)
            && self.pgo_result.as_ref().map_or(true, |p| p.passed)
    }

    /// Number of Tier-1 targets that passed binary & `no_std` verification.
    pub fn passed_target_count(&self) -> usize {
        self.targets.iter().filter(|t| t.passed).count()
    }

    /// Returns `true` when every verified target produced bit-identical BLAKE3-256 outputs.
    pub fn all_reproducible(&self) -> bool {
        self.targets.iter().all(|t| t.reproducible)
    }

    /// Returns `true` when every `no_std` target has zero `.eh_frame` and zero forbidden libc imports.
    pub fn all_no_std_clean(&self) -> bool {
        self.targets
            .iter()
            .filter(|t| t.is_no_std)
            .all(|t| t.no_std_clean)
    }

    /// Looks up a target entry by [`Tier1Target`].
    pub fn target_entry(&self, target: Tier1Target) -> Option<&TargetMatrixEntry> {
        self.targets.iter().find(|t| t.target == target)
    }

    /// Renders a clean, deterministic JSON report (zero external serde dependency).
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(4096);
        s.push_str("{\n");
        s.push_str(&format!(
            "  \"module_name\": \"{}\",\n",
            json_escape(&self.module_name)
        ));
        s.push_str(&format!(
            "  \"nir_hash_blake3\": \"{}\",\n",
            json_escape(&self.nir_hash_hex)
        ));
        s.push_str(&format!(
            "  \"compiler\": \"{}\",\n",
            json_escape(&self.compiler)
        ));
        s.push_str(&format!("  \"total_ms\": {:.2},\n", self.total_ms));
        s.push_str(&format!("  \"all_passed\": {},\n", self.all_passed()));
        s.push_str(&format!(
            "  \"passed_targets\": {},\n",
            self.passed_target_count()
        ));
        s.push_str(&format!("  \"total_targets\": {},\n", self.targets.len()));
        s.push_str(&format!(
            "  \"all_reproducible\": {},\n",
            self.all_reproducible()
        ));
        s.push_str(&format!(
            "  \"all_no_std_clean\": {},\n",
            self.all_no_std_clean()
        ));

        s.push_str("  \"targets\": [\n");
        for (idx, t) in self.targets.iter().enumerate() {
            s.push_str("    {\n");
            s.push_str(&format!(
                "      \"target\": \"{}\",\n",
                t.target.short_name()
            ));
            s.push_str(&format!(
                "      \"triple\": \"{}\",\n",
                json_escape(&t.triple)
            ));
            s.push_str(&format!(
                "      \"datalayout\": \"{}\",\n",
                json_escape(&t.datalayout)
            ));
            s.push_str(&format!(
                "      \"pointer_width_bits\": {},\n",
                t.pointer_width_bits
            ));
            s.push_str(&format!("      \"is_no_std\": {},\n", t.is_no_std));
            s.push_str(&format!("      \"format\": \"{}\",\n", t.format.name()));
            s.push_str(&format!("      \"arch\": \"{}\",\n", t.arch.name()));
            s.push_str(&format!("      \"machine_id\": {},\n", t.machine_id));
            s.push_str(&format!("      \"object_bytes\": {},\n", t.object_bytes));
            s.push_str(&format!("      \"text_bytes\": {},\n", t.text_bytes));
            s.push_str(&format!("      \"compile_ms\": {:.2},\n", t.compile_ms));
            s.push_str(&format!("      \"blake3\": \"{}\",\n", t.blake3_hex));
            s.push_str(&format!("      \"reproducible\": {},\n", t.reproducible));
            s.push_str(&format!("      \"has_eh_frame\": {},\n", t.has_eh_frame));
            s.push_str(&format!("      \"no_std_clean\": {},\n", t.no_std_clean));
            s.push_str(&format!(
                "      \"defined_symbol_count\": {},\n",
                t.defined_symbols.len()
            ));
            s.push_str(&format!(
                "      \"undefined_symbols\": [{}],\n",
                json_string_list(&t.undefined_symbols)
            ));
            s.push_str(&format!(
                "      \"forbidden_no_std_symbols\": [{}],\n",
                json_string_list(&t.forbidden_no_std_symbols)
            ));
            match t.asm_bytes {
                Some(b) => s.push_str(&format!("      \"asm_bytes\": {b},\n")),
                None => s.push_str("      \"asm_bytes\": null,\n"),
            }
            s.push_str(&format!("      \"passed\": {},\n", t.passed));
            match &t.error {
                Some(e) => s.push_str(&format!("      \"error\": \"{}\"\n", json_escape(e))),
                None => s.push_str("      \"error\": null\n"),
            }
            s.push_str(if idx + 1 < self.targets.len() {
                "    },\n"
            } else {
                "    }\n"
            });
        }
        s.push_str("  ],\n");

        s.push_str("  \"lto_results\": [\n");
        for (idx, l) in self.lto_results.iter().enumerate() {
            s.push_str("    {\n");
            s.push_str(&format!("      \"mode\": \"{}\",\n", l.mode.name()));
            s.push_str(&format!("      \"target\": \"{}\",\n", l.target.triple()));
            s.push_str(&format!("      \"bitcode_bytes\": {},\n", l.bitcode_bytes));
            s.push_str(&format!(
                "      \"bitcode_blake3\": \"{}\",\n",
                l.bitcode_blake3_hex
            ));
            s.push_str(&format!(
                "      \"has_module_block\": {},\n",
                l.has_module_block
            ));
            s.push_str(&format!(
                "      \"has_thinlto_summary\": {},\n",
                l.has_thinlto_summary
            ));
            s.push_str(&format!(
                "      \"has_full_lto_summary\": {},\n",
                l.has_full_lto_summary
            ));
            match l.linked_bytes {
                Some(b) => s.push_str(&format!("      \"linked_bytes\": {b},\n")),
                None => s.push_str("      \"linked_bytes\": null,\n"),
            }
            match &l.linked_blake3_hex {
                Some(h) => s.push_str(&format!("      \"linked_blake3\": \"{h}\",\n")),
                None => s.push_str("      \"linked_blake3\": null,\n"),
            }
            s.push_str(&format!("      \"compile_ms\": {:.2},\n", l.compile_ms));
            s.push_str(&format!("      \"passed\": {},\n", l.passed));
            match &l.error {
                Some(e) => s.push_str(&format!("      \"error\": \"{}\"\n", json_escape(e))),
                None => s.push_str("      \"error\": null\n"),
            }
            s.push_str(if idx + 1 < self.lto_results.len() {
                "    },\n"
            } else {
                "    }\n"
            });
        }
        s.push_str("  ],\n");

        match &self.pgo_result {
            Some(p) => {
                s.push_str("  \"pgo_result\": {\n");
                s.push_str(&format!("    \"mode\": \"{}\",\n", p.mode.name()));
                s.push_str(&format!("    \"target\": \"{}\",\n", p.target.triple()));
                s.push_str(&format!(
                    "    \"annotated_functions\": {},\n",
                    p.annotated_functions
                ));
                s.push_str(&format!(
                    "    \"annotated_branches\": {},\n",
                    p.annotated_branches
                ));
                s.push_str(&format!("    \"object_bytes\": {},\n", p.object_bytes));
                s.push_str(&format!("    \"blake3\": \"{}\",\n", p.blake3_hex));
                s.push_str(&format!("    \"compile_ms\": {:.2},\n", p.compile_ms));
                s.push_str(&format!("    \"passed\": {},\n", p.passed));
                match &p.error {
                    Some(e) => s.push_str(&format!("    \"error\": \"{}\"\n", json_escape(e))),
                    None => s.push_str("    \"error\": null\n"),
                }
                s.push_str("  }\n");
            }
            None => {
                s.push_str("  \"pgo_result\": null\n");
            }
        }
        s.push_str("}\n");
        s
    }

    /// Renders a human-readable GitHub-Flavored Markdown verification report.
    pub fn to_markdown(&self) -> String {
        let mut md = String::with_capacity(2048);
        md.push_str(&format!(
            "# Noesis Tier-1 Multi-Arch Verification Matrix: `{}`\n\n",
            self.module_name
        ));
        md.push_str(&format!("- **Compiler**: `{}`\n", self.compiler));
        md.push_str(&format!("- **NIR BLAKE3-256**: `{}`\n", self.nir_hash_hex));
        md.push_str(&format!(
            "- **Status**: {}/{} targets passed | Reproducible: `{}` | `no_std` clean: `{}` | Total: `{:.1} ms`\n\n",
            self.passed_target_count(),
            self.targets.len(),
            self.all_reproducible(),
            self.all_no_std_clean(),
            self.total_ms
        ));

        md.push_str("| Target Triple | Format | Arch (ID) | Obj B | `.text` B | Time (ms) | Repro | `no_std` | BLAKE3-256 (16) | Status |\n");
        md.push_str("|---|---|---|---:|---:|---:|:---:|:---:|---|:---:|\n");
        for t in &self.targets {
            let short_hash = &t.blake3_hex[..t.blake3_hex.len().min(16)];
            let nostd_cell = if t.is_no_std {
                if t.no_std_clean {
                    "CLEAN"
                } else {
                    "DIRTY"
                }
            } else {
                "hosted"
            };
            md.push_str(&format!(
                "| `{}` | {} | {} (`0x{:X}`) | {} | {} | {:.1} | {} | {} | `{}` | {} |\n",
                t.triple,
                t.format.name(),
                t.arch.name(),
                t.machine_id,
                t.object_bytes,
                t.text_bytes,
                t.compile_ms,
                if t.reproducible { "YES" } else { "NO" },
                nostd_cell,
                short_hash,
                if t.passed { "PASS" } else { "FAIL" }
            ));
        }

        if !self.lto_results.is_empty() {
            md.push_str("\n## LTO Verification\n\n");
            md.push_str("| LTO Mode | Target | Bitcode B | Thin Summary | Full Summary | Linked B | Time (ms) | Status |\n");
            md.push_str("|---|---|---:|:---:|:---:|---:|---:|:---:|\n");
            for l in &self.lto_results {
                let linked_str = l
                    .linked_bytes
                    .map_or_else(|| "-".to_string(), |b| b.to_string());
                md.push_str(&format!(
                    "| `{}` | `{}` | {} | {} | {} | {} | {:.1} | {} |\n",
                    l.mode.name(),
                    l.target.triple(),
                    l.bitcode_bytes,
                    if l.has_thinlto_summary { "YES" } else { "no" },
                    if l.has_full_lto_summary { "YES" } else { "no" },
                    linked_str,
                    l.compile_ms,
                    if l.passed { "PASS" } else { "FAIL" }
                ));
            }
        }

        if let Some(ref p) = self.pgo_result {
            md.push_str("\n## PGO Verification\n\n");
            md.push_str(&format!(
                "- Mode: `{}` | Target: `{}` | Annotated functions: `{}` | Annotated branches: `{}` | Object: `{} B` | Time: `{:.1} ms` | Status: `{}`\n",
                p.mode.name(),
                p.target.triple(),
                p.annotated_functions,
                p.annotated_branches,
                p.object_bytes,
                p.compile_ms,
                if p.passed { "PASS" } else { "FAIL" }
            ));
        }

        md
    }
}

/// Parses, formally verifies, lowers `.noe` source to NIR, and runs the full Tier-1 matrix.
pub fn run_tier1_matrix(src: &str, config: &MatrixConfig) -> Result<MatrixReport, MatrixError> {
    let nir = lower_verified_source_to_nir(src)?;
    run_tier1_matrix_nir(&nir, config)
}

/// Runs the Tier-1 cross-compilation, LTO, and PGO verification matrix on a [`NirModule`].
pub fn run_tier1_matrix_nir(
    module: &NirModule,
    config: &MatrixConfig,
) -> Result<MatrixReport, MatrixError> {
    let t_all = Instant::now();
    let compiler = detect_llvm_clang()?;
    let nir_hash_hex = module.structural_hash_hex();

    let mut target_entries = Vec::with_capacity(config.targets.len());
    for &target in &config.targets {
        target_entries.push(verify_single_target(module, target, config));
    }

    let host_target = Tier1Target::host();
    let mut lto_results = Vec::with_capacity(config.lto_modes.len());
    for &mode in &config.lto_modes {
        lto_results.push(verify_lto_mode(module, host_target, mode, config));
    }

    let pgo_result = config
        .pgo_profile
        .as_ref()
        .map(|prof| verify_pgo_build(module, host_target, prof, config));

    Ok(MatrixReport {
        module_name: config.module_name.clone(),
        nir_hash_hex,
        compiler,
        total_ms: t_all.elapsed().as_secs_f64() * 1000.0,
        targets: target_entries,
        lto_results,
        pgo_result,
    })
}

fn verify_single_target(
    module: &NirModule,
    target: Tier1Target,
    config: &MatrixConfig,
) -> TargetMatrixEntry {
    let fail_entry = |err_msg: String| TargetMatrixEntry {
        target,
        triple: target.triple().to_string(),
        datalayout: target.datalayout().to_string(),
        pointer_width_bits: target.pointer_width_bits(),
        is_no_std: target.is_no_std(),
        format: target.expected_binary_format(),
        arch: target.expected_arch(),
        machine_id: 0,
        object_bytes: 0,
        text_bytes: 0,
        compile_ms: 0.0,
        blake3_hex: String::new(),
        reproducible: false,
        has_eh_frame: false,
        defined_symbols: Vec::new(),
        undefined_symbols: Vec::new(),
        forbidden_no_std_symbols: Vec::new(),
        no_std_clean: false,
        asm_bytes: None,
        passed: false,
        error: Some(err_msg),
    };

    let retargeted = match emit_retargeted_llvm_ir(
        module,
        target,
        &config.symbol_prefix,
        config.run_nir_opt,
        false,
    ) {
        Ok(r) => r,
        Err(e) => return fail_entry(e.to_string()),
    };

    let obj_opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Object)
        .with_opt_level(config.opt_level)
        .with_symbol_prefix(&config.symbol_prefix)
        .with_reproducible(true);

    let obj1_path = unique_temp_path(target.short_name(), target.object_extension());
    let _g1 = TempPathGuard::new(obj1_path.clone());
    let art1 = match compile_target_artifact(
        &retargeted.llvm_ir,
        &obj_opts,
        retargeted.uses_libm,
        &obj1_path,
    ) {
        Ok(a) => a,
        Err(e) => return fail_entry(e.to_string()),
    };

    let insp = match inspect_object(&art1.bytes) {
        Ok(i) => i,
        Err(e) => return fail_entry(e.to_string()),
    };

    let reproducible = if config.verify_reproducibility {
        let obj2_path = unique_temp_path(
            &format!("{}_repro", target.short_name()),
            target.object_extension(),
        );
        let _g2 = TempPathGuard::new(obj2_path.clone());
        match compile_target_artifact(
            &retargeted.llvm_ir,
            &obj_opts,
            retargeted.uses_libm,
            &obj2_path,
        ) {
            Ok(art2) => art1.blake3_hex == art2.blake3_hex && art1.bytes == art2.bytes,
            Err(_) => false,
        }
    } else {
        true
    };

    let asm_bytes = if config.emit_asm {
        let asm_opts = CrossCompileOptions::for_target(target, ReleaseArtifactKind::Assembly)
            .with_opt_level(config.opt_level)
            .with_symbol_prefix(&config.symbol_prefix);
        let asm_path = unique_temp_path(target.short_name(), "s");
        let _ga = TempPathGuard::new(asm_path.clone());
        compile_target_artifact(
            &retargeted.llvm_ir,
            &asm_opts,
            retargeted.uses_libm,
            &asm_path,
        )
        .ok()
        .map(|a| a.bytes.len())
    } else {
        None
    };

    let mut errors = Vec::new();
    if insp.format != target.expected_binary_format() {
        errors.push(format!(
            "format mismatch: expected {}, got {}",
            target.expected_binary_format(),
            insp.format
        ));
    }
    if insp.arch != target.expected_arch() {
        errors.push(format!(
            "arch mismatch: expected {}, got {}",
            target.expected_arch(),
            insp.arch
        ));
    }
    if insp.machine_id != target.expected_machine_id() {
        errors.push(format!(
            "machine_id mismatch: expected {}, got {}",
            target.expected_machine_id(),
            insp.machine_id
        ));
    }
    if !reproducible {
        errors.push("repeated build BLAKE3-256 mismatch".to_string());
    }
    if target.is_no_std() && !insp.is_no_std_clean {
        errors.push(format!(
            "no_std hygiene violation: has_eh_frame={}, forbidden={:?}",
            insp.has_eh_frame, insp.forbidden_no_std_symbols
        ));
    }

    let passed = errors.is_empty();
    TargetMatrixEntry {
        target,
        triple: target.triple().to_string(),
        datalayout: target.datalayout().to_string(),
        pointer_width_bits: target.pointer_width_bits(),
        is_no_std: target.is_no_std(),
        format: insp.format,
        arch: insp.arch,
        machine_id: insp.machine_id,
        object_bytes: insp.file_size,
        text_bytes: insp.text_size_bytes,
        compile_ms: art1.compile_ms,
        blake3_hex: art1.blake3_hex,
        reproducible,
        has_eh_frame: insp.has_eh_frame,
        defined_symbols: insp.defined_symbols,
        undefined_symbols: insp.undefined_symbols,
        forbidden_no_std_symbols: insp.forbidden_no_std_symbols,
        no_std_clean: insp.is_no_std_clean,
        asm_bytes,
        passed,
        error: if errors.is_empty() {
            None
        } else {
            Some(errors.join("; "))
        },
    }
}

fn verify_lto_mode(
    module: &NirModule,
    target: Tier1Target,
    mode: LtoMode,
    config: &MatrixConfig,
) -> LtoMatrixEntry {
    let fail = |msg: String| LtoMatrixEntry {
        mode,
        target,
        bitcode_bytes: 0,
        bitcode_blake3_hex: String::new(),
        has_module_block: false,
        has_thinlto_summary: false,
        has_full_lto_summary: false,
        linked_bytes: None,
        linked_blake3_hex: None,
        compile_ms: 0.0,
        passed: false,
        error: Some(msg),
    };

    let unit = match LtoModuleInput::from_nir(
        &config.module_name,
        module,
        target,
        &config.symbol_prefix,
        config.run_nir_opt,
    ) {
        Ok(u) => u,
        Err(e) => return fail(e.to_string()),
    };

    // Emit & verify standalone bitcode unit.
    let bc_path = unique_temp_path(&format!("mat_lto_{}", mode.name()), "bc");
    let _g_bc = TempPathGuard::new(bc_path.clone());
    let bc_rep = match compile_bitcode_unit(&unit, mode, target, config.opt_level, &bc_path) {
        Ok(r) => r,
        Err(e) => return fail(e.to_string()),
    };

    // Also link into a native host `.so` via LTO pipeline.
    let so_path = unique_temp_path(&format!("mat_lto_{}", mode.name()), "so");
    let _g_so = TempPathGuard::new(so_path.clone());
    match build_lto_pipeline(
        &[unit],
        mode,
        target,
        LtoLinkKind::SharedLib,
        config.opt_level,
        &so_path,
    ) {
        Ok(res) => LtoMatrixEntry {
            mode,
            target,
            bitcode_bytes: bc_rep.bytes.len(),
            bitcode_blake3_hex: bc_rep.blake3_hex,
            has_module_block: bc_rep.inspection.has_module_block,
            has_thinlto_summary: bc_rep.inspection.has_thinlto_summary,
            has_full_lto_summary: bc_rep.inspection.has_full_lto_summary,
            linked_bytes: Some(res.linked_bytes),
            linked_blake3_hex: Some(res.linked_blake3_hex),
            compile_ms: res.total_compile_ms + res.link_ms,
            passed: true,
            error: None,
        },
        Err(e) => fail(e.to_string()),
    }
}

fn verify_pgo_build(
    module: &NirModule,
    target: Tier1Target,
    profile: &ExecutionProfile,
    config: &MatrixConfig,
) -> PgoMatrixEntry {
    let pgo_cfg = PgoCompileConfig::use_ir_profile(profile.clone());
    let obj_path = unique_temp_path("mat_pgo", target.object_extension());
    let _g = TempPathGuard::new(obj_path.clone());
    match compile_with_pgo(
        module,
        target,
        ReleaseArtifactKind::Object,
        &config.symbol_prefix,
        &pgo_cfg,
        &obj_path,
    ) {
        Ok(res) => {
            let (af, ab) = res.injection.as_ref().map_or((0, 0), |inj| {
                (inj.annotated_functions, inj.annotated_branches)
            });
            PgoMatrixEntry {
                mode: PgoMode::Use,
                target,
                annotated_functions: af,
                annotated_branches: ab,
                object_bytes: res.artifact.bytes.len(),
                blake3_hex: res.artifact.blake3_hex,
                compile_ms: res.artifact.compile_ms,
                passed: true,
                error: None,
            }
        }
        Err(e) => PgoMatrixEntry {
            mode: PgoMode::Use,
            target,
            annotated_functions: 0,
            annotated_branches: 0,
            object_bytes: 0,
            blake3_hex: String::new(),
            compile_ms: 0.0,
            passed: false,
            error: Some(e.to_string()),
        },
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_string_list(items: &[String]) -> String {
    items
        .iter()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .collect::<Vec<_>>()
        .join(", ")
}
