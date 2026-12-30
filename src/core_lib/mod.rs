//! `noesis::core` — Embedded Zero-`unsafe`, `no_std`-Compatible Standard Library.
//!
//! Provides 9 formally proven `!N2` core modules embedded directly in the compiler
//! via `include_str!`:
//! - [`core::arena_vec`](CORE_ARENA_VEC_SRC) — Arena-backed typed dynamic vector (`push`/`pop`/`get`/`set`/`sum`/`reverse`/`binary_search`)
//! - [`core::swisstable`](CORE_SWISSTABLE_SRC) — SWAR8 open-addressing hash table (`guard_pow2`, single & batch insert/lookup)
//! - [`core::btree`](CORE_BTREE_SRC) — Cache-aligned sorted B-Tree node search/insert/split, range queries & 2-level block search
//! - [`core::sort`](CORE_SORT_SRC) — In-place adaptive hybrid quicksort, branchless sorting networks & `is_sorted` verifier
//! - [`core::json_tape`](CORE_JSON_TAPE_SRC) — Zero-copy RFC 8259 JSON structural tape indexer, token counter & checked scanner
//! - [`core::lz4`](CORE_LZ4_SRC) — Zero-`unsafe` LZ4 block compressor & decompressor with `res<usize, u32>` error handling
//! - [`core::blake3`](CORE_BLAKE3_SRC) — Official BLAKE3-256 single-chunk compression & hashing
//! - [`core::utf8`](CORE_UTF8_SRC) — RFC 3629 UTF-8 validator, SWAR ASCII prefix scanner & SIMD codepoint counter
//! - [`core::q8_tensor`](CORE_Q8_TENSOR_SRC) — `@Q8` quantized dot-product, batch similarity rerank, dequantize, ReLU & arg-max
//!
//! Every module is written 100% in canonical `!N2` with **0 `unsafe`**, **0 `trusted`**,
//! **0 runtime bounds checks**, **0 libc/libm dependencies**, and compiles natively both to
//! host shared libraries (`.so`) and freestanding bare-metal `no_std` ELF objects
//! (`TargetSpec::no_std_x86_64()`, `CrateType::Obj`).

use std::collections::BTreeMap;
use std::path::Path;

use crate::nir::{
    compile_nir_llvm, emit_llvm_ir_detailed, lower_n2_module, optimize_nir_module, CrateType,
    LlvmBuildOptions, LlvmBuildOutput, NirModule, OptConfig, OptReport, TargetSpec,
};
use crate::sys::frontend::{enforce_app_iron_law, FrontendError, MemoryModuleLoader, ModuleLoader};
use crate::sys::{parse_sys_noe, verify_sys_module, ProofCertificate, SysModule};

/// Embedded canonical `!N2` source for `core::arena_vec`.
pub const CORE_ARENA_VEC_SRC: &str = include_str!("../../stdlib/core/arena_vec.noe");
/// Embedded canonical `!N2` source for `core::swisstable`.
pub const CORE_SWISSTABLE_SRC: &str = include_str!("../../stdlib/core/swisstable.noe");
/// Embedded canonical `!N2` source for `core::btree`.
pub const CORE_BTREE_SRC: &str = include_str!("../../stdlib/core/btree.noe");
/// Embedded canonical `!N2` source for `core::sort`.
pub const CORE_SORT_SRC: &str = include_str!("../../stdlib/core/sort.noe");
/// Embedded canonical `!N2` source for `core::json_tape`.
pub const CORE_JSON_TAPE_SRC: &str = include_str!("../../stdlib/core/json_tape.noe");
/// Embedded canonical `!N2` source for `core::lz4`.
pub const CORE_LZ4_SRC: &str = include_str!("../../stdlib/core/lz4.noe");
/// Embedded canonical `!N2` source for `core::blake3`.
pub const CORE_BLAKE3_SRC: &str = include_str!("../../stdlib/core/blake3.noe");
/// Embedded canonical `!N2` source for `core::utf8`.
pub const CORE_UTF8_SRC: &str = include_str!("../../stdlib/core/utf8.noe");
/// Embedded canonical `!N2` source for `core::q8_tensor`.
pub const CORE_Q8_TENSOR_SRC: &str = include_str!("../../stdlib/core/q8_tensor.noe");

/// Metadata and embedded canonical `!N2` source for a single `noesis::core` module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreModuleInfo {
    /// Short module name (e.g. `"arena_vec"`, `"blake3"`, `"utf8"`).
    pub name: &'static str,
    /// Canonical Noesis module path for `use` imports (e.g. `"core::blake3"`).
    pub module_path: &'static str,
    /// Repository-relative `.noe` file path (e.g. `"stdlib/core/blake3.noe"`).
    pub file_path: &'static str,
    /// Concise description of the module's capabilities.
    pub summary: &'static str,
    /// Publicly exported `!N2` function symbols exposed to multi-file `use core::<mod> <sym>`.
    pub exports: &'static [&'static str],
    /// Embedded canonical `!N2` source (`include_str!`).
    pub source: &'static str,
}

impl CoreModuleInfo {
    /// Enforces the 0-`unsafe` / 0-`trusted` iron law, parses canonical `!N2`,
    /// and formally proves memory/bounds/alias safety via [`verify_sys_module`].
    pub fn parse_and_verify(&self) -> Result<(SysModule, ProofCertificate), String> {
        enforce_app_iron_law(self.module_path, self.source)
            .map_err(|e| format!("{}: iron-law check failed: {e}", self.module_path))?;
        let sys_mod = parse_sys_noe(self.source)
            .map_err(|e| format!("{}: parse failed: {e}", self.module_path))?;
        let cert = verify_sys_module(&sys_mod)
            .map_err(|e| format!("{}: verification failed: {e}", self.module_path))?;
        Ok((sys_mod, cert))
    }

    /// Parses, verifies, lowers to unified [`NirModule`], and runs [`optimize_nir_module`].
    pub fn lower_to_optimized_nir(&self) -> Result<(NirModule, OptReport), String> {
        let (sys_mod, _) = self.parse_and_verify()?;
        let nir = lower_n2_module(&sys_mod)
            .map_err(|e| format!("{}: NIR lowering failed: {e}", self.module_path))?;
        optimize_nir_module(&nir, &OptConfig::default())
            .map_err(|e| format!("{}: NIR optimization failed: {e}", self.module_path))
    }

    /// Renders this module with explicit `pub fn` visibility annotations on [`Self::exports`]
    /// for multi-file `!N2` frontend module resolution (`use core::<name> <symbol>`).
    ///
    /// Internal helper functions not listed in [`Self::exports`] remain module-private.
    pub fn frontend_module_source(&self) -> String {
        let mut out = String::with_capacity(self.source.len() + self.exports.len() * 4);
        for line in self.source.lines() {
            if let Some(rest) = line.strip_prefix("fn ") {
                if let Some(fn_name) = rest.split_whitespace().next() {
                    if self.exports.contains(&fn_name) {
                        out.push_str("pub ");
                    }
                }
            }
            out.push_str(line);
            out.push('\n');
        }
        out
    }
}

/// Static registry of all 9 embedded `noesis::core` standard library modules.
const CORE_MODULES: &[CoreModuleInfo] = &[
    CoreModuleInfo {
        name: "arena_vec",
        module_path: "core::arena_vec",
        file_path: "stdlib/core/arena_vec.noe",
        summary: "Arena-backed typed dynamic vector with push, pop, get, set, sum, reverse & binary_search",
        exports: &[
            "arena_vec_init",
            "arena_vec_len",
            "arena_vec_push",
            "arena_vec_pop",
            "arena_vec_get",
            "arena_vec_set",
            "arena_vec_sum",
            "arena_vec_reverse",
            "arena_vec_binary_search",
            "arena_vec_build_reversed",
        ],
        source: CORE_ARENA_VEC_SRC,
    },
    CoreModuleInfo {
        name: "swisstable",
        module_path: "core::swisstable",
        file_path: "stdlib/core/swisstable.noe",
        summary: "SWAR8 open-addressing hash table with guard_pow2, single & batch insert/lookup",
        exports: &[
            "swisstable_insert",
            "swisstable_lookup",
            "swisstable_contains",
            "swisstable_insert_batch",
            "swisstable_lookup_batch",
        ],
        source: CORE_SWISSTABLE_SRC,
    },
    CoreModuleInfo {
        name: "btree",
        module_path: "core::btree",
        file_path: "stdlib/core/btree.noe",
        summary: "Cache-aligned sorted B-Tree node search/insert/split, range queries & 2-level block search",
        exports: &[
            "btree_node_search",
            "btree_node_upper_bound",
            "btree_node_lookup",
            "btree_node_insert",
            "btree_node_split",
            "btree_range_count",
            "btree_range_sum",
            "btree_block_search_2level",
            "btree_batch_lower_bound",
        ],
        source: CORE_BTREE_SRC,
    },
    CoreModuleInfo {
        name: "sort",
        module_path: "core::sort",
        file_path: "stdlib/core/sort.noe",
        summary: "In-place adaptive hybrid quicksort, branchless sorting networks & is_sorted verifier",
        exports: &["is_sorted", "sort_le16", "sort_u64"],
        source: CORE_SORT_SRC,
    },
    CoreModuleInfo {
        name: "json_tape",
        module_path: "core::json_tape",
        file_path: "stdlib/core/json_tape.noe",
        summary: "Zero-copy RFC 8259 JSON structural tape indexer, token counter & checked scanner",
        exports: &[
            "json_structural_index",
            "json_structural_count",
            "json_tape_scan_checked",
        ],
        source: CORE_JSON_TAPE_SRC,
    },
    CoreModuleInfo {
        name: "lz4",
        module_path: "core::lz4",
        file_path: "stdlib/core/lz4.noe",
        summary: "Zero-unsafe LZ4 block compressor & decompressor with lossless roundtrip safety",
        exports: &[
            "lz4_max_compressed_size",
            "lz4_compress_block",
            "lz4_decompress_block",
        ],
        source: CORE_LZ4_SRC,
    },
    CoreModuleInfo {
        name: "blake3",
        module_path: "core::blake3",
        file_path: "stdlib/core/blake3.noe",
        summary: "Official BLAKE3-256 single-chunk compression & hashing",
        exports: &["blake3_compress", "blake3_hash_short"],
        source: CORE_BLAKE3_SRC,
    },
    CoreModuleInfo {
        name: "utf8",
        module_path: "core::utf8",
        file_path: "stdlib/core/utf8.noe",
        summary: "RFC 3629 UTF-8 validator, SWAR ASCII prefix scanner & SIMD codepoint counter",
        exports: &[
            "utf8_is_ascii",
            "utf8_ascii_prefix_len",
            "utf8_validate",
            "utf8_count_codepoints",
        ],
        source: CORE_UTF8_SRC,
    },
    CoreModuleInfo {
        name: "q8_tensor",
        module_path: "core::q8_tensor",
        file_path: "stdlib/core/q8_tensor.noe",
        summary: "@Q8 quantized dot-product, batch similarity rerank, dequantize, ReLU & arg-max",
        exports: &[
            "q8_dot_f32",
            "q8_batch_rerank",
            "q8_dequantize",
            "q8_dequantize_relu",
            "tensor_relu_inplace",
            "tensor_argmax_f32",
            "q8_batch_rerank_argmax",
            "q8_matvec_relu",
        ],
        source: CORE_Q8_TENSOR_SRC,
    },
];

/// Returns metadata and embedded source for all 9 `noesis::core` modules.
pub fn core_modules() -> &'static [CoreModuleInfo] {
    CORE_MODULES
}

/// Looks up an embedded `noesis::core` module by short name (e.g. `"blake3"`)
/// or canonical module path (e.g. `"core::blake3"`).
pub fn get_core_module(name: &str) -> Option<&'static CoreModuleInfo> {
    let trimmed = name.trim();
    CORE_MODULES
        .iter()
        .find(|m| m.name == trimmed || m.module_path == trimmed)
}

/// Formal verification & NIR audit certificate for a single `noesis::core` module.
#[derive(Debug, Clone)]
pub struct CoreModuleVerification {
    pub name: &'static str,
    pub module_path: &'static str,
    pub function_count: usize,
    pub eliminated_bounds_checks: usize,
    pub certificate: ProofCertificate,
    pub opt_report: OptReport,
    pub blake3_hex: String,
}

/// Aggregate formal verification report across all 9 `noesis::core` modules.
#[derive(Debug, Clone)]
pub struct CoreLibraryReport {
    pub modules: Vec<CoreModuleVerification>,
    pub total_functions: usize,
    pub total_eliminated_bounds_checks: usize,
}

/// Verifies a single `noesis::core` module end-to-end:
/// 1. Iron-law check (0 `unsafe`, 0 `trusted`),
/// 2. `parse_sys_noe` + `verify_sys_module` (with positive eliminated bounds checks),
/// 3. `lower_n2_module` + `optimize_nir_module`,
/// 4. Freestanding `no_std` LLVM IR emission check (0 libc allocs, 0 libm calls).
pub fn verify_core_module(name: &str) -> Result<CoreModuleVerification, String> {
    let info =
        get_core_module(name).ok_or_else(|| format!("unknown core stdlib module `{name}`"))?;
    let (sys_mod, cert) = info.parse_and_verify()?;
    let eliminated = cert.total_eliminated_bounds_checks();
    if eliminated == 0 {
        return Err(format!(
            "{}: expected positive statically eliminated bounds checks, got 0",
            info.module_path
        ));
    }

    // Ensure every declared public export actually exists in the verified SysModule.
    for &exp in info.exports {
        if !sys_mod.functions.iter().any(|f| f.name == exp) {
            return Err(format!(
                "{}: declared export `{exp}` not found in parsed module",
                info.module_path
            ));
        }
    }

    let nir = lower_n2_module(&sys_mod)
        .map_err(|e| format!("{}: NIR lowering failed: {e}", info.module_path))?;
    let (opt_nir, opt_report) = optimize_nir_module(&nir, &OptConfig::default())
        .map_err(|e| format!("{}: NIR optimization failed: {e}", info.module_path))?;
    let blake3_hex = opt_nir.structural_hash_hex();

    // Verify true freestanding `no_std` LLVM IR purity (0 libc allocs, 0 libm calls).
    let no_std_opts = LlvmBuildOptions {
        target: TargetSpec::no_std_x86_64(),
        crate_type: CrateType::Obj,
        run_nir_opt: false,
        ..LlvmBuildOptions::default()
    };
    let emitted = emit_llvm_ir_detailed(&opt_nir, &no_std_opts)
        .map_err(|e| format!("{}: no_std LLVM IR emission failed: {e}", info.module_path))?;
    if emitted.uses_libc_alloc {
        return Err(format!(
            "{}: no_std violation — module depends on libc allocation",
            info.module_path
        ));
    }
    if emitted.uses_libm {
        return Err(format!(
            "{}: no_std violation — module depends on external libm",
            info.module_path
        ));
    }

    Ok(CoreModuleVerification {
        name: info.name,
        module_path: info.module_path,
        function_count: sys_mod.functions.len(),
        eliminated_bounds_checks: eliminated,
        certificate: cert,
        opt_report,
        blake3_hex,
    })
}

/// Formally verifies all 9 embedded `noesis::core` modules and returns an aggregate report.
pub fn verify_all_core_modules() -> Result<CoreLibraryReport, String> {
    let mut modules = Vec::with_capacity(CORE_MODULES.len());
    let mut total_functions = 0usize;
    let mut total_eliminated_bounds_checks = 0usize;

    for info in CORE_MODULES {
        let verified = verify_core_module(info.name)?;
        total_functions += verified.function_count;
        total_eliminated_bounds_checks += verified.eliminated_bounds_checks;
        modules.push(verified);
    }

    Ok(CoreLibraryReport {
        modules,
        total_functions,
        total_eliminated_bounds_checks,
    })
}

/// Compiles a named `noesis::core` module through the full verified pipeline:
/// `parse_sys_noe` -> `verify_sys_module` -> `lower_n2_module` -> `optimize_nir_module` -> `compile_nir_llvm`.
pub fn compile_core_module_llvm(
    name: &str,
    options: &LlvmBuildOptions,
    out_path: &Path,
) -> Result<LlvmBuildOutput, String> {
    let info =
        get_core_module(name).ok_or_else(|| format!("unknown core stdlib module `{name}`"))?;
    let (sys_mod, _cert) = info.parse_and_verify()?;
    let nir = lower_n2_module(&sys_mod)
        .map_err(|e| format!("{}: NIR lowering failed: {e}", info.module_path))?;

    if options.run_nir_opt {
        compile_nir_llvm(&nir, options, out_path)
            .map_err(|e| format!("{}: LLVM compilation failed: {e}", info.module_path))
    } else {
        let (opt_nir, opt_report) = optimize_nir_module(&nir, &options.opt_config)
            .map_err(|e| format!("{}: NIR optimization failed: {e}", info.module_path))?;
        let mut output = compile_nir_llvm(&opt_nir, options, out_path)
            .map_err(|e| format!("{}: LLVM compilation failed: {e}", info.module_path))?;
        if output.opt_report.is_none() {
            output.opt_report = Some(opt_report);
        }
        Ok(output)
    }
}

/// Compiles a named `noesis::core` module into a bare-metal freestanding `no_std`
/// x86-64 ELF object file (`TargetSpec::no_std_x86_64()`, `CrateType::Obj`),
/// asserting zero libc allocation references in the emitted LLVM IR.
pub fn compile_core_module_no_std_obj(
    name: &str,
    out_path: &Path,
) -> Result<LlvmBuildOutput, String> {
    let info =
        get_core_module(name).ok_or_else(|| format!("unknown core stdlib module `{name}`"))?;
    let options = LlvmBuildOptions {
        target: TargetSpec::no_std_x86_64(),
        crate_type: CrateType::Obj,
        ..LlvmBuildOptions::default()
    };
    let output = compile_core_module_llvm(info.name, &options, out_path)?;
    if output.llvm_ir.contains("@calloc")
        || output.llvm_ir.contains("@free")
        || output.llvm_ir.contains("@posix_memalign")
    {
        return Err(format!(
            "{}: freestanding no_std object unexpectedly references libc allocator",
            info.module_path
        ));
    }
    Ok(output)
}

/// Multi-file [`ModuleLoader`] serving all 9 embedded `core::*` standard library modules
/// (e.g. `use core::blake3 blake3_hash_short`, `use core::utf8 utf8_validate`),
/// composable with user modules stored in a [`MemoryModuleLoader`].
#[derive(Debug, Clone, Default)]
pub struct CoreModuleLoader {
    overlay: MemoryModuleLoader,
    overlay_entries: BTreeMap<String, String>,
}

impl CoreModuleLoader {
    /// Creates a new loader providing all 9 `core::*` standard library modules.
    pub fn new() -> Self {
        Self {
            overlay: MemoryModuleLoader::new(),
            overlay_entries: BTreeMap::new(),
        }
    }

    /// Creates a loader combining user modules from `overlay` with the built-in `core::*` stdlib.
    /// Modules in `overlay` take precedence if a path exists in both.
    pub fn with_overlay(overlay: MemoryModuleLoader) -> Self {
        Self {
            overlay,
            overlay_entries: BTreeMap::new(),
        }
    }

    /// Inserts a user module into the loader's overlay [`MemoryModuleLoader`].
    pub fn insert(&mut self, mod_path: impl Into<String>, src: impl Into<String>) {
        let k = mod_path.into();
        let v = src.into();
        self.overlay.insert(k.clone(), v.clone());
        self.overlay_entries.insert(k, v);
    }

    /// Builder-style helper to add a user module to this loader's overlay.
    pub fn with_module(mut self, mod_path: impl Into<String>, src: impl Into<String>) -> Self {
        self.insert(mod_path, src);
        self
    }

    /// Registers all 9 `core::*` standard library modules into an existing [`MemoryModuleLoader`].
    pub fn register_into(loader: &mut MemoryModuleLoader) {
        for info in CORE_MODULES {
            loader.insert(info.module_path, info.frontend_module_source());
        }
    }

    /// Materializes a standalone [`MemoryModuleLoader`] pre-populated with all 9 `core::*`
    /// modules plus any user modules inserted via [`Self::insert`] / [`Self::with_module`].
    pub fn to_memory_loader(&self) -> MemoryModuleLoader {
        let mut loader = MemoryModuleLoader::new();
        Self::register_into(&mut loader);
        for (k, v) in &self.overlay_entries {
            loader.insert(k.clone(), v.clone());
        }
        loader
    }
}

impl ModuleLoader for CoreModuleLoader {
    fn load_module(&self, mod_path: &str) -> Result<String, FrontendError> {
        if let Ok(src) = self.overlay.load_module(mod_path) {
            return Ok(src);
        }
        if let Some(info) = CORE_MODULES.iter().find(|m| m.module_path == mod_path) {
            return Ok(info.frontend_module_source());
        }
        // Delegate to `overlay.load_module` so invalid paths and ModuleNotFound errors match
        // `MemoryModuleLoader` diagnostics verbatim.
        self.overlay.load_module(mod_path)
    }
}
