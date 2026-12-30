//! Developer Productivity & Production Observability Suite (`M7/PR-5`, Issue #49).
//!
//! Zero external Cargo dependencies:
//! - [`dwarf_pdb`]: Real LLVM 18 DWARF v5 debug metadata injection (`!DICompileUnit`,
//!   `!DIFile`, `!DISubprogram`, `!DILocation`), native ELF64 `.debug_info`/`.debug_line`
//!   compilation & verification, Linux `perf` `/tmp/perf-<pid>.map` JIT symbol maps,
//!   Brendan Gregg folded & SVG Flamegraphs, and Windows CodeView/PDB MSF 7.00
//!   (`CV_SIGNATURE_C13`) generator + roundtrip verifier.
//! - [`test_runner`]: Native parallel `noesis test` runner discovering `@test` / `test_*`
//!   functions across `.noe` modules, verifying 0-`unsafe` safety via [`crate::sys::verify_sys_module`],
//!   executing via Tier-1 [`crate::jit::JitModule`] across [`crate::parallel::WorkStealingPool`],
//!   supporting scalar property tests & contracts, and emitting human & RFC 8259 JSON reports.
//! - [`bench_harness`]: Native statistical `noesis bench` harness supporting Tier-1 JIT &
//!   Tier-2 LLVM `.so` execution, min/mean/median(P50)/P95/P99/stddev/ops_per_sec metrics,
//!   RFC 8259 JSON baseline save/load, and colored/structured regression diff reports.
//! - [`fmt`]: Canonical deterministic `noesis fmt` normalizer for `!N2` & `!N1` sources
//!   guaranteeing strict idempotence (`fmt(fmt(x)) == fmt(x)`), comment preservation,
//!   and exact BLAKE3 `NirModule::structural_hash_hex()` stability.

pub mod bench_harness;
pub mod dwarf_pdb;
pub mod fmt;
pub mod test_runner;

pub use bench_harness::{
    baseline_from_json, baseline_to_json, bench_closure, bench_jit_function, bench_source_suite,
    compare_against_baseline, compute_stats, discover_bench_functions, load_baseline,
    save_baseline, BenchBackend, BenchBaseline, BenchConfig, BenchDiffEntry, BenchError,
    BenchResult, BenchStats, BenchSuiteReport, DiffVerdict, RegressionReport,
};
pub use dwarf_pdb::{
    collect_jit_perf_symbols, compile_noe_with_dwarf, emit_codeview_c13_stream,
    emit_folded_flamegraph, emit_pdb_msf_700, emit_perf_jit_map, emit_perf_jit_map_with_source,
    emit_rsds_debug_directory, inject_dwarf_v5_metadata, parse_codeview_c13_stream,
    parse_elf64_sections, parse_pdb_msf_700, parse_perf_jit_map, render_debug_lens_view,
    render_svg_flamegraph, run_readelf_decodedline, verify_elf64_dwarf_sections,
    write_perf_jit_map, DebugLineMapping, DwarfAnnotatedIr, DwarfBuildOptions, DwarfBuildOutput,
    DwarfElfVerification, DwarfError, ElfSectionInfo, FlameSample, FlamegraphProfile,
    FunctionLineInfo, NoeSourceMap, ParsedPdbInfo, ParsedPdbLine, ParsedPdbProc, PdbArtifact,
    PdbBuildInput, PdbFunctionSymbol, PdbSourceLine, PerfJitSymbol, SourceStmtLine,
    CHKSUM_TYPE_SHA256, CV_LINES_HAVE_COLUMNS, CV_SIGNATURE_C13, DEBUG_S_FILECHKSMS, DEBUG_S_LINES,
    DEBUG_S_STRINGTABLE, DEBUG_S_SYMBOLS, IMAGE_FILE_MACHINE_AMD64, PDB_BLOCK_SIZE,
    PDB_INFO_VERSION_VC70, PDB_MSF_700_MAGIC, RSDS_SIGNATURE, S_END, S_GPROC32,
};
pub use fmt::{
    check_formatted, format_file, format_n1, format_n2, format_noe, verify_hash_stability,
    FmtCheckResult, FmtError, FmtFileResult,
};
pub use test_runner::{
    discover_noe_files, discover_test_functions, evaluate_test_return, run_tests_from_modules,
    run_tests_from_source, run_tests_in_paths, DiscoveredTest, TestCaseResult, TestModuleInput,
    TestRunnerConfig, TestRunnerError, TestStatus, TestSuiteReport,
};
