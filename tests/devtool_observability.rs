//! Comprehensive Integration & Verification Suite for `M7/PR-5` (Issue #49):
//! - Real DWARF v5 LLVM 18 debug metadata + native ELF `.debug_info`/`.debug_line` verification
//! - Linux `perf` `/tmp/perf-<pid>.map` JIT maps + Folded & SVG Flamegraphs
//! - Windows PDB MSF 7.00 & CodeView `CV_SIGNATURE_C13` roundtrip verification
//! - Parallel `noesis test` runner (`WorkStealingPool` + Tier-1 `JitModule` + JSON + property tests)
//! - Statistical `noesis bench` harness (Tier-1 JIT & Tier-2 LLVM `.so`, JSON baselines, regression diffs)
//! - Canonical `noesis fmt` normalizer (idempotence + 100% BLAKE3 structural hash stability across
//!   ALL 4 `examples/sys/*.noe` and ALL 9 `stdlib/core/*.noe` modules + `!N1` capsules)

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::jit::{JitArg, JitModule};
use noesis::mcp::json::parse_json;
use noesis::nir::llvm::{emit_llvm_ir_detailed, CrateType, LlvmBuildOptions, TargetSpec};
use noesis::nir::lower_source_to_nir;
use noesis::parser::parse_noe;
use noesis::sys::{parse_sys_noe, verify_sys_module};
use noesis::workspace_tools::{
    baseline_from_json, baseline_to_json, bench_jit_function, bench_source_suite, check_formatted,
    collect_jit_perf_symbols, compare_against_baseline, compile_noe_with_dwarf, compute_stats,
    emit_folded_flamegraph, emit_pdb_msf_700, emit_perf_jit_map, emit_perf_jit_map_with_source,
    emit_rsds_debug_directory, format_file, format_noe, inject_dwarf_v5_metadata, load_baseline,
    parse_codeview_c13_stream, parse_elf64_sections, parse_pdb_msf_700, parse_perf_jit_map,
    render_debug_lens_view, render_svg_flamegraph, run_readelf_decodedline, run_tests_from_source,
    run_tests_in_paths, save_baseline, verify_hash_stability, write_perf_jit_map, BenchBackend,
    BenchConfig, BenchResult, BenchStats, BenchSuiteReport, DiffVerdict, DwarfBuildOptions,
    FlameSample, FlamegraphProfile, NoeSourceMap, PdbBuildInput, TestRunnerConfig, TestStatus,
    CV_SIGNATURE_C13, IMAGE_FILE_MACHINE_AMD64, PDB_BLOCK_SIZE, PDB_INFO_VERSION_VC70,
    PDB_MSF_700_MAGIC, RSDS_SIGNATURE,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = if ext.is_empty() {
        format!("noesis_m7_devtool_{tag}_{pid}_{seq}")
    } else {
        format!("noesis_m7_devtool_{tag}_{pid}_{seq}.{ext}")
    };
    std::env::temp_dir().join(name)
}

fn repo_file(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

// ===========================================================================
// 1. DWARF v5 LLVM 18 Metadata & REAL ELF `.debug_info`/`.debug_line` Tests
// ===========================================================================

#[test]
fn test_dwarf_v5_metadata_injection_systems_kernels() {
    let src_path = repo_file("examples/sys/systems_kernels.noe");
    let src = fs::read_to_string(&src_path).expect("read systems_kernels.noe");
    let nir = lower_source_to_nir(&src).expect("lower systems_kernels.noe");
    let emitted = emit_llvm_ir_detailed(&nir, &LlvmBuildOptions::default()).expect("emit LLVM IR");

    let annotated = inject_dwarf_v5_metadata(&emitted.llvm_ir, &src, &src_path, "noesis", true)
        .expect("inject DWARF v5 metadata");

    assert_eq!(annotated.dwarf_version, 5);
    assert!(annotated.llvm_ir.contains("!llvm.dbg.cu = !{"));
    assert!(annotated.llvm_ir.contains("!DICompileUnit("));
    assert!(annotated
        .llvm_ir
        .contains("!DIFile(filename: \"systems_kernels.noe\""));
    assert!(annotated.llvm_ir.contains("!\"Dwarf Version\", i32 5"));
    assert!(annotated.llvm_ir.contains("!\"Debug Info Version\", i32 3"));
    assert!(annotated.llvm_ir.contains("!DISubprogram("));
    assert!(annotated.llvm_ir.contains("!DILocation(line:"));
    assert_eq!(annotated.subprogram_ids.len(), 6);
    assert!(annotated
        .subprogram_ids
        .contains_key("noesis_soa_tick_filter"));
    assert!(annotated
        .subprogram_ids
        .contains_key("noesis_json_delim_scan"));
    assert!(annotated
        .subprogram_ids
        .contains_key("noesis_q8_batch_rerank"));
    assert!(annotated
        .subprogram_ids
        .contains_key("noesis_branchless_lower_bound_batch"));
    assert!(annotated.location_count > 10);
    assert!(!annotated.mappings.is_empty());

    // Verify exact 1-based declaration line of `soa_tick_filter` (line 5 in systems_kernels.noe).
    assert!(annotated
        .llvm_ir
        .contains("name: \"soa_tick_filter\", linkageName: \"noesis_soa_tick_filter\""));
    assert!(annotated.llvm_ir.contains("line: 5,"));

    let lens = render_debug_lens_view(&annotated);
    assert!(lens.contains("systems_kernels.noe"));
    assert!(lens.contains("DWARF v5"));
    assert!(lens.contains("@noesis_soa_tick_filter"));
}

#[test]
fn test_dwarf_v5_real_elf_obj_systems_kernels() {
    let src_path = repo_file("examples/sys/systems_kernels.noe");
    let src = fs::read_to_string(&src_path).expect("read systems_kernels.noe");
    let obj_path = tmp_path("systems_kernels_dwarf", "o");

    let build = compile_noe_with_dwarf(&src, &src_path, &obj_path, &DwarfBuildOptions::debug_obj())
        .expect("compile systems_kernels.noe with DWARF v5");
    assert!(build.output_bytes > 0);

    let elf_ver = build
        .elf_verification
        .as_ref()
        .expect("ELF64 verification present");
    assert!(elf_ver.is_elf64);
    assert!(elf_ver.has_debug_info, "missing .debug_info in ELF .o");
    assert!(elf_ver.has_debug_line, "missing .debug_line in ELF .o");
    assert!(elf_ver.has_debug_abbrev, "missing .debug_abbrev in ELF .o");
    assert!(elf_ver.debug_info_bytes > 0);
    assert!(elf_ver.debug_line_bytes > 0);
    assert_eq!(
        elf_ver.debug_info_dwarf_version,
        Some(5),
        "expected DWARF v5 in .debug_info header"
    );
    assert_eq!(
        elf_ver.debug_line_dwarf_version,
        Some(5),
        "expected DWARF v5 in .debug_line header"
    );

    // Cross-verify with GNU `readelf --debug-dump=decodedline`!
    let decoded = run_readelf_decodedline(&obj_path).expect("readelf decodedline");
    assert!(
        decoded.contains("systems_kernels.noe"),
        "readelf decodedline must reference systems_kernels.noe:\n{decoded}"
    );
    // Check that actual 1-based line numbers from systems_kernels.noe are decoded.
    assert!(
        decoded.contains(" 5 ")
            || decoded.contains(" 12 ")
            || decoded.contains(" 26 ")
            || decoded.contains(" 44 "),
        "readelf decodedline must contain real .noe line numbers:\n{decoded}"
    );

    let _ = fs::remove_file(&obj_path);
}

#[test]
fn test_dwarf_v5_real_elf_cdylib_custom_module() {
    let custom_src = "\
!N2

// Custom weighted accumulator kernel
fn weighted_sum %0:ro<f64> %1:f64 -> f64
  %2:usize = len %0
  %3:f64 = reduce_add 0.0 %2 %4
    %5:f64 = ld %0 %4
    %6:f64 = mul %5 %1
    yield %6
  ret %3
end

fn double_i64 %0:i64 -> i64
  %1:i64 = add %0 %0
  ret %1
end
";
    let src_path = Path::new("/virtual/project/custom_math.noe");
    let so_path = tmp_path("custom_math_dwarf", "so");

    let build = compile_noe_with_dwarf(
        custom_src,
        src_path,
        &so_path,
        &DwarfBuildOptions::debug_cdylib(),
    )
    .expect("compile custom_math.noe cdylib with DWARF v5");

    let elf_ver = build
        .elf_verification
        .as_ref()
        .expect("ELF64 verification present");
    assert!(elf_ver.has_debug_info);
    assert!(elf_ver.has_debug_line);
    assert_eq!(elf_ver.debug_info_dwarf_version, Some(5));
    assert_eq!(elf_ver.debug_line_dwarf_version, Some(5));

    let decoded = build
        .readelf_decoded_lines
        .as_deref()
        .expect("readelf decodedline output");
    assert!(
        decoded.contains("custom_math.noe"),
        "decoded DWARF lines must mention custom_math.noe:\n{decoded}"
    );
    // Line 4 (`fn weighted_sum`) or line 10 (`ret %3`) or line 14/15 (`double_i64`)
    assert!(
        decoded.contains(" 14 ") || decoded.contains(" 15 ") || decoded.contains(" 4 "),
        "decoded DWARF lines must preserve custom_math.noe line numbers:\n{decoded}"
    );

    let _ = fs::remove_file(&so_path);
}

#[test]
fn test_dwarf_v5_n1_reflex_capsule_elf() {
    let src = "\
!N1 3
= + * r0 2.5 r1
= - r3 r2
@ S r4
";
    let src_path = Path::new("/virtual/capsules/scalar_reflex.noe");
    let obj_path = tmp_path("reflex_n1_dwarf", "o");

    let build = compile_noe_with_dwarf(src, src_path, &obj_path, &DwarfBuildOptions::debug_obj())
        .expect("compile !N1 scalar capsule with DWARF v5");

    let elf_ver = build.elf_verification.as_ref().expect("ELF64 verification");
    assert!(elf_ver.has_debug_info);
    assert!(elf_ver.has_debug_line);
    assert_eq!(elf_ver.debug_info_dwarf_version, Some(5));
    let decoded = build
        .readelf_decoded_lines
        .as_deref()
        .expect("readelf decodedline");
    assert!(decoded.contains("scalar_reflex.noe"));

    let _ = fs::remove_file(&obj_path);
}

#[test]
fn test_dwarf_v5_no_metadata_id_collision_with_loop_and_unpredictable() {
    let src = "\
!N2

fn mixed_md_kernel %0:ro<u64> %1:u64 -> u64
  %2:usize = len %0
  %3:u64 = reduce_add 0 %2 %4
    %5:u64 = ld %0 %4
    %6:bool = lt %5 %1
    %7:u64 = sel %6 %5 0
    yield %7
  ret %3
end
";
    let src_path = Path::new("mixed_md.noe");
    let obj_path = tmp_path("mixed_md", "o");
    let mut target = TargetSpec::host();
    target.opt_level = 3;
    let opts = DwarfBuildOptions {
        crate_type: CrateType::Obj,
        target,
        ..DwarfBuildOptions::default()
    };

    let build = compile_noe_with_dwarf(src, src_path, &obj_path, &opts)
        .expect("compile with existing !llvm.loop and !unpredictable metadata");
    assert!(build.annotated.llvm_ir.contains("!llvm.loop"));
    assert!(build.annotated.llvm_ir.contains("!llvm.dbg.cu"));
    assert!(build.elf_verification.as_ref().unwrap().has_debug_line);

    let _ = fs::remove_file(&obj_path);
}

#[test]
fn test_elf64_parser_rejects_invalid_bytes() {
    assert!(parse_elf64_sections(b"NOT_AN_ELF_FILE").is_err());
    assert!(parse_elf64_sections(&[0x7f, b'E', b'L', b'F', 1, 1, 1, 0]).is_err());
}

// ===========================================================================
// 2. Linux `perf` JIT Map & Folded / SVG Flamegraph Tests
// ===========================================================================

#[test]
fn test_perf_jit_map_live_addresses_and_roundtrip() {
    let src_path = repo_file("examples/sys/systems_kernels.noe");
    let src = fs::read_to_string(&src_path).expect("read systems_kernels.noe");
    let jit = JitModule::compile_source(&src).expect("JIT compile systems_kernels.noe");
    let source_map = NoeSourceMap::parse(&src, &src_path);

    let plain_map = emit_perf_jit_map(&jit, Some("systems_kernels"));
    let annotated_map =
        emit_perf_jit_map_with_source(&jit, Some("systems_kernels"), Some(&source_map));
    assert!(!plain_map.is_empty());
    assert!(annotated_map.contains("[systems_kernels.noe:5]"));

    let parsed = parse_perf_jit_map(&plain_map).expect("parse perf map");
    assert_eq!(parsed.len(), jit.function_names().len());

    for fn_name in jit.function_names() {
        let live_addr = jit.lookup_ptr(fn_name).unwrap() as usize as u64;
        let live_size = jit.function_meta(fn_name).unwrap().code_size as u64;
        let entry = parsed
            .iter()
            .find(|e| e.symbol.ends_with(&format!("::{fn_name}")))
            .unwrap_or_else(|| panic!("missing perf entry for {fn_name}"));
        assert_eq!(entry.addr, live_addr);
        assert_eq!(entry.size, live_size);
        assert!(entry.size > 0);
    }

    // Write `perf-<pid>.map` to temp directory and verify filename & contents on disk.
    let dir = tmp_path("perf_dir", "");
    let pid = std::process::id();
    let written_path = write_perf_jit_map(
        &jit,
        pid,
        Some(&dir),
        Some("systems_kernels"),
        Some(&source_map),
    )
    .expect("write perf map");
    assert_eq!(
        written_path.file_name().and_then(|s| s.to_str()),
        Some(format!("perf-{pid}.map").as_str())
    );
    let disk_content = fs::read_to_string(&written_path).expect("read perf map");
    assert_eq!(disk_content, annotated_map);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_perf_jit_map_sorted_non_overlapping_regions() {
    let src = "\
!N2

fn f_one %0:i64 -> i64
  %1:i64 = add %0 1
  ret %1
end

fn f_two %0:i64 -> i64
  %1:i64 = mul %0 3
  %2:i64 = add %1 7
  ret %2
end

fn f_three %0:i64 -> i64
  %1:i64 = call f_one %0
  %2:i64 = call f_two %1
  ret %2
end
";
    let jit = JitModule::compile_source(src).expect("JIT compile");
    let syms = collect_jit_perf_symbols(&jit, None, None);
    assert_eq!(syms.len(), 3);
    for pair in syms.windows(2) {
        assert!(
            pair[0].addr + pair[0].size <= pair[1].addr,
            "JIT perf map regions must be sorted and non-overlapping: {pair:?}"
        );
    }
}

#[test]
fn test_folded_flamegraph_aggregation_and_determinism() {
    let samples = vec![
        FlameSample {
            frames: vec![
                "main".to_string(),
                "branchless_lower_bound_batch".to_string(),
                "lower_bound_quad".to_string(),
            ],
            weight: 42,
        },
        FlameSample {
            frames: vec!["main".to_string(), "soa_tick_filter".to_string()],
            weight: 18,
        },
        FlameSample {
            frames: vec![
                "main".to_string(),
                "branchless_lower_bound_batch".to_string(),
                "lower_bound_quad".to_string(),
            ],
            weight: 8,
        },
    ];
    let folded = emit_folded_flamegraph(&samples);
    assert_eq!(
        folded,
        "main;branchless_lower_bound_batch;lower_bound_quad 50\nmain;soa_tick_filter 18\n"
    );

    let mut prof = FlamegraphProfile::new();
    prof.record(["main", "soa_tick_filter"], 18);
    prof.record(
        ["main", "branchless_lower_bound_batch", "lower_bound_quad"],
        50,
    );
    assert_eq!(prof.total_samples(), 68);
    assert_eq!(prof.to_folded(), folded);
}

#[test]
fn test_svg_flamegraph_generation_and_xml_escaping() {
    let mut prof = FlamegraphProfile::new();
    prof.record(["noesis::main", "soa_tick_filter(ro<f32>&)"], 75);
    prof.record(["noesis::main", "json_delim_scan(ro<u8>)"], 25);

    let svg = prof.to_svg("Noesis JIT Profile <x86_64>");
    assert!(svg.starts_with("<?xml version=\"1.0\""));
    assert!(svg.contains("<svg "));
    assert!(svg.contains("xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.contains("Noesis JIT Profile &lt;x86_64&gt;"));
    assert!(svg.contains("soa_tick_filter(ro&lt;f32&gt;&amp;)"));
    assert!(svg.contains("75.00%"));
    assert!(svg.contains("25.00%"));
    assert!(svg.contains("<rect "));
    assert!(svg.trim_end().ends_with("</svg>"));

    // Direct call with empty folded input still produces valid SVG.
    let empty_svg = render_svg_flamegraph("", "Empty");
    assert!(empty_svg.contains("</svg>"));
}

// ===========================================================================
// 3. Windows CodeView/PDB MSF 7.00 & `CV_SIGNATURE_C13` Tests
// ===========================================================================

#[test]
fn test_pdb_msf_700_magic_header_and_c13_roundtrip() {
    let src_path = repo_file("examples/sys/systems_kernels.noe");
    let src = fs::read_to_string(&src_path).expect("read systems_kernels.noe");
    let jit = JitModule::compile_source(&src).expect("JIT compile systems_kernels.noe");

    let input = PdbBuildInput::from_jit_and_source("systems_kernels.pdb", &src_path, &src, &jit);
    let artifact = emit_pdb_msf_700(&input);

    // Verify exact 32-byte MSF 7.00 SuperBlock magic & page alignment.
    assert!(artifact.msf_bytes.starts_with(PDB_MSF_700_MAGIC));
    assert_eq!(artifact.msf_bytes.len() % (PDB_BLOCK_SIZE as usize), 0);
    assert_eq!(
        artifact.msf_bytes.len(),
        (artifact.num_blocks as usize) * (PDB_BLOCK_SIZE as usize)
    );
    assert_eq!(artifact.num_streams, 5);

    // Full pure-Rust roundtrip parse of MSF 7.00 container + embedded CodeView C13 stream!
    let parsed = parse_pdb_msf_700(&artifact.msf_bytes).expect("parse MSF 7.00 PDB");
    assert_eq!(parsed.block_size, PDB_BLOCK_SIZE);
    assert_eq!(parsed.num_blocks, artifact.num_blocks);
    assert_eq!(parsed.num_streams, 5);
    assert_eq!(parsed.pdb_version, PDB_INFO_VERSION_VC70);
    assert_eq!(parsed.age, 1);
    assert_eq!(parsed.guid, input.guid);
    assert_eq!(parsed.dbi_machine, IMAGE_FILE_MACHINE_AMD64);
    assert_eq!(parsed.cv_signature, CV_SIGNATURE_C13);

    // Verify `.noe` source path, 32-byte BLAKE3 checksum, procedures, and line mappings roundtrip.
    assert_eq!(parsed.source_files.len(), 1);
    assert!(parsed.source_files[0].ends_with("systems_kernels.noe"));
    assert_eq!(parsed.checksums.len(), 1);
    assert_eq!(parsed.checksums[0].1.as_slice(), &input.source_checksum);

    assert_eq!(parsed.procedures.len(), jit.function_names().len());
    assert!(parsed
        .procedures
        .iter()
        .any(|p| p.name == "soa_tick_filter" && p.code_size > 0));
    assert!(parsed
        .procedures
        .iter()
        .any(|p| p.name == "branchless_lower_bound_batch" && p.code_size > 0));

    assert!(parsed.line_entries.len() > 20);
    assert!(parsed
        .line_entries
        .iter()
        .any(|l| l.file.ends_with("systems_kernels.noe") && l.line == 6 && l.is_statement));
}

#[test]
fn test_pdb_rsds_debug_directory_record() {
    let guid = [
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF,
        0x01,
    ];
    let rsds = emit_rsds_debug_directory(guid, 3, "target/release/kernels.pdb");
    assert_eq!(&rsds[0..4], RSDS_SIGNATURE);
    assert_eq!(&rsds[4..20], &guid);
    assert_eq!(u32::from_le_bytes(rsds[20..24].try_into().unwrap()), 3);
    assert_eq!(&rsds[24..rsds.len() - 1], b"target/release/kernels.pdb");
    assert_eq!(*rsds.last().unwrap(), 0);
}

#[test]
fn test_pdb_parser_rejects_corrupted_magic_and_c13_signature() {
    assert!(parse_pdb_msf_700(b"Invalid PDB bytes").is_err());
    assert!(parse_codeview_c13_stream(&[0xFF, 0x00, 0x00, 0x00]).is_err());
}

// ===========================================================================
// 4. Parallel `noesis test` Runner Tests
// ===========================================================================

#[test]
fn test_runner_passing_failing_bool_int_res_and_json_report() {
    let src = "\
!N2

fn helper_sum %0:i64 %1:i64 -> i64
  %2:i64 = add %0 %1
  ret %2
end

fn test_bool_pass -> bool
  %0:i64 = call helper_sum 20 22
  %1:bool = eq %0 42
  ret %1
end

fn test_bool_fail -> bool
  %0:i64 = call helper_sum 1 2
  %1:bool = eq %0 99
  ret %1
end

fn test_i32_zero_pass -> i32
  %0:i32 = sub 7 7
  ret %0
end

fn test_i32_nonzero_fail -> i32
  ret 42
end

fn test_res_ok_pass -> res<u64, u32>
  %0:res<u64, u32> = ok 123
  ret %0
end

fn test_res_err_fail -> res<u64, u32>
  %0:res<u64, u32> = err 7
  ret %0
end

// @test
fn custom_annotated_check -> bool
  %0:u64 = mul 6 7
  %1:bool = eq %0 42
  ret %1
end
";

    let report = run_tests_from_source(
        "arith_suite",
        src,
        &TestRunnerConfig::default().with_jobs(2),
    );
    assert!(!report.ok);
    assert_eq!(report.total, 7);
    assert_eq!(report.passed, 4);
    assert_eq!(report.failed, 3);
    assert_eq!(report.skipped, 0);
    assert_eq!(report.modules_tested, 1);

    let find = |name: &str| report.cases.iter().find(|c| c.fn_name == name).unwrap();
    assert!(find("test_bool_pass").passed);
    assert!(!find("test_bool_fail").passed);
    assert!(find("test_i32_zero_pass").passed);
    assert!(!find("test_i32_nonzero_fail").passed);
    assert!(find("test_i32_nonzero_fail")
        .failure_message
        .as_deref()
        .unwrap()
        .contains("42"));
    assert!(find("test_res_ok_pass").passed);
    assert!(!find("test_res_err_fail").passed);
    assert!(find("test_res_err_fail")
        .failure_message
        .as_deref()
        .unwrap()
        .contains("err(7)"));
    assert!(find("custom_annotated_check").passed);

    // Human output checks
    let human = report.render_human();
    assert!(human.contains("running 7 tests"));
    assert!(human.contains("test result: FAILED. 4 passed; 3 failed"));
    assert!(human.contains("0 unsafe"));

    // Strict RFC 8259 JSON validation via `noesis::mcp::json::parse_json`
    let json_str = report.to_json_string();
    let parsed = parse_json(&json_str).expect("strict RFC 8259 JSON");
    assert_eq!(
        parsed.get("schema").and_then(|v| v.as_str()),
        Some("noesis.test.v1")
    );
    assert_eq!(parsed.get("ok").and_then(|v| v.as_bool()), Some(false));
    assert_eq!(parsed.get("total").and_then(|v| v.as_usize()), Some(7));
    assert_eq!(parsed.get("passed").and_then(|v| v.as_usize()), Some(4));
    assert_eq!(parsed.get("failed").and_then(|v| v.as_usize()), Some(3));
    assert_eq!(
        parsed.get("unsafe_blocks").and_then(|v| v.as_usize()),
        Some(0)
    );
    assert_eq!(
        parsed
            .get("tests")
            .and_then(|v| v.as_array())
            .unwrap()
            .len(),
        7
    );
}

#[test]
fn test_runner_multi_file_directory_parallel_work_stealing() {
    let root = tmp_path("test_suite_dir", "");
    let sub = root.join("submod");
    let hidden = root.join(".hidden");
    fs::create_dir_all(&sub).expect("create submod");
    fs::create_dir_all(&hidden).expect("create hidden");

    let mod_a = "\
!N2

fn test_a1 -> bool
  ret true
end

fn test_a2 -> i64
  %0:i64 = sub 100 100
  ret %0
end

fn test_a3 -> res<i32, u32>
  %0:res<i32, u32> = ok 1
  ret %0
end
";
    let mod_b = "\
!N2

@test
fn verify_loop_sum -> bool
  var %0:u64 = 0
  for_range %1 0 10
    %2:u64 = cast u64 %1
    %3:u64 = add %0 %2
    set %0 = %3
  end
  %4:bool = eq %0 45
  ret %4
end

fn test_b2 -> bool
  %0:u64 = shl 1 10
  %1:bool = eq %0 1024
  ret %1
end
";
    let ignored_mod = "\
!N2

fn test_should_not_run -> bool
  ret false
end
";
    fs::write(root.join("alpha.noe"), mod_a).unwrap();
    fs::write(sub.join("beta.noe"), mod_b).unwrap();
    fs::write(hidden.join("skip.noe"), ignored_mod).unwrap();

    let report = run_tests_in_paths(
        std::slice::from_ref(&root),
        &TestRunnerConfig::default().with_jobs(4),
    )
    .expect("run multi-file test suite");

    assert!(report.ok, "unexpected failure:\n{}", report.render_human());
    assert_eq!(report.modules_tested, 2);
    assert_eq!(report.total, 5);
    assert_eq!(report.passed, 5);
    assert_eq!(report.failed, 0);
    // All workers belong to WorkStealingPool (`noesis-ws-*`) when jobs > 1.
    assert!(report
        .cases
        .iter()
        .all(|c| c.worker_thread.starts_with("noesis-ws-")));
    // Deterministic file/function ordering preserved despite parallel execution.
    let names: Vec<&str> = report.cases.iter().map(|c| c.fn_name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "test_a1",
            "test_a2",
            "test_a3",
            "verify_loop_sum",
            "test_b2"
        ]
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_runner_property_tests_and_counterexample() {
    let src = "\
!N2

// @test(cases=64)
fn test_prop_add_commutative %0:i64 %1:i64 -> bool
  %2:i64 = add %0 %1
  %3:i64 = add %1 %0
  %4:bool = eq %2 %3
  ret %4
end

fn test_prop_always_small %0:u32 -> bool
  %1:bool = lt %0 50
  ret %1
end
";
    let report = run_tests_from_source(
        "prop_suite",
        src,
        &TestRunnerConfig::default().with_property_cases(32),
    );
    assert!(!report.ok);
    assert_eq!(report.passed, 1);
    assert_eq!(report.failed, 1);

    let comm = report
        .cases
        .iter()
        .find(|c| c.fn_name == "test_prop_add_commutative")
        .unwrap();
    assert!(comm.passed);
    assert_eq!(comm.property_cases_run, 64);

    let small = report
        .cases
        .iter()
        .find(|c| c.fn_name == "test_prop_always_small")
        .unwrap();
    assert!(!small.passed);
    assert!(small
        .failure_message
        .as_deref()
        .unwrap()
        .contains("property falsified"));
}

#[test]
fn test_runner_static_contract_and_bounds_verification() {
    // Valid module with `requires`/`ensures` contracts & proven 0-BC load.
    let valid_src = "\
!N2

fn safe_first %0:ro<u64> -> u64
  requires <= 1 len(%0)
  %1:u64 = ld %0 0
  ret %1
end

fn test_contract_ok -> bool
  %0:u64 = add 10 20
  %1:bool = eq %0 30
  ret %1
end
";
    let ok_rep = run_tests_from_source("contract_ok", valid_src, &TestRunnerConfig::default());
    assert!(ok_rep.ok);
    assert_eq!(ok_rep.passed, 1);

    // Invalid module violating static bounds safety (missing guard before ld).
    let unsafe_src = "\
!N2

fn bad_load %0:ro<u64> -> u64
  %1:u64 = ld %0 99
  ret %1
end

fn test_never_executes_unverified -> bool
  ret true
end
";
    let bad_rep = run_tests_from_source("unsafe_mod", unsafe_src, &TestRunnerConfig::default());
    assert!(!bad_rep.ok);
    assert_eq!(bad_rep.failed, 1);
    assert_eq!(bad_rep.cases[0].status, TestStatus::VerificationError);
}

#[test]
fn test_runner_filter_and_fail_fast() {
    let src = "\
!N2

fn test_fast_fail -> bool
  ret false
end

fn test_alpha_ok -> bool
  ret true
end

fn test_beta_ok -> bool
  ret true
end
";
    let filtered = run_tests_from_source(
        "filt",
        src,
        &TestRunnerConfig::default().with_filter("alpha"),
    );
    assert!(filtered.ok);
    assert_eq!(filtered.total, 1);
    assert_eq!(filtered.cases[0].fn_name, "test_alpha_ok");

    let mut ff_cfg = TestRunnerConfig::default().with_jobs(1);
    ff_cfg.fail_fast = true;
    let ff = run_tests_from_source("ff", src, &ff_cfg);
    assert!(!ff.ok);
    assert_eq!(ff.failed, 1);
    assert_eq!(ff.skipped, 2);
}

// ===========================================================================
// 5. Statistical `noesis bench` Harness Tests
// ===========================================================================

#[test]
fn test_bench_harness_jit_tier1_stats_and_slice_args() {
    let src_path = repo_file("examples/sys/systems_kernels.noe");
    let src = fs::read_to_string(&src_path).expect("read systems_kernels.noe");
    let sys_mod = parse_sys_noe(&src).unwrap();
    let cert = verify_sys_module(&sys_mod).unwrap();
    let jit = JitModule::compile_source(&src).expect("JIT compile systems_kernels.noe");

    let prices: Vec<f32> = (0..256).map(|i| 100.0 + (i as f32) * 0.25).collect();
    let qtys: Vec<f32> = (0..256).map(|i| 1.0 + (i % 7) as f32).collect();
    let flags: Vec<u32> = (0..256).map(|i| (i & 1) as u32).collect();
    let args = [
        JitArg::ro_slice(&prices),
        JitArg::ro_slice(&qtys),
        JitArg::ro_slice(&flags),
        JitArg::F32(-0.5),
    ];

    let cfg = BenchConfig::default()
        .with_warmup(10)
        .with_samples(60)
        .with_inner_batch(4);
    let bcs = cert.total_eliminated_bounds_checks();
    let res = bench_jit_function(&jit, "soa_tick_filter", &args, bcs, &cfg)
        .expect("benchmark soa_tick_filter");

    assert_eq!(res.name, "soa_tick_filter");
    assert_eq!(res.backend, BenchBackend::JitTier1);
    assert_eq!(res.stats.iterations, 60);
    assert_eq!(res.stats.inner_batch, 4);
    assert!(res.eliminated_bounds_checks > 0);
    assert!(res.stats.min_ns <= res.stats.median_ns);
    assert!(res.stats.median_ns <= res.stats.p95_ns);
    assert!(res.stats.p95_ns <= res.stats.p99_ns);
    assert!(res.stats.p99_ns <= res.stats.max_ns);
    assert!(res.stats.mean_ns > 0.0);
    assert!(res.stats.stddev_ns >= 0.0);
    assert!(res.stats.ops_per_sec > 0.0);

    let suite = BenchSuiteReport {
        suite_name: "systems_kernels".to_string(),
        backend: BenchBackend::JitTier1,
        results: vec![res],
    };
    let human = suite.render_human();
    assert!(human.contains("soa_tick_filter"));
    assert!(human.contains("ops/s"));

    let parsed = parse_json(&suite.to_json_string()).expect("valid RFC 8259 JSON");
    assert_eq!(
        parsed.get("schema").and_then(|v| v.as_str()),
        Some("noesis.bench.v1")
    );
}

#[test]
fn test_bench_harness_auto_discovery_jit_and_llvm_tier2() {
    let bench_src = "\
!N2

fn bench_sum_1k -> u64
  var %0:u64 = 0
  for_range %1 0 1000
    %2:u64 = cast u64 %1
    %3:u64 = xor %2 0x9e3779b9
    %4:u64 = add %0 %3
    set %0 = %4
  end
  ret %0
end

// @bench
fn custom_annotated_kernel -> u64
  var %0:u64 = 1
  for_range %1 1 256
    %2:u64 = cast u64 %1
    %3:u64 = add %0 %2
    set %0 = %3
  end
  ret %0
end
";

    let jit_cfg = BenchConfig::default()
        .with_warmup(5)
        .with_samples(40)
        .with_backend(BenchBackend::JitTier1);
    let jit_rep =
        bench_source_suite("micro_jit", bench_src, &jit_cfg).expect("Tier-1 JIT bench suite");
    assert_eq!(jit_rep.results.len(), 2);
    assert_eq!(jit_rep.results[0].name, "bench_sum_1k");
    assert_eq!(jit_rep.results[1].name, "custom_annotated_kernel");
    assert!(jit_rep.results[0].stats.median_ns > 0.0);

    let llvm_cfg = BenchConfig::default()
        .with_warmup(5)
        .with_samples(40)
        .with_inner_batch(8)
        .with_backend(BenchBackend::LlvmTier2);
    let llvm_rep =
        bench_source_suite("micro_llvm", bench_src, &llvm_cfg).expect("Tier-2 LLVM bench suite");
    assert_eq!(llvm_rep.results.len(), 2);
    assert_eq!(llvm_rep.results[0].backend, BenchBackend::LlvmTier2);
    assert!(llvm_rep.results[0].stats.ops_per_sec > 0.0);
}

#[test]
fn test_bench_baseline_json_save_load_roundtrip() {
    let stats = compute_stats(
        &[100.0, 102.0, 98.0, 101.0, 99.0, 105.0, 97.0, 100.0],
        1,
        802,
    );
    assert!((stats.min_ns - 97.0).abs() < 1e-9);
    assert!((stats.max_ns - 105.0).abs() < 1e-9);
    assert!((stats.median_ns - 100.0).abs() < 1e-9);
    assert!(stats.p95_ns >= stats.median_ns);
    assert!(stats.p99_ns >= stats.p95_ns);

    let report = BenchSuiteReport {
        suite_name: "core".to_string(),
        backend: BenchBackend::JitTier1,
        results: vec![BenchResult {
            name: "bench_hash".to_string(),
            backend: BenchBackend::JitTier1,
            compile_time_us: 140,
            eliminated_bounds_checks: 12,
            stats,
        }],
    };

    let json = baseline_to_json(&report, "v0.9-main");
    let _ = parse_json(&json).expect("baseline is strict RFC 8259 JSON");

    let path = tmp_path("bench_baseline", "json");
    save_baseline(&path, &report, "v0.9-main").expect("save baseline");
    let loaded = load_baseline(&path).expect("load baseline");
    assert_eq!(loaded.label, "v0.9-main");
    assert_eq!(loaded.suite_name, "core");
    let loaded_hash = loaded.results.get("bench_hash").expect("bench_hash entry");
    assert_eq!(loaded_hash.eliminated_bounds_checks, 12);
    assert!((loaded_hash.stats.median_ns - 100.0).abs() < 1e-9);
    assert!((loaded_hash.stats.p99_ns - report.results[0].stats.p99_ns).abs() < 1e-9);

    let _ = fs::remove_file(&path);
}

#[test]
fn test_bench_regression_diff_detects_slowdown_and_speedup() {
    let make_res = |name: &str, med: f64| BenchResult {
        name: name.to_string(),
        backend: BenchBackend::JitTier1,
        compile_time_us: 100,
        eliminated_bounds_checks: 4,
        stats: BenchStats {
            iterations: 100,
            inner_batch: 1,
            total_ns: (med * 100.0) as u64,
            min_ns: med * 0.95,
            max_ns: med * 1.05,
            mean_ns: med,
            median_ns: med,
            p95_ns: med * 1.03,
            p99_ns: med * 1.04,
            stddev_ns: med * 0.02,
            ops_per_sec: 1e9 / med,
        },
    };

    let base_report = BenchSuiteReport {
        suite_name: "perf".to_string(),
        backend: BenchBackend::JitTier1,
        results: vec![
            make_res("kernel_fast", 100.0),
            make_res("kernel_slow", 100.0),
            make_res("kernel_same", 100.0),
        ],
    };
    let baseline = baseline_from_json(&baseline_to_json(&base_report, "main")).unwrap();

    // kernel_fast improved by +12.4% (87.6ns), kernel_slow regressed by -15.0% (115.0ns),
    // kernel_same moved by +1.0% (within 5% threshold).
    let curr_report = BenchSuiteReport {
        suite_name: "perf".to_string(),
        backend: BenchBackend::JitTier1,
        results: vec![
            make_res("kernel_fast", 87.6),
            make_res("kernel_slow", 115.0),
            make_res("kernel_same", 99.0),
        ],
    };

    let diff = compare_against_baseline(&curr_report, &baseline, 5.0);
    assert!(diff.has_regressions());
    assert_eq!(diff.improved_count, 1);
    assert_eq!(diff.regression_count, 1);
    assert_eq!(diff.unchanged_count, 1);

    let fast_e = diff
        .entries
        .iter()
        .find(|e| e.name == "kernel_fast")
        .unwrap();
    assert_eq!(fast_e.verdict, DiffVerdict::Improved);
    assert!((fast_e.change_pct - 12.4).abs() < 0.05);

    let slow_e = diff
        .entries
        .iter()
        .find(|e| e.name == "kernel_slow")
        .unwrap();
    assert_eq!(slow_e.verdict, DiffVerdict::Regression);
    assert!((slow_e.change_pct - (-15.0)).abs() < 0.05);

    let human_color = diff.render_human(true);
    assert!(human_color.contains("+12.4% faster"));
    assert!(human_color.contains("-15.0% REGRESSION"));
    assert!(human_color.contains("\x1b[32m"));
    assert!(human_color.contains("\x1b[31m"));

    let diff_json = parse_json(&diff.to_json_string()).expect("valid RFC 8259 diff JSON");
    assert_eq!(
        diff_json.get("has_regressions").and_then(|v| v.as_bool()),
        Some(true)
    );

    // Live execution regression check: 200-iter kernel vs deliberately 8000-iter slowed kernel.
    let fast_src = "\
!N2
fn bench_work -> u64
  var %0:u64 = 0
  for_range %1 0 200
    %2:u64 = cast u64 %1
    %3:u64 = add %0 %2
    set %0 = %3
  end
  ret %0
end
";
    let slow_src = "\
!N2
fn bench_work -> u64
  var %0:u64 = 0
  for_range %1 0 20000
    %2:u64 = cast u64 %1
    %3:u64 = add %0 %2
    set %0 = %3
  end
  ret %0
end
";
    let live_cfg = BenchConfig::default().with_warmup(5).with_samples(30);
    let r_fast = bench_source_suite("live", fast_src, &live_cfg).unwrap();
    let r_slow = bench_source_suite("live", slow_src, &live_cfg).unwrap();
    let base_live = baseline_from_json(&baseline_to_json(&r_fast, "fast")).unwrap();
    let live_diff = compare_against_baseline(&r_slow, &base_live, 10.0);
    assert!(
        live_diff.has_regressions(),
        "expected 100x heavier loop to register as REGRESSION:\n{}",
        live_diff.render_human(false)
    );
}

// ===========================================================================
// 6. Canonical `noesis fmt` Normalizer & BLAKE3 Hash Stability Tests
// ===========================================================================

#[test]
fn test_fmt_all_4_flagship_examples_idempotence_and_blake3_hash() {
    let examples = [
        "examples/sys/systems_kernels.noe",
        "examples/sys/json_parser.noe",
        "examples/sys/quicksort.noe",
        "examples/sys/swisstable.noe",
    ];

    for rel in examples {
        let path = repo_file(rel);
        let original =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed reading {rel}: {e}"));

        let formatted =
            format_noe(&original).unwrap_or_else(|e| panic!("format_noe failed on {rel}: {e}"));
        let formatted_twice = format_noe(&formatted)
            .unwrap_or_else(|e| panic!("second format_noe failed on {rel}: {e}"));

        // 1. Strict idempotence
        assert_eq!(
            formatted, formatted_twice,
            "format_noe is not idempotent on {rel}"
        );

        // 2. Formatted source parses & verifies cleanly with 0 unsafe
        let sys_mod = parse_sys_noe(&formatted)
            .unwrap_or_else(|e| panic!("parse_sys_noe failed after fmt on {rel}: {e}"));
        verify_sys_module(&sys_mod)
            .unwrap_or_else(|e| panic!("verify_sys_module failed after fmt on {rel}: {e}"));

        // 3. EXACT BLAKE3 NirModule::structural_hash_hex() preservation
        let (h_before, h_after, preserved) = verify_hash_stability(&original, &formatted)
            .unwrap_or_else(|e| panic!("hash check failed on {rel}: {e}"));
        assert!(
            preserved && h_before == h_after,
            "BLAKE3 hash drifted after fmt on {rel}: before={h_before}, after={h_after}"
        );
    }
}

#[test]
fn test_fmt_all_9_stdlib_core_modules_idempotence_and_blake3_hash() {
    let stdlib_modules = [
        "stdlib/core/arena_vec.noe",
        "stdlib/core/blake3.noe",
        "stdlib/core/btree.noe",
        "stdlib/core/json_tape.noe",
        "stdlib/core/lz4.noe",
        "stdlib/core/q8_tensor.noe",
        "stdlib/core/sort.noe",
        "stdlib/core/swisstable.noe",
        "stdlib/core/utf8.noe",
    ];

    for rel in stdlib_modules {
        let path = repo_file(rel);
        let original =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed reading {rel}: {e}"));

        let check = check_formatted(&original)
            .unwrap_or_else(|e| panic!("check_formatted failed on {rel}: {e}"));
        assert!(check.hash_preserved, "BLAKE3 hash not preserved on {rel}");
        assert_eq!(check.before_hash_hex, check.after_hash_hex);

        // Strict idempotence
        let twice = format_noe(&check.formatted)
            .unwrap_or_else(|e| panic!("second format_noe failed on {rel}: {e}"));
        assert_eq!(
            check.formatted, twice,
            "format_noe is not idempotent on {rel}"
        );

        // Parses & verifies cleanly
        let sys_mod = parse_sys_noe(&check.formatted)
            .unwrap_or_else(|e| panic!("parse_sys_noe failed on {rel}: {e}"));
        verify_sys_module(&sys_mod)
            .unwrap_or_else(|e| panic!("verify_sys_module failed on {rel}: {e}"));
    }
}

#[test]
fn test_fmt_ugly_n2_normalization_comments_schemas_and_blocks() {
    let ugly = "\r\n\r\n   !N2   \r\n\r\n\r\n// Top-level schema comment\r\n   schema   align(64)   Tick  \r\nprice:f32\r\n     qty:f32   // inline field comment\r\n     end\r\n// Function doc comment\r\nfn   compute   %0:ro<f32>   %1:usize   ->   res<  f32 ,  u32  >  \r\n   %2:usize   =   len   %0\r\n\r\n  %3:bool = lt %1 %2\r\n  if_cond   %3\r\n    // Inside if branch\r\n%4:f32 = reduce_add   0.0   %1   %5\r\n          %6:f32  =  ld   %0   %5\r\n     yield   %6\r\n%7:res<f32,u32> = ok %4\r\nret %7\r\n      else_br\r\n%8:res< f32 , u32 > = err 1\r\n      ret   %8\r\n   end\r\n%9:res<f32, u32> = err 2\r\nret %9\r\n    end\r\n\r\n";

    let expected = "\
!N2

// Top-level schema comment
schema align(64) Tick
  price:f32
  qty:f32 // inline field comment
end

// Function doc comment
fn compute %0:ro<f32> %1:usize -> res<f32, u32>
  %2:usize = len %0
  %3:bool = lt %1 %2
  if_cond %3
    // Inside if branch
    %4:f32 = reduce_add 0.0 %1 %5
      %6:f32 = ld %0 %5
      yield %6
    %7:res<f32, u32> = ok %4
    ret %7
  else_br
    %8:res<f32, u32> = err 1
    ret %8
  end
  %9:res<f32, u32> = err 2
  ret %9
end
";

    let formatted = format_noe(ugly).expect("format ugly !N2");
    assert_eq!(formatted, expected);
    assert_eq!(format_noe(&formatted).unwrap(), formatted);

    // Also verify `ro<  f32  >` spacing is repaired into valid canonical `ro<f32>`.
    let spaced_generic = "!N2\nfn f %0:ro<  f32  > -> usize\n  %1:usize = len %0\n  ret %1\nend\n";
    let repaired = format_noe(spaced_generic).expect("normalize spaced ro< f32 >");
    assert!(repaired.contains("%0:ro<f32>"));
    assert!(parse_sys_noe(&repaired).is_ok());

    // Exact BLAKE3 structural hash preservation between ugly and formatted!
    let (h1, h2, same) = verify_hash_stability(ugly, &formatted).expect("verify hash stability");
    assert!(same && h1 == h2);

    // Verify `format_file` check-only vs in-place write.
    let tmp = tmp_path("ugly_fmt", "noe");
    fs::write(&tmp, ugly).unwrap();
    let check_res = format_file(&tmp, true).unwrap();
    assert!(check_res.changed);
    assert!(!check_res.written);

    let write_res = format_file(&tmp, false).unwrap();
    assert!(write_res.changed);
    assert!(write_res.written);
    assert_eq!(write_res.blake3_hash_hex, h1);

    let recheck = format_file(&tmp, true).unwrap();
    assert!(!recheck.changed);

    let _ = fs::remove_file(&tmp);
}

#[test]
fn test_fmt_n1_reflex_capsules_idempotence_comments_and_blake3_hash() {
    for rel in [
        "examples/reflex_classifier.noe",
        "examples/dex_pen_spin.noe",
    ] {
        let orig = fs::read_to_string(repo_file(rel)).expect("read !N1 example");
        let check = check_formatted(&orig).expect("check_formatted !N1");
        assert!(check.hash_preserved);
        assert_eq!(check.dialect, "!N1");
        assert_eq!(format_noe(&check.formatted).unwrap(), check.formatted);
        assert!(parse_noe(&check.formatted).is_ok());
    }

    // Ugly commented multi-line `!N1` source with tabs & extra spaces.
    let ugly_n1 = "\
  // Header comment for N1 capsule
   !N1    2
   // Binding comment
  =   +   r0
       *   r1   3
  // Output comment
   @   S   r2
";
    let fmt_n1 = format_noe(ugly_n1).expect("format ugly !N1");
    assert!(fmt_n1.contains("// Header comment for N1 capsule"));
    assert!(fmt_n1.contains("// Binding comment"));
    assert!(fmt_n1.contains("// Output comment"));
    assert!(fmt_n1.contains("= + r0 * r1 3"));
    assert!(fmt_n1.contains("@ S r2"));
    assert_eq!(format_noe(&fmt_n1).unwrap(), fmt_n1);

    let (h1, h2, same) = verify_hash_stability(ugly_n1, &fmt_n1).expect("N1 BLAKE3 stability");
    assert!(same && h1 == h2);
}
