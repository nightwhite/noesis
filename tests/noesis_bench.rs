//! Comprehensive Verification Suite for `Noesis-Bench` (Issue #30 / `[M5/PR-5]`).
//!
//! Covers all 10 standardized systems tasks, static `0 unsafe` + `verify_sys_module`
//! bounds proving, `MaskEngine` stateful BPE token replay, 100% native execution parity
//! (Tier-2 Direct LLVM 18 IR + Tier-1 `JitModule` + `NirInterp`) vs. idiomatic Safe Rust,
//! deterministic `cl100k`-calibrated BPE tokenization, 50-case `--diag json v2` 1-turn
//! self-healing across all 5 LLM defect profiles (`GPT`, `Claude`, `Gemini`, `DeepSeek`, `Qwen`),
//! and strict RFC 8259 JSON + Markdown leaderboard generation.

#[path = "../bench/noesis_bench/mod.rs"]
mod noesis_bench;

use std::collections::BTreeMap;
use std::fs;

use noesis::parser::parse_noe;
use noesis::sys::mask::emit_llm_prompt_card;

use noesis_bench::harness::{
    build_defect_cases_for_task, build_live_zero_shot_prompt, run_full_harness, run_self_heal_case,
    validate_task_with_mask_engine, verify_task_static_safety, EvalMode, HarnessConfig, LlmFamily,
};
use noesis_bench::leaderboard::{
    render_leaderboard_markdown, render_results_json, write_leaderboard_files,
};
use noesis_bench::tasks::{
    all_tasks, run_task_benchmark, rust_lz4_block_compress, rust_lz4_block_decompress, task_by_id,
    TaskId, NOESIS_N1_DEX_PEN_SPIN,
};
use noesis_bench::tokenizer::{
    compare_token_counts, count_bpe_tokens, strip_comments_and_blank_lines,
    tokenize_cl100k_calibrated,
};

// ============================================================================
// Strict Zero-Dependency RFC 8259 JSON Parser (Supports Floats, Ints, Escapes)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            Self::Obj(m) => m,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(v) => v,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Self::Num(n) => *n,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonVal, String> {
        let mut p = Self {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let v = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing bytes at offset {}", p.pos));
        }
        Ok(v)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), String> {
        match self.peek() {
            Some(c) if c == b => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected {:?} at {}, got {:?}",
                b as char, self.pos, other
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected literal at {}", self.pos))
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_num().map(JsonVal::Num),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let int_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == int_start {
            return Err(format!("invalid number at {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("missing fractional digits at {}", self.pos));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("missing exponent digits at {}", self.pos));
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<f64>()
            .map_err(|e| format!("bad float `{s}`: {e}"))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(format!("unescaped control char 0x{b:02x} at {}", self.pos));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "truncated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("truncated \\u escape".to_string());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        let ch =
                            char::from_u32(code).ok_or_else(|| "invalid unicode".to_string())?;
                        out.push(ch);
                        self.pos += 4;
                    }
                    other => return Err(format!("invalid escape \\{}", other as char)),
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| e.to_string())?;
                let ch = s.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => {
                    return Err(format!(
                        "expected `,` or `]` at {}, got {other:?}",
                        self.pos
                    ))
                }
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let v = self.parse_value()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => {
                    return Err(format!(
                        "expected `,` or `}}` at {}, got {other:?}",
                        self.pos
                    ))
                }
            }
        }
    }
}

// ============================================================================
// 1. Static Safety, 0-BC Proving & MaskEngine Acceptance (All 10 Tasks)
// ============================================================================

#[test]
fn test_01_all_10_tasks_parse_zero_unsafe_and_pass_bounds_prover() {
    let tasks = all_tasks();
    assert_eq!(tasks.len(), 10, "Noesis-Bench must define exactly 10 tasks");

    for task in &tasks {
        assert!(
            !strip_comments_and_blank_lines(task.noesis_src).contains("unsafe"),
            "task `{}` must contain zero `unsafe` keywords in executable code",
            task.id.slug()
        );
        let safety = verify_task_static_safety(task.noesis_src).unwrap_or_else(|e| {
            panic!("task `{}` failed static verification: {e}", task.id.slug())
        });
        assert_eq!(safety.unsafe_blocks, 0);
        assert_eq!(safety.runtime_bounds_checks, 0);
        assert!(
            safety.functions_verified >= 1,
            "task `{}` must verify at least 1 function",
            task.id.slug()
        );
        assert!(
            safety.eliminated_bounds_checks > 0,
            "task `{}` must eliminate > 0 bounds checks",
            task.id.slug()
        );
    }
}

#[test]
fn test_02_all_10_tasks_pass_mask_engine_bpe_and_char_replay() {
    for task in all_tasks() {
        let m = validate_task_with_mask_engine(task.noesis_src)
            .unwrap_or_else(|e| panic!("task `{}` failed MaskEngine replay: {e}", task.id.slug()));
        assert!(
            m.is_complete,
            "task `{}` MaskEngine did not reach Complete",
            task.id.slug()
        );
        assert_eq!(
            m.bpe_tokens_accepted,
            m.bpe_tokens_total,
            "task `{}` must accept 100% of BPE tokens",
            task.id.slug()
        );
        assert_eq!(
            m.char_steps_accepted,
            m.char_steps_total,
            "task `{}` must accept 100% of 1-char steps",
            task.id.slug()
        );
        assert!(
            (m.acceptance_rate_pct - 100.0).abs() < 1e-9,
            "task `{}` acceptance rate must be 100.0%, got {}",
            task.id.slug(),
            m.acceptance_rate_pct
        );
    }
}

// ============================================================================
// 2. Native Execution & 100% Parity vs. Safe Rust (All 10 Tasks Individually)
// ============================================================================

#[test]
fn test_03_native_parity_json_parser() {
    let m = run_task_benchmark(TaskId::JsonParser, true).expect("json_parser benchmark failed");
    assert!(
        m.parity_ok,
        "json_parser parity failed: {}",
        m.parity_detail
    );
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
    assert!(m.so_bytes > 0);
}

#[test]
fn test_04_native_parity_swisstable() {
    let m = run_task_benchmark(TaskId::SwissTable, true).expect("swisstable benchmark failed");
    assert!(m.parity_ok, "swisstable parity failed: {}", m.parity_detail);
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
}

#[test]
fn test_05_native_parity_quicksort() {
    let m = run_task_benchmark(TaskId::Quicksort, true).expect("quicksort benchmark failed");
    assert!(m.parity_ok, "quicksort parity failed: {}", m.parity_detail);
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
}

#[test]
fn test_06_native_parity_lz4_compress_and_lossless_roundtrip() {
    let m = run_task_benchmark(TaskId::Lz4Compress, true).expect("lz4_compress benchmark failed");
    assert!(
        m.parity_ok,
        "lz4_compress parity failed: {}",
        m.parity_detail
    );

    // Extra edge-case check on tiny (<12 B), repetitive, and incompressible inputs
    for sample in [
        b"short".as_slice(),
        b"aaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbaaaaaaaaaaaaaaaa".as_slice(),
        b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ".as_slice(),
    ] {
        let mut out = vec![0u8; sample.len() * 2 + 32];
        let n = rust_lz4_block_compress(sample, &mut out) as usize;
        let roundtrip = rust_lz4_block_decompress(&out[..n]).expect("decompress must succeed");
        assert_eq!(roundtrip, sample);
    }
}

#[test]
fn test_07_native_parity_hnsw_rerank() {
    let m = run_task_benchmark(TaskId::HnswRerank, true).expect("hnsw_rerank benchmark failed");
    assert!(
        m.parity_ok,
        "hnsw_rerank parity failed: {}",
        m.parity_detail
    );
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
}

#[test]
fn test_08_native_parity_btree_lookup() {
    let m = run_task_benchmark(TaskId::BtreeLookup, true).expect("btree_lookup benchmark failed");
    assert!(
        m.parity_ok,
        "btree_lookup parity failed: {}",
        m.parity_detail
    );
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
}

#[test]
fn test_09_native_parity_ringbuffer_pow2_wraparound() {
    let m = run_task_benchmark(TaskId::RingBuffer, true).expect("ringbuffer benchmark failed");
    assert!(m.parity_ok, "ringbuffer parity failed: {}", m.parity_detail);
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
}

#[test]
fn test_10_native_parity_ray_sphere_soa() {
    let m = run_task_benchmark(TaskId::RaySphere, true).expect("ray_sphere benchmark failed");
    assert!(m.parity_ok, "ray_sphere parity failed: {}", m.parity_detail);
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
}

#[test]
fn test_11_native_parity_csv_scanner_rfc4180() {
    let m = run_task_benchmark(TaskId::CsvScanner, true).expect("csv_scanner benchmark failed");
    assert!(
        m.parity_ok,
        "csv_scanner parity failed: {}",
        m.parity_detail
    );
    assert!(m.noesis_throughput > 0.0 && m.rust_throughput > 0.0);
}

#[test]
fn test_12_native_parity_dex_reflex_llvm_jit_and_n1_nir_interp() {
    let m = run_task_benchmark(TaskId::DexReflex, true).expect("dex_reflex benchmark failed");
    assert!(
        m.parity_ok,
        "dex_reflex 4-way parity failed: {}",
        m.parity_detail
    );
    assert!(
        m.jit_compile_us.is_some(),
        "dex_reflex must report Tier-1 JitModule compile time"
    );

    // Verify embedded Rust reference weights match `examples/dex_pen_spin.noe` cell ~0
    let n1_mod = parse_noe(NOESIS_N1_DEX_PEN_SPIN).expect("dex_pen_spin.noe must parse");
    let cell = n1_mod.cell(0).expect("cell ~0 must exist");
    assert_eq!(cell.rows, 8);
    assert_eq!(cell.cols, 22);
    assert_eq!(cell.weights.len(), 176);
}

// ============================================================================
// 3. Deterministic BPE Tokenizer Accuracy & Calibration
// ============================================================================

#[test]
fn test_13_bpe_tokenizer_lossless_partition_and_calibration() {
    for task in all_tasks() {
        // Lossless partition invariant on both Noesis and Rust sources
        let noe_toks = tokenize_cl100k_calibrated(task.noesis_src);
        assert_eq!(
            noe_toks.concat(),
            task.noesis_src,
            "tokenizer must losslessly partition Noesis source for `{}`",
            task.id.slug()
        );
        let rust_toks = tokenize_cl100k_calibrated(task.rust_src);
        assert_eq!(
            rust_toks.concat(),
            task.rust_src,
            "tokenizer must losslessly partition Rust source for `{}`",
            task.id.slug()
        );

        let cmp = compare_token_counts(task.noesis_src, task.rust_src);
        assert!(cmp.noesis.code_tokens > 0 && cmp.rust.code_tokens > 0);
        assert!(cmp.noesis.code_tokens <= cmp.noesis.raw_tokens);
        assert!(cmp.rust.code_tokens <= cmp.rust.raw_tokens);

        // Sanity check realistic cl100k chars/token calibration (between 1.5 and 6.0 chars/tok)
        let noe_cpt = cmp.noesis.code_bytes as f64 / cmp.noesis.code_tokens as f64;
        let rust_cpt = cmp.rust.code_bytes as f64 / cmp.rust.code_tokens as f64;
        assert!(
            (1.5..=6.0).contains(&noe_cpt),
            "Noesis chars/token out of realistic BPE range for `{}`: {noe_cpt:.2}",
            task.id.slug()
        );
        assert!(
            (1.5..=6.0).contains(&rust_cpt),
            "Rust chars/token out of realistic BPE range for `{}`: {rust_cpt:.2}",
            task.id.slug()
        );
    }

    // Determinism & comment-stripping check
    let sample = "// comment\nfn foo %0:u64 -> u64 // inline\n  ret %0\nend\n";
    let stripped = strip_comments_and_blank_lines(sample);
    assert!(!stripped.contains("comment") && !stripped.contains("inline"));
    assert_eq!(count_bpe_tokens(sample), count_bpe_tokens(sample));
}

// ============================================================================
// 4. 5-LLM `--diag json v2` 1-Turn Self-Healing Suite (50 Structured Cases)
// ============================================================================

#[test]
fn test_14_self_healing_gpt_and_claude_profiles_100_percent() {
    let mut total = 0usize;
    for task_id in TaskId::ALL {
        for case in build_defect_cases_for_task(task_id)
            .into_iter()
            .filter(|c| matches!(c.family, LlmFamily::Gpt | LlmFamily::Claude))
        {
            total += 1;
            let oc = run_self_heal_case(&case);
            assert!(
                oc.initial_rejected,
                "case `{}` ({:?}) should fail initial check",
                case.defect_name, case.family
            );
            assert_eq!(
                oc.diag_code, case.expected_code,
                "case `{}` unexpected code",
                case.defect_name
            );
            assert!(
                oc.diag_json_single_line,
                "case `{}` must emit single-line --diag json v2",
                case.defect_name
            );
            assert!(
                oc.has_counterexample_witness,
                "case `{}` ({}) must emit non-empty counterexample witness",
                case.defect_name, case.expected_code
            );
            assert!(
                oc.has_structured_patch && oc.repaired_in_1_turn,
                "case `{}` ({:?}) failed 1-turn self-healing repair",
                case.defect_name,
                case.family
            );
            assert!(
                oc.repaired_mask_valid,
                "repaired `{}` must pass MaskEngine replay",
                case.defect_name
            );
        }
    }
    assert_eq!(total, 20, "expected 10 tasks × 2 models = 20 cases");
}

#[test]
fn test_15_self_healing_gemini_deepseek_qwen_profiles_100_percent() {
    let mut total = 0usize;
    for task_id in TaskId::ALL {
        for case in build_defect_cases_for_task(task_id)
            .into_iter()
            .filter(|c| {
                matches!(
                    c.family,
                    LlmFamily::Gemini | LlmFamily::DeepSeek | LlmFamily::Qwen
                )
            })
        {
            total += 1;
            let oc = run_self_heal_case(&case);
            assert!(
                oc.initial_rejected,
                "case `{}` ({:?}) should fail initial check",
                case.defect_name, case.family
            );
            assert_eq!(
                oc.diag_code, case.expected_code,
                "case `{}` unexpected code",
                case.defect_name
            );
            assert!(
                oc.diag_json_single_line,
                "case `{}` must emit single-line --diag json v2",
                case.defect_name
            );
            if matches!(case.expected_code, "E3001" | "E3005") {
                assert!(
                    oc.has_counterexample_witness,
                    "numeric case `{}` ({}) must emit counterexample witness",
                    case.defect_name, case.expected_code
                );
            }
            assert!(
                oc.has_structured_patch && oc.repaired_in_1_turn,
                "case `{}` ({:?}) failed 1-turn self-healing repair",
                case.defect_name,
                case.family
            );
            assert!(
                oc.repaired_mask_valid,
                "repaired `{}` must pass MaskEngine replay",
                case.defect_name
            );
        }
    }
    assert_eq!(total, 30, "expected 10 tasks × 3 models = 30 cases");
}

// ============================================================================
// 5. Full End-to-End Harness, Honest Reporting & Reproducible Leaderboard
// ============================================================================

#[test]
fn test_16_full_harness_end_to_end_and_honest_offline_mode() {
    let cfg = HarnessConfig {
        quick: true,
        live_api: false,
        task_filter: None,
    };
    let report = run_full_harness(&cfg).expect("full quick harness must succeed");
    assert_eq!(report.mode, EvalMode::OfflineDeterministicSimulation);
    assert_eq!(report.tasks.len(), 10);
    assert_eq!(report.model_profiles.len(), 5);
    assert!(
        report.live_trials.is_empty(),
        "offline mode must NOT fabricate live API trials"
    );
    assert_eq!(report.total_unsafe_blocks, 0);
    assert!(report.total_eliminated_bounds_checks >= 50);
    assert!((report.overall_mask_acceptance_pct - 100.0).abs() < 1e-9);
    assert!((report.overall_1turn_repair_pct - 100.0).abs() < 1e-9);
    assert!(report.geo_mean_speedup > 0.0 && report.median_speedup > 0.0);
    for t in &report.tasks {
        assert!(t.runtime.parity_ok);
    }
}

#[test]
fn test_17_leaderboard_markdown_and_strict_rfc8259_json_schema() {
    let cfg = HarnessConfig {
        quick: true,
        live_api: false,
        task_filter: None,
    };
    let report = run_full_harness(&cfg).expect("harness must succeed");
    let json_text = render_results_json(&report);
    let md_text = render_leaderboard_markdown(&report);

    // 1. Strict RFC 8259 parse & schema verification
    let root = JsonParser::parse(&json_text)
        .unwrap_or_else(|e| panic!("results.json failed strict RFC 8259 parse: {e}\n{json_text}"));
    let obj = root.as_obj();
    assert_eq!(obj["schema_version"].as_f64() as u32, 1);
    assert_eq!(obj["mode"].as_str(), "offline-deterministic-simulation");
    assert!(obj["honest_reporting_notice"]
        .as_str()
        .contains("100% measured locally"));

    let summary = obj["summary"].as_obj();
    assert_eq!(summary["task_count"].as_f64() as usize, 10);
    assert_eq!(summary["parity_passed"].as_f64() as usize, 10);
    assert_eq!(summary["total_unsafe_blocks"].as_f64() as usize, 0);
    assert!((summary["overall_mask_acceptance_pct"].as_f64() - 100.0).abs() < 1e-4);
    assert!((summary["overall_1turn_repair_pct"].as_f64() - 100.0).abs() < 1e-4);

    let tasks_arr = obj["tasks"].as_arr();
    assert_eq!(tasks_arr.len(), 10);
    for item in tasks_arr {
        let to = item.as_obj();
        assert!(to["runtime"].as_obj()["parity_ok"].as_bool());
        assert_eq!(to["safety"].as_obj()["unsafe_blocks"].as_f64() as usize, 0);
        assert!(to["mask_engine"].as_obj()["is_complete"].as_bool());
        assert_eq!(to["self_heal_cases"].as_arr().len(), 5);
    }

    let profiles = obj["model_profiles"].as_arr();
    assert_eq!(profiles.len(), 5);
    let families: Vec<&str> = profiles
        .iter()
        .map(|p| p.as_obj()["family"].as_str())
        .collect();
    assert_eq!(
        families,
        vec!["gpt", "claude", "gemini", "deepseek", "qwen"]
    );
    assert!(obj["live_api_trials"].as_arr().is_empty());

    // 2. Markdown leaderboard content checks
    assert!(md_text.contains("offline-deterministic-simulation"));
    assert!(md_text.contains("json_parser") && md_text.contains("dex_reflex"));
    assert!(md_text.contains("**GPT**") && md_text.contains("**Qwen**"));

    // 3. Disk write round-trip in isolated temp directory
    let tmp_dir = std::env::temp_dir().join(format!(
        "noesis_bench_leaderboard_test_{}",
        std::process::id()
    ));
    let (md_path, json_path) =
        write_leaderboard_files(&report, &tmp_dir).expect("write_leaderboard_files failed");
    assert_eq!(fs::read_to_string(&md_path).unwrap(), md_text);
    assert_eq!(fs::read_to_string(&json_path).unwrap(), json_text);
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_18_live_api_prompt_builder_and_slug_roundtrip() {
    let card = emit_llm_prompt_card();
    for id in TaskId::ALL {
        assert_eq!(TaskId::from_slug(id.slug()), Some(id));
        let spec = task_by_id(id);
        let prompt = build_live_zero_shot_prompt(&spec);
        assert!(
            prompt.contains(&card),
            "live prompt for `{}` must embed canonical !N2 prompt card",
            id.slug()
        );
        assert!(prompt.contains(id.slug()));
        assert!(prompt.contains(spec.zero_shot_prompt));
    }
    assert_eq!(TaskId::from_slug("nonexistent_task"), None);
}

#[test]
fn test_19_checked_in_leaderboard_artifacts_exist_and_parse() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bench")
        .join("leaderboard");
    let md_path = dir.join("LEADERBOARD.md");
    let json_path = dir.join("results.json");

    let md = fs::read_to_string(&md_path)
        .unwrap_or_else(|e| panic!("missing {}: {e}", md_path.display()));
    let raw_json = fs::read_to_string(&json_path)
        .unwrap_or_else(|e| panic!("missing {}: {e}", json_path.display()));

    let root = JsonParser::parse(&raw_json)
        .unwrap_or_else(|e| panic!("committed results.json invalid RFC 8259 JSON: {e}"));
    let obj = root.as_obj();
    assert_eq!(obj["mode"].as_str(), "offline-deterministic-simulation");
    let host = obj["host"].as_obj();
    assert_eq!(host["build_profile"].as_str(), "release");
    assert!(!host["quick_mode"].as_bool());
    assert_eq!(obj["tasks"].as_arr().len(), 10);
    assert_eq!(obj["model_profiles"].as_arr().len(), 5);
    assert!(obj["live_api_trials"].as_arr().is_empty());

    assert!(md.contains("Noesis-Bench"));
    assert!(md.contains("offline-deterministic-simulation"));
    assert!(md.contains("10 / 10 (100% Exact)"));
}

#[test]
fn legacy_live_requires_behavior_protocol() {
    // Run in a child so the test never mutates credentials/PATH for parallel tests.
    // A moved guard that tries a benchmark cannot build its temporary LLVM artifact.
    if std::env::var_os("NOESIS_TEST_LEGACY_LIVE_CHILD").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "legacy_live_requires_behavior_protocol",
                "--nocapture",
            ])
            .env_clear()
            .env("NOESIS_TEST_LEGACY_LIVE_CHILD", "1")
            .env("PATH", "/dev/null")
            .env("TMPDIR", "/dev/null")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return;
    }
    let config = HarnessConfig {
        quick: true,
        live_api: true,
        task_filter: Some(TaskId::RaySphere),
    };
    let err = run_full_harness(&config).err().expect("must reject --live");
    assert!(err.contains("paired behavioral"), "{err}");
}
