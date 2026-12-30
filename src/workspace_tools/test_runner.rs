//! Native Parallel `noesis test` Runner (`M7/PR-5`).
//!
//! Discovers `@test` and `test_*` functions across single `.noe` modules or entire
//! directories, formally verifies every module with [`verify_sys_module`] (0 `unsafe`),
//! JIT-compiles via Tier-1 [`JitModule`] in sub-millisecond latency, executes test
//! cases in parallel across CPU cores via [`WorkStealingPool`], supports deterministic
//! scalar property-test fuzzing & contract assertions, and emits both human-readable
//! Cargo-style summaries and strict RFC 8259 JSON agent reports.
//!
//! Zero external Cargo dependencies.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::is_sys_dialect;
use crate::jit::{JitArg, JitModule, JitValue};
use crate::mcp::json::JsonValue;
use crate::nir::lower_n2_module;
use crate::parallel::WorkStealingPool;
use crate::sys::ast::{ScalarType, SysType};
use crate::sys::{parse_sys_noe, verify_sys_module};

// ---------------------------------------------------------------------------
// Error & Configuration Types
// ---------------------------------------------------------------------------

/// Errors produced during test discovery or file loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestRunnerError {
    Io(String),
    InvalidInput(String),
}

impl fmt::Display for TestRunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "noesis test I/O error: {m}"),
            Self::InvalidInput(m) => write!(f, "noesis test input error: {m}"),
        }
    }
}

impl std::error::Error for TestRunnerError {}

/// Execution configuration for the parallel `noesis test` runner.
#[derive(Debug, Clone)]
pub struct TestRunnerConfig {
    /// Number of worker threads in [`WorkStealingPool`] (`0` = `available_parallelism()`).
    pub jobs: usize,
    /// Optional substring filter applied to `<module>::<fn_name>`.
    pub filter: Option<String>,
    /// Number of deterministic input cases to run for parameterized property tests.
    pub property_cases: usize,
    /// Deterministic PRNG seed for parameterized property tests.
    pub property_seed: u64,
    /// Stop launching new cases after the first failure when `true`.
    pub fail_fast: bool,
}

impl Default for TestRunnerConfig {
    fn default() -> Self {
        Self {
            jobs: 0,
            filter: None,
            property_cases: 32,
            property_seed: 0x4E4F_4553_4953_7E57,
            fail_fast: false,
        }
    }
}

impl TestRunnerConfig {
    pub fn with_jobs(mut self, jobs: usize) -> Self {
        self.jobs = jobs;
        self
    }

    pub fn with_filter(mut self, filter: impl Into<String>) -> Self {
        self.filter = Some(filter.into());
        self
    }

    pub fn with_property_cases(mut self, cases: usize) -> Self {
        self.property_cases = cases.max(1);
        self
    }
}

// ---------------------------------------------------------------------------
// Discovery Types & Helpers
// ---------------------------------------------------------------------------

/// Input unit representing a single `.noe` source module to test.
#[derive(Debug, Clone)]
pub struct TestModuleInput {
    pub module_name: String,
    pub file_path: Option<PathBuf>,
    pub source: String,
}

/// Discovered test function metadata prior to execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredTest {
    pub fn_name: String,
    pub line_no: usize,
    pub annotated: bool,
    pub property_cases_override: Option<usize>,
}

/// Execution outcome status of a single test case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestStatus {
    Passed,
    Failed,
    VerificationError,
    CompileError,
    Skipped,
}

impl TestStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::VerificationError => "verification_error",
            Self::CompileError => "compile_error",
            Self::Skipped => "skipped",
        }
    }
}

/// Detailed execution result for one discovered test function (or module verification failure).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCaseResult {
    pub module_name: String,
    pub file_path: Option<String>,
    pub fn_name: String,
    pub line_no: usize,
    pub status: TestStatus,
    pub passed: bool,
    pub duration_us: u64,
    pub compile_time_us: u64,
    pub eliminated_bounds_checks: usize,
    pub return_value: Option<String>,
    pub failure_message: Option<String>,
    pub property_cases_run: usize,
    pub worker_thread: String,
}

/// Aggregated report returned by the parallel `noesis test` runner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestSuiteReport {
    pub ok: bool,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub modules_tested: usize,
    pub worker_threads_configured: usize,
    pub total_duration_us: u64,
    pub total_compile_time_us: u64,
    pub total_eliminated_bounds_checks: usize,
    pub cases: Vec<TestCaseResult>,
}

impl TestSuiteReport {
    /// Renders a concise Cargo-style human-readable summary.
    pub fn render_human(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "running {} test{} across {} module{} ({} worker thread{})",
            self.total,
            if self.total == 1 { "" } else { "s" },
            self.modules_tested,
            if self.modules_tested == 1 { "" } else { "s" },
            self.worker_threads_configured,
            if self.worker_threads_configured == 1 {
                ""
            } else {
                "s"
            }
        );

        for c in &self.cases {
            let tag = match c.status {
                TestStatus::Passed => "ok",
                TestStatus::Failed => "FAILED",
                TestStatus::VerificationError => "VERIFY_ERR",
                TestStatus::CompileError => "COMPILE_ERR",
                TestStatus::Skipped => "ignored",
            };
            let prop_suffix = if c.property_cases_run > 1 {
                format!(", {} prop cases", c.property_cases_run)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "test {}::{} ... {} ({} us, {} BCs eliminated{})",
                c.module_name,
                c.fn_name,
                tag,
                c.duration_us,
                c.eliminated_bounds_checks,
                prop_suffix
            );
        }

        let failures: Vec<&TestCaseResult> = self.cases.iter().filter(|c| !c.passed).collect();
        if !failures.is_empty() {
            out.push_str("\nfailures:\n");
            for f in failures {
                let msg = f
                    .failure_message
                    .as_deref()
                    .unwrap_or("test assertion failed");
                let _ = writeln!(
                    out,
                    "  ---- {}::{} (line {}) ----\n  {msg}",
                    f.module_name, f.fn_name, f.line_no
                );
            }
        }

        let _ = writeln!(
            out,
            "\ntest result: {}. {} passed; {} failed; {} skipped; {} BCs eliminated (0 unsafe); finished in {:.2}ms",
            if self.ok { "ok" } else { "FAILED" },
            self.passed,
            self.failed,
            self.skipped,
            self.total_eliminated_bounds_checks,
            self.total_duration_us as f64 / 1000.0
        );
        out
    }

    /// Converts this report into a structured RFC 8259 [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        let cases_json: Vec<JsonValue> = self
            .cases
            .iter()
            .map(|c| {
                let mut m = BTreeMap::new();
                m.insert("module".to_string(), JsonValue::Str(c.module_name.clone()));
                m.insert(
                    "file".to_string(),
                    match &c.file_path {
                        Some(p) => JsonValue::Str(p.clone()),
                        None => JsonValue::Null,
                    },
                );
                m.insert("name".to_string(), JsonValue::Str(c.fn_name.clone()));
                m.insert("line".to_string(), JsonValue::UInt(c.line_no as u64));
                m.insert(
                    "status".to_string(),
                    JsonValue::Str(c.status.as_str().to_string()),
                );
                m.insert("passed".to_string(), JsonValue::Bool(c.passed));
                m.insert("duration_us".to_string(), JsonValue::UInt(c.duration_us));
                m.insert(
                    "compile_time_us".to_string(),
                    JsonValue::UInt(c.compile_time_us),
                );
                m.insert(
                    "eliminated_bcs".to_string(),
                    JsonValue::UInt(c.eliminated_bounds_checks as u64),
                );
                m.insert(
                    "return_value".to_string(),
                    match &c.return_value {
                        Some(v) => JsonValue::Str(v.clone()),
                        None => JsonValue::Null,
                    },
                );
                m.insert(
                    "failure_message".to_string(),
                    match &c.failure_message {
                        Some(e) => JsonValue::Str(e.clone()),
                        None => JsonValue::Null,
                    },
                );
                m.insert(
                    "property_cases_run".to_string(),
                    JsonValue::UInt(c.property_cases_run as u64),
                );
                m.insert(
                    "worker_thread".to_string(),
                    JsonValue::Str(c.worker_thread.clone()),
                );
                JsonValue::Object(m)
            })
            .collect();

        JsonValue::object([
            ("schema", JsonValue::Str("noesis.test.v1".to_string())),
            ("ok", JsonValue::Bool(self.ok)),
            ("total", JsonValue::UInt(self.total as u64)),
            ("passed", JsonValue::UInt(self.passed as u64)),
            ("failed", JsonValue::UInt(self.failed as u64)),
            ("skipped", JsonValue::UInt(self.skipped as u64)),
            (
                "modules_tested",
                JsonValue::UInt(self.modules_tested as u64),
            ),
            (
                "worker_threads",
                JsonValue::UInt(self.worker_threads_configured as u64),
            ),
            ("duration_us", JsonValue::UInt(self.total_duration_us)),
            (
                "compile_time_us",
                JsonValue::UInt(self.total_compile_time_us),
            ),
            (
                "eliminated_bcs",
                JsonValue::UInt(self.total_eliminated_bounds_checks as u64),
            ),
            ("unsafe_blocks", JsonValue::UInt(0)),
            ("tests", JsonValue::Array(cases_json)),
        ])
    }

    /// Serializes this report to compact, strict RFC 8259 JSON.
    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }
}

/// Recursively discovers all `.noe` files across one or more file/directory paths in
/// deterministic sorted order.
pub fn discover_noe_files(paths: &[PathBuf]) -> Result<Vec<PathBuf>, TestRunnerError> {
    let mut found = Vec::new();
    for p in paths {
        collect_noe_recursive(p, &mut found)?;
    }
    found.sort();
    found.dedup();
    Ok(found)
}

fn collect_noe_recursive(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), TestRunnerError> {
    if !path.exists() {
        return Err(TestRunnerError::Io(format!(
            "path does not exist: `{}`",
            path.display()
        )));
    }
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) == Some("noe") {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)
            .map_err(|e| {
                TestRunnerError::Io(format!("failed reading dir `{}`: {e}", path.display()))
            })?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for entry in entries {
            if let Some(name) = entry.file_name().and_then(|s| s.to_str()) {
                if name.starts_with('.') || name == "target" {
                    continue;
                }
            }
            collect_noe_recursive(&entry, out)?;
        }
    }
    Ok(())
}

/// Preprocesses bare `@test` / `@test(cases=N)` lines into comment lines (`// @test...`)
/// while preserving exact 1-based line numbers, and extracts all discovered test functions.
pub fn discover_test_functions(src: &str) -> (String, Vec<DiscoveredTest>) {
    let mut cleaned = String::with_capacity(src.len() + 32);
    let mut discovered = Vec::new();
    let mut pending_attr: Option<Option<usize>> = None;

    for (idx, raw) in src.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();

        if let Some(cases_opt) = parse_test_attr(trimmed) {
            pending_attr = Some(cases_opt);
            if trimmed.starts_with("//") {
                cleaned.push_str(raw);
            } else {
                cleaned.push_str("// ");
                cleaned.push_str(raw);
            }
            cleaned.push('\n');
            continue;
        }

        cleaned.push_str(raw);
        cleaned.push('\n');

        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }

        let code = match trimmed.split_once("//") {
            Some((before, _)) => before.trim(),
            None => trimmed,
        };
        let mut toks = code.split_whitespace();
        if toks.next() == Some("fn") {
            if let Some(name) = toks.next() {
                let annotated = pending_attr.is_some();
                let cases_override = pending_attr.take().flatten();
                if annotated || name.starts_with("test_") {
                    discovered.push(DiscoveredTest {
                        fn_name: name.to_string(),
                        line_no,
                        annotated,
                        property_cases_override: cases_override,
                    });
                }
            } else {
                pending_attr = None;
            }
        } else {
            pending_attr = None;
        }
    }

    (cleaned, discovered)
}

/// Parses `@test`, `// @test`, `@test(cases=64)`, `// @test(cases=64)`, or `// @proptest`.
fn parse_test_attr(trimmed: &str) -> Option<Option<usize>> {
    let body = trimmed.strip_prefix("//").map(str::trim).unwrap_or(trimmed);
    if body == "@test" || body == "@proptest" {
        return Some(None);
    }
    if let Some(inner) = body
        .strip_prefix("@test(")
        .and_then(|s| s.strip_suffix(')'))
        .or_else(|| {
            body.strip_prefix("@proptest(")
                .and_then(|s| s.strip_suffix(')'))
        })
    {
        for part in inner.split(',') {
            let p = part.trim();
            if let Some(val) = p.strip_prefix("cases=") {
                if let Ok(n) = val.trim().parse::<usize>() {
                    return Some(Some(n.max(1)));
                }
            }
        }
        return Some(None);
    }
    None
}

// ---------------------------------------------------------------------------
// Parallel Test Execution Engine
// ---------------------------------------------------------------------------

struct CompiledModuleSlot {
    module_name: String,
    file_path: Option<String>,
    jit: JitModule,
    fn_bcs: BTreeMap<String, usize>,
    fn_params: BTreeMap<String, Vec<SysType>>,
    compile_time_us: u64,
}

enum ScheduledItem {
    Executable {
        module: Arc<CompiledModuleSlot>,
        test: DiscoveredTest,
    },
    Immediate(TestCaseResult),
}

/// Runs all discovered `@test` / `test_*` functions inside a single `.noe` source string.
pub fn run_tests_from_source(
    module_name: impl Into<String>,
    source: &str,
    config: &TestRunnerConfig,
) -> TestSuiteReport {
    run_tests_from_modules(
        &[TestModuleInput {
            module_name: module_name.into(),
            file_path: None,
            source: source.to_string(),
        }],
        config,
    )
}

/// Discovers `.noe` files across `paths` (files and/or directories) and runs all tests in parallel.
pub fn run_tests_in_paths(
    paths: &[PathBuf],
    config: &TestRunnerConfig,
) -> Result<TestSuiteReport, TestRunnerError> {
    let files = discover_noe_files(paths)?;
    let mut inputs = Vec::with_capacity(files.len());
    for file in files {
        let source = fs::read_to_string(&file).map_err(|e| {
            TestRunnerError::Io(format!("failed reading `{}`: {e}", file.display()))
        })?;
        let module_name = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("module")
            .to_string();
        inputs.push(TestModuleInput {
            module_name,
            file_path: Some(file),
            source,
        });
    }
    Ok(run_tests_from_modules(&inputs, config))
}

/// Verifies, Tier-1 JIT-compiles, and executes all discovered tests across `modules` in parallel
/// using [`WorkStealingPool`].
pub fn run_tests_from_modules(
    modules: &[TestModuleInput],
    config: &TestRunnerConfig,
) -> TestSuiteReport {
    let suite_t0 = Instant::now();
    let num_workers = if config.jobs > 0 {
        config.jobs
    } else {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    };

    let mut scheduled: Vec<ScheduledItem> = Vec::new();
    let mut modules_tested = 0usize;
    let mut total_compile_time_us = 0u64;

    for m in modules {
        let (clean_src, discovered) = discover_test_functions(&m.source);
        if discovered.is_empty() {
            continue;
        }
        let filtered: Vec<DiscoveredTest> = discovered
            .into_iter()
            .filter(|t| match &config.filter {
                Some(pat) => {
                    let full = format!("{}::{}", m.module_name, t.fn_name);
                    full.contains(pat.as_str())
                }
                None => true,
            })
            .collect();
        if filtered.is_empty() {
            continue;
        }

        modules_tested += 1;
        let file_str = m
            .file_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        if !is_sys_dialect(&clean_src) {
            for t in filtered {
                scheduled.push(ScheduledItem::Immediate(TestCaseResult {
                    module_name: m.module_name.clone(),
                    file_path: file_str.clone(),
                    fn_name: t.fn_name,
                    line_no: t.line_no,
                    status: TestStatus::CompileError,
                    passed: false,
                    duration_us: 0,
                    compile_time_us: 0,
                    eliminated_bounds_checks: 0,
                    return_value: None,
                    failure_message: Some("noesis test requires `!N2` dialect modules".to_string()),
                    property_cases_run: 0,
                    worker_thread: current_thread_label(),
                }));
            }
            continue;
        }

        let sys_mod = match parse_sys_noe(&clean_src) {
            Ok(sm) => sm,
            Err(e) => {
                let err_msg = e.to_string();
                for t in filtered {
                    scheduled.push(ScheduledItem::Immediate(TestCaseResult {
                        module_name: m.module_name.clone(),
                        file_path: file_str.clone(),
                        fn_name: t.fn_name,
                        line_no: t.line_no,
                        status: TestStatus::CompileError,
                        passed: false,
                        duration_us: 0,
                        compile_time_us: 0,
                        eliminated_bounds_checks: 0,
                        return_value: None,
                        failure_message: Some(err_msg.clone()),
                        property_cases_run: 0,
                        worker_thread: current_thread_label(),
                    }));
                }
                continue;
            }
        };

        let cert = match verify_sys_module(&sys_mod) {
            Ok(c) => c,
            Err(e) => {
                let err_msg = e.to_string();
                for t in filtered {
                    scheduled.push(ScheduledItem::Immediate(TestCaseResult {
                        module_name: m.module_name.clone(),
                        file_path: file_str.clone(),
                        fn_name: t.fn_name,
                        line_no: t.line_no,
                        status: TestStatus::VerificationError,
                        passed: false,
                        duration_us: 0,
                        compile_time_us: 0,
                        eliminated_bounds_checks: 0,
                        return_value: None,
                        failure_message: Some(err_msg.clone()),
                        property_cases_run: 0,
                        worker_thread: current_thread_label(),
                    }));
                }
                continue;
            }
        };

        let fn_bcs: BTreeMap<String, usize> = cert
            .functions
            .iter()
            .map(|f| {
                (
                    f.name.clone(),
                    f.proven_loads + f.proven_stores + f.proven_q8_loads,
                )
            })
            .collect();
        let fn_params: BTreeMap<String, Vec<SysType>> = sys_mod
            .functions
            .iter()
            .map(|f| {
                (
                    f.name.clone(),
                    f.params.iter().map(|p| p.ty.clone()).collect(),
                )
            })
            .collect();

        let nir = match lower_n2_module(&sys_mod) {
            Ok(n) => n,
            Err(e) => {
                for t in filtered {
                    scheduled.push(ScheduledItem::Immediate(TestCaseResult {
                        module_name: m.module_name.clone(),
                        file_path: file_str.clone(),
                        fn_name: t.fn_name,
                        line_no: t.line_no,
                        status: TestStatus::CompileError,
                        passed: false,
                        duration_us: 0,
                        compile_time_us: 0,
                        eliminated_bounds_checks: 0,
                        return_value: None,
                        failure_message: Some(e.clone()),
                        property_cases_run: 0,
                        worker_thread: current_thread_label(),
                    }));
                }
                continue;
            }
        };

        let jit = match JitModule::compile(&nir) {
            Ok(j) => j,
            Err(e) => {
                let err_msg = e.to_string();
                for t in filtered {
                    scheduled.push(ScheduledItem::Immediate(TestCaseResult {
                        module_name: m.module_name.clone(),
                        file_path: file_str.clone(),
                        fn_name: t.fn_name,
                        line_no: t.line_no,
                        status: TestStatus::CompileError,
                        passed: false,
                        duration_us: 0,
                        compile_time_us: 0,
                        eliminated_bounds_checks: 0,
                        return_value: None,
                        failure_message: Some(err_msg.clone()),
                        property_cases_run: 0,
                        worker_thread: current_thread_label(),
                    }));
                }
                continue;
            }
        };

        let compile_time_us = jit.compile_time_us();
        total_compile_time_us = total_compile_time_us.saturating_add(compile_time_us);

        let slot = Arc::new(CompiledModuleSlot {
            module_name: m.module_name.clone(),
            file_path: file_str,
            jit,
            fn_bcs,
            fn_params,
            compile_time_us,
        });

        for t in filtered {
            scheduled.push(ScheduledItem::Executable {
                module: Arc::clone(&slot),
                test: t,
            });
        }
    }

    let total = scheduled.len();
    let results_buf: Vec<Mutex<Option<TestCaseResult>>> =
        (0..total).map(|_| Mutex::new(None)).collect();
    let failed_flag = std::sync::atomic::AtomicBool::new(false);

    if total > 0 {
        let pool = WorkStealingPool::new(num_workers);
        pool.par_for(total, 1, |start, end| {
            for idx in start..end {
                let res = match &scheduled[idx] {
                    ScheduledItem::Immediate(r) => {
                        if !r.passed {
                            failed_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        r.clone()
                    }
                    ScheduledItem::Executable { module, test } => {
                        if config.fail_fast
                            && failed_flag.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            TestCaseResult {
                                module_name: module.module_name.clone(),
                                file_path: module.file_path.clone(),
                                fn_name: test.fn_name.clone(),
                                line_no: test.line_no,
                                status: TestStatus::Skipped,
                                passed: true,
                                duration_us: 0,
                                compile_time_us: module.compile_time_us,
                                eliminated_bounds_checks: module
                                    .fn_bcs
                                    .get(&test.fn_name)
                                    .copied()
                                    .unwrap_or(0),
                                return_value: None,
                                failure_message: None,
                                property_cases_run: 0,
                                worker_thread: current_thread_label(),
                            }
                        } else {
                            let r = execute_single_test(module, test, config);
                            if !r.passed {
                                failed_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            r
                        }
                    }
                };
                *results_buf[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            }
        });
    }

    let cases: Vec<TestCaseResult> = results_buf
        .into_iter()
        .filter_map(|m| m.into_inner().ok().flatten())
        .collect();

    let passed = cases
        .iter()
        .filter(|c| c.status == TestStatus::Passed)
        .count();
    let skipped = cases
        .iter()
        .filter(|c| c.status == TestStatus::Skipped)
        .count();
    let failed = cases.len().saturating_sub(passed + skipped);
    let total_eliminated_bounds_checks = cases.iter().map(|c| c.eliminated_bounds_checks).sum();

    TestSuiteReport {
        ok: failed == 0,
        total: cases.len(),
        passed,
        failed,
        skipped,
        modules_tested,
        worker_threads_configured: num_workers,
        total_duration_us: suite_t0.elapsed().as_micros() as u64,
        total_compile_time_us,
        total_eliminated_bounds_checks,
        cases,
    }
}

fn execute_single_test(
    module: &CompiledModuleSlot,
    test: &DiscoveredTest,
    config: &TestRunnerConfig,
) -> TestCaseResult {
    let t0 = Instant::now();
    let bcs = module.fn_bcs.get(&test.fn_name).copied().unwrap_or(0);
    let params = module
        .fn_params
        .get(&test.fn_name)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let worker = current_thread_label();

    if params.is_empty() {
        match module.jit.call_dynamic(&test.fn_name, &[]) {
            Ok(val) => {
                let (passed, failure_message) = evaluate_test_return(&val);
                TestCaseResult {
                    module_name: module.module_name.clone(),
                    file_path: module.file_path.clone(),
                    fn_name: test.fn_name.clone(),
                    line_no: test.line_no,
                    status: if passed {
                        TestStatus::Passed
                    } else {
                        TestStatus::Failed
                    },
                    passed,
                    duration_us: t0.elapsed().as_micros() as u64,
                    compile_time_us: module.compile_time_us,
                    eliminated_bounds_checks: bcs,
                    return_value: Some(val.to_string()),
                    failure_message,
                    property_cases_run: 1,
                    worker_thread: worker,
                }
            }
            Err(e) => TestCaseResult {
                module_name: module.module_name.clone(),
                file_path: module.file_path.clone(),
                fn_name: test.fn_name.clone(),
                line_no: test.line_no,
                status: TestStatus::Failed,
                passed: false,
                duration_us: t0.elapsed().as_micros() as u64,
                compile_time_us: module.compile_time_us,
                eliminated_bounds_checks: bcs,
                return_value: None,
                failure_message: Some(e.to_string()),
                property_cases_run: 1,
                worker_thread: worker,
            },
        }
    } else {
        // Parameterized property test over deterministic edge + SplitMix64 scalar cases.
        let mut scalar_params = Vec::with_capacity(params.len());
        for (p_idx, ty) in params.iter().enumerate() {
            match ty {
                SysType::Scalar(s) => scalar_params.push(*s),
                other => {
                    return TestCaseResult {
                        module_name: module.module_name.clone(),
                        file_path: module.file_path.clone(),
                        fn_name: test.fn_name.clone(),
                        line_no: test.line_no,
                        status: TestStatus::Failed,
                        passed: false,
                        duration_us: t0.elapsed().as_micros() as u64,
                        compile_time_us: module.compile_time_us,
                        eliminated_bounds_checks: bcs,
                        return_value: None,
                        failure_message: Some(format!(
                            "parameter #{} of `{}` has non-scalar type `{}` (unsupported for auto property generation)",
                            p_idx,
                            test.fn_name,
                            other.display_name()
                        )),
                        property_cases_run: 0,
                        worker_thread: worker,
                    };
                }
            }
        }

        let num_cases = test
            .property_cases_override
            .unwrap_or(config.property_cases)
            .max(1);
        let mut rng = SplitMix64::new(config.property_seed ^ fnv1a_64(test.fn_name.as_bytes()));
        let mut last_val = None;

        for case_idx in 0..num_cases {
            let args: Vec<JitArg> = scalar_params
                .iter()
                .map(|&s| generate_property_arg(s, case_idx, &mut rng))
                .collect();
            match module.jit.call_dynamic(&test.fn_name, &args) {
                Ok(val) => {
                    let (passed, reason) = evaluate_test_return(&val);
                    last_val = Some(val.to_string());
                    if !passed {
                        let args_desc = args
                            .iter()
                            .enumerate()
                            .map(|(i, a)| format!("%{i}={a:?}"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        return TestCaseResult {
                            module_name: module.module_name.clone(),
                            file_path: module.file_path.clone(),
                            fn_name: test.fn_name.clone(),
                            line_no: test.line_no,
                            status: TestStatus::Failed,
                            passed: false,
                            duration_us: t0.elapsed().as_micros() as u64,
                            compile_time_us: module.compile_time_us,
                            eliminated_bounds_checks: bcs,
                            return_value: last_val,
                            failure_message: Some(format!(
                                "property falsified on case #{case_idx} with ({args_desc}): {}",
                                reason.unwrap_or_else(|| "assertion failed".to_string())
                            )),
                            property_cases_run: case_idx + 1,
                            worker_thread: worker,
                        };
                    }
                }
                Err(e) => {
                    return TestCaseResult {
                        module_name: module.module_name.clone(),
                        file_path: module.file_path.clone(),
                        fn_name: test.fn_name.clone(),
                        line_no: test.line_no,
                        status: TestStatus::Failed,
                        passed: false,
                        duration_us: t0.elapsed().as_micros() as u64,
                        compile_time_us: module.compile_time_us,
                        eliminated_bounds_checks: bcs,
                        return_value: None,
                        failure_message: Some(e.to_string()),
                        property_cases_run: case_idx + 1,
                        worker_thread: worker,
                    };
                }
            }
        }

        TestCaseResult {
            module_name: module.module_name.clone(),
            file_path: module.file_path.clone(),
            fn_name: test.fn_name.clone(),
            line_no: test.line_no,
            status: TestStatus::Passed,
            passed: true,
            duration_us: t0.elapsed().as_micros() as u64,
            compile_time_us: module.compile_time_us,
            eliminated_bounds_checks: bcs,
            return_value: last_val,
            failure_message: None,
            property_cases_run: num_cases,
            worker_thread: worker,
        }
    }
}

/// Evaluates whether a test function's return [`JitValue`] signifies PASS or FAIL:
/// - `bool`: `true` passes, `false` fails
/// - integer (`i8..i128`, `u8..u128`, `usize`): `0` passes (POSIX convention), non-zero fails
/// - `res<T, E>`: `ResOk(_)` passes, `ResErr(e)` fails
/// - `void`: passes
pub fn evaluate_test_return(val: &JitValue) -> (bool, Option<String>) {
    match val {
        JitValue::Bool(true) | JitValue::Void | JitValue::ResOk(_) => (true, None),
        JitValue::Bool(false) => (false, Some("expected `true`, got `false`".to_string())),
        JitValue::I8(0)
        | JitValue::I16(0)
        | JitValue::I32(0)
        | JitValue::I64(0)
        | JitValue::I128(0)
        | JitValue::U8(0)
        | JitValue::U16(0)
        | JitValue::U32(0)
        | JitValue::U64(0)
        | JitValue::U128(0)
        | JitValue::Usize(0) => (true, None),
        JitValue::I8(_)
        | JitValue::I16(_)
        | JitValue::I32(_)
        | JitValue::I64(_)
        | JitValue::I128(_)
        | JitValue::U8(_)
        | JitValue::U16(_)
        | JitValue::U32(_)
        | JitValue::U64(_)
        | JitValue::U128(_)
        | JitValue::Usize(_) => (
            false,
            Some(format!("returned non-zero exit code `{val}` (expected `0`)")),
        ),
        JitValue::ResErr(e) => (
            false,
            Some(format!("returned `err({e})` (expected `ok(...)`)")),
        ),
        other => (
            false,
            Some(format!(
                "unsupported test return value `{other}` (expected `bool`, integer == 0, `res<T, E>`, or `void`)"
            )),
        ),
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn generate_property_arg(ty: ScalarType, case_idx: usize, rng: &mut SplitMix64) -> JitArg {
    let raw = rng.next_u64();
    match ty {
        ScalarType::Bool => JitArg::Bool((case_idx & 1) == 1 || (raw & 1) == 1),
        ScalarType::I8 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => -1,
                _ => ((raw % 121) as i8) - 60,
            };
            JitArg::I8(v)
        }
        ScalarType::I16 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => -1,
                _ => ((raw % 2001) as i16) - 1000,
            };
            JitArg::I16(v)
        }
        ScalarType::I32 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => -1,
                3 => 42,
                _ => ((raw % 200_001) as i32) - 100_000,
            };
            JitArg::I32(v)
        }
        ScalarType::I64 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => -1,
                3 => 42,
                _ => ((raw % 200_001) as i64) - 100_000,
            };
            JitArg::I64(v)
        }
        ScalarType::I128 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => -1,
                _ => ((raw % 200_001) as i128) - 100_000,
            };
            JitArg::I128(v)
        }
        ScalarType::U8 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => 255,
                _ => (raw % 256) as u8,
            };
            JitArg::U8(v)
        }
        ScalarType::U16 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => 42,
                _ => (raw % 4096) as u16,
            };
            JitArg::U16(v)
        }
        ScalarType::U32 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => 42,
                _ => (raw % 100_000) as u32,
            };
            JitArg::U32(v)
        }
        ScalarType::U64 => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => 42,
                _ => raw % 100_000,
            };
            JitArg::U64(v)
        }
        ScalarType::U128 => JitArg::U128(u128::from(raw % 100_000)),
        ScalarType::Usize => {
            let v = match case_idx {
                0 => 0,
                1 => 1,
                2 => 16,
                _ => (raw % 1024) as usize,
            };
            JitArg::Usize(v)
        }
        ScalarType::F32 => {
            let v = match case_idx {
                0 => 0.0f32,
                1 => 1.0f32,
                2 => -1.0f32,
                _ => ((raw % 20_001) as f32 - 10_000.0) * 0.1,
            };
            JitArg::F32(v)
        }
        ScalarType::F64 => {
            let v = match case_idx {
                0 => 0.0f64,
                1 => 1.0f64,
                2 => -1.0f64,
                _ => ((raw % 20_001) as f64 - 10_000.0) * 0.1,
            };
            JitArg::F64(v)
        }
        ScalarType::F16 | ScalarType::BF16 => JitArg::F16(0),
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn current_thread_label() -> String {
    thread::current()
        .name()
        .map(str::to_string)
        .unwrap_or_else(|| format!("{:?}", thread::current().id()))
}
