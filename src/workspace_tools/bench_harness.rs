//! Native Statistical `noesis bench` Microbenchmark Harness (`M7/PR-5`).
//!
//! Benchmarks verified `!N2` functions natively via either:
//! - **Tier-1 `JitModule`**: sub-millisecond in-memory x86_64 native execution
//!   (supports both 0-argument `bench_*` / `@bench` functions and arbitrary [`JitArg`] slices/scalars).
//! - **Tier-2 LLVM 18 `.so`**: `-O3 -march=native` shared library compiled via
//!   [`compile_nir_llvm`] and invoked via RAII `dlopen`/`dlsym`.
//!
//! Computes warmup + `N` timed iterations, exact `min`, `max`, `mean`, `median` (P50),
//! `P95`, `P99`, sample `stddev`, and `ops_per_sec` throughput; saves/loads strict
//! RFC 8259 JSON baselines; and emits colored or structured statistical regression diff
//! reports (`+12.4% faster` / `-15.0% REGRESSION` with configurable threshold & Welch's t-stat).
//!
//! Zero external Cargo dependencies.

use std::collections::BTreeMap;
#[cfg(unix)]
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt::{self, Write as _};
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::jit::{JitArg, JitModule};
use crate::mcp::json::{parse_json, JsonValue};
use crate::nir::llvm::{compile_nir_llvm, CrateType, LlvmBuildOptions, TargetSpec};
use crate::nir::lower_n2_module;
#[cfg(unix)]
use crate::sys::ast::ScalarType;
use crate::sys::ast::SysType;
use crate::sys::{parse_sys_noe, verify_sys_module};

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(unix)]
const RTLD_NOW: c_int = 2;

static BENCH_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Error & Configuration Types
// ---------------------------------------------------------------------------

/// Errors produced during benchmark discovery, compilation, execution, or baseline I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchError {
    Frontend(String),
    Compile(String),
    Runtime(String),
    Json(String),
    Io(String),
}

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frontend(m) => write!(f, "noesis bench frontend error: {m}"),
            Self::Compile(m) => write!(f, "noesis bench compile error: {m}"),
            Self::Runtime(m) => write!(f, "noesis bench runtime error: {m}"),
            Self::Json(m) => write!(f, "noesis bench JSON error: {m}"),
            Self::Io(m) => write!(f, "noesis bench I/O error: {m}"),
        }
    }
}

impl std::error::Error for BenchError {}

/// Execution backend selected for `noesis bench`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchBackend {
    /// Sub-millisecond Tier-1 pure-Rust x86_64 [`JitModule`].
    JitTier1,
    /// Full optimizing Tier-2 LLVM 18 `-O3 -march=native` shared library (`.so`).
    LlvmTier2,
}

impl BenchBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::JitTier1 => "jit-tier1",
            Self::LlvmTier2 => "llvm-tier2",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "jit" | "jit-tier1" | "tier1" => Some(Self::JitTier1),
            "llvm" | "llvm-tier2" | "tier2" => Some(Self::LlvmTier2),
            _ => None,
        }
    }
}

/// Configuration for the statistical microbenchmark harness.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    /// Unmeasured warmup iterations executed before sampling.
    pub warmup_iters: usize,
    /// Number of timed measurement samples collected.
    pub sample_iters: usize,
    /// Number of inner invocations batched per timed sample (`>= 1`).
    pub inner_batch: usize,
    /// Native execution backend (`JitTier1` or `LlvmTier2`).
    pub backend: BenchBackend,
    /// Optional substring filter on benchmark names.
    pub filter: Option<String>,
    /// Percentage threshold for classifying regressions / improvements (default `5.0%`).
    pub regression_threshold_pct: f64,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            warmup_iters: 32,
            sample_iters: 200,
            inner_batch: 1,
            backend: BenchBackend::JitTier1,
            filter: None,
            regression_threshold_pct: 5.0,
        }
    }
}

impl BenchConfig {
    pub fn with_warmup(mut self, warmup_iters: usize) -> Self {
        self.warmup_iters = warmup_iters;
        self
    }

    pub fn with_samples(mut self, sample_iters: usize) -> Self {
        self.sample_iters = sample_iters.max(1);
        self
    }

    pub fn with_inner_batch(mut self, inner_batch: usize) -> Self {
        self.inner_batch = inner_batch.max(1);
        self
    }

    pub fn with_backend(mut self, backend: BenchBackend) -> Self {
        self.backend = backend;
        self
    }

    pub fn with_threshold_pct(mut self, pct: f64) -> Self {
        self.regression_threshold_pct = pct.abs();
        self
    }
}

// ---------------------------------------------------------------------------
// Statistical Metrics & Computation
// ---------------------------------------------------------------------------

/// Summary statistics over `iterations` timed samples (in nanoseconds per single invocation).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchStats {
    pub iterations: usize,
    pub inner_batch: usize,
    pub total_ns: u64,
    pub min_ns: f64,
    pub max_ns: f64,
    pub mean_ns: f64,
    pub median_ns: f64,
    pub p95_ns: f64,
    pub p99_ns: f64,
    pub stddev_ns: f64,
    pub ops_per_sec: f64,
}

/// Computes exact statistical quantiles (`min`, `max`, `mean`, `median`/P50, `P95`, `P99`,
/// sample `stddev`, and `ops_per_sec`) from a slice of per-operation nanosecond timings.
pub fn compute_stats(samples_ns: &[f64], inner_batch: usize, total_ns: u64) -> BenchStats {
    if samples_ns.is_empty() {
        return BenchStats {
            iterations: 0,
            inner_batch: inner_batch.max(1),
            total_ns,
            min_ns: 0.0,
            max_ns: 0.0,
            mean_ns: 0.0,
            median_ns: 0.0,
            p95_ns: 0.0,
            p99_ns: 0.0,
            stddev_ns: 0.0,
            ops_per_sec: 0.0,
        };
    }

    let mut sorted: Vec<f64> = samples_ns
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    if sorted.is_empty() {
        sorted.push(0.0);
    }
    sorted.sort_by(|a, b| a.total_cmp(b));

    let n = sorted.len();
    let min_ns = sorted[0];
    let max_ns = sorted[n - 1];
    let sum: f64 = sorted.iter().sum();
    let mean_ns = sum / (n as f64);

    let variance = if n > 1 {
        let sq_sum: f64 = sorted.iter().map(|&x| (x - mean_ns) * (x - mean_ns)).sum();
        sq_sum / ((n - 1) as f64)
    } else {
        0.0
    };
    let stddev_ns = variance.max(0.0).sqrt();

    let median_ns = percentile_sorted(&sorted, 50.0);
    let p95_ns = percentile_sorted(&sorted, 95.0);
    let p99_ns = percentile_sorted(&sorted, 99.0);
    let denom = if median_ns > 0.0 {
        median_ns
    } else if mean_ns > 0.0 {
        mean_ns
    } else {
        1e-9
    };
    let ops_per_sec = 1_000_000_000.0 / denom;

    BenchStats {
        iterations: n,
        inner_batch: inner_batch.max(1),
        total_ns,
        min_ns,
        max_ns,
        mean_ns,
        median_ns,
        p95_ns,
        p99_ns,
        stddev_ns,
        ops_per_sec,
    }
}

/// Linearly interpolated percentile on a non-empty sorted slice (`0.0 <= p <= 100.0`).
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0);
    let rank = (clamped / 100.0) * ((n - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = rank - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Benchmark measurement result for a single `!N2` kernel / function.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchResult {
    pub name: String,
    pub backend: BenchBackend,
    pub compile_time_us: u64,
    pub eliminated_bounds_checks: usize,
    pub stats: BenchStats,
}

impl BenchResult {
    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::object([
            ("name", JsonValue::Str(self.name.clone())),
            ("backend", JsonValue::Str(self.backend.as_str().to_string())),
            ("compile_time_us", JsonValue::UInt(self.compile_time_us)),
            (
                "eliminated_bcs",
                JsonValue::UInt(self.eliminated_bounds_checks as u64),
            ),
            ("iterations", JsonValue::UInt(self.stats.iterations as u64)),
            (
                "inner_batch",
                JsonValue::UInt(self.stats.inner_batch as u64),
            ),
            ("total_ns", JsonValue::UInt(self.stats.total_ns)),
            ("min_ns", JsonValue::Float(self.stats.min_ns)),
            ("max_ns", JsonValue::Float(self.stats.max_ns)),
            ("mean_ns", JsonValue::Float(self.stats.mean_ns)),
            ("median_ns", JsonValue::Float(self.stats.median_ns)),
            ("p95_ns", JsonValue::Float(self.stats.p95_ns)),
            ("p99_ns", JsonValue::Float(self.stats.p99_ns)),
            ("stddev_ns", JsonValue::Float(self.stats.stddev_ns)),
            ("ops_per_sec", JsonValue::Float(self.stats.ops_per_sec)),
        ])
    }

    pub fn from_json_value(val: &JsonValue) -> Result<Self, BenchError> {
        let name = val
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| BenchError::Json("missing string field `name`".to_string()))?
            .to_string();
        let backend_s = val
            .get("backend")
            .and_then(JsonValue::as_str)
            .unwrap_or("jit-tier1");
        let backend = BenchBackend::parse(backend_s).unwrap_or(BenchBackend::JitTier1);
        let compile_time_us = val
            .get("compile_time_us")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let eliminated_bounds_checks = val
            .get("eliminated_bcs")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);

        let req_f64 = |key: &str| -> Result<f64, BenchError> {
            val.get(key)
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| BenchError::Json(format!("missing numeric field `{key}`")))
        };

        let stats = BenchStats {
            iterations: val
                .get("iterations")
                .and_then(JsonValue::as_usize)
                .unwrap_or(1),
            inner_batch: val
                .get("inner_batch")
                .and_then(JsonValue::as_usize)
                .unwrap_or(1),
            total_ns: val.get("total_ns").and_then(JsonValue::as_u64).unwrap_or(0),
            min_ns: req_f64("min_ns")?,
            max_ns: val.get("max_ns").and_then(JsonValue::as_f64).unwrap_or(0.0),
            mean_ns: req_f64("mean_ns")?,
            median_ns: req_f64("median_ns")?,
            p95_ns: req_f64("p95_ns")?,
            p99_ns: req_f64("p99_ns")?,
            stddev_ns: req_f64("stddev_ns")?,
            ops_per_sec: req_f64("ops_per_sec")?,
        };

        Ok(Self {
            name,
            backend,
            compile_time_us,
            eliminated_bounds_checks,
            stats,
        })
    }
}

/// Complete suite report emitted by `noesis bench`.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchSuiteReport {
    pub suite_name: String,
    pub backend: BenchBackend,
    pub results: Vec<BenchResult>,
}

impl BenchSuiteReport {
    /// Renders a clean human-readable benchmark table.
    pub fn render_human(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "running {} benchmark{} [{}] (backend: {})",
            self.results.len(),
            if self.results.len() == 1 { "" } else { "s" },
            self.suite_name,
            self.backend.as_str()
        );
        for r in &self.results {
            let _ = writeln!(
                out,
                "bench {:<28} ... median {:>9.2} ns | mean {:>9.2} ns | p95 {:>9.2} ns | p99 {:>9.2} ns | ±{:>7.2} ns | {:>12.1} ops/s",
                r.name,
                r.stats.median_ns,
                r.stats.mean_ns,
                r.stats.p95_ns,
                r.stats.p99_ns,
                r.stats.stddev_ns,
                r.stats.ops_per_sec
            );
        }
        out
    }

    /// Converts this report to a strict RFC 8259 [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        let arr: Vec<JsonValue> = self
            .results
            .iter()
            .map(BenchResult::to_json_value)
            .collect();
        JsonValue::object([
            ("schema", JsonValue::Str("noesis.bench.v1".to_string())),
            ("suite", JsonValue::Str(self.suite_name.clone())),
            ("backend", JsonValue::Str(self.backend.as_str().to_string())),
            ("results", JsonValue::Array(arr)),
        ])
    }

    /// Serializes this report to compact RFC 8259 JSON.
    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }
}

// ---------------------------------------------------------------------------
// Core Benchmarking Runners (Closure, Tier-1 JIT, Tier-2 LLVM `.so`)
// ---------------------------------------------------------------------------

/// Runs warmup + `sample_iters` timed batches of `f`, returning exact [`BenchStats`].
pub fn bench_closure<R>(config: &BenchConfig, mut f: impl FnMut() -> R) -> BenchStats {
    let batch = config.inner_batch.max(1);
    for _ in 0..config.warmup_iters {
        black_box(f());
    }

    let n = config.sample_iters.max(1);
    let mut samples = Vec::with_capacity(n);
    let total_t0 = Instant::now();
    for _ in 0..n {
        let t0 = Instant::now();
        for _ in 0..batch {
            black_box(f());
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        samples.push(elapsed_ns / (batch as f64));
    }
    let total_ns = total_t0.elapsed().as_nanos() as u64;
    compute_stats(&samples, batch, total_ns)
}

/// Benchmarks a specific compiled function inside a live Tier-1 [`JitModule`] with arbitrary [`JitArg`]s.
pub fn bench_jit_function(
    jit: &JitModule,
    fn_name: &str,
    args: &[JitArg],
    eliminated_bcs: usize,
    config: &BenchConfig,
) -> Result<BenchResult, BenchError> {
    // Validate invocation once before timing loop so errors are surfaced cleanly.
    jit.call_dynamic(fn_name, args)
        .map_err(|e| BenchError::Runtime(e.to_string()))?;

    let stats = bench_closure(config, || {
        jit.call_dynamic(fn_name, args).expect("validated JIT call")
    });

    Ok(BenchResult {
        name: fn_name.to_string(),
        backend: BenchBackend::JitTier1,
        compile_time_us: jit.compile_time_us(),
        eliminated_bounds_checks: eliminated_bcs,
        stats,
    })
}

/// Discovers benchmark functions in a `!N2` source string (`fn bench_*` or `// @bench` / `@bench` annotated).
pub fn discover_bench_functions(src: &str) -> (String, Vec<String>) {
    let mut cleaned = String::with_capacity(src.len() + 32);
    let mut found = Vec::new();
    let mut pending_attr = false;

    for raw in src.lines() {
        let trimmed = raw.trim();
        let attr_body = trimmed.strip_prefix("//").map(str::trim).unwrap_or(trimmed);
        if attr_body == "@bench" {
            pending_attr = true;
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
                if pending_attr || name.starts_with("bench_") {
                    found.push(name.to_string());
                }
            }
            pending_attr = false;
        } else {
            pending_attr = false;
        }
    }

    (cleaned, found)
}

/// Verifies, compiles (Tier-1 JIT or Tier-2 LLVM `.so`), and benchmarks all discovered
/// 0-argument `bench_*` / `@bench` functions inside a `!N2` source module.
pub fn bench_source_suite(
    suite_name: impl Into<String>,
    source: &str,
    config: &BenchConfig,
) -> Result<BenchSuiteReport, BenchError> {
    let suite_name = suite_name.into();
    let (clean_src, discovered) = discover_bench_functions(source);
    let targets: Vec<String> = discovered
        .into_iter()
        .filter(|name| match &config.filter {
            Some(pat) => name.contains(pat.as_str()),
            None => true,
        })
        .collect();

    let sys_mod = parse_sys_noe(&clean_src).map_err(|e| BenchError::Frontend(e.to_string()))?;
    let cert = verify_sys_module(&sys_mod).map_err(|e| BenchError::Frontend(e.to_string()))?;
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
    let fn_sigs: BTreeMap<String, (usize, SysType)> = sys_mod
        .functions
        .iter()
        .map(|f| (f.name.clone(), (f.params.len(), f.ret_type.clone())))
        .collect();

    let nir = lower_n2_module(&sys_mod).map_err(BenchError::Frontend)?;

    let mut results = Vec::with_capacity(targets.len());
    match config.backend {
        BenchBackend::JitTier1 => {
            let jit = JitModule::compile(&nir).map_err(|e| BenchError::Compile(e.to_string()))?;
            for fn_name in &targets {
                let (arity, _) = fn_sigs.get(fn_name).cloned().ok_or_else(|| {
                    BenchError::Runtime(format!("benchmark function `{fn_name}` not found"))
                })?;
                if arity != 0 {
                    return Err(BenchError::Runtime(format!(
                        "auto-discovered benchmark `{fn_name}` must take 0 parameters (found {arity}); use `bench_jit_function` for parameterized kernels"
                    )));
                }
                let bcs = fn_bcs.get(fn_name).copied().unwrap_or(0);
                results.push(bench_jit_function(&jit, fn_name, &[], bcs, config)?);
            }
        }
        BenchBackend::LlvmTier2 => {
            let t0 = Instant::now();
            let seq = BENCH_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let so_path =
                std::env::temp_dir().join(format!("noesis_bench_{}_{seq}.so", std::process::id()));
            let opts = LlvmBuildOptions {
                target: TargetSpec::host(),
                crate_type: CrateType::Cdylib,
                symbol_prefix: "noesis".to_string(),
                run_nir_opt: true,
                ..LlvmBuildOptions::default()
            };
            compile_nir_llvm(&nir, &opts, &so_path)
                .map_err(|e| BenchError::Compile(e.to_string()))?;
            let compile_time_us = t0.elapsed().as_micros() as u64;

            let loaded = LoadedBenchLib::open(&so_path)?;
            for fn_name in &targets {
                let (arity, ret_ty) = fn_sigs.get(fn_name).cloned().ok_or_else(|| {
                    BenchError::Runtime(format!("benchmark function `{fn_name}` not found"))
                })?;
                if arity != 0 {
                    return Err(BenchError::Runtime(format!(
                        "Tier-2 LLVM benchmark `{fn_name}` must take 0 parameters (found {arity})"
                    )));
                }
                let sym = format!("noesis_{fn_name}");
                let stats = loaded.bench_zero_arg(&sym, &ret_ty, config)?;
                let bcs = fn_bcs.get(fn_name).copied().unwrap_or(0);
                results.push(BenchResult {
                    name: fn_name.clone(),
                    backend: BenchBackend::LlvmTier2,
                    compile_time_us,
                    eliminated_bounds_checks: bcs,
                    stats,
                });
            }
        }
    }

    Ok(BenchSuiteReport {
        suite_name,
        backend: config.backend,
        results,
    })
}

/// RAII wrapper around POSIX `dlopen`/`dlclose` + temporary `.so` cleanup for Tier-2 LLVM benchmarks.
struct LoadedBenchLib {
    #[cfg(unix)]
    handle: *mut c_void,
    path: PathBuf,
}

impl LoadedBenchLib {
    #[cfg(unix)]
    fn open(path: &Path) -> Result<Self, BenchError> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| BenchError::Runtime("invalid shared library path".to_string()))?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let err = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            let _ = fs::remove_file(path);
            return Err(BenchError::Runtime(format!(
                "dlopen `{}` failed: {err}",
                path.display()
            )));
        }
        Ok(Self {
            handle,
            path: path.to_path_buf(),
        })
    }

    #[cfg(not(unix))]
    fn open(path: &Path) -> Result<Self, BenchError> {
        let _ = path;
        Err(BenchError::Runtime(
            "Tier-2 LLVM dlopen benchmarking is supported on Unix hosts".to_string(),
        ))
    }

    #[cfg(unix)]
    fn bench_zero_arg(
        &self,
        symbol: &str,
        ret_ty: &SysType,
        config: &BenchConfig,
    ) -> Result<BenchStats, BenchError> {
        let c_sym = CString::new(symbol)
            .map_err(|_| BenchError::Runtime(format!("invalid symbol `{symbol}`")))?;
        let ptr = unsafe { dlsym(self.handle, c_sym.as_ptr()) };
        if ptr.is_null() {
            return Err(BenchError::Runtime(format!(
                "symbol `{symbol}` not found in `{}`",
                self.path.display()
            )));
        }

        let stats = match ret_ty {
            SysType::Void => {
                let f: unsafe extern "C" fn() = unsafe { std::mem::transmute(ptr) };
                bench_closure(config, || unsafe { f() })
            }
            SysType::Scalar(ScalarType::F32) => {
                let f: unsafe extern "C" fn() -> f32 = unsafe { std::mem::transmute(ptr) };
                bench_closure(config, || unsafe { f() })
            }
            SysType::Scalar(ScalarType::F64) => {
                let f: unsafe extern "C" fn() -> f64 = unsafe { std::mem::transmute(ptr) };
                bench_closure(config, || unsafe { f() })
            }
            SysType::Scalar(
                ScalarType::I8
                | ScalarType::I16
                | ScalarType::I32
                | ScalarType::I64
                | ScalarType::U8
                | ScalarType::U16
                | ScalarType::U32
                | ScalarType::U64
                | ScalarType::Usize
                | ScalarType::Bool,
            ) => {
                let f: unsafe extern "C" fn() -> u64 = unsafe { std::mem::transmute(ptr) };
                bench_closure(config, || unsafe { f() })
            }
            other => {
                return Err(BenchError::Runtime(format!(
                    "Tier-2 LLVM 0-arg benchmark `{symbol}` has unsupported return type `{}`",
                    other.display_name()
                )));
            }
        };
        Ok(stats)
    }

    #[cfg(not(unix))]
    fn bench_zero_arg(
        &self,
        _symbol: &str,
        _ret_ty: &SysType,
        _config: &BenchConfig,
    ) -> Result<BenchStats, BenchError> {
        Err(BenchError::Runtime(
            "Tier-2 LLVM dlopen benchmarking is supported on Unix hosts".to_string(),
        ))
    }
}

impl Drop for LoadedBenchLib {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

// ---------------------------------------------------------------------------
// JSON Baseline Save / Load
// ---------------------------------------------------------------------------

/// Persisted benchmark baseline loaded from or saved to JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchBaseline {
    pub label: String,
    pub suite_name: String,
    pub backend: BenchBackend,
    pub results: BTreeMap<String, BenchResult>,
}

/// Serializes a [`BenchSuiteReport`] into a canonical RFC 8259 JSON baseline string.
pub fn baseline_to_json(report: &BenchSuiteReport, label: &str) -> String {
    let entries: Vec<JsonValue> = report
        .results
        .iter()
        .map(BenchResult::to_json_value)
        .collect();
    JsonValue::object([
        (
            "schema",
            JsonValue::Str("noesis.bench.baseline.v1".to_string()),
        ),
        ("label", JsonValue::Str(label.to_string())),
        ("suite", JsonValue::Str(report.suite_name.clone())),
        (
            "backend",
            JsonValue::Str(report.backend.as_str().to_string()),
        ),
        ("benchmarks", JsonValue::Array(entries)),
    ])
    .to_json_string()
}

/// Parses a persisted RFC 8259 JSON baseline string into a [`BenchBaseline`].
pub fn baseline_from_json(raw: &str) -> Result<BenchBaseline, BenchError> {
    let root = parse_json(raw).map_err(|e| BenchError::Json(e.to_string()))?;
    let label = root
        .get("label")
        .and_then(JsonValue::as_str)
        .unwrap_or("baseline")
        .to_string();
    let suite_name = root
        .get("suite")
        .and_then(JsonValue::as_str)
        .unwrap_or("default")
        .to_string();
    let backend = root
        .get("backend")
        .and_then(JsonValue::as_str)
        .and_then(BenchBackend::parse)
        .unwrap_or(BenchBackend::JitTier1);

    let arr = root
        .get("benchmarks")
        .or_else(|| root.get("results"))
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            BenchError::Json("missing `benchmarks` array in baseline JSON".to_string())
        })?;

    let mut results = BTreeMap::new();
    for item in arr {
        let br = BenchResult::from_json_value(item)?;
        results.insert(br.name.clone(), br);
    }

    Ok(BenchBaseline {
        label,
        suite_name,
        backend,
        results,
    })
}

/// Saves a [`BenchSuiteReport`] to disk as an RFC 8259 JSON baseline file.
pub fn save_baseline(
    path: &Path,
    report: &BenchSuiteReport,
    label: &str,
) -> Result<(), BenchError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                BenchError::Io(format!("failed creating `{}`: {e}", parent.display()))
            })?;
        }
    }
    let json = baseline_to_json(report, label);
    fs::write(path, json)
        .map_err(|e| BenchError::Io(format!("failed writing `{}`: {e}", path.display())))
}

/// Loads a [`BenchBaseline`] from a JSON baseline file on disk.
pub fn load_baseline(path: &Path) -> Result<BenchBaseline, BenchError> {
    let raw = fs::read_to_string(path)
        .map_err(|e| BenchError::Io(format!("failed reading `{}`: {e}", path.display())))?;
    baseline_from_json(&raw)
}

// ---------------------------------------------------------------------------
// Statistical Regression Diff Engine
// ---------------------------------------------------------------------------

/// Classification of a benchmark comparison against its baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffVerdict {
    Improved,
    Regression,
    Unchanged,
    Added,
    Removed,
}

impl DiffVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Improved => "faster",
            Self::Regression => "REGRESSION",
            Self::Unchanged => "unchanged",
            Self::Added => "added",
            Self::Removed => "removed",
        }
    }
}

/// Per-benchmark comparison entry against a persisted baseline.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchDiffEntry {
    pub name: String,
    pub baseline_median_ns: Option<f64>,
    pub current_median_ns: Option<f64>,
    /// Percentage speed delta relative to baseline:
    /// - positive (`+12.4%`) = faster than baseline
    /// - negative (`-15.0%`) = slower than baseline (regression!)
    pub change_pct: f64,
    /// `baseline_median_ns / current_median_ns` (`> 1.0` faster, `< 1.0` slower).
    pub speedup_ratio: f64,
    /// Two-sample Welch's t-statistic (`(mean_base - mean_curr) / se`).
    pub welch_t: f64,
    pub verdict: DiffVerdict,
}

/// Full regression comparison report across all benchmarks in a suite.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionReport {
    pub baseline_label: String,
    pub threshold_pct: f64,
    pub improved_count: usize,
    pub regression_count: usize,
    pub unchanged_count: usize,
    pub entries: Vec<BenchDiffEntry>,
}

impl RegressionReport {
    /// Returns `true` if one or more benchmarks regressed beyond `threshold_pct`.
    pub fn has_regressions(&self) -> bool {
        self.regression_count > 0
    }

    /// Renders a human-readable diff report with optional ANSI green/red/yellow highlighting.
    pub fn render_human(&self, use_ansi_color: bool) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Benchmark diff vs baseline `{}` (threshold: ±{:.1}%):",
            self.baseline_label, self.threshold_pct
        );

        let (green, red, yellow, cyan, reset) = if use_ansi_color {
            ("\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[36m", "\x1b[0m")
        } else {
            ("", "", "", "", "")
        };

        for e in &self.entries {
            match e.verdict {
                DiffVerdict::Improved => {
                    let _ = writeln!(
                        out,
                        "  {:<28} {:>9.2} ns -> {:>9.2} ns  {}{:+.1}% faster{} ({:.2}x)",
                        e.name,
                        e.baseline_median_ns.unwrap_or(0.0),
                        e.current_median_ns.unwrap_or(0.0),
                        green,
                        e.change_pct,
                        reset,
                        e.speedup_ratio
                    );
                }
                DiffVerdict::Regression => {
                    let _ = writeln!(
                        out,
                        "  {:<28} {:>9.2} ns -> {:>9.2} ns  {}{:+.1}% REGRESSION{} ({:.2}x)",
                        e.name,
                        e.baseline_median_ns.unwrap_or(0.0),
                        e.current_median_ns.unwrap_or(0.0),
                        red,
                        e.change_pct,
                        reset,
                        e.speedup_ratio
                    );
                }
                DiffVerdict::Unchanged => {
                    let _ = writeln!(
                        out,
                        "  {:<28} {:>9.2} ns -> {:>9.2} ns  {}{:+.1}% unchanged{}",
                        e.name,
                        e.baseline_median_ns.unwrap_or(0.0),
                        e.current_median_ns.unwrap_or(0.0),
                        yellow,
                        e.change_pct,
                        reset
                    );
                }
                DiffVerdict::Added => {
                    let _ = writeln!(
                        out,
                        "  {:<28}       n/a    -> {:>9.2} ns  {}NEW{}",
                        e.name,
                        e.current_median_ns.unwrap_or(0.0),
                        cyan,
                        reset
                    );
                }
                DiffVerdict::Removed => {
                    let _ = writeln!(
                        out,
                        "  {:<28} {:>9.2} ns ->       n/a     {}REMOVED{}",
                        e.name,
                        e.baseline_median_ns.unwrap_or(0.0),
                        yellow,
                        reset
                    );
                }
            }
        }

        let _ = writeln!(
            out,
            "summary: {} improved, {} regression{}, {} unchanged",
            self.improved_count,
            self.regression_count,
            if self.regression_count == 1 { "" } else { "s" },
            self.unchanged_count
        );
        out
    }

    /// Converts this regression diff report into a strict RFC 8259 [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        let items: Vec<JsonValue> = self
            .entries
            .iter()
            .map(|e| {
                JsonValue::object([
                    ("name", JsonValue::Str(e.name.clone())),
                    (
                        "baseline_median_ns",
                        e.baseline_median_ns
                            .map(JsonValue::Float)
                            .unwrap_or(JsonValue::Null),
                    ),
                    (
                        "current_median_ns",
                        e.current_median_ns
                            .map(JsonValue::Float)
                            .unwrap_or(JsonValue::Null),
                    ),
                    ("change_pct", JsonValue::Float(e.change_pct)),
                    ("speedup_ratio", JsonValue::Float(e.speedup_ratio)),
                    ("welch_t", JsonValue::Float(e.welch_t)),
                    ("verdict", JsonValue::Str(e.verdict.as_str().to_string())),
                ])
            })
            .collect();

        JsonValue::object([
            ("schema", JsonValue::Str("noesis.bench.diff.v1".to_string())),
            (
                "baseline_label",
                JsonValue::Str(self.baseline_label.clone()),
            ),
            ("threshold_pct", JsonValue::Float(self.threshold_pct)),
            ("has_regressions", JsonValue::Bool(self.has_regressions())),
            ("improved", JsonValue::UInt(self.improved_count as u64)),
            ("regressions", JsonValue::UInt(self.regression_count as u64)),
            ("unchanged", JsonValue::UInt(self.unchanged_count as u64)),
            ("entries", JsonValue::Array(items)),
        ])
    }

    /// Serializes this regression diff report to compact RFC 8259 JSON.
    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }
}

/// Compares `current` benchmark results against a saved `baseline` using `threshold_pct`.
///
/// Sign convention:
/// - `change_pct = ((baseline - current) / baseline) * 100.0`
/// - `change_pct >= +threshold_pct` -> [`DiffVerdict::Improved`] (`+X.X% faster`)
/// - `change_pct <= -threshold_pct` -> [`DiffVerdict::Regression`] (`-X.X% REGRESSION`)
pub fn compare_against_baseline(
    current: &BenchSuiteReport,
    baseline: &BenchBaseline,
    threshold_pct: f64,
) -> RegressionReport {
    let thresh = threshold_pct.abs();
    let curr_map: BTreeMap<&str, &BenchResult> = current
        .results
        .iter()
        .map(|r| (r.name.as_str(), r))
        .collect();

    let mut all_names: Vec<String> = baseline.results.keys().cloned().collect();
    for r in &current.results {
        if !baseline.results.contains_key(&r.name) {
            all_names.push(r.name.clone());
        }
    }
    all_names.sort();
    all_names.dedup();

    let mut entries = Vec::with_capacity(all_names.len());
    let mut improved_count = 0usize;
    let mut regression_count = 0usize;
    let mut unchanged_count = 0usize;

    for name in all_names {
        match (baseline.results.get(&name), curr_map.get(name.as_str())) {
            (Some(base), Some(curr)) => {
                let b_med = base.stats.median_ns;
                let c_med = curr.stats.median_ns;
                let change_pct = if b_med > 0.0 {
                    ((b_med - c_med) / b_med) * 100.0
                } else {
                    0.0
                };
                let speedup_ratio = if c_med > 0.0 { b_med / c_med } else { 1.0 };
                let welch_t = compute_welch_t(&base.stats, &curr.stats);
                let verdict = if change_pct >= thresh {
                    improved_count += 1;
                    DiffVerdict::Improved
                } else if change_pct <= -thresh {
                    regression_count += 1;
                    DiffVerdict::Regression
                } else {
                    unchanged_count += 1;
                    DiffVerdict::Unchanged
                };
                entries.push(BenchDiffEntry {
                    name,
                    baseline_median_ns: Some(b_med),
                    current_median_ns: Some(c_med),
                    change_pct,
                    speedup_ratio,
                    welch_t,
                    verdict,
                });
            }
            (None, Some(curr)) => {
                entries.push(BenchDiffEntry {
                    name,
                    baseline_median_ns: None,
                    current_median_ns: Some(curr.stats.median_ns),
                    change_pct: 0.0,
                    speedup_ratio: 1.0,
                    welch_t: 0.0,
                    verdict: DiffVerdict::Added,
                });
            }
            (Some(base), None) => {
                entries.push(BenchDiffEntry {
                    name,
                    baseline_median_ns: Some(base.stats.median_ns),
                    current_median_ns: None,
                    change_pct: 0.0,
                    speedup_ratio: 1.0,
                    welch_t: 0.0,
                    verdict: DiffVerdict::Removed,
                });
            }
            (None, None) => {}
        }
    }

    RegressionReport {
        baseline_label: baseline.label.clone(),
        threshold_pct: thresh,
        improved_count,
        regression_count,
        unchanged_count,
        entries,
    }
}

fn compute_welch_t(base: &BenchStats, curr: &BenchStats) -> f64 {
    let n1 = base.iterations.max(1) as f64;
    let n2 = curr.iterations.max(1) as f64;
    let se_sq = (base.stddev_ns * base.stddev_ns) / n1 + (curr.stddev_ns * curr.stddev_ns) / n2;
    if se_sq <= 1e-18 {
        0.0
    } else {
        (base.mean_ns - curr.mean_ns) / se_sq.sqrt()
    }
}
