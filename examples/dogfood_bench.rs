//! Production Dogfooding Orchestrator & Real Host Benchmark (`M7/PR-4`, Issue #39).
//!
//! End-to-end validation of `noesis::bind` + `noesis::sys::lens::v2` ergonomics:
//! 1. Formally verifies both dogfooded `!N2` hot-path kernels (`0 unsafe`, `0 trusted`)
//!    and generates RFC 8032 Ed25519-signed `noesis::sys::lens::v2` JSON & HTML compliance
//!    certificates.
//! 2. Packages `examples/dogfood/rust_hybrid/` via `noesis::bind::generate_binding_package`
//!    (`BindTarget::Rust`), runs the generated crate's unit tests, compiles the standalone
//!    `#![forbid(unsafe_code)]` Rust service with `-C target-cpu=native`, verifies 100%
//!    exact parity, and measures real P50/P95/P99 latency & OS CPU savings vs. Pure Rust.
//! 3. Packages `examples/dogfood/python_hybrid/` via `noesis::bind::generate_binding_package`
//!    (`BindTarget::Python`), verifies the PEP 427 `.whl` ZIP & SHA-256 `RECORD` digests,
//!    runs `python3 app.py --verify` (zero-copy `memoryview`/`array` + PEP 3118 safety checks),
//!    and executes `python3 bench_python_vs_noesis.py` measuring real P50/P95/P99 latency &
//!    `time.process_time_ns()` CPU savings vs. Pure Python.
//! 4. Renders and optionally writes `bench/leaderboard/DOGFOOD_REPORT.md` with 100% real
//!    host-measured metrics.
//!
//! Usage:
//! ```bash
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example dogfood_bench -- --write-report
//! cargo run --release --example dogfood_bench -- --quick
//! cargo run --release --example dogfood_bench -- --bind-only /tmp/noesis-dogfood-out
//! ```

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use noesis::bind::{generate_binding_package, BindArtifactSet, BindOptions, BindTarget};
use noesis::mcp::json::{parse_json, JsonValue};
use noesis::nir::lower_n2_module;
use noesis::sys::lens::{
    generate_audit_certificate_from_source, render_signed_certificate_html,
    render_signed_certificate_json, sign_certificate, verify_signed_certificate,
    verify_signed_certificate_json, AuditCertificateV2, SignedAuditCertificate,
};
use noesis::sys::{parse_sys_noe, verify_sys_module};

/// Deterministic RFC 8032 Ed25519 audit signing seed for reproducible CI attestation.
pub const DOGFOOD_AUDIT_SIGNING_SEED: [u8; 32] = [
    0x4E, 0x4F, 0x45, 0x53, 0x49, 0x53, 0x5F, 0x4D, 0x37, 0x5F, 0x44, 0x4F, 0x47, 0x46, 0x4F, 0x4F,
    0x44, 0x5F, 0x41, 0x55, 0x44, 0x49, 0x54, 0x5F, 0x53, 0x49, 0x47, 0x4E, 0x5F, 0x56, 0x32, 0x01,
];

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Default)]
pub struct DogfoodConfig {
    pub quick: bool,
    pub keep_temp: bool,
}

impl DogfoodConfig {
    pub fn quick() -> Self {
        Self {
            quick: true,
            keep_temp: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HostEnvInfo {
    pub cpu_model: String,
    pub logical_cores: usize,
    pub os_arch: String,
    pub rustc_version: String,
    pub clang_version: String,
    pub python_version: String,
    pub build_profile: String,
}

#[derive(Debug, Clone)]
pub struct AuditSummary {
    pub name: String,
    pub source_rel_path: String,
    pub blake3_hash: String,
    pub source_sha256: String,
    pub noeb_v2_bytes: usize,
    pub functions: usize,
    pub schemas: usize,
    pub zero_unsafe: bool,
    pub trusted_sites: usize,
    pub eliminated_bounds_checks: usize,
    pub peak_stack_bytes: usize,
    pub arena_bound: String,
    pub worst_case_complexity: String,
    pub signature_algorithm: String,
    pub key_fingerprint: String,
    pub signed_json_bytes: usize,
    pub signed_html_bytes: usize,
    pub tamper_rejected: bool,
}

#[derive(Debug, Clone)]
pub struct BindSummary {
    pub target: String,
    pub package_name: String,
    pub version: String,
    pub module_blake3: String,
    pub bind_time_ms: f64,
    pub exported_functions: usize,
    pub bound_schemas: usize,
    pub file_count: usize,
    pub primary_artifact_name: String,
    pub primary_artifact_bytes: usize,
    pub native_binary_bytes: usize,
    pub extra_verified_note: String,
}

#[derive(Debug, Clone)]
pub struct WorkloadBenchRow {
    pub name: String,
    pub workload: String,
    pub trials: usize,
    pub parity_ok: bool,
    pub parity_detail: String,
    pub baseline_p50_us: f64,
    pub baseline_p95_us: f64,
    pub baseline_p99_us: f64,
    pub baseline_cpu_us: f64,
    pub noesis_p50_us: f64,
    pub noesis_p95_us: f64,
    pub noesis_p99_us: f64,
    pub noesis_cpu_us: f64,
    pub p50_speedup: f64,
    pub p99_speedup: f64,
    pub cpu_speedup: f64,
    pub cpu_savings_pct: f64,
}

#[derive(Debug, Clone)]
pub struct DogfoodReport {
    pub host: HostEnvInfo,
    pub quick: bool,
    pub rust_audit: AuditSummary,
    pub python_audit: AuditSummary,
    pub rust_bind: BindSummary,
    pub python_bind: BindSummary,
    pub rust_build_ms: f64,
    pub rust_workloads: Vec<WorkloadBenchRow>,
    pub python_workloads: Vec<WorkloadBenchRow>,
}

#[derive(Debug, Clone)]
pub struct AuditedBundle {
    pub certificate: AuditCertificateV2,
    pub signed: SignedAuditCertificate,
    pub signed_json: String,
    pub signed_html: String,
    pub summary: AuditSummary,
}

#[derive(Debug, Clone)]
pub struct EmittedPackages {
    pub root_dir: PathBuf,
    pub rust_pkg_dir: PathBuf,
    pub rust_audit_dir: PathBuf,
    pub rust_artifacts: BindArtifactSet,
    pub python_pkg_dir: PathBuf,
    pub python_audit_dir: PathBuf,
    pub python_artifacts: BindArtifactSet,
}

struct TempWorkspace {
    path: PathBuf,
    keep: bool,
}

impl TempWorkspace {
    fn new(tag: &str, keep: bool) -> Result<Self, String> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = process::id();
        let path = env::temp_dir().join(format!("noesis_dogfood_{tag}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create temp workspace `{}`: {e}", path.display()))?;
        Ok(Self { path, keep })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn command_first_line(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            let text = String::from_utf8_lossy(&o.stdout);
            text.lines().next().map(|l| l.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn detect_cpu_model() -> String {
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, val)) = rest.split_once(':') {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
        }
    }
    env::consts::ARCH.to_string()
}

pub fn detect_host_env(quick: bool) -> HostEnvInfo {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let clang_bin = noesis::nir::detect_llvm_clang().unwrap_or_else(|_| "clang".to_string());
    HostEnvInfo {
        cpu_model: detect_cpu_model(),
        logical_cores,
        os_arch: format!("{} / {}", env::consts::OS, env::consts::ARCH),
        rustc_version: command_first_line("rustc", &["--version"]),
        clang_version: command_first_line(&clang_bin, &["--version"]),
        python_version: command_first_line("python3", &["--version"]),
        build_profile: format!("{profile} (`RUSTFLAGS=\"-C target-cpu=native\"`, quick={quick})"),
    }
}

fn run_checked(cmd: &mut Command, label: &str) -> Result<String, String> {
    let output = cmd
        .output()
        .map_err(|e| format!("failed to spawn `{label}`: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        return Err(format!(
            "`{label}` exited with status {}:\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            output.status
        ));
    }
    Ok(stdout)
}

fn copy_file_checked(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create `{}`: {e}", parent.display()))?;
    }
    fs::copy(src, dst).map_err(|e| {
        format!(
            "failed to copy `{}` -> `{}`: {e}",
            src.display(),
            dst.display()
        )
    })?;
    Ok(())
}

/// Formally verifies a `!N2` `.noe` kernel, builds its `AuditCertificateV2`, signs it
/// with RFC 8032 Ed25519, verifies round-trip integrity + 1-byte tamper rejection, and
/// renders standalone JSON & zero-CDN HTML compliance certificates.
pub fn audit_and_sign_kernel(
    name: &str,
    source_rel_path: &str,
    seed: &[u8; 32],
) -> Result<AuditedBundle, String> {
    let full_path = repo_root().join(source_rel_path);
    let src = fs::read_to_string(&full_path)
        .map_err(|e| format!("failed to read `{}`: {e}", full_path.display()))?;

    let sys_mod =
        parse_sys_noe(&src).map_err(|e| format!("parse failed for `{source_rel_path}`: {e}"))?;
    let proof_cert = verify_sys_module(&sys_mod)
        .map_err(|e| format!("verify_sys_module failed for `{source_rel_path}`: {e}"))?;

    let cert = generate_audit_certificate_from_source(&src)
        .map_err(|e| format!("lens v2 cert generation failed for `{source_rel_path}`: {e}"))?;

    if !cert.safety.zero_unsafe || cert.safety.trusted_sites != 0 {
        return Err(format!(
            "`{source_rel_path}` failed zero-unsafe / zero-trusted gate (zero_unsafe={}, trusted={})",
            cert.safety.zero_unsafe, cert.safety.trusted_sites
        ));
    }
    if cert.safety.eliminated_bounds_checks != proof_cert.total_eliminated_bounds_checks() {
        return Err(format!(
            "bounds-check count mismatch between verify_sys_module ({}) and lens v2 ({})",
            proof_cert.total_eliminated_bounds_checks(),
            cert.safety.eliminated_bounds_checks
        ));
    }

    let signed = sign_certificate(&cert, seed);
    verify_signed_certificate(&signed)
        .map_err(|e| format!("Ed25519 struct verification failed for `{name}`: {e}"))?;

    let signed_json = render_signed_certificate_json(&signed);
    verify_signed_certificate_json(&signed_json)
        .map_err(|e| format!("Ed25519 JSON verification failed for `{name}`: {e}"))?;

    // Active 1-byte tamper self-test: flipping a character in canonical JSON MUST fail verification.
    let mut tampered = signed.clone();
    tampered.certificate.safety.eliminated_bounds_checks = tampered
        .certificate
        .safety
        .eliminated_bounds_checks
        .wrapping_add(1);
    let tamper_rejected = verify_signed_certificate(&tampered).is_err();
    if !tamper_rejected {
        return Err(format!(
            "tamper detection self-test unexpectedly accepted modified cert for `{name}`"
        ));
    }

    let signed_html = render_signed_certificate_html(&signed);
    if !signed_html.contains("0 UNSAFE") || !signed_html.contains(&signed.key_fingerprint) {
        return Err(format!(
            "rendered HTML certificate for `{name}` missing safety badge or key fingerprint"
        ));
    }

    let summary = AuditSummary {
        name: name.to_string(),
        source_rel_path: source_rel_path.to_string(),
        blake3_hash: cert.identity.blake3_semantic_hash.clone(),
        source_sha256: cert.identity.source_sha256.clone(),
        noeb_v2_bytes: cert.identity.noeb_v2_bytes,
        functions: cert.functions.len(),
        schemas: cert.identity.schemas.len(),
        zero_unsafe: cert.safety.zero_unsafe,
        trusted_sites: cert.safety.trusted_sites,
        eliminated_bounds_checks: cert.safety.eliminated_bounds_checks,
        peak_stack_bytes: cert.memory.peak_stack_bytes,
        arena_bound: cert.memory.arena_symbolic_bound.clone(),
        worst_case_complexity: cert.worst_case_complexity.display_string(),
        signature_algorithm: signed.algorithm.clone(),
        key_fingerprint: signed.key_fingerprint.clone(),
        signed_json_bytes: signed_json.len(),
        signed_html_bytes: signed_html.len(),
        tamper_rejected,
    };

    Ok(AuditedBundle {
        certificate: cert,
        signed,
        signed_json,
        signed_html,
        summary,
    })
}

fn compile_bind_package(
    source_rel_path: &str,
    target: BindTarget,
    package_name: &str,
    version: &str,
    out_dir: &Path,
) -> Result<(BindArtifactSet, f64), String> {
    let full_path = repo_root().join(source_rel_path);
    let src = fs::read_to_string(&full_path)
        .map_err(|e| format!("failed to read `{}`: {e}", full_path.display()))?;
    let sys_mod =
        parse_sys_noe(&src).map_err(|e| format!("parse failed for `{source_rel_path}`: {e}"))?;
    verify_sys_module(&sys_mod)
        .map_err(|e| format!("verify_sys_module failed for `{source_rel_path}`: {e}"))?;
    let nir = lower_n2_module(&sys_mod)
        .map_err(|e| format!("lower_n2_module failed for `{source_rel_path}`: {e}"))?;

    let opts = BindOptions::new(target, package_name, out_dir)
        .with_version(version)
        .with_description(format!(
            "Production dogfooding zero-copy Noesis bindings (`{package_name}`)"
        ));

    let t0 = Instant::now();
    let set = generate_binding_package(&nir, &opts)
        .map_err(|e| format!("noesis::bind ({target}) failed for `{package_name}`: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((set, elapsed_ms))
}

/// Emits both Rust+Noesis (`BindTarget::Rust`) and Python+Noesis (`BindTarget::Python`)
/// packages along with their Ed25519-signed `noesis::sys::lens::v2` JSON & HTML certificates
/// into `out_root`.
pub fn emit_dogfood_packages(out_root: &Path) -> Result<EmittedPackages, String> {
    fs::create_dir_all(out_root)
        .map_err(|e| format!("failed to create `{}`: {e}", out_root.display()))?;

    let rust_kernel_rel = "examples/dogfood/rust_hybrid/kernels/data_plane.noe";
    let py_kernel_rel = "examples/dogfood/python_hybrid/kernels/rerank_scan.noe";

    let rust_audit = audit_and_sign_kernel(
        "data_plane_kernels",
        rust_kernel_rel,
        &DOGFOOD_AUDIT_SIGNING_SEED,
    )?;
    let py_audit = audit_and_sign_kernel(
        "rerank_scan_kernels",
        py_kernel_rel,
        &DOGFOOD_AUDIT_SIGNING_SEED,
    )?;

    let rust_pkg_dir = out_root
        .join("rust_hybrid")
        .join("generated")
        .join("data_plane_kernels");
    let rust_audit_dir = out_root.join("rust_hybrid").join("generated").join("audit");
    let (rust_artifacts, _) = compile_bind_package(
        rust_kernel_rel,
        BindTarget::Rust,
        "data-plane-kernels",
        "0.9.0",
        &rust_pkg_dir,
    )?;
    fs::create_dir_all(&rust_audit_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", rust_audit_dir.display()))?;
    fs::write(
        rust_audit_dir.join("data_plane_audit.signed.json"),
        &rust_audit.signed_json,
    )
    .map_err(|e| format!("failed writing rust signed audit json: {e}"))?;
    fs::write(
        rust_audit_dir.join("data_plane_audit.html"),
        &rust_audit.signed_html,
    )
    .map_err(|e| format!("failed writing rust audit html: {e}"))?;

    let python_pkg_dir = out_root
        .join("python_hybrid")
        .join("generated")
        .join("rerank_scan_kernels");
    let python_audit_dir = out_root
        .join("python_hybrid")
        .join("generated")
        .join("audit");
    let (python_artifacts, _) = compile_bind_package(
        py_kernel_rel,
        BindTarget::Python,
        "rerank-scan-kernels",
        "0.9.0",
        &python_pkg_dir,
    )?;
    fs::create_dir_all(&python_audit_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", python_audit_dir.display()))?;
    fs::write(
        python_audit_dir.join("rerank_scan_audit.signed.json"),
        &py_audit.signed_json,
    )
    .map_err(|e| format!("failed writing python signed audit json: {e}"))?;
    fs::write(
        python_audit_dir.join("rerank_scan_audit.html"),
        &py_audit.signed_html,
    )
    .map_err(|e| format!("failed writing python audit html: {e}"))?;

    Ok(EmittedPackages {
        root_dir: out_root.to_path_buf(),
        rust_pkg_dir,
        rust_audit_dir,
        rust_artifacts,
        python_pkg_dir,
        python_audit_dir,
        python_artifacts,
    })
}

fn json_str<'a>(
    obj: &'a std::collections::BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing string key `{key}` in JSON output"))
}

fn json_f64(obj: &std::collections::BTreeMap<String, JsonValue>, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .ok_or_else(|| format!("missing numeric key `{key}` in JSON output"))
}

fn json_usize(
    obj: &std::collections::BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<usize, String> {
    obj.get(key)
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| format!("missing integer key `{key}` in JSON output"))
}

fn json_bool(
    obj: &std::collections::BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<bool, String> {
    obj.get(key)
        .and_then(JsonValue::as_bool)
        .ok_or_else(|| format!("missing bool key `{key}` in JSON output"))
}

fn parse_workloads_json(raw: &str, baseline_prefix: &str) -> Result<Vec<WorkloadBenchRow>, String> {
    let val = parse_json(raw).map_err(|e| format!("invalid benchmark JSON: {e}\n{raw}"))?;
    let root = val
        .as_object()
        .ok_or_else(|| "expected top-level JSON object".to_string())?;
    let arr = root
        .get("workloads")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing `workloads` array".to_string())?;

    let mut rows = Vec::with_capacity(arr.len());
    for entry in arr {
        let obj = entry
            .as_object()
            .ok_or_else(|| "workload entry must be JSON object".to_string())?;
        let parity_ok = json_bool(obj, "parity_ok")?;
        if !parity_ok {
            return Err(format!(
                "workload `{}` reported parity_ok=false",
                json_str(obj, "name").unwrap_or("?")
            ));
        }
        rows.push(WorkloadBenchRow {
            name: json_str(obj, "name")?.to_string(),
            workload: json_str(obj, "workload")?.to_string(),
            trials: json_usize(obj, "trials")?,
            parity_ok,
            parity_detail: json_str(obj, "parity_detail")?.to_string(),
            baseline_p50_us: json_f64(obj, &format!("{baseline_prefix}_p50_us"))?,
            baseline_p95_us: json_f64(obj, &format!("{baseline_prefix}_p95_us"))?,
            baseline_p99_us: json_f64(obj, &format!("{baseline_prefix}_p99_us"))?,
            baseline_cpu_us: json_f64(obj, &format!("{baseline_prefix}_cpu_us"))?,
            noesis_p50_us: json_f64(obj, "noesis_p50_us")?,
            noesis_p95_us: json_f64(obj, "noesis_p95_us")?,
            noesis_p99_us: json_f64(obj, "noesis_p99_us")?,
            noesis_cpu_us: json_f64(obj, "noesis_cpu_us")?,
            p50_speedup: json_f64(obj, "p50_speedup")?,
            p99_speedup: json_f64(obj, "p99_speedup")?,
            cpu_speedup: json_f64(obj, "cpu_speedup")?,
            cpu_savings_pct: json_f64(obj, "cpu_savings_pct")?,
        });
    }
    Ok(rows)
}

fn verify_python_wheel_integrity(whl_path: &Path, extract_dir: &Path) -> Result<String, String> {
    let script = r#"
import base64, hashlib, sys, zipfile

whl_path, extract_dir = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl_path, "r") as zf:
    bad = zf.testzip()
    assert bad is None, f"corrupt wheel member: {bad}"
    names = set(zf.namelist())
    rec_name = next(n for n in names if n.endswith(".dist-info/RECORD"))
    dist_prefix = rec_name.rsplit("/", 1)[0]
    assert f"{dist_prefix}/METADATA" in names
    assert f"{dist_prefix}/WHEEL" in names
    wheel_txt = zf.read(f"{dist_prefix}/WHEEL").decode()
    assert "Root-Is-Purelib: false" in wheel_txt
    recorded = {}
    for line in zf.read(rec_name).decode().splitlines():
        if not line.strip():
            continue
        p, d, s = line.split(",")
        recorded[p] = (d, s)
    assert set(recorded.keys()) == names
    assert recorded[rec_name] == ("", "")
    for name in names:
        if name == rec_name:
            continue
        raw = zf.read(name)
        exp_hash = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
        assert recorded[name] == (exp_hash, str(len(raw))), f"RECORD mismatch on {name}"
    zf.extractall(extract_dir)

sys.path.insert(0, extract_dir)
import rerank_scan_kernels as rsk
assert rsk.json_structural_count(memoryview(b'{"ok":true,"n":[1,2,3]}')) == 9
print(f"PEP427_WHEEL_OK members={len(names)}")
"#;
    let out = run_checked(
        Command::new("python3")
            .args(["-c", script])
            .arg(whl_path)
            .arg(extract_dir),
        "verify PEP 427 wheel integrity",
    )?;
    Ok(out.trim().to_string())
}

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 1.0;
    }
    let sum_ln: f64 = vals.iter().map(|&v| v.max(1e-9).ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().sum::<f64>() / vals.len() as f64
}

/// Runs the complete live end-to-end dogfooding pipeline for BOTH Rust+Noesis and
/// Python+Noesis on this host and returns real measured P50/P99 latency & CPU savings.
pub fn run_dogfood_benchmark(cfg: &DogfoodConfig) -> Result<DogfoodReport, String> {
    let root = repo_root();
    let host = detect_host_env(cfg.quick);
    let tmp = TempWorkspace::new("bench", cfg.keep_temp)?;

    // -------------------------------------------------------------------------
    // Stage 1: Formal Verification & Ed25519 Signed Audit Certificates
    // -------------------------------------------------------------------------
    let rust_kernel_rel = "examples/dogfood/rust_hybrid/kernels/data_plane.noe";
    let py_kernel_rel = "examples/dogfood/python_hybrid/kernels/rerank_scan.noe";

    let rust_audit = audit_and_sign_kernel(
        "data_plane_kernels",
        rust_kernel_rel,
        &DOGFOOD_AUDIT_SIGNING_SEED,
    )?;
    let py_audit = audit_and_sign_kernel(
        "rerank_scan_kernels",
        py_kernel_rel,
        &DOGFOOD_AUDIT_SIGNING_SEED,
    )?;

    // -------------------------------------------------------------------------
    // Stage 2: Live Hybrid Rust + Noesis Package, Build, Verify & Benchmark
    // -------------------------------------------------------------------------
    let rust_stage = tmp.path().join("rust_hybrid");
    copy_file_checked(
        &root.join("examples/dogfood/rust_hybrid/Cargo.toml"),
        &rust_stage.join("Cargo.toml"),
    )?;
    copy_file_checked(
        &root.join("examples/dogfood/rust_hybrid/src/main.rs"),
        &rust_stage.join("src/main.rs"),
    )?;
    copy_file_checked(
        &root.join(rust_kernel_rel),
        &rust_stage.join("kernels/data_plane.noe"),
    )?;

    let rust_pkg_dir = rust_stage.join("generated/data_plane_kernels");
    let (rust_art, rust_bind_ms) = compile_bind_package(
        rust_kernel_rel,
        BindTarget::Rust,
        "data-plane-kernels",
        "0.9.0",
        &rust_pkg_dir,
    )?;

    let rust_audit_dir = rust_stage.join("generated/audit");
    fs::create_dir_all(&rust_audit_dir)
        .map_err(|e| format!("failed to create rust audit dir: {e}"))?;
    fs::write(
        rust_audit_dir.join("data_plane_audit.signed.json"),
        &rust_audit.signed_json,
    )
    .map_err(|e| format!("failed to write rust signed json: {e}"))?;
    fs::write(
        rust_audit_dir.join("data_plane_audit.html"),
        &rust_audit.signed_html,
    )
    .map_err(|e| format!("failed to write rust signed html: {e}"))?;

    // Verify 0 `pub unsafe` in generated Rust bindings
    let generated_lib_rs = fs::read_to_string(rust_pkg_dir.join("src/lib.rs"))
        .map_err(|e| format!("failed reading generated src/lib.rs: {e}"))?;
    if generated_lib_rs.contains("pub unsafe") {
        return Err("generated Rust crate unexpectedly contained `pub unsafe`".to_string());
    }

    // Run `cargo test` on the generated `data_plane_kernels` crate
    let rust_crate_target = tmp.path().join("target_rust_crate");
    let crate_test_out = run_checked(
        Command::new("cargo")
            .args(["test", "--manifest-path"])
            .arg(rust_pkg_dir.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &rust_crate_target),
        "cargo test generated data_plane_kernels crate",
    )?;
    if !crate_test_out.contains("test result: ok.") {
        return Err(format!(
            "generated crate tests did not report ok:\n{crate_test_out}"
        ));
    }

    // Compile the standalone `#![forbid(unsafe_code)]` Rust hybrid service in release mode
    let rust_svc_target = tmp.path().join("target_rust_service");
    let build_t0 = Instant::now();
    run_checked(
        Command::new("cargo")
            .args(["build", "--release", "--manifest-path"])
            .arg(rust_stage.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &rust_svc_target)
            .env("RUSTFLAGS", "-C target-cpu=native"),
        "cargo build --release standalone rust_hybrid service",
    )?;
    let rust_build_ms = build_t0.elapsed().as_secs_f64() * 1e3;

    let rust_svc_bin = rust_svc_target
        .join("release")
        .join("noesis-rust-hybrid-service");
    let verify_out = run_checked(
        Command::new(&rust_svc_bin).arg("--verify"),
        "run standalone rust_hybrid --verify",
    )?;
    if !verify_out.contains("RUST_HYBRID_VERIFY_OK") {
        return Err(format!(
            "rust_hybrid --verify failed to confirm parity:\n{verify_out}"
        ));
    }

    let mut rust_bench_cmd = Command::new(&rust_svc_bin);
    rust_bench_cmd.args(["--bench", "--json"]);
    if cfg.quick {
        rust_bench_cmd.arg("--quick");
    }
    let rust_bench_json = run_checked(&mut rust_bench_cmd, "run standalone rust_hybrid --bench")?;
    let rust_workloads = parse_workloads_json(&rust_bench_json, "rust")?;

    let rust_static_bytes = rust_art
        .file("native/libdata_plane_kernels.a")
        .map(|f| f.bytes)
        .unwrap_or(0);
    let rust_primary_bytes = rust_art.file("Cargo.toml").map(|f| f.bytes).unwrap_or(0);

    let rust_bind = BindSummary {
        target: "rust".to_string(),
        package_name: rust_art.package_name.clone(),
        version: rust_art.version.clone(),
        module_blake3: rust_art.module_blake3_hex.clone(),
        bind_time_ms: rust_bind_ms,
        exported_functions: rust_art.exported_functions,
        bound_schemas: rust_art.bound_schemas,
        file_count: rust_art.files.len(),
        primary_artifact_name: "Cargo.toml + native/libdata_plane_kernels.a".to_string(),
        primary_artifact_bytes: rust_primary_bytes,
        native_binary_bytes: rust_static_bytes,
        extra_verified_note: "0 `pub unsafe`, `cargo test` PASS, `#![forbid(unsafe_code)]` service"
            .to_string(),
    };

    // -------------------------------------------------------------------------
    // Stage 3: Live Hybrid Python + Noesis Package, Wheel Check & Benchmark
    // -------------------------------------------------------------------------
    let py_stage = tmp.path().join("python_hybrid");
    copy_file_checked(
        &root.join("examples/dogfood/python_hybrid/app.py"),
        &py_stage.join("app.py"),
    )?;
    copy_file_checked(
        &root.join("examples/dogfood/python_hybrid/bench_python_vs_noesis.py"),
        &py_stage.join("bench_python_vs_noesis.py"),
    )?;
    copy_file_checked(
        &root.join(py_kernel_rel),
        &py_stage.join("kernels/rerank_scan.noe"),
    )?;

    let py_pkg_dir = py_stage.join("generated/rerank_scan_kernels");
    let (py_art, py_bind_ms) = compile_bind_package(
        py_kernel_rel,
        BindTarget::Python,
        "rerank-scan-kernels",
        "0.9.0",
        &py_pkg_dir,
    )?;

    let py_audit_dir = py_stage.join("generated/audit");
    fs::create_dir_all(&py_audit_dir)
        .map_err(|e| format!("failed to create python audit dir: {e}"))?;
    fs::write(
        py_audit_dir.join("rerank_scan_audit.signed.json"),
        &py_audit.signed_json,
    )
    .map_err(|e| format!("failed to write python signed json: {e}"))?;
    fs::write(
        py_audit_dir.join("rerank_scan_audit.html"),
        &py_audit.signed_html,
    )
    .map_err(|e| format!("failed to write python signed html: {e}"))?;

    // Verify PEP 427 `.whl` ZIP integrity & SHA-256 RECORD digests
    let wheel_extract_dir = tmp.path().join("wheel_extracted");
    let whl_status = verify_python_wheel_integrity(&py_art.primary_artifact, &wheel_extract_dir)?;

    // Run live `python3 app.py --verify`
    let py_verify_out = run_checked(
        Command::new("python3")
            .arg(py_stage.join("app.py"))
            .arg("--pkg-dir")
            .arg(&py_pkg_dir)
            .arg("--verify"),
        "python3 app.py --verify",
    )?;
    if !py_verify_out.contains("PYTHON_HYBRID_VERIFY_OK") {
        return Err(format!(
            "python_hybrid app.py --verify failed:\n{py_verify_out}"
        ));
    }

    // Run live `python3 bench_python_vs_noesis.py --json`
    let mut py_bench_cmd = Command::new("python3");
    py_bench_cmd
        .arg(py_stage.join("bench_python_vs_noesis.py"))
        .arg("--pkg-dir")
        .arg(&py_pkg_dir)
        .arg("--json");
    if cfg.quick {
        py_bench_cmd.arg("--quick");
    }
    let py_bench_json = run_checked(&mut py_bench_cmd, "python3 bench_python_vs_noesis.py")?;
    let python_workloads = parse_workloads_json(&py_bench_json, "python")?;

    let py_so_bytes = py_art
        .file("rerank_scan_kernels/librerank_scan_kernels.so")
        .map(|f| f.bytes)
        .unwrap_or(0);
    let whl_name = py_art
        .primary_artifact
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("rerank_scan_kernels.whl")
        .to_string();
    let whl_bytes = fs::metadata(&py_art.primary_artifact)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    let python_bind = BindSummary {
        target: "python".to_string(),
        package_name: py_art.package_name.clone(),
        version: py_art.version.clone(),
        module_blake3: py_art.module_blake3_hex.clone(),
        bind_time_ms: py_bind_ms,
        exported_functions: py_art.exported_functions,
        bound_schemas: py_art.bound_schemas,
        file_count: py_art.files.len(),
        primary_artifact_name: whl_name,
        primary_artifact_bytes: whl_bytes,
        native_binary_bytes: py_so_bytes,
        extra_verified_note: format!("PEP 3118 zero-copy + {whl_status}"),
    };

    Ok(DogfoodReport {
        host,
        quick: cfg.quick,
        rust_audit: rust_audit.summary,
        python_audit: py_audit.summary,
        rust_bind,
        python_bind,
        rust_build_ms,
        rust_workloads,
        python_workloads,
    })
}

pub fn render_dogfood_markdown(report: &DogfoodReport) -> String {
    let rust_p99_geomean = geomean(
        &report
            .rust_workloads
            .iter()
            .map(|r| r.p99_speedup)
            .collect::<Vec<_>>(),
    );
    let rust_p50_geomean = geomean(
        &report
            .rust_workloads
            .iter()
            .map(|r| r.p50_speedup)
            .collect::<Vec<_>>(),
    );
    let rust_cpu_save_avg = mean(
        &report
            .rust_workloads
            .iter()
            .map(|r| r.cpu_savings_pct)
            .collect::<Vec<_>>(),
    );
    let py_p99_geomean = geomean(
        &report
            .python_workloads
            .iter()
            .map(|r| r.p99_speedup)
            .collect::<Vec<_>>(),
    );
    let py_p50_geomean = geomean(
        &report
            .python_workloads
            .iter()
            .map(|r| r.p50_speedup)
            .collect::<Vec<_>>(),
    );
    let py_cpu_save_avg = mean(
        &report
            .python_workloads
            .iter()
            .map(|r| r.cpu_savings_pct)
            .collect::<Vec<_>>(),
    );
    let total_eliminated_bc =
        report.rust_audit.eliminated_bounds_checks + report.python_audit.eliminated_bounds_checks;
    let total_workloads = report.rust_workloads.len() + report.python_workloads.len();
    let total_parity_pass = report
        .rust_workloads
        .iter()
        .chain(report.python_workloads.iter())
        .filter(|w| w.parity_ok)
        .count();

    let mut md = String::with_capacity(8192);
    md.push_str("# Production Dogfooding Report: Hybrid Rust+Noesis & Python+Noesis Services\n\n");
    md.push_str("> **100% Real Host-Measured End-to-End Integration & Performance Report (`M7/PR-4`, Issue #39)**\n");
    md.push_str("> - **Live Hybrid Rust+Noesis Service** (`examples/dogfood/rust_hybrid/`): Standalone `#![forbid(unsafe_code)]` Rust binary compiled with `cargo build --release` (`RUSTFLAGS=\"-C target-cpu=native\"`) linking the static archive generated by `noesis::bind::generate_binding_package(..., BindTarget::Rust)`.\n");
    md.push_str("> - **Live Hybrid Python+Noesis Service** (`examples/dogfood/python_hybrid/`): Live `python3` execution invoking the PEP 3118 zero-copy `.so` & PEP 427 `.whl` generated by `noesis::bind::generate_binding_package(..., BindTarget::Python)` directly over `memoryview`, `bytearray`, and `array.array` buffers (zero copies across FFI).\n");
    md.push_str("> - **Enterprise Audit Gate**: Both kernels pass `noesis::sys::verify_sys_module` (`0 unsafe`, `0 trusted`) and produce RFC 8032 Ed25519-signed `noesis::sys::lens::v2` JSON & zero-CDN HTML compliance certificates with verified 1-byte tamper rejection.\n\n");

    md.push_str("## Host Environment\n\n");
    md.push_str("| Property | Measured Value |\n");
    md.push_str("| :--- | :--- |\n");
    let _ = writeln!(
        md,
        "| **Host CPU** | `{}` ({} logical cores) |",
        report.host.cpu_model, report.host.logical_cores
    );
    let _ = writeln!(md, "| **OS / Arch** | `{}` |", report.host.os_arch);
    let _ = writeln!(
        md,
        "| **Rust Compiler** | `{}` |",
        report.host.rustc_version
    );
    let _ = writeln!(
        md,
        "| **LLVM Backend Driver** | `{}` |",
        report.host.clang_version
    );
    let _ = writeln!(
        md,
        "| **Python Runtime** | `{}` |",
        report.host.python_version
    );
    let _ = writeln!(md, "| **Build Profile** | {} |", report.host.build_profile);

    md.push_str("\n## Headline Summary\n\n");
    md.push_str("| Metric | Measured Result |\n");
    md.push_str("| :--- | :--- |\n");
    let _ = writeln!(
        md,
        "| **Hybrid Rust+Noesis vs. Pure Safe Rust** | Geomean **{:.2}x** P50 / **{:.2}x** P99 speedup, **{:.1}%** avg CPU time saved |",
        rust_p50_geomean, rust_p99_geomean, rust_cpu_save_avg
    );
    let _ = writeln!(
        md,
        "| **Hybrid Python+Noesis vs. Pure Python** | Geomean **{:.1}x** P50 / **{:.1}x** P99 speedup, **{:.2}%** avg CPU time saved |",
        py_p50_geomean, py_p99_geomean, py_cpu_save_avg
    );
    let _ = writeln!(
        md,
        "| **Numerical & Structural Parity** | **{total_parity_pass} / {total_workloads} (100% Exact)** across Rust & Python |"
    );
    let _ = writeln!(
        md,
        "| **Formal Safety & Bounds Discharge** | **0 `unsafe`**, **0 `trusted`**, **{total_eliminated_bc}** inner-loop bounds checks eliminated |"
    );
    let _ = writeln!(
        md,
        "| **Ed25519 `lens v2` Compliance Gate** | **VERIFIED** (`{}`, 1-byte tamper rejected on both kernels) |",
        report.rust_audit.signature_algorithm
    );
    let _ = writeln!(
        md,
        "| **Cold Packaging + Standalone Build Time** | `noesis::bind` Rust **{:.1} ms** + `cargo build --release` **{:.1} ms**; `noesis::bind` Python + `.whl` **{:.1} ms** |",
        report.rust_bind.bind_time_ms, report.rust_build_ms, report.python_bind.bind_time_ms
    );

    md.push_str("\n## 1. Live Hybrid Rust+Noesis Service vs. Pure Idiomatic Safe Rust\n\n");
    md.push_str("Standalone `#![forbid(unsafe_code)]` Rust binary (`examples/dogfood/rust_hybrid/src/main.rs`) linking `data_plane_kernels` (`native/libdata_plane_kernels.a`), with OS CPU time measured via Linux `/proc/self/schedstat` (nanosecond resolution, zero `unsafe`).\n\n");
    md.push_str("| Workload | Payload | Rust P50 (µs) | Noesis P50 (µs) | Rust P99 (µs) | Noesis P99 (µs) | P99 Speedup | Rust CPU (µs/req) | Noesis CPU (µs/req) | CPU Saved | Parity |\n");
    md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |\n");
    for r in &report.rust_workloads {
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.1} | {:.1} | {:.1} | {:.1} | **{:.2}x** | {:.1} | {:.1} | **{:.1}%** | PASS |",
            r.name,
            r.workload,
            r.baseline_p50_us,
            r.noesis_p50_us,
            r.baseline_p99_us,
            r.noesis_p99_us,
            r.p99_speedup,
            r.baseline_cpu_us,
            r.noesis_cpu_us,
            r.cpu_savings_pct
        );
    }

    md.push_str(
        "\n## 2. Live Hybrid Python+Noesis Service vs. Pure Python (Zero-Copy PEP 3118)\n\n",
    );
    md.push_str("Live `python3` execution (`examples/dogfood/python_hybrid/bench_python_vs_noesis.py`) invoking `rerank_scan_kernels` (`librerank_scan_kernels.so`) directly over `memoryview`, `bytearray`, and `array.array` buffers, with CPU time measured via `time.process_time_ns()`.\n\n");
    md.push_str("| Workload | Payload | Python P50 (µs) | Noesis P50 (µs) | Python P99 (µs) | Noesis P99 (µs) | P99 Speedup | Python CPU (µs/req) | Noesis CPU (µs/req) | CPU Saved | Parity |\n");
    md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: |\n");
    for r in &report.python_workloads {
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.1} | {:.1} | {:.1} | {:.1} | **{:.1}x** | {:.1} | {:.1} | **{:.2}%** | PASS |",
            r.name,
            r.workload,
            r.baseline_p50_us,
            r.noesis_p50_us,
            r.baseline_p99_us,
            r.noesis_p99_us,
            r.p99_speedup,
            r.baseline_cpu_us,
            r.noesis_cpu_us,
            r.cpu_savings_pct
        );
    }

    md.push_str("\n## 3. Polyglot `noesis::bind` Packaging & Artifact Telemetry\n\n");
    md.push_str("| Target | Package | Exports | Schemas | Files | Bind Time (ms) | Native Binary | Primary Artifact | Verification |\n");
    md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |\n");
    for b in [&report.rust_bind, &report.python_bind] {
        let _ = writeln!(
            md,
            "| `{}` | `{}` v{} | {} | {} | {} | {:.1} | {} B | `{}` | {} |",
            b.target,
            b.package_name,
            b.version,
            b.exported_functions,
            b.bound_schemas,
            b.file_count,
            b.bind_time_ms,
            b.native_binary_bytes,
            b.primary_artifact_name,
            b.extra_verified_note
        );
    }

    md.push_str(
        "\n## 4. Enterprise `noesis::sys::lens::v2` Formal Safety & Ed25519 Audit Certificates\n\n",
    );
    md.push_str("| Kernel | Source | `unsafe` | `trusted` | 0-BC Proved | Peak Stack | Worst-Case WCET | `.noeb` v2 | Signed JSON / HTML | Ed25519 Key Fingerprint | Tamper Gate |\n");
    md.push_str("| :--- | :--- | :-: | :-: | ---: | ---: | :-: | ---: | ---: | :--- | :-: |\n");
    for a in [&report.rust_audit, &report.python_audit] {
        let _ = writeln!(
            md,
            "| `{}` | `{}` | {} | {} | **{}** | {} B | `{}` | {} B | {} B / {} B | `{}` | {} |",
            a.name,
            a.source_rel_path,
            if a.zero_unsafe { "0" } else { "FAIL" },
            a.trusted_sites,
            a.eliminated_bounds_checks,
            a.peak_stack_bytes,
            a.worst_case_complexity,
            a.noeb_v2_bytes,
            a.signed_json_bytes,
            a.signed_html_bytes,
            a.key_fingerprint,
            if a.tamper_rejected {
                "REJECTED"
            } else {
                "FAIL"
            }
        );
    }

    md.push_str("\n## 5. Parity Details & Fairness Notes\n\n");
    for r in &report.rust_workloads {
        let _ = writeln!(
            md,
            "- **Rust `{}`**: {} — _{}_",
            r.name, r.workload, r.parity_detail
        );
    }
    for r in &report.python_workloads {
        let _ = writeln!(
            md,
            "- **Python `{}`**: {} — _{}_",
            r.name, r.workload, r.parity_detail
        );
    }

    md.push_str("\n## Reproducing This Report\n\n");
    md.push_str("```bash\n");
    md.push_str("# Run full live Rust+Noesis & Python+Noesis dogfooding benchmark and write DOGFOOD_REPORT.md\n");
    md.push_str("RUSTFLAGS=\"-C target-cpu=native\" cargo run --release --example dogfood_bench -- --write-report\n\n");
    md.push_str("# Generate both binding packages + Ed25519 audit certificates into a directory\n");
    md.push_str(
        "cargo run --release --example dogfood_bench -- --bind-only /tmp/noesis-dogfood-out\n\n",
    );
    md.push_str("# Run the 16-test production dogfooding integration suite\n");
    md.push_str("cargo test --test dogfood_integration\n");
    md.push_str("```\n");

    md
}

pub fn write_dogfood_report(report: &DogfoodReport, out_path: &Path) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create `{}`: {e}", parent.display()))?;
    }
    let markdown = render_dogfood_markdown(report);
    fs::write(out_path, markdown)
        .map_err(|e| format!("failed to write `{}`: {e}", out_path.display()))
}

fn print_usage() {
    eprintln!(
        "Noesis Production Dogfooding Harness — Live Hybrid Rust+Noesis & Python+Noesis Benchmark\n\n\
         USAGE:\n  \
           dogfood_bench [OPTIONS]\n\n\
         OPTIONS:\n  \
           --write-report        Write bench/leaderboard/DOGFOOD_REPORT.md\n  \
           --out <PATH>          Override output Markdown file path\n  \
           --quick               Run compact workloads for fast CI smoke checks\n  \
           --bind-only <DIR>     Package Rust & Python bindings + Ed25519 audit certs into <DIR> and exit\n  \
           --keep-temp           Retain staged build workspace under /tmp for inspection\n  \
           -h, --help            Print this help message"
    );
}

fn main() {
    let mut cfg = DogfoodConfig::default();
    let mut write_report = false;
    let mut bind_only_dir: Option<PathBuf> = None;
    let mut out_path = repo_root()
        .join("bench")
        .join("leaderboard")
        .join("DOGFOOD_REPORT.md");

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--write-report" => write_report = true,
            "--quick" => cfg.quick = true,
            "--keep-temp" => cfg.keep_temp = true,
            "--out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --out requires a file path");
                    process::exit(2);
                }
                out_path = PathBuf::from(&args[i]);
            }
            "--bind-only" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --bind-only requires an output directory");
                    process::exit(2);
                }
                bind_only_dir = Some(PathBuf::from(&args[i]));
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => {
                eprintln!("error: unrecognized option `{other}`");
                print_usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(dir) = bind_only_dir {
        match emit_dogfood_packages(&dir) {
            Ok(emitted) => {
                println!(
                    "Packaged Rust+Noesis crate   : {}",
                    emitted.rust_pkg_dir.display()
                );
                println!(
                    "Packaged Rust audit certs    : {}",
                    emitted.rust_audit_dir.display()
                );
                println!(
                    "Packaged Python+Noesis pkg   : {}",
                    emitted.python_pkg_dir.display()
                );
                println!(
                    "Packaged Python PEP 427 .whl : {}",
                    emitted.python_artifacts.primary_artifact.display()
                );
                println!(
                    "Packaged Python audit certs  : {}",
                    emitted.python_audit_dir.display()
                );
            }
            Err(e) => {
                eprintln!("dogfood_bench --bind-only failed: {e}");
                process::exit(1);
            }
        }
        return;
    }

    let report = match run_dogfood_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("dogfood_bench failed: {e}");
            process::exit(1);
        }
    };

    let markdown = render_dogfood_markdown(&report);
    println!("{markdown}");

    if write_report {
        if let Err(e) = write_dogfood_report(&report, &out_path) {
            eprintln!("error writing {}: {e}", out_path.display());
            process::exit(1);
        }
        eprintln!("Wrote production dogfooding report: {}", out_path.display());
    }
}
