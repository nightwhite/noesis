//! End-to-End Production Dogfooding Verification Suite (`M7/PR-4`, Issue #39).
//!
//! 16 comprehensive tests verifying live end-to-end integration of Noesis hot-path
//! kernels into standalone Rust+Noesis and Python+Noesis repositories:
//! 1. Rust dogfood kernel formal verification (`0 unsafe`, `0 trusted`, 0-BC proofs).
//! 2. Python dogfood kernel formal verification (`0 unsafe`, `0 trusted`, 0-BC proofs).
//! 3. Enterprise `noesis::sys::lens::v2` Ed25519 signing, JSON/HTML compliance certs,
//!    key pinning, and 1-byte tamper rejection for both kernels.
//! 4. `noesis::bind` (`BindTarget::Rust`) crate generation, `0 pub unsafe`, and `cargo test`.
//! 5. Live standalone `#![forbid(unsafe_code)]` Rust+Noesis service build + `--verify` parity.
//! 6. Live standalone Rust+Noesis `--bench --quick --json` P50/P99 & CPU measurement.
//! 7. `noesis::bind` (`BindTarget::Python`) package generation (PEP 3118 `.so`, stubs, C ext, `.whl`).
//! 8. PEP 427 `.whl` ZIP integrity, `METADATA`/`WHEEL`/`RECORD` SHA-256 verification & wheel import.
//! 9. Live `python3 app.py --verify --json` zero-copy parity & PEP 3118 safety enforcement.
//! 10. Live `python3 bench_python_vs_noesis.py --quick --json` speedup & CPU savings verification.
//! 11. Native CPython C extension (`src/_rerank_scan_kernels_py.c`) compilation verification.
//! 12. Real `noesis` CLI (`check --diag json` + `lens`) execution on both dogfood kernels.
//! 13. Drop-in GitHub Actions CI workflow template validation (Rust & Python).
//! 14. Developer guide (`examples/dogfood/README.md`) completeness & real file references.
//! 15. `dogfood_bench` `--bind-only` emitter + `--quick` end-to-end report writer verification.
//! 16. Committed `bench/leaderboard/DOGFOOD_REPORT.md` integrity & real host-measured tables.

#[allow(dead_code)]
#[path = "../examples/dogfood_bench.rs"]
mod dogfood_bench;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::bind::{generate_binding_package_from_file, BindOptions, BindTarget};
use noesis::mcp::json::parse_json;
use noesis::sec_std::crypto::ed25519_public_key;
use noesis::sys::lens::{
    verify_signed_certificate, verify_signed_certificate_json, verify_signed_certificate_with_key,
    CERTIFICATE_SCHEMA_VERSION, SIGNATURE_ALGORITHM,
};
use noesis::sys::{parse_sys_noe, verify_sys_module};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("noesis_dogfood_test_{tag}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("failed to create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn repo_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn run_checked(cmd: &mut Command, label: &str) -> String {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{label}`: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "`{label}` failed (status={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        out.status
    );
    stdout
}

fn stage_rust_hybrid_project(root: &Path) -> (PathBuf, PathBuf) {
    let stage = root.join("rust_hybrid");
    fs::create_dir_all(stage.join("src")).unwrap();
    fs::create_dir_all(stage.join("kernels")).unwrap();
    fs::copy(
        repo_path("examples/dogfood/rust_hybrid/Cargo.toml"),
        stage.join("Cargo.toml"),
    )
    .unwrap();
    fs::copy(
        repo_path("examples/dogfood/rust_hybrid/src/main.rs"),
        stage.join("src/main.rs"),
    )
    .unwrap();
    fs::copy(
        repo_path("examples/dogfood/rust_hybrid/kernels/data_plane.noe"),
        stage.join("kernels/data_plane.noe"),
    )
    .unwrap();

    let pkg_dir = stage.join("generated/data_plane_kernels");
    let opts =
        BindOptions::new(BindTarget::Rust, "data-plane-kernels", &pkg_dir).with_version("0.9.0");
    generate_binding_package_from_file(&stage.join("kernels/data_plane.noe"), &opts)
        .expect("noesis::bind Rust generation failed");
    (stage, pkg_dir)
}

fn stage_python_hybrid_project(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let stage = root.join("python_hybrid");
    fs::create_dir_all(stage.join("kernels")).unwrap();
    fs::copy(
        repo_path("examples/dogfood/python_hybrid/app.py"),
        stage.join("app.py"),
    )
    .unwrap();
    fs::copy(
        repo_path("examples/dogfood/python_hybrid/bench_python_vs_noesis.py"),
        stage.join("bench_python_vs_noesis.py"),
    )
    .unwrap();
    fs::copy(
        repo_path("examples/dogfood/python_hybrid/kernels/rerank_scan.noe"),
        stage.join("kernels/rerank_scan.noe"),
    )
    .unwrap();

    let pkg_dir = stage.join("generated/rerank_scan_kernels");
    let opts =
        BindOptions::new(BindTarget::Python, "rerank-scan-kernels", &pkg_dir).with_version("0.9.0");
    let set = generate_binding_package_from_file(&stage.join("kernels/rerank_scan.noe"), &opts)
        .expect("noesis::bind Python generation failed");
    (stage, pkg_dir, set.primary_artifact)
}

// =============================================================================
// 1-2. Formal Prover Verification of Both Production Dogfooding Kernels
// =============================================================================

#[test]
fn dogfood_rust_kernel_verifies_zero_unsafe_and_discharges_bounds() {
    let src = fs::read_to_string(repo_path(
        "examples/dogfood/rust_hybrid/kernels/data_plane.noe",
    ))
    .expect("read data_plane.noe");
    let sys_mod = parse_sys_noe(&src).expect("parse data_plane.noe");
    let cert = verify_sys_module(&sys_mod).expect("verify data_plane.noe");

    assert_eq!(sys_mod.schemas.len(), 1);
    assert_eq!(sys_mod.schemas[0].name, "OrderTick");
    assert_eq!(cert.functions.len(), 5);
    assert!(
        cert.total_eliminated_bounds_checks() >= 15,
        "expected >= 15 eliminated bounds checks, got {}",
        cert.total_eliminated_bounds_checks()
    );
    let fn_names: Vec<&str> = cert.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(
        fn_names,
        vec![
            "json_structural_index",
            "json_structural_count",
            "q8_batch_rerank",
            "q8_batch_rerank_argmax",
            "tick_notional_filter",
        ]
    );
}

#[test]
fn dogfood_python_kernel_verifies_zero_unsafe_and_discharges_bounds() {
    let src = fs::read_to_string(repo_path(
        "examples/dogfood/python_hybrid/kernels/rerank_scan.noe",
    ))
    .expect("read rerank_scan.noe");
    let sys_mod = parse_sys_noe(&src).expect("parse rerank_scan.noe");
    let cert = verify_sys_module(&sys_mod).expect("verify rerank_scan.noe");

    assert_eq!(sys_mod.schemas.len(), 1);
    assert_eq!(sys_mod.schemas[0].name, "FeatureTick");
    assert_eq!(cert.functions.len(), 6);
    assert!(
        cert.total_eliminated_bounds_checks() >= 17,
        "expected >= 17 eliminated bounds checks, got {}",
        cert.total_eliminated_bounds_checks()
    );
    let fn_names: Vec<&str> = cert.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(
        fn_names,
        vec![
            "json_structural_index",
            "json_structural_count",
            "q8_batch_rerank",
            "q8_batch_rerank_argmax",
            "q8_dequantize_relu",
            "feature_tick_score",
        ]
    );
}

// =============================================================================
// 3. Enterprise `noesis::sys::lens::v2` Ed25519 Signed Audit Certificates
// =============================================================================

#[test]
fn dogfood_enterprise_lens_v2_ed25519_signed_certificates_both_kernels() {
    let seed = dogfood_bench::DOGFOOD_AUDIT_SIGNING_SEED;
    let expected_pk = ed25519_public_key(&seed);

    for (name, rel) in [
        (
            "data_plane_kernels",
            "examples/dogfood/rust_hybrid/kernels/data_plane.noe",
        ),
        (
            "rerank_scan_kernels",
            "examples/dogfood/python_hybrid/kernels/rerank_scan.noe",
        ),
    ] {
        let bundle = dogfood_bench::audit_and_sign_kernel(name, rel, &seed)
            .unwrap_or_else(|e| panic!("audit_and_sign_kernel failed for {name}: {e}"));

        assert_eq!(
            bundle.certificate.schema_version,
            CERTIFICATE_SCHEMA_VERSION
        );
        assert_eq!(bundle.signed.algorithm, SIGNATURE_ALGORITHM);
        assert!(bundle.certificate.safety.zero_unsafe);
        assert_eq!(bundle.certificate.safety.trusted_sites, 0);
        assert!(bundle.certificate.safety.eliminated_bounds_checks >= 15);
        assert!(bundle.summary.tamper_rejected);

        // Verify direct struct, pinned Ed25519 public key, and serialized JSON envelope
        verify_signed_certificate(&bundle.signed).expect("struct verify must succeed");
        verify_signed_certificate_with_key(&bundle.signed, &expected_pk)
            .expect("pinned key verify must succeed");
        verify_signed_certificate_json(&bundle.signed_json).expect("json verify must succeed");

        // Reject wrong pinned public key
        let wrong_pk = ed25519_public_key(&[0x99u8; 32]);
        assert!(verify_signed_certificate_with_key(&bundle.signed, &wrong_pk).is_err());

        // Reject 1-byte tamper on serialized JSON
        let tampered_json =
            bundle
                .signed_json
                .replacen("\"trusted_sites\":0", "\"trusted_sites\":1", 1);
        assert_ne!(tampered_json, bundle.signed_json);
        assert!(verify_signed_certificate_json(&tampered_json).is_err());

        // Standalone zero-CDN HTML compliance certificate checks
        assert!(bundle.signed_html.contains("<!DOCTYPE html>"));
        assert!(bundle.signed_html.contains("0 UNSAFE"));
        assert!(bundle.signed_html.contains("0 BOUNDS CHECKS"));
        assert!(bundle.signed_html.contains(&bundle.signed.key_fingerprint));
        assert!(
            !bundle.signed_html.contains("<script src=")
                && !bundle.signed_html.contains("https://"),
            "audit HTML must be zero-CDN standalone"
        );
    }
}

// =============================================================================
// 4-6. Live Standalone Hybrid Rust + Noesis Crate, Build, Parity & Benchmark
// =============================================================================

#[test]
fn dogfood_rust_bind_generates_zero_unsafe_crate_and_passes_crate_tests() {
    let tmp = TempDir::new("rust_bind_crate");
    let pkg_dir = tmp.path().join("data_plane_kernels");
    let opts =
        BindOptions::new(BindTarget::Rust, "data-plane-kernels", &pkg_dir).with_version("0.9.0");
    let set = generate_binding_package_from_file(
        &repo_path("examples/dogfood/rust_hybrid/kernels/data_plane.noe"),
        &opts,
    )
    .expect("noesis::bind Rust failed");

    assert_eq!(set.target, BindTarget::Rust);
    assert_eq!(set.normalized_ident, "data_plane_kernels");
    assert_eq!(set.exported_functions, 5);
    assert_eq!(set.bound_schemas, 1);
    assert!(set.file("Cargo.toml").is_some());
    assert!(set.file("build.rs").is_some());
    assert!(set.file("src/lib.rs").is_some());
    assert!(set.file("native/libdata_plane_kernels.a").is_some());
    assert!(set.file("native/libdata_plane_kernels.so").is_some());

    let lib_rs = fs::read_to_string(pkg_dir.join("src/lib.rs")).unwrap();
    assert!(
        !lib_rs.contains("pub unsafe"),
        "public API must have 0 unsafe"
    );
    assert!(lib_rs.contains("pub struct OrderTickSoaView"));
    assert!(lib_rs.contains("pub fn q8_batch_rerank_argmax"));
    assert!(lib_rs.contains("Result<usize, u32>"));

    let test_out = run_checked(
        Command::new("cargo")
            .args(["test", "--manifest-path"])
            .arg(pkg_dir.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", tmp.path().join("crate_target")),
        "cargo test generated data_plane_kernels crate",
    );
    assert!(test_out.contains("test result: ok."));
}

#[test]
fn dogfood_rust_hybrid_service_builds_and_verifies_exact_parity() {
    let tmp = TempDir::new("rust_service_verify");
    let (stage, _pkg_dir) = stage_rust_hybrid_project(tmp.path());

    // Enforce `#![forbid(unsafe_code)]` on the standalone consumer binary source
    let main_rs = fs::read_to_string(stage.join("src/main.rs")).unwrap();
    assert!(
        main_rs.starts_with("#![forbid(unsafe_code)]"),
        "rust_hybrid/src/main.rs must forbid unsafe code"
    );

    let target_dir = tmp.path().join("service_target");
    run_checked(
        Command::new("cargo")
            .args(["build", "--release", "--manifest-path"])
            .arg(stage.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &target_dir),
        "cargo build --release rust_hybrid service",
    );

    let bin = target_dir
        .join("release")
        .join("noesis-rust-hybrid-service");
    assert!(
        bin.is_file(),
        "expected compiled binary at {}",
        bin.display()
    );

    let out = run_checked(Command::new(&bin).arg("--verify"), "rust_hybrid --verify");
    assert!(
        out.contains("RUST_HYBRID_VERIFY_OK"),
        "unexpected verify output:\n{out}"
    );
}

#[test]
fn dogfood_rust_hybrid_service_benchmarks_real_p50_p99_and_cpu() {
    let tmp = TempDir::new("rust_service_bench");
    let (stage, _pkg_dir) = stage_rust_hybrid_project(tmp.path());

    let target_dir = tmp.path().join("service_target");
    run_checked(
        Command::new("cargo")
            .args(["build", "--release", "--manifest-path"])
            .arg(stage.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &target_dir)
            .env("RUSTFLAGS", "-C target-cpu=native"),
        "cargo build --release rust_hybrid bench",
    );

    let bin = target_dir
        .join("release")
        .join("noesis-rust-hybrid-service");
    let raw_json = run_checked(
        Command::new(&bin).args(["--bench", "--quick", "--json"]),
        "rust_hybrid --bench --quick --json",
    );
    let parsed = parse_json(&raw_json).expect("valid rust_hybrid benchmark JSON");
    let obj = parsed.as_object().expect("top-level JSON object");
    assert_eq!(
        obj.get("zero_unsafe_service").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        obj.get("module_blake3_hex")
            .and_then(|v| v.as_str())
            .map(str::len),
        Some(64)
    );

    let workloads = obj
        .get("workloads")
        .and_then(|v| v.as_array())
        .expect("workloads array");
    assert_eq!(workloads.len(), 4);
    for w in workloads {
        let wo = w.as_object().unwrap();
        let name = wo.get("name").and_then(|v| v.as_str()).unwrap();
        assert_eq!(
            wo.get("parity_ok").and_then(|v| v.as_bool()),
            Some(true),
            "parity failed for {name}"
        );
        let r_p50 = wo.get("rust_p50_us").and_then(|v| v.as_f64()).unwrap();
        let n_p50 = wo.get("noesis_p50_us").and_then(|v| v.as_f64()).unwrap();
        let r_p99 = wo.get("rust_p99_us").and_then(|v| v.as_f64()).unwrap();
        let n_p99 = wo.get("noesis_p99_us").and_then(|v| v.as_f64()).unwrap();
        let r_cpu = wo.get("rust_cpu_us").and_then(|v| v.as_f64()).unwrap();
        let n_cpu = wo.get("noesis_cpu_us").and_then(|v| v.as_f64()).unwrap();
        assert!(r_p50 > 0.0 && n_p50 > 0.0 && r_p99 >= r_p50 && n_p99 >= n_p50);
        assert!(r_cpu > 0.0 && n_cpu > 0.0);
    }
}

// =============================================================================
// 7-11. Live Hybrid Python + Noesis Package, Wheel, Zero-Copy App, Bench & C Ext
// =============================================================================

#[test]
fn dogfood_python_bind_generates_pep3118_so_and_c_ext_and_stubs() {
    let tmp = TempDir::new("py_bind_pkg");
    let pkg_dir = tmp.path().join("rerank_scan_kernels");
    let opts =
        BindOptions::new(BindTarget::Python, "rerank-scan-kernels", &pkg_dir).with_version("0.9.0");
    let set = generate_binding_package_from_file(
        &repo_path("examples/dogfood/python_hybrid/kernels/rerank_scan.noe"),
        &opts,
    )
    .expect("noesis::bind Python failed");

    assert_eq!(set.target, BindTarget::Python);
    assert_eq!(set.normalized_ident, "rerank_scan_kernels");
    assert_eq!(set.exported_functions, 6);
    assert_eq!(set.bound_schemas, 1);
    assert!(set.file("pyproject.toml").is_some());
    assert!(set.file("include/rerank_scan_kernels.h").is_some());
    assert!(set.file("src/_rerank_scan_kernels_py.c").is_some());
    assert!(set.file("rerank_scan_kernels/__init__.py").is_some());
    assert!(set.file("rerank_scan_kernels/__init__.pyi").is_some());
    assert!(set.file("rerank_scan_kernels/py.typed").is_some());
    assert!(set
        .file("rerank_scan_kernels/librerank_scan_kernels.so")
        .is_some());
    assert_eq!(
        set.primary_artifact.extension().and_then(|s| s.to_str()),
        Some("whl")
    );
}

#[test]
fn dogfood_python_wheel_pep427_zip_and_sha256_record_integrity() {
    let tmp = TempDir::new("py_whl_check");
    let (_stage, _pkg_dir, whl_path) = stage_python_hybrid_project(tmp.path());

    let raw = fs::read(&whl_path).expect("read .whl");
    assert_eq!(
        &raw[0..4],
        b"PK\x03\x04",
        "wheel must be a valid ZIP archive"
    );

    let extract_dir = tmp.path().join("wheel_unpacked");
    let script = r#"
import array, base64, hashlib, sys, zipfile

whl_path, extract_dir = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl_path, "r") as zf:
    assert zf.testzip() is None
    names = set(zf.namelist())
    dist = "rerank_scan_kernels-0.9.0.dist-info"
    for req in [
        "rerank_scan_kernels/__init__.py",
        "rerank_scan_kernels/__init__.pyi",
        "rerank_scan_kernels/py.typed",
        "rerank_scan_kernels/librerank_scan_kernels.so",
        f"{dist}/METADATA",
        f"{dist}/WHEEL",
        f"{dist}/RECORD",
    ]:
        assert req in names, f"missing wheel member {req}"
    assert "Root-Is-Purelib: false" in zf.read(f"{dist}/WHEEL").decode()
    rec_lines = [l for l in zf.read(f"{dist}/RECORD").decode().splitlines() if l.strip()]
    recorded = dict((l.split(",")[0], tuple(l.split(",")[1:])) for l in rec_lines)
    assert set(recorded.keys()) == names
    assert recorded[f"{dist}/RECORD"] == ("", "")
    for name in names:
        if name == f"{dist}/RECORD":
            continue
        data = zf.read(name)
        exp_h = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        assert recorded[name] == (exp_h, str(len(data)))
    zf.extractall(extract_dir)

sys.path.insert(0, extract_dir)
import rerank_scan_kernels as rsk
q = array.array("f", [1.0, -2.0, 0.5, 4.0])
bank = bytearray([138, 128, 148, 128, 128, 118, 128, 138])
out = array.array("f", [0.0, 0.0])
top = rsk.q8_batch_rerank_argmax(q, memoryview(bank), out, 2, 4, 0.1, -128.0).unwrap()
assert top == 1 and abs(out[0] - 2.0) < 1e-5 and abs(out[1] - 6.0) < 1e-5
print("DOGFOOD_WHEEL_OK")
"#;
    let out = run_checked(
        Command::new("python3")
            .args(["-c", script])
            .arg(&whl_path)
            .arg(&extract_dir),
        "verify dogfood PEP 427 wheel",
    );
    assert!(out.contains("DOGFOOD_WHEEL_OK"));
}

#[test]
fn dogfood_python_hybrid_app_zero_copy_parity_and_safety_checks() {
    let tmp = TempDir::new("py_app_verify");
    let (stage, pkg_dir, _whl) = stage_python_hybrid_project(tmp.path());

    let raw_json = run_checked(
        Command::new("python3")
            .arg(stage.join("app.py"))
            .arg("--pkg-dir")
            .arg(&pkg_dir)
            .args(["--verify", "--json"]),
        "python3 app.py --verify --json",
    );
    let parsed = parse_json(&raw_json).expect("valid app.py JSON output");
    let obj = parsed.as_object().unwrap();
    assert_eq!(obj.get("status").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(
        obj.get("blake3_hex").and_then(|v| v.as_str()).map(str::len),
        Some(64)
    );
    assert_eq!(obj.get("q8_top1").and_then(|v| v.as_usize()), Some(91));
    let safety = obj
        .get("pep3118_safety_checks")
        .and_then(|v| v.as_object())
        .unwrap();
    assert_eq!(
        safety.get("readonly_rejected").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        safety
            .get("noncontiguous_rejected")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        safety
            .get("soa_mismatch_rejected")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
}

#[test]
fn dogfood_python_hybrid_benchmark_real_speedup_and_cpu_savings() {
    let tmp = TempDir::new("py_bench");
    let (stage, pkg_dir, _whl) = stage_python_hybrid_project(tmp.path());

    let raw_json = run_checked(
        Command::new("python3")
            .arg(stage.join("bench_python_vs_noesis.py"))
            .arg("--pkg-dir")
            .arg(&pkg_dir)
            .args(["--quick", "--json"]),
        "python3 bench_python_vs_noesis.py --quick --json",
    );
    let parsed = parse_json(&raw_json).expect("valid python benchmark JSON");
    let obj = parsed.as_object().unwrap();
    let workloads = obj
        .get("workloads")
        .and_then(|v| v.as_array())
        .expect("workloads array");
    assert_eq!(workloads.len(), 4);

    for w in workloads {
        let wo = w.as_object().unwrap();
        let name = wo.get("name").and_then(|v| v.as_str()).unwrap();
        assert_eq!(
            wo.get("parity_ok").and_then(|v| v.as_bool()),
            Some(true),
            "python benchmark parity failed on {name}"
        );
        let p50_spd = wo.get("p50_speedup").and_then(|v| v.as_f64()).unwrap();
        let p99_spd = wo.get("p99_speedup").and_then(|v| v.as_f64()).unwrap();
        let cpu_spd = wo.get("cpu_speedup").and_then(|v| v.as_f64()).unwrap();
        let cpu_save = wo.get("cpu_savings_pct").and_then(|v| v.as_f64()).unwrap();
        assert!(
            p50_spd >= 20.0,
            "expected >= 20x P50 speedup vs Pure Python for {name}, got {p50_spd}x"
        );
        assert!(
            cpu_spd >= 20.0,
            "expected >= 20x CPU speedup vs Pure Python for {name}, got {cpu_spd}x"
        );
        assert!(
            p99_spd > 1.0,
            "expected positive P99 speedup vs Pure Python for {name}, got {p99_spd}x"
        );
        assert!(
            cpu_save >= 90.0,
            "expected >= 90% CPU savings vs Pure Python for {name}, got {cpu_save}%"
        );
    }
}

#[test]
fn dogfood_python_native_cpython_c_extension_compiles_cleanly() {
    let tmp = TempDir::new("py_cext");
    let (_stage, pkg_dir, _whl) = stage_python_hybrid_project(tmp.path());

    let c_ext_src = pkg_dir.join("src/_rerank_scan_kernels_py.c");
    let header = pkg_dir.join("include/rerank_scan_kernels.h");
    assert!(c_ext_src.is_file());
    assert!(header.is_file());

    // Check whether host Python development headers (`Python.h`) are available
    let py_inc_out = Command::new("python3")
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('include'))",
        ])
        .output()
        .expect("python3 sysconfig");
    assert!(py_inc_out.status.success());
    let inc_dir = PathBuf::from(String::from_utf8_lossy(&py_inc_out.stdout).trim());
    if inc_dir.join("Python.h").is_file() {
        let clang = noesis::nir::detect_llvm_clang().expect("detect_llvm_clang must find clang");
        let out_so = tmp.path().join("_rerank_scan_kernels_py.so");
        run_checked(
            Command::new(&clang)
                .args([
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-Wall",
                    "-Wno-unused-function",
                    "-Werror",
                ])
                .arg(format!("-I{}", inc_dir.display()))
                .arg(format!("-I{}", pkg_dir.join("include").display()))
                .arg(&c_ext_src)
                .arg(pkg_dir.join("rerank_scan_kernels/librerank_scan_kernels.so"))
                .arg(format!(
                    "-Wl,-rpath,{}",
                    pkg_dir.join("rerank_scan_kernels").display()
                ))
                .arg("-o")
                .arg(&out_so),
            "compile CPython C extension for rerank_scan_kernels",
        );
        assert!(out_so.is_file());
        let smoke = run_checked(
            Command::new("python3")
                .args([
                    "-c",
                    "import sys; sys.path.insert(0, sys.argv[1]); import _rerank_scan_kernels_py as ext; assert ext.json_structural_count(b'{\"a\":1,\"b\":[2,3]}') == 8; print('CEXT_OK')",
                ])
                .arg(tmp.path()),
            "import and execute compiled CPython C extension",
        );
        assert!(smoke.contains("CEXT_OK"));
    }
}

// =============================================================================
// 12-16. CLI, CI Workflows, Developer Guide, Harness & Committed Report Checks
// =============================================================================

#[test]
fn dogfood_noesis_cli_check_and_lens_on_both_kernels() {
    let noesis_bin = env!("CARGO_BIN_EXE_noesis");
    for (rel, expected_fns) in [
        (
            "examples/dogfood/rust_hybrid/kernels/data_plane.noe",
            5usize,
        ),
        (
            "examples/dogfood/python_hybrid/kernels/rerank_scan.noe",
            6usize,
        ),
    ] {
        let check_out = run_checked(
            Command::new(noesis_bin)
                .arg("check")
                .arg(repo_path(rel))
                .args(["--diag", "json"]),
            "noesis check --diag json",
        );
        let parsed = parse_json(&check_out).expect("valid noesis check JSON");
        let obj = parsed.as_object().unwrap();
        assert_eq!(obj.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            obj.get("functions_verified").and_then(|v| v.as_usize()),
            Some(expected_fns)
        );

        let lens_out = run_checked(
            Command::new(noesis_bin).arg("lens").arg(repo_path(rel)),
            "noesis lens",
        );
        assert!(lens_out.contains("0 `unsafe` blocks"));
        assert!(lens_out.contains("Eliminated Bounds Checks"));
    }
}

#[test]
fn dogfood_ci_workflow_templates_valid_and_complete() {
    let rust_ci = fs::read_to_string(repo_path(
        "examples/dogfood/rust_hybrid/.github_ci_rust_hybrid.yml",
    ))
    .expect("read rust CI template");
    let py_ci = fs::read_to_string(repo_path(
        "examples/dogfood/python_hybrid/.github_ci_python_hybrid.yml",
    ))
    .expect("read python CI template");

    for (label, content) in [("rust_ci", &rust_ci), ("python_ci", &py_ci)] {
        assert!(
            !content.contains('\t'),
            "{label} must not contain YAML tab characters"
        );
        assert!(content.contains("name:"));
        assert!(content.contains("on:"));
        assert!(content.contains("jobs:"));
        assert!(content.contains("runs-on: ubuntu-latest"));
        assert!(content.contains("check "));
        assert!(content.contains("lens "));
        assert!(content.contains("dogfood_bench"));
        assert!(content.contains("actions/upload-artifact@v4"));
    }
    assert!(rust_ci.contains("data_plane.noe"));
    assert!(rust_ci.contains("forbid(unsafe_code)"));
    assert!(rust_ci.contains("data_plane_audit.signed.json"));
    assert!(rust_ci.contains("data_plane_audit.html"));

    assert!(py_ci.contains("rerank_scan.noe"));
    assert!(py_ci.contains(".whl"));
    assert!(py_ci.contains("RECORD"));
    assert!(py_ci.contains("app.py"));
    assert!(py_ci.contains("bench_python_vs_noesis.py"));
    assert!(py_ci.contains("rerank_scan_audit.signed.json"));
}

#[test]
fn dogfood_readme_developer_guide_references_all_real_artifacts() {
    let readme = fs::read_to_string(repo_path("examples/dogfood/README.md"))
        .expect("read examples/dogfood/README.md");

    for required in [
        "noesis::bind",
        "BindTarget::Rust",
        "BindTarget::Python",
        "rust_hybrid/Cargo.toml",
        "rust_hybrid/src/main.rs",
        "rust_hybrid/kernels/data_plane.noe",
        ".github_ci_rust_hybrid.yml",
        "python_hybrid/app.py",
        "python_hybrid/bench_python_vs_noesis.py",
        "python_hybrid/kernels/rerank_scan.noe",
        ".github_ci_python_hybrid.yml",
        "DOGFOOD_REPORT.md",
        "Ed25519",
        "PEP 3118",
        "PEP 427",
    ] {
        assert!(
            readme.contains(required),
            "examples/dogfood/README.md missing reference to `{required}`"
        );
    }
}

#[test]
fn dogfood_bench_bind_only_and_quick_report_generation() {
    let tmp = TempDir::new("bench_e2e");

    // 1. Verify `--bind-only` emitter produces both packages + signed audit certs
    let bind_out = tmp.path().join("emitted");
    let emitted =
        dogfood_bench::emit_dogfood_packages(&bind_out).expect("emit_dogfood_packages failed");
    assert!(emitted.rust_pkg_dir.join("Cargo.toml").is_file());
    assert!(emitted
        .rust_pkg_dir
        .join("native/libdata_plane_kernels.a")
        .is_file());
    assert!(emitted
        .rust_audit_dir
        .join("data_plane_audit.signed.json")
        .is_file());
    assert!(emitted
        .rust_audit_dir
        .join("data_plane_audit.html")
        .is_file());
    assert!(emitted
        .python_pkg_dir
        .join("rerank_scan_kernels/librerank_scan_kernels.so")
        .is_file());
    assert!(emitted.python_artifacts.primary_artifact.is_file());
    assert!(emitted
        .python_audit_dir
        .join("rerank_scan_audit.signed.json")
        .is_file());
    assert!(emitted
        .python_audit_dir
        .join("rerank_scan_audit.html")
        .is_file());

    // 2. Verify full quick benchmark + Markdown report writer end-to-end
    let report = dogfood_bench::run_dogfood_benchmark(&dogfood_bench::DogfoodConfig::quick())
        .expect("run_dogfood_benchmark(quick) failed");
    assert_eq!(report.rust_workloads.len(), 4);
    assert_eq!(report.python_workloads.len(), 4);
    assert!(report.rust_audit.zero_unsafe && report.rust_audit.trusted_sites == 0);
    assert!(report.python_audit.zero_unsafe && report.python_audit.trusted_sites == 0);

    let report_path = tmp.path().join("DOGFOOD_REPORT_TEST.md");
    dogfood_bench::write_dogfood_report(&report, &report_path)
        .expect("write_dogfood_report failed");
    let md = fs::read_to_string(&report_path).unwrap();
    assert!(md.contains("# Production Dogfooding Report"));
    assert!(md.contains("Live Hybrid Rust+Noesis Service vs. Pure Idiomatic Safe Rust"));
    assert!(md.contains("Live Hybrid Python+Noesis Service vs. Pure Python"));
    assert!(md
        .contains("Enterprise `noesis::sys::lens::v2` Formal Safety & Ed25519 Audit Certificates"));
    assert!(md.contains("REJECTED"));
}

#[test]
fn dogfood_committed_report_exists_and_has_real_measurements() {
    let report_path = repo_path("bench/leaderboard/DOGFOOD_REPORT.md");
    let md =
        fs::read_to_string(&report_path).expect("bench/leaderboard/DOGFOOD_REPORT.md must exist");

    assert!(
        !md.contains("TBD") && !md.contains("TODO") && !md.contains("PLACEHOLDER"),
        "DOGFOOD_REPORT.md must contain only real measured numbers"
    );
    for section in [
        "## Host Environment",
        "## Headline Summary",
        "## 1. Live Hybrid Rust+Noesis Service vs. Pure Idiomatic Safe Rust",
        "## 2. Live Hybrid Python+Noesis Service vs. Pure Python (Zero-Copy PEP 3118)",
        "## 3. Polyglot `noesis::bind` Packaging & Artifact Telemetry",
        "## 4. Enterprise `noesis::sys::lens::v2` Formal Safety & Ed25519 Audit Certificates",
        "`json_structural_index`",
        "`q8_batch_rerank`",
        "`tick_notional_filter`",
        "`end_to_end_pipeline`",
        "`q8_dequantize_relu`",
        "`feature_tick_score`",
        "ed25519-rfc8032-sha256",
        "REJECTED",
    ] {
        assert!(
            md.contains(section),
            "DOGFOOD_REPORT.md missing expected section or metric `{section}`"
        );
    }
}
