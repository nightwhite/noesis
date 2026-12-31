//! Integration & Consistency Verification Suite for the Noesis v1.0 Launch Kit (Issue #43).
//!
//! Verifies all deliverables with zero external Cargo dependencies:
//! 1. Interactive zero-CDN `site/` (`index.html`, `styles.css`, `app.js`, `data/benchmarks.json`)
//! 2. Exact numerical & cryptographic parity against repo benchmark artifacts and `selfhost/noesisc/`
//! 3. POSIX `sh` installer (`scripts/install.sh`) via `sh -n`, live `--dry-run`, and end-to-end SHA-256 tamper test
//! 4. GitHub Actions release & Pages workflow (`.github/workflows/release.yml`)
//! 5. Technical Launch Whitepaper (`docs/LAUNCH_PAPER.md`) & RFC Governance (`docs/RFC_PROCESS.md`)

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::mcp::{parse_json, tool_definitions, JsonValue};
use noesis::nir::blake3_256;
use noesis::sec_std::crypto::sha256;
use noesis::selfhost::{hex32, load_noesisc_from_fs, noesisc_source, NOESISC_MODULES};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_repo_file(rel: &str) -> String {
    let path = repo_root().join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read `{}`: {e}", path.display()))
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("noesis_launch_kit_{tag}_{pid}_{n}"));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).expect("failed to create temp test dir");
    dir
}

fn assert_approx_eq(lhs: f64, rhs: f64, eps: f64, label: &str) {
    assert!(
        (lhs - rhs).abs() <= eps,
        "mismatch for {label}: lhs={lhs}, rhs={rhs}, eps={eps}"
    );
}

#[test]
fn test_01_site_files_exist_and_non_empty() {
    for rel in [
        "site/index.html",
        "site/styles.css",
        "site/app.js",
        "site/data/benchmarks.json",
    ] {
        let content = read_repo_file(rel);
        assert!(
            content.len() > 256,
            "expected `{rel}` to be substantial, got {} bytes",
            content.len()
        );
    }
}

#[test]
fn test_02_site_zero_external_cdn_dependencies() {
    let html = read_repo_file("site/index.html");
    let css = read_repo_file("site/styles.css");
    let js = read_repo_file("site/app.js");

    // Check every <script ...> and <link ...> and <img ...> tag in HTML has no http:// or https://
    let lower_html = html.to_ascii_lowercase();
    for tag_prefix in ["<script", "<link", "<img"] {
        let mut cursor = 0usize;
        while let Some(rel_idx) = lower_html[cursor..].find(tag_prefix) {
            let start = cursor + rel_idx;
            let end = lower_html[start..]
                .find('>')
                .map(|off| start + off + 1)
                .unwrap_or(lower_html.len());
            let tag = &lower_html[start..end];
            assert!(
                !tag.contains("http://") && !tag.contains("https://") && !tag.contains("//cdn"),
                "external CDN dependency forbidden in `{tag_prefix}` tag: {tag}"
            );
            cursor = end;
        }
    }

    // CSS must not use external @import or url(http...)
    let lower_css = css.to_ascii_lowercase();
    assert!(
        !lower_css.contains("@import")
            && !lower_css.contains("http://")
            && !lower_css.contains("https://"),
        "site/styles.css must have zero external CDN imports or URLs"
    );

    // JS must not dynamically fetch external CDN scripts/styles
    assert!(
        !js.contains("cdn.jsdelivr.net")
            && !js.contains("unpkg.com")
            && !js.contains("cdnjs.cloudflare.com")
            && !js.contains("fonts.googleapis.com"),
        "site/app.js must not reference any third-party CDN"
    );
}

#[test]
fn test_03_site_html_contains_all_interactive_sections() {
    let html = read_repo_file("site/index.html");
    for required in [
        "href=\"./styles.css\"",
        "src=\"./app.js\"",
        "data-install-tab=\"curl\"",
        "data-install-tab=\"cargo\"",
        "data-suite=\"noesis_bench\"",
        "data-suite=\"server_showcase\"",
        "data-suite=\"dogfood\"",
        "data-suite=\"selfhost\"",
        "id=\"toggle-proof-highlights\"",
        "id=\"noesis-code-pane\"",
        "id=\"rust-code-pane\"",
        "id=\"arch-pipeline\"",
        "id=\"agent-ecosystem-tabs\"",
        "noesis skills",
        "noesis mcp",
        "docs/LAUNCH_PAPER.md",
        "docs/RFC_PROCESS.md",
    ] {
        assert!(
            html.contains(required),
            "site/index.html missing required element/hook `{required}`"
        );
    }
}

#[test]
fn test_04_site_app_js_passes_node_syntax_check() {
    let js_path = repo_root().join("site/app.js");
    let out = Command::new("node")
        .arg("--check")
        .arg(&js_path)
        .output()
        .expect("failed to invoke `node --check`");
    assert!(
        out.status.success(),
        "`node --check site/app.js` failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let js = read_repo_file("site/app.js");
    for required in [
        "fetch(\"./data/benchmarks.json\")",
        "renderNoesisBenchPanel",
        "renderServerShowcasePanel",
        "renderDogfoodPanel",
        "renderSelfHostPanel",
        "renderComparison",
        "renderArchitecture",
        "renderAgentSetup",
    ] {
        assert!(
            js.contains(required),
            "site/app.js missing required interactive handler `{required}`"
        );
    }
}

#[test]
fn test_05_site_benchmarks_json_exact_parity_with_results_json() {
    let site_raw = read_repo_file("site/data/benchmarks.json");
    let results_raw = read_repo_file("bench/leaderboard/results.json");

    let site_json = parse_json(&site_raw).expect("site/data/benchmarks.json is not valid JSON");
    let results_json =
        parse_json(&results_raw).expect("bench/leaderboard/results.json is not valid JSON");

    // Host metadata exact equality
    assert_eq!(
        site_json.get("host"),
        results_json.get("host"),
        "host metadata diverged between site/data/benchmarks.json and results.json"
    );

    let site_nb = site_json
        .get("noesis_bench")
        .expect("site/data/benchmarks.json missing `noesis_bench`");

    // Suite version, mode, honest reporting disclosure, summary, tasks, and model_profiles exact parity
    for key in [
        "suite_version",
        "mode",
        "honest_reporting_notice",
        "summary",
        "tasks",
        "model_profiles",
    ] {
        assert_eq!(
            site_nb.get(key),
            results_json.get(key),
            "noesis_bench.{key} diverged from bench/leaderboard/results.json"
        );
    }

    let tasks = site_nb
        .get("tasks")
        .and_then(JsonValue::as_array)
        .expect("noesis_bench.tasks must be an array");
    assert_eq!(tasks.len(), 10, "expected all 10 Noesis-Bench tasks");
}

#[test]
fn test_06_site_benchmarks_json_parity_with_server_showcase_md() {
    let site_json =
        parse_json(&read_repo_file("site/data/benchmarks.json")).expect("valid site json");
    let report = read_repo_file("bench/leaderboard/SERVER_SHOWCASE.md");
    let srv = site_json
        .get("server_showcase")
        .expect("missing server_showcase");

    assert_approx_eq(
        srv.get("geomean_qps_speedup")
            .and_then(JsonValue::as_f64)
            .unwrap(),
        2.06,
        1e-6,
        "server_showcase.geomean_qps_speedup",
    );
    assert_eq!(
        srv.get("mixed_noesis_qps").and_then(JsonValue::as_u64),
        Some(107_162)
    );
    assert_eq!(
        srv.get("mixed_rust_qps").and_then(JsonValue::as_u64),
        Some(37_537)
    );
    assert_approx_eq(
        srv.get("mixed_p99_speedup")
            .and_then(JsonValue::as_f64)
            .unwrap(),
        7.41,
        1e-6,
        "server_showcase.mixed_p99_speedup",
    );
    assert_eq!(
        srv.get("sustained_rss_delta_kib")
            .and_then(JsonValue::as_u64),
        Some(0)
    );
    assert_eq!(
        srv.get("eliminated_bounds_checks")
            .and_then(JsonValue::as_u64),
        Some(161)
    );

    let workloads = srv
        .get("workloads")
        .and_then(JsonValue::as_array)
        .expect("server workloads");
    assert_eq!(workloads.len(), 4);

    // Cross-verify against SERVER_SHOWCASE.md text
    for needle in [
        "**2.06x**",
        "107162",
        "37537",
        "**7.41x**",
        "126.2",
        "935.4",
        "**+0**",
        "**161**",
        "**4.19x**",
    ] {
        assert!(
            report.contains(needle),
            "SERVER_SHOWCASE.md missing expected verified figure `{needle}`"
        );
    }
}

#[test]
fn test_07_site_benchmarks_json_parity_with_dogfood_report_md() {
    let site_json =
        parse_json(&read_repo_file("site/data/benchmarks.json")).expect("valid site json");
    let report = read_repo_file("bench/leaderboard/DOGFOOD_REPORT.md");
    let df = site_json.get("dogfood").expect("missing dogfood");

    let rust_h = df.get("rust_hybrid").expect("missing rust_hybrid");
    let py_h = df.get("python_hybrid").expect("missing python_hybrid");

    assert_approx_eq(
        rust_h
            .get("geomean_p50_speedup")
            .and_then(JsonValue::as_f64)
            .unwrap(),
        6.55,
        1e-6,
        "rust_hybrid.geomean_p50_speedup",
    );
    assert_approx_eq(
        rust_h
            .get("geomean_p99_speedup")
            .and_then(JsonValue::as_f64)
            .unwrap(),
        8.21,
        1e-6,
        "rust_hybrid.geomean_p99_speedup",
    );
    assert_approx_eq(
        py_h.get("geomean_p50_speedup")
            .and_then(JsonValue::as_f64)
            .unwrap(),
        282.9,
        1e-6,
        "python_hybrid.geomean_p50_speedup",
    );
    assert_approx_eq(
        py_h.get("geomean_p99_speedup")
            .and_then(JsonValue::as_f64)
            .unwrap(),
        138.9,
        1e-6,
        "python_hybrid.geomean_p99_speedup",
    );
    assert_eq!(
        df.get("audit_fingerprint").and_then(JsonValue::as_str),
        Some("SHA256:21ea:828a:a178:4a65")
    );

    for needle in [
        "**6.55x**",
        "**8.21x**",
        "**83.5%**",
        "**282.9x**",
        "**138.9x**",
        "**99.59%**",
        "**31.08x**",
        "SHA256:21ea:828a:a178:4a65",
    ] {
        assert!(
            report.contains(needle),
            "DOGFOOD_REPORT.md missing expected verified figure `{needle}`"
        );
    }
}

#[test]
fn test_08_site_benchmarks_json_selfhost_matches_actual_noesisc_source() {
    let site_json =
        parse_json(&read_repo_file("site/data/benchmarks.json")).expect("valid site json");
    let sh = site_json.get("selfhost").expect("missing selfhost");

    let selfhost_dir = repo_root().join("selfhost/noesisc");
    assert_eq!(
        sh.get("source_path").and_then(JsonValue::as_str),
        Some("selfhost/noesisc/"),
        "selfhost.source_path must point to modular selfhost/noesisc/"
    );
    assert_eq!(
        sh.get("source_modules").and_then(JsonValue::as_u64),
        Some(NOESISC_MODULES.len() as u64),
        "selfhost.source_modules must match NOESISC_MODULES.len()"
    );
    assert_eq!(
        sh.get("source_functions").and_then(JsonValue::as_u64),
        Some(48),
        "selfhost.source_functions must be exact 48"
    );

    let linked_fs = load_noesisc_from_fs(&selfhost_dir)
        .expect("failed to resolve modular selfhost/noesisc/ from disk");
    let linked_embedded = noesisc_source();
    assert_eq!(
        linked_fs, linked_embedded,
        "live selfhost/noesisc/ filesystem resolution must match embedded noesisc_source()"
    );

    let actual_lines = linked_embedded.lines().count() as u64;
    let actual_sha256 = hex32(&sha256(linked_embedded.as_bytes()));
    let actual_blake3 = hex32(&blake3_256(linked_embedded.as_bytes()));

    assert_eq!(
        sh.get("source_bytes").and_then(JsonValue::as_u64),
        Some(linked_embedded.len() as u64),
        "selfhost.source_bytes must match linked selfhost/noesisc/ size"
    );
    assert_eq!(
        sh.get("source_lines").and_then(JsonValue::as_u64),
        Some(actual_lines),
        "selfhost.source_lines must match linked selfhost/noesisc/ line count"
    );
    assert_eq!(
        sh.get("source_sha256").and_then(JsonValue::as_str),
        Some(actual_sha256.as_str()),
        "selfhost.source_sha256 must match live SHA-256 of linked selfhost/noesisc/"
    );
    assert_eq!(
        sh.get("source_blake3").and_then(JsonValue::as_str),
        Some(actual_blake3.as_str()),
        "selfhost.source_blake3 must match live BLAKE3 of linked selfhost/noesisc/"
    );
    assert_eq!(sh.get("unsafe_blocks").and_then(JsonValue::as_u64), Some(0));
    assert_eq!(
        sh.get("trusted_blocks").and_then(JsonValue::as_u64),
        Some(0)
    );
    assert_eq!(
        sh.get("eliminated_bounds_checks")
            .and_then(JsonValue::as_u64),
        Some(551)
    );
    assert_eq!(
        sh.get("ir_fixed_point_verified")
            .and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        sh.get("obj_fixed_point_verified")
            .and_then(JsonValue::as_bool),
        Some(true)
    );
}

#[test]
fn test_09_site_code_comparisons_and_mcp_agents_parity() {
    let site_json =
        parse_json(&read_repo_file("site/data/benchmarks.json")).expect("valid site json");
    let kernels_src = read_repo_file("examples/sys/systems_kernels.noe");

    let comparisons = site_json
        .get("comparisons")
        .and_then(JsonValue::as_array)
        .expect("missing comparisons array");
    assert_eq!(comparisons.len(), 4);
    for cmp in comparisons {
        let id = cmp.get("id").and_then(JsonValue::as_str).unwrap();
        assert!(
            kernels_src.contains(&format!("fn {id} ")),
            "comparison kernel `{id}` not found in examples/sys/systems_kernels.noe"
        );
        assert!(!cmp
            .get("noesis_code")
            .and_then(JsonValue::as_array)
            .unwrap()
            .is_empty());
        assert!(!cmp
            .get("rust_code")
            .and_then(JsonValue::as_array)
            .unwrap()
            .is_empty());
    }

    // Verify all 7 MCP tools exposed by site match real `noesis::mcp::tool_definitions()`
    let live_tool_names: Vec<String> = tool_definitions()
        .iter()
        .map(|t| {
            t.get("name")
                .and_then(JsonValue::as_str)
                .unwrap()
                .to_string()
        })
        .collect();
    let site_tools = site_json
        .get("agents")
        .and_then(|a| a.get("mcp_tools"))
        .and_then(JsonValue::as_array)
        .expect("missing agents.mcp_tools");
    let site_tool_names: Vec<String> = site_tools
        .iter()
        .map(|t| {
            t.get("name")
                .and_then(JsonValue::as_str)
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(
        site_tool_names, live_tool_names,
        "site MCP tools must exactly match live noesis::mcp::tool_definitions()"
    );

    // Verify all 5 coding agent ecosystems
    let ecosystems = site_json
        .get("agents")
        .and_then(|a| a.get("ecosystems"))
        .and_then(JsonValue::as_array)
        .expect("missing agents.ecosystems");
    let ids: Vec<&str> = ecosystems
        .iter()
        .map(|e| e.get("id").and_then(JsonValue::as_str).unwrap())
        .collect();
    assert_eq!(
        ids,
        vec!["claude", "cursor", "codex", "antigravity", "generic"]
    );
}

#[test]
fn test_10_installer_strict_posix_syntax_and_shebang() {
    let script_path = repo_root().join("scripts/install.sh");
    let content = read_repo_file("scripts/install.sh");

    assert!(
        content.starts_with("#!/bin/sh\n"),
        "scripts/install.sh must begin with #!/bin/sh"
    );
    assert!(
        content.contains("set -eu"),
        "scripts/install.sh must enable `set -eu`"
    );

    // Reject common non-POSIX bashisms in shell statements (ignoring comments and prose strings)
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            continue;
        }
        assert!(
            !trimmed.contains("[[ ") && !trimmed.contains("set -o pipefail"),
            "scripts/install.sh line {} contains non-POSIX bashism: {trimmed}",
            idx + 1
        );
        assert!(
            !trimmed.starts_with("function ") && !trimmed.starts_with("source "),
            "scripts/install.sh line {} uses non-POSIX keyword: {trimmed}",
            idx + 1
        );
    }

    // Syntax check via system POSIX `sh -n`
    let out = Command::new("sh")
        .arg("-n")
        .arg(&script_path)
        .output()
        .expect("failed to invoke `sh -n`");
    assert!(
        out.status.success(),
        "`sh -n scripts/install.sh` failed:\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn test_11_installer_live_dry_run_execution() {
    let script_path = repo_root().join("scripts/install.sh");
    let dry_prefix = Path::new("/tmp/noesis_test_install");
    if dry_prefix.exists() {
        let _ = fs::remove_dir_all(dry_prefix);
    }

    let out = Command::new("sh")
        .arg(&script_path)
        .args([
            "--dry-run",
            "--version",
            "v1.0.0",
            "--prefix",
            "/tmp/noesis_test_install",
        ])
        .output()
        .expect("failed to execute scripts/install.sh --dry-run");

    assert!(
        out.status.success(),
        "dry-run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    for expected in [
        "DRY-RUN MODE",
        "Release Version  : v1.0.0",
        "https://github.com/nightwhite/noesis/releases/download/v1.0.0/noesis-v1.0.0-",
        "https://github.com/nightwhite/noesis/releases/download/v1.0.0/SHA256SUMS.txt",
        "Verify SHA-256   : 1",
        "Install Prefix   : /tmp/noesis_test_install",
        "Install Binary   : /tmp/noesis_test_install/bin/noesis",
        "noesis skills",
        "noesis mcp",
    ] {
        assert!(
            stdout.contains(expected),
            "dry-run output missing `{expected}`:\n{stdout}"
        );
    }

    assert!(
        !dry_prefix.exists(),
        "--dry-run must NOT create or modify the target prefix directory"
    );
}

#[test]
fn test_12_installer_help_and_invalid_flag_handling() {
    let script_path = repo_root().join("scripts/install.sh");

    let help_out = Command::new("sh")
        .arg(&script_path)
        .arg("--help")
        .output()
        .expect("failed to run --help");
    assert!(help_out.status.success(), "--help should exit 0");
    let help_txt = String::from_utf8_lossy(&help_out.stdout);
    for flag in [
        "--version",
        "--prefix",
        "--dry-run",
        "--verify-checksum",
        "--no-verify-checksum",
    ] {
        assert!(
            help_txt.contains(flag),
            "--help output missing documented flag `{flag}`"
        );
    }

    let bad_out = Command::new("sh")
        .arg(&script_path)
        .arg("--definitely-unknown-flag")
        .output()
        .expect("failed to run invalid flag test");
    assert!(
        !bad_out.status.success(),
        "unknown flag must fail with non-zero exit code"
    );
}

#[test]
fn test_13_installer_offline_file_mirror_and_sha256_tamper_rejection() {
    let script_path = repo_root().join("scripts/install.sh");
    let work = unique_tmp_dir("installer_e2e");
    let mirror = work.join("mirror");
    let stage = work.join("stage/noesis-v1.0.0-host");
    let prefix = work.join("prefix");
    fs::create_dir_all(&mirror).unwrap();
    fs::create_dir_all(&stage).unwrap();

    // Determine host triple matching scripts/install.sh on Linux/macOS
    let triple = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        other => panic!("unexpected unix host for test: {other:?}"),
    };
    let archive_name = format!("noesis-v1.0.0-{triple}.tar.gz");
    let archive_path = mirror.join(&archive_name);

    // Create a minimal executable stub `noesis` inside the tarball
    let fake_bin = stage.join("noesis");
    fs::write(&fake_bin, "#!/bin/sh\necho 'noesis v1.0.0 stub'\n").unwrap();
    let tar_status = Command::new("tar")
        .args(["-C", stage.to_str().unwrap(), "-czf"])
        .arg(&archive_path)
        .arg("noesis")
        .status()
        .expect("failed to run tar");
    assert!(tar_status.success(), "tar packaging failed");

    let archive_bytes = fs::read(&archive_path).unwrap();
    let digest = hex32(&sha256(&archive_bytes));
    let sums_path = mirror.join("SHA256SUMS.txt");
    fs::write(&sums_path, format!("{digest}  {archive_name}\n")).unwrap();

    let base_url = format!("file://{}", mirror.display());

    // 1. Valid SHA-256 install must succeed
    let ok_out = Command::new("sh")
        .arg(&script_path)
        .env("NOESIS_BASE_URL", &base_url)
        .args([
            "--version",
            "v1.0.0",
            "--prefix",
            prefix.to_str().unwrap(),
            "--verify-checksum",
        ])
        .output()
        .expect("failed to run offline installer");
    assert!(
        ok_out.status.success(),
        "valid SHA-256 install failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let installed_bin = prefix.join("bin/noesis");
    assert!(installed_bin.exists(), "installed binary missing");
    let stub_out = Command::new(&installed_bin).output().unwrap();
    assert!(stub_out.status.success());
    assert!(String::from_utf8_lossy(&stub_out.stdout).contains("noesis v1.0.0 stub"));

    // 2. Tampered SHA256SUMS.txt must fail closed
    let bad_digest = format!("0000{}", &digest[4..]);
    fs::write(&sums_path, format!("{bad_digest}  {archive_name}\n")).unwrap();
    let prefix_tamper = work.join("prefix_tamper");
    let bad_out = Command::new("sh")
        .arg(&script_path)
        .env("NOESIS_BASE_URL", &base_url)
        .args([
            "--version",
            "v1.0.0",
            "--prefix",
            prefix_tamper.to_str().unwrap(),
            "--verify-checksum",
        ])
        .output()
        .expect("failed to run tamper check");
    assert!(
        !bad_out.status.success(),
        "tampered SHA-256 checksum MUST be rejected"
    );
    assert!(
        String::from_utf8_lossy(&bad_out.stderr).contains("checksum mismatch"),
        "expected checksum mismatch diagnostic, got: {}",
        String::from_utf8_lossy(&bad_out.stderr)
    );
    assert!(
        !prefix_tamper.join("bin/noesis").exists(),
        "tampered archive must never install a binary"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn test_14_installer_supports_all_five_targets_and_wsl_gitbash() {
    let content = read_repo_file("scripts/install.sh");
    for required in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "/proc/version",
        "MINGW*|MSYS*|CYGWIN*",
        "sha256sum",
        "shasum -a 256",
        "noesis skills",
        "noesis mcp",
    ] {
        assert!(
            content.contains(required),
            "scripts/install.sh missing required support for `{required}`"
        );
    }
}

#[test]
fn test_15_release_workflow_structure_targets_checksums_and_pages() {
    let yml = read_repo_file(".github/workflows/release.yml");
    for required in [
        "tags:",
        "\"v*\"",
        "workflow_dispatch:",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "skills/noesis/SKILL.md",
        "SHA256SUMS.txt",
        "sha256sum",
        "sigstore/cosign-installer",
        "actions/attest-build-provenance",
        "gh release create",
        "deploy-pages:",
        "actions/upload-pages-artifact",
        "actions/deploy-pages",
        "path: site",
    ] {
        assert!(
            yml.contains(required),
            ".github/workflows/release.yml missing required entry `{required}`"
        );
    }
}

#[test]
fn test_16_launch_paper_completeness_and_verified_numbers() {
    let paper = read_repo_file("docs/LAUNCH_PAPER.md");
    for required in [
        "# Noesis (`Νόησις`): A Post-Human General Systems Programming Language for AI Coding Agents",
        "## Abstract",
        "## 1. Introduction: The Post-Human Systems Thesis",
        "## 2. Language Design & Formal Verification",
        "## 4. Empirical Evaluation",
        "## 5. Ablations, Honest Limitations & Threats to Validity",
        "## 6. Reproducibility Guide",
        "## 7. Community Launch Summary Kit",
        "Show HN",
        "X / Twitter",
        "Reddit",
        // Verified figures from repo artifacts
        "1.87x",
        "310",
        "107,162",
        "7.41x",
        "126.2",
        "935.4",
        "+0 KiB",
        "8.21x",
        "282.9x",
        "99.59%",
        "selfhost/noesisc/",
        "5,555",
        "551",
        "2.80 ms",
        "2bec98163d3b4e43de88f45ee8ede6e272866fcbb08b92d083c46d782fa29c4b",
        "836e7005e1b20ccf76ec9286b3beee921b4764934b60db781a0e59c686b9e5c8",
        "offline-deterministic-simulation",
    ] {
        assert!(
            paper.contains(required),
            "docs/LAUNCH_PAPER.md missing required section or verified figure `{required}`"
        );
    }
}

#[test]
fn test_17_rfc_process_governance_edition_security_and_template() {
    let rfc = read_repo_file("docs/RFC_PROCESS.md");
    for required in [
        "Constitutional Design Principles",
        "Governance & Team Structure",
        "RFC Lifecycle & Review Stages",
        "Final Comment Period (FCP)",
        "10 calendar days",
        "Edition Stability & Backwards-Compatibility Commitment",
        "Edition `2026`",
        "`.noeb` v2",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "Security Disclosure Policy",
        "48 hours",
        "7 days",
        "90 days",
        "RFC-0000",
        "Constitutional Premises Impact",
        "Reference-Level Explanation",
    ] {
        assert!(
            rfc.contains(required),
            "docs/RFC_PROCESS.md missing required governance item `{required}`"
        );
    }
}

#[test]
fn test_18_zero_external_cargo_dependencies_maintained() {
    let cargo_toml = read_repo_file("Cargo.toml");
    assert!(
        !cargo_toml.contains("[dependencies]") && !cargo_toml.contains("[dev-dependencies]"),
        "Noesis must maintain ZERO external Cargo dependencies in Cargo.toml"
    );
}
