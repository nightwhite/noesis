use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use noesis::core_lib::core_modules;
use noesis::lockpkg::{
    content_symbol_prefix, is_valid_blake3_hex, normalize_blake3_hex, parse_manifest,
    semantic_hash_n2_source, semantic_hash_noeb_v2, ArtifactKey, BuildProfile, CacheError,
    ContentCache, DependencySpec, HttpRemoteCacheClient, InMemoryRemoteCache, LockError, Lockfile,
    MemoryPackageRegistry, NoesisManifest, PackageResolver, PackageUnit, RemoteCacheClient,
    RemoteCacheEnvelope, SemanticIndex, SignatureQuery, LOCKFILE_VERSION, REMOTE_ENVELOPE_MAGIC,
};
use noesis::mcp::json::parse_json;
use noesis::nir::{decode_noeb_v2, encode_noeb_v2, lower_n2_module};
use noesis::sys::frontend::{
    compute_source_blake3_hex, verify_trusted_module, AbiTarget, TrustedCapability,
    TrustedErrorKind, TrustedPolicy,
};
use noesis::sys::{parse_sys_noe, verify_sys_module};
use noesis::{CrateType, LlvmBuildOptions, TargetSpec, TargetTriple};

static TEST_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(format!(
        "/tmp/noesis_lockpkg_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        Self(fresh_temp_dir(tag))
    }

    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const HASH_UTIL_V1_SRC: &str = r#"!N2
// FNV-like mixing hash v1
fn mix_hash %0:ro<u8> %1:u64 -> u64
  %2:usize = len %0
  var %3:u64 = %1
  for_range %4 0 %2
    %5:u8 = ld %0 %4
    %6:u64 = cast u64 %5
    %7:u64 = xor %3 %6
    %8:u64 = mul %7 1099511628211
    set %3 = %8
  end
  ret %3
end
"#;

const HASH_UTIL_V1_REFORMATTED_SRC: &str = r#"!N2
// Completely rewritten documentation comments!
// Extra blank lines, tabs/spaces, and formatting changes should NOT
// alter the canonical BLAKE3-256 semantic NIR structural hash!


fn   mix_hash   %0:ro<u8>   %1:u64   ->   u64

    // body comment
    %2:usize = len %0
    var %3:u64 = %1

    for_range %4 0 %2
        // loop comment
        %5:u8 = ld %0 %4
        %6:u64 = cast u64 %5
        %7:u64 = xor %3 %6
        %8:u64 = mul %7 1099511628211
        set %3 = %8
    end

    ret %3
end
"#;

const HASH_UTIL_V2_SRC: &str = r#"!N2
// Different hash_util implementation v2 (distinct constant & rotation -> distinct BLAKE3 hash!)
fn mix_hash %0:ro<u8> %1:u64 -> u64
  %2:usize = len %0
  var %3:u64 = %1
  for_range %4 0 %2
    %5:u8 = ld %0 %4
    %6:u64 = cast u64 %5
    %7:u64 = add %3 %6
    %8:u64 = rotl %7 13
    %9:u64 = mul %8 6364136223846793005
    set %3 = %9
  end
  ret %3
end
"#;

const PKG_ALPHA_SRC: &str = r#"!N2
fn alpha_sum %0:ro<u64> -> u64
  %1:usize = len %0
  var %2:u64 = 0
  for_range %3 0 %1
    %4:u64 = ld %0 %3
    %5:u64 = add %2 %4
    set %2 = %5
  end
  ret %2
end
"#;

const PKG_BETA_SRC: &str = r#"!N2
fn beta_xor %0:ro<u64> -> u64
  %1:usize = len %0
  var %2:u64 = 0
  for_range %3 0 %1
    %4:u64 = ld %0 %3
    %5:u64 = xor %2 %4
    set %2 = %5
  end
  ret %2
end
"#;

const APP_ROOT_SRC: &str = r#"!N2
fn app_checksum %0:ro<u8> -> u64
  %1:usize = len %0
  var %2:u64 = 14695981039346656037
  for_range %3 0 %1
    %4:u8 = ld %0 %3
    %5:u64 = cast u64 %4
    %6:u64 = add %2 %5
    set %2 = %6
  end
  ret %2
end
"#;

const CONTRACT_CAPSULE_SRC: &str = r#"!N2
fn pow2_mask_read %0:ro<u64> %1:usize -> u64
  requires pow2 len(%0)
  %2:usize = len %0
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end

fn bounded_first_index %0:ro<u64> -> usize
  requires <= 1 len(%0)
  ensures < ret len(%0)
  %1:usize = const 0
  ret %1
end

fn alloc_zeroed_u64 %0:usize -> own<u64>
  ensures == len(ret) %0
  own_alloc %1:own<u64> %0
  ret %1
end
"#;

// ============================================================================
// 1. noesis.toml Parsing, Validation & Serialization Tests
// ============================================================================

#[test]
fn manifest_full_parse_validate_and_roundtrip_toml() {
    let h1 = semantic_hash_n2_source(HASH_UTIL_V1_SRC).expect("hash v1");
    let h2 = semantic_hash_n2_source(HASH_UTIL_V2_SRC).expect("hash v2");
    let trusted_hash = "a".repeat(64);

    let toml = format!(
        r#"# Full Noesis package manifest
[package]
name = "edge_router"
version = "0.9.0"
edition = "N2"
entry = "src/router.noe"
description = "Content-addressed zero-unsafe packet router"
authors = ["Noesis Team", "AI Agent #1"]
license = "MIT OR Apache-2.0"

[dependencies]
# Shorthand pinned BLAKE3-256 hash
hash_v1 = "blake3:{h1}"
# Inline table aliasing a second version of the same package name
hash_v2 = {{ package = "hash_util", blake3 = "{h2}", exports = ["mix_hash"] }}
# Local path + registry core stdlib
local_codec = {{ path = "libs/codec.noe" }}

[dependencies.blake3_core]
package = "blake3"
registry = "core"
exports = ["blake3_hash_short"]

[trusted]
allow_trusted = true
uart_pal = {{ blake3 = "{trusted_hash}", capabilities = ["ffi", "mmio"], auditor = "sec-team" }}

[build]
target = "x86_64-pc-linux-gnu"
crate_type = "obj"
profile = "release"
opt_level = 3
run_nir_opt = true
fast_math = true
freestanding = false
march_native = false
symbol_prefix = "edge"
"#
    );

    let parsed = parse_manifest(&toml).expect("valid noesis.toml must parse");
    assert_eq!(parsed.package.name, "edge_router");
    assert_eq!(parsed.package.version, "0.9.0");
    assert_eq!(parsed.package.entry, "src/router.noe");
    assert_eq!(parsed.package.authors.len(), 2);
    assert_eq!(parsed.dependencies.len(), 4);
    assert_eq!(
        parsed.dependencies["hash_v1"].blake3.as_deref(),
        Some(h1.as_str())
    );
    assert_eq!(
        parsed.dependencies["hash_v2"].effective_package_name("hash_v2"),
        "hash_util"
    );
    assert_eq!(
        parsed.dependencies["blake3_core"].registry.as_deref(),
        Some("core")
    );
    assert_eq!(parsed.trusted.grants.len(), 1);
    assert!(parsed.trusted.grants["uart_pal"]
        .capabilities
        .contains(&TrustedCapability::Ffi));
    assert!(parsed.trusted.grants["uart_pal"]
        .capabilities
        .contains(&TrustedCapability::Mmio));
    assert_eq!(parsed.build.target, TargetTriple::X86_64Linux);
    assert_eq!(parsed.build.crate_type, CrateType::Obj);
    assert_eq!(parsed.build.profile, BuildProfile::Release);
    assert_eq!(parsed.build.opt_level, 3);
    assert!(parsed.build.fast_math);

    let llvm_opts = parsed.build.to_llvm_build_options();
    assert_eq!(llvm_opts.crate_type, CrateType::Obj);
    assert_eq!(llvm_opts.target.opt_level, 3);
    assert!(llvm_opts.opt_config.fast_math);
    assert_eq!(llvm_opts.symbol_prefix, "edge");

    // Deterministic roundtrip: serialize -> re-parse -> exact equality + byte-exact re-serialize
    let serialized = parsed.to_toml_string();
    let reparsed = NoesisManifest::parse(&serialized).expect("re-parse serialized noesis.toml");
    assert_eq!(parsed, reparsed);
    assert_eq!(serialized, reparsed.to_toml_string());
}

#[test]
fn manifest_rejects_invalid_hashes_unknown_keys_duplicates_and_contradictions() {
    // 1. Missing [package]
    let e1 = parse_manifest("[build]\nopt_level = 2\n").expect_err("missing [package]");
    assert!(e1.message.contains("[package]"));

    // 2. Invalid BLAKE3 hex (too short / non-hex)
    let bad_hash = "[package]\nname = \"a\"\n[dependencies]\nfoo = \"blake3:deadbeef\"\n";
    let e2 = parse_manifest(bad_hash).expect_err("short hash must fail");
    assert!(e2.line.is_some());

    // 3. Dependency missing blake3/path/registry
    let empty_dep = "[package]\nname = \"a\"\n[dependencies]\nfoo = { exports = [\"f\"] }\n";
    assert!(parse_manifest(empty_dep).is_err());

    // 4. Duplicate key in section
    let dup_key = "[package]\nname = \"a\"\nname = \"b\"\n";
    let e4 = parse_manifest(dup_key).expect_err("duplicate key must fail");
    assert!(e4.message.contains("duplicate key"));

    // 5. Unknown key in [build]
    let unknown_key = "[package]\nname = \"a\"\n[build]\nmagic_turbo = true\n";
    let e5 = parse_manifest(unknown_key).expect_err("unknown key must fail");
    assert!(e5.message.contains("unknown key"));

    // 6. Contradictory [trusted] policy (allow_trusted = false with grant)
    let h = "0".repeat(64);
    let bad_trusted = format!(
        "[package]\nname = \"a\"\n[trusted]\nallow_trusted = false\npal = {{ blake3 = \"{h}\", capabilities = [\"ffi\"] }}\n"
    );
    assert!(parse_manifest(&bad_trusted).is_err());

    // 7. Invalid opt_level > 3
    let bad_opt = "[package]\nname = \"a\"\n[build]\nopt_level = 9\n";
    assert!(parse_manifest(bad_opt).is_err());

    // 8. Unknown trusted capability
    let bad_cap = format!(
        "[package]\nname = \"a\"\n[trusted]\npal = {{ blake3 = \"{h}\", capabilities = [\"rootkit\"] }}\n"
    );
    assert!(parse_manifest(&bad_cap).is_err());

    // 9. Hash normalization helper edge cases
    assert!(is_valid_blake3_hex(&format!("blake3:{}", "AB".repeat(32))));
    assert_eq!(
        normalize_blake3_hex(&format!("blake3:{}", "AB".repeat(32))),
        Some("ab".repeat(32))
    );
    assert!(!is_valid_blake3_hex("not-hex"));
}

#[test]
fn manifest_trusted_allowlist_integrates_with_trusted_boundary_verifier() {
    let trusted_src = r#"!N2 trusted [ffi] "minimal libc abs wrapper"
extern "C" fn abs %x:i32 -> i32
fn safe_abs %x:i32 -> i32
  %r:i32 = extern_call abs %x
  ret %r
end
"#;
    let src_digest = compute_source_blake3_hex(trusted_src);

    // Without [trusted], iron law forbids everything
    let default_manifest = parse_manifest("[package]\nname = \"app\"\n").unwrap();
    assert_eq!(
        default_manifest.to_trusted_policy(),
        TrustedPolicy::ForbidAll
    );
    let err = verify_trusted_module(
        "libc_abs_pal",
        trusted_src,
        &default_manifest.to_trusted_policy(),
        AbiTarget::host(),
    )
    .expect_err("ForbidAll must reject !N2 trusted");
    assert_eq!(err.kind, TrustedErrorKind::BoundaryViolation);

    // With explicit [trusted.<mod>] BLAKE3 pin + [ffi] grant in noesis.toml, verification succeeds!
    let allow_toml = format!(
        r#"[package]
name = "app"

[trusted]
allow_trusted = true

[trusted.libc_abs_pal]
blake3 = "{src_digest}"
capabilities = ["ffi"]
auditor = "security-audit-2026"
"#
    );
    let allow_manifest = parse_manifest(&allow_toml).expect("parse trusted manifest");
    let policy = allow_manifest.to_trusted_policy();
    let verified = verify_trusted_module("libc_abs_pal", trusted_src, &policy, AbiTarget::host())
        .expect("manifest-pinned trusted module must pass verification");
    assert_eq!(verified.certificate.policy_mode, "manifest_verified");
    assert_eq!(verified.certificate.blake3_hex, src_digest);
}

// ============================================================================
// 2. Semantic BLAKE3-256 Content Addressing Invariance & Sensitivity
// ============================================================================

#[test]
fn semantic_blake3_hash_invariant_to_comments_whitespace_sensitive_to_semantics() {
    let h_orig = semantic_hash_n2_source(HASH_UTIL_V1_SRC).expect("hash original");
    let h_reformatted =
        semantic_hash_n2_source(HASH_UTIL_V1_REFORMATTED_SRC).expect("hash reformatted");
    let h_v2 = semantic_hash_n2_source(HASH_UTIL_V2_SRC).expect("hash v2");

    assert_eq!(h_orig.len(), 64);
    assert!(is_valid_blake3_hex(&h_orig));
    // Formatting & comment changes MUST produce bit-for-bit identical canonical semantic hash!
    assert_eq!(
        h_orig, h_reformatted,
        "comments and whitespace must NOT invalidate semantic BLAKE3 hash"
    );
    // Semantic algorithm/constant change MUST change canonical hash!
    assert_ne!(h_orig, h_v2);

    // Also verify exact parity with `.noeb` v2 binary capsule hash!
    let sys_mod = parse_sys_noe(HASH_UTIL_V1_SRC).unwrap();
    let nir = lower_n2_module(&sys_mod).unwrap();
    let noeb = encode_noeb_v2(&nir);
    assert_eq!(semantic_hash_noeb_v2(&noeb).unwrap(), h_orig);
}

// ============================================================================
// 3. Content-Addressed DAG Resolution, Diamond Dedup & Zero Semver Collision
// ============================================================================

#[test]
fn diamond_dependency_deduplicates_semantically_identical_modules_despite_formatting() {
    let mut reg = MemoryPackageRegistry::new();

    // Two different virtual paths holding the SAME semantic module with DIFFERENT comments/whitespace!
    let h_shared_a = reg
        .register_path(
            "vendor/a/hash_util.noe",
            PackageUnit::standalone("hash_util", HASH_UTIL_V1_SRC, "path:vendor/a/hash_util.noe"),
        )
        .unwrap();
    let h_shared_b = reg
        .register_path(
            "vendor/b/hash_util_fmt.noe",
            PackageUnit::standalone(
                "hash_util",
                HASH_UTIL_V1_REFORMATTED_SRC,
                "path:vendor/b/hash_util_fmt.noe",
            ),
        )
        .unwrap();
    assert_eq!(h_shared_a, h_shared_b);

    let mut m_alpha = NoesisManifest::new("pkg_alpha");
    m_alpha.dependencies.insert(
        "hash_util".into(),
        DependencySpec::by_path("vendor/a/hash_util.noe"),
    );
    let h_alpha = reg
        .register_unit(PackageUnit::from_source(
            m_alpha,
            PKG_ALPHA_SRC,
            "registry:alpha",
        ))
        .unwrap();

    let mut m_beta = NoesisManifest::new("pkg_beta");
    m_beta.dependencies.insert(
        "hash_util".into(),
        DependencySpec::by_path("vendor/b/hash_util_fmt.noe"),
    );
    let h_beta = reg
        .register_unit(PackageUnit::from_source(
            m_beta,
            PKG_BETA_SRC,
            "registry:beta",
        ))
        .unwrap();

    let mut m_root = NoesisManifest::new("app_root");
    m_root
        .dependencies
        .insert("pkg_alpha".into(), DependencySpec::by_hash(&h_alpha));
    m_root
        .dependencies
        .insert("pkg_beta".into(), DependencySpec::by_hash(&h_beta));
    let root = PackageUnit::from_source(m_root, APP_ROOT_SRC, "path:src/main.noe");

    let lock = PackageResolver::resolve(&root, &reg).expect("diamond resolution must succeed");
    // Exact diamond deduplication: 4 unique nodes (app_root, pkg_alpha, pkg_beta, hash_util), NOT 5!
    assert_eq!(lock.packages.len(), 4);
    assert_eq!(lock.packages_by_name("hash_util").len(), 1);
    assert_eq!(
        lock.packages[&h_alpha].dependencies["hash_util"],
        lock.packages[&h_beta].dependencies["hash_util"]
    );
    assert_eq!(
        lock.packages[&h_alpha].dependencies["hash_util"],
        h_shared_a
    );
    // Topological order: hash_util first, app_root last!
    assert_eq!(lock.build_order.first().unwrap(), &h_shared_a);
    assert_eq!(lock.build_order.last().unwrap(), &lock.root_hash);
}

#[test]
fn multi_version_diamond_resolves_without_semver_or_symbol_collision() {
    let mut reg = MemoryPackageRegistry::new();

    // Two DIFFERENT versions of `hash_util` with the EXACT SAME package name & function name `mix_hash`!
    let mut m_h1 = NoesisManifest::new("hash_util");
    m_h1.package.version = "1.0.0".to_string();
    let h_v1 = reg
        .register_unit(PackageUnit::from_source(
            m_h1,
            HASH_UTIL_V1_SRC,
            "registry:hash_util@1.0.0",
        ))
        .unwrap();

    let mut m_h2 = NoesisManifest::new("hash_util");
    m_h2.package.version = "2.0.0".to_string();
    let h_v2 = reg
        .register_unit(PackageUnit::from_source(
            m_h2,
            HASH_UTIL_V2_SRC,
            "registry:hash_util@2.0.0",
        ))
        .unwrap();
    assert_ne!(h_v1, h_v2);

    // pkg_alpha depends on hash_util v1; pkg_beta depends on hash_util v2
    let mut m_alpha = NoesisManifest::new("pkg_alpha");
    m_alpha
        .dependencies
        .insert("hash_util".into(), DependencySpec::by_hash(&h_v1));
    let h_alpha = reg
        .register_unit(PackageUnit::from_source(
            m_alpha,
            PKG_ALPHA_SRC,
            "registry:alpha",
        ))
        .unwrap();

    let mut m_beta = NoesisManifest::new("pkg_beta");
    m_beta
        .dependencies
        .insert("hash_util".into(), DependencySpec::by_hash(&h_v2));
    let h_beta = reg
        .register_unit(PackageUnit::from_source(
            m_beta,
            PKG_BETA_SRC,
            "registry:beta",
        ))
        .unwrap();

    let mut m_root = NoesisManifest::new("app_root");
    m_root
        .dependencies
        .insert("pkg_alpha".into(), DependencySpec::by_hash(&h_alpha));
    m_root
        .dependencies
        .insert("pkg_beta".into(), DependencySpec::by_hash(&h_beta));
    let root = PackageUnit::from_source(m_root, APP_ROOT_SRC, "path:src/app.noe");

    let lock = PackageResolver::resolve(&root, &reg)
        .expect("two versions of hash_util must coexist cleanly with zero semver conflict");

    // 5 nodes: app_root, pkg_alpha, pkg_beta, hash_util(v1), hash_util(v2)
    assert_eq!(lock.packages.len(), 5);
    let multi = lock.multi_version_packages();
    assert_eq!(multi.len(), 1);
    assert_eq!(multi["hash_util"].len(), 2);

    let p_v1 = &lock.packages[&h_v1];
    let p_v2 = &lock.packages[&h_v2];
    assert_eq!(p_v1.name, "hash_util");
    assert_eq!(p_v2.name, "hash_util");
    assert_ne!(p_v1.blake3_hash, p_v2.blake3_hash);
    assert_ne!(
        p_v1.symbol_prefix, p_v2.symbol_prefix,
        "content-addressed symbol prefixes MUST prevent global C-ABI/LLVM symbol collision"
    );
    assert_eq!(
        p_v1.symbol_prefix,
        content_symbol_prefix("hash_util", &h_v1)
    );
    assert_eq!(
        p_v2.symbol_prefix,
        content_symbol_prefix("hash_util", &h_v2)
    );
    assert_eq!(lock.packages[&h_alpha].dependencies["hash_util"], h_v1);
    assert_eq!(lock.packages[&h_beta].dependencies["hash_util"], h_v2);
}

#[test]
fn resolver_produces_bit_deterministic_lockfile_regardless_of_insertion_order() {
    let build_lock = |reverse_order: bool| {
        let mut reg = MemoryPackageRegistry::new();
        let h1 = reg.register_source("hash_util", HASH_UTIL_V1_SRC).unwrap();
        let h2 = reg.register_source("hash_util", HASH_UTIL_V2_SRC).unwrap();

        let mut m_alpha = NoesisManifest::new("pkg_alpha");
        m_alpha
            .dependencies
            .insert("hash_util".into(), DependencySpec::by_hash(&h1));
        let h_alpha = reg
            .register_unit(PackageUnit::from_source(
                m_alpha,
                PKG_ALPHA_SRC,
                "reg:alpha",
            ))
            .unwrap();

        let mut m_beta = NoesisManifest::new("pkg_beta");
        m_beta
            .dependencies
            .insert("hash_util".into(), DependencySpec::by_hash(&h2));
        let h_beta = reg
            .register_unit(PackageUnit::from_source(m_beta, PKG_BETA_SRC, "reg:beta"))
            .unwrap();

        let mut m_root = NoesisManifest::new("app_root");
        if reverse_order {
            m_root
                .dependencies
                .insert("pkg_beta".into(), DependencySpec::by_hash(&h_beta));
            m_root
                .dependencies
                .insert("pkg_alpha".into(), DependencySpec::by_hash(&h_alpha));
        } else {
            m_root
                .dependencies
                .insert("pkg_alpha".into(), DependencySpec::by_hash(&h_alpha));
            m_root
                .dependencies
                .insert("pkg_beta".into(), DependencySpec::by_hash(&h_beta));
        }
        let root = PackageUnit::from_source(m_root, APP_ROOT_SRC, "path:root.noe");
        PackageResolver::resolve(&root, &reg).unwrap()
    };

    let lock_a = build_lock(false);
    let lock_b = build_lock(true);
    assert_eq!(lock_a, lock_b);
    assert_eq!(lock_a.to_lock_string(), lock_b.to_lock_string());
    assert_eq!(lock_a.build_order, lock_b.build_order);

    // Every dependency appears strictly before every dependent in build_order
    let pos: BTreeMap<&str, usize> = lock_a
        .build_order
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_str(), i))
        .collect();
    for pkg in lock_a.packages.values() {
        let p_idx = pos[pkg.blake3_hash.as_str()];
        for dep_hash in pkg.dependencies.values() {
            let d_idx = pos[dep_hash.as_str()];
            assert!(
                d_idx < p_idx,
                "dependency must precede dependent in build_order"
            );
        }
    }
}

#[test]
fn resolver_detects_direct_transitive_and_self_dependency_cycles() {
    // 1. 3-node transitive cycle: A -> B -> C -> A
    let mut reg = MemoryPackageRegistry::new();

    let mut m_a = NoesisManifest::new("mod_a");
    m_a.dependencies
        .insert("mod_b".into(), DependencySpec::by_path("p/b"));
    let mut m_b = NoesisManifest::new("mod_b");
    m_b.dependencies
        .insert("mod_c".into(), DependencySpec::by_path("p/c"));
    let mut m_c = NoesisManifest::new("mod_c");
    m_c.dependencies
        .insert("mod_a".into(), DependencySpec::by_path("p/a"));

    let unit_a = PackageUnit::from_source(m_a, APP_ROOT_SRC, "path:p/a");
    let unit_b = PackageUnit::from_source(m_b, PKG_ALPHA_SRC, "path:p/b");
    let unit_c = PackageUnit::from_source(m_c, PKG_BETA_SRC, "path:p/c");

    reg.register_path("p/a", unit_a.clone()).unwrap();
    reg.register_path("p/b", unit_b).unwrap();
    reg.register_path("p/c", unit_c).unwrap();

    let err = PackageResolver::resolve(&unit_a, &reg).expect_err("3-cycle must be rejected");
    match err {
        LockError::CycleDetected { cycle } => {
            assert_eq!(cycle, vec!["mod_a", "mod_b", "mod_c", "mod_a"]);
        }
        other => panic!("expected CycleDetected, got {other:?}"),
    }

    // 2. Self-cycle: S -> S
    let mut reg_self = MemoryPackageRegistry::new();
    let mut m_self = NoesisManifest::new("self_mod");
    m_self
        .dependencies
        .insert("self_mod".into(), DependencySpec::by_path("p/self"));
    let unit_self = PackageUnit::from_source(m_self, HASH_UTIL_V1_SRC, "path:p/self");
    reg_self.register_path("p/self", unit_self.clone()).unwrap();
    let err_self =
        PackageResolver::resolve(&unit_self, &reg_self).expect_err("self-cycle must fail");
    assert!(matches!(err_self, LockError::CycleDetected { .. }));
}

#[test]
fn resolver_detects_pinned_hash_mismatch_and_missing_dependencies() {
    let mut reg = MemoryPackageRegistry::new();
    let actual_hash = reg
        .register_path(
            "libs/hash.noe",
            PackageUnit::standalone("hash_util", HASH_UTIL_V1_SRC, "path:libs/hash.noe"),
        )
        .unwrap();
    let wrong_hash = semantic_hash_n2_source(HASH_UTIL_V2_SRC).unwrap();
    assert_ne!(actual_hash, wrong_hash);

    // 1. Pinned BLAKE3 hash mismatch -> LockError::IntegrityMismatch
    let mut m_bad_pin = NoesisManifest::new("app");
    m_bad_pin.dependencies.insert(
        "hash_util".into(),
        DependencySpec::by_path("libs/hash.noe").with_blake3(&wrong_hash),
    );
    let root = PackageUnit::from_source(m_bad_pin, APP_ROOT_SRC, "path:app.noe");
    let err = PackageResolver::resolve(&root, &reg)
        .expect_err("wrong pinned BLAKE3 hash must trigger IntegrityMismatch");
    match err {
        LockError::IntegrityMismatch {
            expected_hash,
            actual_hash: got,
            ..
        } => {
            assert_eq!(expected_hash, wrong_hash);
            assert_eq!(got, actual_hash);
        }
        other => panic!("expected IntegrityMismatch, got {other:?}"),
    }

    // 2. Missing dependency -> LockError::MissingPackage
    let mut m_missing = NoesisManifest::new("app");
    m_missing
        .dependencies
        .insert("ghost".into(), DependencySpec::by_hash("f".repeat(64)));
    let root_missing = PackageUnit::from_source(m_missing, APP_ROOT_SRC, "path:app.noe");
    let err_missing = PackageResolver::resolve(&root_missing, &reg)
        .expect_err("unknown hash must fail with MissingPackage");
    assert!(matches!(err_missing, LockError::MissingPackage { .. }));
}

// ============================================================================
// 4. noesis.lock Roundtrip, Tamper Detection & Source Verification
// ============================================================================

#[test]
fn lockfile_roundtrip_and_one_byte_tamper_detection() {
    let tmp = TempDirGuard::new("lock_tamper");
    let mut reg = MemoryPackageRegistry::new();
    let h_util = reg.register_source("hash_util", HASH_UTIL_V1_SRC).unwrap();

    let mut m_root = NoesisManifest::new("app_root");
    m_root
        .dependencies
        .insert("hash_util".into(), DependencySpec::by_hash(&h_util));
    let root = PackageUnit::from_source(m_root, APP_ROOT_SRC, "path:src/app.noe");

    let lock = PackageResolver::resolve(&root, &reg).unwrap();
    assert_eq!(lock.lock_version, LOCKFILE_VERSION);

    let lock_path = tmp.path().join("noesis.lock");
    lock.save_to_file(&lock_path).expect("save noesis.lock");
    let loaded = Lockfile::load_from_file(&lock_path).expect("load & verify noesis.lock");
    assert_eq!(lock, loaded);

    let lock_text = lock.to_lock_string();

    // Tamper #1: alter eliminated_bounds_checks count by 1 digit
    let tampered_bc = lock_text.replacen(
        "eliminated_bounds_checks = 1",
        "eliminated_bounds_checks = 999",
        1,
    );
    assert_ne!(tampered_bc, lock_text);
    let err1 = Lockfile::parse(&tampered_bc).expect_err("tampered bounds count must fail");
    assert!(matches!(err1, LockError::IntegrityMismatch { .. }));

    // Tamper #2: flip 1 hex character in lock_digest
    let mut flipped_digest = lock.lock_digest.clone();
    let replacement = if flipped_digest.starts_with('0') {
        '1'
    } else {
        '0'
    };
    flipped_digest.replace_range(0..1, &replacement.to_string());
    let tampered_digest = lock_text.replace(&lock.lock_digest, &flipped_digest);
    let err2 = Lockfile::parse(&tampered_digest).expect_err("tampered lock_digest must fail");
    assert!(matches!(err2, LockError::IntegrityMismatch { .. }));

    // Tamper #3: missing lock_digest -> LockError::MissingHash
    let without_digest: String = lock_text
        .lines()
        .filter(|l| !l.starts_with("lock_digest"))
        .collect::<Vec<_>>()
        .join("\n");
    let err3 = Lockfile::parse(&without_digest).expect_err("missing lock_digest must fail");
    assert!(matches!(err3, LockError::MissingHash { .. }));
}

#[test]
fn lockfile_verify_against_sources_accepts_reformatted_and_rejects_modified_code() {
    let mut reg = MemoryPackageRegistry::new();
    let h_util = reg.register_source("hash_util", HASH_UTIL_V1_SRC).unwrap();

    let mut m_root = NoesisManifest::new("app_root");
    m_root
        .dependencies
        .insert("hash_util".into(), DependencySpec::by_hash(&h_util));
    let root = PackageUnit::from_source(m_root, APP_ROOT_SRC, "path:src/app.noe");
    let lock = PackageResolver::resolve(&root, &reg).unwrap();

    // Passing reformatted source for hash_util MUST pass verification!
    let mut ok_sources = BTreeMap::new();
    ok_sources.insert(lock.root_hash.clone(), APP_ROOT_SRC.to_string());
    ok_sources.insert(h_util.clone(), HASH_UTIL_V1_REFORMATTED_SRC.to_string());
    lock.verify_against_sources(&ok_sources)
        .expect("whitespace/comment edits must still match locked semantic BLAKE3 hash");

    // Replacing hash_util source with v2 semantics MUST fail with IntegrityMismatch!
    let mut tampered_sources = BTreeMap::new();
    tampered_sources.insert(lock.root_hash.clone(), APP_ROOT_SRC.to_string());
    tampered_sources.insert(h_util.clone(), HASH_UTIL_V2_SRC.to_string());
    let err = lock
        .verify_against_sources(&tampered_sources)
        .expect_err("modified semantics must trigger IntegrityMismatch");
    assert!(matches!(err, LockError::IntegrityMismatch { .. }));
}

#[test]
fn filesystem_workspace_resolution_with_local_path_and_core_stdlib() {
    let tmp = TempDirGuard::new("fs_workspace");
    let ws = tmp.path();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join("libs/hash_pkg/src")).unwrap();

    fs::write(ws.join("src/app.noe"), APP_ROOT_SRC).unwrap();
    fs::write(ws.join("libs/hash_pkg/src/lib.noe"), HASH_UTIL_V1_SRC).unwrap();
    fs::write(
        ws.join("libs/hash_pkg/noesis.toml"),
        "[package]\nname = \"hash_pkg\"\nversion = \"0.2.0\"\nentry = \"src/lib.noe\"\n",
    )
    .unwrap();

    let h_hash_pkg = semantic_hash_n2_source(HASH_UTIL_V1_SRC).unwrap();
    let root_manifest = format!(
        r#"[package]
name = "ws_app"
version = "1.0.0"
entry = "src/app.noe"

[dependencies]
hash_pkg = {{ path = "libs/hash_pkg", blake3 = "{h_hash_pkg}" }}
core_blake3 = {{ package = "blake3", registry = "core" }}
core_utf8 = {{ package = "utf8", registry = "core" }}
"#
    );
    fs::write(ws.join("noesis.toml"), root_manifest).unwrap();

    let lock = PackageResolver::resolve_workspace_dir(ws)
        .expect("workspace with local path + core stdlib must resolve");
    assert_eq!(lock.root_name, "ws_app");
    assert_eq!(lock.packages.len(), 4);
    assert_eq!(lock.packages_by_name("blake3").len(), 1);
    assert_eq!(lock.packages_by_name("utf8").len(), 1);
    assert_eq!(lock.packages_by_name("hash_pkg").len(), 1);
    assert!(lock.packages_by_name("blake3")[0].eliminated_bounds_checks > 0);
    assert!(lock.packages_by_name("utf8")[0].eliminated_bounds_checks > 0);
    assert_eq!(lock.build_order.last().unwrap(), &lock.root_hash);
}

// ============================================================================
// 5. ContentCache: Key Derivation, Real Direct LLVM .o/.so/.ll & Determinism
// ============================================================================

#[test]
fn artifact_key_varies_across_target_crate_type_opt_level_and_flags() {
    let h = semantic_hash_n2_source(HASH_UTIL_V1_SRC).unwrap();
    let base = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Obj);
    let k_base = ArtifactKey::from_build_options(&h, &base).cache_key_hex();

    // Same options -> bit-exact same key
    assert_eq!(
        k_base,
        ArtifactKey::from_build_options(&h, &base).cache_key_hex()
    );

    // Changing crate_type -> different key
    let mut o_so = base.clone();
    o_so.crate_type = CrateType::Cdylib;
    assert_ne!(
        k_base,
        ArtifactKey::from_build_options(&h, &o_so).cache_key_hex()
    );

    // Changing opt_level -> different key
    let mut o_o1 = base.clone();
    o_o1.target.opt_level = 1;
    assert_ne!(
        k_base,
        ArtifactKey::from_build_options(&h, &o_o1).cache_key_hex()
    );

    // Changing target triple -> different key
    let o_nostd = LlvmBuildOptions::for_target(TargetTriple::NoStdX86_64, CrateType::Obj);
    assert_ne!(
        k_base,
        ArtifactKey::from_build_options(&h, &o_nostd).cache_key_hex()
    );

    // Changing fast_math -> different key
    let mut o_fm = base.clone();
    o_fm.opt_config.fast_math = true;
    assert_ne!(
        k_base,
        ArtifactKey::from_build_options(&h, &o_fm).cache_key_hex()
    );

    // Changing symbol_prefix -> different key
    let o_pref = base.clone().with_prefix("isolated_v2");
    assert_ne!(
        k_base,
        ArtifactKey::from_build_options(&h, &o_pref).cache_key_hex()
    );
}

#[test]
fn content_cache_real_llvm_obj_cold_warm_and_whitespace_invariant_hit() {
    let tmp = TempDirGuard::new("cache_obj");
    let mut cache = ContentCache::new(tmp.path().join("cas")).expect("init ContentCache");
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Obj)
        .with_prefix("pkg_hash");
    let out_obj_1 = tmp.path().join("out/hash_1.o");
    let out_obj_2 = tmp.path().join("out/hash_2.o");
    let out_obj_3 = tmp.path().join("out/hash_3.o");

    // 1. Cold build: miss -> invokes real Direct LLVM 18 clang-18 -> produces real ELF .o
    let cold = cache
        .compile_source_cached(HASH_UTIL_V1_SRC, &opts, Some(&out_obj_1))
        .expect("cold LLVM .o build");
    assert!(!cold.hit);
    assert!(!cold.from_remote);
    assert!(!cold.rebuilt_after_corruption);
    assert!(cold.artifact.artifact_bytes.starts_with(b"\x7fELF"));
    assert_eq!(fs::read(&out_obj_1).unwrap(), cold.artifact.artifact_bytes);
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().hits, 0);
    assert_eq!(cache.stats().stores, 1);

    // 2. Warm rebuild (exact same source): instant verified hit!
    let warm = cache
        .compile_source_cached(HASH_UTIL_V1_SRC, &opts, Some(&out_obj_2))
        .expect("warm LLVM .o cache hit");
    assert!(warm.hit);
    assert_eq!(warm.artifact.artifact_bytes, cold.artifact.artifact_bytes);
    assert_eq!(warm.artifact.noeb_v2_bytes, cold.artifact.noeb_v2_bytes);
    assert_eq!(warm.artifact.llvm_ir, cold.artifact.llvm_ir);
    assert_eq!(fs::read(&out_obj_2).unwrap(), cold.artifact.artifact_bytes);

    // 3. Warm rebuild AFTER comment + whitespace-only edits: STILL 100% cache hit!
    let warm_reformatted = cache
        .compile_source_cached(HASH_UTIL_V1_REFORMATTED_SRC, &opts, Some(&out_obj_3))
        .expect("reformatted source must still hit content-addressed cache");
    assert!(
        warm_reformatted.hit,
        "comment/whitespace edits must produce warm cache hit == true!"
    );
    assert_eq!(warm_reformatted.artifact.cache_key, cold.artifact.cache_key);
    assert_eq!(
        warm_reformatted.artifact.artifact_bytes,
        cold.artifact.artifact_bytes
    );

    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().hits, 2);
    assert!((cache.stats().hit_rate() - (2.0 / 3.0)).abs() < 1e-9);
}

#[test]
fn content_cache_stores_cdylib_so_and_llvm_ir_with_valid_noeb_v2_capsule() {
    let tmp = TempDirGuard::new("cache_so_ll");
    let mut cache = ContentCache::new(tmp.path().join("cas")).unwrap();

    // 1. Native shared library (.so)
    let so_opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Cdylib)
        .with_prefix("cas_so");
    let res_so = cache
        .compile_source_cached(PKG_ALPHA_SRC, &so_opts, None)
        .expect("compile .so cached");
    assert!(!res_so.hit);
    assert!(res_so.artifact.artifact_bytes.starts_with(b"\x7fELF"));
    assert!(res_so.artifact.llvm_ir.contains("@cas_so_alpha_sum"));

    // Verify stored .noeb v2 capsule decodes losslessly and matches semantic hash
    let decoded = decode_noeb_v2(&res_so.artifact.noeb_v2_bytes).expect("decode cached .noeb v2");
    assert_eq!(decoded.structural_hash_hex(), res_so.artifact.semantic_hash);

    // 2. LLVM IR (.ll) under distinct key
    let ll_opts = LlvmBuildOptions::for_target(TargetTriple::NoStdX86_64, CrateType::LlvmIr)
        .with_prefix("cas_nostd");
    let res_ll_1 = cache
        .compile_source_cached(PKG_ALPHA_SRC, &ll_opts, None)
        .expect("compile .ll cached");
    assert!(!res_ll_1.hit);
    assert_ne!(res_so.artifact.cache_key, res_ll_1.artifact.cache_key);
    assert_eq!(res_ll_1.artifact.compiler, "builtin");

    let res_ll_2 = cache
        .compile_source_cached(PKG_ALPHA_SRC, &ll_opts, None)
        .expect("warm .ll hit");
    assert!(res_ll_2.hit);
    assert_eq!(
        res_ll_1.artifact.artifact_bytes,
        res_ll_2.artifact.artifact_bytes
    );
}

#[test]
fn content_cache_detects_corrupted_entries_and_recovers_cleanly() {
    let tmp = TempDirGuard::new("cache_corrupt");
    let mut cache = ContentCache::new(tmp.path().join("cas")).unwrap();
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Obj);

    let first = cache
        .compile_source_cached(HASH_UTIL_V1_SRC, &opts, None)
        .expect("initial compile");
    let key = ArtifactKey::from_build_options(&first.artifact.semantic_hash, &opts);
    let entry_dir = cache.entry_dir(&first.artifact.cache_key).unwrap();

    // Case 1: Flip 1 byte in artifact.o on disk
    let obj_path = entry_dir.join("artifact.o");
    let mut bad_obj = fs::read(&obj_path).unwrap();
    bad_obj[0] ^= 0xFF;
    fs::write(&obj_path, &bad_obj).unwrap();

    let get_err = cache
        .get(&key)
        .expect_err("corrupted artifact.o must return CorruptedEntry");
    assert!(matches!(get_err, CacheError::CorruptedEntry { .. }));
    assert_eq!(cache.stats().corruptions_detected, 1);

    // compile_source_cached auto-detects corruption, evicts, and cleanly rebuilds!
    let recovered = cache
        .compile_source_cached(HASH_UTIL_V1_SRC, &opts, None)
        .expect("auto-recover after artifact.o corruption");
    assert!(!recovered.hit);
    assert!(recovered.rebuilt_after_corruption);
    assert_eq!(
        recovered.artifact.artifact_bytes,
        first.artifact.artifact_bytes
    );
    assert!(cache.stats().evictions >= 1);

    // Subsequent rebuild is a healthy warm hit again!
    let warm_after = cache
        .compile_source_cached(HASH_UTIL_V1_SRC, &opts, None)
        .expect("warm hit after recovery");
    assert!(warm_after.hit);
    assert!(!warm_after.rebuilt_after_corruption);

    // Case 2: Corrupt module.noeb on disk -> rejected by get()
    let noeb_path = entry_dir.join("module.noeb");
    let mut bad_noeb = fs::read(&noeb_path).unwrap();
    let last = bad_noeb.len() - 1;
    bad_noeb[last] ^= 0x01;
    fs::write(&noeb_path, &bad_noeb).unwrap();
    assert!(matches!(
        cache.get(&key),
        Err(CacheError::CorruptedEntry { .. })
    ));

    // Case 3: Corrupt meta.txt on disk -> rejected by get()
    let recovered2 = cache
        .compile_source_cached(HASH_UTIL_V1_SRC, &opts, None)
        .unwrap();
    assert!(recovered2.rebuilt_after_corruption);
    let meta_path = entry_dir.join("meta.txt");
    let tampered_meta = fs::read_to_string(&meta_path)
        .unwrap()
        .replace("opt_level=3", "opt_level=0");
    fs::write(&meta_path, tampered_meta).unwrap();
    assert!(matches!(
        cache.get(&key),
        Err(CacheError::CorruptedEntry { .. })
    ));
}

#[test]
fn remote_cas_envelope_and_two_machine_shared_cache_hit() {
    let tmp = TempDirGuard::new("remote_cas");
    let shared_remote = InMemoryRemoteCache::new();
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Obj);

    // Machine A (CI builder): cold compile pushes NCA1 envelope to remote CAS
    let mut cache_a = ContentCache::new(tmp.path().join("machine_a"))
        .unwrap()
        .with_remote(shared_remote.clone());
    let build_a = cache_a
        .compile_source_cached(PKG_BETA_SRC, &opts, None)
        .expect("machine A cold compile");
    assert!(!build_a.hit);
    assert_eq!(shared_remote.len(), 1);

    // Verify NCA1 envelope wire format & 1-byte tamper rejection
    let raw_env = shared_remote
        .get_raw(&build_a.artifact.cache_key)
        .expect("envelope stored");
    assert_eq!(&raw_env[..4], REMOTE_ENVELOPE_MAGIC);
    let decoded_env = RemoteCacheEnvelope::decode(&raw_env).expect("decode valid NCA1");
    assert_eq!(decoded_env, build_a.artifact);

    let mut bad_env = raw_env.clone();
    let mid = bad_env.len() / 2;
    bad_env[mid] ^= 0x55;
    assert!(matches!(
        RemoteCacheEnvelope::decode(&bad_env),
        Err(CacheError::CorruptedEntry { .. })
    ));

    // Machine B (fresh dev workstation with empty local disk cache): instant remote hit!
    let mut cache_b = ContentCache::new(tmp.path().join("machine_b"))
        .unwrap()
        .with_remote(shared_remote.clone());
    let build_b_1 = cache_b
        .compile_source_cached(PKG_BETA_SRC, &opts, None)
        .expect("machine B remote cache hit");
    assert!(build_b_1.hit);
    assert!(build_b_1.from_remote);
    assert_eq!(
        build_b_1.artifact.artifact_bytes,
        build_a.artifact.artifact_bytes
    );
    assert_eq!(cache_b.stats().remote_hits, 1);

    // Machine B second build: now served directly from backfilled local disk cache!
    let build_b_2 = cache_b
        .compile_source_cached(PKG_BETA_SRC, &opts, None)
        .expect("machine B local backfilled hit");
    assert!(build_b_2.hit);
    assert!(!build_b_2.from_remote);
}

#[test]
fn remote_cas_http_loopback_put_and_get_protocol() {
    let tmp = TempDirGuard::new("remote_http");
    let opts = LlvmBuildOptions::for_target(TargetTriple::NoStdX86_64, CrateType::LlvmIr);

    // Compile once locally to get a real verified artifact & NCA1 envelope
    let mut local = ContentCache::new(tmp.path().join("seed")).unwrap();
    let seeded = local
        .compile_source_cached(HASH_UTIL_V1_SRC, &opts, None)
        .unwrap();
    let key_hex = seeded.artifact.cache_key.clone();
    let expected_path = RemoteCacheEnvelope::remote_cas_path(&key_hex).unwrap();
    let envelope = RemoteCacheEnvelope::encode(&seeded.artifact);

    // Spin up a minimal loopback HTTP/1.1 CAS server handling 1 PUT and 1 GET
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback HTTP CAS");
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let mut store: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut req_buf = Vec::new();
            let mut tmp_chunk = [0u8; 4096];
            let header_end;
            loop {
                let n = stream.read(&mut tmp_chunk).unwrap();
                if n == 0 {
                    panic!("unexpected EOF before HTTP headers");
                }
                req_buf.extend_from_slice(&tmp_chunk[..n]);
                if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = pos + 4;
                    break;
                }
            }
            let head_str = std::str::from_utf8(&req_buf[..header_end]).unwrap();
            let mut first = head_str.lines().next().unwrap().split_whitespace();
            let method = first.next().unwrap().to_string();
            let path = first.next().unwrap().to_string();
            let content_len: usize = head_str
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    if k.eq_ignore_ascii_case("content-length") {
                        v.trim().parse().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            while req_buf.len() < header_end + content_len {
                let n = stream.read(&mut tmp_chunk).unwrap();
                if n == 0 {
                    break;
                }
                req_buf.extend_from_slice(&tmp_chunk[..n]);
            }
            let body = req_buf[header_end..header_end + content_len].to_vec();

            if method == "PUT" {
                store.insert(path, body);
                let _ = stream.write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\n\r\n");
            } else if method == "GET" {
                if let Some(data) = store.get(&path) {
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", data.len());
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(data);
                } else {
                    let _ =
                        stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                }
            }
        }
    });

    assert!(expected_path.starts_with("/v1/cas/artifacts/"));
    let client = HttpRemoteCacheClient::new(addr.to_string());
    client.push(&key_hex, &envelope).expect("HTTP PUT NCA1");
    let fetched = client
        .fetch(&key_hex)
        .expect("HTTP GET NCA1")
        .expect("artifact must be present");
    let decoded = RemoteCacheEnvelope::decode(&fetched).expect("decode HTTP-fetched NCA1");
    assert_eq!(decoded, seeded.artifact);
    server.join().unwrap();
}

// ============================================================================
// 6. AI-Agent Semantic Signature & Contract Index (Including All 9 Core Modules)
// ============================================================================

#[test]
fn semantic_index_indexes_all_9_noesis_core_stdlib_modules() {
    let idx = SemanticIndex::with_core_stdlib().expect("index all 9 noesis::core modules");
    assert_eq!(idx.module_count(), 9);
    assert_eq!(idx.modules().len(), 9);
    assert!(idx.function_count() >= 50);
    assert!(idx.total_eliminated_bounds_checks() > 100);

    // Every single core module must be indexed with 0 unsafe, 0 trusted, positive BCs,
    // and exact canonical BLAKE3-256 NIR hash.
    for info in core_modules() {
        let (sys_mod, cert) = info.parse_and_verify().unwrap();
        let expected_hash = lower_n2_module(&sys_mod).unwrap().structural_hash_hex();
        let mod_fns = idx.functions_by_hash(&expected_hash);
        assert_eq!(
            mod_fns.len(),
            sys_mod.functions.len(),
            "function count mismatch for {}",
            info.module_path
        );
        assert!(mod_fns.iter().all(|f| f.zero_unsafe && f.zero_trusted));
        assert_eq!(
            mod_fns[0].module_eliminated_bounds_checks,
            cert.total_eliminated_bounds_checks()
        );
    }
}

#[test]
fn semantic_index_queries_core_stdlib_by_exact_signature_and_safety_filters() {
    let idx = SemanticIndex::with_core_stdlib().unwrap();

    // 1. Exact signature query: fn(ro<u8>, mut<u8>) -> res<usize, u32>
    // Must discover both `core::blake3::blake3_hash_short` and `core::lz4::lz4_decompress_block`!
    let q_bytes_transform = SignatureQuery {
        params: Some(vec!["ro<u8>".into(), "mut<u8>".into()]),
        ret_type: Some("res<usize,u32>".into()), // whitespace-insensitive match!
        require_zero_unsafe: true,
        min_eliminated_bcs: Some(1),
        name_contains: None,
        ..Default::default()
    };
    let hits = idx.query(&q_bytes_transform);
    let hit_names: Vec<&str> = hits.iter().map(|f| f.fn_name.as_str()).collect();
    assert!(
        hit_names.contains(&"blake3_hash_short"),
        "expected blake3_hash_short in {hit_names:?}"
    );
    assert!(
        hit_names.contains(&"lz4_decompress_block"),
        "expected lz4_decompress_block in {hit_names:?}"
    );

    // 2. Narrow down by `name_contains: Some("blake3")`
    let q_blake3 = SignatureQuery {
        params: Some(vec!["ro<u8>".into(), "mut<u8>".into()]),
        ret_type: Some("res<usize, u32>".into()),
        require_zero_unsafe: true,
        min_eliminated_bcs: Some(1),
        name_contains: Some("blake3".into()),
        ..Default::default()
    };
    let b3_hits = idx.query(&q_blake3);
    assert_eq!(b3_hits.len(), 1);
    assert_eq!(b3_hits[0].module_name, "core::blake3");
    assert_eq!(b3_hits[0].fn_name, "blake3_hash_short");
    assert!(b3_hits[0].zero_unsafe && b3_hits[0].zero_trusted);

    // 3. Query UTF-8 validator: fn(ro<u8>) -> res<usize, u32>
    let q_utf8 = SignatureQuery::new()
        .with_params(["ro<u8>"])
        .with_ret_type("res<usize, u32>")
        .with_zero_unsafe()
        .with_zero_trusted()
        .exported_only();
    let utf8_hits = idx.query(&q_utf8);
    let utf8_names: Vec<&str> = utf8_hits.iter().map(|f| f.fn_name.as_str()).collect();
    assert!(utf8_names.contains(&"utf8_validate"));
    assert!(utf8_names.contains(&"utf8_count_codepoints"));

    // 4. Query high-BC sorting / hash table kernels (`min_eliminated_bcs >= 20`)
    let q_heavy = SignatureQuery::new()
        .with_min_eliminated_bcs(20)
        .with_zero_unsafe()
        .exported_only();
    let heavy_hits = idx.query(&q_heavy);
    assert!(!heavy_hits.is_empty());
    // Verify descending ranking by eliminated_bounds_checks
    for pair in heavy_hits.windows(2) {
        assert!(pair[0].eliminated_bounds_checks >= pair[1].eliminated_bounds_checks);
    }
}

#[test]
fn semantic_index_indexes_and_queries_hoare_contracts_from_source_and_noeb_v2() {
    // 1. Index from verified `!N2` source
    let mut idx_src = SemanticIndex::new();
    let mod_info = idx_src
        .index_n2_source(
            "contracts_lib",
            CONTRACT_CAPSULE_SRC,
            Some("Verified Hoare contract capsules".into()),
        )
        .expect("index contract capsule from source");
    assert_eq!(mod_info.function_count, 3);
    assert!(mod_info.zero_unsafe && mod_info.zero_trusted);

    // Query by `requires pow2(len(%0))`
    let pow2_hits = idx_src.query(
        &SignatureQuery::new()
            .with_params(["ro<u64>", "usize"])
            .with_ret_type("u64")
            .with_requires("pow2(len(%0))"),
    );
    assert_eq!(pow2_hits.len(), 1);
    assert_eq!(pow2_hits[0].fn_name, "pow2_mask_read");
    assert_eq!(pow2_hits[0].eliminated_bounds_checks, 1);

    // Query by `ensures ret < len(%0)`
    let bound_hits = idx_src.query(
        &SignatureQuery::new()
            .with_requires("1 <= len(%0)")
            .with_ensures("ret < len(%0)"),
    );
    assert_eq!(bound_hits.len(), 1);
    assert_eq!(bound_hits[0].fn_name, "bounded_first_index");

    // Query own<u64> factory by `ensures len(ret) == %0`
    let factory_hits = idx_src.query(
        &SignatureQuery::new()
            .with_ret_type("own<u64>")
            .with_ensures("len(ret) == %0"),
    );
    assert_eq!(factory_hits.len(), 1);
    assert_eq!(factory_hits[0].fn_name, "alloc_zeroed_u64");

    // 2. Encode to `.noeb` v2 binary capsule and index directly from binary bytes!
    let sys_mod = parse_sys_noe(CONTRACT_CAPSULE_SRC).unwrap();
    verify_sys_module(&sys_mod).unwrap();
    let nir = lower_n2_module(&sys_mod).unwrap();
    let noeb_bytes = encode_noeb_v2(&nir);

    let mut idx_bin = SemanticIndex::new();
    let bin_mod = idx_bin
        .index_noeb_v2("contracts_bin", &noeb_bytes, None)
        .expect("index .noeb v2 capsule");
    assert_eq!(bin_mod.module_hash, mod_info.module_hash);

    let bin_pow2 = idx_bin.query(&SignatureQuery::new().with_requires("pow2(len(%0))"));
    assert_eq!(bin_pow2.len(), 1);
    assert_eq!(bin_pow2[0].fn_name, "pow2_mask_read");
    assert_eq!(bin_pow2[0].signature_hash, pow2_hits[0].signature_hash);
    assert_eq!(bin_pow2[0].eliminated_bounds_checks, 1);
}

#[test]
fn semantic_index_exports_strict_rfc8259_json_and_roundtrips_losslessly() {
    let mut idx = SemanticIndex::with_core_stdlib().unwrap();
    idx.index_n2_source("contracts_lib", CONTRACT_CAPSULE_SRC, None)
        .unwrap();

    // 1. Full index JSON export -> strict RFC 8259 parse -> lossless roundtrip
    let json_text = idx.to_json_string();
    let parsed_val = parse_json(&json_text).expect("exported index must be strict RFC 8259 JSON");
    assert_eq!(
        parsed_val.get("schema").and_then(|v| v.as_str()),
        Some("noesis.semantic_index.v1")
    );
    assert_eq!(
        parsed_val.get("module_count").and_then(|v| v.as_usize()),
        Some(10)
    );

    let reloaded = SemanticIndex::from_json_str(&json_text).expect("roundtrip from JSON");
    assert_eq!(reloaded.module_count(), idx.module_count());
    assert_eq!(reloaded.function_count(), idx.function_count());
    assert_eq!(
        reloaded.total_eliminated_bounds_checks(),
        idx.total_eliminated_bounds_checks()
    );

    // 2. MCP query result JSON export
    let q = SignatureQuery::new()
        .with_params(["ro<u8>", "mut<u8>"])
        .with_ret_type("res<usize, u32>")
        .with_zero_unsafe();
    let query_json = reloaded.query_to_json(&q);
    let q_val = parse_json(&query_json).expect("query_to_json must be strict RFC 8259 JSON");
    assert_eq!(
        q_val.get("schema").and_then(|v| v.as_str()),
        Some("noesis.semantic_query_result.v1")
    );
    let match_count = q_val.get("match_count").and_then(|v| v.as_usize()).unwrap();
    assert!(match_count >= 2);
}

#[test]
fn end_to_end_multi_version_lock_cached_llvm_build_and_semantic_index() {
    let tmp = TempDirGuard::new("e2e_pipeline");

    // 1. Resolve a multi-version workspace with two distinct `hash_util` implementations
    let mut reg = MemoryPackageRegistry::new();
    let h_v1 = reg
        .register_unit(PackageUnit::standalone(
            "hash_util",
            HASH_UTIL_V1_SRC,
            "reg:hash_util@v1",
        ))
        .unwrap();
    let h_v2 = reg
        .register_unit(PackageUnit::standalone(
            "hash_util",
            HASH_UTIL_V2_SRC,
            "reg:hash_util@v2",
        ))
        .unwrap();

    let mut m_root = NoesisManifest::new("dual_hash_app");
    m_root
        .dependencies
        .insert("hash_legacy".into(), DependencySpec::by_hash(&h_v1));
    m_root
        .dependencies
        .insert("hash_modern".into(), DependencySpec::by_hash(&h_v2));
    let root = PackageUnit::from_source(m_root, APP_ROOT_SRC, "path:src/main.noe");

    let lock = PackageResolver::resolve(&root, &reg).unwrap();
    let lock_path = tmp.path().join("noesis.lock");
    lock.save_to_file(&lock_path).unwrap();
    let verified_lock = Lockfile::load_from_file(&lock_path).unwrap();

    // 2. Build EVERY locked package in deterministic topological `build_order` into ContentCache
    // using each package's unique content-addressed `symbol_prefix`!
    let mut cache = ContentCache::new(tmp.path().join("artifact_cache")).unwrap();
    let mut index = SemanticIndex::new();
    let mut sources = reg.sources_by_hash();
    sources.insert(verified_lock.root_hash.clone(), APP_ROOT_SRC.to_string());

    let mut exported_llvm_symbols = Vec::new();
    for pkg in verified_lock.ordered_packages() {
        let src = &sources[&pkg.blake3_hash];
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Obj)
            .with_prefix(&pkg.symbol_prefix);
        let built = cache
            .compile_source_cached(src, &opts, None)
            .expect("compile locked package into ContentCache");
        assert!(!built.hit);
        assert!(built.artifact.artifact_bytes.starts_with(b"\x7fELF"));
        for exp in &pkg.exports {
            let sym = format!("@{}_{exp}", pkg.symbol_prefix);
            assert!(
                built.artifact.llvm_ir.contains(&sym),
                "expected collision-free symbol `{sym}` in LLVM IR"
            );
            exported_llvm_symbols.push(sym);
        }
        // Index the compiled `.noeb` v2 capsule into SemanticIndex!
        index
            .index_noeb_v2(&pkg.name, &built.artifact.noeb_v2_bytes, None)
            .unwrap();
    }

    // All emitted LLVM symbols across both `hash_util` versions are 100% unique!
    let unique_syms: std::collections::BTreeSet<&String> = exported_llvm_symbols.iter().collect();
    assert_eq!(unique_syms.len(), exported_llvm_symbols.len());
    assert_eq!(exported_llvm_symbols.len(), 3); // 2 mix_hash variants + 1 app_checksum

    // Both `hash_util` capsules are queryable in SemanticIndex by exact signature `fn(ro<u8>, u64) -> u64`!
    let found = index.query(
        &SignatureQuery::new()
            .with_params(["ro<u8>", "u64"])
            .with_ret_type("u64")
            .with_zero_unsafe(),
    );
    assert_eq!(found.len(), 2);
    assert_ne!(found[0].module_hash, found[1].module_hash);

    // 3. Second full build pass in topological order is 100% warm cache hits!
    for pkg in verified_lock.ordered_packages() {
        let src = &sources[&pkg.blake3_hash];
        let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Obj)
            .with_prefix(&pkg.symbol_prefix);
        let warm = cache.compile_source_cached(src, &opts, None).unwrap();
        assert!(warm.hit, "warm pass must be 100% cache hit");
    }
    assert_eq!(cache.stats().hits, 3);
    assert_eq!(cache.stats().misses, 3);
}

#[test]
fn build_settings_no_std_and_wasm32_manifest_profiles() {
    let toml = r#"[package]
name = "firmware_kernel"

[build]
target = "no_std"
crate_type = "obj"
profile = "size"
run_nir_opt = true
"#;
    let m = parse_manifest(toml).unwrap();
    assert_eq!(m.build.target, TargetTriple::NoStdX86_64);
    assert_eq!(m.build.profile, BuildProfile::Size);
    assert_eq!(m.build.opt_level, 2);
    assert!(m.build.freestanding);
    assert!(!m.build.march_native);

    let llvm_opts = m.build.to_llvm_build_options();
    assert_eq!(
        llvm_opts.target,
        TargetSpec {
            triple: TargetTriple::NoStdX86_64,
            opt_level: 2,
            march_native: false,
            prefer_vector_width: None,
            freestanding: true,
        }
    );

    let wasm_toml =
        "[package]\nname = \"edge_wasm\"\n[build]\ntarget = \"wasm32\"\nprofile = \"debug\"\n";
    let mw = parse_manifest(wasm_toml).unwrap();
    assert_eq!(mw.build.target, TargetTriple::Wasm32Simd128);
    assert_eq!(mw.build.opt_level, 0);
}
