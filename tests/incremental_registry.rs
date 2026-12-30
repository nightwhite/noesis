use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::incremental::{
    blake3_bytes_hex, vendor_workspace, vendor_workspace_dir, verify_vendored_offline,
    verify_vendored_workspace_dir_offline, KeyTrustStore, OfflineVendorProvider,
    PublishAttestation, PublishedCapsule, QueryDb, QueryError, QueryKey, QueryStats,
    RegistryClient, RegistryError, RegistryPackageProvider, ResolutionMode, Revision,
    SignedRegistryServer, VendorError, VendorOptions,
};
use noesis::lockpkg::{
    semantic_hash_n2_source, DependencySpec, FsPackageProvider, LockError, MemoryPackageRegistry,
    NoesisManifest, PackageUnit,
};
use noesis::sec_std::crypto::Ed25519Keypair;
use noesis::{CrateType, LlvmBuildOptions, TargetSpec, NOEB_V2_MAGIC};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!(
            "/tmp/noesis_m7_incr_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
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

fn obj_build_options() -> LlvmBuildOptions {
    let mut target = TargetSpec::host();
    target.opt_level = 2;
    LlvmBuildOptions {
        target,
        crate_type: CrateType::Obj,
        symbol_prefix: "noesis".to_string(),
        run_nir_opt: true,
        ..LlvmBuildOptions::default()
    }
}

fn llvm_ir_build_options() -> LlvmBuildOptions {
    let mut target = TargetSpec::host();
    target.opt_level = 2;
    LlvmBuildOptions {
        target,
        crate_type: CrateType::LlvmIr,
        symbol_prefix: "noesis".to_string(),
        run_nir_opt: true,
        ..LlvmBuildOptions::default()
    }
}

fn det_keypair(seed_byte: u8) -> Ed25519Keypair {
    let mut seed = [0u8; 32];
    for (i, b) in seed.iter_mut().enumerate() {
        *b = seed_byte.wrapping_mul(31).wrapping_add(i as u8);
    }
    Ed25519Keypair::from_seed(seed)
}

const SUM_U64_SRC: &str = r#"!N2
// Computes exact sum of an immutable u64 slice with 0 runtime bounds checks.
fn sum_u64 %0:ro<u64> -> u64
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

const SUM_U64_COMMENT_WHITESPACE_SRC: &str = r#"!N2
// Completely rewritten docblock with extra spacing & blank lines!
// This MUST hit Salsa early-cutoff and leave verify/lower/hash/compile_obj 100% cached.


fn    sum_u64    %0:ro<u64>    ->    u64

    // length query
    %1:usize = len %0
    var %2:u64 = 0

    // proven bounded loop
    for_range %3 0 %1
        %4:u64 = ld %0 %3
        %5:u64 = add %2 %4
        set %2 = %5
    end

    ret %2
end
"#;

const TWO_FN_MOD_V1: &str = r#"!N2
fn alpha_scale %0:ro<u64> -> u64
  %1:usize = len %0
  var %2:u64 = 0
  for_range %3 0 %1
    %4:u64 = ld %0 %3
    %5:u64 = mul %4 3
    %6:u64 = add %2 %5
    set %2 = %6
  end
  ret %2
end

fn beta_mix %0:u64 -> u64
  %1:u64 = mul %0 7
  %2:u64 = add %1 13
  ret %2
end
"#;

const TWO_FN_MOD_V2: &str = r#"!N2
fn alpha_scale %0:ro<u64> -> u64
  %1:usize = len %0
  var %2:u64 = 0
  for_range %3 0 %1
    %4:u64 = ld %0 %3
    %5:u64 = mul %4 3
    %6:u64 = add %2 %5
    set %2 = %6
  end
  ret %2
end

fn beta_mix %0:u64 -> u64
  %1:u64 = mul %0 11
  %2:u64 = add %1 19
  ret %2
end
"#;

const HASH_V1_SRC: &str = r#"!N2
fn hash_bytes %0:ro<u8> %1:u64 -> u64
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

const HASH_V2_SRC: &str = r#"!N2
fn hash_bytes %0:ro<u8> %1:u64 -> u64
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

const SHARED_MATH_SRC: &str = r#"!N2
fn dot_accum %0:ro<u64> %1:ro<u64> -> u64
  requires == len(%0) len(%1)
  %2:usize = len %0
  var %3:u64 = 0
  for_range %4 0 %2
    %5:u64 = ld %0 %4
    %6:u64 = ld %1 %4
    %7:u64 = mul %5 %6
    %8:u64 = add %3 %7
    set %3 = %8
  end
  ret %3
end
"#;

const MID_CODEC_SRC: &str = r#"!N2
fn xor_fold %0:ro<u8> -> u64
  %1:usize = len %0
  var %2:u64 = 42
  for_range %3 0 %1
    %4:u8 = ld %0 %3
    %5:u64 = cast u64 %4
    %6:u64 = xor %2 %5
    set %2 = %6
  end
  ret %2
end
"#;

const APP_ROOT_SRC: &str = r#"!N2
fn app_entry %0:ro<u64> -> u64
  %1:usize = len %0
  var %2:u64 = 1
  for_range %3 0 %1
    %4:u64 = ld %0 %3
    %5:u64 = add %2 %4
    set %2 = %5
  end
  ret %2
end
"#;

fn synth_module_src(idx: usize, salt: u64) -> String {
    format!(
        "!N2\n// Auto-generated workspace module {idx}\nfn work_{idx} %0:ro<u64> -> u64\n  %1:usize = len %0\n  var %2:u64 = {salt}\n  for_range %3 0 %1\n    %4:u64 = ld %0 %3\n    %5:u64 = add %4 {idx}\n    %6:u64 = xor %2 %5\n    set %2 = %6\n  end\n  ret %2\nend\n"
    )
}

// =============================================================================
// Section 1: Salsa Demand-Driven Incremental Query Engine (`QueryDb`)
// =============================================================================

#[test]
fn test_01_query_db_cold_then_warm_rebuild_zero_recompilation() {
    let mut db = QueryDb::new().with_build_options(obj_build_options());
    db.set_module_source("sum_mod", SUM_U64_SRC);

    let cold = db.compile_obj("sum_mod").expect("cold compile_obj");
    assert!(cold.object_bytes.starts_with(b"\x7fELF"), "expected ELF .o");
    assert!(cold.noeb_v2_bytes.starts_with(NOEB_V2_MAGIC));
    assert!(cold.zero_unsafe);
    assert!(cold.eliminated_bounds_checks >= 1);
    assert_eq!(db.llvm_compile_count(), 1);
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("sum_mod".into())),
        1
    );

    let before = db.stats();
    let warm = db.compile_obj("sum_mod").expect("warm compile_obj");
    let delta = db.stats().delta_since(&before);

    assert_eq!(warm.object_bytes, cold.object_bytes);
    assert_eq!(warm.semantic_hash, cold.semantic_hash);
    assert_eq!(db.llvm_compile_count(), 1);
    assert_eq!(delta.cache_hits, 1);
    assert_eq!(delta.cache_misses, 0);
}

#[test]
fn test_02_query_db_early_cutoff_on_comment_and_whitespace_edits() {
    let mut db = QueryDb::new().with_build_options(obj_build_options());
    let rev1 = db.set_module_source("sum_mod", SUM_U64_SRC);
    let cold = db.compile_obj("sum_mod").expect("cold compile");
    assert_eq!(db.llvm_compile_count(), 1);

    let rev2 = db.set_module_source("sum_mod", SUM_U64_COMMENT_WHITESPACE_SRC);
    assert!(rev2 > rev1);

    let before = db.stats();
    let started = std::time::Instant::now();
    let warm = db.compile_obj("sum_mod").expect("comment-edit compile");
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let delta = db.stats().delta_since(&before);

    assert_eq!(warm.semantic_hash, cold.semantic_hash);
    assert_eq!(warm.object_bytes, cold.object_bytes);
    assert_eq!(
        db.query_executions(&QueryKey::ParseModule("sum_mod".into())),
        2,
        "only parse_module should re-run on comment edit"
    );
    assert_eq!(
        db.query_executions(&QueryKey::VerifyModule("sum_mod".into())),
        1,
        "verify_module must stay 100% cached via early cutoff"
    );
    assert_eq!(
        db.query_executions(&QueryKey::LowerNir("sum_mod".into())),
        1,
        "lower_nir must stay 100% cached via early cutoff"
    );
    assert_eq!(
        db.query_executions(&QueryKey::SemanticHash("sum_mod".into())),
        1,
        "semantic_hash must stay 100% cached via early cutoff"
    );
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("sum_mod".into())),
        1,
        "compile_obj must stay 100% cached via early cutoff"
    );
    assert_eq!(db.llvm_compile_count(), 1);
    assert!(delta.early_cutoffs >= 1);
    assert!(delta.cache_hits >= 4);
    assert!(
        elapsed_ms < 5.0,
        "expected < 5 ms warm comment-edit rebuild, took {elapsed_ms:.3} ms"
    );
}

#[test]
fn test_03_query_db_per_function_semantic_hashes_and_isolated_invalidation() {
    let mut db = QueryDb::new().with_build_options(llvm_ir_build_options());
    db.set_module_source("two_fn", TWO_FN_MOD_V1);
    db.set_module_source("untouched", SUM_U64_SRC);

    let fp1 = db.semantic_hash("two_fn").expect("v1 fingerprint");
    let _ = db.compile_obj("two_fn").expect("compile v1");
    let _ = db.compile_obj("untouched").expect("compile untouched");

    // Edit only `beta_mix`; `alpha_scale` and `untouched` remain identical.
    db.set_module_source("two_fn", TWO_FN_MOD_V2);
    let fp2 = db.semantic_hash("two_fn").expect("v2 fingerprint");
    let _ = db.compile_obj("two_fn").expect("compile v2");
    let _ = db.compile_obj("untouched").expect("warm untouched");

    assert_eq!(
        fp1.function_blake3["alpha_scale"], fp2.function_blake3["alpha_scale"],
        "unchanged function must retain identical per-function BLAKE3 hash"
    );
    assert_ne!(
        fp1.function_blake3["beta_mix"], fp2.function_blake3["beta_mix"],
        "edited function must change per-function BLAKE3 hash"
    );
    assert_ne!(fp1.module_blake3, fp2.module_blake3);
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("two_fn".into())),
        2
    );
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("untouched".into())),
        1
    );
    assert_eq!(
        db.query_executions(&QueryKey::ParseModule("untouched".into())),
        1
    );
}

#[test]
fn test_04_query_db_24_module_workspace_comment_edit_and_single_leaf_invalidation() {
    let mut db = QueryDb::new().with_build_options(obj_build_options());
    for i in 0..24 {
        db.set_module_source(format!("mod_{i:02}"), synth_module_src(i, 100 + i as u64));
    }

    let cold = db.build_workspace().expect("cold 24-module build");
    assert_eq!(cold.artifacts.len(), 24);
    assert_eq!(cold.recompiled_modules.len(), 24);
    assert_eq!(db.llvm_compile_count(), 24);

    // 1. Comment + whitespace edit in mod_11 -> 0 recompiles, < 5 ms!
    let commented_mod11 = format!(
        "// warm incremental comment edit!\n\n{}",
        synth_module_src(11, 111)
    );
    db.set_module_source("mod_11", commented_mod11);
    let warm_comment = db.build_workspace().expect("warm comment 24-module build");
    assert!(
        warm_comment.recompiled_modules.is_empty(),
        "comment edit must recompile 0 modules"
    );
    assert_eq!(warm_comment.cached_modules.len(), 24);
    assert_eq!(db.llvm_compile_count(), 24);
    assert!(warm_comment.stats_delta.early_cutoffs >= 1);
    assert!(
        warm_comment.elapsed_micros < 5_000,
        "24-module comment-edit rebuild took {} us (expected < 5000 us)",
        warm_comment.elapsed_micros
    );

    // 2. Semantic single-leaf edit in mod_23 -> ONLY mod_23 recompiles, 23 modules stay cached!
    db.set_module_source("mod_23", synth_module_src(23, 9999));
    let single_leaf = db.build_workspace().expect("single-leaf 24-module build");
    assert_eq!(single_leaf.recompiled_modules, vec!["mod_23".to_string()]);
    assert_eq!(single_leaf.cached_modules.len(), 23);
    assert_eq!(db.llvm_compile_count(), 25);
    for i in 0..23 {
        let name = format!("mod_{i:02}");
        assert_eq!(
            db.query_executions(&QueryKey::CompileObj(name.clone())),
            1,
            "untouched {name} must stay cached"
        );
    }
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("mod_23".into())),
        2
    );
}

#[test]
fn test_05_query_db_24_module_llvm_ir_single_leaf_rebuild_under_5ms() {
    let mut fast_ir = llvm_ir_build_options();
    fast_ir.run_nir_opt = false;
    fast_ir.target.opt_level = 0;
    let mut db = QueryDb::new().with_build_options(fast_ir);
    for i in 0..24 {
        db.set_module_source(format!("unit_{i:02}"), synth_module_src(i, 500 + i as u64));
    }

    let cold = db.build_workspace().expect("cold 24-module IR build");
    assert_eq!(cold.recompiled_modules.len(), 24);
    assert_eq!(db.llvm_compile_count(), 24);

    // Single-leaf semantic edit on unit_23 -> rebuild entire 24-module workspace in < 5 ms!
    db.set_module_source("unit_23", synth_module_src(23, 777_777));
    let inc = db.build_workspace().expect("incremental leaf IR build");
    assert_eq!(inc.recompiled_modules, vec!["unit_23".to_string()]);
    assert_eq!(inc.cached_modules.len(), 23);
    assert_eq!(db.llvm_compile_count(), 25);
    assert!(
        inc.elapsed_micros < 5_000,
        "24-module single-leaf LLVM IR rebuild took {} us (expected < 5000 us)",
        inc.elapsed_micros
    );
    assert!(
        inc.elapsed_micros < cold.elapsed_micros,
        "incremental rebuild ({} us) should beat cold build ({} us)",
        inc.elapsed_micros,
        cold.elapsed_micros
    );
}

#[test]
fn test_06_query_db_cross_module_use_import_early_cutoff_and_invalidation() {
    let math_v1 = r#"!N2
pub fn square_val %0:u64 -> u64
  %1:u64 = mul %0 %0
  ret %1
end

fn private_unused %0:u64 -> u64
  %1:u64 = add %0 1
  ret %1
end
"#;
    let math_v1_comment = r#"!N2
// updated doc comment on math_core
pub fn square_val %0:u64 -> u64
  // compute x * x
  %1:u64 = mul %0 %0
  ret %1
end

fn private_unused %0:u64 -> u64
  %1:u64 = add %0 1
  ret %1
end
"#;
    let math_v1_private_edit = r#"!N2
pub fn square_val %0:u64 -> u64
  %1:u64 = mul %0 %0
  ret %1
end

fn private_unused %0:u64 -> u64
  %1:u64 = add %0 999
  ret %1
end
"#;
    let math_v2_exported_edit = r#"!N2
pub fn square_val %0:u64 -> u64
  %1:u64 = mul %0 %0
  %2:u64 = add %1 1
  ret %2
end

fn private_unused %0:u64 -> u64
  %1:u64 = add %0 999
  ret %1
end
"#;
    let app_src = r#"!N2
use math_core square_val

fn run_app %0:u64 -> u64
  %1:u64 = call square_val %0
  %2:u64 = add %1 5
  ret %2
end
"#;

    let mut db = QueryDb::new().with_build_options(llvm_ir_build_options());
    db.set_module_source("math_core", math_v1);
    db.set_module_source("app_engine", app_src);
    db.set_module_source("unrelated", SUM_U64_SRC);

    let a1 = db.compile_obj("app_engine").expect("cold app_engine");
    let _ = db.compile_obj("unrelated").expect("cold unrelated");
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("app_engine".into())),
        1
    );

    // 1. Comment edit in imported `math_core` -> early cutoff at CanonicalSource; app_engine doesn't even re-parse!
    db.set_module_source("math_core", math_v1_comment);
    let a2 = db.compile_obj("app_engine").expect("comment edit app");
    assert_eq!(a2.semantic_hash, a1.semantic_hash);
    assert_eq!(
        db.query_executions(&QueryKey::ParseModule("app_engine".into())),
        1
    );
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("app_engine".into())),
        1
    );

    // 2. Edit private unused fn in `math_core` -> app_engine re-parses to IDENTICAL AST -> early cutoff!
    db.set_module_source("math_core", math_v1_private_edit);
    let a3 = db.compile_obj("app_engine").expect("private edit app");
    assert_eq!(a3.semantic_hash, a1.semantic_hash);
    assert_eq!(
        db.query_executions(&QueryKey::ParseModule("app_engine".into())),
        2
    );
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("app_engine".into())),
        1,
        "editing private unimported fn must not recompile importer"
    );

    // 3. Edit exported `square_val` in `math_core` -> app_engine cleanly recompiles, `unrelated` untouched!
    db.set_module_source("math_core", math_v2_exported_edit);
    let a4 = db.compile_obj("app_engine").expect("exported edit app");
    let _ = db.compile_obj("unrelated").expect("warm unrelated");
    assert_ne!(a4.semantic_hash, a1.semantic_hash);
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("app_engine".into())),
        2
    );
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("unrelated".into())),
        1
    );
}

#[test]
fn test_07_query_db_build_options_change_preserves_frontend_and_prover_cache() {
    let mut db = QueryDb::new().with_build_options(llvm_ir_build_options());
    db.set_module_source("sum_mod", SUM_U64_SRC);

    let ir_art = db.compile_obj("sum_mod").expect("build llvm-ir");
    assert_eq!(ir_art.crate_type, CrateType::LlvmIr);

    db.set_build_options(obj_build_options());
    let obj_art = db.compile_obj("sum_mod").expect("build obj");
    assert_eq!(obj_art.crate_type, CrateType::Obj);
    assert!(obj_art.object_bytes.starts_with(b"\x7fELF"));
    assert_eq!(obj_art.semantic_hash, ir_art.semantic_hash);

    // Frontend + Octagon/Presburger prover + NIR lowering + semantic hash stay 100% cached!
    assert_eq!(
        db.query_executions(&QueryKey::ParseModule("sum_mod".into())),
        1
    );
    assert_eq!(
        db.query_executions(&QueryKey::VerifyModule("sum_mod".into())),
        1
    );
    assert_eq!(
        db.query_executions(&QueryKey::LowerNir("sum_mod".into())),
        1
    );
    assert_eq!(
        db.query_executions(&QueryKey::SemanticHash("sum_mod".into())),
        1
    );
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("sum_mod".into())),
        2
    );
}

#[test]
fn test_08_query_db_disk_cache_persistence_across_cold_process_restart() {
    let tmp = TempDirGuard::new("disk_restart");
    let cache_dir = tmp.path().join("cas_cache");

    // Process 1: cold compile 3 modules to real ELF .o and drop QueryDb.
    let cold_artifacts = {
        let mut db1 = QueryDb::with_disk_cache(&cache_dir)
            .expect("init db1")
            .with_build_options(obj_build_options());
        db1.set_module_source("m_sum", SUM_U64_SRC);
        db1.set_module_source("m_hash", HASH_V1_SRC);
        db1.set_module_source("m_math", SHARED_MATH_SRC);
        let rep = db1.build_workspace().expect("cold process 1 build");
        assert_eq!(db1.llvm_compile_count(), 3);
        assert_eq!(db1.stats().disk_cache_hits, 0);
        rep.artifacts
    };

    // Process 2: brand-new QueryDb pointed at same disk ContentCache (even with comment edits!).
    let mut db2 = QueryDb::with_disk_cache(&cache_dir)
        .expect("init db2")
        .with_build_options(obj_build_options());
    db2.set_module_source("m_sum", SUM_U64_COMMENT_WHITESPACE_SRC);
    db2.set_module_source("m_hash", HASH_V1_SRC);
    db2.set_module_source("m_math", SHARED_MATH_SRC);

    let restart_rep = db2.build_workspace().expect("cold restart build");
    let QueryStats {
        disk_cache_hits, ..
    } = db2.stats();
    assert_eq!(
        disk_cache_hits, 3,
        "all 3 modules must hit persistent ContentCache across restart"
    );
    assert_eq!(
        db2.llvm_compile_count(),
        0,
        "ZERO LLVM/Clang invocations permitted on warm disk cache restart"
    );
    assert!(restart_rep.recompiled_modules.is_empty());
    assert_eq!(restart_rep.cached_modules.len(), 3);

    for (name, cold_art) in &cold_artifacts {
        let recovered = &restart_rep.artifacts[name];
        assert!(recovered.from_disk_cache);
        assert_eq!(recovered.object_bytes, cold_art.object_bytes);
        assert_eq!(recovered.noeb_v2_bytes, cold_art.noeb_v2_bytes);
        assert_eq!(recovered.semantic_hash, cold_art.semantic_hash);
    }
}

#[test]
fn test_09_query_db_disk_cache_revert_hit_and_corruption_recovery() {
    let tmp = TempDirGuard::new("disk_corrupt");
    let cache_dir = tmp.path().join("cas_cache");

    let key_v1 = {
        let mut db = QueryDb::with_disk_cache(&cache_dir)
            .expect("init db")
            .with_build_options(obj_build_options());
        db.set_module_source("hash_mod", HASH_V1_SRC);
        let a1 = db.compile_obj("hash_mod").expect("compile v1");
        assert_eq!(db.llvm_compile_count(), 1);

        // Edit to v2 -> compiles v2
        db.set_module_source("hash_mod", HASH_V2_SRC);
        let a2 = db.compile_obj("hash_mod").expect("compile v2");
        assert_ne!(a1.semantic_hash, a2.semantic_hash);
        assert_eq!(db.llvm_compile_count(), 2);

        // Revert back to v1 -> instant disk ContentCache hit without re-invoking Clang!
        db.set_module_source("hash_mod", HASH_V1_SRC);
        let a1_reverted = db.compile_obj("hash_mod").expect("revert to v1");
        assert!(a1_reverted.from_disk_cache);
        assert_eq!(a1_reverted.object_bytes, a1.object_bytes);
        assert_eq!(db.stats().disk_cache_hits, 1);
        assert_eq!(db.llvm_compile_count(), 2);
        a1.cache_key
    };

    // Corrupt 1 byte inside cached `artifact.o` on disk!
    let art_path = cache_dir
        .join("v1")
        .join(&key_v1[..2])
        .join(&key_v1)
        .join("artifact.o");
    let mut bytes = fs::read(&art_path).expect("read cached artifact.o");
    bytes[0] ^= 0xff;
    fs::write(&art_path, &bytes).expect("write corrupted artifact.o");

    // Restart fresh QueryDb: ContentCache detects corruption, evicts, and cleanly rebuilds ELF .o!
    let mut db_recover = QueryDb::with_disk_cache(&cache_dir)
        .expect("init db_recover")
        .with_build_options(obj_build_options());
    db_recover.set_module_source("hash_mod", HASH_V1_SRC);
    let rebuilt = db_recover.compile_obj("hash_mod").expect("clean recovery");
    assert!(rebuilt.object_bytes.starts_with(b"\x7fELF"));
    assert!(!rebuilt.from_disk_cache);
    assert_eq!(db_recover.llvm_compile_count(), 1);
    assert_eq!(
        db_recover
            .disk_cache()
            .expect("disk cache")
            .stats()
            .corruptions_detected,
        1
    );
}

#[test]
fn test_10_query_db_dependency_graph_n1_support_and_verify_error_reporting() {
    let mut db = QueryDb::new().with_build_options(llvm_ir_build_options());
    db.set_module_source("n2_mod", SUM_U64_SRC);
    db.set_module_source("n1_mod", "!N1 1\n@ + * r0 2.0 1.0\n");
    db.set_module_source(
        "unsafe_oob",
        "!N2\nfn bad %0:ro<u64> %1:usize -> u64\n  %2:u64 = ld %0 %1\n  ret %2\nend\n",
    );

    let _ = db.compile_obj("n2_mod").expect("compile n2");
    let graph = db.dependency_graph();
    assert_eq!(
        graph[&QueryKey::CompileObj("n2_mod".into())],
        vec![
            QueryKey::SemanticHash("n2_mod".into()),
            QueryKey::BuildOptions
        ]
    );
    assert_eq!(
        graph[&QueryKey::SemanticHash("n2_mod".into())],
        vec![QueryKey::LowerNir("n2_mod".into())]
    );
    assert_eq!(
        graph[&QueryKey::VerifyModule("n2_mod".into())],
        vec![QueryKey::ParseModule("n2_mod".into())]
    );

    // !N1 reflex capsule works & early-cuts-off on whitespace edits too.
    let n1_a = db.compile_obj("n1_mod").expect("compile n1");
    assert!(n1_a.noeb_v2_bytes.starts_with(NOEB_V2_MAGIC));
    db.set_module_source(
        "n1_mod",
        "!N1 1\n// reformatted comment\n  @   +   *   r0   2.0   1.0  \n",
    );
    let n1_b = db.compile_obj("n1_mod").expect("compile n1 reformatted");
    assert_eq!(n1_a.semantic_hash, n1_b.semantic_hash);
    assert_eq!(
        db.query_executions(&QueryKey::CompileObj("n1_mod".into())),
        1
    );

    // Unproven bounds access fails cleanly with QueryError::VerifyFailed.
    let err = db.compile_obj("unsafe_oob").unwrap_err();
    assert!(
        matches!(err, QueryError::VerifyFailed { ref module, .. } if module == "unsafe_oob"),
        "expected VerifyFailed, got {err:?}"
    );
    assert!(db.current_revision() > Revision::INITIAL);
}

// =============================================================================
// Section 2: Signed Content-Addressed Package Registry (`SignedRegistryServer` & `RegistryClient`)
// =============================================================================

#[test]
fn test_11_registry_live_loopback_publish_fetch_and_index_roundtrip() {
    let publisher = det_keypair(1);
    let trust = KeyTrustStore::new().with_trusted_key(*publisher.public_key(), "publisher-ci");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start registry");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    let (att1, rcpt1) = client
        .publish_signed_source("sum_u64", SUM_U64_SRC, None, &publisher)
        .expect("publish sum_u64");
    assert_eq!(rcpt1.status_code, 201);
    assert!(!rcpt1.already_existed);
    assert!(att1.zero_unsafe);
    assert!(att1.eliminated_bcs >= 1);

    let (att2, rcpt2) = client
        .publish_signed_source("hash_v1", HASH_V1_SRC, None, &publisher)
        .expect("publish hash_v1");
    assert_eq!(rcpt2.status_code, 201);

    let (att3, _) = client
        .publish_signed_source("shared_math", SHARED_MATH_SRC, None, &publisher)
        .expect("publish shared_math");
    assert!(att3.eliminated_bcs >= 2);

    // Re-publishing identical capsule returns 200 OK idempotently.
    let (_, dup_rcpt) = client
        .publish_signed_source("sum_u64", SUM_U64_SRC, None, &publisher)
        .expect("idempotent republish");
    assert_eq!(dup_rcpt.status_code, 200);
    assert!(dup_rcpt.already_existed);
    assert_eq!(server.capsule_count(), 3);

    // Fetch & verify all 3 capsules via GET /v1/capsules/<blake3>.
    let fetched1 = client
        .fetch_capsule(&att1.semantic_blake3)
        .expect("fetch sum_u64");
    assert_eq!(fetched1.attestation, att1);
    assert_eq!(fetched1.source_noe, SUM_U64_SRC);
    assert!(fetched1.noeb_v2_bytes.starts_with(NOEB_V2_MAGIC));

    let fetched2 = client
        .fetch_capsule(&att2.semantic_blake3)
        .expect("fetch hash_v1");
    assert_eq!(fetched2.attestation, att2);

    // Query GET /v1/index and filtered GET /v1/index?name=shared_math.
    let index = client.fetch_index().expect("fetch index");
    assert_eq!(index.len(), 3);
    assert_eq!(index[0].name, "hash_v1");
    assert_eq!(index[1].name, "shared_math");
    assert_eq!(index[2].name, "sum_u64");

    let filtered = client
        .fetch_index_for_package("shared_math")
        .expect("fetch filtered index");
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].semantic_blake3, att3.semantic_blake3);
    assert!(server.requests_served() >= 8);
}

#[test]
fn test_12_registry_rejects_forged_ed25519_signature_on_publish() {
    let publisher = det_keypair(2);
    let trust = KeyTrustStore::new().with_trusted_key(*publisher.public_key(), "publisher");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start registry");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    let mut forged = PublishedCapsule::from_signed_source("sum_u64", SUM_U64_SRC, None, &publisher)
        .expect("build capsule");
    forged.attestation.signature[17] ^= 0x01; // Flip 1 bit in Ed25519 signature!

    let err = client.publish(&forged).unwrap_err();
    assert!(
        matches!(err, RegistryError::InvalidSignature(_)),
        "expected InvalidSignature, got {err:?}"
    );
    assert_eq!(server.capsule_count(), 0);
}

#[test]
fn test_13_registry_rejects_untrusted_publisher_key_on_publish() {
    let trusted_pub = det_keypair(3);
    let rogue_pub = det_keypair(99);
    let trust = KeyTrustStore::new().with_trusted_key(*trusted_pub.public_key(), "trusted");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start registry");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    let err = client
        .publish_signed_source("rogue_pkg", SUM_U64_SRC, None, &rogue_pub)
        .unwrap_err();
    assert!(
        matches!(err, RegistryError::UntrustedKey { .. }),
        "expected UntrustedKey, got {err:?}"
    );
    assert_eq!(server.capsule_count(), 0);
}

#[test]
fn test_14_registry_rejects_1_byte_tampered_noeb_source_and_slsa_mismatch_on_publish() {
    let publisher = det_keypair(4);
    let trust = KeyTrustStore::new().with_trusted_key(*publisher.public_key(), "publisher");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start registry");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    // 1. 1-byte tampered .noeb v2 payload
    let mut bad_noeb =
        PublishedCapsule::from_signed_source("hash_v1", HASH_V1_SRC, None, &publisher)
            .expect("build capsule");
    let last = bad_noeb.noeb_v2_bytes.len() - 1;
    bad_noeb.noeb_v2_bytes[last] ^= 0x01;
    let err1 = client.publish(&bad_noeb).unwrap_err();
    assert!(
        matches!(err1, RegistryError::IntegrityMismatch(_)),
        "expected IntegrityMismatch for 1-byte .noeb tamper, got {err1:?}"
    );

    // 2. 1-byte tampered .noe source (even a trailing space changes SHA-256!)
    let mut bad_src =
        PublishedCapsule::from_signed_source("hash_v1", HASH_V1_SRC, None, &publisher)
            .expect("build capsule");
    bad_src.source_noe.push(' ');
    let err2 = client.publish(&bad_src).unwrap_err();
    assert!(
        matches!(err2, RegistryError::IntegrityMismatch(_)),
        "expected IntegrityMismatch for 1-byte .noe tamper, got {err2:?}"
    );

    // 3. SLSA reproducible-build trojan: valid signature over benign source_sha256 paired
    //    with a DIFFERENT compiled .noeb v2 semantic_blake3!
    let (att_v2, noeb_v2) =
        PublishAttestation::sign_verified_source("trojan", HASH_V2_SRC, &publisher)
            .expect("sign v2");
    let mut trojan_att = PublishAttestation {
        name: "trojan".to_string(),
        semantic_blake3: att_v2.semantic_blake3,
        source_sha256: noesis::incremental::source_sha256_hex(HASH_V1_SRC),
        compiler_version: att_v2.compiler_version,
        zero_unsafe: true,
        eliminated_bcs: att_v2.eliminated_bcs,
        publisher_pubkey: *publisher.public_key(),
        signature: [0u8; 64],
    };
    let msg = trojan_att.canonical_signing_bytes();
    trojan_att.signature = publisher.sign(&msg);
    let trojan_cap = PublishedCapsule {
        attestation: trojan_att,
        noeb_v2_bytes: noeb_v2,
        source_noe: HASH_V1_SRC.to_string(),
        manifest_toml: None,
    };
    let err3 = client.publish(&trojan_cap).unwrap_err();
    assert!(
        matches!(err3, RegistryError::IntegrityMismatch(_)),
        "SLSA reproducible-build mismatch must be rejected, got {err3:?}"
    );
    assert_eq!(server.capsule_count(), 0);
}

#[test]
fn test_15_registry_client_rejects_1_byte_tampered_noeb_on_fetch() {
    let publisher = det_keypair(5);
    let trust = KeyTrustStore::new().with_trusted_key(*publisher.public_key(), "publisher");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start registry");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    let (att, _) = client
        .publish_signed_source("sum_u64", SUM_U64_SRC, None, &publisher)
        .expect("publish");

    // Simulate compromised mirror flipping 1 byte inside stored .noeb v2 capsule.
    assert!(server.tamper_stored_noeb_byte(&att.semantic_blake3, 40, 0x01));

    let err = client.fetch_capsule(&att.semantic_blake3).unwrap_err();
    assert!(
        matches!(err, RegistryError::IntegrityMismatch(_)),
        "client fetch must reject 1-byte tampered .noeb, got {err:?}"
    );
}

#[test]
fn test_16_registry_client_rejects_tampered_source_and_forged_sig_on_fetch() {
    let publisher = det_keypair(6);
    let trust = KeyTrustStore::new().with_trusted_key(*publisher.public_key(), "publisher");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start registry");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    let (att1, _) = client
        .publish_signed_source("mod_a", SUM_U64_SRC, None, &publisher)
        .expect("publish mod_a");
    let (att2, _) = client
        .publish_signed_source("mod_b", HASH_V1_SRC, None, &publisher)
        .expect("publish mod_b");

    // Tamper mod_a source by 1 comment line (keeps semantic hash identical, breaks SHA-256!).
    assert!(
        server.tamper_stored_source(&att1.semantic_blake3, format!("// tampered\n{SUM_U64_SRC}"))
    );
    let err_src = client.fetch_capsule(&att1.semantic_blake3).unwrap_err();
    assert!(
        matches!(err_src, RegistryError::IntegrityMismatch(_)),
        "client fetch must reject 1-byte tampered .noe source, got {err_src:?}"
    );

    // Flip 1 bit in mod_b Ed25519 signature served by mirror.
    assert!(server.tamper_stored_signature_byte(&att2.semantic_blake3, 5, 0x80));
    let err_sig = client.fetch_capsule(&att2.semantic_blake3).unwrap_err();
    assert!(
        matches!(err_sig, RegistryError::InvalidSignature(_)),
        "client fetch must reject forged Ed25519 signature, got {err_sig:?}"
    );
}

#[test]
fn test_17_registry_key_pinning_enforces_per_package_identity() {
    let alice = det_keypair(10);
    let bob = det_keypair(11);

    let server_trust = KeyTrustStore::new()
        .with_trusted_key(*alice.public_key(), "alice")
        .with_trusted_key(*bob.public_key(), "bob")
        .with_pinned_package("crypto_core", *alice.public_key());
    let server =
        SignedRegistryServer::start_loopback(0, server_trust.clone()).expect("start server");

    let mut client =
        RegistryClient::connect_loopback(server.port(), server_trust).expect("connect client");

    // Alice can publish pinned package `crypto_core`.
    let (alice_att, _) = client
        .publish_signed_source("crypto_core", HASH_V1_SRC, None, &alice)
        .expect("alice publish crypto_core");
    assert_eq!(alice_att.name, "crypto_core");

    // Bob (even though globally trusted!) is rejected for pinned `crypto_core`.
    let err_pin = client
        .publish_signed_source("crypto_core", HASH_V2_SRC, None, &bob)
        .unwrap_err();
    assert!(
        matches!(err_pin, RegistryError::PinMismatch { .. }),
        "expected PinMismatch for bob on crypto_core, got {err_pin:?}"
    );

    // Bob can publish unpinned package `helper_lib`.
    let (bob_att, _) = client
        .publish_signed_source("helper_lib", MID_CODEC_SRC, None, &bob)
        .expect("bob publish helper_lib");

    // Client-side pin check: a client pinning `helper_lib` strictly to Alice rejects Bob's capsule on fetch!
    let strict_client_trust = KeyTrustStore::new()
        .with_trusted_key(*alice.public_key(), "alice")
        .with_trusted_key(*bob.public_key(), "bob")
        .with_pinned_package("helper_lib", *alice.public_key());
    let mut strict_client = RegistryClient::connect_loopback(server.port(), strict_client_trust)
        .expect("strict client");
    let fetch_err = strict_client
        .fetch_capsule(&bob_att.semantic_blake3)
        .unwrap_err();
    assert!(
        matches!(fetch_err, RegistryError::PinMismatch { .. }),
        "strict client must enforce per-package key pin on fetch, got {fetch_err:?}"
    );
}

#[test]
fn test_18_registry_key_revocation_blocks_both_publish_and_fetch() {
    let alice = det_keypair(20);
    let trust = KeyTrustStore::new().with_trusted_key(*alice.public_key(), "alice");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start server");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    let (att1, _) = client
        .publish_signed_source("mod_v1", SUM_U64_SRC, None, &alice)
        .expect("publish before revocation");
    assert!(client.fetch_capsule(&att1.semantic_blake3).is_ok());

    // Revoke Alice's key dynamically on both server and client trust stores!
    server.revoke_key(*alice.public_key(), "signing key leaked in CI");
    client
        .trust_store_mut()
        .revoke_key(*alice.public_key(), "signing key leaked in CI");

    // New publishes by revoked key fail immediately (403 KeyRevoked).
    let pub_err = client
        .publish_signed_source("mod_v2", HASH_V1_SRC, None, &alice)
        .unwrap_err();
    assert!(
        matches!(pub_err, RegistryError::KeyRevoked { .. }),
        "expected KeyRevoked on publish, got {pub_err:?}"
    );

    // Fetching previously published capsules signed by revoked key is also rejected!
    let fetch_err = client.fetch_capsule(&att1.semantic_blake3).unwrap_err();
    assert!(
        matches!(fetch_err, RegistryError::KeyRevoked { .. }),
        "expected KeyRevoked on fetch, got {fetch_err:?}"
    );
}

#[test]
fn test_19_registry_rejects_unverifiable_source_and_missing_capsule_404() {
    let publisher = det_keypair(21);
    let trust = KeyTrustStore::new().with_trusted_key(*publisher.public_key(), "publisher");
    let server = SignedRegistryServer::start_loopback(0, trust.clone()).expect("start server");
    let mut client =
        RegistryClient::connect_loopback(server.port(), trust).expect("connect client");

    // Unproven bounds access fails verification before signing.
    let bad_src = "!N2\nfn oob %0:ro<u64> %1:usize -> u64\n  %2:u64 = ld %0 %1\n  ret %2\nend\n";
    let err = PublishAttestation::sign_verified_source("oob_pkg", bad_src, &publisher).unwrap_err();
    assert!(matches!(err, RegistryError::VerificationFailed(_)));

    // Missing BLAKE3 digest returns clean NotFound (404).
    let missing_hash = "a".repeat(64);
    let not_found = client.fetch_capsule(&missing_hash).unwrap_err();
    assert!(matches!(not_found, RegistryError::NotFound(_)));

    // Malformed JSON posted raw to /v1/publish returns clean 400 Bad Request.
    let raw_resp = client
        .raw_post_publish_json("{not valid json")
        .expect("send raw bad json");
    assert_eq!(raw_resp.status, 400);
}

// =============================================================================
// Section 3: Air-Gapped Offline `noesis vendor`
// =============================================================================

#[test]
fn test_20_vendor_workspace_from_live_registry_then_build_fully_offline_after_shutdown() {
    let tmp = TempDirGuard::new("vendor_airgap");
    let vendor_dir = tmp.path().join("vendor");
    let cache_dir = tmp.path().join("offline_cache");

    let upstream_pub = det_keypair(30);
    let vendor_signer = det_keypair(31);
    let trust = KeyTrustStore::new()
        .with_trusted_key(*upstream_pub.public_key(), "upstream-registry")
        .with_trusted_key(*vendor_signer.public_key(), "enterprise-vendor-ci");

    // 1. Start live loopback SignedRegistryServer and publish transitive dependency chain:
    //    app_root -> mid_codec -> leaf_hash
    let mut server =
        SignedRegistryServer::start_loopback(0, trust.clone()).expect("start registry");
    let mut reg_client =
        RegistryClient::connect_loopback(server.port(), trust.clone()).expect("connect client");

    let (leaf_att, _) = reg_client
        .publish_signed_source("leaf_hash", HASH_V1_SRC, None, &upstream_pub)
        .expect("publish leaf_hash");

    let mut mid_manifest = NoesisManifest::new("mid_codec");
    mid_manifest.dependencies.insert(
        "leaf_hash".to_string(),
        DependencySpec::by_hash(&leaf_att.semantic_blake3).with_registry(server.base_url()),
    );
    let (mid_att, _) = reg_client
        .publish_signed_source(
            "mid_codec",
            MID_CODEC_SRC,
            Some(&mid_manifest.to_toml_string()),
            &upstream_pub,
        )
        .expect("publish mid_codec");

    let mut root_manifest = NoesisManifest::new("enterprise_app");
    root_manifest.dependencies.insert(
        "mid_codec".to_string(),
        DependencySpec::by_hash(&mid_att.semantic_blake3).with_registry(server.base_url()),
    );
    let root_unit = PackageUnit::from_source(root_manifest, APP_ROOT_SRC, "path:enterprise_app");

    // 2. Resolve & vendor all transitive dependencies from live registry into `vendor/`.
    let reg_provider = RegistryPackageProvider::new(reg_client);
    // Pre-resolve once via provider so fetched publisher attestations are captured,
    // or resolve via vendor_workspace directly.
    let vendor_opts_pass1 =
        VendorOptions::new(&vendor_dir, vendor_signer.clone()).with_trust_store(trust.clone());
    let _ = vendor_workspace(&root_unit, &reg_provider, &vendor_opts_pass1)
        .expect("initial vendor fetch");
    let upstream_atts = reg_provider.fetched_attestations();
    assert_eq!(upstream_atts.len(), 2);

    // Re-export preserving original upstream publisher Ed25519 attestations verbatim!
    let vendor_opts = VendorOptions::new(&vendor_dir, vendor_signer)
        .with_attestations(upstream_atts)
        .with_trust_store(trust.clone());
    let report = vendor_workspace(&root_unit, &reg_provider, &vendor_opts)
        .expect("vendor_workspace with upstream attestations");
    assert_eq!(report.vendored_packages.len(), 2);
    assert!(report.manifest_path.is_file());
    assert!(report.lockfile_path.is_file());

    // 3. SHUT DOWN the registry server completely — true air-gap (ZERO network possible)!
    server.shutdown();

    // 4. Verify & compile completely offline in ResolutionMode::OfflineOnly!
    let offline = verify_vendored_offline(
        &root_unit,
        &vendor_dir,
        &trust,
        &obj_build_options(),
        Some(&cache_dir),
    )
    .expect("air-gapped offline build must succeed with registry shut down");

    assert_eq!(offline.mode, ResolutionMode::OfflineOnly);
    assert_eq!(offline.verified_packages, 2);
    assert_eq!(offline.compiled_artifacts.len(), 3); // leaf_hash + mid_codec + enterprise_app
    assert!(offline.all_zero_unsafe);
    assert!(offline.total_eliminated_bcs >= 3);
    for art in offline.compiled_artifacts.values() {
        assert!(art.object_bytes.starts_with(b"\x7fELF"));
        assert!(art.noeb_v2_bytes.starts_with(NOEB_V2_MAGIC));
    }
}

#[test]
fn test_21_vendor_export_is_bit_for_bit_deterministic() {
    let tmp = TempDirGuard::new("vendor_det");
    let vendor_a = tmp.path().join("vendor_a");
    let vendor_b = tmp.path().join("vendor_b");

    let mut mem = MemoryPackageRegistry::new();
    let h_math = mem
        .register_source("shared_math", SHARED_MATH_SRC)
        .expect("reg math");
    let h_hash = mem
        .register_source("hash_v1", HASH_V1_SRC)
        .expect("reg hash");

    let mut root_manifest = NoesisManifest::new("det_app");
    root_manifest
        .dependencies
        .insert("shared_math".into(), DependencySpec::by_hash(&h_math));
    root_manifest
        .dependencies
        .insert("hash_v1".into(), DependencySpec::by_hash(&h_hash));
    let root = PackageUnit::from_source(root_manifest, APP_ROOT_SRC, "path:det_app");

    let signer1 = det_keypair(40);
    let signer2 = det_keypair(40);

    let rep_a =
        vendor_workspace(&root, &mem, &VendorOptions::new(&vendor_a, signer1)).expect("vendor A");
    let rep_b =
        vendor_workspace(&root, &mem, &VendorOptions::new(&vendor_b, signer2)).expect("vendor B");

    assert_eq!(rep_a.manifest_blake3, rep_b.manifest_blake3);
    assert_eq!(rep_a.lock_digest, rep_b.lock_digest);
    assert_eq!(
        fs::read(&rep_a.manifest_path).unwrap(),
        fs::read(&rep_b.manifest_path).unwrap(),
        "vendor-manifest.json must be byte-for-byte deterministic"
    );
    assert_eq!(
        fs::read(&rep_a.lockfile_path).unwrap(),
        fs::read(&rep_b.lockfile_path).unwrap(),
        "vendor/noesis.lock must be byte-for-byte deterministic"
    );
    for rec in &rep_a.vendored_packages {
        for file in [
            "noesis.toml",
            "module.noe",
            "module.noeb",
            "attestation.json",
        ] {
            let bytes_a = fs::read(vendor_a.join(&rec.relative_dir).join(file)).unwrap();
            let bytes_b = fs::read(vendor_b.join(&rec.relative_dir).join(file)).unwrap();
            assert_eq!(
                bytes_a, bytes_b,
                "{}/{file} must be byte-identical",
                rec.relative_dir
            );
        }
    }
}

#[test]
fn test_22_vendor_offline_mode_rejects_unvendored_dependency_cleanly() {
    let tmp = TempDirGuard::new("vendor_unvendored");
    let vendor_dir = tmp.path().join("vendor");
    let signer = det_keypair(41);
    let trust = KeyTrustStore::new().with_trusted_key(*signer.public_key(), "vendor-ci");

    let mut mem = MemoryPackageRegistry::new();
    let h_hash = mem
        .register_source("hash_v1", HASH_V1_SRC)
        .expect("reg hash");

    let mut manifest = NoesisManifest::new("app");
    manifest
        .dependencies
        .insert("hash_v1".into(), DependencySpec::by_hash(&h_hash));
    let root = PackageUnit::from_source(manifest.clone(), APP_ROOT_SRC, "path:app");

    vendor_workspace(&root, &mem, &VendorOptions::new(&vendor_dir, signer)).expect("vendor");

    // Case A: add unvendored remote registry dependency -> OfflineOnly MUST fail cleanly!
    let mut manifest_unvendored_reg = manifest.clone();
    manifest_unvendored_reg.dependencies.insert(
        "evil_remote_dep".into(),
        DependencySpec::by_registry("https://registry.example.invalid"),
    );
    let root_bad_reg = PackageUnit::from_source(manifest_unvendored_reg, APP_ROOT_SRC, "path:app");
    let err_reg = verify_vendored_offline(
        &root_bad_reg,
        &vendor_dir,
        &trust,
        &llvm_ir_build_options(),
        None,
    )
    .unwrap_err();
    assert!(
        matches!(err_reg, VendorError::UnvendoredDependency { ref dependency, .. } if dependency == "evil_remote_dep"),
        "expected UnvendoredDependency for remote dep, got {err_reg:?}"
    );

    // Case B: add unvendored BLAKE3 hash dependency -> OfflineOnly MUST fail cleanly!
    let mut manifest_unvendored_hash = manifest;
    manifest_unvendored_hash.dependencies.insert(
        "missing_hash_dep".into(),
        DependencySpec::by_hash("f".repeat(64)),
    );
    let root_bad_hash =
        PackageUnit::from_source(manifest_unvendored_hash, APP_ROOT_SRC, "path:app");
    let err_hash = verify_vendored_offline(
        &root_bad_hash,
        &vendor_dir,
        &trust,
        &llvm_ir_build_options(),
        None,
    )
    .unwrap_err();
    assert!(
        matches!(err_hash, VendorError::UnvendoredDependency { ref dependency, .. } if dependency == "missing_hash_dep"),
        "expected UnvendoredDependency for hash dep, got {err_hash:?}"
    );
}

#[test]
fn test_23_vendor_offline_rejects_1_byte_tampered_manifest_lockfile_noeb_and_noe() {
    let tmp = TempDirGuard::new("vendor_tamper");
    let vendor_dir = tmp.path().join("vendor");
    let signer = det_keypair(42);
    let trust = KeyTrustStore::new().with_trusted_key(*signer.public_key(), "vendor-ci");

    let mut mem = MemoryPackageRegistry::new();
    let h_hash = mem
        .register_source("hash_v1", HASH_V1_SRC)
        .expect("reg hash");
    let mut manifest = NoesisManifest::new("app");
    manifest
        .dependencies
        .insert("hash_v1".into(), DependencySpec::by_hash(&h_hash));
    let root = PackageUnit::from_source(manifest, APP_ROOT_SRC, "path:app");

    let rep =
        vendor_workspace(&root, &mem, &VendorOptions::new(&vendor_dir, signer)).expect("vendor");
    let pkg_rel = &rep.vendored_packages[0].relative_dir;

    // 1. Tamper 1 byte in vendor-manifest.json (change root_name string char)
    let manifest_path = vendor_dir.join("vendor-manifest.json");
    let orig_manifest = fs::read_to_string(&manifest_path).unwrap();
    let tampered_manifest = orig_manifest.replacen("\"app\"", "\"apx\"", 1);
    fs::write(&manifest_path, &tampered_manifest).unwrap();
    let err1 = OfflineVendorProvider::load(&vendor_dir, &trust).unwrap_err();
    assert!(
        matches!(err1, VendorError::SignatureError(_)),
        "tampered vendor-manifest.json must fail Ed25519 signature, got {err1:?}"
    );
    fs::write(&manifest_path, &orig_manifest).unwrap();

    // 2. Tamper 1 byte in vendor/noesis.lock
    let lock_path = vendor_dir.join("noesis.lock");
    let orig_lock = fs::read_to_string(&lock_path).unwrap();
    let tampered_lock = orig_lock.replacen("version = \"0.1.0\"", "version = \"0.1.1\"", 1);
    fs::write(&lock_path, &tampered_lock).unwrap();
    let err2 = OfflineVendorProvider::load(&vendor_dir, &trust).unwrap_err();
    assert!(
        matches!(err2, VendorError::Lock(LockError::IntegrityMismatch { .. })),
        "tampered vendor/noesis.lock must fail BLAKE3 integrity, got {err2:?}"
    );
    fs::write(&lock_path, &orig_lock).unwrap();

    // 3. Flip 1 byte in vendored module.noeb
    let noeb_path = vendor_dir.join(pkg_rel).join("module.noeb");
    let orig_noeb = fs::read(&noeb_path).unwrap();
    let mut bad_noeb = orig_noeb.clone();
    let idx = bad_noeb.len() - 1;
    bad_noeb[idx] ^= 0x01;
    fs::write(&noeb_path, &bad_noeb).unwrap();
    let err3 = OfflineVendorProvider::load(&vendor_dir, &trust).unwrap_err();
    assert!(
        matches!(err3, VendorError::IntegrityMismatch(_)),
        "1-byte tampered module.noeb must fail integrity, got {err3:?}"
    );
    fs::write(&noeb_path, &orig_noeb).unwrap();

    // 4. Tamper 1 byte in vendored module.noe
    let noe_path = vendor_dir.join(pkg_rel).join("module.noe");
    let orig_noe = fs::read_to_string(&noe_path).unwrap();
    fs::write(&noe_path, format!("{orig_noe} ")).unwrap();
    let err4 = OfflineVendorProvider::load(&vendor_dir, &trust).unwrap_err();
    assert!(
        matches!(err4, VendorError::IntegrityMismatch(_)),
        "1-byte tampered module.noe must fail SHA-256 integrity, got {err4:?}"
    );
    fs::write(&noe_path, &orig_noe).unwrap();

    // Restored clean tree verifies cleanly again!
    assert!(OfflineVendorProvider::load(&vendor_dir, &trust).is_ok());
}

#[test]
fn test_24_vendor_offline_rejects_untrusted_or_revoked_keys() {
    let tmp = TempDirGuard::new("vendor_keys");
    let vendor_dir = tmp.path().join("vendor");
    let vendor_signer = det_keypair(50);
    let pkg_publisher = det_keypair(51);

    let mut mem = MemoryPackageRegistry::new();
    let h_hash = mem
        .register_source("hash_v1", HASH_V1_SRC)
        .expect("reg hash");
    let (pkg_att, _) =
        PublishAttestation::sign_verified_source("hash_v1", HASH_V1_SRC, &pkg_publisher)
            .expect("sign pkg");

    let mut manifest = NoesisManifest::new("app");
    manifest
        .dependencies
        .insert("hash_v1".into(), DependencySpec::by_hash(&h_hash));
    let root = PackageUnit::from_source(manifest, APP_ROOT_SRC, "path:app");

    let mut atts = BTreeMap::new();
    atts.insert(h_hash, pkg_att);
    let opts = VendorOptions::new(&vendor_dir, vendor_signer.clone()).with_attestations(atts);
    vendor_workspace(&root, &mem, &opts).expect("vendor");

    // Trust store missing vendor_signer -> rejected!
    let only_pub = KeyTrustStore::new().with_trusted_key(*pkg_publisher.public_key(), "pub");
    let err_vendor = OfflineVendorProvider::load(&vendor_dir, &only_pub).unwrap_err();
    assert!(matches!(err_vendor, VendorError::SignatureError(_)));

    // Trust store with pkg_publisher revoked -> rejected!
    let mut revoked_pub = KeyTrustStore::new()
        .with_trusted_key(*vendor_signer.public_key(), "vendor")
        .with_trusted_key(*pkg_publisher.public_key(), "pub");
    revoked_pub.revoke_key(
        *pkg_publisher.public_key(),
        "compromised upstream publisher",
    );
    let err_revoked = OfflineVendorProvider::load(&vendor_dir, &revoked_pub).unwrap_err();
    assert!(matches!(err_revoked, VendorError::SignatureError(_)));

    // Trust store trusting both -> succeeds!
    let good_trust = KeyTrustStore::new()
        .with_trusted_key(*vendor_signer.public_key(), "vendor")
        .with_trusted_key(*pkg_publisher.public_key(), "pub");
    assert!(OfflineVendorProvider::load(&vendor_dir, &good_trust).is_ok());
}

#[test]
fn test_25_vendor_multi_version_coexistence_and_diamond_dedup_offline() {
    let tmp = TempDirGuard::new("vendor_multiver");
    let vendor_dir = tmp.path().join("vendor");
    let signer = det_keypair(60);
    let trust = KeyTrustStore::new().with_trusted_key(*signer.public_key(), "vendor");

    // Build diamond + multi-version DAG:
    //   root -> alpha (depends on hash_util v1 + shared_math)
    //   root -> beta  (depends on hash_util v2 + shared_math)
    let mut mem = MemoryPackageRegistry::new();
    let h_shared = mem
        .register_source("shared_math", SHARED_MATH_SRC)
        .expect("reg shared_math");
    let h_hash_v1 = mem
        .register_source("hash_util", HASH_V1_SRC)
        .expect("reg hash v1");
    let h_hash_v2 = mem
        .register_source("hash_util", HASH_V2_SRC)
        .expect("reg hash v2");
    assert_ne!(h_hash_v1, h_hash_v2);

    let mut alpha_m = NoesisManifest::new("alpha");
    alpha_m
        .dependencies
        .insert("hash_util".into(), DependencySpec::by_hash(&h_hash_v1));
    alpha_m
        .dependencies
        .insert("shared_math".into(), DependencySpec::by_hash(&h_shared));
    let h_alpha = mem
        .register_unit(PackageUnit::from_source(alpha_m, SUM_U64_SRC, "mem:alpha"))
        .expect("reg alpha");

    let mut beta_m = NoesisManifest::new("beta");
    beta_m
        .dependencies
        .insert("hash_util".into(), DependencySpec::by_hash(&h_hash_v2));
    beta_m
        .dependencies
        .insert("shared_math".into(), DependencySpec::by_hash(&h_shared));
    let h_beta = mem
        .register_unit(PackageUnit::from_source(beta_m, MID_CODEC_SRC, "mem:beta"))
        .expect("reg beta");

    let mut root_m = NoesisManifest::new("multi_ver_app");
    root_m
        .dependencies
        .insert("alpha".into(), DependencySpec::by_hash(&h_alpha));
    root_m
        .dependencies
        .insert("beta".into(), DependencySpec::by_hash(&h_beta));
    let root = PackageUnit::from_source(root_m, APP_ROOT_SRC, "path:multi_ver_app");

    let rep = vendor_workspace(&root, &mem, &VendorOptions::new(&vendor_dir, signer))
        .expect("vendor multi-version DAG");
    // 5 transitive deps: shared_math (deduped!), hash_util v1, hash_util v2, alpha, beta!
    assert_eq!(rep.vendored_packages.len(), 5);
    let hash_util_dirs: Vec<&str> = rep
        .vendored_packages
        .iter()
        .filter(|p| p.name == "hash_util")
        .map(|p| p.relative_dir.as_str())
        .collect();
    assert_eq!(hash_util_dirs.len(), 2);
    assert_ne!(hash_util_dirs[0], hash_util_dirs[1]);

    // Compile all 6 nodes (5 vendored deps + root) completely offline with zero collisions!
    let offline =
        verify_vendored_offline(&root, &vendor_dir, &trust, &llvm_ir_build_options(), None)
            .expect("offline multi-version compile");
    assert_eq!(offline.verified_packages, 5);
    assert_eq!(offline.compiled_artifacts.len(), 6);
    assert_eq!(offline.lockfile.multi_version_packages().len(), 1);
    assert!(offline.all_zero_unsafe);
}

#[test]
fn test_26_vendor_workspace_dir_offline_succeeds_after_deleting_original_deps() {
    let tmp = TempDirGuard::new("vendor_fs_airgap");
    let ws_dir = tmp.path().join("workspace");
    let deps_dir = tmp.path().join("external_deps");
    let vendor_dir = ws_dir.join("vendor");
    fs::create_dir_all(ws_dir.join("src")).unwrap();
    fs::create_dir_all(deps_dir.join("lib_a/src")).unwrap();
    fs::create_dir_all(deps_dir.join("lib_b/src")).unwrap();

    // Write lib_b (leaf)
    let lib_b_manifest = NoesisManifest::new("lib_b");
    fs::write(
        deps_dir.join("lib_b/noesis.toml"),
        lib_b_manifest.to_toml_string(),
    )
    .unwrap();
    fs::write(deps_dir.join("lib_b/src/lib.noe"), HASH_V1_SRC).unwrap();
    let lib_b_hash = semantic_hash_n2_source(HASH_V1_SRC).unwrap();

    // Write lib_a depending on lib_b
    let mut lib_a_manifest = NoesisManifest::new("lib_a");
    lib_a_manifest.dependencies.insert(
        "lib_b".into(),
        DependencySpec::by_path("../external_deps/lib_b").with_blake3(&lib_b_hash),
    );
    fs::write(
        deps_dir.join("lib_a/noesis.toml"),
        lib_a_manifest.to_toml_string(),
    )
    .unwrap();
    fs::write(deps_dir.join("lib_a/src/lib.noe"), MID_CODEC_SRC).unwrap();

    // Write workspace root depending on lib_a + embedded `core` stdlib module!
    let mut root_manifest = NoesisManifest::new("airgap_ws");
    root_manifest.dependencies.insert(
        "lib_a".into(),
        DependencySpec::by_path("../external_deps/lib_a"),
    );
    root_manifest
        .dependencies
        .insert("blake3".into(), DependencySpec::by_registry("core"));
    fs::write(ws_dir.join("noesis.toml"), root_manifest.to_toml_string()).unwrap();
    fs::write(ws_dir.join("src/lib.noe"), APP_ROOT_SRC).unwrap();

    let signer = det_keypair(70);
    let trust = KeyTrustStore::new().with_trusted_key(*signer.public_key(), "airgap-ci");
    let fs_provider = FsPackageProvider::new(&ws_dir);

    let rep = vendor_workspace_dir(
        &ws_dir,
        &fs_provider,
        &VendorOptions::new(&vendor_dir, signer),
    )
    .expect("vendor_workspace_dir");
    // Vendors lib_a, lib_b, AND the `core:hash` stdlib module into vendor/!
    assert_eq!(rep.vendored_packages.len(), 3);
    assert_eq!(
        blake3_bytes_hex(&fs::read(&rep.manifest_path).unwrap()),
        rep.manifest_blake3
    );

    // DELETE original external_deps directory completely from filesystem!
    fs::remove_dir_all(&deps_dir).unwrap();
    assert!(!deps_dir.exists());

    // Offline build succeeds with ZERO external paths and ZERO network access!
    let offline = verify_vendored_workspace_dir_offline(
        &ws_dir,
        &vendor_dir,
        &trust,
        &obj_build_options(),
        None,
    )
    .expect("verify_vendored_workspace_dir_offline");

    assert_eq!(offline.mode, ResolutionMode::OfflineOnly);
    assert_eq!(offline.verified_packages, 3);
    assert_eq!(offline.compiled_artifacts.len(), 4);
    assert!(offline.all_zero_unsafe);
}
