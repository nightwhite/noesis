//! Narrow integration tests for persistent LLVM executable provenance, not the native backend.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use noesis::lockpkg::{
    ArtifactKey, CachedArtifact, ContentCache, InMemoryRemoteCache, RemoteCacheEnvelope,
};
use noesis::nir::{
    compile_nir_llvm, encode_noeb_v2, lower_n2_module, CrateType, LlvmBuildOptions, TargetTriple,
};
use noesis::sys::{parse_sys_noe, verify_sys_module};
use std::os::unix::fs::PermissionsExt;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const SOURCE: &str = "!N2\nfn main -> i64\n  %0:i64 = const 17\n  ret %0\nend\n";

struct Temp(PathBuf);
impl Temp {
    fn new(label: &str) -> Self {
        let path = env::temp_dir().join(format!("noesis_m13_cache_{label}_{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn legacy_executable_entry_not_reused() {
    let tmp = Temp::new("legacy");
    let ast = parse_sys_noe(SOURCE).unwrap();
    verify_sys_module(&ast).unwrap();
    let nir = lower_n2_module(&ast).unwrap();
    let opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
    let key = ArtifactKey::from_build_options(nir.structural_hash_hex(), &opts);
    let path = tmp.0.join("legacy-bin");
    let out = compile_nir_llvm(&nir, &opts, &path).unwrap();
    let legacy = CachedArtifact::new(
        &key,
        out.compiler,
        encode_noeb_v2(&nir),
        out.llvm_ir,
        fs::read(path).unwrap(),
    );
    let remote = InMemoryRemoteCache::new();
    remote.put_raw(&legacy.cache_key, RemoteCacheEnvelope::encode(&legacy));
    let mut local = ContentCache::new(tmp.0.join("local")).unwrap();
    local.put(&legacy).unwrap();
    let local_result = local.compile_nir_cached(&nir, &opts, None).unwrap();
    let mut client = ContentCache::new(tmp.0.join("client"))
        .unwrap()
        .with_remote(remote.clone());
    let remote_result = client.compile_nir_cached(&nir, &opts, None).unwrap();
    assert!(
        !local_result.hit && !remote_result.hit,
        "accepted legacy local={} remote={}",
        local_result.hit,
        remote_result.hit
    );
    assert_ne!(local_result.artifact.cache_key, legacy.cache_key);
    assert_eq!(
        remote_result.artifact.cache_key,
        local_result.artifact.cache_key
    );
    let mut peer = ContentCache::new(tmp.0.join("peer"))
        .unwrap()
        .with_remote(remote);
    let warm = peer.compile_nir_cached(&nir, &opts, None).unwrap();
    assert!(warm.hit && warm.from_remote);
}

fn path_tool(name: &str) -> PathBuf {
    env::split_paths(&env::var_os("PATH").unwrap())
        .map(|p| p.join(name))
        .find(|p| p.is_file())
        .unwrap()
        .canonicalize()
        .unwrap()
}
fn wrapper(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn executable_provenance_separates_inputs() {
    let tmp = Temp::new("inputs");
    let dir = &tmp.0;
    let clang = path_tool(&noesis::nir::llvm::detect_llvm_clang().unwrap());
    let ld = path_tool("ld");
    let driver = dir.join("clang-18");
    let linker = dir.join("selected-ld");
    let driver_body = "#!/bin/sh\nexec \"$TEST_CLANG\" \"$@\" \"--ld-path=$TEST_LD\" \"-Wl,-z,$TEST_BIND\" \"-march=$TEST_CPU\"\n";
    let linker_body = "#!/bin/sh\nexec \"$REAL_LD\" \"$@\"\n";
    wrapper(&driver, driver_body);
    wrapper(&linker, linker_body);
    fs::write(dir.join("probe.noe"), SOURCE).unwrap();
    let mut paths = vec![dir.clone()];
    paths.extend(env::split_paths(&env::var_os("PATH").unwrap()));
    let path = env::join_paths(paths).unwrap();
    let run = |bind: &str, cpu: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_noesis"))
            .current_dir(dir)
            .args([
                "build",
                "probe.noe",
                "--backend",
                "llvm",
                "--crate-type",
                "bin",
                "--cache-dir",
                "cache",
                "-o",
                "out",
            ])
            .env("PATH", &path)
            .env("TMPDIR", dir)
            .env("TEST_CLANG", &clang)
            .env("TEST_LD", &linker)
            .env("REAL_LD", &ld)
            .env("TEST_BIND", bind)
            .env("TEST_CPU", cpu)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            Command::new(dir.join("out")).status().unwrap().code(),
            Some(17)
        );
        String::from_utf8(out.stdout)
            .unwrap()
            .split("cache=")
            .nth(1)
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .to_string()
    };
    let mut reports = vec![run("lazy", "x86-64"), run("lazy", "x86-64")];
    wrapper(&driver, &format!("{driver_body}# replacement driver\n"));
    reports.push(run("lazy", "x86-64"));
    wrapper(&linker, &format!("{linker_body}# replacement linker\n"));
    reports.push(run("lazy", "x86-64"));
    reports.push(run("now", "x86-64"));
    reports.push(run("now", "x86-64-v2"));
    reports.push(run("now", "x86-64-v2"));
    assert_eq!(
        reports,
        ["miss", "hit", "miss", "miss", "miss", "miss", "hit"]
    );
    assert!(
        !dir.join("noesis_rt_cache").exists(),
        "no externs: runtime not an input"
    );
    let missing = Command::new(env!("CARGO_BIN_EXE_noesis"))
        .current_dir(dir)
        .args([
            "build",
            "probe.noe",
            "--backend",
            "llvm",
            "--crate-type",
            "bin",
            "--cache-dir",
            "cache",
            "-o",
            "unresolved",
        ])
        .env("PATH", dir.join("missing-toolchain"))
        .output()
        .unwrap();
    assert!(
        !missing.status.success(),
        "unresolved recipe silently returned a warm executable"
    );
    assert!(String::from_utf8_lossy(&missing.stderr).contains("Clang driver"));
    assert!(!dir.join("unresolved").exists());
}

#[test]
fn runtime_object_uses_actual_c_compilation_recipe() {
    let tmp = Temp::new("runtime");
    let dir = &tmp.0;
    let clang = path_tool(&noesis::nir::llvm::detect_llvm_clang().unwrap());
    // Augment only the test driver's C invocation; both Noesis package and NIR stay constant.
    fs::write(
        dir.join("marker.h"),
        "long long noesis_m13_runtime_marker(void) { return M13_MARK; }\n",
    )
    .unwrap();
    wrapper(&dir.join("clang-18"), "#!/bin/sh\ncase \" $* \" in *' -x c '*) exec \"$TEST_CLANG\" \"$@\" -include marker.h \"-DM13_MARK=$TEST_MARKER\";; *) exec \"$TEST_CLANG\" \"$@\";; esac\n");
    fs::write(
        dir.join("probe.noe"),
        include_str!("fixtures/m13_artifact_cache/probe.noe"),
    )
    .unwrap();
    let mut paths = vec![dir.clone()];
    paths.extend(env::split_paths(&env::var_os("PATH").unwrap()));
    let path = env::join_paths(paths).unwrap();
    let run = |marker: &str, skip_final: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_noesis"));
        cmd.current_dir(dir)
            .env("PATH", &path)
            .env("TMPDIR", dir)
            .env("TEST_CLANG", &clang)
            .env("TEST_MARKER", marker)
            .args([
                "build",
                "probe.noe",
                "--backend",
                "llvm",
                "--crate-type",
                "bin",
                "--cache-dir",
                "cache",
                "-o",
                "out",
            ]);
        if skip_final {
            cmd.arg("--no-cache");
        }
        let build = cmd.output().unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let log = String::from_utf8(build.stdout).unwrap();
        let label = log
            .split("cache=")
            .nth(1)
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .to_owned();
        (
            label,
            Command::new(dir.join("out"))
                .status()
                .unwrap()
                .code()
                .unwrap(),
        )
    };
    let got = [
        run("17", false),
        run("17", false),
        run("29", true),
        run("29", false),
        run("29", false),
    ];
    assert_eq!(
        got,
        [
            ("miss".into(), 17),
            ("hit".into(), 17),
            ("off".into(), 29),
            ("miss".into(), 29),
            ("hit".into(), 29)
        ]
    );
}

#[test]
fn executable_query_honors_effective_optimizer_options() {
    use noesis::incremental::QueryDb;
    let tmp = Temp::new("optimizer");
    let mut db = QueryDb::with_disk_cache(&tmp.0).unwrap();
    let source = "!N2\nfn main -> i64\n  %0:i64 = const 17\n  %1:i64 = add %0 92\n  ret %0\nend\n";
    db.set_module_source("probe", source);
    let mut opts = LlvmBuildOptions::for_target(TargetTriple::X86_64Linux, CrateType::Bin);
    // Make a dead instruction visible when DCE is toggled, without changing NIR.
    opts.opt_config.enable_egraph = false;
    opts.opt_config.enable_dce = false;
    db.set_build_options(opts.clone());
    let a = db.compile_obj("probe").unwrap();
    opts.opt_config.enable_dce = true;
    db.set_build_options(opts);
    let b = db.compile_obj("probe").unwrap();
    assert_eq!(a.semantic_hash, b.semantic_hash);
    assert_ne!(a.llvm_ir, b.llvm_ir, "ignored effective optimizer change");
    assert_ne!(a.cache_key, b.cache_key);
}
