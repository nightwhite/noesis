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
    assert_eq!(
        Some(out.compiler.as_str()),
        Path::new(&out.compiler)
            .file_name()
            .and_then(|p| p.to_str())
    );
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
    assert_eq!(
        Some(local_result.artifact.compiler.as_str()),
        Path::new(&legacy.compiler)
            .file_name()
            .and_then(|p| p.to_str())
    );
    assert_eq!(
        remote_result.artifact.compiler,
        local_result.artifact.compiler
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
    // Raw maintenance must work without reconstructing a provenance-rich key.
    let exact = &local_result.artifact.cache_key;
    assert_eq!(
        local.get_by_cache_key(exact).unwrap(),
        Some(local_result.artifact.clone())
    );
    assert_eq!(local.get(&key).unwrap(), Some(legacy.clone()));
    assert!(local.evict_by_cache_key(exact).unwrap());
    assert!(local.get_by_cache_key(exact).unwrap().is_none());
    assert!(local.evict(&key).unwrap());
    assert!(local.get(&key).unwrap().is_none());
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
    // Only the contents at the existing -include path change, not args or tool bytes.
    fs::write(
        dir.join("marker.h"),
        "long long noesis_m13_runtime_marker(void) { return M13_MARK + 12; }\n",
    )
    .unwrap();
    let header = [run("17", false), run("17", false), run("17", true)];
    assert_eq!(
        header,
        [("miss".into(), 29), ("hit".into(), 29), ("off".into(), 29)]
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

#[test]
fn linker_runpath_environment_changes_executable() {
    let tmp = Temp::new("runpath");
    let dir = &tmp.0;
    fs::write(dir.join("probe.noe"), SOURCE).unwrap();
    let clang = path_tool(&noesis::nir::llvm::detect_llvm_clang().unwrap());
    let ld = path_tool("ld.bfd");
    wrapper(
        &dir.join("clang-18"),
        "#!/bin/sh\nexec \"$TEST_CLANG\" \"$@\" \"--ld-path=$TEST_LD\"\n",
    );
    let mut paths = vec![dir.clone()];
    paths.extend(env::split_paths(&env::var_os("PATH").unwrap()));
    let path = env::join_paths(paths).unwrap();
    let run = |runpath: Option<&str>, off: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_noesis"));
        cmd.current_dir(dir)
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
            .env("TEST_CLANG", &clang)
            .env("TEST_LD", &ld)
            .env_remove("LD_RUN_PATH");
        if let Some(v) = runpath {
            cmd.env("LD_RUN_PATH", v);
        }
        if off {
            cmd.arg("--no-cache");
        }
        let result = cmd.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let key = String::from_utf8(result.stdout)
            .unwrap()
            .split("cache=")
            .nth(1)
            .unwrap()
            .split(',')
            .next()
            .unwrap()
            .to_owned();
        let dynamic = Command::new("readelf")
            .current_dir(dir)
            .args(["-d", "out"])
            .output()
            .unwrap();
        assert!(dynamic.status.success());
        let runpath = String::from_utf8(dynamic.stdout)
            .unwrap()
            .lines()
            .find(|s| s.contains("(RUNPATH)") || s.contains("(RPATH)"))
            .and_then(|l| l.split_once('[')?.1.strip_suffix(']'))
            .map(str::to_owned);
        (key, runpath)
    };
    let plain_driver = fs::read_to_string(dir.join("clang-18")).unwrap();
    wrapper(
        &dir.join("clang-18"),
        &plain_driver.replace(
            " \"--ld-path=",
            " -Wl,-rpath,noesis-executable-output \"--ld-path=",
        ),
    );
    let literal = run(None, true);
    assert_eq!(
        literal,
        ("off".into(), Some("noesis-executable-output".into())),
        "literal linker argument was replaced as an output slot"
    );
    wrapper(&dir.join("clang-18"), &plain_driver);
    let a = "noesis-executable-output";
    let b = "/noesis-fixture/b";
    let actual = [
        run(Some(a), false),
        run(Some(a), false),
        run(Some(b), false),
        run(Some(b), false),
        run(Some(b), true),
        run(None, false),
        run(Some(""), false),
        run(Some(""), false),
    ];
    let expected = [
        ("miss", Some(a)),
        ("hit", Some(a)),
        ("miss", Some(b)),
        ("hit", Some(b)),
        ("off", Some(b)),
        ("miss", None),
        ("miss", Some("")),
        ("hit", Some("")),
    ];
    let got: Vec<_> = actual
        .iter()
        .map(|(k, p)| (k.as_str(), p.as_deref()))
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn explicit_link_input_changes_and_script_fails_closed() {
    let tmp = Temp::new("obj");
    let dir = &tmp.0;
    let clang = path_tool(&noesis::nir::llvm::detect_llvm_clang().unwrap());
    let driver = dir.join("clang-18");
    wrapper(&driver,"#!/bin/sh\ncase \" $* \" in *' -x ir '*) if [ -n \"$TEST_SCRIPT\" ]; then set -- \"$@\" -Wl,-T,script.ld; fi; exec \"$TEST_CLANG\" \"$@\" -Xlinker marker.o;; *) exec \"$TEST_CLANG\" \"$@\";; esac\n");
    fs::write(
        dir.join("probe.noe"),
        include_str!("fixtures/m13_artifact_cache/probe.noe")
            .replace("noesis_m13_runtime_marker", "noesis_m13_object_marker"),
    )
    .unwrap();
    fs::write(
        dir.join("script.ld"),
        "SECTIONS { .m13 : { *(.m13) } } INSERT AFTER .text;\n",
    )
    .unwrap();
    let mut paths = vec![dir.clone()];
    paths.extend(env::split_paths(&env::var_os("PATH").unwrap()));
    let path = env::join_paths(paths).unwrap();
    let cc = |v: i32| {
        fs::write(
            dir.join("marker.c"),
            format!("long long noesis_m13_object_marker(void) {{ return {v}; }}\n"),
        )
        .unwrap();
        assert!(Command::new(&clang)
            .current_dir(dir)
            .args(["-c", "marker.c", "-o", "marker.o"])
            .status()
            .unwrap()
            .success());
    };
    let cli = |script: bool| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_noesis"));
        c.current_dir(dir)
            .env("PATH", &path)
            .env("TEST_CLANG", &clang)
            .env("TMPDIR", dir)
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
        if script {
            c.env("TEST_SCRIPT", "1");
        } else {
            c.env_remove("TEST_SCRIPT");
        }
        c.output().unwrap()
    };
    let run = || {
        let out = cli(false);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let log = String::from_utf8(out.stdout).unwrap();
        let hit = log.contains("cache=hit");
        (
            hit,
            Command::new(dir.join("out"))
                .status()
                .unwrap()
                .code()
                .unwrap(),
        )
    };
    cc(17);
    let a = [run(), run()];
    cc(29);
    let b = [run(), run()];
    assert_eq!(
        (a, b),
        ([(false, 17), (true, 17)], [(false, 29), (true, 29)])
    );
    let result = cli(true);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("linker argument"));
    let body = fs::read_to_string(&driver).unwrap();
    wrapper(
        &driver,
        &body.replace("-Xlinker marker.o", "-L. -l:marker.o"),
    );
    cc(17);
    let named_a = cli(false);
    cc(29);
    let named_b = cli(false);
    fs::remove_file(dir.join("marker.o")).unwrap();
    let missing = cli(false);
    for out in [named_a, named_b, missing] {
        assert!(
            !out.status.success(),
            "explicit project library/search recipe accepted"
        );
        assert!(String::from_utf8_lossy(&out.stderr).contains("library"));
    }
}

#[test]
fn memory_only_query_revalidates_without_relinking_unchanged_recipe() {
    use noesis::incremental::QueryDb;
    let mut db = QueryDb::new().with_build_options(LlvmBuildOptions::for_target(
        TargetTriple::X86_64Linux,
        CrateType::Bin,
    ));
    db.set_module_source("probe", SOURCE);
    let first = db.compile_obj("probe").unwrap();
    let second = db.compile_obj("probe").unwrap();
    assert_eq!(first.cache_key, second.cache_key);
    assert_eq!(
        db.llvm_compile_count(),
        1,
        "unchanged recipe was linked twice"
    );
}

#[test]
fn equivalent_platform_library_directory_alias_is_not_a_custom_search_path() {
    use std::os::unix::fs::symlink;

    let tmp = Temp::new("libalias");
    let dir = &tmp.0;
    let detected = noesis::nir::llvm::detect_llvm_clang().unwrap();
    let clang = path_tool(&detected);
    let query = Command::new(&clang)
        .args(["--target=x86_64-pc-linux-gnu", "-print-search-dirs"])
        .env_remove("LIBRARY_PATH")
        .output()
        .unwrap();
    assert!(query.status.success());
    let report = String::from_utf8(query.stdout).unwrap();
    let default_dirs: Vec<_> = env::split_paths(
        report
            .lines()
            .find_map(|line| line.strip_prefix("libraries: ="))
            .unwrap(),
    )
    .filter(|p| p.is_absolute())
    .collect();
    // Report both the selected driver's effective link paths and the resolved
    // front-end's platform defaults: aliases can differ by installation spelling.
    let trace = Command::new(&detected)
        .args([
            "--target=x86_64-pc-linux-gnu",
            "-###",
            "-x",
            "ir",
            "-",
            "-o",
            "noesis-executable-output",
        ])
        .output()
        .unwrap();
    assert!(trace.status.success());
    println!("resolved frontend: {}", clang.display());
    for path in &default_dirs {
        println!(
            "frontend default {} -> {:?}",
            path.display(),
            path.canonicalize()
        );
    }
    for arg in String::from_utf8(trace.stderr).unwrap().split_whitespace() {
        if let Some(path) = arg.strip_prefix("\"-L").and_then(|s| s.strip_suffix('"')) {
            println!(
                "driver library {} -> {:?}",
                path,
                Path::new(path).canonicalize()
            );
        }
    }
    let platform_dir = default_dirs
        .iter()
        .find_map(|p| p.canonicalize().ok().filter(|p| p.is_dir()))
        .unwrap();
    let alias = dir.join("library-alias");
    symlink(&platform_dir, &alias).unwrap();
    wrapper(
        &dir.join("clang-18"),
        "#!/bin/sh\nexec \"$TEST_CLANG\" \"$@\" \"-L$TEST_LIBRARY_DIR\"\n",
    );
    fs::write(dir.join("probe.noe"), SOURCE).unwrap();
    let mut paths = vec![dir.clone()];
    paths.extend(env::split_paths(&env::var_os("PATH").unwrap()));
    let path = env::join_paths(paths).unwrap();
    let build = || {
        Command::new(env!("CARGO_BIN_EXE_noesis"))
            .current_dir(dir)
            .env("PATH", &path)
            .env("TEST_CLANG", &clang)
            .env("TEST_LIBRARY_DIR", &alias)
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
            .output()
            .unwrap()
    };
    for expected in ["cache=miss", "cache=hit"] {
        let result = build();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(String::from_utf8_lossy(&result.stdout).contains(expected));
        assert_eq!(
            Command::new(dir.join("out")).status().unwrap().code(),
            Some(17)
        );
    }
    // The spelling is still identical, but retargeting to another allowed
    // physical directory must rekey (not merely pass the allowlist).
    let other = default_dirs
        .iter()
        .find_map(|p| {
            p.canonicalize()
                .ok()
                .filter(|p| p.is_dir() && *p != platform_dir)
        })
        .expect("Linux clang has multiple platform library directories");
    fs::remove_file(&alias).unwrap();
    symlink(other, &alias).unwrap();
    let changed = build();
    assert!(
        changed.status.success(),
        "{}",
        String::from_utf8_lossy(&changed.stderr)
    );
    assert!(String::from_utf8_lossy(&changed.stdout).contains("cache=miss"));

    fs::remove_file(&alias).unwrap();
    symlink(dir, &alias).unwrap();
    let rejected = build();
    assert!(
        !rejected.status.success(),
        "retargeted library alias was accepted"
    );
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("library search directory"));
}
