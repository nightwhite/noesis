use super::super::lock::ProfileSpec;
use super::*;
use std::os::unix::fs::symlink;
use std::process::Command;

fn controls(worker: &os::Worker, base: &Path) -> io::Result<()> {
    worker.check()?;
    let d = Scratch::new(base)?;
    let decoy = d.0.join("decoy");
    let status = Command::new("/usr/bin/cc")
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("LC_ALL", "C")
        .args(["-static", "-O2", "-Wl,--build-id=none", "-o"])
        .arg(&decoy)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/nir/llvm/sealed/runner/probe.c"
        ))
        .status()?;
    assert!(status.success());
    let tool = sealed_file(&d, "probe", &contents(&decoy)?, true)?;
    let host = d.0.join("host-cwd-marker");
    let link = d.0.join("host-link");
    fs::write(&host, b"S")?;
    symlink(&host, &link)?;
    assert_eq!(fs::read(&host)?, b"S"); // these ambient controls exist before isolation
    assert_eq!(fs::read_link(&link)?, host);
    let input = File::open(&host)?;
    let decoy = File::open(&decoy)?;
    let unrelated = d.0.join("unrelated-fd");
    fs::write(&unrelated, b"unrelated")?;
    let unrelated = File::open(unrelated)?;
    // Deliberately inherit an unrelated non-CLOEXEC fd. The probe checks its
    // absence after exec rather than relying on Rust's usual CLOEXEC default.
    let extra = unsafe { os::fcntl(unrelated.as_raw_fd(), 0, 80) };
    assert!((80..256).contains(&extra));
    let _extra = unsafe { File::from_raw_fd(extra) };
    let rc = stage(
        worker,
        &d.0,
        Invocation {
            exe: &tool,
            stdin: &input,
            bindings: vec![("input", &input), ("decoy", &decoy)],
            args: vec!["probe", host.to_str().unwrap(), link.to_str().unwrap()],
            writable: true,
        },
    )?
    .0;
    assert_eq!(rc, 17, "closed view probe returned {rc}");
    Ok(())
}

#[test]
#[ignore = "real positive qualification; unsupported is failure"]
fn qualification_controls() {
    reexec_worker(
        "nir::llvm::sealed::runner::tests::worker_controls",
        "SEALED_PROVIDER_CONTROLS_PASS",
        &["NOESIS_SEALED_SCRATCH"],
    );
}
#[test]
#[ignore = "private reexec target; direct host invocation rejected"]
fn worker_controls() {
    let worker =
        os::Worker::enter().expect("fresh private worker mount+network namespaces required");
    let base = std::env::var_os("NOESIS_SEALED_SCRATCH").expect("NOESIS_SEALED_SCRATCH");
    let abi = landlock_abi().expect("reviewed Landlock ABI required");
    controls(&worker, Path::new(&base))
        .expect("required positive private-root/FD/network controls");
    eprintln!("SEALED_PROVIDER_CONTROLS_PASS Landlock ABI={abi}; static probe exit=17");
}

#[test]
fn rejects_non_elf_before_starting_any_child() {
    assert!(
        static_elf(&File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap())
            .is_err()
    );
}

#[test]
#[ignore = "requires positively qualified unprivileged Linux x64/fs-verity SDK"]
fn qualification_tools() {
    reexec_worker(
        "nir::llvm::sealed::runner::tests::worker_tools",
        "SEALED_PROVIDER_TOOLS_PASS",
        &[
            "NOESIS_SEALED_SCRATCH",
            "NOESIS_SEALED_PROFILE",
            "NOESIS_SEALED_IR17",
            "NOESIS_SEALED_IR29",
        ],
    );
}
fn reexec_worker(test: &str, receipt: &str, envs: &[&str]) {
    landlock_abi().expect("reviewed Landlock ABI required");
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "--ignored",
        "--exact",
        test,
        "--test-threads=1",
        "--nocapture",
    ])
    .current_dir("/")
    .env_clear()
    .env("PATH", "/usr/bin:/bin")
    .env("LC_ALL", "C");
    for name in envs {
        cmd.env(
            name,
            std::env::var_os(name).unwrap_or_else(|| panic!("missing {name}")),
        );
    }
    let out = os::launch_worker(&mut cmd)
        .expect("start trusted worker as private non-root operator mapping");
    let report = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success()
            && report.contains("1 passed; 0 failed")
            && report.lines().any(|l| l.starts_with(receipt)),
        "trusted worker failed or did not execute the named gate: {report}"
    );
    eprint!("{report}");
}
#[test]
#[ignore = "private reexec target; direct host invocation rejected"]
fn worker_tools() {
    let worker =
        os::Worker::enter().expect("fresh private worker mount+network namespaces required");
    let var = |name| std::env::var(name).unwrap_or_else(|_| panic!("missing {name}"));
    let roles = Selection::open(
        &worker,
        &ProfileSpec::parse(&var("NOESIS_SEALED_PROFILE")).unwrap(),
    )
    .unwrap();
    let base = PathBuf::from(var("NOESIS_SEALED_SCRATCH"));
    let a = contents(Path::new(&var("NOESIS_SEALED_IR17"))).unwrap();
    let b = contents(Path::new(&var("NOESIS_SEALED_IR29"))).unwrap();
    check_fixture_ir(SOURCE_A, &a).expect("A1 input does not match the checked-in exit-17 source");
    check_fixture_ir(SOURCE_B, &b).expect("A1 edit does not match the checked-in exit-29 source");
    assert_ne!(a, b);
    let a1 = compile_fixture(&roles, &base, &a).unwrap();
    let a2 = cold_with_rehoused_link_roles(&roles, &base, &a).unwrap();
    let b1 = compile_fixture(&roles, &base, &b).unwrap();
    assert_eq!((a1.0, a2.0, b1.0), (17, 17, 29));
    assert!(
        a1.1 == a2.1 && a1.2 == a2.2,
        "independent cold object or ELF differs"
    );
    assert!(
        a1.1 != b1.1 && a1.2 != b1.2,
        "changed verified object slot must affect final ELF"
    );
    eprintln!(
        "SEALED_PROVIDER_TOOLS_PASS cold-A/A distinct link inodes/timestamps, replaced path rejected, held original linked, identical object+ELF; fixed object role A=17 B=29"
    );
}

/// The actual enrolled operator SDK is never mutated. Rehouse only the eight
/// *data* roles in a fresh, owner-private scratch directory, reading via the
/// already authenticated FDs. The fixed linker and argv are unchanged.
fn cold_with_rehoused_link_roles(
    roles: &Selection<'_>,
    base: &Path,
    ir: &[u8],
) -> io::Result<BuildReceipt> {
    use std::fs::FileTimes;
    use std::time::{Duration, UNIX_EPOCH};
    let f = front(roles, base, ir)?;
    let mut link = ld(&roles.roles, &f.object, &f.empty)?;
    let copies = Scratch::new(&f.dir.0)?;
    let mut new_files = Vec::new();
    for &(name, original) in &link.bindings {
        if name == "module.o" {
            continue;
        }
        let old = original.metadata()?;
        if old.len() > LIMIT {
            return Err(invalid("oversized qualification link input"));
        }
        let mut bytes = vec![0; old.len() as usize];
        original.read_exact_at(&mut bytes, 0)?;
        let fresh = sealed_file(&copies, name, &bytes, false)?;
        // Enrollment matched the descriptor independently computed from bytes
        // read from the original immutable FD. Explicitly verify both measured
        // handles match even after timestamp variation.
        let t = if old.mtime() == 321 { 322 } else { 321 };
        let time = UNIX_EPOCH + Duration::from_secs(t);
        fresh.set_times(FileTimes::new().set_accessed(time).set_modified(time))?;
        let md = fresh.metadata()?;
        assert_ne!((md.dev(), md.ino()), (old.dev(), old.ino()));
        assert_ne!(md.mtime(), old.mtime());
        assert_eq!(os::measure(&fresh)?, os::measure(original)?);
        new_files.push((name, fresh));
    }
    assert_eq!(new_files.len(), 8);
    // This is a disposable named *copy* of the verified crt1.o. Replace its
    // path with a different genuine ELF object from the same fixed compilation.
    // Opening the new name no longer satisfies the original role identity;
    // the still-held original must nonetheless link and execute the right ELF.
    let replacement = sealed_file(&copies, "replacement.o", &f.bytes, false)?;
    let old = new_files.iter().find(|(n, _)| *n == "crt1.o").unwrap();
    let expected = os::measure(roles.roles.get("crt1.o").unwrap())?;
    assert_ne!(os::measure(&replacement)?, expected);
    fs::rename(copies.0.join("replacement.o"), copies.0.join("crt1.o"))?;
    let reopened = OpenOptions::new()
        .read(true)
        .custom_flags(os::NOFOLLOW)
        .open(copies.0.join("crt1.o"))?;
    assert_eq!(
        os::require_digest(&reopened, &expected).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    os::require_digest(&old.1, &expected)?;

    for (name, file) in &mut link.bindings {
        if let Some((_, fresh)) = new_files.iter().find(|(n, _)| n == name) {
            *file = fresh;
        }
    }
    let (status, elf) = finish(&f, link)?;
    Ok((status, f.bytes, elf))
}

const SOURCE_A: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/m13_sealed_profile/main.noe"
));
const SOURCE_B: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/m13_sealed_profile/edit.noe"
));
fn check_fixture_ir(source: &str, supplied: &[u8]) -> io::Result<()> {
    use crate::nir::{llvm::emit_llvm_ir_detailed, lower_n2_module};
    use crate::sys::{parse_sys_noe, verify_sys_module};
    use crate::{CrateType, LlvmBuildOptions, TargetSpec, TargetTriple};
    let ast = parse_sys_noe(source).map_err(|_| invalid("fixed fixture parse"))?;
    verify_sys_module(&ast).map_err(|_| invalid("fixed fixture verification"))?;
    let nir = lower_n2_module(&ast).map_err(|_| invalid("fixed fixture lowering"))?;
    if !nir.extern_fns.is_empty() {
        return Err(invalid("fixture externs not supported"));
    }
    let options = LlvmBuildOptions {
        target: TargetSpec {
            triple: TargetTriple::X86_64Linux,
            opt_level: 3,
            march_native: false,
            prefer_vector_width: None,
            freestanding: false,
        },
        crate_type: CrateType::Bin,
        emit_main_entrypoint: true,
        ..Default::default()
    };
    let out =
        emit_llvm_ir_detailed(&nir, &options).map_err(|_| invalid("fixed fixture IR emission"))?;
    if out.uses_libm || out.llvm_ir.as_bytes() != supplied {
        return Err(invalid("fixture IR is not the verified baseline emission"));
    }
    Ok(())
}
#[test]
fn unrelated_ir_cannot_claim_pinned_fixture_pass() {
    assert!(check_fixture_ir(SOURCE_A, b"unrelated fixture bytes").is_err());
}

#[test]
fn scratch_requires_existing_canonical_owner_private_input() {
    assert!(private_owner(12, 0o700, 12));
    assert!(!private_owner(13, 0o700, 12));
    let enclosing = std::env::temp_dir()
        .canonicalize()
        .unwrap()
        .join(format!("noesis-131-scratch-control-{}", std::process::id()));
    DirBuilder::new().mode(0o700).create(&enclosing).unwrap();
    let fixture = Scratch(enclosing);
    let private = fixture.0.join("private");
    DirBuilder::new().mode(0o700).create(&private).unwrap();
    assert!(Scratch::new(&private).is_ok());
    let public = fixture.0.join("group-readable");
    DirBuilder::new().mode(0o700).create(&public).unwrap();
    fs::set_permissions(&public, fs::Permissions::from_mode(0o750)).unwrap();
    assert!(
        Scratch::new(&public).is_err(),
        "caller directory mode is not private"
    );
    assert_eq!(fs::read_dir(&public).unwrap().count(), 0);
    let alias = fixture.0.join("alias");
    symlink(&private, &alias).unwrap();
    assert!(
        Scratch::new(&alias).is_err(),
        "aliased scratch is not canonical"
    );
    assert!(Scratch::new(&fixture.0.join("missing")).is_err());
    assert!(!fixture.0.join("missing").exists());
}
