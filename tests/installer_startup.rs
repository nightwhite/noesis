//! A checksum-valid GNU x64 archive is not installable until its CLI starts.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn installer_rejects_unstartable_verified_binary() {
    let mktemp = Command::new("mktemp").arg("-d").output().unwrap();
    assert!(mktemp.status.success());
    let work = Scratch(PathBuf::from(
        String::from_utf8(mktemp.stdout).unwrap().trim_end(),
    ));
    let mirror = work.0.join("mirror");
    fs::create_dir(&mirror).unwrap();
    fs::write(
        work.0.join("noesis"),
        "#!/bin/sh\n[ \"$1\" = --help ] || exit 0\necho 'loader failed' >&2\nexit 7\n",
    )
    .unwrap();
    let archive = "noesis-v0.0.0-smoke-x86_64-unknown-linux-gnu.tar.gz";
    assert!(Command::new("tar")
        .current_dir(&work.0)
        .arg("-czf")
        .arg(mirror.join(archive))
        .arg("noesis")
        .status()
        .unwrap()
        .success());
    let sum = Command::new("sha256sum")
        .current_dir(&mirror)
        .arg(archive)
        .output()
        .unwrap();
    assert!(sum.status.success());
    fs::write(mirror.join("SHA256SUMS.txt"), sum.stdout).unwrap();

    let install = |prefix: &Path, mirror: &Path, extra: &[&str]| {
        Command::new("sh")
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/install.sh"))
            .env("NOESIS_BASE_URL", format!("file://{}", mirror.display()))
            .args(["--version", "v0.0.0-smoke", "--verify-checksum", "--prefix"])
            .arg(prefix)
            .args(extra)
            .output()
            .unwrap()
    };

    let dry = work.0.join("dry prefix");
    assert!(install(&dry, &work.0.join("unavailable"), &["--dry-run"])
        .status
        .success());
    assert!(!dry.exists());

    for upgrade in [false, true] {
        let prefix = work
            .0
            .join(if upgrade { "old prefix" } else { "new prefix" });
        let bin_dir = prefix.join("bin");
        let bin = bin_dir.join("noesis");
        let old = b"#!/bin/sh\necho known-good\n";
        if upgrade {
            fs::create_dir_all(&bin_dir).unwrap();
            fs::write(&bin, old).unwrap();
            fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let out = install(&prefix, &mirror, &[]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!out.status.success(), "accepted a broken binary: {stdout}");
        assert!(!stdout.contains("Successfully installed"), "{stdout}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("loader failed"), "{stderr}");
        assert!(stderr.contains("--help"), "{stderr}");
        if upgrade {
            assert_eq!(fs::read(&bin).unwrap(), old);
            assert_eq!(Command::new(&bin).output().unwrap().stdout, b"known-good\n");
        } else {
            assert!(!bin.exists());
        }
        if bin_dir.exists() {
            assert_eq!(fs::read_dir(bin_dir).unwrap().count(), usize::from(upgrade));
        }
    }
}

#[test]
fn release_tag_gate_rejects_wrong_or_missing_remote_tag() {
    // Exercise the actual GitHub Actions resolve step, not a second copy
    // of the validation algorithm. All git refs are disposable and local.
    let mktemp = Command::new("mktemp").arg("-d").output().unwrap();
    assert!(mktemp.status.success());
    let work = Scratch(PathBuf::from(
        String::from_utf8(mktemp.stdout).unwrap().trim_end(),
    ));
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&work.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init", "-q", "--bare", "remote.git"]);
    git(&["init", "-q"]);
    git(&["config", "user.name", "Release gate test"]);
    git(&["config", "user.email", "release-gate@example.invalid"]);
    git(&["config", "commit.gpgsign", "false"]);
    git(&["config", "tag.gpgsign", "false"]);
    let manifest =
        |version: &str| format!("[package]\nname = \"noesis\"\nversion = \"{version}\"\n");
    let lock = |version: &str| {
        format!("version = 3\n\n[[package]]\nname = \"noesis\"\nversion = \"{version}\"\n")
    };
    let write_versions = |version: &str| {
        fs::write(work.0.join("Cargo.toml"), manifest(version)).unwrap();
        fs::write(work.0.join("Cargo.lock"), lock(version)).unwrap();
    };
    fs::create_dir(work.0.join("src")).unwrap();
    fs::write(work.0.join("src/lib.rs"), "").unwrap();
    write_versions("0.0.1");
    git(&["add", "Cargo.toml", "Cargo.lock", "src"]);
    git(&["commit", "-qm", "older commit"]);
    git(&["tag", "v0.0.1"]);
    write_versions("0.0.2");
    git(&["commit", "-qam", "tested stable commit"]);
    git(&["tag", "v0.0.2"]);
    git(&["tag", "v0.0.9"]); // Correct commit, wrong release identity.
    write_versions("0.0.3-rc.1");
    git(&["commit", "-qam", "tested prerelease commit"]);
    git(&["tag", "-a", "v0.0.3-rc.1", "-m", "annotated tag"]);
    git(&["remote", "add", "origin", "./remote.git"]);
    git(&["push", "-q", "origin", "HEAD:refs/heads/test", "--tags"]);
    git(&["tag", "-f", "v0.0.1"]); // A stale/forged local tag cannot authorize publishing.

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow = fs::read_to_string(root.join(".github/workflows/release.yml")).unwrap();
    fs::create_dir(work.0.join("scripts")).unwrap();
    for name in ["require-release-tag.sh", "noesis-cargo-version.sh"] {
        let path = Path::new("scripts").join(name);
        if root.join(&path).exists() {
            fs::copy(root.join(&path), work.0.join(&path)).unwrap();
        }
    }
    let step = workflow
        .split("      - name: Resolve release tag\n")
        .nth(1)
        .unwrap()
        .split("\n      - ")
        .next()
        .unwrap();
    let script = step
        .split("        run: |\n")
        .nth(1)
        .unwrap()
        .lines()
        .map(|line| line.strip_prefix("          ").unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n");
    let run = |tag: &str, git_ref: &str| {
        Command::new("bash")
            .args(["-e", "-c", &script])
            .current_dir(&work.0)
            .env("REQUEST_TAG", tag)
            .env("GITHUB_REF", git_ref)
            .env("GITHUB_OUTPUT", work.0.join("output"))
            .output()
            .unwrap()
    };
    git(&["checkout", "-q", "v0.0.2"]);
    for tag in ["v0.0.9", "v0.0.1", "v0.0.4", "", "v0.0..5"] {
        let result = run(tag, "refs/heads/test");
        assert!(
            !result.status.success(),
            "wrong or absent remote tag {tag} accepted: {}",
            String::from_utf8_lossy(&result.stdout)
        );
    }
    for tag in ["v0.0.2", "v0.0.3-rc.1"] {
        git(&["checkout", "-q", tag]);
        let out = run(tag, "refs/heads/test");
        assert!(
            out.status.success(),
            "valid remote tag {tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let out = run("", &format!("refs/tags/{tag}"));
        assert!(
            out.status.success(),
            "valid tag push {tag}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let tag = "v0.0.3-rc.1";
    let valid = "0.0.3-rc.1";
    for (file, invalid) in [
        ("Cargo.toml", manifest("0.0.3")),
        ("Cargo.toml", manifest("0.0.03-rc.1")),
        ("Cargo.toml", manifest(valid) + "version = \"0.0.3\"\n"),
        ("Cargo.toml", manifest(valid).replace("noesis", "other")),
        ("Cargo.lock", lock("0.0.3")),
        ("Cargo.lock", lock(valid).replace("noesis", "other")),
        (
            "Cargo.lock",
            lock(valid) + "[[package]]\nname = \"noesis\"\nversion = \"0.0.3-rc.1\"\n",
        ),
        ("Cargo.lock", "not valid TOML!".into()),
    ] {
        write_versions(valid);
        fs::write(work.0.join(file), invalid).unwrap();
        assert!(!run(tag, "refs/heads/test").status.success(), "{file}");
    }
    for file in ["Cargo.toml", "Cargo.lock"] {
        write_versions(valid);
        fs::remove_file(work.0.join(file)).unwrap();
        assert!(!run(tag, "refs/heads/test").status.success(), "{file}");
    }
    let source_version = || {
        Command::new("sh")
            .arg("scripts/noesis-cargo-version.sh")
            .current_dir(&work.0)
            .output()
            .unwrap()
    };
    write_versions("0.0.0");
    let zero = source_version();
    assert!(zero.status.success());
    assert_eq!(zero.stdout, b"0.0.0\n");
    // Cargo normalizes absent package.version to 0.0.0. A metadata key, a
    // comment, or text in a description must not authorize that implicit value.
    fs::write(
        work.0.join("Cargo.toml"),
        "[package]\nname = \"noesis\"\n# version = \"0.0.0\"\ndescription = '''\nversion = \"0.0.0\"\n'''\n[package.metadata]\nversion = \"0.0.0\"\n",
    )
    .unwrap();
    assert!(!source_version().status.success());
    write_versions(valid);
    git(&["remote", "set-url", "origin", "./unavailable.git"]);
    assert!(!run(tag, "refs/heads/test").status.success());
}

#[test]
fn release_publishing_is_tag_pinned() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow = fs::read_to_string(root.join(".github/workflows/release.yml")).unwrap();
    let publish = workflow
        .split("      - name: Publish GitHub Release\n")
        .nth(1)
        .unwrap();
    assert!(publish.contains("sh scripts/require-release-tag.sh \"$TAG\""));
    assert!(publish.contains("gh release create \"${TAG}\""));
    assert!(publish.contains("--verify-tag"));
    assert!(!publish.contains("--clobber"));
    assert!(!publish.contains("gh release upload"));
    assert!(!publish.contains("gh release edit"));
}

#[test]
fn binary_quickstart_pins_the_same_release_as_installer() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let readme = fs::read_to_string(root.join("README.md")).unwrap();
    let binary = readme
        .split("### From a release: Linux x86-64")
        .nth(1)
        .unwrap()
        .split("### From a source checkout")
        .next()
        .unwrap();
    assert!(binary.contains("/releases/download/${TAG}/install.sh"));
    assert!(binary.contains("sh install.sh --version \"$TAG\" --verify-checksum"));
    assert!(!binary.contains("/main/scripts/install.sh"));
}
