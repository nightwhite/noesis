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
