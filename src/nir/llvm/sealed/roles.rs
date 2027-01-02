//! Resolve only the fixed SDK basenames. Measurements and later reads/execs
//! share the same retained read-only descriptors; no name-based revalidation.
use super::lock::{invalid, ProfileSpec, LOCK_LIMIT, ROLE_NAMES};
use std::{
    collections::BTreeSet,
    ffi::{c_long, CString, OsStr},
    fs::{File, Metadata},
    io::{self, Read},
    os::{
        fd::{AsRawFd, FromRawFd, RawFd},
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::Path,
};

// Linux x86-64 UAPI only (the parent module is cfg-gated, including pointer
// width). There is deliberately no fallback on missing syscalls/filesystems.
const SYS_IOCTL: c_long = 16;
const SYS_FSTATFS: c_long = 138;
const SYS_OPENAT2: c_long = 437;
const AT_FDCWD: RawFd = -100;
const O_CLOEXEC: u64 = 0o2000000;
const O_DIRECTORY: u64 = 0o200000;
const O_PATH: u64 = 0o10000000;
const NO_XDEV: u64 = 1;
const NO_MAGICLINKS: u64 = 2;
const NO_SYMLINKS: u64 = 4; // also prohibits magic links
const BENEATH: u64 = 8;
const EXT4_SUPER_MAGIC: c_long = 0xef53;
const PROC_SUPER_MAGIC: c_long = 0x9fa0;

extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
}

#[repr(C)]
struct OpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

fn open_at(dir: RawFd, name: &OsStr, flags: u64, resolve: u64) -> io::Result<File> {
    let path = CString::new(name.as_bytes()).map_err(|_| invalid("NUL in SDK path"))?;
    let how = OpenHow {
        flags: flags | O_CLOEXEC,
        mode: 0,
        resolve,
    };
    // SAFETY: both input objects remain live, immutable and correctly sized.
    // A successful openat2 returns a fresh owned int fd.
    let fd = unsafe {
        syscall(
            SYS_OPENAT2,
            dir,
            path.as_ptr(),
            &how,
            std::mem::size_of::<OpenHow>(),
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd as RawFd) })
}

fn fs_type(file: &File) -> io::Result<c_long> {
    // x86-64 kernel struct statfs: 15 machine words including 8-byte fsid
    // and spare[4]. Only f_type (word 0) is consumed.
    let mut buf = [0 as c_long; 15];
    // SAFETY: valid borrowed FD and aligned writable space for all of statfs.
    let rc = unsafe { syscall(SYS_FSTATFS, file.as_raw_fd(), buf.as_mut_ptr()) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(buf[0])
}

struct SdkDirectory {
    root: File,
    proc_fds: File,
}

fn open_root(path: &Path) -> io::Result<SdkDirectory> {
    if !path.is_absolute() {
        return Err(invalid("expected absolute SDK root"));
    }
    let root = open_at(
        AT_FDCWD,
        path.as_os_str(),
        O_PATH | O_DIRECTORY,
        NO_SYMLINKS,
    )?;
    // procfs is a kernel-controlled capability conversion, not a second
    // lookup of the SDK filename. Anchor the pid/fd path to actual procfs.
    let proc_root = open_at(
        AT_FDCWD,
        OsStr::new("/proc"),
        O_PATH | O_DIRECTORY,
        NO_SYMLINKS,
    )?;
    if fs_type(&proc_root)? != PROC_SUPER_MAGIC {
        return Err(invalid("expected kernel procfs"));
    }
    let descend = |parent: &File, name: &str| {
        open_at(
            parent.as_raw_fd(),
            OsStr::new(name),
            O_PATH | O_DIRECTORY,
            NO_XDEV | NO_SYMLINKS | BENEATH,
        )
    };
    // Kernel procfs "self" is an ordinary relative symlink to its own
    // namespace's pid. Do not assume getpid() uses that same namespace.
    let pid_dir = open_at(
        proc_root.as_raw_fd(),
        OsStr::new("self"),
        O_PATH | O_DIRECTORY,
        NO_XDEV | NO_MAGICLINKS | BENEATH,
    )?;
    let proc_fds = descend(&pid_dir, "fd")?;
    Ok(SdkDirectory { root, proc_fds })
}

fn identity(md: &Metadata) -> (u64, u64) {
    (md.dev(), md.ino())
}

fn open_regular(dir: &SdkDirectory, name: &str) -> io::Result<File> {
    if name.is_empty() || name.contains('/') || matches!(name, "." | "..") {
        return Err(invalid("expected fixed basename"));
    }
    // O_PATH does not open a device driver or wait on a FIFO. Only regular
    // files ever reach the second open, even if the directory entry changes.
    let pinned = open_at(
        dir.root.as_raw_fd(),
        OsStr::new(name),
        O_PATH,
        NO_XDEV | NO_SYMLINKS | BENEATH,
    )?;
    let before = pinned.metadata()?;
    if !before.is_file() || before.nlink() != 1 {
        return Err(invalid("expected single-link regular file"));
    }
    let number = pinned.as_raw_fd().to_string();
    // Resolve only this live FD's kernel magic link. Flags=0 means O_RDONLY;
    // open_at also sets O_CLOEXEC. No untrusted directory participates.
    let file = open_at(dir.proc_fds.as_raw_fd(), OsStr::new(&number), 0, 0)?;
    let after = file.metadata()?;
    if !after.is_file() || after.nlink() != 1 || identity(&before) != identity(&after) {
        return Err(invalid("regular file identity changed"));
    }
    Ok(file)
}

fn validate_role(file: &File, executable: bool, len: u64) -> io::Result<()> {
    let meta = file.metadata()?;
    // Exact bits exclude set-ID, writable, and accidental executable archives.
    if !meta.is_file()
        || meta.len() != len
        || meta.mode() & 0o7777 != if executable { 0o555 } else { 0o444 }
    {
        return Err(invalid("role type, size or mode mismatch"));
    }
    Ok(())
}

#[repr(C)]
struct VerityDigest {
    algorithm: u16,
    size: u16,
    bytes: [u8; 64],
}

fn measure(file: &File) -> io::Result<[u8; 32]> {
    // Only the qualified kernel filesystem family. In particular never ask
    // a userspace-provided filesystem to vouch for an immutable digest.
    if fs_type(file)? != EXT4_SUPER_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "FS_IOC_MEASURE_VERITY requires qualified ext4 filesystem",
        ));
    }
    let mut out = VerityDigest {
        algorithm: 0,
        size: 64,
        bytes: [0; 64],
    };
    // _IOWR('f', 134, struct fsverity_digest): encoded size of the 4-byte
    // header, not the trailing flexible-array capacity provided by userspace.
    const REQUEST: c_long = 0xc0046686;
    // SAFETY: Linux x86-64 ioctl, live FD, initialized header and writable
    // capacity equal to digest_size. Kernel does not retain the pointer.
    let result = unsafe {
        syscall(
            SYS_IOCTL,
            file.as_raw_fd(),
            REQUEST,
            &mut out as *mut VerityDigest,
        )
    };
    if result < 0 {
        let err = io::Error::last_os_error();
        return Err(io::Error::new(
            err.kind(),
            format!("FS_IOC_MEASURE_VERITY: {err}"),
        ));
    }
    if out.algorithm != 1 || out.size != 32 {
        return Err(invalid("expected SHA256 fs-verity descriptor digest"));
    }
    Ok(out.bytes[..32].try_into().expect("fixed SHA256 length"))
}

pub(super) struct VerifiedRoles {
    files: Vec<File>,
}

impl VerifiedRoles {
    pub(super) fn open(spec: &ProfileSpec) -> io::Result<Self> {
        let root = open_root(&spec.root)?;
        let lock = open_regular(&root, "profile.lock")?;
        let meta = lock.metadata()?;
        if meta.mode() & 0o7022 != 0 || meta.len() > LOCK_LIMIT as u64 {
            return Err(invalid("invalid profile.lock mode or size"));
        }
        let mut bytes = Vec::new();
        lock.take(LOCK_LIMIT as u64 + 1).read_to_end(&mut bytes)?;
        // One bounded read; hash these exact bytes before interpreting them.
        // No successful object exists until *all* rows have been verified.
        let rows = spec.authenticate(&bytes)?;
        let mut seen = BTreeSet::from([identity(&meta)]);
        let mut files = Vec::with_capacity(ROLE_NAMES.len());
        for (name, row) in ROLE_NAMES.into_iter().zip(rows) {
            let check = || -> io::Result<File> {
                let file = open_regular(&root, name)?;
                validate_role(&file, matches!(name, "clang" | "lld"), row.length)?;
                if measure(&file)? != row.digest {
                    return Err(invalid("verity digest mismatch"));
                }
                Ok(file)
            };
            let file =
                check().map_err(|e| io::Error::new(e.kind(), format!("SDK role {name}: {e}")))?;
            if !seen.insert(identity(&file.metadata()?)) {
                return Err(invalid("duplicate SDK file identity"));
            }
            files.push(file);
        }
        Ok(Self { files })
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = (&'static str, &File)> {
        ROLE_NAMES.into_iter().zip(self.files.iter())
    }
    pub(super) fn get(&self, name: &str) -> Option<&File> {
        self.iter()
            .find_map(|(role, file)| (role == name).then_some(file))
    }
}

#[cfg(test)]
mod tests {
    use super::super::lock::tests::{fixture, pinned};
    use super::*;
    use std::os::unix::{
        fs::{symlink, FileExt, MetadataExt, PermissionsExt},
        net::UnixListener,
    };
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "noesis-role-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap()
        }
    }
    fn contents(file: &File) -> Vec<u8> {
        let mut v = vec![0; usize::try_from(file.metadata().unwrap().len()).unwrap()];
        file.read_exact_at(&mut v, 0).unwrap();
        v
    }
    #[test]
    fn descriptor_open_preserves_original_and_rejects_aliases_or_special_files() {
        let t = Temp::new();
        let root = open_root(&t.0).unwrap();
        fs::write(t.0.join("clang"), b"abc").unwrap();
        let first = open_regular(&root, "clang").unwrap();
        fs::rename(t.0.join("clang"), t.0.join("old")).unwrap();
        fs::write(t.0.join("clang"), b"xyz").unwrap();
        assert_eq!(contents(&first), b"abc");
        assert_eq!(contents(&open_regular(&root, "clang").unwrap()), b"xyz");
        symlink("clang", t.0.join("alias")).unwrap();
        assert!(open_regular(&root, "alias").is_err());
        fs::hard_link(t.0.join("clang"), t.0.join("linked")).unwrap();
        assert!(open_regular(&root, "linked").is_err());
        assert!(open_regular(&root, "..").is_err());
        assert!(open_regular(&root, "missing").is_err());
        let dev = open_root(Path::new("/dev")).unwrap();
        assert!(open_regular(&dev, "null").is_err());
        // No peer opens either side: a blocking FIFO open would hang.
        let status = std::process::Command::new("mkfifo")
            .arg(t.0.join("queue"))
            .status()
            .unwrap();
        assert!(status.success());
        assert!(open_regular(&root, "queue").is_err());
        fs::create_dir(t.0.join("actual")).unwrap();
        symlink("actual", t.0.join("alias-dir")).unwrap();
        assert!(open_root(&t.0.join("alias-dir")).is_err());
        fs::create_dir(t.0.join("actual/nested")).unwrap();
        assert!(open_root(&t.0.join("alias-dir/nested")).is_err());
    }
    #[test]
    fn requires_expected_role_size_and_readonly_nonspecial_mode() {
        let t = Temp::new();
        let path = t.0.join("clang");
        fs::write(&path, b"ordinary").unwrap();
        let file = File::open(&path).unwrap();
        for (mode, executable, length, accepted) in [
            (0o555, true, 8, true),
            (0o444, false, 8, true),
            (0o444, true, 8, false),
            (0o555, false, 8, false),
            (0o755, true, 8, false),
            (0o4555, true, 8, false),
            (0o444, false, 7, false),
        ] {
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
            assert_eq!(
                validate_role(&file, executable, length).is_ok(),
                accepted,
                "{mode:o} {executable} {length}"
            );
        }
    }
    #[test]
    fn pinned_but_unenrolled_role_fails_at_verity_not_at_a_missing_later_row() {
        let t = Temp::new();
        let text = fixture();
        fs::write(t.0.join("profile.lock"), &text).unwrap();
        fs::write(t.0.join("clang"), b"exactly-17-bytes!").unwrap();
        fs::set_permissions(t.0.join("clang"), fs::Permissions::from_mode(0o555)).unwrap();
        let spec = pinned(text.as_bytes(), t.0.to_str().unwrap());
        let error = VerifiedRoles::open(&spec).err().unwrap();
        assert!(
            error.to_string().contains("FS_IOC_MEASURE_VERITY"),
            "{error}"
        );
    }
    #[test]
    #[ignore = "requires two explicitly provisioned fs-verity SDK fixtures; never skip on failure"]
    fn qualified_held_fd_replacement() {
        // This fixture setup uses a local socket, which unqualified hosts may
        // prohibit; the mandatory qualified invocation must actually test it.
        let t = Temp::new();
        let root = open_root(&t.0).unwrap();
        let _sock = UnixListener::bind(t.0.join("sock")).unwrap();
        assert!(open_regular(&root, "sock").is_err());
        let a = ProfileSpec::parse(&std::env::var("NOESIS_M13_SWAP_A").unwrap()).unwrap();
        let b = ProfileSpec::parse(&std::env::var("NOESIS_M13_SWAP_B").unwrap()).unwrap();
        let ra = VerifiedRoles::open(&a).unwrap();
        let rb = VerifiedRoles::open(&b).unwrap();
        let fa = ra.get("clang").unwrap();
        let fb = rb.get("clang").unwrap();
        let sa = fa.metadata().unwrap();
        let sb = fb.metadata().unwrap();
        assert_eq!(
            (sa.dev(), sa.len(), sa.mtime(), sa.mtime_nsec()),
            (sb.dev(), sb.len(), sb.mtime(), sb.mtime_nsec())
        );
        assert_ne!(sa.ino(), sb.ino());
        let da = measure(fa).unwrap();
        let db = measure(fb).unwrap();
        assert_ne!(da, db);
        let ca = contents(fa);
        let cb = contents(fb);
        // Only mutate the known 9007-byte synthetic A/B probes created by
        // the disposable job, never an operator's compiler or other SDK.
        let synthetic = |first: u8| {
            let mut v = vec![0; 9007];
            v[0] = first;
            v
        };
        assert_eq!(ca, synthetic(b'A'));
        assert_eq!(cb, synthetic(b'B'));
        assert_eq!(a.root.file_name(), Some(OsStr::new("swap-A")));
        assert_eq!(b.root.file_name(), Some(OsStr::new("swap-B")));
        assert_eq!(a.root.parent(), b.root.parent());
        // Verify immutability, not just DAC. The operator owns these two
        // disposable probes; temporarily grant owner-write, verify EPERM
        // when opening the exact inode for write, and restore canonical mode.
        for held in [fa, fb] {
            held.set_permissions(fs::Permissions::from_mode(0o755))
                .unwrap();
            let writable = fs::OpenOptions::new()
                .write(true)
                .open(format!("/proc/self/fd/{}", held.as_raw_fd()));
            held.set_permissions(fs::Permissions::from_mode(0o555))
                .unwrap();
            assert_eq!(writable.unwrap_err().raw_os_error(), Some(1));
        }
        // Both selections and contents authenticated first. Rename only the
        // disposable probe role; never mutate a real SDK or a link target.
        let old = a.root.join("clang");
        let replacement = b.root.join("clang");
        fs::rename(&replacement, &old).unwrap();
        let rejection = VerifiedRoles::open(&a).err().unwrap();
        assert!(
            rejection.to_string().contains("verity digest mismatch"),
            "{rejection}"
        );
        assert_eq!(contents(fa), ca);
        assert_eq!(measure(fa).unwrap(), da);
        assert_eq!(contents(fb), cb);
        assert_eq!(measure(fb).unwrap(), db);
    }
}
