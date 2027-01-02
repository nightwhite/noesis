//! Internal qualification only. No public build or cache path reaches this module.
//! Only the fixed x86-64 cc1 and GNU LLD recipes and their static output run.
//! The operator owns the private scratch provision and the independently pinned SDK.
//! Cold byte parity is a required *fixture* gate, not a claim of determinism for
//! arbitrary IR, host CPUs, or versions of either compiler. The private root
//! excludes ambient host metadata; the inode, mode and timestamps of explicitly
//! bound roles are still visible. fs-verity authenticates bytes, not attributes.
//! xattr, NSS/plugin search paths and process/network discovery are unavailable.
//! Neither syscall filtering nor a fixed target CPU virtualizes the CPU, vDSO,
//! clocks or process entropy. No general cache-soundness promise is made here.
use super::roles::VerifiedRoles;
use std::ffi::{CStr, CString};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "runner/linux.rs"]
mod os;
#[cfg(test)]
#[path = "runner/tests.rs"]
mod tests;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn cstr(bytes: &[u8]) -> io::Result<CString> {
    CString::new(bytes).map_err(|_| invalid("embedded NUL"))
}
fn private_owner(uid: u32, mode: u32, effective_uid: u32) -> bool {
    uid == effective_uid && mode & 0o077 == 0
}
struct Scratch(PathBuf);
impl Scratch {
    fn new(base: &Path) -> io::Result<Self> {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        if !base.is_absolute() {
            return Err(invalid("absolute trusted scratch required"));
        }
        if fs::canonicalize(base)?.as_os_str() != base.as_os_str() {
            return Err(invalid("scratch must be canonical and unaliased"));
        }
        let md = fs::symlink_metadata(base)?;
        if !md.is_dir() || !private_owner(md.uid(), md.mode(), os::effective_uid()) {
            return Err(invalid("existing owner-private scratch directory required"));
        }
        for _ in 0..256 {
            let p = base.join(format!(
                "stage-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            match DirBuilder::new().mode(0o700).create(&p) {
                Ok(()) => return Ok(Self(p)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
                Err(e) => return Err(e),
            }
        }
        Err(invalid("could not allocate private stage directory"))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        // Never recurse into a private tmpfs root if stage teardown failed.
        // All host-side stage files/directories are newly created on one
        // trusted scratch filesystem. A worker namespace dying drops its mounts.
        fn remove(path: &Path, dev: u64) -> io::Result<()> {
            let md = fs::symlink_metadata(path)?;
            if md.dev() != dev {
                return Err(invalid("refuse cleanup across mounted filesystem"));
            }
            if md.is_dir() {
                for ent in fs::read_dir(path)? {
                    remove(&ent?.path(), dev)?;
                }
                fs::remove_dir(path)
            } else {
                fs::remove_file(path)
            }
        }
        if let Ok(md) = fs::symlink_metadata(&self.0) {
            let _ = remove(&self.0, md.dev());
        }
    }
}

// This narrow GNU lane accepts ET_EXEC only, and rejects even PT_DYNAMIC with
// no DT_NEEDED. Read program headers from the exact FD, never a second path.
fn static_elf(f: &File) -> io::Result<()> {
    let size = f.metadata()?.len();
    let mut h = [0; 64];
    f.read_exact_at(&mut h, 0)?;
    let le16 = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let le32 = |b: &[u8]| u32::from_le_bytes(b[..4].try_into().unwrap());
    let le64 = |b: &[u8]| u64::from_le_bytes(b[..8].try_into().unwrap());
    if &h[..7] != b"\x7fELF\x02\x01\x01"
        || le16(&h[16..]) != 2
        || le16(&h[18..]) != 62
        || le32(&h[20..]) != 1
        || le16(&h[52..]) != 64
        || le16(&h[54..]) != 56
    {
        return Err(invalid("not a fixed static x86-64 executable"));
    }
    let off = le64(&h[32..]);
    let count = u64::from(le16(&h[56..]));
    let entry = le64(&h[24..]);
    if count == 0 || count > 1024 || off > size || count * 56 > size - off {
        return Err(invalid("invalid ELF program headers"));
    }
    let mut runnable = false;
    for i in 0..count {
        let mut p = [0; 56];
        f.read_exact_at(&mut p, off + i * 56)?;
        let kind = le32(&p);
        let pos = le64(&p[8..]);
        let bytes = le64(&p[32..]);
        if matches!(kind, 2 | 3) || pos > size || bytes > size - pos {
            return Err(invalid("dynamic or invalid ELF segment"));
        }
        let va = le64(&p[16..]);
        runnable |= kind == 1 && le32(&p[4..]) & 1 != 0 && entry >= va && entry - va < bytes;
    }
    if !runnable {
        return Err(invalid("entry outside executable file data"));
    }
    Ok(())
}

fn landlock_abi() -> io::Result<i64> {
    os::landlock_abi()
}

// Private stage-output enrollment. Expected verity identity comes from the
// producer bytes BEFORE enrollment (4096-byte SHA256 tree, zero salt, v1).
fn descriptor(bytes: &[u8]) -> [u8; 32] {
    use crate::sec_std::crypto::sha256;
    let mut hashes: Vec<[u8; 32]> = bytes
        .chunks(4096)
        .map(|c| {
            let mut b = [0; 4096];
            b[..c.len()].copy_from_slice(c);
            sha256(&b)
        })
        .collect();
    while hashes.len() > 1 {
        hashes = hashes
            .chunks(128)
            .map(|c| {
                let mut block = [0; 4096];
                for (i, h) in c.iter().enumerate() {
                    block[i * 32..i * 32 + 32].copy_from_slice(h)
                }
                sha256(&block)
            })
            .collect();
    }
    let mut desc = [0; 256];
    desc[..3].copy_from_slice(&[1, 1, 12]);
    desc[8..16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    if let Some(root) = hashes.first() {
        desc[16..48].copy_from_slice(root);
    }
    sha256(&desc)
}

const LIMIT: u64 = 64 << 20;
fn newfile(p: &Path, mode: u32) -> io::Result<File> {
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(mode)
        .open(p)
}
fn sealed_file(dir: &Scratch, name: &str, bytes: &[u8], exec: bool) -> io::Result<File> {
    if bytes.len() as u64 > LIMIT {
        return Err(invalid("oversized fixed-recipe intermediate"));
    }
    let p = dir.0.join(name);
    let mut w = newfile(&p, if exec { 0o700 } else { 0o600 })?;
    w.write_all(bytes)?;
    w.sync_all()?;
    let written = w.metadata()?;
    drop(w);
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(os::NOFOLLOW)
        .open(&p)?;
    let opened = f.metadata()?;
    if opened.dev() != written.dev()
        || opened.ino() != written.ino()
        || opened.len() != bytes.len() as u64
    {
        return Err(invalid("private output identity changed"));
    }
    os::enroll(&f, &descriptor(bytes))?;
    f.set_permissions(fs::Permissions::from_mode(if exec { 0o500 } else { 0o400 }))?;
    if exec {
        static_elf(&f)?;
    }
    Ok(f)
}
fn contents(p: &Path) -> io::Result<Vec<u8>> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(os::NOFOLLOW | os::NONBLOCK)
        .open(p)?;
    let md = f.metadata()?;
    if !md.is_file() || md.len() > LIMIT {
        return Err(invalid("invalid output type or size"));
    }
    let mut v = Vec::new();
    f.take(LIMIT + 1).read_to_end(&mut v)?;
    if v.len() as u64 != md.len() {
        return Err(invalid("output length changed"));
    }
    Ok(v)
}

struct Invocation<'a> {
    exe: &'a File,
    stdin: &'a File,
    bindings: Vec<(&'static str, &'a File)>,
    args: Vec<&'a str>,
    writable: bool,
}

fn cc<'a>(roles: &'a VerifiedRoles, ir: &'a File) -> io::Result<Invocation<'a>> {
    Ok(Invocation {
        exe: roles.get("clang").ok_or_else(|| invalid("missing clang"))?,
        stdin: ir,
        bindings: Vec::new(),
        writable: true,
        args: vec![
            "clang",
            "-cc1",
            "-triple",
            "x86_64-pc-linux-gnu",
            "-target-cpu",
            "x86-64",
            "-O3",
            "-emit-obj",
            "-x",
            "ir",
            "-o",
            "module.o",
            "-",
        ],
    })
}

fn ld<'a>(roles: &'a VerifiedRoles, obj: &'a File, empty: &'a File) -> io::Result<Invocation<'a>> {
    let mut bindings = vec![("module.o", obj)];
    for role in [
        "crt1.o",
        "crti.o",
        "crtbeginT.o",
        "libgcc.a",
        "libgcc_eh.a",
        "libc.a",
        "crtend.o",
        "crtn.o",
    ] {
        bindings.push((
            role,
            roles
                .get(role)
                .ok_or_else(|| invalid("missing link role"))?,
        ));
    }
    Ok(Invocation {
        exe: roles.get("lld").ok_or_else(|| invalid("missing lld"))?,
        stdin: empty,
        bindings,
        writable: true,
        args: vec![
            "lld",
            "-flavor",
            "gnu",
            "--threads=1",
            "-m",
            "elf_x86_64",
            "-static",
            "--build-id=none",
            "-o",
            "app",
            "/r/crt1.o",
            "/r/crti.o",
            "/r/crtbeginT.o",
            "/r/module.o",
            "--start-group",
            "/r/libgcc.a",
            "/r/libgcc_eh.a",
            "/r/libc.a",
            "--end-group",
            "/r/crtend.o",
            "/r/crtn.o",
        ],
    })
}

fn stage(worker: &os::Worker, base: &Path, inv: Invocation<'_>) -> io::Result<(i32, Scratch)> {
    worker.check()?;
    static_elf(inv.exe)?;
    let abi = landlock_abi()?;
    let d = Scratch::new(base)?;
    let ns = d.0.join("ns");
    let work = d.0.join("work");
    DirBuilder::new().mode(0o700).create(&ns)?;
    DirBuilder::new().mode(0o700).create(&work)?;
    let outdir = File::open(&work)?;
    let log = newfile(&d.0.join("child.log"), 0o600)?;
    // Allocate argv, environment, bind targets and raw pointers BEFORE fork.
    let args = inv
        .args
        .iter()
        .map(|s| cstr(s.as_bytes()))
        .collect::<io::Result<Vec<_>>>()?;
    let env = [
        c"LANG=C",
        c"LC_ALL=C",
        c"TZ=UTC0",
        c"SOURCE_DATE_EPOCH=1718756837",
        c"TMPDIR=/work",
    ];
    let args = Pointers::new(&args);
    let env = Pointers::new(&env);
    let mut mounts = Vec::new();
    mounts.push(os::Binding::new(
        &outdir,
        c"work".to_owned(),
        true,
        inv.writable,
    )?);
    for (name, file) in inv.bindings {
        // All production logical names above are compile-time constants.
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_')
            || matches!(name, "." | "..")
        {
            return Err(invalid("invalid logical input label"));
        }
        mounts.push(os::Binding::new(
            file,
            cstr(format!("r/{name}").as_bytes())?,
            false,
            false,
        )?);
    }
    let original = fs::symlink_metadata(&ns)?;
    let code = os::run(
        worker,
        &os::Launch {
            ns: &cstr(ns.as_os_str().as_bytes())?,
            mounts: &mounts,
            exe: inv.exe,
            stdin: inv.stdin,
            log: &log,
            argv: &args.ptrs,
            env: &env.ptrs,
            abi,
            writable: inv.writable,
        },
    );
    worker.cleanup_root(&ns, (original.dev(), original.ino()))?;
    Ok((code?, d))
}
struct Pointers<'a> {
    ptrs: Vec<*const std::ffi::c_char>,
    _borrow: std::marker::PhantomData<&'a CStr>,
}
impl<'a> Pointers<'a> {
    fn new<T: AsRef<CStr>>(strings: &'a [T]) -> Self {
        Self {
            ptrs: strings
                .iter()
                .map(|s| s.as_ref().as_ptr())
                .chain(std::iter::once(std::ptr::null()))
                .collect(),
            _borrow: std::marker::PhantomData,
        }
    }
}

fn output(stage: (i32, Scratch), name: &'static str) -> io::Result<Vec<u8>> {
    if stage.0 != 0 {
        let mut log = Vec::new();
        File::open(stage.1 .0.join("child.log"))?
            .take(2048)
            .read_to_end(&mut log)?;
        return Err(io::Error::other(format!(
            "fixed stage exited {}: {}",
            stage.0,
            String::from_utf8_lossy(&log)
        )));
    }
    contents(&stage.1 .0.join("work").join(name))
}

type BuildReceipt = (i32, Vec<u8>, Vec<u8>);
struct Selection<'w> {
    worker: &'w os::Worker,
    roles: VerifiedRoles,
}
impl<'w> Selection<'w> {
    fn open(worker: &'w os::Worker, spec: &super::lock::ProfileSpec) -> io::Result<Self> {
        worker.check()?;
        Ok(Self {
            worker,
            roles: VerifiedRoles::open(spec)?,
        })
    }
}
struct Front<'w> {
    worker: &'w os::Worker,
    dir: Scratch,
    object: File,
    bytes: Vec<u8>,
    empty: File,
}
fn front<'w>(s: &Selection<'w>, scratch: &Path, ir: &[u8]) -> io::Result<Front<'w>> {
    s.worker.check()?;
    let dir = Scratch::new(scratch)?;
    let ir = sealed_file(&dir, "input", ir, false)?;
    let empty = sealed_file(&dir, "empty", &[], false)?;
    let bytes = output(stage(s.worker, &dir.0, cc(&s.roles, &ir)?)?, "module.o")?;
    let object = sealed_file(&dir, "object", &bytes, false)?;
    Ok(Front {
        worker: s.worker,
        dir,
        object,
        bytes,
        empty,
    })
}
fn finish(f: &Front<'_>, link: Invocation<'_>) -> io::Result<(i32, Vec<u8>)> {
    let elf = output(stage(f.worker, &f.dir.0, link)?, "app")?;
    let exe = sealed_file(&f.dir, "final", &elf, true)?;
    let (status, _) = stage(
        f.worker,
        &f.dir.0,
        Invocation {
            exe: &exe,
            stdin: &f.empty,
            bindings: Vec::new(),
            args: vec!["app"],
            writable: false,
        },
    )?;
    Ok((status, elf))
}
fn compile_fixture(s: &Selection<'_>, scratch: &Path, ir: &[u8]) -> io::Result<BuildReceipt> {
    let f = front(s, scratch, ir)?;
    let (status, elf) = finish(&f, ld(&s.roles, &f.object, &f.empty)?)?;
    Ok((status, f.bytes, elf))
}
