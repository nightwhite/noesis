//! Private unprivileged Linux x86-64 launcher. No external setup executable,
//! daemon, host mount change or global policy change. All mount operations are
//! AFTER unshare of user + mount + network namespaces and private propagation.
//! Never run the requested tool if a required syscall, rule or binding fails.
use super::*;
use std::ffi::{c_char, c_int, c_long, c_ulong, c_void};
use std::ptr::null;

pub(super) const NOFOLLOW: i32 = 0x20000;
pub(super) const NONBLOCK: i32 = 0x800;
const CLOEXEC: i32 = 0x80000;
const BIND: usize = 4096;
const RDONLY: usize = 1;
const NOSUID: usize = 2;
const NODEV: usize = 4;
const NOEXEC: usize = 8;
extern "C" {
    fn syscall(n: c_long, ...) -> c_long;
    pub(super) fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn write(fd: c_int, buf: *const c_void, n: usize) -> isize;
    fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    fn dup3(old: c_int, new: c_int, flags: c_int) -> c_int;
    fn fork() -> c_int;
    fn _exit(status: c_int) -> !;
    fn waitpid(pid: c_int, status: *mut c_int, flags: c_int) -> c_int;
    fn geteuid() -> u32;
    fn getegid() -> u32;
    fn umask(mode: u32) -> u32;
    fn mkdir(path: *const c_char, mode: u32) -> c_int;
    fn chdir(path: *const c_char) -> c_int;
    fn chroot(path: *const c_char) -> c_int;
    fn mount(
        source: *const c_char,
        target: *const c_char,
        fstype: *const c_char,
        flags: c_ulong,
        data: *const c_void,
    ) -> c_int;
    fn prctl(option: c_int, ...) -> c_int;
    fn umount2(path: *const c_char, flags: c_int) -> c_int;
    fn ioctl(fd: c_int, cmd: c_ulong, ...) -> c_int;
    fn __errno_location() -> *mut c_int;
}

pub(super) fn effective_uid() -> u32 {
    unsafe { geteuid() }
}

pub(super) fn landlock_abi() -> io::Result<i64> {
    // landlock_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION).
    let n = unsafe { syscall(444, null::<c_void>(), 0usize, 1u32) };
    if n < 0 {
        Err(io::Error::last_os_error())
    } else if (4..=8).contains(&n) {
        Ok(n)
    } else {
        Err(invalid("unreviewed Landlock ABI"))
    }
}
pub(super) fn enroll(file: &File, expected: &[u8; 32]) -> io::Result<()> {
    let mut enable = [0u32; 32];
    enable[0] = 1;
    enable[1] = 1;
    enable[2] = 4096;
    // Linux UAPI fsverity_enable_arg (no salt/signature).
    if unsafe { ioctl(file.as_raw_fd(), 0x40806685, enable.as_ptr()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    require_digest(file, expected)
}
pub(super) fn require_digest(file: &File, expected: &[u8; 32]) -> io::Result<()> {
    if &measure(file)? != expected {
        return Err(invalid("intermediate verity descriptor mismatch"));
    }
    Ok(())
}

pub(super) fn measure(file: &File) -> io::Result<[u8; 32]> {
    let mut m = [0u8; 36];
    m[2..4].copy_from_slice(&32u16.to_ne_bytes());
    if unsafe { ioctl(file.as_raw_fd(), 0xc0046686, m.as_mut_ptr()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    if m[..4] != [1, 0, 32, 0] {
        return Err(invalid("unsupported verity digest"));
    }
    Ok(m[4..].try_into().unwrap())
}

pub(super) struct Binding {
    src: CString,
    target: CString,
    dev: u64,
    ino: u64,
    dir: bool,
    writable: bool,
}
impl Binding {
    pub(super) fn new(f: &File, target: CString, dir: bool, writable: bool) -> io::Result<Self> {
        let m = f.metadata()?;
        if (dir && !m.is_dir()) || (!dir && !m.is_file()) {
            return Err(invalid("wrong input binding type"));
        }
        Ok(Self {
            src: cstr(format!("/proc/self/fd/{}", f.as_raw_fd()).as_bytes())?,
            target,
            dev: m.dev(),
            ino: m.ino(),
            dir,
            writable,
        })
    }
}
pub(super) struct Launch<'a> {
    pub ns: &'a CStr,
    pub mounts: &'a [Binding],
    pub exe: &'a File,
    pub stdin: &'a File,
    pub log: &'a File,
    pub argv: &'a [*const c_char],
    pub env: &'a [*const c_char],
    pub abi: i64,
    pub writable: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ins {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}
fn ins(code: u16, jt: u8, jf: u8, k: u32) -> Ins {
    Ins { code, jt, jf, k }
}
#[repr(C)]
struct Program {
    len: u16,
    filter: *const Ins,
}
const ALLOW: u32 = 0x7fff0000;
const EPERM: u32 = 0x00050001;
fn policy() -> Vec<Ins> {
    // seccomp_data: nr @0, arch @4, args @16; native LP64 x86-64 only.
    let mut v = vec![
        ins(0x20, 0, 0, 4),
        ins(0x15, 1, 0, 0xc000003e),
        ins(6, 0, 0, 0x80000000),
        ins(0x20, 0, 0, 0),
        ins(0x35, 0, 1, 0x40000000),
        ins(6, 0, 0, 0x80000000),
    ];
    // Restrict execveat to the launcher-only CLOEXEC FD and AT_EMPTY_PATH.
    // After successful exec, the file is no longer accessible anywhere in the
    // root and Landlock grants execution ONLY on that original inode.
    let mut check = |nr: u32, fields: &[(u32, u32)]| {
        v.push(ins(0x15, 0, (3 * fields.len() + 1) as u8, nr));
        for &(offset, value) in fields {
            v.push(ins(0x20, 0, 0, offset));
            v.push(ins(0x15, 1, 0, value));
            v.push(ins(6, 0, 0, EPERM));
        }
        v.push(ins(6, 0, 0, ALLOW));
    };
    check(322, &[(16, 3), (48, 0x1000)]);
    // prlimit64: query self only, no mutation or information on other PIDs.
    check(302, &[(16, 0), (32, 0), (36, 0)]);
    // fcntl: descriptor/flags inspection and CLOEXEC operations; no signaling,
    // ownership, lease or lock APIs.
    let mut choices = |nr, offset, values: &[u32]| {
        v.push(ins(0x15, 0, (2 * values.len() + 2) as u8, nr));
        v.push(ins(0x20, 0, 0, offset));
        for &value in values {
            v.push(ins(0x15, 0, 1, value));
            v.push(ins(6, 0, 0, ALLOW));
        }
        v.push(ins(6, 0, 0, EPERM));
    };
    choices(72, 24, &[1, 2, 3, 1030]);
    // Fixed RTC/monotonic and self CPU clocks only, never another task's clock.
    choices(228, 16, &[0, 1, 2, 3, 4, 5, 6, 7]);
    // File, mapping, signal, glibc thread-local initialization, identity of
    // self, and private working-directory operations for fixed static tools.
    // Path metadata syscalls can resolve ONLY the new root (no /proc, sysfs,
    // host /etc, other tasks or directory FDs). Entropy can be used by libc /
    // temp-name generation; never rely on it as an input to the cache key.
    const SIMPLE: &[u32] = &[
        0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 24, 25, 28, 32, 33, 39,
        60, 74, 75, 77, 78, 79, 82, 89, 102, 104, 107, 108, 131, 158, 186, 202, 217, 218, 231, 257,
        262, 263, 264, 267, 269, 273, 292, 316, 318, 332, 334, 436, 439,
    ];
    for &n in SIMPLE {
        v.push(ins(0x15, 0, 1, n));
        v.push(ins(6, 0, 0, ALLOW));
    }
    // No socket creation, network, process creation, path exec, mount/chroot,
    // arbitrary ioctl, kernel event/tracing interfaces, signal-to-PID, etc.
    v.push(ins(6, 0, 0, EPERM));
    v
}

fn high(f: &File) -> io::Result<File> {
    let n = unsafe { fcntl(f.as_raw_fd(), 1030, 10) };
    if n < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { File::from_raw_fd(n) })
    }
}

// Only the outer non-root test chooses the fixed trusted child test and
// small input allowlist. No cwd, SDK, scratch or unrelated descriptors are
// carried across exec. The command becomes UID 0 ONLY in its own new user ns.
pub(super) fn launch_worker(cmd: &mut std::process::Command) -> io::Result<std::process::Output> {
    use std::os::unix::process::CommandExt;
    let uid = unsafe { geteuid() };
    let gid = unsafe { getegid() };
    if uid == 0 || gid == 0 {
        return Err(invalid("qualification requires non-root operator uid/gid"));
    }
    let um = format!("0 {uid} 1\n");
    let gm = format!("0 {gid} 1\n");
    unsafe {
        cmd.pre_exec(move || {
            if syscall(272, 0x10000000u32) < 0 {
                return Err(io::Error::last_os_error());
            }
            write_mapping(c"/proc/self/setgroups", b"deny")?;
            write_mapping(c"/proc/self/uid_map", um.as_bytes())?;
            write_mapping(c"/proc/self/gid_map", gm.as_bytes())?;
            if syscall(436, 3u32, u32::MAX, 4u32) < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd.output()
}

unsafe fn write_mapping(path: &CStr, bytes: &[u8]) -> io::Result<()> {
    let fd = open(path.as_ptr(), 1 | CLOEXEC);
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let count = write(fd, bytes.as_ptr().cast(), bytes.len());
    let err = if count != bytes.len() as isize {
        Some(io::Error::last_os_error())
    } else {
        None
    };
    let rc = close(fd);
    if let Some(e) = err {
        return Err(e);
    }
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) struct Worker {
    mount_inode: (u64, u64),
    // mount/net namespaces and fs_struct belong to this trusted worker thread.
    _thread_local: std::marker::PhantomData<std::rc::Rc<()>>,
}
fn namespace(path: &str) -> io::Result<(u64, u64)> {
    let m = fs::metadata(path)?;
    Ok((m.dev(), m.ino()))
}
impl Worker {
    pub(super) fn enter() -> io::Result<Self> {
        // Direct invocation of the inner test is not authority to operate on
        // the caller's namespace. Check real kernel identity maps, not env
        // variables or command-line assertions. Unshare mount/net even then.
        if unsafe { geteuid() } != 0
            || unsafe { getegid() } != 0
            || !operator_map(&fs::read_to_string("/proc/thread-self/uid_map")?)
            || !operator_map(&fs::read_to_string("/proc/thread-self/gid_map")?)
            || fs::read_to_string("/proc/thread-self/setgroups")?.trim() != "deny"
        {
            return Err(invalid(
                "worker needs private, single non-root operator uid/gid mapping",
            ));
        }
        let old = namespace("/proc/thread-self/ns/mnt")?;
        let net = namespace("/proc/thread-self/ns/net")?;
        if unsafe { syscall(272, 0x00020000u32 | 0x40000000) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let mount_inode = namespace("/proc/thread-self/ns/mnt")?;
        if old == mount_inode || net == namespace("/proc/thread-self/ns/net")? {
            return Err(invalid("worker namespaces did not change"));
        }
        if unsafe { mount(null(), c"/".as_ptr(), null(), (1 << 18) | 16384, null()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            mount_inode,
            _thread_local: std::marker::PhantomData,
        })
    }
    pub(super) fn check(&self) -> io::Result<()> {
        if namespace("/proc/thread-self/ns/mnt")? != self.mount_inode {
            return Err(invalid("not in verified private worker namespace"));
        }
        Ok(())
    }
    pub(super) fn cleanup_root(&self, path: &Path, original: (u64, u64)) -> io::Result<()> {
        self.check()?;
        let m = fs::symlink_metadata(path)?;
        if !m.is_dir() {
            return Err(invalid("unexpected private root type"));
        }
        if (m.dev(), m.ino()) == original {
            return Ok(());
        } // failed before tmpfs
        let target = cstr(path.as_os_str().as_bytes())?;
        if unsafe { umount2(target.as_ptr(), 2 | 8) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let m = fs::symlink_metadata(path)?;
        if (m.dev(), m.ino()) != original {
            return Err(invalid("private stage root not detached"));
        }
        Ok(())
    }
}

pub(super) fn run(worker: &Worker, s: &Launch<'_>) -> io::Result<i32> {
    worker.check()?;
    let filter = policy();
    let prog = Program {
        len: filter.len() as u16,
        filter: filter.as_ptr(),
    };
    let mut ends = [-1; 2];
    if unsafe { pipe2(ends.as_mut_ptr(), CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut reader = unsafe { File::from_raw_fd(ends[0]) };
    let writer = unsafe { File::from_raw_fd(ends[1]) };
    let err = high(&writer)?;
    drop(writer);
    let exe = high(s.exe)?;
    let stdin = high(s.stdin)?;
    let log = high(s.log)?;
    let pid = unsafe { fork() };
    if pid < 0 {
        return Err(io::Error::last_os_error());
    }
    if pid == 0 {
        // The child performs no allocation, Rust I/O, formatting, unwinding or
        // locking. Buffers, FDs, argv/envp, BPF and mount layout live in the
        // parent's fork snapshot until execveat/_exit. No user-supplied callback.
        unsafe {
            child(
                s,
                &prog,
                [
                    exe.as_raw_fd(),
                    stdin.as_raw_fd(),
                    log.as_raw_fd(),
                    err.as_raw_fd(),
                ],
            )
        }
    }
    drop(err);
    let mut status = 0;
    loop {
        if unsafe { waitpid(pid, &mut status, 0) } >= 0 {
            break;
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
    let mut record = Vec::new();
    reader.read_to_end(&mut record)?;
    if record.len() == 8 {
        let step = i32::from_ne_bytes(record[..4].try_into().unwrap());
        let errno = i32::from_ne_bytes(record[4..].try_into().unwrap());
        return Err(io::Error::other(format!(
            "closed provider {} (step {step}): {}",
            setup_name(step),
            io::Error::from_raw_os_error(errno)
        )));
    }
    if !record.is_empty() || status & 127 != 0 {
        return Err(io::Error::other(format!(
            "private tool terminated (wait status {status})"
        )));
    }
    Ok((status >> 8) & 255)
}

fn setup_name(step: i32) -> &'static str {
    match step {
        6..=10 => "prepare private root",
        11..=14 => "bind and verify exact role inode",
        15..=17 => "seal and enter private root",
        18..=22 => "drop capabilities",
        23..=26 => "apply Landlock policy",
        27..=30 => "select cwd and close inherited descriptors",
        31 => "apply syscall filter",
        32 => "execute verified descriptor",
        _ => "unknown setup step",
    }
}

#[repr(C, packed)]
struct PathRule {
    rights: u64,
    fd: i32,
}
unsafe fn fail(fd: i32, step: i32) -> ! {
    let b = [step, *__errno_location()];
    write(fd, b.as_ptr().cast(), 8);
    _exit(125)
}
unsafe fn ok(v: i64, err: i32, step: i32) {
    if v < 0 {
        fail(err, step)
    }
}
unsafe fn child(s: &Launch<'_>, policy: &Program, fds: [RawFd; 4]) -> ! {
    let [exe, stdin, log, err] = fds;
    // Fork inherited the trusted worker's *same private mount namespace*:
    // every verified FD and output/root handle originated in it, not in the
    // caller namespace. No namespace switch occurs between open and bind.
    ok(
        mount(
            c"tmpfs".as_ptr(),
            s.ns.as_ptr(),
            c"tmpfs".as_ptr(),
            (NOSUID | NODEV | NOEXEC) as _,
            c"size=1m,nr_inodes=64,mode=0700".as_ptr().cast(),
        ) as i64,
        err,
        6,
    );
    ok(chdir(s.ns.as_ptr()) as i64, err, 7);
    umask(0o077);
    ok(mkdir(c"r".as_ptr(), 0o700) as i64, err, 8);
    for b in s.mounts {
        let target = b.target.as_ptr();
        if b.dir {
            ok(mkdir(target, 0o700) as i64, err, 9);
        } else {
            let f = open(target, 0xC1 | CLOEXEC, 0o600);
            ok(f as i64, err, 10);
            ok(close(f) as i64, err, 10);
        }
        ok(
            mount(b.src.as_ptr(), target, null(), BIND as _, null()) as i64,
            err,
            11,
        );
        let flags = BIND | 32 | NOSUID | NODEV | NOEXEC | if b.writable { 0 } else { RDONLY };
        ok(
            mount(null(), target, null(), flags as _, null()) as i64,
            err,
            12,
        );
        // x86_64 kernel struct stat starts with u64 st_dev, u64 st_ino.
        let f = open(target, 0x200000 | CLOEXEC | NOFOLLOW);
        ok(f as i64, err, 13);
        let mut st = [0u64; 32];
        ok(syscall(5, f, st.as_mut_ptr()), err, 13);
        if st[0] != b.dev || st[1] != b.ino {
            fail(err, 14);
        }
        ok(close(f) as i64, err, 13);
    }
    ok(
        mount(
            null(),
            c".".as_ptr(),
            null(),
            (32 | RDONLY | NOSUID | NODEV | NOEXEC) as _,
            null(),
        ) as i64,
        err,
        15,
    );
    ok(chroot(c".".as_ptr()) as i64, err, 16);
    ok(chdir(c"/".as_ptr()) as i64, err, 17);
    // Prevent Linux UID 0 in the *new namespace* regaining any capability
    // on exec. Empty the bounding, ambient, inheritable, permitted and
    // effective sets; lock NOROOT/NO_SETUID_FIXUP; install no_new_privs.
    ok(prctl(38, 1usize, 0usize, 0usize, 0usize) as i64, err, 18);
    ok(prctl(28, 15usize, 0usize, 0usize, 0usize) as i64, err, 19);
    ok(prctl(47, 4usize, 0usize, 0usize, 0usize) as i64, err, 20);
    for cap in 0..64usize {
        if prctl(24, cap, 0usize, 0usize, 0usize) < 0 {
            if cap > 0 && *__errno_location() == 22 {
                break;
            }
            fail(err, 21);
        }
    }
    let header = [0x20080522u32, 0];
    let caps = [0u32; 6];
    ok(syscall(126, header.as_ptr(), caps.as_ptr()), err, 22);
    let fs = if s.abi >= 5 { 0xffff } else { 0x7fff };
    let attr = [fs, 3u64, 3u64];
    let size = if s.abi >= 6 { 24usize } else { 16 };
    let rules = syscall(444, attr.as_ptr(), size, 0u32);
    ok(rules, err, 23);
    let rule = |fd: i32, rights: u64| {
        let r = PathRule { rights, fd };
        ok(syscall(445, rules, 1i32, &r, 0u32), err, 24);
    };
    rule(exe, 1 | 4);
    for b in s.mounts {
        let f = open(b.target.as_ptr(), 0x200000 | CLOEXEC | NOFOLLOW);
        ok(f as i64, err, 25);
        // Only private work can create/remove regular temporaries and write.
        rule(
            f,
            if b.dir {
                if s.writable {
                    2 | 4 | 8 | 32 | 256 | (1 << 14)
                } else {
                    4 | 8
                }
            } else {
                4
            },
        );
        ok(close(f) as i64, err, 25);
    }
    ok(syscall(446, rules, 0u32), err, 26);
    ok(close(rules as i32) as i64, err, 26);
    ok(chdir(c"/work".as_ptr()) as i64, err, 27);
    ok(dup3(stdin, 0, 0) as i64, err, 28);
    ok(dup3(log, 1, 0) as i64, err, 28);
    ok(dup3(log, 2, 0) as i64, err, 28);
    ok(dup3(exe, 3, CLOEXEC) as i64, err, 29);
    ok(dup3(err, 4, CLOEXEC) as i64, err, 29);
    // Close all inherited descriptors, including high FD numbers; no /proc
    // enumeration, guessed rlimit, or CLOEXEC assumptions about the caller.
    ok(syscall(436, 5u32, u32::MAX, 0u32), 4, 30);
    ok(prctl(22, 2usize, policy, 0usize, 0usize) as i64, 4, 31);
    syscall(
        322,
        3i32,
        c"".as_ptr(),
        s.argv.as_ptr(),
        s.env.as_ptr(),
        0x1000u32,
    );
    fail(4, 32)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Interpret just this provider's four classic-BPF instruction forms. This
    // structural test is NOT a substitute for the required real kernel test.
    fn decision(nr: u32, args: [u64; 6], arch: u32) -> u32 {
        let mut words = [0u32; 16];
        words[0] = nr;
        words[1] = arch;
        for (i, a) in args.iter().enumerate() {
            words[4 + 2 * i] = *a as u32;
            words[5 + 2 * i] = (a >> 32) as u32;
        }
        let program = policy();
        let mut pc = 0;
        let mut acc = 0;
        while pc < program.len() {
            let i = program[pc];
            pc += 1;
            match i.code {
                0x20 => acc = words[(i.k / 4) as usize],
                0x15 => pc += usize::from(if acc == i.k { i.jt } else { i.jf }),
                0x35 => pc += usize::from(if acc >= i.k { i.jt } else { i.jf }),
                6 => return i.k,
                code => panic!("unrecognized instruction {code}"),
            }
        }
        panic!("no terminal decision")
    }
    #[test]
    fn only_selected_descriptor_and_self_clock_operations() {
        let test = |n, args| decision(n, args, 0xc000003e);
        assert_eq!(test(0, [0; 6]), ALLOW); // read
        assert_eq!(test(82, [0; 6]), ALLOW); // native rename: private temp to final output
        assert_eq!(test(41, [0; 6]), EPERM); // socket creation
        assert_eq!(test(59, [0; 6]), EPERM); // path exec
        assert_eq!(test(322, [3, 0, 0, 0, 4096, 0]), ALLOW);
        assert_eq!(test(322, [4, 0, 0, 0, 4096, 0]), EPERM);
        assert_eq!(test(322, [3, 0, 0, 0, 0, 0]), EPERM);
        assert_eq!(test(72, [3, 1, 0, 0, 0, 0]), ALLOW); // F_GETFD
        assert_eq!(test(72, [3, 8, 0, 0, 0, 0]), EPERM); // non-descriptor operation
        assert_eq!(test(302, [0; 6]), ALLOW);
        assert_eq!(test(302, [1, 0, 0, 0, 0, 0]), EPERM);
        assert_eq!(test(302, [0, 0, 1, 0, 0, 0]), EPERM);
        assert_eq!(test(228, [1, 0, 0, 0, 0, 0]), ALLOW); // CLOCK_MONOTONIC
        assert_eq!(test(228, [u64::MAX, 0, 0, 0, 0, 0]), EPERM); // unknown/encoded clock
        assert_ne!(decision(0, [0; 6], 0), ALLOW);
    }
}

fn operator_map(text: &str) -> bool {
    let mut words = text.split_ascii_whitespace();
    words.next() == Some("0")
        && words
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .is_some_and(|id| id != 0)
        && words.next() == Some("1")
        && words.next().is_none()
}
#[cfg(test)]
#[test]
fn worker_requires_single_nonroot_operator_mapping() {
    assert!(operator_map("0 1000 1\n"));
    assert!(!operator_map("0 0 4294967295\n"));
    assert!(!operator_map("0 0 1\n"));
    assert!(!operator_map("0 1000 1\n1 1001 1\n"));
}
