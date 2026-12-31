//! Minimal zero-dependency OS Platform Abstraction Layer (PAL).
//!
//! Binds POSIX / Linux / BSD primitives directly via `extern "C"` against the
//! system libc with zero external Cargo dependencies:
//! - RAII [`OwnedFd`] with automatic `close` on drop
//! - Monotonic high-resolution clock (`clock_gettime(CLOCK_MONOTONIC)`)
//! - Environment lookup (`getenv`)
//! - Anonymous page-aligned memory mapping (`mmap` / `munmap` via [`MmapRegion`])
//! - Non-blocking pipes (`pipe2` / `pipe` + `fcntl`)
//! - Non-blocking IPv4 loopback TCP sockets (`socket`, `bind`, `listen`, `connect`, `accept`)
//! - File descriptors and positioned / stream I/O (`open`, `read`, `write`, `pread`, `pwrite`)

use std::ffi::{c_char, c_int, c_long, c_uint, c_void, CStr, CString};
use std::fmt;
use std::io;
use std::path::Path;
use std::ptr;

#[cfg(target_os = "linux")]
pub(crate) const CLOCK_MONOTONIC: c_int = 1;
#[cfg(target_os = "macos")]
pub(crate) const CLOCK_MONOTONIC: c_int = 6;
#[cfg(any(target_os = "freebsd", target_os = "openbsd", target_os = "netbsd"))]
pub(crate) const CLOCK_MONOTONIC: c_int = 4;
#[cfg(not(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
)))]
pub(crate) const CLOCK_MONOTONIC: c_int = 1;

pub(crate) const PROT_READ: c_int = 0x1;
pub(crate) const PROT_WRITE: c_int = 0x2;
pub(crate) const MAP_PRIVATE: c_int = 0x02;
#[cfg(target_os = "linux")]
pub(crate) const MAP_ANONYMOUS: c_int = 0x20;
#[cfg(not(target_os = "linux"))]
pub(crate) const MAP_ANONYMOUS: c_int = 0x1000;

#[cfg(target_os = "linux")]
const SC_PAGESIZE: c_int = 30;
#[cfg(target_os = "macos")]
const SC_PAGESIZE: c_int = 29;
#[cfg(any(target_os = "freebsd", target_os = "openbsd", target_os = "netbsd"))]
const SC_PAGESIZE: c_int = 47;
#[cfg(not(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
)))]
const SC_PAGESIZE: c_int = 30;

const AF_INET: c_int = 2;
const SOCK_STREAM: c_int = 1;
const IPPROTO_TCP: c_int = 6;
const TCP_NODELAY: c_int = 1;

#[cfg(target_os = "linux")]
const SOL_SOCKET: c_int = 1;
#[cfg(not(target_os = "linux"))]
const SOL_SOCKET: c_int = 0xffff;

#[cfg(target_os = "linux")]
const SO_REUSEADDR: c_int = 2;
#[cfg(not(target_os = "linux"))]
const SO_REUSEADDR: c_int = 0x0004;

#[cfg(target_os = "linux")]
const SO_ERROR: c_int = 4;
#[cfg(not(target_os = "linux"))]
const SO_ERROR: c_int = 0x1007;

#[cfg(target_os = "linux")]
pub(crate) const SOCK_NONBLOCK: c_int = 0x800;
#[cfg(target_os = "linux")]
pub(crate) const SOCK_CLOEXEC: c_int = 0x80000;

const F_GETFD: c_int = 1;
const F_SETFD: c_int = 2;
const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const FD_CLOEXEC: c_int = 1;

const O_RDONLY: c_int = 0;
const O_WRONLY: c_int = 1;
const O_RDWR: c_int = 2;

#[cfg(target_os = "linux")]
const O_CREAT: c_int = 0x40;
#[cfg(not(target_os = "linux"))]
const O_CREAT: c_int = 0x200;

#[cfg(target_os = "linux")]
const O_TRUNC: c_int = 0x200;
#[cfg(not(target_os = "linux"))]
const O_TRUNC: c_int = 0x400;

#[cfg(target_os = "linux")]
const O_NONBLOCK: c_int = 0x800;
#[cfg(not(target_os = "linux"))]
const O_NONBLOCK: c_int = 0x4;

#[cfg(target_os = "linux")]
const O_CLOEXEC: c_int = 0x80000;
#[cfg(not(target_os = "linux"))]
const O_CLOEXEC: c_int = 0x1000000;

#[cfg(target_os = "linux")]
pub(crate) const EINTR: i32 = 4;
#[cfg(not(target_os = "linux"))]
pub(crate) const EINTR: i32 = 4;

#[cfg(target_os = "linux")]
pub(crate) const EAGAIN: i32 = 11;
#[cfg(not(target_os = "linux"))]
pub(crate) const EAGAIN: i32 = 35;

#[cfg(target_os = "linux")]
const EINPROGRESS: i32 = 115;
#[cfg(not(target_os = "linux"))]
const EINPROGRESS: i32 = 36;

const POLLOUT: i16 = 0x0004;

#[repr(C)]
#[derive(Clone, Copy)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct SockAddrIn {
    sin_family: u16,
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [u8; 8],
}

#[cfg(not(target_os = "linux"))]
#[repr(C)]
#[derive(Clone, Copy)]
struct SockAddrIn {
    sin_len: u8,
    sin_family: u8,
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [u8; 8],
}

impl SockAddrIn {
    fn from_v4(ip: [u8; 4], port: u16) -> Self {
        let addr_u32 = u32::from_be_bytes(ip);
        #[cfg(target_os = "linux")]
        {
            Self {
                sin_family: AF_INET as u16,
                sin_port: port.to_be(),
                sin_addr: addr_u32.to_be(),
                sin_zero: [0; 8],
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {
                sin_len: std::mem::size_of::<Self>() as u8,
                sin_family: AF_INET as u8,
                sin_port: port.to_be(),
                sin_addr: addr_u32.to_be(),
                sin_zero: [0; 8],
            }
        }
    }

    fn loopback(port: u16) -> Self {
        Self::from_v4([127, 0, 0, 1], port)
    }
}

unsafe extern "C" {
    fn getenv(name: *const c_char) -> *const c_char;
}

#[cfg(unix)]
unsafe extern "C" {
    fn close(fd: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn pwrite(fd: c_int, buf: *const c_void, count: usize, offset: i64) -> isize;
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
    fn sysconf(name: c_int) -> c_long;
    pub(crate) fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    pub(crate) fn munmap(addr: *mut c_void, length: usize) -> c_int;
    #[cfg(target_os = "linux")]
    fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    #[cfg(not(target_os = "linux"))]
    fn pipe(fds: *mut c_int) -> c_int;
    fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
    fn setsockopt(
        sockfd: c_int,
        level: c_int,
        optname: c_int,
        optval: *const c_void,
        optlen: u32,
    ) -> c_int;
    fn getsockopt(
        sockfd: c_int,
        level: c_int,
        optname: c_int,
        optval: *mut c_void,
        optlen: *mut u32,
    ) -> c_int;
    fn bind(sockfd: c_int, addr: *const SockAddrIn, addrlen: u32) -> c_int;
    fn listen(sockfd: c_int, backlog: c_int) -> c_int;
    fn getsockname(sockfd: c_int, addr: *mut SockAddrIn, addrlen: *mut u32) -> c_int;
    fn connect(sockfd: c_int, addr: *const SockAddrIn, addrlen: u32) -> c_int;
    #[cfg(target_os = "linux")]
    fn accept4(sockfd: c_int, addr: *mut c_void, addrlen: *mut u32, flags: c_int) -> c_int;
    #[cfg(not(target_os = "linux"))]
    fn accept(sockfd: c_int, addr: *mut c_void, addrlen: *mut u32) -> c_int;
    fn poll(fds: *mut PollFd, nfds: c_uint, timeout: c_int) -> c_int;
}

#[cfg(unix)]
unsafe fn posix_open(path: *const c_char, oflag: c_int, mode: c_uint) -> c_int {
    unsafe { open(path, oflag, mode) }
}

#[cfg(not(unix))]
unsafe fn posix_open(_path: *const c_char, _oflag: c_int, _mode: c_uint) -> c_int {
    -1
}

#[cfg(unix)]
unsafe fn posix_fcntl_get(fd: c_int, cmd: c_int) -> c_int {
    unsafe { fcntl(fd, cmd) }
}

#[cfg(not(unix))]
unsafe fn posix_fcntl_get(_fd: c_int, _cmd: c_int) -> c_int {
    -1
}

#[cfg(unix)]
unsafe fn posix_fcntl_set(fd: c_int, cmd: c_int, arg: c_int) -> c_int {
    unsafe { fcntl(fd, cmd, arg) }
}

#[cfg(not(unix))]
unsafe fn posix_fcntl_set(_fd: c_int, _cmd: c_int, _arg: c_int) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn close(_fd: c_int) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn read(_fd: c_int, _buf: *mut c_void, _count: usize) -> isize {
    -1
}

#[cfg(not(unix))]
unsafe fn write(_fd: c_int, _buf: *const c_void, _count: usize) -> isize {
    -1
}

#[cfg(not(unix))]
unsafe fn pread(_fd: c_int, _buf: *mut c_void, _count: usize, _offset: i64) -> isize {
    -1
}

#[cfg(not(unix))]
unsafe fn pwrite(_fd: c_int, _buf: *const c_void, _count: usize, _offset: i64) -> isize {
    -1
}

#[cfg(not(unix))]
unsafe fn clock_gettime(_clk_id: c_int, _tp: *mut Timespec) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn sysconf(_name: c_int) -> c_long {
    -1
}

#[cfg(not(unix))]
pub(crate) unsafe fn mmap(
    _addr: *mut c_void,
    _length: usize,
    _prot: c_int,
    _flags: c_int,
    _fd: c_int,
    _offset: isize,
) -> *mut c_void {
    (!0usize) as *mut c_void
}

#[cfg(not(unix))]
pub(crate) unsafe fn munmap(_addr: *mut c_void, _length: usize) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn pipe(_fds: *mut c_int) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn socket(_domain: c_int, _ty: c_int, _protocol: c_int) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn setsockopt(
    _sockfd: c_int,
    _level: c_int,
    _optname: c_int,
    _optval: *const c_void,
    _optlen: u32,
) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn getsockopt(
    _sockfd: c_int,
    _level: c_int,
    _optname: c_int,
    _optval: *mut c_void,
    _optlen: *mut u32,
) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn bind(_sockfd: c_int, _addr: *const SockAddrIn, _addrlen: u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn listen(_sockfd: c_int, _backlog: c_int) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn getsockname(_sockfd: c_int, _addr: *mut SockAddrIn, _addrlen: *mut u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn connect(_sockfd: c_int, _addr: *const SockAddrIn, _addrlen: u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn accept(_sockfd: c_int, _addr: *mut c_void, _addrlen: *mut u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn poll(_fds: *mut PollFd, _nfds: c_uint, _timeout: c_int) -> c_int {
    -1
}

/// Converts a positive POSIX `errno` value into an [`io::Error`].
pub fn errno_to_io_error(errno: i32) -> io::Error {
    io::Error::from_raw_os_error(errno)
}

/// Returns the host OS virtual memory page size in bytes (always a power of two, `>= 4096`).
pub fn page_size() -> usize {
    let raw = unsafe { sysconf(SC_PAGESIZE) };
    if raw > 0 {
        let sz = raw as usize;
        if sz.is_power_of_two() && sz >= 4096 {
            return sz;
        }
    }
    4096
}

fn align_up(val: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    val.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// RAII wrapper over a POSIX raw file descriptor that closes the descriptor on [`Drop`].
pub struct OwnedFd {
    fd: i32,
}

impl OwnedFd {
    /// Takes ownership of an already-open raw POSIX file descriptor.
    ///
    /// # Safety
    /// `fd` must be a valid, uniquely owned open file descriptor that will not be
    /// closed elsewhere while this `OwnedFd` exists.
    pub unsafe fn from_raw_fd(fd: i32) -> io::Result<Self> {
        if fd < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid negative raw file descriptor: {fd}"),
            ));
        }
        Ok(Self { fd })
    }

    /// Returns the underlying raw POSIX file descriptor without transferring ownership.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd
    }

    /// Releases ownership and returns the raw POSIX file descriptor without closing it.
    pub fn into_raw_fd(mut self) -> i32 {
        let raw = self.fd;
        self.fd = -1;
        raw
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.fd >= 0 {
            let fd = self.fd;
            self.fd = -1;
            unsafe {
                close(fd);
            }
        }
    }
}

impl fmt::Debug for OwnedFd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedFd").field("fd", &self.fd).finish()
    }
}

/// Sets or clears `O_NONBLOCK` on an open file descriptor.
pub fn set_nonblocking(fd: i32, nonblocking: bool) -> io::Result<()> {
    let flags = unsafe { posix_fcntl_get(fd, F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    let next = if nonblocking {
        flags | O_NONBLOCK
    } else {
        flags & !O_NONBLOCK
    };
    if unsafe { posix_fcntl_set(fd, F_SETFL, next) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Sets `FD_CLOEXEC` on an open file descriptor.
pub fn set_cloexec(fd: i32) -> io::Result<()> {
    let flags = unsafe { posix_fcntl_get(fd, F_GETFD) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if unsafe { posix_fcntl_set(fd, F_SETFD, flags | FD_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Best-effort enable `TCP_NODELAY` on a TCP socket descriptor.
pub(crate) fn set_tcp_nodelay(fd: i32) {
    let on: c_int = 1;
    unsafe {
        setsockopt(
            fd,
            IPPROTO_TCP,
            TCP_NODELAY,
            (&on as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as u32,
        );
    }
}

/// Returns a monotonic timestamp in nanoseconds via `clock_gettime(CLOCK_MONOTONIC)`.
pub fn clock_monotonic_ns() -> u64 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let rc = unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return 0;
    }
    let secs = (ts.tv_sec.max(0)) as u64;
    let nsecs = (ts.tv_nsec.max(0)) as u64;
    secs.saturating_mul(1_000_000_000).saturating_add(nsecs)
}

/// Looks up an environment variable directly via POSIX `getenv`.
pub fn env_get(key: &str) -> Option<String> {
    let c_key = CString::new(key).ok()?;
    let ptr = unsafe { getenv(c_key.as_ptr()) };
    if ptr.is_null() {
        return None;
    }
    let c_str = unsafe { CStr::from_ptr(ptr) };
    Some(c_str.to_string_lossy().into_owned())
}

/// An owned anonymous read/write memory mapping backed by `mmap` / `munmap`.
pub struct MmapRegion {
    ptr: *mut u8,
    len: usize,
    mapped_len: usize,
}

// SAFETY: `MmapRegion` uniquely owns its anonymous virtual memory range and
// releases it exclusively on `Drop`.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    /// Requested logical byte length of the mapping.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the requested logical byte length is zero.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Actual page-aligned virtual memory footprint allocated from the OS.
    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    /// Base read-only pointer to the mapped memory.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    /// Base mutable pointer to the mapped memory.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Views the requested `[0..len]` bytes as an immutable slice.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Views the requested `[0..len]` bytes as a mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.mapped_len > 0 {
            unsafe {
                munmap(self.ptr.cast::<c_void>(), self.mapped_len);
            }
            self.ptr = ptr::null_mut();
            self.mapped_len = 0;
            self.len = 0;
        }
    }
}

impl fmt::Debug for MmapRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MmapRegion")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("mapped_len", &self.mapped_len)
            .finish()
    }
}

/// Allocates a private, anonymous, zero-initialized read/write memory mapping.
pub fn anon_mmap(len: usize) -> io::Result<MmapRegion> {
    if len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "anon_mmap length must be greater than zero",
        ));
    }
    let page = page_size();
    let mapped_len = align_up(len, page).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "anon_mmap length overflow when aligning to page size",
        )
    })?;
    let raw = unsafe {
        mmap(
            ptr::null_mut(),
            mapped_len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    let map_failed = (!0usize) as *mut c_void;
    if raw.is_null() || raw == map_failed {
        return Err(io::Error::last_os_error());
    }
    Ok(MmapRegion {
        ptr: raw.cast::<u8>(),
        len,
        mapped_len,
    })
}

/// Creates a non-blocking, close-on-exec POSIX pipe returning `(read_end, write_end)`.
pub fn pipe_nonblock() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1 as c_int; 2];
    #[cfg(target_os = "linux")]
    {
        if unsafe { pipe2(fds.as_mut_ptr(), O_NONBLOCK | O_CLOEXEC) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let r = unsafe { OwnedFd::from_raw_fd(fds[0]) }?;
        let w = unsafe { OwnedFd::from_raw_fd(fds[1]) }?;
        set_nonblocking(r.as_raw_fd(), true)?;
        set_nonblocking(w.as_raw_fd(), true)?;
        set_cloexec(r.as_raw_fd())?;
        set_cloexec(w.as_raw_fd())?;
        return Ok((r, w));
    }

    #[cfg(target_os = "linux")]
    {
        let r = unsafe { OwnedFd::from_raw_fd(fds[0]) }?;
        let w = unsafe { OwnedFd::from_raw_fd(fds[1]) }?;
        Ok((r, w))
    }
}

/// Creates a non-blocking IPv4 TCP listener bound to `ip:port`.
///
/// Passing `port == 0` binds an OS-chosen ephemeral port and returns `(listener, actual_port)`.
pub fn tcp_listen_v4(ip: [u8; 4], port: u16) -> io::Result<(OwnedFd, u16)> {
    #[cfg(target_os = "linux")]
    let raw_fd = unsafe { socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
    #[cfg(not(target_os = "linux"))]
    let raw_fd = unsafe { socket(AF_INET, SOCK_STREAM, 0) };

    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) }?;

    #[cfg(not(target_os = "linux"))]
    {
        set_nonblocking(fd.as_raw_fd(), true)?;
        set_cloexec(fd.as_raw_fd())?;
    }

    let reuse: c_int = 1;
    if unsafe {
        setsockopt(
            fd.as_raw_fd(),
            SOL_SOCKET,
            SO_REUSEADDR,
            (&reuse as *const c_int).cast::<c_void>(),
            std::mem::size_of::<c_int>() as u32,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    set_tcp_nodelay(fd.as_raw_fd());

    let addr = SockAddrIn::from_v4(ip, port);
    if unsafe {
        bind(
            fd.as_raw_fd(),
            &addr,
            std::mem::size_of::<SockAddrIn>() as u32,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }

    if unsafe { listen(fd.as_raw_fd(), 128) } != 0 {
        return Err(io::Error::last_os_error());
    }

    let mut bound = SockAddrIn::from_v4(ip, 0);
    let mut len = std::mem::size_of::<SockAddrIn>() as u32;
    if unsafe { getsockname(fd.as_raw_fd(), &mut bound, &mut len) } != 0 {
        return Err(io::Error::last_os_error());
    }

    Ok((fd, u16::from_be(bound.sin_port)))
}

/// Creates a non-blocking IPv4 loopback TCP listener bound to `127.0.0.1:port`.
///
/// Passing `port == 0` binds an OS-chosen ephemeral port and returns `(listener, actual_port)`.
pub fn tcp_listen_loopback(port: u16) -> io::Result<(OwnedFd, u16)> {
    tcp_listen_v4([127, 0, 0, 1], port)
}

/// Connects a non-blocking IPv4 TCP socket to `127.0.0.1:port`.
///
/// If the kernel initiates a non-blocking handshake (`EINPROGRESS`), waits until
/// the loopback socket becomes writable and checks `SO_ERROR` before returning.
pub fn tcp_connect_loopback(port: u16) -> io::Result<OwnedFd> {
    #[cfg(target_os = "linux")]
    let raw_fd = unsafe { socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
    #[cfg(not(target_os = "linux"))]
    let raw_fd = unsafe { socket(AF_INET, SOCK_STREAM, 0) };

    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) }?;

    #[cfg(not(target_os = "linux"))]
    {
        set_nonblocking(fd.as_raw_fd(), true)?;
        set_cloexec(fd.as_raw_fd())?;
    }
    set_tcp_nodelay(fd.as_raw_fd());

    let addr = SockAddrIn::loopback(port);
    let rc = unsafe {
        connect(
            fd.as_raw_fd(),
            &addr,
            std::mem::size_of::<SockAddrIn>() as u32,
        )
    };
    if rc != 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(EINPROGRESS) {
            return Err(err);
        }
        // Complete loopback handshake readiness check.
        let mut pfd = PollFd {
            fd: fd.as_raw_fd(),
            events: POLLOUT,
            revents: 0,
        };
        loop {
            let prc = unsafe { poll(&mut pfd, 1, 5_000) };
            if prc < 0 {
                let perr = io::Error::last_os_error();
                if perr.raw_os_error() == Some(EINTR) {
                    continue;
                }
                return Err(perr);
            }
            if prc == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "tcp_connect_loopback timed out waiting for handshake",
                ));
            }
            break;
        }
        let mut so_err: c_int = 0;
        let mut so_len = std::mem::size_of::<c_int>() as u32;
        if unsafe {
            getsockopt(
                fd.as_raw_fd(),
                SOL_SOCKET,
                SO_ERROR,
                (&mut so_err as *mut c_int).cast::<c_void>(),
                &mut so_len,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        if so_err != 0 {
            return Err(errno_to_io_error(so_err));
        }
    }

    Ok(fd)
}

/// Attempts a non-blocking accept on a listening TCP socket descriptor.
///
/// Returns `Ok(None)` when no incoming connection is queued (`EAGAIN` / `EWOULDBLOCK`).
pub fn tcp_accept_nonblock(listener: i32) -> io::Result<Option<OwnedFd>> {
    loop {
        #[cfg(target_os = "linux")]
        let raw = unsafe {
            accept4(
                listener,
                ptr::null_mut(),
                ptr::null_mut(),
                SOCK_NONBLOCK | SOCK_CLOEXEC,
            )
        };
        #[cfg(not(target_os = "linux"))]
        let raw = unsafe { accept(listener, ptr::null_mut(), ptr::null_mut()) };

        if raw < 0 {
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(e) if e == EINTR => continue,
                Some(e) if e == EAGAIN => return Ok(None),
                _ if err.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                _ => return Err(err),
            }
        }
        let conn = unsafe { OwnedFd::from_raw_fd(raw) }?;
        #[cfg(not(target_os = "linux"))]
        {
            set_nonblocking(conn.as_raw_fd(), true)?;
            set_cloexec(conn.as_raw_fd())?;
        }
        set_tcp_nodelay(conn.as_raw_fd());
        return Ok(Some(conn));
    }
}

/// Access mode for [`open_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    ReadOnly,
    WriteCreateTrunc,
    ReadWriteCreate,
    ReadWriteCreateTrunc,
}

/// Opens a file path directly via POSIX `open` with `O_CLOEXEC`.
pub fn open_file(path: &Path, mode: OpenMode) -> io::Result<OwnedFd> {
    let path_str = path.to_str().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "path is not valid UTF-8 for POSIX open",
        )
    })?;
    let c_path = CString::new(path_str).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "path contains interior NUL byte",
        )
    })?;
    let flags = match mode {
        OpenMode::ReadOnly => O_RDONLY | O_CLOEXEC,
        OpenMode::WriteCreateTrunc => O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
        OpenMode::ReadWriteCreate => O_RDWR | O_CREAT | O_CLOEXEC,
        OpenMode::ReadWriteCreateTrunc => O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC,
    };
    let raw = unsafe { posix_open(c_path.as_ptr(), flags, 0o644 as c_uint) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    unsafe { OwnedFd::from_raw_fd(raw) }
}

/// Reads up to `buf.len()` bytes from `fd` at its current position, retrying on `EINTR`.
pub fn read_fd(fd: i32, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        let rc = unsafe { read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(rc as usize);
    }
}

/// Writes up to `buf.len()` bytes to `fd` at its current position, retrying on `EINTR`.
pub fn write_fd(fd: i32, buf: &[u8]) -> io::Result<usize> {
    loop {
        let rc = unsafe { write(fd, buf.as_ptr().cast::<c_void>(), buf.len()) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(rc as usize);
    }
}

/// Reads up to `buf.len()` bytes from `fd` at explicit byte `offset` via `pread`.
pub fn pread_fd(fd: i32, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    let off = i64::try_from(offset).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, "pread offset exceeds i64::MAX")
    })?;
    loop {
        let rc = unsafe { pread(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len(), off) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(rc as usize);
    }
}

/// Writes up to `buf.len()` bytes to `fd` at explicit byte `offset` via `pwrite`.
pub fn pwrite_fd(fd: i32, buf: &[u8], offset: u64) -> io::Result<usize> {
    let off = i64::try_from(offset).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "pwrite offset exceeds i64::MAX",
        )
    })?;
    loop {
        let rc = unsafe { pwrite(fd, buf.as_ptr().cast::<c_void>(), buf.len(), off) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(rc as usize);
    }
}
