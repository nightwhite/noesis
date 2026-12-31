//! `noesis::std::net` — Zero-Copy Completion-Ring Networking Primitives.
//!
//! Built directly on top of [`crate::io_pal`] (`CompletionRing`, `OwnedBuf`, `OwnedFd`)
//! with zero external Cargo dependencies:
//! - [`AsyncTcpListener`] & [`AsyncTcpStream`]: Loopback IPv4 TCP over `CompletionRing`
//!   (`io_uring` / `epoll` / `kqueue`) enforcing move-only [`OwnedBuf`] zero-copy I/O.
//! - [`UdpEndpoint`]: Real IPv4 `SOCK_DGRAM` UDP sockets supporting ephemeral `127.0.0.1:0`
//!   binding, datagram `send_to` / `recv_from`, and completion-ring `recv_from_owned`.
//! - [`UnixDomainListener`] & [`UnixDomainStream`]: Real POSIX `AF_UNIX` stream sockets
//!   with completion-ring zero-copy I/O and automatic socket path cleanup on [`Drop`].

use std::ffi::{c_int, c_uint, c_void};
use std::fmt;
use std::io;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::io_pal::os::{
    errno_to_io_error, read_fd, tcp_accept_nonblock, tcp_connect_loopback, tcp_listen_v4, write_fd,
    OwnedFd,
};
#[cfg(not(target_os = "linux"))]
use crate::io_pal::os::{set_cloexec, set_nonblocking};
use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::CompletionRing;

const AF_UNIX: c_int = 1;
const AF_INET: c_int = 2;
const SOCK_STREAM: c_int = 1;
const SOCK_DGRAM: c_int = 2;
const SHUT_WR: c_int = 1;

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
const SOCK_NONBLOCK: c_int = 0x800;
#[cfg(target_os = "linux")]
const SOCK_CLOEXEC: c_int = 0x80000;

const EINTR: i32 = 4;
#[cfg(target_os = "linux")]
const EAGAIN: i32 = 11;
#[cfg(not(target_os = "linux"))]
const EAGAIN: i32 = 35;

#[cfg(target_os = "linux")]
const EINPROGRESS: i32 = 115;
#[cfg(not(target_os = "linux"))]
const EINPROGRESS: i32 = 36;

const POLLIN: i16 = 0x0001;
const POLLOUT: i16 = 0x0004;

static NEXT_NET_TOKEN: AtomicU64 = AtomicU64::new(0x1000);

fn next_net_token() -> u64 {
    NEXT_NET_TOKEN.fetch_add(1, Ordering::Relaxed)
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
    fn from_v4(addr: SocketAddrV4) -> Self {
        let ip_be = u32::from(*addr.ip()).to_be();
        let port_be = addr.port().to_be();
        #[cfg(target_os = "linux")]
        {
            Self {
                sin_family: AF_INET as u16,
                sin_port: port_be,
                sin_addr: ip_be,
                sin_zero: [0; 8],
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {
                sin_len: std::mem::size_of::<Self>() as u8,
                sin_family: AF_INET as u8,
                sin_port: port_be,
                sin_addr: ip_be,
                sin_zero: [0; 8],
            }
        }
    }

    fn zeroed() -> Self {
        Self::from_v4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
    }

    fn to_v4(self) -> SocketAddrV4 {
        let ip = Ipv4Addr::from(u32::from_be(self.sin_addr));
        let port = u16::from_be(self.sin_port);
        SocketAddrV4::new(ip, port)
    }
}

#[cfg(target_os = "linux")]
const SUN_PATH_LEN: usize = 108;
#[cfg(not(target_os = "linux"))]
const SUN_PATH_LEN: usize = 104;

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct SockAddrUn {
    sun_family: u16,
    sun_path: [u8; SUN_PATH_LEN],
}

#[cfg(not(target_os = "linux"))]
#[repr(C)]
#[derive(Clone, Copy)]
struct SockAddrUn {
    sun_len: u8,
    sun_family: u8,
    sun_path: [u8; SUN_PATH_LEN],
}

impl SockAddrUn {
    fn from_path(path: &Path) -> io::Result<(Self, u32)> {
        let path_str = path.to_str().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Unix socket path must be valid UTF-8",
            )
        })?;
        let bytes = path_str.as_bytes();
        if bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Unix socket path cannot be empty",
            ));
        }
        if bytes.contains(&0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Unix socket path cannot contain interior NUL bytes",
            ));
        }
        if bytes.len() >= SUN_PATH_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Unix socket path length {} exceeds POSIX limit {}",
                    bytes.len(),
                    SUN_PATH_LEN - 1
                ),
            ));
        }

        let mut sun_path = [0u8; SUN_PATH_LEN];
        sun_path[..bytes.len()].copy_from_slice(bytes);

        #[cfg(target_os = "linux")]
        let (addr, len) = {
            let addr = Self {
                sun_family: AF_UNIX as u16,
                sun_path,
            };
            // offsetof(sockaddr_un, sun_path) == 2, include trailing NUL.
            let len = (2 + bytes.len() + 1) as u32;
            (addr, len)
        };

        #[cfg(not(target_os = "linux"))]
        let (addr, len) = {
            let len = (2 + bytes.len() + 1) as u32;
            let addr = Self {
                sun_len: len as u8,
                sun_family: AF_UNIX as u8,
                sun_path,
            };
            (addr, len)
        };

        Ok((addr, len))
    }
}

// `crate::io_pal::os` declares `bind`, `getsockname`, and `connect` specialized to
// `*const SockAddrIn` for IPv4 TCP; here we bind the generic POSIX `struct sockaddr*`
// signatures as `*const c_void` / `*mut c_void` so both `AF_INET` (UDP) and `AF_UNIX`
// share one standard FFI interface without touching `src/io_pal/*`.
#[cfg(unix)]
#[allow(clashing_extern_declarations)]
unsafe extern "C" {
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
    fn bind(sockfd: c_int, addr: *const c_void, addrlen: u32) -> c_int;
    fn listen(sockfd: c_int, backlog: c_int) -> c_int;
    fn getsockname(sockfd: c_int, addr: *mut c_void, addrlen: *mut u32) -> c_int;
    fn connect(sockfd: c_int, addr: *const c_void, addrlen: u32) -> c_int;
    #[cfg(target_os = "linux")]
    fn accept4(sockfd: c_int, addr: *mut c_void, addrlen: *mut u32, flags: c_int) -> c_int;
    #[cfg(not(target_os = "linux"))]
    fn accept(sockfd: c_int, addr: *mut c_void, addrlen: *mut u32) -> c_int;
    fn sendto(
        sockfd: c_int,
        buf: *const c_void,
        len: usize,
        flags: c_int,
        dest_addr: *const c_void,
        addrlen: u32,
    ) -> isize;
    fn recvfrom(
        sockfd: c_int,
        buf: *mut c_void,
        len: usize,
        flags: c_int,
        src_addr: *mut c_void,
        addrlen: *mut u32,
    ) -> isize;
    fn shutdown(sockfd: c_int, how: c_int) -> c_int;
    fn poll(fds: *mut PollFd, nfds: c_uint, timeout: c_int) -> c_int;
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
unsafe fn bind(_sockfd: c_int, _addr: *const c_void, _addrlen: u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn listen(_sockfd: c_int, _backlog: c_int) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn getsockname(_sockfd: c_int, _addr: *mut c_void, _addrlen: *mut u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn connect(_sockfd: c_int, _addr: *const c_void, _addrlen: u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn accept(_sockfd: c_int, _addr: *mut c_void, _addrlen: *mut u32) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn sendto(
    _sockfd: c_int,
    _buf: *const c_void,
    _len: usize,
    _flags: c_int,
    _dest_addr: *const c_void,
    _addrlen: u32,
) -> isize {
    -1
}

#[cfg(not(unix))]
unsafe fn recvfrom(
    _sockfd: c_int,
    _buf: *mut c_void,
    _len: usize,
    _flags: c_int,
    _src_addr: *mut c_void,
    _addrlen: *mut u32,
) -> isize {
    -1
}

#[cfg(not(unix))]
unsafe fn shutdown(_sockfd: c_int, _how: c_int) -> c_int {
    -1
}

#[cfg(not(unix))]
unsafe fn poll(_fds: *mut PollFd, _nfds: c_uint, _timeout: c_int) -> c_int {
    -1
}

/// Polls a single descriptor for `events` (`POLLIN` / `POLLOUT`) up to `timeout_ms` (`-1` = infinite).
/// Returns `Ok(true)` if ready, `Ok(false)` on timeout.
pub(crate) fn poll_fd_ready(fd: i32, events: i16, timeout_ms: i32) -> io::Result<bool> {
    let mut pfd = PollFd {
        fd,
        events,
        revents: 0,
    };
    loop {
        let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(rc > 0);
    }
}

/// Polls two descriptors simultaneously (e.g. a stream fd and a shutdown wake pipe fd).
/// Returns `(first_ready, second_ready)`.
pub(crate) fn poll_two_fds_readable(
    fd_a: i32,
    fd_b: i32,
    timeout_ms: i32,
) -> io::Result<(bool, bool)> {
    let mut pfds = [
        PollFd {
            fd: fd_a,
            events: POLLIN,
            revents: 0,
        },
        PollFd {
            fd: fd_b,
            events: POLLIN,
            revents: 0,
        },
    ];
    loop {
        let rc = unsafe { poll(pfds.as_mut_ptr(), 2, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Ok((false, false));
        }
        return Ok((pfds[0].revents != 0, pfds[1].revents != 0));
    }
}

/// Executes a single zero-copy read on `fd` via `ring`, preserving `buf`'s exact allocation.
///
/// Transparently handles `-EAGAIN` / `-EINTR` by parking on `PollReadable` and retrying
/// with the exact same [`OwnedBuf`].
fn ring_read_owned_fd(
    fd: i32,
    ring: &mut CompletionRing,
    mut buf: OwnedBuf,
) -> io::Result<(OwnedBuf, usize)> {
    loop {
        let token = next_net_token();
        ring.submit_read(token, fd, buf, None)?;
        let mut cqe = ring.wait_one()?;
        let returned = cqe
            .take_buf()
            .ok_or_else(|| io::Error::other("CompletionRing Read CQE missing expected OwnedBuf"))?;
        if cqe.res == -EINTR {
            buf = returned;
            continue;
        }
        if cqe.res == -EAGAIN {
            let poll_tok = next_net_token();
            ring.submit_poll_readable(poll_tok, fd)?;
            let _ = ring.wait_one()?;
            buf = returned;
            continue;
        }
        let n = cqe.result_usize()?;
        return Ok((returned, n));
    }
}

/// Executes a single zero-copy write on `fd` via `ring`, preserving `buf`'s exact allocation.
fn ring_write_owned_fd(
    fd: i32,
    ring: &mut CompletionRing,
    mut buf: OwnedBuf,
) -> io::Result<(OwnedBuf, usize)> {
    if buf.is_empty() {
        return Ok((buf, 0));
    }
    loop {
        let token = next_net_token();
        ring.submit_write(token, fd, buf, None)?;
        let mut cqe = ring.wait_one()?;
        let returned = cqe.take_buf().ok_or_else(|| {
            io::Error::other("CompletionRing Write CQE missing expected OwnedBuf")
        })?;
        if cqe.res == -EINTR {
            buf = returned;
            continue;
        }
        if cqe.res == -EAGAIN {
            let _ = poll_fd_ready(fd, POLLOUT, 5_000)?;
            buf = returned;
            continue;
        }
        let n = cqe.result_usize()?;
        return Ok((returned, n));
    }
}

/// Writes the full payload of `buf` onto `fd` via `ring`, returning the exact `buf` allocation.
fn ring_write_all_owned_fd(
    fd: i32,
    ring: &mut CompletionRing,
    buf: OwnedBuf,
) -> io::Result<OwnedBuf> {
    let total = buf.len();
    if total == 0 {
        return Ok(buf);
    }
    let (buf, written) = ring_write_owned_fd(fd, ring, buf)?;
    if written == total {
        return Ok(buf);
    }
    if written == 0 {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "ring write returned 0 bytes before payload finished",
        ));
    }

    // Short write fallback: drain remaining tail via a chunk buffer through CompletionRing
    // while keeping the caller's original `buf` allocation and bytes completely intact.
    let mut offset = written;
    let mut chunk = OwnedBuf::new((total - offset).min(64 * 1024));
    while offset < total {
        let slice = &buf.as_slice()[offset..];
        let to_send = slice.len().min(chunk.capacity());
        chunk.write_bytes(&slice[..to_send])?;
        let (returned, n) = ring_write_owned_fd(fd, ring, chunk)?;
        chunk = returned;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "ring write returned 0 bytes during tail flush",
            ));
        }
        offset += n;
    }
    Ok(buf)
}

// =============================================================================
// 1. AsyncTcpListener & AsyncTcpStream (CompletionRing + OwnedBuf)
// =============================================================================

/// Non-blocking IPv4 TCP listener integrated with [`CompletionRing`] zero-copy I/O.
pub struct AsyncTcpListener {
    fd: OwnedFd,
    ip: Ipv4Addr,
    port: u16,
}

impl AsyncTcpListener {
    /// Binds and listens on `127.0.0.1:port`. Passing `0` allocates an ephemeral port.
    pub fn bind_loopback(port: u16) -> io::Result<Self> {
        Self::bind_addr(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port))
    }

    /// Binds and listens on an explicit IPv4 socket address (`0.0.0.0:port`, `127.0.0.1:0`, etc.).
    pub fn bind_addr(addr: SocketAddrV4) -> io::Result<Self> {
        let ip = *addr.ip();
        let (fd, actual_port) = tcp_listen_v4(ip.octets(), addr.port())?;
        Ok(Self {
            fd,
            ip,
            port: actual_port,
        })
    }

    /// Returns the bound TCP port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Returns the bound IPv4 socket address.
    pub fn local_addr(&self) -> SocketAddrV4 {
        SocketAddrV4::new(self.ip, self.port)
    }

    /// Returns the underlying raw POSIX file descriptor.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Attempts a non-blocking accept without submitting to a completion ring.
    pub fn try_accept(&self) -> io::Result<Option<AsyncTcpStream>> {
        match tcp_accept_nonblock(self.fd.as_raw_fd())? {
            Some(fd) => Ok(Some(AsyncTcpStream::from_owned_fd(fd))),
            None => Ok(None),
        }
    }

    /// Submits an asynchronous `Accept` SQE onto `ring` for multiplexed/coroutine use.
    pub fn submit_accept(&self, ring: &mut CompletionRing, user_data: u64) -> io::Result<()> {
        ring.submit_accept(user_data, self.fd.as_raw_fd())
    }

    /// Accepts one incoming TCP connection through `ring` (`io_uring` / `epoll` / `kqueue`).
    pub fn accept_on(&self, ring: &mut CompletionRing) -> io::Result<AsyncTcpStream> {
        loop {
            let token = next_net_token();
            ring.submit_accept(token, self.fd.as_raw_fd())?;
            let mut cqe = ring.wait_one()?;
            if cqe.res == -EINTR || cqe.res == -EAGAIN {
                continue;
            }
            if cqe.res < 0 {
                return Err(errno_to_io_error(-cqe.res));
            }
            let conn_fd = cqe.take_accepted_fd().ok_or_else(|| {
                io::Error::other("CompletionRing Accept CQE missing accepted OwnedFd")
            })?;
            return Ok(AsyncTcpStream::from_owned_fd(conn_fd));
        }
    }
}

impl fmt::Debug for AsyncTcpListener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncTcpListener")
            .field("fd", &self.fd)
            .field("port", &self.port)
            .finish()
    }
}

/// Non-blocking IPv4 TCP stream enforcing zero-copy [`OwnedBuf`] handoff over [`CompletionRing`].
pub struct AsyncTcpStream {
    fd: OwnedFd,
}

impl AsyncTcpStream {
    /// Connects a non-blocking TCP stream to `127.0.0.1:port`.
    pub fn connect_loopback(port: u16) -> io::Result<Self> {
        let fd = tcp_connect_loopback(port)?;
        Ok(Self { fd })
    }

    /// Wraps an already-connected RAII [`OwnedFd`].
    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Releases the underlying [`OwnedFd`].
    pub fn into_owned_fd(self) -> OwnedFd {
        self.fd
    }

    /// Returns the underlying raw POSIX file descriptor.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Moves `buf` into `ring` for an asynchronous zero-copy read.
    pub fn submit_read(
        &self,
        ring: &mut CompletionRing,
        user_data: u64,
        buf: OwnedBuf,
    ) -> io::Result<()> {
        ring.submit_read(user_data, self.fd.as_raw_fd(), buf, None)
    }

    /// Moves `buf` into `ring` for an asynchronous zero-copy write.
    pub fn submit_write(
        &self,
        ring: &mut CompletionRing,
        user_data: u64,
        buf: OwnedBuf,
    ) -> io::Result<()> {
        ring.submit_write(user_data, self.fd.as_raw_fd(), buf, None)
    }

    /// Submits a zero-copy read through `ring` and returns the exact same [`OwnedBuf`]
    /// (`raw_addr()` and `token_id()` preserved) along with the byte count read (`0` on EOF).
    pub fn read_owned(
        &self,
        ring: &mut CompletionRing,
        buf: OwnedBuf,
    ) -> io::Result<(OwnedBuf, usize)> {
        ring_read_owned_fd(self.fd.as_raw_fd(), ring, buf)
    }

    /// Submits a single zero-copy write through `ring` and returns the exact same [`OwnedBuf`]
    /// along with the number of bytes written.
    pub fn write_owned(
        &self,
        ring: &mut CompletionRing,
        buf: OwnedBuf,
    ) -> io::Result<(OwnedBuf, usize)> {
        ring_write_owned_fd(self.fd.as_raw_fd(), ring, buf)
    }

    /// Writes the entire payload of `buf` through `ring`, returning the exact same [`OwnedBuf`].
    pub fn write_all_owned(
        &self,
        ring: &mut CompletionRing,
        buf: OwnedBuf,
    ) -> io::Result<OwnedBuf> {
        ring_write_all_owned_fd(self.fd.as_raw_fd(), ring, buf)
    }

    /// Shuts down the write half of this TCP connection (`SHUT_WR`).
    pub fn shutdown_write(&self) -> io::Result<()> {
        if unsafe { shutdown(self.fd.as_raw_fd(), SHUT_WR) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl fmt::Debug for AsyncTcpStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncTcpStream")
            .field("fd", &self.fd)
            .finish()
    }
}

// =============================================================================
// 2. UdpEndpoint (Real IPv4 Loopback UDP over POSIX Sockets & CompletionRing)
// =============================================================================

/// Real IPv4 UDP datagram endpoint backed by [`OwnedFd`] and compatible with [`CompletionRing`].
pub struct UdpEndpoint {
    fd: OwnedFd,
    local_addr: SocketAddrV4,
}

impl UdpEndpoint {
    /// Binds a UDP socket to `127.0.0.1:port` (passing `0` allocates an ephemeral port).
    pub fn bind_loopback(port: u16) -> io::Result<Self> {
        Self::bind_addr(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port))
    }

    /// Binds a UDP socket to an explicit IPv4 socket address.
    pub fn bind_addr(addr: SocketAddrV4) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        let raw_fd = unsafe { socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
        #[cfg(not(target_os = "linux"))]
        let raw_fd = unsafe { socket(AF_INET, SOCK_DGRAM, 0) };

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
        let _ = unsafe {
            setsockopt(
                fd.as_raw_fd(),
                SOL_SOCKET,
                SO_REUSEADDR,
                (&reuse as *const c_int).cast::<c_void>(),
                std::mem::size_of::<c_int>() as u32,
            )
        };

        let raw_addr = SockAddrIn::from_v4(addr);
        if unsafe {
            bind(
                fd.as_raw_fd(),
                (&raw_addr as *const SockAddrIn).cast::<c_void>(),
                std::mem::size_of::<SockAddrIn>() as u32,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }

        let mut bound = SockAddrIn::zeroed();
        let mut bound_len = std::mem::size_of::<SockAddrIn>() as u32;
        if unsafe {
            getsockname(
                fd.as_raw_fd(),
                (&mut bound as *mut SockAddrIn).cast::<c_void>(),
                &mut bound_len,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            fd,
            local_addr: bound.to_v4(),
        })
    }

    /// Returns the local bound IPv4 address (with OS-assigned ephemeral port if bound to `0`).
    pub fn local_addr(&self) -> SocketAddrV4 {
        self.local_addr
    }

    /// Returns the bound UDP port.
    pub fn port(&self) -> u16 {
        self.local_addr.port()
    }

    /// Returns the underlying raw POSIX file descriptor.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Sends a UDP datagram to `target`, retrying on `EINTR` / transient `EAGAIN`.
    pub fn send_to(&self, data: &[u8], target: SocketAddrV4) -> io::Result<usize> {
        let dest = SockAddrIn::from_v4(target);
        loop {
            let rc = unsafe {
                sendto(
                    self.fd.as_raw_fd(),
                    data.as_ptr().cast::<c_void>(),
                    data.len(),
                    0,
                    (&dest as *const SockAddrIn).cast::<c_void>(),
                    std::mem::size_of::<SockAddrIn>() as u32,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                if err.raw_os_error() == Some(EAGAIN) || err.kind() == io::ErrorKind::WouldBlock {
                    let _ = poll_fd_ready(self.fd.as_raw_fd(), POLLOUT, 5_000)?;
                    continue;
                }
                return Err(err);
            }
            return Ok(rc as usize);
        }
    }

    /// Sends the contents of `buf` to `target` and returns the exact same [`OwnedBuf`].
    pub fn send_to_owned(
        &self,
        buf: OwnedBuf,
        target: SocketAddrV4,
    ) -> io::Result<(OwnedBuf, usize)> {
        let n = self.send_to(buf.as_slice(), target)?;
        Ok((buf, n))
    }

    /// Attempts a non-blocking `recvfrom`, returning `Ok(None)` if no datagram is queued.
    pub fn try_recv_from(&self, dst: &mut [u8]) -> io::Result<Option<(usize, SocketAddrV4)>> {
        let mut src = SockAddrIn::zeroed();
        let mut src_len = std::mem::size_of::<SockAddrIn>() as u32;
        loop {
            let rc = unsafe {
                recvfrom(
                    self.fd.as_raw_fd(),
                    dst.as_mut_ptr().cast::<c_void>(),
                    dst.len(),
                    0,
                    (&mut src as *mut SockAddrIn).cast::<c_void>(),
                    &mut src_len,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                if err.raw_os_error() == Some(EAGAIN) || err.kind() == io::ErrorKind::WouldBlock {
                    return Ok(None);
                }
                return Err(err);
            }
            return Ok(Some((rc as usize, src.to_v4())));
        }
    }

    /// Waits for and receives one UDP datagram into `dst`, returning `(bytes, peer_addr)`.
    pub fn recv_from(&self, dst: &mut [u8]) -> io::Result<(usize, SocketAddrV4)> {
        loop {
            if let Some(res) = self.try_recv_from(dst)? {
                return Ok(res);
            }
            if !poll_fd_ready(self.fd.as_raw_fd(), POLLIN, 5_000)? {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "UdpEndpoint::recv_from timed out waiting for datagram",
                ));
            }
        }
    }

    /// Receives one UDP datagram directly into `buf` using `ring` for readiness waiting,
    /// preserving `buf`'s exact allocation (`raw_addr()` and `token_id()`).
    pub fn recv_from_owned(
        &self,
        ring: &mut CompletionRing,
        mut buf: OwnedBuf,
    ) -> io::Result<(OwnedBuf, usize, SocketAddrV4)> {
        loop {
            if let Some((n, peer)) = self.try_recv_from(buf.as_full_mut_slice())? {
                buf.set_len(n);
                return Ok((buf, n, peer));
            }
            let token = next_net_token();
            ring.submit_poll_readable(token, self.fd.as_raw_fd())?;
            let cqe = ring.wait_one()?;
            if cqe.res < 0 && cqe.res != -EINTR {
                return Err(errno_to_io_error(-cqe.res));
            }
        }
    }
}

impl fmt::Debug for UdpEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UdpEndpoint")
            .field("fd", &self.fd)
            .field("local_addr", &self.local_addr)
            .finish()
    }
}

// =============================================================================
// 3. UnixDomainListener & UnixDomainStream (POSIX AF_UNIX + Auto-Cleanup Drop)
// =============================================================================

/// Real POSIX `AF_UNIX` stream socket listener with automatic socket file cleanup on [`Drop`].
pub struct UnixDomainListener {
    fd: Option<OwnedFd>,
    path: PathBuf,
}

impl UnixDomainListener {
    /// Creates, binds, and listens on a POSIX `AF_UNIX` stream socket at `path`.
    ///
    /// When this listener is dropped, the bound socket file is automatically unlinked.
    pub fn bind<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let (addr, addr_len) = SockAddrUn::from_path(&path_buf)?;

        #[cfg(target_os = "linux")]
        let raw_fd = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
        #[cfg(not(target_os = "linux"))]
        let raw_fd = unsafe { socket(AF_UNIX, SOCK_STREAM, 0) };

        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) }?;

        #[cfg(not(target_os = "linux"))]
        {
            set_nonblocking(fd.as_raw_fd(), true)?;
            set_cloexec(fd.as_raw_fd())?;
        }

        if unsafe {
            bind(
                fd.as_raw_fd(),
                (&addr as *const SockAddrUn).cast::<c_void>(),
                addr_len,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }

        if unsafe { listen(fd.as_raw_fd(), 128) } != 0 {
            let err = io::Error::last_os_error();
            drop(fd);
            let _ = std::fs::remove_file(&path_buf);
            return Err(err);
        }

        Ok(Self {
            fd: Some(fd),
            path: path_buf,
        })
    }

    /// Returns the filesystem path bound by this Unix domain listener.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the underlying raw POSIX file descriptor.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd.as_ref().map_or(-1, OwnedFd::as_raw_fd)
    }

    /// Attempts a non-blocking accept on this Unix domain socket listener.
    pub fn try_accept(&self) -> io::Result<Option<UnixDomainStream>> {
        let listener_fd = self.as_raw_fd();
        loop {
            #[cfg(target_os = "linux")]
            let raw = unsafe {
                accept4(
                    listener_fd,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    SOCK_NONBLOCK | SOCK_CLOEXEC,
                )
            };
            #[cfg(not(target_os = "linux"))]
            let raw = unsafe { accept(listener_fd, ptr::null_mut(), ptr::null_mut()) };

            if raw < 0 {
                let err = io::Error::last_os_error();
                match err.raw_os_error() {
                    Some(EINTR) => continue,
                    Some(EAGAIN) => return Ok(None),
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
            return Ok(Some(UnixDomainStream::from_owned_fd(conn)));
        }
    }

    /// Submits an asynchronous `Accept` SQE onto `ring`.
    pub fn submit_accept(&self, ring: &mut CompletionRing, user_data: u64) -> io::Result<()> {
        ring.submit_accept(user_data, self.as_raw_fd())
    }

    /// Accepts one incoming `AF_UNIX` connection through `ring`.
    pub fn accept_on(&self, ring: &mut CompletionRing) -> io::Result<UnixDomainStream> {
        loop {
            let token = next_net_token();
            ring.submit_accept(token, self.as_raw_fd())?;
            let mut cqe = ring.wait_one()?;
            if cqe.res == -EINTR || cqe.res == -EAGAIN {
                continue;
            }
            if cqe.res < 0 {
                return Err(errno_to_io_error(-cqe.res));
            }
            let conn_fd = cqe.take_accepted_fd().ok_or_else(|| {
                io::Error::other("CompletionRing Unix Accept CQE missing OwnedFd")
            })?;
            return Ok(UnixDomainStream::from_owned_fd(conn_fd));
        }
    }

    /// Waits for and accepts one incoming `AF_UNIX` connection.
    pub fn accept(&self) -> io::Result<UnixDomainStream> {
        loop {
            if let Some(stream) = self.try_accept()? {
                return Ok(stream);
            }
            if !poll_fd_ready(self.as_raw_fd(), POLLIN, 5_000)? {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "UnixDomainListener::accept timed out",
                ));
            }
        }
    }
}

impl Drop for UnixDomainListener {
    fn drop(&mut self) {
        // Close the descriptor first, then unlink the socket path cleanly.
        self.fd.take();
        let _ = std::fs::remove_file(&self.path);
    }
}

impl fmt::Debug for UnixDomainListener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnixDomainListener")
            .field("fd", &self.fd)
            .field("path", &self.path)
            .finish()
    }
}

/// Real POSIX `AF_UNIX` stream socket supporting both direct and [`CompletionRing`] zero-copy I/O.
pub struct UnixDomainStream {
    fd: OwnedFd,
}

impl UnixDomainStream {
    /// Connects a non-blocking `AF_UNIX` stream socket to `path`.
    pub fn connect<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let (addr, addr_len) = SockAddrUn::from_path(path.as_ref())?;

        #[cfg(target_os = "linux")]
        let raw_fd = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
        #[cfg(not(target_os = "linux"))]
        let raw_fd = unsafe { socket(AF_UNIX, SOCK_STREAM, 0) };

        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) }?;

        #[cfg(not(target_os = "linux"))]
        {
            set_nonblocking(fd.as_raw_fd(), true)?;
            set_cloexec(fd.as_raw_fd())?;
        }

        let rc = unsafe {
            connect(
                fd.as_raw_fd(),
                (&addr as *const SockAddrUn).cast::<c_void>(),
                addr_len,
            )
        };
        if rc != 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(EINPROGRESS) && err.raw_os_error() != Some(EAGAIN) {
                return Err(err);
            }
            if !poll_fd_ready(fd.as_raw_fd(), POLLOUT, 5_000)? {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "UnixDomainStream::connect timed out",
                ));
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

        Ok(Self { fd })
    }

    /// Wraps an already-connected RAII [`OwnedFd`].
    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Returns the underlying raw POSIX file descriptor.
    pub fn as_raw_fd(&self) -> i32 {
        self.fd.as_raw_fd()
    }

    /// Moves `buf` into `ring` for an asynchronous zero-copy read.
    pub fn submit_read(
        &self,
        ring: &mut CompletionRing,
        user_data: u64,
        buf: OwnedBuf,
    ) -> io::Result<()> {
        ring.submit_read(user_data, self.fd.as_raw_fd(), buf, None)
    }

    /// Moves `buf` into `ring` for an asynchronous zero-copy write.
    pub fn submit_write(
        &self,
        ring: &mut CompletionRing,
        user_data: u64,
        buf: OwnedBuf,
    ) -> io::Result<()> {
        ring.submit_write(user_data, self.fd.as_raw_fd(), buf, None)
    }

    /// Zero-copy read via `ring`, returning the exact same [`OwnedBuf`] allocation and byte count.
    pub fn read_owned(
        &self,
        ring: &mut CompletionRing,
        buf: OwnedBuf,
    ) -> io::Result<(OwnedBuf, usize)> {
        ring_read_owned_fd(self.fd.as_raw_fd(), ring, buf)
    }

    /// Zero-copy write via `ring`, returning the exact same [`OwnedBuf`] allocation and byte count.
    pub fn write_owned(
        &self,
        ring: &mut CompletionRing,
        buf: OwnedBuf,
    ) -> io::Result<(OwnedBuf, usize)> {
        ring_write_owned_fd(self.fd.as_raw_fd(), ring, buf)
    }

    /// Zero-copy full write via `ring`, returning the exact same [`OwnedBuf`] allocation.
    pub fn write_all_owned(
        &self,
        ring: &mut CompletionRing,
        buf: OwnedBuf,
    ) -> io::Result<OwnedBuf> {
        ring_write_all_owned_fd(self.fd.as_raw_fd(), ring, buf)
    }

    /// Reads bytes from the Unix domain stream, polling on `WouldBlock` until data or EOF.
    pub fn read(&self, dst: &mut [u8]) -> io::Result<usize> {
        loop {
            match read_fd(self.fd.as_raw_fd(), dst) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if !poll_fd_ready(self.fd.as_raw_fd(), POLLIN, 5_000)? {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "UnixDomainStream::read timed out",
                        ));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Writes bytes to the Unix domain stream, polling on `WouldBlock` until writable.
    pub fn write(&self, src: &[u8]) -> io::Result<usize> {
        loop {
            match write_fd(self.fd.as_raw_fd(), src) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if !poll_fd_ready(self.fd.as_raw_fd(), POLLOUT, 5_000)? {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "UnixDomainStream::write timed out",
                        ));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Writes all bytes of `src` to the Unix domain stream.
    pub fn write_all(&self, mut src: &[u8]) -> io::Result<()> {
        while !src.is_empty() {
            let n = self.write(src)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "UnixDomainStream::write_all wrote 0 bytes",
                ));
            }
            src = &src[n..];
        }
        Ok(())
    }

    /// Shuts down the write half of this Unix stream (`SHUT_WR`).
    pub fn shutdown_write(&self) -> io::Result<()> {
        if unsafe { shutdown(self.fd.as_raw_fd(), SHUT_WR) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl fmt::Debug for UnixDomainStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnixDomainStream")
            .field("fd", &self.fd)
            .finish()
    }
}
