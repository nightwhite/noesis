//! `noesis::sec_std::csprng` — OS-Backed Cryptographically Secure PRNG.
//!
//! Provides zero-dependency cryptographic randomness sourced directly from the
//! operating system kernel:
//! - On Linux: invokes the `getrandom(2)` syscall directly (blocking only until
//!   the kernel CSPRNG pool is initialized), transparently retrying on `EINTR`
//!   and falling back to `/dev/urandom` if the syscall returns `ENOSYS` or `EPERM`.
//! - On other Unix platforms: reads directly from `/dev/urandom`.

use std::fs::File;
use std::io::{self, Read};

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "x86"
    )
))]
mod linux_getrandom {
    use std::ffi::{c_long, c_uint, c_void};
    use std::io;

    #[cfg(target_arch = "x86_64")]
    const SYS_GETRANDOM: c_long = 318;
    #[cfg(any(target_arch = "aarch64", target_arch = "riscv64"))]
    const SYS_GETRANDOM: c_long = 278;
    #[cfg(target_arch = "x86")]
    const SYS_GETRANDOM: c_long = 355;

    const EINTR: i32 = 4;
    const ENOSYS: i32 = 38;
    const EPERM: i32 = 1;

    extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
    }

    pub(super) enum SyscallOutcome {
        Filled,
        FallbackToUrandom,
        Err(io::Error),
    }

    /// Fills `dest` via Linux `SYS_getrandom(buf, len, 0)`.
    pub(super) fn fill_via_getrandom(dest: &mut [u8]) -> SyscallOutcome {
        let mut offset = 0usize;
        while offset < dest.len() {
            let remaining = dest.len() - offset;
            // SAFETY: `dest[offset..]` is a valid writable byte slice of length `remaining`;
            // Linux `getrandom(buf, buflen, flags)` writes at most `buflen` bytes into `buf`.
            let rc = unsafe {
                syscall(
                    SYS_GETRANDOM,
                    dest[offset..].as_mut_ptr().cast::<c_void>(),
                    remaining,
                    0 as c_uint,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                match err.raw_os_error() {
                    Some(EINTR) => continue,
                    Some(ENOSYS | EPERM) => return SyscallOutcome::FallbackToUrandom,
                    _ => return SyscallOutcome::Err(err),
                }
            }
            if rc == 0 {
                return SyscallOutcome::FallbackToUrandom;
            }
            let n = rc as usize;
            if n > remaining {
                return SyscallOutcome::Err(io::Error::other(
                    "getrandom syscall returned byte count larger than requested buffer",
                ));
            }
            offset += n;
        }
        SyscallOutcome::Filled
    }
}

/// Identifies which OS entropy source satisfied a [`Csprng`] read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntropySource {
    /// Linux `getrandom(2)` kernel syscall.
    GetRandomSyscall,
    /// POSIX `/dev/urandom` character device fallback.
    DevUrandom,
}

/// OS-backed Cryptographically Secure Pseudorandom Number Generator (`CSPRNG`).
///
/// Stateless handle backed directly by the kernel CSPRNG (`getrandom(2)` with
/// automatic `/dev/urandom` fallback).
#[derive(Debug, Default, Clone, Copy)]
pub struct Csprng {
    last_source: Option<EntropySource>,
}

/// Convenience alias for [`Csprng`].
pub type OsRng = Csprng;

impl Csprng {
    /// Creates a new OS-backed `CSPRNG` handle.
    pub const fn new() -> Self {
        Self { last_source: None }
    }

    /// Returns the OS entropy source used by the most recent successful draw, if any.
    pub const fn last_source(&self) -> Option<EntropySource> {
        self.last_source
    }

    /// Fills `dest` with cryptographically secure random bytes from the OS kernel.
    pub fn fill_bytes(&mut self, dest: &mut [u8]) -> io::Result<()> {
        if dest.is_empty() {
            return Ok(());
        }
        let source = fill_bytes_with_source(dest)?;
        self.last_source = Some(source);
        Ok(())
    }

    /// Fills `dest` explicitly via the `/dev/urandom` fallback path.
    pub fn fill_bytes_from_urandom(&mut self, dest: &mut [u8]) -> io::Result<()> {
        if dest.is_empty() {
            return Ok(());
        }
        fill_from_dev_urandom(dest)?;
        self.last_source = Some(EntropySource::DevUrandom);
        Ok(())
    }

    /// Generates a cryptographically secure `u64`.
    pub fn random_u64(&mut self) -> io::Result<u64> {
        let mut buf = [0u8; 8];
        self.fill_bytes(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Generates a cryptographically secure `u32`.
    pub fn random_u32(&mut self) -> io::Result<u32> {
        let mut buf = [0u8; 4];
        self.fill_bytes(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    /// Generates a fixed-size array of `N` cryptographically secure random bytes.
    pub fn random_array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut buf = [0u8; N];
        self.fill_bytes(&mut buf)?;
        Ok(buf)
    }
}

fn fill_from_dev_urandom(dest: &mut [u8]) -> io::Result<()> {
    let mut file = File::open("/dev/urandom")?;
    file.read_exact(dest)
}

#[cfg(windows)]
mod windows_bcrypt {
    use std::ffi::c_void;
    use std::io;

    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }

    pub(super) fn fill_via_bcrypt(dest: &mut [u8]) -> io::Result<()> {
        let mut offset = 0usize;
        while offset < dest.len() {
            let chunk = (dest.len() - offset).min(u32::MAX as usize) as u32;
            // SAFETY: `dest[offset..offset + chunk]` is a valid writable byte slice;
            // `h_algorithm = null` with `BCRYPT_USE_SYSTEM_PREFERRED_RNG` fills it from CNG CSPRNG.
            let status = unsafe {
                BCryptGenRandom(
                    std::ptr::null_mut(),
                    dest[offset..].as_mut_ptr(),
                    chunk,
                    BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                )
            };
            if status < 0 {
                return Err(io::Error::other(format!(
                    "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
                    status as u32
                )));
            }
            offset += chunk as usize;
        }
        Ok(())
    }
}

fn fill_bytes_with_source(dest: &mut [u8]) -> io::Result<EntropySource> {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "x86"
        )
    ))]
    {
        match linux_getrandom::fill_via_getrandom(dest) {
            linux_getrandom::SyscallOutcome::Filled => return Ok(EntropySource::GetRandomSyscall),
            linux_getrandom::SyscallOutcome::FallbackToUrandom => {}
            linux_getrandom::SyscallOutcome::Err(e) => return Err(e),
        }
    }

    #[cfg(windows)]
    {
        windows_bcrypt::fill_via_bcrypt(dest)?;
        return Ok(EntropySource::GetRandomSyscall);
    }

    #[cfg(not(windows))]
    {
        fill_from_dev_urandom(dest)?;
        Ok(EntropySource::DevUrandom)
    }
}

/// Fills `dest` with cryptographically secure random bytes from the OS CSPRNG.
pub fn fill_bytes(dest: &mut [u8]) -> io::Result<()> {
    let mut rng = Csprng::new();
    rng.fill_bytes(dest)
}

/// Returns a cryptographically secure `u64` from the OS CSPRNG.
pub fn random_u64() -> io::Result<u64> {
    let mut rng = Csprng::new();
    rng.random_u64()
}

/// Returns a fixed-size `[u8; N]` array filled from the OS CSPRNG.
pub fn random_bytes<const N: usize>() -> io::Result<[u8; N]> {
    let mut rng = Csprng::new();
    rng.random_array()
}
