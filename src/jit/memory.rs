//! W^X-Safe Executable Code & Read-Only Data Memory Manager for Linux `x86_64`.
//!
//! Allocates anonymous memory pages via `mmap(PROT_READ | PROT_WRITE)`, copies
//! emitted machine code and `.rodata` constants (including 64-byte aligned `@Q8`
//! `ReflexCell` weight tables), patches RIP-relative `.rodata` displacements,
//! transitions code pages strictly to `PROT_READ | PROT_EXEC` and `.rodata` pages
//! strictly to `PROT_READ` via `mprotect`, and releases everything via `munmap`
//! on [`Drop`]. Never creates RWX pages.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::ffi::{c_int, c_long, c_void};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::ptr;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROT_READ: c_int = 0x1;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROT_WRITE: c_int = 0x2;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PROT_EXEC: c_int = 0x4;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MAP_PRIVATE: c_int = 0x02;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MAP_ANONYMOUS: c_int = 0x20;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SC_PAGESIZE: c_int = 30;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn sysconf(name: c_int) -> c_long;
}

/// Relocation patching a 32-bit RIP-relative displacement inside the code buffer
/// so it points to an offset within the contiguous `.rodata` region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RodataReloc {
    /// Byte offset of the 4-byte `disp32` field inside the emitted code buffer.
    pub disp_offset: usize,
    /// Byte offset of the next instruction (`RIP` value when `disp32` is evaluated).
    pub next_ip_offset: usize,
    /// Byte offset of the target datum inside the `.rodata` buffer.
    pub rodata_offset: usize,
}

/// Returns the host OS virtual memory page size in bytes (always a power of 2, >= 4096).
pub fn host_page_size() -> usize {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let raw = unsafe { sysconf(SC_PAGESIZE) };
        if raw > 0 {
            let sz = raw as usize;
            if sz.is_power_of_two() && sz >= 4096 {
                return sz;
            }
        }
    }
    4096
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + (align - 1)) & !(align - 1)
}

/// Owns a contiguous W^X-protected mapping containing:
/// - `[0 .. code_page_len)`: `PROT_READ | PROT_EXEC` machine code
/// - `[code_page_len .. total_len)`: `PROT_READ` constant / `@Q8` data (when non-empty)
pub struct ExecMemory {
    base: *mut u8,
    total_len: usize,
    code_page_len: usize,
    code_len: usize,
    rodata_len: usize,
}

// SAFETY: After `finalize`, all mapped pages are immutable (`PROT_READ | PROT_EXEC`
// or `PROT_READ`) and freed exclusively on `Drop`.
unsafe impl Send for ExecMemory {}
unsafe impl Sync for ExecMemory {}

impl ExecMemory {
    /// Allocates W^X-safe executable memory for `code` and optional `rodata`,
    /// applying all RIP-relative `rodata_relocs` before transitioning pages
    /// away from `PROT_WRITE`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn allocate(
        code: &[u8],
        rodata: &[u8],
        rodata_relocs: &[RodataReloc],
    ) -> Result<Self, String> {
        let page = host_page_size();
        let code_page_len = align_up(code.len().max(1), page);
        let rodata_page_len = if rodata.is_empty() {
            0
        } else {
            align_up(rodata.len(), page)
        };
        let total_len = code_page_len
            .checked_add(rodata_page_len)
            .ok_or_else(|| "JIT executable mapping size overflow".to_string())?;

        // Step 1: Allocate strictly RW (never RWX).
        let raw_ptr = unsafe {
            mmap(
                ptr::null_mut(),
                total_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        let map_failed = (!0usize) as *mut c_void;
        if raw_ptr.is_null() || raw_ptr == map_failed {
            return Err(format!(
                "mmap({total_len} bytes, PROT_READ|PROT_WRITE) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let base = raw_ptr as *mut u8;

        // Helper to clean up mapping if patching or mprotect fails.
        let unmap_on_err = |msg: String| -> Result<Self, String> {
            unsafe {
                munmap(base as *mut c_void, total_len);
            }
            Err(msg)
        };

        // Step 2: Fill code pages with INT3 (`0xCC`) trap bytes, copy emitted code,
        // and patch RIP-relative `.rodata` displacements.
        unsafe {
            ptr::write_bytes(base, 0xCC, code_page_len);
            if !code.is_empty() {
                ptr::copy_nonoverlapping(code.as_ptr(), base, code.len());
            }
        }

        for reloc in rodata_relocs {
            if reloc.disp_offset + 4 > code.len() || reloc.rodata_offset > rodata.len() {
                return unmap_on_err(format!(
                    "out-of-bounds rodata relocation: {reloc:?} (code={}, rodata={})",
                    code.len(),
                    rodata.len()
                ));
            }
            let target = code_page_len + reloc.rodata_offset;
            let disp = (target as isize) - (reloc.next_ip_offset as isize);
            let disp32 = match i32::try_from(disp) {
                Ok(v) => v,
                Err(_) => {
                    return unmap_on_err(format!(
                        "RIP-relative displacement {disp} exceeds i32 range"
                    ));
                }
            };
            let bytes = disp32.to_le_bytes();
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(reloc.disp_offset), 4);
            }
        }

        // Step 3: Copy `.rodata` section into the separate read-only page range.
        if !rodata.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(rodata.as_ptr(), base.add(code_page_len), rodata.len());
            }
        }

        // Step 4: Enforce strict W^X — remove PROT_WRITE before granting PROT_EXEC.
        let rc_code =
            unsafe { mprotect(base as *mut c_void, code_page_len, PROT_READ | PROT_EXEC) };
        if rc_code != 0 {
            let err = std::io::Error::last_os_error();
            return unmap_on_err(format!(
                "mprotect(code, {code_page_len} bytes, PROT_READ|PROT_EXEC) failed: {err}"
            ));
        }

        if rodata_page_len > 0 {
            let rc_ro = unsafe {
                mprotect(
                    base.add(code_page_len) as *mut c_void,
                    rodata_page_len,
                    PROT_READ,
                )
            };
            if rc_ro != 0 {
                let err = std::io::Error::last_os_error();
                return unmap_on_err(format!(
                    "mprotect(rodata, {rodata_page_len} bytes, PROT_READ) failed: {err}"
                ));
            }
        }

        Ok(Self {
            base,
            total_len,
            code_page_len,
            code_len: code.len(),
            rodata_len: rodata.len(),
        })
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub fn allocate(
        _code: &[u8],
        _rodata: &[u8],
        _rodata_relocs: &[RodataReloc],
    ) -> Result<Self, String> {
        Err("Noesis Tier-1 native JIT currently requires Linux x86_64".to_string())
    }

    /// Base address of the executable code region.
    pub fn code_base(&self) -> *const u8 {
        self.base as *const u8
    }

    /// Address of an emitted entry point at byte `offset` within the code region.
    pub fn entry_ptr(&self, offset: usize) -> Option<*const u8> {
        if offset <= self.code_len {
            Some(unsafe { self.base.add(offset) as *const u8 })
        } else {
            None
        }
    }

    /// Base address of the read-only `.rodata` region (if non-empty).
    pub fn rodata_base(&self) -> Option<*const u8> {
        if self.rodata_len > 0 {
            Some(unsafe { self.base.add(self.code_page_len) as *const u8 })
        } else {
            None
        }
    }

    /// Exact number of emitted machine-code bytes (excluding page padding).
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    /// Exact number of `.rodata` bytes (excluding page padding).
    pub fn rodata_len(&self) -> usize {
        self.rodata_len
    }

    /// Total page-aligned virtual memory footprint mapped via `mmap`.
    pub fn mapped_bytes(&self) -> usize {
        self.total_len
    }
}

impl Drop for ExecMemory {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if !self.base.is_null() && self.total_len > 0 {
            unsafe {
                munmap(self.base as *mut c_void, self.total_len);
            }
            self.base = ptr::null_mut();
            self.total_len = 0;
        }
    }
}
