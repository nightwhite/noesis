//! Flagship Multi-Core Noesis HTTP/1.1 + Zero-Copy JSON + SwissTable KV + `@Q8` Vector Server.
//!
//! Architecture (`M6/PR-5`, Issue #35):
//! - **Multi-Core Completion-Ring Reactors (`noesis::io_pal`)**: 1 accept thread + `N` worker
//!   reactor threads, each owning a dedicated [`CompletionRing`] (`io_uring` or `epoll` fallback)
//!   multiplexing concurrent HTTP/1.1 keep-alive connections via reusable cacheline-aligned
//!   [`OwnedBuf`]s and flat O(1) connection slabs.
//! - **Zero-Copy HTTP/1.1 (`noesis::net_std`)**: Parses requests into zero-copy [`HttpRequestView`]
//!   borrowing directly from each connection's reusable `rx_buf`, and writes responses directly
//!   into each connection's reusable `tx_buf` via [`HttpResponseWriter`].
//! - **Per-Request Bump Arena Reset (`RequestArena`)**: Every worker thread owns a single fixed
//!   cacheline-aligned `OwnedBuf` bump arena reset to offset `0` immediately after every request,
//!   achieving zero per-request heap allocation and zero memory leaks under sustained load.
//! - **Cache-Line-Isolated Per-Worker Telemetry**: Eliminates cross-core atomic false sharing
//!   under high-QPS multi-core concurrency.
//! - **Natively Compiled Zero-`unsafe` Core Kernels (`noesis::core_lib`)**: Compiles
//!   `stdlib/core/swisstable.noe`, `stdlib/core/json_tape.noe`, and `stdlib/core/q8_tensor.noe`
//!   through `compile_core_module_llvm` (`-O3 -march=native` AVX-512 `.so`) and invokes them
//!   directly on `/kv`, `/json/scan`, and `/vector/rerank`.
//! - **Parallel Core Fan-Out (`noesis::parallel`)**: Supports work-stealing multi-core `@Q8`
//!   vector rerank fan-out via [`WorkStealingPool::par_for`].

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt::{self, Write as _};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use noesis::core_lib::{compile_core_module_llvm, get_core_module, verify_core_module};
use noesis::io_pal::{
    pipe_nonblock, read_fd, write_fd, BackendKind, CompletionRing, Cqe, OwnedBuf, OwnedFd,
    CACHELINE_ALIGN,
};
use noesis::net_std::{
    parse_request, AsyncTcpListener, AsyncTcpStream, HttpLimits, HttpMethod, HttpParseError,
    HttpRequestView, HttpResponseWriter, HttpStatus,
};
use noesis::parallel::WorkStealingPool;
use noesis::{CrateType, LlvmBuildOptions, TargetSpec};

use super::ShowcaseDataset;

#[cfg(target_os = "linux")]
const EAGAIN: i32 = 11;
#[cfg(not(target_os = "linux"))]
const EAGAIN: i32 = 35;
const EINTR: i32 = 4;

const WAKE_TOKEN: u64 = 0;
const ACCEPT_TOKEN: u64 = 1;

const OP_POLL_READ: u64 = 1;
const OP_WRITE_FLUSH: u64 = 2;

/// Maximum Top-K results supported without heap allocation.
pub const MAX_TOP_K: usize = 32;
/// Default per-worker bump arena capacity (`512 KiB`, cacheline-aligned).
pub const DEFAULT_ARENA_CAPACITY: usize = 512 * 1024;
/// Maximum HTTP request body accepted (`64 KiB` so `u32` JSON tape fits inside the 512 KiB arena).
pub const MAX_SHOWCASE_BODY_BYTES: usize = 64 * 1024;
/// Maximum HTTP request header block accepted (`16 KiB`).
pub const MAX_SHOWCASE_HEADER_BYTES: usize = 16 * 1024;
/// Per-connection reusable receive buffer size (`96 KiB`, > header + body limit).
const CONN_RX_BUF_BYTES: usize = 96 * 1024;
/// Per-connection reusable transmit buffer size (`8 KiB`).
const CONN_TX_BUF_BYTES: usize = 8 * 1024;

// =============================================================================
// 1. Dynamic Loader & Natively Compiled `noesis::core` Kernels (-O3 -march=native)
// =============================================================================

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
static SO_ARTIFACT_SEQ: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CResU64U32 {
    pub is_ok: bool,
    pub ok: u64,
    pub err: u32,
}

type FnSwissInsert =
    unsafe extern "C" fn(*mut u8, usize, *mut u64, usize, *mut u64, usize, u64, u64) -> CResU64U32;

type FnSwissLookup =
    unsafe extern "C" fn(*const u8, usize, *const u64, usize, *const u64, usize, u64) -> CResU64U32;

type FnJsonStructuralIndex = unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64;
type FnJsonTapeScanChecked = unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> CResU64U32;

type FnQ8BatchRerank = unsafe extern "C" fn(
    *const f32,
    usize,
    *const u8,
    usize,
    *mut f32,
    usize,
    usize,
    usize,
    f32,
    f32,
);

/// Formal verification & native compilation audit record for one `noesis::core` module.
#[derive(Debug, Clone)]
pub struct KernelModuleAudit {
    pub name: &'static str,
    pub module_path: &'static str,
    pub file_path: &'static str,
    pub unsafe_blocks: usize,
    pub function_count: usize,
    pub eliminated_bounds_checks: usize,
    pub compile_ms: f64,
    pub output_bytes: usize,
    pub blake3_hex: String,
}

/// Aggregate formal proof & native compilation audit across all 3 compiled showcase modules.
#[derive(Debug, Clone)]
pub struct KernelAuditSummary {
    pub modules: Vec<KernelModuleAudit>,
    pub total_unsafe_blocks: usize,
    pub total_functions: usize,
    pub total_eliminated_bounds_checks: usize,
}

struct LoadedCoreLib {
    handle: *mut c_void,
    path: PathBuf,
}

// SAFETY: A loaded read-only `.so` containing pure Noesis `!N2` machine code has no mutable
// shared global state and its resolved code pointers are safe to invoke concurrently across threads.
unsafe impl Send for LoadedCoreLib {}
unsafe impl Sync for LoadedCoreLib {}

impl LoadedCoreLib {
    fn compile_and_open(module_name: &str) -> Result<(Self, KernelModuleAudit), String> {
        let info = get_core_module(module_name)
            .ok_or_else(|| format!("unknown core module `{module_name}`"))?;
        let verified = verify_core_module(module_name)?;

        let seq = SO_ARTIFACT_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(format!("/tmp/noesis_showcase_{module_name}_{pid}_{seq}.so"));

        let opts = LlvmBuildOptions {
            target: TargetSpec::host(),
            crate_type: CrateType::Cdylib,
            symbol_prefix: "noesis".to_string(),
            run_nir_opt: true,
            ..LlvmBuildOptions::default()
        };

        let t0 = Instant::now();
        let build = compile_core_module_llvm(module_name, &opts, &path)?;
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let c_path = CString::new(
            path.to_str()
                .ok_or_else(|| format!("non-UTF-8 .so path: {}", path.display()))?,
        )
        .map_err(|_| "interior NUL in .so path".to_string())?;

        // SAFETY: `c_path` is a valid NUL-terminated path to the freshly linked ELF `.so`.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let _ = fs::remove_file(&path);
            return Err(format!(
                "dlopen failed for compiled core::{module_name} at {}",
                path.display()
            ));
        }

        // Unlink the temporary `.so` immediately after `dlopen` maps its segments so no temp
        // artifacts ever leak into `/tmp`, even for process-lifetime cached instances.
        let _ = fs::remove_file(&path);

        let audit = KernelModuleAudit {
            name: info.name,
            module_path: info.module_path,
            file_path: info.file_path,
            unsafe_blocks: 0,
            function_count: verified.function_count,
            eliminated_bounds_checks: verified.eliminated_bounds_checks,
            compile_ms,
            output_bytes: build.output_bytes,
            blake3_hex: verified.blake3_hex,
        };

        Ok((Self { handle, path }, audit))
    }

    unsafe fn sym<T>(&self, name: &str) -> Result<T, String> {
        let c_name = CString::new(name).map_err(|_| format!("invalid symbol name `{name}`"))?;
        // SAFETY: `self.handle` is a live `dlopen` handle and `c_name` is NUL-terminated.
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(format!(
                "missing symbol `{name}` in compiled library {}",
                self.path.display()
            ));
        }
        // SAFETY: Caller specifies the exact C-ABI function pointer type matching the `!N2` signature.
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for LoadedCoreLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: Unloading uniquely owned `dlopen` handle after all callers have ceased.
            unsafe {
                dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
        let _ = fs::remove_file(&self.path);
    }
}

/// Natively compiled (`-O3 -march=native`) zero-`unsafe` Noesis core kernels backing the server.
pub struct NativeNoesisKernels {
    _swisstable_lib: LoadedCoreLib,
    _json_tape_lib: LoadedCoreLib,
    _q8_tensor_lib: LoadedCoreLib,
    pub swisstable_insert: FnSwissInsert,
    pub swisstable_lookup: FnSwissLookup,
    pub json_structural_index: FnJsonStructuralIndex,
    pub json_tape_scan_checked: FnJsonTapeScanChecked,
    pub q8_batch_rerank: FnQ8BatchRerank,
    audit: KernelAuditSummary,
}

static GLOBAL_KERNELS: OnceLock<Arc<NativeNoesisKernels>> = OnceLock::new();

impl NativeNoesisKernels {
    /// Freshly verifies and compiles `core::swisstable`, `core::json_tape`, and `core::q8_tensor`
    /// to native host shared libraries (`-O3 -march=native`).
    pub fn compile_fresh() -> Result<Arc<Self>, String> {
        let (swiss_lib, swiss_audit) = LoadedCoreLib::compile_and_open("swisstable")?;
        let (json_lib, json_audit) = LoadedCoreLib::compile_and_open("json_tape")?;
        let (q8_lib, q8_audit) = LoadedCoreLib::compile_and_open("q8_tensor")?;

        // SAFETY: Function pointer signatures match `stdlib/core/{swisstable,json_tape,q8_tensor}.noe`.
        let (
            swisstable_insert,
            swisstable_lookup,
            json_structural_index,
            json_tape_scan_checked,
            q8_batch_rerank,
        ) = unsafe {
            (
                swiss_lib.sym::<FnSwissInsert>("noesis_swisstable_insert")?,
                swiss_lib.sym::<FnSwissLookup>("noesis_swisstable_lookup")?,
                json_lib.sym::<FnJsonStructuralIndex>("noesis_json_structural_index")?,
                json_lib.sym::<FnJsonTapeScanChecked>("noesis_json_tape_scan_checked")?,
                q8_lib.sym::<FnQ8BatchRerank>("noesis_q8_batch_rerank")?,
            )
        };

        let modules = vec![swiss_audit, json_audit, q8_audit];
        let total_functions = modules.iter().map(|m| m.function_count).sum();
        let total_eliminated_bounds_checks =
            modules.iter().map(|m| m.eliminated_bounds_checks).sum();

        Ok(Arc::new(Self {
            _swisstable_lib: swiss_lib,
            _json_tape_lib: json_lib,
            _q8_tensor_lib: q8_lib,
            swisstable_insert,
            swisstable_lookup,
            json_structural_index,
            json_tape_scan_checked,
            q8_batch_rerank,
            audit: KernelAuditSummary {
                modules,
                total_unsafe_blocks: 0,
                total_functions,
                total_eliminated_bounds_checks,
            },
        }))
    }

    /// Returns a process-wide cached instance of the compiled native kernels (ideal for fast tests).
    pub fn global() -> Result<Arc<Self>, String> {
        if let Some(existing) = GLOBAL_KERNELS.get() {
            return Ok(Arc::clone(existing));
        }
        let compiled = Self::compile_fresh()?;
        Ok(Arc::clone(GLOBAL_KERNELS.get_or_init(|| compiled)))
    }

    /// Returns the formal safety proof and compilation audit summary.
    pub fn audit_summary(&self) -> KernelAuditSummary {
        self.audit.clone()
    }
}

// =============================================================================
// 2. Per-Request Reusable Bump Arena (`RequestArena`, backed by `OwnedBuf`)
// =============================================================================

/// Fixed-capacity per-worker bump arena backed by a single cacheline-aligned [`OwnedBuf`].
///
/// Reset to offset `0` immediately after every HTTP request, guaranteeing zero per-request
/// heap allocations and strictly O(1) bounded memory footprint under sustained load.
pub struct RequestArena {
    buf: OwnedBuf,
    offset: usize,
    peak_offset: usize,
    resets: u64,
}

impl RequestArena {
    /// Allocates a cacheline-aligned (`64`-byte) reusable bump arena of `capacity` bytes.
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: OwnedBuf::new(capacity),
            offset: 0,
            peak_offset: 0,
            resets: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn peak_offset(&self) -> usize {
        self.peak_offset
    }

    #[inline]
    pub fn resets(&self) -> u64 {
        self.resets
    }

    #[inline]
    pub fn raw_addr(&self) -> usize {
        self.buf.raw_addr()
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.buf.alignment()
    }

    /// Resets the bump cursor to offset `0` in O(1) without freeing or reallocating.
    #[inline]
    pub fn reset(&mut self) {
        self.offset = 0;
        self.resets = self.resets.wrapping_add(1);
    }

    /// Carves an aligned byte slice `[0..len]` out of the arena without heap allocation.
    pub fn alloc_bytes(&mut self, len: usize, align: usize) -> Option<&mut [u8]> {
        if !align.is_power_of_two() || align > CACHELINE_ALIGN {
            return None;
        }
        let aligned = (self.offset.checked_add(align - 1)?) & !(align - 1);
        let end = aligned.checked_add(len)?;
        if end > self.buf.capacity() {
            return None;
        }
        self.offset = end;
        if end > self.peak_offset {
            self.peak_offset = end;
        }
        Some(&mut self.buf.as_full_mut_slice()[aligned..end])
    }

    /// Carves a 4-byte-aligned `&mut [u32]` slice out of the arena (zero heap allocation).
    pub fn alloc_u32_slice(&mut self, count: usize) -> Option<&mut [u32]> {
        let byte_len = count.checked_mul(std::mem::size_of::<u32>())?;
        let raw = self.alloc_bytes(byte_len, std::mem::align_of::<u32>())?;
        // SAFETY: `OwnedBuf` is 64-byte aligned, `alloc_bytes` aligned the offset to 4 bytes,
        // the backing memory is initialized (from `alloc_zeroed` / prior writes), and `raw`
        // exclusively borrows `[aligned..end]` for the returned lifetime.
        Some(unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u32>(), count) })
    }

    /// Carves a 4-byte-aligned `&mut [f32]` slice out of the arena (zero heap allocation).
    pub fn alloc_f32_slice(&mut self, count: usize) -> Option<&mut [f32]> {
        let byte_len = count.checked_mul(std::mem::size_of::<f32>())?;
        let raw = self.alloc_bytes(byte_len, std::mem::align_of::<f32>())?;
        // SAFETY: `OwnedBuf` is 64-byte aligned, `alloc_bytes` aligned the offset to 4 bytes,
        // and every 4-byte pattern is overwritten before reading or already initialized.
        Some(unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<f32>(), count) })
    }
}

/// Zero-allocation `fmt::Write` formatter writing directly into a borrowed arena byte slice.
struct ArenaByteWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> ArenaByteWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        let end = self.len + bytes.len();
        if end <= self.buf.len() {
            self.buf[self.len..end].copy_from_slice(bytes);
            self.len = end;
        }
    }

    #[inline]
    fn write_u64(&mut self, mut val: u64) {
        let mut tmp = [0u8; 20];
        if val == 0 {
            self.write_bytes(b"0");
            return;
        }
        let mut i = 20;
        while val > 0 {
            i -= 1;
            tmp[i] = b'0' + (val % 10) as u8;
            val /= 10;
        }
        self.write_bytes(&tmp[i..]);
    }
}

impl fmt::Write for ArenaByteWriter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let end = self.len.checked_add(bytes.len()).ok_or(fmt::Error)?;
        if end > self.buf.len() {
            return Err(fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        Ok(())
    }
}

// =============================================================================
// 3. Read-Only Native SwissTable KV Store & Zero-Alloc Parsing / Top-K Helpers
// =============================================================================

struct NoesisSwissTable {
    ctrl: Vec<u8>,
    keys: Vec<u64>,
    vals: Vec<u64>,
    capacity: usize,
}

impl NoesisSwissTable {
    fn from_dataset(
        dataset: &ShowcaseDataset,
        kernels: &NativeNoesisKernels,
    ) -> Result<Self, String> {
        let cap = dataset.kv_capacity;
        let mut ctrl = vec![0u8; cap];
        let mut keys = vec![0u64; cap];
        let mut vals = vec![0u64; cap];

        for &(k, v) in &dataset.kv_entries {
            // SAFETY: `ctrl`, `keys`, `vals` all have power-of-two length `cap` matching
            // `stdlib/core/swisstable.noe::swisstable_insert`.
            let res = unsafe {
                (kernels.swisstable_insert)(
                    ctrl.as_mut_ptr(),
                    cap,
                    keys.as_mut_ptr(),
                    cap,
                    vals.as_mut_ptr(),
                    cap,
                    k,
                    v,
                )
            };
            if !res.is_ok {
                return Err(format!(
                    "native swisstable_insert failed for key {k} (err={})",
                    res.err
                ));
            }
        }

        Ok(Self {
            ctrl,
            keys,
            vals,
            capacity: cap,
        })
    }

    #[inline]
    fn lookup(&self, kernels: &NativeNoesisKernels, key: u64) -> Option<u64> {
        // SAFETY: `ctrl`, `keys`, `vals` are immutable read-only slices of power-of-two length
        // `self.capacity`, verified statically by `stdlib/core/swisstable.noe::swisstable_lookup`.
        let res = unsafe {
            (kernels.swisstable_lookup)(
                self.ctrl.as_ptr(),
                self.capacity,
                self.keys.as_ptr(),
                self.capacity,
                self.vals.as_ptr(),
                self.capacity,
                key,
            )
        };
        if res.is_ok {
            Some(res.ok)
        } else {
            None
        }
    }
}

/// Zero-allocation parser for `POST /vector/rerank` JSON body `{"k":5,"query":[...]}`
/// writing floats directly into caller-provided `out_query` (allocated inside `RequestArena`).
///
/// Returns `Ok(Option<usize>)` containing the optional `"k"` field when `query` has exact
/// length `out_query.len()` and every element is a finite `f32`.
pub fn parse_rerank_body_zero_alloc(
    body: &[u8],
    out_query: &mut [f32],
) -> Result<Option<usize>, &'static str> {
    let mut i = skip_ws(body, 0);
    if i >= body.len() || body[i] != b'{' {
        return Err("expected `{`");
    }
    i = skip_ws(body, i + 1);

    let mut parsed_k: Option<usize> = None;
    let mut saw_query = false;
    let mut expect_more = false;

    while i < body.len() {
        if body[i] == b'}' {
            if expect_more {
                return Err("trailing comma in object");
            }
            i = skip_ws(body, i + 1);
            if i != body.len() {
                return Err("trailing bytes after JSON object");
            }
            return if saw_query {
                Ok(parsed_k)
            } else {
                Err("missing required `query` field")
            };
        }

        let (key, next_i) = parse_json_simple_key(body, i)?;
        i = skip_ws(body, next_i);
        if i >= body.len() || body[i] != b':' {
            return Err("expected `:` after object key");
        }
        i = skip_ws(body, i + 1);

        match key {
            b"k" => {
                let (num_slice, after) = scan_number_token(body, i)?;
                let s = std::str::from_utf8(num_slice).map_err(|_| "invalid UTF-8 in k")?;
                let k_val = s.parse::<usize>().map_err(|_| "invalid integer k")?;
                parsed_k = Some(k_val);
                i = skip_ws(body, after);
            }
            b"query" => {
                if saw_query {
                    return Err("duplicate query field");
                }
                if i >= body.len() || body[i] != b'[' {
                    return Err("expected `[` for query array");
                }
                i = skip_ws(body, i + 1);
                let mut count = 0usize;
                if i < body.len() && body[i] == b']' {
                    i = skip_ws(body, i + 1);
                } else {
                    loop {
                        if count >= out_query.len() {
                            return Err("query vector exceeds expected dimensionality");
                        }
                        let (num_slice, after) = scan_number_token(body, i)?;
                        let s =
                            std::str::from_utf8(num_slice).map_err(|_| "invalid UTF-8 in float")?;
                        let val = s.parse::<f32>().map_err(|_| "invalid float in query")?;
                        if !val.is_finite() {
                            return Err("non-finite float in query");
                        }
                        out_query[count] = val;
                        count += 1;
                        i = skip_ws(body, after);
                        if i >= body.len() {
                            return Err("unterminated query array");
                        }
                        if body[i] == b',' {
                            i = skip_ws(body, i + 1);
                        } else if body[i] == b']' {
                            i = skip_ws(body, i + 1);
                            break;
                        } else {
                            return Err("expected `,` or `]` in query array");
                        }
                    }
                }
                if count != out_query.len() {
                    return Err("query vector length mismatch");
                }
                saw_query = true;
            }
            _ => return Err("unsupported field in rerank request"),
        }

        if i < body.len() && body[i] == b',' {
            i = skip_ws(body, i + 1);
            expect_more = true;
        } else {
            expect_more = false;
        }
    }

    Err("unterminated JSON object")
}

#[inline]
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

#[inline]
fn parse_json_simple_key(bytes: &[u8], i: usize) -> Result<(&[u8], usize), &'static str> {
    if i >= bytes.len() || bytes[i] != b'"' {
        return Err("expected JSON string key");
    }
    let start = i + 1;
    let mut j = start;
    while j < bytes.len() {
        let b = bytes[j];
        if b == b'"' {
            return Ok((&bytes[start..j], j + 1));
        }
        if b == b'\\' || b < 0x20 {
            return Err("unexpected escape or control byte in key");
        }
        j += 1;
    }
    Err("unterminated JSON string key")
}

#[inline]
fn scan_number_token(bytes: &[u8], i: usize) -> Result<(&[u8], usize), &'static str> {
    let start = i;
    let mut j = i;
    while j < bytes.len() && matches!(bytes[j], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
        j += 1;
    }
    if j == start {
        return Err("expected JSON number");
    }
    Ok((&bytes[start..j], j))
}

/// Zero-allocation Top-K selection into a stack-allocated fixed buffer (`k <= MAX_TOP_K`).
/// Orders entries descending by `score`, breaking ties ascending by `doc_id`.
#[inline]
fn select_top_k_stack(scores: &[f32], k: usize, out: &mut [(usize, f32); MAX_TOP_K]) -> usize {
    let limit = k.min(MAX_TOP_K).min(scores.len());
    if limit == 0 {
        return 0;
    }
    let mut len = 0usize;
    for (id, &score) in scores.iter().enumerate() {
        if len == limit {
            let worst = out[limit - 1];
            if score < worst.1 || (score == worst.1 && id >= worst.0) {
                continue;
            }
        }
        let mut pos = len;
        if len < limit {
            len += 1;
        } else {
            pos = limit - 1;
        }
        while pos > 0 {
            let prev = out[pos - 1];
            let better = score > prev.1 || (score == prev.1 && id < prev.0);
            if !better {
                break;
            }
            out[pos] = prev;
            pos -= 1;
        }
        out[pos] = (id, score);
    }
    len
}

/// Strict RFC 8259 JSON string escaper writing directly into an [`ArenaByteWriter`].
fn write_json_escaped(w: &mut ArenaByteWriter<'_>, raw: &str) -> fmt::Result {
    for ch in raw.chars() {
        match ch {
            '"' => w.write_str("\\\"")?,
            '\\' => w.write_str("\\\\")?,
            '\x08' => w.write_str("\\b")?,
            '\x0c' => w.write_str("\\f")?,
            '\n' => w.write_str("\\n")?,
            '\r' => w.write_str("\\r")?,
            '\t' => w.write_str("\\t")?,
            c if (c as u32) < 0x20 => write!(w, "\\u{:04x}", c as u32)?,
            c => w.write_char(c)?,
        }
    }
    Ok(())
}

/// Send/Sync wrapper for strictly disjoint parallel output slices inside `WorkStealingPool::par_for`.
#[derive(Clone, Copy)]
struct DisjointF32Ptr(*mut f32);

// SAFETY: `WorkStealingPool::par_for` partitions `[0, rows)` into strictly disjoint `[start, end)`
// ranges, so no two worker threads ever alias any element of the output score slice.
unsafe impl Send for DisjointF32Ptr {}
unsafe impl Sync for DisjointF32Ptr {}

impl DisjointF32Ptr {
    #[inline]
    unsafe fn add(self, offset: usize) -> *mut f32 {
        // SAFETY: Caller guarantees `offset <= total_len`.
        unsafe { self.0.add(offset) }
    }
}

// =============================================================================
// 4. Multi-Core Server Configuration, Cache-Line-Padded Telemetry & Dispatch
// =============================================================================

/// Configuration for [`NoesisShowcaseServer`].
#[derive(Debug, Clone)]
pub struct NoesisServerConfig {
    /// Number of worker reactor threads (each with its own `CompletionRing` + `RequestArena`).
    pub num_workers: usize,
    /// Per-worker bump arena capacity in bytes (default `512 KiB`).
    pub arena_capacity: usize,
    /// When `true`, `POST /vector/rerank` fans out across `WorkStealingPool` by default
    /// (can always be overridden per request with `?parallel=1` or `?parallel=0`).
    pub parallel_rerank: bool,
    /// HTTP/1.1 framing & payload limits.
    pub limits: HttpLimits,
}

impl Default for NoesisServerConfig {
    fn default() -> Self {
        let cpus = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            num_workers: cpus.clamp(2, 8),
            arena_capacity: DEFAULT_ARENA_CAPACITY,
            parallel_rerank: false,
            limits: HttpLimits {
                max_header_bytes: MAX_SHOWCASE_HEADER_BYTES,
                max_headers: 64,
                max_body_bytes: MAX_SHOWCASE_BODY_BYTES,
            },
        }
    }
}

/// Cacheline-padded per-worker counters avoiding cross-core MESI false sharing.
#[repr(align(64))]
struct WorkerStats {
    requests_served: AtomicU64,
    arena_resets: AtomicU64,
    parallel_reranks: AtomicU64,
    max_arena_peak: AtomicUsize,
}

impl WorkerStats {
    fn new() -> Self {
        Self {
            requests_served: AtomicU64::new(0),
            arena_resets: AtomicU64::new(0),
            parallel_reranks: AtomicU64::new(0),
            max_arena_peak: AtomicUsize::new(0),
        }
    }
}

#[repr(align(64))]
struct ShutdownSignal {
    flag: AtomicBool,
}

struct WorkerChannel {
    inbox: Mutex<VecDeque<AsyncTcpStream>>,
    wake_wfd: Mutex<Option<OwnedFd>>,
}

impl WorkerChannel {
    fn push_and_wake(&self, stream: AsyncTcpStream) {
        if let Ok(mut q) = self.inbox.lock() {
            q.push_back(stream);
        }
        self.wake();
    }

    fn wake(&self) {
        if let Ok(guard) = self.wake_wfd.lock() {
            if let Some(ref wfd) = *guard {
                let _ = write_fd(wfd.as_raw_fd(), b"w");
            }
        }
    }
}

struct ServerShared {
    kernels: Arc<NativeNoesisKernels>,
    kv: NoesisSwissTable,
    q8_matrix: Vec<u8>,
    vec_rows: usize,
    vec_cols: usize,
    q8_scale: f32,
    q8_bias: f32,
    pool: WorkStealingPool,
    config: NoesisServerConfig,
    shutdown: ShutdownSignal,
    worker_stats: Vec<WorkerStats>,
    connections_accepted: AtomicU64,
}

impl ServerShared {
    /// Dispatches a parsed zero-copy [`HttpRequestView`] using only `arena` and writes the
    /// complete HTTP/1.1 response directly into `tx_buf` with **zero heap allocations**.
    #[inline]
    fn handle_request(
        &self,
        worker_idx: usize,
        req: &HttpRequestView<'_>,
        keep_alive: bool,
        arena: &mut RequestArena,
        tx_buf: &mut OwnedBuf,
    ) -> io::Result<()> {
        let is_head = req.method() == HttpMethod::Head;
        match (req.method(), req.path()) {
            (HttpMethod::Get | HttpMethod::Head, "/health") => write_json_response(
                tx_buf,
                HttpStatus::OK,
                keep_alive,
                is_head,
                br#"{"status":"ok"}"#,
            ),
            (HttpMethod::Get | HttpMethod::Head, "/kv") => {
                self.handle_kv(req, keep_alive, is_head, arena, tx_buf)
            }
            (HttpMethod::Post, "/json/scan") => {
                self.handle_json_scan(req, keep_alive, arena, tx_buf)
            }
            (HttpMethod::Post, "/vector/rerank") => {
                self.handle_vector_rerank(worker_idx, req, keep_alive, arena, tx_buf)
            }
            _ => {
                let scratch = arena
                    .alloc_bytes(2048, 8)
                    .ok_or_else(|| io::Error::other("arena exhausted on 404"))?;
                let mut w = ArenaByteWriter::new(scratch);
                let _ = w.write_str(r#"{"error":"not_found","path":""#);
                let _ = write_json_escaped(&mut w, req.path());
                let _ = w.write_str(r#""}"#);
                write_json_response(
                    tx_buf,
                    HttpStatus::NOT_FOUND,
                    keep_alive,
                    is_head,
                    w.as_bytes(),
                )
            }
        }
    }

    fn handle_kv(
        &self,
        req: &HttpRequestView<'_>,
        keep_alive: bool,
        is_head: bool,
        arena: &mut RequestArena,
        tx_buf: &mut OwnedBuf,
    ) -> io::Result<()> {
        let Some(key_str) = req.query_param("key") else {
            return write_json_response(
                tx_buf,
                HttpStatus::BAD_REQUEST,
                keep_alive,
                is_head,
                br#"{"error":"invalid_key"}"#,
            );
        };
        let Ok(key) = key_str.parse::<u64>() else {
            return write_json_response(
                tx_buf,
                HttpStatus::BAD_REQUEST,
                keep_alive,
                is_head,
                br#"{"error":"invalid_key"}"#,
            );
        };

        let scratch = arena
            .alloc_bytes(128, 8)
            .ok_or_else(|| io::Error::other("arena exhausted on /kv"))?;
        let mut w = ArenaByteWriter::new(scratch);
        match self.kv.lookup(&self.kernels, key) {
            Some(val) => {
                w.write_bytes(br#"{"found":true,"key":"#);
                w.write_u64(key);
                w.write_bytes(br#","value":"#);
                w.write_u64(val);
                w.write_bytes(b"}");
            }
            None => {
                w.write_bytes(br#"{"found":false,"key":"#);
                w.write_u64(key);
                w.write_bytes(b"}");
            }
        }
        write_json_response(tx_buf, HttpStatus::OK, keep_alive, is_head, w.as_bytes())
    }

    fn handle_json_scan(
        &self,
        req: &HttpRequestView<'_>,
        keep_alive: bool,
        arena: &mut RequestArena,
        tx_buf: &mut OwnedBuf,
    ) -> io::Result<()> {
        let body = req.body();
        let strict = req.query_param("strict") == Some("1");
        let tape_len = body.len().max(1);
        let Some(tape) = arena.alloc_u32_slice(tape_len) else {
            return write_json_response(
                tx_buf,
                HttpStatus::PAYLOAD_TOO_LARGE,
                false,
                false,
                br#"{"error":"payload_too_large"}"#,
            );
        };

        if strict {
            // SAFETY: `body` and `tape` are valid slices matching `stdlib/core/json_tape.noe`.
            let res = unsafe {
                (self.kernels.json_tape_scan_checked)(
                    body.as_ptr(),
                    body.len(),
                    tape.as_mut_ptr(),
                    tape.len(),
                )
            };
            let scratch = arena
                .alloc_bytes(160, 8)
                .ok_or_else(|| io::Error::other("arena exhausted on /json/scan"))?;
            let mut w = ArenaByteWriter::new(scratch);
            if res.is_ok {
                w.write_bytes(br#"{"bytes":"#);
                w.write_u64(body.len() as u64);
                w.write_bytes(br#","structural_tokens":"#);
                w.write_u64(res.ok);
                w.write_bytes(br#","valid":true}"#);
                return write_json_response(
                    tx_buf,
                    HttpStatus::OK,
                    keep_alive,
                    false,
                    w.as_bytes(),
                );
            } else {
                w.write_bytes(br#"{"valid":false,"error_code":"#);
                w.write_u64(u64::from(res.err));
                w.write_bytes(b"}");
                return write_json_response(
                    tx_buf,
                    HttpStatus::BAD_REQUEST,
                    keep_alive,
                    false,
                    w.as_bytes(),
                );
            }
        }

        // Fast path: 64-byte SIMD bitmask + lagging-cursor tail structural tape indexer.
        // SAFETY: `tape.len() >= body.len()`, matching `json_structural_index`'s guard contract.
        let count = unsafe {
            (self.kernels.json_structural_index)(
                body.as_ptr(),
                body.len(),
                tape.as_mut_ptr(),
                tape.len(),
            )
        } as usize;
        let first_offset = if count > 0 { tape[0] } else { 0 };
        let last_offset = if count > 0 { tape[count - 1] } else { 0 };

        let scratch = arena
            .alloc_bytes(192, 8)
            .ok_or_else(|| io::Error::other("arena exhausted on /json/scan"))?;
        let mut w = ArenaByteWriter::new(scratch);
        w.write_bytes(br#"{"bytes":"#);
        w.write_u64(body.len() as u64);
        w.write_bytes(br#","structural_tokens":"#);
        w.write_u64(count as u64);
        w.write_bytes(br#","first_offset":"#);
        w.write_u64(u64::from(first_offset));
        w.write_bytes(br#","last_offset":"#);
        w.write_u64(u64::from(last_offset));
        w.write_bytes(b"}");
        write_json_response(tx_buf, HttpStatus::OK, keep_alive, false, w.as_bytes())
    }

    fn handle_vector_rerank(
        &self,
        worker_idx: usize,
        req: &HttpRequestView<'_>,
        keep_alive: bool,
        arena: &mut RequestArena,
        tx_buf: &mut OwnedBuf,
    ) -> io::Result<()> {
        let Some(query_buf) = arena.alloc_f32_slice(self.vec_cols) else {
            return write_json_response(
                tx_buf,
                HttpStatus::INTERNAL_SERVER_ERROR,
                keep_alive,
                false,
                br#"{"error":"arena_exhausted"}"#,
            );
        };
        let Ok(body_k) = parse_rerank_body_zero_alloc(req.body(), query_buf) else {
            return write_json_response(
                tx_buf,
                HttpStatus::BAD_REQUEST,
                keep_alive,
                false,
                br#"{"error":"invalid_vector_query"}"#,
            );
        };

        let query_k = req.query_param("k").and_then(|s| s.parse::<usize>().ok());
        let k = body_k.or(query_k).unwrap_or(5);
        if k == 0 || k > MAX_TOP_K {
            return write_json_response(
                tx_buf,
                HttpStatus::BAD_REQUEST,
                keep_alive,
                false,
                br#"{"error":"invalid_vector_query"}"#,
            );
        }

        let mut query_stack = [0.0_f32; 256];
        let query_slice: &[f32] = if self.vec_cols <= query_stack.len() {
            query_stack[..self.vec_cols].copy_from_slice(query_buf);
            &query_stack[..self.vec_cols]
        } else {
            return write_json_response(
                tx_buf,
                HttpStatus::BAD_REQUEST,
                keep_alive,
                false,
                br#"{"error":"unsupported_dims"}"#,
            );
        };

        let Some(scores) = arena.alloc_f32_slice(self.vec_rows) else {
            return write_json_response(
                tx_buf,
                HttpStatus::INTERNAL_SERVER_ERROR,
                keep_alive,
                false,
                br#"{"error":"arena_exhausted"}"#,
            );
        };

        let use_parallel = match req.query_param("parallel") {
            Some("1") => true,
            Some("0") => false,
            _ => self.config.parallel_rerank,
        };

        if use_parallel && self.pool.num_workers() > 1 && self.vec_rows >= 128 {
            self.worker_stats[worker_idx]
                .parallel_reranks
                .fetch_add(1, Ordering::Relaxed);
            let scores_ptr = DisjointF32Ptr(scores.as_mut_ptr());
            let q8_matrix = &self.q8_matrix;
            let cols = self.vec_cols;
            let scale = self.q8_scale;
            let bias = self.q8_bias;
            let fn_rerank = self.kernels.q8_batch_rerank;
            let grain = (self.vec_rows / self.pool.num_workers()).max(64);

            self.pool.par_for(self.vec_rows, grain, |r_start, r_end| {
                let chunk_rows = r_end - r_start;
                let mat_slice = &q8_matrix[r_start * cols..r_end * cols];
                // SAFETY: `par_for` guarantees disjoint `[r_start, r_end)` slices across threads,
                // and `q8_batch_rerank` is formally proven 0-bounds-check pure machine code.
                unsafe {
                    fn_rerank(
                        query_slice.as_ptr(),
                        cols,
                        mat_slice.as_ptr(),
                        mat_slice.len(),
                        scores_ptr.add(r_start),
                        chunk_rows,
                        chunk_rows,
                        cols,
                        scale,
                        bias,
                    );
                }
            });
        } else {
            // SAFETY: Slice lengths satisfy `stdlib/core/q8_tensor.noe::q8_batch_rerank` guards.
            unsafe {
                (self.kernels.q8_batch_rerank)(
                    query_slice.as_ptr(),
                    self.vec_cols,
                    self.q8_matrix.as_ptr(),
                    self.q8_matrix.len(),
                    scores.as_mut_ptr(),
                    self.vec_rows,
                    self.vec_rows,
                    self.vec_cols,
                    self.q8_scale,
                    self.q8_bias,
                );
            }
        }

        let mut top = [(0usize, 0.0_f32); MAX_TOP_K];
        let top_len = select_top_k_stack(scores, k, &mut top);

        let scratch = arena
            .alloc_bytes(2048, 8)
            .ok_or_else(|| io::Error::other("arena exhausted on /vector/rerank"))?;
        let mut w = ArenaByteWriter::new(scratch);
        let _ = w.write_str(r#"{"top_k":["#);
        for (idx, &(doc_id, score)) in top[..top_len].iter().enumerate() {
            if idx > 0 {
                let _ = w.write_char(',');
            }
            let _ = write!(w, r#"{{"id":{doc_id},"score":{score:.6}}}"#);
        }
        let _ = write!(
            w,
            r#"],"rows_scored":{},"dims":{}}}"#,
            self.vec_rows, self.vec_cols
        );
        write_json_response(tx_buf, HttpStatus::OK, keep_alive, false, w.as_bytes())
    }
}

#[inline]
fn write_json_response(
    tx_buf: &mut OwnedBuf,
    status: HttpStatus,
    keep_alive: bool,
    is_head: bool,
    body: &[u8],
) -> io::Result<()> {
    let mut writer = HttpResponseWriter::new(tx_buf);
    writer.write_status(status)?;
    writer.write_header("Content-Type", "application/json")?;
    writer.write_content_length(body.len())?;
    writer.write_header(
        "Connection",
        if keep_alive { "keep-alive" } else { "close" },
    )?;
    let wire_body = if is_head { &[][..] } else { body };
    writer.finish_with_body(wire_body)?;
    Ok(())
}

// =============================================================================
// 5. Flat O(1) Slab Connection Reactor (`CompletionRing` Poll + Direct `OwnedBuf` I/O)
// =============================================================================

struct ConnState {
    stream: AsyncTcpStream,
    rx_buf: OwnedBuf,
    tx_buf: Option<OwnedBuf>,
    rx_start: usize,
    rx_end: usize,
    tx_expected: usize,
    close_after_write: bool,
}

impl ConnState {
    fn new(stream: AsyncTcpStream) -> Self {
        Self {
            stream,
            rx_buf: OwnedBuf::new(CONN_RX_BUF_BYTES),
            tx_buf: Some(OwnedBuf::new(CONN_TX_BUF_BYTES)),
            rx_start: 0,
            rx_end: 0,
            tx_expected: 0,
            close_after_write: false,
        }
    }

    #[inline]
    fn fd(&self) -> i32 {
        self.stream.as_raw_fd()
    }
}

#[inline]
fn encode_slot_token(slot: usize, op_tag: u64) -> u64 {
    (((slot as u64) + 1) << 2) | op_tag
}

#[inline]
fn decode_slot_token(token: u64) -> (usize, u64) {
    (((token >> 2) - 1) as usize, token & 0b11)
}

#[inline]
fn is_would_block(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::WouldBlock || err.raw_os_error() == Some(EAGAIN)
}

enum ConnStep {
    /// Connection needs readability notification via `CompletionRing::submit_poll_readable`.
    WaitReadable,
    /// Connection submitted an async `CompletionRing::submit_write` for backpressured tail flush.
    WritingAsync,
    /// Connection closed or errored; free its slab slot.
    Close,
}

/// Drains non-blocking socket reads directly into `conn.rx_buf`, serves all complete HTTP/1.1
/// requests (including pipelined bursts) using `arena`, flushes responses via non-blocking
/// `write_fd` (falling back to async `CompletionRing::submit_write` on `EAGAIN`/short write),
/// and resets `arena` to offset `0` immediately after every single request.
fn drive_conn_readable(
    slot: usize,
    worker_idx: usize,
    conn: &mut ConnState,
    ring: &mut CompletionRing,
    arena: &mut RequestArena,
    shared: &ServerShared,
) -> ConnStep {
    let stats = &shared.worker_stats[worker_idx];
    let fd = conn.fd();

    let mut served_any = false;

    loop {
        // 1. Try processing any complete requests already buffered in `conn.rx_buf`.
        while conn.rx_start < conn.rx_end {
            let slice = &conn.rx_buf.as_full_slice()[conn.rx_start..conn.rx_end];
            match parse_request(slice, shared.config.limits) {
                Ok(parsed) => {
                    let keep_alive = parsed.request.keep_alive()
                        && !shared.shutdown.flag.load(Ordering::Acquire);
                    let Some(ref mut tx) = conn.tx_buf else {
                        return ConnStep::Close;
                    };
                    let write_res =
                        shared.handle_request(worker_idx, &parsed.request, keep_alive, arena, tx);

                    let peak = arena.peak_offset();
                    if peak > stats.max_arena_peak.load(Ordering::Relaxed) {
                        stats.max_arena_peak.store(peak, Ordering::Relaxed);
                    }
                    arena.reset();
                    stats.arena_resets.fetch_add(1, Ordering::Relaxed);
                    stats.requests_served.fetch_add(1, Ordering::Relaxed);

                    if write_res.is_err() {
                        return ConnStep::Close;
                    }

                    conn.rx_start += parsed.consumed;
                    if conn.rx_start >= conn.rx_end {
                        conn.rx_start = 0;
                        conn.rx_end = 0;
                    }
                    conn.close_after_write = !keep_alive;
                    served_any = true;

                    match flush_tx_buf(slot, conn, ring) {
                        FlushOutcome::Done => {
                            if conn.close_after_write
                                || shared.shutdown.flag.load(Ordering::Acquire)
                            {
                                return ConnStep::Close;
                            }
                        }
                        FlushOutcome::PendingAsync => return ConnStep::WritingAsync,
                        FlushOutcome::Error => return ConnStep::Close,
                    }
                }
                Err(HttpParseError::Incomplete) => break,
                Err(parse_err) => {
                    if let Some(ref mut tx) = conn.tx_buf {
                        let _ = write_json_response(
                            tx,
                            parse_err.status(),
                            false,
                            false,
                            br#"{"error":"bad_request"}"#,
                        );
                    }
                    let peak = arena.peak_offset();
                    if peak > stats.max_arena_peak.load(Ordering::Relaxed) {
                        stats.max_arena_peak.store(peak, Ordering::Relaxed);
                    }
                    arena.reset();
                    stats.arena_resets.fetch_add(1, Ordering::Relaxed);
                    stats.requests_served.fetch_add(1, Ordering::Relaxed);
                    conn.close_after_write = true;
                    return match flush_tx_buf(slot, conn, ring) {
                        FlushOutcome::PendingAsync => ConnStep::WritingAsync,
                        FlushOutcome::Done | FlushOutcome::Error => ConnStep::Close,
                    };
                }
            }
        }

        // Fast path: after serving and flushing all buffered requests, immediately re-arm
        // readiness poll without issuing a redundant guaranteed-EAGAIN read_fd syscall.
        if served_any && conn.rx_end == 0 {
            return ConnStep::WaitReadable;
        }

        // 2. Compact partial request prefix if needed.
        if conn.rx_start > 0 {
            let rem = conn.rx_end - conn.rx_start;
            if rem > 0 {
                conn.rx_buf
                    .as_full_mut_slice()
                    .copy_within(conn.rx_start..conn.rx_end, 0);
            }
            conn.rx_start = 0;
            conn.rx_end = rem;
        }

        if conn.rx_end >= conn.rx_buf.capacity() {
            if let Some(ref mut tx) = conn.tx_buf {
                let _ = write_json_response(
                    tx,
                    HttpStatus::PAYLOAD_TOO_LARGE,
                    false,
                    false,
                    br#"{"error":"payload_too_large"}"#,
                );
            }
            conn.close_after_write = true;
            return match flush_tx_buf(slot, conn, ring) {
                FlushOutcome::PendingAsync => ConnStep::WritingAsync,
                FlushOutcome::Done | FlushOutcome::Error => ConnStep::Close,
            };
        }

        // 3. Direct non-blocking read straight into `conn.rx_buf[rx_end..]` (zero copy!).
        match read_fd(fd, &mut conn.rx_buf.as_full_mut_slice()[conn.rx_end..]) {
            Ok(0) => return ConnStep::Close,
            Ok(n) => {
                conn.rx_end += n;
            }
            Err(e) if is_would_block(&e) => return ConnStep::WaitReadable,
            Err(_) => return ConnStep::Close,
        }
    }
}

enum FlushOutcome {
    Done,
    PendingAsync,
    Error,
}

#[inline]
fn flush_tx_buf(slot: usize, conn: &mut ConnState, ring: &mut CompletionRing) -> FlushOutcome {
    let fd = conn.fd();
    let Some(ref mut tx) = conn.tx_buf else {
        return FlushOutcome::Error;
    };
    let total = tx.len();
    if total == 0 {
        return FlushOutcome::Done;
    }

    match write_fd(fd, tx.as_slice()) {
        Ok(n) if n == total => FlushOutcome::Done,
        Ok(0) => FlushOutcome::Error,
        Ok(n) => {
            let rem = total - n;
            tx.as_mut_slice().copy_within(n..total, 0);
            tx.set_len(rem);
            let tx_owned = conn.tx_buf.take().unwrap();
            conn.tx_expected = rem;
            if ring
                .submit_write(encode_slot_token(slot, OP_WRITE_FLUSH), fd, tx_owned, None)
                .is_ok()
            {
                FlushOutcome::PendingAsync
            } else {
                FlushOutcome::Error
            }
        }
        Err(e) if is_would_block(&e) => {
            let tx_owned = conn.tx_buf.take().unwrap();
            conn.tx_expected = total;
            if ring
                .submit_write(encode_slot_token(slot, OP_WRITE_FLUSH), fd, tx_owned, None)
                .is_ok()
            {
                FlushOutcome::PendingAsync
            } else {
                FlushOutcome::Error
            }
        }
        Err(_) => FlushOutcome::Error,
    }
}

fn drain_pipe(fd: i32) {
    let mut drain = [0u8; 64];
    loop {
        match read_fd(fd, &mut drain) {
            Ok(0) => break,
            Ok(_) => continue,
            Err(_) => break,
        }
    }
}

fn worker_reactor_loop(
    worker_idx: usize,
    wake_rfd: OwnedFd,
    channel: Arc<WorkerChannel>,
    shared: Arc<ServerShared>,
) {
    // Declare `conns` and `wake_rfd` BEFORE `ring` so `ring` drops first.
    let mut conns: Vec<Option<ConnState>> = Vec::with_capacity(64);
    let mut free_slots: Vec<usize> = Vec::with_capacity(64);
    let _keep_wake_alive = &wake_rfd;
    let Ok(mut ring) = CompletionRing::new(512) else {
        return;
    };
    let mut arena = RequestArena::new(shared.config.arena_capacity);
    let mut cqe_batch: Vec<Cqe> = Vec::with_capacity(128);

    if ring
        .submit_poll_readable(WAKE_TOKEN, wake_rfd.as_raw_fd())
        .is_err()
    {
        return;
    }

    loop {
        if shared.shutdown.flag.load(Ordering::Acquire) {
            break;
        }
        if ring.submit_and_wait(1).is_err() {
            if shared.shutdown.flag.load(Ordering::Acquire) {
                break;
            }
            continue;
        }

        cqe_batch.clear();
        ring.drain_cqes(&mut cqe_batch);

        for mut cqe in cqe_batch.drain(..) {
            if cqe.user_data == WAKE_TOKEN {
                drain_pipe(wake_rfd.as_raw_fd());
                if shared.shutdown.flag.load(Ordering::Acquire) {
                    drop(ring);
                    return;
                }
                if let Ok(mut inbox) = channel.inbox.lock() {
                    while let Some(stream) = inbox.pop_front() {
                        let slot = if let Some(idx) = free_slots.pop() {
                            conns[idx] = Some(ConnState::new(stream));
                            idx
                        } else {
                            let idx = conns.len();
                            conns.push(Some(ConnState::new(stream)));
                            idx
                        };
                        let step = {
                            let conn = conns[slot].as_mut().unwrap();
                            drive_conn_readable(
                                slot, worker_idx, conn, &mut ring, &mut arena, &shared,
                            )
                        };
                        match step {
                            ConnStep::WaitReadable => {
                                let fd = conns[slot].as_ref().unwrap().fd();
                                if ring
                                    .submit_poll_readable(encode_slot_token(slot, OP_POLL_READ), fd)
                                    .is_err()
                                {
                                    conns[slot] = None;
                                    free_slots.push(slot);
                                }
                            }
                            ConnStep::WritingAsync => {}
                            ConnStep::Close => {
                                conns[slot] = None;
                                free_slots.push(slot);
                            }
                        }
                    }
                }
                if ring
                    .submit_poll_readable(WAKE_TOKEN, wake_rfd.as_raw_fd())
                    .is_err()
                {
                    drop(ring);
                    return;
                }
                continue;
            }

            let (slot, op_tag) = decode_slot_token(cqe.user_data);
            if slot >= conns.len() {
                continue;
            }

            let step = match conns[slot].as_mut() {
                None => continue,
                Some(conn) => match op_tag {
                    OP_POLL_READ => {
                        if cqe.res < 0 && cqe.res != -EINTR {
                            ConnStep::Close
                        } else {
                            drive_conn_readable(
                                slot, worker_idx, conn, &mut ring, &mut arena, &shared,
                            )
                        }
                    }
                    OP_WRITE_FLUSH => {
                        let Some(mut tx) = cqe.take_buf() else {
                            conns[slot] = None;
                            free_slots.push(slot);
                            continue;
                        };
                        if cqe.res == -EINTR || cqe.res == -EAGAIN {
                            if cqe.res == -EAGAIN {
                                thread::yield_now();
                            }
                            let fd = conn.fd();
                            if ring
                                .submit_write(encode_slot_token(slot, OP_WRITE_FLUSH), fd, tx, None)
                                .is_ok()
                            {
                                ConnStep::WritingAsync
                            } else {
                                ConnStep::Close
                            }
                        } else if cqe.res <= 0 {
                            ConnStep::Close
                        } else {
                            let written = cqe.res as usize;
                            if written < conn.tx_expected {
                                let rem = conn.tx_expected - written;
                                tx.as_mut_slice().copy_within(written..conn.tx_expected, 0);
                                tx.set_len(rem);
                                conn.tx_expected = rem;
                                let fd = conn.fd();
                                if ring
                                    .submit_write(
                                        encode_slot_token(slot, OP_WRITE_FLUSH),
                                        fd,
                                        tx,
                                        None,
                                    )
                                    .is_ok()
                                {
                                    ConnStep::WritingAsync
                                } else {
                                    ConnStep::Close
                                }
                            } else {
                                conn.tx_buf = Some(tx);
                                if conn.close_after_write
                                    || shared.shutdown.flag.load(Ordering::Acquire)
                                {
                                    ConnStep::Close
                                } else {
                                    drive_conn_readable(
                                        slot, worker_idx, conn, &mut ring, &mut arena, &shared,
                                    )
                                }
                            }
                        }
                    }
                    _ => ConnStep::Close,
                },
            };

            match step {
                ConnStep::WaitReadable => {
                    if let Some(ref conn) = conns[slot] {
                        if ring
                            .submit_poll_readable(encode_slot_token(slot, OP_POLL_READ), conn.fd())
                            .is_err()
                        {
                            conns[slot] = None;
                            free_slots.push(slot);
                        }
                    }
                }
                ConnStep::WritingAsync => {}
                ConnStep::Close => {
                    conns[slot] = None;
                    free_slots.push(slot);
                }
            }
        }
    }

    drop(ring);
}

// =============================================================================
// 6. Public Multi-Core `NoesisShowcaseServer` Handle
// =============================================================================

/// Live multi-core Noesis HTTP/1.1 + JSON + SwissTable KV + `@Q8` Vector Search server.
pub struct NoesisShowcaseServer {
    port: u16,
    io_backend: BackendKind,
    shared: Arc<ServerShared>,
    accept_wake_wfd: Mutex<Option<OwnedFd>>,
    worker_channels: Vec<Arc<WorkerChannel>>,
    accept_thread: Option<JoinHandle<()>>,
    worker_threads: Vec<JoinHandle<()>>,
}

impl NoesisShowcaseServer {
    /// Binds `127.0.0.1:0` and spawns the multi-core `CompletionRing` accept + worker pool.
    pub fn start(
        dataset: Arc<ShowcaseDataset>,
        kernels: Arc<NativeNoesisKernels>,
        config: NoesisServerConfig,
    ) -> io::Result<Self> {
        let num_workers = config.num_workers.max(1);
        let kv = NoesisSwissTable::from_dataset(&dataset, &kernels)
            .map_err(|e| io::Error::other(format!("SwissTable init failed: {e}")))?;

        let listener = AsyncTcpListener::bind_loopback(0)?;
        let port = listener.port();

        let probe_ring = CompletionRing::new(8)?;
        let io_backend = probe_ring.backend_kind();
        drop(probe_ring);

        let worker_stats = (0..num_workers).map(|_| WorkerStats::new()).collect();

        let shared = Arc::new(ServerShared {
            kernels,
            kv,
            q8_matrix: dataset.q8_matrix.clone(),
            vec_rows: dataset.vec_rows,
            vec_cols: dataset.vec_cols,
            q8_scale: dataset.q8_scale,
            q8_bias: dataset.q8_bias,
            pool: WorkStealingPool::new(num_workers),
            config,
            shutdown: ShutdownSignal {
                flag: AtomicBool::new(false),
            },
            worker_stats,
            connections_accepted: AtomicU64::new(0),
        });

        let mut worker_channels = Vec::with_capacity(num_workers);
        let mut worker_threads = Vec::with_capacity(num_workers);

        for idx in 0..num_workers {
            let (rfd, wfd) = pipe_nonblock()?;
            let chan = Arc::new(WorkerChannel {
                inbox: Mutex::new(VecDeque::new()),
                wake_wfd: Mutex::new(Some(wfd)),
            });
            let chan_clone = Arc::clone(&chan);
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("noesis-showcase-w{idx}"))
                .spawn(move || {
                    worker_reactor_loop(idx, rfd, chan_clone, shared_clone);
                })?;
            worker_channels.push(chan);
            worker_threads.push(handle);
        }

        let (accept_rfd, accept_wfd) = pipe_nonblock()?;
        let channels_for_accept = worker_channels.clone();
        let shared_for_accept = Arc::clone(&shared);

        let accept_thread = thread::Builder::new()
            .name(format!("noesis-showcase-accept-{port}"))
            .spawn(move || {
                let Ok(mut ring) = CompletionRing::new(64) else {
                    return;
                };
                if ring
                    .submit_poll_readable(WAKE_TOKEN, accept_rfd.as_raw_fd())
                    .is_err()
                {
                    return;
                }
                if listener.submit_accept(&mut ring, ACCEPT_TOKEN).is_err() {
                    return;
                }

                let mut next_worker = 0usize;
                let mut cqes = Vec::with_capacity(32);

                while !shared_for_accept.shutdown.flag.load(Ordering::Acquire) {
                    if ring.submit_and_wait(1).is_err() {
                        if shared_for_accept.shutdown.flag.load(Ordering::Acquire) {
                            break;
                        }
                        continue;
                    }
                    cqes.clear();
                    ring.drain_cqes(&mut cqes);

                    for mut cqe in cqes.drain(..) {
                        if cqe.user_data == WAKE_TOKEN {
                            drain_pipe(accept_rfd.as_raw_fd());
                            if shared_for_accept.shutdown.flag.load(Ordering::Acquire) {
                                drop(ring);
                                return;
                            }
                            let _ = ring.submit_poll_readable(WAKE_TOKEN, accept_rfd.as_raw_fd());
                        } else if cqe.user_data == ACCEPT_TOKEN {
                            if shared_for_accept.shutdown.flag.load(Ordering::Acquire) {
                                drop(ring);
                                return;
                            }
                            if let Some(fd) = cqe.take_accepted_fd() {
                                let stream = AsyncTcpStream::from_owned_fd(fd);
                                shared_for_accept
                                    .connections_accepted
                                    .fetch_add(1, Ordering::Relaxed);
                                let target = next_worker % channels_for_accept.len();
                                next_worker = next_worker.wrapping_add(1);
                                channels_for_accept[target].push_and_wake(stream);
                            }
                            if listener.submit_accept(&mut ring, ACCEPT_TOKEN).is_err() {
                                drop(ring);
                                return;
                            }
                        }
                    }
                }
                drop(ring);
            })?;

        Ok(Self {
            port,
            io_backend,
            shared,
            accept_wake_wfd: Mutex::new(Some(accept_wfd)),
            worker_channels,
            accept_thread: Some(accept_thread),
            worker_threads,
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn io_backend(&self) -> BackendKind {
        self.io_backend
    }

    pub fn requests_served(&self) -> u64 {
        self.shared
            .worker_stats
            .iter()
            .map(|s| s.requests_served.load(Ordering::Relaxed))
            .sum()
    }

    pub fn arena_resets(&self) -> u64 {
        self.shared
            .worker_stats
            .iter()
            .map(|s| s.arena_resets.load(Ordering::Relaxed))
            .sum()
    }

    pub fn parallel_reranks_executed(&self) -> u64 {
        self.shared
            .worker_stats
            .iter()
            .map(|s| s.parallel_reranks.load(Ordering::Relaxed))
            .sum()
    }

    pub fn connections_accepted(&self) -> u64 {
        self.shared.connections_accepted.load(Ordering::Relaxed)
    }

    pub fn max_arena_peak_bytes(&self) -> usize {
        self.shared
            .worker_stats
            .iter()
            .map(|s| s.max_arena_peak.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0)
    }

    pub fn arena_capacity_bytes(&self) -> usize {
        self.shared.config.arena_capacity
    }

    /// Gracefully shuts down the accept loop and all worker reactor threads without leaking fds.
    pub fn shutdown(&mut self) {
        if !self.shared.shutdown.flag.swap(true, Ordering::AcqRel) {
            if let Ok(mut guard) = self.accept_wake_wfd.lock() {
                if let Some(wfd) = guard.take() {
                    let _ = write_fd(wfd.as_raw_fd(), b"q");
                    drop(wfd);
                }
            }
            // Self-connect guarantees accept wakes immediately across both io_uring and epoll.
            let _ = AsyncTcpStream::connect_loopback(self.port);
            for chan in &self.worker_channels {
                chan.wake();
                if let Ok(mut guard) = chan.wake_wfd.lock() {
                    let _ = guard.take();
                }
            }
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        for handle in self.worker_threads.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for NoesisShowcaseServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}
