//! Ownership-tracked zero-copy [`OwnedBuf`] and static `!N2` async buffer ownership verifier.
//!
//! [`OwnedBuf`] models Noesis's linear move-only `own<u8>` buffer capability:
//! - Allocated with cacheline (64-byte) or page alignment and a monotonic token ID.
//! - Intentionally neither `Clone` nor `Copy`: submitting an `OwnedBuf` to a
//!   [`CompletionRing`](crate::io_pal::ring::CompletionRing) **moves** ownership
//!   into the kernel ring so user code cannot alias or mutate the memory while
//!   kernel I/O / DMA is in flight.
//! - Upon completion, the exact same underlying allocation (identical `raw_addr()`
//!   and `token_id()`) is returned inside [`Cqe::buf`](crate::io_pal::ring::Cqe::buf)
//!   with zero copies.
//!
//! [`verify_async_io_ownership`] enforces the exact same linear discipline statically
//! on `!N2` async I/O programs: any access to an `own<u8>` (or a slice borrow derived
//! from it) between `io_submit_read` / `io_submit_write` and `io_await` is rejected
//! at compile time.

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::io_pal::os;

/// Default cacheline alignment (64 bytes) for zero-copy I/O buffers.
pub const CACHELINE_ALIGN: usize = 64;

static NEXT_BUF_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Linear move-only aligned byte buffer (`own<u8>`) for zero-copy completion-ring I/O.
///
/// Intentionally does not implement `Clone` or `Copy`.
pub struct OwnedBuf {
    ptr: NonNull<u8>,
    cap: usize,
    len: usize,
    align: usize,
    token_id: u64,
}

// SAFETY: `OwnedBuf` uniquely owns its heap allocation and is never aliased.
unsafe impl Send for OwnedBuf {}
unsafe impl Sync for OwnedBuf {}

impl OwnedBuf {
    /// Allocates a zero-initialized cacheline-aligned (`64`-byte) buffer of `capacity` bytes.
    pub fn new(capacity: usize) -> Self {
        Self::with_alignment(capacity, CACHELINE_ALIGN)
            .expect("valid cacheline-aligned OwnedBuf layout")
    }

    /// Allocates a zero-initialized OS page-aligned buffer of `capacity` bytes.
    pub fn page_aligned(capacity: usize) -> Self {
        let align = os::page_size();
        Self::with_alignment(capacity, align).expect("valid page-aligned OwnedBuf layout")
    }

    /// Allocates a zero-initialized buffer with explicit power-of-two `align`.
    pub fn with_alignment(capacity: usize, align: usize) -> io::Result<Self> {
        if !align.is_power_of_two() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("OwnedBuf alignment must be a power of two, got {align}"),
            ));
        }
        let token_id = NEXT_BUF_TOKEN.fetch_add(1, Ordering::Relaxed);
        if capacity == 0 {
            let ptr = NonNull::new(align as *mut u8).expect("non-zero alignment");
            return Ok(Self {
                ptr,
                cap: 0,
                len: 0,
                align,
                token_id,
            });
        }
        let layout = Layout::from_size_align(capacity, align)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Ok(Self {
            ptr,
            cap: capacity,
            len: 0,
            align,
            token_id,
        })
    }

    /// Allocates a cacheline-aligned buffer initialized with `data`.
    pub fn from_bytes(data: &[u8]) -> Self {
        Self::from_bytes_with_capacity(data, data.len())
    }

    /// Allocates a cacheline-aligned buffer of `capacity.max(data.len())` initialized with `data`.
    pub fn from_bytes_with_capacity(data: &[u8], capacity: usize) -> Self {
        let cap = capacity.max(data.len());
        let mut buf = Self::new(cap);
        if !data.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr.as_ptr(), data.len());
            }
            buf.len = data.len();
        }
        buf
    }

    /// Monotonic unique ownership token ID assigned at allocation time.
    pub fn token_id(&self) -> u64 {
        self.token_id
    }

    /// Total byte capacity of the buffer allocation.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Number of valid initialized payload bytes (`<= capacity()`).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Guaranteed alignment in bytes (e.g., 64 or host page size).
    pub fn alignment(&self) -> usize {
        self.align
    }

    /// Stable raw address of the underlying allocation (used to verify zero-copy roundtrips).
    pub fn raw_addr(&self) -> usize {
        self.ptr.as_ptr() as usize
    }

    /// Immutable pointer to the start of the buffer.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr() as *const u8
    }

    /// Mutable pointer to the start of the buffer.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Immutable slice of the valid payload bytes `[0..len()]`.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Mutable slice of the valid payload bytes `[0..len()]`.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Immutable slice spanning the entire initialized allocation `[0..capacity()]`.
    pub fn as_full_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.cap) }
    }

    /// Mutable slice spanning the entire initialized allocation `[0..capacity()]`.
    pub fn as_full_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.cap) }
    }

    /// Sets the logical payload length (`new_len <= capacity()`).
    pub fn set_len(&mut self, new_len: usize) {
        assert!(
            new_len <= self.cap,
            "OwnedBuf::set_len({new_len}) exceeds capacity ({})",
            self.cap
        );
        self.len = new_len;
    }

    /// Resets the logical payload length to `0` without reallocating.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Replaces the buffer payload with `src`, preserving the exact allocation pointer.
    pub fn write_bytes(&mut self, src: &[u8]) -> io::Result<usize> {
        if src.len() > self.cap {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "write_bytes length {} exceeds OwnedBuf capacity {}",
                    src.len(),
                    self.cap
                ),
            ));
        }
        if !src.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr(), src.len());
            }
        }
        self.len = src.len();
        Ok(src.len())
    }

    /// Appends `src` after `len()`, preserving the exact allocation pointer.
    pub fn append_bytes(&mut self, src: &[u8]) -> io::Result<usize> {
        let new_len = self.len.checked_add(src.len()).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "OwnedBuf length overflow")
        })?;
        if new_len > self.cap {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "append_bytes total {new_len} exceeds OwnedBuf capacity {}",
                    self.cap
                ),
            ));
        }
        if !src.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(self.len), src.len());
            }
        }
        self.len = new_len;
        Ok(src.len())
    }
}

impl Drop for OwnedBuf {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Layout::from_size_align(self.cap, self.align)
                .expect("OwnedBuf drop layout matches allocation");
            unsafe {
                dealloc(self.ptr.as_ptr(), layout);
            }
            self.cap = 0;
            self.len = 0;
        }
    }
}

impl fmt::Debug for OwnedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedBuf")
            .field("token_id", &self.token_id)
            .field("raw_addr", &format_args!("{:#x}", self.raw_addr()))
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("align", &self.align)
            .finish()
    }
}

// =============================================================================
// Static `!N2` Async Buffer Ownership Verifier (`verify_async_io_ownership`)
// =============================================================================

/// Category of static `!N2` async linear buffer ownership violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncOwnershipViolation {
    /// Attempted to load, store, borrow, free, move, or return an `own<T>` (or a
    /// derived slice borrow) while the buffer is in-flight inside a kernel ring.
    UseAfterSubmit,
    /// Attempted to submit an `own<T>` that is already in-flight in a kernel ring.
    DoubleSubmit,
    /// Attempted to await a completion token that was already awaited or never submitted.
    DoubleAwait,
    /// Function returned while one or more kernel I/O operations were still in-flight.
    UnawaitedInFlight,
    /// Function exited with a live `own<T>` buffer neither freed (`own_free`) nor returned.
    LeakedBuffer,
    /// Attempted to use an `own<T>` after it was moved or freed.
    UseAfterMoveOrFree,
    /// Linear buffer ownership states diverged across `if_cond` / `else_br` branches.
    BranchDivergence,
    /// Malformed `!N2` async statement syntax.
    SyntaxError,
}

/// Static verification error emitted by [`verify_async_io_ownership`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncOwnershipError {
    pub kind: AsyncOwnershipViolation,
    pub function: String,
    pub line: usize,
    pub message: String,
}

impl fmt::Display for AsyncOwnershipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{:?}] in `{}` line {}: {}",
            self.kind, self.function, self.line, self.message
        )
    }
}

impl std::error::Error for AsyncOwnershipError {}

/// Proof certificate produced when a `!N2` async I/O module passes ownership verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncOwnershipCert {
    pub functions_verified: usize,
    pub buffers_tracked: usize,
    pub submissions_verified: usize,
    pub awaits_verified: usize,
    pub frees_verified: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OwnState {
    Live,
    InFlight {
        token: String,
        submitted_line: usize,
    },
    Moved,
    Freed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BorrowInfo {
    owner: String,
    /// Incremented whenever `owner` is submitted or moved; if `epoch` no longer
    /// matches `owner`'s live epoch, the borrow is invalidated.
    epoch: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenState {
    Pending {
        owner: String,
        submitted_line: usize,
    },
    Completed,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct FnOwnershipEnv {
    owners: HashMap<String, OwnState>,
    owner_epochs: HashMap<String, u64>,
    borrows: HashMap<String, BorrowInfo>,
    tokens: HashMap<String, TokenState>,
}

#[derive(Debug, Clone)]
enum BlockFrame {
    IfThen { entry_env: FnOwnershipEnv },
    IfElse { then_env: FnOwnershipEnv },
    Loop { entry_env: FnOwnershipEnv },
}

fn split_reg_and_type(tok: &str) -> (&str, Option<&str>) {
    match tok.split_once(':') {
        Some((r, t)) => (r, Some(t)),
        None => (tok, None),
    }
}

fn is_own_type(ty: &str) -> bool {
    ty.starts_with("own<") && ty.ends_with('>')
}

fn is_reg(tok: &str) -> bool {
    tok.starts_with('%')
}

impl FnOwnershipEnv {
    fn define_live(&mut self, reg: &str) {
        let epoch = self.owner_epochs.entry(reg.to_string()).or_insert(0);
        *epoch += 1;
        self.owners.insert(reg.to_string(), OwnState::Live);
    }

    fn bump_epoch(&mut self, reg: &str) {
        let epoch = self.owner_epochs.entry(reg.to_string()).or_insert(0);
        *epoch += 1;
    }

    fn check_readable_or_writable(
        &self,
        reg: &str,
        action: &str,
        fn_name: &str,
        line: usize,
    ) -> Result<(), AsyncOwnershipError> {
        if let Some(state) = self.owners.get(reg) {
            return match state {
                OwnState::Live => Ok(()),
                OwnState::InFlight {
                    token,
                    submitted_line,
                } => Err(AsyncOwnershipError {
                    kind: AsyncOwnershipViolation::UseAfterSubmit,
                    function: fn_name.to_string(),
                    line,
                    message: format!(
                        "ASYNC OWNERSHIP VIOLATION: cannot {action} buffer `{reg}` while in-flight \
                         in kernel ring (submitted at line {submitted_line} as token `{token}`); \
                         must `io_await {token}` first"
                    ),
                }),
                OwnState::Moved => Err(AsyncOwnershipError {
                    kind: AsyncOwnershipViolation::UseAfterMoveOrFree,
                    function: fn_name.to_string(),
                    line,
                    message: format!("cannot {action} buffer `{reg}` after move"),
                }),
                OwnState::Freed => Err(AsyncOwnershipError {
                    kind: AsyncOwnershipViolation::UseAfterMoveOrFree,
                    function: fn_name.to_string(),
                    line,
                    message: format!("cannot {action} buffer `{reg}` after `own_free`"),
                }),
            };
        }
        if let Some(b) = self.borrows.get(reg) {
            let cur_epoch = self.owner_epochs.get(&b.owner).copied().unwrap_or(0);
            if let Some(OwnState::InFlight {
                token,
                submitted_line,
            }) = self.owners.get(&b.owner)
            {
                return Err(AsyncOwnershipError {
                    kind: AsyncOwnershipViolation::UseAfterSubmit,
                    function: fn_name.to_string(),
                    line,
                    message: format!(
                        "ASYNC OWNERSHIP VIOLATION: cannot {action} borrow `{reg}` of `{}` while \
                         it is in-flight in kernel ring (submitted at line {submitted_line} as `{token}`)",
                        b.owner
                    ),
                });
            }
            if b.epoch != cur_epoch {
                return Err(AsyncOwnershipError {
                    kind: AsyncOwnershipViolation::UseAfterSubmit,
                    function: fn_name.to_string(),
                    line,
                    message: format!(
                        "ASYNC OWNERSHIP VIOLATION: stale borrow `{reg}` of `{}` was invalidated \
                         when ownership transferred",
                        b.owner
                    ),
                });
            }
            return self.check_readable_or_writable(&b.owner, action, fn_name, line);
        }
        Ok(())
    }

    fn submit_buffer(
        &mut self,
        buf_reg: &str,
        tok_reg: &str,
        fn_name: &str,
        line: usize,
    ) -> Result<(), AsyncOwnershipError> {
        match self.owners.get(buf_reg) {
            Some(OwnState::Live) => {
                self.bump_epoch(buf_reg);
                self.owners.insert(
                    buf_reg.to_string(),
                    OwnState::InFlight {
                        token: tok_reg.to_string(),
                        submitted_line: line,
                    },
                );
                self.tokens.insert(
                    tok_reg.to_string(),
                    TokenState::Pending {
                        owner: buf_reg.to_string(),
                        submitted_line: line,
                    },
                );
                Ok(())
            }
            Some(OwnState::InFlight {
                token,
                submitted_line,
            }) => Err(AsyncOwnershipError {
                kind: AsyncOwnershipViolation::DoubleSubmit,
                function: fn_name.to_string(),
                line,
                message: format!(
                    "DOUBLE SUBMIT VIOLATION: buffer `{buf_reg}` is already in-flight \
                     (submitted at line {submitted_line} as `{token}`)"
                ),
            }),
            Some(OwnState::Moved) => Err(AsyncOwnershipError {
                kind: AsyncOwnershipViolation::UseAfterMoveOrFree,
                function: fn_name.to_string(),
                line,
                message: format!("cannot submit moved buffer `{buf_reg}`"),
            }),
            Some(OwnState::Freed) => Err(AsyncOwnershipError {
                kind: AsyncOwnershipViolation::UseAfterMoveOrFree,
                function: fn_name.to_string(),
                line,
                message: format!("cannot submit freed buffer `{buf_reg}`"),
            }),
            None => Err(AsyncOwnershipError {
                kind: AsyncOwnershipViolation::SyntaxError,
                function: fn_name.to_string(),
                line,
                message: format!("io_submit requires a live `own<T>` buffer, got `{buf_reg}`"),
            }),
        }
    }

    fn await_token(
        &mut self,
        tok_reg: &str,
        dst_reg: Option<&str>,
        fn_name: &str,
        line: usize,
    ) -> Result<(), AsyncOwnershipError> {
        let prev = self.tokens.get(tok_reg).cloned();
        let owner = match prev {
            Some(TokenState::Pending { owner, .. }) => owner,
            Some(TokenState::Completed) => {
                return Err(AsyncOwnershipError {
                    kind: AsyncOwnershipViolation::DoubleAwait,
                    function: fn_name.to_string(),
                    line,
                    message: format!("token `{tok_reg}` was already awaited"),
                });
            }
            None => {
                return Err(AsyncOwnershipError {
                    kind: AsyncOwnershipViolation::DoubleAwait,
                    function: fn_name.to_string(),
                    line,
                    message: format!("unknown completion token `{tok_reg}` in `io_await`"),
                });
            }
        };

        self.tokens
            .insert(tok_reg.to_string(), TokenState::Completed);

        match dst_reg {
            Some(dst) if dst != owner => {
                self.owners.insert(owner, OwnState::Moved);
                self.define_live(dst);
            }
            _ => {
                self.define_live(&owner);
            }
        }
        Ok(())
    }

    fn check_exit(
        &self,
        returned_reg: Option<&str>,
        fn_name: &str,
        line: usize,
    ) -> Result<(), AsyncOwnershipError> {
        if let Some(ret_r) = returned_reg {
            self.check_readable_or_writable(ret_r, "return", fn_name, line)?;
        }

        let mut in_flight: Vec<(&String, &String, usize)> = Vec::new();
        let mut leaked: Vec<&String> = Vec::new();

        for (reg, state) in &self.owners {
            match state {
                OwnState::InFlight {
                    token,
                    submitted_line,
                } => in_flight.push((reg, token, *submitted_line)),
                OwnState::Live => {
                    if returned_reg != Some(reg.as_str()) {
                        leaked.push(reg);
                    }
                }
                OwnState::Moved | OwnState::Freed => {}
            }
        }
        in_flight.sort_by(|a, b| a.0.cmp(b.0));
        leaked.sort();

        if let Some((reg, token, sub_line)) = in_flight.first() {
            return Err(AsyncOwnershipError {
                kind: AsyncOwnershipViolation::UnawaitedInFlight,
                function: fn_name.to_string(),
                line,
                message: format!(
                    "function `{fn_name}` returns while buffer `{reg}` is still in-flight \
                     (submitted at line {sub_line} as `{token}`); must `io_await` before returning"
                ),
            });
        }
        if let Some(reg) = leaked.first() {
            return Err(AsyncOwnershipError {
                kind: AsyncOwnershipViolation::LeakedBuffer,
                function: fn_name.to_string(),
                line,
                message: format!(
                    "function `{fn_name}` leaks live `own<T>` buffer `{reg}` without `own_free` or `ret`"
                ),
            });
        }
        Ok(())
    }
}

/// Statically verifies linear `own<u8>` buffer ownership across asynchronous completion-ring
/// `io_submit_read` / `io_submit_write` / `io_await` boundaries in a `!N2` source module.
///
/// Supported `!N2` async statements:
/// - `own_alloc [align(N)] %dst:own<T> <len>`
/// - `own_move %dst:own<T> %src`
/// - `own_ro %dst:ro<T> %src` / `own_mut %dst:mut<T> %src`
/// - `own_free %src`
/// - `%tok[:io_tok] = io_submit_read <fd> <buf> [offset]`
/// - `%tok[:io_tok] = io_submit_write <fd> <buf> [offset]`
/// - `%dst[:own<T>] = io_await %tok` (or `io_await %tok -> %dst[:own<T>]` or in-place `io_await %tok`)
/// - `ld`, `st`, `len`, `call`, `if_cond` / `else_br` / `end`, `for_range` / `while_lt` / `end`, `ret`
pub fn verify_async_io_ownership(src: &str) -> Result<AsyncOwnershipCert, AsyncOwnershipError> {
    let mut cert = AsyncOwnershipCert {
        functions_verified: 0,
        buffers_tracked: 0,
        submissions_verified: 0,
        awaits_verified: 0,
        frees_verified: 0,
    };

    let mut cur_fn: Option<String> = None;
    let mut env = FnOwnershipEnv::default();
    let mut blocks: Vec<BlockFrame> = Vec::new();
    let mut fn_returned = false;

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.split("//").next().unwrap_or("").trim();
        if line.is_empty() || line == "!N2" || line.starts_with("!N2 ") {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }

        if cur_fn.is_none() {
            if toks[0] == "fn" {
                if toks.len() < 2 {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: "<module>".to_string(),
                        line: line_no,
                        message: "missing function name after `fn`".to_string(),
                    });
                }
                let name = toks[1].to_string();
                env = FnOwnershipEnv::default();
                blocks.clear();
                fn_returned = false;
                for &t in &toks[2..] {
                    if t == "->" {
                        break;
                    }
                    let (r, ty_opt) = split_reg_and_type(t);
                    if is_reg(r) {
                        if let Some(ty) = ty_opt {
                            if is_own_type(ty) {
                                env.define_live(r);
                                cert.buffers_tracked += 1;
                            }
                        }
                    }
                }
                cur_fn = Some(name);
                continue;
            }
            return Err(AsyncOwnershipError {
                kind: AsyncOwnershipViolation::SyntaxError,
                function: "<module>".to_string(),
                line: line_no,
                message: format!("unexpected top-level token `{}`", toks[0]),
            });
        }

        let fn_name = cur_fn.as_deref().unwrap_or("<anon>");

        // Control-flow boundaries
        match toks[0] {
            "if_cond" => {
                for &arg in &toks[1..] {
                    let (r, _) = split_reg_and_type(arg);
                    if is_reg(r) {
                        env.check_readable_or_writable(r, "inspect", fn_name, line_no)?;
                    }
                }
                blocks.push(BlockFrame::IfThen {
                    entry_env: env.clone(),
                });
                continue;
            }
            "else_br" => match blocks.pop() {
                Some(BlockFrame::IfThen { entry_env }) => {
                    let then_env = env;
                    env = entry_env;
                    blocks.push(BlockFrame::IfElse { then_env });
                    continue;
                }
                _ => {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: "`else_br` without matching `if_cond`".to_string(),
                    });
                }
            },
            "for_range" | "while_lt" => {
                blocks.push(BlockFrame::Loop {
                    entry_env: env.clone(),
                });
                continue;
            }
            "end" => {
                if let Some(frame) = blocks.pop() {
                    match frame {
                        BlockFrame::IfThen { entry_env } => {
                            if env.owners != entry_env.owners {
                                return Err(AsyncOwnershipError {
                                    kind: AsyncOwnershipViolation::BranchDivergence,
                                    function: fn_name.to_string(),
                                    line: line_no,
                                    message: "linear `own<T>` state changed inside single-armed `if_cond`"
                                        .to_string(),
                                });
                            }
                        }
                        BlockFrame::IfElse { then_env } => {
                            // Verify every pre-existing owner has the same final state in both arms.
                            let all_keys: HashSet<&String> =
                                then_env.owners.keys().chain(env.owners.keys()).collect();
                            for k in all_keys {
                                if then_env.owners.get(k) != env.owners.get(k) {
                                    return Err(AsyncOwnershipError {
                                        kind: AsyncOwnershipViolation::BranchDivergence,
                                        function: fn_name.to_string(),
                                        line: line_no,
                                        message: format!(
                                            "branch-divergent `own<T>` ownership state for `{k}` across `if_cond`/`else_br`"
                                        ),
                                    });
                                }
                            }
                        }
                        BlockFrame::Loop { entry_env } => {
                            for (k, before) in &entry_env.owners {
                                if env.owners.get(k) != Some(before) {
                                    return Err(AsyncOwnershipError {
                                        kind: AsyncOwnershipViolation::BranchDivergence,
                                        function: fn_name.to_string(),
                                        line: line_no,
                                        message: format!(
                                            "loop body must preserve linear ownership state of outer `{k}`"
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    continue;
                }
                // Closing `end` of the function
                if !fn_returned {
                    env.check_exit(None, fn_name, line_no)?;
                }
                cert.functions_verified += 1;
                cur_fn = None;
                continue;
            }
            _ => {}
        }

        // Assignment form: `%dst[:ty] = <op> <args...>`
        if toks.len() >= 3 && toks[1] == "=" {
            let (dst_reg, _dst_ty) = split_reg_and_type(toks[0]);
            let op = toks[2];
            let args = &toks[3..];
            match op {
                "io_submit_read" | "io_submit_write" => {
                    if args.len() < 2 {
                        return Err(AsyncOwnershipError {
                            kind: AsyncOwnershipViolation::SyntaxError,
                            function: fn_name.to_string(),
                            line: line_no,
                            message: format!("`{op}` requires `<fd> <buf>` operands"),
                        });
                    }
                    let (buf_reg, _) = split_reg_and_type(args[1]);
                    env.submit_buffer(buf_reg, dst_reg, fn_name, line_no)?;
                    cert.submissions_verified += 1;
                }
                "io_await" => {
                    if args.is_empty() {
                        return Err(AsyncOwnershipError {
                            kind: AsyncOwnershipViolation::SyntaxError,
                            function: fn_name.to_string(),
                            line: line_no,
                            message: "`io_await` requires a completion token operand".to_string(),
                        });
                    }
                    let (tok_reg, _) = split_reg_and_type(args[0]);
                    env.await_token(tok_reg, Some(dst_reg), fn_name, line_no)?;
                    cert.awaits_verified += 1;
                }
                "ld" => {
                    if args.is_empty() {
                        return Err(AsyncOwnershipError {
                            kind: AsyncOwnershipViolation::SyntaxError,
                            function: fn_name.to_string(),
                            line: line_no,
                            message: "`ld` requires buffer operand".to_string(),
                        });
                    }
                    let (buf_reg, _) = split_reg_and_type(args[0]);
                    env.check_readable_or_writable(buf_reg, "load from", fn_name, line_no)?;
                }
                "len" => {
                    if let Some(&arg0) = args.first() {
                        let (buf_reg, _) = split_reg_and_type(arg0);
                        env.check_readable_or_writable(
                            buf_reg,
                            "read length of",
                            fn_name,
                            line_no,
                        )?;
                    }
                }
                "call" => {
                    for &arg in args.iter().skip(1) {
                        let (r, _) = split_reg_and_type(arg);
                        if is_reg(r) {
                            env.check_readable_or_writable(r, "pass to call", fn_name, line_no)?;
                        }
                    }
                }
                _ => {
                    for &arg in args {
                        let (r, _) = split_reg_and_type(arg);
                        if is_reg(r) {
                            env.check_readable_or_writable(r, "read", fn_name, line_no)?;
                        }
                    }
                }
            }
            continue;
        }

        // Statement forms
        match toks[0] {
            "own_alloc" => {
                // `own_alloc [align(N)] %dst:own<T> <len>`
                let dst_idx = if toks.get(1).is_some_and(|t| t.starts_with("align(")) {
                    2
                } else {
                    1
                };
                let Some(&dst_tok) = toks.get(dst_idx) else {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: "missing destination register in `own_alloc`".to_string(),
                    });
                };
                let (dst_reg, _) = split_reg_and_type(dst_tok);
                env.define_live(dst_reg);
                cert.buffers_tracked += 1;
            }
            "own_move" => {
                if toks.len() < 3 {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: "`own_move` requires `%dst %src`".to_string(),
                    });
                }
                let (dst_reg, _) = split_reg_and_type(toks[1]);
                let (src_reg, _) = split_reg_and_type(toks[2]);
                env.check_readable_or_writable(src_reg, "move", fn_name, line_no)?;
                env.bump_epoch(src_reg);
                env.owners.insert(src_reg.to_string(), OwnState::Moved);
                env.define_live(dst_reg);
            }
            "own_ro" | "own_mut" => {
                if toks.len() < 3 {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: format!("`{}` requires `%dst %src`", toks[0]),
                    });
                }
                let (dst_reg, _) = split_reg_and_type(toks[1]);
                let (src_reg, _) = split_reg_and_type(toks[2]);
                env.check_readable_or_writable(src_reg, "borrow", fn_name, line_no)?;
                let epoch = env.owner_epochs.get(src_reg).copied().unwrap_or(0);
                env.borrows.insert(
                    dst_reg.to_string(),
                    BorrowInfo {
                        owner: src_reg.to_string(),
                        epoch,
                    },
                );
            }
            "own_free" => {
                if toks.len() < 2 {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: "`own_free` requires a buffer register".to_string(),
                    });
                }
                let (src_reg, _) = split_reg_and_type(toks[1]);
                env.check_readable_or_writable(src_reg, "free", fn_name, line_no)?;
                if !env.owners.contains_key(src_reg) {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: format!("`own_free` target `{src_reg}` is not an `own<T>`"),
                    });
                }
                env.bump_epoch(src_reg);
                env.owners.insert(src_reg.to_string(), OwnState::Freed);
                cert.frees_verified += 1;
            }
            "io_submit_read" | "io_submit_write" => {
                // Statement form: `io_submit_read %tok <fd> <buf> [offset]`
                if toks.len() < 4 {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: format!("`{}` requires `%tok <fd> <buf>`", toks[0]),
                    });
                }
                let (tok_reg, _) = split_reg_and_type(toks[1]);
                let (buf_reg, _) = split_reg_and_type(toks[3]);
                env.submit_buffer(buf_reg, tok_reg, fn_name, line_no)?;
                cert.submissions_verified += 1;
            }
            "io_await" => {
                // Forms: `io_await %tok` or `io_await %tok -> %dst[:own<T>]`
                if toks.len() < 2 {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: "`io_await` requires a completion token".to_string(),
                    });
                }
                let (tok_reg, _) = split_reg_and_type(toks[1]);
                let dst = if toks.len() >= 4 && toks[2] == "->" {
                    Some(split_reg_and_type(toks[3]).0)
                } else {
                    None
                };
                env.await_token(tok_reg, dst, fn_name, line_no)?;
                cert.awaits_verified += 1;
            }
            "st" => {
                if toks.len() < 2 {
                    return Err(AsyncOwnershipError {
                        kind: AsyncOwnershipViolation::SyntaxError,
                        function: fn_name.to_string(),
                        line: line_no,
                        message: "`st` requires target buffer register".to_string(),
                    });
                }
                let (buf_reg, _) = split_reg_and_type(toks[1]);
                env.check_readable_or_writable(buf_reg, "store into", fn_name, line_no)?;
            }
            "ret" => {
                let ret_reg = toks.get(1).map(|t| split_reg_and_type(t).0);
                env.check_exit(ret_reg, fn_name, line_no)?;
                if blocks.is_empty() {
                    fn_returned = true;
                }
            }
            _ => {
                for &arg in &toks[1..] {
                    let (r, _) = split_reg_and_type(arg);
                    if is_reg(r) {
                        env.check_readable_or_writable(r, "use", fn_name, line_no)?;
                    }
                }
            }
        }
    }

    if let Some(unclosed) = cur_fn {
        return Err(AsyncOwnershipError {
            kind: AsyncOwnershipViolation::SyntaxError,
            function: unclosed,
            line: src.lines().count(),
            message: "unclosed function missing `end`".to_string(),
        });
    }

    Ok(cert)
}
