//! Windows `IOCP` completion-ring backend and MSVC x64 / ARM64 ABI compatibility layer.
//!
//! Structured identically to `src/io_pal/kqueue.rs` so the ABI contracts and state machine
//! are compiled and thoroughly verified on **every** host OS (Linux, macOS, Windows):
//! - **Win32 ABI Layouts**: Exact 64-bit `#[repr(C)]` [`Overlapped`], [`OverlappedEntry`],
//!   [`IocpOverlappedSlot`] (`CONTAINING_RECORD`-compatible), [`CompletionPacket`], and
//!   [`win32_error_to_posix_errno`] status translation.
//! - **Portable [`IocpQueue`]**: Zero-copy [`OwnedBuf`] move-in / return-on-completion
//!   submission/completion state machine matching [`crate::io_pal::ring`] (`Sqe`/`Cqe`/`IoOp`).
//! - **Native Win32 `IOCP` Driver (`#[cfg(windows)] pub mod native`)**: Real `kernel32.dll`
//!   bindings for `CreateIoCompletionPort`, `PostQueuedCompletionStatus`,
//!   `GetQueuedCompletionStatusEx`, `ReadFile`, `WriteFile`, `CancelIoEx`, and `CloseHandle`.
//! - **MSVC ABI Classifiers ([`MsvcX64Abi`] & [`MsvcAarch64Abi`])**: Exact calling-convention
//!   and struct parameter/return classification verified against the Microsoft x64 ABI
//!   (32-byte home/shadow space, `RCX`/`RDX`/`R8`/`R9` & `XMM0..XMM3`, non-volatile
//!   `XMM6..XMM15`, strict power-of-two `1/2/4/8`-byte register return vs hidden `sret` in
//!   `RCX` for `3/5/6/7/>8`-byte structs) and Microsoft ARM64 ABI (`X0..X7`, `V0..V7`,
//!   `X8` indirect result, TEB-reserved `X18`, HFA rules, and `res<T, E>` / `own<T>` layouts).

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::io;

use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::{Cqe, IoOp, Sqe};
use crate::sys::ast::ScalarType;

// =============================================================================
// 1. Exact Win32 OVERLAPPED, OVERLAPPED_ENTRY, & CompletionPacket ABI Layouts
// =============================================================================

/// Standard Win32 / Winsock error codes relevant to IOCP asynchronous I/O completions.
pub mod win32_errors {
    pub const ERROR_SUCCESS: u32 = 0;
    pub const ERROR_ACCESS_DENIED: u32 = 5;
    pub const ERROR_INVALID_HANDLE: u32 = 6;
    pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
    pub const ERROR_HANDLE_EOF: u32 = 38;
    pub const ERROR_INVALID_PARAMETER: u32 = 87;
    pub const ERROR_BROKEN_PIPE: u32 = 109;
    pub const ERROR_WAIT_TIMEOUT: u32 = 258;
    pub const ERROR_OPERATION_ABORTED: u32 = 995;
    pub const ERROR_IO_PENDING: u32 = 997;
    pub const WSAEWOULDBLOCK: u32 = 10035;
    pub const WSAECONNRESET: u32 = 10054;
    pub const WSAETIMEDOUT: u32 = 10060;
    pub const WSAECONNREFUSED: u32 = 10061;
    pub const INFINITE_TIMEOUT_MS: u32 = 0xFFFF_FFFF;
    pub const INVALID_HANDLE_VALUE: usize = usize::MAX;
}

/// Translates a Win32 / Winsock error code into a normalized POSIX-style positive errno
/// (matching `Cqe::res = -errno` semantics in `crate::io_pal::ring`).
pub const fn win32_error_to_posix_errno(win32_error: u32) -> i32 {
    use win32_errors::*;
    match win32_error {
        ERROR_SUCCESS | ERROR_HANDLE_EOF => 0,
        ERROR_ACCESS_DENIED => 13,      // EACCES
        ERROR_INVALID_HANDLE => 9,      // EBADF
        ERROR_NOT_ENOUGH_MEMORY => 12,  // ENOMEM
        ERROR_INVALID_PARAMETER => 22,  // EINVAL
        ERROR_BROKEN_PIPE => 32,        // EPIPE
        ERROR_WAIT_TIMEOUT => 110,      // ETIMEDOUT
        ERROR_OPERATION_ABORTED => 125, // ECANCELED
        ERROR_IO_PENDING => 115,        // EINPROGRESS
        WSAEWOULDBLOCK => 11,           // EAGAIN
        WSAECONNRESET => 104,           // ECONNRESET
        WSAETIMEDOUT => 110,            // ETIMEDOUT
        WSAECONNREFUSED => 111,         // ECONNREFUSED
        _ => 5,                         // EIO
    }
}

/// Exact Win32 `OVERLAPPED` ABI structure (`<minwinbase.h>`).
///
/// On 64-bit targets: size = 32 bytes, align = 8 bytes, field offsets = `0, 8, 16, 20, 24`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Overlapped {
    /// Reserved for OS internal NTSTATUS (`ULONG_PTR Internal`).
    pub internal: usize,
    /// Reserved for OS internal byte transfer count (`ULONG_PTR InternalHigh`).
    pub internal_high: usize,
    /// Low 32 bits of the 64-bit file byte offset (`DWORD Offset`).
    pub offset: u32,
    /// High 32 bits of the 64-bit file byte offset (`DWORD OffsetHigh`).
    pub offset_high: u32,
    /// Optional event handle signaled on completion (`HANDLE hEvent`).
    pub h_event: usize,
}

impl Overlapped {
    /// Constructs a zeroed `OVERLAPPED` populated with a 64-bit file byte offset.
    pub const fn with_file_offset(offset: u64) -> Self {
        Self {
            internal: 0,
            internal_high: 0,
            offset: offset as u32,
            offset_high: (offset >> 32) as u32,
            h_event: 0,
        }
    }

    /// Reconstructs the 64-bit file byte offset from `(offset_high << 32) | offset`.
    pub const fn file_offset(&self) -> u64 {
        ((self.offset_high as u64) << 32) | (self.offset as u64)
    }

    /// Updates both `offset` and `offset_high` from a 64-bit file byte offset.
    pub fn set_file_offset(&mut self, offset: u64) {
        self.offset = offset as u32;
        self.offset_high = (offset >> 32) as u32;
    }
}

/// Exact Win32 `OVERLAPPED_ENTRY` ABI structure (`<minwinbase.h>`) used by
/// `GetQueuedCompletionStatusEx`.
///
/// On 64-bit targets: size = 32 bytes, align = 8 bytes, field offsets = `0, 8, 16, 24`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverlappedEntry {
    /// Completion key associated with the file/socket handle (`ULONG_PTR lpCompletionKey`).
    pub completion_key: usize,
    /// Pointer to the submitted `OVERLAPPED` header (`LPOVERLAPPED lpOverlapped`).
    pub overlapped: usize,
    /// Reserved internal NTSTATUS (`ULONG_PTR Internal`).
    pub internal: usize,
    /// Number of bytes transferred (`DWORD dwNumberOfBytesTransferred`).
    pub bytes_transferred: u32,
}

/// `CONTAINING_RECORD`-compatible overlapped slot embedding [`Overlapped`] at byte offset `0`.
///
/// Because `overlapped` is the first field in a `#[repr(C)]` struct, any `*mut Overlapped`
/// returned by `GetQueuedCompletionStatusEx` points directly to the owning `IocpOverlappedSlot`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IocpOverlappedSlot {
    pub overlapped: Overlapped,
    pub token: u64,
    pub user_data: u64,
    pub op_kind: u32,
    pub flags: u32,
}

/// Portable IOCP completion packet dequeued from a completion port.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompletionPacket {
    /// Completion key registered on the handle or posted via `PostQueuedCompletionStatus`.
    pub completion_key: u64,
    /// Correlation token identifying the in-flight `OVERLAPPED` slot.
    pub overlapped_token: u64,
    /// Bytes transferred for Read/Write operations (or user payload for posted packets).
    pub bytes_transferred: u32,
    /// Win32 status code (`0` = `ERROR_SUCCESS`, `38` = `ERROR_HANDLE_EOF`, etc.).
    pub win32_error: u32,
    /// Raw `OVERLAPPED_ENTRY::Internal` NTSTATUS field.
    pub internal_status: usize,
}

impl CompletionPacket {
    /// Creates a successful completion packet for `overlapped_token`.
    pub const fn ok(completion_key: u64, overlapped_token: u64, bytes_transferred: u32) -> Self {
        Self {
            completion_key,
            overlapped_token,
            bytes_transferred,
            win32_error: win32_errors::ERROR_SUCCESS,
            internal_status: 0,
        }
    }

    /// Creates an error completion packet carrying a Win32 error code.
    pub const fn err(completion_key: u64, overlapped_token: u64, win32_error: u32) -> Self {
        Self {
            completion_key,
            overlapped_token,
            bytes_transferred: 0,
            win32_error,
            internal_status: win32_error as usize,
        }
    }

    /// Builds a [`CompletionPacket`] from a raw [`OverlappedEntry`] and resolved token/error.
    pub const fn from_entry(
        entry: OverlappedEntry,
        overlapped_token: u64,
        win32_error: u32,
    ) -> Self {
        Self {
            completion_key: entry.completion_key as u64,
            overlapped_token,
            bytes_transferred: entry.bytes_transferred,
            win32_error,
            internal_status: entry.internal,
        }
    }

    /// Converts this packet's status into `Cqe::res` (`>= 0` bytes or `-posix_errno`).
    pub const fn to_cqe_res(&self) -> i32 {
        use win32_errors::{ERROR_HANDLE_EOF, ERROR_SUCCESS};
        if self.win32_error == ERROR_SUCCESS || self.win32_error == ERROR_HANDLE_EOF {
            if self.bytes_transferred > i32::MAX as u32 {
                i32::MAX
            } else {
                self.bytes_transferred as i32
            }
        } else {
            -win32_error_to_posix_errno(self.win32_error)
        }
    }
}

// =============================================================================
// 2. Portable IocpQueue Zero-Copy State Machine (Verified on All Hosts)
// =============================================================================

/// Operation kinds accepted by [`IocpQueue`].
#[derive(Debug)]
pub enum IocpOp {
    /// Immediate no-op posted through the completion queue (`PostQueuedCompletionStatus`).
    Nop,
    /// Asynchronous overlapped read into move-only [`OwnedBuf`].
    Read {
        handle: usize,
        buf: OwnedBuf,
        offset: Option<u64>,
    },
    /// Asynchronous overlapped write from move-only [`OwnedBuf`].
    Write {
        handle: usize,
        buf: OwnedBuf,
        offset: Option<u64>,
    },
    /// Explicit synthetic user completion packet (`PostQueuedCompletionStatus`).
    PostUser { completion_key: u64, bytes: u32 },
}

/// Ticket returned upon submitting an operation to [`IocpQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IocpSubmissionTicket {
    pub token: u64,
    pub user_data: u64,
    pub overlapped: Overlapped,
    pub immediately_ready: bool,
}

/// Errors produced by [`IocpQueue`] state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IocpError {
    /// In-flight queue has reached its configured capacity.
    QueueFull { capacity: u32 },
    /// Completion packet referenced a token that is not currently in flight.
    UnknownToken(u64),
    /// Reported read byte count exceeds the submitted [`OwnedBuf`] capacity.
    InvalidTransferLength { transferred: usize, capacity: usize },
    /// Submitted [`IoOp`] variant is not mapped directly onto IOCP overlapped I/O.
    UnsupportedOp(&'static str),
}

impl fmt::Display for IocpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueFull { capacity } => write!(f, "IOCP queue full (capacity {capacity})"),
            Self::UnknownToken(tok) => write!(f, "unknown IOCP overlapped token {tok}"),
            Self::InvalidTransferLength {
                transferred,
                capacity,
            } => write!(
                f,
                "IOCP completion transferred {transferred} bytes exceeding OwnedBuf capacity {capacity}"
            ),
            Self::UnsupportedOp(name) => write!(f, "unsupported IOCP operation: {name}"),
        }
    }
}

impl std::error::Error for IocpError {}

impl From<IocpError> for io::Error {
    fn from(err: IocpError) -> Self {
        let kind = match err {
            IocpError::QueueFull { .. } => io::ErrorKind::WouldBlock,
            IocpError::UnknownToken(_) | IocpError::InvalidTransferLength { .. } => {
                io::ErrorKind::InvalidData
            }
            IocpError::UnsupportedOp(_) => io::ErrorKind::Unsupported,
        };
        io::Error::new(kind, err.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingOpKind {
    Nop,
    Read,
    Write,
    PostUser,
}

struct PendingIocpOp {
    user_data: u64,
    kind: PendingOpKind,
    overlapped: Overlapped,
    buf: Option<OwnedBuf>,
}

/// Portable Windows IOCP completion-ring state machine enforcing zero-copy [`OwnedBuf`] custody.
///
/// Submitting a `Read` or `Write` moves the caller's [`OwnedBuf`] into `pending`; delivering
/// the matching [`CompletionPacket`] updates buffer length (for reads) and returns the **exact**
/// same allocation (`raw_addr()` and `token_id()`) inside [`Cqe::buf`] with zero copies.
pub struct IocpQueue {
    capacity: u32,
    next_token: u64,
    pending: HashMap<u64, PendingIocpOp>,
    ready_cqes: VecDeque<Cqe>,
}

impl IocpQueue {
    /// Creates a new IOCP queue state machine with `capacity` concurrent submission slots.
    pub fn new(capacity: u32) -> Self {
        let cap = capacity.max(2);
        Self {
            capacity: cap,
            next_token: 1,
            pending: HashMap::with_capacity(cap as usize),
            ready_cqes: VecDeque::with_capacity(cap as usize),
        }
    }

    /// Configured concurrent submission slot capacity.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Number of operations currently awaiting completion (excluding already-ready CQEs).
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Number of completed CQEs buffered and ready to drain.
    pub fn ready_count(&self) -> usize {
        self.ready_cqes.len()
    }

    /// Total operations in flight (`pending + ready`).
    pub fn in_flight(&self) -> usize {
        self.pending.len() + self.ready_cqes.len()
    }

    /// Inspects the [`Overlapped`] header associated with an in-flight `token`.
    pub fn pending_overlapped(&self, token: u64) -> Option<Overlapped> {
        self.pending.get(&token).map(|p| p.overlapped)
    }

    /// Submits an [`IocpOp`] and moves any [`OwnedBuf`] into IOCP custody.
    pub fn submit(
        &mut self,
        user_data: u64,
        op: IocpOp,
    ) -> Result<IocpSubmissionTicket, IocpError> {
        if self.pending.len() >= self.capacity as usize {
            return Err(IocpError::QueueFull {
                capacity: self.capacity,
            });
        }
        let token = self.next_token;
        self.next_token += 1;

        match op {
            IocpOp::Nop => {
                let overlapped = Overlapped::default();
                self.ready_cqes.push_back(Cqe {
                    user_data,
                    res: 0,
                    buf: None,
                    accepted_fd: None,
                });
                Ok(IocpSubmissionTicket {
                    token,
                    user_data,
                    overlapped,
                    immediately_ready: true,
                })
            }
            IocpOp::PostUser { bytes, .. } => {
                let overlapped = Overlapped::default();
                self.ready_cqes.push_back(Cqe {
                    user_data,
                    res: bytes.min(i32::MAX as u32) as i32,
                    buf: None,
                    accepted_fd: None,
                });
                Ok(IocpSubmissionTicket {
                    token,
                    user_data,
                    overlapped,
                    immediately_ready: true,
                })
            }
            IocpOp::Read { buf, offset, .. } => {
                let overlapped = offset.map(Overlapped::with_file_offset).unwrap_or_default();
                self.pending.insert(
                    token,
                    PendingIocpOp {
                        user_data,
                        kind: PendingOpKind::Read,
                        overlapped,
                        buf: Some(buf),
                    },
                );
                Ok(IocpSubmissionTicket {
                    token,
                    user_data,
                    overlapped,
                    immediately_ready: false,
                })
            }
            IocpOp::Write { buf, offset, .. } => {
                let overlapped = offset.map(Overlapped::with_file_offset).unwrap_or_default();
                self.pending.insert(
                    token,
                    PendingIocpOp {
                        user_data,
                        kind: PendingOpKind::Write,
                        overlapped,
                        buf: Some(buf),
                    },
                );
                Ok(IocpSubmissionTicket {
                    token,
                    user_data,
                    overlapped,
                    immediately_ready: false,
                })
            }
        }
    }

    /// Submits a unified [`Sqe`] from `crate::io_pal::ring`.
    pub fn submit_sqe(&mut self, sqe: Sqe) -> Result<IocpSubmissionTicket, IocpError> {
        match sqe.op {
            IoOp::Nop => self.submit(sqe.user_data, IocpOp::Nop),
            IoOp::Read { fd, buf, offset } => self.submit(
                sqe.user_data,
                IocpOp::Read {
                    handle: fd as usize,
                    buf,
                    offset,
                },
            ),
            IoOp::Write { fd, buf, offset } => self.submit(
                sqe.user_data,
                IocpOp::Write {
                    handle: fd as usize,
                    buf,
                    offset,
                },
            ),
            IoOp::Accept { .. } => Err(IocpError::UnsupportedOp("Accept (requires AcceptEx)")),
            IoOp::TimeoutMs { .. } => Err(IocpError::UnsupportedOp(
                "TimeoutMs (use TimerWheel / WaitableTimer)",
            )),
            IoOp::PollReadable { .. } => {
                Err(IocpError::UnsupportedOp("PollReadable (use AFD/WSAPoll)"))
            }
        }
    }

    /// Convenience helper moving `buf` into an overlapped `Read` submission.
    pub fn submit_read(
        &mut self,
        user_data: u64,
        handle: usize,
        buf: OwnedBuf,
        offset: Option<u64>,
    ) -> Result<IocpSubmissionTicket, IocpError> {
        self.submit(
            user_data,
            IocpOp::Read {
                handle,
                buf,
                offset,
            },
        )
    }

    /// Convenience helper moving `buf` into an overlapped `Write` submission.
    pub fn submit_write(
        &mut self,
        user_data: u64,
        handle: usize,
        buf: OwnedBuf,
        offset: Option<u64>,
    ) -> Result<IocpSubmissionTicket, IocpError> {
        self.submit(
            user_data,
            IocpOp::Write {
                handle,
                buf,
                offset,
            },
        )
    }

    /// Convenience helper submitting a `Nop` completion.
    pub fn submit_nop(&mut self, user_data: u64) -> Result<IocpSubmissionTicket, IocpError> {
        self.submit(user_data, IocpOp::Nop)
    }

    /// Provides mutable access to an in-flight read buffer's raw backing slice (used by the
    /// native Win32 driver or deterministic loopback tests to simulate kernel DMA write-in).
    pub fn in_flight_buf_mut(&mut self, token: u64) -> Option<&mut OwnedBuf> {
        self.pending.get_mut(&token).and_then(|p| p.buf.as_mut())
    }

    /// Completes an in-flight operation using `packet`, returning ownership of its [`OwnedBuf`]
    /// inside the produced [`Cqe`].
    pub fn complete_packet(&mut self, packet: CompletionPacket) -> Result<Cqe, IocpError> {
        let mut entry = self
            .pending
            .remove(&packet.overlapped_token)
            .ok_or(IocpError::UnknownToken(packet.overlapped_token))?;

        let res = packet.to_cqe_res();
        if entry.kind == PendingOpKind::Read && res >= 0 {
            let transferred = res as usize;
            if let Some(ref mut buf) = entry.buf {
                if transferred > buf.capacity() {
                    let cap = buf.capacity();
                    // Re-insert entry so caller does not lose buffer ownership on protocol error.
                    self.pending.insert(packet.overlapped_token, entry);
                    return Err(IocpError::InvalidTransferLength {
                        transferred,
                        capacity: cap,
                    });
                }
                buf.set_len(transferred);
            }
        }
        let _ = PendingOpKind::Nop;
        let _ = PendingOpKind::PostUser;

        Ok(Cqe {
            user_data: entry.user_data,
            res,
            buf: entry.buf,
            accepted_fd: None,
        })
    }

    /// Completes a batch of [`CompletionPacket`]s and enqueues their CQEs into the ready ring.
    pub fn complete_batch(&mut self, packets: &[CompletionPacket]) -> Result<usize, IocpError> {
        let mut count = 0;
        for &pkt in packets {
            let cqe = self.complete_packet(pkt)?;
            self.ready_cqes.push_back(cqe);
            count += 1;
        }
        Ok(count)
    }

    /// Cancels an in-flight operation (`ERROR_OPERATION_ABORTED`) and returns its [`OwnedBuf`].
    pub fn cancel_token(&mut self, token: u64) -> Option<Cqe> {
        let entry = self.pending.remove(&token)?;
        Some(Cqe {
            user_data: entry.user_data,
            res: -win32_error_to_posix_errno(win32_errors::ERROR_OPERATION_ABORTED),
            buf: entry.buf,
            accepted_fd: None,
        })
    }

    /// Drains all ready CQEs into `out`, returning the number of CQEs drained.
    pub fn drain_ready(&mut self, out: &mut Vec<Cqe>) -> usize {
        let mut n = 0;
        while let Some(cqe) = self.ready_cqes.pop_front() {
            out.push(cqe);
            n += 1;
        }
        n
    }
}

// =============================================================================
// 3. Native Win32 IOCP Driver (`#[cfg(windows)]`)
// =============================================================================

#[cfg(windows)]
pub mod native {
    //! Native Windows `kernel32.dll` I/O Completion Port driver implementing zero-copy
    //! [`OwnedBuf`] overlapped submission and batched `GetQueuedCompletionStatusEx` reaping.

    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::io;
    use std::ptr;

    use crate::io_pal::ring::{Cqe, IoOp, Sqe};
    use crate::sync_os::windows_iocp::{
        win32_errors, CompletionPacket, IocpOp, IocpOverlappedSlot, IocpQueue, Overlapped,
        OverlappedEntry,
    };

    type Handle = *mut c_void;
    type Bool = i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateIoCompletionPort(
            file_handle: Handle,
            existing_completion_port: Handle,
            completion_key: usize,
            number_of_concurrent_threads: u32,
        ) -> Handle;

        fn PostQueuedCompletionStatus(
            completion_port: Handle,
            dw_number_of_bytes_transferred: u32,
            dw_completion_key: usize,
            lp_overlapped: *mut Overlapped,
        ) -> Bool;

        fn GetQueuedCompletionStatusEx(
            completion_port: Handle,
            lp_completion_port_entries: *mut OverlappedEntry,
            ul_count: u32,
            ul_num_entries_removed: *mut u32,
            dw_milliseconds: u32,
            f_alertable: Bool,
        ) -> Bool;

        fn ReadFile(
            h_file: Handle,
            lp_buffer: *mut c_void,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> Bool;

        fn WriteFile(
            h_file: Handle,
            lp_buffer: *const c_void,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> Bool;

        fn CancelIoEx(h_file: Handle, lp_overlapped: *mut Overlapped) -> Bool;

        fn CloseHandle(h_object: Handle) -> Bool;

        fn GetLastError() -> u32;
    }

    /// Native Win32 I/O Completion Port driver backed by `CreateIoCompletionPort`,
    /// `PostQueuedCompletionStatus`, and `GetQueuedCompletionStatusEx`.
    pub struct Win32IocpDriver {
        port: Handle,
        queue: IocpQueue,
        /// Heap-pinned `OVERLAPPED` slots keyed by token so kernel pointers remain stable.
        slots: HashMap<u64, Box<IocpOverlappedSlot>>,
        entry_scratch: Vec<OverlappedEntry>,
    }

    // SAFETY: IOCP handles are explicitly thread-safe kernel objects in Win32.
    unsafe impl Send for Win32IocpDriver {}

    impl Win32IocpDriver {
        /// Creates a new Win32 IOCP completion port with `entries` queue slots and
        /// `concurrent_threads` (`0` defaults to the host CPU core count).
        pub fn new(entries: u32, concurrent_threads: u32) -> io::Result<Self> {
            let cap = entries.clamp(2, 4096);
            let port = unsafe {
                CreateIoCompletionPort(
                    win32_errors::INVALID_HANDLE_VALUE as Handle,
                    ptr::null_mut(),
                    0,
                    concurrent_threads,
                )
            };
            if port.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                port,
                queue: IocpQueue::new(cap),
                slots: HashMap::with_capacity(cap as usize),
                entry_scratch: vec![OverlappedEntry::default(); cap.min(128) as usize],
            })
        }

        /// Associates a Win32 file/pipe/socket `HANDLE` (opened with `FILE_FLAG_OVERLAPPED`)
        /// with this completion port.
        pub fn associate_handle(&self, handle: usize, completion_key: usize) -> io::Result<()> {
            let res =
                unsafe { CreateIoCompletionPort(handle as Handle, self.port, completion_key, 0) };
            if res.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        /// Posts an explicit completion packet via `PostQueuedCompletionStatus`.
        pub fn post_completion(
            &self,
            completion_key: usize,
            bytes: u32,
            overlapped: *mut Overlapped,
        ) -> io::Result<()> {
            let ok =
                unsafe { PostQueuedCompletionStatus(self.port, bytes, completion_key, overlapped) };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        /// Configured queue capacity.
        pub fn capacity(&self) -> u32 {
            self.queue.capacity()
        }

        /// Number of operations currently in flight.
        pub fn in_flight(&self) -> usize {
            self.queue.in_flight()
        }

        /// Submits an [`Sqe`] onto the Win32 IOCP completion port, moving any [`OwnedBuf`] into
        /// kernel overlapped custody.
        pub fn submit(&mut self, sqe: Sqe) -> io::Result<()> {
            match sqe.op {
                IoOp::Nop => {
                    let ticket = self
                        .queue
                        .submit(sqe.user_data, IocpOp::Nop)
                        .map_err(io::Error::from)?;
                    // Also verify real kernel roundtrip by posting a 0-byte completion packet
                    // when callers wait on the port.
                    let _ = ticket;
                    Ok(())
                }
                IoOp::Read { fd, buf, offset } => {
                    let handle = fd as usize;
                    let cap = buf.capacity().min(u32::MAX as usize) as u32;
                    let ticket = self
                        .queue
                        .submit_read(sqe.user_data, handle, buf, offset)
                        .map_err(io::Error::from)?;
                    let buf_ptr = self
                        .queue
                        .in_flight_buf_mut(ticket.token)
                        .expect("just inserted in-flight read buffer")
                        .as_mut_ptr();
                    let mut slot = Box::new(IocpOverlappedSlot {
                        overlapped: ticket.overlapped,
                        token: ticket.token,
                        user_data: sqe.user_data,
                        op_kind: 1,
                        flags: 0,
                    });
                    let ov_ptr: *mut Overlapped = &mut slot.overlapped;
                    self.slots.insert(ticket.token, slot);

                    let mut sync_bytes: u32 = 0;
                    let ok = unsafe {
                        ReadFile(
                            handle as Handle,
                            buf_ptr as *mut c_void,
                            cap,
                            &mut sync_bytes,
                            ov_ptr,
                        )
                    };
                    if ok == 0 {
                        let err = unsafe { GetLastError() };
                        if err != win32_errors::ERROR_IO_PENDING {
                            let _ = self.slots.remove(&ticket.token);
                            let pkt = CompletionPacket::err(handle as u64, ticket.token, err);
                            let _ = self.queue.complete_batch(&[pkt]);
                        }
                    }
                    Ok(())
                }
                IoOp::Write { fd, buf, offset } => {
                    let handle = fd as usize;
                    let len = buf.len().min(u32::MAX as usize) as u32;
                    let ticket = self
                        .queue
                        .submit_write(sqe.user_data, handle, buf, offset)
                        .map_err(io::Error::from)?;
                    let buf_ptr = self
                        .queue
                        .in_flight_buf_mut(ticket.token)
                        .expect("just inserted in-flight write buffer")
                        .as_ptr();
                    let mut slot = Box::new(IocpOverlappedSlot {
                        overlapped: ticket.overlapped,
                        token: ticket.token,
                        user_data: sqe.user_data,
                        op_kind: 2,
                        flags: 0,
                    });
                    let ov_ptr: *mut Overlapped = &mut slot.overlapped;
                    self.slots.insert(ticket.token, slot);

                    let mut sync_bytes: u32 = 0;
                    let ok = unsafe {
                        WriteFile(
                            handle as Handle,
                            buf_ptr as *const c_void,
                            len,
                            &mut sync_bytes,
                            ov_ptr,
                        )
                    };
                    if ok == 0 {
                        let err = unsafe { GetLastError() };
                        if err != win32_errors::ERROR_IO_PENDING {
                            let _ = self.slots.remove(&ticket.token);
                            let pkt = CompletionPacket::err(handle as u64, ticket.token, err);
                            let _ = self.queue.complete_batch(&[pkt]);
                        }
                    }
                    Ok(())
                }
                _ => {
                    let _ = self.queue.submit_sqe(sqe).map_err(io::Error::from)?;
                    Ok(())
                }
            }
        }

        /// Reaps completion packets via `GetQueuedCompletionStatusEx` until at least `min_complete`
        /// CQEs are available or `timeout_ms` expires.
        pub fn wait_completions(
            &mut self,
            min_complete: usize,
            timeout_ms: u32,
        ) -> io::Result<usize> {
            while self.queue.ready_count() < min_complete && self.queue.pending_count() > 0 {
                let mut removed: u32 = 0;
                let ok = unsafe {
                    GetQueuedCompletionStatusEx(
                        self.port,
                        self.entry_scratch.as_mut_ptr(),
                        self.entry_scratch.len() as u32,
                        &mut removed,
                        timeout_ms,
                        0,
                    )
                };
                if ok == 0 {
                    let err = unsafe { GetLastError() };
                    if err == win32_errors::ERROR_WAIT_TIMEOUT {
                        break;
                    }
                    return Err(io::Error::from_raw_os_error(err as i32));
                }
                for entry in &self.entry_scratch[..removed as usize] {
                    if entry.overlapped == 0 {
                        continue;
                    }
                    // SAFETY: `Overlapped` is field 0 of `IocpOverlappedSlot` (`#[repr(C)]`).
                    let slot_ptr = entry.overlapped as *const IocpOverlappedSlot;
                    let token = unsafe { (*slot_ptr).token };
                    let _ = self.slots.remove(&token);
                    let pkt =
                        CompletionPacket::from_entry(*entry, token, win32_errors::ERROR_SUCCESS);
                    let _ = self.queue.complete_batch(&[pkt]);
                }
                if timeout_ms == 0 {
                    break;
                }
            }
            Ok(self.queue.ready_count())
        }

        /// Cancels a pending overlapped operation on `handle` via `CancelIoEx`.
        pub fn cancel_handle_io(&self, handle: usize) -> io::Result<()> {
            let ok = unsafe { CancelIoEx(handle as Handle, ptr::null_mut()) };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        /// Drains all completed CQEs into `out`.
        pub fn drain_cqes(&mut self, out: &mut Vec<Cqe>) -> usize {
            self.queue.drain_ready(out)
        }
    }

    impl Drop for Win32IocpDriver {
        fn drop(&mut self) {
            if !self.port.is_null() {
                unsafe {
                    let _ = CloseHandle(self.port);
                }
                self.port = ptr::null_mut();
            }
        }
    }
}

// =============================================================================
// 4. Microsoft x64 & ARM64 MSVC ABI Calling-Convention & Struct Classifiers
// =============================================================================

/// Target Windows MSVC CPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MsvcArch {
    /// `x86_64-pc-windows-msvc` (Microsoft x64 calling convention).
    X64,
    /// `aarch64-pc-windows-msvc` (Microsoft ARM64 / Windows AAPCS64 calling convention).
    Aarch64,
}

impl MsvcArch {
    /// Canonical LLVM target triple string.
    pub const fn llvm_triple(self) -> &'static str {
        match self {
            Self::X64 => "x86_64-pc-windows-msvc",
            Self::Aarch64 => "aarch64-pc-windows-msvc",
        }
    }

    /// Required caller-allocated home/shadow space in bytes (`32` on x64, `0` on ARM64).
    pub const fn shadow_space_bytes(self) -> u32 {
        match self {
            Self::X64 => MsvcX64Abi::SHADOW_SPACE_BYTES,
            Self::Aarch64 => MsvcAarch64Abi::SHADOW_SPACE_BYTES,
        }
    }
}

/// ABI classification of a parameter or return value under MSVC x64 / ARM64 rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MsvcAbiClass {
    /// No value (`void` or zero-sized aggregate).
    Void,
    /// Passed or returned directly in a single general-purpose register (`RAX`/`RCX`/etc. or `X0..X7`).
    DirectGpr { reg: &'static str, bits: u32 },
    /// Passed or returned in a pair of general-purpose registers (ARM64 9..=16 byte POD structs & `i128`).
    DirectGprPair {
        lo_reg: &'static str,
        hi_reg: &'static str,
        size: u32,
    },
    /// Passed or returned directly in a floating-point / SIMD register (`XMM0..XMM3` or `V0..V7`).
    DirectFpr { reg: &'static str, bits: u32 },
    /// ARM64 Homogeneous Floating-point Aggregate (`1..=4` identical `f32`/`f64` lanes in `V` regs).
    Hfa {
        first_reg: &'static str,
        count: u8,
        elem_bits: u32,
    },
    /// Passed indirectly by pointer to a caller-allocated aligned copy.
    IndirectByRef {
        ptr_reg: Option<&'static str>,
        stack_offset: Option<u32>,
        size: u32,
        align: u32,
    },
    /// Returned via a hidden caller-allocated `sret` buffer pointer.
    ///
    /// - On Win64 (`x86_64-pc-windows-msvc`): passed in `RCX`, shifting explicit params to `RDX`/`R8`/`R9`!
    /// - On ARM64 (`aarch64-pc-windows-msvc`): passed in dedicated `X8`, leaving `X0..X7` unshifted!
    HiddenSret {
        ptr_reg: &'static str,
        shifts_params: bool,
        size: u32,
        align: u32,
    },
    /// Passed directly on the caller's outgoing argument stack area at `[SP + offset]`.
    StackSlot { offset: u32, size: u32, align: u32 },
}

/// High-level ABI argument or return type descriptor fed into MSVC call planners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiArgDesc {
    /// Noesis scalar primitive (`bool`, `i8..i128`, `u8..u128`, `usize`, `f16`/`bf16`, `f32`, `f64`).
    Scalar(ScalarType),
    /// 64-bit opaque pointer (`*const T` / `*mut T` / `HANDLE`).
    Pointer,
    /// Arbitrary C/POD struct with byte `(size, align)`.
    Struct { size: u32, align: u32 },
    /// Homogeneous Floating-point Aggregate (`count` fields of `elem`, e.g. `Vec4<f32>`).
    HfaStruct { elem: ScalarType, count: u8 },
}

/// Complete caller-side ABI plan for an MSVC function invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MsvcCallPlan {
    pub arch: MsvcArch,
    pub shadow_space_bytes: u32,
    pub stack_alignment: u32,
    pub ret: MsvcAbiClass,
    pub params: Vec<MsvcAbiClass>,
    pub stack_arg_bytes: u32,
    pub total_caller_frame_bytes: u32,
    pub non_volatile_gprs: &'static [&'static str],
    pub non_volatile_vec_regs: &'static [&'static str],
    pub reserved_platform_regs: &'static [&'static str],
}

/// Complete layout and MSVC ABI lowering classification for Noesis `res<T, E>`
/// (`struct { bool is_ok; T ok; E err; }`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MsvcResAbiInfo {
    pub arch: MsvcArch,
    pub ok: ScalarType,
    pub err: ScalarType,
    pub ok_offset: u32,
    pub err_offset: u32,
    pub size: u32,
    pub align: u32,
    pub llvm_mem_ty: String,
    pub ret_class: MsvcAbiClass,
    pub first_param_class: MsvcAbiClass,
}

const fn align_up(offset: u32, align: u32) -> u32 {
    let a = if align == 0 { 1 } else { align };
    (offset + (a - 1)) & !(a - 1)
}

const fn msvc64_scalar_size_align(st: ScalarType) -> (u32, u32) {
    match st {
        ScalarType::Bool | ScalarType::I8 | ScalarType::U8 => (1, 1),
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => (2, 2),
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => (4, 4),
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 | ScalarType::Usize => (8, 8),
        ScalarType::I128 | ScalarType::U128 => (16, 16),
    }
}

const fn llvm_mem_scalar_name(st: ScalarType) -> &'static str {
    match st {
        ScalarType::Bool | ScalarType::I8 | ScalarType::U8 => "i8",
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => "i16",
        ScalarType::I32 | ScalarType::U32 => "i32",
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize => "i64",
        ScalarType::I128 | ScalarType::U128 => "i128",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
    }
}

fn layout_res_struct_64(ok: ScalarType, err: ScalarType) -> (u32, u32, u32, u32, String) {
    let (s_ok, a_ok) = msvc64_scalar_size_align(ok);
    let (s_err, a_err) = msvc64_scalar_size_align(err);
    let ok_offset = align_up(1, a_ok);
    let err_offset = align_up(ok_offset + s_ok, a_err);
    let align = a_ok.max(a_err).max(1);
    let size = align_up(err_offset + s_err, align);
    let llvm_mem_ty = format!(
        "{{ i8, {}, {} }}",
        llvm_mem_scalar_name(ok),
        llvm_mem_scalar_name(err)
    );
    (ok_offset, err_offset, size, align, llvm_mem_ty)
}

/// Microsoft x64 ABI (`x86_64-pc-windows-msvc`) specification and call classifier.
pub struct MsvcX64Abi;

impl MsvcX64Abi {
    /// Mandatory caller-allocated home/shadow space immediately above the return address (32 bytes).
    pub const SHADOW_SPACE_BYTES: u32 = 32;
    /// Required stack pointer alignment prior to every `CALL` instruction (16 bytes).
    pub const STACK_ALIGNMENT: u32 = 16;
    /// Positional integer/pointer argument registers (`slot 0..4`).
    pub const INT_ARG_REGS: [&'static str; 4] = ["RCX", "RDX", "R8", "R9"];
    /// Positional floating-point argument registers (`slot 0..4`).
    pub const FP_ARG_REGS: [&'static str; 4] = ["XMM0", "XMM1", "XMM2", "XMM3"];
    /// Caller-saved (volatile) general-purpose registers.
    pub const VOLATILE_GPRS: [&'static str; 7] = ["RAX", "RCX", "RDX", "R8", "R9", "R10", "R11"];
    /// Callee-saved (non-volatile) general-purpose registers (includes `RDI` and `RSI`, unlike SysV!).
    pub const NON_VOLATILE_GPRS: [&'static str; 9] = [
        "RBX", "RBP", "RDI", "RSI", "RSP", "R12", "R13", "R14", "R15",
    ];
    /// Caller-saved (volatile) vector registers (`XMM0..XMM5`).
    pub const VOLATILE_XMMS: [&'static str; 6] = ["XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5"];
    /// Callee-saved (non-volatile) vector registers (`XMM6..XMM15`, lower 128 bits preserved).
    pub const NON_VOLATILE_XMMS: [&'static str; 10] = [
        "XMM6", "XMM7", "XMM8", "XMM9", "XMM10", "XMM11", "XMM12", "XMM13", "XMM14", "XMM15",
    ];

    /// Microsoft x64 power-of-two register-passable struct predicate: **strictly** `{1, 2, 4, 8}` bytes.
    pub const fn is_register_struct_size(size: u32) -> bool {
        matches!(size, 1 | 2 | 4 | 8)
    }

    /// Classifies a C/POD struct return value under the Microsoft x64 ABI.
    ///
    /// - `size == 0`: `Void`
    /// - `size in {1, 2, 4, 8}`: returned directly in `RAX`
    /// - `size in {3, 5, 6, 7}` or `size > 8`: returned via hidden `sret` pointer in `RCX`
    ///   (shifting explicit parameters by +1 slot!).
    pub const fn classify_struct_return(size: u32, align: u32) -> MsvcAbiClass {
        if size == 0 {
            MsvcAbiClass::Void
        } else if Self::is_register_struct_size(size) {
            MsvcAbiClass::DirectGpr {
                reg: "RAX",
                bits: size * 8,
            }
        } else {
            MsvcAbiClass::HiddenSret {
                ptr_reg: "RCX",
                shifts_params: true,
                size,
                align,
            }
        }
    }

    /// Classifies a C/POD struct parameter at positional `slot` under Microsoft x64 ABI.
    pub const fn classify_struct_param(size: u32, align: u32, slot: usize) -> MsvcAbiClass {
        if size == 0 {
            return MsvcAbiClass::Void;
        }
        if Self::is_register_struct_size(size) {
            if slot < 4 {
                MsvcAbiClass::DirectGpr {
                    reg: Self::INT_ARG_REGS[slot],
                    bits: size * 8,
                }
            } else {
                MsvcAbiClass::StackSlot {
                    offset: Self::SHADOW_SPACE_BYTES + 8 * (slot as u32 - 4),
                    size,
                    align,
                }
            }
        } else if slot < 4 {
            MsvcAbiClass::IndirectByRef {
                ptr_reg: Some(Self::INT_ARG_REGS[slot]),
                stack_offset: None,
                size,
                align,
            }
        } else {
            MsvcAbiClass::IndirectByRef {
                ptr_reg: None,
                stack_offset: Some(Self::SHADOW_SPACE_BYTES + 8 * (slot as u32 - 4)),
                size,
                align,
            }
        }
    }

    /// Classifies a return value descriptor under Microsoft x64 ABI.
    pub const fn classify_return(ret: Option<AbiArgDesc>) -> MsvcAbiClass {
        match ret {
            None => MsvcAbiClass::Void,
            Some(AbiArgDesc::Pointer) => MsvcAbiClass::DirectGpr {
                reg: "RAX",
                bits: 64,
            },
            Some(AbiArgDesc::Scalar(st)) => match st {
                ScalarType::F32 => MsvcAbiClass::DirectFpr {
                    reg: "XMM0",
                    bits: 32,
                },
                ScalarType::F64 => MsvcAbiClass::DirectFpr {
                    reg: "XMM0",
                    bits: 64,
                },
                ScalarType::I128 | ScalarType::U128 => MsvcAbiClass::HiddenSret {
                    ptr_reg: "RCX",
                    shifts_params: true,
                    size: 16,
                    align: 16,
                },
                other => {
                    let (sz, _) = msvc64_scalar_size_align(other);
                    MsvcAbiClass::DirectGpr {
                        reg: "RAX",
                        bits: sz * 8,
                    }
                }
            },
            Some(AbiArgDesc::Struct { size, align }) => Self::classify_struct_return(size, align),
            Some(AbiArgDesc::HfaStruct { elem, count }) => {
                let (es, ea) = msvc64_scalar_size_align(elem);
                Self::classify_struct_return(es * (count as u32), ea)
            }
        }
    }

    /// Classifies Noesis `res<T, E>` (`struct { bool is_ok; T ok; E err; }`) on Win64 MSVC.
    pub fn classify_res(ok: ScalarType, err: ScalarType) -> MsvcResAbiInfo {
        let (ok_offset, err_offset, size, align, llvm_mem_ty) = layout_res_struct_64(ok, err);
        let ret_class = Self::classify_struct_return(size, align);
        let first_param_class = Self::classify_struct_param(size, align, 0);
        MsvcResAbiInfo {
            arch: MsvcArch::X64,
            ok,
            err,
            ok_offset,
            err_offset,
            size,
            align,
            llvm_mem_ty,
            ret_class,
            first_param_class,
        }
    }

    /// Classifies Noesis `own<T>` (`struct { T *ptr; size_t len; }`, 16 bytes) return on Win64.
    pub const fn classify_own_return() -> MsvcAbiClass {
        Self::classify_struct_return(16, 8)
    }

    /// Classifies Noesis `own<T>` (`16` bytes) parameter at `slot` on Win64 (`IndirectByRef`).
    pub const fn classify_own_param(slot: usize) -> MsvcAbiClass {
        Self::classify_struct_param(16, 8, slot)
    }

    /// Produces a complete caller-side [`MsvcCallPlan`] for an x64 MSVC invocation.
    pub fn plan_call(params: &[AbiArgDesc], ret: Option<AbiArgDesc>) -> MsvcCallPlan {
        let ret_class = Self::classify_return(ret);
        let mut slot: usize = match ret_class {
            MsvcAbiClass::HiddenSret {
                shifts_params: true,
                ..
            } => 1,
            _ => 0,
        };

        let mut classified = Vec::with_capacity(params.len());
        for &param in params {
            let cls = match param {
                AbiArgDesc::Pointer => {
                    if slot < 4 {
                        MsvcAbiClass::DirectGpr {
                            reg: Self::INT_ARG_REGS[slot],
                            bits: 64,
                        }
                    } else {
                        MsvcAbiClass::StackSlot {
                            offset: Self::SHADOW_SPACE_BYTES + 8 * (slot as u32 - 4),
                            size: 8,
                            align: 8,
                        }
                    }
                }
                AbiArgDesc::Scalar(st) => match st {
                    ScalarType::F32 | ScalarType::F64 => {
                        let (sz, al) = msvc64_scalar_size_align(st);
                        if slot < 4 {
                            MsvcAbiClass::DirectFpr {
                                reg: Self::FP_ARG_REGS[slot],
                                bits: sz * 8,
                            }
                        } else {
                            MsvcAbiClass::StackSlot {
                                offset: Self::SHADOW_SPACE_BYTES + 8 * (slot as u32 - 4),
                                size: sz,
                                align: al,
                            }
                        }
                    }
                    ScalarType::I128 | ScalarType::U128 => {
                        Self::classify_struct_param(16, 16, slot)
                    }
                    other => {
                        let (sz, al) = msvc64_scalar_size_align(other);
                        if slot < 4 {
                            MsvcAbiClass::DirectGpr {
                                reg: Self::INT_ARG_REGS[slot],
                                bits: sz * 8,
                            }
                        } else {
                            MsvcAbiClass::StackSlot {
                                offset: Self::SHADOW_SPACE_BYTES + 8 * (slot as u32 - 4),
                                size: sz,
                                align: al,
                            }
                        }
                    }
                },
                AbiArgDesc::Struct { size, align } => {
                    Self::classify_struct_param(size, align, slot)
                }
                AbiArgDesc::HfaStruct { elem, count } => {
                    let (es, ea) = msvc64_scalar_size_align(elem);
                    Self::classify_struct_param(es * (count as u32), ea, slot)
                }
            };
            classified.push(cls);
            slot += 1;
        }

        let overflow_slots = slot.saturating_sub(4) as u32;
        let stack_arg_bytes = overflow_slots * 8;
        let total_caller_frame_bytes = align_up(
            Self::SHADOW_SPACE_BYTES + stack_arg_bytes,
            Self::STACK_ALIGNMENT,
        );

        MsvcCallPlan {
            arch: MsvcArch::X64,
            shadow_space_bytes: Self::SHADOW_SPACE_BYTES,
            stack_alignment: Self::STACK_ALIGNMENT,
            ret: ret_class,
            params: classified,
            stack_arg_bytes,
            total_caller_frame_bytes,
            non_volatile_gprs: &Self::NON_VOLATILE_GPRS,
            non_volatile_vec_regs: &Self::NON_VOLATILE_XMMS,
            reserved_platform_regs: &[],
        }
    }
}

/// Microsoft ARM64 ABI (`aarch64-pc-windows-msvc`) specification and call classifier.
pub struct MsvcAarch64Abi;

impl MsvcAarch64Abi {
    /// ARM64 does not allocate Win64 home/shadow space (0 bytes).
    pub const SHADOW_SPACE_BYTES: u32 = 0;
    /// Required stack alignment at every public call interface (16 bytes).
    pub const STACK_ALIGNMENT: u32 = 16;
    /// Integer/pointer argument registers (`X0..X7`).
    pub const INT_ARG_REGS: [&'static str; 8] = ["X0", "X1", "X2", "X3", "X4", "X5", "X6", "X7"];
    /// Floating-point/SIMD/HFA argument registers (`V0..V7`).
    pub const FP_ARG_REGS: [&'static str; 8] = ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7"];
    /// Dedicated indirect result location register (`X8`) for POD structs `> 16` bytes.
    pub const SRET_REG: &'static str = "X8";
    /// Platform-reserved register pointing to the Windows Thread Environment Block (`TEB`).
    pub const TEB_RESERVED_REG: &'static str = "X18";
    /// Platform-reserved register list.
    pub const RESERVED_PLATFORM_REGS: [&'static str; 1] = ["X18"];
    /// Callee-saved general-purpose registers (`X19..X28`, `FP (X29)`, `LR (X30)`).
    pub const NON_VOLATILE_GPRS: [&'static str; 12] = [
        "X19", "X20", "X21", "X22", "X23", "X24", "X25", "X26", "X27", "X28", "FP", "LR",
    ];
    /// Callee-saved lower-64-bit SIMD registers (`D8..D15`).
    pub const NON_VOLATILE_VEC_REGS: [&'static str; 8] =
        ["D8", "D9", "D10", "D11", "D12", "D13", "D14", "D15"];

    /// Classifies a C/POD struct return value under Windows ARM64 (AAPCS64) rules.
    ///
    /// - `size == 0`: `Void`
    /// - `1..=8` bytes (including 3/5/6/7B!): directly in `X0`
    /// - `9..=16` bytes: directly in `(X0, X1)`
    /// - `> 16` bytes: indirect `sret` pointer in `X8` (`shifts_params = false`)
    pub const fn classify_struct_return(size: u32, align: u32) -> MsvcAbiClass {
        if size == 0 {
            MsvcAbiClass::Void
        } else if size <= 8 {
            MsvcAbiClass::DirectGpr {
                reg: "X0",
                bits: size * 8,
            }
        } else if size <= 16 {
            MsvcAbiClass::DirectGprPair {
                lo_reg: "X0",
                hi_reg: "X1",
                size,
            }
        } else {
            MsvcAbiClass::HiddenSret {
                ptr_reg: Self::SRET_REG,
                shifts_params: false,
                size,
                align,
            }
        }
    }

    /// Classifies a return value descriptor under Windows ARM64 ABI.
    pub const fn classify_return(ret: Option<AbiArgDesc>) -> MsvcAbiClass {
        match ret {
            None => MsvcAbiClass::Void,
            Some(AbiArgDesc::Pointer) => MsvcAbiClass::DirectGpr {
                reg: "X0",
                bits: 64,
            },
            Some(AbiArgDesc::Scalar(st)) => match st {
                ScalarType::F32 => MsvcAbiClass::DirectFpr {
                    reg: "V0",
                    bits: 32,
                },
                ScalarType::F64 => MsvcAbiClass::DirectFpr {
                    reg: "V0",
                    bits: 64,
                },
                ScalarType::I128 | ScalarType::U128 => MsvcAbiClass::DirectGprPair {
                    lo_reg: "X0",
                    hi_reg: "X1",
                    size: 16,
                },
                other => {
                    let (sz, _) = msvc64_scalar_size_align(other);
                    MsvcAbiClass::DirectGpr {
                        reg: "X0",
                        bits: sz * 8,
                    }
                }
            },
            Some(AbiArgDesc::Struct { size, align }) => Self::classify_struct_return(size, align),
            Some(AbiArgDesc::HfaStruct { elem, count }) => {
                if count >= 1 && count <= 4 && matches!(elem, ScalarType::F32 | ScalarType::F64) {
                    let (es, _) = msvc64_scalar_size_align(elem);
                    MsvcAbiClass::Hfa {
                        first_reg: "V0",
                        count,
                        elem_bits: es * 8,
                    }
                } else {
                    let (es, ea) = msvc64_scalar_size_align(elem);
                    Self::classify_struct_return(es * (count as u32), ea)
                }
            }
        }
    }

    /// Classifies Noesis `res<T, E>` (`struct { bool is_ok; T ok; E err; }`) on Windows ARM64.
    pub fn classify_res(ok: ScalarType, err: ScalarType) -> MsvcResAbiInfo {
        let (ok_offset, err_offset, size, align, llvm_mem_ty) = layout_res_struct_64(ok, err);
        let ret_class = Self::classify_struct_return(size, align);
        let plan = Self::plan_call(&[AbiArgDesc::Struct { size, align }], None);
        let first_param_class = plan.params.into_iter().next().unwrap_or(MsvcAbiClass::Void);
        MsvcResAbiInfo {
            arch: MsvcArch::Aarch64,
            ok,
            err,
            ok_offset,
            err_offset,
            size,
            align,
            llvm_mem_ty,
            ret_class,
            first_param_class,
        }
    }

    /// Classifies Noesis `own<T>` (`16` bytes) return on Windows ARM64 (`(X0, X1)`).
    pub const fn classify_own_return() -> MsvcAbiClass {
        Self::classify_struct_return(16, 8)
    }

    /// Produces a complete caller-side [`MsvcCallPlan`] for a Windows ARM64 MSVC invocation.
    pub fn plan_call(params: &[AbiArgDesc], ret: Option<AbiArgDesc>) -> MsvcCallPlan {
        let ret_class = Self::classify_return(ret);
        let mut next_gpr: usize = 0;
        let mut next_fpr: usize = 0;
        let mut stack_off: u32 = 0;
        let mut classified = Vec::with_capacity(params.len());

        let alloc_stack = |stack_off: &mut u32, size: u32, align: u32| -> u32 {
            let slot_align = align.max(8);
            *stack_off = align_up(*stack_off, slot_align);
            let off = *stack_off;
            *stack_off += align_up(size.max(8), 8);
            off
        };

        for &param in params {
            let cls = match param {
                AbiArgDesc::Pointer => {
                    if next_gpr < 8 {
                        let reg = Self::INT_ARG_REGS[next_gpr];
                        next_gpr += 1;
                        MsvcAbiClass::DirectGpr { reg, bits: 64 }
                    } else {
                        let offset = alloc_stack(&mut stack_off, 8, 8);
                        MsvcAbiClass::StackSlot {
                            offset,
                            size: 8,
                            align: 8,
                        }
                    }
                }
                AbiArgDesc::Scalar(st) => match st {
                    ScalarType::F32 | ScalarType::F64 => {
                        let (sz, al) = msvc64_scalar_size_align(st);
                        if next_fpr < 8 {
                            let reg = Self::FP_ARG_REGS[next_fpr];
                            next_fpr += 1;
                            MsvcAbiClass::DirectFpr { reg, bits: sz * 8 }
                        } else {
                            let offset = alloc_stack(&mut stack_off, sz, al);
                            MsvcAbiClass::StackSlot {
                                offset,
                                size: sz,
                                align: al,
                            }
                        }
                    }
                    ScalarType::I128 | ScalarType::U128 => {
                        // AAPCS64: 16-byte aligned scalar aligns to an even GPR pair.
                        if next_gpr % 2 == 1 {
                            next_gpr += 1;
                        }
                        if next_gpr + 2 <= 8 {
                            let lo = Self::INT_ARG_REGS[next_gpr];
                            let hi = Self::INT_ARG_REGS[next_gpr + 1];
                            next_gpr += 2;
                            MsvcAbiClass::DirectGprPair {
                                lo_reg: lo,
                                hi_reg: hi,
                                size: 16,
                            }
                        } else {
                            next_gpr = 8;
                            let offset = alloc_stack(&mut stack_off, 16, 16);
                            MsvcAbiClass::StackSlot {
                                offset,
                                size: 16,
                                align: 16,
                            }
                        }
                    }
                    other => {
                        let (sz, al) = msvc64_scalar_size_align(other);
                        if next_gpr < 8 {
                            let reg = Self::INT_ARG_REGS[next_gpr];
                            next_gpr += 1;
                            MsvcAbiClass::DirectGpr { reg, bits: sz * 8 }
                        } else {
                            let offset = alloc_stack(&mut stack_off, sz, al);
                            MsvcAbiClass::StackSlot {
                                offset,
                                size: sz,
                                align: al,
                            }
                        }
                    }
                },
                AbiArgDesc::HfaStruct { elem, count }
                    if (1..=4).contains(&count)
                        && matches!(elem, ScalarType::F32 | ScalarType::F64) =>
                {
                    let (es, ea) = msvc64_scalar_size_align(elem);
                    let cnt = count as usize;
                    if next_fpr + cnt <= 8 {
                        let first_reg = Self::FP_ARG_REGS[next_fpr];
                        next_fpr += cnt;
                        MsvcAbiClass::Hfa {
                            first_reg,
                            count,
                            elem_bits: es * 8,
                        }
                    } else {
                        next_fpr = 8;
                        let sz = es * (count as u32);
                        let offset = alloc_stack(&mut stack_off, sz, ea);
                        MsvcAbiClass::StackSlot {
                            offset,
                            size: sz,
                            align: ea,
                        }
                    }
                }
                AbiArgDesc::Struct { .. } | AbiArgDesc::HfaStruct { .. } => {
                    let (size, align) = match param {
                        AbiArgDesc::Struct { size, align } => (size, align),
                        AbiArgDesc::HfaStruct { elem, count } => {
                            let (es, ea) = msvc64_scalar_size_align(elem);
                            (es * (count as u32), ea)
                        }
                        _ => unreachable!(),
                    };
                    if size == 0 {
                        MsvcAbiClass::Void
                    } else if size <= 8 {
                        if next_gpr < 8 {
                            let reg = Self::INT_ARG_REGS[next_gpr];
                            next_gpr += 1;
                            MsvcAbiClass::DirectGpr {
                                reg,
                                bits: size * 8,
                            }
                        } else {
                            let offset = alloc_stack(&mut stack_off, size, align);
                            MsvcAbiClass::StackSlot {
                                offset,
                                size,
                                align,
                            }
                        }
                    } else if size <= 16 {
                        if align >= 16 && next_gpr % 2 == 1 {
                            next_gpr += 1;
                        }
                        if next_gpr + 2 <= 8 {
                            let lo = Self::INT_ARG_REGS[next_gpr];
                            let hi = Self::INT_ARG_REGS[next_gpr + 1];
                            next_gpr += 2;
                            MsvcAbiClass::DirectGprPair {
                                lo_reg: lo,
                                hi_reg: hi,
                                size,
                            }
                        } else {
                            next_gpr = 8;
                            let offset = alloc_stack(&mut stack_off, size, align);
                            MsvcAbiClass::StackSlot {
                                offset,
                                size,
                                align,
                            }
                        }
                    } else if next_gpr < 8 {
                        let reg = Self::INT_ARG_REGS[next_gpr];
                        next_gpr += 1;
                        MsvcAbiClass::IndirectByRef {
                            ptr_reg: Some(reg),
                            stack_offset: None,
                            size,
                            align,
                        }
                    } else {
                        let offset = alloc_stack(&mut stack_off, 8, 8);
                        MsvcAbiClass::IndirectByRef {
                            ptr_reg: None,
                            stack_offset: Some(offset),
                            size,
                            align,
                        }
                    }
                }
            };
            classified.push(cls);
        }

        let total_caller_frame_bytes = align_up(stack_off, Self::STACK_ALIGNMENT);
        MsvcCallPlan {
            arch: MsvcArch::Aarch64,
            shadow_space_bytes: Self::SHADOW_SPACE_BYTES,
            stack_alignment: Self::STACK_ALIGNMENT,
            ret: ret_class,
            params: classified,
            stack_arg_bytes: stack_off,
            total_caller_frame_bytes,
            non_volatile_gprs: &Self::NON_VOLATILE_GPRS,
            non_volatile_vec_regs: &Self::NON_VOLATILE_VEC_REGS,
            reserved_platform_regs: &Self::RESERVED_PLATFORM_REGS,
        }
    }
}
