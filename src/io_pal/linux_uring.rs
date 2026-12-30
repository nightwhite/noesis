//! Real Linux `io_uring` raw syscall driver + seamless `epoll` completion-ring fallback.
//!
//! - [`IoUringDriver`]: Invokes `SYS_io_uring_setup` (425), maps SQ/CQ rings and SQEs via
//!   `mmap(MAP_SHARED | MAP_POPULATE)`, submits `IORING_OP_NOP`, `IORING_OP_READ`,
//!   `IORING_OP_WRITE`, `IORING_OP_ACCEPT`, `IORING_OP_TIMEOUT`, and `IORING_OP_POLL_ADD`
//!   with Acquire/Release atomic ring indices, and enters the kernel via
//!   `SYS_io_uring_enter` (426). Pre-allocates its in-flight slot and timespec tables so
//!   submission and completion perform zero heap allocations.
//! - [`EpollDriver`]: Real Linux `epoll_create1` / `epoll_ctl` / `epoll_wait` reactor
//!   implementing the exact same zero-copy [`OwnedBuf`] SQE/CQE semantics whenever a
//!   kernel or container seccomp policy denies `io_uring` (`ENOSYS` / `EPERM` / `EACCES`).

#![cfg(target_os = "linux")]

use std::cell::UnsafeCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_int, c_long, c_uint, c_void};
use std::io;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::io_pal::os::{
    clock_monotonic_ns, mmap, munmap, pread_fd, pwrite_fd, read_fd, set_tcp_nodelay,
    tcp_accept_nonblock, write_fd, OwnedFd, EAGAIN, EINTR, PROT_READ, PROT_WRITE, SOCK_CLOEXEC,
    SOCK_NONBLOCK,
};
use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::{Cqe, IoOp, Sqe};

// Linux x86_64 & aarch64 generic io_uring syscall numbers.
const SYS_IO_URING_SETUP: c_long = 425;
const SYS_IO_URING_ENTER: c_long = 426;

const MAP_SHARED: c_int = 0x01;
const MAP_POPULATE: c_int = 0x8000;

const IORING_OFF_SQ_RING: isize = 0;
const IORING_OFF_CQ_RING: isize = 0x0800_0000;
const IORING_OFF_SQES: isize = 0x1000_0000;

const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;

const IORING_OP_NOP: u8 = 0;
const IORING_OP_POLL_ADD: u8 = 6;
const IORING_OP_TIMEOUT: u8 = 11;
const IORING_OP_ACCEPT: u8 = 13;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;

const POLLIN: u32 = 0x0001;

const ENOSYS: i32 = 38;
const EPERM: i32 = 1;
const EACCES: i32 = 13;
const ETIME: i32 = 62;

const EPOLL_CLOEXEC: c_int = 0x80000;
const EPOLL_CTL_ADD: c_int = 1;
const EPOLL_CTL_DEL: c_int = 2;
const EPOLL_CTL_MOD: c_int = 3;
const EPOLLIN: u32 = 0x001;
const EPOLLOUT: u32 = 0x004;
const EPOLLERR: u32 = 0x008;
const EPOLLHUP: u32 = 0x010;

unsafe extern "C" {
    fn syscall(num: c_long, ...) -> c_long;
    fn epoll_create1(flags: c_int) -> c_int;
    fn epoll_ctl(epfd: c_int, op: c_int, fd: c_int, event: *mut EpollEvent) -> c_int;
    fn epoll_wait(epfd: c_int, events: *mut EpollEvent, maxevents: c_int, timeout: c_int) -> c_int;
}

/// Returns `true` if `err` indicates that `io_uring` is unavailable due to kernel support
/// or container seccomp policy (`ENOSYS`, `EPERM`, or `EACCES`).
pub fn is_io_uring_unavailable_err(err: &io::Error) -> bool {
    matches!(err.raw_os_error(), Some(ENOSYS | EPERM | EACCES))
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    __pad2: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KernelTimespec {
    tv_sec: i64,
    tv_nsec: i64,
}

// Compile-time ABI layout verification against Linux UAPI `linux/io_uring.h`.
const _: () = {
    assert!(size_of::<IoSqringOffsets>() == 40);
    assert!(size_of::<IoCqringOffsets>() == 40);
    assert!(size_of::<IoUringParams>() == 120);
    assert!(size_of::<IoUringSqe>() == 64);
    assert!(size_of::<IoUringCqe>() == 16);
    assert!(size_of::<KernelTimespec>() == 16);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpKind {
    Nop,
    Read,
    Write,
    Accept,
    TimeoutMs,
    PollReadable,
}

struct InFlightSlot {
    generation: u32,
    occupied: bool,
    caller_user_data: u64,
    kind: OpKind,
    buf: Option<OwnedBuf>,
}

/// Native Linux `io_uring` completion-ring driver using raw syscalls and ring `mmap`s.
pub struct IoUringDriver {
    // Declared FIRST so if anything ever panicked during field drops, `Drop` still
    // closes `ring_fd` (canceling kernel DMA references) before `slots`/`timespecs` drop.
    ring_fd: Option<OwnedFd>,
    sq_ring_ptr: *mut u8,
    sq_ring_size: usize,
    cq_ring_ptr: *mut u8,
    cq_ring_size: usize,
    single_mmap: bool,
    sqes_ptr: *mut IoUringSqe,
    sqes_size: usize,

    sq_head_ptr: *const AtomicU32,
    sq_tail_ptr: *const AtomicU32,
    sq_mask: u32,
    sq_entries: u32,
    sq_array_ptr: *mut u32,

    cq_head_ptr: *const AtomicU32,
    cq_tail_ptr: *const AtomicU32,
    cq_mask: u32,
    cqes_ptr: *const IoUringCqe,

    local_sq_tail: u32,
    pending_submits: u32,
    in_flight_count: usize,

    // Pre-allocated fixed tables: zero heap allocations on submit/complete.
    slots: Box<[InFlightSlot]>,
    timespecs: Box<[UnsafeCell<KernelTimespec>]>,
    free_slots: Vec<u32>,
}

// SAFETY: `IoUringDriver` has unique ownership of its ring fd, mmap regions, and slots.
unsafe impl Send for IoUringDriver {}

impl IoUringDriver {
    /// Initializes a real Linux `io_uring` instance via `SYS_io_uring_setup` + `mmap`.
    pub fn new(entries: u32) -> io::Result<Self> {
        let req_entries = entries.clamp(2, 4096).next_power_of_two();
        let mut params = IoUringParams::default();

        let raw_fd = unsafe {
            syscall(
                SYS_IO_URING_SETUP,
                req_entries as c_uint,
                &mut params as *mut IoUringParams,
            )
        };
        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let ring_fd = unsafe { OwnedFd::from_raw_fd(raw_fd as i32) }?;

        let sq_entries = params.sq_entries;
        let cq_entries = params.cq_entries;

        let sq_ring_size = params.sq_off.array as usize + (sq_entries as usize) * size_of::<u32>();
        let cq_ring_size =
            params.cq_off.cqes as usize + (cq_entries as usize) * size_of::<IoUringCqe>();
        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        let map_sq_size = if single_mmap {
            sq_ring_size.max(cq_ring_size)
        } else {
            sq_ring_size
        };

        let map_failed = (!0usize) as *mut c_void;

        let sq_raw = unsafe {
            mmap(
                ptr::null_mut(),
                map_sq_size,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd.as_raw_fd(),
                IORING_OFF_SQ_RING,
            )
        };
        if sq_raw.is_null() || sq_raw == map_failed {
            return Err(io::Error::last_os_error());
        }
        let sq_ring_ptr = sq_raw.cast::<u8>();

        let cq_ring_ptr = if single_mmap {
            sq_ring_ptr
        } else {
            let cq_raw = unsafe {
                mmap(
                    ptr::null_mut(),
                    cq_ring_size,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd.as_raw_fd(),
                    IORING_OFF_CQ_RING,
                )
            };
            if cq_raw.is_null() || cq_raw == map_failed {
                let err = io::Error::last_os_error();
                unsafe {
                    munmap(sq_ring_ptr.cast::<c_void>(), map_sq_size);
                }
                return Err(err);
            }
            cq_raw.cast::<u8>()
        };

        let sqes_size = (sq_entries as usize) * size_of::<IoUringSqe>();
        let sqes_raw = unsafe {
            mmap(
                ptr::null_mut(),
                sqes_size,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE,
                ring_fd.as_raw_fd(),
                IORING_OFF_SQES,
            )
        };
        if sqes_raw.is_null() || sqes_raw == map_failed {
            let err = io::Error::last_os_error();
            unsafe {
                if !single_mmap {
                    munmap(cq_ring_ptr.cast::<c_void>(), cq_ring_size);
                }
                munmap(sq_ring_ptr.cast::<c_void>(), map_sq_size);
            }
            return Err(err);
        }
        let sqes_ptr = sqes_raw.cast::<IoUringSqe>();

        let sq_head_ptr = unsafe {
            sq_ring_ptr
                .add(params.sq_off.head as usize)
                .cast::<AtomicU32>()
        };
        let sq_tail_ptr = unsafe {
            sq_ring_ptr
                .add(params.sq_off.tail as usize)
                .cast::<AtomicU32>()
        };
        let sq_mask = unsafe {
            *(sq_ring_ptr
                .add(params.sq_off.ring_mask as usize)
                .cast::<u32>())
        };
        let sq_array_ptr = unsafe { sq_ring_ptr.add(params.sq_off.array as usize).cast::<u32>() };

        let cq_head_ptr = unsafe {
            cq_ring_ptr
                .add(params.cq_off.head as usize)
                .cast::<AtomicU32>()
        };
        let cq_tail_ptr = unsafe {
            cq_ring_ptr
                .add(params.cq_off.tail as usize)
                .cast::<AtomicU32>()
        };
        let cq_mask = unsafe {
            *(cq_ring_ptr
                .add(params.cq_off.ring_mask as usize)
                .cast::<u32>())
        };
        let cqes_ptr = unsafe {
            cq_ring_ptr
                .add(params.cq_off.cqes as usize)
                .cast::<IoUringCqe>()
        };

        let local_sq_tail = unsafe { (*sq_tail_ptr).load(Ordering::Relaxed) };

        let slot_cap = (cq_entries.max(sq_entries) as usize).max(64);
        let mut slots_vec = Vec::with_capacity(slot_cap);
        let mut free_slots = Vec::with_capacity(slot_cap);
        for i in 0..slot_cap {
            slots_vec.push(InFlightSlot {
                generation: 1,
                occupied: false,
                caller_user_data: 0,
                kind: OpKind::Nop,
                buf: None,
            });
            free_slots.push((slot_cap - 1 - i) as u32);
        }
        let timespecs: Box<[UnsafeCell<KernelTimespec>]> = (0..slot_cap)
            .map(|_| UnsafeCell::new(KernelTimespec::default()))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Ok(Self {
            ring_fd: Some(ring_fd),
            sq_ring_ptr,
            sq_ring_size: map_sq_size,
            cq_ring_ptr,
            cq_ring_size,
            single_mmap,
            sqes_ptr,
            sqes_size,
            sq_head_ptr,
            sq_tail_ptr,
            sq_mask,
            sq_entries,
            sq_array_ptr,
            cq_head_ptr,
            cq_tail_ptr,
            cq_mask,
            cqes_ptr,
            local_sq_tail,
            pending_submits: 0,
            in_flight_count: 0,
            slots: slots_vec.into_boxed_slice(),
            timespecs,
            free_slots,
        })
    }

    pub fn capacity(&self) -> u32 {
        self.sq_entries
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight_count
    }

    fn ready_cqes_count(&self) -> usize {
        let head = unsafe { (*self.cq_head_ptr).load(Ordering::Relaxed) };
        let tail = unsafe { (*self.cq_tail_ptr).load(Ordering::Acquire) };
        tail.wrapping_sub(head) as usize
    }

    fn flush_submissions(&mut self) -> io::Result<()> {
        let Some(ref ring_fd) = self.ring_fd else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "io_uring already closed",
            ));
        };
        while self.pending_submits > 0 {
            let rc = unsafe {
                syscall(
                    SYS_IO_URING_ENTER,
                    ring_fd.as_raw_fd() as c_uint,
                    self.pending_submits as c_uint,
                    0 as c_uint,
                    0 as c_uint,
                    ptr::null::<c_void>(),
                    0usize,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                return Err(err);
            }
            let submitted = (rc as u32).min(self.pending_submits);
            self.pending_submits -= submitted;
            if submitted == 0 {
                break;
            }
        }
        Ok(())
    }

    pub fn submit(&mut self, sqe_in: Sqe) -> io::Result<()> {
        // Ensure there is room in the SQ ring; flush queued SQEs if full.
        let sq_head = unsafe { (*self.sq_head_ptr).load(Ordering::Acquire) };
        if self.local_sq_tail.wrapping_sub(sq_head) >= self.sq_entries {
            self.flush_submissions()?;
            let sq_head_after = unsafe { (*self.sq_head_ptr).load(Ordering::Acquire) };
            if self.local_sq_tail.wrapping_sub(sq_head_after) >= self.sq_entries {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "io_uring submission queue is full",
                ));
            }
        }

        let Some(slot_idx) = self.free_slots.pop() else {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "io_uring in-flight slot table is full",
            ));
        };

        let idx_usize = slot_idx as usize;
        let gen = self.slots[idx_usize].generation;
        let ring_token = ((gen as u64) << 32) | (slot_idx as u64);

        let sq_idx = self.local_sq_tail & self.sq_mask;
        let raw_sqe = unsafe { &mut *self.sqes_ptr.add(sq_idx as usize) };
        *raw_sqe = IoUringSqe::default();
        raw_sqe.user_data = ring_token;

        let (kind, held_buf) = match sqe_in.op {
            IoOp::Nop => {
                raw_sqe.opcode = IORING_OP_NOP;
                raw_sqe.fd = -1;
                (OpKind::Nop, None)
            }
            IoOp::Read {
                fd,
                mut buf,
                offset,
            } => {
                let len = buf.capacity().min(u32::MAX as usize) as u32;
                raw_sqe.opcode = IORING_OP_READ;
                raw_sqe.fd = fd;
                raw_sqe.addr = buf.as_mut_ptr() as u64;
                raw_sqe.len = len;
                raw_sqe.off = offset.unwrap_or(u64::MAX);
                (OpKind::Read, Some(buf))
            }
            IoOp::Write { fd, buf, offset } => {
                let len = buf.len().min(u32::MAX as usize) as u32;
                raw_sqe.opcode = IORING_OP_WRITE;
                raw_sqe.fd = fd;
                raw_sqe.addr = buf.as_ptr() as u64;
                raw_sqe.len = len;
                raw_sqe.off = offset.unwrap_or(u64::MAX);
                (OpKind::Write, Some(buf))
            }
            IoOp::Accept { listener_fd } => {
                raw_sqe.opcode = IORING_OP_ACCEPT;
                raw_sqe.fd = listener_fd;
                raw_sqe.addr = 0;
                raw_sqe.off = 0;
                raw_sqe.rw_flags = (SOCK_NONBLOCK | SOCK_CLOEXEC) as u32;
                (OpKind::Accept, None)
            }
            IoOp::TimeoutMs { duration_ms } => {
                let ts_ptr = self.timespecs[idx_usize].get();
                unsafe {
                    *ts_ptr = KernelTimespec {
                        tv_sec: (duration_ms / 1000) as i64,
                        tv_nsec: ((duration_ms % 1000) * 1_000_000) as i64,
                    };
                }
                raw_sqe.opcode = IORING_OP_TIMEOUT;
                raw_sqe.fd = -1;
                raw_sqe.addr = ts_ptr as u64;
                raw_sqe.len = 1;
                raw_sqe.off = 0;
                raw_sqe.rw_flags = 0;
                (OpKind::TimeoutMs, None)
            }
            IoOp::PollReadable { fd } => {
                raw_sqe.opcode = IORING_OP_POLL_ADD;
                raw_sqe.fd = fd;
                raw_sqe.rw_flags = POLLIN;
                (OpKind::PollReadable, None)
            }
        };

        let slot = &mut self.slots[idx_usize];
        slot.occupied = true;
        slot.caller_user_data = sqe_in.user_data;
        slot.kind = kind;
        slot.buf = held_buf;

        unsafe {
            *self.sq_array_ptr.add(sq_idx as usize) = sq_idx;
            self.local_sq_tail = self.local_sq_tail.wrapping_add(1);
            (*self.sq_tail_ptr).store(self.local_sq_tail, Ordering::Release);
        }
        self.pending_submits += 1;
        self.in_flight_count += 1;
        Ok(())
    }

    pub fn submit_and_wait(&mut self, min_complete: usize) -> io::Result<usize> {
        let Some(ref ring_fd) = self.ring_fd else {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "io_uring already closed",
            ));
        };

        let target = min_complete.min(self.in_flight_count);
        loop {
            let ready = self.ready_cqes_count();
            if self.pending_submits == 0 && (target == 0 || ready >= target) {
                return Ok(ready);
            }
            let want = target.saturating_sub(ready) as u32;
            let flags = if want > 0 { IORING_ENTER_GETEVENTS } else { 0 };
            let rc = unsafe {
                syscall(
                    SYS_IO_URING_ENTER,
                    ring_fd.as_raw_fd() as c_uint,
                    self.pending_submits as c_uint,
                    want as c_uint,
                    flags as c_uint,
                    ptr::null::<c_void>(),
                    0usize,
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                return Err(err);
            }
            let submitted = (rc as u32).min(self.pending_submits);
            self.pending_submits -= submitted;

            let ready_after = self.ready_cqes_count();
            if self.pending_submits == 0 && (target == 0 || ready_after >= target) {
                return Ok(ready_after);
            }
        }
    }

    pub fn drain_cqes(&mut self, out: &mut Vec<Cqe>) -> usize {
        let mut head = unsafe { (*self.cq_head_ptr).load(Ordering::Relaxed) };
        let tail = unsafe { (*self.cq_tail_ptr).load(Ordering::Acquire) };
        let mut count = 0;

        while head != tail {
            let raw = unsafe { *self.cqes_ptr.add((head & self.cq_mask) as usize) };
            head = head.wrapping_add(1);

            let slot_idx = (raw.user_data & 0xFFFF_FFFF) as usize;
            let gen = (raw.user_data >> 32) as u32;
            if slot_idx < self.slots.len()
                && self.slots[slot_idx].occupied
                && self.slots[slot_idx].generation == gen
            {
                let slot = &mut self.slots[slot_idx];
                slot.occupied = false;
                slot.generation = slot.generation.wrapping_add(1).max(1);
                let caller_user_data = slot.caller_user_data;
                let kind = slot.kind;
                let mut buf = slot.buf.take();
                self.free_slots.push(slot_idx as u32);
                self.in_flight_count = self.in_flight_count.saturating_sub(1);

                let mut res = raw.res;
                let mut accepted_fd = None;

                match kind {
                    OpKind::Read => {
                        if res >= 0 {
                            if let Some(ref mut b) = buf {
                                let n = (res as usize).min(b.capacity());
                                b.set_len(n);
                            }
                        }
                    }
                    OpKind::Accept => {
                        if res >= 0 {
                            set_tcp_nodelay(res);
                            accepted_fd = unsafe { OwnedFd::from_raw_fd(res) }.ok();
                        }
                    }
                    OpKind::TimeoutMs => {
                        // Linux `IORING_OP_TIMEOUT` completes with `-ETIME` on normal expiration.
                        if res == -ETIME {
                            res = 0;
                        }
                    }
                    OpKind::Nop | OpKind::Write | OpKind::PollReadable => {}
                }

                out.push(Cqe {
                    user_data: caller_user_data,
                    res,
                    buf,
                    accepted_fd,
                });
                count += 1;
            }
        }

        if count > 0 {
            unsafe {
                (*self.cq_head_ptr).store(head, Ordering::Release);
            }
        }
        count
    }
}

impl Drop for IoUringDriver {
    fn drop(&mut self) {
        // Close ring fd FIRST so the kernel cancels any in-flight references to our
        // `OwnedBuf` and `KernelTimespec` allocations before they are freed.
        self.ring_fd.take();

        unsafe {
            if !self.sqes_ptr.is_null() && self.sqes_size > 0 {
                munmap(self.sqes_ptr.cast::<c_void>(), self.sqes_size);
                self.sqes_ptr = ptr::null_mut();
            }
            if !self.single_mmap && !self.cq_ring_ptr.is_null() && self.cq_ring_size > 0 {
                munmap(self.cq_ring_ptr.cast::<c_void>(), self.cq_ring_size);
                self.cq_ring_ptr = ptr::null_mut();
            }
            if !self.sq_ring_ptr.is_null() && self.sq_ring_size > 0 {
                munmap(self.sq_ring_ptr.cast::<c_void>(), self.sq_ring_size);
                self.sq_ring_ptr = ptr::null_mut();
            }
        }
    }
}

// =============================================================================
// Linux `epoll` Completion-Ring Fallback Driver
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct EpollEvent {
    events: u32,
    data: u64,
}

#[cfg(not(target_arch = "x86_64"))]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EpollEvent {
    events: u32,
    data: u64,
}

#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(size_of::<EpollEvent>() == 12);
};

enum PendingEpollOp {
    Read {
        fd: i32,
        buf: OwnedBuf,
        offset: Option<u64>,
    },
    Write {
        fd: i32,
        buf: OwnedBuf,
        offset: Option<u64>,
    },
    Accept {
        listener_fd: i32,
    },
    PollReadable {
        fd: i32,
    },
}

impl PendingEpollOp {
    fn fd(&self) -> i32 {
        match self {
            Self::Read { fd, .. } | Self::Write { fd, .. } | Self::PollReadable { fd } => *fd,
            Self::Accept { listener_fd } => *listener_fd,
        }
    }

    fn interest(&self) -> u32 {
        match self {
            Self::Read { .. } | Self::Accept { .. } | Self::PollReadable { .. } => EPOLLIN,
            Self::Write { .. } => EPOLLOUT,
        }
    }
}

struct PendingEntry {
    user_data: u64,
    op: PendingEpollOp,
}

struct PendingTimer {
    deadline_ns: u64,
    user_data: u64,
}

/// Linux `epoll` completion-ring fallback exposing identical zero-copy `OwnedBuf` SQE/CQE semantics.
pub struct EpollDriver {
    epfd: OwnedFd,
    capacity: u32,
    next_token: u64,
    pending: HashMap<u64, PendingEntry>,
    fd_tokens: HashMap<i32, Vec<u64>>,
    fd_registered_mask: HashMap<i32, u32>,
    timers: Vec<PendingTimer>,
    ready_cqes: VecDeque<Cqe>,
    event_buf: Vec<EpollEvent>,
}

impl EpollDriver {
    /// Creates a new `epoll`-backed completion-ring reactor.
    pub fn new(entries: u32) -> io::Result<Self> {
        let raw = unsafe { epoll_create1(EPOLL_CLOEXEC) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        let epfd = unsafe { OwnedFd::from_raw_fd(raw) }?;
        let cap = entries.clamp(2, 4096);
        Ok(Self {
            epfd,
            capacity: cap,
            next_token: 1,
            pending: HashMap::with_capacity(cap as usize),
            fd_tokens: HashMap::new(),
            fd_registered_mask: HashMap::new(),
            timers: Vec::new(),
            ready_cqes: VecDeque::with_capacity(cap as usize),
            event_buf: vec![EpollEvent::default(); cap.min(128) as usize],
        })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn in_flight(&self) -> usize {
        self.pending.len() + self.timers.len() + self.ready_cqes.len()
    }

    fn update_fd_interest(&mut self, fd: i32) -> io::Result<()> {
        let mut desired: u32 = 0;
        if let Some(toks) = self.fd_tokens.get(&fd) {
            for tok in toks {
                if let Some(entry) = self.pending.get(tok) {
                    desired |= entry.op.interest();
                }
            }
        }
        let current = self.fd_registered_mask.get(&fd).copied();
        match (current, desired) {
            (None, 0) => Ok(()),
            (None, mask) => {
                let mut ev = EpollEvent {
                    events: mask,
                    data: fd as u64,
                };
                if unsafe { epoll_ctl(self.epfd.as_raw_fd(), EPOLL_CTL_ADD, fd, &mut ev) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                self.fd_registered_mask.insert(fd, mask);
                Ok(())
            }
            (Some(_), 0) => {
                unsafe {
                    epoll_ctl(self.epfd.as_raw_fd(), EPOLL_CTL_DEL, fd, ptr::null_mut());
                }
                self.fd_registered_mask.remove(&fd);
                self.fd_tokens.remove(&fd);
                Ok(())
            }
            (Some(prev), mask) if prev == mask => Ok(()),
            (Some(_), mask) => {
                let mut ev = EpollEvent {
                    events: mask,
                    data: fd as u64,
                };
                if unsafe { epoll_ctl(self.epfd.as_raw_fd(), EPOLL_CTL_MOD, fd, &mut ev) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                self.fd_registered_mask.insert(fd, mask);
                Ok(())
            }
        }
    }

    fn park_op(&mut self, user_data: u64, op: PendingEpollOp) -> io::Result<()> {
        let fd = op.fd();
        let tok = self.next_token;
        self.next_token += 1;
        self.pending.insert(tok, PendingEntry { user_data, op });
        self.fd_tokens.entry(fd).or_default().push(tok);
        if let Err(err) = self.update_fd_interest(fd) {
            // Roll back on failure (e.g. EPERM on regular file for PollReadable).
            let removed = self.pending.remove(&tok);
            if let Some(list) = self.fd_tokens.get_mut(&fd) {
                list.retain(|&t| t != tok);
                if list.is_empty() {
                    self.fd_tokens.remove(&fd);
                }
            }
            if err.raw_os_error() == Some(EPERM) {
                if let Some(PendingEntry {
                    user_data,
                    op: PendingEpollOp::PollReadable { .. },
                }) = removed
                {
                    self.ready_cqes.push_back(Cqe {
                        user_data,
                        res: POLLIN as i32,
                        buf: None,
                        accepted_fd: None,
                    });
                    return Ok(());
                }
            }
            return Err(err);
        }
        Ok(())
    }

    fn try_execute_read(fd: i32, mut buf: OwnedBuf, offset: Option<u64>) -> Result<Cqe, OwnedBuf> {
        let res = match offset {
            Some(off) => pread_fd(fd, buf.as_full_mut_slice(), off),
            None => read_fd(fd, buf.as_full_mut_slice()),
        };
        match res {
            Ok(n) => {
                buf.set_len(n);
                Ok(Cqe {
                    user_data: 0,
                    res: n as i32,
                    buf: Some(buf),
                    accepted_fd: None,
                })
            }
            Err(e) if e.raw_os_error() == Some(EAGAIN) || e.kind() == io::ErrorKind::WouldBlock => {
                Err(buf)
            }
            Err(e) => Ok(Cqe {
                user_data: 0,
                res: -e.raw_os_error().unwrap_or(libc_eio()),
                buf: Some(buf),
                accepted_fd: None,
            }),
        }
    }

    fn try_execute_write(fd: i32, buf: OwnedBuf, offset: Option<u64>) -> Result<Cqe, OwnedBuf> {
        let res = match offset {
            Some(off) => pwrite_fd(fd, buf.as_slice(), off),
            None => write_fd(fd, buf.as_slice()),
        };
        match res {
            Ok(n) => Ok(Cqe {
                user_data: 0,
                res: n as i32,
                buf: Some(buf),
                accepted_fd: None,
            }),
            Err(e) if e.raw_os_error() == Some(EAGAIN) || e.kind() == io::ErrorKind::WouldBlock => {
                Err(buf)
            }
            Err(e) => Ok(Cqe {
                user_data: 0,
                res: -e.raw_os_error().unwrap_or(libc_eio()),
                buf: Some(buf),
                accepted_fd: None,
            }),
        }
    }

    pub fn submit(&mut self, sqe: Sqe) -> io::Result<()> {
        match sqe.op {
            IoOp::Nop => {
                self.ready_cqes.push_back(Cqe {
                    user_data: sqe.user_data,
                    res: 0,
                    buf: None,
                    accepted_fd: None,
                });
                Ok(())
            }
            IoOp::TimeoutMs { duration_ms } => {
                if duration_ms == 0 {
                    self.ready_cqes.push_back(Cqe {
                        user_data: sqe.user_data,
                        res: 0,
                        buf: None,
                        accepted_fd: None,
                    });
                } else {
                    let deadline_ns =
                        clock_monotonic_ns().saturating_add(duration_ms.saturating_mul(1_000_000));
                    self.timers.push(PendingTimer {
                        deadline_ns,
                        user_data: sqe.user_data,
                    });
                }
                Ok(())
            }
            IoOp::Read { fd, buf, offset } => match Self::try_execute_read(fd, buf, offset) {
                Ok(mut cqe) => {
                    cqe.user_data = sqe.user_data;
                    self.ready_cqes.push_back(cqe);
                    Ok(())
                }
                Err(buf) => self.park_op(sqe.user_data, PendingEpollOp::Read { fd, buf, offset }),
            },
            IoOp::Write { fd, buf, offset } => match Self::try_execute_write(fd, buf, offset) {
                Ok(mut cqe) => {
                    cqe.user_data = sqe.user_data;
                    self.ready_cqes.push_back(cqe);
                    Ok(())
                }
                Err(buf) => self.park_op(sqe.user_data, PendingEpollOp::Write { fd, buf, offset }),
            },
            IoOp::Accept { listener_fd } => match tcp_accept_nonblock(listener_fd) {
                Ok(Some(conn)) => {
                    let raw = conn.as_raw_fd();
                    self.ready_cqes.push_back(Cqe {
                        user_data: sqe.user_data,
                        res: raw,
                        buf: None,
                        accepted_fd: Some(conn),
                    });
                    Ok(())
                }
                Ok(None) => self.park_op(sqe.user_data, PendingEpollOp::Accept { listener_fd }),
                Err(e) => {
                    self.ready_cqes.push_back(Cqe {
                        user_data: sqe.user_data,
                        res: -e.raw_os_error().unwrap_or(libc_eio()),
                        buf: None,
                        accepted_fd: None,
                    });
                    Ok(())
                }
            },
            IoOp::PollReadable { fd } => {
                self.park_op(sqe.user_data, PendingEpollOp::PollReadable { fd })
            }
        }
    }

    fn harvest_expired_timers(&mut self) {
        if self.timers.is_empty() {
            return;
        }
        let now = clock_monotonic_ns();
        let mut i = 0;
        while i < self.timers.len() {
            if now >= self.timers[i].deadline_ns {
                let t = self.timers.swap_remove(i);
                self.ready_cqes.push_back(Cqe {
                    user_data: t.user_data,
                    res: 0,
                    buf: None,
                    accepted_fd: None,
                });
            } else {
                i += 1;
            }
        }
    }

    fn process_fd_readiness(&mut self, fd: i32, revents: u32) {
        let Some(tokens) = self.fd_tokens.remove(&fd) else {
            return;
        };
        let readable = (revents & (EPOLLIN | EPOLLERR | EPOLLHUP)) != 0;
        let writable = (revents & (EPOLLOUT | EPOLLERR | EPOLLHUP)) != 0;
        let mut remaining = Vec::new();

        for tok in tokens {
            let Some(entry) = self.pending.remove(&tok) else {
                continue;
            };
            match entry.op {
                PendingEpollOp::Read { fd, buf, offset } if readable => {
                    match Self::try_execute_read(fd, buf, offset) {
                        Ok(mut cqe) => {
                            cqe.user_data = entry.user_data;
                            self.ready_cqes.push_back(cqe);
                        }
                        Err(buf) => {
                            self.pending.insert(
                                tok,
                                PendingEntry {
                                    user_data: entry.user_data,
                                    op: PendingEpollOp::Read { fd, buf, offset },
                                },
                            );
                            remaining.push(tok);
                        }
                    }
                }
                PendingEpollOp::Write { fd, buf, offset } if writable => {
                    match Self::try_execute_write(fd, buf, offset) {
                        Ok(mut cqe) => {
                            cqe.user_data = entry.user_data;
                            self.ready_cqes.push_back(cqe);
                        }
                        Err(buf) => {
                            self.pending.insert(
                                tok,
                                PendingEntry {
                                    user_data: entry.user_data,
                                    op: PendingEpollOp::Write { fd, buf, offset },
                                },
                            );
                            remaining.push(tok);
                        }
                    }
                }
                PendingEpollOp::Accept { listener_fd } if readable => {
                    match tcp_accept_nonblock(listener_fd) {
                        Ok(Some(conn)) => {
                            let raw = conn.as_raw_fd();
                            self.ready_cqes.push_back(Cqe {
                                user_data: entry.user_data,
                                res: raw,
                                buf: None,
                                accepted_fd: Some(conn),
                            });
                        }
                        Ok(None) => {
                            self.pending.insert(
                                tok,
                                PendingEntry {
                                    user_data: entry.user_data,
                                    op: PendingEpollOp::Accept { listener_fd },
                                },
                            );
                            remaining.push(tok);
                        }
                        Err(e) => {
                            self.ready_cqes.push_back(Cqe {
                                user_data: entry.user_data,
                                res: -e.raw_os_error().unwrap_or(libc_eio()),
                                buf: None,
                                accepted_fd: None,
                            });
                        }
                    }
                }
                PendingEpollOp::PollReadable { .. } if readable => {
                    self.ready_cqes.push_back(Cqe {
                        user_data: entry.user_data,
                        res: (revents & (EPOLLIN | EPOLLERR | EPOLLHUP)) as i32,
                        buf: None,
                        accepted_fd: None,
                    });
                }
                other => {
                    self.pending.insert(
                        tok,
                        PendingEntry {
                            user_data: entry.user_data,
                            op: other,
                        },
                    );
                    remaining.push(tok);
                }
            }
        }

        if !remaining.is_empty() {
            self.fd_tokens.insert(fd, remaining);
        }
        let _ = self.update_fd_interest(fd);
    }

    pub fn submit_and_wait(&mut self, min_complete: usize) -> io::Result<usize> {
        let mut polled_once = false;
        loop {
            self.harvest_expired_timers();
            if min_complete > 0 && self.ready_cqes.len() >= min_complete {
                return Ok(self.ready_cqes.len());
            }
            if min_complete == 0 && polled_once {
                return Ok(self.ready_cqes.len());
            }
            if self.pending.is_empty() && self.timers.is_empty() {
                return Ok(self.ready_cqes.len());
            }

            let timeout_ms: c_int = if min_complete == 0 {
                0
            } else if !self.timers.is_empty() {
                let now = clock_monotonic_ns();
                let next_deadline = self
                    .timers
                    .iter()
                    .map(|t| t.deadline_ns)
                    .min()
                    .unwrap_or(now);
                let rem_ns = next_deadline.saturating_sub(now);
                if rem_ns == 0 {
                    0
                } else {
                    let ms = rem_ns.div_ceil(1_000_000);
                    ms.clamp(1, i32::MAX as u64) as c_int
                }
            } else {
                -1
            };

            let n = unsafe {
                epoll_wait(
                    self.epfd.as_raw_fd(),
                    self.event_buf.as_mut_ptr(),
                    self.event_buf.len() as c_int,
                    timeout_ms,
                )
            };
            polled_once = true;
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                return Err(err);
            }
            for i in 0..(n as usize) {
                let ev = self.event_buf[i];
                let fd = { ev.data } as i32;
                let revents = { ev.events };
                self.process_fd_readiness(fd, revents);
            }
        }
    }

    pub fn drain_cqes(&mut self, out: &mut Vec<Cqe>) -> usize {
        let mut count = 0;
        while let Some(cqe) = self.ready_cqes.pop_front() {
            out.push(cqe);
            count += 1;
        }
        count
    }
}

fn libc_eio() -> i32 {
    5
}
