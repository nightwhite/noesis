//! macOS / BSD `kqueue` / `kevent` completion-ring driver and cross-platform event contract.
//!
//! - Portable `KqueueFilter`, `KeventSpec`, `KqueueEvent`, and `translate_op_to_kevent` /
//!   `translate_kevent_to_cqe_result` compile on **all** targets (including Linux) so the
//!   SQE <-> `kevent` translation contract is verified in cross-platform unit tests.
//! - Native [`KqueueDriver`] binds `kqueue()` and `kevent()` via `extern "C"` on macOS
//!   and BSD targets and implements the exact same zero-copy [`OwnedBuf`] completion-ring
//!   contract as the Linux `io_uring` / `epoll` drivers.

use crate::io_pal::ring::IoOp;

/// Standard BSD / macOS `kqueue` filter identifiers (`EVFILT_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i16)]
pub enum KqueueFilter {
    /// Readiness for read / accept (`EVFILT_READ`).
    Read = -1,
    /// Readiness for write (`EVFILT_WRITE`).
    Write = -2,
    /// Relative millisecond timer (`EVFILT_TIMER`).
    Timer = -7,
}

/// Standard BSD / macOS `kevent` action and status flags (`EV_*`).
pub mod kqueue_flags {
    pub const EV_ADD: u16 = 0x0001;
    pub const EV_DELETE: u16 = 0x0002;
    pub const EV_ENABLE: u16 = 0x0004;
    pub const EV_ONESHOT: u16 = 0x0010;
    pub const EV_CLEAR: u16 = 0x0020;
    pub const EV_ERROR: u16 = 0x4000;
    pub const EV_EOF: u16 = 0x8000;
}

/// ABI-accurate representation of macOS/BSD `struct kevent` (64-bit platforms).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KqueueEvent {
    pub ident: usize,
    pub filter: i16,
    pub flags: u16,
    pub fflags: u32,
    pub data: isize,
    pub udata: usize,
}

/// Portable translated `kevent` registration descriptor for a submission operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeventPlan {
    /// Operation completes immediately in user-space without registering a `kevent` (`Nop`).
    ImmediateZero,
    /// Operation registers a one-shot `kevent` filter in the kernel queue.
    Register(KqueueEvent),
}

/// Translates a high-level [`IoOp`] and internal `token` into the corresponding
/// macOS/BSD `kevent` registration plan.
pub fn translate_op_to_kevent(op: &IoOp, token: usize) -> KeventPlan {
    use kqueue_flags::{EV_ADD, EV_ENABLE, EV_ONESHOT};
    let oneshot = EV_ADD | EV_ENABLE | EV_ONESHOT;

    match op {
        IoOp::Nop => KeventPlan::ImmediateZero,
        IoOp::Read { fd, .. } => KeventPlan::Register(KqueueEvent {
            ident: *fd as usize,
            filter: KqueueFilter::Read as i16,
            flags: oneshot,
            fflags: 0,
            data: 0,
            udata: token,
        }),
        IoOp::Write { fd, .. } => KeventPlan::Register(KqueueEvent {
            ident: *fd as usize,
            filter: KqueueFilter::Write as i16,
            flags: oneshot,
            fflags: 0,
            data: 0,
            udata: token,
        }),
        IoOp::Accept { listener_fd } => KeventPlan::Register(KqueueEvent {
            ident: *listener_fd as usize,
            filter: KqueueFilter::Read as i16,
            flags: oneshot,
            fflags: 0,
            data: 0,
            udata: token,
        }),
        IoOp::TimeoutMs { duration_ms } => {
            if *duration_ms == 0 {
                KeventPlan::ImmediateZero
            } else {
                KeventPlan::Register(KqueueEvent {
                    ident: token,
                    filter: KqueueFilter::Timer as i16,
                    flags: oneshot,
                    fflags: 0,
                    data: *duration_ms as isize,
                    udata: token,
                })
            }
        }
        IoOp::PollReadable { fd } => KeventPlan::Register(KqueueEvent {
            ident: *fd as usize,
            filter: KqueueFilter::Read as i16,
            flags: oneshot,
            fflags: 0,
            data: 0,
            udata: token,
        }),
    }
}

/// Decodes a completed [`KqueueEvent`] into a normalized completion-ring status:
/// - `Ok(0)` for normal `EVFILT_TIMER` expiration
/// - `Ok(1)` for readable readiness (`EVFILT_READ` / `EV_EOF`)
/// - `Ok(data)` for writable/byte hint
/// - `Err(errno)` when `EV_ERROR` is set
pub fn translate_kevent_to_cqe_result(ev: &KqueueEvent) -> Result<i32, i32> {
    if (ev.flags & kqueue_flags::EV_ERROR) != 0 {
        let errno = if ev.data > 0 { ev.data as i32 } else { 5 };
        return Err(errno);
    }
    if ev.filter == KqueueFilter::Timer as i16 {
        return Ok(0);
    }
    if ev.filter == KqueueFilter::Read as i16 {
        return Ok(if (ev.flags & kqueue_flags::EV_EOF) != 0 {
            0x0011 // POLLIN | POLLHUP parity
        } else {
            0x0001 // POLLIN parity
        });
    }
    if ev.filter == KqueueFilter::Write as i16 {
        return Ok(0x0004); // POLLOUT parity
    }
    Ok(ev.data.clamp(0, i32::MAX as isize) as i32)
}

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
))]
mod native {
    use std::collections::{HashMap, VecDeque};
    use std::ffi::c_int;
    use std::io;
    use std::ptr;

    use crate::io_pal::kqueue::{
        kqueue_flags, translate_kevent_to_cqe_result, translate_op_to_kevent, KeventPlan,
        KqueueEvent,
    };
    use crate::io_pal::os::{
        pread_fd, pwrite_fd, read_fd, set_cloexec, tcp_accept_nonblock, write_fd, OwnedFd, EAGAIN,
        EINTR,
    };
    use crate::io_pal::owned_buf::OwnedBuf;
    use crate::io_pal::ring::{Cqe, IoOp, Sqe};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    unsafe extern "C" {
        fn kqueue() -> c_int;
        fn kevent(
            kq: c_int,
            changelist: *const KqueueEvent,
            nchanges: c_int,
            eventlist: *mut KqueueEvent,
            nevents: c_int,
            timeout: *const Timespec,
        ) -> c_int;
    }

    enum PendingKqOp {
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
        Timeout,
        PollReadable,
    }

    struct PendingKqEntry {
        user_data: u64,
        op: PendingKqOp,
    }

    /// Native macOS / BSD `kqueue` completion-ring driver.
    pub struct KqueueDriver {
        kq: OwnedFd,
        capacity: u32,
        next_token: usize,
        pending: HashMap<usize, PendingKqEntry>,
        changes: Vec<KqueueEvent>,
        events: Vec<KqueueEvent>,
        ready_cqes: VecDeque<Cqe>,
    }

    impl KqueueDriver {
        pub fn new(entries: u32) -> io::Result<Self> {
            let raw = unsafe { kqueue() };
            if raw < 0 {
                return Err(io::Error::last_os_error());
            }
            let kq = unsafe { OwnedFd::from_raw_fd(raw) }?;
            let _ = set_cloexec(kq.as_raw_fd());
            let cap = entries.clamp(2, 4096);
            Ok(Self {
                kq,
                capacity: cap,
                next_token: 1,
                pending: HashMap::with_capacity(cap as usize),
                changes: Vec::with_capacity(cap as usize),
                events: vec![KqueueEvent::default(); cap.min(128) as usize],
                ready_cqes: VecDeque::with_capacity(cap as usize),
            })
        }

        pub fn capacity(&self) -> u32 {
            self.capacity
        }

        pub fn in_flight(&self) -> usize {
            self.pending.len() + self.ready_cqes.len()
        }

        fn register_pending(
            &mut self,
            user_data: u64,
            ev: KqueueEvent,
            op: PendingKqOp,
            token: usize,
        ) {
            self.pending.insert(token, PendingKqEntry { user_data, op });
            self.changes.push(ev);
        }

        pub fn submit(&mut self, sqe: Sqe) -> io::Result<()> {
            let token = self.next_token;
            self.next_token = self.next_token.wrapping_add(1).max(1);
            let plan = translate_op_to_kevent(&sqe.op, token);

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
                IoOp::Read {
                    fd,
                    mut buf,
                    offset,
                } => {
                    let res = match offset {
                        Some(off) => pread_fd(fd, buf.as_full_mut_slice(), off),
                        None => read_fd(fd, buf.as_full_mut_slice()),
                    };
                    match res {
                        Ok(n) => {
                            buf.set_len(n);
                            self.ready_cqes.push_back(Cqe {
                                user_data: sqe.user_data,
                                res: n as i32,
                                buf: Some(buf),
                                accepted_fd: None,
                            });
                            Ok(())
                        }
                        Err(e)
                            if e.raw_os_error() == Some(EAGAIN)
                                || e.kind() == io::ErrorKind::WouldBlock =>
                        {
                            if let KeventPlan::Register(ev) = plan {
                                self.register_pending(
                                    sqe.user_data,
                                    ev,
                                    PendingKqOp::Read { fd, buf, offset },
                                    token,
                                );
                            }
                            Ok(())
                        }
                        Err(e) => {
                            self.ready_cqes.push_back(Cqe {
                                user_data: sqe.user_data,
                                res: -e.raw_os_error().unwrap_or(5),
                                buf: Some(buf),
                                accepted_fd: None,
                            });
                            Ok(())
                        }
                    }
                }
                IoOp::Write { fd, buf, offset } => {
                    let res = match offset {
                        Some(off) => pwrite_fd(fd, buf.as_slice(), off),
                        None => write_fd(fd, buf.as_slice()),
                    };
                    match res {
                        Ok(n) => {
                            self.ready_cqes.push_back(Cqe {
                                user_data: sqe.user_data,
                                res: n as i32,
                                buf: Some(buf),
                                accepted_fd: None,
                            });
                            Ok(())
                        }
                        Err(e)
                            if e.raw_os_error() == Some(EAGAIN)
                                || e.kind() == io::ErrorKind::WouldBlock =>
                        {
                            if let KeventPlan::Register(ev) = plan {
                                self.register_pending(
                                    sqe.user_data,
                                    ev,
                                    PendingKqOp::Write { fd, buf, offset },
                                    token,
                                );
                            }
                            Ok(())
                        }
                        Err(e) => {
                            self.ready_cqes.push_back(Cqe {
                                user_data: sqe.user_data,
                                res: -e.raw_os_error().unwrap_or(5),
                                buf: Some(buf),
                                accepted_fd: None,
                            });
                            Ok(())
                        }
                    }
                }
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
                    Ok(None) => {
                        if let KeventPlan::Register(ev) = plan {
                            self.register_pending(
                                sqe.user_data,
                                ev,
                                PendingKqOp::Accept { listener_fd },
                                token,
                            );
                        }
                        Ok(())
                    }
                    Err(e) => {
                        self.ready_cqes.push_back(Cqe {
                            user_data: sqe.user_data,
                            res: -e.raw_os_error().unwrap_or(5),
                            buf: None,
                            accepted_fd: None,
                        });
                        Ok(())
                    }
                },
                IoOp::TimeoutMs { .. } => {
                    match plan {
                        KeventPlan::ImmediateZero => {
                            self.ready_cqes.push_back(Cqe {
                                user_data: sqe.user_data,
                                res: 0,
                                buf: None,
                                accepted_fd: None,
                            });
                        }
                        KeventPlan::Register(ev) => {
                            self.register_pending(sqe.user_data, ev, PendingKqOp::Timeout, token);
                        }
                    }
                    Ok(())
                }
                IoOp::PollReadable { .. } => {
                    if let KeventPlan::Register(ev) = plan {
                        self.register_pending(sqe.user_data, ev, PendingKqOp::PollReadable, token);
                    }
                    Ok(())
                }
            }
        }

        pub fn submit_and_wait(&mut self, min_complete: usize) -> io::Result<usize> {
            let zero_ts = Timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            let mut polled = false;
            loop {
                if min_complete > 0
                    && self.ready_cqes.len() >= min_complete
                    && self.changes.is_empty()
                {
                    return Ok(self.ready_cqes.len());
                }
                if min_complete == 0 && polled && self.changes.is_empty() {
                    return Ok(self.ready_cqes.len());
                }
                if self.pending.is_empty() && self.changes.is_empty() {
                    return Ok(self.ready_cqes.len());
                }

                let timeout_ptr = if min_complete == 0 || self.ready_cqes.len() >= min_complete {
                    &zero_ts as *const Timespec
                } else {
                    ptr::null()
                };

                let n = unsafe {
                    kevent(
                        self.kq.as_raw_fd(),
                        self.changes.as_ptr(),
                        self.changes.len() as c_int,
                        self.events.as_mut_ptr(),
                        self.events.len() as c_int,
                        timeout_ptr,
                    )
                };
                if n < 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return Err(err);
                }
                self.changes.clear();
                polled = true;

                for i in 0..(n as usize) {
                    let ev = self.events[i];
                    let tok = ev.udata;
                    let Some(entry) = self.pending.remove(&tok) else {
                        continue;
                    };
                    if (ev.flags & kqueue_flags::EV_ERROR) != 0 {
                        let errno = translate_kevent_to_cqe_result(&ev).unwrap_err();
                        let buf = match entry.op {
                            PendingKqOp::Read { buf, .. } | PendingKqOp::Write { buf, .. } => {
                                Some(buf)
                            }
                            _ => None,
                        };
                        self.ready_cqes.push_back(Cqe {
                            user_data: entry.user_data,
                            res: -errno,
                            buf,
                            accepted_fd: None,
                        });
                        continue;
                    }
                    match entry.op {
                        PendingKqOp::Read {
                            fd,
                            mut buf,
                            offset,
                        } => {
                            let res = match offset {
                                Some(off) => pread_fd(fd, buf.as_full_mut_slice(), off),
                                None => read_fd(fd, buf.as_full_mut_slice()),
                            };
                            match res {
                                Ok(bytes) => {
                                    buf.set_len(bytes);
                                    self.ready_cqes.push_back(Cqe {
                                        user_data: entry.user_data,
                                        res: bytes as i32,
                                        buf: Some(buf),
                                        accepted_fd: None,
                                    });
                                }
                                Err(e)
                                    if e.raw_os_error() == Some(EAGAIN)
                                        || e.kind() == io::ErrorKind::WouldBlock =>
                                {
                                    let re = KqueueEvent {
                                        ident: fd as usize,
                                        filter: ev.filter,
                                        flags: kqueue_flags::EV_ADD
                                            | kqueue_flags::EV_ENABLE
                                            | kqueue_flags::EV_ONESHOT,
                                        fflags: 0,
                                        data: 0,
                                        udata: tok,
                                    };
                                    self.register_pending(
                                        entry.user_data,
                                        re,
                                        PendingKqOp::Read { fd, buf, offset },
                                        tok,
                                    );
                                }
                                Err(e) => {
                                    self.ready_cqes.push_back(Cqe {
                                        user_data: entry.user_data,
                                        res: -e.raw_os_error().unwrap_or(5),
                                        buf: Some(buf),
                                        accepted_fd: None,
                                    });
                                }
                            }
                        }
                        PendingKqOp::Write { fd, buf, offset } => {
                            let res = match offset {
                                Some(off) => pwrite_fd(fd, buf.as_slice(), off),
                                None => write_fd(fd, buf.as_slice()),
                            };
                            match res {
                                Ok(bytes) => {
                                    self.ready_cqes.push_back(Cqe {
                                        user_data: entry.user_data,
                                        res: bytes as i32,
                                        buf: Some(buf),
                                        accepted_fd: None,
                                    });
                                }
                                Err(e)
                                    if e.raw_os_error() == Some(EAGAIN)
                                        || e.kind() == io::ErrorKind::WouldBlock =>
                                {
                                    let re = KqueueEvent {
                                        ident: fd as usize,
                                        filter: ev.filter,
                                        flags: kqueue_flags::EV_ADD
                                            | kqueue_flags::EV_ENABLE
                                            | kqueue_flags::EV_ONESHOT,
                                        fflags: 0,
                                        data: 0,
                                        udata: tok,
                                    };
                                    self.register_pending(
                                        entry.user_data,
                                        re,
                                        PendingKqOp::Write { fd, buf, offset },
                                        tok,
                                    );
                                }
                                Err(e) => {
                                    self.ready_cqes.push_back(Cqe {
                                        user_data: entry.user_data,
                                        res: -e.raw_os_error().unwrap_or(5),
                                        buf: Some(buf),
                                        accepted_fd: None,
                                    });
                                }
                            }
                        }
                        PendingKqOp::Accept { listener_fd } => {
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
                                    let re = KqueueEvent {
                                        ident: listener_fd as usize,
                                        filter: ev.filter,
                                        flags: kqueue_flags::EV_ADD
                                            | kqueue_flags::EV_ENABLE
                                            | kqueue_flags::EV_ONESHOT,
                                        fflags: 0,
                                        data: 0,
                                        udata: tok,
                                    };
                                    self.register_pending(
                                        entry.user_data,
                                        re,
                                        PendingKqOp::Accept { listener_fd },
                                        tok,
                                    );
                                }
                                Err(e) => {
                                    self.ready_cqes.push_back(Cqe {
                                        user_data: entry.user_data,
                                        res: -e.raw_os_error().unwrap_or(5),
                                        buf: None,
                                        accepted_fd: None,
                                    });
                                }
                            }
                        }
                        PendingKqOp::Timeout => {
                            self.ready_cqes.push_back(Cqe {
                                user_data: entry.user_data,
                                res: 0,
                                buf: None,
                                accepted_fd: None,
                            });
                        }
                        PendingKqOp::PollReadable => {
                            let res = translate_kevent_to_cqe_result(&ev).unwrap_or(0x0001);
                            self.ready_cqes.push_back(Cqe {
                                user_data: entry.user_data,
                                res,
                                buf: None,
                                accepted_fd: None,
                            });
                        }
                    }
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
}

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
))]
pub use native::KqueueDriver;
