//! Zero-`Pin`-hell bounded Arena coroutine state-machine scheduler.
//!
//! [`ArenaExecutor`] eliminates per-future heap boxing (`Box<dyn Future>`) and self-referential
//! `Pin` machinery by placing explicit [`CoroTask`] state machines directly inside a single
//! pre-allocated, 64-byte-aligned contiguous byte arena:
//! - Spawning a coroutine performs **zero heap allocations** (`heap_allocs_per_task == 0`).
//! - Exhausting the fixed arena capacity cleanly returns [`ArenaError::ArenaFull`] instead of
//!   panicking or triggering OOM.
//! - Tasks submit zero-copy [`OwnedBuf`] I/O operations via [`CoroCtx::submit`] (and typed
//!   helpers), park on completion tokens, cooperatively yield via [`CoroPoll::Yield`], and
//!   receive the exact returned [`Cqe`] (with identical `OwnedBuf::raw_addr()`) upon wakeup.

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fmt;
use std::io;
use std::mem::{align_of, size_of};
use std::ptr;

use crate::io_pal::owned_buf::OwnedBuf;
use crate::io_pal::ring::{BackendKind, CompletionRing, Cqe, IoOp, Sqe};

// Re-export the static `!N2` async buffer ownership verifier alongside the coroutine runtime.
pub use crate::io_pal::owned_buf::{
    verify_async_io_ownership, AsyncOwnershipCert, AsyncOwnershipError, AsyncOwnershipViolation,
};

const FRAME_ARENA_ALIGN: usize = 64;

/// Opaque handle identifying a coroutine frame stored inside an [`ArenaExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TaskId(pub u32);

/// Result of a single non-blocking state-machine poll step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoroPoll {
    /// Park the coroutine until the completion ring finishes `io_token`.
    PendingIo(u64),
    /// Voluntarily yield so other runnable coroutines advance in round-robin order.
    Yield,
    /// Coroutine completed with result value `i64`.
    Ready(i64),
}

/// Explicit state-machine coroutine interface — zero `Pin`, zero `Box<dyn Future>`.
pub trait CoroTask {
    /// Advances the state machine by one step using `cx` for zero-copy ring I/O,
    /// child-task spawning, and completion retrieval.
    fn poll(&mut self, cx: &mut CoroCtx<'_>) -> CoroPoll;
}

/// Failure modes for spawning tasks into a bounded [`ArenaExecutor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaError {
    /// The fixed byte arena does not have enough remaining space for the task frame.
    ArenaFull {
        requested_bytes: usize,
        remaining_bytes: usize,
        capacity_bytes: usize,
    },
    /// The fixed task slot table is full (`max_tasks` reached).
    TaskTableFull { max_tasks: usize },
    /// Task type requires alignment greater than the 64-byte arena alignment.
    AlignmentUnsupported {
        required: usize,
        max_supported: usize,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArenaFull {
                requested_bytes,
                remaining_bytes,
                capacity_bytes,
            } => write!(
                f,
                "ArenaFull: cannot allocate {requested_bytes}-byte coroutine frame \
                 ({remaining_bytes} / {capacity_bytes} bytes remaining)"
            ),
            Self::TaskTableFull { max_tasks } => write!(
                f,
                "TaskTableFull: maximum concurrent arena task limit ({max_tasks}) reached"
            ),
            Self::AlignmentUnsupported {
                required,
                max_supported,
            } => write!(
                f,
                "AlignmentUnsupported: coroutine frame requires {required}-byte alignment \
                 (max {max_supported})"
            ),
        }
    }
}

impl std::error::Error for ArenaError {}

/// Utilization and execution telemetry returned by [`ArenaExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaStats {
    pub arena_capacity_bytes: usize,
    pub used_arena_bytes: usize,
    pub peak_arena_bytes: usize,
    pub max_tasks: usize,
    pub tasks_spawned: usize,
    pub tasks_completed: usize,
    pub total_polls: u64,
    pub total_yields: u64,
    pub total_io_submissions: u64,
    pub total_io_completions: u64,
    /// Structurally `0` — all coroutine frames are placed directly into the pre-allocated arena.
    pub heap_allocs_per_task: usize,
}

struct FrameArena {
    base: *mut u8,
    alloc_bytes: usize,
    limit_bytes: usize,
    cursor: usize,
    peak_bytes: usize,
}

// SAFETY: `FrameArena` uniquely owns its single contiguous allocation.
unsafe impl Send for FrameArena {}

impl FrameArena {
    fn new(limit_bytes: usize) -> Self {
        let alloc_bytes = limit_bytes
            .max(FRAME_ARENA_ALIGN)
            .checked_add(FRAME_ARENA_ALIGN - 1)
            .map(|v| v & !(FRAME_ARENA_ALIGN - 1))
            .expect("arena byte size overflow");
        let layout = Layout::from_size_align(alloc_bytes, FRAME_ARENA_ALIGN)
            .expect("valid FrameArena layout");
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            handle_alloc_error(layout);
        }
        Self {
            base: raw,
            alloc_bytes,
            limit_bytes,
            cursor: 0,
            peak_bytes: 0,
        }
    }

    fn range(&self) -> (usize, usize) {
        let start = self.base as usize;
        (start, start + self.limit_bytes)
    }

    fn place<T: CoroTask>(&mut self, task: T) -> Result<*mut u8, ArenaError> {
        let align = align_of::<T>();
        let size = size_of::<T>();
        if align > FRAME_ARENA_ALIGN {
            return Err(ArenaError::AlignmentUnsupported {
                required: align,
                max_supported: FRAME_ARENA_ALIGN,
            });
        }
        let aligned = (self.cursor + (align - 1)) & !(align - 1);
        let Some(end) = aligned.checked_add(size) else {
            return Err(ArenaError::ArenaFull {
                requested_bytes: size,
                remaining_bytes: self.limit_bytes.saturating_sub(self.cursor),
                capacity_bytes: self.limit_bytes,
            });
        };
        if end > self.limit_bytes {
            return Err(ArenaError::ArenaFull {
                requested_bytes: size,
                remaining_bytes: self.limit_bytes.saturating_sub(self.cursor),
                capacity_bytes: self.limit_bytes,
            });
        }
        let dst = unsafe { self.base.add(aligned) };
        unsafe {
            dst.cast::<T>().write(task);
        }
        self.cursor = end;
        if self.cursor > self.peak_bytes {
            self.peak_bytes = self.cursor;
        }
        Ok(dst)
    }
}

impl Drop for FrameArena {
    fn drop(&mut self) {
        if !self.base.is_null() && self.alloc_bytes > 0 {
            let layout = Layout::from_size_align(self.alloc_bytes, FRAME_ARENA_ALIGN)
                .expect("FrameArena drop layout matches allocation");
            unsafe {
                dealloc(self.base, layout);
            }
            self.base = ptr::null_mut();
            self.alloc_bytes = 0;
        }
    }
}

/// Fixed-capacity pre-allocated circular FIFO queue of runnable task indices.
struct FixedRunQueue {
    buf: Box<[u32]>,
    head: usize,
    tail: usize,
    len: usize,
}

impl FixedRunQueue {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            buf: vec![0; cap].into_boxed_slice(),
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, id: u32) {
        debug_assert!(self.len < self.buf.len(), "FixedRunQueue overflow");
        self.buf[self.tail] = id;
        self.tail = (self.tail + 1) % self.buf.len();
        self.len += 1;
    }

    fn pop(&mut self) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let id = self.buf[self.head];
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        Some(id)
    }
}

struct IoWaiterSlot {
    generation: u32,
    active: bool,
    task_id: u32,
    cqe: Option<Cqe>,
}

/// Pre-allocated O(1) table mapping completion-ring `io_token`s to tasks and returned CQEs.
struct IoWaiterTable {
    slots: Box<[IoWaiterSlot]>,
    free_list: Vec<usize>,
}

impl IoWaiterTable {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(16);
        let mut slots = Vec::with_capacity(cap);
        let mut free_list = Vec::with_capacity(cap);
        for i in 0..cap {
            slots.push(IoWaiterSlot {
                generation: 1,
                active: false,
                task_id: 0,
                cqe: None,
            });
            free_list.push(cap - 1 - i);
        }
        Self {
            slots: slots.into_boxed_slice(),
            free_list,
        }
    }

    fn alloc_token(&mut self, task_id: u32) -> io::Result<u64> {
        let Some(idx) = self.free_list.pop() else {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "ArenaExecutor in-flight I/O waiter table is full",
            ));
        };
        let slot = &mut self.slots[idx];
        slot.active = true;
        slot.task_id = task_id;
        slot.cqe = None;
        Ok(((slot.generation as u64) << 32) | (idx as u64))
    }

    fn rollback_token(&mut self, token: u64) {
        let idx = (token & 0xFFFF_FFFF) as usize;
        let gen = (token >> 32) as u32;
        if idx < self.slots.len() && self.slots[idx].active && self.slots[idx].generation == gen {
            let slot = &mut self.slots[idx];
            slot.active = false;
            slot.cqe = None;
            slot.generation = slot.generation.wrapping_add(1).max(1);
            self.free_list.push(idx);
        }
    }

    fn record_completion(&mut self, cqe: Cqe) -> Option<(u32, u64)> {
        let token = cqe.user_data;
        let idx = (token & 0xFFFF_FFFF) as usize;
        let gen = (token >> 32) as u32;
        if idx < self.slots.len() && self.slots[idx].active && self.slots[idx].generation == gen {
            let slot = &mut self.slots[idx];
            let task_id = slot.task_id;
            slot.cqe = Some(cqe);
            return Some((task_id, token));
        }
        None
    }

    fn is_ready(&self, token: u64) -> bool {
        let idx = (token & 0xFFFF_FFFF) as usize;
        let gen = (token >> 32) as u32;
        idx < self.slots.len()
            && self.slots[idx].active
            && self.slots[idx].generation == gen
            && self.slots[idx].cqe.is_some()
    }

    fn take(&mut self, token: u64, task_id: u32) -> Option<Cqe> {
        let idx = (token & 0xFFFF_FFFF) as usize;
        let gen = (token >> 32) as u32;
        if idx < self.slots.len()
            && self.slots[idx].active
            && self.slots[idx].generation == gen
            && self.slots[idx].task_id == task_id
        {
            let cqe = self.slots[idx].cqe.take()?;
            let slot = &mut self.slots[idx];
            slot.active = false;
            slot.generation = slot.generation.wrapping_add(1).max(1);
            self.free_list.push(idx);
            return Some(cqe);
        }
        None
    }

    fn cleanup_completed_for_task(&mut self, task_id: u32) {
        for idx in 0..self.slots.len() {
            if self.slots[idx].active
                && self.slots[idx].task_id == task_id
                && self.slots[idx].cqe.is_some()
            {
                self.slots[idx].cqe = None;
                self.slots[idx].active = false;
                self.slots[idx].generation = self.slots[idx].generation.wrapping_add(1).max(1);
                self.free_list.push(idx);
            }
        }
    }
}

type PollFn = unsafe fn(*mut u8, &mut CoroCtx<'_>) -> CoroPoll;
type DropFn = unsafe fn(*mut u8);

unsafe fn poll_trampoline<T: CoroTask>(ptr: *mut u8, cx: &mut CoroCtx<'_>) -> CoroPoll {
    let task = unsafe { &mut *ptr.cast::<T>() };
    task.poll(cx)
}

unsafe fn drop_trampoline<T: CoroTask>(ptr: *mut u8) {
    unsafe {
        ptr::drop_in_place(ptr.cast::<T>());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskState {
    Empty,
    Runnable,
    Running,
    WaitingIo(u64),
    Completed(i64),
}

struct TaskSlot {
    state: TaskState,
    frame_ptr: *mut u8,
    frame_addr: usize,
    poll_fn: Option<PollFn>,
    drop_fn: Option<DropFn>,
}

impl TaskSlot {
    fn empty() -> Self {
        Self {
            state: TaskState::Empty,
            frame_ptr: ptr::null_mut(),
            frame_addr: 0,
            poll_fn: None,
            drop_fn: None,
        }
    }
}

struct ExecutorState {
    ring: Option<CompletionRing>,
    arena: FrameArena,
    slots: Box<[TaskSlot]>,
    next_slot: usize,
    active_tasks: usize,
    run_queue: FixedRunQueue,
    io_waiters: IoWaiterTable,
    stats: ArenaStats,
}

impl ExecutorState {
    fn spawn<T: CoroTask>(&mut self, task: T) -> Result<TaskId, ArenaError> {
        if self.next_slot >= self.slots.len() {
            return Err(ArenaError::TaskTableFull {
                max_tasks: self.slots.len(),
            });
        }
        let frame_ptr = self.arena.place(task)?;
        let slot_idx = self.next_slot;
        self.next_slot += 1;

        self.slots[slot_idx] = TaskSlot {
            state: TaskState::Runnable,
            frame_ptr,
            frame_addr: frame_ptr as usize,
            poll_fn: Some(poll_trampoline::<T>),
            drop_fn: Some(drop_trampoline::<T>),
        };
        self.active_tasks += 1;
        self.stats.tasks_spawned += 1;
        self.stats.used_arena_bytes = self.arena.cursor;
        self.stats.peak_arena_bytes = self.arena.peak_bytes;
        self.run_queue.push(slot_idx as u32);
        Ok(TaskId(slot_idx as u32))
    }

    fn submit_io(&mut self, task_id: u32, op: IoOp) -> io::Result<u64> {
        let token = self.io_waiters.alloc_token(task_id)?;
        let Some(ref mut ring) = self.ring else {
            self.io_waiters.rollback_token(token);
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "completion ring already closed",
            ));
        };
        if let Err(err) = ring.submit(Sqe {
            user_data: token,
            op,
        }) {
            self.io_waiters.rollback_token(token);
            return Err(err);
        }
        self.stats.total_io_submissions += 1;
        Ok(token)
    }
}

/// Execution context passed into [`CoroTask::poll`].
pub struct CoroCtx<'a> {
    current_task: TaskId,
    state: &'a mut ExecutorState,
}

impl<'a> CoroCtx<'a> {
    /// Identifier of the currently polling coroutine.
    pub fn task_id(&self) -> TaskId {
        self.current_task
    }

    /// Active completion-ring backend kind powering the executor.
    pub fn backend_kind(&self) -> BackendKind {
        self.state
            .ring
            .as_ref()
            .expect("ring active during poll")
            .backend_kind()
    }

    /// Submits a zero-copy [`IoOp`] to the executor's completion ring and returns its token.
    pub fn submit(&mut self, op: IoOp) -> io::Result<u64> {
        self.state.submit_io(self.current_task.0, op)
    }

    /// Submits a `Nop` completion-ring operation.
    pub fn submit_nop(&mut self) -> io::Result<u64> {
        self.submit(IoOp::Nop)
    }

    /// Moves `buf` into the completion ring for an asynchronous read on `fd`.
    pub fn submit_read(&mut self, fd: i32, buf: OwnedBuf, offset: Option<u64>) -> io::Result<u64> {
        self.submit(IoOp::Read { fd, buf, offset })
    }

    /// Moves `buf` into the completion ring for an asynchronous write on `fd`.
    pub fn submit_write(&mut self, fd: i32, buf: OwnedBuf, offset: Option<u64>) -> io::Result<u64> {
        self.submit(IoOp::Write { fd, buf, offset })
    }

    /// Submits an asynchronous `Accept` on `listener_fd`.
    pub fn submit_accept(&mut self, listener_fd: i32) -> io::Result<u64> {
        self.submit(IoOp::Accept { listener_fd })
    }

    /// Submits a relative monotonic timeout of `duration_ms` milliseconds.
    pub fn submit_timeout_ms(&mut self, duration_ms: u64) -> io::Result<u64> {
        self.submit(IoOp::TimeoutMs { duration_ms })
    }

    /// Submits a one-shot readability poll on `fd`.
    pub fn submit_poll_readable(&mut self, fd: i32) -> io::Result<u64> {
        self.submit(IoOp::PollReadable { fd })
    }

    /// Retrieves the completed [`Cqe`] (including its returned zero-copy [`OwnedBuf`]) for `token`.
    pub fn take_completion(&mut self, token: u64) -> Option<Cqe> {
        self.state.io_waiters.take(token, self.current_task.0)
    }

    /// Spawns a child coroutine directly into the same bounded arena with zero heap allocations.
    pub fn spawn<T: CoroTask>(&mut self, task: T) -> Result<TaskId, ArenaError> {
        self.state.spawn(task)
    }

    /// Cooperative yield helper returning [`CoroPoll::Yield`].
    pub fn yield_now(&self) -> CoroPoll {
        CoroPoll::Yield
    }
}

/// Single-threaded bounded arena coroutine executor driving a native [`CompletionRing`].
pub struct ArenaExecutor {
    state: ExecutorState,
    cqe_scratch: Vec<Cqe>,
}

impl ArenaExecutor {
    /// Creates an `ArenaExecutor` with a fixed `arena_bytes` frame arena, up to `max_tasks`
    /// task slots, and the provided [`CompletionRing`].
    pub fn new(arena_bytes: usize, max_tasks: usize, ring: CompletionRing) -> Self {
        let max_tasks = max_tasks.max(1);
        let ring_cap = ring.capacity() as usize;
        let waiter_cap = (ring_cap * 2).max(max_tasks * 2).max(64);
        let mut slots = Vec::with_capacity(max_tasks);
        for _ in 0..max_tasks {
            slots.push(TaskSlot::empty());
        }

        let stats = ArenaStats {
            arena_capacity_bytes: arena_bytes,
            used_arena_bytes: 0,
            peak_arena_bytes: 0,
            max_tasks,
            tasks_spawned: 0,
            tasks_completed: 0,
            total_polls: 0,
            total_yields: 0,
            total_io_submissions: 0,
            total_io_completions: 0,
            heap_allocs_per_task: 0,
        };

        Self {
            state: ExecutorState {
                ring: Some(ring),
                arena: FrameArena::new(arena_bytes),
                slots: slots.into_boxed_slice(),
                next_slot: 0,
                active_tasks: 0,
                run_queue: FixedRunQueue::new(max_tasks),
                io_waiters: IoWaiterTable::new(waiter_cap),
                stats,
            },
            cqe_scratch: Vec::with_capacity(ring_cap.max(64)),
        }
    }

    /// Convenience constructor opening the host's best [`CompletionRing`] with `ring_entries` slots.
    pub fn with_ring_entries(
        arena_bytes: usize,
        max_tasks: usize,
        ring_entries: u32,
    ) -> io::Result<Self> {
        let ring = CompletionRing::new(ring_entries)?;
        Ok(Self::new(arena_bytes, max_tasks, ring))
    }

    /// Active OS completion-ring backend kind.
    pub fn backend_kind(&self) -> BackendKind {
        self.state
            .ring
            .as_ref()
            .expect("ring active")
            .backend_kind()
    }

    /// Returns the `[start, end)` virtual address bounds of the pre-allocated coroutine arena.
    pub fn arena_address_range(&self) -> (usize, usize) {
        self.state.arena.range()
    }

    /// Returns the in-arena virtual address of the coroutine frame for `id`.
    pub fn task_frame_addr(&self, id: TaskId) -> Option<usize> {
        let slot = self.state.slots.get(id.0 as usize)?;
        if slot.frame_addr != 0 {
            Some(slot.frame_addr)
        } else {
            None
        }
    }

    /// Places `task` directly inside the pre-allocated byte arena with zero heap allocations.
    pub fn spawn<T: CoroTask>(&mut self, task: T) -> Result<TaskId, ArenaError> {
        self.state.spawn(task)
    }

    /// Returns the completion value of `id` once it has returned [`CoroPoll::Ready`].
    pub fn task_result(&self, id: TaskId) -> Option<i64> {
        match self.state.slots.get(id.0 as usize)?.state {
            TaskState::Completed(v) => Some(v),
            _ => None,
        }
    }

    /// Snapshot of current arena utilization and scheduling statistics.
    pub fn stats(&self) -> ArenaStats {
        self.state.stats
    }

    /// Drives all spawned coroutines (including dynamically spawned children) to completion.
    pub fn run_until_complete(&mut self) -> io::Result<ArenaStats> {
        while self.state.active_tasks > 0 {
            // Step 1: Poll one cooperative round-robin wave of runnable tasks.
            let wave = self.state.run_queue.len();
            for _ in 0..wave {
                let Some(idx) = self.state.run_queue.pop() else {
                    break;
                };
                let slot_idx = idx as usize;
                if self.state.slots[slot_idx].state != TaskState::Runnable {
                    continue;
                }
                let frame_ptr = self.state.slots[slot_idx].frame_ptr;
                let Some(poll_fn) = self.state.slots[slot_idx].poll_fn else {
                    continue;
                };
                let drop_fn = self.state.slots[slot_idx].drop_fn;
                self.state.slots[slot_idx].state = TaskState::Running;

                let outcome = {
                    let mut cx = CoroCtx {
                        current_task: TaskId(idx),
                        state: &mut self.state,
                    };
                    unsafe { poll_fn(frame_ptr, &mut cx) }
                };
                self.state.stats.total_polls += 1;

                match outcome {
                    CoroPoll::Ready(val) => {
                        self.state.slots[slot_idx].frame_ptr = ptr::null_mut();
                        self.state.slots[slot_idx].poll_fn = None;
                        self.state.slots[slot_idx].drop_fn = None;
                        self.state.slots[slot_idx].state = TaskState::Completed(val);
                        if let Some(df) = drop_fn {
                            unsafe { df(frame_ptr) };
                        }
                        self.state.io_waiters.cleanup_completed_for_task(idx);
                        self.state.active_tasks -= 1;
                        self.state.stats.tasks_completed += 1;
                    }
                    CoroPoll::Yield => {
                        self.state.slots[slot_idx].state = TaskState::Runnable;
                        self.state.run_queue.push(idx);
                        self.state.stats.total_yields += 1;
                    }
                    CoroPoll::PendingIo(tok) => {
                        if self.state.io_waiters.is_ready(tok) {
                            self.state.slots[slot_idx].state = TaskState::Runnable;
                            self.state.run_queue.push(idx);
                        } else {
                            self.state.slots[slot_idx].state = TaskState::WaitingIo(tok);
                        }
                    }
                }
            }

            if self.state.active_tasks == 0 {
                break;
            }

            // Step 2: Drive the completion ring.
            let need_wait = self.state.run_queue.is_empty();
            let in_flight = self.state.ring.as_ref().expect("ring active").in_flight();

            if need_wait && in_flight == 0 {
                return Err(io::Error::other(
                    "ArenaExecutor deadlock: remaining tasks are blocked with no in-flight ring I/O",
                ));
            }

            if in_flight > 0 {
                let ring = self.state.ring.as_mut().expect("ring active");
                ring.submit_and_wait(if need_wait { 1 } else { 0 })?;
                self.cqe_scratch.clear();
                ring.drain_cqes(&mut self.cqe_scratch);

                for cqe in self.cqe_scratch.drain(..) {
                    self.state.stats.total_io_completions += 1;
                    if let Some((task_idx, tok)) = self.state.io_waiters.record_completion(cqe) {
                        let s = &mut self.state.slots[task_idx as usize];
                        if s.state == TaskState::WaitingIo(tok) {
                            s.state = TaskState::Runnable;
                            self.state.run_queue.push(task_idx);
                        }
                    }
                }
            }
        }

        Ok(self.state.stats)
    }
}

impl Drop for ArenaExecutor {
    fn drop(&mut self) {
        // 1. Close completion ring first so kernel cancels any in-flight references.
        self.state.ring.take();
        // 2. Drop all live coroutine frames in place before releasing the arena backing memory.
        for slot in self.state.slots.iter_mut() {
            if !slot.frame_ptr.is_null() {
                let ptr = slot.frame_ptr;
                slot.frame_ptr = ptr::null_mut();
                if let Some(df) = slot.drop_fn.take() {
                    unsafe { df(ptr) };
                }
            }
        }
    }
}
