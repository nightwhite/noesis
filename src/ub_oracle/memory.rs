//! Miri-Grade Abstract Machine Shadow Memory, Strict Provenance, Stacked-Borrows
//! Alias/Split Tracker, Alignment Validator, and Vector-Clock Data-Race Detector.
//!
//! Implements the normative Noesis Abstract Machine specified in `docs/MEMORY_MODEL.md`:
//! - Per-allocation [`AllocId`] with monotonic non-recycled identifiers and synthetic
//!   disjoint virtual address space.
//! - Per-byte [`InitState`] (`Uninit` / `Init(u8)`) catching uninitialized reads from
//!   `arena_alloc`, `own_alloc`, padding gaps, or partially initialized caller slices.
//! - Strict [`ProvenanceTag`] with 5-state [`Perm`] (`ReadOnly`, `ReadWrite`, `Owned`,
//!   `Freed`, `SplitParent`) and parent/child Stacked-Borrows revocation.
//! - Natural scalar alignment and explicit `align(16|32|64)` checking.
//! - Exact happens-before [`VectorClock`] data-race detection across `relaxed`, `acq_rel`,
//!   and `seq_cst` atomic operations, thread fork/join, and `par_for` loop iterations.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::nir::ir::BlockId;
use crate::parallel::atomic::MemOrder;
use crate::sys::ast::ScalarType;

/// Monotonic, never-recycled memory allocation identifier (`0` reserved as null sentinel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocId(pub u64);

/// Monotonic, unforgeable capability provenance tag identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TagId(pub u64);

/// Logical thread identifier for vector-clock happens-before and data-race checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ThreadId(pub u32);

/// Identifier for a simulated atomic cell (`atomic<u32>` / `atomic<u64>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AtomicId(pub u64);

/// Byte-level initialization shadow lattice (`Uninit ⊑ Init(b)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitState {
    Uninit,
    Init(u8),
}

/// Five-state capability permission alphabet in the Noesis Abstract Machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Perm {
    /// Immutable shared view (`ro<T>`, `own_ro`, `col_ro`, `@Q8` `.rodata`).
    ReadOnly,
    /// Exclusive mutable view (`mut<T>`, `own_mut`, `col_mut`, `arena_alloc`, `split_mut` children).
    ReadWrite,
    /// Linear heap owner (`own<T>`); exact-once consumption.
    Owned,
    /// Freed or moved-from handle (tombstoned permanently).
    Freed,
    /// Parent `mut<T>` capability suspended while its `split_mut` children are active.
    SplitParent,
}

/// Unforgeable runtime provenance metadata carried by every slice, arena, SoA column, or owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProvenanceTag {
    pub tag_id: TagId,
    pub alloc_id: AllocId,
    /// Byte offset from the start of the backing [`Allocation`].
    pub base: usize,
    /// Spatial extent in bytes covered by this capability.
    pub len: usize,
    /// Explicit minimum alignment requirement in bytes (`1`, `16`, `32`, or `64`).
    pub required_align: usize,
    /// Current permission state of this provenance tag.
    pub perm: Perm,
}

/// Exhaustive taxonomy of Undefined Behavior classes defined in `docs/MEMORY_MODEL.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UbKind {
    /// Spatial out-of-bounds scalar (`ld`/`st`), SIMD (`v_load`/`v_store`), `@Q8`, or lane access.
    OutOfBounds,
    /// Observing an uninitialized byte (`arena_alloc`, `own_alloc`, padding, or unwritten slot).
    UninitializedRead,
    /// Accessing, borrowing, or moving an allocation after `own_free` or `own_move`.
    UseAfterFree,
    /// Executing `own_free` on an already-freed or already-moved `own<T>` capability.
    DoubleFree,
    /// Exiting root execution with live unreturned `own<T>` allocations (`allocs_live_at_exit > 0`).
    MemoryLeak,
    /// Overlapping writable capabilities, revoked borrow use, or touching a `SplitParent` after `split_mut`.
    AliasingViolation,
    /// Storing (`st`/`v_store`) or mutably projecting (`split_mut`/`col_mut`) through `ReadOnly` provenance.
    ReadOnlyWrite,
    /// Violating natural scalar alignment `alignof(T)` or explicit `align(16|32|64)` contract.
    MisalignedAccess,
    /// Loading a `bool` whose underlying memory byte is neither `0x00` nor `0x01`.
    InvalidBool,
    /// Concurrent conflicting non-atomic accesses unordered by happens-before (`VectorClock`).
    DataRace,
}

impl UbKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::OutOfBounds => "OutOfBounds",
            Self::UninitializedRead => "UninitializedRead",
            Self::UseAfterFree => "UseAfterFree",
            Self::DoubleFree => "DoubleFree",
            Self::MemoryLeak => "MemoryLeak",
            Self::AliasingViolation => "AliasingViolation",
            Self::ReadOnlyWrite => "ReadOnlyWrite",
            Self::MisalignedAccess => "MisalignedAccess",
            Self::InvalidBool => "InvalidBool",
            Self::DataRace => "DataRace",
        }
    }
}

impl fmt::Display for UbKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Structured dynamic Undefined Behavior event captured by the UB-Sanitizer Oracle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UbEvent {
    pub kind: UbKind,
    pub function: String,
    pub block: Option<BlockId>,
    pub inst_index: Option<usize>,
    pub alloc_id: Option<AllocId>,
    pub byte_offset: Option<usize>,
    pub message: String,
}

impl fmt::Display for UbEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UB[{}] in `{}`", self.kind, self.function)?;
        if let Some(bb) = self.block {
            write!(f, " @bb{}", bb.0)?;
        }
        if let Some(idx) = self.inst_index {
            write!(f, ":inst#{idx}")?;
        }
        if let Some(aid) = self.alloc_id {
            write!(f, " (alloc#{}", aid.0)?;
            if let Some(off) = self.byte_offset {
                write!(f, "+{off}B")?;
            }
            write!(f, ")")?;
        }
        write!(f, ": {}", self.message)
    }
}

/// Complete audit telemetry returned by every `UbOracle` execution.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UbAuditReport {
    pub insts_executed: u64,
    pub blocks_visited: u64,
    pub loads_checked: u64,
    pub stores_checked: u64,
    pub simd_ops_checked: u64,
    pub calls_executed: u64,
    pub allocs_created: u64,
    pub allocs_freed: u64,
    pub allocs_live_at_exit: usize,
    pub atomic_ops_checked: u64,
    pub ub_events: Vec<UbEvent>,
}

impl UbAuditReport {
    /// Returns `true` iff execution completed with zero UB events and zero leaked `own<T>` allocations.
    pub fn is_clean(&self) -> bool {
        self.ub_events.is_empty() && self.allocs_live_at_exit == 0
    }

    /// Returns `true` if any recorded UB event matches `kind`.
    pub fn has_ub(&self, kind: UbKind) -> bool {
        self.ub_events.iter().any(|e| e.kind == kind)
    }
}

/// Classification of an allocation's origin and ownership contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AllocationKind {
    CallerRo,
    CallerMut,
    CallerArena,
    CallerSoa,
    OwnedHeap,
    ReflexRodata,
}

/// Atomic read-modify-write operation supported by the Abstract Machine atomic store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicRmwOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Swap,
}

/// Lamport/Mattern vector clock tracking inter-thread happens-before partial order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VectorClock {
    clocks: BTreeMap<ThreadId, u64>,
}

impl VectorClock {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the logical timestamp known for `tid` (`0` if never observed).
    pub fn get(&self, tid: ThreadId) -> u64 {
        self.clocks.get(&tid).copied().unwrap_or(0)
    }

    /// Advances `tid`'s own logical clock by `1` and returns the new timestamp.
    pub fn tick(&mut self, tid: ThreadId) -> u64 {
        let entry = self.clocks.entry(tid).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    /// Pointwise maximum join (`self := self ⊔ other`), establishing happens-before synchronization.
    pub fn join(&mut self, other: &Self) {
        for (&tid, &ts) in &other.clocks {
            let entry = self.clocks.entry(tid).or_insert(0);
            if ts > *entry {
                *entry = ts;
            }
        }
    }

    /// Returns `true` iff `self ⊑ other` (`∀t, self[t] <= other[t]`).
    pub fn happens_before_or_eq(&self, other: &Self) -> bool {
        self.clocks.iter().all(|(&tid, &ts)| ts <= other.get(tid))
    }

    /// Returns `true` iff `self` and `other` are mutually unordered (concurrent).
    pub fn is_concurrent_with(&self, other: &Self) -> bool {
        !self.happens_before_or_eq(other) && !other.happens_before_or_eq(self)
    }
}

/// Per-byte access epochs for FastTrack-style happens-before race detection.
#[derive(Debug, Clone, Default)]
struct ByteRaceState {
    last_write: Option<(ThreadId, u64)>,
    readers: Vec<(ThreadId, u64)>,
}

/// Simulated `atomic<u32>` / `atomic<u64>` memory cell with release-sequence tracking.
#[derive(Debug, Clone)]
pub struct AtomicLocation {
    pub id: AtomicId,
    pub value: u64,
    /// Release clock of the head of the current release sequence (C++20 / Rust model).
    pub release_clock: Option<VectorClock>,
    /// Modification order length (number of atomic writes/RMWs applied).
    pub mod_seq: u64,
}

/// Single memory allocation in the Abstract Machine heap $\mathcal{H}$.
#[derive(Debug, Clone)]
pub struct Allocation {
    pub id: AllocId,
    pub kind: AllocationKind,
    pub base_addr: usize,
    pub align: usize,
    pub live: bool,
    pub must_be_freed: bool,
    pub bytes: Vec<InitState>,
    race_state: Option<Vec<ByteRaceState>>,
}

impl Allocation {
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns initialized bytes as a `Vec<u8>`, replacing any `Uninit` byte with `0` for inspection.
    pub fn snapshot_bytes_lossy(&self) -> Vec<u8> {
        self.bytes
            .iter()
            .map(|s| match *s {
                InitState::Init(b) => b,
                InitState::Uninit => 0,
            })
            .collect()
    }
}

/// Internal borrow-tree record associated with each [`TagId`].
#[derive(Debug, Clone)]
pub struct TagRecord {
    pub tag: ProvenanceTag,
    pub parent: Option<TagId>,
    pub children: Vec<TagId>,
    pub revoked: bool,
    pub frame_depth: usize,
    pub loop_depth: usize,
    pub is_owner: bool,
    /// `true` iff this tag was freshly carved by `arena_alloc` inside its frame (eligible for
    /// callee scratch scrubbing on frame exit, distinct from a `reborrow_for_call` of a caller slice).
    pub is_arena_alloc: bool,
    /// Scope `(frame_depth, loop_depth)` in which a `SplitParent` suspension occurred.
    pub split_scope: Option<(usize, usize)>,
}

/// Natural ABI byte size of a Noesis [`ScalarType`] on 64-bit targets.
#[inline]
pub fn scalar_byte_size(ty: ScalarType) -> usize {
    match ty {
        ScalarType::I8 | ScalarType::U8 | ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 | ScalarType::BF16 => 2,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 4,
        ScalarType::I64 | ScalarType::U64 | ScalarType::Usize | ScalarType::F64 => 8,
        ScalarType::I128 | ScalarType::U128 => 16,
    }
}

/// Natural ABI alignment of a Noesis [`ScalarType`] on 64-bit targets.
#[inline]
pub fn scalar_natural_align(ty: ScalarType) -> usize {
    scalar_byte_size(ty)
}

#[inline]
fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    if align <= 1 {
        return Some(val);
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

#[inline]
fn byte_ranges_overlap(base1: usize, len1: usize, base2: usize, len2: usize) -> bool {
    if len1 == 0 || len2 == 0 {
        return false;
    }
    let end1 = base1.saturating_add(len1);
    let end2 = base2.saturating_add(len2);
    base1 < end2 && base2 < end1
}

/// Failure tuple returned by [`AbstractMemory`] primitives on UB detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemUbFault {
    pub kind: UbKind,
    pub alloc_id: Option<AllocId>,
    pub byte_offset: Option<usize>,
    pub message: String,
}

impl MemUbFault {
    fn new(
        kind: UbKind,
        alloc_id: Option<AllocId>,
        byte_offset: Option<usize>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            alloc_id,
            byte_offset,
            message: message.into(),
        }
    }
}

/// Complete Abstract Machine memory, provenance, borrow stack, and concurrency state.
#[derive(Debug, Clone)]
pub struct AbstractMemory {
    next_alloc_id: u64,
    next_tag_id: u64,
    next_atomic_id: u64,
    next_thread_id: u32,
    next_vaddr: usize,
    allocs: HashMap<AllocId, Allocation>,
    tags: HashMap<TagId, TagRecord>,
    atomics: HashMap<AtomicId, AtomicLocation>,
    current_thread: ThreadId,
    thread_clocks: BTreeMap<ThreadId, VectorClock>,
    global_sc_clock: VectorClock,
    concurrent_mode: bool,
    pub allocs_created: u64,
    pub allocs_freed: u64,
    pub atomic_ops_checked: u64,
}

impl Default for AbstractMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl AbstractMemory {
    /// Creates a fresh Abstract Machine memory with main thread `ThreadId(0)`.
    pub fn new() -> Self {
        let mut main_vc = VectorClock::new();
        main_vc.tick(ThreadId(0));
        let mut thread_clocks = BTreeMap::new();
        thread_clocks.insert(ThreadId(0), main_vc);

        Self {
            next_alloc_id: 1,
            next_tag_id: 1,
            next_atomic_id: 1,
            next_thread_id: 1,
            next_vaddr: 0x1000_0000,
            allocs: HashMap::new(),
            tags: HashMap::new(),
            atomics: HashMap::new(),
            current_thread: ThreadId(0),
            thread_clocks,
            global_sc_clock: VectorClock::new(),
            concurrent_mode: false,
            allocs_created: 0,
            allocs_freed: 0,
            atomic_ops_checked: 0,
        }
    }

    fn alloc_vaddr(&mut self, byte_len: usize, align: usize) -> usize {
        let eff_align = align.max(64);
        let addr = align_up_usize(self.next_vaddr, eff_align).unwrap_or(self.next_vaddr);
        // Leave a 64-byte redzone gap between distinct allocations so addresses never touch.
        let advance = align_up_usize(byte_len.max(1), 64).unwrap_or(64) + 64;
        self.next_vaddr = addr.saturating_add(advance);
        addr
    }

    fn mint_tag(&mut self, record: TagRecord) -> TagId {
        let id = record.tag.tag_id;
        if let Some(parent_id) = record.parent {
            if let Some(parent) = self.tags.get_mut(&parent_id) {
                parent.children.push(id);
            }
        }
        self.tags.insert(id, record);
        id
    }

    fn next_tag_id(&mut self) -> TagId {
        let id = TagId(self.next_tag_id);
        self.next_tag_id += 1;
        id
    }

    fn next_alloc_id(&mut self) -> AllocId {
        let id = AllocId(self.next_alloc_id);
        self.next_alloc_id += 1;
        id
    }

    /// Allocates a caller-provided initialized buffer (e.g. `ro<T>`, `mut<T>`, `soa_*` column).
    pub fn alloc_caller_init(
        &mut self,
        kind: AllocationKind,
        bytes: &[u8],
        required_align: usize,
        base_addr_override: Option<usize>,
        perm: Perm,
    ) -> (AllocId, TagId) {
        let states: Vec<InitState> = bytes.iter().copied().map(InitState::Init).collect();
        self.alloc_raw_states(
            kind,
            states,
            required_align,
            base_addr_override,
            perm,
            false,
        )
    }

    /// Allocates a caller-provided uninitialized buffer (e.g. `arena` scratch space).
    pub fn alloc_caller_uninit(
        &mut self,
        kind: AllocationKind,
        byte_len: usize,
        required_align: usize,
        base_addr_override: Option<usize>,
        perm: Perm,
    ) -> (AllocId, TagId) {
        let states = vec![InitState::Uninit; byte_len];
        self.alloc_raw_states(
            kind,
            states,
            required_align,
            base_addr_override,
            perm,
            false,
        )
    }

    /// Allocates a buffer with arbitrary per-byte [`InitState`]s and optional explicit virtual address.
    pub fn alloc_raw_states(
        &mut self,
        kind: AllocationKind,
        states: Vec<InitState>,
        required_align: usize,
        base_addr_override: Option<usize>,
        perm: Perm,
        must_be_freed: bool,
    ) -> (AllocId, TagId) {
        let byte_len = states.len();
        let alloc_align = required_align.max(1);
        let base_addr =
            base_addr_override.unwrap_or_else(|| self.alloc_vaddr(byte_len, alloc_align));
        let alloc_id = self.next_alloc_id();
        let race_state = if self.concurrent_mode {
            Some(vec![ByteRaceState::default(); byte_len])
        } else {
            None
        };
        self.allocs.insert(
            alloc_id,
            Allocation {
                id: alloc_id,
                kind,
                base_addr,
                align: alloc_align,
                live: true,
                must_be_freed,
                bytes: states,
                race_state,
            },
        );
        let tag_id = self.next_tag_id();
        let is_owner = perm == Perm::Owned;
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id,
                alloc_id,
                base: 0,
                len: byte_len,
                required_align: alloc_align,
                perm,
            },
            parent: None,
            children: Vec::new(),
            revoked: false,
            frame_depth: 0,
            loop_depth: 0,
            is_owner,
            is_arena_alloc: false,
            split_scope: None,
        });
        (alloc_id, tag_id)
    }

    /// Allocates a linear heap-owned `own<T>` buffer.
    ///
    /// When `zero_init` is `false` (default strict Miri audit mode), bytes start as
    /// [`InitState::Uninit`] so reading before writing is caught as [`UbKind::UninitializedRead`].
    pub fn alloc_owned(
        &mut self,
        byte_len: usize,
        align: usize,
        zero_init: bool,
        frame_depth: usize,
        loop_depth: usize,
    ) -> (AllocId, TagId) {
        let alloc_align = align.max(1);
        let base_addr = self.alloc_vaddr(byte_len, alloc_align);
        let alloc_id = self.next_alloc_id();
        let init = if zero_init {
            InitState::Init(0)
        } else {
            InitState::Uninit
        };
        let race_state = if self.concurrent_mode {
            Some(vec![ByteRaceState::default(); byte_len])
        } else {
            None
        };
        self.allocs.insert(
            alloc_id,
            Allocation {
                id: alloc_id,
                kind: AllocationKind::OwnedHeap,
                base_addr,
                align: alloc_align,
                live: true,
                must_be_freed: true,
                bytes: vec![init; byte_len],
                race_state,
            },
        );
        self.allocs_created += 1;

        let tag_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id,
                alloc_id,
                base: 0,
                len: byte_len,
                required_align: alloc_align,
                perm: Perm::Owned,
            },
            parent: None,
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: true,
            is_arena_alloc: false,
            split_scope: None,
        });
        (alloc_id, tag_id)
    }

    /// Creates a derived alias tag referencing an existing `AllocId` (used for testing
    /// adversarial overlapping caller slice arguments).
    pub fn mint_caller_alias_tag(&mut self, existing_tag: TagId, is_mut: bool) -> Option<TagId> {
        let existing = self.tags.get(&existing_tag)?.tag;
        let tag_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id,
                alloc_id: existing.alloc_id,
                base: existing.base,
                len: existing.len,
                required_align: existing.required_align,
                perm: if is_mut {
                    Perm::ReadWrite
                } else {
                    Perm::ReadOnly
                },
            },
            parent: None,
            children: Vec::new(),
            revoked: false,
            frame_depth: 0,
            loop_depth: 0,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });
        Some(tag_id)
    }

    /// Returns the immutable [`ProvenanceTag`] for `tag_id`, if registered.
    pub fn tag(&self, tag_id: TagId) -> Option<ProvenanceTag> {
        self.tags.get(&tag_id).map(|r| r.tag)
    }

    /// Returns the [`Allocation`] for `alloc_id`, if registered.
    pub fn allocation(&self, alloc_id: AllocId) -> Option<&Allocation> {
        self.allocs.get(&alloc_id)
    }

    /// Returns a snapshot of an allocation's current bytes (`Uninit` mapped to `0`).
    pub fn snapshot_allocation_bytes(&self, alloc_id: AllocId) -> Option<Vec<u8>> {
        self.allocs
            .get(&alloc_id)
            .map(Allocation::snapshot_bytes_lossy)
    }

    /// Recursively revokes `tag_id` and all of its descendants in the borrow tree.
    fn revoke_subtree(&mut self, tag_id: TagId) {
        let mut stack = vec![tag_id];
        while let Some(cur) = stack.pop() {
            if let Some(rec) = self.tags.get_mut(&cur) {
                rec.revoked = true;
                stack.extend(rec.children.iter().copied());
            }
        }
    }

    /// Validates that `tag_id` is currently live and usable (not freed, moved, revoked, or suspended).
    pub fn check_tag_usable(
        &self,
        tag_id: TagId,
        op_name: &str,
    ) -> Result<ProvenanceTag, MemUbFault> {
        let rec = self.tags.get(&tag_id).ok_or_else(|| {
            MemUbFault::new(
                UbKind::UseAfterFree,
                None,
                None,
                format!("{op_name}: unknown provenance tag #{tag_id:?}"),
            )
        })?;
        let alloc = self.allocs.get(&rec.tag.alloc_id).ok_or_else(|| {
            MemUbFault::new(
                UbKind::UseAfterFree,
                Some(rec.tag.alloc_id),
                None,
                format!("{op_name}: dangling allocation #{}", rec.tag.alloc_id.0),
            )
        })?;
        if !alloc.live {
            return Err(MemUbFault::new(
                UbKind::UseAfterFree,
                Some(alloc.id),
                Some(rec.tag.base),
                format!(
                    "{op_name}: allocation #{} has already been freed",
                    alloc.id.0
                ),
            ));
        }
        if rec.tag.perm == Perm::Freed {
            return Err(MemUbFault::new(
                UbKind::UseAfterFree,
                Some(alloc.id),
                Some(rec.tag.base),
                format!(
                    "{op_name}: handle tag#{} was already moved or freed",
                    tag_id.0
                ),
            ));
        }
        if rec.tag.perm == Perm::SplitParent {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(alloc.id),
                Some(rec.tag.base),
                format!(
                    "{op_name}: parent slice tag#{} is suspended (SplitParent) after `split_mut`",
                    tag_id.0
                ),
            ));
        }
        if rec.revoked {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(alloc.id),
                Some(rec.tag.base),
                format!(
                    "{op_name}: provenance tag#{} was revoked by a conflicting borrow or scope exit",
                    tag_id.0
                ),
            ));
        }
        Ok(rec.tag)
    }

    /// Performs an alignment-aware bump allocation from an `arena` capability.
    ///
    /// Returns `Ok(None)` when the arena runs out of capacity or byte-count multiplication
    /// overflows (matching safe early default-return semantics in `codegen.rs` / `nir/llvm/emit.rs`).
    /// Freshly allocated bytes are explicitly reset to [`InitState::Uninit`].
    #[allow(clippy::too_many_arguments)]
    pub fn arena_bump(
        &mut self,
        arena_tag: TagId,
        arena_cursor: &mut usize,
        elem_size: usize,
        count: usize,
        explicit_align: Option<u16>,
        frame_depth: usize,
        loop_depth: usize,
    ) -> Result<Option<TagId>, MemUbFault> {
        let tag = self.check_tag_usable(arena_tag, "arena_alloc")?;
        if tag.perm == Perm::ReadOnly {
            return Err(MemUbFault::new(
                UbKind::ReadOnlyWrite,
                Some(tag.alloc_id),
                Some(tag.base),
                "arena_alloc requires writable arena capability",
            ));
        }
        let eff_align = usize::from(explicit_align.unwrap_or(64));
        let alloc_base_addr = self.allocs[&tag.alloc_id].base_addr;

        let (aoff, byte_len, aend) = if count == 0 {
            (*arena_cursor, 0usize, *arena_cursor)
        } else {
            let cur_addr = alloc_base_addr
                .wrapping_add(tag.base)
                .wrapping_add(*arena_cursor);
            let rem = cur_addr % eff_align;
            let pad = if rem == 0 { 0 } else { eff_align - rem };
            let Some(aoff) = arena_cursor.checked_add(pad) else {
                return Ok(None);
            };
            let Some(bytes) = count.checked_mul(elem_size) else {
                return Ok(None);
            };
            let Some(aend) = aoff.checked_add(bytes) else {
                return Ok(None);
            };
            if aend > tag.len {
                return Ok(None);
            }
            (aoff, bytes, aend)
        };

        // Mark newly bumped arena region strictly `Uninit` (bump allocation never zeroes!).
        let abs_start = tag.base + aoff;
        if let Some(alloc) = self.allocs.get_mut(&tag.alloc_id) {
            for b in &mut alloc.bytes[abs_start..abs_start + byte_len] {
                *b = InitState::Uninit;
            }
        }
        *arena_cursor = aend;

        let child_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: child_id,
                alloc_id: tag.alloc_id,
                base: abs_start,
                len: byte_len,
                required_align: eff_align,
                perm: Perm::ReadWrite,
            },
            parent: Some(arena_tag),
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: false,
            is_arena_alloc: true,
            split_scope: None,
        });
        Ok(Some(child_id))
    }

    /// Creates a disjoint sub-arena capability starting at `caller_cursor` for a callee frame.
    pub fn sub_arena_for_call(
        &mut self,
        arena_tag: TagId,
        caller_cursor: usize,
        callee_frame_depth: usize,
    ) -> Result<TagId, MemUbFault> {
        let tag = self.check_tag_usable(arena_tag, "call(arena)")?;
        let clamped_off = caller_cursor.min(tag.len);
        let sub_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: sub_id,
                alloc_id: tag.alloc_id,
                base: tag.base + clamped_off,
                len: tag.len - clamped_off,
                required_align: 1,
                perm: Perm::ReadWrite,
            },
            parent: Some(arena_tag),
            children: Vec::new(),
            revoked: false,
            frame_depth: callee_frame_depth,
            loop_depth: 0,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });
        Ok(sub_id)
    }

    /// Partitions a live `mut<T>` slice into two strictly disjoint child slices,
    /// suspending the parent capability into [`Perm::SplitParent`].
    pub fn split_mut(
        &mut self,
        src_tag: TagId,
        elem_size: usize,
        mid: usize,
        frame_depth: usize,
        loop_depth: usize,
    ) -> Result<(TagId, TagId), MemUbFault> {
        let tag = self.check_tag_usable(src_tag, "split_mut")?;
        if tag.perm == Perm::ReadOnly {
            return Err(MemUbFault::new(
                UbKind::ReadOnlyWrite,
                Some(tag.alloc_id),
                Some(tag.base),
                format!("cannot `split_mut` read-only slice tag#{}", src_tag.0),
            ));
        }
        if tag.perm != Perm::ReadWrite {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(tag.alloc_id),
                Some(tag.base),
                format!(
                    "cannot `split_mut` non-mutable slice tag#{} (perm={:?})",
                    src_tag.0, tag.perm
                ),
            ));
        }

        let elem_len = tag.len.checked_div(elem_size).unwrap_or(0);
        let clamped_mid = mid.min(elem_len);
        let left_bytes = clamped_mid * elem_size;
        let right_bytes = tag.len.saturating_sub(left_bytes);

        if let Some(rec) = self.tags.get_mut(&src_tag) {
            rec.tag.perm = Perm::SplitParent;
            rec.split_scope = Some((frame_depth, loop_depth));
        }

        let left_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: left_id,
                alloc_id: tag.alloc_id,
                base: tag.base,
                len: left_bytes,
                required_align: 1,
                perm: Perm::ReadWrite,
            },
            parent: Some(src_tag),
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });

        let right_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: right_id,
                alloc_id: tag.alloc_id,
                base: tag.base + left_bytes,
                len: right_bytes,
                required_align: 1,
                perm: Perm::ReadWrite,
            },
            parent: Some(src_tag),
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });

        Ok((left_id, right_id))
    }

    /// Borrows an immutable `ro<T>` view from a live `own<T>`, revoking any prior mutable borrow
    /// on the owner's Stacked-Borrows stack.
    pub fn own_borrow_ro(
        &mut self,
        owner_tag: TagId,
        frame_depth: usize,
        loop_depth: usize,
    ) -> Result<TagId, MemUbFault> {
        let tag = self.check_tag_usable(owner_tag, "own_ro")?;
        if tag.perm != Perm::Owned {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(tag.alloc_id),
                Some(tag.base),
                format!(
                    "own_ro requires live `own<T>` capability (got {:?})",
                    tag.perm
                ),
            ));
        }
        // Stacked Borrows: creating a shared read borrow pops/revokes any active mutable borrows.
        let children: Vec<TagId> = self.tags[&owner_tag].children.clone();
        for cid in children {
            let is_mut_branch = self.tags.get(&cid).is_some_and(|r| {
                !r.revoked && matches!(r.tag.perm, Perm::ReadWrite | Perm::SplitParent)
            });
            if is_mut_branch {
                self.revoke_subtree(cid);
            }
        }

        let ro_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: ro_id,
                alloc_id: tag.alloc_id,
                base: tag.base,
                len: tag.len,
                required_align: tag.required_align,
                perm: Perm::ReadOnly,
            },
            parent: Some(owner_tag),
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });
        Ok(ro_id)
    }

    /// Borrows an exclusive `mut<T>` view from a live `own<T>`, revoking all prior borrows
    /// (both `ro` and `mut`) on the owner's Stacked-Borrows stack.
    pub fn own_borrow_mut(
        &mut self,
        owner_tag: TagId,
        frame_depth: usize,
        loop_depth: usize,
    ) -> Result<TagId, MemUbFault> {
        let tag = self.check_tag_usable(owner_tag, "own_mut")?;
        if tag.perm != Perm::Owned {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(tag.alloc_id),
                Some(tag.base),
                format!(
                    "own_mut requires live `own<T>` capability (got {:?})",
                    tag.perm
                ),
            ));
        }
        let children: Vec<TagId> = self.tags[&owner_tag].children.clone();
        for cid in children {
            self.revoke_subtree(cid);
        }

        let mut_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: mut_id,
                alloc_id: tag.alloc_id,
                base: tag.base,
                len: tag.len,
                required_align: tag.required_align,
                perm: Perm::ReadWrite,
            },
            parent: Some(owner_tag),
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });
        Ok(mut_id)
    }

    /// Linearly moves ownership of an `own<T>` allocation to a fresh tag, revoking all borrows
    /// and invalidating the source handle.
    pub fn own_move(
        &mut self,
        src_tag: TagId,
        frame_depth: usize,
        loop_depth: usize,
    ) -> Result<TagId, MemUbFault> {
        let tag = self.check_tag_usable(src_tag, "own_move")?;
        if tag.perm != Perm::Owned {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(tag.alloc_id),
                Some(tag.base),
                format!(
                    "own_move requires live `own<T>` handle (got {:?})",
                    tag.perm
                ),
            ));
        }
        let children: Vec<TagId> = self.tags[&src_tag].children.clone();
        for cid in children {
            self.revoke_subtree(cid);
        }
        if let Some(rec) = self.tags.get_mut(&src_tag) {
            rec.tag.perm = Perm::Freed;
            rec.revoked = true;
        }

        let new_id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: new_id,
                alloc_id: tag.alloc_id,
                base: tag.base,
                len: tag.len,
                required_align: tag.required_align,
                perm: Perm::Owned,
            },
            parent: None,
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: true,
            is_arena_alloc: false,
            split_scope: None,
        });
        Ok(new_id)
    }

    /// Frees a live `own<T>` allocation, catching [`UbKind::DoubleFree`] if already freed/moved.
    pub fn own_free(&mut self, owner_tag: TagId) -> Result<(), MemUbFault> {
        let rec = self.tags.get(&owner_tag).cloned().ok_or_else(|| {
            MemUbFault::new(
                UbKind::DoubleFree,
                None,
                None,
                format!("own_free: unknown handle tag#{}", owner_tag.0),
            )
        })?;
        let alloc_live = self.allocs.get(&rec.tag.alloc_id).is_some_and(|a| a.live);
        if !alloc_live || rec.tag.perm == Perm::Freed {
            return Err(MemUbFault::new(
                UbKind::DoubleFree,
                Some(rec.tag.alloc_id),
                Some(rec.tag.base),
                format!(
                    "double free: `own<T>` allocation #{} (tag#{}) was already freed or moved",
                    rec.tag.alloc_id.0, owner_tag.0
                ),
            ));
        }
        if rec.tag.perm != Perm::Owned {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(rec.tag.alloc_id),
                Some(rec.tag.base),
                format!("own_free requires owned capability, got {:?}", rec.tag.perm),
            ));
        }

        let children = rec.children.clone();
        for cid in children {
            self.revoke_subtree(cid);
        }
        if let Some(r) = self.tags.get_mut(&owner_tag) {
            r.tag.perm = Perm::Freed;
            r.revoked = true;
        }
        if let Some(alloc) = self.allocs.get_mut(&rec.tag.alloc_id) {
            alloc.live = false;
        }
        self.allocs_freed += 1;
        Ok(())
    }

    /// Projects a read-only column view (`col_ro`) from an SoA column root capability.
    pub fn col_borrow_ro(
        &mut self,
        col_root: TagId,
        required_align: usize,
        frame_depth: usize,
        loop_depth: usize,
    ) -> Result<TagId, MemUbFault> {
        let tag = self.check_tag_usable(col_root, "col_ro")?;
        let children: Vec<TagId> = self.tags[&col_root].children.clone();
        for cid in children {
            let is_mut = self.tags.get(&cid).is_some_and(|r| {
                !r.revoked && matches!(r.tag.perm, Perm::ReadWrite | Perm::SplitParent)
            });
            if is_mut {
                self.revoke_subtree(cid);
            }
        }
        let id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: id,
                alloc_id: tag.alloc_id,
                base: tag.base,
                len: tag.len,
                required_align: tag.required_align.max(required_align),
                perm: Perm::ReadOnly,
            },
            parent: Some(col_root),
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });
        Ok(id)
    }

    /// Projects an exclusive mutable column view (`col_mut`) from a `soa_mut` column root.
    pub fn col_borrow_mut(
        &mut self,
        col_root: TagId,
        required_align: usize,
        frame_depth: usize,
        loop_depth: usize,
    ) -> Result<TagId, MemUbFault> {
        let tag = self.check_tag_usable(col_root, "col_mut")?;
        if tag.perm == Perm::ReadOnly {
            return Err(MemUbFault::new(
                UbKind::ReadOnlyWrite,
                Some(tag.alloc_id),
                Some(tag.base),
                format!(
                    "cannot `col_mut` on read-only SoA column tag#{}",
                    col_root.0
                ),
            ));
        }
        let children: Vec<TagId> = self.tags[&col_root].children.clone();
        for cid in children {
            self.revoke_subtree(cid);
        }
        let id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: id,
                alloc_id: tag.alloc_id,
                base: tag.base,
                len: tag.len,
                required_align: tag.required_align.max(required_align),
                perm: Perm::ReadWrite,
            },
            parent: Some(col_root),
            children: Vec::new(),
            revoked: false,
            frame_depth,
            loop_depth,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });
        Ok(id)
    }

    /// Dynamically verifies the LLVM `noalias` precondition across all capability arguments
    /// at a function entry or call boundary.
    pub fn check_call_noalias(&self, args: &[(TagId, bool)], ctx: &str) -> Result<(), MemUbFault> {
        let mut resolved = Vec::with_capacity(args.len());
        for &(tid, is_writable) in args {
            let tag = self.check_tag_usable(tid, ctx)?;
            if is_writable && tag.perm == Perm::ReadOnly {
                return Err(MemUbFault::new(
                    UbKind::ReadOnlyWrite,
                    Some(tag.alloc_id),
                    Some(tag.base),
                    format!(
                        "{ctx}: read-only capability tag#{} passed where mutable capability is required",
                        tid.0
                    ),
                ));
            }
            resolved.push((tag, is_writable));
        }

        for i in 0..resolved.len() {
            let (ti, wi) = resolved[i];
            for &(tj, wj) in &resolved[i + 1..] {
                if ti.alloc_id != tj.alloc_id || !(wi || wj) {
                    continue;
                }
                let same_tag = ti.tag_id == tj.tag_id;
                let overlaps = byte_ranges_overlap(ti.base, ti.len, tj.base, tj.len);
                if same_tag || overlaps {
                    return Err(MemUbFault::new(
                        UbKind::AliasingViolation,
                        Some(ti.alloc_id),
                        Some(ti.base.max(tj.base)),
                        format!(
                            "{ctx}: overlapping capability arguments on alloc#{} ([{}..{}] and [{}..{}]) violate `noalias`",
                            ti.alloc_id.0,
                            ti.base,
                            ti.base + ti.len,
                            tj.base,
                            tj.base + tj.len
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Creates a frame-scoped reborrow tag when passing a slice/SoA column into a callee.
    pub fn reborrow_for_call(
        &mut self,
        src_tag: TagId,
        is_mut: bool,
        callee_frame_depth: usize,
    ) -> Result<TagId, MemUbFault> {
        let tag = self.check_tag_usable(src_tag, "call_arg")?;
        if is_mut && tag.perm == Perm::ReadOnly {
            return Err(MemUbFault::new(
                UbKind::ReadOnlyWrite,
                Some(tag.alloc_id),
                Some(tag.base),
                format!("cannot pass read-only tag#{} as `mut` argument", src_tag.0),
            ));
        }
        let id = self.next_tag_id();
        self.mint_tag(TagRecord {
            tag: ProvenanceTag {
                tag_id: id,
                alloc_id: tag.alloc_id,
                base: tag.base,
                len: tag.len,
                required_align: tag.required_align,
                perm: if is_mut {
                    Perm::ReadWrite
                } else {
                    Perm::ReadOnly
                },
            },
            parent: Some(src_tag),
            children: Vec::new(),
            revoked: false,
            frame_depth: callee_frame_depth,
            loop_depth: 0,
            is_owner: false,
            is_arena_alloc: false,
            split_scope: None,
        });
        Ok(id)
    }

    /// Restores any `SplitParent` tags suspended inside `loop_depth` and revokes loop-local
    /// derived slice tags upon loop backedge or loop exit.
    pub fn pop_loop_iteration_tags(&mut self, frame_depth: usize, loop_depth: usize) {
        let to_revoke: Vec<TagId> = self
            .tags
            .iter()
            .filter_map(|(&id, rec)| {
                if !rec.is_owner && rec.frame_depth == frame_depth && rec.loop_depth >= loop_depth {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for id in to_revoke {
            if let Some(rec) = self.tags.get_mut(&id) {
                rec.revoked = true;
            }
        }
        for rec in self.tags.values_mut() {
            if rec.tag.perm == Perm::SplitParent {
                if let Some((sf, sl)) = rec.split_scope {
                    let parent_is_outer = rec.frame_depth < frame_depth
                        || (rec.frame_depth == frame_depth && rec.loop_depth < loop_depth);
                    if parent_is_outer && sf == frame_depth && sl >= loop_depth {
                        rec.tag.perm = Perm::ReadWrite;
                        rec.split_scope = None;
                    }
                }
            }
        }
    }

    /// Cleans up frame-local non-owned tags upon function return, scrubbing callee sub-arena
    /// scratch regions back to [`InitState::Uninit`] and restoring caller `SplitParent`s.
    pub fn pop_frame_tags(&mut self, frame_depth: usize) {
        let mut sub_arenas_to_scrub: Vec<(AllocId, usize, usize)> = Vec::new();
        for rec in self.tags.values_mut() {
            if !rec.is_owner && rec.frame_depth >= frame_depth {
                if rec.is_arena_alloc {
                    sub_arenas_to_scrub.push((rec.tag.alloc_id, rec.tag.base, rec.tag.len));
                }
                rec.revoked = true;
            }
            if rec.tag.perm == Perm::SplitParent {
                if let Some((sf, _)) = rec.split_scope {
                    if rec.frame_depth < frame_depth && sf >= frame_depth {
                        rec.tag.perm = Perm::ReadWrite;
                        rec.split_scope = None;
                    }
                }
            }
        }
        for (aid, base, len) in sub_arenas_to_scrub {
            if let Some(alloc) = self.allocs.get_mut(&aid) {
                let end = base.saturating_add(len).min(alloc.bytes.len());
                for b in &mut alloc.bytes[base..end] {
                    *b = InitState::Uninit;
                }
            }
        }
    }

    /// Frees any frame-local live `own<T>` allocations upon early guard exit (`guard <=`,
    /// `guard_pow2`, `mul_checked`, `arena_alloc` OOM) matching LLVM's `emit_cleanup_live_owns`.
    pub fn cleanup_frame_owns(&mut self, frame_depth: usize) {
        let live_owns: Vec<TagId> = self
            .tags
            .iter()
            .filter_map(|(&id, rec)| {
                if rec.is_owner
                    && rec.frame_depth == frame_depth
                    && rec.tag.perm == Perm::Owned
                    && !rec.revoked
                    && self.allocs.get(&rec.tag.alloc_id).is_some_and(|a| a.live)
                {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        for tid in live_owns {
            let _ = self.own_free(tid);
        }
    }

    /// Checks for leaked `own<T>` heap allocations still live at root exit (excluding an
    /// optionally returned `own<T>` allocation).
    pub fn find_leaked_allocs(&self, returned_alloc: Option<AllocId>) -> Vec<AllocId> {
        let mut leaks: Vec<AllocId> = self
            .allocs
            .values()
            .filter(|a| a.live && a.must_be_freed && Some(a.id) != returned_alloc)
            .map(|a| a.id)
            .collect();
        leaks.sort_unstable();
        leaks
    }

    /// Performs a bounds-, provenance-, alignment-, initialization-, and race-checked byte load.
    pub fn load_bytes(
        &mut self,
        tag_id: TagId,
        byte_offset: usize,
        width: usize,
        elem_align: usize,
    ) -> Result<Vec<u8>, MemUbFault> {
        let tag = self.check_tag_usable(tag_id, "load")?;
        let Some(end_off) = byte_offset.checked_add(width) else {
            return Err(MemUbFault::new(
                UbKind::OutOfBounds,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!("byte offset overflow in load (offset={byte_offset}, width={width})"),
            ));
        };
        if end_off > tag.len {
            return Err(MemUbFault::new(
                UbKind::OutOfBounds,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "out-of-bounds load: [{byte_offset}..{end_off}) exceeds slice byte length {}",
                    tag.len
                ),
            ));
        }

        let alloc_base_addr = self.allocs[&tag.alloc_id].base_addr;
        let slice_addr = alloc_base_addr.wrapping_add(tag.base);
        if tag.required_align > 1 && slice_addr % tag.required_align != 0 {
            return Err(MemUbFault::new(
                UbKind::MisalignedAccess,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "misaligned capability base 0x{slice_addr:x} violates required align({})",
                    tag.required_align
                ),
            ));
        }
        let access_addr = slice_addr.wrapping_add(byte_offset);
        if elem_align > 1 && access_addr % elem_align != 0 {
            return Err(MemUbFault::new(
                UbKind::MisalignedAccess,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "misaligned load at 0x{access_addr:x} violates natural align({elem_align})"
                ),
            ));
        }

        let abs_start = tag.base + byte_offset;
        let abs_end = abs_start + width;

        if self.concurrent_mode {
            self.record_and_check_race(tag.alloc_id, abs_start, abs_end, false)?;
        }

        let alloc = &self.allocs[&tag.alloc_id];
        if abs_end > alloc.bytes.len() {
            return Err(MemUbFault::new(
                UbKind::OutOfBounds,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "load [{abs_start}..{abs_end}) exceeds backing allocation size {}",
                    alloc.bytes.len()
                ),
            ));
        }

        let mut out = Vec::with_capacity(width);
        for (i, state) in alloc.bytes[abs_start..abs_end].iter().enumerate() {
            match *state {
                InitState::Init(b) => out.push(b),
                InitState::Uninit => {
                    return Err(MemUbFault::new(
                        UbKind::UninitializedRead,
                        Some(tag.alloc_id),
                        Some(byte_offset + i),
                        format!(
                            "reading uninitialized byte at offset {} of alloc#{}",
                            abs_start + i,
                            tag.alloc_id.0
                        ),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Performs a bounds-, provenance-, write-permission-, alignment-, and race-checked byte store.
    pub fn store_bytes(
        &mut self,
        tag_id: TagId,
        byte_offset: usize,
        data: &[u8],
        elem_align: usize,
    ) -> Result<(), MemUbFault> {
        let tag = self.check_tag_usable(tag_id, "store")?;
        if tag.perm == Perm::ReadOnly {
            return Err(MemUbFault::new(
                UbKind::ReadOnlyWrite,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "attempted write through read-only capability tag#{} on alloc#{}",
                    tag_id.0, tag.alloc_id.0
                ),
            ));
        }
        if tag.perm != Perm::ReadWrite && tag.perm != Perm::Owned {
            return Err(MemUbFault::new(
                UbKind::AliasingViolation,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "attempted write through non-writable capability tag#{} (perm={:?})",
                    tag_id.0, tag.perm
                ),
            ));
        }

        let width = data.len();
        let Some(end_off) = byte_offset.checked_add(width) else {
            return Err(MemUbFault::new(
                UbKind::OutOfBounds,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!("byte offset overflow in store (offset={byte_offset}, width={width})"),
            ));
        };
        if end_off > tag.len {
            return Err(MemUbFault::new(
                UbKind::OutOfBounds,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "out-of-bounds store: [{byte_offset}..{end_off}) exceeds slice byte length {}",
                    tag.len
                ),
            ));
        }

        let alloc_base_addr = self.allocs[&tag.alloc_id].base_addr;
        let slice_addr = alloc_base_addr.wrapping_add(tag.base);
        if tag.required_align > 1 && slice_addr % tag.required_align != 0 {
            return Err(MemUbFault::new(
                UbKind::MisalignedAccess,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "misaligned capability base 0x{slice_addr:x} violates required align({})",
                    tag.required_align
                ),
            ));
        }
        let access_addr = slice_addr.wrapping_add(byte_offset);
        if elem_align > 1 && access_addr % elem_align != 0 {
            return Err(MemUbFault::new(
                UbKind::MisalignedAccess,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "misaligned store at 0x{access_addr:x} violates natural align({elem_align})"
                ),
            ));
        }

        let abs_start = tag.base + byte_offset;
        let abs_end = abs_start + width;

        if self.concurrent_mode {
            self.record_and_check_race(tag.alloc_id, abs_start, abs_end, true)?;
        }

        let alloc = self.allocs.get_mut(&tag.alloc_id).unwrap();
        if abs_end > alloc.bytes.len() {
            return Err(MemUbFault::new(
                UbKind::OutOfBounds,
                Some(tag.alloc_id),
                Some(byte_offset),
                format!(
                    "store [{abs_start}..{abs_end}) exceeds backing allocation size {}",
                    alloc.bytes.len()
                ),
            ));
        }
        for (dst, &b) in alloc.bytes[abs_start..abs_end].iter_mut().zip(data.iter()) {
            *dst = InitState::Init(b);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Vector-Clock Concurrency & Atomic Memory Ordering Engine
    // -----------------------------------------------------------------------

    /// Enables per-byte vector-clock race tracking across all live and future allocations.
    pub fn enable_concurrency(&mut self) {
        if self.concurrent_mode {
            return;
        }
        self.concurrent_mode = true;
        for alloc in self.allocs.values_mut() {
            if alloc.race_state.is_none() {
                alloc.race_state = Some(vec![ByteRaceState::default(); alloc.bytes.len()]);
            }
        }
    }

    /// Returns the currently executing logical [`ThreadId`].
    pub fn current_thread(&self) -> ThreadId {
        self.current_thread
    }

    /// Switches execution context to `tid`.
    pub fn set_current_thread(&mut self, tid: ThreadId) {
        self.current_thread = tid;
        self.thread_clocks.entry(tid).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(tid);
            vc
        });
    }

    /// Returns a reference to `tid`'s current vector clock.
    pub fn thread_clock(&self, tid: ThreadId) -> Option<&VectorClock> {
        self.thread_clocks.get(&tid)
    }

    /// Forks a new child thread from `parent`, establishing a fork happens-before edge.
    pub fn fork_thread(&mut self, parent: ThreadId) -> ThreadId {
        self.enable_concurrency();
        let parent_vc = self.thread_clocks.entry(parent).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(parent);
            vc
        });
        parent_vc.tick(parent);
        let mut child_vc = parent_vc.clone();

        let child = ThreadId(self.next_thread_id);
        self.next_thread_id += 1;
        child_vc.tick(child);
        self.thread_clocks.insert(child, child_vc);
        child
    }

    /// Joins `child` back into `parent`, propagating `child`'s vector clock into `parent`.
    pub fn join_thread(&mut self, parent: ThreadId, child: ThreadId) {
        let Some(child_vc) = self.thread_clocks.get(&child).cloned() else {
            return;
        };
        let parent_vc = self.thread_clocks.entry(parent).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(parent);
            vc
        });
        parent_vc.join(&child_vc);
        parent_vc.tick(parent);
    }

    /// Allocates a new atomic cell (`atomic<u32>` / `atomic<u64>`) initialized to `initial`.
    pub fn create_atomic(&mut self, initial: u64) -> AtomicId {
        self.enable_concurrency();
        let id = AtomicId(self.next_atomic_id);
        self.next_atomic_id += 1;
        self.atomics.insert(
            id,
            AtomicLocation {
                id,
                value: initial,
                release_clock: None,
                mod_seq: 0,
            },
        );
        id
    }

    /// Performs an ordered atomic load on `id` from `current_thread`.
    pub fn atomic_load(&mut self, id: AtomicId, order: MemOrder) -> Option<u64> {
        let tid = self.current_thread;
        let t_vc = self.thread_clocks.entry(tid).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(tid);
            vc
        });
        t_vc.tick(tid);

        let loc = self.atomics.get(&id)?;
        let val = loc.value;
        match order {
            MemOrder::Relaxed => {
                // No synchronizes-with edge.
            }
            MemOrder::AcqRel => {
                if let Some(ref rel) = loc.release_clock {
                    t_vc.join(rel);
                }
            }
            MemOrder::SeqCst => {
                if let Some(ref rel) = loc.release_clock {
                    t_vc.join(rel);
                }
                t_vc.join(&self.global_sc_clock);
                self.global_sc_clock.join(t_vc);
            }
        }
        self.atomic_ops_checked += 1;
        Some(val)
    }

    /// Performs an ordered atomic store on `id` from `current_thread`.
    pub fn atomic_store(&mut self, id: AtomicId, val: u64, order: MemOrder) -> bool {
        let tid = self.current_thread;
        let t_vc = self.thread_clocks.entry(tid).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(tid);
            vc
        });
        t_vc.tick(tid);

        let Some(loc) = self.atomics.get_mut(&id) else {
            return false;
        };
        loc.value = val;
        loc.mod_seq += 1;
        match order {
            MemOrder::Relaxed => {
                // Non-RMW relaxed store breaks any prior release sequence and publishes no clock.
                loc.release_clock = None;
            }
            MemOrder::AcqRel => {
                loc.release_clock = Some(t_vc.clone());
            }
            MemOrder::SeqCst => {
                t_vc.join(&self.global_sc_clock);
                self.global_sc_clock.join(t_vc);
                loc.release_clock = Some(t_vc.clone());
            }
        }
        self.atomic_ops_checked += 1;
        true
    }

    /// Performs an ordered atomic read-modify-write (`fetch_add`, etc.) returning the previous value.
    pub fn atomic_rmw(
        &mut self,
        id: AtomicId,
        op: AtomicRmwOp,
        operand: u64,
        order: MemOrder,
    ) -> Option<u64> {
        let tid = self.current_thread;
        let t_vc = self.thread_clocks.entry(tid).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(tid);
            vc
        });
        t_vc.tick(tid);

        let loc = self.atomics.get_mut(&id)?;
        let prev = loc.value;
        let next = match op {
            AtomicRmwOp::Add => prev.wrapping_add(operand),
            AtomicRmwOp::Sub => prev.wrapping_sub(operand),
            AtomicRmwOp::And => prev & operand,
            AtomicRmwOp::Or => prev | operand,
            AtomicRmwOp::Xor => prev ^ operand,
            AtomicRmwOp::Swap => operand,
        };
        loc.value = next;
        loc.mod_seq += 1;

        match order {
            MemOrder::Relaxed => {
                // C++20/Rust release-sequence rule: a relaxed RMW preserves the existing
                // release-sequence clock head without acquiring it into `t_vc`.
            }
            MemOrder::AcqRel => {
                if let Some(ref rel) = loc.release_clock {
                    t_vc.join(rel);
                }
                loc.release_clock = Some(t_vc.clone());
            }
            MemOrder::SeqCst => {
                if let Some(ref rel) = loc.release_clock {
                    t_vc.join(rel);
                }
                t_vc.join(&self.global_sc_clock);
                self.global_sc_clock.join(t_vc);
                loc.release_clock = Some(t_vc.clone());
            }
        }
        self.atomic_ops_checked += 1;
        Some(prev)
    }

    /// Performs an ordered atomic compare-and-swap (`atomic_cas`).
    pub fn atomic_cas(
        &mut self,
        id: AtomicId,
        expected: u64,
        desired: u64,
        order: MemOrder,
    ) -> Option<Result<u64, u64>> {
        let tid = self.current_thread;
        let t_vc = self.thread_clocks.entry(tid).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(tid);
            vc
        });
        t_vc.tick(tid);

        let loc = self.atomics.get_mut(&id)?;
        let prev = loc.value;
        self.atomic_ops_checked += 1;

        if prev == expected {
            loc.value = desired;
            loc.mod_seq += 1;
            match order {
                MemOrder::Relaxed => {}
                MemOrder::AcqRel => {
                    if let Some(ref rel) = loc.release_clock {
                        t_vc.join(rel);
                    }
                    loc.release_clock = Some(t_vc.clone());
                }
                MemOrder::SeqCst => {
                    if let Some(ref rel) = loc.release_clock {
                        t_vc.join(rel);
                    }
                    t_vc.join(&self.global_sc_clock);
                    self.global_sc_clock.join(t_vc);
                    loc.release_clock = Some(t_vc.clone());
                }
            }
            Some(Ok(prev))
        } else {
            // Failure path ordering: Relaxed -> Relaxed, AcqRel -> Acquire, SeqCst -> SeqCst.
            match order {
                MemOrder::Relaxed => {}
                MemOrder::AcqRel => {
                    if let Some(ref rel) = loc.release_clock {
                        t_vc.join(rel);
                    }
                }
                MemOrder::SeqCst => {
                    if let Some(ref rel) = loc.release_clock {
                        t_vc.join(rel);
                    }
                    t_vc.join(&self.global_sc_clock);
                    self.global_sc_clock.join(t_vc);
                }
            }
            Some(Err(prev))
        }
    }

    fn record_and_check_race(
        &mut self,
        alloc_id: AllocId,
        abs_start: usize,
        abs_end: usize,
        is_write: bool,
    ) -> Result<(), MemUbFault> {
        let tid = self.current_thread;
        let t_vc = self.thread_clocks.entry(tid).or_insert_with(|| {
            let mut vc = VectorClock::new();
            vc.tick(tid);
            vc
        });
        let cur_ts = t_vc.get(tid);
        let t_vc_snapshot = t_vc.clone();

        let alloc = self.allocs.get_mut(&alloc_id).unwrap();
        let race_vec = alloc
            .race_state
            .get_or_insert_with(|| vec![ByteRaceState::default(); alloc.bytes.len()]);

        for (offset, cell) in race_vec
            .iter_mut()
            .enumerate()
            .take(abs_end.min(alloc.bytes.len()))
            .skip(abs_start)
        {
            if let Some((tw, cw)) = cell.last_write {
                if tw != tid && t_vc_snapshot.get(tw) < cw {
                    let conflict = if is_write {
                        "write-write"
                    } else {
                        "read-after-write"
                    };
                    return Err(MemUbFault::new(
                        UbKind::DataRace,
                        Some(alloc_id),
                        Some(offset),
                        format!(
                            "unsynchronized {conflict} data race on alloc#{}+{offset}B between thread#{} (epoch {cw}) and thread#{} (observed {})",
                            alloc_id.0,
                            tw.0,
                            tid.0,
                            t_vc_snapshot.get(tw)
                        ),
                    ));
                }
            }
            if is_write {
                for &(tr, cr) in &cell.readers {
                    if tr != tid && t_vc_snapshot.get(tr) < cr {
                        return Err(MemUbFault::new(
                            UbKind::DataRace,
                            Some(alloc_id),
                            Some(offset),
                            format!(
                                "unsynchronized write-after-read data race on alloc#{}+{offset}B between reader thread#{} (epoch {cr}) and writer thread#{} (observed {})",
                                alloc_id.0,
                                tr.0,
                                tid.0,
                                t_vc_snapshot.get(tr)
                            ),
                        ));
                    }
                }
                cell.last_write = Some((tid, cur_ts));
                cell.readers.clear();
            } else {
                // Prune reader entries already ordered before `tid`, then record `(tid, cur_ts)`.
                cell.readers
                    .retain(|&(tr, cr)| tr != tid && t_vc_snapshot.get(tr) < cr);
                cell.readers.push((tid, cur_ts));
            }
        }
        Ok(())
    }
}
