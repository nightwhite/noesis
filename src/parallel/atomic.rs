//! Explicit-Ordering Atomic Primitives (`atomic<u32>` & `atomic<u64>`) + C-ABI Helpers.
//!
//! Maps Noesis's explicit three-tier memory ordering model ([`MemOrder::Relaxed`],
//! [`MemOrder::AcqRel`], [`MemOrder::SeqCst`]) cleanly onto `std::sync::atomic::Ordering`
//! and C11/LLVM `__ATOMIC_*` memory-order constants:
//! - Loads: `Relaxed -> Relaxed`, `AcqRel -> Acquire`, `SeqCst -> SeqCst`
//! - Stores: `Relaxed -> Relaxed`, `AcqRel -> Release`, `SeqCst -> SeqCst`
//! - Read-Modify-Write (`fetch_*`, CAS success): `Relaxed -> Relaxed`, `AcqRel -> AcqRel`, `SeqCst -> SeqCst`
//! - CAS failure: `Relaxed -> Relaxed`, `AcqRel -> Acquire`, `SeqCst -> SeqCst`

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Explicit memory ordering supported by Noesis `atomic<u32>` and `atomic<u64>` operations.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemOrder {
    /// Atomicity only; no inter-thread happens-before ordering constraints.
    Relaxed = 0,
    /// Acquire on loads/CAS-failure, Release on stores, Acquire-Release on RMW/CAS-success.
    AcqRel = 1,
    /// Sequentially consistent total global order across all `SeqCst` operations.
    SeqCst = 2,
}

impl MemOrder {
    /// Parses a `!N2` memory ordering keyword (`relaxed`, `acq_rel`, `seq_cst`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "relaxed" => Some(Self::Relaxed),
            "acq_rel" => Some(Self::AcqRel),
            "seq_cst" => Some(Self::SeqCst),
            _ => None,
        }
    }

    /// Decodes a C-ABI `u32` tag into a [`MemOrder`], defaulting unknown tags to [`Self::SeqCst`].
    #[inline]
    pub fn from_abi(tag: u32) -> Self {
        match tag {
            0 => Self::Relaxed,
            1 => Self::AcqRel,
            _ => Self::SeqCst,
        }
    }

    /// Canonical `!N2` keyword name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::AcqRel => "acq_rel",
            Self::SeqCst => "seq_cst",
        }
    }

    /// Maps to the valid `std::sync::atomic::Ordering` for an atomic load.
    #[inline]
    pub const fn load_ordering(self) -> Ordering {
        match self {
            Self::Relaxed => Ordering::Relaxed,
            Self::AcqRel => Ordering::Acquire,
            Self::SeqCst => Ordering::SeqCst,
        }
    }

    /// Maps to the valid `std::sync::atomic::Ordering` for an atomic store.
    #[inline]
    pub const fn store_ordering(self) -> Ordering {
        match self {
            Self::Relaxed => Ordering::Relaxed,
            Self::AcqRel => Ordering::Release,
            Self::SeqCst => Ordering::SeqCst,
        }
    }

    /// Maps to the valid `std::sync::atomic::Ordering` for a read-modify-write operation.
    #[inline]
    pub const fn rmw_ordering(self) -> Ordering {
        match self {
            Self::Relaxed => Ordering::Relaxed,
            Self::AcqRel => Ordering::AcqRel,
            Self::SeqCst => Ordering::SeqCst,
        }
    }

    /// Maps to the valid `std::sync::atomic::Ordering` for the failure path of `compare_exchange`.
    #[inline]
    pub const fn cas_failure_ordering(self) -> Ordering {
        match self {
            Self::Relaxed => Ordering::Relaxed,
            Self::AcqRel => Ordering::Acquire,
            Self::SeqCst => Ordering::SeqCst,
        }
    }

    /// C11/Clang `__atomic_*` memory-order constant for loads.
    pub const fn c_load_order(self) -> &'static str {
        match self {
            Self::Relaxed => "__ATOMIC_RELAXED",
            Self::AcqRel => "__ATOMIC_ACQUIRE",
            Self::SeqCst => "__ATOMIC_SEQ_CST",
        }
    }

    /// C11/Clang `__atomic_*` memory-order constant for stores.
    pub const fn c_store_order(self) -> &'static str {
        match self {
            Self::Relaxed => "__ATOMIC_RELAXED",
            Self::AcqRel => "__ATOMIC_RELEASE",
            Self::SeqCst => "__ATOMIC_SEQ_CST",
        }
    }

    /// C11/Clang `__atomic_*` memory-order constant for read-modify-write operations.
    pub const fn c_rmw_order(self) -> &'static str {
        match self {
            Self::Relaxed => "__ATOMIC_RELAXED",
            Self::AcqRel => "__ATOMIC_ACQ_REL",
            Self::SeqCst => "__ATOMIC_SEQ_CST",
        }
    }

    /// C11/Clang `__atomic_compare_exchange_n` failure memory-order constant.
    pub const fn c_cas_failure_order(self) -> &'static str {
        match self {
            Self::Relaxed => "__ATOMIC_RELAXED",
            Self::AcqRel => "__ATOMIC_ACQUIRE",
            Self::SeqCst => "__ATOMIC_SEQ_CST",
        }
    }
}

/// Transparent Noesis `atomic<u32>` cell matching C `uint32_t` ABI alignment & layout.
#[repr(transparent)]
#[derive(Debug, Default)]
pub struct NoesisAtomicU32(AtomicU32);

impl NoesisAtomicU32 {
    #[inline]
    pub const fn new(val: u32) -> Self {
        Self(AtomicU32::new(val))
    }

    #[inline]
    pub fn into_inner(self) -> u32 {
        self.0.into_inner()
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut u32 {
        self.0.get_mut()
    }

    #[inline]
    pub fn as_std(&self) -> &AtomicU32 {
        &self.0
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u32 {
        self.0.as_ptr()
    }
}

/// Transparent Noesis `atomic<u64>` cell matching C `uint64_t` ABI alignment & layout.
#[repr(transparent)]
#[derive(Debug, Default)]
pub struct NoesisAtomicU64(AtomicU64);

impl NoesisAtomicU64 {
    #[inline]
    pub const fn new(val: u64) -> Self {
        Self(AtomicU64::new(val))
    }

    #[inline]
    pub fn into_inner(self) -> u64 {
        self.0.into_inner()
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut u64 {
        self.0.get_mut()
    }

    #[inline]
    pub fn as_std(&self) -> &AtomicU64 {
        &self.0
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u64 {
        self.0.as_ptr()
    }
}

/// Common interface implemented by `AtomicU32`, `AtomicU64`, [`NoesisAtomicU32`], and
/// [`NoesisAtomicU64`].
pub trait AtomicCell {
    type Prim: Copy + Eq;

    fn load_ordered(&self, order: MemOrder) -> Self::Prim;
    fn store_ordered(&self, val: Self::Prim, order: MemOrder);
    fn fetch_add_ordered(&self, val: Self::Prim, order: MemOrder) -> Self::Prim;
    fn fetch_sub_ordered(&self, val: Self::Prim, order: MemOrder) -> Self::Prim;
    fn fetch_and_ordered(&self, val: Self::Prim, order: MemOrder) -> Self::Prim;
    fn fetch_or_ordered(&self, val: Self::Prim, order: MemOrder) -> Self::Prim;
    fn fetch_xor_ordered(&self, val: Self::Prim, order: MemOrder) -> Self::Prim;
    fn cas_ordered(
        &self,
        expected: Self::Prim,
        desired: Self::Prim,
        order: MemOrder,
    ) -> Result<Self::Prim, Self::Prim>;
}

impl AtomicCell for AtomicU32 {
    type Prim = u32;

    #[inline]
    fn load_ordered(&self, order: MemOrder) -> u32 {
        self.load(order.load_ordering())
    }

    #[inline]
    fn store_ordered(&self, val: u32, order: MemOrder) {
        self.store(val, order.store_ordering());
    }

    #[inline]
    fn fetch_add_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.fetch_add(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_sub_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.fetch_sub(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_and_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.fetch_and(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_or_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.fetch_or(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_xor_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.fetch_xor(val, order.rmw_ordering())
    }

    #[inline]
    fn cas_ordered(&self, expected: u32, desired: u32, order: MemOrder) -> Result<u32, u32> {
        self.compare_exchange(
            expected,
            desired,
            order.rmw_ordering(),
            order.cas_failure_ordering(),
        )
    }
}

impl AtomicCell for AtomicU64 {
    type Prim = u64;

    #[inline]
    fn load_ordered(&self, order: MemOrder) -> u64 {
        self.load(order.load_ordering())
    }

    #[inline]
    fn store_ordered(&self, val: u64, order: MemOrder) {
        self.store(val, order.store_ordering());
    }

    #[inline]
    fn fetch_add_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.fetch_add(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_sub_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.fetch_sub(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_and_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.fetch_and(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_or_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.fetch_or(val, order.rmw_ordering())
    }

    #[inline]
    fn fetch_xor_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.fetch_xor(val, order.rmw_ordering())
    }

    #[inline]
    fn cas_ordered(&self, expected: u64, desired: u64, order: MemOrder) -> Result<u64, u64> {
        self.compare_exchange(
            expected,
            desired,
            order.rmw_ordering(),
            order.cas_failure_ordering(),
        )
    }
}

impl AtomicCell for NoesisAtomicU32 {
    type Prim = u32;

    #[inline]
    fn load_ordered(&self, order: MemOrder) -> u32 {
        self.0.load_ordered(order)
    }

    #[inline]
    fn store_ordered(&self, val: u32, order: MemOrder) {
        self.0.store_ordered(val, order);
    }

    #[inline]
    fn fetch_add_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.0.fetch_add_ordered(val, order)
    }

    #[inline]
    fn fetch_sub_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.0.fetch_sub_ordered(val, order)
    }

    #[inline]
    fn fetch_and_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.0.fetch_and_ordered(val, order)
    }

    #[inline]
    fn fetch_or_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.0.fetch_or_ordered(val, order)
    }

    #[inline]
    fn fetch_xor_ordered(&self, val: u32, order: MemOrder) -> u32 {
        self.0.fetch_xor_ordered(val, order)
    }

    #[inline]
    fn cas_ordered(&self, expected: u32, desired: u32, order: MemOrder) -> Result<u32, u32> {
        self.0.cas_ordered(expected, desired, order)
    }
}

impl AtomicCell for NoesisAtomicU64 {
    type Prim = u64;

    #[inline]
    fn load_ordered(&self, order: MemOrder) -> u64 {
        self.0.load_ordered(order)
    }

    #[inline]
    fn store_ordered(&self, val: u64, order: MemOrder) {
        self.0.store_ordered(val, order);
    }

    #[inline]
    fn fetch_add_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.0.fetch_add_ordered(val, order)
    }

    #[inline]
    fn fetch_sub_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.0.fetch_sub_ordered(val, order)
    }

    #[inline]
    fn fetch_and_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.0.fetch_and_ordered(val, order)
    }

    #[inline]
    fn fetch_or_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.0.fetch_or_ordered(val, order)
    }

    #[inline]
    fn fetch_xor_ordered(&self, val: u64, order: MemOrder) -> u64 {
        self.0.fetch_xor_ordered(val, order)
    }

    #[inline]
    fn cas_ordered(&self, expected: u64, desired: u64, order: MemOrder) -> Result<u64, u64> {
        self.0.cas_ordered(expected, desired, order)
    }
}

/// Performs an atomic load with explicit [`MemOrder`].
#[inline]
pub fn atomic_load<A: AtomicCell>(atom: &A, order: MemOrder) -> A::Prim {
    atom.load_ordered(order)
}

/// Performs an atomic store with explicit [`MemOrder`].
#[inline]
pub fn atomic_store<A: AtomicCell>(atom: &A, val: A::Prim, order: MemOrder) {
    atom.store_ordered(val, order);
}

/// Performs an atomic fetch-add with explicit [`MemOrder`], returning the previous value.
#[inline]
pub fn atomic_fetch_add<A: AtomicCell>(atom: &A, val: A::Prim, order: MemOrder) -> A::Prim {
    atom.fetch_add_ordered(val, order)
}

/// Performs an atomic fetch-sub with explicit [`MemOrder`], returning the previous value.
#[inline]
pub fn atomic_fetch_sub<A: AtomicCell>(atom: &A, val: A::Prim, order: MemOrder) -> A::Prim {
    atom.fetch_sub_ordered(val, order)
}

/// Performs an atomic fetch-and with explicit [`MemOrder`], returning the previous value.
#[inline]
pub fn atomic_fetch_and<A: AtomicCell>(atom: &A, val: A::Prim, order: MemOrder) -> A::Prim {
    atom.fetch_and_ordered(val, order)
}

/// Performs an atomic fetch-or with explicit [`MemOrder`], returning the previous value.
#[inline]
pub fn atomic_fetch_or<A: AtomicCell>(atom: &A, val: A::Prim, order: MemOrder) -> A::Prim {
    atom.fetch_or_ordered(val, order)
}

/// Performs an atomic fetch-xor with explicit [`MemOrder`], returning the previous value.
#[inline]
pub fn atomic_fetch_xor<A: AtomicCell>(atom: &A, val: A::Prim, order: MemOrder) -> A::Prim {
    atom.fetch_xor_ordered(val, order)
}

/// Performs a strong atomic compare-and-swap with explicit [`MemOrder`].
///
/// Returns `Ok(expected)` on exchange success, or `Err(actual)` if the current value differed.
#[inline]
pub fn atomic_cas<A: AtomicCell>(
    atom: &A,
    expected: A::Prim,
    desired: A::Prim,
    order: MemOrder,
) -> Result<A::Prim, A::Prim> {
    atom.cas_ordered(expected, desired, order)
}

// ============================================================================
// C-ABI Atomic Helpers (for native Noesis kernels and FFI interop)
// ============================================================================

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_load_u32(ptr: *const AtomicU32, order: u32) -> u32 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).load_ordered(MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_store_u32(ptr: *const AtomicU32, val: u32, order: u32) {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).store_ordered(val, MemOrder::from_abi(order)) };
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_add_u32(
    ptr: *const AtomicU32,
    val: u32,
    order: u32,
) -> u32 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_add_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_sub_u32(
    ptr: *const AtomicU32,
    val: u32,
    order: u32,
) -> u32 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_sub_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_and_u32(
    ptr: *const AtomicU32,
    val: u32,
    order: u32,
) -> u32 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_and_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_or_u32(
    ptr: *const AtomicU32,
    val: u32,
    order: u32,
) -> u32 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_or_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_xor_u32(
    ptr: *const AtomicU32,
    val: u32,
    order: u32,
) -> u32 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_xor_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u32`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_cas_u32(
    ptr: *const AtomicU32,
    expected: u32,
    desired: u32,
    order: u32,
) -> bool {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).cas_ordered(expected, desired, MemOrder::from_abi(order)) }.is_ok()
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_load_u64(ptr: *const AtomicU64, order: u32) -> u64 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).load_ordered(MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_store_u64(ptr: *const AtomicU64, val: u64, order: u32) {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).store_ordered(val, MemOrder::from_abi(order)) };
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_add_u64(
    ptr: *const AtomicU64,
    val: u64,
    order: u32,
) -> u64 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_add_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_sub_u64(
    ptr: *const AtomicU64,
    val: u64,
    order: u32,
) -> u64 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_sub_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_and_u64(
    ptr: *const AtomicU64,
    val: u64,
    order: u32,
) -> u64 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_and_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_or_u64(
    ptr: *const AtomicU64,
    val: u64,
    order: u32,
) -> u64 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_or_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_fetch_xor_u64(
    ptr: *const AtomicU64,
    val: u64,
    order: u32,
) -> u64 {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).fetch_xor_ordered(val, MemOrder::from_abi(order)) }
}

/// # Safety
/// `ptr` must be non-null, properly aligned for `u64`, and valid for atomic access.
#[no_mangle]
pub unsafe extern "C" fn noesis_atomic_cas_u64(
    ptr: *const AtomicU64,
    expected: u64,
    desired: u64,
    order: u32,
) -> bool {
    // SAFETY: Caller guarantees valid aligned atomic pointer.
    unsafe { (*ptr).cas_ordered(expected, desired, MemOrder::from_abi(order)) }.is_ok()
}
