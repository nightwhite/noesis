use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use noesis::parallel::{
    atomic_cas, atomic_fetch_add, atomic_fetch_and, atomic_fetch_or, atomic_fetch_sub,
    atomic_fetch_xor, atomic_load, atomic_store, compile_parallel_shared_lib, new_deque,
    noesis_atomic_cas_u32, noesis_atomic_cas_u64, noesis_atomic_fetch_add_u32,
    noesis_atomic_fetch_add_u64, noesis_atomic_load_u32, noesis_atomic_load_u64,
    noesis_atomic_store_u32, noesis_atomic_store_u64, noesis_rt_par_for, noesis_rt_par_join,
    noesis_rt_par_reduce_f64, noesis_rt_par_reduce_i64, parse_and_verify_parallel,
    parse_parallel_module, verify_parallel_module, with_active_pool, DataRaceKind,
    LoadedParallelLib, MemOrder, NoesisAtomicU32, NoesisAtomicU64, ReduceOpTag, StealResult,
    WorkStealingPool, Worker,
};

fn unique_so_path(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "libnoesis_m6_par_{}_{}_{}.so",
        tag,
        std::process::id(),
        n
    ))
}

struct TempSoGuard(PathBuf);
impl Drop for TempSoGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

// ============================================================================
// 1. Chase-Lev Work-Stealing Deque Tests
// ============================================================================

#[test]
fn chase_lev_single_thread_lifo_and_fifo_order() {
    let (worker, stealer) = new_deque::<usize>();
    assert!(worker.is_empty());
    assert!(stealer.is_empty());
    assert_eq!(worker.pop(), None);
    assert_eq!(stealer.steal(), StealResult::Empty);

    for i in 1..=10 {
        worker.push(i);
    }
    assert_eq!(worker.len(), 10);

    // Steals happen FIFO from the top end (1, 2, 3).
    assert_eq!(stealer.steal(), StealResult::Success(1));
    assert_eq!(stealer.steal(), StealResult::Success(2));
    assert_eq!(stealer.steal(), StealResult::Success(3));

    // Pops happen LIFO from the bottom end (10, 9, ..., 4).
    for expected in (4..=10).rev() {
        assert_eq!(worker.pop(), Some(expected));
    }

    assert!(worker.is_empty());
    assert_eq!(worker.pop(), None);
    assert_eq!(stealer.steal(), StealResult::Empty);
}

#[test]
fn chase_lev_dynamic_resize_growth_and_drop_reclamation() {
    let dropped = Arc::new(AtomicUsize::new(0));
    struct DropToken {
        id: usize,
        counter: Arc<AtomicUsize>,
    }
    impl Drop for DropToken {
        fn drop(&mut self) {
            self.counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    let total = 2_048usize;
    {
        let (worker, stealer) = Worker::with_capacity(4);
        assert_eq!(worker.capacity(), 4);

        for id in 0..total {
            worker.push(DropToken {
                id,
                counter: Arc::clone(&dropped),
            });
        }
        assert!(worker.capacity() >= total);
        assert_eq!(worker.len(), total);

        // Steal 500 from the top (FIFO) and pop 500 from the bottom (LIFO).
        for expected in 0..500 {
            let item = stealer.steal_loop().expect("must steal item");
            assert_eq!(item.id, expected);
        }
        for expected in (total - 500..total).rev() {
            let item = worker.pop().expect("must pop item");
            assert_eq!(item.id, expected);
        }
        assert_eq!(dropped.load(Ordering::Acquire), 1_000);
        // Remaining 1,048 items stay in the deque and must be dropped cleanly on Drop.
    }

    assert_eq!(
        dropped.load(Ordering::Acquire),
        total,
        "every pushed element must be dropped exactly once with zero leaks"
    );
}

#[test]
fn chase_lev_eight_thread_100k_push_pop_steal_stress() {
    const TOTAL_TASKS: usize = 100_000;
    const NUM_STEALERS: usize = 7; // 1 owner + 7 stealers = 8 threads total

    let (worker, stealer) = Worker::<usize>::with_capacity(16);
    let seen: Arc<Vec<AtomicU8>> = Arc::new((0..TOTAL_TASKS).map(|_| AtomicU8::new(0)).collect());
    let done_pushing = Arc::new(AtomicUsize::new(0));
    let stolen_count = Arc::new(AtomicUsize::new(0));
    let popped_count = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(NUM_STEALERS + 1));

    let mut handles = Vec::with_capacity(NUM_STEALERS);
    for _ in 0..NUM_STEALERS {
        let s = stealer.clone();
        let seen_c = Arc::clone(&seen);
        let done_c = Arc::clone(&done_pushing);
        let stolen_c = Arc::clone(&stolen_count);
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bar.wait();
            let mut local_stolen = 0usize;
            loop {
                match s.steal() {
                    StealResult::Success(id) => {
                        let prev = seen_c[id].fetch_add(1, Ordering::Relaxed);
                        assert_eq!(prev, 0, "duplicate task {id} observed by stealer!");
                        local_stolen += 1;
                    }
                    StealResult::Retry => std::hint::spin_loop(),
                    StealResult::Empty => {
                        if done_c.load(Ordering::Acquire) == 1 && s.is_empty() {
                            // One extra steal check to ensure full drain.
                            if let StealResult::Success(id) = s.steal() {
                                let prev = seen_c[id].fetch_add(1, Ordering::Relaxed);
                                assert_eq!(prev, 0, "duplicate task {id} observed by stealer!");
                                local_stolen += 1;
                                continue;
                            }
                            break;
                        }
                        thread::yield_now();
                    }
                }
            }
            stolen_c.fetch_add(local_stolen, Ordering::Relaxed);
        }));
    }

    barrier.wait();
    let mut local_popped = 0usize;
    for id in 0..TOTAL_TASKS {
        worker.push(id);
        // Interleave owner pops with pushes to stress Dekker pop/steal races and resizes.
        if id % 3 == 0 {
            if let Some(task) = worker.pop() {
                let prev = seen[task].fetch_add(1, Ordering::Relaxed);
                assert_eq!(prev, 0, "duplicate task {task} observed by owner!");
                local_popped += 1;
            }
        }
    }
    while let Some(task) = worker.pop() {
        let prev = seen[task].fetch_add(1, Ordering::Relaxed);
        assert_eq!(prev, 0, "duplicate task {task} observed by owner drain!");
        local_popped += 1;
    }
    done_pushing.store(1, Ordering::Release);
    popped_count.store(local_popped, Ordering::Relaxed);

    for h in handles {
        h.join().expect("stealer thread panicked");
    }

    let total_exec = popped_count.load(Ordering::Relaxed) + stolen_count.load(Ordering::Relaxed);
    assert_eq!(
        total_exec, TOTAL_TASKS,
        "no tasks may be lost or duplicated"
    );

    for (id, slot) in seen.iter().enumerate() {
        assert_eq!(
            slot.load(Ordering::Relaxed),
            1,
            "task {id} was not executed exactly once"
        );
    }
}

// ============================================================================
// 2. WorkStealingPool Tests (`par_for`, `par_reduce`, `par_join`)
// ============================================================================

#[test]
fn pool_par_for_disjoint_slices_and_edge_cases() {
    for workers in [1usize, 2, 4] {
        let pool = WorkStealingPool::new(workers);
        assert_eq!(pool.num_workers(), workers);

        // Edge cases: len = 0, 1, 7
        let empty_hits = AtomicUsize::new(0);
        pool.par_for(0, 1, |_, _| {
            empty_hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(empty_hits.load(Ordering::Relaxed), 0);

        for len in [1usize, 7, 1_025, 65_536] {
            let out: Vec<AtomicU64> = (0..len).map(|_| AtomicU64::new(0)).collect();
            pool.par_for(len, 0, |start, end| {
                for (i, slot) in out[start..end].iter().enumerate() {
                    let idx = (start + i) as u64;
                    slot.store(idx.wrapping_mul(idx).wrapping_add(7), Ordering::Relaxed);
                }
            });
            for (i, slot) in out.iter().enumerate() {
                let idx = i as u64;
                assert_eq!(
                    slot.load(Ordering::Relaxed),
                    idx.wrapping_mul(idx).wrapping_add(7)
                );
            }
        }
    }
}

#[test]
fn pool_par_reduce_associative_sum_max_min_xor() {
    let pool = WorkStealingPool::new(4);
    let data: Vec<i64> = (0..100_000)
        .map(|i| ((i as i64 * 1_103_515_245 + 12_345) % 100_003) - 50_000)
        .collect();

    // Empty reduction returns identity directly.
    assert_eq!(pool.par_reduce(0, 64, 42i64, |_, _| 999, |a, b| a + b), 42);

    // Sum (with non-zero initial offset 1000)
    let expected_sum: i64 = 1000 + data.iter().copied().sum::<i64>();
    let got_sum = pool.par_reduce(
        data.len(),
        1024,
        1000i64,
        |s, e| data[s..e].iter().copied().sum::<i64>(),
        |a, b| a + b,
    );
    assert_eq!(got_sum, expected_sum);

    // Max
    let expected_max = data.iter().copied().max().unwrap();
    let got_max = pool.par_reduce(
        data.len(),
        512,
        i64::MIN,
        |s, e| data[s..e].iter().copied().max().unwrap(),
        i64::max,
    );
    assert_eq!(got_max, expected_max);

    // Min
    let expected_min = data.iter().copied().min().unwrap();
    let got_min = pool.par_reduce(
        data.len(),
        512,
        i64::MAX,
        |s, e| data[s..e].iter().copied().min().unwrap(),
        i64::min,
    );
    assert_eq!(got_min, expected_min);

    // Bitwise XOR
    let expected_xor = data.iter().copied().fold(0i64, |acc, x| acc ^ x);
    let got_xor = pool.par_reduce(
        data.len(),
        256,
        0i64,
        |s, e| data[s..e].iter().copied().fold(0i64, |acc, x| acc ^ x),
        |a, b| a ^ b,
    );
    assert_eq!(got_xor, expected_xor);
}

#[test]
fn pool_nested_recursive_par_join_fib_mergesort_and_sum() {
    let pool = WorkStealingPool::new(4);

    // 1. Deeply recursive parallel Fibonacci (thousands of nested `par_join` calls -> zero deadlock)
    fn par_fib(pool: &WorkStealingPool, n: u64) -> u64 {
        if n <= 14 {
            fn seq_fib(k: u64) -> u64 {
                if k <= 1 {
                    k
                } else {
                    seq_fib(k - 1) + seq_fib(k - 2)
                }
            }
            return seq_fib(n);
        }
        let (a, b) = pool.par_join(|| par_fib(pool, n - 1), || par_fib(pool, n - 2));
        a + b
    }
    assert_eq!(par_fib(&pool, 28), 317_811);

    // 2. Parallel divide-and-conquer mergesort using disjoint `split_at_mut` + nested `par_join`
    fn par_mergesort(pool: &WorkStealingPool, data: &mut [u64]) {
        const THRESHOLD: usize = 512;
        if data.len() <= THRESHOLD {
            data.sort_unstable();
            return;
        }
        let mid = data.len() / 2;
        let (left, right) = data.split_at_mut(mid);
        pool.par_join(|| par_mergesort(pool, left), || par_mergesort(pool, right));
        let mut merged = Vec::with_capacity(left.len() + right.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < left.len() && j < right.len() {
            if left[i] <= right[j] {
                merged.push(left[i]);
                i += 1;
            } else {
                merged.push(right[j]);
                j += 1;
            }
        }
        merged.extend_from_slice(&left[i..]);
        merged.extend_from_slice(&right[j..]);
        data.copy_from_slice(&merged);
    }

    let mut values: Vec<u64> = (0..32_768u64)
        .map(|i| i.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1))
        .collect();
    let mut expected = values.clone();
    expected.sort_unstable();

    par_mergesort(&pool, &mut values);
    assert_eq!(values, expected);

    // 3. Recursive divide-and-conquer sum
    fn par_slice_sum(pool: &WorkStealingPool, s: &[u64]) -> u64 {
        if s.len() <= 256 {
            return s.iter().copied().fold(0u64, u64::wrapping_add);
        }
        let (l, r) = s.split_at(s.len() / 2);
        let (sl, sr) = pool.par_join(|| par_slice_sum(pool, l), || par_slice_sum(pool, r));
        sl.wrapping_add(sr)
    }
    let expected_sum = expected.iter().copied().fold(0u64, u64::wrapping_add);
    assert_eq!(par_slice_sum(&pool, &values), expected_sum);
}

#[test]
fn pool_panic_propagation_and_clean_recovery() {
    let pool = WorkStealingPool::new(4);

    // Panic in left branch
    let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.par_join(
            || -> usize { panic!("left-branch-boom") },
            || -> usize {
                let mut acc = 0usize;
                for i in 0..10_000 {
                    acc = acc.wrapping_add(i);
                }
                acc
            },
        )
    }));
    assert!(r1.is_err());

    // Panic in right branch
    let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.par_join(
            || -> usize { 123 },
            || -> usize { panic!("right-branch-boom") },
        )
    }));
    assert!(r2.is_err());

    // Pool remains completely healthy and responsive afterward.
    let sum = pool.par_reduce(
        10_000,
        128,
        0u64,
        |s, e| (s as u64..e as u64).sum(),
        |a, b| a + b,
    );
    assert_eq!(sum, 10_000 * 9_999 / 2);
}

#[test]
fn pool_concurrent_external_callers() {
    let pool = Arc::new(WorkStealingPool::new(4));
    let mut callers = Vec::new();
    for tid in 0..4u64 {
        let p = Arc::clone(&pool);
        callers.push(thread::spawn(move || {
            for round in 0..10u64 {
                let n = 4_096usize;
                let base = tid * 100 + round;
                let got = p.par_reduce(
                    n,
                    64,
                    0u64,
                    |s, e| (s..e).map(|i| i as u64 + base).sum::<u64>(),
                    |a, b| a + b,
                );
                let expected: u64 = (0..n).map(|i| i as u64 + base).sum();
                assert_eq!(got, expected);
            }
        }));
    }
    for h in callers {
        h.join().expect("caller thread panicked");
    }
}

// ============================================================================
// 3. `atomic<u32>` & `atomic<u64>` Explicit Memory Ordering Tests
// ============================================================================

#[test]
fn atomic_u32_and_u64_all_ops_orderings_and_c_abi_helpers() {
    for order in [MemOrder::Relaxed, MemOrder::AcqRel, MemOrder::SeqCst] {
        // u32 operations
        let a32 = NoesisAtomicU32::new(10);
        assert_eq!(atomic_load(&a32, order), 10);
        atomic_store(&a32, 0b1010, order);
        assert_eq!(atomic_fetch_add(&a32, 5, order), 0b1010);
        assert_eq!(atomic_fetch_sub(&a32, 3, order), 15);
        assert_eq!(atomic_fetch_or(&a32, 0b0011, order), 12);
        assert_eq!(atomic_fetch_and(&a32, 0b1101, order), 15);
        assert_eq!(atomic_fetch_xor(&a32, 0b1111, order), 13);
        assert_eq!(atomic_load(&a32, order), 2);
        assert_eq!(atomic_cas(&a32, 99, 77, order), Err(2));
        assert_eq!(atomic_cas(&a32, 2, 77, order), Ok(2));
        assert_eq!(atomic_load(&a32, order), 77);

        // u64 operations
        let a64 = NoesisAtomicU64::new(1_000_000_000_000);
        assert_eq!(atomic_load(&a64, order), 1_000_000_000_000);
        atomic_store(&a64, 0xFF00, order);
        assert_eq!(atomic_fetch_add(&a64, 0x0010, order), 0xFF00);
        assert_eq!(atomic_fetch_sub(&a64, 0x0010, order), 0xFF10);
        assert_eq!(atomic_fetch_or(&a64, 0x00AA, order), 0xFF00);
        assert_eq!(atomic_fetch_and(&a64, 0x0FFF, order), 0xFFAA);
        assert_eq!(atomic_fetch_xor(&a64, 0x0F0F, order), 0x0FAA);
        assert_eq!(atomic_load(&a64, order), 0x00A5);
        assert_eq!(atomic_cas(&a64, 0x0000, 0x1234, order), Err(0x00A5));
        assert_eq!(atomic_cas(&a64, 0x00A5, 0x1234, order), Ok(0x00A5));
        assert_eq!(atomic_load(&a64, order), 0x1234);

        // C-ABI helpers directly on std AtomicU32 / AtomicU64
        let raw32 = AtomicU32::new(0);
        let raw64 = AtomicU64::new(0);
        let tag = order as u32;
        unsafe {
            noesis_atomic_store_u32(&raw32, 40, tag);
            assert_eq!(noesis_atomic_fetch_add_u32(&raw32, 2, tag), 40);
            assert_eq!(noesis_atomic_load_u32(&raw32, tag), 42);
            assert!(!noesis_atomic_cas_u32(&raw32, 1, 99, tag));
            assert!(noesis_atomic_cas_u32(&raw32, 42, 99, tag));
            assert_eq!(noesis_atomic_load_u32(&raw32, tag), 99);

            noesis_atomic_store_u64(&raw64, 500, tag);
            assert_eq!(noesis_atomic_fetch_add_u64(&raw64, 25, tag), 500);
            assert_eq!(noesis_atomic_load_u64(&raw64, tag), 525);
            assert!(!noesis_atomic_cas_u64(&raw64, 0, 777, tag));
            assert!(noesis_atomic_cas_u64(&raw64, 525, 777, tag));
            assert_eq!(noesis_atomic_load_u64(&raw64, tag), 777);
        }
    }
}

#[test]
fn atomic_u32_multithread_hammer_fetch_add_and_cas() {
    const THREADS: usize = 8;
    const ITERS: u32 = 25_000;

    for order in [MemOrder::Relaxed, MemOrder::AcqRel, MemOrder::SeqCst] {
        let fetch_counter = Arc::new(NoesisAtomicU32::new(0));
        let cas_counter = Arc::new(NoesisAtomicU32::new(0));
        let bar = Arc::new(Barrier::new(THREADS));

        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let fc = Arc::clone(&fetch_counter);
            let cc = Arc::clone(&cas_counter);
            let b = Arc::clone(&bar);
            handles.push(thread::spawn(move || {
                b.wait();
                for _ in 0..ITERS {
                    atomic_fetch_add(fc.as_ref(), 1, order);
                    let mut cur = atomic_load(cc.as_ref(), order);
                    loop {
                        match atomic_cas(cc.as_ref(), cur, cur + 1, order) {
                            Ok(_) => break,
                            Err(actual) => cur = actual,
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let expected = THREADS as u32 * ITERS;
        assert_eq!(
            atomic_load(fetch_counter.as_ref(), MemOrder::SeqCst),
            expected
        );
        assert_eq!(
            atomic_load(cas_counter.as_ref(), MemOrder::SeqCst),
            expected
        );
    }
}

#[test]
fn atomic_u64_multithread_hammer_and_acq_rel_publication() {
    const THREADS: usize = 8;
    const ITERS: u64 = 20_000;

    let sum_counter = Arc::new(NoesisAtomicU64::new(0));
    let bitmask = Arc::new(NoesisAtomicU64::new(0));
    let cas_max = Arc::new(NoesisAtomicU64::new(0));
    let bar = Arc::new(Barrier::new(THREADS));

    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS as u64 {
        let sc = Arc::clone(&sum_counter);
        let bm = Arc::clone(&bitmask);
        let cm = Arc::clone(&cas_max);
        let b = Arc::clone(&bar);
        handles.push(thread::spawn(move || {
            b.wait();
            atomic_fetch_or(bm.as_ref(), 1u64 << tid, MemOrder::AcqRel);
            for k in 1..=ITERS {
                atomic_fetch_add(sc.as_ref(), 1, MemOrder::Relaxed);
                let cand = tid * 1_000_000 + k;
                let mut cur = atomic_load(cm.as_ref(), MemOrder::AcqRel);
                while cand > cur {
                    match atomic_cas(cm.as_ref(), cur, cand, MemOrder::AcqRel) {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(
        atomic_load(sum_counter.as_ref(), MemOrder::SeqCst),
        THREADS as u64 * ITERS
    );
    assert_eq!(
        atomic_load(bitmask.as_ref(), MemOrder::SeqCst),
        (1u64 << THREADS) - 1
    );
    assert_eq!(
        atomic_load(cas_max.as_ref(), MemOrder::SeqCst),
        (THREADS as u64 - 1) * 1_000_000 + ITERS
    );

    // Classic AcqRel release-acquire publication test across 1,000 handshakes.
    let payload = Arc::new(NoesisAtomicU64::new(0));
    let ready = Arc::new(NoesisAtomicU32::new(0));
    let p_tx = Arc::clone(&payload);
    let r_tx = Arc::clone(&ready);
    let producer = thread::spawn(move || {
        for round in 1..=1_000u64 {
            atomic_store(p_tx.as_ref(), round * 0x1234_5678, MemOrder::Relaxed);
            atomic_store(r_tx.as_ref(), round as u32, MemOrder::AcqRel);
            while atomic_load(r_tx.as_ref(), MemOrder::AcqRel) != 0 {
                std::hint::spin_loop();
            }
        }
    });
    for round in 1..=1_000u64 {
        while atomic_load(ready.as_ref(), MemOrder::AcqRel) != round as u32 {
            std::hint::spin_loop();
        }
        assert_eq!(
            atomic_load(payload.as_ref(), MemOrder::Relaxed),
            round * 0x1234_5678
        );
        atomic_store(ready.as_ref(), 0, MemOrder::AcqRel);
    }
    producer.join().unwrap();
}

// ============================================================================
// 4. Compile-Time Data-Race Freedom Verifier Tests (`E3007`)
// ============================================================================

#[test]
fn verifier_rejects_shared_mut_invariant_index_in_par_for() {
    let const_idx = "\
!N2
fn bad_const_write %out:mut<f64> %n:usize -> void
  par_for %i 0 %n
    st %out 0 1.0
  end
  ret
end
";
    let err = parse_and_verify_parallel(const_idx).expect_err("must reject constant index write");
    assert_eq!(err.code, "E3007");
    assert_eq!(err.race_kind, Some(DataRaceKind::NonInjectiveParallelStore));
    let json = err.to_json();
    assert!(json.contains("\"code\":\"E3007\""), "json={json}");

    let invariant_idx = "\
!N2
fn bad_inv_write %out:mut<u64> %k:usize %n:usize -> void
  par_for %i 0 %n
    %v:u64 = cast u64 %i
    st %out %k %v
  end
  ret
end
";
    let err2 =
        parse_and_verify_parallel(invariant_idx).expect_err("must reject invariant index write");
    assert_eq!(err2.code, "E3007");
    assert_eq!(
        err2.race_kind,
        Some(DataRaceKind::NonInjectiveParallelStore)
    );
}

#[test]
fn verifier_rejects_aliased_non_injective_index_in_par_for() {
    // 1. Right-shift collapses 2 adjacent indices into the same slot.
    let shr_race = "\
!N2
fn bad_shr %out:mut<u64> %n:usize -> void
  par_for %i 0 %n
    %idx:usize = shr %i 1
    st %out %idx 42
  end
  ret
end
";
    let e1 = parse_and_verify_parallel(shr_race).expect_err("must reject shr-aliased store");
    assert_eq!(e1.code, "E3007");
    assert_eq!(e1.race_kind, Some(DataRaceKind::NonInjectiveParallelStore));

    // 2. Modulo/remainder maps many indices to `[0..4)`.
    let rem_race = "\
!N2
fn bad_rem %out:mut<u64> %n:usize -> void
  par_for %i 0 %n
    %idx:usize = rem %i 4
    st %out %idx 1
  end
  ret
end
";
    let e2 = parse_and_verify_parallel(rem_race).expect_err("must reject rem-aliased store");
    assert_eq!(e2.code, "E3007");

    // 3. Indirect scatter index loaded from `ro<usize>` may contain duplicates.
    let scatter_race = "\
!N2
fn bad_scatter %indices:ro<usize> %out:mut<f64> %n:usize -> void
  par_for %i 0 %n
    %dst:usize = ld %indices %i
    st %out %dst 1.0
  end
  ret
end
";
    let e3 =
        parse_and_verify_parallel(scatter_race).expect_err("must reject indirect scatter race");
    assert_eq!(e3.code, "E3007");
}

#[test]
fn verifier_rejects_overlapping_neighbor_access_in_par_for() {
    // Stencil hazard: iteration `i` writes `buf[i]` while concurrently reading `buf[i + 1]`.
    let stencil_race = "\
!N2
fn bad_stencil %buf:mut<f64> %n:usize -> void
  par_for %i 0 %n
    %next:usize = add %i 1
    %v:f64 = ld %buf %next
    st %buf %i %v
  end
  ret
end
";
    let err =
        parse_and_verify_parallel(stencil_race).expect_err("must reject overlapping neighbor race");
    assert_eq!(err.code, "E3007");
    assert_eq!(err.race_kind, Some(DataRaceKind::OverlappingMutSliceAccess));
}

#[test]
fn verifier_rejects_shared_var_mutation_across_threads() {
    // 1. Mutating outer `var` inside `par_for`
    let var_in_par_for = "\
!N2
fn bad_var_for %a:ro<u64> -> u64
  %n:usize = len %a
  var %sum:u64 = 0
  par_for %i 0 %n
    %x:u64 = ld %a %i
    %next:u64 = add %sum %x
    set %sum = %next
  end
  ret %sum
end
";
    let e1 = parse_and_verify_parallel(var_in_par_for).expect_err("must reject var set in par_for");
    assert_eq!(e1.code, "E3007");
    assert_eq!(e1.race_kind, Some(DataRaceKind::SharedVarMutation));

    // 2. Mutating outer `var` inside `par_reduce`
    let var_in_par_reduce = "\
!N2
fn bad_var_reduce %a:ro<u64> -> u64
  %n:usize = len %a
  var %count:u64 = 0
  %s:u64 = par_reduce add 0 %n %i
    %v:u64 = ld %a %i
    %c1:u64 = add %count 1
    set %count = %c1
    yield %v
  ret %s
end
";
    let e2 = parse_and_verify_parallel(var_in_par_reduce)
        .expect_err("must reject var set in par_reduce");
    assert_eq!(e2.code, "E3007");
    assert_eq!(e2.race_kind, Some(DataRaceKind::SharedVarMutation));

    // 3. Mutating outer `var` in both arms of `par_join`
    let var_in_par_join = "\
!N2
fn bad_var_join -> u64
  var %shared:u64 = 0
  par_join
    set %shared = 1
  ||
    set %shared = 2
  end
  ret %shared
end
";
    let e3 =
        parse_and_verify_parallel(var_in_par_join).expect_err("must reject shared var in par_join");
    assert_eq!(e3.code, "E3007");
    assert_eq!(e3.race_kind, Some(DataRaceKind::SharedVarMutation));
}

#[test]
fn verifier_rejects_same_mut_slice_in_both_par_join_arms() {
    let bad_join = "\
!N2
fn bad_join_mut %buf:mut<f64> -> void
  par_join
    st %buf 0 1.0
  ||
    st %buf 1 2.0
  end
  ret
end
";
    let err =
        parse_and_verify_parallel(bad_join).expect_err("must reject shared mut<T> in par_join");
    assert_eq!(err.code, "E3007");
    assert_eq!(err.race_kind, Some(DataRaceKind::SharedMutInParJoin));
    assert!(err.hint.contains("split_mut"));
}

#[test]
fn verifier_rejects_unpartitioned_mut_call_split_in_loop_and_reduce_store() {
    // 1. Passing unpartitioned `mut<T>` to `call` inside `par_for`
    let bad_call = "\
!N2
fn helper %s:mut<f64> -> void
  st %s 0 1.0
  ret
end

fn caller %buf:mut<f64> %n:usize -> void
  par_for %i 0 %n
    call helper %buf
  end
  ret
end
";
    let e1 =
        parse_and_verify_parallel(bad_call).expect_err("must reject mut<T> call inside par_for");
    assert_eq!(e1.code, "E3007");
    assert_eq!(
        e1.race_kind,
        Some(DataRaceKind::UnpartitionedMutSliceCapture)
    );

    // 2. `split_mut` inside `par_for`
    let bad_split = "\
!N2
fn bad_split_loop %buf:mut<f64> %n:usize -> void
  par_for %i 0 %n
    split_mut %buf 1 -> %l %r
    st %l 0 1.0
  end
  ret
end
";
    let e2 =
        parse_and_verify_parallel(bad_split).expect_err("must reject split_mut inside par_for");
    assert_eq!(e2.code, "E3007");
    assert_eq!(e2.race_kind, Some(DataRaceKind::SharedMutSplitInLoop));

    // 3. `st` inside `par_reduce`
    let bad_red_st = "\
!N2
fn bad_red_st %a:ro<f64> %out:mut<f64> -> f64
  %n:usize = len %a
  %acc:f64 = par_reduce add 0.0 %n %i
    %v:f64 = ld %a %i
    st %out %i %v
    yield %v
  ret %acc
end
";
    let e3 = parse_and_verify_parallel(bad_red_st).expect_err("must reject st inside par_reduce");
    assert_eq!(e3.code, "E3007");
    assert_eq!(e3.race_kind, Some(DataRaceKind::MutSliceWriteInParReduce));
}

#[test]
fn verifier_accepts_disjoint_par_for_atomic_ro_and_split_mut_par_join() {
    let valid_src = "\
!N2
fn fill_half %dst:mut<f64> %val:f64 -> void
  %n:usize = len %dst
  par_for %i 0 %n
    st %dst %i %val
  end
  ret
end

fn full_verified_suite %src:ro<f64> %out:mut<f64> %mat:mut<f64> %cnt:atomic<u64> %rows:usize %cols:usize -> f64
  %n:usize = len %src
  %m:usize = len %out
  guard <= %n %m

  // 1. Disjoint pointwise + in-place RMW + atomic counter inside par_for
  par_for %i 0 %n
    %x:f64 = ld %src %i
    %prev:f64 = ld %out %i
    %y:f64 = fma %x 2.0 %prev
    st %out %i %y
    atomic_fetch_add %cnt 1 relaxed
  end

  // 2. 2D row-major disjoint writes inside par_for + inner for_range
  par_for %r 0 %rows
    %row_off:usize = mul %r %cols
    for_range %c 0 %cols
      %idx:usize = add %row_off %c
      %val:f64 = cast f64 %idx
      st %mat %idx %val
    end
  end

  // 3. Disjoint split_mut + par_join calling helper on separate halves
  %mid:usize = shr %m 1
  split_mut %out %mid -> %left %right
  par_join
    call fill_half %left 3.5
  ||
    call fill_half %right 7.5
  end

  // 4. Pure par_reduce over ro<f64> + atomic count
  %total:f64 = par_reduce add 0.0 %n %k
    %v:f64 = ld %src %k
    %old:u64 = atomic_fetch_add %cnt 1 acq_rel
    yield %v
  ret %total
end
";
    let module = parse_parallel_module(valid_src).expect("must parse");
    let cert = verify_parallel_module(&module).expect("must pass data-race proof");
    assert_eq!(cert.functions_verified, 2);
    assert_eq!(cert.par_for_verified, 3);
    assert_eq!(cert.par_reduce_verified, 1);
    assert_eq!(cert.par_join_verified, 1);
    assert_eq!(cert.atomic_ops_verified, 2);
    assert_eq!(cert.disjoint_splits_verified, 1);
}

#[test]
fn verifier_accepts_strided_and_nested_split_mut_par_join() {
    let src = "\
!N2
fn strided_pairs %out:mut<u64> %pairs:usize -> void
  par_for %i 0 %pairs
    %base:usize = mul %i 2
    %next:usize = add %base 1
    %v0:u64 = cast u64 %base
    %v1:u64 = cast u64 %next
    st %out %base %v0
    st %out %next %v1
  end
  ret
end

fn four_way_join %buf:mut<u64> -> void
  %n:usize = len %buf
  %m2:usize = shr %n 1
  split_mut %buf %m2 -> %h0 %h1
  %m1:usize = shr %m2 1
  split_mut %h0 %m1 -> %q0 %q1
  %l1:usize = len %h1
  %m3:usize = shr %l1 1
  split_mut %h1 %m3 -> %q2 %q3
  par_join
    par_join
      %n0:usize = len %q0
      par_for %i 0 %n0
        st %q0 %i 10
      end
    ||
      %n1:usize = len %q1
      par_for %i 0 %n1
        st %q1 %i 20
      end
    end
  ||
    par_join
      %n2:usize = len %q2
      par_for %i 0 %n2
        st %q2 %i 30
      end
    ||
      %n3:usize = len %q3
      par_for %i 0 %n3
        st %q3 %i 40
      end
    end
  end
  ret
end
";
    let (_, cert) = parse_and_verify_parallel(src).expect("must verify strided + 4-way split");
    assert_eq!(cert.par_for_verified, 5);
    assert_eq!(cert.par_join_verified, 3);
    assert_eq!(cert.disjoint_splits_verified, 3);
}

// ============================================================================
// 5. Native End-to-End Compiled `!N2` Kernel Tests (`clang-18` + `dlopen`)
// ============================================================================

#[test]
fn native_compiled_par_for_kernel_matches_sequential_reference() {
    let src = "\
!N2
fn par_saxpy_poly %x:ro<f64> %y:ro<f64> %out:mut<f64> %alpha:f64 -> void
  %nx:usize = len %x
  %ny:usize = len %y
  %no:usize = len %out
  %m0:usize = min %nx %ny
  %n:usize = min %m0 %no
  par_for %i 0 %n
    %vx:f64 = ld %x %i
    %vy:f64 = ld %y %i
    %t0:f64 = fma %alpha %vx %vy
    %t1:f64 = mul %t0 %t0
    %t2:f64 = add %t1 1.25
    st %out %i %t2
  end
  ret
end
";
    let so_path = unique_so_path("par_for");
    let _guard = TempSoGuard(so_path.clone());
    let artifacts =
        compile_parallel_shared_lib(src, "noesis", &so_path).expect("native compile must succeed");
    assert_eq!(artifacts.certificate.par_for_verified, 1);

    let lib = LoadedParallelLib::load(&so_path).expect("dlopen + vtable bind must succeed");
    type KernelFn =
        unsafe extern "C" fn(*const f64, usize, *const f64, usize, *mut f64, usize, f64);
    let func: KernelFn = unsafe { lib.get_symbol("noesis_par_saxpy_poly") }.unwrap();

    let n = 100_000usize;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.001 - 25.0).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i % 97) as f64) * 0.125).collect();
    let mut out = vec![0.0f64; n];
    let alpha = 2.75f64;

    unsafe {
        func(
            x.as_ptr(),
            x.len(),
            y.as_ptr(),
            y.len(),
            out.as_mut_ptr(),
            out.len(),
            alpha,
        );
    }

    for i in 0..n {
        let t0 = alpha.mul_add(x[i], y[i]);
        let expected = t0 * t0 + 1.25;
        assert!(
            (out[i] - expected).abs() <= 1e-11 * expected.abs().max(1.0),
            "mismatch at {i}: got={}, expected={expected}",
            out[i]
        );
    }
}

#[test]
fn native_compiled_par_reduce_f64_and_i64_kernels_match_reference() {
    let src = "\
!N2
fn par_dot_f64 %a:ro<f64> %b:ro<f64> -> f64
  %na:usize = len %a
  %nb:usize = len %b
  %n:usize = min %na %nb
  %acc:f64 = par_reduce add 0.0 %n %i
    %va:f64 = ld %a %i
    %vb:f64 = ld %b %i
    %prod:f64 = mul %va %vb
    yield %prod
  ret %acc
end

fn par_max_i64 %xs:ro<i64> -> i64
  %n:usize = len %xs
  %m:i64 = par_reduce max -9223372036854775807 %n %i
    %v:i64 = ld %xs %i
    yield %v
  ret %m
end

fn par_xor_u64 %xs:ro<u64> -> u64
  %n:usize = len %xs
  %x:u64 = par_reduce xor 0 %n %i
    %v:u64 = ld %xs %i
    yield %v
  ret %x
end
";
    let so_path = unique_so_path("par_reduce");
    let _guard = TempSoGuard(so_path.clone());
    let artifacts =
        compile_parallel_shared_lib(src, "noesis", &so_path).expect("native compile must succeed");
    assert_eq!(artifacts.certificate.par_reduce_verified, 3);

    let lib = LoadedParallelLib::load(&so_path).expect("dlopen must succeed");
    let fn_dot: unsafe extern "C" fn(*const f64, usize, *const f64, usize) -> f64 =
        unsafe { lib.get_symbol("noesis_par_dot_f64") }.unwrap();
    let fn_max: unsafe extern "C" fn(*const i64, usize) -> i64 =
        unsafe { lib.get_symbol("noesis_par_max_i64") }.unwrap();
    let fn_xor: unsafe extern "C" fn(*const u64, usize) -> u64 =
        unsafe { lib.get_symbol("noesis_par_xor_u64") }.unwrap();

    let n = 120_000usize;
    let a: Vec<f64> = (0..n).map(|i| ((i % 31) as f64) * 0.5 - 7.0).collect();
    let b: Vec<f64> = (0..n).map(|i| ((i % 17) as f64) * 0.25 + 1.0).collect();
    let expected_dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let got_dot = unsafe { fn_dot(a.as_ptr(), a.len(), b.as_ptr(), b.len()) };
    assert!(
        (got_dot - expected_dot).abs() <= 1e-8 * expected_dot.abs().max(1.0),
        "dot mismatch: got={got_dot}, expected={expected_dot}"
    );

    let ints: Vec<i64> = (0..n)
        .map(|i| ((i as i64 * 48_271 + 17) % 1_000_003) - 500_000)
        .collect();
    let expected_max = ints.iter().copied().max().unwrap();
    let got_max = unsafe { fn_max(ints.as_ptr(), ints.len()) };
    assert_eq!(got_max, expected_max);

    let uints: Vec<u64> = (0..n)
        .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A)
        .collect();
    let expected_xor = uints.iter().copied().fold(0u64, |acc, x| acc ^ x);
    let got_xor = unsafe { fn_xor(uints.as_ptr(), uints.len()) };
    assert_eq!(got_xor, expected_xor);
}

#[test]
fn native_compiled_split_mut_par_join_kernel_matches_reference() {
    let src = "\
!N2
fn transform_slice %dst:mut<u64> %scale:u64 %bias:u64 -> void
  %n:usize = len %dst
  par_for %i 0 %n
    %v:u64 = ld %dst %i
    %t0:u64 = mul %v %scale
    %t1:u64 = add %t0 %bias
    st %dst %i %t1
  end
  ret
end

fn split_join_transform %buf:mut<u64> %mid:usize -> void
  %n:usize = len %buf
  guard <= %mid %n
  split_mut %buf %mid -> %left %right
  par_join
    call transform_slice %left 3 11
  ||
    call transform_slice %right 5 29
  end
  ret
end
";
    let so_path = unique_so_path("par_join");
    let _guard = TempSoGuard(so_path.clone());
    let artifacts =
        compile_parallel_shared_lib(src, "noesis", &so_path).expect("native compile must succeed");
    assert_eq!(artifacts.certificate.par_join_verified, 1);
    assert_eq!(artifacts.certificate.disjoint_splits_verified, 1);

    let lib = LoadedParallelLib::load(&so_path).expect("dlopen must succeed");
    let func: unsafe extern "C" fn(*mut u64, usize, usize) =
        unsafe { lib.get_symbol("noesis_split_join_transform") }.unwrap();

    let n = 50_000usize;
    let mid = 19_321usize;
    let mut data: Vec<u64> = (0..n as u64).collect();
    let expected: Vec<u64> = (0..n as u64)
        .map(|i| {
            if (i as usize) < mid {
                i * 3 + 11
            } else {
                i * 5 + 29
            }
        })
        .collect();

    unsafe {
        func(data.as_mut_ptr(), data.len(), mid);
    }
    assert_eq!(data, expected);
}

#[test]
fn native_compiled_atomic_u64_and_u32_parallel_kernel() {
    // Combines `par_for` + `atomic_fetch_add` (relaxed) + lock-free `atomic_cas` max loop (acq_rel)
    // + `atomic_load`/`atomic_store` (seq_cst) in native machine code!
    let src = "\
!N2
fn parallel_atomic_stats %xs:ro<u64> %count_even:atomic<u32> %sum_all:atomic<u64> %max_val:atomic<u64> -> u64
  %n:usize = len %xs
  atomic_store %count_even 0 seq_cst
  atomic_store %sum_all 0 seq_cst
  atomic_store %max_val 0 seq_cst

  par_for %i 0 %n
    %v:u64 = ld %xs %i
    atomic_fetch_add %sum_all %v relaxed

    %lsb:u64 = and %v 1
    %is_even:bool = eq %lsb 0
    if_cond %is_even
      atomic_fetch_add %count_even 1 relaxed
    end

    // Lock-free atomic CAS max update (`acq_rel`)
    var %done:usize = 0
    while_lt %done 1
      %cur:u64 = atomic_load %max_val acq_rel
      %gt_cur:bool = gt %v %cur
      if_cond %gt_cur
        %swapped:bool = atomic_cas %max_val %cur %v acq_rel
        if_cond %swapped
          set %done = 1
        end
      else
        set %done = 1
      end
    end
  end

  %final_sum:u64 = atomic_load %sum_all seq_cst
  ret %final_sum
end
";
    let so_path = unique_so_path("atomic_par");
    let _guard = TempSoGuard(so_path.clone());
    let artifacts =
        compile_parallel_shared_lib(src, "noesis", &so_path).expect("native compile must succeed");
    assert_eq!(artifacts.certificate.par_for_verified, 1);
    assert!(artifacts.certificate.atomic_ops_verified >= 7);

    let lib = LoadedParallelLib::load(&so_path).expect("dlopen must succeed");
    type AtomicKernelFn =
        unsafe extern "C" fn(*const u64, usize, *mut u32, *mut u64, *mut u64) -> u64;
    let func: AtomicKernelFn = unsafe { lib.get_symbol("noesis_parallel_atomic_stats") }.unwrap();

    let n = 60_000usize;
    let xs: Vec<u64> = (0..n as u64)
        .map(|i| (i.wrapping_mul(2_654_435_761) ^ (i >> 3)) % 10_000_000)
        .collect();
    let expected_sum: u64 = xs.iter().copied().sum();
    let expected_even: u32 = xs.iter().filter(|&&v| v % 2 == 0).count() as u32;
    let expected_max: u64 = xs.iter().copied().max().unwrap();

    let count_even = NoesisAtomicU32::new(999);
    let sum_all = NoesisAtomicU64::new(999);
    let max_val = NoesisAtomicU64::new(999);

    let got_sum = unsafe {
        func(
            xs.as_ptr(),
            xs.len(),
            count_even.as_ptr(),
            sum_all.as_ptr(),
            max_val.as_ptr(),
        )
    };

    assert_eq!(got_sum, expected_sum);
    assert_eq!(atomic_load(&sum_all, MemOrder::SeqCst), expected_sum);
    assert_eq!(atomic_load(&count_even, MemOrder::SeqCst), expected_even);
    assert_eq!(atomic_load(&max_val, MemOrder::SeqCst), expected_max);
}

#[test]
fn native_compiler_refuses_to_compile_data_race_kernel() {
    let racy_src = "\
!N2
fn racy_kernel %out:mut<f64> %n:usize -> void
  par_for %i 0 %n
    st %out 0 3.14
  end
  ret
end
";
    let so_path = unique_so_path("must_not_exist");
    let err = compile_parallel_shared_lib(racy_src, "noesis", &so_path)
        .expect_err("compiler must refuse to compile racy !N2 kernel");
    assert!(err.contains("E3007"), "unexpected error: {err}");
    assert!(
        !so_path.exists(),
        "no .so artifact may be emitted when verification fails"
    );
}

#[test]
fn c_abi_direct_runtime_shims_smoke_test() {
    // Directly invoke `noesis_rt_par_for`, `noesis_rt_par_reduce_f64`, `noesis_rt_par_reduce_i64`,
    // and `noesis_rt_par_join` across the C ABI boundary.
    unsafe extern "C" fn fill_chunk(start: usize, end: usize, ctx: *mut c_void) {
        let ptr = ctx.cast::<u64>();
        for i in start..end {
            unsafe { *ptr.add(i) = (i as u64) * 3 + 1 };
        }
    }

    let mut buf = vec![0u64; 16_384];
    unsafe {
        noesis_rt_par_for(0, buf.len(), 256, fill_chunk, buf.as_mut_ptr().cast());
    }
    for (i, &v) in buf.iter().enumerate() {
        assert_eq!(v, (i as u64) * 3 + 1);
    }

    unsafe extern "C" fn sum_f64_chunk(start: usize, end: usize, ctx: *mut c_void) -> f64 {
        let ptr = ctx.cast::<f64>();
        let mut s = 0.0;
        for i in start..end {
            s += unsafe { *ptr.add(i) };
        }
        s
    }
    let floats: Vec<f64> = (1..=10_000).map(|i| i as f64).collect();
    let got_f64 = unsafe {
        noesis_rt_par_reduce_f64(
            0,
            floats.len(),
            256,
            ReduceOpTag::Add as u32,
            0.0,
            sum_f64_chunk,
            floats.as_ptr().cast_mut().cast(),
        )
    };
    assert!((got_f64 - 50_005_000.0).abs() < 1e-6);

    unsafe extern "C" fn max_i64_chunk(start: usize, end: usize, ctx: *mut c_void) -> i64 {
        let ptr = ctx.cast::<i64>();
        let mut m = i64::MIN;
        for i in start..end {
            let v = unsafe { *ptr.add(i) };
            if v > m {
                m = v;
            }
        }
        m
    }
    let ints: Vec<i64> = (0..10_000)
        .map(|i| (i as i64 * 7919) % 50_000 - 25_000)
        .collect();
    let got_i64 = unsafe {
        noesis_rt_par_reduce_i64(
            0,
            ints.len(),
            256,
            ReduceOpTag::Max as u32,
            i64::MIN,
            max_i64_chunk,
            ints.as_ptr().cast_mut().cast(),
        )
    };
    assert_eq!(got_i64, ints.iter().copied().max().unwrap());

    unsafe extern "C" fn set_val(ctx: *mut c_void) {
        unsafe { *ctx.cast::<u64>() = 0xDEAD_BEEF };
    }
    let mut a = 0u64;
    let mut b = 0u64;
    unsafe {
        noesis_rt_par_join(
            set_val,
            (&mut a as *mut u64).cast(),
            set_val,
            (&mut b as *mut u64).cast(),
        );
    }
    assert_eq!(a, 0xDEAD_BEEF);
    assert_eq!(b, 0xDEAD_BEEF);
}

// ============================================================================
// 6. Real Multi-Core Wall-Clock Scaling Benchmark (`par_for` & `par_reduce`)
// ============================================================================

#[test]
fn multicore_scaling_native_par_for_and_par_reduce_speedup() {
    // Compute-bound `!N2` kernels (64 iterative nonlinear FMA/sqrt steps per element) so execution
    // is CPU-bound rather than DRAM-bandwidth-bound, exercising true multi-core scaling.
    let src = "\
!N2
fn heavy_par_for %inp:ro<f64> %out:mut<f64> %iters:usize -> void
  %ni:usize = len %inp
  %no:usize = len %out
  %n:usize = min %ni %no
  par_for %i 0 %n
    %x0:f64 = ld %inp %i
    var %acc:f64 = %x0
    for_range %k 0 %iters
      %sq:f64 = sqrt %acc
      %next:f64 = fma %sq 0.999991 0.000013
      %abs_v:f64 = abs %next
      %clamped:f64 = add %abs_v 1.0
      set %acc = %clamped
    end
    st %out %i %acc
  end
  ret
end

fn heavy_par_reduce %inp:ro<f64> %iters:usize -> f64
  %n:usize = len %inp
  %sum:f64 = par_reduce add 0.0 %n %i
    %x0:f64 = ld %inp %i
    var %acc:f64 = %x0
    for_range %k 0 %iters
      %sq:f64 = sqrt %acc
      %next:f64 = fma %sq 0.999991 0.000013
      %abs_v:f64 = abs %next
      %clamped:f64 = add %abs_v 1.0
      set %acc = %clamped
    end
    yield %acc
  ret %sum
end
";
    let so_path = unique_so_path("scaling");
    let _guard = TempSoGuard(so_path.clone());
    compile_parallel_shared_lib(src, "noesis", &so_path).expect("native compile must succeed");
    let lib = LoadedParallelLib::load(&so_path).expect("dlopen must succeed");

    let fn_for: unsafe extern "C" fn(*const f64, usize, *mut f64, usize, usize) =
        unsafe { lib.get_symbol("noesis_heavy_par_for") }.unwrap();
    let fn_red: unsafe extern "C" fn(*const f64, usize, usize) -> f64 =
        unsafe { lib.get_symbol("noesis_heavy_par_reduce") }.unwrap();

    let cores = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let n = 120_000usize;
    let iters = 64usize;
    let inp: Vec<f64> = (0..n).map(|i| 1.5 + (i as f64) * 1e-4).collect();
    let mut out_1 = vec![0.0f64; n];
    let mut out_n = vec![0.0f64; n];

    let pool_1 = WorkStealingPool::new(1);
    let pool_n = WorkStealingPool::new(cores);

    // Warmup both pools once
    with_active_pool(&pool_1, || unsafe {
        fn_for(inp.as_ptr(), n, out_1.as_mut_ptr(), n, 8);
    });
    with_active_pool(&pool_n, || unsafe {
        fn_for(inp.as_ptr(), n, out_n.as_mut_ptr(), n, 8);
    });

    // Measure `par_for` (best of 3 runs to reduce scheduler jitter)
    let mut best_for_1 = f64::INFINITY;
    let mut best_for_n = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        with_active_pool(&pool_1, || unsafe {
            fn_for(inp.as_ptr(), n, out_1.as_mut_ptr(), n, iters);
        });
        best_for_1 = best_for_1.min(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        with_active_pool(&pool_n, || unsafe {
            fn_for(inp.as_ptr(), n, out_n.as_mut_ptr(), n, iters);
        });
        best_for_n = best_for_n.min(t1.elapsed().as_secs_f64() * 1000.0);
    }

    // Output must be 100% bit-identical between 1-thread and N-thread `par_for`!
    assert_eq!(
        out_1, out_n,
        "multi-core par_for output must match 1-thread baseline"
    );

    // Measure `par_reduce` (best of 3 runs)
    let mut best_red_1 = f64::INFINITY;
    let mut best_red_n = f64::INFINITY;
    let mut sum_1 = 0.0f64;
    let mut sum_n = 0.0f64;
    for _ in 0..3 {
        let t0 = Instant::now();
        sum_1 = with_active_pool(&pool_1, || unsafe { fn_red(inp.as_ptr(), n, iters) });
        best_red_1 = best_red_1.min(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        sum_n = with_active_pool(&pool_n, || unsafe { fn_red(inp.as_ptr(), n, iters) });
        best_red_n = best_red_n.min(t1.elapsed().as_secs_f64() * 1000.0);
    }

    assert!(
        (sum_1 - sum_n).abs() <= 1e-9 * sum_1.abs().max(1.0),
        "par_reduce mismatch: 1-thread={sum_1}, {cores}-thread={sum_n}"
    );

    let speedup_for = best_for_1 / best_for_n;
    let speedup_red = best_red_1 / best_red_n;
    eprintln!(
        "[M6/PR-1 scaling ({cores} cores)] par_for: 1T={best_for_1:.2}ms, {cores}T={best_for_n:.2}ms ({speedup_for:.2}x) | par_reduce: 1T={best_red_1:.2}ms, {cores}T={best_red_n:.2}ms ({speedup_red:.2}x)"
    );

    if cores >= 2 {
        assert!(
            speedup_for >= 1.35,
            "expected real multi-core speedup on par_for ({cores} cores): 1T={best_for_1:.2}ms vs {cores}T={best_for_n:.2}ms ({speedup_for:.2}x)"
        );
        assert!(
            speedup_red >= 1.35,
            "expected real multi-core speedup on par_reduce ({cores} cores): 1T={best_red_1:.2}ms vs {cores}T={best_red_n:.2}ms ({speedup_red:.2}x)"
        );
    }
}
