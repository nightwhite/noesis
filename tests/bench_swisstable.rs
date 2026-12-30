use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::path::PathBuf;

use noesis::sys::{compile_shared_lib, parse_sys_noe, render_sys_lens_report, verify_sys_module};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const FIB_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

type InsertBatchFn = unsafe extern "C" fn(
    *mut u8,
    usize,
    *mut u64,
    usize,
    *mut u64,
    usize,
    *const u64,
    usize,
    *const u64,
    usize,
) -> u64;

type LookupBatchFn = unsafe extern "C" fn(
    *const u8,
    usize,
    *const u64,
    usize,
    *const u64,
    usize,
    *const u64,
    usize,
    *mut u64,
    usize,
) -> u64;

struct NativeSwissTable {
    handle: *mut c_void,
    so_path: PathBuf,
    insert_batch: InsertBatchFn,
    lookup_batch: LookupBatchFn,
}

impl NativeSwissTable {
    fn compile_and_load(tag: &str) -> Self {
        let src = fs::read_to_string("examples/sys/swisstable.noe")
            .expect("failed to read examples/sys/swisstable.noe");
        let module = parse_sys_noe(&src).expect("swisstable.noe must parse cleanly");
        let cert = verify_sys_module(&module).expect("swisstable.noe must pass 0-BC prover");
        assert!(
            cert.total_eliminated_bounds_checks() > 0,
            "expected statically proven bounds checks > 0"
        );

        let so_path = PathBuf::from(format!(
            "/tmp/libnoesis_swisstable_{tag}_{}.so",
            std::process::id()
        ));
        compile_shared_lib(&module, "noesis", &so_path)
            .expect("swisstable.noe must compile to native .so");

        let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
        unsafe {
            let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
            assert!(!handle.is_null(), "dlopen failed for {}", so_path.display());

            let sym_ins = CString::new("noesis_swisstable_insert_batch").unwrap();
            let ptr_ins = dlsym(handle, sym_ins.as_ptr());
            assert!(
                !ptr_ins.is_null(),
                "missing symbol noesis_swisstable_insert_batch"
            );
            let insert_batch: InsertBatchFn = std::mem::transmute(ptr_ins);

            let sym_lkp = CString::new("noesis_swisstable_lookup_batch").unwrap();
            let ptr_lkp = dlsym(handle, sym_lkp.as_ptr());
            assert!(
                !ptr_lkp.is_null(),
                "missing symbol noesis_swisstable_lookup_batch"
            );
            let lookup_batch: LookupBatchFn = std::mem::transmute(ptr_lkp);

            Self {
                handle,
                so_path,
                insert_batch,
                lookup_batch,
            }
        }
    }

    fn insert(
        &self,
        ctrl: &mut [u8],
        keys: &mut [u64],
        vals: &mut [u64],
        in_keys: &[u64],
        in_vals: &[u64],
    ) -> u64 {
        unsafe {
            (self.insert_batch)(
                ctrl.as_mut_ptr(),
                ctrl.len(),
                keys.as_mut_ptr(),
                keys.len(),
                vals.as_mut_ptr(),
                vals.len(),
                in_keys.as_ptr(),
                in_keys.len(),
                in_vals.as_ptr(),
                in_vals.len(),
            )
        }
    }

    fn lookup(
        &self,
        ctrl: &[u8],
        keys: &[u64],
        vals: &[u64],
        queries: &[u64],
        out: &mut [u64],
    ) -> u64 {
        unsafe {
            (self.lookup_batch)(
                ctrl.as_ptr(),
                ctrl.len(),
                keys.as_ptr(),
                keys.len(),
                vals.as_ptr(),
                vals.len(),
                queries.as_ptr(),
                queries.len(),
                out.as_mut_ptr(),
                out.len(),
            )
        }
    }
}

impl Drop for NativeSwissTable {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.handle);
        }
        let _ = fs::remove_file(&self.so_path);
    }
}

fn fib_hash(k: u64) -> u64 {
    let m = k.wrapping_mul(FIB_MULT);
    m ^ (m >> 32)
}

/// Exact inverse of `fib_hash` modulo 2^64, allowing construction of keys that collide
/// on arbitrary `(slot, h2_tag)` pairs.
fn invert_fib_hash(h: u64) -> u64 {
    let m = h ^ (h >> 32);
    // Newton-Raphson modular inverse of odd FIB_MULT mod 2^64
    let mut inv = 1_u64;
    for _ in 0..6 {
        inv = inv.wrapping_mul(2_u64.wrapping_sub(FIB_MULT.wrapping_mul(inv)));
    }
    debug_assert_eq!(FIB_MULT.wrapping_mul(inv), 1);
    let k = m.wrapping_mul(inv);
    debug_assert_eq!(fib_hash(k), h);
    k
}

fn next_rng(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn assert_lookup_parity(
    lib: &NativeSwissTable,
    ctrl: &[u8],
    keys: &[u64],
    vals: &[u64],
    reference: &HashMap<u64, u64>,
    queries: &[u64],
) {
    // Pre-fill `out` with non-zero garbage to verify misses explicitly write `0`.
    let mut noe_out = vec![0xDEAD_BEEF_CAFE_BABE_u64; queries.len()];
    let noe_hits = lib.lookup(ctrl, keys, vals, queries, &mut noe_out);

    let mut ref_hits = 0_u64;
    let mut ref_out = Vec::with_capacity(queries.len());
    for &q in queries {
        match reference.get(&q) {
            Some(&v) => {
                ref_hits += 1;
                ref_out.push(v);
            }
            None => ref_out.push(0),
        }
    }

    assert_eq!(noe_hits, ref_hits, "hit count mismatch");
    assert_eq!(noe_out, ref_out, "lookup value mismatch");
}

#[test]
fn swisstable_verifies_zero_bounds_checks_and_lens_report() {
    let src = fs::read_to_string("examples/sys/swisstable.noe")
        .expect("failed to read examples/sys/swisstable.noe");
    let module = parse_sys_noe(&src).expect("swisstable.noe must parse");
    let cert = verify_sys_module(&module).expect("swisstable.noe must verify with 0-BC");

    assert_eq!(cert.functions.len(), 2);
    assert_eq!(cert.functions[0].name, "swisstable_insert_batch");
    assert_eq!(cert.functions[1].name, "swisstable_lookup_batch");
    assert_eq!(
        cert.total_eliminated_bounds_checks(),
        101,
        "expected 101 statically proven memory accesses in swisstable.noe"
    );

    let report = render_sys_lens_report(&module).expect("lens report must render");
    assert!(report.contains("swisstable_insert_batch"));
    assert!(report.contains("swisstable_lookup_batch"));
}

#[test]
fn swisstable_empty_misses_boundary_keys_updates_and_guard_safety() {
    let lib = NativeSwissTable::compile_and_load("basic");

    // 1. Empty table misses (including 0 and u64::MAX keys)
    let cap = 64usize;
    let mut ctrl = vec![0_u8; cap];
    let mut keys = vec![0_u64; cap];
    let mut vals = vec![0_u64; cap];
    let mut reference: HashMap<u64, u64> = HashMap::new();

    let probe_keys: Vec<u64> = vec![0, 1, 2, 42, 0x1234_5678, u64::MAX - 1, u64::MAX];
    assert_lookup_parity(&lib, &ctrl, &keys, &vals, &reference, &probe_keys);

    // 2. Boundary keys (0, u64::MAX) and boundary values (0, u64::MAX), plus intra-batch duplicates
    let batch1_k = vec![0, u64::MAX, 42, 0, 100, u64::MAX, 7];
    let batch1_v = vec![111, 222, 0, 333, u64::MAX, 444, 777];
    let inserted1 = lib.insert(&mut ctrl, &mut keys, &mut vals, &batch1_k, &batch1_v);
    let mut expected_new1 = 0_u64;
    for (&k, &v) in batch1_k.iter().zip(batch1_v.iter()) {
        if reference.insert(k, v).is_none() {
            expected_new1 += 1;
        }
    }
    assert_eq!(inserted1, expected_new1);
    assert_eq!(inserted1, 5);
    assert_lookup_parity(
        &lib,
        &ctrl,
        &keys,
        &vals,
        &reference,
        &[0, 1, 7, 42, 99, 100, u64::MAX],
    );

    // Verify zero-value hit (`key=42 -> val=0`) still counts as a hit!
    let mut single_out = [999_u64];
    let single_hits = lib.lookup(&ctrl, &keys, &vals, &[42], &mut single_out);
    assert_eq!(single_hits, 1);
    assert_eq!(single_out[0], 0);

    // 3. Cross-batch updates + mixed new inserts
    let batch2_k = vec![42, 100, 200, 300, 0, 200];
    let batch2_v = vec![999, 0, 2000, 3000, 0, 2001];
    let inserted2 = lib.insert(&mut ctrl, &mut keys, &mut vals, &batch2_k, &batch2_v);
    let mut expected_new2 = 0_u64;
    for (&k, &v) in batch2_k.iter().zip(batch2_v.iter()) {
        if reference.insert(k, v).is_none() {
            expected_new2 += 1;
        }
    }
    assert_eq!(inserted2, expected_new2);
    assert_eq!(inserted2, 2);
    assert_lookup_parity(
        &lib,
        &ctrl,
        &keys,
        &vals,
        &reference,
        &[0, 7, 42, 100, 200, 300, 400, u64::MAX],
    );

    // 4. Invalid guard inputs (non-pow2 capacity, zero capacity, undersized keys/vals) return 0 safely
    let mut bad_ctrl = vec![0_u8; 12];
    let mut bad_keys = vec![0_u64; 12];
    let mut bad_vals = vec![0_u64; 12];
    assert_eq!(
        lib.insert(
            &mut bad_ctrl,
            &mut bad_keys,
            &mut bad_vals,
            &[1, 2],
            &[3, 4]
        ),
        0
    );
    let mut bad_out = [77_u64; 2];
    assert_eq!(
        lib.lookup(&bad_ctrl, &bad_keys, &bad_vals, &[1, 2], &mut bad_out),
        0
    );
    assert_eq!(
        lib.insert(&mut [], &mut [], &mut [], &[1], &[2]),
        0,
        "empty table must fail guard_pow2 safely"
    );
    let mut short_keys = vec![0_u64; 16];
    let mut short_vals = vec![0_u64; 64];
    assert_eq!(
        lib.insert(&mut ctrl, &mut short_keys, &mut short_vals, &[1], &[2]),
        0,
        "undersized keys slice must fail guard <= safely"
    );
}

#[test]
fn swisstable_forced_hash_collisions_wraparound_and_full_table() {
    let lib = NativeSwissTable::compile_and_load("collisions");

    // Table of size 32; force 24 keys to ALL hash to slot 30 (near end, forcing wrap-around 30->31->0->1->...):
    //   - First 12 share the EXACT SAME H2 tag (0x5A) -> stresses H2 false-positive full-key equality checks!
    //   - Next 12 have distinct H2 tags -> stresses H2 byte-tag short-circuiting before touching `keys`!
    let cap = 32usize;
    let mask = (cap - 1) as u64;
    let target_slot = 30_u64;
    let shared_h2 = 0x5A_u64;

    let mut collide_keys = Vec::new();
    let mut collide_vals = Vec::new();
    for i in 0..12_u64 {
        let h = (shared_h2 << 57) | ((i + 1) << 20) | target_slot;
        let k = invert_fib_hash(h);
        assert_eq!(fib_hash(k) & mask, target_slot);
        assert_eq!(fib_hash(k) >> 57, shared_h2);
        collide_keys.push(k);
        collide_vals.push(10_000 + i);
    }
    for i in 0..12_u64 {
        let distinct_h2 = (i * 7 + 3) & 0x7F;
        let h = (distinct_h2 << 57) | ((i + 100) << 20) | target_slot;
        let k = invert_fib_hash(h);
        assert_eq!(fib_hash(k) & mask, target_slot);
        collide_keys.push(k);
        collide_vals.push(20_000 + i);
    }

    let mut ctrl = vec![0_u8; cap];
    let mut keys = vec![0_u64; cap];
    let mut vals = vec![0_u64; cap];
    let mut reference = HashMap::new();

    let inserted = lib.insert(
        &mut ctrl,
        &mut keys,
        &mut vals,
        &collide_keys,
        &collide_vals,
    );
    assert_eq!(inserted, 24);
    for (&k, &v) in collide_keys.iter().zip(collide_vals.iter()) {
        reference.insert(k, v);
    }

    // Update keys deep inside the collision chain
    let update_keys = vec![collide_keys[0], collide_keys[11], collide_keys[23]];
    let update_vals = vec![99_001, 99_011, 99_023];
    let inserted_upd = lib.insert(&mut ctrl, &mut keys, &mut vals, &update_keys, &update_vals);
    assert_eq!(inserted_upd, 0);
    for (&k, &v) in update_keys.iter().zip(update_vals.iter()) {
        reference.insert(k, v);
    }

    // Build queries including all 24 colliding keys + 16 ABSENT keys that ALSO hash to slot 30
    // (8 with matching shared_h2 and 8 with distinct h2!)
    let mut queries = collide_keys.clone();
    for i in 0..8_u64 {
        let h_same_h2 = (shared_h2 << 57) | ((i + 500) << 20) | target_slot;
        queries.push(invert_fib_hash(h_same_h2));
        let h_diff_h2 = (((i + 40) & 0x7F) << 57) | ((i + 600) << 20) | target_slot;
        queries.push(invert_fib_hash(h_diff_h2));
    }
    assert_lookup_parity(&lib, &ctrl, &keys, &vals, &reference, &queries);

    // Edge case: tiny capacities (1, 2, 4) filled to 100% full (no empty slots!)
    for tiny_cap in [1usize, 2, 4] {
        let mut t_ctrl = vec![0_u8; tiny_cap];
        let mut t_keys = vec![0_u64; tiny_cap];
        let mut t_vals = vec![0_u64; tiny_cap];
        let mut t_ref = HashMap::new();

        let in_k: Vec<u64> = (1..=(tiny_cap as u64)).map(|x| x * 1337).collect();
        let in_v: Vec<u64> = (1..=(tiny_cap as u64)).map(|x| x * 777).collect();
        let ins = lib.insert(&mut t_ctrl, &mut t_keys, &mut t_vals, &in_k, &in_v);
        assert_eq!(ins, tiny_cap as u64);
        for (&k, &v) in in_k.iter().zip(in_v.iter()) {
            t_ref.insert(k, v);
        }

        // Inserting an extra key into a 100% full table must terminate cleanly and not corrupt data
        let overflow_ins = lib.insert(&mut t_ctrl, &mut t_keys, &mut t_vals, &[999_999], &[12345]);
        assert_eq!(overflow_ins, 0);

        // Updating an existing key in a 100% full table must still succeed!
        let full_upd = lib.insert(
            &mut t_ctrl,
            &mut t_keys,
            &mut t_vals,
            &[in_k[0]],
            &[888_888],
        );
        assert_eq!(full_upd, 0);
        t_ref.insert(in_k[0], 888_888);

        // Lookup both present and absent keys in a 100% full table must terminate cleanly!
        let mut tiny_q = in_k.clone();
        tiny_q.extend([0, 999_999, u64::MAX]);
        assert_lookup_parity(&lib, &t_ctrl, &t_keys, &t_vals, &t_ref, &tiny_q);
    }
}

#[test]
fn swisstable_75_percent_load_factor_and_batch_size_boundaries() {
    let lib = NativeSwissTable::compile_and_load("load75");

    // 75% load factor: 196,608 unique keys in a 262,144-slot table!
    let cap = 262_144usize;
    let n_unique = 196_608usize;
    let mut rng = 0x5157_1557_CAFE_F00D_u64;

    let mut in_keys = Vec::with_capacity(n_unique);
    let mut in_vals = Vec::with_capacity(n_unique);
    let mut reference = HashMap::with_capacity(n_unique);

    while reference.len() < n_unique {
        let k = next_rng(&mut rng);
        if reference.contains_key(&k) {
            continue;
        }
        let v = next_rng(&mut rng) | 1;
        reference.insert(k, v);
        in_keys.push(k);
        in_vals.push(v);
    }

    let mut ctrl = vec![0_u8; cap];
    let mut keys = vec![0_u64; cap];
    let mut vals = vec![0_u64; cap];

    let inserted = lib.insert(&mut ctrl, &mut keys, &mut vals, &in_keys, &in_vals);
    assert_eq!(inserted, n_unique as u64);

    // Update 20,000 existing keys across duplicate batch
    let upd_keys: Vec<u64> = in_keys.iter().step_by(9).take(20_000).copied().collect();
    let upd_vals: Vec<u64> = (0..upd_keys.len()).map(|i| (i as u64) * 31 + 7).collect();
    let upd_new = lib.insert(&mut ctrl, &mut keys, &mut vals, &upd_keys, &upd_vals);
    assert_eq!(upd_new, 0);
    for (&k, &v) in upd_keys.iter().zip(upd_vals.iter()) {
        reference.insert(k, v);
    }

    // 262,144 mixed hit/miss lookup batch (50% hits, 50% misses, interleaved randomly)
    let n_queries = 262_144usize;
    let mut queries = Vec::with_capacity(n_queries);
    for i in 0..n_queries {
        let r = next_rng(&mut rng);
        if (r & 1) == 0 {
            queries.push(in_keys[(r as usize >> 1) % n_unique]);
        } else {
            // Mostly misses (check HashMap for exact truth)
            queries.push(next_rng(&mut rng) ^ ((i as u64) << 17));
        }
    }
    assert_lookup_parity(&lib, &ctrl, &keys, &vals, &reference, &queries);

    // Test every batch boundary length (0, 1, 2, 7, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65)
    for len in [
        0usize, 1, 2, 3, 7, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65,
    ] {
        assert_lookup_parity(&lib, &ctrl, &keys, &vals, &reference, &queries[..len]);
    }
}

#[test]
fn swisstable_swar8_multimatch_mycroft_borrow_and_insert_boundaries() {
    let lib = NativeSwissTable::compile_and_load("swar8_edge");

    // 64-slot table targeting interior SWAR8 windows (`slot + 8 <= 64`)
    let cap = 64usize;
    let mask = (cap - 1) as u64;
    let mut ctrl = vec![0_u8; cap];
    let mut keys = vec![0_u64; cap];
    let mut vals = vec![0_u64; cap];
    let mut reference = HashMap::new();

    // 1. Multi-match inside SWAR8 window (4 keys all hashing to slot 8 with identical H2 tag 0x33,
    //    leaving slot 12 EMPTY so `emask != 0` and `vm0` has 4 bits set!).
    let mut in_k = Vec::new();
    let mut in_v = Vec::new();
    let h2_a = 0x33_u64;
    for i in 0..4_u64 {
        let h = (h2_a << 57) | ((i + 1) << 20) | 8;
        let k = invert_fib_hash(h);
        assert_eq!(fib_hash(k) & mask, 8);
        assert_eq!(fib_hash(k) >> 57, h2_a);
        in_k.push(k);
        in_v.push(100 + i);
    }

    // 2. Mycroft borrow stress case inside SWAR8 window (slot 24 has H2=0x40, slot 25 has H2=0x41 ->
    //    XOR with 0xC0 yields bytes `0x00, 0x01`, triggering the 1-byte borrow false positive in
    //    `(x - 0x0101...) & ~x & 0x8080...` which must be cleanly resolved by full-key comparison!).
    let k_b0 = invert_fib_hash((0x40_u64 << 57) | (1_u64 << 20) | 24);
    let k_b1 = invert_fib_hash((0x41_u64 << 57) | (2_u64 << 20) | 24);
    let k_b2 = invert_fib_hash((0x40_u64 << 57) | (3_u64 << 20) | 24);
    in_k.extend([k_b0, k_b1, k_b2]);
    in_v.extend([200, 201, 202]);

    // 3. Full 8-byte window overflow (`emask == 0` fallback): 10 keys all hashing to slot 40
    for i in 0..10_u64 {
        let h = (((0x10 + (i % 3)) & 0x7F) << 57) | ((i + 10) << 20) | 40;
        in_k.push(invert_fib_hash(h));
        in_v.push(300 + i);
    }

    // Pad with enough keys to cross BOTH prefetch thresholds (insert PF=16, lookup PF1=32)
    let mut queries = in_k.clone();
    // Absent keys targeting slot 8 (matching h2_a), slot 24 (matching 0x40), and slot 40 (full window)
    for i in 0..20_u64 {
        queries.push(invert_fib_hash((h2_a << 57) | ((i + 900) << 20) | 8));
        queries.push(invert_fib_hash((0x40_u64 << 57) | ((i + 950) << 20) | 24));
        queries.push(invert_fib_hash((0x10_u64 << 57) | ((i + 990) << 20) | 40));
    }

    let inserted = lib.insert(&mut ctrl, &mut keys, &mut vals, &in_k, &in_v);
    assert_eq!(inserted, in_k.len() as u64);
    for (&k, &v) in in_k.iter().zip(in_v.iter()) {
        reference.insert(k, v);
    }

    // Update duplicates inside multi-match SWAR8 window, Mycroft borrow pair, and full-window chain
    let upd_k = vec![in_k[0], in_k[3], k_b0, k_b1, k_b2, in_k[in_k.len() - 1]];
    let upd_v = vec![1000, 1003, 2000, 2001, 2002, 3009];
    assert_eq!(
        lib.insert(&mut ctrl, &mut keys, &mut vals, &upd_k, &upd_v),
        0
    );
    for (&k, &v) in upd_k.iter().zip(upd_v.iter()) {
        reference.insert(k, v);
    }

    assert_lookup_parity(&lib, &ctrl, &keys, &vals, &reference, &queries);

    // Also verify `insert_batch` across every batch length boundary around PF=16 and PF1=32
    let mut rng = 0xCAFE_BABE_1337_4242_u64;
    for batch_len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 48] {
        let bcap = 128usize;
        let mut bctrl = vec![0_u8; bcap];
        let mut bkeys = vec![0_u64; bcap];
        let mut bvals = vec![0_u64; bcap];
        let mut bref = HashMap::new();
        let mut bk = Vec::with_capacity(batch_len);
        let mut bv = Vec::with_capacity(batch_len);
        for i in 0..batch_len {
            let k = next_rng(&mut rng) % 40; // intentional duplicates + unique mix
            let v = (i as u64) * 17 + 1;
            bk.push(k);
            bv.push(v);
        }
        let got_ins = lib.insert(&mut bctrl, &mut bkeys, &mut bvals, &bk, &bv);
        let mut exp_ins = 0_u64;
        for (&k, &v) in bk.iter().zip(bv.iter()) {
            if bref.insert(k, v).is_none() {
                exp_ins += 1;
            }
        }
        assert_eq!(
            got_ins, exp_ins,
            "insert count mismatch at batch_len={batch_len}"
        );
        let bq: Vec<u64> = (0..64).collect();
        assert_lookup_parity(&lib, &bctrl, &bkeys, &bvals, &bref, &bq);
    }
}
