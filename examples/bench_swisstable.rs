//! Flagship Benchmark 2: Zero-Unsafe Open-Addressing SwissTable (`!N2` AOT) vs. Rust `HashMap`.
//!
//! Run with full native optimizations enabled on BOTH compilers:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_swisstable

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use noesis::sys::{compile_shared_lib, parse_sys_noe, render_sys_lens_report};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
const FIB_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

// ============================================================================
// Scientifically Fair Fast Hasher for Rust `HashMap` (Exact Same Mixer!)
// ============================================================================

#[derive(Default, Clone, Copy)]
struct FibHasher {
    hash: u64,
}

impl Hasher for FibHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        for &b in bytes {
            h = h.wrapping_mul(FIB_MULT) ^ u64::from(b);
        }
        self.hash = h ^ (h >> 32);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let m = i.wrapping_mul(FIB_MULT);
        self.hash = m ^ (m >> 32);
    }
}

#[derive(Default, Clone, Copy)]
struct BuildFibHasher;

impl BuildHasher for BuildFibHasher {
    type Hasher = FibHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FibHasher::default()
    }
}

// ============================================================================
// Baseline Rust HashMap Operations
// ============================================================================

#[inline(never)]
fn rust_hashmap_insert_batch<S: BuildHasher>(
    map: &mut HashMap<u64, u64, S>,
    in_keys: &[u64],
    in_vals: &[u64],
) -> u64 {
    let mut inserted = 0_u64;
    for (&k, &v) in in_keys.iter().zip(in_vals.iter()) {
        if map.insert(k, v).is_none() {
            inserted += 1;
        }
    }
    inserted
}

#[inline(never)]
fn rust_hashmap_lookup_batch<S: BuildHasher>(
    map: &HashMap<u64, u64, S>,
    queries: &[u64],
    out: &mut [u64],
) -> u64 {
    let mut hits = 0_u64;
    for (&q, slot) in queries.iter().zip(out.iter_mut()) {
        if let Some(&v) = map.get(&q) {
            *slot = v;
            hits += 1;
        } else {
            *slot = 0;
        }
    }
    hits
}

fn next_rng(state: &mut u64) -> u64 {
    *state = state.wrapping_add(FIB_MULT);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn measure_min_us<F: FnMut()>(warmup: usize, trials: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        if elapsed_us < best {
            best = elapsed_us;
        }
    }
    best
}

fn main() {
    let src = fs::read_to_string("examples/sys/swisstable.noe")
        .expect("failed to read examples/sys/swisstable.noe");
    let module = parse_sys_noe(&src).expect("parse failed");

    println!("{}", render_sys_lens_report(&module).unwrap());

    let so_path = PathBuf::from(format!(
        "/tmp/libnoesis_bench_swisstable_{}.so",
        std::process::id()
    ));
    compile_shared_lib(&module, "noesis", &so_path).expect("native compilation failed");

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let fn_insert: unsafe extern "C" fn(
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
        ) -> u64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_swisstable_insert_batch")
                .unwrap()
                .as_ptr(),
        ));

        let fn_lookup: unsafe extern "C" fn(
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
        ) -> u64 = std::mem::transmute(dlsym(
            handle,
            CString::new("noesis_swisstable_lookup_batch")
                .unwrap()
                .as_ptr(),
        ));

        // --------------------------------------------------------------------
        // Workload: 262,144-slot table, 131,072 entries (50% load factor),
        //           524,288 mixed hit/miss queries (50% hits / 50% misses)
        // --------------------------------------------------------------------
        const TABLE_CAP: usize = 262_144;
        const N_ENTRIES: usize = 131_072;
        const N_QUERIES: usize = 524_288;

        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        let mut unique_set: HashMap<u64, (), BuildFibHasher> =
            HashMap::with_capacity_and_hasher(N_ENTRIES, BuildFibHasher);
        let mut in_keys = Vec::with_capacity(N_ENTRIES);
        let mut in_vals = Vec::with_capacity(N_ENTRIES);
        while in_keys.len() < N_ENTRIES {
            let k = next_rng(&mut rng);
            if unique_set.insert(k, ()).is_none() {
                let v = next_rng(&mut rng) | 1;
                in_keys.push(k);
                in_vals.push(v);
            }
        }

        let mut queries = Vec::with_capacity(N_QUERIES);
        for _ in 0..N_QUERIES {
            let r = next_rng(&mut rng);
            if (r & 1) == 0 {
                // Guaranteed hit
                queries.push(in_keys[(r as usize >> 1) % N_ENTRIES]);
            } else {
                // Guaranteed miss
                let mut miss = next_rng(&mut rng);
                while unique_set.contains_key(&miss) {
                    miss = next_rng(&mut rng);
                }
                queries.push(miss);
            }
        }

        // --------------------------------------------------------------------
        // Benchmark A: Batch Insert (131,072 entries into 262,144-slot table)
        // --------------------------------------------------------------------
        let mut rust_sip_map: HashMap<u64, u64> = HashMap::with_capacity(N_ENTRIES);
        let mut ins_sip = 0_u64;
        let t_ins_rust_sip = measure_min_us(3, 15, || {
            rust_sip_map.clear();
            ins_sip = rust_hashmap_insert_batch(
                black_box(&mut rust_sip_map),
                black_box(&in_keys),
                black_box(&in_vals),
            );
            black_box(ins_sip);
        });

        let mut rust_fib_map: HashMap<u64, u64, BuildFibHasher> =
            HashMap::with_capacity_and_hasher(N_ENTRIES, BuildFibHasher);
        let mut ins_fib = 0_u64;
        let t_ins_rust_fib = measure_min_us(3, 15, || {
            rust_fib_map.clear();
            ins_fib = rust_hashmap_insert_batch(
                black_box(&mut rust_fib_map),
                black_box(&in_keys),
                black_box(&in_vals),
            );
            black_box(ins_fib);
        });

        let mut ctrl = vec![0_u8; TABLE_CAP];
        let mut keys = vec![0_u64; TABLE_CAP];
        let mut vals = vec![0_u64; TABLE_CAP];
        let mut ins_noe = 0_u64;
        let t_ins_noesis = measure_min_us(3, 15, || {
            ctrl.fill(0);
            ins_noe = fn_insert(
                black_box(ctrl.as_mut_ptr()),
                black_box(ctrl.len()),
                black_box(keys.as_mut_ptr()),
                black_box(keys.len()),
                black_box(vals.as_mut_ptr()),
                black_box(vals.len()),
                black_box(in_keys.as_ptr()),
                black_box(in_keys.len()),
                black_box(in_vals.as_ptr()),
                black_box(in_vals.len()),
            );
            black_box(ins_noe);
        });

        assert_eq!(ins_sip, N_ENTRIES as u64);
        assert_eq!(ins_fib, N_ENTRIES as u64);
        assert_eq!(ins_noe, N_ENTRIES as u64);

        // --------------------------------------------------------------------
        // Benchmark B: Batch Lookup (524,288 mixed 50% hit / 50% miss queries)
        // --------------------------------------------------------------------
        let mut out_sip = vec![0_u64; N_QUERIES];
        let mut hits_sip = 0_u64;
        let t_lkp_rust_sip = measure_min_us(5, 25, || {
            hits_sip = rust_hashmap_lookup_batch(
                black_box(&rust_sip_map),
                black_box(&queries),
                black_box(&mut out_sip),
            );
            black_box(hits_sip);
        });

        let mut out_fib = vec![0_u64; N_QUERIES];
        let mut hits_fib = 0_u64;
        let t_lkp_rust_fib = measure_min_us(5, 25, || {
            hits_fib = rust_hashmap_lookup_batch(
                black_box(&rust_fib_map),
                black_box(&queries),
                black_box(&mut out_fib),
            );
            black_box(hits_fib);
        });

        let mut out_noe = vec![0_u64; N_QUERIES];
        let mut hits_noe = 0_u64;
        let t_lkp_noesis = measure_min_us(5, 25, || {
            hits_noe = fn_lookup(
                black_box(ctrl.as_ptr()),
                black_box(ctrl.len()),
                black_box(keys.as_ptr()),
                black_box(keys.len()),
                black_box(vals.as_ptr()),
                black_box(vals.len()),
                black_box(queries.as_ptr()),
                black_box(queries.len()),
                black_box(out_noe.as_mut_ptr()),
                black_box(out_noe.len()),
            );
            black_box(hits_noe);
        });

        // Strict bit-for-bit verification across all 524,288 query outputs!
        assert_eq!(hits_noe, hits_sip, "hit count mismatch vs SipHash HashMap");
        assert_eq!(hits_noe, hits_fib, "hit count mismatch vs FibHash HashMap");
        assert_eq!(out_noe, out_sip, "output mismatch vs SipHash HashMap");
        assert_eq!(out_noe, out_fib, "output mismatch vs FibHash HashMap");

        let ins_ns_sip = (t_ins_rust_sip * 1e3) / (N_ENTRIES as f64);
        let ins_ns_fib = (t_ins_rust_fib * 1e3) / (N_ENTRIES as f64);
        let ins_ns_noe = (t_ins_noesis * 1e3) / (N_ENTRIES as f64);

        let lkp_ns_sip = (t_lkp_rust_sip * 1e3) / (N_QUERIES as f64);
        let lkp_ns_fib = (t_lkp_rust_fib * 1e3) / (N_QUERIES as f64);
        let lkp_ns_noe = (t_lkp_noesis * 1e3) / (N_QUERIES as f64);

        println!(
            "================================================================================"
        );
        println!("  FLAGSHIP BENCHMARK 2: ZERO-UNSAFE SWISSTABLE (!N2 AOT) vs. RUST HashMap");
        println!(
            "================================================================================"
        );
        println!(
            "  Table: {TABLE_CAP} slots | {N_ENTRIES} entries (50.0% load) | {N_QUERIES} mixed queries ({hits_noe} hits)"
        );
        println!("  Exact Parity Verified: out_noesis == out_rust_sip == out_rust_fib (100%)\n");
        println!(
            "  1. Batch Insert ({N_ENTRIES} unique u64->u64 entries into {TABLE_CAP}-slot table)\n\
             \x20    • Rust HashMap (Default SipHash)       : {:>8.2} µs  ({:>5.2} ns/op)\n\
             \x20    • Rust HashMap (Fair FibHash Mixer)    : {:>8.2} µs  ({:>5.2} ns/op)\n\
             \x20    • Noesis !N2 SwissTable (0-unsafe 0-BC): {:>8.2} µs  ({:>5.2} ns/op)\n\
             \x20      --> {:.2}x vs Default SipHash | {:.2}x vs Fair FibHash",
            t_ins_rust_sip,
            ins_ns_sip,
            t_ins_rust_fib,
            ins_ns_fib,
            t_ins_noesis,
            ins_ns_noe,
            t_ins_rust_sip / t_ins_noesis,
            t_ins_rust_fib / t_ins_noesis,
        );
        println!(
            "\n  2. Batch Lookup ({N_QUERIES} mixed 50% hit / 50% miss queries)\n\
             \x20    • Rust HashMap (Default SipHash)       : {:>8.2} µs  ({:>5.2} ns/op)\n\
             \x20    • Rust HashMap (Fair FibHash Mixer)    : {:>8.2} µs  ({:>5.2} ns/op)\n\
             \x20    • Noesis !N2 SwissTable (0-unsafe 0-BC): {:>8.2} µs  ({:>5.2} ns/op)\n\
             \x20      --> {:.2}x vs Default SipHash | {:.2}x vs Fair FibHash",
            t_lkp_rust_sip,
            lkp_ns_sip,
            t_lkp_rust_fib,
            lkp_ns_fib,
            t_lkp_noesis,
            lkp_ns_noe,
            t_lkp_rust_sip / t_lkp_noesis,
            t_lkp_rust_fib / t_lkp_noesis,
        );
        println!(
            "================================================================================"
        );

        dlclose(handle);
    }
    let _ = fs::remove_file(&so_path);
}
