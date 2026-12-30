//! Flagship Benchmark 3: Zero-Unsafe In-Place Quicksort / Hybrid Sort vs. Rust `sort_unstable`.
//!
//! Run with full native CPU optimizations enabled on BOTH compilers:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release --example bench_sort

use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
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

type SortU64Fn = unsafe extern "C" fn(*mut u64, usize, *mut u8, usize);

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline(never)]
fn rust_std_sort_unstable(data: &mut [u64]) {
    data.sort_unstable();
}

/// Measures minimum elapsed latency (µs) for both Rust and Noesis in interleaved trials,
/// copying `template` into fresh working buffers OUTSIDE the timed region so every trial
/// sorts the exact same unsorted input in-place under identical CPU clock / thermal conditions.
fn measure_head_to_head_min_us<F1, F2>(
    template: &[u64],
    rust_work: &mut [u64],
    noe_work: &mut [u64],
    warmup: usize,
    trials: usize,
    mut run_rust: F1,
    mut run_noesis: F2,
) -> (f64, f64)
where
    F1: FnMut(&mut [u64]),
    F2: FnMut(&mut [u64]),
{
    for _ in 0..warmup {
        rust_work.copy_from_slice(template);
        run_rust(black_box(rust_work));
        black_box(&rust_work[0]);

        noe_work.copy_from_slice(template);
        run_noesis(black_box(noe_work));
        black_box(&noe_work[0]);
    }
    let mut best_rust = f64::INFINITY;
    let mut best_noesis = f64::INFINITY;
    for _ in 0..trials {
        rust_work.copy_from_slice(template);
        let t0 = Instant::now();
        run_rust(black_box(rust_work));
        let dt_rust = t0.elapsed().as_secs_f64() * 1e6;
        black_box(&rust_work[0]);
        if dt_rust < best_rust {
            best_rust = dt_rust;
        }

        noe_work.copy_from_slice(template);
        let t1 = Instant::now();
        run_noesis(black_box(noe_work));
        let dt_noe = t1.elapsed().as_secs_f64() * 1e6;
        black_box(&noe_work[0]);
        if dt_noe < best_noesis {
            best_noesis = dt_noe;
        }
    }
    (best_rust, best_noesis)
}

struct BenchCase {
    name: &'static str,
    data: Vec<u64>,
}

fn main() {
    let src = fs::read_to_string("examples/sys/quicksort.noe")
        .expect("failed to read examples/sys/quicksort.noe");
    let module = parse_sys_noe(&src).expect("failed to parse examples/sys/quicksort.noe");

    println!("{}", render_sys_lens_report(&module).unwrap());

    let so_path = PathBuf::from(format!(
        "/tmp/libnoesis_bench_sort_{}.so",
        std::process::id()
    ));
    let artifacts = compile_shared_lib(&module, "noesis", &so_path)
        .expect("native compilation of quicksort.noe failed");

    let n = 262_144usize;
    let mut rng = 0xD1B5_4A32_D192_ED03u64;

    // 1. Uniform Random u64
    let random_data: Vec<u64> = (0..n).map(|_| xorshift64(&mut rng)).collect();

    // 2. Nearly-Sorted / Organ-Pipe (ascending then descending with light local jitter)
    let half = n / 2;
    let mut pipe_data: Vec<u64> = (0..n)
        .map(|i| {
            if i < half {
                i as u64
            } else {
                (n - 1 - i) as u64
            }
        })
        .collect();
    for _ in 0..256 {
        let a = (xorshift64(&mut rng) as usize) % n;
        let b = (xorshift64(&mut rng) as usize) % n;
        pipe_data.swap(a, b);
    }

    // 3. Few-Unique Keys (values mod 16)
    let few_unique_data: Vec<u64> = (0..n).map(|_| xorshift64(&mut rng) % 16).collect();

    let cases = [
        BenchCase {
            name: "1. Uniform Random (262,144 u64)",
            data: random_data,
        },
        BenchCase {
            name: "2. Nearly-Sorted / Organ-Pipe (262,144 u64)",
            data: pipe_data,
        },
        BenchCase {
            name: "3. Few-Unique Keys mod 16 (262,144 u64)",
            data: few_unique_data,
        },
    ];

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    unsafe {
        let handle = dlopen(c_path.as_ptr(), RTLD_NOW);
        assert!(!handle.is_null(), "dlopen failed");

        let sym = CString::new("noesis_sort_u64").unwrap();
        let raw_sym = dlsym(handle, sym.as_ptr());
        assert!(!raw_sym.is_null(), "dlsym(noesis_sort_u64) failed");
        let fn_sort: SortU64Fn = std::mem::transmute(raw_sym);

        let mut rust_work = vec![0u64; n];
        let mut noe_work = vec![0u64; n];
        let mut arena = [0u8; 4096];

        println!(
            "================================================================================"
        );
        println!("  FLAGSHIP BENCHMARK 3: IN-PLACE SORT — NOESIS (!N2) vs. RUST `sort_unstable`");
        println!(
            "  N = {n} u64 elements | Proven 0-BC ops = {} | 0 `unsafe` | 0 heap allocs",
            artifacts.eliminated_bounds_checks
        );
        println!(
            "================================================================================"
        );

        for case in &cases {
            let (t_rust_us, t_noe_us) = measure_head_to_head_min_us(
                &case.data,
                &mut rust_work,
                &mut noe_work,
                5,
                30,
                |buf| {
                    rust_std_sort_unstable(buf);
                },
                |buf| {
                    fn_sort(buf.as_mut_ptr(), buf.len(), arena.as_mut_ptr(), arena.len());
                },
            );

            assert_eq!(
                noe_work, rust_work,
                "output mismatch on benchmark `{}`",
                case.name
            );

            let rust_meps = (n as f64) / t_rust_us;
            let noe_meps = (n as f64) / t_noe_us;
            let speedup = t_rust_us / t_noe_us;

            println!(
                "  {}\n\
                 \x20    • Rust std `slice::sort_unstable()` : {:>9.2} µs  ({:>6.2} M elems/s)\n\
                 \x20    • Noesis !N2 Native `sort_u64`      : {:>9.2} µs  ({:>6.2} M elems/s)  --> {:.2}x vs Rust std\n",
                case.name, t_rust_us, rust_meps, t_noe_us, noe_meps, speedup
            );
        }

        println!(
            "================================================================================"
        );

        dlclose(handle);
    }

    let _ = fs::remove_file(&so_path);
}
