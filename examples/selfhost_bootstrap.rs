//! Flagship Self-Hosting Bootstrap Proof & Timing Benchmark:
//! `RUSTFLAGS="-C target-cpu=native" cargo run --release --example selfhost_bootstrap`

use noesis::selfhost::{benchmark_rustc_llvm_ir_us, hex32, run_full_bootstrap};

fn main() {
    println!("================================================================================");
    println!("  NOESIS `!N2` SELF-HOSTING COMPILER (`noesisc`) — 4-STAGE CRYPTOGRAPHIC PROOF");
    println!("================================================================================");

    let (report, stage2) = match run_full_bootstrap() {
        Ok(res) => res,
        Err(e) => {
            eprintln!("SELF-HOSTING BOOTSTRAP FAILED: {e}");
            std::process::exit(1);
        }
    };

    println!("\n[1] Modular Source & Stage-0 Formal Safety Proof (`selfhost/noesisc/`)");
    println!(
        "  Modular source        : {} modules -> {} bytes linked ({} lines, {} functions)",
        report.source_modules, report.source_bytes, report.source_lines, report.source_functions
    );
    println!("  Linked SHA-256        : {}", hex32(&report.source_sha256));
    println!("  Linked BLAKE3         : {}", hex32(&report.source_blake3));
    println!(
        "  unsafe / trusted      : {} unsafe, {} trusted",
        report.unsafe_blocks, report.trusted_blocks
    );
    println!(
        "  Bounds checks proven  : {} eliminated ({} loads + {} stores, {} arena_allocs)",
        report.eliminated_bounds_checks,
        report.proven_loads,
        report.proven_stores,
        report.arena_allocs
    );
    println!(
        "  Stage-0 verify + llvm : {:.2} ms verify, {:.2} ms NIR->LLVM->stage1.so",
        report.stage0_verify_us as f64 / 1000.0,
        report.stage0_compile_us as f64 / 1000.0
    );

    println!("\n[2] 4-Stage Bootstrap Diamond (Stage-0 -> Stage-1 -> Stage-2 -> Stage-3)");
    println!(
        "  Stage-1 (`stage1.so`) -> stage1_emitted.ll : {} bytes in {} us ({:.3} ms)",
        report.stage1_ir_bytes,
        report.stage1_compile_us,
        report.stage1_compile_us as f64 / 1000.0
    );
    println!(
        "  Stage-1 clang-18 -O3  -> stage2.o/.so      : {} bytes ELF .o in {:.2} ms",
        report.stage2_obj_bytes,
        report.stage1_clang_us as f64 / 1000.0
    );
    println!(
        "  Stage-2 (`stage2.so`) -> stage2_emitted.ll : {} bytes in {} us ({:.3} ms)",
        report.stage2_ir_bytes,
        report.stage2_compile_us,
        report.stage2_compile_us as f64 / 1000.0
    );
    println!(
        "  Stage-2 clang-18 -O3  -> stage3.o/.so      : {} bytes ELF .o in {:.2} ms",
        report.stage3_obj_bytes,
        report.stage2_clang_us as f64 / 1000.0
    );
    println!(
        "  Stage-3 (`stage3.so`) -> stage3_emitted.ll : {} bytes in {} us ({:.3} ms)",
        report.stage3_ir_bytes,
        report.stage3_compile_us,
        report.stage3_compile_us as f64 / 1000.0
    );

    println!("\n[3] Cryptographic Fixed-Point Identity Proof (Zero-Dep SHA-256 & BLAKE3)");
    println!(
        "  Stage-1 IR SHA-256    : {}",
        hex32(&report.stage1_ir_sha256)
    );
    println!(
        "  Stage-2 IR SHA-256    : {}",
        hex32(&report.stage2_ir_sha256)
    );
    println!(
        "  Stage-3 IR SHA-256    : {}",
        hex32(&report.stage3_ir_sha256)
    );
    println!(
        "  Stage-1==2==3 BLAKE3  : {}",
        hex32(&report.stage2_ir_blake3)
    );
    println!(
        "  Stage-2 ELF .o SHA256 : {}",
        hex32(&report.stage2_obj_sha256)
    );
    println!(
        "  Stage-3 ELF .o SHA256 : {}",
        hex32(&report.stage3_obj_sha256)
    );
    println!(
        "  Stage-2==3 .o BLAKE3  : {}",
        hex32(&report.stage2_obj_blake3)
    );
    println!(
        "  FIXED-POINT VERIFIED  : IR={}  NATIVE_ELF_OBJ={}",
        report.ir_fixed_point_verified, report.obj_fixed_point_verified
    );

    // Stage-2 compiles & natively runs a real user `.noe` program (`json_delim_scan`)
    let user_prog = r#"!N2
fn json_delim_scan %0:ro<u8> -> u64
  %1:usize = len %0
  %2:u64 = reduce_add 0 %1 %3
    %4:u8 = ld %0 %3
    %5:bool = eq %4 123
    %6:bool = eq %4 125
    %7:bool = or %5 %6
    %8:bool = eq %4 58
    %9:bool = eq %4 44
    %10:bool = or %8 %9
    %11:bool = or %7 %10
    %12:u64 = sel %11 1 0
    yield %12
  ret %2
end
"#;
    let user_lib = stage2
        .compile_to_shared_lib(user_prog, "example_json_scan")
        .expect("Stage-2 failed to compile user json_delim_scan");
    let sample =
        br#"{"selfhost":true,"stages":[1,2,3],"fixed_point":{"sha256":"exact","unsafe":0}}"#;
    let expected = sample
        .iter()
        .filter(|&&b| matches!(b, b'{' | b'}' | b':' | b','))
        .count() as u64;
    let got = unsafe {
        let f: unsafe extern "C" fn(*const u8, usize) -> u64 =
            user_lib.sym("noesis_json_delim_scan").unwrap();
        f(sample.as_ptr(), sample.len())
    };
    assert_eq!(got, expected);
    println!("\n[4] Stage-2 Self-Hosted User Program Execution (`json_delim_scan`)");
    println!(
        "  Stage-2 compile time  : {} us (IR) + {:.2} ms (clang-18 -O3)",
        user_lib.ir_compile_us(),
        user_lib.clang_us() as f64 / 1000.0
    );
    println!("  Native execution      : got={got}, rust_ref={expected} [EXACT MATCH]");

    // Throughput benchmark: warm Stage-2 self-compilation latency vs rustc
    let linked_src = noesis::selfhost::noesisc_source();
    let mut best_us = u64::MAX;
    for _ in 0..10 {
        let (_, us) = stage2
            .compile(linked_src)
            .expect("warm Stage-2 self-compile failed");
        best_us = best_us.min(us);
    }
    let mb_per_sec = if best_us > 0 {
        (report.source_bytes as f64 / 1_000_000.0) / (best_us as f64 / 1_000_000.0)
    } else {
        0.0
    };
    println!("\n[5] Self-Compilation Latency Benchmark (Pure Noesis-in-Noesis vs rustc)");
    println!(
        "  Stage-2 warm self-compile ({} mods / {} lines / {} KB) : {} us ({:.3} ms) [{:.1} MB/s]",
        report.source_modules,
        report.source_lines,
        report.source_bytes / 1024,
        best_us,
        best_us as f64 / 1000.0,
        mb_per_sec
    );
    if let Some(rustc_us) = benchmark_rustc_llvm_ir_us() {
        let ratio = rustc_us as f64 / best_us.max(1) as f64;
        println!(
            "  rustc --emit=llvm-ir -O (14-line kernel)        : {} us ({:.2} ms)",
            rustc_us,
            rustc_us as f64 / 1000.0
        );
        println!(
            "  Front-end speedup (10-module selfhost vs 14-line rustc): {:.1}x faster!",
            ratio
        );
    }
    println!("================================================================================");
}
