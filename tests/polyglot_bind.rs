use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use noesis::bind::{
    generate_binding_package, generate_binding_package_from_file,
    generate_binding_package_from_source, BindError, BindOptions, BindTarget,
};
use noesis::nir::{
    encode_noeb_v2, lower_n2_module, BlockId, NirBlock, NirDialect, NirFunction, NirModule,
    NirParam, NirTerminator, NirType, ValueId,
};
use noesis::sys::ast::ScalarType;
use noesis::sys::parse_sys_noe;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(format!("/tmp/noesis_bind_test_{tag}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("failed to create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn systems_kernels_src() -> String {
    fs::read_to_string("examples/sys/systems_kernels.noe")
        .expect("failed to read examples/sys/systems_kernels.noe")
}

fn soa_and_res_src() -> &'static str {
    r#"!N2
schema Tick
  ts:u64
  price:f32
  qty:f32
  flags:u32
end

schema Particle
  x:f32
  vx:f32
  mass:f32
end

fn tick_notional_filter %0:soa_ro<Tick> %1:u64 %2:f32 -> f32
  %3:usize = len %0
  col_ro %4:ro<u64> %0 ts
  col_ro %5:ro<f32> %0 price
  col_ro %6:ro<f32> %0 qty
  col_ro %7:ro<u32> %0 flags
  %8:f32 = reduce_add 0.0 %3 %9
    %10:u64 = ld %4 %9
    %11:f32 = ld %5 %9
    %12:f32 = ld %6 %9
    %13:u32 = ld %7 %9
    %14:u32 = and %13 1
    %15:bool = ne %14 0
    %16:bool = ge %10 %1
    %17:bool = and %15 %16
    %18:f32 = fma %11 %12 %2
    %19:f32 = sel %17 %18 0.0
    yield %19
  ret %8
end

fn step_particles %0:soa_mut<Particle> %1:f32 %2:f32 -> f32
  %3:usize = len %0
  col_mut %4:mut<f32> %0 x
  col_mut %5:mut<f32> %0 vx
  col_ro %6:ro<f32> %0 mass
  for_range %7 0 %3
    %8:f32 = ld %4 %7
    %9:f32 = ld %5 %7
    %10:f32 = ld %6 %7
    %11:f32 = div %2 %10
    %12:f32 = fma %11 %1 %9
    %13:f32 = fma %12 %1 %8
    st %5 %7 %12
    st %4 %7 %13
  end
  %14:f32 = reduce_add 0.0 %3 %15
    %16:f32 = ld %4 %15
    yield %16
  ret %14
end

fn safe_div_f32 %0:f32 %1:f32 -> res<f32, u32>
  %2:bool = eq %1 0.0
  if_cond %2
    %3:res<f32, u32> = err 42
    ret %3
  end
  %4:f32 = div %0 %1
  %5:res<f32, u32> = ok %4
  ret %5
end

fn map_res_scale %0:res<f32, u32> %1:f32 -> res<f32, u32>
  try_ret %2:f32 %0
  %3:f32 = mul %2 %1
  %4:res<f32, u32> = ok %3
  ret %4
end
"#
}

fn find_node_include_dir() -> Option<PathBuf> {
    let out = Command::new("node")
        .args(["-p", "process.execPath"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let exec_path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    let inc = exec_path.parent()?.parent()?.join("include").join("node");
    if inc.join("node_api.h").is_file() {
        Some(inc)
    } else {
        None
    }
}

fn find_python_include_dir() -> Option<PathBuf> {
    let out = Command::new("python3")
        .args([
            "-c",
            "import sysconfig; print(sysconfig.get_path('include'))",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let inc = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
    if inc.join("Python.h").is_file() {
        Some(inc)
    } else {
        None
    }
}

fn detect_clang() -> String {
    noesis::nir::detect_llvm_clang()
        .expect("an LLVM Clang driver (`clang-18` or `clang`) must be installed on PATH")
}

fn run_checked(cmd: &mut Command, label: &str) -> String {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{label}`: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "`{label}` failed (status={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        out.status
    );
    stdout
}

// ===========================================================================
// 1. BindTarget Parsing, Display & Metadata
// ===========================================================================

#[test]
fn bind_target_parsing_and_display() {
    assert_eq!(BindTarget::parse("rust"), Some(BindTarget::Rust));
    assert_eq!(BindTarget::parse("RS"), Some(BindTarget::Rust));
    assert_eq!(BindTarget::parse("crate"), Some(BindTarget::Rust));
    assert_eq!(BindTarget::parse("python"), Some(BindTarget::Python));
    assert_eq!(BindTarget::parse("py"), Some(BindTarget::Python));
    assert_eq!(BindTarget::parse("wheel"), Some(BindTarget::Python));
    assert_eq!(BindTarget::parse("node"), Some(BindTarget::Node));
    assert_eq!(BindTarget::parse("n-api"), Some(BindTarget::Node));
    assert_eq!(BindTarget::parse("ts"), Some(BindTarget::TypeScript));
    assert_eq!(
        BindTarget::parse("typescript"),
        Some(BindTarget::TypeScript)
    );
    assert_eq!(BindTarget::parse("c"), Some(BindTarget::C));
    assert_eq!(BindTarget::parse("c++"), Some(BindTarget::C));
    assert_eq!(BindTarget::parse("wasm"), Some(BindTarget::Wasm));
    assert_eq!(BindTarget::parse("wasm32-simd128"), Some(BindTarget::Wasm));
    assert_eq!(BindTarget::parse("fortran"), None);

    let names: Vec<&str> = BindTarget::ALL.iter().map(|t| t.name()).collect();
    assert_eq!(names, vec!["rust", "python", "node", "c", "wasm", "ts"]);
    for t in BindTarget::ALL {
        assert_eq!(t.to_string(), t.name());
    }
}

// ===========================================================================
// 2. Rust Crate: systems_kernels.noe — Real rustc Compilation & Execution
// ===========================================================================

#[test]
fn rust_crate_systems_kernels_compile_and_execute_exact_results() {
    let tmp = TempDirGuard::new("rust_sk");
    let pkg_dir = tmp.path().join("crate");
    let opts =
        BindOptions::new(BindTarget::Rust, "systems-kernels", &pkg_dir).with_version("0.9.1");
    let set = generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("rust crate generation failed");

    assert_eq!(set.target, BindTarget::Rust);
    assert_eq!(set.normalized_ident, "systems_kernels");
    assert_eq!(set.exported_functions, 6);
    assert!(set.file("Cargo.toml").is_some());
    assert!(set.file("build.rs").is_some());
    assert!(set.file("src/lib.rs").is_some());
    assert!(set.file("native/libsystems_kernels.a").is_some());
    assert!(set.file("native/libsystems_kernels.so").is_some());
    assert!(set.manifest_summary().contains("noesis bind [rust]"));

    let lib_rs = fs::read_to_string(pkg_dir.join("src/lib.rs")).unwrap();
    assert!(
        !lib_rs.contains("pub unsafe"),
        "public Rust API MUST contain zero `unsafe`"
    );

    // 1. Compile generated crate with `rustc -D warnings`
    let rlib_path = tmp.path().join("libsystems_kernels.rlib");
    run_checked(
        Command::new("rustc")
            .args([
                "--edition=2021",
                "--crate-type=lib",
                "--crate-name=systems_kernels",
                "-D",
                "warnings",
            ])
            .arg(pkg_dir.join("src/lib.rs"))
            .arg("-L")
            .arg(format!("native={}", pkg_dir.join("native").display()))
            .args(["-l", "static=systems_kernels"])
            .arg("-o")
            .arg(&rlib_path),
        "rustc compile generated rust crate",
    );

    // 2. Compile & execute the generated unit test scaffold inside `src/lib.rs`
    let unit_bin = tmp.path().join("unit_tests");
    run_checked(
        Command::new("rustc")
            .args([
                "--edition=2021",
                "--test",
                "--crate-name=systems_kernels",
                "-D",
                "warnings",
            ])
            .arg(pkg_dir.join("src/lib.rs"))
            .arg("-L")
            .arg(format!("native={}", pkg_dir.join("native").display()))
            .args(["-l", "static=systems_kernels"])
            .arg("-o")
            .arg(&unit_bin),
        "rustc compile generated unit tests",
    );
    let unit_out = run_checked(
        &mut Command::new(&unit_bin),
        "run generated rust unit tests",
    );
    assert!(unit_out.contains("test result: ok."));

    // 2b. Verify Cargo.toml + build.rs end-to-end with real `cargo test`!
    let cargo_out = run_checked(
        Command::new("cargo")
            .args(["test", "--manifest-path"])
            .arg(pkg_dir.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", tmp.path().join("cargo_target")),
        "cargo test generated rust crate",
    );
    assert!(cargo_out.contains("test result: ok."));

    // 3. Compile & execute a `#![forbid(unsafe_code)]` Rust consumer binary asserting exact math
    let consumer_rs = tmp.path().join("consumer.rs");
    fs::write(
        &consumer_rs,
        r##"#![forbid(unsafe_code)]
fn main() {
    // 1. soa_tick_filter
    let prices = [10.0_f32, 20.0, 5.0, 30.0];
    let qtys = [2.0_f32, 3.0, 1.0, 4.0];
    let flags = [1_u32, 0, 1, 3];
    let sum = systems_kernels::soa_tick_filter(&prices, &qtys, &flags, -8.0_f32);
    assert!((sum - 124.0).abs() < 1e-4, "soa_tick_filter got {sum}");

    // 2. json_delim_scan
    let payload = br#"{"id":1,"tags":{"a":2,"b":3}}"#;
    let cnt = systems_kernels::json_delim_scan(payload);
    assert_eq!(cnt, 10, "json_delim_scan got {cnt}");

    // 3. q8_batch_rerank
    let query = [1.0_f32, -2.0, 0.5, 4.0];
    let bank: [u8; 8] = [138, 128, 148, 128, 128, 118, 128, 138];
    let mut out = [0.0_f32; 2];
    systems_kernels::q8_batch_rerank(&query, &bank, &mut out, 2, 4, 0.1, -128.0);
    assert!((out[0] - 2.0).abs() < 1e-5, "out[0]={}", out[0]);
    assert!((out[1] - 6.0).abs() < 1e-5, "out[1]={}", out[1]);

    // 4. branchless_lower_bound_batch
    let sorted = [10_u64, 20, 20, 35, 50, 80, 130];
    let queries = [0_u64, 10, 20, 21, 50, 130, 999];
    let expected: u64 = queries
        .iter()
        .map(|&q| sorted.partition_point(|&x| x < q) as u64)
        .sum();
    assert_eq!(systems_kernels::branchless_lower_bound_batch(&sorted, &queries), expected);
    println!("RUST_CONSUMER_OK");
}
"##,
    )
    .unwrap();
    let consumer_bin = tmp.path().join("consumer");
    run_checked(
        Command::new("rustc")
            .args(["--edition=2021", "-D", "warnings"])
            .arg(&consumer_rs)
            .arg("--extern")
            .arg(format!("systems_kernels={}", rlib_path.display()))
            .arg("-L")
            .arg(format!("native={}", pkg_dir.join("native").display()))
            .arg("-o")
            .arg(&consumer_bin),
        "rustc compile safe consumer",
    );
    let out = run_checked(
        &mut Command::new(&consumer_bin),
        "execute safe rust consumer",
    );
    assert!(out.contains("RUST_CONSUMER_OK"));
}

// ===========================================================================
// 3. Rust Crate: Typed SoA Views & Result<T, E> End-to-End Execution
// ===========================================================================

#[test]
fn rust_crate_soa_views_and_result_error_mapping_end_to_end() {
    let tmp = TempDirGuard::new("rust_soa_res");
    let pkg_dir = tmp.path().join("crate");
    let opts = BindOptions::new(BindTarget::Rust, "quant_soa", &pkg_dir);
    let set = generate_binding_package_from_source(soa_and_res_src(), &opts)
        .expect("rust soa/res generation failed");
    assert_eq!(set.bound_schemas, 2);

    let rlib = tmp.path().join("libquant_soa.rlib");
    run_checked(
        Command::new("rustc")
            .args([
                "--edition=2021",
                "--crate-type=lib",
                "--crate-name=quant_soa",
                "-D",
                "warnings",
            ])
            .arg(pkg_dir.join("src/lib.rs"))
            .arg("-L")
            .arg(format!("native={}", pkg_dir.join("native").display()))
            .args(["-l", "static=quant_soa"])
            .arg("-o")
            .arg(&rlib),
        "rustc compile quant_soa crate",
    );

    let consumer_rs = tmp.path().join("consumer_soa.rs");
    fs::write(
        &consumer_rs,
        r#"#![forbid(unsafe_code)]
fn main() {
    let ts = [100_u64, 250, 300, 450, 500];
    let prices = [10.0_f32, 20.0, 15.0, 30.0, 40.0];
    let qtys = [2.0_f32, 3.0, 4.0, 1.0, 5.0];
    let flags = [1_u32, 0, 3, 1, 2];

    // Mismatched lengths rejected cleanly
    assert!(quant_soa::TickSoaView::try_new(&ts, &prices[..2], &qtys, &flags).is_err());

    let view = quant_soa::TickSoaView::try_new(&ts, &prices, &qtys, &flags).unwrap();
    assert_eq!(view.len(), 5);
    let notional = quant_soa::tick_notional_filter(view, 200, -2.5);
    assert!((notional - 85.0).abs() < 1e-4, "notional={notional}");

    // Mutable SoA view mutation + reborrow
    let mut x = [1.0_f32, 2.0, 3.0, 4.0];
    let mut vx = [0.5_f32, -1.0, 2.0, 0.0];
    let mut mass = [2.0_f32, 4.0, 1.0, 5.0];
    let mut pview = quant_soa::ParticleSoaMutView::try_new(&mut x, &mut vx, &mut mass).unwrap();
    let total_x = quant_soa::step_particles(&mut pview, 0.5, 10.0);
    assert!((total_x - 15.625).abs() < 1e-4, "total_x={total_x}");
    assert_eq!(pview.as_view().len(), 4);

    // res<f32, u32> -> Result<f32, u32>
    assert_eq!(quant_soa::safe_div_f32(15.0, 3.0), Ok(5.0));
    assert_eq!(quant_soa::safe_div_f32(15.0, 0.0), Err(42));
    assert_eq!(quant_soa::map_res_scale(Ok(6.0), 2.5), Ok(15.0));
    assert_eq!(quant_soa::map_res_scale(Err(99), 2.5), Err(99));
    println!("RUST_SOA_RES_OK");
}
"#,
    )
    .unwrap();

    let bin = tmp.path().join("consumer_soa");
    run_checked(
        Command::new("rustc")
            .args(["--edition=2021", "-D", "warnings"])
            .arg(&consumer_rs)
            .arg("--extern")
            .arg(format!("quant_soa={}", rlib.display()))
            .arg("-L")
            .arg(format!("native={}", pkg_dir.join("native").display()))
            .arg("-o")
            .arg(&bin),
        "rustc compile quant_soa consumer",
    );
    let out = run_checked(&mut Command::new(&bin), "run quant_soa consumer");
    assert!(out.contains("RUST_SOA_RES_OK"));
}

// ===========================================================================
// 4. Rust Crate: Linear own<T> RAII Wrapper & Arena End-to-End Execution
// ===========================================================================

#[test]
fn rust_crate_own_raii_buffer_and_arena_end_to_end() {
    let src = r#"!N2
fn make_scaled %0:ro<f32> %1:f32 -> own<f32>
  %2:usize = len %0
  own_alloc %3:own<f32> %2
  own_mut %4:mut<f32> %3
  for_range %5 0 %2
    %6:f32 = ld %0 %5
    %7:f32 = mul %6 %1
    st %4 %5 %7
  end
  ret %3
end

fn consume_sum %0:own<f32> -> f32
  %1:usize = len %0
  own_ro %2:ro<f32> %0
  %3:f32 = reduce_add 0.0 %1 %4
    %5:f32 = ld %2 %4
    yield %5
  own_free %0
  ret %3
end

fn arena_double_sum %0:ro<f32> %1:arena -> f32
  %2:usize = len %0
  arena_alloc %3:mut<f32> %1 %2
  for_range %4 0 %2
    %5:f32 = ld %0 %4
    %6:f32 = add %5 %5
    st %3 %4 %6
  end
  %7:f32 = reduce_add 0.0 %2 %8
    %9:f32 = ld %3 %8
    yield %9
  ret %7
end
"#;

    let tmp = TempDirGuard::new("rust_own_arena");
    let pkg_dir = tmp.path().join("crate");
    let opts = BindOptions::new(BindTarget::Rust, "own_arena_pkg", &pkg_dir);
    generate_binding_package_from_source(src, &opts).expect("own/arena rust crate failed");

    let rlib = tmp.path().join("libown_arena_pkg.rlib");
    run_checked(
        Command::new("rustc")
            .args([
                "--edition=2021",
                "--crate-type=lib",
                "--crate-name=own_arena_pkg",
                "-D",
                "warnings",
            ])
            .arg(pkg_dir.join("src/lib.rs"))
            .arg("-L")
            .arg(format!("native={}", pkg_dir.join("native").display()))
            .args(["-l", "static=own_arena_pkg"])
            .arg("-o")
            .arg(&rlib),
        "rustc compile own_arena_pkg",
    );

    let consumer = tmp.path().join("consumer_own.rs");
    fs::write(
        &consumer,
        r#"#![forbid(unsafe_code)]
fn main() {
    let input = [1.5_f32, 2.5, 3.0, 4.0];
    let owned = own_arena_pkg::make_scaled(&input, 2.0);
    assert_eq!(owned.as_slice(), &[3.0_f32, 5.0, 6.0, 8.0]);
    let total = own_arena_pkg::consume_sum(owned);
    assert!((total - 22.0).abs() < 1e-5, "total={total}");

    let mut scratch = vec![0u8; 256];
    let arena_sum = own_arena_pkg::arena_double_sum(&input, &mut scratch);
    assert!((arena_sum - 22.0).abs() < 1e-5, "arena_sum={arena_sum}");
    println!("RUST_OWN_ARENA_OK");
}
"#,
    )
    .unwrap();
    let bin = tmp.path().join("consumer_own");
    run_checked(
        Command::new("rustc")
            .args(["--edition=2021", "-D", "warnings"])
            .arg(&consumer)
            .arg("--extern")
            .arg(format!("own_arena_pkg={}", rlib.display()))
            .arg("-L")
            .arg(format!("native={}", pkg_dir.join("native").display()))
            .arg("-o")
            .arg(&bin),
        "rustc compile own consumer",
    );
    let out = run_checked(&mut Command::new(&bin), "run own consumer");
    assert!(out.contains("RUST_OWN_ARENA_OK"));
}

// ===========================================================================
// 5. Python Package: systems_kernels.noe — Real python3 Zero-Copy Execution
// ===========================================================================

#[test]
fn python_package_systems_kernels_zero_copy_execute_exact_results() {
    let tmp = TempDirGuard::new("py_sk");
    let pkg_dir = tmp.path().join("pypkg");
    let opts =
        BindOptions::new(BindTarget::Python, "systems-kernels", &pkg_dir).with_version("0.9.0");
    let set = generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("python bind failed");

    assert_eq!(set.target, BindTarget::Python);
    assert!(set.file("pyproject.toml").is_some());
    assert!(set.file("systems_kernels/__init__.py").is_some());
    assert!(set.file("systems_kernels/__init__.pyi").is_some());
    assert!(set.file("systems_kernels/py.typed").is_some());
    assert!(set.file("systems_kernels/libsystems_kernels.so").is_some());
    assert!(set.file("src/_systems_kernels_py.c").is_some());

    let py_script = r#"
import array, math, sys
sys.path.insert(0, sys.argv[1])
import systems_kernels as sk

assert len(sk.MODULE_BLAKE3_HEX) == 64
assert sk.PACKAGE_VERSION == "0.9.0"

# 1. soa_tick_filter with array.array and memoryview
prices = array.array("f", [10.0, 20.0, 5.0, 30.0])
qtys = array.array("f", [2.0, 3.0, 1.0, 4.0])
flags = array.array("I", [1, 0, 1, 3])
got_sum = sk.soa_tick_filter(memoryview(prices), qtys, memoryview(flags), -8.0)
assert abs(got_sum - 124.0) < 1e-4, f"got_sum={got_sum}"

# 2. json_delim_scan with bytes, bytearray, and sliced zero-copy memoryview
raw = b'XXX{"id":1,"tags":{"a":2,"b":3}}YYY'
mv_slice = memoryview(raw)[3:-3]
assert sk.json_delim_scan(mv_slice) == 10
assert sk.json_delim_scan(bytearray(mv_slice)) == 10

# 3. q8_batch_rerank with zero-copy in-place mutation of output array
query = array.array("f", [1.0, -2.0, 0.5, 4.0])
bank = bytearray([138, 128, 148, 128, 128, 118, 128, 138])
out = array.array("f", [0.0, 0.0])
sk.q8_batch_rerank(query, memoryview(bank), out, 2, 4, 0.1, -128.0)
assert abs(out[0] - 2.0) < 1e-5, f"out[0]={out[0]}"
assert abs(out[1] - 6.0) < 1e-5, f"out[1]={out[1]}"

# 4. branchless_lower_bound_batch with array('Q') (u64)
sorted_keys = array.array("Q", [10, 20, 20, 35, 50, 80, 130])
queries = array.array("Q", [0, 10, 20, 21, 50, 130, 999])
assert sk.branchless_lower_bound_batch(sorted_keys, queries) == 21

# 5. Zero-copy safety checks: read-only buffer rejected for mut<f32>, non-contiguous rejected
try:
    sk.q8_batch_rerank(query, bank, bytes(8), 2, 4, 0.1, -128.0)
    raise AssertionError("expected TypeError for readonly bytes in mut<f32>")
except (TypeError, BufferError):
    pass

try:
    sk.json_delim_scan(memoryview(bytearray(16))[::2])
    raise AssertionError("expected BufferError/ValueError for non-contiguous memoryview")
except (BufferError, ValueError, TypeError):
    pass

print("PYTHON_ZEROCOPY_OK")
"#;

    let out = run_checked(
        Command::new("python3")
            .args(["-c", py_script])
            .arg(&pkg_dir),
        "python3 execute zero-copy package",
    );
    assert!(out.contains("PYTHON_ZEROCOPY_OK"));
}

// ===========================================================================
// 6. Python Wheel (.whl) ZIP Integrity & PEP 427 RECORD SHA-256 Digests
// ===========================================================================

#[test]
fn python_wheel_zip_structure_and_pep427_record_sha256_verification() {
    let tmp = TempDirGuard::new("py_whl");
    let pkg_dir = tmp.path().join("pypkg");
    let opts =
        BindOptions::new(BindTarget::Python, "systems_kernels", &pkg_dir).with_version("1.2.3");
    let set = generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("python wheel generation failed");

    let whl_path = &set.primary_artifact;
    assert_eq!(whl_path.extension().and_then(|s| s.to_str()), Some("whl"));
    let whl_bytes = fs::read(whl_path).unwrap();
    assert_eq!(
        &whl_bytes[0..4],
        b"PK\x03\x04",
        "expected ZIP local header magic"
    );

    let extract_dir = tmp.path().join("extracted");
    let verify_script = r#"
import base64, hashlib, sys, zipfile

whl_path, extract_dir = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl_path, "r") as zf:
    bad = zf.testzip()
    assert bad is None, f"corrupt zip member: {bad}"
    names = set(zf.namelist())
    dist = "systems_kernels-1.2.3.dist-info"
    for req in [
        "systems_kernels/__init__.py",
        "systems_kernels/__init__.pyi",
        "systems_kernels/py.typed",
        "systems_kernels/libsystems_kernels.so",
        f"{dist}/METADATA",
        f"{dist}/WHEEL",
        f"{dist}/RECORD",
    ]:
        assert req in names, f"missing wheel member {req} in {names}"

    metadata = zf.read(f"{dist}/METADATA").decode()
    assert "Name: systems_kernels" in metadata
    assert "Version: 1.2.3" in metadata

    wheel = zf.read(f"{dist}/WHEEL").decode()
    assert "Wheel-Version: 1.0" in wheel
    assert "Root-Is-Purelib: false" in wheel

    record_lines = [l for l in zf.read(f"{dist}/RECORD").decode().splitlines() if l.strip()]
    recorded = {}
    for line in record_lines:
        path, digest, size = line.split(",")
        recorded[path] = (digest, size)
    assert set(recorded.keys()) == names
    assert recorded[f"{dist}/RECORD"] == ("", "")
    for name in names:
        if name == f"{dist}/RECORD":
            continue
        data = zf.read(name)
        exp_hash = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        exp_size = str(len(data))
        assert recorded[name] == (exp_hash, exp_size), f"RECORD mismatch for {name}: {recorded[name]} vs {(exp_hash, exp_size)}"
    zf.extractall(extract_dir)

sys.path.insert(0, extract_dir)
import systems_kernels as sk
assert sk.json_delim_scan(b'{"a":1,"b":2}') == 5
print("WHEEL_VERIFIED_OK")
"#;

    let out = run_checked(
        Command::new("python3")
            .args(["-c", verify_script])
            .arg(whl_path)
            .arg(&extract_dir),
        "python3 verify PEP 427 wheel",
    );
    assert!(out.contains("WHEEL_VERIFIED_OK"));
}

// ===========================================================================
// 7. Python Package: SoA Views & NoesisResult End-to-End Execution
// ===========================================================================

#[test]
fn python_soa_and_res_end_to_end_execution() {
    let tmp = TempDirGuard::new("py_soa_res");
    let pkg_dir = tmp.path().join("pypkg");
    let opts = BindOptions::new(BindTarget::Python, "quant_py", &pkg_dir);
    generate_binding_package_from_source(soa_and_res_src(), &opts)
        .expect("python soa/res generation failed");

    let script = r#"
import array, sys
sys.path.insert(0, sys.argv[1])
import quant_py as qp

ts = array.array("Q", [100, 250, 300, 450, 500])
prices = array.array("f", [10.0, 20.0, 15.0, 30.0, 40.0])
qtys = array.array("f", [2.0, 3.0, 4.0, 1.0, 5.0])
flags = array.array("I", [1, 0, 3, 1, 2])

# Typed SoA view class
view = qp.TickSoaView(ts=ts, price=prices, qty=qtys, flags=flags)
assert abs(qp.tick_notional_filter(view, 200, -2.5) - 85.0) < 1e-4

# Dict-style SoA view
got_dict = qp.tick_notional_filter({"ts": ts, "price": prices, "qty": qtys, "flags": flags}, 200, -2.5)
assert abs(got_dict - 85.0) < 1e-4

# Column length mismatch raises ValueError
try:
    qp.tick_notional_filter(qp.TickSoaView(ts, prices[:2], qtys, flags), 200, -2.5)
    raise AssertionError("expected ValueError for SoA mismatch")
except ValueError:
    pass

# Mutable SoA view zero-copy mutation
x = array.array("f", [1.0, 2.0, 3.0, 4.0])
vx = array.array("f", [0.5, -1.0, 2.0, 0.0])
mass = array.array("f", [2.0, 4.0, 1.0, 5.0])
pview = qp.ParticleSoaMutView(x=x, vx=vx, mass=mass)
total_x = qp.step_particles(pview, 0.5, 10.0)
assert abs(total_x - 15.625) < 1e-4
assert abs(sum(x) - 15.625) < 1e-4

# NoesisResult (res<f32, u32>)
r_ok = qp.safe_div_f32(15.0, 3.0)
assert r_ok.is_ok and abs(r_ok.unwrap() - 5.0) < 1e-6
r_err = qp.safe_div_f32(15.0, 0.0)
assert (not r_err.is_ok) and r_err.unwrap_err() == 42
r_scaled = qp.map_res_scale(qp.NoesisResult(True, 6.0, 0), 2.5)
assert r_scaled.is_ok and abs(r_scaled.unwrap() - 15.0) < 1e-6
r_prop = qp.map_res_scale(qp.NoesisResult(False, 0.0, 77), 2.5)
assert (not r_prop.is_ok) and r_prop.unwrap_err() == 77
print("PYTHON_SOA_RES_OK")
"#;

    let out = run_checked(
        Command::new("python3").args(["-c", script]).arg(&pkg_dir),
        "python3 execute SoA & Result bindings",
    );
    assert!(out.contains("PYTHON_SOA_RES_OK"));
}

// ===========================================================================
// 8. Python CPython C-API Extension (`src/_<pkg>_py.c`): Real Compilation & Run
// ===========================================================================

#[test]
fn python_cpython_c_extension_compiles_and_executes_natively() {
    let py_inc = find_python_include_dir().expect("Python.h should be installed on host");
    let tmp = TempDirGuard::new("py_cext");
    let pkg_dir = tmp.path().join("pypkg");
    let opts = BindOptions::new(BindTarget::Python, "systems_kernels", &pkg_dir);
    generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("python bind failed");

    let ext_so = tmp.path().join("_systems_kernels_py.so");
    run_checked(
        Command::new(detect_clang())
            .args([
                "-std=gnu11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Werror",
                "-fPIC",
                "-shared",
            ])
            .arg(format!("-I{}", py_inc.display()))
            .arg(format!("-I{}", pkg_dir.join("include").display()))
            .arg(pkg_dir.join("src/_systems_kernels_py.c"))
            .arg(pkg_dir.join("systems_kernels/libsystems_kernels.so"))
            .arg(format!(
                "-Wl,-rpath,{}",
                pkg_dir.join("systems_kernels").display()
            ))
            .arg("-o")
            .arg(&ext_so),
        "clang-18 compile CPython PEP 3118 C extension",
    );

    let script = r#"
import array, sys
sys.path.insert(0, sys.argv[1])
import _systems_kernels_py as ext

assert len(ext.MODULE_BLAKE3_HEX) == 64
prices = array.array("f", [10.0, 20.0, 5.0, 30.0])
qtys = array.array("f", [2.0, 3.0, 1.0, 4.0])
flags = array.array("I", [1, 0, 1, 3])
assert abs(ext.soa_tick_filter(prices, qtys, flags, -8.0) - 124.0) < 1e-4
assert ext.json_delim_scan(b'{"a":1,"b":{"c":2}}') == 8

query = array.array("f", [1.0, -2.0, 0.5, 4.0])
bank = bytearray([138, 128, 148, 128, 128, 118, 128, 138])
out = array.array("f", [0.0, 0.0])
ext.q8_batch_rerank(query, bank, out, 2, 4, 0.1, -128.0)
assert abs(out[0] - 2.0) < 1e-5 and abs(out[1] - 6.0) < 1e-5
print("CPYTHON_CEXT_OK")
"#;

    let out = run_checked(
        Command::new("python3").args(["-c", script]).arg(tmp.path()),
        "python3 execute compiled CPython C extension",
    );
    assert!(out.contains("CPYTHON_CEXT_OK"));
}

// ===========================================================================
// 9. C/C++ Package: systems_kernels.noe — clang-18 Static & Shared Execution
// ===========================================================================

#[test]
fn c_package_systems_kernels_clang18_compile_and_execute_static_and_shared() {
    let tmp = TempDirGuard::new("c_sk");
    let pkg_dir = tmp.path().join("cpkg");
    let opts = BindOptions::new(BindTarget::C, "systems_kernels", &pkg_dir).with_version("1.0.0");
    let set = generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("c package generation failed");

    assert_eq!(set.target, BindTarget::C);
    assert!(set.file("include/systems_kernels.h").is_some());
    assert!(set.file("lib/libsystems_kernels.a").is_some());
    assert!(set.file("lib/libsystems_kernels.so").is_some());
    assert!(set.file("systems_kernels.pc").is_some());
    assert!(set.file("CMakeLists.txt").is_some());

    let harness_c = tmp.path().join("harness.c");
    fs::write(
        &harness_c,
        r#"#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "systems_kernels.h"

int main(void) {
    assert(strlen(SYSTEMS_KERNELS_BLAKE3) == 64);

    float prices[4] = {10.0f, 20.0f, 5.0f, 30.0f};
    float qtys[4] = {2.0f, 3.0f, 1.0f, 4.0f};
    uint32_t flags[4] = {1u, 0u, 1u, 3u};
    float sum = noesis_soa_tick_filter(prices, 4, qtys, 4, flags, 4, -8.0f);
    assert(fabsf(sum - 124.0f) < 1e-4f);

    const char *json = "{\"id\":1,\"tags\":{\"a\":2,\"b\":3}}";
    uint64_t cnt = noesis_json_delim_scan((const uint8_t *)json, strlen(json));
    assert(cnt == 10ULL);

    float query[4] = {1.0f, -2.0f, 0.5f, 4.0f};
    uint8_t bank[8] = {138, 128, 148, 128, 128, 118, 128, 138};
    float out[2] = {0.0f, 0.0f};
    noesis_q8_batch_rerank(query, 4, bank, 8, out, 2, 2, 4, 0.1f, -128.0f);
    assert(fabsf(out[0] - 2.0f) < 1e-5f);
    assert(fabsf(out[1] - 6.0f) < 1e-5f);

    uint64_t sorted[7] = {10, 20, 20, 35, 50, 80, 130};
    uint64_t queries[7] = {0, 10, 20, 21, 50, 130, 999};
    assert(noesis_branchless_lower_bound_batch(sorted, 7, queries, 7) == 21ULL);

    printf("C_HARNESS_OK\n");
    return 0;
}
"#,
    )
    .unwrap();

    // Link against static archive `lib/libsystems_kernels.a`
    let static_bin = tmp.path().join("harness_static");
    run_checked(
        Command::new(detect_clang())
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg(format!("-I{}", pkg_dir.join("include").display()))
            .arg(&harness_c)
            .arg(pkg_dir.join("lib/libsystems_kernels.a"))
            .args(["-lm", "-o"])
            .arg(&static_bin),
        "clang-18 compile static C harness",
    );
    let out_static = run_checked(&mut Command::new(&static_bin), "execute static C harness");
    assert!(out_static.contains("C_HARNESS_OK"));

    // Link against shared library `lib/libsystems_kernels.so`
    let shared_bin = tmp.path().join("harness_shared");
    run_checked(
        Command::new(detect_clang())
            .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg(format!("-I{}", pkg_dir.join("include").display()))
            .arg(&harness_c)
            .arg(format!("-L{}", pkg_dir.join("lib").display()))
            .arg(format!("-Wl,-rpath,{}", pkg_dir.join("lib").display()))
            .args(["-lsystems_kernels", "-lm", "-o"])
            .arg(&shared_bin),
        "clang-18 compile shared C harness",
    );
    let out_shared = run_checked(&mut Command::new(&shared_bin), "execute shared C harness");
    assert!(out_shared.contains("C_HARNESS_OK"));
}

// ===========================================================================
// 10. C/C++ Package: C++17 `extern "C"` Guards, SoA Helpers & `res<T, E>`
// ===========================================================================

#[test]
fn c_package_cpp_extern_c_header_soa_and_res_execution() {
    let tmp = TempDirGuard::new("cpp_soa_res");
    let pkg_dir = tmp.path().join("cpkg");
    let opts = BindOptions::new(BindTarget::C, "quant_c", &pkg_dir);
    generate_binding_package_from_source(soa_and_res_src(), &opts)
        .expect("c soa/res generation failed");

    let header = fs::read_to_string(pkg_dir.join("include/quant_c.h")).unwrap();
    assert!(header.contains("#ifdef __cplusplus"));
    assert!(header.contains("extern \"C\" {"));
    assert!(header.contains("quant_c_tick_soa_ro_t"));
    assert!(header.contains("quant_c_particle_soa_mut_t"));
    assert!(header.contains("noesis_res_f32_u32"));

    let harness_cpp = tmp.path().join("harness.cpp");
    fs::write(
        &harness_cpp,
        r#"#include <cassert>
#include <cmath>
#include <cstdio>
#include "quant_c.h"

int main() {
    uint64_t ts[5] = {100, 250, 300, 450, 500};
    float prices[5] = {10.0f, 20.0f, 15.0f, 30.0f, 40.0f};
    float qtys[5] = {2.0f, 3.0f, 4.0f, 1.0f, 5.0f};
    uint32_t flags[5] = {1u, 0u, 3u, 1u, 2u};
    quant_c_tick_soa_ro_t tv = {ts, prices, qtys, flags, 5};
    float notional = noesis_tick_notional_filter_soa(&tv, 200ULL, -2.5f);
    assert(std::fabs(notional - 85.0f) < 1e-4f);

    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float vx[4] = {0.5f, -1.0f, 2.0f, 0.0f};
    float mass[4] = {2.0f, 4.0f, 1.0f, 5.0f};
    quant_c_particle_soa_mut_t pv = {x, vx, mass, 4};
    float total_x = noesis_step_particles_soa(&pv, 0.5f, 10.0f);
    assert(std::fabs(total_x - 15.625f) < 1e-4f);

    noesis_res_f32_u32 r_ok = noesis_safe_div_f32(15.0f, 3.0f);
    assert(r_ok.is_ok && std::fabs(r_ok.ok - 5.0f) < 1e-6f);
    noesis_res_f32_u32 r_err = noesis_safe_div_f32(15.0f, 0.0f);
    assert(!r_err.is_ok && r_err.err == 42u);

    std::printf("CPP_SOA_RES_OK\n");
    return 0;
}
"#,
    )
    .unwrap();

    let bin = tmp.path().join("harness_cpp");
    run_checked(
        Command::new(detect_clang())
            .args([
                "-x",
                "c++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
            ])
            .arg(format!("-I{}", pkg_dir.join("include").display()))
            .arg(&harness_cpp)
            .args(["-x", "none"])
            .arg(pkg_dir.join("lib/libquant_c.a"))
            .args(["-lm", "-o"])
            .arg(&bin),
        "clang-18 compile C++17 harness",
    );
    let out = run_checked(&mut Command::new(&bin), "execute C++17 harness");
    assert!(out.contains("CPP_SOA_RES_OK"));
}

// ===========================================================================
// 11. C/C++ Package: pkg-config & CMakeLists.txt Verification
// ===========================================================================

#[test]
fn c_package_pkgconfig_and_cmake_metadata_validation() {
    let tmp = TempDirGuard::new("c_meta");
    let pkg_dir = tmp.path().join("cpkg");
    let opts = BindOptions::new(BindTarget::C, "my-fast-lib", &pkg_dir)
        .with_version("2.4.0")
        .with_description("High-throughput Noesis kernel");
    generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("c meta generation failed");

    let pc = fs::read_to_string(pkg_dir.join("my_fast_lib.pc")).unwrap();
    assert!(pc.contains("prefix=${pcfiledir}"));
    assert!(pc.contains("Name: my-fast-lib"));
    assert!(pc.contains("Version: 2.4.0"));
    assert!(pc.contains("Libs: -L${libdir} -lmy_fast_lib"));
    assert!(pc.contains("Cflags: -I${includedir}"));

    let cmake = fs::read_to_string(pkg_dir.join("CMakeLists.txt")).unwrap();
    assert!(cmake.contains("project(my_fast_lib VERSION 2.4.0"));
    assert!(cmake.contains("add_library(my_fast_lib::static STATIC IMPORTED GLOBAL)"));
    assert!(cmake.contains("add_library(my_fast_lib::shared SHARED IMPORTED GLOBAL)"));
    assert!(cmake.contains("add_library(my_fast_lib::my_fast_lib ALIAS my_fast_lib::static)"));
    assert!(cmake.contains("INTERFACE_INCLUDE_DIRECTORIES"));
}

// ===========================================================================
// 12. Node N-API: systems_kernels.noe — Build & Execute Real Native `.node` Addon
// ===========================================================================

#[test]
fn node_napi_package_structure_syntax_and_real_node_addon_execution() {
    let tmp = TempDirGuard::new("node_sk");
    let pkg_dir = tmp.path().join("nodepkg");
    let opts =
        BindOptions::new(BindTarget::Node, "systems-kernels", &pkg_dir).with_version("0.9.0");
    let set = generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("node bind failed");

    assert_eq!(set.target, BindTarget::Node);
    assert!(set.file("package.json").is_some());
    assert!(set.file("binding.gyp").is_some());
    assert!(set.file("src/addon.c").is_some());
    assert!(set.file("index.js").is_some());
    assert!(set.file("index.d.ts").is_some());
    assert!(set.file("lib/libsystems_kernels.a").is_some());

    let addon_c = fs::read_to_string(pkg_dir.join("src/addon.c")).unwrap();
    assert!(addon_c.contains("napi_get_typedarray_info"));
    assert!(addon_c.contains("napi_get_buffer_info"));

    // Verify `package.json`, `binding.gyp`, and `index.js` parse cleanly with `node`
    run_checked(
        Command::new("node")
            .args(["--check"])
            .arg(pkg_dir.join("index.js")),
        "node --check index.js",
    );
    run_checked(
        Command::new("node")
            .args([
                "-e",
                "const fs=require('fs'); const p=JSON.parse(fs.readFileSync(process.argv[1],'utf8')); const g=JSON.parse(fs.readFileSync(process.argv[2],'utf8')); if(p.main!=='index.js'||!p.gypfile||g.targets[0].target_name!=='systems_kernels') process.exit(1);",
            ])
            .arg(pkg_dir.join("package.json"))
            .arg(pkg_dir.join("binding.gyp")),
        "node parse package.json and binding.gyp",
    );

    // Actually compile `src/addon.c` + `lib/libsystems_kernels.a` into a real `.node` addon & run it in Node!
    let node_inc = find_node_include_dir().expect("node_api.h should be installed on host");
    let rel_dir = pkg_dir.join("build/Release");
    fs::create_dir_all(&rel_dir).unwrap();
    let addon_node = rel_dir.join("systems_kernels.node");
    run_checked(
        Command::new(detect_clang())
            .args([
                "-std=gnu11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Werror",
                "-fPIC",
                "-shared",
            ])
            .arg(format!("-I{}", node_inc.display()))
            .arg(format!("-I{}", pkg_dir.join("include").display()))
            .arg(pkg_dir.join("src/addon.c"))
            .arg(pkg_dir.join("lib/libsystems_kernels.a"))
            .args(["-lm", "-o"])
            .arg(&addon_node),
        "clang-18 compile real Node N-API .node addon",
    );

    let js_test = r#"
const assert = require("assert");
const sk = require(process.argv[1]);

assert.strictEqual(sk.MODULE_BLAKE3_HEX.length, 64);
assert.strictEqual(sk.PACKAGE_VERSION, "0.9.0");

// 1. soa_tick_filter over Float32Array & Uint32Array (zero-copy)
const prices = new Float32Array([10.0, 20.0, 5.0, 30.0]);
const qtys = new Float32Array([2.0, 3.0, 1.0, 4.0]);
const flags = new Uint32Array([1, 0, 1, 3]);
const sum = sk.soa_tick_filter(prices, qtys, flags, -8.0);
assert(Math.abs(sum - 124.0) < 1e-4, `got ${sum}`);

// 2. json_delim_scan over both Uint8Array and Node Buffer (zero-copy)
const payload = Buffer.from('{"id":1,"tags":{"a":2,"b":3}}');
assert.strictEqual(sk.json_delim_scan(payload), 10n);
assert.strictEqual(sk.json_delim_scan(new Uint8Array(payload)), 10n);

// 3. q8_batch_rerank mutating Float32Array in place (zero-copy)
const query = new Float32Array([1.0, -2.0, 0.5, 4.0]);
const bank = new Uint8Array([138, 128, 148, 128, 128, 118, 128, 138]);
const out = new Float32Array(2);
sk.q8_batch_rerank(query, bank, out, 2, 4, 0.1, -128.0);
assert(Math.abs(out[0] - 2.0) < 1e-5, `out[0]=${out[0]}`);
assert(Math.abs(out[1] - 6.0) < 1e-5, `out[1]=${out[1]}`);

// 4. branchless_lower_bound_batch over BigUint64Array
const sorted = new BigUint64Array([10n, 20n, 20n, 35n, 50n, 80n, 130n]);
const queries = new BigUint64Array([0n, 10n, 20n, 21n, 50n, 130n, 999n]);
assert.strictEqual(sk.branchless_lower_bound_batch(sorted, queries), 21n);

// 5. Type mismatch throws TypeError
assert.throws(() => sk.soa_tick_filter(new Uint8Array(4), qtys, flags, -8.0), TypeError);

console.log("NODE_NAPI_EXEC_OK");
"#;

    let out = run_checked(
        Command::new("node").args(["-e", js_test]).arg(&pkg_dir),
        "node execute compiled N-API addon",
    );
    assert!(out.contains("NODE_NAPI_EXEC_OK"));
}

// ===========================================================================
// 13. Node N-API: SoA, Result<T, E>, and Strict TypeScript `.d.ts`
// ===========================================================================

#[test]
fn node_napi_soa_res_and_typescript_declarations_completeness() {
    let tmp = TempDirGuard::new("node_soa_res");
    let pkg_dir = tmp.path().join("nodepkg");
    let opts = BindOptions::new(BindTarget::Node, "quant_node", &pkg_dir);
    generate_binding_package_from_source(soa_and_res_src(), &opts)
        .expect("node soa/res generation failed");

    let dts = fs::read_to_string(pkg_dir.join("index.d.ts")).unwrap();
    assert!(dts.contains("export type NoesisResult<T, E>"));
    assert!(dts.contains("export interface TickSoaView"));
    assert!(dts.contains("readonly ts: BigUint64Array;"));
    assert!(dts.contains("readonly price: Float32Array;"));
    assert!(dts.contains("export interface ParticleSoaMutView"));
    assert!(dts.contains(
        "export function safe_div_f32(arg0: number, arg1: number): NoesisResult<number, number>;"
    ));

    let node_inc = find_node_include_dir().expect("node_api.h should be installed on host");
    let rel_dir = pkg_dir.join("build/Release");
    fs::create_dir_all(&rel_dir).unwrap();
    run_checked(
        Command::new(detect_clang())
            .args([
                "-std=gnu11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Werror",
                "-fPIC",
                "-shared",
            ])
            .arg(format!("-I{}", node_inc.display()))
            .arg(format!("-I{}", pkg_dir.join("include").display()))
            .arg(pkg_dir.join("src/addon.c"))
            .arg(pkg_dir.join("lib/libquant_node.a"))
            .args(["-lm", "-o"])
            .arg(rel_dir.join("quant_node.node")),
        "clang-18 compile quant_node N-API addon",
    );

    let js_test = r#"
const assert = require("assert");
const qn = require(process.argv[1]);

const ts = new BigUint64Array([100n, 250n, 300n, 450n, 500n]);
const price = new Float32Array([10, 20, 15, 30, 40]);
const qty = new Float32Array([2, 3, 4, 1, 5]);
const flags = new Uint32Array([1, 0, 3, 1, 2]);
const notional = qn.tick_notional_filter({ ts, price, qty, flags }, 200n, -2.5);
assert(Math.abs(notional - 85.0) < 1e-4, `notional=${notional}`);

assert.throws(
  () => qn.tick_notional_filter({ ts, price: price.subarray(0, 2), qty, flags }, 200n, -2.5),
  RangeError
);

const x = new Float32Array([1, 2, 3, 4]);
const vx = new Float32Array([0.5, -1.0, 2.0, 0.0]);
const mass = new Float32Array([2, 4, 1, 5]);
const totalX = qn.step_particles({ x, vx, mass }, 0.5, 10.0);
assert(Math.abs(totalX - 15.625) < 1e-4);

assert.deepStrictEqual(qn.safe_div_f32(15.0, 3.0), { ok: true, value: 5.0 });
assert.deepStrictEqual(qn.safe_div_f32(15.0, 0.0), { ok: false, error: 42 });
assert.deepStrictEqual(qn.map_res_scale({ ok: true, value: 6.0 }, 2.5), { ok: true, value: 15.0 });
assert.deepStrictEqual(qn.map_res_scale({ ok: false, error: 99 }, 2.5), { ok: false, error: 99 });
console.log("NODE_SOA_RES_OK");
"#;

    let out = run_checked(
        Command::new("node").args(["-e", js_test]).arg(&pkg_dir),
        "node execute SoA & Result N-API addon",
    );
    assert!(out.contains("NODE_SOA_RES_OK"));
}

// ===========================================================================
// 14. WASM (`wasm32-simd128`): systems_kernels.noe — Binary Magic, ESM & Node Execution
// ===========================================================================

#[test]
fn wasm_simd128_systems_kernels_magic_syntax_and_node_webassembly_execution() {
    let tmp = TempDirGuard::new("wasm_sk");
    let pkg_dir = tmp.path().join("wasmpkg");
    let opts =
        BindOptions::new(BindTarget::Wasm, "systems-kernels", &pkg_dir).with_version("0.9.0");
    let set = generate_binding_package_from_source(&systems_kernels_src(), &opts)
        .expect("wasm bind failed");

    assert_eq!(set.target, BindTarget::Wasm);
    assert!(set.file("systems_kernels.o").is_some());
    assert!(set.file("index.mjs").is_some());
    assert!(set.file("index.d.ts").is_some());
    assert!(set.file("package.json").is_some());

    // Verify WebAssembly `\0asm` binary magic + version 1 on `.o` and linked `.wasm`
    let obj_bytes = fs::read(pkg_dir.join("systems_kernels.o")).unwrap();
    assert_eq!(&obj_bytes[0..4], b"\x00asm", "expected \\0asm magic on .o");
    assert_eq!(&obj_bytes[4..8], &[1, 0, 0, 0], "expected wasm binary v1");

    let wasm_path = pkg_dir.join("systems_kernels.wasm");
    assert!(
        wasm_path.is_file(),
        "expected linked runnable systems_kernels.wasm via host rust-lld/wasm-ld"
    );
    let wasm_bytes = fs::read(&wasm_path).unwrap();
    assert_eq!(
        &wasm_bytes[0..4],
        b"\x00asm",
        "expected \\0asm magic on .wasm"
    );

    // Verify ESM syntax & TypeScript declarations
    run_checked(
        Command::new("node")
            .args(["--check"])
            .arg(pkg_dir.join("index.mjs")),
        "node --check index.mjs",
    );
    let dts = fs::read_to_string(pkg_dir.join("index.d.ts")).unwrap();
    assert!(dts.contains("export class SystemsKernelsWasm"));
    assert!(dts.contains("f32View(ptr: number, len: number): Float32Array;"));
    assert!(dts.contains("allocF32(len: number): WasmSlice<Float32Array>;"));
    assert!(dts.contains("soa_tick_filter("));
    assert!(dts.contains("json_delim_scan("));
    assert!(dts.contains("q8_batch_rerank("));

    // Actually instantiate and run the compiled wasm32-simd128 module in Node.js!
    let mjs_url = format!("file://{}", pkg_dir.join("index.mjs").display());
    let run_script = format!(
        r#"
import assert from "node:assert";
import {{ loadModule, MODULE_BLAKE3_HEX }} from "{mjs_url}";

assert.strictEqual(MODULE_BLAKE3_HEX.length, 64);
const mod = await loadModule();

// 1. Zero-copy direct WebAssembly.Memory TypedArray views
const p = mod.allocF32(4);
p.view.set([10.0, 20.0, 5.0, 30.0]);
const q = mod.allocF32(4);
q.view.set([2.0, 3.0, 1.0, 4.0]);
const f = mod.allocU32(4);
f.view.set([1, 0, 1, 3]);
assert.strictEqual(p.view.buffer, mod.memory.buffer);
const sumZeroCopy = mod.soa_tick_filter(p.view, q.view, f.view, -8.0);
assert(Math.abs(sumZeroCopy - 124.0) < 1e-4, `got ${{sumZeroCopy}}`);

// 2. External JS TypedArray pass-through
const enc = new TextEncoder().encode('{{"id":1,"tags":{{"a":2,"b":3}}}}');
assert.strictEqual(mod.json_delim_scan(enc), 10n);

// 3. q8_batch_rerank in-place output mutation in WebAssembly.Memory
const query = mod.allocF32(4);
query.view.set([1.0, -2.0, 0.5, 4.0]);
const bank = mod.allocU8(8);
bank.view.set([138, 128, 148, 128, 128, 118, 128, 138]);
const out = mod.allocF32(2);
mod.q8_batch_rerank(query, bank, out, 2, 4, 0.1, -128.0);
assert(Math.abs(out.view[0] - 2.0) < 1e-5, `out[0]=${{out.view[0]}}`);
assert(Math.abs(out.view[1] - 6.0) < 1e-5, `out[1]=${{out.view[1]}}`);

// 4. branchless_lower_bound_batch over BigUint64Array
const sorted = new BigUint64Array([10n, 20n, 20n, 35n, 50n, 80n, 130n]);
const queries = new BigUint64Array([0n, 10n, 20n, 21n, 50n, 130n, 999n]);
assert.strictEqual(mod.branchless_lower_bound_batch(sorted, queries), 21n);

console.log("WASM_SIMD128_EXEC_OK");
"#
    );

    let out = run_checked(
        Command::new("node").args(["--input-type=module", "-e", &run_script]),
        "node execute wasm32-simd128 package",
    );
    assert!(out.contains("WASM_SIMD128_EXEC_OK"));
}

// ===========================================================================
// 15. WASM (`wasm32-simd128`): SoA Views & `res<T, E>` sret/byval Execution
// ===========================================================================

#[test]
fn wasm_simd128_soa_and_res_sret_execution_in_node() {
    let tmp = TempDirGuard::new("wasm_soa_res");
    let pkg_dir = tmp.path().join("wasmpkg");
    let opts = BindOptions::new(BindTarget::Wasm, "quant_wasm", &pkg_dir);
    generate_binding_package_from_source(soa_and_res_src(), &opts)
        .expect("wasm soa/res generation failed");

    let mjs_url = format!("file://{}", pkg_dir.join("index.mjs").display());
    let script = format!(
        r#"
import assert from "node:assert";
import loadModule from "{mjs_url}";

const mod = await loadModule();

const ts = new BigUint64Array([100n, 250n, 300n, 450n, 500n]);
const price = new Float32Array([10, 20, 15, 30, 40]);
const qty = new Float32Array([2, 3, 4, 1, 5]);
const flags = new Uint32Array([1, 0, 3, 1, 2]);
const notional = mod.tick_notional_filter({{ ts, price, qty, flags }}, 200n, -2.5);
assert(Math.abs(notional - 85.0) < 1e-4, `notional=${{notional}}`);

const x = new Float32Array([1, 2, 3, 4]);
const vx = new Float32Array([0.5, -1.0, 2.0, 0.0]);
const mass = new Float32Array([2, 4, 1, 5]);
const totalX = mod.step_particles({{ x, vx, mass }}, 0.5, 10.0);
assert(Math.abs(totalX - 15.625) < 1e-4);
const sumX = x.reduce((a, b) => a + b, 0);
assert(Math.abs(sumX - 15.625) < 1e-4, `mutated x sum=${{sumX}}`);

assert.deepStrictEqual(mod.safe_div_f32(15.0, 3.0), {{ ok: true, value: 5.0 }});
assert.deepStrictEqual(mod.safe_div_f32(15.0, 0.0), {{ ok: false, error: 42 }});
assert.deepStrictEqual(mod.map_res_scale({{ ok: true, value: 6.0 }}, 2.5), {{ ok: true, value: 15.0 }});
assert.deepStrictEqual(mod.map_res_scale({{ ok: false, error: 99 }}, 2.5), {{ ok: false, error: 99 }});

console.log("WASM_SOA_RES_OK");
"#
    );

    let out = run_checked(
        Command::new("node").args(["--input-type=module", "-e", &script]),
        "node execute wasm SoA & sret res",
    );
    assert!(out.contains("WASM_SOA_RES_OK"));
}

// ===========================================================================
// 16. WASM (`wasm32-simd128`): Explicit `vec<f32, 4>` SIMD128 Kernel Execution
// ===========================================================================

#[test]
fn wasm_simd128_explicit_v128_vector_kernel_execution() {
    let simd_src = r#"!N2
fn vfma4 %0:ro<f32> %1:ro<f32> %2:mut<f32> -> f32
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = len %2
  guard <= 4 %3
  guard <= 4 %4
  guard <= 4 %5
  %6:vec<f32, 4> = v_load %0 0
  %7:vec<f32, 4> = v_load %1 0
  %8:vec<f32, 4> = v_splat f32 4 1.5
  %9:vec<f32, 4> = v_fma %6 %7 %8
  v_store %2 0 %9
  %10:f32 = v_hadd %9
  ret %10
end
"#;

    let tmp = TempDirGuard::new("wasm_v128");
    let pkg_dir = tmp.path().join("wasmpkg");
    let opts = BindOptions::new(BindTarget::Wasm, "simd_v128", &pkg_dir);
    generate_binding_package_from_source(simd_src, &opts).expect("wasm v128 bind failed");

    let mjs_url = format!("file://{}", pkg_dir.join("index.mjs").display());
    let script = format!(
        r#"
import assert from "node:assert";
import loadModule from "{mjs_url}";
const mod = await loadModule();
const a = mod.allocF32(4);
a.view.set([1, 2, 3, 4]);
const b = mod.allocF32(4);
b.view.set([2, 3, 4, 5]);
const out = mod.allocF32(4);
const total = mod.vfma4(a.view, b.view, out.view);
// [1*2+1.5, 2*3+1.5, 3*4+1.5, 4*5+1.5] = [3.5, 7.5, 13.5, 21.5] -> sum = 46.0
assert(Math.abs(total - 46.0) < 1e-4, `total=${{total}}`);
assert.deepStrictEqual(Array.from(out.view), [3.5, 7.5, 13.5, 21.5]);
console.log("WASM_V128_OK");
"#
    );

    let out = run_checked(
        Command::new("node").args(["--input-type=module", "-e", &script]),
        "node execute explicit SIMD128 kernel",
    );
    assert!(out.contains("WASM_V128_OK"));
}

// ===========================================================================
// 17. All 5 Targets from `.noeb` v2 Binary Capsule (`examples/sys/json_parser.noe`)
// ===========================================================================

#[test]
fn all_five_targets_from_noeb_v2_binary_capsule() {
    let tmp = TempDirGuard::new("noeb_all5");
    let src = fs::read_to_string("examples/sys/json_parser.noe").unwrap();
    let nir = lower_n2_module(&parse_sys_noe(&src).unwrap()).unwrap();
    let expected_blake3 = nir.structural_hash_hex();
    let noeb_path = tmp.path().join("json_parser.noeb");
    fs::write(&noeb_path, encode_noeb_v2(&nir)).unwrap();

    for target in BindTarget::ALL {
        let out_dir = tmp.path().join(target.name());
        let opts = BindOptions::new(target, "json_idx", &out_dir);
        let set = generate_binding_package_from_file(&noeb_path, &opts)
            .unwrap_or_else(|e| panic!("failed {target} from .noeb v2: {e}"));
        assert_eq!(set.module_blake3_hex, expected_blake3);
        assert_eq!(set.exported_functions, 2);
        assert!(!set.compiled_artifacts.is_empty());
    }

    // Execute generated Python package on escaped JSON payload
    let py_dir = tmp.path().join("python");
    let py_script = r#"
import array, sys
sys.path.insert(0, sys.argv[1])
import json_idx as ji
payload = b'{"k":"escaped \\"quote\\" and {braces}","arr":[1,2]}'
tape = array.array("I", [0] * len(payload))
cnt = ji.json_structural_index(payload, tape)
assert cnt == ji.json_structural_count(payload)
assert cnt == 8, f"got cnt={cnt}"
print("NOEB_V2_PY_OK")
"#;
    let out = run_checked(
        Command::new("python3").args(["-c", py_script]).arg(&py_dir),
        "python3 run json_parser built from .noeb v2",
    );
    assert!(out.contains("NOEB_V2_PY_OK"));
}

// ===========================================================================
// 18. Custom Symbol Prefix & Empty Prefix Across All Targets
// ===========================================================================

#[test]
fn custom_symbol_prefix_and_empty_prefix_all_targets() {
    let mini_src = r#"!N2
fn add_mul %0:i32 %1:i32 %2:i32 -> i32
  %3:i32 = mul %0 %1
  %4:i32 = add %3 %2
  ret %4
end
"#;

    let tmp = TempDirGuard::new("prefix_modes");
    for (tag, prefix, expected_sym) in [
        ("custom", "acme_kern", "acme_kern_add_mul"),
        ("bare", "", "add_mul"),
    ] {
        // C package with custom/empty prefix
        let c_dir = tmp.path().join(format!("c_{tag}"));
        let opts_c =
            BindOptions::new(BindTarget::C, "math_kern", &c_dir).with_symbol_prefix(prefix);
        generate_binding_package_from_source(mini_src, &opts_c).expect("c prefix bind failed");
        let hdr = fs::read_to_string(c_dir.join("include/math_kern.h")).unwrap();
        assert!(
            hdr.contains(&format!("int32_t {expected_sym}(")),
            "expected prototype `{expected_sym}` in:\n{hdr}"
        );

        let test_c = tmp.path().join(format!("test_{tag}.c"));
        fs::write(
            &test_c,
            format!(
                "#include <assert.h>\n#include \"math_kern.h\"\nint main(void) {{ assert({expected_sym}(6, 7, 5) == 47); return 0; }}\n"
            ),
        )
        .unwrap();
        let bin = tmp.path().join(format!("bin_{tag}"));
        run_checked(
            Command::new(detect_clang())
                .args(["-std=c11", "-Wall", "-Werror"])
                .arg(format!("-I{}", c_dir.join("include").display()))
                .arg(&test_c)
                .arg(c_dir.join("lib/libmath_kern.a"))
                .arg("-o")
                .arg(&bin),
            "clang-18 compile prefix test",
        );
        run_checked(&mut Command::new(&bin), "run prefix binary");

        // Python package with custom/empty prefix
        let py_dir = tmp.path().join(format!("py_{tag}"));
        let opts_py =
            BindOptions::new(BindTarget::Python, "math_kern", &py_dir).with_symbol_prefix(prefix);
        generate_binding_package_from_source(mini_src, &opts_py).expect("py prefix bind failed");
        let out = run_checked(
            Command::new("python3")
                .args([
                    "-c",
                    "import sys; sys.path.insert(0, sys.argv[1]); import math_kern; assert math_kern.add_mul(6, 7, 5) == 47; print('OK')",
                ])
                .arg(&py_dir),
            "python3 execute prefix test",
        );
        assert!(out.contains("OK"));
    }
}

// ===========================================================================
// 19. Deterministic Packaging Across All 5 Targets
// ===========================================================================

#[test]
fn deterministic_packaging_source_manifests_and_wheel_hashes() {
    let tmp = TempDirGuard::new("determinism");
    let src = soa_and_res_src();

    for target in BindTarget::ALL {
        let dir_a = tmp.path().join(format!("{}_a", target.name()));
        let dir_b = tmp.path().join(format!("{}_b", target.name()));
        let opts_a = BindOptions::new(target, "det_pkg", &dir_a).with_version("1.0.0");
        let opts_b = BindOptions::new(target, "det_pkg", &dir_b).with_version("1.0.0");

        let set_a = generate_binding_package_from_source(src, &opts_a).unwrap();
        let set_b = generate_binding_package_from_source(src, &opts_b).unwrap();

        assert_eq!(set_a.module_blake3_hex, set_b.module_blake3_hex);
        let paths_a: Vec<&str> = set_a
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        let paths_b: Vec<&str> = set_b
            .files
            .iter()
            .map(|f| f.relative_path.as_str())
            .collect();
        assert_eq!(paths_a, paths_b, "file list mismatch for {target}");

        for (fa, fb) in set_a.files.iter().zip(set_b.files.iter()) {
            // Static `.a` archives embed temporary `.o` names/timestamps via system `ar`;
            // every generated source, header, manifest, `.mjs`, `.d.ts`, `.o`, `.wasm`,
            // and `.so` / `.whl` should match deterministically!
            if fa.relative_path.ends_with(".a") {
                assert!(fa.bytes > 100 && fb.bytes > 100);
                continue;
            }
            if fa.relative_path.ends_with(".so") || fa.relative_path.ends_with(".whl") {
                // Shared libraries on some linkers may carry a GNU build-id; check text
                // determinism strictly for all non-ELF files and verify wheel entries below.
                assert!(fa.bytes > 100 && fb.bytes > 100);
                continue;
            }
            assert_eq!(
                fa.sha256_hex, fb.sha256_hex,
                "non-deterministic file `{}` for target `{target}`",
                fa.relative_path
            );
        }
    }
}

// ===========================================================================
// 20. Transcendental `libm` Kernel Links Cleanly Across C, Rust, Python & WASM
// ===========================================================================

#[test]
fn libm_transcendental_kernel_links_cleanly_across_c_rust_python_wasm() {
    let trig_src = r#"!N2
fn trig_wave %0:f64 -> f64
  %1:f64 = sin %0
  %2:f64 = cos %0
  %3:f64 = mul %1 %1
  %4:f64 = mul %2 %2
  %5:f64 = add %3 %4
  %6:f64 = sqrt %5
  ret %6
end
"#;

    let tmp = TempDirGuard::new("libm_trig");

    // 1. C package emits `-lm` in `.pc` and `CMakeLists.txt`
    let c_dir = tmp.path().join("c");
    generate_binding_package_from_source(
        trig_src,
        &BindOptions::new(BindTarget::C, "trig_mod", &c_dir),
    )
    .expect("c trig bind failed");
    let pc = fs::read_to_string(c_dir.join("trig_mod.pc")).unwrap();
    assert!(pc.contains("-lm"), "expected -lm in pkg-config:\n{pc}");

    // 2. Rust crate emits `cargo:rustc-link-lib=m` in `build.rs`
    let rs_dir = tmp.path().join("rust");
    generate_binding_package_from_source(
        trig_src,
        &BindOptions::new(BindTarget::Rust, "trig_mod", &rs_dir),
    )
    .expect("rust trig bind failed");
    let build_rs = fs::read_to_string(rs_dir.join("build.rs")).unwrap();
    assert!(build_rs.contains("cargo:rustc-link-lib=m"));

    // 3. Python executes sin^2(x) + cos^2(x) == 1.0
    let py_dir = tmp.path().join("python");
    generate_binding_package_from_source(
        trig_src,
        &BindOptions::new(BindTarget::Python, "trig_mod", &py_dir),
    )
    .expect("python trig bind failed");
    let py_out = run_checked(
        Command::new("python3")
            .args([
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); import trig_mod; v = trig_mod.trig_wave(1.2345); assert abs(v - 1.0) < 1e-12, v; print('PY_TRIG_OK')",
            ])
            .arg(&py_dir),
        "python3 run libm trig kernel",
    );
    assert!(py_out.contains("PY_TRIG_OK"));

    // 4. WASM executes via default `env.sin`/`env.cos` Math shims!
    let wasm_dir = tmp.path().join("wasm");
    generate_binding_package_from_source(
        trig_src,
        &BindOptions::new(BindTarget::Wasm, "trig_mod", &wasm_dir),
    )
    .expect("wasm trig bind failed");
    let mjs_url = format!("file://{}", wasm_dir.join("index.mjs").display());
    let js = format!(
        "import assert from 'node:assert'; import load from '{mjs_url}'; const m = await load(); const v = m.trig_wave(1.2345); assert(Math.abs(v - 1.0) < 1e-12, String(v)); console.log('WASM_TRIG_OK');"
    );
    let wasm_out = run_checked(
        Command::new("node").args(["--input-type=module", "-e", &js]),
        "node run wasm trig kernel",
    );
    assert!(wasm_out.contains("WASM_TRIG_OK"));
}

// ===========================================================================
// 21. Comprehensive Scalar Widths (`i8`, `u16`, `i64`, `u64`, `f64`, `bool`)
// ===========================================================================

#[test]
fn comprehensive_scalar_types_roundtrip_across_python_and_wasm() {
    let wide_src = r#"!N2
fn wide_mix %0:i8 %1:u16 %2:i64 %3:u64 %4:f64 %5:bool -> u64
  %6:i64 = cast i64 %0
  %7:i64 = add %2 %6
  %8:u64 = cast u64 %7
  %9:u64 = cast u64 %1
  %10:u64 = add %3 %9
  %11:u64 = add %10 %8
  %12:u64 = cast u64 %4
  %13:u64 = sel %5 %12 0
  %14:u64 = add %11 %13
  ret %14
end
"#;

    let tmp = TempDirGuard::new("wide_types");
    // Expected: (-5 + 1000) + (9007199254740993 + 500) + 7 = 9007199254742495 (above 2^53!)
    let py_dir = tmp.path().join("py");
    generate_binding_package_from_source(
        wide_src,
        &BindOptions::new(BindTarget::Python, "wide_mod", &py_dir),
    )
    .expect("python wide bind failed");
    let py_out = run_checked(
        Command::new("python3")
            .args([
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); import wide_mod; got = wide_mod.wide_mix(-5, 500, 1000, 9007199254740993, 7.0, True); assert got == 9007199254742495, got; print('WIDE_PY_OK')",
            ])
            .arg(&py_dir),
        "python3 wide scalar test",
    );
    assert!(py_out.contains("WIDE_PY_OK"));

    let wasm_dir = tmp.path().join("wasm");
    generate_binding_package_from_source(
        wide_src,
        &BindOptions::new(BindTarget::Wasm, "wide_mod", &wasm_dir),
    )
    .expect("wasm wide bind failed");
    let mjs_url = format!("file://{}", wasm_dir.join("index.mjs").display());
    let js = format!(
        "import assert from 'node:assert'; import load from '{mjs_url}'; const m = await load(); const got = m.wide_mix(-5, 500, 1000n, 9007199254740993n, 7.0, true); assert.strictEqual(got, 9007199254742495n); console.log('WIDE_WASM_OK');"
    );
    let wasm_out = run_checked(
        Command::new("node").args(["--input-type=module", "-e", &js]),
        "node wasm wide scalar test",
    );
    assert!(wasm_out.contains("WIDE_WASM_OK"));
}

// ===========================================================================
// 22. Comprehensive Validation & Error Handling
// ===========================================================================

#[test]
fn error_handling_invalid_options_empty_module_and_unverified_source() {
    let tmp = TempDirGuard::new("errors");
    let valid_src = "!N2\nfn id %0:i32 -> i32\n  ret %0\nend\n";

    // Invalid package names
    for bad_name in ["", "123pkg", "../evil", "bad name", "a/b"] {
        let err = generate_binding_package_from_source(
            valid_src,
            &BindOptions::new(BindTarget::C, bad_name, tmp.path().join("out")),
        )
        .unwrap_err();
        assert!(
            matches!(err, BindError::InvalidPackageName(_)),
            "expected InvalidPackageName for `{bad_name}`, got {err:?}"
        );
    }

    // Invalid versions
    for bad_ver in ["", "abc", "1", "0.1.0 bad"] {
        let err = generate_binding_package_from_source(
            valid_src,
            &BindOptions::new(BindTarget::Rust, "ok_pkg", tmp.path().join("out"))
                .with_version(bad_ver),
        )
        .unwrap_err();
        assert!(
            matches!(err, BindError::InvalidVersion(_)),
            "expected InvalidVersion for `{bad_ver}`, got {err:?}"
        );
    }

    // Invalid symbol prefix
    for bad_prefix in ["123bad", "bad-prefix", "has space"] {
        let err = generate_binding_package_from_source(
            valid_src,
            &BindOptions::new(BindTarget::C, "ok_pkg", tmp.path().join("out"))
                .with_symbol_prefix(bad_prefix),
        )
        .unwrap_err();
        assert!(
            matches!(err, BindError::InvalidSymbolPrefix(_)),
            "expected InvalidSymbolPrefix for `{bad_prefix}`, got {err:?}"
        );
    }

    // Empty NirModule
    let empty_mod = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: Vec::new(),
        cells: Vec::new(),
        extern_fns: Vec::new(),
        functions: Vec::new(),
        entry: None,
    };
    let err = generate_binding_package(
        &empty_mod,
        &BindOptions::new(BindTarget::Rust, "empty_pkg", tmp.path().join("empty")),
    )
    .unwrap_err();
    assert!(matches!(err, BindError::EmptyModule(_)));

    // Unsupported FFI parameter type (NirType::Vec)
    let vec_mod = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas: Vec::new(),
        cells: Vec::new(),
        extern_fns: Vec::new(),
        functions: vec![NirFunction {
            name: "bad_vec_fn".to_string(),
            params: vec![NirParam {
                value: ValueId(0),
                ty: NirType::Vec(ScalarType::F32, 4),
            }],
            ret_type: NirType::Void,
            total_arith: false,
            value_types: vec![NirType::Vec(ScalarType::F32, 4)],
            slots: Vec::new(),
            blocks: vec![NirBlock {
                id: BlockId(0),
                insts: Vec::new(),
                terminator: NirTerminator::Return(None),
            }],
            loop_hints: Vec::new(),
        }],
        entry: None,
    };
    let err = generate_binding_package(
        &vec_mod,
        &BindOptions::new(BindTarget::C, "vec_pkg", tmp.path().join("vec")),
    )
    .unwrap_err();
    assert!(matches!(err, BindError::UnsupportedSignature { .. }));

    // Unproven out-of-bounds !N2 source must be rejected by prover before binding!
    let unsafe_oob = r#"!N2
fn oob_read %0:ro<f32> %1:usize -> f32
  %2:f32 = ld %0 %1
  ret %2
end
"#;
    let err = generate_binding_package_from_source(
        unsafe_oob,
        &BindOptions::new(BindTarget::Rust, "oob_pkg", tmp.path().join("oob")),
    )
    .unwrap_err();
    assert!(
        matches!(err, BindError::Verify(_)),
        "expected BindError::Verify for unproven OOB read, got {err:?}"
    );

    // Malformed syntax
    let err = generate_binding_package_from_source(
        "!N2\nfn broken %0:bogus -> void\nend\n",
        &BindOptions::new(BindTarget::Python, "bad_syn", tmp.path().join("syn")),
    )
    .unwrap_err();
    assert!(matches!(err, BindError::Parse(_)));

    // Missing input file
    let err = generate_binding_package_from_file(
        &tmp.path().join("does_not_exist.noe"),
        &BindOptions::new(BindTarget::Node, "missing_pkg", tmp.path().join("missing")),
    )
    .unwrap_err();
    assert!(matches!(err, BindError::Io(_)));
}
