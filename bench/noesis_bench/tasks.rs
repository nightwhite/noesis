//! All 10 Standardized Systems Benchmark Tasks for `Noesis-Bench`.
//!
//! Each task pairs:
//! - A real, zero-`unsafe`, `verify_sys_module`-passing Noesis `!N2` kernel (reusing
//!   the repository's flagship `.noe` kernels where exact matches exist and authoring
//!   idiomatic high-speed `!N2` kernels for the remaining workloads).
//! - A clean, idiomatic Safe Rust reference implementation.
//! - A deterministic workload generator + strict numerical/structural parity checker.
//! - Real native execution via Tier-2 Direct LLVM 18 IR (`compile_nir_llvm`, `-O3 -march=native`)
//!   loaded with `dlopen`/`dlsym`, plus Tier-1 pure-Rust `JitModule` & `NirInterp` parity
//!   verification for the Unitree DEX `@Q8` reflex controller.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use noesis::jit::{JitArg, JitModule};
use noesis::nir::{
    compile_nir_llvm, lower_n1_module, lower_n2_module, CrateType, LlvmBuildOptions,
    LlvmBuildOutput, NirInterp, TargetSpec,
};
use noesis::parser::parse_noe;
use noesis::sys::{parse_sys_noe, verify_sys_module};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;
static LIB_SEQ: AtomicU64 = AtomicU64::new(0);
const FIB_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

// ============================================================================
// Task Identifiers, Metadata & Results
// ============================================================================

/// Canonical identifiers for the 10 standardized `Noesis-Bench` systems tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TaskId {
    JsonParser,
    SwissTable,
    Quicksort,
    Lz4Compress,
    HnswRerank,
    BtreeLookup,
    RingBuffer,
    RaySphere,
    CsvScanner,
    DexReflex,
}

impl TaskId {
    /// All 10 tasks in canonical benchmark order.
    pub const ALL: [TaskId; 10] = [
        Self::JsonParser,
        Self::SwissTable,
        Self::Quicksort,
        Self::Lz4Compress,
        Self::HnswRerank,
        Self::BtreeLookup,
        Self::RingBuffer,
        Self::RaySphere,
        Self::CsvScanner,
        Self::DexReflex,
    ];

    /// Stable machine-readable snake_case task slug.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::JsonParser => "json_parser",
            Self::SwissTable => "swisstable",
            Self::Quicksort => "quicksort",
            Self::Lz4Compress => "lz4_compress",
            Self::HnswRerank => "hnsw_rerank",
            Self::BtreeLookup => "btree_lookup",
            Self::RingBuffer => "ringbuffer",
            Self::RaySphere => "ray_sphere",
            Self::CsvScanner => "csv_scanner",
            Self::DexReflex => "dex_reflex",
        }
    }

    /// Parses a CLI slug into a [`TaskId`].
    pub fn from_slug(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.slug() == s.trim())
    }
}

/// Throughput reporting unit for a benchmark task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThroughputUnit {
    MBPerSec,
    MopsPerSec,
}

impl ThroughputUnit {
    pub const fn label(self) -> &'static str {
        match self {
            Self::MBPerSec => "MB/s",
            Self::MopsPerSec => "Mops/s",
        }
    }
}

/// Static specification of one benchmark task.
#[derive(Debug, Clone, Copy)]
pub struct TaskSpec {
    pub id: TaskId,
    pub title: &'static str,
    pub domain: &'static str,
    pub entry_fn: &'static str,
    pub unit: ThroughputUnit,
    pub noesis_src: &'static str,
    pub rust_src: &'static str,
    /// Concise task prompt used by the live 5-LLM zero-shot API runner.
    pub zero_shot_prompt: &'static str,
    /// Transparent methodological note (e.g. SoA vs AoS, stdlib vs from-scratch).
    pub methodology_note: &'static str,
}

/// Real measured execution & parity result for one task on the host CPU.
#[derive(Debug, Clone)]
pub struct TaskRunMetrics {
    pub task_id: TaskId,
    pub backend: &'static str,
    pub workload_desc: String,
    pub parity_ok: bool,
    pub parity_detail: String,
    pub llvm_compile_ms: f64,
    pub jit_compile_us: Option<u64>,
    pub noesis_min_us: f64,
    pub rust_min_us: f64,
    pub noesis_throughput: f64,
    pub rust_throughput: f64,
    pub unit: ThroughputUnit,
    /// `rust_min_us / noesis_min_us` (> 1.0 means Noesis is faster).
    pub speedup_vs_rust: f64,
    pub so_bytes: usize,
    pub narrow_simd_loops: usize,
}

// ============================================================================
// Loaded Direct LLVM 18 Shared Library Helper
// ============================================================================

struct LoadedLlvmLib {
    handle: *mut c_void,
    path: PathBuf,
    output: LlvmBuildOutput,
    compile_ms: f64,
}

impl LoadedLlvmLib {
    fn compile(src: &str, tag: &str) -> Result<Self, String> {
        let t0 = Instant::now();
        let sys_mod = parse_sys_noe(src).map_err(|e| format!("parse `{tag}`: {e}"))?;
        verify_sys_module(&sys_mod).map_err(|e| format!("verify `{tag}`: {e}"))?;
        let nir = lower_n2_module(&sys_mod).map_err(|e| format!("lower_n2 `{tag}`: {e}"))?;

        let seq = LIB_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "libnoesis_bench_{tag}_{}_{seq}.so",
            std::process::id()
        ));
        let opts = LlvmBuildOptions {
            target: TargetSpec::host(),
            crate_type: CrateType::Cdylib,
            symbol_prefix: "noesis".to_string(),
            ..LlvmBuildOptions::default()
        };
        let output =
            compile_nir_llvm(&nir, &opts, &path).map_err(|e| format!("llvm `{tag}`: {e}"))?;
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;

        let c_path = CString::new(path.to_str().ok_or("non-UTF-8 .so path")?)
            .map_err(|e| format!("CString path: {e}"))?;
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let _ = fs::remove_file(&path);
            return Err(format!("dlopen failed for {}", path.display()));
        }
        Ok(Self {
            handle,
            path,
            output,
            compile_ms,
        })
    }

    unsafe fn sym<T>(&self, name: &str) -> Result<T, String> {
        let c_name = CString::new(name).map_err(|e| format!("CString sym `{name}`: {e}"))?;
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(format!(
                "missing symbol `{name}` in {}",
                self.path.display()
            ));
        }
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

impl Drop for LoadedLlvmLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_file(&self.path);
    }
}

// ============================================================================
// Deterministic PRNG & Interleaved Head-to-Head Timing Harness
// ============================================================================

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(FIB_MULT);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Runs interleaved warmup and timed trials for `(rust_fn, noesis_fn)` under identical
/// CPU frequency / cache state and returns `(rust_min_us, noesis_min_us)`.
fn measure_interleaved_min_us<FR, FN>(
    warmup: usize,
    trials: usize,
    mut run_rust: FR,
    mut run_noesis: FN,
) -> (f64, f64)
where
    FR: FnMut(),
    FN: FnMut(),
{
    for _ in 0..warmup {
        run_rust();
        run_noesis();
    }
    let mut best_rust = f64::INFINITY;
    let mut best_noesis = f64::INFINITY;
    for _ in 0..trials {
        let t0 = Instant::now();
        run_rust();
        let dt_r = t0.elapsed().as_secs_f64() * 1e6;
        if dt_r < best_rust {
            best_rust = dt_r;
        }

        let t1 = Instant::now();
        run_noesis();
        let dt_n = t1.elapsed().as_secs_f64() * 1e6;
        if dt_n < best_noesis {
            best_noesis = dt_n;
        }
    }
    (best_rust.max(1e-3), best_noesis.max(1e-3))
}

// ============================================================================
// Noesis !N2 Sources (All 10 Tasks — 0 `unsafe`, 0 Runtime Bounds Checks)
// ============================================================================

pub const NOESIS_SRC_JSON_PARSER: &str = include_str!("../../examples/sys/json_parser.noe");
pub const NOESIS_SRC_SWISSTABLE: &str = include_str!("../../examples/sys/swisstable.noe");
pub const NOESIS_SRC_QUICKSORT: &str = include_str!("../../examples/sys/quicksort.noe");

/// Task 4: Zero-Unsafe LZ4-Style Hash-Table Block Compressor (`ro<u8>` -> `mut<u8>`).
///
/// Format (100% lossless, verified via round-trip decompression):
/// - Tag `< 128`: literal run of `(tag + 1)` bytes (`1..=128`), followed by raw literal bytes.
/// - Tag `>= 128`: match token of `(tag - 128 + 4)` bytes (`4..=131`), followed by 2-byte
///   little-endian back-reference offset (`1..=65535`).
pub const NOESIS_SRC_LZ4_COMPRESS: &str = r#"!N2

fn emit_literals %0:ro<u8> %1:mut<u8> %2:usize %3:usize %4:usize -> usize
  %5:usize = len %0
  %6:usize = len %1
  guard <= %3 %5
  var %7:usize = %2
  var %8:usize = %4
  while_lt %7 %3
    %9:usize = sub %3 %7
    %10:usize = min %9 128
    %11:usize = add %7 %10
    %12:usize = add %8 1
    %13:usize = add %12 %10
    %14:bool = lt %8 %6
    if_cond %14
      %15:bool = le %13 %6
      if_cond %15
        %16:bool = le %11 %5
        if_cond %16
          %17:usize = sub %10 1
          %18:u8 = cast u8 %17
          st %1 %8 %18
          var %19:usize = %7
          for_range %20 %12 %13
            %21:bool = lt %19 %5
            if_cond %21
              %22:u8 = ld %0 %19
              st %1 %20 %22
            end
            %23:usize = add %19 1
            set %19 = %23
          end
          set %8 = %13
        end
      end
    end
    set %7 = %11
  end
  ret %8
end

fn lz4_block_compress %0:ro<u8> %1:mut<u8> %2:arena -> u64
  %3:usize = len %0
  %4:usize = len %1
  %5:bool = lt %3 12
  if_cond %5
    %6:usize = call emit_literals %0 %1 0 %3 0
    %7:u64 = cast u64 %6
    ret %7
  end
  arena_alloc %8:mut<u32> %2 4096
  for_range %9 0 4096
    st %8 %9 0
  end
  %10:usize = sub %3 8
  var %11:usize = 0
  var %12:usize = 0
  var %13:usize = 0
  while_lt %11 %10
    %14:u8 = ld %0 %11
    %15:usize = add %11 1
    %16:u8 = ld %0 %15
    %17:usize = add %11 2
    %18:u8 = ld %0 %17
    %19:usize = add %11 3
    %20:u8 = ld %0 %19
    %21:u32 = cast u32 %14
    %22:u32 = cast u32 %16
    %23:u32 = shl %22 8
    %24:u32 = cast u32 %18
    %25:u32 = shl %24 16
    %26:u32 = cast u32 %20
    %27:u32 = shl %26 24
    %28:u32 = or %21 %23
    %29:u32 = or %25 %27
    %30:u32 = or %28 %29
    %31:u32 = mul %30 2654435761
    %32:u32 = shr %31 20
    %33:usize = cast usize %32
    %34:usize = and %33 4095
    %35:u32 = ld %8 %34
    %36:usize = add %11 1
    %37:u32 = cast u32 %36
    st %8 %34 %37
    %38:bool = gt %35 0
    if_cond %38
      %39:usize = cast usize %35
      %40:usize = sub %39 1
      %41:bool = lt %40 %11
      if_cond %41
        %42:usize = sub %11 %40
        %43:bool = le %42 65535
        if_cond %43
          %44:usize = add %40 4
          %45:bool = le %44 %3
          if_cond %45
            %46:u8 = ld %0 %40
            %47:usize = add %40 1
            %48:u8 = ld %0 %47
            %49:usize = add %40 2
            %50:u8 = ld %0 %49
            %51:usize = add %40 3
            %52:u8 = ld %0 %51
            %53:u32 = cast u32 %46
            %54:u32 = cast u32 %48
            %55:u32 = shl %54 8
            %56:u32 = cast u32 %50
            %57:u32 = shl %56 16
            %58:u32 = cast u32 %52
            %59:u32 = shl %58 24
            %60:u32 = or %53 %55
            %61:u32 = or %57 %59
            %62:u32 = or %60 %61
            %63:bool = eq %62 %30
            if_cond %63
              %64:usize = call emit_literals %0 %1 %12 %11 %13
              set %13 = %64
              %65:usize = add %11 4
              %66:usize = add %11 131
              %67:usize = min %66 %3
              var %68:usize = %44
              var %69:usize = 4
              for_range %70 %65 %67
                %71:u8 = ld %0 %70
                %72:u8 = ld %0 %68
                %73:bool = eq %71 %72
                if_cond %73
                  %74:usize = add %68 1
                  set %68 = %74
                  %75:usize = add %69 1
                  set %69 = %75
                else_br
                  break_loop
                end
              end
              %76:usize = add %13 3
              %77:bool = le %76 %4
              if_cond %77
                %78:usize = sub %69 4
                %79:usize = add %78 128
                %80:u8 = cast u8 %79
                %81:usize = and %42 255
                %82:u8 = cast u8 %81
                %83:usize = shr %42 8
                %84:usize = and %83 255
                %85:u8 = cast u8 %84
                st %1 %13 %80
                %86:usize = add %13 1
                st %1 %86 %82
                %87:usize = add %13 2
                st %1 %87 %85
                set %13 = %76
              end
              %88:usize = add %11 %69
              set %11 = %88
              set %12 = %88
              continue_loop
            end
          end
        end
      end
    end
    %89:usize = add %11 1
    set %11 = %89
  end
  %90:usize = call emit_literals %0 %1 %12 %3 %13
  %91:u64 = cast u64 %90
  ret %91
end
"#;

/// Task 5: Batch `@Q8` Vector-DB / HNSW Similarity Reranker (exact kernel from `systems_kernels.noe`).
pub const NOESIS_SRC_HNSW_RERANK: &str = r#"!N2

fn q8_batch_rerank %0:ro<f32> %1:ro<u8> %2:mut<f32> %3:usize %4:usize %5:f32 %6:f32 -> void
  %7:usize = len %0
  %8:usize = len %1
  %9:usize = len %2
  guard <= %4 %7
  guard <= %3 %9
  %10:usize = mul_checked %3 %4
  guard <= %10 %8
  for_range %11 0 %3
    %12:usize = mul %11 %4
    %13:f32 = reduce_add 0.0 %4 %14
      %15:usize = add %12 %14
      %16:u8 = ld %1 %15
      %17:f32 = cast f32 %16
      %18:f32 = add %17 %6
      %19:f32 = mul %18 %5
      %20:f32 = ld %0 %14
      %21:f32 = mul %19 %20
      yield %21
    st %2 %11 %13
  end
  ret
end
"#;

/// Task 6: Cache-Aligned Sorted B-Tree / 4-Way Lockstep Branchless Binary Search
/// (exact kernels from `systems_kernels.noe`).
pub const NOESIS_SRC_BTREE_LOOKUP: &str = r#"!N2

fn lower_bound_one %0:ro<u64> %1:u64 -> u64
  %2:usize = len %0
  guard <= 1 %2
  var %3:usize = 0
  var %4:usize = %2
  while_lt 1 %4
    %5:usize = shr %4 1
    %6:usize = add %3 %5
    %7:u64 = ld %0 %6
    %8:bool = lt %7 %1
    %9:usize = sel %8 %6 %3
    %10:usize = sub %4 %5
    set %3 = %9
    set %4 = %10
  end
  %11:u64 = ld %0 %3
  %12:bool = lt %11 %1
  %13:u64 = sel %12 1 0
  %14:u64 = cast u64 %3
  %15:u64 = add %14 %13
  ret %15
end

fn lower_bound_quad %0:ro<u64> %1:u64 %2:u64 %3:u64 %4:u64 -> u64
  %5:usize = len %0
  guard <= 1 %5
  var %6:usize = 0
  var %7:usize = 0
  var %8:usize = 0
  var %9:usize = 0
  var %10:usize = %5
  while_lt 1 %10
    %11:usize = shr %10 1
    %12:usize = add %6 %11
    %13:usize = add %7 %11
    %14:usize = add %8 %11
    %15:usize = add %9 %11
    %16:u64 = ld %0 %12
    %17:u64 = ld %0 %13
    %18:u64 = ld %0 %14
    %19:u64 = ld %0 %15
    %20:bool = lt %16 %1
    %21:bool = lt %17 %2
    %22:bool = lt %18 %3
    %23:bool = lt %19 %4
    %24:usize = sel %20 %12 %6
    %25:usize = sel %21 %13 %7
    %26:usize = sel %22 %14 %8
    %27:usize = sel %23 %15 %9
    %28:usize = sub %10 %11
    set %6 = %24
    set %7 = %25
    set %8 = %26
    set %9 = %27
    set %10 = %28
  end
  %29:u64 = ld %0 %6
  %30:u64 = ld %0 %7
  %31:u64 = ld %0 %8
  %32:u64 = ld %0 %9
  %33:bool = lt %29 %1
  %34:bool = lt %30 %2
  %35:bool = lt %31 %3
  %36:bool = lt %32 %4
  %37:u64 = sel %33 1 0
  %38:u64 = sel %34 1 0
  %39:u64 = sel %35 1 0
  %40:u64 = sel %36 1 0
  %41:u64 = cast u64 %6
  %42:u64 = cast u64 %7
  %43:u64 = cast u64 %8
  %44:u64 = cast u64 %9
  %45:u64 = add %41 %37
  %46:u64 = add %42 %38
  %47:u64 = add %43 %39
  %48:u64 = add %44 %40
  %49:u64 = add %45 %46
  %50:u64 = add %47 %48
  %51:u64 = add %49 %50
  ret %51
end

fn branchless_lower_bound_batch %0:ro<u64> %1:ro<u64> -> u64
  %2:usize = len %0
  %3:usize = len %1
  guard <= 1 %2
  %4:usize = shr %3 2
  %5:usize = mul_checked %4 4
  guard <= %5 %3
  var %6:u64 = 0
  for_range %7 0 %4
    %8:usize = mul %7 4
    %9:usize = add %8 0
    %10:usize = add %8 1
    %11:usize = add %8 2
    %12:usize = add %8 3
    %13:u64 = ld %1 %9
    %14:u64 = ld %1 %10
    %15:u64 = ld %1 %11
    %16:u64 = ld %1 %12
    %17:u64 = call lower_bound_quad %0 %13 %14 %15 %16
    %18:u64 = add %6 %17
    set %6 = %18
  end
  for_range %19 %5 %3
    %20:u64 = ld %1 %19
    %21:u64 = call lower_bound_one %0 %20
    %22:u64 = add %6 %21
    set %6 = %22
  end
  ret %6
end
"#;

/// Task 7: SPSC RingBuffer Power-of-Two Batch Enqueue/Dequeue & Checksum (`guard_pow2`).
pub const NOESIS_SRC_RINGBUFFER: &str = r#"!N2

fn ringbuffer_batch_xchg %0:mut<u64> %1:ro<u64> %2:mut<u64> %3:usize %4:usize %5:usize -> u64
  %6:usize = len %0
  guard_pow2 %6
  %7:usize = sub %6 1
  %8:usize = len %1
  %9:usize = len %2
  %10:usize = min %8 %9
  guard <= 1 %5
  %11:usize = min %5 %6
  var %12:usize = %3
  var %13:usize = %4
  var %14:usize = 0
  var %15:u64 = 0x9e3779b97f4a7c15
  while_lt %14 %10
    %16:usize = sub %10 %14
    %17:usize = min %16 %11
    %18:usize = add %14 %17
    %19:bool = le %18 %10
    if_cond %19
      for_range %20 %14 %18
        %21:u64 = ld %1 %20
        %22:usize = and %13 %7
        st %0 %22 %21
        %23:usize = add %13 1
        set %13 = %23
      end
      for_range %24 %14 %18
        %25:usize = and %12 %7
        %26:u64 = ld %0 %25
        st %2 %24 %26
        %27:usize = add %12 1
        set %12 = %27
        %28:u64 = rotl %15 7
        %29:u64 = xor %28 %26
        set %15 = %29
      end
      set %14 = %18
    else_br
      break_loop
    end
  end
  ret %15
end
"#;

/// Task 8: 3D Graphics `SoA` Ray-Sphere Batch Intersection (`schema` + `soa_ro` + `fma` + `sqrt`).
pub const NOESIS_SRC_RAY_SPHERE: &str = r#"!N2

schema align(64) Ray
  ox:f32
  oy:f32
  oz:f32
  dx:f32
  dy:f32
  dz:f32
end

fn ray_sphere_batch %0:soa_ro<Ray> %1:f32 %2:f32 %3:f32 %4:f32 %5:mut<f32> -> u64
  %6:usize = len %0
  %7:usize = len %5
  %8:usize = min %6 %7
  col_ro %9:ro<f32> %0 ox
  col_ro %10:ro<f32> %0 oy
  col_ro %11:ro<f32> %0 oz
  col_ro %12:ro<f32> %0 dx
  col_ro %13:ro<f32> %0 dy
  col_ro %14:ro<f32> %0 dz
  %15:f32 = mul %4 %4
  %16:f32 = neg %15
  var %17:u64 = 0
  for_range %18 0 %8
    %19:f32 = ld %9 %18
    %20:f32 = ld %10 %18
    %21:f32 = ld %11 %18
    %22:f32 = ld %12 %18
    %23:f32 = ld %13 %18
    %24:f32 = ld %14 %18
    %25:f32 = sub %19 %1
    %26:f32 = sub %20 %2
    %27:f32 = sub %21 %3
    %28:f32 = mul %27 %24
    %29:f32 = fma %26 %23 %28
    %30:f32 = fma %25 %22 %29
    %31:f32 = fma %27 %27 %16
    %32:f32 = fma %26 %26 %31
    %33:f32 = fma %25 %25 %32
    %34:f32 = neg %33
    %35:f32 = fma %30 %30 %34
    %36:bool = ge %35 0.0
    %37:f32 = sqrt %35
    %38:f32 = neg %30
    %39:f32 = sub %38 %37
    %40:f32 = add %38 %37
    %41:bool = gt %39 0.0
    %42:f32 = sel %41 %39 %40
    %43:bool = gt %42 0.0
    %44:bool = and %36 %43
    %45:f32 = sel %44 %42 -1.0
    st %5 %18 %45
    %46:u64 = sel %44 1 0
    %47:u64 = add %17 %46
    set %17 = %47
  end
  ret %17
end
"#;

/// Task 9: RFC 4180 CSV Quote-Aware Field & Row Delimiter Scanner (64-Byte SIMD Bitmask).
///
/// Emits exact byte offsets of unquoted `,` (plain `u32`) and unquoted `\n` (`offset | 0x80000000`)
/// into `%1:mut<u32>` and returns `(row_count << 32) | total_delims`.
pub const NOESIS_SRC_CSV_SCANNER: &str = r#"!N2

fn csv_scan_delims %0:ro<u8> %1:mut<u32> -> u64
  %2:usize = len %0
  %3:usize = len %1
  guard <= %2 %3
  %4:usize = shr %2 6
  %5:usize = mul_checked %4 64
  guard <= %5 %2
  var %6:usize = 0
  var %7:u64 = 0
  var %8:u64 = 0
  for_range %9 0 %4
    %10:usize = mul %9 64
    %11:usize = add %10 512
    prefetch %0 %11
    var %12:u64 = 0
    var %13:u64 = 0
    var %14:u64 = 0
    for_range %15 0 64
      %16:usize = add %10 %15
      %17:u8 = ld %0 %16
      %18:bool = eq %17 34
      %19:bool = eq %17 44
      %20:bool = eq %17 10
      %21:u64 = cast u64 %15
      %22:u64 = cast u64 %18
      %23:u64 = cast u64 %19
      %24:u64 = cast u64 %20
      %25:u64 = shl %22 %21
      %26:u64 = shl %23 %21
      %27:u64 = shl %24 %21
      %28:u64 = or %12 %25
      %29:u64 = or %13 %26
      %30:u64 = or %14 %27
      set %12 = %28
      set %13 = %29
      set %14 = %30
    end
    %31:u64 = shl %12 1
    %32:u64 = xor %12 %31
    %33:u64 = shl %32 2
    %34:u64 = xor %32 %33
    %35:u64 = shl %34 4
    %36:u64 = xor %34 %35
    %37:u64 = shl %36 8
    %38:u64 = xor %36 %37
    %39:u64 = shl %38 16
    %40:u64 = xor %38 %39
    %41:u64 = shl %40 32
    %42:u64 = xor %40 %41
    %43:u64 = xor %42 %7
    %44:u64 = shr %43 63
    %45:u64 = sub 0 %44
    set %7 = %45
    %46:u64 = not %43
    %47:u64 = and %14 %46
    %48:u64 = or %13 %14
    %49:u64 = and %48 %46
    %50:u64 = popcnt %47
    %51:u64 = add %8 %50
    set %8 = %51
    %52:u64 = popcnt %49
    %53:usize = cast usize %52
    %54:usize = add %6 %53
    %55:bool = le %54 %3
    if_cond %55
      %56:u32 = cast u32 %10
      var %57:u64 = %49
      for_range %58 %6 %54
        %59:u64 = sub 0 %57
        %60:u64 = and %57 %59
        %61:u64 = sub %60 1
        %62:u32 = popcnt %61
        %63:u32 = add %56 %62
        %64:u64 = and %47 %60
        %65:bool = ne %64 0
        %66:u32 = or %63 0x80000000
        %67:u32 = sel %65 %66 %63
        st %1 %58 %67
        %68:u64 = sub %57 1
        %69:u64 = and %57 %68
        set %57 = %69
      end
      set %6 = %54
    end
  end
  guard <= %6 %5
  %70:bool = ne %7 0
  var %71:bool = %70
  for_range %72 %5 %2
    %73:u8 = ld %0 %72
    %74:bool = eq %73 34
    if_cond %74
      %75:bool = not %71
      set %71 = %75
    else_br
      %76:bool = not %71
      if_cond %76
        %77:bool = eq %73 44
        %78:bool = eq %73 10
        %79:bool = or %77 %78
        if_cond %79
          %80:u32 = cast u32 %72
          %81:u32 = or %80 0x80000000
          %82:u32 = sel %78 %81 %80
          st %1 %6 %82
          %83:usize = add %6 1
          set %6 = %83
          %84:u64 = sel %78 1 0
          %85:u64 = add %8 %84
          set %8 = %85
        end
      end
    end
  end
  %86:u64 = shl %8 32
  %87:u64 = cast u64 %6
  %88:u64 = or %86 %87
  ret %88
end
"#;

/// Task 10: Unitree DEX5-S Robotics `@Q8` Reflex Controller in `!N2` wrapping the exact
/// 8×22 quantized weight matrix from `examples/dex_pen_spin.noe` (`((q + 1) - 128) * 0.014 == (q - 127) * 0.014`
/// bit-for-bit identically, with balanced angle-bracket Base85 representation for `MaskEngine`).
pub const NOESIS_SRC_DEX_REFLEX: &str = r#"!N2
~0:8x22:0.014:-128|;g@w)iC#~fPU4q&N2`HqW<W}~Z6(H^O-ZF!W=}@7nmaw2VOU8|ex*x+lgVyaiBgY5WVwA%UweWSP(OH#k&3^DS9yX;omOkKg-}|lfM8@cJ+g#@j(s$2KvR2jUYC+<SiX!}XFyhvbBu6jZg6l-dPs4Cc4B+Fn08xWT#Q;ixO7=kWm11kT#|iKW3ixGW({P$JOQkYR8w?TU}0OVXK{Ufi&Iw`Q>k_x

fn dex_reflex_batch %0:ro<f64> %1:mut<f32> %2:usize -> u64
  %3:usize = len %0
  %4:usize = len %1
  %5:usize = mul_checked %2 6
  guard <= %5 %3
  %6:usize = mul_checked %2 48
  %7:usize = mul_checked %6 22
  guard <= %7 %4
  for_range %8 0 %2
    %9:usize = mul %8 6
    %10:usize = add %9 2
    %11:usize = add %9 3
    %12:usize = add %9 4
    %13:f64 = ld %0 %10
    %14:f64 = ld %0 %11
    %15:f64 = ld %0 %12
    %16:f64 = atan2 %15 %14
    %17:f64 = fma -139.94 %13 18.299
    %18:f64 = fma -15.278875 %16 %17
    %19:usize = mul %8 48
    for_range %20 0 48
      %21:f64 = cast f64 %20
      %22:f64 = add %18 %21
      %23:f64 = div %22 48.0
      %24:f64 = floor %23
      %25:f64 = fma -48.0 %24 %22
      %26:bool = ge %25 48.0
      %27:f64 = sel %26 0.0 %25
      %28:bool = lt %27 0.0
      %29:f64 = sel %28 0.0 %27
      %30:f64 = div %29 6.0
      %31:f64 = floor %30
      %32:usize = cast usize %31
      %33:usize = and %32 7
      %34:usize = add %19 %20
      %35:usize = mul %34 22
      for_range %36 0 22
        %37:f32 = q8_ld ~0 %33 %36
        %38:usize = add %35 %36
        st %1 %38 %37
      end
    end
  end
  %39:u64 = cast u64 %7
  ret %39
end
"#;

pub const NOESIS_N1_DEX_PEN_SPIN: &str = include_str!("../../examples/dex_pen_spin.noe");

// ============================================================================
// Idiomatic Safe Rust Reference Source Strings (Exact Code Benchmarked Below)
// ============================================================================

pub const RUST_SRC_JSON_PARSER: &str = r#"pub fn rust_json_structural_index(buf: &[u8], tape: &mut [u32]) -> u64 {
    if buf.len() > tape.len() {
        return 0;
    }
    let mut in_string = false;
    let mut escaped = false;
    let mut w = 0usize;
    for (i, &b) in buf.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            tape[w] = i as u32;
            w += 1;
        }
    }
    w as u64
}
"#;

pub const RUST_SRC_SWISSTABLE: &str = r#"use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

const FIB_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Default, Clone, Copy)]
struct FibHasher { hash: u64 }

impl Hasher for FibHasher {
    #[inline]
    fn finish(&self) -> u64 { self.hash }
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
    fn build_hasher(&self) -> Self::Hasher { FibHasher::default() }
}

pub fn rust_swisstable_lookup_batch(
    map: &HashMap<u64, u64, BuildFibHasher>,
    queries: &[u64],
    out: &mut [u64],
) -> u64 {
    let mut hits = 0u64;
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
"#;

pub const RUST_SRC_QUICKSORT: &str = r#"pub fn rust_sort_u64(data: &mut [u64]) {
    data.sort_unstable();
}
"#;

pub const RUST_SRC_LZ4_COMPRESS: &str = r#"fn emit_literals(src: &[u8], dst: &mut [u8], mut pos: usize, end: usize, mut out: usize) -> usize {
    if end > src.len() {
        return out;
    }
    while pos < end {
        let chunk = (end - pos).min(128);
        if out + 1 + chunk <= dst.len() && pos + chunk <= src.len() {
            dst[out] = (chunk - 1) as u8;
            dst[out + 1..out + 1 + chunk].copy_from_slice(&src[pos..pos + chunk]);
            out += 1 + chunk;
        }
        pos += chunk;
    }
    out
}

pub fn rust_lz4_block_compress(src: &[u8], dst: &mut [u8]) -> u64 {
    if src.len() < 12 {
        return emit_literals(src, dst, 0, src.len(), 0) as u64;
    }
    let mut ht = [0u32; 4096];
    let ip_limit = src.len() - 8;
    let mut ip = 0usize;
    let mut anchor = 0usize;
    let mut out = 0usize;
    while ip < ip_limit {
        let v = u32::from_le_bytes([src[ip], src[ip + 1], src[ip + 2], src[ip + 3]]);
        let h = ((v.wrapping_mul(2_654_435_761) >> 20) as usize) & 4095;
        let prev = ht[h];
        ht[h] = (ip + 1) as u32;
        if prev > 0 {
            let cand = (prev - 1) as usize;
            if cand < ip && (ip - cand) <= 65535 && cand + 4 <= src.len() {
                let cv = u32::from_le_bytes([src[cand], src[cand + 1], src[cand + 2], src[cand + 3]]);
                if cv == v {
                    out = emit_literals(src, dst, anchor, ip, out);
                    let max_mlen = (src.len() - ip).min(131);
                    let mut mlen = 4usize;
                    while mlen < max_mlen && src[ip + mlen] == src[cand + mlen] {
                        mlen += 1;
                    }
                    if out + 3 <= dst.len() {
                        let dist = ip - cand;
                        dst[out] = ((mlen - 4) + 128) as u8;
                        dst[out + 1] = (dist & 0xff) as u8;
                        dst[out + 2] = ((dist >> 8) & 0xff) as u8;
                        out += 3;
                    }
                    ip += mlen;
                    anchor = ip;
                    continue;
                }
            }
        }
        ip += 1;
    }
    emit_literals(src, dst, anchor, src.len(), out) as u64
}
"#;

pub const RUST_SRC_HNSW_RERANK: &str = r#"pub fn rust_q8_batch_rerank(
    query: &[f32],
    q8_bank: &[u8],
    out_scores: &mut [f32],
    rows: usize,
    cols: usize,
    scale: f32,
    bias: f32,
) {
    if cols > query.len() || rows > out_scores.len() {
        return;
    }
    let Some(total) = rows.checked_mul(cols) else { return };
    if total > q8_bank.len() {
        return;
    }
    for (r, slot) in out_scores.iter_mut().enumerate().take(rows) {
        let row_off = r * cols;
        let mut sum = 0.0_f32;
        for c in 0..cols {
            let w = (f32::from(q8_bank[row_off + c]) + bias) * scale;
            sum += w * query[c];
        }
        *slot = sum;
    }
}
"#;

pub const RUST_SRC_BTREE_LOOKUP: &str = r#"pub fn rust_btree_lower_bound_batch(sorted_keys: &[u64], queries: &[u64]) -> u64 {
    if sorted_keys.is_empty() {
        return 0;
    }
    queries
        .iter()
        .map(|&q| sorted_keys.partition_point(|&x| x < q) as u64)
        .sum()
}
"#;

pub const RUST_SRC_RINGBUFFER: &str = r#"pub fn rust_ringbuffer_batch_xchg(
    ring: &mut [u64],
    in_msgs: &[u64],
    out_msgs: &mut [u64],
    mut head: usize,
    mut tail: usize,
    burst: usize,
) -> u64 {
    let cap = ring.len();
    if cap == 0 || !cap.is_power_of_two() || burst == 0 {
        return 0;
    }
    let mask = cap - 1;
    let n = in_msgs.len().min(out_msgs.len());
    let burst = burst.min(cap);
    let mut done = 0usize;
    let mut chk = 0x9e37_79b9_7f4a_7c15_u64;
    while done < n {
        let step = (n - done).min(burst);
        for k in 0..step {
            ring[(tail + k) & mask] = in_msgs[done + k];
        }
        tail += step;
        for k in 0..step {
            let v = ring[(head + k) & mask];
            out_msgs[done + k] = v;
            chk = chk.rotate_left(7) ^ v;
        }
        head += step;
        done += step;
    }
    chk
}
"#;

pub const RUST_SRC_RAY_SPHERE: &str = r#"#[derive(Clone, Copy)]
pub struct RayAoS {
    pub ox: f32,
    pub oy: f32,
    pub oz: f32,
    pub dx: f32,
    pub dy: f32,
    pub dz: f32,
}

pub fn rust_ray_sphere_batch(
    rays: &[RayAoS],
    cx: f32,
    cy: f32,
    cz: f32,
    r: f32,
    out_t: &mut [f32],
) -> u64 {
    let n = rays.len().min(out_t.len());
    let neg_r2 = -(r * r);
    let mut hits = 0u64;
    for i in 0..n {
        let ray = rays[i];
        let ocx = ray.ox - cx;
        let ocy = ray.oy - cy;
        let ocz = ray.oz - cz;
        let b = ocx.mul_add(ray.dx, ocy.mul_add(ray.dy, ocz * ray.dz));
        let c = ocx.mul_add(ocx, ocy.mul_add(ocy, ocz.mul_add(ocz, neg_r2)));
        let disc = b.mul_add(b, -c);
        if disc >= 0.0 {
            let s = disc.sqrt();
            let t0 = -b - s;
            let t = if t0 > 0.0 { t0 } else { -b + s };
            if t > 0.0 {
                out_t[i] = t;
                hits += 1;
            } else {
                out_t[i] = -1.0;
            }
        } else {
            out_t[i] = -1.0;
        }
    }
    hits
}
"#;

pub const RUST_SRC_CSV_SCANNER: &str = r#"pub fn rust_csv_scan_delims(buf: &[u8], tape: &mut [u32]) -> u64 {
    if buf.len() > tape.len() {
        return 0;
    }
    let mut in_quote = false;
    let mut w = 0usize;
    let mut rows = 0u64;
    for (i, &b) in buf.iter().enumerate() {
        if b == b'"' {
            in_quote = !in_quote;
        } else if !in_quote {
            if b == b',' {
                tape[w] = i as u32;
                w += 1;
            } else if b == b'\n' {
                tape[w] = (i as u32) | 0x8000_0000;
                w += 1;
                rows += 1;
            }
        }
    }
    (rows << 32) | (w as u64)
}
"#;

pub const RUST_SRC_DEX_REFLEX: &str = r#"const DEX_Q8_SCALE: f32 = 0.014;
const DEX_Q8_BIAS: f32 = -127.0;
const DEX_Q8_WEIGHTS: [u8; 176] = [
    224, 150, 116, 84, 136, 93, 78, 155, 77, 225, 150, 120, 70, 170, 128, 105,
    101, 63, 73, 183, 108, 36, 197, 158, 76, 72, 164, 86, 101, 78, 69, 180,
    153, 58, 60, 152, 96, 87, 72, 78, 125, 164, 74, 128, 146, 200, 109, 87,
    136, 81, 142, 67, 99, 184, 124, 79, 94, 122, 129, 19, 79, 62, 119, 139,
    144, 137, 190, 133, 86, 120, 129, 73, 156, 85, 106, 179, 132, 79, 89, 168,
    127, 95, 99, 53, 60, 177, 131, 130, 141, 124, 51, 107, 63, 82, 122, 114,
    93, 150, 145, 106, 87, 189, 139, 89, 102, 63, 85, 143, 114, 139, 111, 102,
    109, 111, 111, 76, 121, 71, 112, 129, 117, 97, 122, 185, 151, 117, 90, 95,
    91, 139, 89, 61, 183, 115, 88, 81, 100, 81, 126, 75, 91, 145, 124, 81,
    98, 176, 159, 89, 101, 12, 99, 188, 59, 0, 171, 140, 83, 82, 115, 85,
    95, 96, 90, 171, 102, 112, 124, 124, 138, 82, 86, 25, 82, 168, 117, 28,
];

pub fn rust_dex_reflex_batch(eye: &[f64], out_angles: &mut [f32], episodes: usize) -> u64 {
    let Some(total_eye) = episodes.checked_mul(6) else { return 0 };
    let Some(total_ticks) = episodes.checked_mul(48) else { return 0 };
    let Some(total_out) = total_ticks.checked_mul(22) else { return 0 };
    if total_eye > eye.len() || total_out > out_angles.len() {
        return 0;
    }
    for ep in 0..episodes {
        let base = ep * 6;
        let theta = eye[base + 4].atan2(eye[base + 3]);
        let phase0 = (-15.278875_f64).mul_add(theta, (-139.94_f64).mul_add(eye[base + 2], 18.299));
        for tick in 0..48 {
            let raw = phase0 + (tick as f64);
            let mut wrapped = raw - 48.0 * (raw / 48.0).floor();
            if !(0.0..48.0).contains(&wrapped) {
                wrapped = 0.0;
            }
            let pose = ((wrapped / 6.0).floor() as usize) & 7;
            let row_base = (ep * 48 + tick) * 22;
            for j in 0..22 {
                let q = DEX_Q8_WEIGHTS[pose * 22 + j];
                out_angles[row_base + j] = (f32::from(q) + DEX_Q8_BIAS) * DEX_Q8_SCALE;
            }
        }
    }
    total_out as u64
}
"#;

// ============================================================================
// Task Registry
// ============================================================================

/// Returns all 10 standardized `Noesis-Bench` task specifications.
pub fn all_tasks() -> Vec<TaskSpec> {
    vec![
        TaskSpec {
            id: TaskId::JsonParser,
            title: "JSON Structural Tape Scanner",
            domain: "Parsing / SIMD",
            entry_fn: "json_structural_index",
            unit: ThroughputUnit::MBPerSec,
            noesis_src: NOESIS_SRC_JSON_PARSER,
            rust_src: RUST_SRC_JSON_PARSER,
            zero_shot_prompt: "Write a zero-copy JSON structural tape scanner `fn json_structural_index %0:ro<u8> %1:mut<u32> -> u64` that writes byte offsets of out-of-string `{ } [ ] : ,` delimiters into `%1` while handling `\"` strings and arbitrary `\\` escape runs.",
            methodology_note: "Flagship `examples/sys/json_parser.noe` (64-byte SIMD bitmask + lagging-cursor tail) vs. idiomatic Safe Rust byte state machine.",
        },
        TaskSpec {
            id: TaskId::SwissTable,
            title: "SWAR8 SwissTable Batch Lookup",
            domain: "Hash Tables / KV",
            entry_fn: "swisstable_lookup_batch",
            unit: ThroughputUnit::MopsPerSec,
            noesis_src: NOESIS_SRC_SWISSTABLE,
            rust_src: RUST_SRC_SWISSTABLE,
            zero_shot_prompt: "Write a zero-unsafe open-addressing SWAR8 SwissTable with `swisstable_insert_batch` and `swisstable_lookup_batch` using `guard_pow2`, Fibonacci hashing (`0x9e3779b97f4a7c15`), 7-bit H2 tags, and 8-byte SWAR probing.",
            methodology_note: "From-scratch zero-`unsafe` `examples/sys/swisstable.noe` vs. Rust `std::collections::HashMap` with identical `FibHasher` (note: `std` `HashMap` uses `unsafe` internally via `hashbrown`).",
        },
        TaskSpec {
            id: TaskId::Quicksort,
            title: "In-Place Hybrid Quicksort (u64)",
            domain: "Sorting / Algorithms",
            entry_fn: "sort_u64",
            unit: ThroughputUnit::MopsPerSec,
            noesis_src: NOESIS_SRC_QUICKSORT,
            rust_src: RUST_SRC_QUICKSORT,
            zero_shot_prompt: "Write a zero-unsafe in-place hybrid quicksort `fn sort_u64 %0:mut<u64> %1:arena -> void` using an arena-allocated explicit work stack, branchless partitioning, and sorting networks for small subarrays.",
            methodology_note: "From-scratch zero-`unsafe` `examples/sys/quicksort.noe` vs. Rust `slice::sort_unstable` (note: `core::slice::sort` delegates to `unsafe` intrinsics internally).",
        },
        TaskSpec {
            id: TaskId::Lz4Compress,
            title: "LZ4-Style Hash-Table Block Compressor",
            domain: "Compression / Streams",
            entry_fn: "lz4_block_compress",
            unit: ThroughputUnit::MBPerSec,
            noesis_src: NOESIS_SRC_LZ4_COMPRESS,
            rust_src: RUST_SRC_LZ4_COMPRESS,
            zero_shot_prompt: "Write a zero-unsafe LZ4-style hash-table block compressor `fn lz4_block_compress %0:ro<u8> %1:mut<u8> %2:arena -> u64` using a 4096-entry arena hash table, greedy 4..=131-byte matches, and 1..=128-byte literal runs with bounds-proven output cursor.",
            methodology_note: "Bit-for-bit identical greedy LZ4-style hash-table algorithm on both sides; verified lossless via round-trip decompression.",
        },
        TaskSpec {
            id: TaskId::HnswRerank,
            title: "@Q8 Vector-DB / HNSW Batch Reranker",
            domain: "AI / Vector Search",
            entry_fn: "q8_batch_rerank",
            unit: ThroughputUnit::MopsPerSec,
            noesis_src: NOESIS_SRC_HNSW_RERANK,
            rust_src: RUST_SRC_HNSW_RERANK,
            zero_shot_prompt: "Write `fn q8_batch_rerank %0:ro<f32> %1:ro<u8> %2:mut<f32> %3:usize %4:usize %5:f32 %6:f32 -> void` proving 2D affine bounds `r*cols+c < rows*cols <= len` and computing dequantized dot products via `reduce_add`.",
            methodology_note: "Flagship `q8_batch_rerank` from `examples/sys/systems_kernels.noe` (2D affine 0-BC proof + auto-vectorized AVX-512 FMA) vs. idiomatic Safe Rust nested loop.",
        },
        TaskSpec {
            id: TaskId::BtreeLookup,
            title: "Branchless Sorted B-Tree Batch Lookup",
            domain: "Databases / Indexing",
            entry_fn: "branchless_lower_bound_batch",
            unit: ThroughputUnit::MopsPerSec,
            noesis_src: NOESIS_SRC_BTREE_LOOKUP,
            rust_src: RUST_SRC_BTREE_LOOKUP,
            zero_shot_prompt: "Write `fn branchless_lower_bound_batch %0:ro<u64> %1:ro<u64> -> u64` implementing 4-way lockstep branchless Shar lower-bound binary search with Conservation-of-Span static bounds proving.",
            methodology_note: "Flagship 4-way lockstep MLP `branchless_lower_bound_batch` from `examples/sys/systems_kernels.noe` vs. idiomatic Rust `slice::partition_point`.",
        },
        TaskSpec {
            id: TaskId::RingBuffer,
            title: "SPSC Power-of-Two RingBuffer Batch",
            domain: "Concurrency / Queues",
            entry_fn: "ringbuffer_batch_xchg",
            unit: ThroughputUnit::MopsPerSec,
            noesis_src: NOESIS_SRC_RINGBUFFER,
            rust_src: RUST_SRC_RINGBUFFER,
            zero_shot_prompt: "Write `fn ringbuffer_batch_xchg %0:mut<u64> %1:ro<u64> %2:mut<u64> %3:usize %4:usize %5:usize -> u64` using `guard_pow2` bitmask indexing for burst SPSC enqueue/dequeue and rolling `rotl`/`xor` checksum.",
            methodology_note: "Identical burst SPSC power-of-two ring protocol with wraparound cursors; Noesis eliminates all ring-index bounds checks via `guard_pow2`.",
        },
        TaskSpec {
            id: TaskId::RaySphere,
            title: "3D SoA Ray-Sphere Batch Intersection",
            domain: "3D Graphics / SIMD",
            entry_fn: "ray_sphere_batch",
            unit: ThroughputUnit::MopsPerSec,
            noesis_src: NOESIS_SRC_RAY_SPHERE,
            rust_src: RUST_SRC_RAY_SPHERE,
            zero_shot_prompt: "Define `schema align(64) Ray` with `(ox,oy,oz,dx,dy,dz): f32` and write `fn ray_sphere_batch %0:soa_ro<Ray> %1:f32 %2:f32 %3:f32 %4:f32 %5:mut<f32> -> u64` using `col_ro`, `fma`, and branchless `sqrt`.",
            methodology_note: "First-class Noesis `schema` + `soa_ro<Ray>` columnar SIMD layout vs. idiomatic Safe Rust AoS `struct RayAoS` slice.",
        },
        TaskSpec {
            id: TaskId::CsvScanner,
            title: "RFC 4180 CSV Quote-Aware Scanner",
            domain: "Data Engineering / SIMD",
            entry_fn: "csv_scan_delims",
            unit: ThroughputUnit::MBPerSec,
            noesis_src: NOESIS_SRC_CSV_SCANNER,
            rust_src: RUST_SRC_CSV_SCANNER,
            zero_shot_prompt: "Write `fn csv_scan_delims %0:ro<u8> %1:mut<u32> -> u64` scanning RFC 4180 CSV (respecting `\"` quotes and `\"\"` escapes) via 64-byte SIMD prefix-XOR bitmasks, emitting unquoted `,` and `\\n` (`| 0x80000000`) offsets.",
            methodology_note: "64-byte SIMD prefix-XOR RFC 4180 quote parity bitmask scanner in Noesis vs. idiomatic Safe Rust byte state machine.",
        },
        TaskSpec {
            id: TaskId::DexReflex,
            title: "Unitree DEX5-S @Q8 Reflex Controller",
            domain: "Robotics / Control",
            entry_fn: "dex_reflex_batch",
            unit: ThroughputUnit::MopsPerSec,
            noesis_src: NOESIS_SRC_DEX_REFLEX,
            rust_src: RUST_SRC_DEX_REFLEX,
            zero_shot_prompt: "Embed the 8x22 `@Q8` Unitree DEX5-S reflex cell (`~0:8x22:0.014:-127|...`) and write `fn dex_reflex_batch %0:ro<f64> %1:mut<f32> %2:usize -> u64` evaluating 48-tick × 22-joint pen-spin trajectories via `atan2`, `floor`, and `q8_ld`.",
            methodology_note: "Wraps exact `@Q8` cell from `examples/dex_pen_spin.noe`; verified across Direct LLVM 18 IR, Tier-1 `JitModule`, `NirInterp` (`!N1`), and idiomatic Safe Rust.",
        },
    ]
}

/// Looks up a single [`TaskSpec`] by [`TaskId`].
pub fn task_by_id(id: TaskId) -> TaskSpec {
    all_tasks()
        .into_iter()
        .find(|t| t.id == id)
        .expect("all 10 TaskId variants must exist in all_tasks()")
}

// ============================================================================
// Safe Rust Reference Implementations (Compiled with Host `rustc -O3`)
// ============================================================================

#[inline(never)]
pub fn rust_json_structural_index(buf: &[u8], tape: &mut [u32]) -> u64 {
    if buf.len() > tape.len() {
        return 0;
    }
    let mut in_string = false;
    let mut escaped = false;
    let mut w = 0usize;
    for (i, &b) in buf.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else if b == b'"' {
            in_string = true;
        } else if matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',') {
            tape[w] = i as u32;
            w += 1;
        }
    }
    w as u64
}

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

#[inline(never)]
fn rust_swisstable_lookup_batch(
    map: &HashMap<u64, u64, BuildFibHasher>,
    queries: &[u64],
    out: &mut [u64],
) -> u64 {
    let mut hits = 0u64;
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

#[inline(never)]
pub fn rust_sort_u64(data: &mut [u64]) {
    data.sort_unstable();
}

fn rust_lz4_emit_literals(
    src: &[u8],
    dst: &mut [u8],
    mut pos: usize,
    end: usize,
    mut out: usize,
) -> usize {
    if end > src.len() {
        return out;
    }
    while pos < end {
        let chunk = (end - pos).min(128);
        if out + 1 + chunk <= dst.len() && pos + chunk <= src.len() {
            dst[out] = (chunk - 1) as u8;
            dst[out + 1..out + 1 + chunk].copy_from_slice(&src[pos..pos + chunk]);
            out += 1 + chunk;
        }
        pos += chunk;
    }
    out
}

#[inline(never)]
pub fn rust_lz4_block_compress(src: &[u8], dst: &mut [u8]) -> u64 {
    if src.len() < 12 {
        return rust_lz4_emit_literals(src, dst, 0, src.len(), 0) as u64;
    }
    let mut ht = [0u32; 4096];
    let ip_limit = src.len() - 8;
    let mut ip = 0usize;
    let mut anchor = 0usize;
    let mut out = 0usize;
    while ip < ip_limit {
        let v = u32::from_le_bytes([src[ip], src[ip + 1], src[ip + 2], src[ip + 3]]);
        let h = ((v.wrapping_mul(2_654_435_761) >> 20) as usize) & 4095;
        let prev = ht[h];
        ht[h] = (ip + 1) as u32;
        if prev > 0 {
            let cand = (prev - 1) as usize;
            if cand < ip && (ip - cand) <= 65535 && cand + 4 <= src.len() {
                let cv =
                    u32::from_le_bytes([src[cand], src[cand + 1], src[cand + 2], src[cand + 3]]);
                if cv == v {
                    out = rust_lz4_emit_literals(src, dst, anchor, ip, out);
                    let max_mlen = (src.len() - ip).min(131);
                    let mut mlen = 4usize;
                    while mlen < max_mlen && src[ip + mlen] == src[cand + mlen] {
                        mlen += 1;
                    }
                    if out + 3 <= dst.len() {
                        let dist = ip - cand;
                        dst[out] = ((mlen - 4) + 128) as u8;
                        dst[out + 1] = (dist & 0xff) as u8;
                        dst[out + 2] = ((dist >> 8) & 0xff) as u8;
                        out += 3;
                    }
                    ip += mlen;
                    anchor = ip;
                    continue;
                }
            }
        }
        ip += 1;
    }
    rust_lz4_emit_literals(src, dst, anchor, src.len(), out) as u64
}

/// Lossless decompressor for the Task 4 LZ4-style block format used to verify compression fidelity.
pub fn rust_lz4_block_decompress(compressed: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(compressed.len() * 2);
    let mut pos = 0usize;
    while pos < compressed.len() {
        let tag = compressed[pos];
        pos += 1;
        if tag < 128 {
            let lit_len = (tag as usize) + 1;
            if pos + lit_len > compressed.len() {
                return Err(format!("truncated literal run of {lit_len} bytes at {pos}"));
            }
            out.extend_from_slice(&compressed[pos..pos + lit_len]);
            pos += lit_len;
        } else {
            let match_len = ((tag - 128) as usize) + 4;
            if pos + 2 > compressed.len() {
                return Err(format!("truncated match offset at {pos}"));
            }
            let dist = usize::from(compressed[pos]) | (usize::from(compressed[pos + 1]) << 8);
            pos += 2;
            if dist == 0 || dist > out.len() {
                return Err(format!(
                    "invalid back-reference offset {dist} (output len {})",
                    out.len()
                ));
            }
            for _ in 0..match_len {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
    Ok(out)
}

#[inline(never)]
pub fn rust_q8_batch_rerank(
    query: &[f32],
    q8_bank: &[u8],
    out_scores: &mut [f32],
    rows: usize,
    cols: usize,
    scale: f32,
    bias: f32,
) {
    if cols > query.len() || rows > out_scores.len() {
        return;
    }
    let Some(total) = rows.checked_mul(cols) else {
        return;
    };
    if total > q8_bank.len() {
        return;
    }
    for (r, slot) in out_scores.iter_mut().enumerate().take(rows) {
        let row_off = r * cols;
        let mut sum = 0.0_f32;
        for c in 0..cols {
            let w = (f32::from(q8_bank[row_off + c]) + bias) * scale;
            sum += w * query[c];
        }
        *slot = sum;
    }
}

#[inline(never)]
pub fn rust_btree_lower_bound_batch(sorted_keys: &[u64], queries: &[u64]) -> u64 {
    if sorted_keys.is_empty() {
        return 0;
    }
    queries
        .iter()
        .map(|&q| sorted_keys.partition_point(|&x| x < q) as u64)
        .sum()
}

#[inline(never)]
pub fn rust_ringbuffer_batch_xchg(
    ring: &mut [u64],
    in_msgs: &[u64],
    out_msgs: &mut [u64],
    mut head: usize,
    mut tail: usize,
    burst: usize,
) -> u64 {
    let cap = ring.len();
    if cap == 0 || !cap.is_power_of_two() || burst == 0 {
        return 0;
    }
    let mask = cap - 1;
    let n = in_msgs.len().min(out_msgs.len());
    let burst = burst.min(cap);
    let mut done = 0usize;
    let mut chk = 0x9e37_79b9_7f4a_7c15_u64;
    while done < n {
        let step = (n - done).min(burst);
        for k in 0..step {
            ring[(tail + k) & mask] = in_msgs[done + k];
        }
        tail += step;
        for k in 0..step {
            let v = ring[(head + k) & mask];
            out_msgs[done + k] = v;
            chk = chk.rotate_left(7) ^ v;
        }
        head += step;
        done += step;
    }
    chk
}

#[derive(Clone, Copy)]
pub struct RayAoS {
    pub ox: f32,
    pub oy: f32,
    pub oz: f32,
    pub dx: f32,
    pub dy: f32,
    pub dz: f32,
}

#[inline(never)]
pub fn rust_ray_sphere_batch(
    rays: &[RayAoS],
    cx: f32,
    cy: f32,
    cz: f32,
    r: f32,
    out_t: &mut [f32],
) -> u64 {
    let n = rays.len().min(out_t.len());
    let neg_r2 = -(r * r);
    let mut hits = 0u64;
    for i in 0..n {
        let ray = rays[i];
        let ocx = ray.ox - cx;
        let ocy = ray.oy - cy;
        let ocz = ray.oz - cz;
        let b = ocx.mul_add(ray.dx, ocy.mul_add(ray.dy, ocz * ray.dz));
        let c = ocx.mul_add(ocx, ocy.mul_add(ocy, ocz.mul_add(ocz, neg_r2)));
        let disc = b.mul_add(b, -c);
        if disc >= 0.0 {
            let s = disc.sqrt();
            let t0 = -b - s;
            let t = if t0 > 0.0 { t0 } else { -b + s };
            if t > 0.0 {
                out_t[i] = t;
                hits += 1;
            } else {
                out_t[i] = -1.0;
            }
        } else {
            out_t[i] = -1.0;
        }
    }
    hits
}

#[inline(never)]
pub fn rust_csv_scan_delims(buf: &[u8], tape: &mut [u32]) -> u64 {
    if buf.len() > tape.len() {
        return 0;
    }
    let mut in_quote = false;
    let mut w = 0usize;
    let mut rows = 0u64;
    for (i, &b) in buf.iter().enumerate() {
        if b == b'"' {
            in_quote = !in_quote;
        } else if !in_quote {
            if b == b',' {
                tape[w] = i as u32;
                w += 1;
            } else if b == b'\n' {
                tape[w] = (i as u32) | 0x8000_0000;
                w += 1;
                rows += 1;
            }
        }
    }
    (rows << 32) | (w as u64)
}

#[inline(never)]
pub fn rust_dex_reflex_batch(
    weights: &[u8; 176],
    scale: f32,
    bias: f32,
    eye: &[f64],
    out_angles: &mut [f32],
    episodes: usize,
) -> u64 {
    let Some(total_eye) = episodes.checked_mul(6) else {
        return 0;
    };
    let Some(total_ticks) = episodes.checked_mul(48) else {
        return 0;
    };
    let Some(total_out) = total_ticks.checked_mul(22) else {
        return 0;
    };
    if total_eye > eye.len() || total_out > out_angles.len() {
        return 0;
    }
    for ep in 0..episodes {
        let base = ep * 6;
        let theta = eye[base + 4].atan2(eye[base + 3]);
        let phase0 = (-15.278875_f64).mul_add(theta, (-139.94_f64).mul_add(eye[base + 2], 18.299));
        for tick in 0..48 {
            let raw = phase0 + (tick as f64);
            let mut wrapped = raw - 48.0 * (raw / 48.0).floor();
            if !(0.0..48.0).contains(&wrapped) {
                wrapped = 0.0;
            }
            let pose = ((wrapped / 6.0).floor() as usize) & 7;
            let row_base = (ep * 48 + tick) * 22;
            for j in 0..22 {
                let q = weights[pose * 22 + j];
                out_angles[row_base + j] = (f32::from(q) + bias) * scale;
            }
        }
    }
    total_out as u64
}

// ============================================================================
// Deterministic Workload Generators
// ============================================================================

fn build_json_payload(target_bytes: usize) -> Vec<u8> {
    let records: &[&[u8]] = &[
        br#"{"id":1048576,"event":"order.fill","symbol":"NOE-USD","side":"buy","price":142.85,"qty":500,"note":"escaped \"quote\" and {braces:[1,2]}","path":"C:\\data\\feeds\\2026","meta":{"venue":"ARCX","maker":true,"flags":[1,0,3]}},"#,
        br#"{"id":1048577,"event":"telemetry.span","service":"edge-router","trace_id":"9f8e7d6c5b4a3210","latency_us":418.75,"ok":true,"tags":["env:prod","region:us-west-2","uri:/v1/items?a=1,b=2"],"err":null},"#,
        br#"{"id":1048578,"event":"chat.message","author":"alice_dev","body":"line1\\nline2\\\"quoted}\\\"end\\\\","reactions":[{"emoji":":rocket:","users":["bob","carol","dave"]},{"emoji":":fire:","users":[]}]},"#,
        br#"{"id":1048579,"event":"metrics.batch","host":"xeon-042","cpu":[0.12,0.45,0.88,0.31],"mem":{"used_mb":16384,"free_mb":49152},"nested":{"a":{"b":{"c":[true,false,null,0,-123.45e6]}}}},"#,
    ];
    let mut out = Vec::with_capacity(target_bytes + 512);
    out.push(b'[');
    let mut idx = 0usize;
    while out.len() + 300 < target_bytes {
        out.extend_from_slice(records[idx % records.len()]);
        idx += 1;
    }
    out.extend_from_slice(br#"{"id":9999999,"final":true,"escaped":"a\\\"b\\"}","arr":[1,2,3]}]"#);
    out
}

fn build_csv_payload(target_bytes: usize) -> Vec<u8> {
    let rows: &[&[u8]] = &[
        b"1001,\"Acme, Inc.\",\"Quote \"\"alpha\"\" ok\",42.75,\"multi\nline,note\",true\n",
        b"1002,NoesisSystems,\"edge-router,us-west-2\",19.50,\"\"\"quoted\"\"\",false\n",
        b"1003,\"Unitree, Dex5-S\",\"\"\"\"\"\",0.014,\"a,b,c\nd,e\",true\n",
        b"1004,TelemetryNode,plain_field_value,998123.25,\"path\\\\keep,comma\",true\n",
    ];
    let mut out = Vec::with_capacity(target_bytes + 256);
    out.extend_from_slice(b"id,org,label,value,notes,active\n");
    let mut idx = 0usize;
    while out.len() + 128 < target_bytes {
        out.extend_from_slice(rows[idx % rows.len()]);
        idx += 1;
    }
    // Deliberately leave an unaligned non-64-multiple tail with quotes & commas
    out.extend_from_slice(b"9999,\"tail, \"\"end\"\"\",ok,1.0,done\n");
    out
}

fn build_lz4_payload(target_bytes: usize) -> Vec<u8> {
    // Mix structured repetitive telemetry with per-record unique sequence counters so the
    // compressor exercises both literal runs and long back-reference matches realistically.
    let mut out = Vec::with_capacity(target_bytes + 256);
    let mut seq = 0u64;
    let mut rng = 0xCAFE_BABE_1234_5678_u64;
    while out.len() < target_bytes {
        let jitter = xorshift64(&mut rng) & 0xFFFF;
        let line = format!(
            "ts={seq:08} host=xeon-042 svc=noesis-router region=us-west-2 latency_us={:04} status=200 payload=\"order.fill symbol=NOE-USD venue=ARCX qty=500\"\n",
            jitter % 9999
        );
        let take = line.len().min(target_bytes - out.len());
        out.extend_from_slice(&line.as_bytes()[..take]);
        seq += 1;
    }
    out
}

// ============================================================================
// Native Execution, Parity Validation & Benchmarking Across All 10 Tasks
// ============================================================================

/// Compiles, verifies 100% parity, and benchmarks a single task natively on the host CPU.
pub fn run_task_benchmark(id: TaskId, quick: bool) -> Result<TaskRunMetrics, String> {
    match id {
        TaskId::JsonParser => bench_json_parser(quick),
        TaskId::SwissTable => bench_swisstable(quick),
        TaskId::Quicksort => bench_quicksort(quick),
        TaskId::Lz4Compress => bench_lz4_compress(quick),
        TaskId::HnswRerank => bench_hnsw_rerank(quick),
        TaskId::BtreeLookup => bench_btree_lookup(quick),
        TaskId::RingBuffer => bench_ringbuffer(quick),
        TaskId::RaySphere => bench_ray_sphere(quick),
        TaskId::CsvScanner => bench_csv_scanner(quick),
        TaskId::DexReflex => bench_dex_reflex(quick),
    }
}

fn bench_json_parser(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_JSON_PARSER, "json_parser")?;
    let fn_index: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64 =
        unsafe { lib.sym("noesis_json_structural_index")? };

    let target_bytes = if quick { 64 * 1024 } else { 4 * 1024 * 1024 };
    let buf = build_json_payload(target_bytes);
    let n = buf.len();
    let mut rust_tape = vec![0u32; n];
    let mut noe_tape = vec![0u32; n];

    let rust_cnt = rust_json_structural_index(&buf, &mut rust_tape);
    let noe_cnt = unsafe { fn_index(buf.as_ptr(), n, noe_tape.as_mut_ptr(), noe_tape.len()) };

    let parity_ok =
        rust_cnt == noe_cnt && rust_tape[..rust_cnt as usize] == noe_tape[..noe_cnt as usize];
    if !parity_ok {
        return Err(format!(
            "json_parser parity mismatch: rust_cnt={rust_cnt} vs noe_cnt={noe_cnt}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (3, 15) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let c = rust_json_structural_index(black_box(&buf), black_box(&mut rust_tape));
            black_box(c);
        },
        || {
            let c = unsafe {
                fn_index(
                    black_box(buf.as_ptr()),
                    black_box(n),
                    black_box(noe_tape.as_mut_ptr()),
                    black_box(noe_tape.len()),
                )
            };
            black_box(c);
        },
    );

    let mb = n as f64 / (1024.0 * 1024.0);
    Ok(TaskRunMetrics {
        task_id: TaskId::JsonParser,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{:.2} MiB nested JSON ({noe_cnt} tokens)", mb),
        parity_ok,
        parity_detail: format!("exact tape parity on all {noe_cnt} structural offsets"),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: mb / (noe_us * 1e-6),
        rust_throughput: mb / (rust_us * 1e-6),
        unit: ThroughputUnit::MBPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_swisstable(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_SWISSTABLE, "swisstable")?;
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
    ) -> u64 = unsafe { lib.sym("noesis_swisstable_insert_batch")? };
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
    ) -> u64 = unsafe { lib.sym("noesis_swisstable_lookup_batch")? };

    let cap = if quick { 4_096 } else { 262_144 };
    let n_entries = cap / 2;
    let n_queries = if quick { 8_192 } else { 524_288 };
    let mut rng = 0x5157_1557_AB1E_2026_u64;

    let mut in_keys = Vec::with_capacity(n_entries);
    let mut in_vals = Vec::with_capacity(n_entries);
    for i in 0..n_entries {
        let k = splitmix64(&mut rng);
        in_keys.push(k);
        in_vals.push((i as u64).wrapping_mul(31).wrapping_add(7));
    }

    let mut queries = Vec::with_capacity(n_queries);
    for _ in 0..n_queries {
        let r = splitmix64(&mut rng);
        if (r & 1) == 0 {
            let idx = ((r >> 1) as usize) % n_entries;
            queries.push(in_keys[idx]);
        } else {
            queries.push(splitmix64(&mut rng) | 1);
        }
    }

    let mut ctrl = vec![0u8; cap];
    let mut tbl_keys = vec![0u64; cap];
    let mut tbl_vals = vec![0u64; cap];
    let noe_ins = unsafe {
        fn_insert(
            ctrl.as_mut_ptr(),
            cap,
            tbl_keys.as_mut_ptr(),
            cap,
            tbl_vals.as_mut_ptr(),
            cap,
            in_keys.as_ptr(),
            n_entries,
            in_vals.as_ptr(),
            n_entries,
        )
    };

    let mut rust_map = HashMap::with_capacity_and_hasher(n_entries, BuildFibHasher);
    for (&k, &v) in in_keys.iter().zip(in_vals.iter()) {
        rust_map.insert(k, v);
    }
    if noe_ins as usize != rust_map.len() {
        return Err(format!(
            "swisstable insert count mismatch: noe={noe_ins} vs rust={}",
            rust_map.len()
        ));
    }

    let mut rust_out = vec![0u64; n_queries];
    let mut noe_out = vec![0u64; n_queries];
    let rust_hits = rust_swisstable_lookup_batch(&rust_map, &queries, &mut rust_out);
    let noe_hits = unsafe {
        fn_lookup(
            ctrl.as_ptr(),
            cap,
            tbl_keys.as_ptr(),
            cap,
            tbl_vals.as_ptr(),
            cap,
            queries.as_ptr(),
            n_queries,
            noe_out.as_mut_ptr(),
            n_queries,
        )
    };

    let parity_ok = rust_hits == noe_hits && rust_out == noe_out;
    if !parity_ok {
        return Err(format!(
            "swisstable lookup parity mismatch: rust_hits={rust_hits} vs noe_hits={noe_hits}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (3, 15) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let h = rust_swisstable_lookup_batch(
                black_box(&rust_map),
                black_box(&queries),
                black_box(&mut rust_out),
            );
            black_box(h);
        },
        || {
            let h = unsafe {
                fn_lookup(
                    black_box(ctrl.as_ptr()),
                    black_box(cap),
                    black_box(tbl_keys.as_ptr()),
                    black_box(cap),
                    black_box(tbl_vals.as_ptr()),
                    black_box(cap),
                    black_box(queries.as_ptr()),
                    black_box(n_queries),
                    black_box(noe_out.as_mut_ptr()),
                    black_box(n_queries),
                )
            };
            black_box(h);
        },
    );

    let mops_denom = n_queries as f64;
    Ok(TaskRunMetrics {
        task_id: TaskId::SwissTable,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{cap} slots (50% load), {n_queries} mixed lookups"),
        parity_ok,
        parity_detail: format!("exact lookup parity ({noe_hits}/{n_queries} hits matched)"),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: mops_denom / noe_us,
        rust_throughput: mops_denom / rust_us,
        unit: ThroughputUnit::MopsPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_quicksort(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_QUICKSORT, "quicksort")?;
    let fn_sort: unsafe extern "C" fn(*mut u64, usize, *mut u8, usize) =
        unsafe { lib.sym("noesis_sort_u64")? };

    let n = if quick { 4_096 } else { 131_072 };
    let mut rng = 0xD1B5_4A32_D192_ED03_u64;
    let template: Vec<u64> = (0..n).map(|_| xorshift64(&mut rng)).collect();

    let mut rust_work = template.clone();
    let mut noe_work = template.clone();
    let mut arena = [0u8; 4096];

    rust_sort_u64(&mut rust_work);
    unsafe {
        fn_sort(noe_work.as_mut_ptr(), n, arena.as_mut_ptr(), arena.len());
    }

    let parity_ok = rust_work == noe_work;
    if !parity_ok {
        return Err("quicksort parity mismatch vs slice::sort_unstable".to_string());
    }

    let (warmup, trials) = if quick { (2, 5) } else { (3, 12) };
    for _ in 0..warmup {
        rust_work.copy_from_slice(&template);
        rust_sort_u64(black_box(&mut rust_work));
        black_box(rust_work[0]);

        noe_work.copy_from_slice(&template);
        unsafe {
            fn_sort(
                black_box(noe_work.as_mut_ptr()),
                black_box(n),
                black_box(arena.as_mut_ptr()),
                black_box(arena.len()),
            );
        }
        black_box(noe_work[0]);
    }

    let mut rust_us = f64::INFINITY;
    let mut noe_us = f64::INFINITY;
    for _ in 0..trials {
        rust_work.copy_from_slice(&template);
        let t0 = Instant::now();
        rust_sort_u64(black_box(&mut rust_work));
        let dt_r = t0.elapsed().as_secs_f64() * 1e6;
        black_box(rust_work[0]);
        if dt_r < rust_us {
            rust_us = dt_r;
        }

        noe_work.copy_from_slice(&template);
        let t1 = Instant::now();
        unsafe {
            fn_sort(
                black_box(noe_work.as_mut_ptr()),
                black_box(n),
                black_box(arena.as_mut_ptr()),
                black_box(arena.len()),
            );
        }
        let dt_n = t1.elapsed().as_secs_f64() * 1e6;
        black_box(noe_work[0]);
        if dt_n < noe_us {
            noe_us = dt_n;
        }
    }
    rust_us = rust_us.max(1e-3);
    noe_us = noe_us.max(1e-3);

    Ok(TaskRunMetrics {
        task_id: TaskId::Quicksort,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{n} uniform random u64 keys"),
        parity_ok,
        parity_detail: format!("bit-exact sorted parity on all {n} u64 elements"),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: n as f64 / noe_us,
        rust_throughput: n as f64 / rust_us,
        unit: ThroughputUnit::MopsPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_lz4_compress(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_LZ4_COMPRESS, "lz4_compress")?;
    let fn_compress: unsafe extern "C" fn(*const u8, usize, *mut u8, usize, *mut u8, usize) -> u64 =
        unsafe { lib.sym("noesis_lz4_block_compress")? };

    let target_bytes = if quick { 32 * 1024 } else { 1024 * 1024 };
    let src = build_lz4_payload(target_bytes);
    let dst_cap = src.len() + (src.len() / 64) + 256;
    let mut rust_dst = vec![0u8; dst_cap];
    let mut noe_dst = vec![0u8; dst_cap];
    let mut arena = vec![0u8; 32 * 1024];

    let rust_len = rust_lz4_block_compress(&src, &mut rust_dst) as usize;
    let noe_len = unsafe {
        fn_compress(
            src.as_ptr(),
            src.len(),
            noe_dst.as_mut_ptr(),
            noe_dst.len(),
            arena.as_mut_ptr(),
            arena.len(),
        )
    } as usize;

    let decoded = rust_lz4_block_decompress(&noe_dst[..noe_len])?;
    let parity_ok =
        rust_len == noe_len && rust_dst[..rust_len] == noe_dst[..noe_len] && decoded == src;
    if !parity_ok {
        return Err(format!(
            "lz4_compress parity mismatch: rust_len={rust_len}, noe_len={noe_len}, roundtrip_eq={}",
            decoded == src
        ));
    }

    let ratio = src.len() as f64 / noe_len.max(1) as f64;
    let (warmup, trials) = if quick { (2, 5) } else { (3, 15) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let n_out = rust_lz4_block_compress(black_box(&src), black_box(&mut rust_dst));
            black_box(n_out);
        },
        || {
            let n_out = unsafe {
                fn_compress(
                    black_box(src.as_ptr()),
                    black_box(src.len()),
                    black_box(noe_dst.as_mut_ptr()),
                    black_box(noe_dst.len()),
                    black_box(arena.as_mut_ptr()),
                    black_box(arena.len()),
                )
            };
            black_box(n_out);
        },
    );

    let mb = src.len() as f64 / (1024.0 * 1024.0);
    Ok(TaskRunMetrics {
        task_id: TaskId::Lz4Compress,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{:.2} MiB telemetry ({ratio:.2}x compression)", mb),
        parity_ok,
        parity_detail: format!(
            "byte-exact stream parity ({noe_len} B) & 100% lossless round-trip decode"
        ),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: mb / (noe_us * 1e-6),
        rust_throughput: mb / (rust_us * 1e-6),
        unit: ThroughputUnit::MBPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_hnsw_rerank(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_HNSW_RERANK, "hnsw_rerank")?;
    let fn_rerank: unsafe extern "C" fn(
        *const f32,
        usize,
        *const u8,
        usize,
        *mut f32,
        usize,
        usize,
        usize,
        f32,
        f32,
    ) = unsafe { lib.sym("noesis_q8_batch_rerank")? };

    let (rows, cols) = if quick {
        (256usize, 64usize)
    } else {
        (4096usize, 256usize)
    };
    let mut rng = 0xA11C_E001_5EED_F00D_u64;
    let query: Vec<f32> = (0..cols)
        .map(|_| (((xorshift64(&mut rng) >> 40) as f32) / 16_777_216.0) - 0.5)
        .collect();
    let q8_bank: Vec<u8> = (0..rows * cols)
        .map(|_| (xorshift64(&mut rng) & 0xFF) as u8)
        .collect();
    let scale = 0.015_625_f32;
    let bias = -128.0_f32;

    let mut rust_scores = vec![0.0_f32; rows];
    let mut noe_scores = vec![0.0_f32; rows];

    rust_q8_batch_rerank(&query, &q8_bank, &mut rust_scores, rows, cols, scale, bias);
    unsafe {
        fn_rerank(
            query.as_ptr(),
            cols,
            q8_bank.as_ptr(),
            q8_bank.len(),
            noe_scores.as_mut_ptr(),
            rows,
            rows,
            cols,
            scale,
            bias,
        );
    }

    let mut max_abs_err = 0.0_f32;
    for (a, b) in rust_scores.iter().zip(noe_scores.iter()) {
        max_abs_err = max_abs_err.max((a - b).abs());
    }
    let parity_ok = max_abs_err < 1e-3;
    if !parity_ok {
        return Err(format!(
            "hnsw_rerank parity mismatch: max_abs_err={max_abs_err}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (4, 25) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            rust_q8_batch_rerank(
                black_box(&query),
                black_box(&q8_bank),
                black_box(&mut rust_scores),
                black_box(rows),
                black_box(cols),
                black_box(scale),
                black_box(bias),
            );
            black_box(rust_scores[0]);
        },
        || {
            unsafe {
                fn_rerank(
                    black_box(query.as_ptr()),
                    black_box(cols),
                    black_box(q8_bank.as_ptr()),
                    black_box(q8_bank.len()),
                    black_box(noe_scores.as_mut_ptr()),
                    black_box(rows),
                    black_box(rows),
                    black_box(cols),
                    black_box(scale),
                    black_box(bias),
                );
            }
            black_box(noe_scores[0]);
        },
    );

    let total_macs = (rows * cols) as f64;
    Ok(TaskRunMetrics {
        task_id: TaskId::HnswRerank,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{rows} × {cols} @Q8 dot products"),
        parity_ok,
        parity_detail: format!("all {rows} scores match (max_abs_err={max_abs_err:.2e})"),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: total_macs / noe_us,
        rust_throughput: total_macs / rust_us,
        unit: ThroughputUnit::MopsPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_btree_lookup(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_BTREE_LOOKUP, "btree_lookup")?;
    let fn_bsearch: unsafe extern "C" fn(*const u64, usize, *const u64, usize) -> u64 =
        unsafe { lib.sym("noesis_branchless_lower_bound_batch")? };

    let (n_keys, n_queries) = if quick {
        (4_096usize, 8_192usize)
    } else {
        (65_536usize, 131_072usize)
    };
    let mut rng = 0xB7EE_100C_9876_5432_u64;
    let sorted_keys: Vec<u64> = (0..n_keys).map(|i| (i as u64) * 17 + 5).collect();
    let max_key = sorted_keys[n_keys - 1] + 64;
    let queries: Vec<u64> = (0..n_queries)
        .map(|_| splitmix64(&mut rng) % max_key)
        .collect();

    let rust_sum = rust_btree_lower_bound_batch(&sorted_keys, &queries);
    let noe_sum = unsafe { fn_bsearch(sorted_keys.as_ptr(), n_keys, queries.as_ptr(), n_queries) };

    let parity_ok = rust_sum == noe_sum;
    if !parity_ok {
        return Err(format!(
            "btree_lookup parity mismatch: rust_sum={rust_sum} vs noe_sum={noe_sum}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (3, 15) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let s = rust_btree_lower_bound_batch(black_box(&sorted_keys), black_box(&queries));
            black_box(s);
        },
        || {
            let s = unsafe {
                fn_bsearch(
                    black_box(sorted_keys.as_ptr()),
                    black_box(n_keys),
                    black_box(queries.as_ptr()),
                    black_box(n_queries),
                )
            };
            black_box(s);
        },
    );

    Ok(TaskRunMetrics {
        task_id: TaskId::BtreeLookup,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{n_keys} sorted keys, {n_queries} lookups"),
        parity_ok,
        parity_detail: format!("exact lower-bound sum parity ({noe_sum})"),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: n_queries as f64 / noe_us,
        rust_throughput: n_queries as f64 / rust_us,
        unit: ThroughputUnit::MopsPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_ringbuffer(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_RINGBUFFER, "ringbuffer")?;
    let fn_ring: unsafe extern "C" fn(
        *mut u64,
        usize,
        *const u64,
        usize,
        *mut u64,
        usize,
        usize,
        usize,
        usize,
    ) -> u64 = unsafe { lib.sym("noesis_ringbuffer_batch_xchg")? };

    let cap = 1024usize;
    let burst = 64usize;
    let init_cursor = 1000usize; // Deliberately wraps across `cap = 1024` on the very first burst!
    let n_msgs = if quick { 16_384usize } else { 1_048_576usize };
    let mut rng = 0x595C_0000_7777_8888_u64;
    let in_msgs: Vec<u64> = (0..n_msgs).map(|_| xorshift64(&mut rng)).collect();

    let mut rust_ring = vec![0u64; cap];
    let mut noe_ring = vec![0u64; cap];
    let mut rust_out = vec![0u64; n_msgs];
    let mut noe_out = vec![0u64; n_msgs];

    let rust_chk = rust_ringbuffer_batch_xchg(
        &mut rust_ring,
        &in_msgs,
        &mut rust_out,
        init_cursor,
        init_cursor,
        burst,
    );
    let noe_chk = unsafe {
        fn_ring(
            noe_ring.as_mut_ptr(),
            cap,
            in_msgs.as_ptr(),
            n_msgs,
            noe_out.as_mut_ptr(),
            n_msgs,
            init_cursor,
            init_cursor,
            burst,
        )
    };

    let parity_ok = rust_chk == noe_chk && rust_out == noe_out && noe_out == in_msgs;
    if !parity_ok {
        return Err(format!(
            "ringbuffer parity mismatch: rust_chk={rust_chk:#x} vs noe_chk={noe_chk:#x}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (3, 20) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let c = rust_ringbuffer_batch_xchg(
                black_box(&mut rust_ring),
                black_box(&in_msgs),
                black_box(&mut rust_out),
                black_box(init_cursor),
                black_box(init_cursor),
                black_box(burst),
            );
            black_box(c);
        },
        || {
            let c = unsafe {
                fn_ring(
                    black_box(noe_ring.as_mut_ptr()),
                    black_box(cap),
                    black_box(in_msgs.as_ptr()),
                    black_box(n_msgs),
                    black_box(noe_out.as_mut_ptr()),
                    black_box(n_msgs),
                    black_box(init_cursor),
                    black_box(init_cursor),
                    black_box(burst),
                )
            };
            black_box(c);
        },
    );

    Ok(TaskRunMetrics {
        task_id: TaskId::RingBuffer,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{n_msgs} msgs (cap={cap}, burst={burst})"),
        parity_ok,
        parity_detail: format!("exact FIFO & checksum parity ({noe_chk:#018x})"),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: n_msgs as f64 / noe_us,
        rust_throughput: n_msgs as f64 / rust_us,
        unit: ThroughputUnit::MopsPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_ray_sphere(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_RAY_SPHERE, "ray_sphere")?;
    let fn_ray: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        usize,
        f32,
        f32,
        f32,
        f32,
        *mut f32,
        usize,
    ) -> u64 = unsafe { lib.sym("noesis_ray_sphere_batch")? };

    let n = if quick { 16_384usize } else { 1_048_576usize };
    let mut rng = 0x3D6F_AA55_9911_2233_u64;
    let mut ox = Vec::with_capacity(n);
    let mut oy = Vec::with_capacity(n);
    let mut oz = Vec::with_capacity(n);
    let mut dx = Vec::with_capacity(n);
    let mut dy = Vec::with_capacity(n);
    let mut dz = Vec::with_capacity(n);
    let mut aos = Vec::with_capacity(n);

    for _ in 0..n {
        let u = (((xorshift64(&mut rng) >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0;
        let v = (((xorshift64(&mut rng) >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0;
        let rox = u * 0.5;
        let roy = v * 0.5;
        let roz = 0.0_f32;
        let raw_dx = u * 0.75;
        let raw_dy = v * 0.75;
        let raw_dz = 1.0_f32;
        let inv_len = 1.0_f32 / (raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz).sqrt();
        let ndx = raw_dx * inv_len;
        let ndy = raw_dy * inv_len;
        let ndz = raw_dz * inv_len;
        ox.push(rox);
        oy.push(roy);
        oz.push(roz);
        dx.push(ndx);
        dy.push(ndy);
        dz.push(ndz);
        aos.push(RayAoS {
            ox: rox,
            oy: roy,
            oz: roz,
            dx: ndx,
            dy: ndy,
            dz: ndz,
        });
    }

    let (cx, cy, cz, r) = (0.0_f32, 0.0_f32, 5.0_f32, 2.25_f32);
    let mut rust_t = vec![0.0_f32; n];
    let mut noe_t = vec![0.0_f32; n];

    let rust_hits = rust_ray_sphere_batch(&aos, cx, cy, cz, r, &mut rust_t);
    let noe_hits = unsafe {
        fn_ray(
            ox.as_ptr(),
            oy.as_ptr(),
            oz.as_ptr(),
            dx.as_ptr(),
            dy.as_ptr(),
            dz.as_ptr(),
            n,
            cx,
            cy,
            cz,
            r,
            noe_t.as_mut_ptr(),
            n,
        )
    };

    let mut max_abs_err = 0.0_f32;
    for (a, b) in rust_t.iter().zip(noe_t.iter()) {
        max_abs_err = max_abs_err.max((a - b).abs());
    }
    let parity_ok = rust_hits == noe_hits && max_abs_err < 1e-4;
    if !parity_ok {
        return Err(format!(
            "ray_sphere parity mismatch: rust_hits={rust_hits} vs noe_hits={noe_hits}, max_abs_err={max_abs_err}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (4, 25) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let h = rust_ray_sphere_batch(
                black_box(&aos),
                black_box(cx),
                black_box(cy),
                black_box(cz),
                black_box(r),
                black_box(&mut rust_t),
            );
            black_box(h);
        },
        || {
            let h = unsafe {
                fn_ray(
                    black_box(ox.as_ptr()),
                    black_box(oy.as_ptr()),
                    black_box(oz.as_ptr()),
                    black_box(dx.as_ptr()),
                    black_box(dy.as_ptr()),
                    black_box(dz.as_ptr()),
                    black_box(n),
                    black_box(cx),
                    black_box(cy),
                    black_box(cz),
                    black_box(r),
                    black_box(noe_t.as_mut_ptr()),
                    black_box(n),
                )
            };
            black_box(h);
        },
    );

    Ok(TaskRunMetrics {
        task_id: TaskId::RaySphere,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{n} rays ({noe_hits} sphere hits)"),
        parity_ok,
        parity_detail: format!(
            "exact hit count ({noe_hits}) & distance parity (max_abs_err={max_abs_err:.2e})"
        ),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: n as f64 / noe_us,
        rust_throughput: n as f64 / rust_us,
        unit: ThroughputUnit::MopsPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_csv_scanner(quick: bool) -> Result<TaskRunMetrics, String> {
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_CSV_SCANNER, "csv_scanner")?;
    let fn_csv: unsafe extern "C" fn(*const u8, usize, *mut u32, usize) -> u64 =
        unsafe { lib.sym("noesis_csv_scan_delims")? };

    let target_bytes = if quick { 64 * 1024 } else { 4 * 1024 * 1024 };
    let buf = build_csv_payload(target_bytes);
    let n = buf.len();
    let mut rust_tape = vec![0u32; n];
    let mut noe_tape = vec![0u32; n];

    let rust_ret = rust_csv_scan_delims(&buf, &mut rust_tape);
    let noe_ret = unsafe { fn_csv(buf.as_ptr(), n, noe_tape.as_mut_ptr(), n) };

    let total_delims = (noe_ret & 0xFFFF_FFFF) as usize;
    let total_rows = noe_ret >> 32;
    let parity_ok = rust_ret == noe_ret && rust_tape[..total_delims] == noe_tape[..total_delims];
    if !parity_ok {
        return Err(format!(
            "csv_scanner parity mismatch: rust_ret={rust_ret:#x} vs noe_ret={noe_ret:#x}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (3, 15) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let r = rust_csv_scan_delims(black_box(&buf), black_box(&mut rust_tape));
            black_box(r);
        },
        || {
            let r = unsafe {
                fn_csv(
                    black_box(buf.as_ptr()),
                    black_box(n),
                    black_box(noe_tape.as_mut_ptr()),
                    black_box(n),
                )
            };
            black_box(r);
        },
    );

    let mb = n as f64 / (1024.0 * 1024.0);
    Ok(TaskRunMetrics {
        task_id: TaskId::CsvScanner,
        backend: "Direct LLVM 18 IR (-O3 -march=native)",
        workload_desc: format!("{:.2} MiB RFC 4180 CSV ({total_rows} rows)", mb),
        parity_ok,
        parity_detail: format!("exact tape parity ({total_rows} rows, {total_delims} delimiters)"),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: None,
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: mb / (noe_us * 1e-6),
        rust_throughput: mb / (rust_us * 1e-6),
        unit: ThroughputUnit::MBPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}

fn bench_dex_reflex(quick: bool) -> Result<TaskRunMetrics, String> {
    // 1. Decode exact Unitree DEX5-S @Q8 cell from `examples/dex_pen_spin.noe`
    let n1_mod = parse_noe(NOESIS_N1_DEX_PEN_SPIN).map_err(|e| format!("parse N1 dex: {e}"))?;
    let cell = n1_mod.cell(0).ok_or("dex_pen_spin.noe missing ~0 cell")?;
    let weights_arr: [u8; 176] = cell
        .weights
        .as_slice()
        .try_into()
        .map_err(|_| "expected 8x22 = 176 @Q8 weights".to_string())?;
    let scale = cell.scale as f32;
    let bias = cell.bias as f32;

    // 2. Compile via BOTH Tier-2 Direct LLVM 18 IR AND Tier-1 pure-Rust JitModule!
    let lib = LoadedLlvmLib::compile(NOESIS_SRC_DEX_REFLEX, "dex_reflex")?;
    let fn_dex: unsafe extern "C" fn(*const f64, usize, *mut f32, usize, usize) -> u64 =
        unsafe { lib.sym("noesis_dex_reflex_batch")? };
    let jit = JitModule::compile_source(NOESIS_SRC_DEX_REFLEX)
        .map_err(|e| format!("JIT compile dex_reflex: {e}"))?;
    let jit_us = jit.compile_time_us();

    // 3. Deterministic Unitree pen-drop sensor observations
    let episodes = if quick { 64usize } else { 2048usize };
    let mut state = 0x5EED_2026_1229_u64;
    let mut next_u01 = || -> f64 {
        let v = xorshift64(&mut state);
        ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut eye = Vec::with_capacity(episodes * 6);
    for _ in 0..episodes {
        let x = (next_u01() - 0.5) * 0.03;
        let y = (next_u01() - 0.5) * 0.03;
        let z = 0.35 + next_u01() * 0.30;
        let yaw = (next_u01() * 2.0 - 1.0) * std::f64::consts::PI;
        let pitch = (next_u01() * 2.0 - 1.0) * 10.0_f64.to_radians();
        eye.push(0.25 * (4.0 * x).tanh());
        eye.push(0.25 * (4.0 * y).tanh());
        eye.push(0.25 * (4.0 * z).tanh());
        eye.push(pitch.cos() * yaw.cos());
        eye.push(pitch.cos() * yaw.sin());
        eye.push(pitch.sin());
    }

    let total_out = episodes * 48 * 22;
    let mut rust_out = vec![0.0_f32; total_out];
    let mut llvm_out = vec![0.0_f32; total_out];
    let mut jit_out = vec![0.0_f32; 48 * 22];

    let rust_cnt = rust_dex_reflex_batch(&weights_arr, scale, bias, &eye, &mut rust_out, episodes);
    let llvm_cnt = unsafe {
        fn_dex(
            eye.as_ptr(),
            eye.len(),
            llvm_out.as_mut_ptr(),
            total_out,
            episodes,
        )
    };

    // Cross-validate episode 0 through Tier-1 JitModule AND `!N1` NirInterp!
    jit.call_u64(
        "dex_reflex_batch",
        &[
            JitArg::ro_slice(&eye[..6]),
            JitArg::mut_slice(&mut jit_out),
            JitArg::Usize(1),
        ],
    )
    .map_err(|e| format!("JIT call dex_reflex_batch: {e}"))?;

    let n1_nir = lower_n1_module(&n1_mod).map_err(|e| format!("lower_n1 dex: {e}"))?;
    let interp = NirInterp::default();
    let n1_val = interp
        .eval_reflex(&n1_nir, &eye[..6])
        .map_err(|e| format!("NirInterp dex: {e}"))?;
    let n1_seq = n1_val
        .as_seq()
        .ok_or("expected 48x22 sequence from !N1 NirInterp")?;

    let mut max_llvm_err = 0.0_f32;
    for (a, b) in rust_out.iter().zip(llvm_out.iter()) {
        max_llvm_err = max_llvm_err.max((a - b).abs());
    }
    let mut max_jit_err = 0.0_f32;
    for (a, b) in rust_out[..1056].iter().zip(jit_out.iter()) {
        max_jit_err = max_jit_err.max((a - b).abs());
    }
    let mut max_n1_err = 0.0_f64;
    for (tick, row) in n1_seq.iter().enumerate() {
        for (j, &ang) in row.iter().enumerate() {
            let diff = (ang - f64::from(llvm_out[tick * 22 + j])).abs();
            if diff > max_n1_err {
                max_n1_err = diff;
            }
        }
    }

    let parity_ok =
        rust_cnt == llvm_cnt && max_llvm_err < 1e-5 && max_jit_err < 1e-5 && max_n1_err < 1e-5;
    if !parity_ok {
        return Err(format!(
            "dex_reflex parity mismatch: llvm_err={max_llvm_err}, jit_err={max_jit_err}, n1_err={max_n1_err}"
        ));
    }

    let (warmup, trials) = if quick { (2, 5) } else { (4, 25) };
    let (rust_us, noe_us) = measure_interleaved_min_us(
        warmup,
        trials,
        || {
            let c = rust_dex_reflex_batch(
                black_box(&weights_arr),
                black_box(scale),
                black_box(bias),
                black_box(&eye),
                black_box(&mut rust_out),
                black_box(episodes),
            );
            black_box(c);
        },
        || {
            let c = unsafe {
                fn_dex(
                    black_box(eye.as_ptr()),
                    black_box(eye.len()),
                    black_box(llvm_out.as_mut_ptr()),
                    black_box(total_out),
                    black_box(episodes),
                )
            };
            black_box(c);
        },
    );

    Ok(TaskRunMetrics {
        task_id: TaskId::DexReflex,
        backend: "Direct LLVM 18 IR + Tier-1 JIT + NirInterp",
        workload_desc: format!("{episodes} episodes × 48×22 joint commands ({total_out} cmds)"),
        parity_ok,
        parity_detail: format!(
            "4-way parity LLVM/JIT/NirInterp/Rust (max_err={max_n1_err:.2e} rad, JIT={jit_us}µs)"
        ),
        llvm_compile_ms: lib.compile_ms,
        jit_compile_us: Some(jit_us),
        noesis_min_us: noe_us,
        rust_min_us: rust_us,
        noesis_throughput: total_out as f64 / noe_us,
        rust_throughput: total_out as f64 / rust_us,
        unit: ThroughputUnit::MopsPerSec,
        speedup_vs_rust: rust_us / noe_us,
        so_bytes: lib.output.output_bytes,
        narrow_simd_loops: lib.output.narrow_simd_loops_emitted,
    })
}
