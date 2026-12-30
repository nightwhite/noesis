//! Deterministic Structure-Aware `.noe` (`!N2` & `!N1`) Program Fuzzer & Adversarial Mutator.
//!
//! Uses a zero-dependency `SplitMix64` PRNG to synthesize:
//! 1. **Valid, bounds-proven `!N2` programs** across 10 structural families:
//!    - `ScalarArithBitwise`: arithmetic, safe div/rem, masked shifts, bit-ops (`rotl`, `rotr`,
//!      `add_sat`, `sub_sat`, `mul_hi`, `popcnt`, `clz`, `ctz`, `bswap`, `bitrev`), casts,
//!      comparisons, `sel`, `if_cond`/`else_br`, and E-Graph algebraic identity triggers.
//!    - `ForRangeSliceLoop`: `ro<T>` / `mut<T>` slices, `min` / `guard <=` bounds proofs,
//!      `for_range` / `par_for`, affine offset indexing, and 2D strided tile indexing via `mul_checked`.
//!    - `WhileLtLoop`: imperative `while_lt` loops with Octagon loop-invariant widening,
//!      `break_loop`, and `continue_loop`.
//!    - `ReduceKernel`: `reduce_add`, `reduce_max`, `reduce_min`, `reduce_xor` over slices.
//!    - `ArenaAndSplitMut`: linear bump `arena_alloc [align(N)]` + disjoint `split_mut` partitioning.
//!    - `ResAlgebraic`: `res<T, E>` algebraic returns with `ok`, `err`, `try_ret`, `is_ok`,
//!      `unwrap_ok`, `unwrap_err`.
//!    - `OwnLinearHeap`: move-only `own_alloc`, `own_mut`, `own_move`, `own_ro`, `own_free`.
//!    - `ContractsRequiresEnsures`: interprocedural `requires <=` / `requires <` / `requires pow2`
//!      and `ensures <=` / `ensures <` contracts across helper + caller functions.
//!    - `PortableSimdVec`: `vec<T, L>` (`v_splat`, `v_load`, `v_store`, `v_add`/`v_sub`/`v_mul`,
//!      `v_fma`, `v_cmp_*`, `v_select`, `v_hadd`/`v_hmax`/`v_hmin`, `v_extract`, plus scalar tail).
//!    - `SelfHostSubset`: diverse programs strictly within Stage-2 `selfhost/noesisc.noe` support.
//! 2. **Adversarial mutated `!N2` programs** across 12 distinct soundness attack classes —
//!    every mutant parses cleanly via `parse_sys_noe` and MUST be rejected by `verify_sys_module`.
//! 3. **Valid `!N1` scalar reflex capsules** exercising prefix Polish SSA trees, `?`, `K`,
//!    unary/binary math ops, and E-Graph algebraic identities for 4-way bit-exact parity.

use crate::model_fuzz::differential::FuzzArg;

/// Deterministic, fast, zero-dependency `SplitMix64` PRNG for reproducible fuzzing.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() % (bound as u64)) as usize
        }
    }

    #[inline]
    pub fn gen_range_i64(&mut self, lo: i64, hi_exclusive: i64) -> i64 {
        if hi_exclusive <= lo {
            return lo;
        }
        let span = (hi_exclusive as i128 - lo as i128) as u64;
        lo.wrapping_add((self.next_u64() % span) as i64)
    }

    #[inline]
    pub fn gen_bool(&mut self, num: u64, den: u64) -> bool {
        if den == 0 {
            return false;
        }
        (self.next_u64() % den) < num
    }

    #[inline]
    pub fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        let idx = self.next_usize(items.len());
        &items[idx]
    }
}

/// Structural family of a synthesized valid `!N2` systems program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum N2ProgramKind {
    ScalarArithBitwise,
    ForRangeSliceLoop,
    WhileLtLoop,
    ReduceKernel,
    ArenaAndSplitMut,
    ResAlgebraic,
    OwnLinearHeap,
    ContractsRequiresEnsures,
    PortableSimdVec,
    SelfHostSubset,
}

impl N2ProgramKind {
    pub const ALL: &'static [Self] = &[
        Self::ScalarArithBitwise,
        Self::ForRangeSliceLoop,
        Self::WhileLtLoop,
        Self::ReduceKernel,
        Self::ArenaAndSplitMut,
        Self::ResAlgebraic,
        Self::OwnLinearHeap,
        Self::ContractsRequiresEnsures,
        Self::PortableSimdVec,
        Self::SelfHostSubset,
    ];
}

/// A synthesized, provably valid `!N2` program paired with concrete execution test vectors.
#[derive(Debug, Clone)]
pub struct GeneratedN2Program {
    pub seed: u64,
    pub kind: N2ProgramKind,
    pub entry_fn: String,
    pub source: String,
    pub test_inputs: Vec<Vec<FuzzArg>>,
    /// True if all opcodes and types are inside Stage-2 `selfhost/noesisc.noe`'s supported subset.
    pub selfhost_compatible: bool,
    /// True if safe for strict C11 `-fsanitize=address,undefined` (no signed-int C UB).
    pub asan_ubsan_clean: bool,
    /// `None` => exact bit equality; `Some(eps)` => floating-point epsilon tolerance.
    pub float_tolerance: Option<f64>,
}

/// Attack vector class for an adversarial mutated `!N2` program that MUST be rejected by the prover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdversarialMutation {
    RemoveGuard,
    OffByOneIndex,
    MutSliceAliasCall,
    ReadOnlySliceStore,
    OwnLeak,
    OwnDoubleFree,
    OwnUseAfterFree,
    ContractRequiresViolation,
    ContractEnsuresViolation,
    InvalidBitmaskNonPow2,
    SplitMutUseAfterConsume,
    SimdOverrunLoadStore,
}

impl AdversarialMutation {
    pub const ALL: &'static [Self] = &[
        Self::RemoveGuard,
        Self::OffByOneIndex,
        Self::MutSliceAliasCall,
        Self::ReadOnlySliceStore,
        Self::OwnLeak,
        Self::OwnDoubleFree,
        Self::OwnUseAfterFree,
        Self::ContractRequiresViolation,
        Self::ContractEnsuresViolation,
        Self::InvalidBitmaskNonPow2,
        Self::SplitMutUseAfterConsume,
        Self::SimdOverrunLoadStore,
    ];
}

/// A syntactically valid but semantically unsound `!N2` mutant that `verify_sys_module` MUST reject.
#[derive(Debug, Clone)]
pub struct AdversarialMutant {
    pub seed: u64,
    pub mutation: AdversarialMutation,
    pub description: String,
    pub source: String,
}

/// A synthesized valid `!N1` scalar reflex capsule with concrete `f64` input vectors.
#[derive(Debug, Clone)]
pub struct GeneratedN1Program {
    pub seed: u64,
    pub in_arity: u16,
    pub source: String,
    pub test_inputs: Vec<Vec<f64>>,
}

/// Structure-aware deterministic `.noe` generator for valid `!N2`, adversarial `!N2`, and `!N1`.
#[derive(Debug, Clone)]
pub struct ProgramGenerator {
    rng: SplitMix64,
    counter: usize,
}

impl ProgramGenerator {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            counter: 0,
        }
    }

    /// Generates one valid `!N2` program of the requested [`N2ProgramKind`].
    pub fn generate_n2_of_kind(&mut self, kind: N2ProgramKind) -> GeneratedN2Program {
        let id = self.counter;
        self.counter += 1;
        let prog_seed = self.rng.next_u64();
        let mut r = SplitMix64::new(prog_seed);
        match kind {
            N2ProgramKind::ScalarArithBitwise => gen_scalar_arith_bitwise(&mut r, prog_seed, id),
            N2ProgramKind::ForRangeSliceLoop => gen_for_range_slice_loop(&mut r, prog_seed, id),
            N2ProgramKind::WhileLtLoop => gen_while_lt_loop(&mut r, prog_seed, id),
            N2ProgramKind::ReduceKernel => gen_reduce_kernel(&mut r, prog_seed, id),
            N2ProgramKind::ArenaAndSplitMut => gen_arena_and_split_mut(&mut r, prog_seed, id),
            N2ProgramKind::ResAlgebraic => gen_res_algebraic(&mut r, prog_seed, id),
            N2ProgramKind::OwnLinearHeap => gen_own_linear_heap(&mut r, prog_seed, id),
            N2ProgramKind::ContractsRequiresEnsures => gen_contracts(&mut r, prog_seed, id),
            N2ProgramKind::PortableSimdVec => gen_portable_simd(&mut r, prog_seed, id),
            N2ProgramKind::SelfHostSubset => gen_selfhost_subset(&mut r, prog_seed, id),
        }
    }

    /// Generates `count` diverse valid `!N2` programs cycling evenly across all 10 families.
    pub fn generate_n2_batch(&mut self, count: usize) -> Vec<GeneratedN2Program> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let kind = N2ProgramKind::ALL[i % N2ProgramKind::ALL.len()];
            out.push(self.generate_n2_of_kind(kind));
        }
        out
    }

    /// Generates `count` valid `!N2` programs strictly in the Stage-2 `selfhost/noesisc.noe` subset.
    pub fn generate_selfhost_batch(&mut self, count: usize) -> Vec<GeneratedN2Program> {
        (0..count)
            .map(|_| self.generate_n2_of_kind(N2ProgramKind::SelfHostSubset))
            .collect()
    }

    /// Generates one adversarial mutated `!N2` program for the requested [`AdversarialMutation`].
    pub fn generate_adversarial(&mut self, mutation: AdversarialMutation) -> AdversarialMutant {
        let id = self.counter;
        self.counter += 1;
        let prog_seed = self.rng.next_u64();
        let mut r = SplitMix64::new(prog_seed);
        gen_adversarial_mutant(&mut r, prog_seed, id, mutation)
    }

    /// Generates `count` adversarial mutants cycling evenly across all 12 attack classes.
    pub fn generate_adversarial_batch(&mut self, count: usize) -> Vec<AdversarialMutant> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut_kind = AdversarialMutation::ALL[i % AdversarialMutation::ALL.len()];
            out.push(self.generate_adversarial(mut_kind));
        }
        out
    }

    /// Generates one valid `!N1` scalar reflex capsule and concrete `f64` input vectors.
    pub fn generate_n1(&mut self) -> GeneratedN1Program {
        let prog_seed = self.rng.next_u64();
        let mut r = SplitMix64::new(prog_seed);
        gen_n1_capsule(&mut r, prog_seed)
    }

    /// Generates `count` valid `!N1` scalar reflex capsules.
    pub fn generate_n1_batch(&mut self, count: usize) -> Vec<GeneratedN1Program> {
        (0..count).map(|_| self.generate_n1()).collect()
    }
}

// ============================================================================
// Valid !N2 Program Family Generators
// ============================================================================

fn gen_scalar_arith_bitwise(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let variant = rng.next_usize(3);
    let fname = format!("fuzz_scalar_{id}");
    match variant {
        // Unsigned u64 full-spectrum ALU + bit ops + E-Graph identities + conditional branch
        0 => {
            let mut s = String::new();
            s.push_str(&format!("!N2\nfn {fname} %0:u64 %1:u64 -> u64\n"));
            let mut next_reg = 2u32;
            let mut pool = vec![0u32, 1u32];

            // Inject E-Graph algebraic identity chain first (exercises saturation + CSE!)
            let r_add0 = next_reg;
            next_reg += 1;
            let r_mul1 = next_reg;
            next_reg += 1;
            let r_mul8 = next_reg;
            next_reg += 1;
            let r_xx = next_reg;
            next_reg += 1;
            s.push_str(&format!("  %{r_add0}:u64 = add %0 0\n"));
            s.push_str(&format!("  %{r_mul1}:u64 = mul %{r_add0} 1\n"));
            s.push_str(&format!("  %{r_mul8}:u64 = mul %{r_mul1} 8\n"));
            s.push_str(&format!("  %{r_xx}:u64 = xor %1 %1\n"));
            pool.push(r_mul8);
            pool.push(r_xx);

            let bin_ops = [
                "add", "sub", "mul", "div", "rem", "min", "max", "and", "or", "xor", "shl", "shr",
                "rotl", "rotr", "add_sat", "sub_sat", "mul_hi",
            ];
            let un_ops = ["not", "popcnt", "clz", "ctz", "bswap", "bitrev"];
            let steps = 5 + rng.next_usize(6);
            for _ in 0..steps {
                let dst = next_reg;
                next_reg += 1;
                if rng.gen_bool(3, 4) {
                    let op = *rng.choose(&bin_ops);
                    let a = *rng.choose(&pool);
                    let b = *rng.choose(&pool);
                    if rng.gen_bool(1, 3) {
                        let imm = (rng.next_u64() % 97) + 1;
                        s.push_str(&format!("  %{dst}:u64 = {op} %{a} {imm}\n"));
                    } else {
                        s.push_str(&format!("  %{dst}:u64 = {op} %{a} %{b}\n"));
                    }
                } else {
                    let op = *rng.choose(&un_ops);
                    let a = *rng.choose(&pool);
                    s.push_str(&format!("  %{dst}:u64 = {op} %{a}\n"));
                }
                pool.push(dst);
            }

            let cmp_ops = ["eq", "ne", "lt", "le", "gt", "ge"];
            let cmp = *rng.choose(&cmp_ops);
            let ca = *rng.choose(&pool);
            let cb = *rng.choose(&pool);
            let r_cond = next_reg;
            next_reg += 1;
            let r_not1 = next_reg;
            next_reg += 1;
            let r_not2 = next_reg;
            next_reg += 1;
            let r_sel = next_reg;
            next_reg += 1;
            let r_acc = next_reg;
            next_reg += 1;
            let r_then = next_reg;
            next_reg += 1;
            let r_else = next_reg;
            let last_a = pool[pool.len() - 1];
            let last_b = pool[pool.len() - 2];
            s.push_str(&format!("  %{r_cond}:bool = {cmp} %{ca} %{cb}\n"));
            s.push_str(&format!("  %{r_not1}:bool = not %{r_cond}\n"));
            s.push_str(&format!("  %{r_not2}:bool = not %{r_not1}\n"));
            s.push_str(&format!(
                "  %{r_sel}:u64 = sel %{r_not2} %{last_a} %{last_b}\n"
            ));
            s.push_str(&format!("  var %{r_acc}:u64 = %{r_sel}\n"));
            s.push_str(&format!("  if_cond %{r_cond}\n"));
            s.push_str(&format!("    %{r_then}:u64 = add %{r_acc} 17\n"));
            s.push_str(&format!("    set %{r_acc} = %{r_then}\n"));
            s.push_str("  else_br\n");
            s.push_str(&format!("    %{r_else}:u64 = xor %{r_acc} 255\n"));
            s.push_str(&format!("    set %{r_acc} = %{r_else}\n"));
            s.push_str("  end\n");
            s.push_str(&format!("  ret %{r_acc}\nend\n"));

            let test_inputs = vec![
                vec![FuzzArg::U64(0), FuzzArg::U64(0)],
                vec![FuzzArg::U64(1), FuzzArg::U64(64)],
                vec![
                    FuzzArg::U64(rng.next_u64() % 10_000),
                    FuzzArg::U64((rng.next_u64() % 128) + 1),
                ],
                vec![FuzzArg::U64(u64::MAX), FuzzArg::U64(3)],
            ];

            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ScalarArithBitwise,
                entry_fn: fname,
                source: s,
                test_inputs,
                selfhost_compatible: false,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // Signed i64 arithmetic + safe div/rem + casts + abs/neg + sel
        1 => {
            let mut s = String::new();
            s.push_str(&format!("!N2\nfn {fname} %0:i64 %1:i64 -> i64\n"));
            let mut next_reg = 2u32;
            let mut pool = vec![0u32, 1u32];

            let bin_ops = [
                "add", "sub", "mul", "div", "rem", "min", "max", "and", "or", "xor", "add_sat",
                "sub_sat",
            ];
            let steps = 5 + rng.next_usize(5);
            for _ in 0..steps {
                let dst = next_reg;
                next_reg += 1;
                if rng.gen_bool(4, 5) {
                    let op = *rng.choose(&bin_ops);
                    let a = *rng.choose(&pool);
                    let b = *rng.choose(&pool);
                    s.push_str(&format!("  %{dst}:i64 = {op} %{a} %{b}\n"));
                } else {
                    let a = *rng.choose(&pool);
                    let op = *rng.choose(&["neg", "abs", "not"]);
                    s.push_str(&format!("  %{dst}:i64 = {op} %{a}\n"));
                }
                pool.push(dst);
            }

            // Narrowing & widening cast roundtrip `i64 -> i32 -> u32 -> i64`
            let r_i32 = next_reg;
            next_reg += 1;
            let r_u32 = next_reg;
            next_reg += 1;
            let r_back = next_reg;
            next_reg += 1;
            let r_cmp = next_reg;
            next_reg += 1;
            let r_out = next_reg;
            let top = *pool.last().unwrap();
            s.push_str(&format!("  %{r_i32}:i32 = cast i32 %{top}\n"));
            s.push_str(&format!("  %{r_u32}:u32 = cast u32 %{r_i32}\n"));
            s.push_str(&format!("  %{r_back}:i64 = cast i64 %{r_u32}\n"));
            s.push_str(&format!("  %{r_cmp}:bool = lt %0 %1\n"));
            s.push_str(&format!("  %{r_out}:i64 = sel %{r_cmp} %{r_back} %{top}\n"));
            s.push_str(&format!("  ret %{r_out}\nend\n"));

            let test_inputs = vec![
                vec![FuzzArg::I64(0), FuzzArg::I64(0)],
                vec![FuzzArg::I64(-42), FuzzArg::I64(7)],
                vec![
                    FuzzArg::I64(rng.gen_range_i64(-50, 50)),
                    FuzzArg::I64(rng.gen_range_i64(-20, 20)),
                ],
                vec![FuzzArg::I64(13), FuzzArg::I64(-1)],
            ];

            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ScalarArithBitwise,
                entry_fn: fname,
                source: s,
                test_inputs,
                selfhost_compatible: false,
                // Signed mul/add/sub can wrap on arbitrary chains; keep C11 UBSan flag false here
                asan_ubsan_clean: false,
                float_tolerance: None,
            }
        }
        // Mixed u32 + shifts + rotates + mul_hi + popcnt
        _ => {
            let mut s = String::new();
            s.push_str(&format!("!N2\nfn {fname} %0:u32 %1:u32 -> u32\n"));
            let mut next_reg = 2u32;
            let mut pool = vec![0u32, 1u32];
            let ops = [
                "add", "sub", "mul", "div", "rem", "and", "or", "xor", "shl", "shr", "rotl",
                "rotr", "mul_hi", "min", "max",
            ];
            for _ in 0..(4 + rng.next_usize(5)) {
                let dst = next_reg;
                next_reg += 1;
                let op = *rng.choose(&ops);
                let a = *rng.choose(&pool);
                let b = *rng.choose(&pool);
                s.push_str(&format!("  %{dst}:u32 = {op} %{a} %{b}\n"));
                pool.push(dst);
            }
            let r_p = next_reg;
            next_reg += 1;
            let r_c = next_reg;
            next_reg += 1;
            let r_f = next_reg;
            let top = *pool.last().unwrap();
            s.push_str(&format!("  %{r_p}:u32 = popcnt %{top}\n"));
            s.push_str(&format!("  %{r_c}:u32 = clz %0\n"));
            s.push_str(&format!("  %{r_f}:u32 = add %{r_p} %{r_c}\n"));
            s.push_str(&format!("  ret %{r_f}\nend\n"));

            let test_inputs = vec![
                vec![FuzzArg::U32(0), FuzzArg::U32(0)],
                vec![FuzzArg::U32(0xDEAD_BEEF), FuzzArg::U32(19)],
                vec![
                    FuzzArg::U32(rng.next_u32() % 5000),
                    FuzzArg::U32((rng.next_u32() % 37) + 1),
                ],
            ];

            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ScalarArithBitwise,
                entry_fn: fname,
                source: s,
                test_inputs,
                selfhost_compatible: false,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
    }
}

fn gen_for_range_slice_loop(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let fname = format!("fuzz_for_{id}");
    match rng.next_usize(3) {
        // 1D min-length proven ro<u64> + mut<u64> loop with random ALU + conditional store
        0 => {
            let use_par = rng.gen_bool(1, 2);
            let kw = if use_par { "par_for" } else { "for_range" };
            let k1 = (rng.next_u64() % 13) + 1;
            let k2 = rng.next_u64() % 29;
            let op = *rng.choose(&["add", "xor", "mul", "max", "min"]);
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:mut<u64> -> u64\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  var %5:u64 = {k2}\n\
  {kw} %6 0 %4\n\
    %7:u64 = ld %0 %6\n\
    %8:u64 = mul %7 {k1}\n\
    %9:u64 = {op} %8 {k2}\n\
    st %1 %6 %9\n\
    %10:u64 = add %5 %9\n\
    set %5 = %10\n\
  end\n\
  ret %5\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU64(vec![]), FuzzArg::MutU64(vec![])],
                vec![FuzzArg::RoU64(vec![7]), FuzzArg::MutU64(vec![0, 99])],
                vec![
                    FuzzArg::RoU64((0..11).map(|i| (i * 5 + k1) % 200).collect()),
                    FuzzArg::MutU64(vec![0; 7]),
                ],
                vec![
                    FuzzArg::RoU64((0..16).map(|i| i * 3 + 1).collect()),
                    FuzzArg::MutU64(vec![1; 20]),
                ],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ForRangeSliceLoop,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: !use_par,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // 1D sliding-window affine offset proof: `guard <= W %n; %lim = sub %n W; ld %0 %i + ld %0 (%i + step)`
        1 => {
            let win: u64 = 2 + (rng.next_u64() % 4); // 2..=5
            let step: u64 = 1 + (rng.next_u64() % (win - 1).max(1));
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:mut<u64> -> u64\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  guard <= {win} %4\n\
  %5:usize = sub %4 {win}\n\
  var %6:u64 = 0\n\
  for_range %7 0 %5\n\
    %8:u64 = ld %0 %7\n\
    %9:usize = add %7 {step}\n\
    %10:u64 = ld %0 %9\n\
    %11:u64 = add %8 %10\n\
    st %1 %7 %11\n\
    %12:u64 = xor %6 %11\n\
    set %6 = %12\n\
  end\n\
  ret %6\n\
end\n"
            );
            let test_inputs = vec![
                // Guard fires -> safe zero return, zero OOB!
                vec![FuzzArg::RoU64(vec![1]), FuzzArg::MutU64(vec![99])],
                // Exact boundary len == win (0 iterations)
                vec![
                    FuzzArg::RoU64((0..win).map(|x| x + 10).collect()),
                    FuzzArg::MutU64(vec![0; win as usize]),
                ],
                // Active sliding window
                vec![
                    FuzzArg::RoU64((0..17).map(|x| x * 7 + 3).collect()),
                    FuzzArg::MutU64(vec![0; 15]),
                ],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ForRangeSliceLoop,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // 2D strided tile indexing via `mul_checked` (`row * cols + col < len`)
        _ => {
            let bias = (rng.next_u64() % 11) + 1;
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:usize %2:usize -> u64\n\
  %3:usize = len %0\n\
  %4:usize = mul_checked %1 %2\n\
  guard <= %4 %3\n\
  var %5:u64 = 0\n\
  for_range %6 0 %1\n\
    for_range %7 0 %2\n\
      %8:usize = mul %6 %2\n\
      %9:usize = add %8 %7\n\
      %10:u64 = ld %0 %9\n\
      %11:u64 = add %10 {bias}\n\
      %12:u64 = add %5 %11\n\
      set %5 = %12\n\
    end\n\
  end\n\
  ret %5\n\
end\n"
            );
            let grid: Vec<u64> = (0..24).map(|i| i * 3 + 2).collect();
            let test_inputs = vec![
                vec![
                    FuzzArg::RoU64(grid.clone()),
                    FuzzArg::Usize(0),
                    FuzzArg::Usize(4),
                ],
                vec![
                    FuzzArg::RoU64(grid.clone()),
                    FuzzArg::Usize(3),
                    FuzzArg::Usize(5),
                ],
                vec![
                    FuzzArg::RoU64(grid.clone()),
                    FuzzArg::Usize(4),
                    FuzzArg::Usize(6),
                ],
                // Guard rejects oversized grid safely (returns 0)
                vec![FuzzArg::RoU64(grid), FuzzArg::Usize(5), FuzzArg::Usize(6)],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ForRangeSliceLoop,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
    }
}

fn gen_while_lt_loop(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let fname = format!("fuzz_while_{id}");
    match rng.next_usize(2) {
        // Forward scanning `while_lt %i %n` with `break_loop` & `continue_loop`
        0 => {
            let stop_val = 20 + (rng.next_u64() % 40);
            let skip_mod = 2 + (rng.next_u64() % 4);
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:mut<u64> -> u64\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  var %5:usize = 0\n\
  var %6:u64 = 0\n\
  while_lt %5 %4\n\
    %7:u64 = ld %0 %5\n\
    %8:usize = add %5 1\n\
    %9:bool = eq %7 {stop_val}\n\
    if_cond %9\n\
      break_loop\n\
    end\n\
    %10:u64 = rem %7 {skip_mod}\n\
    %11:bool = eq %10 0\n\
    if_cond %11\n\
      set %5 = %8\n\
      continue_loop\n\
    end\n\
    %12:u64 = add %6 %7\n\
    st %1 %5 %12\n\
    set %6 = %12\n\
    set %5 = %8\n\
  end\n\
  ret %6\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU64(vec![]), FuzzArg::MutU64(vec![])],
                vec![
                    FuzzArg::RoU64(vec![3, 6, 7, stop_val, 100, 200]),
                    FuzzArg::MutU64(vec![0; 6]),
                ],
                vec![
                    FuzzArg::RoU64((1..=12).map(|x| x * 5).collect()),
                    FuzzArg::MutU64(vec![0; 10]),
                ],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::WhileLtLoop,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // Reverse countdown `while_lt 0 %idx` proving `idx - 1 < len`
        _ => {
            let mult = (rng.next_u64() % 7) + 2;
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> -> u64\n\
  %1:usize = len %0\n\
  var %2:usize = %1\n\
  var %3:u64 = 1\n\
  while_lt 0 %2\n\
    %4:usize = sub %2 1\n\
    %5:u64 = ld %0 %4\n\
    %6:u64 = mul %3 {mult}\n\
    %7:u64 = xor %6 %5\n\
    set %3 = %7\n\
    set %2 = %4\n\
  end\n\
  ret %3\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU64(vec![])],
                vec![FuzzArg::RoU64(vec![42])],
                vec![FuzzArg::RoU64(vec![5, 11, 23, 37, 41, 59])],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::WhileLtLoop,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
    }
}

fn gen_reduce_kernel(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let fname = format!("fuzz_reduce_{id}");
    match rng.next_usize(4) {
        0 => {
            // reduce_add over u8 (also exercises narrow-SIMD strip-mining in Tier-2 LLVM!)
            let t1 = 40 + (rng.next_u64() % 50);
            let t2 = 100 + (rng.next_u64() % 50);
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u8> -> u64\n\
  %1:usize = len %0\n\
  %2:u64 = reduce_add 0 %1 %3\n\
    %4:u8 = ld %0 %3\n\
    %5:bool = eq %4 {t1}\n\
    %6:bool = eq %4 {t2}\n\
    %7:bool = or %5 %6\n\
    %8:u64 = sel %7 1 0\n\
    yield %8\n\
  ret %2\n\
end\n"
            );
            let mk_bytes = |n: usize| -> Vec<u8> {
                (0..n)
                    .map(|i| match i % 5 {
                        0 => t1 as u8,
                        2 => t2 as u8,
                        _ => (i as u8).wrapping_mul(17),
                    })
                    .collect()
            };
            let test_inputs = vec![
                vec![FuzzArg::RoU8(vec![])],
                vec![FuzzArg::RoU8(mk_bytes(13))],
                vec![FuzzArg::RoU8(mk_bytes(65))],
                vec![FuzzArg::RoU8(mk_bytes(131))],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ReduceKernel,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        1 => {
            // reduce_max over u64
            let init = rng.next_u64() % 20;
            let addend = (rng.next_u64() % 9) + 1;
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> -> u64\n\
  %1:usize = len %0\n\
  %2:u64 = reduce_max {init} %1 %3\n\
    %4:u64 = ld %0 %3\n\
    %5:u64 = add %4 {addend}\n\
    yield %5\n\
  ret %2\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU64(vec![])],
                vec![FuzzArg::RoU64(vec![1, 99, 14, 77, 3])],
                vec![FuzzArg::RoU64(vec![500, 12, 999, 42, 888, 17, 1001])],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ReduceKernel,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        2 => {
            // reduce_min over u64
            let init = 10_000 + (rng.next_u64() % 500);
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> -> u64\n\
  %1:usize = len %0\n\
  %2:u64 = reduce_min {init} %1 %3\n\
    %4:u64 = ld %0 %3\n\
    yield %4\n\
  ret %2\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU64(vec![])],
                vec![FuzzArg::RoU64(vec![900, 42, 1300, 7, 500])],
                vec![FuzzArg::RoU64(vec![20_000, 15_000])],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ReduceKernel,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        _ => {
            // reduce_xor over two slices (min length)
            let init = rng.next_u64() % 1024;
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:ro<u64> -> u64\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  %5:u64 = reduce_xor {init} %4 %6\n\
    %7:u64 = ld %0 %6\n\
    %8:u64 = ld %1 %6\n\
    %9:u64 = add %7 %8\n\
    yield %9\n\
  ret %5\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU64(vec![]), FuzzArg::RoU64(vec![1, 2])],
                vec![
                    FuzzArg::RoU64(vec![10, 20, 30, 40, 50]),
                    FuzzArg::RoU64(vec![3, 7, 11, 13]),
                ],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::ReduceKernel,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
    }
}

fn gen_arena_and_split_mut(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let fname = format!("fuzz_arena_split_{id}");
    let align = *rng.choose(&[16u16, 32, 64]);
    let add_left = (rng.next_u64() % 17) + 1;
    let add_right = (rng.next_u64() % 23) + 2;
    let src = format!(
        "!N2\n\
fn {fname} %0:usize %1:usize %2:arena -> u64\n\
  guard <= %1 %0\n\
  arena_alloc align({align}) %3:mut<u64> %2 %0\n\
  for_range %4 0 %0\n\
    %5:u64 = cast u64 %4\n\
    %6:u64 = mul %5 3\n\
    st %3 %4 %6\n\
  end\n\
  split_mut %3 %1 -> %7 %8\n\
  %9:usize = len %7\n\
  %10:usize = len %8\n\
  for_range %11 0 %9\n\
    %12:u64 = ld %7 %11\n\
    %13:u64 = add %12 {add_left}\n\
    st %7 %11 %13\n\
  end\n\
  for_range %14 0 %10\n\
    %15:u64 = ld %8 %14\n\
    %16:u64 = add %15 {add_right}\n\
    st %8 %14 %16\n\
  end\n\
  %17:u64 = reduce_add 0 %9 %18\n\
    %19:u64 = ld %7 %18\n\
    yield %19\n\
  %20:u64 = reduce_add 0 %10 %21\n\
    %22:u64 = ld %8 %21\n\
    yield %22\n\
  %23:u64 = add %17 %20\n\
  ret %23\n\
end\n"
    );
    let test_inputs = vec![
        // Empty allocation
        vec![FuzzArg::Usize(0), FuzzArg::Usize(0), FuzzArg::Arena(256)],
        // Valid split mid
        vec![FuzzArg::Usize(12), FuzzArg::Usize(5), FuzzArg::Arena(1024)],
        // Split at ends
        vec![FuzzArg::Usize(8), FuzzArg::Usize(0), FuzzArg::Arena(512)],
        vec![FuzzArg::Usize(8), FuzzArg::Usize(8), FuzzArg::Arena(512)],
        // Guard rejects mid > n safely
        vec![FuzzArg::Usize(6), FuzzArg::Usize(9), FuzzArg::Arena(512)],
        // Arena too small triggers safe OOM return 0
        vec![FuzzArg::Usize(16), FuzzArg::Usize(4), FuzzArg::Arena(16)],
    ];
    GeneratedN2Program {
        seed,
        kind: N2ProgramKind::ArenaAndSplitMut,
        entry_fn: fname,
        source: src,
        test_inputs,
        selfhost_compatible: false,
        asan_ubsan_clean: true,
        float_tolerance: None,
    }
}

fn gen_res_algebraic(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let helper = format!("fuzz_res_load_{id}");
    let fname = format!("fuzz_res_{id}");
    let err_oob = 100 + (rng.next_u32() % 50);
    let err_zero = 200 + (rng.next_u32() % 50);
    let scale = (rng.next_u64() % 5) + 1;
    let src = format!(
        "!N2\n\
fn {helper} %0:ro<u64> %1:usize -> res<u64, u32>\n\
  %2:usize = len %0\n\
  %3:bool = lt %1 %2\n\
  if_cond %3\n\
    %4:u64 = ld %0 %1\n\
    %5:bool = eq %4 0\n\
    if_cond %5\n\
      %6:res<u64, u32> = err {err_zero}\n\
      ret %6\n\
    end\n\
    %7:u64 = mul %4 {scale}\n\
    %8:res<u64, u32> = ok %7\n\
    ret %8\n\
  end\n\
  %9:res<u64, u32> = err {err_oob}\n\
  ret %9\n\
end\n\
\n\
fn {fname} %0:ro<u64> %1:usize %2:usize -> res<u64, u32>\n\
  %3:res<u64, u32> = call {helper} %0 %1\n\
  try_ret %4:u64 %3\n\
  %5:res<u64, u32> = call {helper} %0 %2\n\
  %6:bool = is_ok %5\n\
  if_cond %6\n\
    %7:u64 = unwrap_ok %5\n\
    %8:u64 = add %4 %7\n\
    %9:res<u64, u32> = ok %8\n\
    ret %9\n\
  end\n\
  %10:u32 = unwrap_err %5\n\
  %11:res<u64, u32> = err %10\n\
  ret %11\n\
end\n"
    );
    let data = vec![10u64, 0, 25, 40, 7];
    let test_inputs = vec![
        // Both ok
        vec![
            FuzzArg::RoU64(data.clone()),
            FuzzArg::Usize(0),
            FuzzArg::Usize(2),
        ],
        // First zero -> try_ret propagates err_zero
        vec![
            FuzzArg::RoU64(data.clone()),
            FuzzArg::Usize(1),
            FuzzArg::Usize(3),
        ],
        // First OOB -> try_ret propagates err_oob
        vec![
            FuzzArg::RoU64(data.clone()),
            FuzzArg::Usize(9),
            FuzzArg::Usize(0),
        ],
        // Second err -> unwrap_err path
        vec![FuzzArg::RoU64(data), FuzzArg::Usize(4), FuzzArg::Usize(1)],
    ];
    GeneratedN2Program {
        seed,
        kind: N2ProgramKind::ResAlgebraic,
        entry_fn: fname,
        source: src,
        test_inputs,
        selfhost_compatible: false,
        asan_ubsan_clean: true,
        float_tolerance: None,
    }
}

fn gen_own_linear_heap(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let fname = format!("fuzz_own_{id}");
    let align_clause = match rng.next_usize(3) {
        0 => "",
        1 => "align(16) ",
        _ => "align(32) ",
    };
    let mult = (rng.next_u64() % 9) + 2;
    let bias = rng.next_u64() % 19;
    let src = format!(
        "!N2\n\
fn {fname} %0:usize -> u64\n\
  guard <= %0 256\n\
  own_alloc {align_clause}%1:own<u64> %0\n\
  own_mut %2:mut<u64> %1\n\
  %3:usize = len %2\n\
  for_range %4 0 %3\n\
    %5:u64 = cast u64 %4\n\
    %6:u64 = mul %5 {mult}\n\
    %7:u64 = add %6 {bias}\n\
    st %2 %4 %7\n\
  end\n\
  own_move %8:own<u64> %1\n\
  own_ro %9:ro<u64> %8\n\
  %10:usize = len %9\n\
  %11:u64 = reduce_add 0 %10 %12\n\
    %13:u64 = ld %9 %12\n\
    yield %13\n\
  own_free %8\n\
  ret %11\n\
end\n"
    );
    let test_inputs = vec![
        vec![FuzzArg::Usize(0)],
        vec![FuzzArg::Usize(1)],
        vec![FuzzArg::Usize(13)],
        vec![FuzzArg::Usize(64)],
        // Guard rejects > 256 safely returning 0
        vec![FuzzArg::Usize(512)],
    ];
    GeneratedN2Program {
        seed,
        kind: N2ProgramKind::OwnLinearHeap,
        entry_fn: fname,
        source: src,
        test_inputs,
        selfhost_compatible: false,
        asan_ubsan_clean: true,
        float_tolerance: None,
    }
}

fn gen_contracts(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let clamp_fn = format!("fuzz_clamp_{id}");
    let read_fn = format!("fuzz_read_{id}");
    let pow2_fn = format!("fuzz_pow2_{id}");
    let fname = format!("fuzz_contract_{id}");
    let mult = (rng.next_u64() % 7) + 1;
    let src = format!(
        "!N2\n\
fn {clamp_fn} %0:ro<u64> %1:usize -> usize\n\
  requires <= 1 len(%0)\n\
  ensures < ret len(%0)\n\
  %2:usize = len %0\n\
  %3:usize = sub %2 1\n\
  %4:usize = min %1 %3\n\
  ret %4\n\
end\n\
\n\
fn {read_fn} %0:ro<u64> %1:usize -> u64\n\
  requires < %1 len(%0)\n\
  %2:u64 = ld %0 %1\n\
  %3:u64 = mul %2 {mult}\n\
  ret %3\n\
end\n\
\n\
fn {pow2_fn} %0:ro<u64> %1:usize -> u64\n\
  requires pow2 len(%0)\n\
  %2:usize = len %0\n\
  %3:usize = sub %2 1\n\
  %4:usize = and %1 %3\n\
  %5:u64 = ld %0 %4\n\
  ret %5\n\
end\n\
\n\
fn {fname} %0:ro<u64> %1:usize -> u64\n\
  %2:usize = len %0\n\
  guard_pow2 %2\n\
  %3:usize = call {clamp_fn} %0 %1\n\
  %4:u64 = call {read_fn} %0 %3\n\
  %5:u64 = call {pow2_fn} %0 %1\n\
  %6:u64 = add %4 %5\n\
  ret %6\n\
end\n"
    );
    let test_inputs = vec![
        // Empty slice -> guard_pow2 returns 0 safely
        vec![FuzzArg::RoU64(vec![]), FuzzArg::Usize(3)],
        // Non-pow2 slice (len=3) -> guard_pow2 returns 0 safely
        vec![FuzzArg::RoU64(vec![10, 20, 30]), FuzzArg::Usize(5)],
        // Pow2 slice (len=8), in-range and wrapped indices
        vec![
            FuzzArg::RoU64(vec![3, 7, 11, 13, 17, 19, 23, 29]),
            FuzzArg::Usize(2),
        ],
        vec![
            FuzzArg::RoU64(vec![3, 7, 11, 13, 17, 19, 23, 29]),
            FuzzArg::Usize(100),
        ],
    ];
    GeneratedN2Program {
        seed,
        kind: N2ProgramKind::ContractsRequiresEnsures,
        entry_fn: fname,
        source: src,
        test_inputs,
        selfhost_compatible: false,
        asan_ubsan_clean: true,
        float_tolerance: None,
    }
}

fn gen_portable_simd(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let fname = format!("fuzz_simd_{id}");
    match rng.next_usize(2) {
        // Unsigned u32 SIMD vec<u32, 4>: v_load, v_splat, v_add, v_mul, v_xor, v_store, v_hadd + scalar tail (exact!)
        0 => {
            let bias = (rng.next_u32() % 19) + 1;
            let op = *rng.choose(&["v_add", "v_xor", "v_max", "v_min"]);
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u32> %1:mut<u32> -> u32\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  %5:usize = div %4 4\n\
  %6:vec<u32, 4> = v_splat u32 4 {bias}\n\
  %7:vec<u32, 4> = v_splat u32 4 0\n\
  var %8:vec<u32, 4> = %7\n\
  for_range %9 0 %5\n\
    %10:usize = mul %9 4\n\
    %11:vec<u32, 4> = v_load %0 %10\n\
    %12:vec<u32, 4> = {op} %11 %6\n\
    v_store %1 %10 %12\n\
    %13:vec<u32, 4> = v_add %8 %12\n\
    set %8 = %13\n\
  end\n\
  %14:u32 = v_hadd %8\n\
  %15:u32 = v_extract %8 0\n\
  var %16:u32 = %14\n\
  %17:usize = mul %5 4\n\
  for_range %18 %17 %4\n\
    %19:u32 = ld %0 %18\n\
    st %1 %18 %19\n\
    %20:u32 = add %16 %19\n\
    set %16 = %20\n\
  end\n\
  %21:u32 = add %16 %15\n\
  ret %21\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU32(vec![]), FuzzArg::MutU32(vec![])],
                vec![FuzzArg::RoU32(vec![5, 9, 13]), FuzzArg::MutU32(vec![0; 3])],
                vec![
                    FuzzArg::RoU32((1..=11).map(|i| i * 7).collect()),
                    FuzzArg::MutU32(vec![0; 11]),
                ],
                vec![
                    FuzzArg::RoU32((1..=16).map(|i| i * 11 + 3).collect()),
                    FuzzArg::MutU32(vec![0; 16]),
                ],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::PortableSimdVec,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: false,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // Floating-point f32 SIMD vec<f32, 4>: v_load, v_splat, v_fma, v_cmp_lt, v_select, v_store, v_hadd + scalar tail
        _ => {
            let scale_num = (rng.next_u32() % 4) + 1;
            let scale_f = format!("{scale_num}.5");
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<f32> %1:mut<f32> -> f32\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  %5:usize = div %4 4\n\
  %6:vec<f32, 4> = v_splat f32 4 {scale_f}\n\
  %7:vec<f32, 4> = v_splat f32 4 1.0\n\
  %8:vec<f32, 4> = v_splat f32 4 0.0\n\
  var %9:vec<f32, 4> = %8\n\
  for_range %10 0 %5\n\
    %11:usize = mul %10 4\n\
    %12:vec<f32, 4> = v_load %0 %11\n\
    %13:vec<f32, 4> = v_fma %12 %6 %7\n\
    %14:vec<i32, 4> = v_cmp_lt %13 %8\n\
    %15:vec<f32, 4> = v_select %14 %8 %13\n\
    v_store %1 %11 %15\n\
    %16:vec<f32, 4> = v_add %9 %15\n\
    set %9 = %16\n\
  end\n\
  %17:f32 = v_hadd %9\n\
  var %18:f32 = %17\n\
  %19:usize = mul %5 4\n\
  for_range %20 %19 %4\n\
    %21:f32 = ld %0 %20\n\
    %22:f32 = fma %21 {scale_f} 1.0\n\
    %23:f32 = max %22 0.0\n\
    st %1 %20 %23\n\
    %24:f32 = add %18 %23\n\
    set %18 = %24\n\
  end\n\
  ret %18\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoF32(vec![]), FuzzArg::MutF32(vec![])],
                vec![
                    FuzzArg::RoF32(vec![-2.0, 0.5, 3.0, -4.0, 1.5, 2.0]),
                    FuzzArg::MutF32(vec![0.0; 6]),
                ],
                vec![
                    FuzzArg::RoF32(vec![1.0, -1.0, 2.5, 0.0, 3.25, -5.0, 4.0, 0.25, 1.5]),
                    FuzzArg::MutF32(vec![0.0; 9]),
                ],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::PortableSimdVec,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: false,
                asan_ubsan_clean: true,
                float_tolerance: Some(1e-4),
            }
        }
    }
}

fn gen_selfhost_subset(rng: &mut SplitMix64, seed: u64, id: usize) -> GeneratedN2Program {
    let fname = format!("fuzz_sh_{id}");
    match rng.next_usize(4) {
        // 0: Slice loop + bitwise + popcnt + break/continue + conditional store
        0 => {
            let mul_k = (rng.next_u64() % 11) + 2;
            let shift_k = (rng.next_u64() % 5) + 1;
            let sentinel = 777 + (rng.next_u64() % 10);
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:mut<u64> -> u64\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  var %5:u64 = 0\n\
  for_range %6 0 %4\n\
    %7:u64 = ld %0 %6\n\
    %8:bool = eq %7 {sentinel}\n\
    if_cond %8\n\
      break_loop\n\
    end\n\
    %9:u64 = shl %7 {shift_k}\n\
    %10:u64 = shr %7 1\n\
    %11:u64 = xor %9 %10\n\
    %12:u64 = popcnt %7\n\
    %13:u64 = mul %12 {mul_k}\n\
    %14:u64 = add %11 %13\n\
    st %1 %6 %14\n\
    %15:u64 = add %5 %14\n\
    set %5 = %15\n\
  end\n\
  ret %5\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoU64(vec![]), FuzzArg::MutU64(vec![])],
                vec![
                    FuzzArg::RoU64(vec![1, 5, 19, sentinel, 99, 123]),
                    FuzzArg::MutU64(vec![0; 6]),
                ],
                vec![
                    FuzzArg::RoU64((1..=14).map(|x| x * 9 + 3).collect()),
                    FuzzArg::MutU64(vec![0; 10]),
                ],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::SelfHostSubset,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // 1: Arena allocation + helper function call + reduce_add + guard_pow2 + mul_checked
        1 => {
            let helper = format!("fuzz_sh_fill_{id}");
            let add_k = (rng.next_u64() % 13) + 1;
            let src = format!(
                "!N2\n\
fn {helper} %0:mut<u64> %1:u64 -> void\n\
  %2:usize = len %0\n\
  for_range %3 0 %2\n\
    %4:u64 = cast u64 %3\n\
    %5:u64 = mul %4 %1\n\
    %6:u64 = add %5 {add_k}\n\
    st %0 %3 %6\n\
  end\n\
  ret\n\
end\n\
\n\
fn {fname} %0:usize %1:usize %2:arena -> u64\n\
  guard_pow2 %1\n\
  %3:usize = mul_checked %0 %1\n\
  arena_alloc align(32) %4:mut<u64> %2 %3\n\
  call {helper} %4 3\n\
  %5:u64 = reduce_add 0 %3 %6\n\
    %7:u64 = ld %4 %6\n\
    yield %7\n\
  ret %5\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::Usize(3), FuzzArg::Usize(4), FuzzArg::Arena(1024)],
                vec![FuzzArg::Usize(2), FuzzArg::Usize(8), FuzzArg::Arena(1024)],
                vec![FuzzArg::Usize(3), FuzzArg::Usize(6), FuzzArg::Arena(1024)],
                vec![FuzzArg::Usize(4), FuzzArg::Usize(8), FuzzArg::Arena(32)],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::SelfHostSubset,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // 2: Signed i64 loop with div/rem/abs/min/max/sel
        2 => {
            let divisor = 2 + rng.gen_range_i64(0, 9);
            let src = format!(
                "!N2\n\
fn {fname} %0:ro<i64> -> i64\n\
  %1:usize = len %0\n\
  var %2:i64 = 0\n\
  for_range %3 0 %1\n\
    %4:i64 = ld %0 %3\n\
    %5:i64 = div %4 {divisor}\n\
    %6:i64 = rem %4 {divisor}\n\
    %7:i64 = abs %6\n\
    %8:i64 = max %5 %7\n\
    %9:i64 = min %8 1000\n\
    %10:i64 = add %2 %9\n\
    set %2 = %10\n\
  end\n\
  ret %2\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::RoI64(vec![])],
                vec![FuzzArg::RoI64(vec![-35, 0, 17, -99, 44, 102, -3])],
                vec![FuzzArg::RoI64(vec![1, -1, 7, -7, 13, -13])],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::SelfHostSubset,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
        // 3: Iterative while_lt scalar computation with internal helper call
        _ => {
            let helper = format!("fuzz_sh_step_{id}");
            let c1 = (rng.next_u64() % 7) + 1;
            let c2 = (rng.next_u64() % 11) + 3;
            let src = format!(
                "!N2\n\
fn {helper} %0:u64 %1:u64 -> u64\n\
  %2:u64 = mul %0 {c1}\n\
  %3:u64 = xor %2 %1\n\
  %4:u64 = add %3 {c2}\n\
  ret %4\n\
end\n\
\n\
fn {fname} %0:u64 %1:u64 -> u64\n\
  %2:u64 = min %0 32\n\
  var %3:u64 = 0\n\
  var %4:u64 = %1\n\
  while_lt %3 %2\n\
    %5:u64 = call {helper} %4 %3\n\
    set %4 = %5\n\
    %6:u64 = add %3 1\n\
    set %3 = %6\n\
  end\n\
  ret %4\n\
end\n"
            );
            let test_inputs = vec![
                vec![FuzzArg::U64(0), FuzzArg::U64(11)],
                vec![FuzzArg::U64(7), FuzzArg::U64(3)],
                vec![FuzzArg::U64(25), FuzzArg::U64(42)],
            ];
            GeneratedN2Program {
                seed,
                kind: N2ProgramKind::SelfHostSubset,
                entry_fn: fname,
                source: src,
                test_inputs,
                selfhost_compatible: true,
                asan_ubsan_clean: true,
                float_tolerance: None,
            }
        }
    }
}

// ============================================================================
// Adversarial Mutant Generator (12 Soundness Attack Classes)
// ============================================================================

fn gen_adversarial_mutant(
    rng: &mut SplitMix64,
    seed: u64,
    id: usize,
    mutation: AdversarialMutation,
) -> AdversarialMutant {
    let fname = format!("adv_{id}");
    match mutation {
        AdversarialMutation::RemoveGuard => {
            let idx = rng.next_u64() % 16;
            let ty = *rng.choose(&["u64", "i64", "u32", "f32"]);
            let is_store = rng.gen_bool(1, 2);
            let source = if is_store {
                format!(
                    "!N2\n\
fn {fname} %0:mut<{ty}> -> void\n\
  st %0 {idx} 1\n\
  ret\n\
end\n"
                )
            } else {
                format!(
                    "!N2\n\
fn {fname} %0:ro<{ty}> -> {ty}\n\
  %1:{ty} = ld %0 {idx}\n\
  ret %1\n\
end\n"
                )
            };
            AdversarialMutant {
                seed,
                mutation,
                description: format!("removed guard before fixed-index {idx} access on {ty} slice"),
                source,
            }
        }
        AdversarialMutation::OffByOneIndex => {
            let variant = rng.next_usize(3);
            let source = match variant {
                // `ld %0 %len` (exact off-by-one at slice length)
                0 => format!(
                    "!N2\n\
fn {fname} %0:ro<u64> -> u64\n\
  %1:usize = len %0\n\
  guard <= 1 %1\n\
  %2:u64 = ld %0 %1\n\
  ret %2\n\
end\n"
                ),
                // `for_range %i 0 %len` then `ld %0 (%i + 1)` without reserving headroom
                1 => {
                    let delta = 1 + (rng.next_u64() % 3);
                    format!(
                        "!N2\n\
fn {fname} %0:ro<u64> -> u64\n\
  %1:usize = len %0\n\
  var %2:u64 = 0\n\
  for_range %3 0 %1\n\
    %4:usize = add %3 {delta}\n\
    %5:u64 = ld %0 %4\n\
    %6:u64 = add %2 %5\n\
    set %2 = %6\n\
  end\n\
  ret %2\n\
end\n"
                    )
                }
                // `for_range %i 0 (%len + 1)`
                _ => format!(
                    "!N2\n\
fn {fname} %0:mut<u64> -> void\n\
  %1:usize = len %0\n\
  %2:usize = add %1 1\n\
  for_range %3 0 %2\n\
    st %0 %3 0\n\
  end\n\
  ret\n\
end\n"
                ),
            };
            AdversarialMutant {
                seed,
                mutation,
                description: format!("off-by-one OOB index (variant {variant})"),
                source,
            }
        }
        AdversarialMutation::MutSliceAliasCall => {
            let helper = format!("adv_alias_callee_{id}");
            let mut_mut = rng.gen_bool(1, 2);
            let source = if mut_mut {
                format!(
                    "!N2\n\
fn {helper} %0:mut<u64> %1:mut<u64> -> void\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  for_range %5 0 %4\n\
    st %0 %5 1\n\
    st %1 %5 2\n\
  end\n\
  ret\n\
end\n\
\n\
fn {fname} %0:mut<u64> -> void\n\
  call {helper} %0 %0\n\
  ret\n\
end\n"
                )
            } else {
                format!(
                    "!N2\n\
fn {helper} %0:ro<u64> %1:mut<u64> -> void\n\
  %2:usize = len %0\n\
  %3:usize = len %1\n\
  %4:usize = min %2 %3\n\
  for_range %5 0 %4\n\
    %6:u64 = ld %0 %5\n\
    st %1 %5 %6\n\
  end\n\
  ret\n\
end\n\
\n\
fn {fname} %0:mut<u64> -> void\n\
  call {helper} %0 %0\n\
  ret\n\
end\n"
                )
            };
            AdversarialMutant {
                seed,
                mutation,
                description: "aliased mut<T> capability passed twice in call".to_string(),
                source,
            }
        }
        AdversarialMutation::ReadOnlySliceStore => {
            let ty = *rng.choose(&["u64", "i32", "u8", "f32"]);
            let val = if ty == "f32" { "1.0" } else { "7" };
            let source = format!(
                "!N2\n\
fn {fname} %0:ro<{ty}> -> void\n\
  %1:usize = len %0\n\
  guard <= 1 %1\n\
  st %0 0 {val}\n\
  ret\n\
end\n"
            );
            AdversarialMutant {
                seed,
                mutation,
                description: format!("illegal store into immutable ro<{ty}> slice"),
                source,
            }
        }
        AdversarialMutation::OwnLeak => {
            let n = 4 + (rng.next_u64() % 32);
            let source = format!(
                "!N2\n\
fn {fname} -> u64\n\
  own_alloc %0:own<u64> {n}\n\
  own_ro %1:ro<u64> %0\n\
  %2:u64 = ld %1 0\n\
  ret %2\n\
end\n"
            );
            AdversarialMutant {
                seed,
                mutation,
                description: "linear own<u64> allocated and leaked without own_free or return"
                    .to_string(),
                source,
            }
        }
        AdversarialMutation::OwnDoubleFree => {
            let variant = rng.next_usize(2);
            let source = if variant == 0 {
                format!(
                    "!N2\n\
fn {fname} %0:usize -> void\n\
  own_alloc %1:own<u64> %0\n\
  own_free %1\n\
  own_free %1\n\
  ret\n\
end\n"
                )
            } else {
                format!(
                    "!N2\n\
fn {fname} %0:usize -> void\n\
  own_alloc %1:own<u64> %0\n\
  own_move %2:own<u64> %1\n\
  own_free %1\n\
  own_free %2\n\
  ret\n\
end\n"
                )
            };
            AdversarialMutant {
                seed,
                mutation,
                description: format!("own<u64> double-free / free-after-move (variant {variant})"),
                source,
            }
        }
        AdversarialMutation::OwnUseAfterFree => {
            let source = format!(
                "!N2\n\
fn {fname} -> u64\n\
  own_alloc %0:own<u64> 8\n\
  own_ro %1:ro<u64> %0\n\
  own_free %0\n\
  %2:u64 = ld %1 0\n\
  ret %2\n\
end\n"
            );
            AdversarialMutant {
                seed,
                mutation,
                description: "use-after-free load from slice borrowed from freed own<u64>"
                    .to_string(),
                source,
            }
        }
        AdversarialMutation::ContractRequiresViolation => {
            let helper = format!("adv_req_callee_{id}");
            let pow2_case = rng.gen_bool(1, 2);
            let source = if pow2_case {
                format!(
                    "!N2\n\
fn {helper} %0:ro<u64> %1:usize -> u64\n\
  requires pow2 len(%0)\n\
  %2:usize = len %0\n\
  %3:usize = sub %2 1\n\
  %4:usize = and %1 %3\n\
  %5:u64 = ld %0 %4\n\
  ret %5\n\
end\n\
\n\
fn {fname} %0:ro<u64> %1:usize -> u64\n\
  %2:u64 = call {helper} %0 %1\n\
  ret %2\n\
end\n"
                )
            } else {
                format!(
                    "!N2\n\
fn {helper} %0:ro<u64> %1:usize -> u64\n\
  requires < %1 len(%0)\n\
  %2:u64 = ld %0 %1\n\
  ret %2\n\
end\n\
\n\
fn {fname} %0:ro<u64> %1:usize -> u64\n\
  %2:u64 = call {helper} %0 %1\n\
  ret %2\n\
end\n"
                )
            };
            AdversarialMutant {
                seed,
                mutation,
                description: "caller violates callee requires contract".to_string(),
                source,
            }
        }
        AdversarialMutation::ContractEnsuresViolation => {
            let bump = 1 + (rng.next_u64() % 4);
            let source = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:usize -> usize\n\
  requires <= 1 len(%0)\n\
  ensures < ret len(%0)\n\
  %2:usize = len %0\n\
  %3:usize = add %2 {bump}\n\
  ret %3\n\
end\n"
            );
            AdversarialMutant {
                seed,
                mutation,
                description: format!(
                    "function violates ensures < ret len(%0) by returning len + {bump}"
                ),
                source,
            }
        }
        AdversarialMutation::InvalidBitmaskNonPow2 => {
            let source = format!(
                "!N2\n\
fn {fname} %0:ro<u64> %1:usize -> u64\n\
  %2:usize = len %0\n\
  guard <= 1 %2\n\
  %3:usize = sub %2 1\n\
  %4:usize = and %1 %3\n\
  %5:u64 = ld %0 %4\n\
  ret %5\n\
end\n"
            );
            AdversarialMutant {
                seed,
                mutation,
                description: "bitmask indexing `and %idx (len - 1)` without guard_pow2".to_string(),
                source,
            }
        }
        AdversarialMutation::SplitMutUseAfterConsume => {
            let source = format!(
                "!N2\n\
fn {fname} %0:mut<u64> %1:usize -> void\n\
  %2:usize = len %0\n\
  guard <= 1 %2\n\
  guard <= %1 %2\n\
  split_mut %0 %1 -> %3 %4\n\
  st %0 0 99\n\
  ret\n\
end\n"
            );
            AdversarialMutant {
                seed,
                mutation,
                description: "use-after-consume of parent mut<u64> after split_mut".to_string(),
                source,
            }
        }
        AdversarialMutation::SimdOverrunLoadStore => {
            let lanes = *rng.choose(&[4u16, 8]);
            let source = format!(
                "!N2\n\
fn {fname} %0:ro<f32> -> f32\n\
  %1:usize = len %0\n\
  guard <= 1 %1\n\
  %2:vec<f32, {lanes}> = v_load %0 0\n\
  %3:f32 = v_hadd %2\n\
  ret %3\n\
end\n"
            );
            AdversarialMutant {
                seed,
                mutation,
                description: format!("SIMD v_load of {lanes} lanes with only guard <= 1 len"),
                source,
            }
        }
    }
}

// ============================================================================
// Valid !N1 Scalar Reflex Capsule Generator
// ============================================================================

fn gen_n1_capsule(rng: &mut SplitMix64, seed: u64) -> GeneratedN1Program {
    let in_arity = (2 + rng.next_usize(3)) as u16; // 2..=4 inputs
    let num_bindings = 2 + rng.next_usize(5); // 2..=6 bindings

    let mut s = format!("!N1 {in_arity}\n");
    for b in 0..num_bindings {
        let max_reg = in_arity + b as u16;
        s.push_str("= ");
        if b == 0 {
            // Seed an algebraic identity expression to exercise E-Graph rewriting on !N1!
            let r = rng.next_usize(usize::from(max_reg));
            match rng.next_usize(3) {
                0 => s.push_str(&format!("+ r{r} 0.0")),
                1 => s.push_str(&format!("* r{r} 1.0")),
                _ => s.push_str(&format!("N N r{r}")),
            }
        } else {
            let depth = 2 + rng.next_usize(3);
            let expr = gen_n1_expr(rng, max_reg, depth);
            s.push_str(&expr);
        }
        s.push('\n');
    }

    let max_reg = in_arity + num_bindings as u16;
    s.push_str("@ ");
    s.push_str(&gen_n1_expr(rng, max_reg, 3));
    s.push('\n');

    // Generate diverse concrete finite input vectors (including 0.0, negatives, fractions).
    let mut test_inputs = Vec::with_capacity(5);
    test_inputs.push(vec![0.0; usize::from(in_arity)]);
    test_inputs.push((0..in_arity).map(|i| f64::from(i) * 0.75 - 1.25).collect());
    for _ in 0..3 {
        let vec_in: Vec<f64> = (0..in_arity)
            .map(|_| (rng.gen_range_i64(-20, 21) as f64) * 0.25)
            .collect();
        test_inputs.push(vec_in);
    }

    GeneratedN1Program {
        seed,
        in_arity,
        source: s,
        test_inputs,
    }
}

fn gen_n1_expr(rng: &mut SplitMix64, max_reg: u16, depth: usize) -> String {
    if depth == 0 || rng.gen_bool(1, 4) {
        if rng.gen_bool(3, 4) {
            let r = rng.next_usize(usize::from(max_reg));
            return format!("r{r}");
        } else {
            let c = (rng.gen_range_i64(-12, 13) as f64) * 0.5;
            return format!("{c:.1}");
        }
    }

    match rng.next_usize(10) {
        // Binary ops (all supported in NoesisVm, NirInterp, EGraph, and JitModule!)
        0..=4 => {
            let ops = ["+", "-", "*", "/", "M", "P", "A", ">", "<"];
            let op = *rng.choose(&ops);
            let lhs = gen_n1_expr(rng, max_reg, depth - 1);
            let rhs = gen_n1_expr(rng, max_reg, depth - 1);
            format!("{op} {lhs} {rhs}")
        }
        // Unary scalar ops
        5..=7 => {
            let ops = ["N", "B", "Q", "T", "S", "C", "E", "F"];
            let op = *rng.choose(&ops);
            let arg = gen_n1_expr(rng, max_reg, depth - 1);
            format!("{op} {arg}")
        }
        // Clamp `K x lo hi`
        8 => {
            let x = gen_n1_expr(rng, max_reg, depth - 1);
            let lo = (rng.gen_range_i64(-6, 1) as f64) * 0.5;
            let hi = (rng.gen_range_i64(1, 8) as f64) * 0.5;
            format!("K {x} {lo:.1} {hi:.1}")
        }
        // Lazy conditional select `? cond then else`
        _ => {
            let cond = gen_n1_expr(rng, max_reg, depth - 1);
            let t = gen_n1_expr(rng, max_reg, depth - 1);
            let f = gen_n1_expr(rng, max_reg, depth - 1);
            format!("? {cond} {t} {f}")
        }
    }
}
