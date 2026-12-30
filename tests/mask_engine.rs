use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use noesis::base85;
use noesis::sys::mask::{
    emit_llm_prompt_card, emit_n2_gbnf, AdvanceStatus, MaskEngine, MaskErrorKind, MaskPhase,
};
use noesis::sys::{parse_sys_noe, verify_sys_module, ScalarType, SysType};

// ---------------------------------------------------------------------------
// Test Helpers: Chunked Replayer, Deterministic PRNG, Strict RFC 8259 JSON Parser
// ---------------------------------------------------------------------------

fn example_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("sys")
        .join(name)
}

/// Deterministic xorshift64 PRNG (zero external dependencies).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

/// Feeds `src` into `MaskEngine` in char-aligned slices of `chunk_chars` characters,
/// verifying every step succeeds and the final state is `Complete`.
fn replay_fixed_chunks(src: &str, chunk_chars: usize) -> MaskEngine {
    let mut eng = MaskEngine::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut last_status = AdvanceStatus::InProgress;
    while i < chars.len() {
        let end = (i + chunk_chars).min(chars.len());
        let chunk: String = chars[i..end].iter().collect();
        last_status = eng.advance(&chunk).unwrap_or_else(|e| {
            panic!(
                "failed replaying chunk {:?} (char offset {i}..{end}, chunk_chars={chunk_chars}): {e}",
                chunk
            )
        });
        i = end;
    }
    assert_eq!(last_status, AdvanceStatus::Complete);
    assert!(
        eng.is_complete(),
        "engine must report is_complete() == true"
    );
    eng
}

/// Feeds `src` in pseudo-random BPE-like variable-length chunks (1..=11 chars, splitting
/// mid-token, across spaces, and across newlines).
fn replay_random_bpe_chunks(src: &str, seed: u64) -> MaskEngine {
    let mut eng = MaskEngine::new();
    let mut rng = Rng::new(seed);
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut last_status = AdvanceStatus::InProgress;
    while i < chars.len() {
        let step = 1 + rng.gen_range(11);
        let end = (i + step).min(chars.len());
        let chunk: String = chars[i..end].iter().collect();
        last_status = eng.advance(&chunk).unwrap_or_else(|e| {
            panic!(
                "failed replaying BPE chunk {:?} (offset {i}..{end}, seed={seed}): {e}",
                chunk
            )
        });
        i = end;
    }
    assert_eq!(last_status, AdvanceStatus::Complete);
    assert!(eng.is_complete());
    eng
}

fn verify_flagship_example_all_chunkings(filename: &str, expected_fns: usize) {
    let src = fs::read_to_string(example_path(filename))
        .unwrap_or_else(|e| panic!("failed reading {filename}: {e}"));

    // Sanity check: file itself parses and verifies with the compiler
    let module = parse_sys_noe(&src).expect("example must parse");
    verify_sys_module(&module).expect("example must verify");

    // 1-char (byte-by-byte / UTF-8 char-by-char) replay
    let e1 = replay_fixed_chunks(&src, 1);
    assert_eq!(e1.functions().len(), expected_fns);
    assert_eq!(e1.phase(), MaskPhase::TopLevel);

    // 3-char replay (splits almost every keyword, register, literal, and newline)
    let e3 = replay_fixed_chunks(&src, 3);
    assert_eq!(e3.functions().len(), expected_fns);

    // Multiple random BPE-like chunking seeds
    for seed in [0xA11CE_u64, 0xBEEF_CAFE_u64, 0xDEAD_1234_u64] {
        let eb = replay_random_bpe_chunks(&src, seed);
        assert_eq!(eb.functions().len(), expected_fns);
        assert_eq!(eb.phase(), MaskPhase::TopLevel);
    }
}

// Minimal strict RFC 8259 JSON validator/parser for `to_json_state()` verification.
#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            Self::Obj(m) => m,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(v) => v,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn as_i64(&self) -> i64 {
        match self {
            Self::Num(n) => *n,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonVal, String> {
        let mut p = Self {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let v = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing bytes at {}", p.pos));
        }
        Ok(v)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), String> {
        if self.peek() == Some(b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", b as char, self.pos))
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected literal at {}", self.pos))
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_int().map(JsonVal::Num),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn parse_int(&mut self) -> Result<i64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<i64>().map_err(|e| e.to_string())
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(format!("unescaped control byte 0x{b:02x}"));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or("unterminated escape")?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => return Err(format!("unsupported escape \\{}", esc as char)),
                }
            } else {
                let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|e| e.to_string())?;
                let ch = s.chars().next().ok_or("unexpected EOF")?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']', got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => return Err(format!("expected ',' or '}}', got {other:?}")),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1–4: Full Incremental Replay of ALL 4 Flagship `examples/sys/*.noe` Files
// ---------------------------------------------------------------------------

#[test]
fn replay_systems_kernels_1byte_3byte_and_bpe_chunks() {
    verify_flagship_example_all_chunkings("systems_kernels.noe", 6);
}

#[test]
fn replay_json_parser_1byte_3byte_and_bpe_chunks() {
    verify_flagship_example_all_chunkings("json_parser.noe", 2);
}

#[test]
fn replay_swisstable_1byte_3byte_and_bpe_chunks() {
    verify_flagship_example_all_chunkings("swisstable.noe", 2);
}

#[test]
fn replay_quicksort_1byte_3byte_and_bpe_chunks() {
    verify_flagship_example_all_chunkings("quicksort.noe", 10);
}

// ---------------------------------------------------------------------------
// 5: Full-Feature Replay (Cells, Align Schema, SoA, Res, Own, SIMD, Contracts)
// ---------------------------------------------------------------------------

#[test]
fn replay_full_feature_module_simd_soa_res_own_q8_contracts_byte_by_byte() {
    let payload = base85::encode(&[10, 20, 30, 40, 50, 60, 70, 80]);
    let src = format!(
        "!N2\n\
         ~0:2x4:0.25:-1.5|{payload}\n\
         schema align(64) Particle\n\
           px:f32\n\
           vx:f32\n\
           tag:u32\n\
         end\n\
         \n\
         fn helper_res %0:ro<f32> %1:usize -> res<f32, u32>\n\
           %2:usize = len %0\n\
           %3:bool = lt %1 %2\n\
           if_cond %3\n\
             %4:f32 = ld %0 %1\n\
             %5:res<f32, u32> = ok %4\n\
             ret %5\n\
           end\n\
           %6:res<f32, u32> = err 404\n\
           ret %6\n\
         end\n\
         \n\
         fn simd_soa_pipeline %0:soa_mut<Particle> %1:ro<f32> %2:usize -> res<f32, u32>\n\
           requires <= 4 len(%1)\n\
           requires <= 4 len(%0)\n\
           requires < %2 len(%1)\n\
           %3:res<f32, u32> = call helper_res %1 %2\n\
           try_ret %4:f32 %3\n\
           col_mut %5:mut<f32> %0 px\n\
           col_ro %6:ro<f32> %0 vx\n\
           %7:vec<f32, 4> = v_load %5 0\n\
           %8:vec<f32, 4> = v_load %6 0\n\
           %9:vec<f32, 4> = v_splat f32 4 %4\n\
           %10:vec<f32, 4> = v_fma %8 %9 %7\n\
           %11:vec<i32, 4> = v_cmp_lt %7 %10\n\
           %12:vec<f32, 4> = v_select %11 %10 %7\n\
           %13:vec<f32, 4> = v_shuffle %12 %7 3,2,1,0\n\
           v_store %5 0 %13\n\
           %14:f32 = v_hadd %13\n\
           %15:f32 = v_extract %13 2\n\
           %16:f32 = q8_ld ~0 1 3\n\
           %17:f32 = add %14 %15\n\
           %18:f32 = add %17 %16\n\
           own_alloc align(32) %19:own<f32> 4\n\
           own_mut %20:mut<f32> %19\n\
           st %20 0 %18\n\
           own_ro %21:ro<f32> %19\n\
           %22:f32 = ld %21 0\n\
           own_move %23:own<f32> %19\n\
           own_free %23\n\
           %24:res<f32, u32> = ok %22\n\
           ret %24\n\
         end\n"
    );

    // Confirm compiler accepts this entire program cleanly
    let module = parse_sys_noe(&src).expect("full-feature module must parse");
    verify_sys_module(&module).expect("full-feature module must verify");

    // Replay byte-by-byte and in 3-byte & BPE chunks
    let eng = replay_fixed_chunks(&src, 1);
    assert!(eng.schemas().contains_key("Particle"));
    assert_eq!(eng.schemas()["Particle"].align, Some(64));
    assert!(eng.cells().contains_key(&0));
    assert_eq!(eng.cells()[&0].rows, 2);
    assert_eq!(eng.cells()[&0].cols, 4);
    assert_eq!(eng.functions().len(), 2);

    let _ = replay_fixed_chunks(&src, 3);
    let _ = replay_random_bpe_chunks(&src, 0xF00D_1234);
}

// ---------------------------------------------------------------------------
// 6: Token-by-Token Constrained Sampling Simulation (filter_vocab -> 0 Errors!)
// ---------------------------------------------------------------------------

#[test]
fn constrained_sampling_simulation_generates_verified_n2_programs() {
    // Realistic mixed LLM vocabulary containing BOTH valid tokens AND poisoned distractors:
    // - invalid/undefined registers (%99, %50, %0 when wrong type)
    // - wrong types (i64, bool, ro<f32>, mut<u8>)
    // - illegal/hallucinated opcodes (fadd, store, mov, jmp, unsafe)
    // - type-incompatible opcodes (and/shl on f32, sqrt on u64, st on ro<f32>)
    // - undeclared schema fields (bad_field, ghost) and undeclared cells (~9)
    let vocab: Vec<&str> = vec![
        // Poisoned / hallucinated opcodes & tokens (MUST NEVER PASS filter_vocab!)
        "unsafe ",
        "fadd ",
        "mov ",
        "jmp ",
        "st ",
        "set ",
        "own_free ",
        "try_ret ",
        "break_loop\n",
        "continue_loop\n",
        "col_mut ",
        "q8_ld ",
        "~9 ",
        "bad_field\n",
        "ghost\n",
        "%99",
        "%50",
        "%99 ",
        "%50 ",
        // Valid & invalid registers for type-filtering
        "%0",
        "%1",
        "%2",
        "%3",
        "%4",
        "%5",
        "%6",
        "%7",
        "%8",
        "%9",
        "%0 ",
        "%1 ",
        "%2 ",
        "%3 ",
        "%4 ",
        "%5 ",
        // Fresh typed SSA bindings (including duplicate %0/%1/%2 distractors!)
        "  %0:f32 = ",
        "  %1:f32 = ",
        "  %2:f32 = ",
        "  %3:f32 = ",
        "  %4:f32 = ",
        "  %5:f32 = ",
        "  %6:f32 = ",
        "  %3:bool = ",
        "  %4:bool = ",
        "  %5:bool = ",
        "  %3:u32 = ",
        "  %4:u32 = ",
        "  %5:u32 = ",
        "  %6:u32 = ",
        // Opcodes (mix of float-only, int-only, cmp, bitwise, unary, sel)
        "add ",
        "sub ",
        "mul ",
        "min ",
        "max ",
        "fma ",
        "clamp ",
        "neg ",
        "abs ",
        "sqrt ",
        "sin ",
        "cos ",
        "tanh ",
        "and ",
        "or ",
        "xor ",
        "shl ",
        "shr ",
        "not ",
        "eq ",
        "lt ",
        "le ",
        "sel ",
        "cast f32 ",
        "cast u32 ",
        "const ",
        // Literals (mix of float, int, negative, bool)
        "0.0",
        "1.5",
        "-2.5",
        "0",
        "1",
        "42",
        "-7",
        "true",
        "false",
        // Structural delimiters & terminators
        " ",
        "\n",
        "  ret ",
        "end\n",
    ];

    // Generate 12 complete, distinct `!N2` functions using pure `filter_vocab`-masked sampling
    // over the poisoned vocabulary and prove 100% pass `parse_sys_noe` + `verify_sys_module`!
    for trial in 0..12u64 {
        let mut rng = Rng::new(0xC0DE_0001 + trial * 7919);
        let prefix = if trial % 2 == 0 {
            "!N2\nfn sampled_f32 %0:f32 %1:f32 %2:u32 -> f32\n"
        } else {
            "!N2\nfn sampled_u32 %0:u32 %1:u32 %2:f32 -> u32\n"
        };

        let mut eng = MaskEngine::new();
        eng.advance(prefix).expect("prefix must be valid");
        let mut program = prefix.to_string();

        // Constrained sampling loop: pick ONLY from `filter_vocab` results!
        let mut steps = 0usize;
        let mut lines_emitted = 0usize;
        while !eng.is_complete() && steps < 120 {
            steps += 1;
            let allowed_ids = eng.filter_vocab(&vocab);
            assert!(
                !allowed_ids.is_empty(),
                "dead-end reached during constrained sampling at trial={trial}, step={steps}, program:\n{program}"
            );

            // Verify NO hallucinated/invalid token EVER survived `filter_vocab`
            let cont = eng.allowed_continuations();
            for &id in &allowed_ids {
                let tok = vocab[id];
                assert!(
                    !matches!(
                        tok,
                        "unsafe "
                            | "fadd "
                            | "mov "
                            | "jmp "
                            | "st "
                            | "set "
                            | "own_free "
                            | "try_ret "
                            | "break_loop\n"
                            | "continue_loop\n"
                            | "col_mut "
                            | "q8_ld "
                            | "~9 "
                            | "bad_field\n"
                            | "ghost\n"
                            | "%99 "
                            | "%50 "
                            | "  %0:f32 = "
                            | "  %1:f32 = "
                            | "  %2:f32 = "
                    ),
                    "poisoned token {tok:?} illegally accepted at trial={trial} step={steps}!\n{program}"
                );
                if !cont.allows_fresh_register {
                    assert!(
                        tok != "%99" && tok != "%50",
                        "undefined register {tok:?} illegally accepted at non-LHS slot {} (trial={trial} step={steps})!\n{program}",
                        cont.slot
                    );
                }
            }

            // Exclude bare `%k` prefixes at `stmt_head` (since vocab provides full `  %k:ty = ` bindings)
            let sample_ids: Vec<usize> = allowed_ids
                .iter()
                .copied()
                .filter(|&i| !(cont.slot == "stmt_head" && vocab[i].starts_with('%')))
                .collect();

            let ends_with_ws = program.ends_with(' ') || program.ends_with('\n');
            let ends_with_digit = program.as_bytes().last().is_some_and(u8::is_ascii_digit);

            // Steer gently so each trial emits 3..=4 SSA instructions before `ret` + `end\n`
            let chosen_tok = if lines_emitted >= 4 {
                if let Some(&id) = sample_ids.iter().find(|&&i| vocab[i] == "end\n") {
                    vocab[id]
                } else if let Some(&id) = sample_ids.iter().find(|&&i| vocab[i] == "  ret ") {
                    vocab[id]
                } else if let Some(&id) = sample_ids.iter().find(|&&i| vocab[i] == "\n") {
                    vocab[id]
                } else if !ends_with_ws && ends_with_digit {
                    if let Some(&id) = sample_ids.iter().find(|&&i| vocab[i] == " ") {
                        vocab[id]
                    } else {
                        vocab[sample_ids[rng.gen_range(sample_ids.len())]]
                    }
                } else {
                    let pool: Vec<usize> = sample_ids
                        .iter()
                        .copied()
                        .filter(|&i| !(ends_with_ws && vocab[i] == " "))
                        .collect();
                    let pool = if pool.is_empty() { &sample_ids } else { &pool };
                    vocab[pool[rng.gen_range(pool.len())]]
                }
            } else if !ends_with_ws && ends_with_digit {
                // Close out a completed literal/register token with `\n` (if line complete) or `" "`
                if let Some(&id) = sample_ids.iter().find(|&&i| vocab[i] == "\n") {
                    vocab[id]
                } else if let Some(&id) = sample_ids.iter().find(|&&i| vocab[i] == " ") {
                    vocab[id]
                } else {
                    vocab[sample_ids[rng.gen_range(sample_ids.len())]]
                }
            } else {
                // While building body, avoid consecutive spaces and avoid early `  ret ` / `end\n`
                let filtered: Vec<usize> = sample_ids
                    .iter()
                    .copied()
                    .filter(|&i| {
                        let t = vocab[i];
                        !(ends_with_ws && t == " ")
                            && !(lines_emitted < 3 && (t == "  ret " || t == "end\n"))
                    })
                    .collect();
                let pool = if filtered.is_empty() {
                    &sample_ids
                } else {
                    &filtered
                };
                vocab[pool[rng.gen_range(pool.len())]]
            };

            eng.advance(chosen_tok).unwrap_or_else(|e| {
                panic!("filter_vocab accepted {chosen_tok:?} but advance rejected it: {e}")
            });
            program.push_str(chosen_tok);
            if chosen_tok.ends_with('\n') {
                lines_emitted += 1;
            }
        }

        assert!(
            eng.is_complete(),
            "trial {trial} did not finish within 120 steps:\n{program}"
        );
        let parsed = parse_sys_noe(&program)
            .unwrap_or_else(|e| panic!("trial {trial} failed parse_sys_noe: {e}\n{program}"));
        verify_sys_module(&parsed)
            .unwrap_or_else(|e| panic!("trial {trial} failed verify_sys_module: {e}\n{program}"));
    }
}

// ---------------------------------------------------------------------------
// 7–19: Exact Rejection Tests for Every Static Safety & Typing Invariant
// ---------------------------------------------------------------------------

#[test]
fn rejects_undefined_register_immediately_and_preserves_state() {
    let mut eng = MaskEngine::new();
    eng.advance("!N2\nfn f %0:f32 %1:f32 -> f32\n  %2:f32 = add %0 ")
        .unwrap();
    let before = eng.snapshot();

    // `%9` cannot prefix any defined f32 register (`%0`, `%1`) -> rejected immediately even without space
    let err = eng.advance("%9").unwrap_err();
    assert_eq!(err.kind, MaskErrorKind::UndefinedRegister);
    assert_eq!(
        eng.snapshot(),
        before,
        "failed advance must roll back cleanly"
    );

    // `%2` is the LHS being defined right now (not yet defined!) -> rejected!
    let err2 = eng.advance("%2 ").unwrap_err();
    assert_eq!(err2.kind, MaskErrorKind::UndefinedRegister);

    // Out-of-scope register from closed `for_range` is rejected as undefined!
    let mut eng2 = MaskEngine::new();
    eng2.advance(
        "!N2\nfn g %0:usize -> usize\n  for_range %1 0 %0\n    %2:usize = add %1 1\n  end\n",
    )
    .unwrap();
    assert!(!eng2.defined_registers().contains_key(&1));
    assert!(!eng2.defined_registers().contains_key(&2));
    let err3 = eng2.advance("  ret %1\n").unwrap_err();
    assert_eq!(err3.kind, MaskErrorKind::UndefinedRegister);
    let err4 = eng2.advance("  ret %2\n").unwrap_err();
    assert_eq!(err4.kind, MaskErrorKind::UndefinedRegister);
}

#[test]
fn rejects_ssa_duplicate_definition_across_params_and_closed_scopes() {
    let mut eng = MaskEngine::new();
    eng.advance("!N2\nfn f %0:f32 %1:f32 -> f32\n").unwrap();

    // Redefining param `%0`
    let err = eng.advance("  %0:f32 = add %0 %1\n").unwrap_err();
    assert_eq!(err.kind, MaskErrorKind::DuplicateSsaRegister);

    // Redefining a register in `for_range` loop index
    let err2 = eng.advance("  for_range %1 0 10\n").unwrap_err();
    assert_eq!(err2.kind, MaskErrorKind::DuplicateSsaRegister);

    // Redefining a register that was defined inside a now-closed `for_range` (SSA single-assignment)
    eng.advance("  for_range %2 0 10\n    %3:usize = add %2 1\n  end\n")
        .unwrap();
    let err3 = eng.advance("  %2:f32 = const 1.0\n").unwrap_err();
    assert_eq!(err3.kind, MaskErrorKind::DuplicateSsaRegister);
    let err4 = eng.advance("  %3:f32 = const 1.0\n").unwrap_err();
    assert_eq!(err4.kind, MaskErrorKind::DuplicateSsaRegister);

    // Duplicate parameter register in `fn` header
    let mut eng2 = MaskEngine::new();
    eng2.advance("!N2\nfn dup %0:f32 ").unwrap();
    let err5 = eng2.advance("%0:u32 -> f32\n").unwrap_err();
    assert_eq!(err5.kind, MaskErrorKind::DuplicateSsaRegister);

    // Duplicate left/right targets in `split_mut`
    let mut eng3 = MaskEngine::new();
    eng3.advance("!N2\nfn sp %0:mut<f32> -> void\n  split_mut %0 1 -> %1 ")
        .unwrap();
    let err6 = eng3.advance("%1\n").unwrap_err();
    assert_eq!(err6.kind, MaskErrorKind::DuplicateSsaRegister);

    // Reduce idx_reg colliding with reduce dst_reg
    let mut eng4 = MaskEngine::new();
    eng4.advance("!N2\nfn rd %0:usize -> f32\n  %1:f32 = reduce_add 0.0 %0 ")
        .unwrap();
    let err7 = eng4.advance("%1\n").unwrap_err();
    assert_eq!(err7.kind, MaskErrorKind::DuplicateSsaRegister);
}

#[test]
fn rejects_set_on_immutable_ssa_and_allows_var_mutation() {
    let mut eng = MaskEngine::new();
    eng.advance("!N2\nfn f %0:f32 -> f32\n  %1:f32 = add %0 1.0\n")
        .unwrap();

    // No mutable `var` in scope yet -> `set` rejected
    let err = eng.advance("  set %1 = 2.0\n").unwrap_err();
    assert_eq!(err.kind, MaskErrorKind::ImmutableRegisterSet);

    // Declare mutable `var %2:f32 = %1`
    eng.advance("  var %2:f32 = %1\n").unwrap();
    assert!(eng.defined_registers()[&2].mutable);
    assert!(!eng.defined_registers()[&1].mutable);

    // Trying to `set` immutable `%0` or `%1` when `%2` IS mutable -> rejected!
    let err2 = eng.advance("  set %0 = 2.0\n").unwrap_err();
    assert_eq!(err2.kind, MaskErrorKind::ImmutableRegisterSet);
    let err3 = eng.advance("  set %1 = 2.0\n").unwrap_err();
    assert_eq!(err3.kind, MaskErrorKind::ImmutableRegisterSet);

    // Mutating `%2` with wrong type -> rejected!
    let err4 = eng.advance("  set %2 = 42\n").unwrap_err();
    assert_eq!(err4.kind, MaskErrorKind::TypeMismatch);

    // Mutating `%2` with valid `f32` -> accepted!
    eng.advance("  set %2 = 3.5\n  ret %2\nend\n").unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_ro_slice_mutation_in_st_vstore_and_split_mut() {
    // Function with ONLY ro<f32>
    let mut eng = MaskEngine::new();
    eng.advance("!N2\nfn ro_only %0:ro<f32> -> void\n").unwrap();
    assert_eq!(
        eng.advance("  st %0 0 1.0\n").unwrap_err().kind,
        MaskErrorKind::CapabilityViolation
    );
    assert_eq!(
        eng.advance("  split_mut %0 1 -> %1 %2\n").unwrap_err().kind,
        MaskErrorKind::CapabilityViolation
    );

    // Function with BOTH ro<f32> (%0) and mut<f32> (%1) + vec<f32, 4> (%2)
    let mut eng2 = MaskEngine::new();
    eng2.advance(
        "!N2\nfn mixed %0:ro<f32> %1:mut<f32> -> void\n  %2:vec<f32, 4> = v_splat f32 4 1.0\n",
    )
    .unwrap();
    assert_eq!(
        eng2.advance("  st %0 0 1.0\n").unwrap_err().kind,
        MaskErrorKind::CapabilityViolation
    );
    assert_eq!(
        eng2.advance("  v_store %0 0 %2\n").unwrap_err().kind,
        MaskErrorKind::CapabilityViolation
    );
    assert_eq!(
        eng2.advance("  split_mut %0 1 -> %3 %4\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::CapabilityViolation
    );

    // Valid on `%1:mut<f32>`, then reuse of consumed `%1` rejected as AliasViolation!
    eng2.advance("  split_mut %1 4 -> %3 %4\n").unwrap();
    assert_eq!(
        eng2.advance("  st %1 0 1.0\n").unwrap_err().kind,
        MaskErrorKind::AliasViolation
    );
    eng2.advance("  st %3 0 1.0\n  v_store %4 0 %2\n  ret\nend\n")
        .unwrap();
    assert!(eng2.is_complete());
}

#[test]
fn rejects_binary_and_cmp_type_mismatches() {
    let mut eng = MaskEngine::new();
    eng.advance("!N2\nfn f %0:f32 %1:u64 %2:bool %3:i32 -> bool\n")
        .unwrap();

    // Binary ALU: float + u64
    assert_eq!(
        eng.advance("  %4:f32 = add %0 %1\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // Binary ALU: int literal where f32 expected
    assert_eq!(
        eng.advance("  %4:f32 = add %0 1\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // Binary ALU: float literal where u64 expected
    assert_eq!(
        eng.advance("  %4:u64 = add %1 1.0\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // Binary ALU: negative literal where unsigned u64 expected
    assert_eq!(
        eng.advance("  %4:u64 = add %1 -1\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // Bitwise `and` on `f32`
    assert_eq!(
        eng.advance("  %4:f32 = and %0 %0\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // Float-only `atan2` on `i32`
    assert_eq!(
        eng.advance("  %4:i32 = atan2 %3 %3\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // `cmp` bound to non-bool (`i32`)
    assert_eq!(
        eng.advance("  %4:i32 = lt %3 10\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // `cmp` comparing `f32` and `u64`
    assert_eq!(
        eng.advance("  %4:bool = lt %0 %1\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // `cmp` comparing negative literal with unsigned `u64`
    assert_eq!(
        eng.advance("  %4:bool = eq -5 %1\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // `ret` wrong scalar type (returning `f32` in `-> bool` fn)
    assert_eq!(
        eng.advance("  ret %0\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // Valid `cmp` + `ret`
    eng.advance("  %4:bool = lt -5 %3\n  ret %4\nend\n")
        .unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_simd_lane_element_mask_extract_and_shuffle_mismatches() {
    let mut eng = MaskEngine::new();
    eng.advance(
        "!N2\n\
         fn simd_chk %0:ro<f32> %1:mut<u32> -> f32\n\
           %2:vec<f32, 4> = v_splat f32 4 1.0\n\
           %3:vec<f32, 8> = v_splat f32 8 2.0\n\
           %4:vec<u32, 4> = v_splat u32 4 7\n",
    )
    .unwrap();

    // Invalid SIMD lane count (3) and invalid lane type (bool)
    assert_eq!(
        eng.advance("  %5:vec<f32, 3> = v_splat f32 3 1.0\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    assert_eq!(
        eng.advance("  %5:vec<bool, 4> = v_splat bool 4 true\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // Lane count mismatch in v_add (4 vs 8)
    assert_eq!(
        eng.advance("  %5:vec<f32, 4> = v_add %2 %3\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // Element type mismatch in v_add (f32 vs u32)
    assert_eq!(
        eng.advance("  %5:vec<f32, 4> = v_add %2 %4\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // Bitwise `v_and` forbidden on float vectors
    assert_eq!(
        eng.advance("  %5:vec<f32, 4> = v_and %2 %2\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // `v_fma` forbidden on integer vectors
    assert_eq!(
        eng.advance("  %5:vec<u32, 4> = v_fma %4 %4 %4\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // `v_load` slice element mismatch (u32 slice into vec<f32, 4>)
    assert_eq!(
        eng.advance("  %5:vec<f32, 4> = v_load %1 0\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // `v_store` vector element mismatch (vec<f32, 4> into mut<u32>)
    assert_eq!(
        eng.advance("  v_store %1 0 %2\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // `v_cmp_lt` wrong mask destination type (must be vec<i32, 4> for vec<f32, 4>, not vec<i64, 4>)
    assert_eq!(
        eng.advance("  %5:vec<i64, 4> = v_cmp_lt %2 %2\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // `v_extract` out-of-range lane index (4 >= 4)
    assert_eq!(
        eng.advance("  %5:f32 = v_extract %2 4\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // `v_shuffle` out-of-range lane index (8 >= 2*4) & wrong lane count (3 != 4)
    assert_eq!(
        eng.advance("  %5:vec<f32, 4> = v_shuffle %2 %2 0,1,2,8\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    assert_eq!(
        eng.advance("  %5:vec<f32, 4> = v_shuffle %2 %2 0,1,2\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // `v_splat` header mismatch (`v_splat f32 8` for `vec<f32, 4>`)
    assert_eq!(
        eng.advance("  %5:vec<f32, 4> = v_splat f32 8 1.0\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );

    // Valid extract + return
    eng.advance("  %5:f32 = v_extract %2 3\n  ret %5\nend\n")
        .unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_own_use_after_move_double_free_dangling_borrow_and_leak() {
    let mut eng = MaskEngine::new();
    eng.advance(
        "!N2\n\
         fn own_test -> void\n\
           own_alloc %0:own<f32> 4\n\
           own_alloc %1:own<f32> 4\n\
           own_ro %2:ro<f32> %0\n\
           %3:f32 = ld %2 0\n\
           own_move %4:own<f32> %0\n",
    )
    .unwrap();

    // `%0` is now moved (`moved_or_freed == true`)
    assert!(eng.defined_registers()[&0].moved_or_freed);
    assert!(!eng.defined_registers()[&4].moved_or_freed);

    // Use-after-move in `own_move`, `own_free`, `own_ro`, `len`
    assert_eq!(
        eng.advance("  own_move %5:own<f32> %0\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );
    assert_eq!(
        eng.advance("  own_free %0\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );
    assert_eq!(
        eng.advance("  own_ro %5:ro<f32> %0\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );
    assert_eq!(
        eng.advance("  %5:usize = len %0\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );

    // Dangling borrow `%2` revoked after `%0` was moved
    assert_eq!(
        eng.advance("  %5:f32 = ld %2 0\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );

    // Memory leak on `ret` or `end` while `%1` and `%4` are still live
    assert_eq!(
        eng.advance("  ret\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );
    assert_eq!(
        eng.advance("end\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );

    // Double-free: free `%4`, then try freeing `%4` again
    eng.advance("  own_free %4\n").unwrap();
    assert!(eng.defined_registers()[&4].moved_or_freed);
    assert_eq!(
        eng.advance("  own_free %4\n").unwrap_err().kind,
        MaskErrorKind::OwnershipViolation
    );

    // Free remaining `%1`, now `ret` + `end` succeed
    eng.advance("  own_free %1\n  ret\nend\n").unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_soa_unknown_field_wrong_type_readonly_col_mut_and_alias() {
    let mut eng = MaskEngine::new();
    eng.advance(
        "!N2\n\
         schema Tick\n\
           ts:u64\n\
           price:f32\n\
         end\n\
         fn soa_chk %0:soa_ro<Tick> %1:soa_mut<Tick> -> void\n",
    )
    .unwrap();

    // Unknown field name
    assert_eq!(
        eng.advance("  col_ro %2:ro<f32> %0 nope\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::UnknownSchemaOrField
    );
    // Wrong column type (`ts` is `u64`, not `f32`)
    assert_eq!(
        eng.advance("  col_ro %2:ro<f32> %0 ts\n").unwrap_err().kind,
        MaskErrorKind::UnknownSchemaOrField
    );
    // `col_mut` on `soa_ro<Tick>` (`%0`)
    assert_eq!(
        eng.advance("  col_mut %2:mut<f32> %0 price\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::CapabilityViolation
    );
    // Valid `col_mut` on `%1.price`, then conflicting `col_ro` / second `col_mut` on `%1.price`
    eng.advance("  col_mut %2:mut<f32> %1 price\n").unwrap();
    assert_eq!(
        eng.advance("  col_ro %3:ro<f32> %1 price\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::AliasViolation
    );
    assert_eq!(
        eng.advance("  col_mut %3:mut<f32> %1 price\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::AliasViolation
    );

    // Different column (`ts:u64`) on `%1` is disjoint and legal!
    eng.advance("  col_ro %3:ro<u64> %1 ts\n  ret\nend\n")
        .unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_q8_ld_unknown_cell_and_validates_base85_cell_defs() {
    // Rejects `q8_ld` when NO cells are declared
    let mut eng0 = MaskEngine::new();
    eng0.advance("!N2\nfn no_cells -> f32\n").unwrap();
    assert_eq!(
        eng0.advance("  %0:f32 = q8_ld ~0 0 0\n").unwrap_err().kind,
        MaskErrorKind::UnknownCell
    );

    // Rejects malformed Base85 byte count mismatch (2x2 expects 4 bytes -> 5 b85 chars, not 10)
    let mut eng_bad = MaskEngine::new();
    eng_bad.advance("!N2\n").unwrap();
    let bad_payload = base85::encode(&[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(eng_bad
        .advance(&format!("~0:2x2:1.0:0.0|{bad_payload}\n"))
        .is_err());

    // Valid cell `~0` declared -> rejects `~1`, rejects binding to `u32`, accepts `~0` to `f32`
    let ok_payload = base85::encode(&[1, 2, 3, 4]);
    let mut eng = MaskEngine::new();
    eng.advance(&format!(
        "!N2\n~0:2x2:0.5:0.0|{ok_payload}\nfn use_cell -> f32\n"
    ))
    .unwrap();
    assert_eq!(
        eng.advance("  %0:f32 = q8_ld ~1 0 0\n").unwrap_err().kind,
        MaskErrorKind::UnknownCell
    );
    assert_eq!(
        eng.advance("  %0:u32 = q8_ld ~0 0 0\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    eng.advance("  %0:f32 = q8_ld ~0 1 1\n  ret %0\nend\n")
        .unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_call_arity_type_and_linear_alias_mismatches() {
    let mut eng = MaskEngine::new();
    eng.advance(
        "!N2\n\
         fn add2 %0:f32 %1:u64 -> f32\n\
           ret %0\n\
         end\n\
         fn touch_slices %0:mut<f32> %1:ro<f32> -> void\n\
           ret\n\
         end\n\
         fn caller %0:mut<f32> %1:mut<f32> %2:f32 %3:u64 -> f32\n",
    )
    .unwrap();

    // Unknown function
    assert_eq!(
        eng.advance("  %4:f32 = call ghost %2 %3\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::UnknownFunction
    );
    // Return type mismatch (`add2` returns `f32`, bound to `u64`)
    assert_eq!(
        eng.advance("  %4:u64 = call add2 %2 %3\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::UnknownFunction
    );
    // Too few args
    assert_eq!(
        eng.advance("  %4:f32 = call add2 %2\n").unwrap_err().kind,
        MaskErrorKind::ArityMismatch
    );
    // Too many args
    assert_eq!(
        eng.advance("  %4:f32 = call add2 %2 %3 %3\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::ArityMismatch
    );
    // Wrong arg type (`f32` passed where `u64` expected)
    assert_eq!(
        eng.advance("  %4:f32 = call add2 %2 %2\n")
            .unwrap_err()
            .kind,
        MaskErrorKind::TypeMismatch
    );
    // Linear alias violation: same `mut<f32>` `%0` passed as both `mut<f32>` and `ro<f32>`
    assert_eq!(
        eng.advance("  call touch_slices %0 %0\n").unwrap_err().kind,
        MaskErrorKind::AliasViolation
    );

    // Valid calls (including `mut<f32>` -> `ro<f32>` coercion on distinct `%1`!)
    eng.advance("  call touch_slices %0 %1\n  %4:f32 = call add2 %2 %3\n  ret %4\nend\n")
        .unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_try_ret_error_and_ok_type_mismatches() {
    // `try_ret` inside a non-`res` function
    let mut eng0 = MaskEngine::new();
    eng0.advance("!N2\nfn non_res %0:res<u64, u32> -> u64\n")
        .unwrap();
    assert_eq!(
        eng0.advance("  try_ret %1:u64 %0\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );

    // `try_ret` with mismatched error type (`res<u64, i32>` inside `-> res<f32, u32>`)
    let mut eng = MaskEngine::new();
    eng.advance("!N2\nfn res_fn %0:res<u64, i32> %1:res<u64, u32> -> res<f32, u32>\n")
        .unwrap();
    assert_eq!(
        eng.advance("  try_ret %2:u64 %0\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );
    // `try_ret` with mismatched ok type (`%2:f32` when `%1` has ok type `u64`)
    assert_eq!(
        eng.advance("  try_ret %2:f32 %1\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );

    // Valid `try_ret` on `%1:res<u64, u32>`
    eng.advance(
        "  try_ret %2:u64 %1\n\
           %3:f32 = cast f32 %2\n\
           %4:res<f32, u32> = ok %3\n\
           ret %4\n\
         end\n",
    )
    .unwrap();
    assert!(eng.is_complete());
}

#[test]
fn rejects_side_effects_and_loop_ctrl_inside_reduce_blocks() {
    let mut eng = MaskEngine::new();
    eng.advance(
        "!N2\n\
         schema S\n\
           x:f32\n\
         end\n\
         fn noop -> void\n\
           ret\n\
         end\n\
         fn red_fn %0:mut<f32> %1:soa_mut<S> %2:own<f32> -> f32\n\
           %3:usize = len %0\n\
           %4:f32 = reduce_add 0.0 %3 %5\n",
    )
    .unwrap();
    assert!(eng.in_reduce());

    // Every impure statement is rejected with PurityViolation inside `reduce_add`
    for bad_line in [
        "    st %0 %5 1.0\n",
        "    ret 0.0\n",
        "    guard <= %5 %3\n",
        "    guard_pow2 %3\n",
        "    own_free %2\n",
        "    own_alloc %6:own<f32> 4\n",
        "    split_mut %0 1 -> %6 %7\n",
        "    col_mut %6:mut<f32> %1 x\n",
        "    call noop\n",
        "    break_loop\n",
        "    continue_loop\n",
    ] {
        let err = eng.advance(bad_line).unwrap_err();
        assert_eq!(
            err.kind,
            MaskErrorKind::PurityViolation,
            "expected PurityViolation for {bad_line:?}, got {err:?}"
        );
    }

    // `end` cannot close a `reduce_*` block (`yield` is required)
    assert_eq!(
        eng.advance("  end\n").unwrap_err().kind,
        MaskErrorKind::ControlFlowError
    );

    // Wrong yield type (`usize` instead of `f32`)
    assert_eq!(
        eng.advance("    yield %5\n").unwrap_err().kind,
        MaskErrorKind::TypeMismatch
    );

    // Valid pure load + yield + cleanup + return
    eng.advance(
        "    %6:f32 = ld %0 %5\n\
           yield %6\n\
           own_free %2\n\
           ret %4\n\
         end\n",
    )
    .unwrap();
    assert!(!eng.in_reduce());
    assert!(eng.is_complete());
}

#[test]
fn unclosed_blocks_and_missing_return_are_not_complete() {
    // Header only -> not complete (needs at least 1 fn)
    let mut e = MaskEngine::new();
    assert_eq!(e.advance("!N2\n").unwrap(), AdvanceStatus::InProgress);
    assert!(!e.is_complete());

    // Unclosed schema -> not complete
    e.advance("schema P\n  x:f32\n").unwrap();
    assert!(!e.is_complete());
    e.advance("end\n").unwrap();
    assert!(!e.is_complete());

    // Unclosed fn -> not complete
    e.advance("fn f %0:usize -> usize\n").unwrap();
    assert!(!e.is_complete());

    // Closing non-void fn without `ret` -> rejected!
    assert_eq!(
        e.advance("end\n").unwrap_err().kind,
        MaskErrorKind::ControlFlowError
    );

    // Unclosed for_range, while_lt, if_cond, reduce_add -> not complete
    e.advance("  for_range %1 0 %0\n").unwrap();
    assert!(!e.is_complete());
    e.advance("    while_lt 0 %1\n").unwrap();
    assert!(!e.is_complete());
    e.advance("      if_cond true\n").unwrap();
    assert!(!e.is_complete());
    e.advance("        %2:usize = reduce_add 0 %0 %3\n")
        .unwrap();
    assert!(!e.is_complete());
    e.advance("          yield %3\n      end\n    end\n  end\n")
        .unwrap();
    assert!(!e.is_complete());

    // Return + closing `end` (even without trailing newline) -> complete!
    assert_eq!(e.advance("  ret %0\nend").unwrap(), AdvanceStatus::Complete);
    assert!(e.is_complete());
}

// ---------------------------------------------------------------------------
// 20–24: AllowedContinuations, Snapshot/Rollback, JSON State, Contracts, Backcompat
// ---------------------------------------------------------------------------

#[test]
fn allowed_continuations_reports_exact_registers_types_and_opcodes_at_every_slot() {
    let mut eng = MaskEngine::new();

    // Slot 1: Header
    let c0 = eng.allowed_continuations();
    assert_eq!(c0.slot, "header");
    assert_eq!(c0.keywords, vec!["!N2"]);
    assert!(!c0.allows_eof);

    // Setup schema + reflex cell + helper fn + active fn
    let b85 = base85::encode(&[1, 2, 3, 4]);
    eng.advance(&format!(
        "!N2\n\
         ~7:2x2:1.0:0.0|{b85}\n\
         schema Quote\n\
           ts:u64\n\
           bid:f32\n\
           ask:f32\n\
         end\n\
         fn scale_f32 %0:f32 -> f32\n\
           ret %0\n\
         end\n\
         fn inspect %0:ro<f32> %1:mut<f32> %2:soa_ro<Quote> %3:f32 %4:u64 -> f32\n\
           var %5:f32 = %3\n"
    ))
    .unwrap();

    // Slot 2: `set ` -> ONLY mutable `%5:f32`!
    let snap = eng.snapshot();
    eng.advance("  set ").unwrap();
    let c_set = eng.allowed_continuations();
    assert_eq!(c_set.slot, "set_target");
    assert_eq!(
        c_set.allowed_registers,
        vec![(5, SysType::Scalar(ScalarType::F32))]
    );

    // Slot 3: `st ` -> ONLY `mut<f32>` (`%1`), NOT `ro<f32>` (`%0`)!
    eng.restore(snap.clone());
    eng.advance("  st ").unwrap();
    let c_st = eng.allowed_continuations();
    assert_eq!(c_st.slot, "store_slice");
    assert_eq!(
        c_st.allowed_registers,
        vec![(1, SysType::MutSlice(ScalarType::F32))]
    );

    // Slot 4: `%6:f32 = ` -> float-compatible RHS opcodes ONLY (`add`, `fma`, `sqrt`, `ld`, `q8_ld`, `call`, ...; NO `and`, `shl`, `eq`, `len`)
    eng.restore(snap.clone());
    eng.advance("  %6:f32 = ").unwrap();
    let c_rhs = eng.allowed_continuations();
    assert_eq!(c_rhs.slot, "rhs_op");
    assert_eq!(c_rhs.expected_type, Some(SysType::Scalar(ScalarType::F32)));
    assert!(c_rhs.keywords.contains(&"add".to_string()));
    assert!(c_rhs.keywords.contains(&"fma".to_string()));
    assert!(c_rhs.keywords.contains(&"q8_ld".to_string()));
    assert!(c_rhs.keywords.contains(&"ld".to_string()));
    assert!(c_rhs.keywords.contains(&"call".to_string()));
    assert!(!c_rhs.keywords.contains(&"and".to_string()));
    assert!(!c_rhs.keywords.contains(&"shl".to_string()));
    assert!(!c_rhs.keywords.contains(&"eq".to_string()));
    assert!(!c_rhs.keywords.contains(&"len".to_string()));

    // Slot 5: `%6:f32 = add ` -> ONLY `f32` registers (`%3`, `%5`) + float literals (NO int/bool literals, NO `%4:u64`)
    eng.advance("add ").unwrap();
    let c_op = eng.allowed_continuations();
    assert_eq!(c_op.slot, "operand");
    assert_eq!(c_op.expected_type, Some(SysType::Scalar(ScalarType::F32)));
    assert_eq!(
        c_op.allowed_registers,
        vec![
            (3, SysType::Scalar(ScalarType::F32)),
            (5, SysType::Scalar(ScalarType::F32)),
        ]
    );
    assert!(c_op.allows_float_literal);
    assert!(!c_op.allows_int_literal);
    assert!(!c_op.allows_bool_literal);

    // Slot 6: `col_ro %6:ro<f32> %2 ` -> ONLY `f32` fields (`bid`, `ask`), NOT `ts:u64`!
    eng.restore(snap.clone());
    eng.advance("  col_ro %6:ro<f32> %2 ").unwrap();
    let c_fld = eng.allowed_continuations();
    assert_eq!(c_fld.slot, "schema_field");
    assert_eq!(c_fld.keywords, vec!["bid".to_string(), "ask".to_string()]);

    // Slot 7: `%6:f32 = q8_ld ` -> ONLY declared cell `~7`!
    eng.restore(snap.clone());
    eng.advance("  %6:f32 = q8_ld ").unwrap();
    let c_cell = eng.allowed_continuations();
    assert_eq!(c_cell.slot, "cell_ref");
    assert_eq!(c_cell.keywords, vec!["~7".to_string()]);

    // Slot 8: `%6:f32 = call ` -> ONLY `f32`-returning callees (`scale_f32`, `inspect`)!
    eng.restore(snap);
    eng.advance("  %6:f32 = call ").unwrap();
    let c_call = eng.allowed_continuations();
    assert_eq!(c_call.slot, "callee");
    assert!(c_call.keywords.contains(&"scale_f32".to_string()));
    assert!(c_call.keywords.contains(&"inspect".to_string()));
}

#[test]
fn snapshot_clone_beam_rollback_and_transactional_advance() {
    let mut base = MaskEngine::new();
    base.advance("!N2\nfn beam %0:f32 %1:f32 -> f32\n").unwrap();
    let snap = base.snapshot();

    // Branch A: add
    let mut beam_a = MaskEngine::from_snapshot(snap.clone());
    beam_a
        .advance("  %2:f32 = add %0 %1\n  ret %2\nend\n")
        .unwrap();
    assert!(beam_a.is_complete());

    // Branch B: fma (independent of beam_a!)
    let mut beam_b = base.clone();
    beam_b
        .advance("  %2:f32 = fma %0 %1 1.0\n  ret %2\nend\n")
        .unwrap();
    assert!(beam_b.is_complete());

    // Multi-line chunk that fails halfway on line 2 MUST roll back ALL of line 1!
    let err = base
        .advance("  %2:f32 = mul %0 %1\n  %3:u64 = add %2 1\n")
        .unwrap_err();
    assert_eq!(err.kind, MaskErrorKind::TypeMismatch);
    assert!(!base.defined_registers().contains_key(&2));
    assert_eq!(base.snapshot(), snap);

    // Restore works cleanly
    beam_a.restore(snap);
    assert!(!beam_a.is_complete());
    assert_eq!(beam_a.defined_registers().len(), 2);
}

#[test]
fn to_json_state_emits_strict_rfc8259_json_and_tracks_live_state() {
    let mut eng = MaskEngine::new();
    eng.advance(
        "!N2\n\
         schema Item\n\
           val:f32\n\
         end\n\
         fn sum_it %0:soa_ro<Item> %1:f32 -> f32\n\
           var %2:f32 = %1\n\
           %3:f32 = add ",
    )
    .unwrap();

    let json_str = eng.to_json_state();
    let parsed = JsonParser::parse(&json_str)
        .unwrap_or_else(|e| panic!("to_json_state emitted invalid JSON: {e}\n{json_str}"));
    let obj = parsed.as_obj();

    assert_eq!(obj["phase"].as_str(), "in_function_body");
    assert!(!obj["complete"].as_bool());
    assert_eq!(obj["current_function"].as_str(), "sum_it");
    assert_eq!(obj["return_type"].as_str(), "f32");
    assert_eq!(obj["scope_depth"].as_i64(), 0);
    assert!(!obj["in_reduce"].as_bool());
    assert_eq!(obj["schemas"].as_arr().len(), 1);
    assert_eq!(obj["schemas"].as_arr()[0].as_str(), "Item");
    assert_eq!(obj["registers"].as_arr().len(), 3);

    let allowed = obj["allowed"].as_obj();
    assert_eq!(allowed["slot"].as_str(), "operand");
    assert_eq!(allowed["expected_type"].as_str(), "f32");
    assert!(allowed["allows_float_literal"].as_bool());
    assert!(!allowed["allows_int_literal"].as_bool());
    let allowed_regs = allowed["allowed_registers"].as_arr();
    assert_eq!(allowed_regs.len(), 2);
    assert_eq!(allowed_regs[0].as_obj()["id"].as_i64(), 1);
    assert_eq!(allowed_regs[1].as_obj()["id"].as_i64(), 2);
}

#[test]
fn contracts_requires_and_ensures_validation() {
    let mut eng = MaskEngine::new();
    eng.advance("!N2\nfn bounded %0:ro<f32> %1:usize %2:f32 -> usize\n")
        .unwrap();
    assert_eq!(eng.phase(), MaskPhase::InFunctionHeaderContracts);

    // Rejects `ret` in `requires`
    assert_eq!(
        eng.advance("  requires <= ret %1\n").unwrap_err().kind,
        MaskErrorKind::ContractError
    );
    // Rejects non-`usize` param `%2:f32` in `requires`
    assert_eq!(
        eng.advance("  requires <= %2 10\n").unwrap_err().kind,
        MaskErrorKind::ContractError
    );
    // Rejects `len(%1)` on scalar param
    assert_eq!(
        eng.advance("  requires <= len(%1) 10\n").unwrap_err().kind,
        MaskErrorKind::ContractError
    );
    // Rejects `ensures` that does not mention `ret`
    assert_eq!(
        eng.advance("  ensures <= %1 len(%0)\n").unwrap_err().kind,
        MaskErrorKind::ContractError
    );

    // Valid `requires` and `ensures`
    eng.advance(
        "  requires pow2 len(%0)\n\
           requires <= %1 len(%0)\n\
           ensures <= ret len(%0)\n\
           %3:usize = const %1\n",
    )
    .unwrap();
    assert_eq!(eng.phase(), MaskPhase::InFunctionBody);

    // Rejects `requires` after executable statement
    assert_eq!(
        eng.advance("  requires <= 0 %1\n").unwrap_err().kind,
        MaskErrorKind::ContractError
    );

    eng.advance("  ret %3\nend\n").unwrap();
    assert!(eng.is_complete());
}

#[test]
fn gbnf_and_prompt_card_preserved_and_example_replays_cleanly() {
    let gbnf = emit_n2_gbnf();
    assert!(gbnf.contains("root ::="));
    assert!(gbnf.contains("reduce-block ::="));

    let card = emit_llm_prompt_card();
    assert!(card.contains("EXAMPLE:\n!N2\n"));

    // Extract the embedded EXAMPLE from the prompt card and replay it byte-by-byte!
    let example = card
        .split("EXAMPLE:\n")
        .nth(1)
        .expect("prompt card must contain EXAMPLE");
    let eng = replay_fixed_chunks(example, 1);
    assert!(eng.functions().contains_key("dot_f32"));
    assert!(eng.is_complete());
}

#[test]
fn constrained_sampling_soa_reduce_with_poisoned_fields_and_impure_ops() {
    // Mixed token vocabulary with valid SoA/reduce tokens AND poisoned distractors:
    // wrong field `ts` (u64), undeclared field `volume`, forbidden `col_mut`, impure `st`/`ret`
    // inside `reduce_add`, wrong registers, etc.
    let mut rng = Rng::new(0x50A0_CAFE);
    for trial in 0..6 {
        let prefix = "!N2\n\
                      schema Quote\n\
                        ts:u64\n\
                        bid:f32\n\
                        ask:f32\n\
                      end\n\
                      fn quote_reduce %0:soa_ro<Quote> -> f32\n\
                        col_ro %1:ro<f32> %0 ";
        let mut eng = MaskEngine::new();
        eng.advance(prefix).unwrap();
        let mut program = prefix.to_string();

        // Step 1: Field selection slot — ONLY `bid\n` and `ask\n` must pass (`ts\n` & `volume\n` rejected!)
        let field_vocab = ["ts\n", "volume\n", "bid\n", "ask\n", "unknown\n"];
        let allowed_fields = eng.filter_vocab(&field_vocab);
        let allowed_strs: Vec<&str> = allowed_fields.iter().map(|&i| field_vocab[i]).collect();
        assert_eq!(allowed_strs, vec!["bid\n", "ask\n"]);
        let f1 = allowed_strs[rng.gen_range(allowed_strs.len())];
        eng.advance(f1).unwrap();
        program.push_str(f1);

        // Step 2: Project second column + enter `reduce_add`
        let mid = "  col_ro %2:ro<f32> %0 ask\n\
                   \x20 %3:usize = len %0\n\
                   \x20 %4:f32 = reduce_add 0.0 %3 %5\n";
        eng.advance(mid).unwrap();
        program.push_str(mid);
        assert!(eng.in_reduce());

        // Step 3: Inside `reduce_add`, poisoned impure ops and `end\n` must ALL be masked out!
        let reduce_vocab = [
            "    st ",
            "    ret ",
            "    guard ",
            "    col_mut ",
            "    break_loop\n",
            "    continue_loop\n",
            "    end\n",
            "    %6:f32 = ld ",
        ];
        let allowed_red = eng.filter_vocab(&reduce_vocab);
        assert_eq!(
            allowed_red
                .iter()
                .map(|&i| reduce_vocab[i])
                .collect::<Vec<_>>(),
            vec!["    %6:f32 = ld "]
        );
        eng.advance("    %6:f32 = ld ").unwrap();
        program.push_str("    %6:f32 = ld ");

        // Step 4: Slice operand for `ld` (`f32`) — ONLY `%1 ` and `%2 ` pass (`%0 ` is soa_ro, `%3 `/`%5 ` are usize, `%4 ` is not yet in scope!)
        let slice_vocab = ["%0 ", "%1 ", "%2 ", "%3 ", "%4 ", "%5 ", "%99 "];
        let allowed_slices = eng.filter_vocab(&slice_vocab);
        let slice_strs: Vec<&str> = allowed_slices.iter().map(|&i| slice_vocab[i]).collect();
        assert_eq!(slice_strs, vec!["%1 ", "%2 "]);
        let chosen_slice = slice_strs[rng.gen_range(slice_strs.len())];
        eng.advance(chosen_slice).unwrap();
        program.push_str(chosen_slice);

        // Step 5: Complete body with `%5` loop index + pure ALU + `yield` + `ret %4` + `end`
        let op_vocab = ["add ", "sub ", "mul ", "and ", "shl ", "eq "];
        let body_mid = "%5\n    %7:f32 = ld %2 %5\n    %8:f32 = ";
        eng.advance(body_mid).unwrap();
        program.push_str(body_mid);
        let allowed_ops = eng.filter_vocab(&op_vocab);
        let op_strs: Vec<&str> = allowed_ops.iter().map(|&i| op_vocab[i]).collect();
        assert_eq!(op_strs, vec!["add ", "sub ", "mul "]);
        let chosen_op = op_strs[rng.gen_range(op_strs.len())];
        eng.advance(chosen_op).unwrap();
        program.push_str(chosen_op);

        let tail = "%6 %7\n    yield %8\n  ret %4\nend\n";
        eng.advance(tail).unwrap();
        program.push_str(tail);
        assert!(eng.is_complete(), "trial {trial} must be complete");

        // Prove every generated program passes full compiler parse + 0-BC verification!
        let parsed = parse_sys_noe(&program)
            .unwrap_or_else(|e| panic!("trial {trial} failed parse: {e}\n{program}"));
        let cert = verify_sys_module(&parsed)
            .unwrap_or_else(|e| panic!("trial {trial} failed verify: {e}\n{program}"));
        assert!(cert.total_eliminated_bounds_checks() >= 2);
    }
}

#[test]
fn stream_concatenation_monoid_law_and_comments_crlf_edge_cases() {
    let src = "\r\n\
               // Leading UTF-8 comment: Νόησις — zero bounds checks!\r\n\
               !N2   // inline comment after header\r\n\
               \r\n\
               fn mono %0:f32 %1:f32 -> f32  // trailing fn comment\r\n\
                 %2:f32 = add %0 %1// comment without space\r\n\
                 ret %2  \r\n\
               end";

    // Monoid law: feeding in one shot vs every possible 2-way split `(src[..k], src[k..])`
    // yields identical final state and `is_complete() == true`!
    let mut whole = MaskEngine::new();
    assert_eq!(whole.advance(src).unwrap(), AdvanceStatus::Complete);
    assert!(whole.is_complete());

    for (idx, _) in src.char_indices() {
        let (a, b) = src.split_at(idx);
        let mut split_eng = MaskEngine::new();
        split_eng
            .advance(a)
            .unwrap_or_else(|e| panic!("first half failed at byte {idx}: {e}"));
        let st = split_eng
            .advance(b)
            .unwrap_or_else(|e| panic!("second half failed at byte {idx}: {e}"));
        assert_eq!(st, AdvanceStatus::Complete);
        assert_eq!(split_eng.snapshot(), whole.snapshot());
    }

    // Rejects lone `/` not followed by `/`
    let mut bad_slash = MaskEngine::new();
    bad_slash.advance("!N2\n/").unwrap();
    assert!(!bad_slash.is_complete());
    assert_eq!(bad_slash.allowed_continuations().keywords, vec!["/"]);
    assert_eq!(
        bad_slash.advance("x").unwrap_err().kind,
        MaskErrorKind::SyntaxError
    );

    // Rejects unclosed `<...>` generic type before newline
    let mut bad_angle = MaskEngine::new();
    bad_angle.advance("!N2\nfn f %0:ro<f32").unwrap();
    assert_eq!(
        bad_angle.advance("\n").unwrap_err().kind,
        MaskErrorKind::SyntaxError
    );
}
