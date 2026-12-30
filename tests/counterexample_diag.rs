//! Comprehensive verification suite for Issue #27 (`[M5/PR-2]`):
//! Counterexample-Witness Diagnostics (`--diag json v2`) & 1-Turn LLM Self-Healing.
//!
//! Validates 26 distinct adversarial buggy `!N2` programs across `E3001`, `E3005`,
//! `E3002`, `E3004`, and `E3006`, checking:
//! 1. Strict single-line RFC 8259 JSON compliance (zero external crates).
//! 2. Non-empty, mathematically sound concrete `witness` assignments on EVERY `E3001` & `E3005`
//!    failure (non-negative unsigned values satisfying known guards while violating the goal).
//! 3. Accurate 1-based source line numbers and minimal structured `patch` objects.
//! 4. Proven 1-turn automated self-healing via `apply_diagnostic_patch(&src, &patch)`
//!    followed by `check_source_report("repaired.noe", &fixed).ok == true`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use noesis::sys::diag::{apply_diagnostic_patch, check_source_report, DiagnosticPatch};

// ---------------------------------------------------------------------------
// Strict Zero-Dependency RFC 8259 JSON Parser (with full i128 integer support)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(i128),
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

    fn as_i128(&self) -> i128 {
        match self {
            Self::Num(n) => *n,
            other => panic!("expected JSON integer, got {other:?}"),
        }
    }

    fn as_usize(&self) -> usize {
        usize::try_from(self.as_i128()).expect("JSON integer must fit in usize")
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
            return Err(format!("trailing bytes at offset {}", p.pos));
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
        match self.peek() {
            Some(c) if c == b => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected byte {:?} at {}, got {:?}",
                b as char, self.pos, other
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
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
                self.expect_literal(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_int().map(JsonVal::Num),
            other => Err(format!("unexpected token {other:?} at {}", self.pos)),
        }
    }

    fn parse_int(&mut self) -> Result<i128, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<i128>().map_err(|e| e.to_string())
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
                return Err(format!("unescaped control byte 0x{b:02x} at {}", self.pos));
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
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err("truncated \\u escape".to_string());
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|e| e.to_string())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                        let ch = char::from_u32(code).ok_or("invalid unicode scalar")?;
                        out.push(ch);
                        self.pos += 4;
                    }
                    other => return Err(format!("invalid escape \\{}", other as char)),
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
                other => {
                    return Err(format!(
                        "expected ',' or ']' at {}, got {other:?}",
                        self.pos
                    ))
                }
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
                other => {
                    return Err(format!(
                        "expected ',' or '}}' at {}, got {other:?}",
                        self.pos
                    ))
                }
            }
        }
    }
}

fn parse_single_line_json(raw: &str) -> JsonVal {
    assert!(
        !raw.contains('\n') && !raw.contains('\r'),
        "JSON diagnostic must be strictly single-line, got:\n{raw}"
    );
    JsonParser::parse(raw).unwrap_or_else(|e| panic!("invalid RFC 8259 JSON ({e}):\n{raw}"))
}

fn parse_witness_from_json(diag_obj: &BTreeMap<String, JsonVal>) -> BTreeMap<String, i128> {
    let wobj = diag_obj
        .get("witness")
        .expect("diagnostic JSON missing `witness` key")
        .as_obj();
    assert!(
        !wobj.is_empty(),
        "expected non-empty `witness` map in JSON diagnostic"
    );
    let mut out = BTreeMap::new();
    for (k, v) in wobj {
        let val = v.as_i128();
        assert!(
            val >= 0,
            "usize/length witness variable `{k}` must be non-negative, got {val}"
        );
        out.insert(k.clone(), val);
    }
    out
}

fn parse_patch_from_json(diag_obj: &BTreeMap<String, JsonVal>) -> DiagnosticPatch {
    let pobj = diag_obj
        .get("patch")
        .expect("diagnostic JSON missing `patch` key")
        .as_obj();
    let insert_before_line = pobj["insert_before_line"].as_usize();
    assert!(
        insert_before_line >= 1,
        "patch `insert_before_line` must be 1-based (>= 1)"
    );
    let replace_line = match &pobj["replace_line"] {
        JsonVal::Null => None,
        other => Some(other.as_usize()),
    };
    let snippet = pobj["snippet"].as_str().to_string();
    assert!(!snippet.is_empty(), "patch `snippet` must be non-empty");
    let description = pobj["description"].as_str().to_string();
    assert!(
        !description.is_empty(),
        "patch `description` must be non-empty"
    );
    DiagnosticPatch {
        insert_before_line,
        replace_line,
        snippet,
        description,
    }
}

/// Runs `check_source_report`, validates strict single-line JSON v2 structure,
/// checks the diagnostic code & expected 1-based line, checks witness presence,
/// applies the JSON-roundtripped `DiagnosticPatch`, and proves 1-turn self-healing!
fn verify_and_heal_numeric_case(
    name: &str,
    src: &str,
    expected_code: &str,
    expected_line: usize,
) -> (BTreeMap<String, i128>, DiagnosticPatch, String) {
    let report = check_source_report(format!("{name}.noe"), src);
    assert!(!report.ok, "[{name}] buggy program must be rejected");
    assert_eq!(
        report.diagnostics.len(),
        1,
        "[{name}] expected 1 diagnostic"
    );
    let diag = &report.diagnostics[0];
    assert_eq!(diag.code, expected_code, "[{name}] wrong diagnostic code");
    assert_eq!(
        diag.line,
        Some(expected_line),
        "[{name}] wrong 1-based failing line (diag={diag:?})"
    );

    let json = report.to_json();
    let parsed = parse_single_line_json(&json);
    let root = parsed.as_obj();
    assert!(!root["ok"].as_bool());
    let d0 = root["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), expected_code);
    assert_eq!(d0["line"].as_usize(), expected_line);

    let witness = parse_witness_from_json(d0);
    let patch = parse_patch_from_json(d0);

    // Prove 1-turn automated self-healing using the exact patch parsed from JSON!
    let repaired = apply_diagnostic_patch(src, &patch);
    let healed_report = check_source_report("repaired.noe", &repaired);
    assert!(
        healed_report.ok,
        "[{name}] 1-turn self-healing FAILED!\nPatch: {patch:?}\nRepaired source:\n{repaired}\nNew diagnostic: {:?}",
        healed_report.diagnostics
    );

    (witness, patch, repaired)
}

fn verify_and_heal_non_numeric_case(
    name: &str,
    src: &str,
    expected_code: &str,
    expected_line: usize,
) -> (DiagnosticPatch, String) {
    let report = check_source_report(format!("{name}.noe"), src);
    assert!(!report.ok, "[{name}] buggy program must be rejected");
    assert_eq!(
        report.diagnostics.len(),
        1,
        "[{name}] expected 1 diagnostic"
    );
    let diag = &report.diagnostics[0];
    assert_eq!(diag.code, expected_code, "[{name}] wrong diagnostic code");
    assert_eq!(
        diag.line,
        Some(expected_line),
        "[{name}] wrong 1-based failing line (diag={diag:?})"
    );
    assert!(
        diag.witness.is_none(),
        "[{name}] non-numeric error should have witness == None"
    );

    let json = report.to_json();
    let parsed = parse_single_line_json(&json);
    let d0 = parsed.as_obj()["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), expected_code);
    assert_eq!(d0["witness"], JsonVal::Null);
    let patch = parse_patch_from_json(d0);

    let repaired = apply_diagnostic_patch(src, &patch);
    let healed_report = check_source_report("repaired.noe", &repaired);
    assert!(
        healed_report.ok,
        "[{name}] 1-turn self-healing FAILED!\nPatch: {patch:?}\nRepaired source:\n{repaired}\nNew diagnostic: {:?}",
        healed_report.diagnostics
    );
    (patch, repaired)
}

fn is_pow2(v: i128) -> bool {
    v >= 1 && (v & (v - 1)) == 0
}

// ===========================================================================
// 1. E3001 Bounds Failure Suite (14 distinct adversarial programs)
// ===========================================================================

#[test]
fn e3001_01_unguarded_ld_param_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_ld %0:ro<f32> %1:usize -> f32
  %2:f32 = ld %0 %1
  ret %2
end
";
    let (w, _, _) = verify_and_heal_numeric_case("unguarded_ld", src, "E3001", 3);
    assert!(
        w["%1"] >= w["len(%0)"],
        "witness must violate `%1 < len(%0)`: {w:?}"
    );
}

#[test]
fn e3001_02_unguarded_st_param_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_st %0:mut<f32> %1:usize %2:f32 -> void
  st %0 %1 %2
  ret
end
";
    let (w, _, _) = verify_and_heal_numeric_case("unguarded_st", src, "E3001", 3);
    assert!(
        w["%1"] >= w["len(%0)"],
        "witness must violate `%1 < len(%0)`: {w:?}"
    );
}

#[test]
fn e3001_03_off_by_one_le_instead_of_lt_witness_and_1turn_heal() {
    let src = "\
!N2
fn off_by_one %0:ro<f32> %1:usize -> f32
  %2:usize = len %0
  guard <= %1 %2
  %3:f32 = ld %0 %1
  ret %3
end
";
    let (w, _, _) = verify_and_heal_numeric_case("off_by_one_le", src, "E3001", 5);
    assert_eq!(w["%2"], w["len(%0)"]);
    assert!(w["%1"] <= w["%2"], "witness must satisfy `guard <= %1 %2`");
    assert!(
        w["%1"] >= w["len(%0)"],
        "witness must violate `%1 < len(%0)`: {w:?}"
    );
}

#[test]
fn e3001_04_unguarded_for_range_upper_bound_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_for %0:ro<f32> %1:usize -> f32
  var %2:f32 = 0.0
  for_range %3 0 %1
    %4:f32 = ld %0 %3
    %5:f32 = add %2 %4
    set %2 = %5
  end
  ret %2
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("unguarded_for_range", src, "E3001", 5);
    assert!(
        w["%3"] < w["%1"],
        "witness must satisfy loop `0 <= %3 < %1`"
    );
    assert!(
        w["%3"] >= w["len(%0)"],
        "witness must violate `%3 < len(%0)`: {w:?}"
    );
    assert_eq!(
        patch.insert_before_line, 4,
        "patch should hoist guard before `for_range` on line 4"
    );
}

#[test]
fn e3001_05_unguarded_2d_affine_r_times_c_plus_col_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_2d %0:ro<f32> %1:usize %2:usize -> f32
  %3:usize = len %0
  guard <= 4 %3
  var %4:f32 = 0.0
  for_range %5 0 %1
    for_range %6 0 %2
      %7:usize = mul %5 %2
      %8:usize = add %7 %6
      %9:f32 = ld %0 %8
      %10:f32 = add %4 %9
      set %4 = %10
    end
  end
  ret %4
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("unguarded_2d_affine", src, "E3001", 10);
    assert_eq!(w["%3"], w["len(%0)"]);
    assert!(w["len(%0)"] >= 4, "witness must satisfy `guard <= 4 %3`");
    assert!(w["%5"] < w["%1"], "witness must satisfy `row < rows`");
    assert!(w["%6"] < w["%2"], "witness must satisfy `col < cols`");
    assert_eq!(
        w["%7"],
        w["%5"] * w["%2"],
        "witness must satisfy `%7 == row * cols`"
    );
    assert_eq!(
        w["%8"],
        w["%7"] + w["%6"],
        "witness must satisfy `%8 == row * cols + col`"
    );
    assert!(
        w["%8"] >= w["len(%0)"],
        "witness must violate `row * cols + col < len(%0)`: {w:?}"
    );
    assert!(
        patch.snippet.contains("mul_checked"),
        "2D patch should emit `mul_checked`: {patch:?}"
    );
    assert_eq!(
        patch.insert_before_line, 6,
        "2D patch should hoist before outer `for_range` on line 6"
    );
}

#[test]
fn e3001_06_missing_guard_pow2_bitmask_witness_and_1turn_heal() {
    // Variant A: neither `guard <= 1` nor `guard_pow2`
    let src_empty = "\
!N2
fn bad_bitmask %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end
";
    let (w_a, patch_a, _) = verify_and_heal_numeric_case("bitmask_no_guard", src_empty, "E3001", 6);
    assert_eq!(w_a["%2"], w_a["len(%0)"]);
    assert!(
        !is_pow2(w_a["len(%0)"]),
        "witness length must be non-power-of-two: {w_a:?}"
    );
    assert!(w_a["%4"] >= w_a["len(%0)"]);
    assert!(
        patch_a.snippet.contains("guard_pow2 %2"),
        "bitmask patch must insert `guard_pow2 %2`: {patch_a:?}"
    );
    assert_eq!(patch_a.insert_before_line, 4);

    // Variant B: `guard <= 1 %2` present, still missing `guard_pow2` -> non-pow2 `3` witness!
    let src_nonpow2 = "\
!N2
fn bad_bitmask_ge1 %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  guard <= 1 %2
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end
";
    let (w_b, patch_b, _) =
        verify_and_heal_numeric_case("bitmask_ge1_no_pow2", src_nonpow2, "E3001", 7);
    assert_eq!(w_b["%2"], w_b["len(%0)"]);
    assert!(w_b["len(%0)"] >= 1);
    assert!(
        !is_pow2(w_b["len(%0)"]),
        "witness length must be non-power-of-two (e.g. 3): {w_b:?}"
    );
    assert!(w_b["%4"] >= w_b["len(%0)"]);
    assert!(patch_b.snippet.contains("guard_pow2 %2"));
}

#[test]
fn e3001_07_simd_v_load_missing_idx_plus_4_le_len_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_vload %0:ro<f32> %1:usize -> f32
  %2:usize = len %0
  %3:usize = add %1 1
  guard <= %3 %2
  %4:vec<f32, 4> = v_load %0 %1
  %5:f32 = v_hadd %4
  ret %5
end
";
    let (w, _, _) = verify_and_heal_numeric_case("simd_vload_oob", src, "E3001", 6);
    assert_eq!(w["%2"], w["len(%0)"]);
    assert!(
        w["%1"] < w["len(%0)"],
        "witness must satisfy `%1 + 1 <= len(%0)`"
    );
    assert!(
        w["%1"] + 4 > w["len(%0)"],
        "witness must violate SIMD `%1 + 4 <= len(%0)`: {w:?}"
    );
}

#[test]
fn e3001_08_simd_v_store_oob_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_vstore %0:mut<f32> %1:usize %2:f32 -> void
  %3:vec<f32, 8> = v_splat f32 8 %2
  v_store %0 %1 %3
  ret
end
";
    let (w, _, _) = verify_and_heal_numeric_case("simd_vstore_oob", src, "E3001", 4);
    assert!(
        w["%1"] + 8 > w["len(%0)"],
        "witness must violate SIMD `%1 + 8 <= len(%0)`: {w:?}"
    );
}

#[test]
fn e3001_09_split_mut_unproven_split_index_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_split %0:mut<f32> %1:usize -> f32
  split_mut %0 %1 -> %2 %3
  var %4:f32 = 0.0
  for_range %5 0 %1
    %6:f32 = ld %2 %5
    %7:f32 = add %4 %6
    set %4 = %7
  end
  ret %4
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("split_mut_unproven", src, "E3001", 6);
    assert!(w["%5"] < w["%1"]);
    assert!(w["len(%2)"] <= w["len(%0)"]);
    assert!(w["len(%2)"] <= w["%1"]);
    assert!(
        w["%5"] >= w["len(%2)"],
        "witness must violate `%5 < len(%2)`: {w:?}"
    );
    assert_eq!(
        patch.insert_before_line, 3,
        "patch should guard split index before `split_mut` on line 3"
    );
}

#[test]
fn e3001_10_q8_ld_unproven_row_and_col_witness_and_1turn_heal() {
    // Both row and col unproven -> patch guards BOTH so 1-turn heals!
    let src_both = "\
!N2
~0:4x4:0.05:-128|(ma-cGUi5rjBfCNfPjGd
fn bad_q8_both %0:usize %1:usize -> f32
  %2:f32 = q8_ld ~0 %0 %1
  ret %2
end
";
    let (w_both, _, _) = verify_and_heal_numeric_case("q8_ld_both", src_both, "E3001", 4);
    assert!(
        w_both["%0"] >= 4,
        "witness must violate `row < 4`: {w_both:?}"
    );

    // Col-only unproven (`row` proven via literal `1`)
    let src_col = "\
!N2
~0:4x4:0.05:-128|(ma-cGUi5rjBfCNfPjGd
fn bad_q8_col %0:usize -> f32
  %1:f32 = q8_ld ~0 1 %0
  ret %1
end
";
    let (w_col, _, _) = verify_and_heal_numeric_case("q8_ld_col", src_col, "E3001", 4);
    assert!(
        w_col["%0"] >= 4,
        "witness must violate `col < 4`: {w_col:?}"
    );

    // Constant OOB row (`q8_ld ~0 5 0`) still produces non-empty witness!
    let src_const = "\
!N2
~0:2x2:0.5:-10|00000
fn bad_q8_const -> f32
  %0:f32 = q8_ld ~0 5 0
  ret %0
end
";
    let report = check_source_report("q8_const.noe", src_const);
    assert!(!report.ok);
    let parsed = parse_single_line_json(&report.to_json());
    let d0 = parsed.as_obj()["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), "E3001");
    let w_const = parse_witness_from_json(d0);
    assert_eq!(w_const["row"], 5);
    assert_eq!(w_const["rows"], 2);
}

#[test]
fn e3001_11_while_lt_unproven_bound_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_while %0:ro<f32> %1:usize -> f32
  var %2:usize = 0
  var %3:f32 = 0.0
  while_lt %2 %1
    %4:f32 = ld %0 %2
    %5:f32 = add %3 %4
    set %3 = %5
    %6:usize = add %2 1
    set %2 = %6
  end
  ret %3
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("while_lt_unproven", src, "E3001", 6);
    assert!(w["%2"] < w["%1"]);
    assert!(
        w["%2"] >= w["len(%0)"],
        "witness must violate `%2 < len(%0)`: {w:?}"
    );
    assert_eq!(
        patch.insert_before_line, 5,
        "patch should hoist `guard <=` before `while_lt` on line 5"
    );
}

#[test]
fn e3001_12_sliding_window_i_plus_2_off_by_one_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_sliding %0:ro<f32> -> f32
  %1:usize = len %0
  guard <= 2 %1
  %2:usize = sub %1 1
  var %3:f32 = 0.0
  for_range %4 0 %2
    %5:usize = add %4 2
    %6:f32 = ld %0 %5
    %7:f32 = add %3 %6
    set %3 = %7
  end
  ret %3
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("sliding_window_oob", src, "E3001", 9);
    assert_eq!(w["%1"], w["len(%0)"]);
    assert!(w["%1"] >= 2, "witness must satisfy `guard <= 2 %1`");
    assert_eq!(w["%2"], w["%1"] - 1);
    assert!(w["%4"] < w["%2"]);
    assert_eq!(w["%5"], w["%4"] + 2);
    assert!(
        w["%5"] >= w["len(%0)"],
        "witness must violate `%4 + 2 < len(%0)`: {w:?}"
    );
    assert_eq!(
        patch.replace_line,
        Some(7),
        "sliding-window patch should tighten `for_range` header on line 7"
    );
}

#[test]
fn e3001_13_lagging_cursor_unproven_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_lagging %0:mut<u64> %1:usize -> usize
  %2:usize = len %0
  var %3:usize = %1
  for_range %4 0 %2
    st %0 %3 1
    %5:usize = add %3 1
    set %3 = %5
  end
  ret %3
end
";
    let (w, _, _) = verify_and_heal_numeric_case("lagging_cursor", src, "E3001", 6);
    assert_eq!(w["%2"], w["len(%0)"]);
    assert!(w["%4"] < w["%2"]);
    assert!(
        w["%3"] >= w["len(%0)"],
        "witness must violate `%3 < len(%0)`: {w:?}"
    );
}

#[test]
fn e3001_14_reduce_add_unguarded_trip_count_hoists_outside_reduce() {
    let src = "\
!N2
fn bad_reduce %0:ro<f32> %1:usize -> f32
  %2:f32 = reduce_add 0.0 %1 %3
    %4:f32 = ld %0 %3
    yield %4
  ret %2
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("reduce_unguarded", src, "E3001", 4);
    assert!(w["%3"] < w["%1"]);
    assert!(w["%3"] >= w["len(%0)"]);
    assert_eq!(
        patch.insert_before_line, 3,
        "guard must be hoisted before `reduce_add` on line 3 (guards forbidden inside reduce)"
    );
}

// ===========================================================================
// 2. E3005 Cross-Function Contract Violation Suite (6 distinct programs)
// ===========================================================================

#[test]
fn e3005_15_caller_violating_requires_le_witness_and_1turn_heal() {
    let src = "\
!N2
fn sum_prefix %0:ro<f32> %1:usize -> f32
  requires <= %1 len(%0)
  var %2:f32 = 0.0
  for_range %3 0 %1
    %4:f32 = ld %0 %3
    %5:f32 = add %2 %4
    set %2 = %5
  end
  ret %2
end

fn bad_caller_le %0:ro<f32> %1:usize -> f32
  %2:f32 = call sum_prefix %0 %1
  ret %2
end
";
    let (w, _, _) = verify_and_heal_numeric_case("caller_req_le", src, "E3005", 14);
    assert!(
        w["%1"] > w["len(%0)"],
        "witness must violate `requires <= %1 len(%0)`: {w:?}"
    );
}

#[test]
fn e3005_16_caller_violating_requires_pow2_witness_and_1turn_heal() {
    let src = "\
!N2
fn hash_lookup %0:ro<u64> %1:usize -> u64
  requires pow2 len(%0)
  %2:usize = len %0
  %3:usize = sub %2 1
  %4:usize = and %1 %3
  %5:u64 = ld %0 %4
  ret %5
end

fn bad_caller_pow2 %0:ro<u64> %1:usize -> u64
  %2:usize = len %0
  guard <= 1 %2
  %3:u64 = call hash_lookup %0 %1
  ret %3
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("caller_req_pow2", src, "E3005", 14);
    assert_eq!(w["%2"], w["len(%0)"]);
    assert!(w["len(%0)"] >= 1, "witness must satisfy `guard <= 1 %2`");
    assert!(
        !is_pow2(w["len(%0)"]),
        "witness must be concrete non-power-of-two (e.g. 3): {w:?}"
    );
    assert!(patch.snippet.contains("guard_pow2 %2"));
}

#[test]
fn e3005_17_caller_violating_requires_eq_witness_and_1turn_heal() {
    let src = "\
!N2
fn dot_eq %0:ro<f32> %1:ro<f32> -> f32
  requires == len(%0) len(%1)
  %2:usize = len %0
  %3:f32 = reduce_add 0.0 %2 %4
    %5:f32 = ld %0 %4
    %6:f32 = ld %1 %4
    %7:f32 = mul %5 %6
    yield %7
  ret %3
end

fn bad_caller_eq %0:ro<f32> %1:ro<f32> -> f32
  %2:f32 = call dot_eq %0 %1
  ret %2
end
";
    let (w, _, _) = verify_and_heal_numeric_case("caller_req_eq", src, "E3005", 14);
    assert_ne!(
        w["len(%0)"], w["len(%1)"],
        "witness must violate `len(%0) == len(%1)`: {w:?}"
    );
}

#[test]
fn e3005_18_callee_violating_ensures_le_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_ensures_le %0:ro<f32> %1:usize -> usize
  ensures <= ret len(%0)
  ret %1
end
";
    let (w, _, _) = verify_and_heal_numeric_case("callee_ensures_le", src, "E3005", 4);
    assert!(
        w["%1"] > w["len(%0)"],
        "witness must violate `ret <= len(%0)`: {w:?}"
    );
}

#[test]
fn e3005_19_callee_violating_ensures_lt_witness_and_1turn_heal() {
    let src = "\
!N2
fn bad_ensures_lt %0:ro<f32> %1:usize -> usize
  requires <= 1 len(%0)
  ensures < ret len(%0)
  %2:usize = len %0
  %3:usize = min %1 %2
  ret %3
end
";
    let (w, _, _) = verify_and_heal_numeric_case("callee_ensures_lt", src, "E3005", 7);
    assert_eq!(w["%2"], w["len(%0)"]);
    assert!(w["len(%0)"] >= 1);
    assert!(w["%3"] <= w["%1"] && w["%3"] <= w["%2"]);
    assert!(
        w["%3"] >= w["len(%0)"],
        "witness must violate `ret < len(%0)`: {w:?}"
    );
}

#[test]
fn e3005_20_callee_violating_ensures_eq_and_const_ge_witness_and_1turn_heal() {
    let src_eq = "\
!N2
fn bad_ensures_eq %0:ro<f32> -> usize
  ensures == ret len(%0)
  %1:usize = len %0
  %2:usize = add %1 1
  ret %2
end
";
    let (w_eq, _, _) = verify_and_heal_numeric_case("callee_ensures_eq", src_eq, "E3005", 6);
    assert_eq!(w_eq["%1"], w_eq["len(%0)"]);
    assert_eq!(w_eq["%2"], w_eq["%1"] + 1);
    assert_ne!(
        w_eq["%2"], w_eq["len(%0)"],
        "witness must violate `ret == len(%0)`: {w_eq:?}"
    );

    // Constant return violating `ensures >= ret 1`
    let src_ge = "\
!N2
fn bad_ensures_const_ge %0:bool -> usize
  ensures >= ret 1
  if_cond %0
    ret 1
  end
  ret 0
end
";
    let (w_ge, _, _) = verify_and_heal_numeric_case("callee_ensures_const_ge", src_ge, "E3005", 7);
    assert_eq!(w_ge["ret"], 0, "witness must report constant `ret = 0`");
}

// ===========================================================================
// 3. E3002 / E3004 / E3006 Non-Numeric Safety Suite (5 distinct programs)
// ===========================================================================

#[test]
fn e3002_21_mut_slice_aliasing_patch_and_1turn_heal() {
    let src = "\
!N2
fn combine %0:mut<f32> %1:ro<f32> -> f32
  %2:usize = len %1
  guard <= 1 %2
  %3:f32 = ld %1 0
  ret %3
end

fn bad_alias %0:mut<f32> -> f32
  %1:f32 = call combine %0 %0
  ret %1
end
";
    let (patch, _) = verify_and_heal_non_numeric_case("mut_aliasing", src, "E3002", 10);
    assert!(
        patch.snippet.contains("split_mut"),
        "expected disjoint `split_mut` self-healing patch: {patch:?}"
    );
}

#[test]
fn e3004_22_store_on_ro_slice_patch_and_1turn_heal() {
    let src = "\
!N2
fn bad_ro_st %0:ro<f32> -> void
  %1:usize = len %0
  guard <= 1 %1
  st %0 0 1.0
  ret
end
";
    let (patch, _) = verify_and_heal_non_numeric_case("ro_store", src, "E3004", 5);
    assert_eq!(patch.replace_line, Some(2));
    assert!(patch.snippet.contains("%0:mut<f32>"));
}

#[test]
fn e3006_23_own_memory_leak_at_ret_patch_and_1turn_heal() {
    let src = "\
!N2
fn bad_leak %0:usize -> u64
  own_alloc %1:own<u64> %0
  ret 0
end
";
    let (patch, _) = verify_and_heal_non_numeric_case("own_leak_ret", src, "E3006", 4);
    assert_eq!(patch.insert_before_line, 4);
    assert_eq!(patch.replace_line, None);
    assert!(patch.snippet.contains("own_free %1"));
}

#[test]
fn e3006_24_own_double_free_patch_and_1turn_heal() {
    let src = "\
!N2
fn bad_double_free %0:usize -> void
  own_alloc %1:own<u64> %0
  own_free %1
  own_free %1
  ret
end
";
    let (patch, _) = verify_and_heal_non_numeric_case("own_double_free", src, "E3006", 5);
    assert_eq!(patch.replace_line, Some(5));
}

#[test]
fn e3006_25_own_use_after_move_patch_and_1turn_heal() {
    let src = "\
!N2
fn bad_uam %0:usize -> void
  own_alloc %1:own<u64> %0
  own_move %2:own<u64> %1
  own_ro %3:ro<u64> %1
  own_free %2
  ret
end
";
    let (patch, _) = verify_and_heal_non_numeric_case("own_use_after_move", src, "E3006", 5);
    assert_eq!(patch.replace_line, Some(5));
    assert!(
        patch.snippet.contains("own_ro %3:ro<u64> %2"),
        "expected rewrite to moved target `%2`, got: {patch:?}"
    );
}

// ===========================================================================
// 4. End-to-End CLI `noesis check --diag json` v2 1-Turn Self-Healing Test
// ===========================================================================

fn noesis_bin() -> &'static str {
    env!("CARGO_BIN_EXE_noesis")
}

fn temp_noe_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "noesis_counterexample_diag_{}_{}.noe",
        std::process::id(),
        tag
    ))
}

#[test]
fn cli_diag_json_v2_roundtrip_1turn_self_healing() {
    let buggy = "\
!N2
fn dot_buggy %0:ro<f32> %1:ro<f32> %2:usize -> f32
  %3:usize = len %0
  guard <= %2 %3
  var %4:f32 = 0.0
  for_range %5 0 %2
    %6:f32 = ld %0 %5
    %7:f32 = ld %1 %5
    %8:f32 = fma %6 %7 %4
    set %4 = %8
  end
  ret %4
end
";
    let buggy_path = temp_noe_path("cli_buggy");
    let fixed_path = temp_noe_path("cli_fixed");
    fs::write(&buggy_path, buggy).expect("write buggy .noe");

    let out1 = Command::new(noesis_bin())
        .args(["check", buggy_path.to_str().unwrap(), "--diag", "json"])
        .output()
        .expect("run `noesis check --diag json` on buggy file");
    assert_eq!(out1.status.code(), Some(1));
    assert!(out1.stderr.is_empty());

    let stdout1 = String::from_utf8(out1.stdout).unwrap();
    let parsed1 = parse_single_line_json(stdout1.trim_end());
    let obj1 = parsed1.as_obj();
    assert!(!obj1["ok"].as_bool());
    let d0 = obj1["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), "E3001");
    assert_eq!(d0["line"].as_usize(), 8);

    let witness = parse_witness_from_json(d0);
    assert!(witness["%5"] < witness["%2"]);
    assert!(witness["%2"] <= witness["len(%0)"]);
    assert!(witness["%5"] >= witness["len(%1)"]);

    let patch = parse_patch_from_json(d0);
    let fixed = apply_diagnostic_patch(buggy, &patch);
    fs::write(&fixed_path, &fixed).expect("write fixed .noe");

    let out2 = Command::new(noesis_bin())
        .args(["check", fixed_path.to_str().unwrap(), "--diag", "json"])
        .output()
        .expect("run `noesis check --diag json` on repaired file");
    let _ = fs::remove_file(&buggy_path);
    let _ = fs::remove_file(&fixed_path);

    assert!(
        out2.status.success(),
        "repaired file failed CLI verification:\nstdout: {}\nstderr: {}\nsrc:\n{fixed}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr),
    );
    let stdout2 = String::from_utf8(out2.stdout).unwrap();
    let parsed2 = parse_single_line_json(stdout2.trim_end());
    assert!(parsed2.as_obj()["ok"].as_bool());
    assert_eq!(parsed2.as_obj()["eliminated_bounds_checks"].as_i128(), 2);
}

// ===========================================================================
// 5. Additional Adversarial Edge Cases (Comments, Multi-Clause, 2D Variants,
//    SIMD Div-Stride Witness, Early-Exit Ensures, Block-Local Own Leaks)
// ===========================================================================

#[test]
fn edge_comments_blank_lines_and_nested_if_else_line_accuracy() {
    let src = "\
!N2

// Header comment
fn nested_oob %0:ro<f32> %1:usize %2:bool -> f32
  // Compute length
  %3:usize = len %0

  if_cond %2
    // safe branch
    ret 0.0
  else_br
    // trailing comment test
    %4:f32 = ld %0 %1 // failing load on line 13!
    ret %4
  end
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("nested_comments", src, "E3001", 13);
    assert!(w["%1"] >= w["len(%0)"]);
    assert_eq!(patch.insert_before_line, 13);
    assert!(
        patch.snippet.starts_with("    "),
        "patch must match 4-space indentation inside else_br: {:?}",
        patch.snippet
    );
}

#[test]
fn edge_multi_clause_requires_heals_all_clauses_in_one_turn() {
    let src = "\
!N2
fn pow2_prefix %0:ro<u64> %1:usize -> u64
  requires pow2 len(%0)
  requires <= %1 len(%0)
  %2:usize = len %0
  %3:usize = sub %2 1
  var %4:u64 = 0
  for_range %5 0 %1
    %6:usize = and %5 %3
    %7:u64 = ld %0 %6
    %8:u64 = add %4 %7
    set %4 = %8
  end
  ret %4
end

fn bad_multi_caller %0:ro<u64> %1:usize -> u64
  %2:u64 = call pow2_prefix %0 %1
  ret %2
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("multi_requires", src, "E3005", 18);
    assert!(!is_pow2(w["len(%0)"]));
    assert!(patch.snippet.contains("guard_pow2"));
    assert!(patch.snippet.contains("guard <="));
}

#[test]
fn edge_early_exit_ensures_violation_witness_and_1turn_heal() {
    let src = "\
!N2
fn sneaky_guard %0:ro<f32> -> usize
  ensures < ret len(%0)
  %1:usize = len %0
  guard <= 1 %1
  ret 0
end
";
    let (w, patch, _) = verify_and_heal_numeric_case("early_exit_ensures", src, "E3005", 5);
    assert_eq!(w["ret"], 0);
    assert_eq!(w["len(%0)"], 0);
    assert!(patch.snippet.contains("requires <= 1 len(%0)"));
}

#[test]
fn edge_2d_existing_mul_checked_reused_and_const_stride_3x4() {
    // 1. Existing `mul_checked %1 %2` reused by patch without duplicating `mul_checked`
    let src_cm = "\
!N2
fn missing_cm_guard %0:ro<i64> %1:usize %2:usize -> i64
  %3:usize = len %0
  %4:usize = mul_checked %1 %2
  var %5:i64 = 0
  for_range %6 0 %1
    for_range %7 0 %2
      %8:usize = mul %6 %2
      %9:usize = add %8 %7
      %10:i64 = ld %0 %9
      %11:i64 = add %5 %10
      set %5 = %11
    end
  end
  ret %5
end
";
    let (w1, p1, _) = verify_and_heal_numeric_case("2d_existing_cm", src_cm, "E3001", 10);
    assert_eq!(w1["%4"], w1["%1"] * w1["%2"]);
    assert_eq!(w1["%9"], w1["%6"] * w1["%2"] + w1["%7"]);
    assert!(w1["%9"] >= w1["len(%0)"]);
    assert!(
        p1.snippet.contains("guard <= %4 %3"),
        "expected patch to reuse existing mul_checked %4 and len %3: {p1:?}"
    );

    // 2. Constant stride 3x4 missing `guard <= 12 %len`
    let src_const = "\
!N2
fn bad_3x4 %0:ro<i64> -> i64
  %1:usize = len %0
  guard <= 5 %1
  var %2:i64 = 0
  for_range %3 0 3
    for_range %4 0 4
      %5:usize = mul %3 4
      %6:usize = add %5 %4
      %7:i64 = ld %0 %6
      %8:i64 = add %2 %7
      set %2 = %8
    end
  end
  ret %2
end
";
    let (w2, p2, _) = verify_and_heal_numeric_case("2d_const_3x4", src_const, "E3001", 10);
    assert!(w2["len(%0)"] >= 5);
    assert!(w2["%3"] < 3 && w2["%4"] < 4);
    assert_eq!(w2["%5"], w2["%3"] * 4);
    assert_eq!(w2["%6"], w2["%5"] + w2["%4"]);
    assert!(w2["%6"] >= w2["len(%0)"]);
    assert!(
        p2.snippet.contains("guard <= 12 %1"),
        "expected constant-stride patch `guard <= 12 %1`: {p2:?}"
    );
}

#[test]
fn edge_simd_div_stride_mismatch_extracts_exact_div_consistent_witness() {
    let src = "\
!N2
fn bad_simd_stride %0:ro<f32> -> f32
  %1:usize = len %0
  %2:usize = div %1 4
  var %3:f32 = 0.0
  for_range %4 0 %2
    %5:usize = mul %4 8
    %6:vec<f32, 4> = v_load %0 %5
    %7:f32 = v_hadd %6
    %8:f32 = add %3 %7
    set %3 = %8
  end
  ret %3
end
";
    let (w, _, _) = verify_and_heal_numeric_case("simd_div_stride", src, "E3001", 8);
    assert_eq!(w["%1"], w["len(%0)"]);
    assert_eq!(w["%2"], w["%1"] / 4);
    assert!(w["%4"] < w["%2"]);
    assert_eq!(w["%5"], w["%4"] * 8);
    assert!(
        w["%5"] + 4 > w["len(%0)"],
        "witness must satisfy exact div/mul equations AND violate `%5 + 4 <= len(%0)`: {w:?}"
    );
}

#[test]
fn edge_own_ro_store_and_block_local_own_leaks_heal_in_one_turn() {
    // 1. E3004 store on `own_ro` borrow -> upgrades `own_ro` to `own_mut`
    let src_own_ro = "\
!N2
fn bad_own_ro_store -> void
  own_alloc %0:own<u64> 4
  own_ro %1:ro<u64> %0
  st %1 0 42
  own_free %0
  ret
end
";
    let (p_ro, _) = verify_and_heal_non_numeric_case("own_ro_store", src_own_ro, "E3004", 5);
    assert_eq!(p_ro.replace_line, Some(4));
    assert!(p_ro.snippet.contains("own_mut %1:mut<u64> %0"));

    // 2. E3006 leak in `for_range` loop -> inserts `own_free` before loop `end`
    let src_loop_leak = "\
!N2
fn bad_loop_leak %0:usize -> void
  for_range %1 0 %0
    own_alloc %2:own<u64> 4
  end
  ret
end
";
    let (p_loop, _) = verify_and_heal_non_numeric_case("own_loop_leak", src_loop_leak, "E3006", 3);
    assert_eq!(p_loop.insert_before_line, 5);
    assert!(p_loop.snippet.contains("own_free %2"));

    // 3. E3006 leak at void function exit without `ret` -> inserts `own_free` before fn `end`
    let src_fn_exit = "\
!N2
fn bad_param_leak %0:own<u64> -> void
end
";
    let (p_exit, _) = verify_and_heal_non_numeric_case("own_fn_exit_leak", src_fn_exit, "E3006", 3);
    assert_eq!(p_exit.insert_before_line, 3);
    assert!(p_exit.snippet.contains("own_free %0"));
}

#[test]
fn edge_apply_diagnostic_patch_handles_no_trailing_newline_and_line_deletion() {
    let src = "!N2\nfn f -> void\n  ret\nend";
    let insert = DiagnosticPatch {
        insert_before_line: 3,
        replace_line: None,
        snippet: "  // inserted".to_string(),
        description: "insert comment".to_string(),
    };
    assert_eq!(
        apply_diagnostic_patch(src, &insert),
        "!N2\nfn f -> void\n  // inserted\n  ret\nend"
    );

    let delete = DiagnosticPatch {
        insert_before_line: 3,
        replace_line: Some(3),
        snippet: String::new(),
        description: "delete line".to_string(),
    };
    assert_eq!(
        apply_diagnostic_patch("!N2\nfn f -> void\n  bad\n  ret\nend\n", &delete),
        "!N2\nfn f -> void\n  ret\nend\n"
    );
}
