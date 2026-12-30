use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use noesis::parser::parse_noe;
use noesis::sys::{
    check_source_report, emit_llm_prompt_card, emit_n2_gbnf, escape_json_str, parse_sys_noe,
    verify_sys_module, CheckReport, Diagnostic,
};

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency RFC 8259 JSON Parser (for strict test validation)
// ---------------------------------------------------------------------------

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
            other => panic!("expected JSON integer, got {other:?}"),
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

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected literal at {}", self.pos))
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
                Some(b',') => {
                    self.pos += 1;
                }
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
                Some(b',') => {
                    self.pos += 1;
                }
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
        "JSON diagnostic output must be single-line, got:\n{raw}"
    );
    JsonParser::parse(raw).unwrap_or_else(|e| panic!("invalid JSON ({e}):\n{raw}"))
}

// ---------------------------------------------------------------------------
// 1. GBNF Constrained-Decoding Grammar Tests
// ---------------------------------------------------------------------------

/// Parses GBNF rules, validates balanced quotes/brackets/parens, checks every
/// referenced non-terminal is defined, and returns `(defined_rules, refs_by_rule)`.
fn validate_gbnf_structure(gbnf: &str) -> (HashSet<String>, HashMap<String, Vec<String>>) {
    let mut defined: HashSet<String> = HashSet::new();
    let mut refs_by_rule: HashMap<String, Vec<String>> = HashMap::new();

    for (idx, raw_line) in gbnf.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (lhs, rhs) = line
            .split_once("::=")
            .unwrap_or_else(|| panic!("line {line_no} missing `::=`: `{line}`"));
        let name = lhs.trim();
        let rhs = rhs.trim();
        assert!(!name.is_empty(), "line {line_no} has empty rule name");
        assert!(
            name.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
            "line {line_no} invalid GBNF rule name `{name}`"
        );
        assert!(
            !rhs.is_empty(),
            "line {line_no} rule `{name}` has empty RHS"
        );
        assert!(
            defined.insert(name.to_string()),
            "duplicate GBNF rule `{name}` at line {line_no}"
        );

        // Scan RHS for balanced "...", [...], (...) and collect non-terminal references
        let chars: Vec<char> = rhs.chars().collect();
        let mut i = 0usize;
        let mut paren_depth = 0isize;
        let mut refs = Vec::new();
        while i < chars.len() {
            match chars[i] {
                '"' => {
                    i += 1;
                    let mut closed = false;
                    while i < chars.len() {
                        if chars[i] == '\\' {
                            i += 2;
                            continue;
                        }
                        if chars[i] == '"' {
                            i += 1;
                            closed = true;
                            break;
                        }
                        i += 1;
                    }
                    assert!(closed, "unclosed quote in rule `{name}` (line {line_no})");
                }
                '[' => {
                    i += 1;
                    let mut closed = false;
                    while i < chars.len() {
                        if chars[i] == '\\' {
                            i += 2;
                            continue;
                        }
                        if chars[i] == ']' {
                            i += 1;
                            closed = true;
                            break;
                        }
                        i += 1;
                    }
                    assert!(
                        closed,
                        "unclosed character class in rule `{name}` (line {line_no})"
                    );
                }
                '(' => {
                    paren_depth += 1;
                    i += 1;
                }
                ')' => {
                    paren_depth -= 1;
                    assert!(
                        paren_depth >= 0,
                        "unmatched `)` in rule `{name}` (line {line_no})"
                    );
                    i += 1;
                }
                c if c.is_ascii_lowercase() => {
                    let start = i;
                    while i < chars.len()
                        && (chars[i].is_ascii_lowercase()
                            || chars[i].is_ascii_digit()
                            || chars[i] == '-')
                    {
                        i += 1;
                    }
                    let ident: String = chars[start..i].iter().collect();
                    refs.push(ident);
                }
                _ => {
                    i += 1;
                }
            }
        }
        assert_eq!(
            paren_depth, 0,
            "unbalanced parentheses in rule `{name}` (line {line_no})"
        );
        refs_by_rule.insert(name.to_string(), refs);
    }

    assert!(defined.contains("root"), "GBNF grammar must define `root`");
    for (rule, refs) in &refs_by_rule {
        for r in refs {
            assert!(
                defined.contains(r),
                "GBNF rule `{rule}` references undefined non-terminal `{r}`"
            );
        }
    }

    // Verify all defined rules are reachable from `root`
    let mut reachable: HashSet<String> = HashSet::new();
    let mut stack = vec!["root".to_string()];
    while let Some(curr) = stack.pop() {
        if reachable.insert(curr.clone()) {
            if let Some(children) = refs_by_rule.get(&curr) {
                for ch in children {
                    stack.push(ch.clone());
                }
            }
        }
    }
    for rule in &defined {
        assert!(
            reachable.contains(rule),
            "GBNF rule `{rule}` is unreachable from `root`"
        );
    }

    (defined, refs_by_rule)
}

#[test]
fn gbnf_grammar_is_valid_complete_and_covers_all_n2_opcodes() {
    let gbnf = emit_n2_gbnf();
    let (defined, _) = validate_gbnf_structure(&gbnf);
    assert!(defined.len() >= 20, "expected rich GBNF rule set");

    let required_tokens = [
        // Header, top-level, types
        "\"!N2\\n\"",
        "\"fn \"",
        "\" -> \"",
        "\"end\\n\"",
        "\"ro<\"",
        "\"mut<\"",
        "\"void\"",
        "\"i8\"",
        "\"i16\"",
        "\"i32\"",
        "\"i64\"",
        "\"u8\"",
        "\"u16\"",
        "\"u32\"",
        "\"u64\"",
        "\"usize\"",
        "\"f32\"",
        "\"f64\"",
        "\"bool\"",
        // Statements & control flow
        "\"guard <= \"",
        "\"var \"",
        "\"set \"",
        "\"st \"",
        "\"prefetch \"",
        "\"for_range\"",
        "\"par_for\"",
        "\"while_lt \"",
        "\"if_cond \"",
        "\"else_br\\n\"",
        "\"ret\"",
        "\"yield \"",
        // Reductions
        "\"reduce_add\"",
        "\"reduce_max\"",
        "\"reduce_min\"",
        "\"reduce_xor\"",
        // Memory / Misc / Call
        "\"const \"",
        "\"len \"",
        "\"mul_checked \"",
        "\"fma \"",
        "\"clamp \"",
        "\"sel \"",
        "\"cast \"",
        "\"ld \"",
        "\"q8_ld ~\"",
        "\"call \"",
        // Binary ALU
        "\"add\"",
        "\"sub\"",
        "\"mul\"",
        "\"div\"",
        "\"rem\"",
        "\"min\"",
        "\"max\"",
        "\"and\"",
        "\"or\"",
        "\"xor\"",
        "\"shl\"",
        "\"shr\"",
        "\"atan2\"",
        // Unary ALU
        "\"neg\"",
        "\"abs\"",
        "\"not\"",
        "\"sqrt\"",
        "\"sin\"",
        "\"cos\"",
        "\"tanh\"",
        "\"exp\"",
        "\"floor\"",
        "\"popcnt\"",
        // Comparisons
        "\"eq\"",
        "\"ne\"",
        "\"lt\"",
        "\"le\"",
        "\"gt\"",
        "\"ge\"",
        // Wave 1: Linear memory regions, disjoint splits, pow2 guards & loop control
        "\"arena\"",
        "\"arena_alloc \"",
        "\"split_mut \"",
        "\"guard_pow2 \"",
        "\"break_loop\"",
        "\"continue_loop\"",
        // Wave 2: Schemas, columnar SoA projections & zero-unwind Result<T, E>
        "\"schema \"",
        "\"soa_ro<\"",
        "\"soa_mut<\"",
        "\"col_ro \"",
        "\"col_mut \"",
        "\"res<\"",
        "\"ok \"",
        "\"err \"",
        "\"is_ok \"",
        "\"unwrap_ok \"",
        "\"unwrap_err \"",
        "\"try_ret \"",
    ];

    for tok in required_tokens {
        assert!(
            gbnf.contains(tok),
            "GBNF grammar missing required `!N2` token {tok}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. LLM Zero-Shot Prompt Card Tests
// ---------------------------------------------------------------------------

#[test]
fn llm_prompt_card_is_compact_complete_and_contains_valid_n2_example() {
    let card = emit_llm_prompt_card();
    assert!(
        card.len() < 3_000,
        "prompt card should stay compact (<3,000 chars), got {} chars",
        card.len()
    );
    // Word/symbol density sanity check (<550 tokens)
    let word_count = card.split_whitespace().count();
    assert!(
        word_count < 420,
        "prompt card too verbose ({word_count} whitespace-separated tokens)"
    );

    for primitive in [
        "!N2",
        "ro<T>",
        "mut<T>",
        "usize",
        "guard <=",
        "guard_pow2",
        "arena",
        "arena_alloc",
        "split_mut",
        "break_loop",
        "continue_loop",
        "schema",
        "soa_ro",
        "soa_mut",
        "col_ro",
        "col_mut",
        "res<T, E>",
        "ok ",
        "err ",
        "is_ok",
        "unwrap_ok",
        "unwrap_err",
        "try_ret",
        "var ",
        "set ",
        "ld ",
        "st ",
        "prefetch ",
        "q8_ld",
        "for_range",
        "par_for",
        "while_lt",
        "if_cond",
        "else_br",
        "reduce_",
        "yield",
        "mul_checked",
        "fma",
        "sel",
        "cast",
        "call",
        "ret",
    ] {
        assert!(
            card.contains(primitive),
            "prompt card missing key primitive `{primitive}`"
        );
    }

    // Extract the worked example after `EXAMPLE:` and verify it parses & proves cleanly!
    let (_, example_src) = card
        .split_once("EXAMPLE:\n")
        .expect("prompt card must include worked `EXAMPLE:`");
    let module = parse_sys_noe(example_src).expect("prompt card example must parse");
    let cert = verify_sys_module(&module).expect("prompt card example must pass static prover");
    assert_eq!(cert.functions.len(), 1);
    assert_eq!(cert.total_eliminated_bounds_checks(), 2);
}

// ---------------------------------------------------------------------------
// 3. Structured JSON Diagnostic Engine Tests (`src/sys/diag.rs`)
// ---------------------------------------------------------------------------

#[test]
fn diag_json_on_valid_systems_kernels_reports_22_eliminated_bounds_checks() {
    let path = "examples/sys/systems_kernels.noe";
    let src = fs::read_to_string(path).expect("systems_kernels.noe must exist");
    let report = check_source_report(path, &src);

    assert!(report.ok);
    assert_eq!(report.dialect, "!N2");
    assert_eq!(report.functions_verified, 6);
    assert_eq!(report.eliminated_bounds_checks, 22);
    assert!(report.diagnostics.is_empty());

    let json = report.to_json();
    let parsed = parse_single_line_json(&json);
    let obj = parsed.as_obj();
    assert!(obj["ok"].as_bool());
    assert_eq!(obj["dialect"].as_str(), "!N2");
    assert_eq!(obj["path"].as_str(), path);
    assert_eq!(obj["functions_verified"].as_i64(), 6);
    assert_eq!(obj["eliminated_bounds_checks"].as_i64(), 22);
    assert!(obj["diagnostics"].as_arr().is_empty());
}

#[test]
fn diag_json_on_valid_n1_reflex_capsule() {
    let path = "examples/reflex_classifier.noe";
    let src = fs::read_to_string(path).expect("reflex_classifier.noe must exist");
    let report = check_source_report(path, &src);
    assert!(report.ok);
    assert_eq!(report.dialect, "!N1");
    let parsed = parse_single_line_json(&report.to_json());
    assert!(parsed.as_obj()["ok"].as_bool());
    assert_eq!(parsed.as_obj()["dialect"].as_str(), "!N1");
}

#[test]
fn diag_json_classifies_parse_error_e1001() {
    let bad_syntax = "\
!N2
fn broken %0:ro<f32> -> f32
  %1 = add %0 1.0
  ret %1
end
";
    let report = check_source_report("broken.noe", bad_syntax);
    assert!(!report.ok);
    assert_eq!(report.diagnostics.len(), 1);
    assert_eq!(report.diagnostics[0].code, "E1001");
    assert_eq!(report.diagnostics[0].phase, "parse");
    assert_eq!(report.diagnostics[0].line, Some(3));
    assert!(report.diagnostics[0].fix_template.is_some());

    let parsed = parse_single_line_json(&report.to_json());
    let obj = parsed.as_obj();
    assert!(!obj["ok"].as_bool());
    let d0 = obj["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), "E1001");
    assert_eq!(d0["severity"].as_str(), "error");
    assert_eq!(d0["phase"].as_str(), "parse");
    assert_eq!(d0["func"], JsonVal::Null);
    assert_eq!(d0["line"].as_i64(), 3);
    assert!(!d0["hint"].as_str().is_empty());

    // Also verify `!N1` ParseError conversion
    let n1_err = parse_noe("!N1 bad_arity\n@ 0\n").unwrap_err();
    let n1_diag = Diagnostic::from_n1_parse_error(&n1_err);
    assert_eq!(n1_diag.code, "E1001");
    assert_eq!(n1_diag.phase, "parse");
    parse_single_line_json(&CheckReport::err("!N1", "bad_n1.noe", n1_diag).to_json());
}

#[test]
fn diag_json_classifies_unproven_bounds_e3001_with_fix_template() {
    let bad_bounds = "\
!N2
fn bad_load %0:ro<f32> %1:usize -> f32
  %2:f32 = ld %0 %1
  ret %2
end
";
    let report = check_source_report("bad_bounds.noe", bad_bounds);
    assert!(!report.ok);
    assert_eq!(report.diagnostics.len(), 1);
    let diag = &report.diagnostics[0];
    assert_eq!(diag.code, "E3001");
    assert_eq!(diag.phase, "prover");
    assert_eq!(diag.func.as_deref(), Some("bad_load"));

    let tpl = diag
        .fix_template
        .as_deref()
        .expect("E3001 must include a concrete fix_template");
    assert!(tpl.contains("min"), "fix_template missing `min`: {tpl}");
    assert!(
        tpl.contains("guard <="),
        "fix_template missing `guard <=`: {tpl}"
    );
    assert!(
        tpl.contains("for_range"),
        "fix_template missing `for_range`: {tpl}"
    );
    assert!(tpl.contains("%0"), "fix_template should reference `%0`");

    let parsed = parse_single_line_json(&report.to_json());
    let d0 = parsed.as_obj()["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), "E3001");
    assert_eq!(d0["func"].as_str(), "bad_load");
    assert!(d0["fix_template"].as_str().contains("guard <="));
}

#[test]
fn diag_json_classifies_linear_alias_e3002() {
    let alias_src = "\
!N2
fn callee %0:mut<f32> %1:ro<f32> -> f32
  %2:usize = len %1
  guard <= 1 %2
  %3:f32 = ld %1 0
  ret %3
end

fn caller %0:mut<f32> -> f32
  %1:f32 = call callee %0 %0
  ret %1
end
";
    let report = check_source_report("alias.noe", alias_src);
    assert!(!report.ok);
    let diag = &report.diagnostics[0];
    assert_eq!(diag.code, "E3002");
    assert_eq!(diag.phase, "prover");
    assert_eq!(diag.func.as_deref(), Some("caller"));
    assert!(diag.fix_template.is_some());

    let parsed = parse_single_line_json(&report.to_json());
    let d0 = parsed.as_obj()["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), "E3002");
    assert_eq!(d0["func"].as_str(), "caller");
    assert!(d0["hint"].as_str().contains("mut<T>"));
}

#[test]
fn diag_json_classifies_type_undef_ssa_and_readonly_errors() {
    // E2001: Type mismatch
    let type_mismatch = "\
!N2
fn bad_type %0:f32 %1:i32 -> f32
  %2:f32 = add %0 %1
  ret %2
end
";
    let r = check_source_report("type.noe", type_mismatch);
    assert_eq!(r.diagnostics[0].code, "E2001");
    assert_eq!(r.diagnostics[0].phase, "typecheck");
    assert_eq!(r.diagnostics[0].func.as_deref(), Some("bad_type"));
    parse_single_line_json(&r.to_json());

    // E2002: Undefined register
    let undef_reg = "\
!N2
fn bad_undef %0:f32 -> f32
  %1:f32 = add %0 %99
  ret %1
end
";
    let r = check_source_report("undef.noe", undef_reg);
    assert_eq!(r.diagnostics[0].code, "E2002");
    assert_eq!(r.diagnostics[0].phase, "typecheck");
    assert_eq!(r.diagnostics[0].func.as_deref(), Some("bad_undef"));
    parse_single_line_json(&r.to_json());

    // E3003: SSA single-assignment violation
    let ssa_dup = "\
!N2
fn bad_ssa %0:f32 -> f32
  %1:f32 = add %0 1.0
  %1:f32 = add %0 2.0
  ret %1
end
";
    let r = check_source_report("ssa.noe", ssa_dup);
    assert_eq!(r.diagnostics[0].code, "E3003");
    assert_eq!(r.diagnostics[0].phase, "prover");
    assert_eq!(r.diagnostics[0].func.as_deref(), Some("bad_ssa"));
    parse_single_line_json(&r.to_json());

    // E3004: Read-only mutation
    let ro_mut = "\
!N2
fn bad_ro_store %0:ro<f32> -> void
  %1:usize = len %0
  guard <= 1 %1
  st %0 0 1.0
  ret
end
";
    let r = check_source_report("ro.noe", ro_mut);
    assert_eq!(r.diagnostics[0].code, "E3004");
    assert_eq!(r.diagnostics[0].phase, "prover");
    assert_eq!(r.diagnostics[0].func.as_deref(), Some("bad_ro_store"));
    parse_single_line_json(&r.to_json());
}

#[test]
fn json_string_escaper_roundtrips_special_and_control_chars() {
    let nasty = "quote\"slash\\nl\ncr\rtab\tbs\x08ff\x0cctrl\x01unicode:Νόησις";
    let escaped = escape_json_str(nasty);
    let wrapped = format!("\"{escaped}\"");
    let parsed = parse_single_line_json(&wrapped);
    assert_eq!(parsed.as_str(), nasty);
}

// ---------------------------------------------------------------------------
// 4. CLI Binary End-to-End Tests (`noesis mask` & `noesis check --diag json`)
// ---------------------------------------------------------------------------

fn noesis_bin() -> &'static str {
    env!("CARGO_BIN_EXE_noesis")
}

fn temp_noe_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "noesis_ai_toolchain_{}_{}.noe",
        std::process::id(),
        tag
    ))
}

#[test]
fn cli_mask_gbnf_and_prompt_work_and_reject_invalid_format() {
    // Default (`noesis mask`) -> GBNF
    let out_default = Command::new(noesis_bin())
        .arg("mask")
        .output()
        .expect("failed to execute `noesis mask`");
    assert!(out_default.status.success());
    assert_eq!(
        String::from_utf8(out_default.stdout).unwrap(),
        emit_n2_gbnf()
    );

    // Explicit `--format gbnf`
    let out_gbnf = Command::new(noesis_bin())
        .args(["mask", "--format", "gbnf"])
        .output()
        .expect("failed to execute `noesis mask --format gbnf`");
    assert!(out_gbnf.status.success());
    assert_eq!(String::from_utf8(out_gbnf.stdout).unwrap(), emit_n2_gbnf());

    // Explicit `--format prompt`
    let out_prompt = Command::new(noesis_bin())
        .args(["mask", "--format", "prompt"])
        .output()
        .expect("failed to execute `noesis mask --format prompt`");
    assert!(out_prompt.status.success());
    assert_eq!(
        String::from_utf8(out_prompt.stdout).unwrap(),
        emit_llm_prompt_card()
    );

    // Invalid format exits non-zero
    let out_bad = Command::new(noesis_bin())
        .args(["mask", "--format", "yaml"])
        .output()
        .expect("failed to execute `noesis mask --format yaml`");
    assert!(!out_bad.status.success());
    let stderr = String::from_utf8(out_bad.stderr).unwrap();
    assert!(stderr.contains("invalid --format"));
}

#[test]
fn cli_check_diag_json_succeeds_on_valid_module_and_fails_with_json_on_error() {
    // 1. Valid `!N2` module -> exit 0, valid single-line JSON with 22 eliminated bounds checks
    let out_ok = Command::new(noesis_bin())
        .args([
            "check",
            "examples/sys/systems_kernels.noe",
            "--diag",
            "json",
        ])
        .output()
        .expect("failed to run `noesis check --diag json`");
    assert!(out_ok.status.success());
    assert!(
        out_ok.stderr.is_empty(),
        "expected empty stderr on --diag json, got: {}",
        String::from_utf8_lossy(&out_ok.stderr)
    );
    let stdout_ok = String::from_utf8(out_ok.stdout).unwrap();
    let parsed_ok = parse_single_line_json(stdout_ok.trim_end());
    assert!(parsed_ok.as_obj()["ok"].as_bool());
    assert_eq!(parsed_ok.as_obj()["eliminated_bounds_checks"].as_i64(), 22);
    assert_eq!(parsed_ok.as_obj()["functions_verified"].as_i64(), 6);

    // 2. Flag before positional path (`--diag=json`) also works
    let out_ok2 = Command::new(noesis_bin())
        .args(["check", "--diag=json", "examples/sys/systems_kernels.noe"])
        .output()
        .expect("failed to run `noesis check --diag=json`");
    assert!(out_ok2.status.success());
    let parsed_ok2 = parse_single_line_json(String::from_utf8(out_ok2.stdout).unwrap().trim_end());
    assert!(parsed_ok2.as_obj()["ok"].as_bool());

    // 3. Invalid bounds module -> exit code 1 AND valid JSON with E3001 on stdout!
    let bad_path = temp_noe_path("bad_bounds");
    fs::write(
        &bad_path,
        "!N2\nfn oob %0:ro<u64> %1:usize -> u64\n  %2:u64 = ld %0 %1\n  ret %2\nend\n",
    )
    .expect("write temp bad_bounds.noe");

    let out_err = Command::new(noesis_bin())
        .args(["check", bad_path.to_str().unwrap(), "--diag", "json"])
        .output()
        .expect("failed to run `noesis check` on bad_bounds");
    let _ = fs::remove_file(&bad_path);

    assert_eq!(
        out_err.status.code(),
        Some(1),
        "must exit with code 1 when ok == false"
    );
    assert!(
        out_err.stderr.is_empty(),
        "stderr should stay clean in --diag json mode, got: {}",
        String::from_utf8_lossy(&out_err.stderr)
    );
    let stdout_err = String::from_utf8(out_err.stdout).unwrap();
    let parsed_err = parse_single_line_json(stdout_err.trim_end());
    let obj_err = parsed_err.as_obj();
    assert!(!obj_err["ok"].as_bool());
    let d0 = obj_err["diagnostics"].as_arr()[0].as_obj();
    assert_eq!(d0["code"].as_str(), "E3001");
    assert_eq!(d0["func"].as_str(), "oob");
    assert!(d0["fix_template"].as_str().contains("for_range"));

    // 4. Missing file with `--diag json` -> exit code 1 AND valid JSON with E0001
    let missing_path = temp_noe_path("does_not_exist");
    let out_missing = Command::new(noesis_bin())
        .args(["check", missing_path.to_str().unwrap(), "--diag", "json"])
        .output()
        .expect("failed to run `noesis check` on missing file");
    assert_eq!(out_missing.status.code(), Some(1));
    let parsed_missing =
        parse_single_line_json(String::from_utf8(out_missing.stdout).unwrap().trim_end());
    assert!(!parsed_missing.as_obj()["ok"].as_bool());
    assert_eq!(
        parsed_missing.as_obj()["diagnostics"].as_arr()[0].as_obj()["code"].as_str(),
        "E0001"
    );

    // 5. Default / `--diag human` keeps classic human output
    let out_human = Command::new(noesis_bin())
        .args([
            "check",
            "examples/sys/systems_kernels.noe",
            "--diag",
            "human",
        ])
        .output()
        .expect("failed to run `noesis check --diag human`");
    assert!(out_human.status.success());
    let stdout_human = String::from_utf8(out_human.stdout).unwrap();
    assert!(stdout_human.contains("22 bounds check(s) statically eliminated"));
}
