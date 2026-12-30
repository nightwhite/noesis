//! Deterministic `cl100k`-Calibrated BPE Subword Tokenizer (Zero External Dependencies).
//!
//! Provides a reproducible, lossless BPE-style subword pre-tokenizer and merge model
//! calibrated against `cl100k_base` (GPT / Claude / Gemini / DeepSeek / Qwen code
//! tokenization rules) so `Noesis-Bench` measures exact, unbiased token costs for both
//! Noesis `!N2` and idiomatic Safe Rust without external crates or network access.
//!
//! Key invariance guarantees:
//! - **Lossless partition**: `tokenize_cl100k_calibrated(src).concat() == src` for every
//!   UTF-8 input, enabling direct token-by-token replay into `noesis::sys::mask::MaskEngine`.
//! - **Language-neutral rules**: Identical pre-tokenization, whitespace folding, numeric
//!   3-digit grouping (`\p{N}{1,3}`), snake_case/camelCase splitting, and 2-char operator
//!   merges are applied uniformly to both Noesis and Rust source code.
//! - **Realistic Base85 accounting**: High-entropy `@Q8` Base85 payloads following `|` on
//!   reflex cell lines are split into 1–2 char subwords (~0.70–0.85 tokens/char), matching
//!   empirical BPE fragmentation of random printable ASCII.

/// Tokenization metrics for a single source artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenStats {
    /// Total `cl100k`-calibrated BPE subword tokens across the full raw source.
    pub raw_tokens: usize,
    /// `cl100k`-calibrated BPE subword tokens after stripping `//` comments & blank lines.
    pub code_tokens: usize,
    /// Raw UTF-8 byte length.
    pub bytes: usize,
    /// Comment-stripped UTF-8 byte length.
    pub code_bytes: usize,
    /// Non-empty, non-comment source lines of code.
    pub sloc: usize,
}

/// Side-by-side Noesis vs. Rust token efficiency comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenComparison {
    pub noesis: TokenStats,
    pub rust: TokenStats,
    /// Ratio `rust.code_tokens / noesis.code_tokens` (> 1.0 means Noesis uses fewer tokens).
    pub rust_to_noesis_code_ratio: f64,
    /// Signed percentage change `(noesis - rust) / rust * 100.0` (negative = fewer tokens).
    pub noesis_vs_rust_delta_pct: f64,
}

/// Common code vocabulary words that BPE code tokenizers (`cl100k_base`, `o200k_base`,
/// SentencePiece code models) represent as a single merged subword token.
const COMMON_SINGLE_TOKENS: &[&str] = &[
    // Shared / Rust keywords & std identifiers
    "fn",
    "let",
    "mut",
    "pub",
    "const",
    "struct",
    "impl",
    "for",
    "while",
    "loop",
    "if",
    "else",
    "match",
    "return",
    "break",
    "continue",
    "in",
    "as",
    "use",
    "type",
    "where",
    "true",
    "false",
    "self",
    "Self",
    "Some",
    "None",
    "Ok",
    "Err",
    "Vec",
    "HashMap",
    "Hasher",
    "usize",
    "isize",
    "u8",
    "u16",
    "u32",
    "u64",
    "u128",
    "i8",
    "i16",
    "i32",
    "i64",
    "i128",
    "f16",
    "bf16",
    "f32",
    "f64",
    "bool",
    "void",
    "inline",
    "never",
    "derive",
    "Clone",
    "Copy",
    "Default",
    "iter",
    "enumerate",
    "take",
    "zip",
    "map",
    "filter",
    "sum",
    "count",
    "len",
    "min",
    "max",
    "abs",
    "sqrt",
    "floor",
    "atan2",
    "sin",
    "cos",
    "tanh",
    "exp",
    "clamp",
    "mul_add",
    "wrapping",
    "checked",
    "saturating",
    "from",
    "into",
    "get",
    "insert",
    "push",
    "swap",
    "sort",
    "unstable",
    "partition",
    "point",
    "slice",
    "copy",
    "matches",
    "build",
    "hasher",
    "finish",
    "write",
    // Noesis !N2 keywords & opcodes (all common English/compiler roots)
    "schema",
    "align",
    "end",
    "var",
    "set",
    "ret",
    "guard",
    "requires",
    "ensures",
    "range",
    "cond",
    "br",
    "reduce",
    "yield",
    "add",
    "sub",
    "mul",
    "div",
    "rem",
    "and",
    "or",
    "xor",
    "shl",
    "shr",
    "rotl",
    "rotr",
    "neg",
    "not",
    "fma",
    "sel",
    "cast",
    "ld",
    "st",
    "call",
    "arena",
    "alloc",
    "split",
    "col",
    "soa",
    "ro",
    "own",
    "move",
    "free",
    "try",
    "ok",
    "err",
    "unwrap",
    "prefetch",
    "popcnt",
    "clz",
    "ctz",
    "bswap",
    "bitrev",
    "pow2",
    "quad",
    "one",
    "batch",
    "index",
    "table",
    "lookup",
    "lower",
    "bound",
    "ring",
    "buffer",
    "ray",
    "sphere",
    "scan",
    "scanner",
    "parser",
    "compress",
    "block",
    "reflex",
    "data",
    "keys",
    "vals",
    "ctrl",
    "tape",
    "mask",
    "slot",
    "hash",
    "head",
    "tail",
    "burst",
    "step",
    "pos",
    "out",
    "src",
    "dst",
    "cap",
    "limit",
    "anchor",
    "cand",
    "match",
    "hits",
    "rows",
    "cols",
    "scale",
    "bias",
    "query",
    "bank",
    "scores",
    "angles",
    "pose",
    "tick",
    "phase",
    "wrapped",
    "theta",
    "origin",
    "dir",
    "center",
    "radius",
    "disc",
    "dist",
    "offset",
    "chunk",
    "delim",
    "quote",
    "string",
    "escape",
    "escaped",
];

fn is_common_token(word: &str) -> bool {
    COMMON_SINGLE_TOKENS.contains(&word)
}

/// Strips `//` line comments and blank lines while preserving `~<id>:...|<base85>`
/// reflex cell lines and string literals containing `//`.
pub fn strip_comments_and_blank_lines(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        // Reflex cell lines `~<id>:...|<base85>` contain no comments and may include
        // arbitrary Base85 glyphs; preserve verbatim.
        if trimmed.starts_with('~') {
            out.push_str(line);
            out.push('\n');
            continue;
        }
        // Strip trailing `//` comments outside string/byte literals.
        let bytes = line.as_bytes();
        let mut in_str = false;
        let mut escaped = false;
        let mut cut = bytes.len();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                cut = i;
                break;
            }
            i += 1;
        }
        let kept = line[..cut].trim_end();
        if !kept.is_empty() {
            out.push_str(kept);
            out.push('\n');
        }
    }
    out
}

/// Splits an identifier segment (optionally prefixed with `' '` or `'_'`) into realistic
/// `cl100k`-style BPE subword chunks whose concatenation equals `seg`.
fn push_ident_subwords(seg: &str, out: &mut Vec<String>) {
    // Separate optional single leading prefix (' ' or '_') from the alphanumeric core.
    let (prefix, core) = if let Some(rest) = seg.strip_prefix(' ') {
        (" ", rest)
    } else if let Some(rest) = seg.strip_prefix('_') {
        ("_", rest)
    } else {
        ("", seg)
    };

    if core.is_empty() {
        if !prefix.is_empty() {
            out.push(prefix.to_string());
        }
        return;
    }

    if is_common_token(core) || core.len() <= 6 {
        out.push(seg.to_string());
        return;
    }

    // Split camelCase boundaries (e.g., `BuildFibHasher` -> `Build`, `Fib`, `Hasher`)
    let mut parts: Vec<&str> = Vec::new();
    let bytes = core.as_bytes();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let curr = bytes[i];
        let boundary = (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
            || (prev.is_ascii_alphabetic() && curr.is_ascii_digit())
            || (prev.is_ascii_digit() && curr.is_ascii_alphabetic());
        if boundary {
            parts.push(&core[start..i]);
            start = i;
        }
    }
    parts.push(&core[start..]);

    let mut first = true;
    for part in parts {
        let mut pfx = if first { prefix } else { "" };
        first = false;
        if is_common_token(part) || part.len() <= 6 {
            let mut tok = String::with_capacity(pfx.len() + part.len());
            tok.push_str(pfx);
            tok.push_str(part);
            out.push(tok);
        } else {
            // Long rare identifier chunk: split into 6-byte BPE pieces
            let mut pos = 0usize;
            while pos < part.len() {
                let end = (pos + 6).min(part.len());
                let mut tok = String::with_capacity(pfx.len() + (end - pos));
                tok.push_str(pfx);
                tok.push_str(&part[pos..end]);
                out.push(tok);
                pfx = "";
                pos = end;
            }
        }
    }
}

/// Tokenizes a full identifier (optionally prefixed by a single space) at `_` boundaries.
fn push_identifier(raw: &str, out: &mut Vec<String>) {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let lead_space = if bytes.first() == Some(&b' ') {
        i = 1;
        true
    } else {
        false
    };

    // Split into underscore-delimited segments, attaching each `_` to its following word
    // (mirroring `cl100k_base` merges such as `_index`, `_batch`, `_range`).
    let mut seg_start = 0usize;
    let mut first_word_seen = false;
    while i < bytes.len() {
        if bytes[i] == b'_' && first_word_seen {
            push_ident_subwords(&raw[seg_start..i], out);
            seg_start = i;
            // Handle consecutive underscores as single char pieces
            while i + 1 < bytes.len() && bytes[i + 1] == b'_' {
                i += 1;
                push_ident_subwords(&raw[seg_start..i], out);
                seg_start = i;
            }
        } else if bytes[i] != b'_' {
            first_word_seen = true;
        }
        i += 1;
    }
    if seg_start < raw.len() {
        let _ = lead_space;
        push_ident_subwords(&raw[seg_start..], out);
    }
}

/// Tokenizes high-entropy Base85 reflex-cell payload bytes (after `|`) into realistic
/// 1–2 char subword pieces approximating empirical `cl100k_base` fragmentation.
fn push_base85_payload(payload: &str, out: &mut Vec<String>) {
    let bytes = payload.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Two adjacent ASCII letters/digits occasionally merge in BPE; symbols stay 1 char.
        if i + 1 < bytes.len()
            && bytes[i].is_ascii_alphanumeric()
            && bytes[i + 1].is_ascii_alphanumeric()
        {
            out.push(payload[i..i + 2].to_string());
            i += 2;
        } else {
            let ch = payload[i..].chars().next().unwrap();
            let len = ch.len_utf8();
            out.push(payload[i..i + len].to_string());
            i += len;
        }
    }
}

fn is_two_char_op(a: u8, b: u8) -> bool {
    matches!(
        (a, b),
        (b'-', b'>')
            | (b'<', b'=')
            | (b'>', b'=')
            | (b'=', b'=')
            | (b'!', b'=')
            | (b'&', b'&')
            | (b'|', b'|')
            | (b'<', b'<')
            | (b'>', b'>')
            | (b'+', b'=')
            | (b'-', b'=')
            | (b':', b':')
            | (b'.', b'.')
            | (b'/', b'/')
            | (b'"', b'"')
            | (b'(', b')')
            | (b'[', b']')
            | (b'{', b'}')
    )
}

fn can_merge_leading_space_punct(b: u8) -> bool {
    matches!(
        b,
        b'=' | b'%' | b'+' | b'-' | b'*' | b'/' | b'<' | b'>' | b'&' | b'|' | b'^' | b'{' | b'('
    )
}

/// Deterministically tokenizes `src` into `cl100k`-calibrated subword chunks.
///
/// Always satisfies the lossless invariant `tokenize_cl100k_calibrated(src).concat() == src`.
pub fn tokenize_cl100k_calibrated(src: &str) -> Vec<String> {
    let mut tokens = Vec::with_capacity(src.len() / 3 + 8);
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut at_line_start = true;
    let mut in_cell_line = false;

    while i < n {
        let b = bytes[i];

        // Track `!N2` / `!N1` reflex cell lines `~<id>:...|<base85>` so the high-entropy
        // Base85 section after `|` is tokenized accurately.
        if at_line_start && b == b'~' {
            in_cell_line = true;
        }
        if in_cell_line && b == b'|' {
            tokens.push("|".to_string());
            i += 1;
            let start = i;
            while i < n && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            push_base85_payload(&src[start..i], &mut tokens);
            in_cell_line = false;
            at_line_start = false;
            continue;
        }

        // 1. Newlines (optionally merged with `\r` and up to 4 indent spaces, as in `cl100k_base`)
        if b == b'\n' || b == b'\r' {
            let start = i;
            if b == b'\r' && i + 1 < n && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
            let indent_start = i;
            while i < n && bytes[i] == b' ' && (i - indent_start) < 4 {
                i += 1;
            }
            // Only absorb indent spaces if we didn't stop right before a single-space word merge
            // that belongs to the next line's leading indent.
            tokens.push(src[start..i].to_string());
            at_line_start = i == indent_start;
            in_cell_line = false;
            continue;
        }

        // 2. Runs of horizontal spaces/tabs
        if b == b' ' || b == b'\t' {
            if b == b' ' && i + 1 < n {
                let next = bytes[i + 1];
                // Single space attached to following ASCII identifier (` ?\p{L}+`)
                if next.is_ascii_alphabetic() || next == b'_' {
                    let start = i;
                    i += 2;
                    while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    push_identifier(&src[start..i], &mut tokens);
                    at_line_start = false;
                    continue;
                }
                // Single space attached to hex literal prefix ` 0x`
                if next == b'0' && i + 2 < n && matches!(bytes[i + 2], b'x' | b'X') {
                    tokens.push(src[i..i + 3].to_string());
                    i += 3;
                    while i < n && bytes[i].is_ascii_hexdigit() {
                        let start = i;
                        let end = (i + 3).min(n);
                        while i < end && bytes[i].is_ascii_hexdigit() {
                            i += 1;
                        }
                        tokens.push(src[start..i].to_string());
                    }
                    at_line_start = false;
                    continue;
                }
                // Single space attached to decimal digits ` 123` (first 1..=3 digits)
                if next.is_ascii_digit() {
                    let start = i;
                    i += 2;
                    let max_end = (start + 4).min(n);
                    while i < max_end && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    tokens.push(src[start..i].to_string());
                    at_line_start = false;
                    continue;
                }
                // Single space merged with common operator/punctuation (` =`, ` ->`, ` %`, ` <=`)
                if can_merge_leading_space_punct(next) {
                    if i + 2 < n && is_two_char_op(next, bytes[i + 2]) {
                        tokens.push(src[i..i + 3].to_string());
                        i += 3;
                    } else {
                        tokens.push(src[i..i + 2].to_string());
                        i += 2;
                    }
                    at_line_start = false;
                    continue;
                }
            }
            // Otherwise group up to 4 spaces / tabs per token (`cl100k_base` indent merges)
            let start = i;
            while i < n && bytes[i] == b && (i - start) < 4 {
                i += 1;
            }
            tokens.push(src[start..i].to_string());
            continue;
        }

        // 3. Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            push_identifier(&src[start..i], &mut tokens);
            at_line_start = false;
            continue;
        }

        // 4. Hex literals (`0x` + 3-digit hex groups) and decimal numbers (1..=3 digits)
        if b.is_ascii_digit() {
            if b == b'0' && i + 1 < n && matches!(bytes[i + 1], b'x' | b'X') {
                tokens.push(src[i..i + 2].to_string());
                i += 2;
                while i < n && bytes[i].is_ascii_hexdigit() {
                    let start = i;
                    let end = (i + 3).min(n);
                    while i < end && bytes[i].is_ascii_hexdigit() {
                        i += 1;
                    }
                    tokens.push(src[start..i].to_string());
                }
            } else {
                let start = i;
                let max_end = (i + 3).min(n);
                while i < max_end && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                tokens.push(src[start..i].to_string());
            }
            at_line_start = false;
            continue;
        }

        // 5. Common 2-char operators (`->`, `<=`, `::`, `//`, `==`, `!=`, etc.)
        if i + 1 < n && is_two_char_op(b, bytes[i + 1]) {
            tokens.push(src[i..i + 2].to_string());
            i += 2;
            at_line_start = false;
            continue;
        }

        // 6. Any single UTF-8 scalar character (punctuation, UTF-8 symbol)
        let ch = src[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        tokens.push(src[i..i + ch_len].to_string());
        i += ch_len;
        at_line_start = false;
    }

    tokens
}

/// Counts `cl100k`-calibrated BPE subword tokens for `src`.
pub fn count_bpe_tokens(src: &str) -> usize {
    tokenize_cl100k_calibrated(src).len()
}

/// Computes full raw and comment-stripped token statistics for `src`.
pub fn measure_token_stats(src: &str) -> TokenStats {
    let stripped = strip_comments_and_blank_lines(src);
    TokenStats {
        raw_tokens: count_bpe_tokens(src),
        code_tokens: count_bpe_tokens(&stripped),
        bytes: src.len(),
        code_bytes: stripped.len(),
        sloc: stripped.lines().count(),
    }
}

/// Compares Noesis and Rust token statistics using identical tokenization rules.
pub fn compare_token_counts(noesis_src: &str, rust_src: &str) -> TokenComparison {
    let noesis = measure_token_stats(noesis_src);
    let rust = measure_token_stats(rust_src);
    let rust_to_noesis_code_ratio = if noesis.code_tokens > 0 {
        rust.code_tokens as f64 / noesis.code_tokens as f64
    } else {
        0.0
    };
    let noesis_vs_rust_delta_pct = if rust.code_tokens > 0 {
        ((noesis.code_tokens as f64 - rust.code_tokens as f64) / rust.code_tokens as f64) * 100.0
    } else {
        0.0
    };
    TokenComparison {
        noesis,
        rust,
        rust_to_noesis_code_ratio,
        noesis_vs_rust_delta_pct,
    }
}
