//! Noesis `!N3` First-Class RAII Heap Containers (`String`, `Vec`, `Map`, `KvStore`,
//! `HttpServer`, `HttpReq`) + `std::*` Native Prelude (`io`, `env`, `fs`, `kv`, `http`,
//! `time`, `rt`) Desugaring Pass.
//!
//! Zero external dependencies, zero GC, zero `'a` lifetime annotations, and deterministic
//! compiler-inserted RAII `drop` at every lexical block exit, loop `break`/`continue`,
//! early/normal `ret`, `var` reassignment, and temporary expression boundary.
//!
//! Composes seamlessly with:
//! - `n3_types` (`struct`, tagged `enum`, exhaustive `match`, `impl`)
//! - `async_rt` (`async fn`, `await`, LIFO `defer`, `block_on`)
//! - core `n3` (`extern fn`, byte-slice `.at`/`.at_ci`/`.put`/`.swap`, `arena_alloc`, `reduce`)

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{FrontendError, FrontendErrorKind};

/// Fast pre-check: returns `true` only if `!N3` source uses any RAII container type,
/// `std::*` prelude namespace, or standalone string literal outside `.at`/`.at_ci`/`.put`/
/// `__noesis_str_from_lit`, so existing pure `!N3` modules incur zero overhead and preserve
/// exact 1:1 line maps.
pub fn needs_std_raii_desugaring(src: &str) -> bool {
    let toks = match tokenize(src) {
        Ok(t) => t,
        Err(_) => return false,
    };
    let mut i = 0usize;
    while i < toks.len() {
        match &toks[i].kind {
            TokKind::Ident(id) => {
                if matches!(
                    id.as_str(),
                    "String" | "Vec" | "Map" | "KvStore" | "HttpServer" | "HttpReq"
                ) {
                    return true;
                }
                if matches!(
                    id.as_str(),
                    "std" | "io" | "env" | "fs" | "kv" | "http" | "time" | "rt"
                ) && matches!(toks.get(i + 1).map(|t| &t.kind), Some(TokKind::Op(op)) if op == "::")
                {
                    return true;
                }
            }
            TokKind::Str(_) if !is_preserved_raw_str_context(&toks, i) => {
                return true;
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Returns `true` if the `TokKind::Str` at `str_idx` is the raw string argument of
/// `__noesis_str_from_lit("...")`, `.at(pos, "...")`, `.at_ci(pos, "...")`, or `.put(pos, "...")`.
fn is_preserved_raw_str_context(toks: &[Tok], str_idx: usize) -> bool {
    // Pattern 1: `__noesis_str_from_lit("...")`
    if str_idx >= 2
        && matches!(&toks[str_idx - 1].kind, TokKind::Op(op) if op == "(")
        && matches!(&toks[str_idx - 2].kind, TokKind::Ident(id) if id == "__noesis_str_from_lit")
    {
        return true;
    }
    // Pattern 2: `.<at|at_ci|put>(..., "...")`
    // Walk backwards to find the matching `(` at paren depth 0, ensuring we are after a `,`.
    let mut j = str_idx;
    let mut depth = 0usize;
    let mut saw_comma = false;
    while j > 0 {
        j -= 1;
        match &toks[j].kind {
            TokKind::Op(op) if op == ")" || op == "]" || op == "}" => depth += 1,
            TokKind::Op(op) if op == "(" || op == "[" || op == "{" => {
                if depth == 0 {
                    if op == "(" && saw_comma && j >= 2 {
                        let is_dot = matches!(&toks[j - 2].kind, TokKind::Op(o) if o == ".");
                        let is_intrinsic = matches!(
                            &toks[j - 1].kind,
                            TokKind::Ident(m) if matches!(m.as_str(), "at" | "at_ci" | "put")
                        );
                        return is_dot && is_intrinsic;
                    }
                    return false;
                }
                depth -= 1;
            }
            TokKind::Op(op) if op == "," && depth == 0 => {
                saw_comma = true;
            }
            _ => {}
        }
    }
    false
}

/// Desugars `!N3` RAII containers (`String`, `Vec`, `Map`, `KvStore`, `HttpServer`, `HttpReq`),
/// string literals, and `std::*` prelude calls into pure `!N3` with explicit `extern fn`
/// declarations and automatic compiler-inserted RAII drops.
pub fn desugar_n3_std_raii(src: &str) -> Result<String, FrontendError> {
    Ok(desugar_n3_std_raii_with_map(src)?.text)
}

/// Physical intermediate lines; blank separators have no source construct.
#[derive(Default)]
pub(super) struct RaiiRewrite {
    pub(super) text: String,
    pub(super) input_lines: Vec<Option<usize>>,
    // Rewritten declaration line -> actual catalog entry. Never mark a user declaration,
    // even when it suppressed an auto declaration of exactly the same signature.
    pub(super) generated_externs: BTreeMap<usize, &'static str>,
    // For source diagnostics only: generated storage externs without any
    // occurrence of their name among the original module's identifier tokens.
    pub(super) container_writes: HashSet<&'static str>,
    // Public rewritten line -> legal line-break anchors in its expression fragments.
    splits: BTreeMap<usize, Vec<SplitAnchor>>,
}

impl RaiiRewrite {
    fn push(&mut self, text: &str, origin: Option<usize>) {
        self.text.push_str(text);
        self.text.push('\n');
        self.input_lines.push(origin);
    }

    fn push_code(&mut self, line: AnnotatedCode, origin: usize) {
        self.push(&line.text, Some(origin));
        if !line.splits.is_empty() {
            self.splits.insert(self.input_lines.len(), line.splits);
        }
    }

    fn append(&mut self, section: Self) {
        let offset = self.input_lines.len();
        self.splits.extend(
            section
                .splits
                .into_iter()
                .map(|(line, anchors)| (line + offset, anchors)),
        );
        self.generated_externs.extend(
            section
                .generated_externs
                .into_iter()
                .map(|(line, decl)| (line + offset, decl)),
        );
        self.text.push_str(&section.text);
        self.input_lines.extend(section.input_lines);
    }

    /// The ordinary composite parser already accepts newlines at the scalar
    /// match pattern/RHS boundaries. Keep public text exactly as before and
    /// render a separate physical-line view for that parser only. Generated
    /// extern evidence belongs to this view's positions, not original lines.
    pub(super) fn into_composite_view(
        self,
        original_line_count: usize,
    ) -> Result<Self, FrontendError> {
        if self.splits.is_empty() {
            return Ok(self);
        }
        if self.input_lines.len() != self.text.lines().count()
            || self
                .input_lines
                .iter()
                .flatten()
                .any(|line| !(1..=original_line_count).contains(line))
        {
            return Err(inconsistent_scalar_projection());
        }

        let mut out = Self {
            container_writes: self.container_writes,
            ..Self::default()
        };
        let mut splits = self.splits;
        let mut externs = self.generated_externs;
        for (index, (text, origin)) in self.text.lines().zip(self.input_lines).enumerate() {
            let line = index + 1;
            let anchors = splits.remove(&line);
            if let Some(declaration) = externs.remove(&line) {
                // A generated declaration is emitted atomically; never tag a
                // fragment or conflate its canonical and original coordinates.
                if anchors.is_some() || origin.is_none() {
                    return Err(inconsistent_scalar_projection());
                }
                out.generated_externs
                    .insert(out.input_lines.len() + 1, declaration);
            }
            if let Some(anchors) = anchors {
                if anchors.is_empty() || origin.is_none() {
                    return Err(inconsistent_scalar_projection());
                }
                let mut start = 0;
                let mut source_origin = origin;
                for anchor in anchors {
                    let fragment = text
                        .get(start..anchor.offset)
                        .ok_or_else(inconsistent_scalar_projection)?;
                    if fragment.trim().is_empty()
                        || anchor.offset >= text.len()
                        || !(1..=original_line_count).contains(&anchor.origin)
                    {
                        return Err(inconsistent_scalar_projection());
                    }
                    out.push(fragment, source_origin);
                    start = anchor.offset;
                    source_origin = Some(anchor.origin);
                }
                let fragment = text
                    .get(start..)
                    .ok_or_else(inconsistent_scalar_projection)?;
                if fragment.trim().is_empty() {
                    return Err(inconsistent_scalar_projection());
                }
                out.push(fragment, source_origin);
            } else {
                out.push(text, origin);
            }
        }
        if !splits.is_empty()
            || !externs.is_empty()
            || out.input_lines.len() != out.text.lines().count()
        {
            return Err(inconsistent_scalar_projection());
        }
        Ok(out)
    }
}

fn inconsistent_scalar_projection() -> FrontendError {
    FrontendError::new(
        FrontendErrorKind::ParseError,
        "internal: inconsistent N3 RAII scalar-match projection",
    )
}

pub(super) fn desugar_n3_std_raii_with_map(src: &str) -> Result<RaiiRewrite, FrontendError> {
    let toks = tokenize(src)?;
    // A generated extern alone is not sufficient provenance: a user might
    // directly call its symbol (including on the same source line). Reuse the
    // original lexer tokens, which exclude names in comments and literals.
    let raw_writes: HashSet<&'static str> = toks
        .iter()
        .filter_map(|token| match &token.kind {
            TokKind::Ident(id) => match id.as_str() {
                "noesis_vec_push" => Some("noesis_vec_push"),
                "noesis_vec_set" => Some("noesis_vec_set"),
                "noesis_map_set" => Some("noesis_map_set"),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let module = Parser::new(toks).parse_module()?;
    let mut lowerer = ModuleLowerer::new(&module);
    let mut rewritten = lowerer.lower_module(&module)?;
    rewritten.container_writes = ["noesis_vec_push", "noesis_vec_set", "noesis_map_set"]
        .into_iter()
        .filter(|name| {
            !raw_writes.contains(name)
                && rewritten
                    .generated_externs
                    .values()
                    .any(|decl| Some(*decl) == runtime_extern_decl(name))
        })
        .collect();
    Ok(rewritten)
}

// ============================================================================
// RAII Types & Runtime Signature Catalog
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RaiiKind {
    String,
    Vec,
    Map,
    KvStore,
    HttpServer,
    HttpReq,
}

impl RaiiKind {
    fn drop_fn(self) -> Option<&'static str> {
        match self {
            RaiiKind::String => Some("noesis_str_drop"),
            RaiiKind::Vec => Some("noesis_vec_drop"),
            RaiiKind::Map => Some("noesis_map_drop"),
            RaiiKind::KvStore => Some("noesis_kv_close"),
            RaiiKind::HttpServer => Some("noesis_http_close"),
            RaiiKind::HttpReq => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum N3Ty {
    Raii(RaiiKind),
    Plain(String),
    Unknown,
}

impl N3Ty {
    fn parse(raw: &str) -> Self {
        let t = raw.trim();
        if t == "String" {
            return N3Ty::Raii(RaiiKind::String);
        }
        if t == "Vec" || (t.starts_with("Vec<") && t.ends_with('>')) {
            return N3Ty::Raii(RaiiKind::Vec);
        }
        if t == "Map" || (t.starts_with("Map<") && t.ends_with('>')) {
            return N3Ty::Raii(RaiiKind::Map);
        }
        if t == "KvStore" {
            return N3Ty::Raii(RaiiKind::KvStore);
        }
        if t == "HttpServer" {
            return N3Ty::Raii(RaiiKind::HttpServer);
        }
        if t == "HttpReq" {
            return N3Ty::Raii(RaiiKind::HttpReq);
        }
        N3Ty::Plain(t.to_string())
    }

    fn lowered_str(&self) -> Option<String> {
        match self {
            N3Ty::Raii(_) => Some("i64".to_string()),
            N3Ty::Plain(s) => Some(s.clone()),
            N3Ty::Unknown => None,
        }
    }

    fn raii_kind(&self) -> Option<RaiiKind> {
        match self {
            N3Ty::Raii(k) => Some(*k),
            _ => None,
        }
    }

    fn is_non_i64_int_or_bool(&self) -> bool {
        matches!(
            self,
            N3Ty::Plain(s)
                if matches!(
                    s.as_str(),
                    "usize" | "i8" | "i16" | "i32" | "u8" | "u16" | "u32" | "u64" | "bool"
                )
        )
    }
}

fn lower_type_str(raw: &str) -> String {
    match N3Ty::parse(raw) {
        N3Ty::Raii(_) => "i64".to_string(),
        N3Ty::Plain(s) => s,
        N3Ty::Unknown => raw.to_string(),
    }
}

fn runtime_extern_decl(sym: &str) -> Option<&'static str> {
    match sym {
        "noesis_rt_live_allocs" => Some("extern fn noesis_rt_live_allocs() -> i64"),
        "noesis_str_new" => Some("extern fn noesis_str_new(buf: ro<u8>) -> i64"),
        "noesis_str_empty" => Some("extern fn noesis_str_empty() -> i64"),
        "noesis_str_from_i64" => Some("extern fn noesis_str_from_i64(val: i64) -> i64"),
        "noesis_str_concat" => Some("extern fn noesis_str_concat(a: i64, b: i64) -> i64"),
        "noesis_str_slice" => Some("extern fn noesis_str_slice(s: i64, lo: i64, hi: i64) -> i64"),
        "noesis_str_clone" => Some("extern fn noesis_str_clone(s: i64) -> i64"),
        "noesis_str_len" => Some("extern fn noesis_str_len(s: i64) -> i64"),
        "noesis_str_byte_at" => Some("extern fn noesis_str_byte_at(s: i64, idx: i64) -> i64"),
        "noesis_str_eq" => Some("extern fn noesis_str_eq(a: i64, b: i64) -> i64"),
        "noesis_str_starts_with" => {
            Some("extern fn noesis_str_starts_with(s: i64, pfx: i64) -> i64")
        }
        "noesis_str_contains" => Some("extern fn noesis_str_contains(s: i64, needle: i64) -> i64"),
        "noesis_str_to_i64" => Some("extern fn noesis_str_to_i64(s: i64) -> i64"),
        "noesis_str_drop" => Some("extern fn noesis_str_drop(s: i64) -> void"),
        "noesis_vec_new" => Some("extern fn noesis_vec_new() -> i64"),
        "noesis_vec_push" => Some("extern fn noesis_vec_push(v: i64, elem: i64) -> void"),
        "noesis_vec_pop" => Some("extern fn noesis_vec_pop(v: i64) -> i64"),
        "noesis_vec_get" => Some("extern fn noesis_vec_get(v: i64, idx: i64) -> i64"),
        "noesis_vec_set" => Some("extern fn noesis_vec_set(v: i64, idx: i64, elem: i64) -> void"),
        "noesis_vec_len" => Some("extern fn noesis_vec_len(v: i64) -> i64"),
        "noesis_vec_drop" => Some("extern fn noesis_vec_drop(v: i64) -> void"),
        "noesis_map_new" => Some("extern fn noesis_map_new() -> i64"),
        "noesis_map_set" => Some("extern fn noesis_map_set(m: i64, k: i64, val: i64) -> void"),
        "noesis_map_get" => Some("extern fn noesis_map_get(m: i64, k: i64) -> i64"),
        "noesis_map_has" => Some("extern fn noesis_map_has(m: i64, k: i64) -> i64"),
        "noesis_map_del" => Some("extern fn noesis_map_del(m: i64, k: i64) -> i64"),
        "noesis_map_len" => Some("extern fn noesis_map_len(m: i64) -> i64"),
        "noesis_map_drop" => Some("extern fn noesis_map_drop(m: i64) -> void"),
        "noesis_io_println" => Some("extern fn noesis_io_println(s: i64) -> void"),
        "noesis_io_eprintln" => Some("extern fn noesis_io_eprintln(s: i64) -> void"),
        "noesis_io_print_i64" => Some("extern fn noesis_io_print_i64(v: i64) -> void"),
        "noesis_env_argc" => Some("extern fn noesis_env_argc() -> i64"),
        "noesis_env_argv" => Some("extern fn noesis_env_argv(idx: i64) -> i64"),
        "noesis_env_get" => Some("extern fn noesis_env_get(name: i64) -> i64"),
        "noesis_fs_write" => Some("extern fn noesis_fs_write(path: i64, data: i64) -> i64"),
        "noesis_fs_read" => Some("extern fn noesis_fs_read(path: i64) -> i64"),
        "noesis_fs_exists" => Some("extern fn noesis_fs_exists(path: i64) -> i64"),
        "noesis_time_sleep_ms" => Some("extern fn noesis_time_sleep_ms(ms: i64) -> void"),
        "noesis_time_now_ms" => Some("extern fn noesis_time_now_ms() -> i64"),
        "noesis_kv_open" => Some("extern fn noesis_kv_open(path: i64) -> i64"),
        "noesis_kv_put" => Some("extern fn noesis_kv_put(db: i64, k: i64, v: i64) -> i64"),
        "noesis_kv_get" => Some("extern fn noesis_kv_get(db: i64, k: i64) -> i64"),
        "noesis_kv_has" => Some("extern fn noesis_kv_has(db: i64, k: i64) -> i64"),
        "noesis_kv_del" => Some("extern fn noesis_kv_del(db: i64, k: i64) -> i64"),
        "noesis_kv_count" => Some("extern fn noesis_kv_count(db: i64) -> i64"),
        "noesis_kv_close" => Some("extern fn noesis_kv_close(db: i64) -> void"),
        "noesis_http_listen" => Some("extern fn noesis_http_listen(port: i64) -> i64"),
        "noesis_http_port" => Some("extern fn noesis_http_port(srv: i64) -> i64"),
        "noesis_http_accept" => Some("extern fn noesis_http_accept(srv: i64) -> i64"),
        "noesis_http_req_method" => Some("extern fn noesis_http_req_method(req: i64) -> i64"),
        "noesis_http_req_path" => Some("extern fn noesis_http_req_path(req: i64) -> i64"),
        "noesis_http_req_body" => Some("extern fn noesis_http_req_body(req: i64) -> i64"),
        "noesis_http_respond" => Some(
            "extern fn noesis_http_respond(req: i64, status: i64, ctype: i64, body: i64) -> i64",
        ),
        "noesis_http_close" => Some("extern fn noesis_http_close(srv: i64) -> void"),
        _ => None,
    }
}

// ============================================================================
// Lexer
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident(String),
    Int(u64),
    Float(String),
    Char(u8),
    Str(Vec<u8>),
    Op(String),
    Nl,
    Eof,
}

#[derive(Debug, Clone)]
struct Tok {
    kind: TokKind,
    line: usize,
}

fn decode_escapes(raw: &str, line: usize) -> Result<Vec<u8>, FrontendError> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 >= bytes.len() {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    "unterminated escape sequence in literal",
                ));
            }
            let esc = match bytes[i + 1] {
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'0' => 0u8,
                b'\\' => b'\\',
                b'"' => b'"',
                b'\'' => b'\'',
                other => other,
            };
            out.push(esc);
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn encode_str_literal(bs: &[u8]) -> String {
    let mut out = String::with_capacity(bs.len() + 2);
    out.push('"');
    for &b in bs {
        match b {
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0 => out.push_str("\\0"),
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            _ => out.push(b as char),
        }
    }
    out.push('"');
    out
}

fn encode_char_literal(b: u8) -> String {
    match b {
        b'\n' => "'\\n'".to_string(),
        b'\r' => "'\\r'".to_string(),
        b'\t' => "'\\t'".to_string(),
        0 => "'\\0'".to_string(),
        b'\\' => "'\\\\'".to_string(),
        b'\'' => "'\\''".to_string(),
        _ => format!("'{}'", b as char),
    }
}

fn tokenize(src: &str) -> Result<Vec<Tok>, FrontendError> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    let mut line = 1usize;

    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                toks.push(Tok {
                    kind: TokKind::Nl,
                    line,
                });
                line += 1;
                i += 1;
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                let mut closed = false;
                while i + 1 < bytes.len() {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        line,
                        "unclosed block comment `/*`",
                    ));
                }
            }
            b'"' => {
                let start_line = line;
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        line += usize::from(bytes[i + 1] == b'\n');
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\n' {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            start_line,
                            "unterminated string literal",
                        ));
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        start_line,
                        "unterminated string literal",
                    ));
                }
                let raw = &src[start..i];
                i += 1;
                let decoded = decode_escapes(raw, start_line)?;
                toks.push(Tok {
                    kind: TokKind::Str(decoded),
                    line: start_line,
                });
            }
            b'\'' => {
                let start_line = line;
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'\'' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        line += usize::from(bytes[i + 1] == b'\n');
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\n' {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            start_line,
                            "unterminated char literal",
                        ));
                    }
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        start_line,
                        "unterminated char literal",
                    ));
                }
                let raw = &src[start..i];
                i += 1;
                let decoded = decode_escapes(raw, start_line)?;
                if decoded.len() != 1 {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        start_line,
                        "char literal must decode to exactly 1 byte",
                    ));
                }
                toks.push(Tok {
                    kind: TokKind::Char(decoded[0]),
                    line: start_line,
                });
            }
            b'0'..=b'9' => {
                let start = i;
                if b == b'0'
                    && i + 1 < bytes.len()
                    && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
                {
                    i += 2;
                    let hex_start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let clean: String = src[hex_start..i].chars().filter(|&c| c != '_').collect();
                    let v = u64::from_str_radix(&clean, 16).map_err(|_| {
                        FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!("invalid hex literal `0x{clean}`"),
                        )
                    })?;
                    toks.push(Tok {
                        kind: TokKind::Int(v),
                        line,
                    });
                } else {
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let mut is_float = false;
                    if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                        is_float = true;
                        i += 1;
                        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                    }
                    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                        is_float = true;
                        i += 1;
                        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                            i += 1;
                        }
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    let clean: String = src[start..i].chars().filter(|&c| c != '_').collect();
                    if is_float {
                        toks.push(Tok {
                            kind: TokKind::Float(clean),
                            line,
                        });
                    } else {
                        let v = clean.parse::<u64>().map_err(|_| {
                            FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                line,
                                format!("invalid integer literal `{clean}`"),
                            )
                        })?;
                        toks.push(Tok {
                            kind: TokKind::Int(v),
                            line,
                        });
                    }
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                toks.push(Tok {
                    kind: TokKind::Ident(src[start..i].to_string()),
                    line,
                });
            }
            _ => {
                let mut matched = None;
                for op in ["<<=", ">>="] {
                    if src[i..].starts_with(op) {
                        matched = Some(op);
                        break;
                    }
                }
                if matched.is_none() {
                    for op in [
                        "->", "=>", "::", "..", "&&", "||", "==", "!=", "<=", ">=", "<<", ">>",
                        "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "*?",
                    ] {
                        if src[i..].starts_with(op) {
                            matched = Some(op);
                            break;
                        }
                    }
                }
                if let Some(op) = matched {
                    toks.push(Tok {
                        kind: TokKind::Op(op.to_string()),
                        line,
                    });
                    i += op.len();
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    let s = ch.to_string();
                    if matches!(
                        ch,
                        '(' | ')'
                            | '{'
                            | '}'
                            | '['
                            | ']'
                            | ','
                            | ':'
                            | ';'
                            | '.'
                            | '!'
                            | '#'
                            | '?'
                            | '+'
                            | '-'
                            | '*'
                            | '/'
                            | '%'
                            | '='
                            | '<'
                            | '>'
                            | '&'
                            | '|'
                            | '^'
                    ) {
                        toks.push(Tok {
                            kind: TokKind::Op(s),
                            line,
                        });
                        i += ch.len_utf8();
                    } else {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            format!("unexpected character `{ch}` in !N3 source"),
                        ));
                    }
                }
            }
        }
    }
    toks.push(Tok {
        kind: TokKind::Eof,
        line,
    });
    Ok(toks)
}

// ============================================================================
// AST
// ============================================================================

struct Module {
    module_start_line: Option<usize>,
    uses: Vec<(usize, String)>,
    extern_fns: Vec<ExternFnDef>,
    structs: Vec<StructDef>,
    enums: Vec<EnumDef>,
    impls: Vec<ImplBlock>,
    functions: Vec<FnDef>,
}

struct ExternFnDef {
    line: usize,
    name: String,
    params: Vec<(Option<String>, String)>,
    ret_ty: String,
}

struct StructDef {
    close_line: usize,
    line: usize,
    pub_vis: bool,
    name: String,
    fields: Vec<(String, String, usize)>,
}

struct EnumDef {
    close_line: usize,
    line: usize,
    pub_vis: bool,
    name: String,
    variants: Vec<EnumVariantDef>,
}

struct EnumVariantDef {
    line: usize,
    name: String,
    payload_tys: Vec<String>,
}

struct ImplBlock {
    close_line: usize,
    line: usize,
    target: String,
    methods: Vec<ImplMethod>,
}

struct ImplMethod {
    line: usize,
    pub_vis: bool,
    name: String,
    has_self: bool,
    mut_self: bool,
    params: Vec<(String, String)>,
    ret_ty: String,
    body: Block,
}

struct FnDef {
    line: usize,
    pub_vis: bool,
    is_async: bool,
    name: String,
    params: Vec<(String, String)>,
    ret_ty: String,
    body: Block,
}

#[derive(Clone)]
struct Stmt {
    line: usize,
    kind: StmtKind,
}

#[derive(Clone)]
struct Block {
    stmts: Vec<Stmt>,
    close_line: usize,
}

#[derive(Clone)]
enum StmtKind {
    Guard {
        conds: Vec<Expr>,
    },
    Let {
        name: String,
        ty: Option<String>,
        expr: Expr,
    },
    Var {
        name: String,
        ty: Option<String>,
        expr: Expr,
    },
    Assign {
        lhs: Expr,
        op: Option<String>,
        rhs: Expr,
        line: usize,
    },
    For {
        par: bool,
        iv: String,
        lo: Expr,
        hi: Expr,
        body: Block,
    },
    While {
        cond: Expr,
        body: Block,
    },
    If {
        cond: Expr,
        then_b: Block,
        else_b: Option<(usize, Block)>,
    },
    Defer {
        body: Block,
    },
    Block {
        body: Block,
    },
    Ret {
        expr: Option<Expr>,
    },
    Break,
    Continue,
    Eval {
        expr: Expr,
    },
}

#[derive(Clone)]
struct Expr {
    kind: ExprKind,
    line: usize,
}

#[derive(Clone)]
enum ExprKind {
    Int(u64),
    Float(String),
    Char(u8),
    Str(Vec<u8>),
    Bool(bool),
    Var(String),
    Len(Box<Expr>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Await(Box<Expr>),
    Idx(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Bin(String, Box<Expr>, Box<Expr>),
    Sel(Box<Expr>, Box<Expr>, Box<Expr>),
    Cast(String, Box<Expr>),
    Call(String, Vec<Expr>),
    Method(Box<Expr>, String, Vec<Expr>),
    Path(Vec<String>),
    PathCall(Vec<String>, Vec<Expr>),
    StructLit(String, Vec<(String, Expr)>),
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
        close_line: usize,
    },
    ArenaAlloc(String, Box<Expr>, Box<Expr>),
    OkVal(Box<Expr>),
    ErrVal(Box<Expr>),
    Try(Box<Expr>),
    Reduce {
        op: String,
        iv: String,
        hi: Box<Expr>,
        body: Box<Expr>,
    },
}

#[derive(Clone)]
struct MatchArm {
    line: usize,
    pat: MatchPat,
    body: ArmBody,
}

#[derive(Clone)]
enum MatchPat {
    Wildcard,
    IntLit(i64),
    BoolLit(bool),
    Variant {
        enum_name: Option<String>,
        variant_name: String,
        bindings: Vec<String>,
    },
}

#[derive(Clone)]
enum ArmBody {
    Expr(Expr),
    Block(Block),
    Stmt(Box<Stmt>),
}

// ============================================================================
// Parser
// ============================================================================

struct Parser {
    toks: Vec<Tok>,
    i: usize,
    allow_struct_lit: bool,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self {
            toks,
            i: 0,
            allow_struct_lit: true,
        }
    }

    fn cur(&self) -> &Tok {
        &self.toks[self.i]
    }

    fn peek(&self, off: usize) -> &Tok {
        let idx = (self.i + off).min(self.toks.len() - 1);
        &self.toks[idx]
    }

    fn skip_nl(&mut self) {
        while matches!(self.cur().kind, TokKind::Nl) {
            self.i += 1;
        }
    }

    fn is_op(&self, s: &str) -> bool {
        matches!(&self.cur().kind, TokKind::Op(op) if op == s)
    }

    fn is_ident(&self, s: &str) -> bool {
        matches!(&self.cur().kind, TokKind::Ident(id) if id == s)
    }

    fn match_op(&mut self, s: &str) -> bool {
        if self.is_op(s) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn eat_op(&mut self, s: &str) -> Result<usize, FrontendError> {
        let t = self.cur().clone();
        if matches!(&t.kind, TokKind::Op(op) if op == s) {
            self.i += 1;
            Ok(t.line)
        } else {
            Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("expected `{s}`, got `{:?}`", t.kind),
            ))
        }
    }

    fn eat_ident(&mut self) -> Result<(String, usize), FrontendError> {
        let t = self.cur().clone();
        if let TokKind::Ident(s) = t.kind {
            self.i += 1;
            Ok((s, t.line))
        } else {
            Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("expected identifier, got `{:?}`", t.kind),
            ))
        }
    }

    fn eat_kw(&mut self, kw: &str) -> Result<usize, FrontendError> {
        let (s, line) = self.eat_ident()?;
        if s == kw {
            Ok(line)
        } else {
            Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line,
                format!("expected keyword `{kw}`, got `{s}`"),
            ))
        }
    }

    fn parse_type(&mut self) -> Result<String, FrontendError> {
        let (name, _) = self.eat_ident()?;
        if self.match_op("<") {
            let mut inner_parts = Vec::new();
            self.skip_nl();
            while !self.is_op(">") {
                inner_parts.push(self.parse_type()?);
                self.skip_nl();
                if !self.match_op(",") {
                    break;
                }
                self.skip_nl();
            }
            self.eat_op(">")?;
            Ok(format!("{name}<{}>", inner_parts.join(", ")))
        } else {
            Ok(name)
        }
    }

    fn parse_module(&mut self) -> Result<Module, FrontendError> {
        self.skip_nl();
        // Like the ordinary parser, this direct API accepts implicit modules.
        // The emitted dialect marker represents the start of the compilation
        // unit, not a claim that the user wrote a header token. Capture that
        // structural origin before items and runtime declarations are reordered.
        let module_start_line =
            (!matches!(self.cur().kind, TokKind::Eof)).then_some(self.cur().line);
        if self.match_op("!") {
            let (hdr, line) = self.eat_ident()?;
            if hdr != "N3" {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    format!("expected `!N3` header, got `!{hdr}`"),
                ));
            }
            self.skip_nl();
        }

        let mut uses = Vec::new();
        let mut extern_fns = Vec::new();
        let mut structs = Vec::new();
        let mut enums = Vec::new();
        let mut impls = Vec::new();
        let mut functions = Vec::new();

        while !matches!(self.cur().kind, TokKind::Eof) {
            self.skip_nl();
            if matches!(self.cur().kind, TokKind::Eof) {
                break;
            }
            if self.is_ident("use") {
                uses.push((self.cur().line, self.parse_use()?));
            } else if self.is_ident("extern") {
                extern_fns.push(self.parse_extern_fn()?);
            } else if self.is_ident("struct")
                || (self.is_ident("pub")
                    && matches!(&self.peek(1).kind, TokKind::Ident(s) if s == "struct"))
            {
                structs.push(self.parse_struct()?);
            } else if self.is_ident("enum")
                || (self.is_ident("pub")
                    && matches!(&self.peek(1).kind, TokKind::Ident(s) if s == "enum"))
            {
                enums.push(self.parse_enum()?);
            } else if self.is_ident("impl") {
                impls.push(self.parse_impl()?);
            } else {
                functions.push(self.parse_fn()?);
            }
            self.skip_nl();
        }

        Ok(Module {
            module_start_line,
            uses,
            extern_fns,
            structs,
            enums,
            impls,
            functions,
        })
    }

    fn parse_use(&mut self) -> Result<String, FrontendError> {
        self.eat_kw("use")?;
        let mut path = self.eat_ident()?.0;
        while self.match_op("::") {
            path.push_str("::");
            path.push_str(&self.eat_ident()?.0);
        }
        let (sym, _) = self.eat_ident()?;
        let mut raw = format!("use {path} {sym}");
        if self.is_ident("as") {
            self.i += 1;
            let (alias, _) = self.eat_ident()?;
            raw.push_str(" as ");
            raw.push_str(&alias);
        }
        let _ = self.match_op(";");
        Ok(raw)
    }

    fn parse_extern_fn(&mut self) -> Result<ExternFnDef, FrontendError> {
        let line = self.cur().line;
        self.eat_kw("extern")?;
        self.eat_kw("fn")?;
        let (name, _) = self.eat_ident()?;
        self.eat_op("(")?;
        self.skip_nl();
        let mut params = Vec::new();
        while !self.is_op(")") {
            self.skip_nl();
            if self.is_op(")") {
                break;
            }
            if matches!(&self.cur().kind, TokKind::Ident(_))
                && matches!(&self.peek(1).kind, TokKind::Op(op) if op == ":")
            {
                let (pname, _) = self.eat_ident()?;
                self.eat_op(":")?;
                let pty = self.parse_type()?;
                params.push((Some(pname), pty));
            } else {
                let pty = self.parse_type()?;
                params.push((None, pty));
            }
            self.skip_nl();
            if !self.match_op(",") {
                break;
            }
            self.skip_nl();
        }
        self.eat_op(")")?;
        let ret_ty = if self.match_op("->") {
            self.parse_type()?
        } else {
            "void".to_string()
        };
        let _ = self.match_op(";");
        Ok(ExternFnDef {
            line,
            name,
            params,
            ret_ty,
        })
    }

    fn parse_struct(&mut self) -> Result<StructDef, FrontendError> {
        let line = self.cur().line;
        let mut pub_vis = false;
        if self.is_ident("pub") {
            pub_vis = true;
            self.i += 1;
        }
        self.eat_kw("struct")?;
        let (name, _) = self.eat_ident()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut fields = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::StructDefinitionError,
                    open_line,
                    format!("unclosed `struct {name}` definition"),
                ));
            }
            let (fname, line) = self.eat_ident()?;
            self.eat_op(":")?;
            let fty = self.parse_type()?;
            fields.push((fname, fty, line));
            let _ = self.match_op(",") || self.match_op(";");
        }
        Ok(StructDef {
            line,
            close_line: self.toks[self.i - 1].line,
            pub_vis,
            name,
            fields,
        })
    }

    fn parse_enum(&mut self) -> Result<EnumDef, FrontendError> {
        let line = self.cur().line;
        let mut pub_vis = false;
        if self.is_ident("pub") {
            pub_vis = true;
            self.i += 1;
        }
        self.eat_kw("enum")?;
        let (name, _) = self.eat_ident()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut variants = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::EnumDefinitionError,
                    open_line,
                    format!("unclosed `enum {name}` definition"),
                ));
            }
            let (vname, line) = self.eat_ident()?;
            let mut payload_tys = Vec::new();
            if self.match_op("(") {
                self.skip_nl();
                while !self.is_op(")") {
                    payload_tys.push(self.parse_type()?);
                    self.skip_nl();
                    if !self.match_op(",") {
                        break;
                    }
                    self.skip_nl();
                }
                self.eat_op(")")?;
            }
            variants.push(EnumVariantDef {
                line,
                name: vname,
                payload_tys,
            });
            let _ = self.match_op(",") || self.match_op(";");
        }
        Ok(EnumDef {
            line,
            close_line: self.toks[self.i - 1].line,
            pub_vis,
            name,
            variants,
        })
    }

    fn parse_impl(&mut self) -> Result<ImplBlock, FrontendError> {
        let line = self.cur().line;
        self.eat_kw("impl")?;
        let (target, _) = self.eat_ident()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut methods = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    format!("unclosed `impl {target}` block"),
                ));
            }
            methods.push(self.parse_impl_method()?);
        }
        Ok(ImplBlock {
            line,
            close_line: self.toks[self.i - 1].line,
            target,
            methods,
        })
    }

    fn parse_impl_method(&mut self) -> Result<ImplMethod, FrontendError> {
        let line = self.cur().line;
        let mut pub_vis = false;
        if self.is_ident("pub") {
            pub_vis = true;
            self.i += 1;
        }
        self.eat_kw("fn")?;
        let (name, _) = self.eat_ident()?;
        self.eat_op("(")?;
        self.skip_nl();
        let mut has_self = false;
        let mut mut_self = false;
        let mut params = Vec::new();
        let mut first = true;
        while !self.is_op(")") {
            self.skip_nl();
            if self.is_op(")") {
                break;
            }
            if first
                && (self.is_ident("var") || self.is_ident("mut"))
                && matches!(&self.peek(1).kind, TokKind::Ident(s) if s == "self")
            {
                self.i += 2;
                has_self = true;
                mut_self = true;
            } else if first && self.is_ident("self") {
                self.i += 1;
                has_self = true;
            } else {
                let (pname, _) = self.eat_ident()?;
                self.eat_op(":")?;
                let pty = self.parse_type()?;
                params.push((pname, pty));
            }
            first = false;
            self.skip_nl();
            if !self.match_op(",") {
                break;
            }
            self.skip_nl();
        }
        self.eat_op(")")?;
        let ret_ty = if self.match_op("->") {
            self.parse_type()?
        } else {
            "void".to_string()
        };
        self.skip_nl();
        let body = self.parse_block()?;
        Ok(ImplMethod {
            line,
            pub_vis,
            name,
            has_self,
            mut_self,
            params,
            ret_ty,
            body,
        })
    }

    fn parse_fn(&mut self) -> Result<FnDef, FrontendError> {
        let line = self.cur().line;
        let mut pub_vis = false;
        let mut is_async = false;
        if self.is_ident("pub") {
            pub_vis = true;
            self.i += 1;
        }
        if self.is_ident("async") {
            is_async = true;
            self.i += 1;
        }
        self.eat_kw("fn")?;
        let (name, _) = self.eat_ident()?;
        self.eat_op("(")?;
        self.skip_nl();
        let mut params = Vec::new();
        while !self.is_op(")") {
            self.skip_nl();
            if self.is_op(")") {
                break;
            }
            let (pname, _) = self.eat_ident()?;
            self.eat_op(":")?;
            let pty = self.parse_type()?;
            params.push((pname, pty));
            self.skip_nl();
            if !self.match_op(",") {
                break;
            }
            self.skip_nl();
        }
        self.eat_op(")")?;
        let ret_ty = if self.match_op("->") {
            self.parse_type()?
        } else {
            "void".to_string()
        };
        self.skip_nl();
        let body = self.parse_block()?;
        Ok(FnDef {
            line,
            pub_vis,
            is_async,
            name,
            params,
            ret_ty,
            body,
        })
    }

    fn parse_block(&mut self) -> Result<Block, FrontendError> {
        let open_line = self.eat_op("{")?;
        let mut stmts = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    "unclosed `{` block",
                ));
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(Block {
            stmts,
            close_line: self.toks[self.i - 1].line,
        })
    }

    fn parse_expr_no_struct(&mut self) -> Result<Expr, FrontendError> {
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = false;
        let res = self.parse_expr();
        self.allow_struct_lit = prev;
        res
    }

    fn parse_expr_with_struct(&mut self) -> Result<Expr, FrontendError> {
        let prev = self.allow_struct_lit;
        self.allow_struct_lit = true;
        let res = self.parse_expr();
        self.allow_struct_lit = prev;
        res
    }

    fn parse_stmt(&mut self) -> Result<Stmt, FrontendError> {
        let line = self.cur().line;
        Ok(Stmt {
            line,
            kind: self.parse_stmt_kind()?,
        })
    }

    fn parse_stmt_kind(&mut self) -> Result<StmtKind, FrontendError> {
        let line = self.cur().line;
        if self.is_op("{") {
            let body = self.parse_block()?;
            return Ok(StmtKind::Block { body });
        }
        if self.is_ident("defer") {
            self.i += 1;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(StmtKind::Defer { body });
        }
        if self.is_ident("guard") {
            self.i += 1;
            let mut conds = vec![self.parse_expr_with_struct()?];
            while self.match_op(",") {
                conds.push(self.parse_expr_with_struct()?);
            }
            return Ok(StmtKind::Guard { conds });
        }
        if self.is_ident("let") || self.is_ident("var") {
            let is_var = self.is_ident("var");
            self.i += 1;
            let (name, _) = self.eat_ident()?;
            let ty = if self.match_op(":") {
                Some(self.parse_type()?)
            } else {
                None
            };
            self.eat_op("=")?;
            let expr = self.parse_expr_with_struct()?;
            return Ok(if is_var {
                StmtKind::Var { name, ty, expr }
            } else {
                StmtKind::Let { name, ty, expr }
            });
        }
        if self.is_ident("par") {
            self.i += 1;
            self.eat_kw("for")?;
            let (iv, _) = self.eat_ident()?;
            self.eat_kw("in")?;
            let lo = self.parse_expr_no_struct()?;
            self.eat_op("..")?;
            let hi = self.parse_expr_no_struct()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(StmtKind::For {
                par: true,
                iv,
                lo,
                hi,
                body,
            });
        }
        if self.is_ident("for") {
            self.i += 1;
            let (iv, _) = self.eat_ident()?;
            self.eat_kw("in")?;
            let lo = self.parse_expr_no_struct()?;
            self.eat_op("..")?;
            let hi = self.parse_expr_no_struct()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(StmtKind::For {
                par: false,
                iv,
                lo,
                hi,
                body,
            });
        }
        if self.is_ident("while") {
            self.i += 1;
            let cond = self.parse_expr_no_struct()?;
            self.skip_nl();
            let body = self.parse_block()?;
            return Ok(StmtKind::While { cond, body });
        }
        if self.is_ident("if") {
            self.i += 1;
            let cond = self.parse_expr_no_struct()?;
            self.skip_nl();
            let then_b = self.parse_block()?;
            self.skip_nl();
            let else_b = if self.is_ident("else") {
                let else_line = self.cur().line;
                self.i += 1;
                self.skip_nl();
                if self.is_ident("if") {
                    let nested = self.parse_stmt()?;
                    let StmtKind::If { then_b, else_b, .. } = &nested.kind else {
                        unreachable!()
                    };
                    let close_line = else_b
                        .as_ref()
                        .map_or(then_b.close_line, |(_, b)| b.close_line);
                    Some((
                        else_line,
                        Block {
                            stmts: vec![nested],
                            close_line,
                        },
                    ))
                } else {
                    Some((else_line, self.parse_block()?))
                }
            } else {
                None
            };
            return Ok(StmtKind::If {
                cond,
                then_b,
                else_b,
            });
        }
        if self.is_ident("ret") || self.is_ident("return") {
            self.i += 1;
            if matches!(self.cur().kind, TokKind::Nl | TokKind::Eof)
                || self.is_op("}")
                || self.is_op(";")
                || self.is_op(",")
            {
                return Ok(StmtKind::Ret { expr: None });
            }
            let expr = self.parse_expr_with_struct()?;
            return Ok(StmtKind::Ret { expr: Some(expr) });
        }
        if self.is_ident("break") {
            self.i += 1;
            return Ok(StmtKind::Break);
        }
        if self.is_ident("continue") {
            self.i += 1;
            return Ok(StmtKind::Continue);
        }

        let lhs = self.parse_expr_with_struct()?;
        if self.match_op("=") {
            let rhs = self.parse_expr_with_struct()?;
            return Ok(StmtKind::Assign {
                lhs,
                op: None,
                rhs,
                line,
            });
        }
        let compound_ops = ["+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "<<=", ">>="];
        for cop in compound_ops {
            if self.match_op(cop) {
                let rhs = self.parse_expr_with_struct()?;
                return Ok(StmtKind::Assign {
                    lhs,
                    op: Some(cop.to_string()),
                    rhs,
                    line,
                });
            }
        }
        Ok(StmtKind::Eval { expr: lhs })
    }

    fn parse_expr(&mut self) -> Result<Expr, FrontendError> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Expr, FrontendError> {
        let e = self.parse_or()?;
        if self.is_op("?") {
            let nxt = self.peek(1);
            let starts_expr = matches!(
                nxt.kind,
                TokKind::Ident(_)
                    | TokKind::Int(_)
                    | TokKind::Float(_)
                    | TokKind::Char(_)
                    | TokKind::Str(_)
            ) || matches!(&nxt.kind, TokKind::Op(o) if matches!(o.as_str(), "(" | "-" | "!" | "#"));
            if starts_expr {
                let saved = self.i;
                let line = self.cur().line;
                self.i += 1;
                if let Ok(t) = self.parse_expr() {
                    if self.match_op(":") {
                        let f = self.parse_ternary()?;
                        return Ok(Expr {
                            kind: ExprKind::Sel(Box::new(e), Box::new(t), Box::new(f)),
                            line,
                        });
                    }
                }
                self.i = saved;
            }
        }
        Ok(e)
    }

    fn parse_or(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_and()?;
        while self.match_op("||") {
            let line = e.line;
            let r = self.parse_and()?;
            e = Expr {
                kind: ExprKind::Bin("||".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_and(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_bitor()?;
        while self.match_op("&&") {
            let line = e.line;
            let r = self.parse_bitor()?;
            e = Expr {
                kind: ExprKind::Bin("&&".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_bitor(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_bitxor()?;
        while self.match_op("|") {
            let line = e.line;
            let r = self.parse_bitxor()?;
            e = Expr {
                kind: ExprKind::Bin("|".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_bitand()?;
        while self.match_op("^") {
            let line = e.line;
            let r = self.parse_bitand()?;
            e = Expr {
                kind: ExprKind::Bin("^".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_bitand(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_cmp()?;
        while self.match_op("&") {
            let line = e.line;
            let r = self.parse_cmp()?;
            e = Expr {
                kind: ExprKind::Bin("&".to_string(), Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_cmp(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_shift()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") => {
                    o.clone()
                }
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_shift()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_shift(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_add()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "<<" | ">>") => o.clone(),
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_add()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_add(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_mul()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "+" | "-") => o.clone(),
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_mul()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_mul(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_unary()?;
        loop {
            let op = match &self.cur().kind {
                TokKind::Op(o) if matches!(o.as_str(), "*" | "*?" | "/" | "%") => o.clone(),
                _ => break,
            };
            let line = self.cur().line;
            self.i += 1;
            let r = self.parse_unary()?;
            e = Expr {
                kind: ExprKind::Bin(op, Box::new(e), Box::new(r)),
                line,
            };
        }
        Ok(e)
    }

    fn parse_unary(&mut self) -> Result<Expr, FrontendError> {
        let line = self.cur().line;
        if self.is_ident("await") {
            self.i += 1;
            let e = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Await(Box::new(e)),
                line,
            });
        }
        if self.match_op("#") {
            let e = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Len(Box::new(e)),
                line,
            });
        }
        if self.match_op("-") {
            let e = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Neg(Box::new(e)),
                line,
            });
        }
        if self.match_op("!") {
            let e = self.parse_unary()?;
            return Ok(Expr {
                kind: ExprKind::Not(Box::new(e)),
                line,
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, FrontendError> {
        let mut e = self.parse_primary()?;
        loop {
            let line = self.cur().line;
            if self.match_op("[") {
                let idx = self.parse_expr_with_struct()?;
                self.eat_op("]")?;
                e = Expr {
                    kind: ExprKind::Idx(Box::new(e), Box::new(idx)),
                    line,
                };
            } else if self.match_op(".") {
                let (mname, _) = self.eat_ident()?;
                if self.match_op("(") {
                    let args = self.parse_arg_list()?;
                    e = Expr {
                        kind: ExprKind::Method(Box::new(e), mname, args),
                        line,
                    };
                } else {
                    e = Expr {
                        kind: ExprKind::Field(Box::new(e), mname),
                        line,
                    };
                }
            } else if self.is_op("?") {
                let nxt = self.peek(1);
                let is_try_end = matches!(nxt.kind, TokKind::Nl | TokKind::Eof)
                    || matches!(&nxt.kind, TokKind::Op(o) if matches!(o.as_str(), ";" | "}" | ")" | "]" | ","));
                if is_try_end {
                    self.i += 1;
                    e = Expr {
                        kind: ExprKind::Try(Box::new(e)),
                        line,
                    };
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(e)
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, FrontendError> {
        let mut args = Vec::new();
        self.skip_nl();
        if !self.is_op(")") {
            args.push(self.parse_expr_with_struct()?);
            self.skip_nl();
            while self.match_op(",") {
                self.skip_nl();
                if self.is_op(")") {
                    break;
                }
                args.push(self.parse_expr_with_struct()?);
                self.skip_nl();
            }
        }
        self.eat_op(")")?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, FrontendError> {
        let t = self.cur().clone();
        match t.kind {
            TokKind::Int(v) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Int(v),
                    line: t.line,
                })
            }
            TokKind::Float(s) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Float(s),
                    line: t.line,
                })
            }
            TokKind::Char(b) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Char(b),
                    line: t.line,
                })
            }
            TokKind::Str(bs) => {
                self.i += 1;
                Ok(Expr {
                    kind: ExprKind::Str(bs),
                    line: t.line,
                })
            }
            TokKind::Op(ref o) if o == "(" => {
                self.i += 1;
                let e = self.parse_expr_with_struct()?;
                self.eat_op(")")?;
                Ok(e)
            }
            TokKind::Ident(name) => {
                self.i += 1;
                if name == "true" {
                    return Ok(Expr {
                        kind: ExprKind::Bool(true),
                        line: t.line,
                    });
                }
                if name == "false" {
                    return Ok(Expr {
                        kind: ExprKind::Bool(false),
                        line: t.line,
                    });
                }
                if name == "match" {
                    return self.parse_match_expr(t.line);
                }
                if name == "arena_alloc" {
                    self.eat_op("<")?;
                    let (elem_ty, _) = self.eat_ident()?;
                    self.eat_op(">")?;
                    self.eat_op("(")?;
                    let ar = self.parse_expr_with_struct()?;
                    self.eat_op(",")?;
                    let cnt = self.parse_expr_with_struct()?;
                    self.eat_op(")")?;
                    return Ok(Expr {
                        kind: ExprKind::ArenaAlloc(elem_ty, Box::new(ar), Box::new(cnt)),
                        line: t.line,
                    });
                }
                if matches!(name.as_str(), "sum" | "rmax" | "rmin" | "rxor") && self.match_op("(") {
                    let (iv, _) = self.eat_ident()?;
                    self.eat_kw("in")?;
                    let first = self.parse_expr_with_struct()?;
                    let hi = if self.match_op("..") {
                        self.parse_expr_with_struct()?
                    } else {
                        first
                    };
                    self.eat_op("=>")?;
                    let body = self.parse_expr_with_struct()?;
                    self.eat_op(")")?;
                    return Ok(Expr {
                        kind: ExprKind::Reduce {
                            op: name,
                            iv,
                            hi: Box::new(hi),
                            body: Box::new(body),
                        },
                        line: t.line,
                    });
                }
                // Path expression: `a::b`, `std::io::println(...)`, `Vec::<i64>::new()`
                if self.is_op("::") {
                    let mut segs = vec![name];
                    while self.match_op("::") {
                        // Optional turbofish `::<T, ...>` before `::member`
                        if self.match_op("<") {
                            let mut depth = 1usize;
                            while depth > 0 && !matches!(self.cur().kind, TokKind::Eof) {
                                if self.match_op("<") {
                                    depth += 1;
                                } else if self.match_op(">") {
                                    depth -= 1;
                                } else {
                                    self.i += 1;
                                }
                            }
                            continue;
                        }
                        let (seg, _) = self.eat_ident()?;
                        segs.push(seg);
                    }
                    if self.match_op("(") {
                        let args = self.parse_arg_list()?;
                        return Ok(Expr {
                            kind: ExprKind::PathCall(segs, args),
                            line: t.line,
                        });
                    }
                    return Ok(Expr {
                        kind: ExprKind::Path(segs),
                        line: t.line,
                    });
                }
                if self.allow_struct_lit && self.is_op("{") {
                    return self.parse_struct_lit(name, t.line);
                }
                if self.match_op("(") {
                    let args = self.parse_arg_list()?;
                    if name == "ok" || name == "err" {
                        if args.len() != 1 {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                t.line,
                                format!("`{name}(...)` expects 1 argument"),
                            ));
                        }
                        let arg = args.into_iter().next().unwrap();
                        return Ok(Expr {
                            kind: if name == "ok" {
                                ExprKind::OkVal(Box::new(arg))
                            } else {
                                ExprKind::ErrVal(Box::new(arg))
                            },
                            line: t.line,
                        });
                    }
                    if is_scalar_type(&name) {
                        if args.len() != 1 {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::ParseError,
                                t.line,
                                format!("cast `{name}(...)` expects 1 argument"),
                            ));
                        }
                        return Ok(Expr {
                            kind: ExprKind::Cast(name, Box::new(args.into_iter().next().unwrap())),
                            line: t.line,
                        });
                    }
                    return Ok(Expr {
                        kind: ExprKind::Call(name, args),
                        line: t.line,
                    });
                }
                Ok(Expr {
                    kind: ExprKind::Var(name),
                    line: t.line,
                })
            }
            _ => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("unexpected token `{:?}` in expression", t.kind),
            )),
        }
    }

    fn parse_struct_lit(&mut self, name: String, line: usize) -> Result<Expr, FrontendError> {
        let open_line = self.eat_op("{")?;
        let mut fields = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    format!("unclosed struct literal `{name} {{ ... }}`"),
                ));
            }
            let (fname, fline) = self.eat_ident()?;
            let val = if self.match_op(":") {
                self.parse_expr_with_struct()?
            } else {
                Expr {
                    kind: ExprKind::Var(fname.clone()),
                    line: fline,
                }
            };
            fields.push((fname, val));
            let _ = self.match_op(",");
        }
        Ok(Expr {
            kind: ExprKind::StructLit(name, fields),
            line,
        })
    }

    fn parse_match_expr(&mut self, line: usize) -> Result<Expr, FrontendError> {
        let scrutinee = self.parse_expr_no_struct()?;
        self.skip_nl();
        let open_line = self.eat_op("{")?;
        let mut arms = Vec::new();
        loop {
            while matches!(self.cur().kind, TokKind::Nl) || self.is_op(",") || self.is_op(";") {
                self.i += 1;
            }
            if self.match_op("}") {
                break;
            }
            if matches!(self.cur().kind, TokKind::Eof) {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    open_line,
                    "unclosed `match` block",
                ));
            }
            arms.push(self.parse_match_arm()?);
        }
        Ok(Expr {
            kind: ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
                close_line: self.toks[self.i - 1].line,
            },
            line,
        })
    }

    fn parse_match_arm(&mut self) -> Result<MatchArm, FrontendError> {
        let line = self.cur().line;
        let pat = self.parse_match_pat()?;
        self.eat_op("=>")?;
        self.skip_nl();
        let body = if self.is_op("{") {
            ArmBody::Block(self.parse_block()?)
        } else if self.is_ident("ret")
            || self.is_ident("return")
            || self.is_ident("break")
            || self.is_ident("continue")
        {
            ArmBody::Stmt(Box::new(self.parse_stmt()?))
        } else {
            let e = self.parse_expr_with_struct()?;
            let stmt_line = e.line;
            if self.match_op("=") {
                let rhs = self.parse_expr_with_struct()?;
                ArmBody::Stmt(Box::new(Stmt {
                    line: stmt_line,
                    kind: StmtKind::Assign {
                        lhs: e,
                        op: None,
                        rhs,
                        line,
                    },
                }))
            } else {
                let compound_ops = ["+=", "-=", "*=", "/=", "%=", "|=", "&=", "^=", "<<=", ">>="];
                let mut found = None;
                for cop in compound_ops {
                    if self.match_op(cop) {
                        found = Some(cop.to_string());
                        break;
                    }
                }
                if let Some(op) = found {
                    let rhs = self.parse_expr_with_struct()?;
                    ArmBody::Stmt(Box::new(Stmt {
                        line: stmt_line,
                        kind: StmtKind::Assign {
                            lhs: e,
                            op: Some(op),
                            rhs,
                            line,
                        },
                    }))
                } else {
                    ArmBody::Expr(e)
                }
            }
        };
        let _ = self.match_op(",");
        Ok(MatchArm { line, pat, body })
    }

    fn parse_match_pat(&mut self) -> Result<MatchPat, FrontendError> {
        let t = self.cur().clone();
        match t.kind {
            TokKind::Ident(ref s) if s == "_" => {
                self.i += 1;
                Ok(MatchPat::Wildcard)
            }
            TokKind::Ident(ref s) if s == "true" => {
                self.i += 1;
                Ok(MatchPat::BoolLit(true))
            }
            TokKind::Ident(ref s) if s == "false" => {
                self.i += 1;
                Ok(MatchPat::BoolLit(false))
            }
            TokKind::Int(v) => {
                self.i += 1;
                Ok(MatchPat::IntLit(v as i64))
            }
            TokKind::Op(ref o) if o == "-" => {
                self.i += 1;
                if let TokKind::Int(v) = self.cur().kind {
                    self.i += 1;
                    Ok(MatchPat::IntLit(-(v as i64)))
                } else {
                    Err(FrontendError::at_line(
                        FrontendErrorKind::ParseError,
                        t.line,
                        "expected integer literal after `-` in match pattern",
                    ))
                }
            }
            TokKind::Ident(first) => {
                self.i += 1;
                let (enum_name, variant_name) = if self.match_op("::") {
                    let (v, _) = self.eat_ident()?;
                    (Some(first), v)
                } else {
                    (None, first)
                };
                let mut bindings = Vec::new();
                if self.match_op("(") {
                    self.skip_nl();
                    while !self.is_op(")") {
                        let (b, _) = self.eat_ident()?;
                        bindings.push(b);
                        self.skip_nl();
                        if !self.match_op(",") {
                            break;
                        }
                        self.skip_nl();
                    }
                    self.eat_op(")")?;
                }
                Ok(MatchPat::Variant {
                    enum_name,
                    variant_name,
                    bindings,
                })
            }
            _ => Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                t.line,
                format!("unexpected token `{:?}` in match pattern", t.kind),
            )),
        }
    }
}

fn is_scalar_type(s: &str) -> bool {
    matches!(
        s,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "f32"
            | "f64"
            | "bool"
            | "void"
    )
}

// ============================================================================
// Module Lowerer & RAII Drop Inserter
// ============================================================================

struct ModuleLowerer {
    existing_externs: HashSet<String>,
    needed_externs: BTreeMap<String, usize>,
    lit_map: HashMap<Vec<u8>, String>,
    lit_defs: Vec<(String, Vec<u8>, usize)>,
    fn_ret_tys: HashMap<String, N3Ty>,
    method_ret_tys: HashMap<(String, String), N3Ty>,
    struct_fields: HashMap<(String, String), N3Ty>,
    enum_variants: HashMap<(String, String), Vec<N3Ty>>,
}

impl ModuleLowerer {
    fn new(module: &Module) -> Self {
        let mut existing_externs = HashSet::new();
        let mut fn_ret_tys = HashMap::new();
        let mut method_ret_tys = HashMap::new();
        let mut struct_fields = HashMap::new();
        let mut enum_variants = HashMap::new();

        for ef in &module.extern_fns {
            existing_externs.insert(ef.name.clone());
            fn_ret_tys.insert(ef.name.clone(), N3Ty::parse(&ef.ret_ty));
        }
        for f in &module.functions {
            fn_ret_tys.insert(f.name.clone(), N3Ty::parse(&f.ret_ty));
        }
        for s in &module.structs {
            for (fname, fty, _) in &s.fields {
                struct_fields.insert((s.name.clone(), fname.clone()), N3Ty::parse(fty));
            }
        }
        for e in &module.enums {
            for v in &e.variants {
                let ptys = v.payload_tys.iter().map(|t| N3Ty::parse(t)).collect();
                enum_variants.insert((e.name.clone(), v.name.clone()), ptys);
            }
        }
        for imp in &module.impls {
            for m in &imp.methods {
                method_ret_tys.insert((imp.target.clone(), m.name.clone()), N3Ty::parse(&m.ret_ty));
            }
        }

        Self {
            existing_externs,
            needed_externs: BTreeMap::new(),
            lit_map: HashMap::new(),
            lit_defs: Vec::new(),
            fn_ret_tys,
            method_ret_tys,
            struct_fields,
            enum_variants,
        }
    }

    fn require_extern(&mut self, sym: &str, line: usize) {
        self.needed_externs.entry(sym.to_owned()).or_insert(line);
    }

    fn intern_string_lit(&mut self, bs: &[u8], line: usize) -> String {
        if bs.is_empty() {
            self.require_extern("noesis_str_empty", line);
            return "noesis_str_empty()".to_string();
        }
        self.require_extern("noesis_str_new", line);
        if let Some(name) = self.lit_map.get(bs) {
            return format!("{name}()");
        }
        let name = format!("__noesis_lit_{}", self.lit_defs.len());
        self.lit_map.insert(bs.to_vec(), name.clone());
        self.lit_defs.push((name.clone(), bs.to_vec(), line));
        format!("{name}()")
    }

    fn lower_module(&mut self, module: &Module) -> Result<RaiiRewrite, FrontendError> {
        let mut body_sections: Vec<RaiiRewrite> = Vec::new();

        for s in &module.structs {
            let mut out = RaiiRewrite::default();
            let vis = if s.pub_vis { "pub " } else { "" };
            out.push(&format!("{vis}struct {} {{", s.name), Some(s.line));
            for (fname, fty, line) in &s.fields {
                out.push(
                    &format!("    {fname}: {},", lower_type_str(fty)),
                    Some(*line),
                );
            }
            out.push("}", Some(s.close_line));
            body_sections.push(out);
        }

        for e in &module.enums {
            let mut out = RaiiRewrite::default();
            let vis = if e.pub_vis { "pub " } else { "" };
            out.push(&format!("{vis}enum {} {{", e.name), Some(e.line));
            for v in &e.variants {
                if v.payload_tys.is_empty() {
                    out.push(&format!("    {},", v.name), Some(v.line));
                } else {
                    let ptys: Vec<String> =
                        v.payload_tys.iter().map(|t| lower_type_str(t)).collect();
                    out.push(
                        &format!("    {}({}),", v.name, ptys.join(", ")),
                        Some(v.line),
                    );
                }
            }
            out.push("}", Some(e.close_line));
            body_sections.push(out);
        }

        for imp in &module.impls {
            let mut out = RaiiRewrite::default();
            out.push(&format!("impl {} {{", imp.target), Some(imp.line));
            for m in &imp.methods {
                let mut fl = FnLowerer::new(self, false, N3Ty::parse(&m.ret_ty));
                let mut params_fmt = Vec::new();
                if m.has_self {
                    if m.mut_self {
                        params_fmt.push("var self".to_string());
                    } else {
                        params_fmt.push("self".to_string());
                    }
                    fl.register_param("self", N3Ty::Plain(imp.target.clone()));
                }
                for (pname, pty) in &m.params {
                    params_fmt.push(format!("{pname}: {}", lower_type_str(pty)));
                    fl.register_param(pname, N3Ty::parse(pty));
                }
                let vis = if m.pub_vis { "pub " } else { "" };
                let ret_low = lower_type_str(&m.ret_ty);
                let header = if ret_low == "void" {
                    format!("    {vis}fn {}({}) {{", m.name, params_fmt.join(", "))
                } else {
                    format!(
                        "    {vis}fn {}({}) -> {ret_low} {{",
                        m.name,
                        params_fmt.join(", ")
                    )
                };
                out.push(&header, Some(m.line));
                let body_lines = fl.lower_fn_body(&m.body, 2)?;
                for (line, origin) in body_lines {
                    out.push_code(line, origin);
                }
                out.push("    }", Some(m.body.close_line));
            }
            out.push("}", Some(imp.close_line));
            body_sections.push(out);
        }

        for f in &module.functions {
            let mut fl = FnLowerer::new(self, f.is_async, N3Ty::parse(&f.ret_ty));
            let mut params_fmt = Vec::new();
            for (pname, pty) in &f.params {
                params_fmt.push(format!("{pname}: {}", lower_type_str(pty)));
                fl.register_param(pname, N3Ty::parse(pty));
            }
            let vis = if f.pub_vis { "pub " } else { "" };
            let asy = if f.is_async { "async " } else { "" };
            let ret_low = lower_type_str(&f.ret_ty);
            let header = if ret_low == "void" {
                format!("{vis}{asy}fn {}({}) {{", f.name, params_fmt.join(", "))
            } else {
                format!(
                    "{vis}{asy}fn {}({}) -> {ret_low} {{",
                    f.name,
                    params_fmt.join(", ")
                )
            };
            let mut out = RaiiRewrite::default();
            out.push(&header, Some(f.line));
            let body_lines = fl.lower_fn_body(&f.body, 1)?;
            for (line, origin) in body_lines {
                out.push_code(line, origin);
            }
            out.push("}", Some(f.body.close_line));
            body_sections.push(out);
        }

        // Assemble final `!N3` output: header, uses, user externs, auto externs, items, lit helpers.
        let mut final_out = RaiiRewrite::default();
        final_out.push("!N3", module.module_start_line);
        for (line, u) in &module.uses {
            final_out.push(u, Some(*line));
        }
        for ef in &module.extern_fns {
            let p_str = ef
                .params
                .iter()
                .map(|(n, t)| match n {
                    Some(pn) => format!("{pn}: {}", lower_type_str(t)),
                    None => lower_type_str(t),
                })
                .collect::<Vec<_>>()
                .join(", ");
            final_out.push(
                &format!(
                    "extern fn {}({p_str}) -> {}",
                    ef.name,
                    lower_type_str(&ef.ret_ty)
                ),
                Some(ef.line),
            );
        }
        for (sym, line) in &self.needed_externs {
            if self.existing_externs.contains(sym) {
                continue;
            }
            if let Some(decl) = runtime_extern_decl(sym) {
                final_out.push(decl, Some(*line));
                final_out
                    .generated_externs
                    .insert(final_out.input_lines.len(), decl);
            }
        }
        for sec in body_sections {
            final_out.push("", None);
            final_out.append(sec);
        }
        for (name, bs, line) in &self.lit_defs {
            final_out.push("", None);
            final_out.push(&format!("fn {name}() -> i64 {{"), Some(*line));
            final_out.push(
                &format!("    ret __noesis_str_from_lit({})", encode_str_literal(bs)),
                Some(*line),
            );
            final_out.push("}", Some(*line));
        }
        Ok(final_out)
    }
}

// ============================================================================
// Per-Function RAII Scope & Expression Lowerer
// ============================================================================

#[derive(Clone)]
struct VarEntry {
    lowered: String,
    ty: N3Ty,
    owned_local: bool,
    moved_or_consumed: bool,
}

#[derive(Clone)]
enum ScopeCleanup {
    Drop { lowered: String, kind: RaiiKind },
    Defer(Block),
}

struct Scope {
    is_loop: bool,
    vars: HashMap<String, VarEntry>,
    cleanups: Vec<ScopeCleanup>,
}

impl Scope {
    fn new(is_loop: bool) -> Self {
        Self {
            is_loop,
            vars: HashMap::new(),
            cleanups: Vec::new(),
        }
    }
}

/// The public RAII text never changes. Split anchors are zero-width metadata
/// emitted only at scalar-match arm boundaries and transported with a fragment
/// through concatenations, temporary materialization and statement indentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SplitAnchor {
    offset: usize,
    origin: usize,
}

#[derive(Clone, Default)]
struct AnnotatedCode {
    text: String,
    splits: Vec<SplitAnchor>,
}

impl AnnotatedCode {
    fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    fn split_at_origin(&mut self, origin: usize) {
        self.splits.push(SplitAnchor {
            offset: self.text.len(),
            origin,
        });
    }

    fn join<P: CodePiece>(parts: impl IntoIterator<Item = P>, separator: &str) -> Self {
        let mut result = Self::default();
        for (index, part) in parts.into_iter().enumerate() {
            if index != 0 {
                separator.append_to(&mut result);
            }
            part.append_to(&mut result);
        }
        result
    }
}

impl From<String> for AnnotatedCode {
    fn from(text: String) -> Self {
        Self {
            text,
            splits: Vec::new(),
        }
    }
}

impl From<&str> for AnnotatedCode {
    fn from(text: &str) -> Self {
        text.to_owned().into()
    }
}

// Deliberately no Display implementation: using format! on an annotated
// expression would silently discard nested scalar-arm metadata.
trait CodePiece {
    fn append_to(self, output: &mut AnnotatedCode);
}

impl CodePiece for &str {
    fn append_to(self, output: &mut AnnotatedCode) {
        output.text.push_str(self);
    }
}

impl CodePiece for String {
    fn append_to(self, output: &mut AnnotatedCode) {
        output.text.push_str(&self);
    }
}

impl CodePiece for &AnnotatedCode {
    fn append_to(self, output: &mut AnnotatedCode) {
        let base = output.text.len();
        output.text.push_str(&self.text);
        output
            .splits
            .extend(self.splits.iter().map(|anchor| SplitAnchor {
                offset: base + anchor.offset,
                origin: anchor.origin,
            }));
    }
}

impl CodePiece for AnnotatedCode {
    fn append_to(self, output: &mut AnnotatedCode) {
        (&self).append_to(output);
    }
}

macro_rules! code {
    ($($part:expr),+ $(,)?) => {{
        let mut result = AnnotatedCode::default();
        $(CodePiece::append_to($part, &mut result);)+
        result
    }};
}

struct LoweredExpr {
    code: AnnotatedCode,
    ty: N3Ty,
    owned: bool,
}

struct FnLowerer<'a> {
    ml: &'a mut ModuleLowerer,
    is_async: bool,
    ret_ty: N3Ty,
    scopes: Vec<Scope>,
    used_names: HashSet<String>,
    tmp_seq: usize,
    out: Vec<(AnnotatedCode, usize)>,
    indent: usize,
}

impl<'a> FnLowerer<'a> {
    fn new(ml: &'a mut ModuleLowerer, is_async: bool, ret_ty: N3Ty) -> Self {
        Self {
            ml,
            is_async,
            ret_ty,
            scopes: vec![Scope::new(false)],
            used_names: HashSet::new(),
            tmp_seq: 0,
            out: Vec::new(),
            indent: 1,
        }
    }

    fn register_param(&mut self, name: &str, ty: N3Ty) {
        self.used_names.insert(name.to_string());
        if let Some(s) = self.scopes.first_mut() {
            s.vars.insert(
                name.to_string(),
                VarEntry {
                    lowered: name.to_string(),
                    ty,
                    owned_local: false,
                    moved_or_consumed: false,
                },
            );
        }
    }

    fn fresh_tmp(&mut self, prefix: &str) -> String {
        let n = self.tmp_seq;
        self.tmp_seq += 1;
        format!("__raii_{prefix}_{n}")
    }

    fn alloc_local_name(&mut self, orig: &str) -> String {
        if orig == "_" {
            return self.fresh_tmp("disc");
        }
        if self.used_names.insert(orig.to_string()) {
            return orig.to_string();
        }
        let mut idx = 1usize;
        loop {
            let cand = format!("{orig}__{idx}");
            if self.used_names.insert(cand.clone()) {
                return cand;
            }
            idx += 1;
        }
    }

    fn emit_line(&mut self, origin: usize, line: impl Into<AnnotatedCode>) {
        let pad = "    ".repeat(self.indent);
        let line = line.into();
        self.out.push((code![pad, line], origin));
    }

    fn lookup_var(&self, name: &str) -> Option<&VarEntry> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.vars.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn mark_var_consumed(&mut self, name: &str) {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(v) = scope.vars.get_mut(name) {
                v.moved_or_consumed = true;
                return;
            }
        }
    }

    fn is_live_owned_lowered(&self, lowered: &str) -> bool {
        for scope in self.scopes.iter().rev() {
            for v in scope.vars.values() {
                if v.lowered == lowered {
                    return v.owned_local && !v.moved_or_consumed;
                }
            }
        }
        false
    }

    fn emit_drop_call(&mut self, lowered: &str, kind: RaiiKind, line: usize) {
        if let Some(drop_fn) = kind.drop_fn() {
            self.ml.require_extern(drop_fn, line);
            self.emit_line(line, format!("{drop_fn}({lowered})"));
        }
    }

    fn drop_stmt_temps(&mut self, temps: &[(String, RaiiKind)], line: usize) {
        for (t, k) in temps.iter().rev() {
            self.emit_drop_call(t, *k, line);
        }
    }

    fn emit_scope_cleanups_from(
        &mut self,
        start_scope_idx: usize,
        skip_lowered: Option<&str>,
        line: usize,
    ) -> Result<(), FrontendError> {
        // Snapshot cleanups from innermost down to `start_scope_idx` in LIFO order.
        let mut actions: Vec<ScopeCleanup> = Vec::new();
        for scope in self.scopes[start_scope_idx..].iter().rev() {
            for c in scope.cleanups.iter().rev() {
                actions.push(c.clone());
            }
        }
        for act in actions {
            match act {
                ScopeCleanup::Drop { lowered, kind } => {
                    if skip_lowered == Some(lowered.as_str()) {
                        continue;
                    }
                    if self.is_live_owned_lowered(&lowered) {
                        self.emit_drop_call(&lowered, kind, line);
                    }
                }
                ScopeCleanup::Defer(body) => {
                    self.scopes.push(Scope::new(false));
                    let _ = self.lower_stmts(&body.stmts)?;
                    self.emit_top_scope_cleanups(body.close_line)?;
                    self.scopes.pop();
                }
            }
        }
        Ok(())
    }

    fn emit_top_scope_cleanups(&mut self, line: usize) -> Result<(), FrontendError> {
        let top = self.scopes.len().saturating_sub(1);
        self.emit_scope_cleanups_from(top, None, line)
    }

    fn emit_loop_exit_cleanups(&mut self, line: usize) -> Result<(), FrontendError> {
        let mut loop_idx = None;
        for (i, s) in self.scopes.iter().enumerate().rev() {
            if s.is_loop {
                loop_idx = Some(i);
                break;
            }
        }
        if let Some(idx) = loop_idx {
            self.emit_scope_cleanups_from(idx, None, line)?;
        }
        Ok(())
    }

    fn lower_fn_body(
        &mut self,
        body: &Block,
        base_indent: usize,
    ) -> Result<Vec<(AnnotatedCode, usize)>, FrontendError> {
        self.indent = base_indent;
        let terminated = self.lower_stmts(&body.stmts)?;
        if !terminated {
            self.emit_top_scope_cleanups(body.close_line)?;
        }
        Ok(std::mem::take(&mut self.out))
    }

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<bool, FrontendError> {
        let mut terminated = false;
        for st in stmts {
            if terminated {
                break;
            }
            terminated = self.lower_stmt(st)?;
        }
        Ok(terminated)
    }

    fn materialize_if_owned(
        &mut self,
        line: usize,
        val: LoweredExpr,
        stmt_temps: &mut Vec<(String, RaiiKind)>,
    ) -> LoweredExpr {
        if val.owned {
            if let Some(kind) = val.ty.raii_kind() {
                let tmp = self.fresh_tmp("tmp");
                self.emit_line(line, code![format!("let {tmp}: i64 = "), &val.code]);
                stmt_temps.push((tmp.clone(), kind));
                return LoweredExpr {
                    code: tmp.into(),
                    ty: val.ty,
                    owned: false,
                };
            }
        }
        val
    }

    fn coerce_i64_arg(&self, val: &LoweredExpr) -> AnnotatedCode {
        if val.ty.is_non_i64_int_or_bool() {
            code!["i64(", &val.code, ")"]
        } else {
            val.code.clone()
        }
    }

    fn lower_stmt(&mut self, st: &Stmt) -> Result<bool, FrontendError> {
        let line = st.line;
        match &st.kind {
            StmtKind::Guard { conds } => {
                let mut parts = Vec::with_capacity(conds.len());
                let mut temps = Vec::new();
                for c in conds {
                    let v = self.lower_expr(c, &mut temps)?;
                    parts.push(v.code);
                }
                self.emit_line(line, code!["guard ", AnnotatedCode::join(parts, ", ")]);
                self.drop_stmt_temps(&temps, line);
                Ok(false)
            }
            StmtKind::Block { body } => {
                self.scopes.push(Scope::new(false));
                let term = self.lower_stmts(&body.stmts)?;
                if !term {
                    self.emit_top_scope_cleanups(body.close_line)?;
                }
                self.scopes.pop();
                Ok(term)
            }
            StmtKind::Defer { body } => {
                if self.is_async {
                    // Preserve `defer { ... }` for `async_rt/coro.rs` frame cancellation unwinding.
                    self.emit_line(line, "defer {".to_string());
                    self.indent += 1;
                    self.scopes.push(Scope::new(false));
                    let term = self.lower_stmts(&body.stmts)?;
                    if !term {
                        self.emit_top_scope_cleanups(body.close_line)?;
                    }
                    self.scopes.pop();
                    self.indent -= 1;
                    self.emit_line(body.close_line, "}".to_string());
                } else if let Some(scope) = self.scopes.last_mut() {
                    scope.cleanups.push(ScopeCleanup::Defer(body.clone()));
                }
                Ok(false)
            }
            StmtKind::Let { name, ty, expr } | StmtKind::Var { name, ty, expr } => {
                let is_var = matches!(&st.kind, StmtKind::Var { .. });
                let kw = if is_var { "var" } else { "let" };
                let annotated_ty = ty.as_ref().map(|t| N3Ty::parse(t));

                // Special case: `let x = match scrut { ... }` where match arms may produce
                // RAII Strings or temporary Strings.
                if let ExprKind::Match {
                    scrutinee, arms, ..
                } = &expr.kind
                {
                    if self.match_needs_stmt_lowering(arms, annotated_ty.as_ref()) {
                        return self.lower_match_binding(name, line, annotated_ty, scrutinee, arms);
                    }
                }

                // Special case: `let x = cond ? a : b` where branches allocate RAII handles.
                if let ExprKind::Sel(c, t, f) = &expr.kind {
                    if self.expr_produces_raii(t) || self.expr_produces_raii(f) {
                        return self.lower_sel_binding(name, line, annotated_ty, c, t, f);
                    }
                }

                let mut temps = Vec::new();
                let val = self.lower_expr(expr, &mut temps)?;
                let final_ty = match annotated_ty {
                    Some(at) => at,
                    None => val.ty.clone(),
                };

                // Discard binding `let _ = expr`
                if name == "_" {
                    let disc = self.fresh_tmp("disc");
                    if let Some(kind) = final_ty.raii_kind() {
                        if val.owned {
                            self.emit_line(line, code![format!("let {disc}: i64 = "), &val.code]);
                            self.drop_stmt_temps(&temps, line);
                            self.emit_drop_call(&disc, kind, line);
                            return Ok(false);
                        }
                    }
                    if matches!(&final_ty, N3Ty::Plain(s) if s == "void") {
                        self.emit_line(line, val.code);
                    } else if let Some(lt) = final_ty.lowered_str() {
                        self.emit_line(line, code![format!("let {disc}: {lt} = "), &val.code]);
                    } else {
                        self.emit_line(line, code![format!("let {disc} = "), &val.code]);
                    }
                    self.drop_stmt_temps(&temps, line);
                    return Ok(false);
                }

                let lowered_name = self.alloc_local_name(name);

                if let Some(kind) = final_ty.raii_kind() {
                    let (rhs_code, owned_local) = if val.owned {
                        (val.code, true)
                    } else if kind == RaiiKind::String {
                        // Copying a String variable/param clones so both stay independently owned!
                        self.ml.require_extern("noesis_str_clone", line);
                        (code!["noesis_str_clone(", &val.code, ")"], true)
                    } else if let ExprKind::Var(src_name) = &expr.kind {
                        // Moving a non-String RAII handle (Vec/Map/KvStore/HttpServer/HttpReq)
                        let src_owned = self
                            .lookup_var(src_name)
                            .map(|v| v.owned_local && !v.moved_or_consumed)
                            .unwrap_or(false);
                        if src_owned {
                            self.mark_var_consumed(src_name);
                            (val.code, true)
                        } else {
                            (val.code, false)
                        }
                    } else {
                        (val.code, false)
                    };

                    self.emit_line(
                        line,
                        code![format!("{kw} {lowered_name}: i64 = "), &rhs_code],
                    );
                    self.drop_stmt_temps(&temps, line);
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.vars.insert(
                            name.clone(),
                            VarEntry {
                                lowered: lowered_name.clone(),
                                ty: final_ty,
                                owned_local,
                                moved_or_consumed: false,
                            },
                        );
                        if owned_local && kind.drop_fn().is_some() {
                            scope.cleanups.push(ScopeCleanup::Drop {
                                lowered: lowered_name,
                                kind,
                            });
                        }
                    }
                    return Ok(false);
                }

                if let Some(lt) = final_ty.lowered_str() {
                    self.emit_line(
                        line,
                        code![format!("{kw} {lowered_name}: {lt} = "), &val.code],
                    );
                } else {
                    self.emit_line(line, code![format!("{kw} {lowered_name} = "), &val.code]);
                }
                self.drop_stmt_temps(&temps, line);
                if let Some(scope) = self.scopes.last_mut() {
                    scope.vars.insert(
                        name.clone(),
                        VarEntry {
                            lowered: lowered_name,
                            ty: final_ty,
                            owned_local: false,
                            moved_or_consumed: false,
                        },
                    );
                }
                Ok(false)
            }
            StmtKind::Assign {
                lhs,
                op,
                rhs,
                line: error_line,
            } => {
                // Check for reassignment of an owned RAII `var` (including `s += "!"`)
                if let ExprKind::Var(vname) = &lhs.kind {
                    if let Some(entry) = self.lookup_var(vname).cloned() {
                        if let Some(kind) = entry.ty.raii_kind() {
                            let effective_rhs = if op.as_deref() == Some("+=")
                                && kind == RaiiKind::String
                            {
                                Expr {
                                    kind: ExprKind::Bin(
                                        "+".to_string(),
                                        Box::new(lhs.clone()),
                                        Box::new(rhs.clone()),
                                    ),
                                    line: *error_line,
                                }
                            } else if op.is_some() {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::ParseError,
                                    *error_line,
                                    format!(
                                        "compound assignment `{}` is not supported on handle `{vname}`",
                                        op.as_deref().unwrap_or("")
                                    ),
                                ));
                            } else {
                                rhs.clone()
                            };

                            let mut temps = Vec::new();
                            let val = self.lower_expr(&effective_rhs, &mut temps)?;
                            let new_code = if val.owned {
                                val.code
                            } else if kind == RaiiKind::String {
                                self.ml.require_extern("noesis_str_clone", line);
                                code!["noesis_str_clone(", &val.code, ")"]
                            } else {
                                if let ExprKind::Var(src_name) = &effective_rhs.kind {
                                    self.mark_var_consumed(src_name);
                                }
                                val.code
                            };

                            let new_tmp = self.fresh_tmp("rebind");
                            self.emit_line(
                                line,
                                code![format!("let {new_tmp}: i64 = "), &new_code],
                            );
                            self.drop_stmt_temps(&temps, line);
                            if entry.owned_local && !entry.moved_or_consumed {
                                self.emit_drop_call(&entry.lowered, kind, line);
                            }
                            self.emit_line(line, format!("{} = {new_tmp}", entry.lowered));
                            // Ensure target is marked live again after reassignment
                            for scope in self.scopes.iter_mut().rev() {
                                if let Some(v) = scope.vars.get_mut(vname) {
                                    v.moved_or_consumed = false;
                                    break;
                                }
                            }
                            return Ok(false);
                        }
                    }
                }

                let mut temps = Vec::new();
                let lv = self.lower_expr(lhs, &mut temps)?;
                let rv = self.lower_expr(rhs, &mut temps)?;
                let assign_op = op.as_deref().unwrap_or("=");
                self.emit_line(line, code![&lv.code, format!(" {assign_op} "), &rv.code]);
                self.drop_stmt_temps(&temps, line);
                Ok(false)
            }
            StmtKind::For {
                par,
                iv,
                lo,
                hi,
                body,
            } => {
                let mut temps = Vec::new();
                let lv = self.lower_expr(lo, &mut temps)?;
                let hv = self.lower_expr(hi, &mut temps)?;
                let iv_low = self.alloc_local_name(iv);
                let kw = if *par { "par for" } else { "for" };
                self.emit_line(
                    line,
                    code![format!("{kw} {iv_low} in "), &lv.code, "..", &hv.code, " {"],
                );
                self.indent += 1;
                self.scopes.push(Scope::new(true));
                if let Some(scope) = self.scopes.last_mut() {
                    scope.vars.insert(
                        iv.clone(),
                        VarEntry {
                            lowered: iv_low,
                            ty: N3Ty::Plain("usize".to_string()),
                            owned_local: false,
                            moved_or_consumed: false,
                        },
                    );
                }
                let term = self.lower_stmts(&body.stmts)?;
                if !term {
                    self.emit_top_scope_cleanups(body.close_line)?;
                }
                self.scopes.pop();
                self.indent -= 1;
                self.emit_line(body.close_line, "}".to_string());
                self.drop_stmt_temps(&temps, line);
                Ok(false)
            }
            StmtKind::While { cond, body } => {
                let mut cond_temps = Vec::new();
                let saved_out_len = self.out.len();
                let cv = self.lower_expr(cond, &mut cond_temps)?;
                if cond_temps.is_empty() && self.out.len() == saved_out_len {
                    self.emit_line(line, code!["while ", &cv.code, " {"]);
                    self.indent += 1;
                    self.scopes.push(Scope::new(true));
                    let term = self.lower_stmts(&body.stmts)?;
                    if !term {
                        self.emit_top_scope_cleanups(body.close_line)?;
                    }
                    self.scopes.pop();
                    self.indent -= 1;
                    self.emit_line(body.close_line, "}".to_string());
                } else {
                    // Condition materialized temporaries: move condition inside `while true`
                    // so temporaries are allocated and dropped on EVERY iteration!
                    let cond_prelude: Vec<(AnnotatedCode, usize)> =
                        self.out.drain(saved_out_len..).collect();
                    self.emit_line(line, "while true {".to_string());
                    self.indent += 1;
                    for (pl, origin) in cond_prelude {
                        self.out.push((code!["    ", &pl], origin));
                    }
                    let wc = self.fresh_tmp("wc");
                    self.emit_line(line, code![format!("let {wc}: bool = "), &cv.code]);
                    self.drop_stmt_temps(&cond_temps, line);
                    self.emit_line(line, format!("if !{wc} {{"));
                    self.indent += 1;
                    self.emit_line(line, "break".to_string());
                    self.indent -= 1;
                    self.emit_line(line, "}".to_string());
                    self.scopes.push(Scope::new(true));
                    let term = self.lower_stmts(&body.stmts)?;
                    if !term {
                        self.emit_top_scope_cleanups(body.close_line)?;
                    }
                    self.scopes.pop();
                    self.indent -= 1;
                    self.emit_line(body.close_line, "}".to_string());
                }
                Ok(false)
            }
            StmtKind::If {
                cond,
                then_b,
                else_b,
            } => {
                let mut cond_temps = Vec::new();
                let cv = self.lower_expr(cond, &mut cond_temps)?;
                let cond_str = if cond_temps.is_empty() {
                    cv.code
                } else {
                    let ctmp = self.fresh_tmp("cond");
                    self.emit_line(line, code![format!("let {ctmp}: bool = "), &cv.code]);
                    self.drop_stmt_temps(&cond_temps, line);
                    ctmp.into()
                };
                self.emit_line(line, code!["if ", &cond_str, " {"]);
                self.indent += 1;
                self.scopes.push(Scope::new(false));
                let then_term = self.lower_stmts(&then_b.stmts)?;
                if !then_term {
                    self.emit_top_scope_cleanups(then_b.close_line)?;
                }
                self.scopes.pop();
                self.indent -= 1;
                let else_term = if let Some((else_line, eb)) = else_b {
                    self.emit_line(*else_line, "} else {".to_string());
                    self.indent += 1;
                    self.scopes.push(Scope::new(false));
                    let et = self.lower_stmts(&eb.stmts)?;
                    if !et {
                        self.emit_top_scope_cleanups(eb.close_line)?;
                    }
                    self.scopes.pop();
                    self.indent -= 1;
                    self.emit_line(eb.close_line, "}".to_string());
                    et
                } else {
                    self.emit_line(then_b.close_line, "}".to_string());
                    false
                };
                Ok(then_term && else_term)
            }
            StmtKind::Ret { expr } => {
                if let Some(e) = expr {
                    // Check for `ret match scrut { ... }` when arms use RAII/temporaries.
                    if let ExprKind::Match {
                        scrutinee, arms, ..
                    } = &e.kind
                    {
                        if self.match_needs_stmt_lowering(arms, Some(&self.ret_ty)) {
                            let rtmp = self.fresh_tmp("mret");
                            let rty_low = self
                                .ret_ty
                                .lowered_str()
                                .unwrap_or_else(|| "i64".to_string());
                            let zero = if rty_low == "bool" { "false" } else { "0" };
                            self.emit_line(line, format!("var {rtmp}: {rty_low} = {zero}"));
                            let mut st_temps = Vec::new();
                            let sv = self.lower_expr(scrutinee, &mut st_temps)?;
                            self.emit_line(line, code!["match ", &sv.code, " {"]);
                            self.indent += 1;
                            for arm in arms {
                                self.lower_match_arm_into(arm, Some(&rtmp), &self.ret_ty.clone())?;
                            }
                            self.indent -= 1;
                            self.emit_line(line, "}".to_string());
                            self.drop_stmt_temps(&st_temps, line);
                            self.emit_scope_cleanups_from(0, None, line)?;
                            self.emit_line(line, format!("ret {rtmp}"));
                            return Ok(true);
                        }
                    }

                    // Check direct move-out of an owned local variable (`ret s`).
                    if let ExprKind::Var(vname) = &e.kind {
                        if let Some(entry) = self.lookup_var(vname).cloned() {
                            if let Some(kind) = entry.ty.raii_kind() {
                                if self.ret_ty.raii_kind() == Some(kind) {
                                    if entry.owned_local && !entry.moved_or_consumed {
                                        // Move `entry.lowered` out WITHOUT dropping it!
                                        let ret_snap = self.fresh_tmp("ret");
                                        self.emit_line(
                                            line,
                                            format!("let {ret_snap}: i64 = {}", entry.lowered),
                                        );
                                        self.emit_scope_cleanups_from(
                                            0,
                                            Some(&entry.lowered),
                                            line,
                                        )?;
                                        self.emit_line(line, format!("ret {ret_snap}"));
                                        return Ok(true);
                                    } else if kind == RaiiKind::String {
                                        // Returning a borrowed String param -> clone for caller!
                                        self.ml.require_extern("noesis_str_clone", line);
                                        let ret_snap = self.fresh_tmp("ret");
                                        self.emit_line(
                                            line,
                                            format!(
                                                "let {ret_snap}: i64 = noesis_str_clone({})",
                                                entry.lowered
                                            ),
                                        );
                                        self.emit_scope_cleanups_from(0, None, line)?;
                                        self.emit_line(line, format!("ret {ret_snap}"));
                                        return Ok(true);
                                    }
                                }
                            }
                        }
                    }

                    let mut temps = Vec::new();
                    let val = self.lower_expr(e, &mut temps)?;
                    let has_cleanups = self.has_any_pending_cleanups() || !temps.is_empty();
                    if has_cleanups {
                        let rty_low = self
                            .ret_ty
                            .lowered_str()
                            .or_else(|| val.ty.lowered_str())
                            .unwrap_or_else(|| "i64".to_string());
                        if rty_low == "void" {
                            if !val.code.is_empty() {
                                self.emit_line(line, val.code);
                            }
                            self.drop_stmt_temps(&temps, line);
                            self.emit_scope_cleanups_from(0, None, line)?;
                            self.emit_line(line, "ret".to_string());
                        } else {
                            let ret_snap = self.fresh_tmp("ret");
                            self.emit_line(
                                line,
                                code![format!("let {ret_snap}: {rty_low} = "), &val.code],
                            );
                            self.drop_stmt_temps(&temps, line);
                            self.emit_scope_cleanups_from(0, None, line)?;
                            self.emit_line(line, format!("ret {ret_snap}"));
                        }
                    } else {
                        self.emit_line(line, code!["ret ", &val.code]);
                    }
                } else {
                    self.emit_scope_cleanups_from(0, None, line)?;
                    self.emit_line(line, "ret".to_string());
                }
                Ok(true)
            }
            StmtKind::Break => {
                self.emit_loop_exit_cleanups(line)?;
                self.emit_line(line, "break".to_string());
                Ok(true)
            }
            StmtKind::Continue => {
                self.emit_loop_exit_cleanups(line)?;
                self.emit_line(line, "continue".to_string());
                Ok(true)
            }
            StmtKind::Eval { expr } => {
                // Match statement (`match s { ... }`)
                if let ExprKind::Match {
                    scrutinee, arms, ..
                } = &expr.kind
                {
                    let mut st_temps = Vec::new();
                    let sv = self.lower_expr(scrutinee, &mut st_temps)?;
                    self.emit_line(line, code!["match ", &sv.code, " {"]);
                    self.indent += 1;
                    for arm in arms {
                        self.lower_match_arm_into(arm, None, &N3Ty::Plain("void".to_string()))?;
                    }
                    self.indent -= 1;
                    self.emit_line(line, "}".to_string());
                    self.drop_stmt_temps(&st_temps, line);
                    return Ok(false);
                }

                let mut temps = Vec::new();
                let val = self.lower_expr(expr, &mut temps)?;
                if val.owned {
                    if let Some(kind) = val.ty.raii_kind() {
                        // Statement produced an unused owned RAII value -> drop it!
                        let disc = self.fresh_tmp("unused");
                        self.emit_line(line, code![format!("let {disc}: i64 = "), &val.code]);
                        self.drop_stmt_temps(&temps, line);
                        self.emit_drop_call(&disc, kind, line);
                        return Ok(false);
                    }
                }
                if !val.code.is_empty() {
                    self.emit_line(line, val.code);
                }
                self.drop_stmt_temps(&temps, line);
                Ok(false)
            }
        }
    }

    fn has_any_pending_cleanups(&self) -> bool {
        for scope in &self.scopes {
            for c in &scope.cleanups {
                match c {
                    ScopeCleanup::Defer(_) => return true,
                    ScopeCleanup::Drop { lowered, .. } => {
                        if self.is_live_owned_lowered(lowered) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn expr_produces_raii(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Str(_) => true,
            ExprKind::Bin(op, a, _) if op == "+" => self.expr_produces_raii(a),
            ExprKind::PathCall(segs, _) => {
                let s = normalize_std_path(segs);
                matches!(
                    s.as_slice(),
                    ["String", "empty" | "from_i64"]
                        | ["Vec", "new"]
                        | ["Map", "new"]
                        | ["env", "argv" | "get"]
                        | ["fs", "read"]
                        | ["kv", "open"]
                        | ["http", "listen"]
                )
            }
            ExprKind::Method(_, m, _) => matches!(
                m.as_str(),
                "concat" | "slice" | "clone" | "method" | "path" | "body" | "accept"
            ),
            ExprKind::Call(name, _) => self
                .ml
                .fn_ret_tys
                .get(name)
                .and_then(|t| t.raii_kind())
                .is_some(),
            ExprKind::Var(name) => self
                .lookup_var(name)
                .and_then(|v| v.ty.raii_kind())
                .is_some(),
            _ => false,
        }
    }

    fn match_needs_stmt_lowering(&self, arms: &[MatchArm], hint_ty: Option<&N3Ty>) -> bool {
        if let Some(h) = hint_ty {
            if h.raii_kind().is_some() {
                return true;
            }
        }
        arms.iter().any(|arm| match &arm.body {
            ArmBody::Expr(e) => self.expr_contains_raii_or_str(e),
            ArmBody::Block(_) | ArmBody::Stmt(_) => true,
        })
    }

    fn expr_contains_raii_or_str(&self, expr: &Expr) -> bool {
        if self.expr_produces_raii(expr) {
            return true;
        }
        match &expr.kind {
            ExprKind::Bin(_, a, b) => {
                self.expr_contains_raii_or_str(a) || self.expr_contains_raii_or_str(b)
            }
            ExprKind::Call(_, args) | ExprKind::PathCall(_, args) => {
                args.iter().any(|a| self.expr_contains_raii_or_str(a))
            }
            ExprKind::Method(r, _, args) => {
                self.expr_contains_raii_or_str(r)
                    || args.iter().any(|a| self.expr_contains_raii_or_str(a))
            }
            ExprKind::Sel(c, t, f) => {
                self.expr_contains_raii_or_str(c)
                    || self.expr_contains_raii_or_str(t)
                    || self.expr_contains_raii_or_str(f)
            }
            ExprKind::Neg(e) | ExprKind::Not(e) | ExprKind::Cast(_, e) | ExprKind::Await(e) => {
                self.expr_contains_raii_or_str(e)
            }
            _ => false,
        }
    }

    fn infer_match_result_ty(&self, arms: &[MatchArm], annotated: Option<N3Ty>) -> N3Ty {
        if let Some(t) = annotated {
            return t;
        }
        for arm in arms {
            if let ArmBody::Expr(e) = &arm.body {
                if self.expr_produces_raii(e) {
                    if let ExprKind::Str(_) = e.kind {
                        return N3Ty::Raii(RaiiKind::String);
                    }
                    if let ExprKind::Bin(ref op, ref a, _) = e.kind {
                        if op == "+" && self.expr_produces_raii(a) {
                            return N3Ty::Raii(RaiiKind::String);
                        }
                    }
                    if let ExprKind::PathCall(ref segs, _) = e.kind {
                        let s = normalize_std_path(segs);
                        match s.as_slice() {
                            ["String", _] | ["env", "argv" | "get"] | ["fs", "read"] => {
                                return N3Ty::Raii(RaiiKind::String);
                            }
                            ["Vec", "new"] => return N3Ty::Raii(RaiiKind::Vec),
                            ["Map", "new"] => return N3Ty::Raii(RaiiKind::Map),
                            ["kv", "open"] => return N3Ty::Raii(RaiiKind::KvStore),
                            ["http", "listen"] => return N3Ty::Raii(RaiiKind::HttpServer),
                            _ => {}
                        }
                    }
                    if let ExprKind::Var(ref v) = e.kind {
                        if let Some(entry) = self.lookup_var(v) {
                            return entry.ty.clone();
                        }
                    }
                    if let ExprKind::Call(ref name, _) = e.kind {
                        if let Some(rt) = self.ml.fn_ret_tys.get(name) {
                            return rt.clone();
                        }
                    }
                    return N3Ty::Raii(RaiiKind::String);
                }
            }
        }
        N3Ty::Plain("i64".to_string())
    }

    fn lower_match_binding(
        &mut self,
        name: &str,
        line: usize,
        annotated_ty: Option<N3Ty>,
        scrutinee: &Expr,
        arms: &[MatchArm],
    ) -> Result<bool, FrontendError> {
        let final_ty = self.infer_match_result_ty(arms, annotated_ty);
        let low_ty = final_ty.lowered_str().unwrap_or_else(|| "i64".to_string());
        let zero = if low_ty == "bool" { "false" } else { "0" };
        let lowered_name = self.alloc_local_name(name);

        self.emit_line(line, format!("var {lowered_name}: {low_ty} = {zero}"));
        let mut st_temps = Vec::new();
        let sv = self.lower_expr(scrutinee, &mut st_temps)?;
        self.emit_line(line, code!["match ", &sv.code, " {"]);
        self.indent += 1;
        for arm in arms {
            self.lower_match_arm_into(arm, Some(&lowered_name), &final_ty)?;
        }
        self.indent -= 1;
        self.emit_line(line, "}".to_string());
        self.drop_stmt_temps(&st_temps, line);

        let owned_local = final_ty.raii_kind().is_some();
        if let Some(scope) = self.scopes.last_mut() {
            scope.vars.insert(
                name.to_string(),
                VarEntry {
                    lowered: lowered_name.clone(),
                    ty: final_ty.clone(),
                    owned_local,
                    moved_or_consumed: false,
                },
            );
            if let Some(kind) = final_ty.raii_kind() {
                if kind.drop_fn().is_some() {
                    scope.cleanups.push(ScopeCleanup::Drop {
                        lowered: lowered_name,
                        kind,
                    });
                }
            }
        }
        Ok(false)
    }

    fn lower_sel_binding(
        &mut self,
        name: &str,
        line: usize,
        annotated_ty: Option<N3Ty>,
        cond: &Expr,
        then_e: &Expr,
        else_e: &Expr,
    ) -> Result<bool, FrontendError> {
        let final_ty = annotated_ty.unwrap_or(N3Ty::Raii(RaiiKind::String));
        let low_ty = final_ty.lowered_str().unwrap_or_else(|| "i64".to_string());
        let lowered_name = self.alloc_local_name(name);

        let mut c_temps = Vec::new();
        let cv = self.lower_expr(cond, &mut c_temps)?;
        let cond_str = if c_temps.is_empty() {
            cv.code
        } else {
            let ct = self.fresh_tmp("selc");
            self.emit_line(line, code![format!("let {ct}: bool = "), &cv.code]);
            self.drop_stmt_temps(&c_temps, line);
            ct.into()
        };

        self.emit_line(line, format!("var {lowered_name}: {low_ty} = 0"));
        self.emit_line(line, code!["if ", &cond_str, " {"]);
        self.indent += 1;
        {
            let mut tt = Vec::new();
            let tv = self.lower_expr(then_e, &mut tt)?;
            let code = self.ensure_owned_for_target(&tv, &final_ty, then_e.line);
            self.emit_line(then_e.line, code![format!("{lowered_name} = "), &code]);
            self.drop_stmt_temps(&tt, then_e.line);
        }
        self.indent -= 1;
        self.emit_line(line, "} else {".to_string());
        self.indent += 1;
        {
            let mut ft = Vec::new();
            let fv = self.lower_expr(else_e, &mut ft)?;
            let code = self.ensure_owned_for_target(&fv, &final_ty, else_e.line);
            self.emit_line(else_e.line, code![format!("{lowered_name} = "), &code]);
            self.drop_stmt_temps(&ft, else_e.line);
        }
        self.indent -= 1;
        self.emit_line(line, "}".to_string());

        let owned_local = final_ty.raii_kind().is_some();
        if let Some(scope) = self.scopes.last_mut() {
            scope.vars.insert(
                name.to_string(),
                VarEntry {
                    lowered: lowered_name.clone(),
                    ty: final_ty.clone(),
                    owned_local,
                    moved_or_consumed: false,
                },
            );
            if let Some(kind) = final_ty.raii_kind() {
                if kind.drop_fn().is_some() {
                    scope.cleanups.push(ScopeCleanup::Drop {
                        lowered: lowered_name,
                        kind,
                    });
                }
            }
        }
        Ok(false)
    }

    fn ensure_owned_for_target(
        &mut self,
        val: &LoweredExpr,
        target_ty: &N3Ty,
        line: usize,
    ) -> AnnotatedCode {
        if !val.owned && target_ty.raii_kind() == Some(RaiiKind::String) {
            self.ml.require_extern("noesis_str_clone", line);
            code!["noesis_str_clone(", &val.code, ")"]
        } else {
            val.code.clone()
        }
    }

    fn lower_match_arm_into(
        &mut self,
        arm: &MatchArm,
        assign_target: Option<&str>,
        target_ty: &N3Ty,
    ) -> Result<(), FrontendError> {
        let line = arm.line;
        let pat_str = format_match_pat(&arm.pat);
        self.emit_line(line, format!("{pat_str} => {{"));
        self.indent += 1;
        self.scopes.push(Scope::new(false));
        // Bind pattern payload identifiers in arm scope
        if let MatchPat::Variant {
            enum_name,
            variant_name,
            bindings,
        } = &arm.pat
        {
            let payload_tys = enum_name
                .as_ref()
                .and_then(|en| {
                    self.ml
                        .enum_variants
                        .get(&(en.clone(), variant_name.clone()))
                })
                .cloned();
            for (idx, bname) in bindings.iter().enumerate() {
                if bname == "_" {
                    continue;
                }
                let pty = payload_tys
                    .as_ref()
                    .and_then(|v| v.get(idx))
                    .cloned()
                    .unwrap_or(N3Ty::Plain("i64".to_string()));
                self.used_names.insert(bname.clone());
                if let Some(scope) = self.scopes.last_mut() {
                    scope.vars.insert(
                        bname.clone(),
                        VarEntry {
                            lowered: bname.clone(),
                            ty: pty,
                            owned_local: false,
                            moved_or_consumed: false,
                        },
                    );
                }
            }
        }

        let close_line = match &arm.body {
            ArmBody::Block(block) => block.close_line,
            ArmBody::Stmt(st) => st.line,
            ArmBody::Expr(e) => e.line,
        };
        let term = match &arm.body {
            ArmBody::Block(stmts) => self.lower_stmts(&stmts.stmts)?,
            ArmBody::Stmt(st) => self.lower_stmt(st)?,
            ArmBody::Expr(e) => {
                let line = e.line;
                let mut temps = Vec::new();
                let v = self.lower_expr(e, &mut temps)?;
                if let Some(dst) = assign_target {
                    let code = self.ensure_owned_for_target(&v, target_ty, line);
                    self.emit_line(line, code![format!("{dst} = "), &code]);
                    self.drop_stmt_temps(&temps, line);
                } else if v.owned {
                    if let Some(kind) = v.ty.raii_kind() {
                        let disc = self.fresh_tmp("arm");
                        self.emit_line(line, code![format!("let {disc}: i64 = "), &v.code]);
                        self.drop_stmt_temps(&temps, line);
                        self.emit_drop_call(&disc, kind, line);
                    } else {
                        self.emit_line(line, v.code);
                        self.drop_stmt_temps(&temps, line);
                    }
                } else {
                    if !v.code.is_empty() {
                        self.emit_line(line, v.code);
                    }
                    self.drop_stmt_temps(&temps, line);
                }
                false
            }
        };
        if !term {
            self.emit_top_scope_cleanups(close_line)?;
        }
        self.scopes.pop();
        self.indent -= 1;
        self.emit_line(close_line, "}".to_string());
        Ok(())
    }

    fn lower_expr(
        &mut self,
        expr: &Expr,
        stmt_temps: &mut Vec<(String, RaiiKind)>,
    ) -> Result<LoweredExpr, FrontendError> {
        let line = expr.line;
        match &expr.kind {
            ExprKind::Int(v) => Ok(LoweredExpr {
                code: v.to_string().into(),
                ty: N3Ty::Unknown,
                owned: false,
            }),
            ExprKind::Float(s) => Ok(LoweredExpr {
                code: s.clone().into(),
                ty: N3Ty::Plain("f32".to_string()),
                owned: false,
            }),
            ExprKind::Char(b) => Ok(LoweredExpr {
                code: encode_char_literal(*b).into(),
                ty: N3Ty::Plain("u8".to_string()),
                owned: false,
            }),
            ExprKind::Bool(b) => Ok(LoweredExpr {
                code: (if *b { "true" } else { "false" }).into(),
                ty: N3Ty::Plain("bool".to_string()),
                owned: false,
            }),
            ExprKind::Str(bs) => {
                let call = self.ml.intern_string_lit(bs, line);
                Ok(LoweredExpr {
                    code: call.into(),
                    ty: N3Ty::Raii(RaiiKind::String),
                    owned: true,
                })
            }
            ExprKind::Var(name) => {
                if let Some(entry) = self.lookup_var(name).cloned() {
                    Ok(LoweredExpr {
                        code: entry.lowered.into(),
                        ty: entry.ty,
                        owned: false,
                    })
                } else {
                    Ok(LoweredExpr {
                        code: name.clone().into(),
                        ty: N3Ty::Unknown,
                        owned: false,
                    })
                }
            }
            ExprKind::Len(inner) => {
                let v = self.lower_expr(inner, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code!["#", &v.code],
                    ty: N3Ty::Plain("usize".to_string()),
                    owned: false,
                })
            }
            ExprKind::Neg(inner) => {
                let v = self.lower_expr(inner, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code!["-", &v.code],
                    ty: v.ty,
                    owned: false,
                })
            }
            ExprKind::Not(inner) => {
                let v = self.lower_expr(inner, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code!["!", &v.code],
                    ty: N3Ty::Plain("bool".to_string()),
                    owned: false,
                })
            }
            ExprKind::Await(inner) => {
                let v = self.lower_expr(inner, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code!["await ", &v.code],
                    ty: v.ty,
                    owned: v.owned,
                })
            }
            ExprKind::Idx(base, idx) => {
                let bv = self.lower_expr(base, stmt_temps)?;
                let iv = self.lower_expr(idx, stmt_temps)?;
                let elem_ty = match &bv.ty {
                    N3Ty::Plain(s) => s
                        .strip_prefix("ro<")
                        .or_else(|| s.strip_prefix("mut<"))
                        .and_then(|x| x.strip_suffix('>'))
                        .map(|e| N3Ty::Plain(e.to_string()))
                        .unwrap_or(N3Ty::Unknown),
                    _ => N3Ty::Unknown,
                };
                Ok(LoweredExpr {
                    code: code![&bv.code, "[", &iv.code, "]"],
                    ty: elem_ty,
                    owned: false,
                })
            }
            ExprKind::Field(base, fname) => {
                let bv = self.lower_expr(base, stmt_temps)?;
                let fty = match &bv.ty {
                    N3Ty::Plain(sname) => self
                        .ml
                        .struct_fields
                        .get(&(sname.clone(), fname.clone()))
                        .cloned()
                        .unwrap_or(N3Ty::Unknown),
                    _ => N3Ty::Unknown,
                };
                Ok(LoweredExpr {
                    code: code![&bv.code, format!(".{fname}")],
                    ty: fty,
                    owned: false,
                })
            }
            ExprKind::Cast(dst, inner) => {
                let iv = self.lower_expr(inner, stmt_temps)?;
                let iv = self.materialize_if_owned(inner.line, iv, stmt_temps);
                Ok(LoweredExpr {
                    code: code![format!("{dst}("), &iv.code, ")"],
                    ty: N3Ty::Plain(dst.clone()),
                    owned: false,
                })
            }
            ExprKind::OkVal(inner) => {
                let iv = self.lower_expr(inner, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code!["ok(", &iv.code, ")"],
                    ty: N3Ty::Unknown,
                    owned: false,
                })
            }
            ExprKind::ErrVal(inner) => {
                let iv = self.lower_expr(inner, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code!["err(", &iv.code, ")"],
                    ty: N3Ty::Unknown,
                    owned: false,
                })
            }
            ExprKind::Try(inner) => {
                let iv = self.lower_expr(inner, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code![&iv.code, "?"],
                    ty: N3Ty::Unknown,
                    owned: false,
                })
            }
            ExprKind::ArenaAlloc(elem, ar, cnt) => {
                let av = self.lower_expr(ar, stmt_temps)?;
                let cv = self.lower_expr(cnt, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code![
                        format!("arena_alloc<{elem}>("),
                        &av.code,
                        ", ",
                        &cv.code,
                        ")"
                    ],
                    ty: N3Ty::Plain(format!("mut<{elem}>")),
                    owned: false,
                })
            }
            ExprKind::Reduce { op, iv, hi, body } => {
                let hv = self.lower_expr(hi, stmt_temps)?;
                self.scopes.push(Scope::new(false));
                if let Some(s) = self.scopes.last_mut() {
                    s.vars.insert(
                        iv.clone(),
                        VarEntry {
                            lowered: iv.clone(),
                            ty: N3Ty::Plain("usize".to_string()),
                            owned_local: false,
                            moved_or_consumed: false,
                        },
                    );
                }
                let bv = self.lower_expr(body, stmt_temps)?;
                self.scopes.pop();
                Ok(LoweredExpr {
                    code: code![format!("{op}({iv} in 0.."), &hv.code, " => ", &bv.code, ")"],
                    ty: bv.ty,
                    owned: false,
                })
            }
            ExprKind::Sel(c, t, f) => {
                let cv = self.lower_expr(c, stmt_temps)?;
                let tv = self.lower_expr(t, stmt_temps)?;
                let fv = self.lower_expr(f, stmt_temps)?;
                Ok(LoweredExpr {
                    code: code!["(", &cv.code, " ? ", &tv.code, " : ", &fv.code, ")"],
                    ty: tv.ty,
                    owned: tv.owned || fv.owned,
                })
            }
            ExprKind::Bin(op, a, b) => {
                let av_raw = self.lower_expr(a, stmt_temps)?;
                // String concatenation via `+`!
                if op == "+" && av_raw.ty.raii_kind() == Some(RaiiKind::String) {
                    let av = self.materialize_if_owned(a.line, av_raw, stmt_temps);
                    let bv_raw = self.lower_expr(b, stmt_temps)?;
                    let bv = self.materialize_if_owned(b.line, bv_raw, stmt_temps);
                    self.ml.require_extern("noesis_str_concat", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_str_concat(", &av.code, ", ", &bv.code, ")"],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                // String equality via `==` / `!=` when comparing two Strings!
                if (op == "==" || op == "!=") && av_raw.ty.raii_kind() == Some(RaiiKind::String) {
                    let av = self.materialize_if_owned(a.line, av_raw, stmt_temps);
                    let bv_raw = self.lower_expr(b, stmt_temps)?;
                    if bv_raw.ty.raii_kind() == Some(RaiiKind::String) {
                        let bv = self.materialize_if_owned(b.line, bv_raw, stmt_temps);
                        self.ml.require_extern("noesis_str_eq", line);
                        let cmp = if op == "==" { "!=" } else { "==" };
                        return Ok(LoweredExpr {
                            code: code![
                                "(noesis_str_eq(",
                                &av.code,
                                ", ",
                                &bv.code,
                                format!(") {cmp} 0)")
                            ],
                            ty: N3Ty::Plain("bool".to_string()),
                            owned: false,
                        });
                    }
                    return Ok(LoweredExpr {
                        code: code!["(", &av.code, format!(" {op} "), &bv_raw.code, ")"],
                        ty: N3Ty::Plain("bool".to_string()),
                        owned: false,
                    });
                }

                let av = self.materialize_if_owned(a.line, av_raw, stmt_temps);
                let bv_raw = self.lower_expr(b, stmt_temps)?;
                let bv = self.materialize_if_owned(b.line, bv_raw, stmt_temps);
                let res_ty = if matches!(
                    op.as_str(),
                    "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||"
                ) {
                    N3Ty::Plain("bool".to_string())
                } else if av.ty != N3Ty::Unknown {
                    av.ty
                } else {
                    bv.ty
                };
                Ok(LoweredExpr {
                    code: code!["(", &av.code, format!(" {op} "), &bv.code, ")"],
                    ty: res_ty,
                    owned: false,
                })
            }
            ExprKind::StructLit(sname, fields) => {
                let mut fparts = Vec::with_capacity(fields.len());
                for (fname, fexpr) in fields {
                    let fv = self.lower_expr(fexpr, stmt_temps)?;
                    let fv = self.materialize_if_owned(fexpr.line, fv, stmt_temps);
                    fparts.push(code![format!("{fname}: "), &fv.code]);
                }
                Ok(LoweredExpr {
                    code: code![
                        format!("{sname} {{ "),
                        AnnotatedCode::join(fparts, ", "),
                        " }"
                    ],
                    ty: N3Ty::Plain(sname.clone()),
                    owned: false,
                })
            }
            ExprKind::Path(segs) => Ok(LoweredExpr {
                code: segs.join("::").into(),
                ty: if segs.len() == 2 {
                    N3Ty::Plain(segs[0].clone())
                } else {
                    N3Ty::Unknown
                },
                owned: false,
            }),
            ExprKind::PathCall(segs, args) => self.lower_path_call(segs, args, stmt_temps, line),
            ExprKind::Call(name, args) => self.lower_call(name, args, stmt_temps),
            ExprKind::Method(recv, mname, args) => {
                self.lower_method(recv, mname, args, stmt_temps, line)
            }
            ExprKind::Match {
                scrutinee,
                arms,
                close_line,
            } => {
                let sv = self.lower_expr(scrutinee, stmt_temps)?;
                let mut rendered = code!["match ", &sv.code, " { "];
                // Only scalar pattern syntax gains new source boundaries. Enum and
                // block-arm lowering retains its existing path and semantics.
                let scalar = arms
                    .iter()
                    .all(|arm| !matches!(&arm.pat, MatchPat::Variant { .. }));
                for (index, arm) in arms.iter().enumerate() {
                    if index != 0 {
                        ", ".append_to(&mut rendered);
                    }
                    let p = format_match_pat(&arm.pat);
                    if let ArmBody::Expr(e) = &arm.body {
                        let ev = self.lower_expr(e, stmt_temps)?;
                        if scalar {
                            rendered.split_at_origin(arm.line);
                        }
                        p.append_to(&mut rendered);
                        " => ".append_to(&mut rendered);
                        if scalar {
                            rendered.split_at_origin(e.line);
                        }
                        ev.code.append_to(&mut rendered);
                    } else {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            line,
                            "block match arms must appear in statement or `let`/`ret` position",
                        ));
                    }
                }
                " ".append_to(&mut rendered);
                if scalar {
                    rendered.split_at_origin(*close_line);
                }
                "}".append_to(&mut rendered);
                Ok(LoweredExpr {
                    code: rendered,
                    ty: N3Ty::Unknown,
                    owned: false,
                })
            }
        }
    }

    fn lower_call(
        &mut self,
        name: &str,
        args: &[Expr],
        stmt_temps: &mut Vec<(String, RaiiKind)>,
    ) -> Result<LoweredExpr, FrontendError> {
        if name == "__noesis_str_from_lit" && args.len() == 1 {
            if let ExprKind::Str(bs) = &args[0].kind {
                return Ok(LoweredExpr {
                    code: format!("__noesis_str_from_lit({})", encode_str_literal(bs)).into(),
                    ty: N3Ty::Plain("i64".to_string()),
                    owned: false,
                });
            }
        }

        if name == "block_on" && args.len() == 1 {
            let inner = self.lower_expr(&args[0], stmt_temps)?;
            return Ok(LoweredExpr {
                code: code!["block_on(", &inner.code, ")"],
                ty: inner.ty,
                owned: inner.owned,
            });
        }

        let mut arg_codes = Vec::with_capacity(args.len());
        for a in args {
            let av_raw = self.lower_expr(a, stmt_temps)?;
            let av = self.materialize_if_owned(a.line, av_raw, stmt_temps);
            arg_codes.push(av.code);
        }
        let ret_ty = self
            .ml
            .fn_ret_tys
            .get(name)
            .cloned()
            .unwrap_or(N3Ty::Unknown);
        let owned = ret_ty.raii_kind().is_some();
        Ok(LoweredExpr {
            code: code![
                format!("{name}("),
                AnnotatedCode::join(arg_codes, ", "),
                ")"
            ],
            ty: ret_ty,
            owned,
        })
    }

    fn lower_path_call(
        &mut self,
        segs: &[String],
        args: &[Expr],
        stmt_temps: &mut Vec<(String, RaiiKind)>,
        line: usize,
    ) -> Result<LoweredExpr, FrontendError> {
        let norm = normalize_std_path(segs);
        let check_arity = |expected: usize, label: &str| -> Result<(), FrontendError> {
            if args.len() != expected {
                Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    format!(
                        "`{label}` expects {expected} argument(s), got {}",
                        args.len()
                    ),
                ))
            } else {
                Ok(())
            }
        };

        let eval_args = |this: &mut Self,
                         st: &mut Vec<(String, RaiiKind)>|
         -> Result<Vec<LoweredExpr>, FrontendError> {
            let mut out = Vec::with_capacity(args.len());
            for a in args {
                let v = this.lower_expr(a, st)?;
                out.push(this.materialize_if_owned(a.line, v, st));
            }
            Ok(out)
        };

        match norm.as_slice() {
            ["String", "empty"] => {
                check_arity(0, "String::empty")?;
                self.ml.require_extern("noesis_str_empty", line);
                Ok(LoweredExpr {
                    code: "noesis_str_empty()".into(),
                    ty: N3Ty::Raii(RaiiKind::String),
                    owned: true,
                })
            }
            ["String", "from_i64"] => {
                check_arity(1, "String::from_i64")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_str_from_i64", line);
                Ok(LoweredExpr {
                    code: code!["noesis_str_from_i64(", self.coerce_i64_arg(&av[0]), ")"],
                    ty: N3Ty::Raii(RaiiKind::String),
                    owned: true,
                })
            }
            ["Vec", "new"] => {
                check_arity(0, "Vec::new")?;
                self.ml.require_extern("noesis_vec_new", line);
                Ok(LoweredExpr {
                    code: "noesis_vec_new()".into(),
                    ty: N3Ty::Raii(RaiiKind::Vec),
                    owned: true,
                })
            }
            ["Map", "new"] => {
                check_arity(0, "Map::new")?;
                self.ml.require_extern("noesis_map_new", line);
                Ok(LoweredExpr {
                    code: "noesis_map_new()".into(),
                    ty: N3Ty::Raii(RaiiKind::Map),
                    owned: true,
                })
            }
            ["io", "println"] => {
                check_arity(1, "io::println")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_io_println", line);
                Ok(LoweredExpr {
                    code: code!["noesis_io_println(", &av[0].code, ")"],
                    ty: N3Ty::Plain("void".to_string()),
                    owned: false,
                })
            }
            ["io", "eprintln"] => {
                check_arity(1, "io::eprintln")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_io_eprintln", line);
                Ok(LoweredExpr {
                    code: code!["noesis_io_eprintln(", &av[0].code, ")"],
                    ty: N3Ty::Plain("void".to_string()),
                    owned: false,
                })
            }
            ["io", "print_i64"] => {
                check_arity(1, "io::print_i64")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_io_print_i64", line);
                Ok(LoweredExpr {
                    code: code!["noesis_io_print_i64(", self.coerce_i64_arg(&av[0]), ")"],
                    ty: N3Ty::Plain("void".to_string()),
                    owned: false,
                })
            }
            ["env", "argc"] => {
                check_arity(0, "env::argc")?;
                self.ml.require_extern("noesis_env_argc", line);
                Ok(LoweredExpr {
                    code: "noesis_env_argc()".into(),
                    ty: N3Ty::Plain("i64".to_string()),
                    owned: false,
                })
            }
            ["env", "argv"] => {
                check_arity(1, "env::argv")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_env_argv", line);
                Ok(LoweredExpr {
                    code: code!["noesis_env_argv(", self.coerce_i64_arg(&av[0]), ")"],
                    ty: N3Ty::Raii(RaiiKind::String),
                    owned: true,
                })
            }
            ["env", "get"] => {
                check_arity(1, "env::get")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_env_get", line);
                Ok(LoweredExpr {
                    code: code!["noesis_env_get(", &av[0].code, ")"],
                    ty: N3Ty::Raii(RaiiKind::String),
                    owned: true,
                })
            }
            ["fs", "write"] => {
                check_arity(2, "fs::write")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_fs_write", line);
                Ok(LoweredExpr {
                    code: code!["noesis_fs_write(", &av[0].code, ", ", &av[1].code, ")"],
                    ty: N3Ty::Plain("i64".to_string()),
                    owned: false,
                })
            }
            ["fs", "read"] => {
                check_arity(1, "fs::read")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_fs_read", line);
                Ok(LoweredExpr {
                    code: code!["noesis_fs_read(", &av[0].code, ")"],
                    ty: N3Ty::Raii(RaiiKind::String),
                    owned: true,
                })
            }
            ["fs", "exists"] => {
                check_arity(1, "fs::exists")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_fs_exists", line);
                Ok(LoweredExpr {
                    code: code!["(noesis_fs_exists(", &av[0].code, ") != 0)"],
                    ty: N3Ty::Plain("bool".to_string()),
                    owned: false,
                })
            }
            ["kv", "open"] => {
                check_arity(1, "kv::open")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_kv_open", line);
                Ok(LoweredExpr {
                    code: code!["noesis_kv_open(", &av[0].code, ")"],
                    ty: N3Ty::Raii(RaiiKind::KvStore),
                    owned: true,
                })
            }
            ["http", "listen"] => {
                check_arity(1, "http::listen")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_http_listen", line);
                Ok(LoweredExpr {
                    code: code!["noesis_http_listen(", self.coerce_i64_arg(&av[0]), ")"],
                    ty: N3Ty::Raii(RaiiKind::HttpServer),
                    owned: true,
                })
            }
            ["time", "sleep_ms"] => {
                check_arity(1, "time::sleep_ms")?;
                let av = eval_args(self, stmt_temps)?;
                self.ml.require_extern("noesis_time_sleep_ms", line);
                Ok(LoweredExpr {
                    code: code!["noesis_time_sleep_ms(", self.coerce_i64_arg(&av[0]), ")"],
                    ty: N3Ty::Plain("void".to_string()),
                    owned: false,
                })
            }
            ["time", "now_ms"] => {
                check_arity(0, "time::now_ms")?;
                self.ml.require_extern("noesis_time_now_ms", line);
                Ok(LoweredExpr {
                    code: "noesis_time_now_ms()".into(),
                    ty: N3Ty::Plain("i64".to_string()),
                    owned: false,
                })
            }
            ["rt", "live_allocs"] => {
                check_arity(0, "rt::live_allocs")?;
                self.ml.require_extern("noesis_rt_live_allocs", line);
                Ok(LoweredExpr {
                    code: "noesis_rt_live_allocs()".into(),
                    ty: N3Ty::Plain("i64".to_string()),
                    owned: false,
                })
            }
            _ => {
                // Preserve user `Enum::Variant(...)` or `Type::assoc_fn(...)` calls!
                let av = eval_args(self, stmt_temps)?;
                let arg_str = AnnotatedCode::join(av.iter().map(|v| &v.code), ", ");
                let ret_ty = if segs.len() == 2 {
                    self.ml
                        .method_ret_tys
                        .get(&(segs[0].clone(), segs[1].clone()))
                        .cloned()
                        .unwrap_or_else(|| N3Ty::Plain(segs[0].clone()))
                } else {
                    N3Ty::Unknown
                };
                let owned = ret_ty.raii_kind().is_some();
                Ok(LoweredExpr {
                    code: code![segs.join("::"), "(", &arg_str, ")"],
                    ty: ret_ty,
                    owned,
                })
            }
        }
    }

    fn lower_method(
        &mut self,
        recv: &Expr,
        mname: &str,
        args: &[Expr],
        stmt_temps: &mut Vec<(String, RaiiKind)>,
        line: usize,
    ) -> Result<LoweredExpr, FrontendError> {
        let rv_raw = self.lower_expr(recv, stmt_temps)?;

        // Preserve `!N3` byte-slice intrinsics `.at(pos, "lit")`, `.at_ci(pos, "lit")`, `.put(pos, "lit")`!
        if rv_raw.ty.raii_kind().is_none()
            && matches!(mname, "at" | "at_ci" | "put")
            && args.len() == 2
        {
            if let ExprKind::Str(bs) = &args[1].kind {
                let p = self.lower_expr(&args[0], stmt_temps)?;
                let ret_ty = if mname == "put" {
                    N3Ty::Plain("usize".to_string())
                } else {
                    N3Ty::Plain("bool".to_string())
                };
                return Ok(LoweredExpr {
                    code: code![
                        &rv_raw.code,
                        format!(".{mname}("),
                        &p.code,
                        ", ",
                        encode_str_literal(bs),
                        ")"
                    ],
                    ty: ret_ty,
                    owned: false,
                });
            }
        }

        let rv = self.materialize_if_owned(recv.line, rv_raw, stmt_temps);

        let check_arity = |expected: usize, label: &str| -> Result<(), FrontendError> {
            if args.len() != expected {
                Err(FrontendError::at_line(
                    FrontendErrorKind::ParseError,
                    line,
                    format!(
                        "`{label}` expects {expected} argument(s), got {}",
                        args.len()
                    ),
                ))
            } else {
                Ok(())
            }
        };

        let eval_args = |this: &mut Self,
                         st: &mut Vec<(String, RaiiKind)>|
         -> Result<Vec<LoweredExpr>, FrontendError> {
            let mut out = Vec::with_capacity(args.len());
            for a in args {
                let v = this.lower_expr(a, st)?;
                out.push(this.materialize_if_owned(a.line, v, st));
            }
            Ok(out)
        };

        if let Some(kind) = rv.ty.raii_kind() {
            if mname == "is_null" {
                check_arity(0, ".is_null")?;
                return Ok(LoweredExpr {
                    code: code!["(", &rv.code, " == 0)"],
                    ty: N3Ty::Plain("bool".to_string()),
                    owned: false,
                });
            }
            match (kind, mname) {
                // String methods
                (RaiiKind::String, "len") => {
                    check_arity(0, "String::len")?;
                    self.ml.require_extern("noesis_str_len", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_str_len(", &rv.code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::String, "eq") => {
                    check_arity(1, "String::eq")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_str_eq", line);
                    return Ok(LoweredExpr {
                        code: code!["(noesis_str_eq(", &rv.code, ", ", &av[0].code, ") != 0)"],
                        ty: N3Ty::Plain("bool".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::String, "concat") => {
                    check_arity(1, "String::concat")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_str_concat", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_str_concat(", &rv.code, ", ", &av[0].code, ")"],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                (RaiiKind::String, "starts_with") => {
                    check_arity(1, "String::starts_with")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_str_starts_with", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "(noesis_str_starts_with(",
                            &rv.code,
                            ", ",
                            &av[0].code,
                            ") != 0)"
                        ],
                        ty: N3Ty::Plain("bool".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::String, "contains") => {
                    check_arity(1, "String::contains")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_str_contains", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "(noesis_str_contains(",
                            &rv.code,
                            ", ",
                            &av[0].code,
                            ") != 0)"
                        ],
                        ty: N3Ty::Plain("bool".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::String, "slice") => {
                    check_arity(2, "String::slice")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_str_slice", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_str_slice(",
                            &rv.code,
                            ", ",
                            self.coerce_i64_arg(&av[0]),
                            ", ",
                            self.coerce_i64_arg(&av[1]),
                            ")"
                        ],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                (RaiiKind::String, "byte_at") => {
                    check_arity(1, "String::byte_at")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_str_byte_at", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_str_byte_at(",
                            &rv.code,
                            ", ",
                            self.coerce_i64_arg(&av[0]),
                            ")"
                        ],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::String, "to_i64") => {
                    check_arity(0, "String::to_i64")?;
                    self.ml.require_extern("noesis_str_to_i64", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_str_to_i64(", &rv.code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::String, "clone") => {
                    check_arity(0, "String::clone")?;
                    self.ml.require_extern("noesis_str_clone", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_str_clone(", &rv.code, ")"],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                // Vec methods
                (RaiiKind::Vec, "push") => {
                    check_arity(1, "Vec::push")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_vec_push", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_vec_push(",
                            &rv.code,
                            ", ",
                            self.coerce_i64_arg(&av[0]),
                            ")"
                        ],
                        ty: N3Ty::Plain("void".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Vec, "pop") => {
                    check_arity(0, "Vec::pop")?;
                    self.ml.require_extern("noesis_vec_pop", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_vec_pop(", &rv.code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Vec, "get") => {
                    check_arity(1, "Vec::get")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_vec_get", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_vec_get(",
                            &rv.code,
                            ", ",
                            self.coerce_i64_arg(&av[0]),
                            ")"
                        ],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Vec, "set") => {
                    check_arity(2, "Vec::set")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_vec_set", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_vec_set(",
                            &rv.code,
                            ", ",
                            self.coerce_i64_arg(&av[0]),
                            ", ",
                            self.coerce_i64_arg(&av[1]),
                            ")"
                        ],
                        ty: N3Ty::Plain("void".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Vec, "len") => {
                    check_arity(0, "Vec::len")?;
                    self.ml.require_extern("noesis_vec_len", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_vec_len(", &rv.code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                // Map methods
                (RaiiKind::Map, "set") => {
                    check_arity(2, "Map::set")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_map_set", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_map_set(",
                            &rv.code,
                            ", ",
                            &av[0].code,
                            ", ",
                            self.coerce_i64_arg(&av[1]),
                            ")"
                        ],
                        ty: N3Ty::Plain("void".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Map, "get") => {
                    check_arity(1, "Map::get")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_map_get", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_map_get(", &rv.code, ", ", &av[0].code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Map, "has") => {
                    check_arity(1, "Map::has")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_map_has", line);
                    return Ok(LoweredExpr {
                        code: code!["(noesis_map_has(", &rv.code, ", ", &av[0].code, ") != 0)"],
                        ty: N3Ty::Plain("bool".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Map, "del") => {
                    check_arity(1, "Map::del")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_map_del", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_map_del(", &rv.code, ", ", &av[0].code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::Map, "len") => {
                    check_arity(0, "Map::len")?;
                    self.ml.require_extern("noesis_map_len", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_map_len(", &rv.code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                // KvStore methods
                (RaiiKind::KvStore, "put") => {
                    check_arity(2, "KvStore::put")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_kv_put", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_kv_put(",
                            &rv.code,
                            ", ",
                            &av[0].code,
                            ", ",
                            &av[1].code,
                            ")"
                        ],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::KvStore, "get") => {
                    check_arity(1, "KvStore::get")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_kv_get", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_kv_get(", &rv.code, ", ", &av[0].code, ")"],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                (RaiiKind::KvStore, "has") => {
                    check_arity(1, "KvStore::has")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_kv_has", line);
                    return Ok(LoweredExpr {
                        code: code!["(noesis_kv_has(", &rv.code, ", ", &av[0].code, ") != 0)"],
                        ty: N3Ty::Plain("bool".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::KvStore, "del") => {
                    check_arity(1, "KvStore::del")?;
                    let av = eval_args(self, stmt_temps)?;
                    self.ml.require_extern("noesis_kv_del", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_kv_del(", &rv.code, ", ", &av[0].code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::KvStore, "count") => {
                    check_arity(0, "KvStore::count")?;
                    self.ml.require_extern("noesis_kv_count", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_kv_count(", &rv.code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                // HttpServer methods
                (RaiiKind::HttpServer, "port") => {
                    check_arity(0, "HttpServer::port")?;
                    self.ml.require_extern("noesis_http_port", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_http_port(", &rv.code, ")"],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                (RaiiKind::HttpServer, "accept") => {
                    check_arity(0, "HttpServer::accept")?;
                    self.ml.require_extern("noesis_http_accept", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_http_accept(", &rv.code, ")"],
                        ty: N3Ty::Raii(RaiiKind::HttpReq),
                        owned: true,
                    });
                }
                // HttpReq methods
                (RaiiKind::HttpReq, "method") => {
                    check_arity(0, "HttpReq::method")?;
                    self.ml.require_extern("noesis_http_req_method", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_http_req_method(", &rv.code, ")"],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                (RaiiKind::HttpReq, "path") => {
                    check_arity(0, "HttpReq::path")?;
                    self.ml.require_extern("noesis_http_req_path", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_http_req_path(", &rv.code, ")"],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                (RaiiKind::HttpReq, "body") => {
                    check_arity(0, "HttpReq::body")?;
                    self.ml.require_extern("noesis_http_req_body", line);
                    return Ok(LoweredExpr {
                        code: code!["noesis_http_req_body(", &rv.code, ")"],
                        ty: N3Ty::Raii(RaiiKind::String),
                        owned: true,
                    });
                }
                (RaiiKind::HttpReq, "respond") => {
                    check_arity(3, "HttpReq::respond")?;
                    let av = eval_args(self, stmt_temps)?;
                    if let ExprKind::Var(req_name) = &recv.kind {
                        self.mark_var_consumed(req_name);
                    }
                    self.ml.require_extern("noesis_http_respond", line);
                    return Ok(LoweredExpr {
                        code: code![
                            "noesis_http_respond(",
                            &rv.code,
                            ", ",
                            self.coerce_i64_arg(&av[0]),
                            ", ",
                            &av[1].code,
                            ", ",
                            &av[2].code,
                            ")"
                        ],
                        ty: N3Ty::Plain("i64".to_string()),
                        owned: false,
                    });
                }
                _ => {
                    return Err(FrontendError::at_line(
                        FrontendErrorKind::UnknownSymbol,
                        line,
                        format!("unknown method `.{mname}` on `{kind:?}`"),
                    ));
                }
            }
        }

        // Non-RAII method call (e.g. struct/enum `impl` method or `.swap`): preserve verbatim!
        let av = eval_args(self, stmt_temps)?;
        let arg_str = AnnotatedCode::join(av.iter().map(|v| &v.code), ", ");
        let ret_ty = match &rv.ty {
            N3Ty::Plain(tname) => self
                .ml
                .method_ret_tys
                .get(&(tname.clone(), mname.to_string()))
                .cloned()
                .unwrap_or(N3Ty::Unknown),
            _ => N3Ty::Unknown,
        };
        let owned = ret_ty.raii_kind().is_some();
        Ok(LoweredExpr {
            code: code![&rv.code, format!(".{mname}("), &arg_str, ")"],
            ty: ret_ty,
            owned,
        })
    }
}

fn normalize_std_path(segs: &[String]) -> Vec<&str> {
    if segs.len() >= 3 && segs[0] == "std" {
        segs[1..].iter().map(|s| s.as_str()).collect()
    } else {
        segs.iter().map(|s| s.as_str()).collect()
    }
}

fn format_match_pat(pat: &MatchPat) -> String {
    match pat {
        MatchPat::Wildcard => "_".to_string(),
        MatchPat::IntLit(v) => v.to_string(),
        MatchPat::BoolLit(b) => if *b { "true" } else { "false" }.to_string(),
        MatchPat::Variant {
            enum_name,
            variant_name,
            bindings,
        } => {
            let head = match enum_name {
                Some(en) => format!("{en}::{variant_name}"),
                None => variant_name.clone(),
            };
            if bindings.is_empty() {
                head
            } else {
                format!("{head}({})", bindings.join(", "))
            }
        }
    }
}

#[cfg(test)]
mod origin_tests {
    use super::*;

    #[test]
    fn raii_reassignment_and_loop_exits_own_their_inserted_drops() {
        let src = r#"!N3
fn exercise(flag: bool) {
    var label = "a"
    while flag {
        let held = "b"
        if flag {
            continue
        }
        label = "b"
        break
    }
}
"#;
        let out = desugar_n3_std_raii_with_map(src).unwrap();
        assert_eq!(out.text.lines().count(), out.input_lines.len());
        let origins = |needle: &str| {
            out.text
                .lines()
                .zip(&out.input_lines)
                .filter_map(|(s, line)| (s.trim() == needle).then_some(*line))
                .collect::<Vec<_>>()
        };
        assert_eq!(origins("noesis_str_drop(held)"), [Some(7), Some(10)]);
        assert_eq!(origins("noesis_str_drop(label)"), [Some(9), Some(12)]);
        assert_eq!(origins("continue"), [Some(7)]);
        assert_eq!(origins("break"), [Some(10)]);
        for (text, origin) in out.text.lines().zip(&out.input_lines) {
            assert_eq!(text.is_empty(), origin.is_none());
        }
    }
}

#[cfg(test)]
mod scalar_match_projection_tests {
    use super::*;

    #[test]
    fn m13_scalar_projection_rejects_invalid_origins() {
        for (key, origin, anchors, mark) in [
            (
                1,
                Some(1),
                vec![SplitAnchor {
                    offset: 0,
                    origin: 2,
                }],
                false,
            ),
            (
                1,
                Some(1),
                vec![SplitAnchor {
                    offset: 3,
                    origin: 2,
                }],
                false,
            ), // at EOF
            (
                1,
                Some(1),
                vec![
                    SplitAnchor {
                        offset: 2,
                        origin: 2,
                    },
                    SplitAnchor {
                        offset: 1,
                        origin: 3,
                    },
                ],
                false,
            ),
            (
                1,
                Some(1),
                vec![SplitAnchor {
                    offset: 1,
                    origin: 0,
                }],
                false,
            ),
            (
                1,
                Some(1),
                vec![SplitAnchor {
                    offset: 1,
                    origin: 9,
                }],
                false,
            ),
            (
                2,
                Some(1),
                vec![SplitAnchor {
                    offset: 1,
                    origin: 2,
                }],
                false,
            ),
            (
                1,
                None,
                vec![SplitAnchor {
                    offset: 1,
                    origin: 2,
                }],
                false,
            ),
            (1, Some(1), vec![], false),
            (
                1,
                Some(1),
                vec![SplitAnchor {
                    offset: 1,
                    origin: 2,
                }],
                true,
            ),
        ] {
            let mut rewrite = RaiiRewrite::default();
            rewrite.push("abc", origin);
            rewrite.splits.insert(key, anchors);
            if mark {
                rewrite
                    .generated_externs
                    .insert(1, "extern fn noesis_str_empty() -> i64");
            }
            let err = rewrite
                .into_composite_view(3)
                .err()
                .expect("fail closed on invalid metadata");
            assert_eq!(err.line, None);
            assert_eq!(err.kind, FrontendErrorKind::ParseError);
            assert!(err.message.contains("inconsistent"));
        }
    }

    #[test]
    fn m13_scalar_projection_rebases_declaration_evidence() {
        let mut rewrite = RaiiRewrite::default();
        rewrite.push("!N3", Some(1));
        let mut line = AnnotatedCode::from("match flag { ");
        line.split_at_origin(3);
        "true => ".append_to(&mut line);
        line.split_at_origin(4);
        "0 }".append_to(&mut line);
        rewrite.push_code(line, 2);
        let declaration = "extern fn noesis_str_empty() -> i64";
        rewrite.push(declaration, Some(5));
        rewrite.generated_externs.insert(3, declaration);
        let out = rewrite.into_composite_view(5).unwrap();
        assert_eq!(
            out.input_lines,
            [Some(1), Some(2), Some(3), Some(4), Some(5)]
        );
        assert_eq!(out.generated_externs, BTreeMap::from([(5, declaration)]));
        assert_eq!(out.text.lines().nth(4), Some(declaration));
    }
}
